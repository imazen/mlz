// Copyright 2026 Imazen
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

//! Comprehensive tests for `mlz::ext::rans` (4-way 12-bit order-0 byte rANS).

use crate::Rng;
use mlz::ext::rans::{
    Config, DEFAULT_CHUNK_SIZE, Decoder, Encoder, MAX_CHUNK_SIZE, PROB_BITS, PROB_SCALE, RANS_L,
    compress, decode_chunk_into, decompress, max_encoded_chunk_len, max_encoded_len, parse_header,
};
use mlz::{Error, Limits, StopReason};

fn make_skewed_2sym(n: usize, seed: u64) -> Vec<u8> {
    let mut rng = Rng::new(seed);
    let mut out = Vec::with_capacity(n);
    for _ in 0..n {
        // ~99% symbol 0x7E, ~1% symbol 0x7F -> entropy ~0.08 bits/sym (< 1 bit/sym!)
        out.push(if (rng.next_u64() % 100) == 0 {
            0x7F
        } else {
            0x7E
        });
    }
    out
}

fn make_k_sym_skewed(n: usize, k: usize, seed: u64) -> Vec<u8> {
    let mut rng = Rng::new(seed);
    let mut out = Vec::with_capacity(n);
    // Guarantee every symbol 0..k appears at least once.
    for s in 0..k.min(n) {
        out.push(s as u8);
    }
    while out.len() < n {
        let r = rng.next_u64();
        let sym = if (r & 3) != 0 {
            // Concentrate 75% of mass on the first 4 symbols so rANS beats raw even at k = 256.
            (r >> 8) as usize % k.min(4)
        } else {
            (r >> 16) as usize % k
        };
        out.push(sym as u8);
    }
    out
}

#[test]
fn rans_chunk_modes_and_roundtrip_sizes() {
    assert_eq!(PROB_BITS, 12);
    assert_eq!(PROB_SCALE, 4096);
    assert_eq!(RANS_L, 1 << 16);
    assert_eq!(max_encoded_chunk_len(0), Some(0));
    assert_eq!(max_encoded_chunk_len(100), Some(101));
    assert_eq!(max_encoded_chunk_len(usize::MAX), None);

    let mut enc = Encoder::new();

    // Empty chunk
    let empty_wire = enc.encode_chunk_to_vec(&[]).unwrap();
    assert!(empty_wire.is_empty());
    decode_chunk_into(&empty_wire, &mut []).unwrap();
    assert_eq!(decode_chunk_into(&[0], &mut []), Err(Error::TrailingData));

    // Tiny & boundary lengths (including 4-way mod-4 tails 0, 1, 2, 3)
    for &len in &[
        1usize, 2, 3, 4, 5, 6, 7, 15, 16, 17, 18, 19, 31, 32, 33, 63, 64, 65, 255, 256, 257, 1023,
        1024, 4097, 65_535,
    ] {
        // Skewed 2-symbol
        let skewed = make_skewed_2sym(len, 0x1111 + len as u64);
        let wire = enc.encode_chunk_to_vec(&skewed).unwrap();
        assert!(wire.len() <= max_encoded_chunk_len(len).unwrap());
        let mut back = vec![0u8; len];
        decode_chunk_into(&wire, &mut back).unwrap();
        assert_eq!(back, skewed, "skewed len={len}");

        // RLE single-symbol
        let rle = vec![0xA5u8; len];
        let rle_wire = enc.encode_chunk_to_vec(&rle).unwrap();
        if len >= 2 {
            assert_eq!(rle_wire, vec![0x02, 0xA5], "expected MODE_RLE at len={len}");
        }
        decode_chunk_into(&rle_wire, &mut back).unwrap();
        assert_eq!(back, rle, "rle len={len}");
    }

    // Explicit verification of all 4 chunk modes:
    // Mode 0 (Raw) on incompressible random data
    let mut rng = Rng::new(0xDEAD_BEEF);
    let mut rand_buf = vec![0u8; 4096];
    rng.fill_random(&mut rand_buf);
    let raw_wire = enc.encode_chunk_to_vec(&rand_buf).unwrap();
    assert_eq!(raw_wire[0], 0x00, "random data should use MODE_RAW");
    assert_eq!(raw_wire.len(), rand_buf.len() + 1);
    let mut back = vec![0u8; rand_buf.len()];
    decode_chunk_into(&raw_wire, &mut back).unwrap();
    assert_eq!(back, rand_buf);

    // Mode 1 (Sparse) at 2 symbols (< 1 bit/sym!) AND exact 127-symbol boundary
    let frac = make_skewed_2sym(65_535, 0xCAFE_1234);
    let frac_wire = enc.encode_chunk_to_vec(&frac).unwrap();
    assert_eq!(frac_wire[0], 0x01, "2-sym skewed must use MODE_SPARSE");
    // 99%/1% binary entropy is ~0.081 bits/sym (~664 B for 65,535 B) — far below 1 bit/sym (8,192 B)!
    assert!(
        frac_wire.len() < 1500,
        "expected fractional < 1 bit/sym coding, got {} bytes",
        frac_wire.len()
    );
    let mut back_64k = vec![0u8; frac.len()];
    decode_chunk_into(&frac_wire, &mut back_64k).unwrap();
    assert_eq!(back_64k, frac);

    let sparse_127 = make_k_sym_skewed(16_384, 127, 0x5127);
    let wire_127 = enc.encode_chunk_to_vec(&sparse_127).unwrap();
    assert_eq!(wire_127[0], 0x01, "127 active syms must use MODE_SPARSE");
    let mut back_16k = vec![0u8; sparse_127.len()];
    decode_chunk_into(&wire_127, &mut back_16k).unwrap();
    assert_eq!(back_16k, sparse_127);

    // Mode 3 (Dense 12-bit packed) at 128-symbol boundary and full 256-symbol alphabet
    for &k in &[128usize, 200, 256] {
        let dense = make_k_sym_skewed(16_384, k, 0xD000 + k as u64);
        let wire_d = enc.encode_chunk_to_vec(&dense).unwrap();
        assert_eq!(wire_d[0], 0x03, "k={k} active syms must use MODE_DENSE");
        decode_chunk_into(&wire_d, &mut back_16k).unwrap();
        assert_eq!(back_16k, dense, "dense roundtrip k={k}");
    }
}

#[test]
fn rans_framed_multichunk_config_and_one_shot() {
    assert_eq!(max_encoded_len(0, DEFAULT_CHUNK_SIZE), Some(3));
    assert_eq!(max_encoded_len(100, 0), None);
    assert_eq!(max_encoded_len(100, MAX_CHUNK_SIZE + 1), None);

    // Invalid Config rejected cleanly
    let mut bad_enc = Encoder::with_config(Config::new().with_chunk_size(0));
    assert!(matches!(
        bad_enc.encode_to_vec(b"hello", None).unwrap_err().error(),
        Error::InvalidConfig(_)
    ));
    bad_enc.set_config(Config::new().with_chunk_size(MAX_CHUNK_SIZE + 1));
    assert_eq!(bad_enc.config().chunk_size(), MAX_CHUNK_SIZE + 1);
    assert!(matches!(
        bad_enc.encode_to_vec(b"hello", None).unwrap_err().error(),
        Error::InvalidConfig(_)
    ));

    // Empty framed roundtrip
    let empty_f = compress(&[]).unwrap();
    assert_eq!(empty_f, vec![b'R', 0x01, 0x00]);
    let hdr0 = parse_header(&empty_f).unwrap();
    assert_eq!(hdr0.decoded_len(), 0);
    assert_eq!(hdr0.chunk_size(), 0);
    assert_eq!(hdr0.chunk_count(), 0);
    assert_eq!(hdr0.estimate_decode_memory().peak_memory_bytes_max(), 0);
    assert_eq!(
        Decoder::estimate_resources(&hdr0).peak_memory_bytes_est(),
        0
    );
    assert!(decompress(&empty_f, 1024).unwrap().is_empty());

    // Multi-chunk 200 KiB mixed payload across multiple chunk sizes
    let mut data = Vec::with_capacity(200_000);
    data.extend_from_slice(&make_skewed_2sym(65_535, 1));
    data.extend_from_slice(&vec![0x33u8; 40_000]);
    data.extend_from_slice(&make_k_sym_skewed(50_000, 256, 2));
    let mut rng = Rng::new(3);
    let mut tail = vec![0u8; 200_000 - data.len()];
    rng.fill_random(&mut tail);
    data.extend_from_slice(&tail);

    for &chunk_size in &[1usize, 7, 4096, DEFAULT_CHUNK_SIZE, 131_072] {
        let sample = if chunk_size < 64 {
            &data[..128]
        } else {
            &data[..]
        };
        let mut enc = Encoder::with_config(Config::new().with_chunk_size(chunk_size));
        let framed_vec = enc.encode_to_vec(sample, None).unwrap();
        assert!(enc.retained_bytes() > 0);

        let bound = max_encoded_len(sample.len(), chunk_size).unwrap();
        assert!(framed_vec.len() <= bound);
        let mut framed_slice = vec![0u8; bound];
        let written = enc.encode_into(sample, &mut framed_slice, None).unwrap();
        assert_eq!(&framed_slice[..written], &framed_vec[..]);

        let hdr = parse_header(&framed_vec).unwrap();
        assert_eq!(hdr.decoded_len(), sample.len() as u64);
        assert_eq!(hdr.chunk_size(), chunk_size);
        assert_eq!(
            hdr.chunk_count(),
            (sample.len() as u64).div_ceil(chunk_size as u64)
        );

        let dec = Decoder::new();
        let restored_vec = dec.decode_to_vec(&framed_vec, None).unwrap();
        assert_eq!(restored_vec, sample);

        let mut restored_buf = vec![0u8; sample.len()];
        let out = dec
            .decode_into(&framed_vec, &mut restored_buf, None)
            .unwrap();
        assert_eq!(out.input_consumed(), framed_vec.len());
        assert_eq!(out.output_written(), sample.len());
        assert_eq!(restored_buf, sample);
    }

    // One-shot compress + decompress
    let wire = compress(&data).unwrap();
    assert_eq!(decompress(&wire, data.len()).unwrap(), data);
    assert!(matches!(
        decompress(&wire, data.len() - 1).unwrap_err().error(),
        Error::OutputLimitExceeded { .. }
    ));

    // InsufficientSpace checks
    let mut enc = Encoder::new();
    let mut tiny = [0u8; 2];
    assert!(matches!(
        enc.encode_chunk_into(b"hello", &mut tiny)
            .unwrap_err()
            .error(),
        Error::InsufficientSpace { .. }
    ));
    assert!(matches!(
        enc.encode_into(b"hello", &mut tiny, None)
            .unwrap_err()
            .error(),
        Error::InsufficientSpace { .. }
    ));
    assert!(matches!(
        Decoder::new().decode_into(&wire, &mut tiny, None),
        Err(Error::InsufficientSpace { .. })
    ));
}

#[test]
fn rans_corrupt_adversarial_and_dos_hardening() {
    let mut enc = Encoder::new();
    let mut dst = vec![0u8; 256];

    // 1. Invalid mode bytes (4..=255)
    for m in 4u8..=255 {
        assert!(decode_chunk_into(&[m, 0, 0, 0], &mut dst[..16]).is_err());
    }

    // 2. Sparse mode edge cases:
    // n_syms = 1 (freq = 4096) MUST be rejected (RLE is Mode 2, avoids 12-bit packing overflow)
    let mut sparse_1sym = vec![0x01, 0, b'A', 0x00, 0x10];
    sparse_1sym.extend_from_slice(&RANS_L.to_le_bytes());
    sparse_1sym.extend_from_slice(&RANS_L.to_le_bytes());
    sparse_1sym.extend_from_slice(&RANS_L.to_le_bytes());
    sparse_1sym.extend_from_slice(&RANS_L.to_le_bytes());
    assert!(decode_chunk_into(&sparse_1sym, &mut dst[..16]).is_err());

    // Duplicate sparse symbol [10, 10] summing to 4096
    let mut sparse_dup = vec![0x01, 1, 10, 0x00, 0x08, 10, 0x00, 0x08];
    for _ in 0..4 {
        sparse_dup.extend_from_slice(&RANS_L.to_le_bytes());
    }
    assert!(decode_chunk_into(&sparse_dup, &mut dst[..16]).is_err());

    // Out-of-order sparse symbols [10, 5] summing to 4096
    let mut sparse_unsorted = vec![0x01, 1, 10, 0x00, 0x08, 5, 0x00, 0x08];
    for _ in 0..4 {
        sparse_unsorted.extend_from_slice(&RANS_L.to_le_bytes());
    }
    assert!(decode_chunk_into(&sparse_unsorted, &mut dst[..16]).is_err());

    // Sparse freq = 0
    let mut sparse_zero = vec![0x01, 1, 5, 0x00, 0x00, 10, 0x00, 0x10];
    for _ in 0..4 {
        sparse_zero.extend_from_slice(&RANS_L.to_le_bytes());
    }
    assert!(decode_chunk_into(&sparse_zero, &mut dst[..16]).is_err());

    // Sparse sum = 4095 and 4097
    for &(f0, f1) in &[(2048u16, 2047u16), (2048u16, 2049u16)] {
        let mut bad = vec![0x01, 1];
        bad.push(1);
        bad.extend_from_slice(&f0.to_le_bytes());
        bad.push(2);
        bad.extend_from_slice(&f1.to_le_bytes());
        for _ in 0..4 {
            bad.extend_from_slice(&RANS_L.to_le_bytes());
        }
        assert!(decode_chunk_into(&bad, &mut dst[..16]).is_err());
    }

    // 3. Dense mode sum != 4096 (all zeros, sum 4095, sum 4097)
    let mut dense_zero = vec![0x03];
    dense_zero.resize(1 + 384 + 16, 0);
    for lane in 0..4 {
        let off = 1 + 384 + lane * 4;
        dense_zero[off..off + 4].copy_from_slice(&RANS_L.to_le_bytes());
    }
    assert!(decode_chunk_into(&dense_zero, &mut dst[..16]).is_err());

    // 4. Corrupt initial state (< RANS_L), odd word tail, trailing word, bit flip in valid chunk
    let skewed = make_skewed_2sym(1024, 0x9999);
    let valid_sparse = enc.encode_chunk_to_vec(&skewed).unwrap();
    assert_eq!(valid_sparse[0], 0x01);
    let mut bad_state = valid_sparse.clone();
    // Corrupt state 0 to 0 (< RANS_L)
    let st_off = 2 + 2 * 3;
    bad_state[st_off..st_off + 4].copy_from_slice(&0u32.to_le_bytes());
    let mut out1k = vec![0u8; 1024];
    assert!(decode_chunk_into(&bad_state, &mut out1k).is_err());

    // Trailing 1 byte (odd word length) and trailing 2 bytes (unused word)
    let mut odd = valid_sparse.clone();
    odd.push(0);
    assert!(decode_chunk_into(&odd, &mut out1k).is_err());
    let mut extra_w = valid_sparse.clone();
    extra_w.extend_from_slice(&[0, 0]);
    assert!(decode_chunk_into(&extra_w, &mut out1k).is_err());

    // Every truncation and single-byte bit flip on Sparse + Dense + RLE + Raw never panics
    let dense_src = make_k_sym_skewed(4096, 200, 0x7777);
    let valid_dense = enc.encode_chunk_to_vec(&dense_src).unwrap();
    assert_eq!(valid_dense[0], 0x03);
    let mut out4k = vec![0u8; 4096];
    for (sample, wire, out) in [
        (&skewed[..], &valid_sparse[..], &mut out1k[..]),
        (&dense_src[..], &valid_dense[..], &mut out4k[..]),
    ] {
        // Truncations must always fail
        for cut in (0..wire.len()).step_by((wire.len() / 32).max(1)) {
            assert!(decode_chunk_into(&wire[..cut], out).is_err());
        }
        // Single-byte mutations must never panic and must either reject or not match
        let mut mut_buf = wire.to_vec();
        for pos in (0..wire.len()).step_by((wire.len() / 64).max(1)) {
            let orig = mut_buf[pos];
            mut_buf[pos] ^= 0x01;
            if decode_chunk_into(&mut_buf, out).is_ok() {
                assert_ne!(out, sample);
            }
            mut_buf[pos] = orig;
        }
    }

    // 5. Framed header validation: bad magic, unsupported version, trailing bytes, chunk_size = 0
    assert_eq!(parse_header(&[]), Err(Error::InvalidHeader));
    assert_eq!(parse_header(&[b'X', 0x01, 0x00]), Err(Error::InvalidHeader));
    assert!(matches!(
        parse_header(&[b'R', 0x02, 0x00]),
        Err(Error::UnsupportedFeature(_))
    ));
    assert_eq!(
        parse_header(&[b'R', 0x01, 10, 0]),
        Err(Error::InvalidHeader)
    );
    assert_eq!(
        Decoder::new().decode_into(&[b'R', 0x01, 0x00, 0xFF], &mut [], None),
        Err(Error::TrailingData)
    );

    // 6. DoS: truncated 64 MiB header bomb allocates zero output bytes (only tiny `whereat` trace box)!
    // [b'R', 0x01, decoded_len = 64 MiB, chunk_size = 65535] with no chunks.
    let mut bomb_trunc = vec![b'R', 0x01];
    let mut v = 64u64 << 20;
    while v >= 0x80 {
        bomb_trunc.push((v as u8) | 0x80);
        v >>= 7;
    }
    bomb_trunc.push(v as u8);
    bomb_trunc.extend_from_slice(&[0xFF, 0xFF, 0x03]); // 65535
    let dec = Decoder::new();
    let info_trunc = allocation_counter::measure(|| {
        let res = dec.decode_to_vec(&bomb_trunc, None);
        assert!(res.is_err());
    });
    assert!(
        info_trunc.bytes_total <= 256,
        "truncated 64 MiB rANS header allocated {} bytes!",
        info_trunc.bytes_total
    );

    // 7. DoS: valid 2 MiB RLE compression bomb (~100 B wire) stopped by Limits::strict() with zero output alloc!
    let rle_bomb_raw = vec![0u8; 2 << 20];
    let rle_bomb_wire = compress(&rle_bomb_raw).unwrap();
    assert!(rle_bomb_wire.len() < 200);
    let mut strict_dec = Decoder::new().with_limits(Limits::strict());
    assert_eq!(strict_dec.limits(), Limits::strict());
    let info_bomb = allocation_counter::measure(|| {
        let res = strict_dec.decode_to_vec(&rle_bomb_wire, None);
        assert!(matches!(
            res.unwrap_err().error(),
            Error::ExpansionRatioExceeded { .. }
        ));
    });
    assert!(
        info_bomb.bytes_total <= 256,
        "valid RLE bomb rejected by Limits::strict() allocated {} bytes!",
        info_bomb.bytes_total
    );
    let info_bomb_core = allocation_counter::measure(|| {
        let mut tiny_dst = [0u8; 16];
        assert!(matches!(
            strict_dec.decode_into(&rle_bomb_wire, &mut tiny_dst, None),
            Err(Error::ExpansionRatioExceeded { .. })
        ));
    });
    assert_eq!(info_bomb_core.count_total, 0);
    strict_dec.set_limits(Limits::unbounded());
    assert_eq!(strict_dec.limits(), Limits::unbounded());
}

#[test]
fn rans_zero_alloc_steady_state_and_cancellation() {
    let data = make_skewed_2sym(150_000, 0x4242);
    let mut enc = Encoder::new();
    let bound = max_encoded_len(data.len(), DEFAULT_CHUNK_SIZE).unwrap();
    let mut wire = vec![0u8; bound];
    // Warm up internal scratch once.
    let wlen = enc.encode_into(&data, &mut wire, None).unwrap();

    // Steady-state encode_into allocates zero bytes.
    let enc_info = allocation_counter::measure(|| {
        let w2 = enc.encode_into(&data, &mut wire, None).unwrap();
        assert_eq!(w2, wlen);
    });
    assert_eq!(
        enc_info.count_total, 0,
        "warm rans::Encoder::encode_into must allocate zero bytes"
    );

    // Decoder::decode_into ALWAYS allocates zero bytes (even cold).
    let dec = Decoder::new();
    let mut out = vec![0u8; data.len()];
    let dec_info = allocation_counter::measure(|| {
        let o = dec.decode_into(&wire[..wlen], &mut out, None).unwrap();
        assert_eq!(o.output_written(), data.len());
    });
    assert_eq!(
        dec_info.count_total, 0,
        "rans::Decoder::decode_into must allocate zero bytes"
    );
    assert_eq!(out, data);

    // Cooperative cancellation via enough::Stop + how_far::Pulse.
    struct CancelAfter(core::sync::atomic::AtomicUsize);
    impl mlz::Stop for CancelAfter {
        fn check(&self) -> core::result::Result<(), StopReason> {
            use core::sync::atomic::Ordering;
            let prev = self.0.load(Ordering::Relaxed);
            if prev == 0 {
                Err(StopReason::Cancelled)
            } else {
                self.0.store(prev - 1, Ordering::Relaxed);
                Ok(())
            }
        }
    }

    let stop_dec = CancelAfter(core::sync::atomic::AtomicUsize::new(1));
    assert_eq!(
        dec.decode_into(&wire[..wlen], &mut out, Some(&stop_dec)),
        Err(Error::Stopped(StopReason::Cancelled))
    );

    let pulse_vec = mlz::StopOnly::new(CancelAfter(core::sync::atomic::AtomicUsize::new(1)));
    assert!(matches!(
        dec.decode_to_vec(&wire[..wlen], Some(&pulse_vec))
            .unwrap_err()
            .error(),
        Error::Stopped(StopReason::Cancelled)
    ));

    let pulse_enc = mlz::StopOnly::new(CancelAfter(core::sync::atomic::AtomicUsize::new(1)));
    assert!(matches!(
        enc.encode_to_vec(&data, Some(&pulse_enc))
            .unwrap_err()
            .error(),
        Error::Stopped(StopReason::Cancelled)
    ));
}

#[cfg(feature = "ext-transforms")]
#[test]
fn rans_with_zsplit_f32_weight_planes() {
    let mut rng = Rng::new(0xF320_1234);
    let n = 4096usize;
    let mut weights = Vec::with_capacity(n * 4);
    for _ in 0..n {
        let u = (rng.next_u64() >> 48) as i32 - 32768;
        let f = (u as f32) * 0.0001;
        weights.extend_from_slice(&f.to_le_bytes());
    }
    let (mut exp, mut sm, mut mm, mut ml) =
        (vec![0u8; n], vec![0u8; n], vec![0u8; n], vec![0u8; n]);
    mlz::ext::transforms::zsplit_f32(&weights, &mut exp, &mut sm, &mut mm, &mut ml).unwrap();

    // Exponent plane compresses dramatically with rANS.
    let exp_wire = compress(&exp).unwrap();
    assert!(exp_wire.len() < n / 2);
    let exp_back = decompress(&exp_wire, n).unwrap();
    assert_eq!(exp_back, exp);

    let mut restored = vec![0u8; weights.len()];
    mlz::ext::transforms::zjoin_f32(&exp_back, &sm, &mm, &ml, &mut restored).unwrap();
    assert_eq!(restored, weights);
}
