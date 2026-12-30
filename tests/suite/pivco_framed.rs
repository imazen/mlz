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

//! Comprehensive tests for `mlz::pivco` framed multi-chunk helpers (`FramedEncoder`,
//! `FramedDecoder`, `FramedConfig`, `FramedHeader`, `parse_framed_header`, `compress_framed`,
//! `decompress_framed`).

use crate::Rng;
use mlz::pivco::{
    DEFAULT_FRAMED_CHUNK_SIZE, FramedConfig, FramedDecoder, FramedEncoder, MAX_BLOCK_SIZE,
    compress_framed, decompress_framed, max_framed_encoded_len, parse_framed_header,
};
use mlz::{Error, Limits, StopReason};

fn make_exponent_plane(n: usize, seed: u64) -> Vec<u8> {
    let mut rng = Rng::new(seed);
    let mut out = Vec::with_capacity(n);
    for _ in 0..n {
        let u = (rng.next_u64() >> 48) as u16;
        let exp = if u < 24_000 {
            124
        } else if u < 44_000 {
            123
        } else if u < 54_000 {
            125
        } else if u < 60_000 {
            122
        } else if u < 63_500 {
            121
        } else if u < 65_000 {
            126
        } else {
            120u8.wrapping_add((u & 15) as u8)
        };
        out.push(exp);
    }
    out
}

#[test]
fn pivco_framed_roundtrip_modes_shaping_and_table_reuse() {
    assert_eq!(DEFAULT_FRAMED_CHUNK_SIZE, MAX_BLOCK_SIZE);
    assert_eq!(max_framed_encoded_len(0, MAX_BLOCK_SIZE), Some(3));
    assert_eq!(max_framed_encoded_len(100, 0), None);
    assert_eq!(max_framed_encoded_len(100, MAX_BLOCK_SIZE + 1), None);

    // Invalid config rejected cleanly.
    let mut bad_enc = FramedEncoder::with_config(FramedConfig::new().with_chunk_size(0));
    assert!(matches!(
        bad_enc.encode_to_vec(b"hello", None).unwrap_err().error(),
        Error::InvalidConfig(_)
    ));
    bad_enc.set_config(FramedConfig::new().with_chunk_size(MAX_BLOCK_SIZE + 1));
    assert_eq!(bad_enc.config().chunk_size(), MAX_BLOCK_SIZE + 1);
    assert!(matches!(
        bad_enc.encode_to_vec(b"hello", None).unwrap_err().error(),
        Error::InvalidConfig(_)
    ));

    // Empty roundtrip.
    let empty_wire = compress_framed(&[]).unwrap();
    assert_eq!(empty_wire, vec![b'P', 0x01, 0x00]);
    let hdr0 = parse_framed_header(&empty_wire).unwrap();
    assert_eq!(hdr0.decoded_len(), 0);
    assert_eq!(hdr0.chunk_size(), 0);
    assert_eq!(hdr0.chunk_count(), 0);
    assert_eq!(hdr0.estimate_decode_memory().peak_memory_bytes_max(), 0);
    assert_eq!(
        FramedDecoder::estimate_resources(&hdr0).peak_memory_bytes_est(),
        0
    );
    assert!(decompress_framed(&empty_wire, 1024).unwrap().is_empty());

    // Stationary 260 KiB exponent plane (4 chunks) -> table reuse must shrink output vs no-reuse!
    let exp_plane = make_exponent_plane(260_000, 0x1234_5678);
    let cfg_reuse = FramedConfig::new()
        .with_shape_tables(true)
        .with_reuse_tables(true);
    let cfg_noreuse = FramedConfig::new()
        .with_shape_tables(true)
        .with_reuse_tables(false);
    assert!(cfg_reuse.shape_tables());
    assert!(cfg_reuse.reuse_tables());
    assert!(!cfg_noreuse.reuse_tables());

    let mut enc_reuse = FramedEncoder::with_config(cfg_reuse);
    let mut enc_noreuse = FramedEncoder::with_config(cfg_noreuse);
    let wire_reuse = enc_reuse.encode_to_vec(&exp_plane, None).unwrap();
    let wire_noreuse = enc_noreuse.encode_to_vec(&exp_plane, None).unwrap();
    assert!(
        wire_reuse.len() < wire_noreuse.len(),
        "expected table reuse ({}) to beat rebuilding every chunk ({})",
        wire_reuse.len(),
        wire_noreuse.len()
    );
    assert!(enc_reuse.retained_bytes() > 0);

    let mut dec = FramedDecoder::new();
    let hdr = parse_framed_header(&wire_reuse).unwrap();
    assert_eq!(hdr.decoded_len(), exp_plane.len() as u64);
    assert_eq!(hdr.chunk_size(), MAX_BLOCK_SIZE);
    assert_eq!(hdr.chunk_count(), 4);
    assert!(hdr.estimate_decode_memory().peak_memory_bytes_max() > 0);

    assert_eq!(dec.decode_to_vec(&wire_reuse, None).unwrap(), exp_plane);
    assert_eq!(dec.decode_to_vec(&wire_noreuse, None).unwrap(), exp_plane);
    assert!(dec.retained_bytes() > 0);

    // Mixed multi-chunk payload exercising ALL 4 tags: NEW_TABLE, REUSE_TABLE, RLE, RAW!
    let mut mixed = Vec::with_capacity(220_000);
    mixed.extend_from_slice(&make_exponent_plane(65_535, 0xAA01));
    mixed.extend_from_slice(&make_exponent_plane(65_535, 0xAA02));
    mixed.extend_from_slice(&vec![0x77u8; 65_535]); // RLE chunk -> 2 bytes!
    let mut rng = Rng::new(0xBEEF);
    let mut rand_tail = vec![0u8; 23_395];
    rng.fill_random(&mut rand_tail); // Incompressible -> RAW bypass!
    mixed.extend_from_slice(&rand_tail);

    for &chunk_size in &[1usize, 16, 4096, MAX_BLOCK_SIZE] {
        let sample = if chunk_size < 64 {
            &mixed[..128]
        } else {
            &mixed[..]
        };
        let mut enc = FramedEncoder::with_config(
            FramedConfig::new()
                .with_chunk_size(chunk_size)
                .with_shape_tables(chunk_size >= 4096),
        );
        let wire_v = enc.encode_to_vec(sample, None).unwrap();
        let bound = max_framed_encoded_len(sample.len(), chunk_size).unwrap();
        assert!(wire_v.len() <= bound);
        let mut wire_s = vec![0u8; bound];
        let written = enc.encode_into(sample, &mut wire_s, None).unwrap();
        assert_eq!(&wire_s[..written], &wire_v[..]);

        let mut out_s = vec![0u8; sample.len()];
        let outcome = dec.decode_into(&wire_v, &mut out_s, None).unwrap();
        assert_eq!(outcome.input_consumed(), wire_v.len());
        assert_eq!(outcome.output_written(), sample.len());
        assert_eq!(out_s, sample, "chunk_size={chunk_size}");
    }

    // One-shot compress_framed / decompress_framed + output limit enforcement.
    let one_shot = compress_framed(&mixed).unwrap();
    assert_eq!(decompress_framed(&one_shot, mixed.len()).unwrap(), mixed);
    assert!(matches!(
        decompress_framed(&one_shot, mixed.len() - 1)
            .unwrap_err()
            .error(),
        Error::OutputLimitExceeded { .. }
    ));

    // InsufficientSpace checks on encode_into / decode_into.
    let mut tiny = [0u8; 2];
    assert!(matches!(
        FramedEncoder::new()
            .encode_into(b"hello", &mut tiny, None)
            .unwrap_err()
            .error(),
        Error::InsufficientSpace { .. }
    ));
    assert!(matches!(
        dec.decode_into(&one_shot, &mut tiny, None)
            .unwrap_err()
            .error(),
        Error::InsufficientSpace { .. }
    ));
}

#[test]
fn pivco_framed_corrupt_cross_frame_isolation_and_dos() {
    // 1. Header validation: bad magic, unsupported version, trailing bytes, chunk_size = 0 / > 65535.
    assert_eq!(parse_framed_header(&[]), Err(Error::InvalidHeader));
    assert_eq!(
        parse_framed_header(&[b'X', 0x01, 0x00]),
        Err(Error::InvalidHeader)
    );
    assert!(matches!(
        parse_framed_header(&[b'P', 0x02, 0x00]),
        Err(Error::UnsupportedFeature(_))
    ));
    assert_eq!(
        parse_framed_header(&[b'P', 0x01, 10, 0]),
        Err(Error::InvalidHeader)
    );
    // chunk_size = 65536 (varint: 0x80 0x80 0x04) must fail (> MAX_BLOCK_SIZE).
    assert_eq!(
        parse_framed_header(&[b'P', 0x01, 10, 0x80, 0x80, 0x04]),
        Err(Error::InvalidHeader)
    );

    let mut dec = FramedDecoder::new();
    assert!(matches!(
        dec.decode_into(&[b'P', 0x01, 0x00, 0xFF], &mut [], None)
            .unwrap_err()
            .error(),
        Error::TrailingData
    ));

    // 2. Cross-frame isolation: decode a valid PivCo frame so `dec.table` is populated, then
    // feed a corrupt frame whose VERY FIRST chunk uses TAG_REUSE_TABLE (0x02). It MUST fail!
    let valid_src = make_exponent_plane(4096, 0x5555);
    let valid_wire = compress_framed(&valid_src).unwrap();
    assert_eq!(dec.decode_to_vec(&valid_wire, None).unwrap(), valid_src);

    // Crafted frame: [b'P', 0x01, decoded_len=16, chunk_size=16, wire_len=4, TAG_REUSE_TABLE=0x02, 0, 0, 0]
    let bad_reuse = [b'P', 0x01, 16, 16, 4, 0x02, 0x00, 0x00, 0x00];
    assert!(matches!(
        dec.decode_to_vec(&bad_reuse, None).unwrap_err().error(),
        Error::CorruptData(_)
    ));
    let mut dst16 = [0u8; 16];
    assert!(matches!(
        dec.decode_into(&bad_reuse, &mut dst16, None)
            .unwrap_err()
            .error(),
        Error::CorruptData(_)
    ));

    // 3. Truncation and single-byte bit-flip fuzzing never panics.
    let mut out = vec![0u8; valid_src.len()];
    for cut in (0..valid_wire.len()).step_by((valid_wire.len() / 32).max(1)) {
        assert!(dec.decode_into(&valid_wire[..cut], &mut out, None).is_err());
    }
    let mut mutated = valid_wire.clone();
    for pos in (0..valid_wire.len()).step_by((valid_wire.len() / 64).max(1)) {
        let orig = mutated[pos];
        mutated[pos] ^= 0x01;
        let _ = dec.decode_into(&mutated, &mut out, None);
        mutated[pos] = orig;
    }

    // 4. DoS: truncated 64 MiB header bomb allocates zero output/decoder bytes (only tiny `whereat` box).
    let mut bomb_trunc = vec![b'P', 0x01];
    let mut v = 64u64 << 20;
    while v >= 0x80 {
        bomb_trunc.push((v as u8) | 0x80);
        v >>= 7;
    }
    bomb_trunc.push(v as u8);
    bomb_trunc.extend_from_slice(&[0xFF, 0xFF, 0x03]); // 65535
    let mut fresh_dec = FramedDecoder::new();
    let info_trunc = allocation_counter::measure(|| {
        assert!(fresh_dec.decode_to_vec(&bomb_trunc, None).is_err());
    });
    assert!(
        info_trunc.bytes_total <= 256,
        "truncated 64 MiB PivCo header allocated {} bytes!",
        info_trunc.bytes_total
    );

    // 5. DoS: valid 2 MiB RLE compression bomb (~100 B wire) stopped by Limits::strict() with zero output alloc!
    let rle_bomb_raw = vec![0u8; 2 << 20];
    let rle_bomb_wire = compress_framed(&rle_bomb_raw).unwrap();
    assert!(
        rle_bomb_wire.len() < 200,
        "expected tiny framed RLE stream, got {} B",
        rle_bomb_wire.len()
    );
    let mut strict_dec = FramedDecoder::new().with_limits(Limits::strict());
    assert_eq!(strict_dec.limits(), Limits::strict());
    let info_bomb = allocation_counter::measure(|| {
        let err = strict_dec.decode_to_vec(&rle_bomb_wire, None).unwrap_err();
        assert!(matches!(err.error(), Error::ExpansionRatioExceeded { .. }));
    });
    assert!(
        info_bomb.bytes_total <= 256,
        "valid PivCo RLE bomb rejected by Limits::strict() allocated {} bytes!",
        info_bomb.bytes_total
    );
    strict_dec.set_limits(Limits::unbounded());
    assert_eq!(strict_dec.limits(), Limits::unbounded());
}

#[test]
fn pivco_framed_zero_alloc_steady_state_and_cancellation() {
    let data = make_exponent_plane(160_000, 0x7777);
    let mut enc = FramedEncoder::with_config(FramedConfig::new().with_shape_tables(true));
    let bound = max_framed_encoded_len(data.len(), DEFAULT_FRAMED_CHUNK_SIZE).unwrap();
    let mut wire = vec![0u8; bound];

    // Warm encoder once.
    let wlen = enc.encode_into(&data, &mut wire, None).unwrap();
    let enc_info = allocation_counter::measure(|| {
        let w2 = enc.encode_into(&data, &mut wire, None).unwrap();
        assert_eq!(w2, wlen);
    });
    assert_eq!(
        enc_info.count_total, 0,
        "warm pivco::FramedEncoder::encode_into must allocate zero bytes"
    );

    // Warm decoder once.
    let mut dec = FramedDecoder::new();
    let mut out = vec![0u8; data.len()];
    dec.decode_into(&wire[..wlen], &mut out, None).unwrap();
    assert_eq!(out, data);

    let dec_info = allocation_counter::measure(|| {
        let o = dec.decode_into(&wire[..wlen], &mut out, None).unwrap();
        assert_eq!(o.output_written(), data.len());
    });
    assert_eq!(
        dec_info.count_total, 0,
        "warm pivco::FramedDecoder::decode_into must allocate zero bytes"
    );

    // Cooperative cancellation via how_far::Pulse.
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

    let p_enc = mlz::StopOnly::new(CancelAfter(core::sync::atomic::AtomicUsize::new(1)));
    assert!(matches!(
        enc.encode_to_vec(&data, Some(&p_enc)).unwrap_err().error(),
        Error::Stopped(StopReason::Cancelled)
    ));

    let p_dec = mlz::StopOnly::new(CancelAfter(core::sync::atomic::AtomicUsize::new(1)));
    assert!(matches!(
        dec.decode_into(&wire[..wlen], &mut out, Some(&p_dec))
            .unwrap_err()
            .error(),
        Error::Stopped(StopReason::Cancelled)
    ));
}
