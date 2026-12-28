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

//! Compression-bomb, memory-amplification, DoS, and corrupt-input hardening tests.

use crate::Rng;
use mlz::{
    BlockDecoder, BlockEncoder, ClassicDecoder, Error, Level, Limits, MAX_BLOCK_SIZE,
    SimdBlockDecoder, compress_block,
};

fn put_uvarint(dst: &mut Vec<u8>, mut v: u64) {
    while v >= 0x80 {
        dst.push((v as u8) | 0x80);
        v >>= 7;
    }
    dst.push(v as u8);
}

#[test]
fn simd_8mib_header_bomb_allocates_zero_bytes() {
    // Craft a ~10-byte corrupt MinLZ v1.1 SIMD block declaring 8 MiB uncompressed output!
    // Block header: indicator 0x00, uvarint((1 << 24) | 8_388_608), flags = 0x05, junk body.
    let mut bomb = vec![0x00];
    put_uvarint(&mut bomb, (1u64 << 24) | (MAX_BLOCK_SIZE as u64));
    bomb.push(0x05);
    bomb.extend_from_slice(&[0xFF, 0xFF, 0x00, 0x01, 0x02]);

    let mut dec = BlockDecoder::new();
    let mut sdec = SimdBlockDecoder::new();

    // Measure allocations on BOTH decoders — prescan MUST reject without allocating
    // the 8 MiB output or any scratch buffers (only `whereat::At<Error>`'s tiny trace box)!
    let info1 = allocation_counter::measure(|| {
        let err = dec.decode_to_vec(&bomb, None).unwrap_err();
        assert!(matches!(*err.error(), Error::CorruptData(_)));
    });
    assert!(
        info1.bytes_total <= 256,
        "BlockDecoder allocated {} bytes on corrupt 8 MiB SIMD bomb!",
        info1.bytes_total
    );

    let info2 = allocation_counter::measure(|| {
        let err = sdec.decode_to_vec(&bomb, None).unwrap_err();
        assert!(matches!(*err.error(), Error::CorruptData(_)));
    });
    assert!(
        info2.bytes_total <= 256,
        "SimdBlockDecoder allocated {} bytes on corrupt 8 MiB SIMD bomb!",
        info2.bytes_total
    );

    // Core-only `parse_block_header` allocates strictly 0 bytes!
    let info3 = allocation_counter::measure(|| {
        let hdr = mlz::parse_block_header(&bomb).unwrap();
        assert_eq!(hdr.decoded_len(), MAX_BLOCK_SIZE);
    });
    assert_eq!(info3.bytes_total, 0);
}

#[test]
fn valid_rle_compression_bomb_stopped_by_limits_with_zero_alloc() {
    // Real valid 2 MiB all-zero Classic block compresses down to ~300 bytes (~7000x ratio!).
    let zeros = vec![0u8; 2 * 1024 * 1024];
    let bomb = compress_block(&zeros, Level::Fastest).unwrap();
    assert!(
        bomb.len() < 4096,
        "expected tiny RLE block, got {}",
        bomb.len()
    );

    // Strict limits (100x expansion ratio cap) MUST reject without allocating output!
    let mut strict_dec = BlockDecoder::new().with_limits(Limits::strict());
    let info = allocation_counter::measure(|| {
        let err = strict_dec.decode_to_vec(&bomb, None).unwrap_err();
        assert!(matches!(*err.error(), Error::ExpansionRatioExceeded { .. }));
    });
    assert!(
        info.bytes_total <= 256,
        "allocated {} bytes on RLE bomb",
        info.bytes_total
    );

    // Output size limit also rejects without allocating output!
    let mut cap_dec = BlockDecoder::new().with_max_output_size(Some(64 * 1024));
    let info2 = allocation_counter::measure(|| {
        let err = cap_dec.decode_to_vec(&bomb, None).unwrap_err();
        assert!(matches!(*err.error(), Error::OutputLimitExceeded { .. }));
    });
    assert!(info2.bytes_total <= 256);

    // ClassicDecoder::decode_into rejects with strictly 0 bytes allocated!
    let strict_classic = ClassicDecoder::new().with_limits(Limits::strict());
    let mut tiny = [0u8; 16];
    let info3 = allocation_counter::measure(|| {
        let err = strict_classic
            .decode_into(&bomb, &mut tiny, None)
            .unwrap_err();
        assert!(matches!(err, Error::ExpansionRatioExceeded { .. }));
    });
    assert_eq!(info3.bytes_total, 0);
}

#[cfg(feature = "stream")]
#[test]
fn stream_skippable_and_empty_eof_flood_rejected() {
    use mlz::stream::StreamDecoder;

    // 1. Padding flood: 4200 `0xfe` padding chunks exceeds default 4096 chunk cap!
    let mut flood = b"\xff\x06\x00\x00MinLz\x06".to_vec();
    for _ in 0..4200 {
        flood.extend_from_slice(&[0xfe, 0x00, 0x00, 0x00]);
    }
    flood.extend_from_slice(&[0x20, 0x00, 0x00, 0x00]);

    let mut dec = StreamDecoder::new();
    let err = dec.decode_to_vec(&flood, None).unwrap_err();
    assert_eq!(*err.error(), Error::SkippableLimitExceeded);

    // Strict preset rejects even 300 padding chunks!
    let mut small_flood = b"\xff\x06\x00\x00MinLz\x06".to_vec();
    for _ in 0..300 {
        small_flood.extend_from_slice(&[0xfe, 0x00, 0x00, 0x00]);
    }
    small_flood.extend_from_slice(&[0x20, 0x00, 0x00, 0x00]);
    let mut strict_stream = StreamDecoder::new().with_limits(Limits::strict());
    let err = strict_stream.decode_to_vec(&small_flood, None).unwrap_err();
    assert_eq!(*err.error(), Error::SkippableLimitExceeded);

    // 2. Empty EOF flood: 70 consecutive `0x20` EOF chunks exceeds default 64 empty-stream cap!
    let mut eof_flood = Vec::new();
    for _ in 0..70 {
        eof_flood.extend_from_slice(&[0x20, 0x00, 0x00, 0x00]);
    }
    let err = dec.decode_to_vec(&eof_flood, None).unwrap_err();
    assert_eq!(*err.error(), Error::SkippableLimitExceeded);

    // 3. Single giant skippable chunk exceeding custom 1 KiB skippable byte cap!
    let mut big_skip = b"\xff\x06\x00\x00MinLz\x06".to_vec();
    big_skip.extend_from_slice(&[0x80, 0x00, 0x08, 0x00]); // 2048-byte user skippable chunk
    big_skip.extend(core::iter::repeat_n(0u8, 2048));
    big_skip.extend_from_slice(&[0x20, 0x00, 0x00, 0x00]);
    let mut tight =
        StreamDecoder::new().with_limits(Limits::stream_default().with_max_skippable_bytes(1024));
    let err = tight.decode_to_vec(&big_skip, None).unwrap_err();
    assert_eq!(*err.error(), Error::SkippableLimitExceeded);
}

#[test]
fn corrupt_mutations_never_panic() {
    let sample = Rng::make_structured(16_384, 0xFACE_B00C);
    let classic_wire = BlockEncoder::new(Level::Fastest)
        .encode_to_vec(&sample, None)
        .unwrap();
    let simd_wire = BlockEncoder::new(Level::SmallestSimd)
        .encode_to_vec(&sample, None)
        .unwrap();

    let mut dec = BlockDecoder::new().with_max_output_size(Some(256 * 1024));
    let classic_dec = ClassicDecoder::new().with_max_output_size(Some(256 * 1024));
    let mut scratch = vec![0u8; 256 * 1024];

    // Systematic truncations & bit-flips on real Classic and SIMD blocks
    for wire in [&classic_wire, &simd_wire] {
        for cut in (0..wire.len()).step_by(wire.len() / 37 + 1) {
            let _ = dec.decode_to_vec(&wire[..cut], None);
            let _ = classic_dec.decode_into(&wire[..cut], &mut scratch, None);
        }
        let mut rng = Rng::new(0x1337);
        for _ in 0..200 {
            let mut mutated = wire.clone();
            let pos = (rng.next_u64() as usize) % mutated.len();
            mutated[pos] ^= (rng.next_u64() as u8) | 1;
            let _ = dec.decode_to_vec(&mutated, None);
        }
    }

    // Pure random garbage inputs
    let mut rng = Rng::new(0x9876_5432);
    for len in 0..128 {
        let mut junk = vec![0u8; len];
        rng.fill_random(&mut junk);
        let _ = dec.decode_to_vec(&junk, None);
        #[cfg(feature = "stream")]
        {
            let mut sdec = mlz::stream::StreamDecoder::new().with_max_output_size(Some(65_536));
            let _ = sdec.decode_to_vec(&junk, None);
        }
        #[cfg(feature = "ext-rans-flat")]
        {
            let mut flat = mlz::ext::rans::FlatRans16::new()
                .with_limits(Limits::new().with_max_output_size(Some(65_536)));
            let _ = flat.decode_block_into(&junk, &mut scratch[..len], None);
            let _ = flat.decode_framed(&junk, None);
        }
        #[cfg(feature = "ext-rans-simd")]
        {
            let mut sr = mlz::ext::rans::SimdRans16::new()
                .with_limits(Limits::new().with_max_output_size(Some(65_536)));
            let _ = sr.decode_block_into(&junk, &mut scratch[..len], None);
            let _ = sr.decode_framed(&junk, None);
        }
    }
}
