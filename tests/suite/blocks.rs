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

//! MinLZ v1.1 Classic, SIMD, Literal, and standalone PivCo block roundtrip & edge-case tests.

use crate::Rng;
use mlz::{
    BlockDecoder, BlockEncoder, BlockFormat, ClassicDecoder, Error, Level, Limits, MAX_BLOCK_SIZE,
    SimdBlockDecoder, SimdOptions, compress_block, decoded_block_len, decompress_block,
    max_encoded_block_len, parse_block_header, pivco,
};

fn all_levels() -> Vec<Level> {
    let mut v = vec![
        Level::SuperFast,
        Level::Uncompressed,
        Level::Fastest,
        Level::Balanced,
        Level::Smallest,
        Level::SuperFastSimd,
        Level::FastestSimd,
        Level::BalancedSimd,
        Level::SmallestSimd,
    ];
    #[cfg(feature = "encode-ultra")]
    {
        v.push(Level::Ultra);
        v.push(Level::UltraSimd);
    }
    v
}

#[test]
fn block_roundtrip_all_levels_and_sizes() {
    let sizes = [
        0usize, 1, 2, 7, 15, 16, 17, 63, 64, 65, 127, 128, 129, 255, 256, 1024, 4096, 65_535,
        65_536, 131_072, 300_000,
    ];
    let mut dec = BlockDecoder::new();
    let mut simd_dec = SimdBlockDecoder::new();
    let classic_dec = ClassicDecoder::new();

    for level in all_levels() {
        let mut enc = BlockEncoder::new(level);
        for &sz in &sizes {
            let src = Rng::make_structured(sz, 0x1234_5678 ^ sz as u64);
            let comp = enc.encode_to_vec(&src, None).unwrap();
            let hdr = parse_block_header(&comp).unwrap();
            assert_eq!(hdr.decoded_len(), sz, "level={level:?} sz={sz}");
            assert_eq!(decoded_block_len(&comp).unwrap(), sz);
            assert!(
                comp.len() <= max_encoded_block_len(sz).unwrap(),
                "exceeded max_encoded_block_len for sz={sz}"
            );

            // Unified decoder
            let got = dec.decode_to_vec(&comp, None).unwrap();
            assert_eq!(got, src, "BlockDecoder mismatch level={level:?} sz={sz}");

            // Reuse vec path
            let mut reused = vec![0xAA; 17];
            dec.decode_reuse_vec(&comp, &mut reused, None).unwrap();
            assert_eq!(
                reused, src,
                "decode_reuse_vec mismatch level={level:?} sz={sz}"
            );

            // Dedicated decoder matching format
            let mut dst = vec![0x55u8; sz];
            match hdr.format() {
                BlockFormat::Literal => {
                    let o1 = classic_dec.decode_into(&comp, &mut dst, None).unwrap();
                    assert_eq!(o1.output_written(), sz);
                    assert_eq!(dst, src);
                    dst.fill(0x55);
                    let o2 = simd_dec.decode_into(&comp, &mut dst, None).unwrap();
                    assert_eq!(o2.output_written(), sz);
                    assert_eq!(dst, src);
                }
                BlockFormat::Classic => {
                    let o = classic_dec.decode_into(&comp, &mut dst, None).unwrap();
                    assert_eq!(o.output_written(), sz);
                    assert_eq!(dst, src);
                    let err = simd_dec.decode_into(&comp, &mut dst, None).unwrap_err();
                    assert_eq!(
                        *err.error(),
                        Error::UnsupportedBlockFormat(BlockFormat::Classic)
                    );
                }
                BlockFormat::Simd => {
                    let o = simd_dec.decode_into(&comp, &mut dst, None).unwrap();
                    assert_eq!(o.output_written(), sz);
                    assert_eq!(dst, src);
                    let err = classic_dec.decode_into(&comp, &mut dst, None).unwrap_err();
                    assert_eq!(err, Error::UnsupportedBlockFormat(BlockFormat::Simd));
                }
                _ => unreachable!(),
            }
        }
    }
}

#[test]
fn periodic_short_offsets_and_incompressible() {
    let mut dec = BlockDecoder::new();
    // Test every short repeat period 1..=64 (exercises SIMD pattern permutation tables!)
    for period in 1..=64usize {
        let mut src = Vec::with_capacity(8192);
        for i in 0..8192 {
            src.push(((i % period) as u8).wrapping_mul(17).wrapping_add(3));
        }
        for level in all_levels() {
            let comp = compress_block(&src, level).unwrap();
            let got = dec.decode_to_vec(&comp, None).unwrap();
            assert_eq!(got, src, "period={period} level={level:?}");
        }
    }

    // Incompressible random data -> literal block fallback
    let mut rng = Rng::new(0xDEAD_BEEF);
    let mut random = vec![0u8; 65_536];
    rng.fill_random(&mut random);
    for level in all_levels() {
        let comp = compress_block(&random, level).unwrap();
        let hdr = parse_block_header(&comp).unwrap();
        assert_eq!(hdr.format(), BlockFormat::Literal);
        let got = decompress_block(&comp, random.len()).unwrap();
        assert_eq!(got, random);
    }
}

#[test]
fn simd_options_and_delta_literals() {
    // Smooth byte ramp / numeric gradient triggers delta literals in SIMD encoder!
    let mut grad = Vec::with_capacity(65_536);
    for i in 0..65_536usize {
        grad.push(((i * 3 + (i >> 8)) & 0xFF) as u8);
    }

    let option_sets = [
        SimdOptions::new(),
        SimdOptions::new().with_delta_literals(true),
        SimdOptions::new().with_small_chunks(true),
        SimdOptions::new().with_tight_chunk_limit(true),
        SimdOptions::new().with_literals_only(true),
        SimdOptions::new().with_op_cost(0).unwrap(),
        SimdOptions::new().with_op_cost(2).unwrap(),
        SimdOptions::new().with_op_cost(4).unwrap(),
    ];

    let mut dec = SimdBlockDecoder::new();
    for &opts in &option_sets {
        for &level in &[
            Level::SuperFastSimd,
            Level::FastestSimd,
            Level::BalancedSimd,
            Level::SmallestSimd,
        ] {
            let mut enc = BlockEncoder::new(level).with_simd_options(opts);
            let comp = enc.encode_to_vec(&grad, None).unwrap();
            let got = dec.decode_to_vec(&comp, None).unwrap();
            assert_eq!(got, grad, "opts={opts:?} level={level:?}");
        }
    }

    // All numeric Go v1.3.3 levels (-1..=9) round-trip through Level::from_numeric / numeric.
    for n in -1..=9 {
        let lvl = Level::from_numeric(n).unwrap();
        assert_eq!(lvl.numeric(), n);
    }
    assert!(Level::from_numeric(-2).is_none());
    assert!(Level::from_numeric(10).is_none());

    // Invalid op_cost (> 4) is rejected cleanly.
    let err = SimdOptions::new().with_op_cost(5).unwrap_err();
    assert!(matches!(*err.error(), Error::InvalidConfig(_)));
}

#[test]
fn pivco_standalone_roundtrip_and_shaper() {
    let mut enc = pivco::Encoder::new();
    let mut dec = pivco::Decoder::new();
    let mut shaper = pivco::Shaper::try_new().unwrap();

    let mut inputs: Vec<Vec<u8>> = vec![
        vec![42u8; 1],
        vec![42u8; 17],
        vec![42u8; 1024],
        (0..256).map(|i| (i & 1) as u8).collect(),
        Rng::make_structured(500, 0x1111),
        Rng::make_structured(4096, 0x2222),
        Rng::make_structured(65_535, 0x3333),
    ];
    let mut rng = Rng::new(0x4444);
    let mut skewed = vec![0u8; 16_384];
    for b in &mut skewed {
        let r = (rng.next_u64() >> 48) as usize;
        *b = if r < 30_000 {
            0
        } else if r < 50_000 {
            1
        } else {
            (r % 256) as u8
        };
    }
    inputs.push(skewed);

    for src in &inputs {
        let mut hist = [0u64; 256];
        for &b in src {
            hist[usize::from(b)] += 1;
        }
        // Standard Huffman lengths
        let mut lens = [0u8; 256];
        pivco::build_lengths(&hist, &mut lens);
        let tab = pivco::Table::from_lengths(&lens).unwrap();
        let encoded = enc.encode_to_vec(src, &tab, None).unwrap();
        let mut out = vec![0u8; src.len()];
        dec.decode_into(&encoded, &mut out, &tab, None).unwrap();
        assert_eq!(out, *src, "pivco huffman mismatch len={}", src.len());

        // Shaper optimal lengths (reshapes existing Huffman lengths in-place)
        let n_sym = hist.iter().filter(|&&c| c > 0).count();
        if n_sym >= 2 {
            let mut shaped = lens;
            let _ = shaper.shape(&hist, &mut shaped);
            let stab = pivco::Table::from_lengths(&shaped).unwrap();
            let senc = enc.encode_to_vec(src, &stab, None).unwrap();
            let mut sout = vec![0u8; src.len()];
            dec.decode_into(&senc, &mut sout, &stab, None).unwrap();
            assert_eq!(sout, *src, "pivco shaped mismatch len={}", src.len());
        }
    }
}

#[test]
fn block_encode_into_and_limit_checks() {
    let src = Rng::make_structured(32_768, 0x7777);
    let mut enc = BlockEncoder::new(Level::FastestSimd);
    let mut small = vec![0u8; 16];
    let err = enc.encode_into(&src, &mut small, None).unwrap_err();
    assert!(matches!(*err.error(), Error::InsufficientSpace { .. }));

    let mut dst = vec![0u8; max_encoded_block_len(src.len()).unwrap()];
    let n = enc.encode_into(&src, &mut dst, None).unwrap();
    let restored = decompress_block(&dst[..n], src.len()).unwrap();
    assert_eq!(restored, src);

    // Output size limit rejected before decode
    let err = decompress_block(&dst[..n], src.len() - 1).unwrap_err();
    assert!(matches!(*err.error(), Error::OutputLimitExceeded { .. }));

    // Block size > MAX_BLOCK_SIZE rejected on encode
    let mut big_check = BlockDecoder::new().with_limits(Limits::new().with_max_block_size(4096));
    let err = big_check.decode_to_vec(&dst[..n], None).unwrap_err();
    assert!(matches!(*err.error(), Error::BlockSizeLimitExceeded { .. }));
    assert!(max_encoded_block_len(MAX_BLOCK_SIZE + 1).is_none());

    // Standalone pivco::Encoder::encode_into must return InsufficientSpace (never panic)
    // on undersized buffers and return the exact bytes written on oversized buffers.
    let mut hist = [0u64; 256];
    for &b in &src {
        hist[usize::from(b)] += 1;
    }
    let mut lens = [0u8; 256];
    mlz::pivco::build_lengths(&hist, &mut lens);
    let tbl = mlz::pivco::Table::from_lengths(&lens).unwrap();
    let mut penc = mlz::pivco::Encoder::new();
    let mut empty = [];
    let err = penc.encode_into(&src, &tbl, &mut empty, None).unwrap_err();
    assert!(matches!(*err.error(), Error::InsufficientSpace { .. }));
    let mut pbuf = vec![0u8; src.len() + 256];
    let pn = penc.encode_into(&src, &tbl, &mut pbuf, None).unwrap();
    let mut pdst = vec![0u8; src.len()];
    mlz::pivco::Decoder::new()
        .decode_into(&pbuf[..pn], &mut pdst, &tbl, None)
        .unwrap();
    assert_eq!(pdst, src);
}

#[test]
fn best_tables_epoch_matches_fresh_encoder_and_tracks_retained_bytes() {
    let mut dec = BlockDecoder::new();
    let mut simd_dec = SimdBlockDecoder::new();
    assert_eq!(dec.retained_bytes(), 0);
    assert_eq!(simd_dec.retained_bytes(), 0);

    const OPTS: SimdOptions = SimdOptions::new()
        .with_shape_tables(true)
        .with_op_cost_clamped(2)
        .with_tight_chunk_limit(true);

    for level in [Level::Smallest, Level::SmallestSimd] {
        let mut reused_enc = BlockEncoder::new(level).with_simd_options(OPTS);
        assert_eq!(reused_enc.retained_bytes(), 0);

        for i in 0..8u64 {
            // Include repeated prefix at index 0 so index-0 matching matches fresh zeroed tables.
            let mut src = Rng::make_structured(40_000 + (i as usize) * 1337, 0xCAFE_0000 ^ i);
            let pfx = [
                src[0], src[1], src[2], src[3], src[4], src[5], src[6], src[7],
            ];
            let mid = src.len() / 2;
            src[mid..mid + 8].copy_from_slice(&pfx);

            let reused_out = reused_enc.encode_to_vec(&src, None).unwrap();
            let mut fresh_enc = BlockEncoder::new(level).with_simd_options(OPTS);
            let fresh_out = fresh_enc.encode_to_vec(&src, None).unwrap();
            assert_eq!(
                reused_out, fresh_out,
                "BestTables epoch diverged from fresh encoder on level={level:?} iter={i}"
            );

            let mut out = Vec::new();
            dec.decode_reuse_vec(&reused_out, &mut out, None).unwrap();
            assert_eq!(out, src);
            if level == Level::SmallestSimd {
                simd_dec
                    .decode_reuse_vec(&reused_out, &mut out, None)
                    .unwrap();
                assert_eq!(out, src);
            }
        }
        assert!(reused_enc.retained_bytes() >= (1 << 20) * 8);
    }
    assert!(dec.retained_bytes() > 0);
    assert!(simd_dec.retained_bytes() > 0);
}
