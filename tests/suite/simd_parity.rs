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

//! Cross-tier SIMD bit-identity tests using `archmage::testing::for_each_token_permutation`.

use crate::Rng;
use mlz::{BlockDecoder, BlockEncoder, Level, SimdBlockDecoder};

#[test]
fn simd_tiers_produce_bit_identical_encode_and_decode() {
    let data = Rng::make_structured(128 * 1024, 0x51A0_D157);
    let mut ref_comp: Option<Vec<u8>> = None;

    #[cfg(feature = "ext-transforms")]
    let mut ref_transforms: Option<Vec<Vec<u8>>> = None;

    #[cfg(feature = "stream")]
    let mut ref_stream: Option<Vec<u8>> = None;

    let report = archmage::testing::for_each_token_permutation(
        archmage::testing::CompileTimePolicy::Warn,
        |perm| {
            // 1. MinLZ v1.1 SIMD encode + decode parity
            let mut enc = BlockEncoder::new(Level::FastestSimd);
            let comp = enc.encode_to_vec(&data, None).unwrap();
            if let Some(ref expected) = ref_comp {
                assert_eq!(
                    &comp, expected,
                    "SIMD encode diverged on tier permutation {perm}"
                );
            } else {
                ref_comp = Some(comp.clone());
            }

            let mut sdec = SimdBlockDecoder::new();
            let decoded = sdec.decode_to_vec(&comp, None).unwrap();
            assert_eq!(decoded, data, "SIMD decode diverged on {perm}");

            let mut bdec = BlockDecoder::new();
            let decoded2 = bdec.decode_to_vec(&comp, None).unwrap();
            assert_eq!(decoded2, data, "BlockDecoder diverged on {perm}");

            // 2. `.mz` stream (CRC-32C + XXH3-64) parity
            #[cfg(feature = "stream")]
            {
                let s = mlz::stream::compress_stream(&data, Level::Fastest).unwrap();
                if let Some(ref expected) = ref_stream {
                    assert_eq!(&s, expected, "stream CRC-32C diverged on {perm}");
                } else {
                    ref_stream = Some(s.clone());
                }
                let out = mlz::stream::decompress_stream(&s, data.len() as u64).unwrap();
                assert_eq!(out, data, "stream decode diverged on {perm}");
            }

            // 3. ext::transforms SIMD parity across ALL accelerated kernels & edge sizes!
            #[cfg(feature = "ext-transforms")]
            {
                use mlz::ext::transforms::{
                    BytePlaneOrder, bss2_decode, bss2_encode, bss4_decode, bss4_encode,
                    bss8_decode, bss8_encode, delta_decode_u8, delta_encode_u8, zigzag_decode_i8,
                    zigzag_encode_i8, zjoin_bf16_contiguous, zjoin_f32_contiguous,
                    zsplit_bf16_contiguous, zsplit_f32_contiguous,
                };
                let mut outs = Vec::new();
                for &sz in &[
                    0usize, 1, 7, 15, 16, 17, 31, 32, 33, 63, 64, 65, 127, 128, 129, 255, 256, 264,
                    512, 519, 1031, 4096,
                ] {
                    let s = &data[..sz];
                    let mut fwd = vec![0u8; sz];
                    let mut inv = vec![0u8; sz];

                    for order in [BytePlaneOrder::LsbFirst, BytePlaneOrder::MsbFirst] {
                        bss2_encode(s, &mut fwd, order).unwrap();
                        bss2_decode(&fwd, &mut inv, order).unwrap();
                        assert_eq!(inv, s, "bss2 roundtrip failed sz={sz} {perm}");
                        outs.push(fwd.clone());

                        bss4_encode(s, &mut fwd, order).unwrap();
                        bss4_decode(&fwd, &mut inv, order).unwrap();
                        assert_eq!(inv, s, "bss4 roundtrip failed sz={sz} {perm}");
                        outs.push(fwd.clone());

                        bss8_encode(s, &mut fwd, order).unwrap();
                        bss8_decode(&fwd, &mut inv, order).unwrap();
                        assert_eq!(inv, s, "bss8 roundtrip failed sz={sz} {perm}");
                        outs.push(fwd.clone());
                    }

                    zigzag_encode_i8(s, &mut fwd).unwrap();
                    zigzag_decode_i8(&fwd, &mut inv).unwrap();
                    assert_eq!(inv, s, "zigzag_i8 roundtrip failed sz={sz} {perm}");
                    outs.push(fwd.clone());

                    delta_encode_u8(s, &mut fwd).unwrap();
                    delta_decode_u8(&fwd, &mut inv).unwrap();
                    assert_eq!(inv, s, "delta_u8 roundtrip failed sz={sz} {perm}");
                    outs.push(fwd.clone());

                    let s2 = &s[..sz & !1];
                    let mut f2 = vec![0u8; s2.len()];
                    let mut i2 = vec![0u8; s2.len()];
                    zsplit_bf16_contiguous(s2, &mut f2).unwrap();
                    zjoin_bf16_contiguous(&f2, &mut i2).unwrap();
                    assert_eq!(
                        i2,
                        s2,
                        "zsplit_bf16 roundtrip failed sz={} {perm}",
                        s2.len()
                    );
                    outs.push(f2);

                    let s4 = &s[..sz & !3];
                    let mut f4 = vec![0u8; s4.len()];
                    let mut i4 = vec![0u8; s4.len()];
                    zsplit_f32_contiguous(s4, &mut f4).unwrap();
                    zjoin_f32_contiguous(&f4, &mut i4).unwrap();
                    assert_eq!(i4, s4, "zsplit_f32 roundtrip failed sz={} {perm}", s4.len());
                    outs.push(f4);
                }

                if let Some(ref expected) = ref_transforms {
                    assert_eq!(
                        &outs, expected,
                        "ext::transforms diverged on tier permutation {perm}"
                    );
                } else {
                    ref_transforms = Some(outs);
                }
            }
        },
    );
    assert!(
        report.permutations_run >= 1,
        "expected at least 1 SIMD permutation"
    );
}

#[test]
fn simd_large_window_wide_and_delta_parity() {
    // Construct a 1.1 MiB payload exercising WIN64K, WIN512K, WIN1M, clamped fallbacks,
    // ESC_WIDE matches >64/>128/>192/>256 bytes, periodic short offsets (1..17), and >530 KiB offsets.
    let mut rng = Rng::new(0xD3C0_DE51);
    let mut big = Vec::with_capacity(1_100_000);
    let seed_chunk: Vec<u8> = (0..4096).map(|_| rng.next_u64() as u8).collect();
    big.extend_from_slice(&seed_chunk);
    // Periodic short-offset runs (`o = 1, 2, 3, 7, 17`) + long repeated blocks (70, 140, 210, 275 B)
    for &p in &[1usize, 2, 3, 7, 17] {
        let pat: Vec<u8> = (0..p).map(|_| rng.next_u64() as u8).collect();
        for i in 0..512 {
            big.push(pat[i % p]);
        }
    }
    while big.len() < 600_000 {
        let pick = (rng.next_u64() as u8) % 6;
        match pick {
            0 => {
                // Long 275-byte repeat triggering ml > 256 straight-line tail in ESC_WIDE
                let off = 500 + ((rng.next_u64() as u8) as usize) * 8;
                let start = big.len().saturating_sub(off);
                for i in 0..275 {
                    let b = big[start + (i % off.max(1))];
                    big.push(b);
                }
            }
            1 => {
                // 145-byte repeat triggering ml > 128
                let off = 200 + ((rng.next_u64() as u8) as usize) * 16;
                let start = big.len().saturating_sub(off);
                for i in 0..145 {
                    let b = big[start + (i % off.max(1))];
                    big.push(b);
                }
            }
            2 => {
                // 75-byte repeat triggering ml > 64
                let off = 90 + ((rng.next_u64() as u8) as usize) * 4;
                let start = big.len().saturating_sub(off);
                for i in 0..75 {
                    let b = big[start + (i % off.max(1))];
                    big.push(b);
                }
            }
            3 => {
                // Long offset (> 70 KiB) copy
                if big.len() > 75_000 {
                    let start = big.len() - 72_000;
                    for i in 0..80 {
                        let b = big[start + i];
                        big.push(b);
                    }
                }
            }
            4 => {
                // Short match + literal noise
                for _ in 0..24 {
                    big.push((rng.next_u64() as u8) & 0x3F);
                }
            }
            _ => {
                // 215-byte repeat triggering ml > 192
                let off = 300 + ((rng.next_u64() as u8) as usize) * 12;
                let start = big.len().saturating_sub(off);
                for i in 0..215 {
                    let b = big[start + (i % off.max(1))];
                    big.push(b);
                }
            }
        }
    }
    // Second half (> 550 KiB -> 1.1 MiB) with > 540 KiB back-references exercising copy_clamp_*
    // and WIN1M / WIN512K sliding transitions.
    let mid = big.len();
    big.extend_from_within(..450_000);
    for i in 0..50_000 {
        big.push(big[(i * 7) % mid] ^ ((i & 1) as u8));
    }
    big.truncate(1_100_000);

    // 100 KiB payload (between WIN64K and WIN128K, exercising copy_clamp_fast / copy_clamp_wide_nopat)
    let med = &big[..100_000];
    // 80 KiB delta-friendly smoothly varying ramp + repeats
    let mut delta_buf = Vec::with_capacity(80_000);
    for i in 0..80_000usize {
        delta_buf.push(((i * 3) ^ (i >> 6)) as u8);
    }

    let wire_big_l5 = BlockEncoder::new(Level::FastestSimd)
        .encode_to_vec(&big, None)
        .unwrap();
    let wire_big_l4 = BlockEncoder::new(Level::SuperFastSimd)
        .encode_to_vec(&big, None)
        .unwrap();
    let wire_med_l7 = BlockEncoder::new(Level::SmallestSimd)
        .encode_to_vec(med, None)
        .unwrap();
    let wire_delta = BlockEncoder::new(Level::BalancedSimd)
        .with_simd_options(mlz::SimdOptions::new().with_delta_literals(true))
        .encode_to_vec(&delta_buf, None)
        .unwrap();
    let wire_delta_big = BlockEncoder::new(Level::FastestSimd)
        .with_simd_options(mlz::SimdOptions::new().with_delta_literals(true))
        .encode_to_vec(&big[..600_000], None)
        .unwrap();

    let report = archmage::testing::for_each_token_permutation(
        archmage::testing::CompileTimePolicy::Warn,
        |perm| {
            let mut dec = SimdBlockDecoder::new();
            let mut dst = vec![0u8; big.len()];

            let out = dec.decode_into(&wire_big_l5, &mut dst, None).unwrap();
            assert_eq!(out.output_written(), big.len());
            assert_eq!(dst, big, "big L5 decode diverged on {perm}");

            let out = dec.decode_into(&wire_big_l4, &mut dst, None).unwrap();
            assert_eq!(out.output_written(), big.len());
            assert_eq!(dst, big, "big L4 decode diverged on {perm}");

            let out_med = dec.decode_to_vec(&wire_med_l7, None).unwrap();
            assert_eq!(out_med, med, "med L7 decode diverged on {perm}");

            let out_delta = dec.decode_to_vec(&wire_delta, None).unwrap();
            assert_eq!(out_delta, delta_buf, "delta decode diverged on {perm}");

            let out_dbig = dec.decode_to_vec(&wire_delta_big, None).unwrap();
            assert_eq!(
                out_dbig,
                &big[..600_000],
                "delta 600K decode diverged on {perm}"
            );
        },
    );
    assert!(report.permutations_run >= 1);
}

#[test]
fn simd_small_wide_escape_noesc_batch_fallback_parity() {
    // Regression: when a chunk has high escape density (`n_esc * 8 >= n_tok`, selecting
    // `ESC_WIDE` on AVX-512) and a small or split batch has zero escapes (`batch_no_esc`),
    // `copy_fallback_v4x` must read `x.ll`/`x.ml` (`ESC_NONE`), not unpopulated `x.llw`/`x.mlw`.
    const WIRE_37B: [u8; 37] = [
        0x00, 0xc8, 0x82, 0x80, 0x08, 0x00, 0x7a, 0x82, 0x84, 0x0a, 0x01, 0x06, 0x01, 0x18, 0xde,
        0x00, 0x00, 0x18, 0x10, 0x18, 0x08, 0x08, 0x06, 0x00, 0xf0, 0xff, 0xff, 0x2a, 0x00, 0x00,
        0x2a, 0x00, 0x00, 0x01, 0x58, 0x01, 0x11,
    ];

    // Also build a multi-batch block whose first batch has escapes (populating `x.llw`/`x.mlw`)
    // followed by an escape-free small tail/fallback batch, plus a tiny highly-repetitive block.
    let mut small_rep = vec![0x2au8; 328];
    small_rep[0..4].copy_from_slice(&[0x00, 0xf0, 0xff, 0xff]);
    let opts = mlz::SimdOptions::new()
        .with_shape_tables(true)
        .with_op_cost_clamped(2)
        .with_tight_chunk_limit(true);
    let wire_small = BlockEncoder::new(Level::SmallestSimd)
        .with_simd_options(opts)
        .encode_to_vec(&small_rep, None)
        .unwrap();

    let mut mixed = Vec::with_capacity(9_000);
    for r in 0..20usize {
        mixed.extend(core::iter::repeat_n((r * 17) as u8, 260));
    }
    for i in 0..3_800usize {
        mixed.push(((i & 15) ^ (i >> 7)) as u8);
    }
    let wire_mixed = BlockEncoder::new(Level::SmallestSimd)
        .with_simd_options(opts)
        .encode_to_vec(&mixed, None)
        .unwrap();
    let wire_mixed_delta = BlockEncoder::new(Level::BalancedSimd)
        .with_simd_options(mlz::SimdOptions::new().with_delta_literals(true))
        .encode_to_vec(&mixed, None)
        .unwrap();

    let mut expected_37b: Option<Vec<u8>> = None;
    let report = archmage::testing::for_each_token_permutation(
        archmage::testing::CompileTimePolicy::Warn,
        |perm| {
            let mut dec = SimdBlockDecoder::new();
            let got_37b = dec
                .decode_to_vec(&WIRE_37B, None)
                .unwrap_or_else(|e| panic!("WIRE_37B failed on {perm}: {e}"));
            assert_eq!(got_37b.len(), 328);
            match &expected_37b {
                None => expected_37b = Some(got_37b),
                Some(want) => assert_eq!(&got_37b, want, "WIRE_37B diverged on {perm}"),
            }

            let got_small = dec
                .decode_to_vec(&wire_small, None)
                .unwrap_or_else(|e| panic!("small_rep failed on {perm}: {e}"));
            assert_eq!(got_small, small_rep, "small_rep diverged on {perm}");

            let got_mixed = dec
                .decode_to_vec(&wire_mixed, None)
                .unwrap_or_else(|e| panic!("mixed failed on {perm}: {e}"));
            assert_eq!(got_mixed, mixed, "mixed diverged on {perm}");

            let got_delta = dec
                .decode_to_vec(&wire_mixed_delta, None)
                .unwrap_or_else(|e| panic!("mixed_delta failed on {perm}: {e}"));
            assert_eq!(got_delta, mixed, "mixed_delta diverged on {perm}");
        },
    );
    assert!(report.permutations_run >= 1);
}
