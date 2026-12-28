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

    #[cfg(feature = "ext-rans-simd")]
    let mut ref_rans: Option<Vec<u8>> = None;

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

            // 4. ext::rans::SimdRans16 parity across all tiers!
            #[cfg(feature = "ext-rans-simd")]
            {
                let mut sr = mlz::ext::rans::SimdRans16::new();
                let r = sr.encode_block(&data, None).unwrap();
                if let Some(ref expected) = ref_rans {
                    assert_eq!(&r, expected, "SimdRans16 encode diverged on {perm}");
                } else {
                    ref_rans = Some(r.clone());
                }
                let mut back = vec![0u8; data.len()];
                sr.decode_block_into(&r, &mut back, None).unwrap();
                assert_eq!(back, data, "SimdRans16 decode diverged on {perm}");
            }
        },
    );
    assert!(
        report.permutations_run >= 1,
        "expected at least 1 SIMD permutation"
    );
}
