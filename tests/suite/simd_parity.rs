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
    let mut ref_zsplit: Option<Vec<u8>> = None;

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

            // 3. ext::transforms SIMD parity
            #[cfg(feature = "ext-transforms")]
            {
                let mut z = vec![0u8; data.len()];
                mlz::ext::transforms::zsplit_f32_contiguous(&data, &mut z).unwrap();
                if let Some(ref expected) = ref_zsplit {
                    assert_eq!(&z, expected, "zsplit_f32 diverged on {perm}");
                } else {
                    ref_zsplit = Some(z.clone());
                }
                let mut back = vec![0u8; data.len()];
                mlz::ext::transforms::zjoin_f32_contiguous(&z, &mut back).unwrap();
                assert_eq!(back, data, "zjoin_f32 diverged on {perm}");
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
