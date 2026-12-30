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

//! Tests for opt-in Imazen extensions (`ext::transforms`).

use crate::Rng;
use mlz::ext::transforms::{
    self, BytePlaneOrder, block_transpose, block_untranspose, bss2_decode, bss2_decode_planes,
    bss2_encode, bss2_encode_planes, bss4_decode, bss4_decode_planes, bss4_encode,
    bss4_encode_planes, bss8_decode, bss8_decode_planes, bss8_encode, bss8_encode_planes,
    byte_shuffle, byte_unshuffle, delta_decode_u8, delta_decode_u16, delta_decode_u32,
    delta_decode_u64, delta_encode_u8, delta_encode_u16, delta_encode_u32, delta_encode_u64,
    float_total_order_f32_decode, float_total_order_f32_encode, float_total_order_f64_decode,
    float_total_order_f64_encode, narrow_u16_to_u8, narrow_u32_to_u8, narrow_u32_to_u16,
    narrow_u64_to_u8, narrow_u64_to_u16, narrow_u64_to_u32, widen_u8_to_u16, widen_u8_to_u32,
    widen_u8_to_u64, widen_u16_to_u32, widen_u16_to_u64, widen_u32_to_u64, zigzag_decode_i8,
    zigzag_decode_i16, zigzag_decode_i32, zigzag_decode_i64, zigzag_encode_i8, zigzag_encode_i16,
    zigzag_encode_i32, zigzag_encode_i64, zjoin_bf16, zjoin_f16, zjoin_f32, zsplit_bf16,
    zsplit_f16, zsplit_f32,
};

#[test]
fn transforms_exhaustive_and_simd_sizes() {
    let mut rng = Rng::new(0xBEEF_CAFE);

    // Exhaustive all 65,536 bit patterns for zsplit_bf16 and zsplit_f16!
    let mut all_u16 = Vec::with_capacity(65_536 * 2);
    for u in 0u16..=u16::MAX {
        all_u16.extend_from_slice(&u.to_le_bytes());
    }
    let mut exp = vec![0u8; 65_536];
    let mut sm = vec![0u8; 65_536];
    let mut out = vec![0u8; all_u16.len()];
    zsplit_bf16(&all_u16, &mut exp, &mut sm).unwrap();
    zjoin_bf16(&exp, &sm, &mut out).unwrap();
    assert_eq!(out, all_u16, "zsplit_bf16 exhaustive mismatch");

    let mut sign = vec![0u8; 65_536usize.div_ceil(8)];
    let mut mhi = vec![0u8; (65_536 * 2usize).div_ceil(8)];
    let mut mlo = vec![0u8; 65_536];
    out.fill(0);
    zsplit_f16(&all_u16, &mut exp, &mut sign, &mut mhi, &mut mlo).unwrap();
    zjoin_f16(&exp, &sign, &mhi, &mlo, &mut out).unwrap();
    assert_eq!(out, all_u16, "zsplit_f16 exhaustive mismatch");

    // bss2/bss4/bss8/byte_shuffle across unaligned + SIMD + tail sizes
    for &len in &[
        0usize, 1, 2, 3, 4, 7, 15, 31, 32, 33, 64, 127, 128, 131, 1024, 4099,
    ] {
        let mut src = vec![0u8; len];
        rng.fill_random(&mut src);
        let mut mid = vec![0u8; len];
        let mut back = vec![0u8; len];

        for order in [BytePlaneOrder::LsbFirst, BytePlaneOrder::MsbFirst] {
            bss2_encode(&src, &mut mid, order).unwrap();
            bss2_decode(&mid, &mut back, order).unwrap();
            assert_eq!(back, src, "bss2 len={len} order={order:?}");

            bss4_encode(&src, &mut mid, order).unwrap();
            bss4_decode(&mid, &mut back, order).unwrap();
            assert_eq!(back, src, "bss4 len={len} order={order:?}");

            bss8_encode(&src, &mut mid, order).unwrap();
            bss8_decode(&mid, &mut back, order).unwrap();
            assert_eq!(back, src, "bss8 len={len} order={order:?}");

            for width in [1, 3, 5, 16, 32] {
                byte_shuffle(&src, &mut mid, width, order).unwrap();
                byte_unshuffle(&mid, &mut back, width, order).unwrap();
                assert_eq!(back, src, "shuffle w={width} len={len}");
            }
        }
        block_transpose(&src, &mut mid, 32).unwrap();
        block_untranspose(&mid, &mut back, 32).unwrap();
        assert_eq!(back, src);
    }

    // zsplit_f32 including special IEEE values (-0.0, +0.0, NaNs, subnormals, +/-inf)
    let mut f32_bytes = Vec::new();
    let specials: [u32; 10] = [
        0x0000_0000,
        0x8000_0000,
        0x0000_0001,
        0x807F_FFFF,
        0x7F80_0000,
        0xFF80_0000,
        0x7FC0_0001,
        0xFFFF_FFFF,
        (-1.25f32).to_bits(),
        core::f32::consts::PI.to_bits(),
    ];
    for &u in &specials {
        f32_bytes.extend_from_slice(&u.to_le_bytes());
    }
    for _ in 0..1000 {
        f32_bytes.extend_from_slice(&(rng.next_u64() as u32).to_le_bytes());
    }
    let n = f32_bytes.len() / 4;
    let (mut e, mut sh, mut mm, mut ml) = (vec![0u8; n], vec![0u8; n], vec![0u8; n], vec![0u8; n]);
    let mut fback = vec![0u8; f32_bytes.len()];
    zsplit_f32(&f32_bytes, &mut e, &mut sh, &mut mm, &mut ml).unwrap();
    zjoin_f32(&e, &sh, &mm, &ml, &mut fback).unwrap();
    assert_eq!(fback, f32_bytes);

    // float_total_order ordering + bit-exactness
    let ordered_f32 = [
        f32::NEG_INFINITY,
        -1000.0,
        -1.0,
        -f32::MIN_POSITIVE,
        -0.0,
        0.0,
        f32::MIN_POSITIVE,
        1.0,
        1000.0,
        f32::INFINITY,
    ];
    let raw_f32: Vec<u8> = ordered_f32.iter().flat_map(|f| f.to_le_bytes()).collect();
    let mut mapped_f32 = vec![0u8; raw_f32.len()];
    let mut back_f32 = vec![0u8; raw_f32.len()];
    float_total_order_f32_encode(&raw_f32, &mut mapped_f32).unwrap();
    let mapped_u32: Vec<u32> = mapped_f32
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| u32::from_le_bytes(*b))
        .collect();
    assert!(mapped_u32.windows(2).all(|w| w[0] < w[1]));
    float_total_order_f32_decode(&mapped_f32, &mut back_f32).unwrap();
    assert_eq!(back_f32, raw_f32);

    let ordered_f64 = [f64::NEG_INFINITY, -1.0, -0.0, 0.0, 1.0, f64::INFINITY];
    let raw_f64: Vec<u8> = ordered_f64.iter().flat_map(|f| f.to_le_bytes()).collect();
    let mut mapped_f64 = vec![0u8; raw_f64.len()];
    let mut back_f64 = vec![0u8; raw_f64.len()];
    float_total_order_f64_encode(&raw_f64, &mut mapped_f64).unwrap();
    let mapped_u64: Vec<u64> = mapped_f64
        .as_chunks::<8>()
        .0
        .iter()
        .map(|b| u64::from_le_bytes(*b))
        .collect();
    assert!(mapped_u64.windows(2).all(|w| w[0] < w[1]));
    float_total_order_f64_decode(&mapped_f64, &mut back_f64).unwrap();
    assert_eq!(back_f64, raw_f64);

    // Zigzag + Delta + Narrow/Widen across u8/u16/u32/u64
    let mut b64 = vec![0u8; 64];
    rng.fill_random(&mut b64);
    let mut m = vec![0u8; 64];
    let mut b = vec![0u8; 64];
    zigzag_encode_i8(&b64, &mut m).unwrap();
    zigzag_decode_i8(&m, &mut b).unwrap();
    assert_eq!(b, b64);
    zigzag_encode_i16(&b64, &mut m).unwrap();
    zigzag_decode_i16(&m, &mut b).unwrap();
    assert_eq!(b, b64);
    zigzag_encode_i32(&b64, &mut m).unwrap();
    zigzag_decode_i32(&m, &mut b).unwrap();
    assert_eq!(b, b64);
    zigzag_encode_i64(&b64, &mut m).unwrap();
    zigzag_decode_i64(&m, &mut b).unwrap();
    assert_eq!(b, b64);

    delta_encode_u8(&b64, &mut m).unwrap();
    delta_decode_u8(&m, &mut b).unwrap();
    assert_eq!(b, b64);
    delta_encode_u16(&b64, &mut m).unwrap();
    delta_decode_u16(&m, &mut b).unwrap();
    assert_eq!(b, b64);
    delta_encode_u32(&b64, &mut m).unwrap();
    delta_decode_u32(&m, &mut b).unwrap();
    assert_eq!(b, b64);
    delta_encode_u64(&b64, &mut m).unwrap();
    delta_decode_u64(&m, &mut b).unwrap();
    assert_eq!(b, b64);

    let small_u16: Vec<u8> = (0u16..200).flat_map(|v| v.to_le_bytes()).collect();
    let mut narrowed = vec![0u8; 200];
    let mut widened = vec![0u8; 400];
    assert!(narrow_u16_to_u8(&small_u16, &mut narrowed).unwrap());
    widen_u8_to_u16(&narrowed, &mut widened).unwrap();
    assert_eq!(widened, small_u16);

    let small_u32_8: Vec<u8> = (0u32..100).flat_map(|v| v.to_le_bytes()).collect();
    let mut n8 = vec![0u8; 100];
    let mut w32 = vec![0u8; 400];
    assert!(narrow_u32_to_u8(&small_u32_8, &mut n8).unwrap());
    widen_u8_to_u32(&n8, &mut w32).unwrap();
    assert_eq!(w32, small_u32_8);

    let small_u32: Vec<u8> = (0u32..100).flat_map(|v| (v * 500).to_le_bytes()).collect();
    let mut n16 = vec![0u8; 200];
    assert!(narrow_u32_to_u16(&small_u32, &mut n16).unwrap());
    widen_u16_to_u32(&n16, &mut w32).unwrap();
    assert_eq!(w32, small_u32);

    let small_u64_8: Vec<u8> = (0u64..100).flat_map(|v| v.to_le_bytes()).collect();
    let mut w64 = vec![0u8; 800];
    assert!(narrow_u64_to_u8(&small_u64_8, &mut n8).unwrap());
    widen_u8_to_u64(&n8, &mut w64).unwrap();
    assert_eq!(w64, small_u64_8);

    let small_u64_16: Vec<u8> = (0u64..100).flat_map(|v| (v * 500).to_le_bytes()).collect();
    assert!(narrow_u64_to_u16(&small_u64_16, &mut n16).unwrap());
    widen_u16_to_u64(&n16, &mut w64).unwrap();
    assert_eq!(w64, small_u64_16);

    let small_u64_32: Vec<u8> = (0u64..100)
        .flat_map(|v| (v * 100_000).to_le_bytes())
        .collect();
    let mut n32 = vec![0u8; 400];
    assert!(narrow_u64_to_u32(&small_u64_32, &mut n32).unwrap());
    widen_u32_to_u64(&n32, &mut w64).unwrap();
    assert_eq!(w64, small_u64_32);

    // Contiguous f32/bf16 wrappers + narrow overflow returning Ok(false) + error checks
    let mut c_mid = vec![0u8; f32_bytes.len()];
    let mut c_back = vec![0u8; f32_bytes.len()];
    transforms::zsplit_f32_contiguous(&f32_bytes, &mut c_mid).unwrap();
    transforms::zjoin_f32_contiguous(&c_mid, &mut c_back).unwrap();
    assert_eq!(c_back, f32_bytes);

    let buf = Rng::make_structured(256, 0x55AA_1234);
    let mut bf_mid = vec![0u8; 256];
    let mut bf_back = vec![0u8; 256];
    transforms::zsplit_bf16_contiguous(&buf, &mut bf_mid).unwrap();
    transforms::zjoin_bf16_contiguous(&bf_mid, &mut bf_back).unwrap();
    assert_eq!(bf_back, buf);

    let big_u16: Vec<u8> = [0u16, 300u16]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    let mut n8_2 = [0u8; 2];
    assert!(!narrow_u16_to_u8(&big_u16, &mut n8_2).unwrap());
    let big_u32: Vec<u8> = [0u32, 70_000u32]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    let mut n16_2 = [0u8; 4];
    assert!(!narrow_u32_to_u8(&big_u32, &mut n8_2).unwrap());
    assert!(!narrow_u32_to_u16(&big_u32, &mut n16_2).unwrap());
    let big_u64: Vec<u8> = [0u64, 1u64 << 33]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    let mut n32_2 = [0u8; 8];
    assert!(!narrow_u64_to_u8(&big_u64, &mut n8_2).unwrap());
    assert!(!narrow_u64_to_u16(&big_u64, &mut n16_2).unwrap());
    assert!(!narrow_u64_to_u32(&big_u64, &mut n32_2).unwrap());

    assert!(byte_shuffle(&buf[..16], &mut bf_mid[..16], 0, BytePlaneOrder::LsbFirst).is_err());
    assert!(byte_unshuffle(&buf[..16], &mut bf_mid[..16], 0, BytePlaneOrder::LsbFirst).is_err());
    assert!(zigzag_encode_i16(&buf[..3], &mut bf_mid[..3]).is_err());
    assert!(delta_encode_u32(&buf[..5], &mut bf_mid[..5]).is_err());
    assert!(narrow_u64_to_u16(&buf[..7], &mut n16_2).is_err());
    assert!(narrow_u64_to_u32(&buf[..7], &mut n32_2).is_err());
    assert!(widen_u16_to_u64(&buf[..3], &mut w64).is_err());
    assert!(widen_u32_to_u64(&buf[..5], &mut w64).is_err());
}

#[test]
fn bss_separate_planes_parity_and_errors() {
    let mut rng = Rng::new(0xB550_2480);

    for &elems in &[
        0usize, 1, 2, 3, 7, 15, 16, 17, 31, 32, 33, 64, 127, 128, 131, 1024, 4099,
    ] {
        for order in [BytePlaneOrder::LsbFirst, BytePlaneOrder::MsbFirst] {
            // bss2_planes
            let mut src2 = vec![0u8; elems * 2];
            rng.fill_random(&mut src2);
            let mut contig2 = vec![0u8; src2.len()];
            bss2_encode(&src2, &mut contig2, order).unwrap();
            let (mut p0, mut p1) = (vec![0u8; elems], vec![0u8; elems]);
            bss2_encode_planes(&src2, [&mut p0, &mut p1], order).unwrap();
            assert_eq!(&p0[..], &contig2[..elems], "bss2 p0 elems={elems}");
            assert_eq!(&p1[..], &contig2[elems..], "bss2 p1 elems={elems}");
            let mut back2 = vec![0u8; src2.len()];
            bss2_decode_planes([&p0, &p1], &mut back2, order).unwrap();
            assert_eq!(back2, src2, "bss2 decode elems={elems} order={order:?}");

            // bss4_planes
            let mut src4 = vec![0u8; elems * 4];
            rng.fill_random(&mut src4);
            let mut contig4 = vec![0u8; src4.len()];
            bss4_encode(&src4, &mut contig4, order).unwrap();
            let mut pl4: [Vec<u8>; 4] = core::array::from_fn(|_| vec![0u8; elems]);
            {
                let [a, b, c, d] = &mut pl4;
                bss4_encode_planes(&src4, [a, b, c, d], order).unwrap();
            }
            for (k, pl) in pl4.iter().enumerate() {
                assert_eq!(
                    &pl[..],
                    &contig4[k * elems..(k + 1) * elems],
                    "bss4 p{k} elems={elems}"
                );
            }
            let mut back4 = vec![0u8; src4.len()];
            let refs4: [&[u8]; 4] = core::array::from_fn(|k| pl4[k].as_slice());
            bss4_decode_planes(refs4, &mut back4, order).unwrap();
            assert_eq!(back4, src4, "bss4 decode elems={elems} order={order:?}");

            // bss8_planes
            let mut src8 = vec![0u8; elems * 8];
            rng.fill_random(&mut src8);
            let mut contig8 = vec![0u8; src8.len()];
            bss8_encode(&src8, &mut contig8, order).unwrap();
            let mut pl8: [Vec<u8>; 8] = core::array::from_fn(|_| vec![0u8; elems]);
            {
                let [a, b, c, d, e, f, g, h] = &mut pl8;
                bss8_encode_planes(&src8, [a, b, c, d, e, f, g, h], order).unwrap();
            }
            for (k, pl) in pl8.iter().enumerate() {
                assert_eq!(
                    &pl[..],
                    &contig8[k * elems..(k + 1) * elems],
                    "bss8 p{k} elems={elems}"
                );
            }
            let mut back8 = vec![0u8; src8.len()];
            let refs8: [&[u8]; 8] = core::array::from_fn(|k| pl8[k].as_slice());
            bss8_decode_planes(refs8, &mut back8, order).unwrap();
            assert_eq!(back8, src8, "bss8 decode elems={elems} order={order:?}");
        }
    }

    // Error handling: non-multiple src, mismatched plane lengths, wrong dst len
    let mut a = [0u8; 4];
    let mut b = [0u8; 3];
    let mut dst = [0u8; 7];
    assert!(matches!(
        bss2_encode_planes(
            &[0u8; 3],
            [&mut a[..1], &mut b[..1]],
            BytePlaneOrder::LsbFirst
        ),
        Err(mlz::Error::InvalidConfig(_))
    ));
    assert!(matches!(
        bss2_encode_planes(&[0u8; 8], [&mut a, &mut b], BytePlaneOrder::LsbFirst),
        Err(mlz::Error::InsufficientSpace {
            needed: 4,
            available: 3
        })
    ));
    assert!(matches!(
        bss2_encode_planes(&[0u8; 6], [&mut a, &mut b], BytePlaneOrder::LsbFirst),
        Err(mlz::Error::InvalidConfig(_))
    ));
    assert!(matches!(
        bss2_decode_planes([&a, &b], &mut dst, BytePlaneOrder::LsbFirst),
        Err(mlz::Error::InvalidConfig(_))
    ));
    assert!(matches!(
        bss2_decode_planes([&a, &a], &mut dst, BytePlaneOrder::LsbFirst),
        Err(mlz::Error::InsufficientSpace {
            needed: 8,
            available: 7
        })
    ));
    assert!(matches!(
        bss4_encode_planes(
            &[0u8; 5],
            [&mut [0u8; 1], &mut [0u8; 1], &mut [0u8; 1], &mut [0u8; 1]],
            BytePlaneOrder::MsbFirst
        ),
        Err(mlz::Error::InvalidConfig(_))
    ));
    assert!(matches!(
        bss4_decode_planes([&a, &a, &a, &b], &mut [0u8; 16], BytePlaneOrder::MsbFirst),
        Err(mlz::Error::InvalidConfig(_))
    ));
    assert!(matches!(
        bss8_encode_planes(
            &[0u8; 9],
            [
                &mut [0u8; 1],
                &mut [0u8; 1],
                &mut [0u8; 1],
                &mut [0u8; 1],
                &mut [0u8; 1],
                &mut [0u8; 1],
                &mut [0u8; 1],
                &mut [0u8; 1],
            ],
            BytePlaneOrder::LsbFirst
        ),
        Err(mlz::Error::InvalidConfig(_))
    ));
    assert!(matches!(
        bss8_decode_planes(
            [&a, &a, &a, &a, &a, &a, &a, &a],
            &mut [0u8; 31],
            BytePlaneOrder::LsbFirst
        ),
        Err(mlz::Error::InsufficientSpace {
            needed: 32,
            available: 31
        })
    ));
}
