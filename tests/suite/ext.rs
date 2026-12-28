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

//! Tests for opt-in Imazen extensions (`ext::transforms`, `ext::rans`, `ext::envelope`).

use crate::Rng;
use mlz::ext::envelope::{
    MinLzBlockCodec, StoredCodec, TransformId, decode_envelope, encode_envelope,
};
use mlz::ext::rans::{FlatRans16, SimdRans16};
use mlz::ext::transforms::{
    self, BytePlaneOrder, block_transpose, block_untranspose, bss2_decode, bss2_encode,
    bss4_decode, bss4_encode, bss8_decode, bss8_encode, byte_shuffle, byte_unshuffle,
    delta_decode_u8, delta_decode_u16, delta_decode_u32, delta_decode_u64, delta_encode_u8,
    delta_encode_u16, delta_encode_u32, delta_encode_u64, float_total_order_f32_decode,
    float_total_order_f32_encode, float_total_order_f64_decode, float_total_order_f64_encode,
    narrow_u16_to_u8, narrow_u32_to_u16, widen_u8_to_u16, widen_u16_to_u32, zigzag_decode_i8,
    zigzag_decode_i16, zigzag_decode_i32, zigzag_decode_i64, zigzag_encode_i8, zigzag_encode_i16,
    zigzag_encode_i32, zigzag_encode_i64, zjoin_bf16, zjoin_f16, zjoin_f32, zsplit_bf16,
    zsplit_f16, zsplit_f32,
};
use mlz::{Error, Level, Limits};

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

    // Zigzag + Delta + Narrow/Widen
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

    let small_u32: Vec<u8> = (0u32..100).flat_map(|v| (v * 500).to_le_bytes()).collect();
    let mut n16 = vec![0u8; 200];
    let mut w32 = vec![0u8; 400];
    assert!(narrow_u32_to_u16(&small_u32, &mut n16).unwrap());
    widen_u16_to_u32(&n16, &mut w32).unwrap();
    assert_eq!(w32, small_u32);

    // Ensure contiguous f32/bf16 wrappers work too
    let mut c_mid = vec![0u8; f32_bytes.len()];
    let mut c_back = vec![0u8; f32_bytes.len()];
    transforms::zsplit_f32_contiguous(&f32_bytes, &mut c_mid).unwrap();
    transforms::zjoin_f32_contiguous(&c_mid, &mut c_back).unwrap();
    assert_eq!(c_back, f32_bytes);
}

#[test]
fn rans_flat_and_simd_roundtrip_and_nctx() {
    let mut flat = FlatRans16::new();
    let mut simd = SimdRans16::new();

    for &sz in &[
        0usize, 1, 2, 3, 4, 15, 16, 17, 31, 32, 33, 255, 1024, 65_537,
    ] {
        let src = Rng::make_structured(sz, 0xCAFE ^ sz as u64);

        let fb = flat.encode_block(&src, None).unwrap();
        let mut fdst = vec![0u8; sz];
        flat.decode_block_into(&fb, &mut fdst, None).unwrap();
        assert_eq!(fdst, src, "FlatRans16 block sz={sz}");

        let ff = flat.encode_framed(&src, None).unwrap();
        assert_eq!(flat.decode_framed(&ff, None).unwrap(), src);

        let sb = simd.encode_block(&src, None).unwrap();
        let mut sdst = vec![0u8; sz];
        simd.decode_block_into(&sb, &mut sdst, None).unwrap();
        assert_eq!(sdst, src, "SimdRans16 block sz={sz}");

        let sf = simd.encode_framed(&src, None).unwrap();
        assert_eq!(simd.decode_framed(&sf, None).unwrap(), src);
    }

    // 1D multi-context SimdRans16 (4 contexts with distinct distributions!)
    let n = 40_003usize;
    let mut src = Vec::with_capacity(n);
    let mut ctx = Vec::with_capacity(n);
    for i in 0..n {
        let c = (i % 4) as u8;
        ctx.push(c);
        src.push(match c {
            0 => 127 + ((i >> 2) & 3) as u8, // exponent-like
            1 => ((i * 7) & 15) as u8,
            2 => 0x80 ^ ((i >> 3) & 7) as u8,
            _ => (i & 31) as u8,
        });
    }
    let comp = simd.encode_nctx(&src, &ctx, 4, None).unwrap();
    assert!(comp.len() < src.len() / 2, "nctx should compress well");
    let mut out = vec![0u8; n];
    simd.decode_nctx_into(&comp, &ctx, &mut out, None).unwrap();
    assert_eq!(out, src);
}

#[test]
fn envelope_composable_roundtrip_and_limits() {
    // Synthetic f32 neural weight tensor (Gaussian-like exponents around 120..127)
    let mut rng = Rng::new(0x7777_8888);
    let n_floats = 16_384usize;
    let mut weights = Vec::with_capacity(n_floats * 4);
    for _ in 0..n_floats {
        let s = (rng.next_u64() >> 63) as u32;
        let e = 120 + ((rng.next_u64() >> 56) as u32 % 8);
        let m = (rng.next_u64() >> 41) as u32 & 0x7F_FFFF;
        let bits = (s << 31) | (e << 23) | m;
        weights.extend_from_slice(&bits.to_le_bytes());
    }

    // Multi-plane ZsplitF32 + FlatRans16 (mantissa planes automatically fall back to Stored!)
    let mut flat = FlatRans16::new();
    let frame = encode_envelope(&weights, TransformId::ZsplitF32, &mut flat, true, None).unwrap();
    assert!(
        frame.len() < weights.len() * 88 / 100,
        "zsplit_f32+FlatRans16 should beat 88% on Gaussian f32 weights (got {} / {})",
        frame.len(),
        weights.len()
    );
    let restored = decode_envelope(&frame, Limits::new(), None).unwrap();
    assert_eq!(restored, weights);

    // Multi-plane ZsplitF32 + SimdRans16
    let mut simd = SimdRans16::new();
    let frame2 = encode_envelope(&weights, TransformId::ZsplitF32, &mut simd, true, None).unwrap();
    assert_eq!(
        decode_envelope(&frame2, Limits::new(), None).unwrap(),
        weights
    );

    // Single-plane Bss4 + MinLzBlockCodec
    let mut mlz_codec = MinLzBlockCodec::new(Level::FastestSimd);
    let frame3 = encode_envelope(&weights, TransformId::Bss4, &mut mlz_codec, false, None).unwrap();
    assert_eq!(
        decode_envelope(&frame3, Limits::new(), None).unwrap(),
        weights
    );

    // StoredCodec + DeltaU8
    let mut stored = StoredCodec;
    let frame4 = encode_envelope(&weights, TransformId::DeltaU8, &mut stored, false, None).unwrap();
    assert_eq!(
        decode_envelope(&frame4, Limits::new(), None).unwrap(),
        weights
    );

    // Limits enforcement before allocation!
    let err =
        decode_envelope(&frame, Limits::new().with_max_output_size(Some(1024)), None).unwrap_err();
    assert!(matches!(*err.error(), Error::OutputLimitExceeded { .. }));

    // Exercise every TransformId (single-plane and multi-plane where applicable) + header inspection
    let buf = Rng::make_structured(4096, 0x55AA_1234);
    for (tid, multi) in [
        (TransformId::None, false),
        (TransformId::Bss2, false),
        (TransformId::Bss2, true),
        (TransformId::Bss4, true),
        (TransformId::Bss8, false),
        (TransformId::Bss8, true),
        (TransformId::ZsplitF32, false),
        (TransformId::ZsplitBf16, false),
        (TransformId::ZsplitBf16, true),
        (TransformId::ZigzagI8, false),
        (TransformId::DeltaU8, false),
        (TransformId::FloatTotalOrderF32, false),
        (TransformId::FloatTotalOrderF64, false),
    ] {
        let mut codec = MinLzBlockCodec::new(Level::Fastest).with_limits(Limits::new());
        let f = encode_envelope(&buf, tid, &mut codec, multi, None).unwrap();
        let hdr = mlz::ext::envelope::parse_envelope_header(&f).unwrap();
        assert_eq!(hdr.transform(), tid);
        assert!(matches!(
            hdr.codec(),
            mlz::ext::envelope::CodecId::MinLzBlock | mlz::ext::envelope::CodecId::Stored
        ));
        assert_eq!(hdr.is_multi_plane(), multi);
        assert_eq!(hdr.uncompressed_len(), buf.len());
        let back = decode_envelope(&f, Limits::new(), None).unwrap();
        assert_eq!(back, buf, "envelope tid={tid:?} multi={multi}");
        assert!(!format!("{codec:?}{hdr:?}").is_empty());
    }

    // Envelope header & corrupt payload errors
    assert!(mlz::ext::envelope::parse_envelope_header(&[]).is_err());
    assert!(mlz::ext::envelope::parse_envelope_header(b"BAD!12345").is_err());
    assert!(mlz::ext::envelope::parse_envelope_header(b"MLZX\x99\x00\x00\x00\x00").is_err());
    assert!(mlz::ext::envelope::parse_envelope_header(b"MLZX\x01\x7f\x00\x00\x00").is_err());
    assert!(mlz::ext::envelope::parse_envelope_header(b"MLZX\x01\x00\x7f\x00\x00").is_err());

    // Contiguous bf16 split/join + narrow overflow returning Ok(false) + transform error checks
    let mut bf_mid = vec![0u8; 256];
    let mut bf_back = vec![0u8; 256];
    transforms::zsplit_bf16_contiguous(&buf[..256], &mut bf_mid).unwrap();
    transforms::zjoin_bf16_contiguous(&bf_mid, &mut bf_back).unwrap();
    assert_eq!(bf_back, &buf[..256]);

    let big_u16: Vec<u8> = [0u16, 300u16]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    let mut n8 = [0u8; 2];
    assert!(!narrow_u16_to_u8(&big_u16, &mut n8).unwrap());
    let big_u32: Vec<u8> = [0u32, 70_000u32]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    let mut n16 = [0u8; 4];
    assert!(!narrow_u32_to_u16(&big_u32, &mut n16).unwrap());
    assert!(byte_shuffle(&buf[..16], &mut bf_mid[..16], 0, BytePlaneOrder::LsbFirst).is_err());
    assert!(byte_unshuffle(&buf[..16], &mut bf_mid[..16], 0, BytePlaneOrder::LsbFirst).is_err());
    assert!(zigzag_encode_i16(&buf[..3], &mut bf_mid[..3]).is_err());
    assert!(delta_encode_u32(&buf[..5], &mut bf_mid[..5]).is_err());

    // FlatRans16 & SimdRans16 limit rejections
    let mut f_lim = FlatRans16::new().with_limits(Limits::new().with_max_output_size(Some(64)));
    let f_big = FlatRans16::new().encode_framed(&buf[..512], None).unwrap();
    assert!(f_lim.decode_framed(&f_big, None).is_err());
    let mut s_lim = SimdRans16::new().with_limits(Limits::new().with_max_output_size(Some(64)));
    let s_big = SimdRans16::new().encode_framed(&buf[..512], None).unwrap();
    assert!(s_lim.decode_framed(&s_big, None).is_err());
}
