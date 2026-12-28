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

//! Pure safe-Rust x86-64 AVX2 (`X64V3Token`) and opt-in AVX-512 (`X64V4xToken`) kernels for
//! `ext::transforms`: `bss2`, `bss4`, `bss8`, `zsplit_bf16`, `zsplit_f32`, `zigzag_i8`, `delta_u8`.

use archmage::prelude::*;

// ============================================================================
// x86_64 AVX-512 VBMI (X64V4xToken, opt-in `avx512`)
// ============================================================================

#[cfg(feature = "avx512")]
const fn make_stride2_idx(off: u8) -> [u8; 64] {
    let mut a = [0u8; 64];
    let mut i = 0;
    while i < 64 {
        a[i] = (i as u8) * 2 + off;
        i += 1;
    }
    a
}

#[cfg(feature = "avx512")]
const fn make_interleave2_idx(base: u8) -> [u8; 64] {
    let mut a = [0u8; 64];
    let mut i = 0;
    while i < 32 {
        a[i * 2] = base + i as u8;
        a[i * 2 + 1] = 64 + base + i as u8;
        i += 1;
    }
    a
}

#[cfg(feature = "avx512")]
const fn make_bss4_enc_idx(p_lo: u8, p_hi: u8) -> [u8; 64] {
    let mut a = [0u8; 64];
    let mut i = 0;
    while i < 32 {
        a[i] = (i as u8) * 4 + p_lo;
        a[32 + i] = (i as u8) * 4 + p_hi;
        i += 1;
    }
    a
}

#[cfg(feature = "avx512")]
const fn make_interleave2_u16(base: u16) -> [u16; 32] {
    let mut a = [0u16; 32];
    let mut i = 0;
    while i < 16 {
        a[i * 2] = base + i as u16;
        a[i * 2 + 1] = 32 + base + i as u16;
        i += 1;
    }
    a
}

#[cfg(feature = "avx512")]
const fn make_bss8_enc_idx(base_plane: u8) -> [u8; 64] {
    let mut a = [0u8; 64];
    let mut p = 0;
    while p < 4 {
        let mut i = 0;
        while i < 16 {
            a[p * 16 + i] = (i as u8) * 8 + base_plane + p as u8;
            i += 1;
        }
        p += 1;
    }
    a
}

#[cfg(feature = "avx512")]
const fn make_bss8_dec_idx(elem_base: u8) -> [u8; 64] {
    // Source A holds planes 0..3 (16 bytes each at offsets 0, 16, 32, 48).
    // Source B holds planes 4..7 (16 bytes each at offsets 64, 80, 96, 112).
    let mut a = [0u8; 64];
    let mut e = 0;
    while e < 8 {
        let idx = elem_base + e as u8;
        a[e * 8] = idx;
        a[e * 8 + 1] = 16 + idx;
        a[e * 8 + 2] = 32 + idx;
        a[e * 8 + 3] = 48 + idx;
        a[e * 8 + 4] = 64 + idx;
        a[e * 8 + 5] = 80 + idx;
        a[e * 8 + 6] = 96 + idx;
        a[e * 8 + 7] = 112 + idx;
        e += 1;
    }
    a
}

#[cfg(feature = "avx512")]
const BSS2_ENC_LO: [u8; 64] = make_stride2_idx(0);
#[cfg(feature = "avx512")]
const BSS2_ENC_HI: [u8; 64] = make_stride2_idx(1);
#[cfg(feature = "avx512")]
const BSS2_DEC_0: [u8; 64] = make_interleave2_idx(0);
#[cfg(feature = "avx512")]
const BSS2_DEC_1: [u8; 64] = make_interleave2_idx(32);
#[cfg(feature = "avx512")]
const BSS4_ENC_01: [u8; 64] = make_bss4_enc_idx(0, 1);
#[cfg(feature = "avx512")]
const BSS4_ENC_23: [u8; 64] = make_bss4_enc_idx(2, 3);
#[cfg(feature = "avx512")]
const BSS4_DEC_W0: [u16; 32] = make_interleave2_u16(0);
#[cfg(feature = "avx512")]
const BSS4_DEC_W1: [u16; 32] = make_interleave2_u16(16);
#[cfg(feature = "avx512")]
const BSS8_ENC_03: [u8; 64] = make_bss8_enc_idx(0);
#[cfg(feature = "avx512")]
const BSS8_ENC_47: [u8; 64] = make_bss8_enc_idx(4);
#[cfg(feature = "avx512")]
const BSS8_DEC_0: [u8; 64] = make_bss8_dec_idx(0);
#[cfg(feature = "avx512")]
const BSS8_DEC_1: [u8; 64] = make_bss8_dec_idx(8);

#[cfg(feature = "avx512")]
#[attune(wrap, import_intrinsics)]
pub(super) fn bss2_encode_avx512(
    _t: X64V4xToken,
    src: &[u8],
    lo: &mut [u8],
    hi: &mut [u8],
) -> usize {
    let idx_lo = _mm512_loadu_si512(&BSS2_ENC_LO);
    let idx_hi = _mm512_loadu_si512(&BSS2_ENC_HI);
    let n = lo.len() & !63;
    let (s_pairs, _) = src[..n * 2].as_chunks::<64>().0.as_chunks::<2>();
    let (lo_c, _) = lo[..n].as_chunks_mut::<64>();
    let (hi_c, _) = hi[..n].as_chunks_mut::<64>();
    for (([sa, sb], l), h) in s_pairs.iter().zip(lo_c.iter_mut()).zip(hi_c.iter_mut()) {
        let a = _mm512_loadu_si512(sa);
        let b = _mm512_loadu_si512(sb);
        _mm512_storeu_si512(l, _mm512_permutex2var_epi8(a, idx_lo, b));
        _mm512_storeu_si512(h, _mm512_permutex2var_epi8(a, idx_hi, b));
    }
    n
}

#[cfg(feature = "avx512")]
#[attune(wrap, import_intrinsics)]
pub(super) fn bss2_decode_avx512(_t: X64V4xToken, lo: &[u8], hi: &[u8], dst: &mut [u8]) -> usize {
    let idx0 = _mm512_loadu_si512(&BSS2_DEC_0);
    let idx1 = _mm512_loadu_si512(&BSS2_DEC_1);
    let n = lo.len() & !63;
    let (lo_c, _) = lo[..n].as_chunks::<64>();
    let (hi_c, _) = hi[..n].as_chunks::<64>();
    let (d_pairs, _) = dst[..n * 2].as_chunks_mut::<64>().0.as_chunks_mut::<2>();
    for ((l, h), [da, db]) in lo_c.iter().zip(hi_c.iter()).zip(d_pairs.iter_mut()) {
        let lv = _mm512_loadu_si512(l);
        let hv = _mm512_loadu_si512(h);
        _mm512_storeu_si512(da, _mm512_permutex2var_epi8(lv, idx0, hv));
        _mm512_storeu_si512(db, _mm512_permutex2var_epi8(lv, idx1, hv));
    }
    n
}

#[cfg(feature = "avx512")]
#[attune(wrap, import_intrinsics)]
pub(super) fn bss4_encode_avx512(
    _t: X64V4xToken,
    src: &[u8],
    b0: &mut [u8],
    b1: &mut [u8],
    b2: &mut [u8],
    b3: &mut [u8],
) -> usize {
    let idx01 = _mm512_loadu_si512(&BSS4_ENC_01);
    let idx23 = _mm512_loadu_si512(&BSS4_ENC_23);
    let n = b0.len() & !63;
    let (s_quads, _) = src[..n * 4].as_chunks::<64>().0.as_chunks::<4>();
    let (c0, _) = b0[..n].as_chunks_mut::<64>();
    let (c1, _) = b1[..n].as_chunks_mut::<64>();
    let (c2, _) = b2[..n].as_chunks_mut::<64>();
    let (c3, _) = b3[..n].as_chunks_mut::<64>();
    for (((([s0, s1, s2, s3], d0), d1), d2), d3) in s_quads
        .iter()
        .zip(c0.iter_mut())
        .zip(c1.iter_mut())
        .zip(c2.iter_mut())
        .zip(c3.iter_mut())
    {
        let v0 = _mm512_loadu_si512(s0);
        let v1 = _mm512_loadu_si512(s1);
        let v2 = _mm512_loadu_si512(s2);
        let v3 = _mm512_loadu_si512(s3);

        let a01 = _mm512_permutex2var_epi8(v0, idx01, v1);
        let b01 = _mm512_permutex2var_epi8(v2, idx01, v3);
        let a23 = _mm512_permutex2var_epi8(v0, idx23, v1);
        let b23 = _mm512_permutex2var_epi8(v2, idx23, v3);

        _mm512_storeu_si512(d0, _mm512_shuffle_i64x2::<0x44>(a01, b01));
        _mm512_storeu_si512(d1, _mm512_shuffle_i64x2::<0xEE>(a01, b01));
        _mm512_storeu_si512(d2, _mm512_shuffle_i64x2::<0x44>(a23, b23));
        _mm512_storeu_si512(d3, _mm512_shuffle_i64x2::<0xEE>(a23, b23));
    }
    n
}

#[cfg(feature = "avx512")]
#[attune(wrap, import_intrinsics)]
pub(super) fn bss4_decode_avx512(
    _t: X64V4xToken,
    b0: &[u8],
    b1: &[u8],
    b2: &[u8],
    b3: &[u8],
    dst: &mut [u8],
) -> usize {
    let idx0 = _mm512_loadu_si512(&BSS2_DEC_0);
    let idx1 = _mm512_loadu_si512(&BSS2_DEC_1);
    let w0 = _mm512_loadu_si512(&BSS4_DEC_W0);
    let w1 = _mm512_loadu_si512(&BSS4_DEC_W1);
    let n = b0.len() & !63;
    let (c0, _) = b0[..n].as_chunks::<64>();
    let (c1, _) = b1[..n].as_chunks::<64>();
    let (c2, _) = b2[..n].as_chunks::<64>();
    let (c3, _) = b3[..n].as_chunks::<64>();
    let (d_quads, _) = dst[..n * 4].as_chunks_mut::<64>().0.as_chunks_mut::<4>();
    for ((((s0, s1), s2), s3), [d0, d1, d2, d3]) in c0
        .iter()
        .zip(c1.iter())
        .zip(c2.iter())
        .zip(c3.iter())
        .zip(d_quads.iter_mut())
    {
        let p0 = _mm512_loadu_si512(s0);
        let p1 = _mm512_loadu_si512(s1);
        let p2 = _mm512_loadu_si512(s2);
        let p3 = _mm512_loadu_si512(s3);

        let u01_0 = _mm512_permutex2var_epi8(p0, idx0, p1);
        let u01_1 = _mm512_permutex2var_epi8(p0, idx1, p1);
        let u23_0 = _mm512_permutex2var_epi8(p2, idx0, p3);
        let u23_1 = _mm512_permutex2var_epi8(p2, idx1, p3);

        _mm512_storeu_si512(d0, _mm512_permutex2var_epi16(u01_0, w0, u23_0));
        _mm512_storeu_si512(d1, _mm512_permutex2var_epi16(u01_0, w1, u23_0));
        _mm512_storeu_si512(d2, _mm512_permutex2var_epi16(u01_1, w0, u23_1));
        _mm512_storeu_si512(d3, _mm512_permutex2var_epi16(u01_1, w1, u23_1));
    }
    n
}

#[cfg(feature = "avx512")]
#[attune(wrap, import_intrinsics)]
pub(super) fn bss8_encode_avx512(
    _t: X64V4xToken,
    src: &[u8],
    planes: &mut [&mut [u8]; 8],
) -> usize {
    let idx03 = _mm512_loadu_si512(&BSS8_ENC_03);
    let idx47 = _mm512_loadu_si512(&BSS8_ENC_47);
    let n = planes[0].len() & !63;
    let k = n / 64;
    let (s_octs, _) = src[..n * 8].as_chunks::<64>().0.as_chunks::<8>();
    let [p0, p1, p2, p3, p4, p5, p6, p7] = planes;
    let (c0, _) = p0[..n].as_chunks_mut::<64>();
    let (c1, _) = p1[..n].as_chunks_mut::<64>();
    let (c2, _) = p2[..n].as_chunks_mut::<64>();
    let (c3, _) = p3[..n].as_chunks_mut::<64>();
    let (c4, _) = p4[..n].as_chunks_mut::<64>();
    let (c5, _) = p5[..n].as_chunks_mut::<64>();
    let (c6, _) = p6[..n].as_chunks_mut::<64>();
    let (c7, _) = p7[..n].as_chunks_mut::<64>();
    if s_octs.len() < k
        || c0.len() < k
        || c1.len() < k
        || c2.len() < k
        || c3.len() < k
        || c4.len() < k
        || c5.len() < k
        || c6.len() < k
        || c7.len() < k
    {
        return 0;
    }
    for j in 0..k {
        let [s0, s1, s2, s3, s4, s5, s6, s7] = &s_octs[j];
        let v0 = _mm512_loadu_si512(s0);
        let v1 = _mm512_loadu_si512(s1);
        let v2 = _mm512_loadu_si512(s2);
        let v3 = _mm512_loadu_si512(s3);
        let v4 = _mm512_loadu_si512(s4);
        let v5 = _mm512_loadu_si512(s5);
        let v6 = _mm512_loadu_si512(s6);
        let v7 = _mm512_loadu_si512(s7);

        // Low 4 planes (b0..b3)
        let g0 = _mm512_permutex2var_epi8(v0, idx03, v1);
        let g1 = _mm512_permutex2var_epi8(v2, idx03, v3);
        let g2 = _mm512_permutex2var_epi8(v4, idx03, v5);
        let g3 = _mm512_permutex2var_epi8(v6, idx03, v7);
        let a0 = _mm512_shuffle_i64x2::<0x44>(g0, g1);
        let a1 = _mm512_shuffle_i64x2::<0x44>(g2, g3);
        let b0 = _mm512_shuffle_i64x2::<0xEE>(g0, g1);
        let b1 = _mm512_shuffle_i64x2::<0xEE>(g2, g3);
        _mm512_storeu_si512(&mut c0[j], _mm512_shuffle_i64x2::<0x88>(a0, a1));
        _mm512_storeu_si512(&mut c1[j], _mm512_shuffle_i64x2::<0xDD>(a0, a1));
        _mm512_storeu_si512(&mut c2[j], _mm512_shuffle_i64x2::<0x88>(b0, b1));
        _mm512_storeu_si512(&mut c3[j], _mm512_shuffle_i64x2::<0xDD>(b0, b1));

        // High 4 planes (b4..b7)
        let h0 = _mm512_permutex2var_epi8(v0, idx47, v1);
        let h1 = _mm512_permutex2var_epi8(v2, idx47, v3);
        let h2 = _mm512_permutex2var_epi8(v4, idx47, v5);
        let h3 = _mm512_permutex2var_epi8(v6, idx47, v7);
        let c0v = _mm512_shuffle_i64x2::<0x44>(h0, h1);
        let c1v = _mm512_shuffle_i64x2::<0x44>(h2, h3);
        let d0v = _mm512_shuffle_i64x2::<0xEE>(h0, h1);
        let d1v = _mm512_shuffle_i64x2::<0xEE>(h2, h3);
        _mm512_storeu_si512(&mut c4[j], _mm512_shuffle_i64x2::<0x88>(c0v, c1v));
        _mm512_storeu_si512(&mut c5[j], _mm512_shuffle_i64x2::<0xDD>(c0v, c1v));
        _mm512_storeu_si512(&mut c6[j], _mm512_shuffle_i64x2::<0x88>(d0v, d1v));
        _mm512_storeu_si512(&mut c7[j], _mm512_shuffle_i64x2::<0xDD>(d0v, d1v));
    }
    n
}

#[cfg(feature = "avx512")]
#[attune(wrap, import_intrinsics)]
pub(super) fn bss8_decode_avx512(_t: X64V4xToken, planes: [&[u8]; 8], dst: &mut [u8]) -> usize {
    let dec0 = _mm512_loadu_si512(&BSS8_DEC_0);
    let dec1 = _mm512_loadu_si512(&BSS8_DEC_1);
    let n = planes[0].len() & !63;
    let k = n / 64;
    let (c0, _) = planes[0][..n].as_chunks::<64>();
    let (c1, _) = planes[1][..n].as_chunks::<64>();
    let (c2, _) = planes[2][..n].as_chunks::<64>();
    let (c3, _) = planes[3][..n].as_chunks::<64>();
    let (c4, _) = planes[4][..n].as_chunks::<64>();
    let (c5, _) = planes[5][..n].as_chunks::<64>();
    let (c6, _) = planes[6][..n].as_chunks::<64>();
    let (c7, _) = planes[7][..n].as_chunks::<64>();
    let (d_octs, _) = dst[..n * 8].as_chunks_mut::<64>().0.as_chunks_mut::<8>();
    if d_octs.len() < k
        || c0.len() < k
        || c1.len() < k
        || c2.len() < k
        || c3.len() < k
        || c4.len() < k
        || c5.len() < k
        || c6.len() < k
        || c7.len() < k
    {
        return 0;
    }
    for j in 0..k {
        let p0 = _mm512_loadu_si512(&c0[j]);
        let p1 = _mm512_loadu_si512(&c1[j]);
        let p2 = _mm512_loadu_si512(&c2[j]);
        let p3 = _mm512_loadu_si512(&c3[j]);
        let p4 = _mm512_loadu_si512(&c4[j]);
        let p5 = _mm512_loadu_si512(&c5[j]);
        let p6 = _mm512_loadu_si512(&c6[j]);
        let p7 = _mm512_loadu_si512(&c7[j]);

        // Transpose 4x4 of 128-bit lanes -> lo[q] holds planes 0..3 for 16-elem quarter q.
        let a0 = _mm512_shuffle_i64x2::<0x44>(p0, p1);
        let a1 = _mm512_shuffle_i64x2::<0x44>(p2, p3);
        let b0 = _mm512_shuffle_i64x2::<0xEE>(p0, p1);
        let b1 = _mm512_shuffle_i64x2::<0xEE>(p2, p3);
        let lo0 = _mm512_shuffle_i64x2::<0x88>(a0, a1);
        let lo1 = _mm512_shuffle_i64x2::<0xDD>(a0, a1);
        let lo2 = _mm512_shuffle_i64x2::<0x88>(b0, b1);
        let lo3 = _mm512_shuffle_i64x2::<0xDD>(b0, b1);

        let c0v = _mm512_shuffle_i64x2::<0x44>(p4, p5);
        let c1v = _mm512_shuffle_i64x2::<0x44>(p6, p7);
        let d0v = _mm512_shuffle_i64x2::<0xEE>(p4, p5);
        let d1v = _mm512_shuffle_i64x2::<0xEE>(p6, p7);
        let hi0 = _mm512_shuffle_i64x2::<0x88>(c0v, c1v);
        let hi1 = _mm512_shuffle_i64x2::<0xDD>(c0v, c1v);
        let hi2 = _mm512_shuffle_i64x2::<0x88>(d0v, d1v);
        let hi3 = _mm512_shuffle_i64x2::<0xDD>(d0v, d1v);

        let [d0, d1, d2, d3, d4, d5, d6, d7] = &mut d_octs[j];
        _mm512_storeu_si512(d0, _mm512_permutex2var_epi8(lo0, dec0, hi0));
        _mm512_storeu_si512(d1, _mm512_permutex2var_epi8(lo0, dec1, hi0));
        _mm512_storeu_si512(d2, _mm512_permutex2var_epi8(lo1, dec0, hi1));
        _mm512_storeu_si512(d3, _mm512_permutex2var_epi8(lo1, dec1, hi1));
        _mm512_storeu_si512(d4, _mm512_permutex2var_epi8(lo2, dec0, hi2));
        _mm512_storeu_si512(d5, _mm512_permutex2var_epi8(lo2, dec1, hi2));
        _mm512_storeu_si512(d6, _mm512_permutex2var_epi8(lo3, dec0, hi3));
        _mm512_storeu_si512(d7, _mm512_permutex2var_epi8(lo3, dec1, hi3));
    }
    n
}

#[cfg(feature = "avx512")]
#[attune(wrap, import_intrinsics)]
pub(super) fn zsplit_bf16_avx512(
    _t: X64V4xToken,
    src: &[u8],
    exp: &mut [u8],
    sm: &mut [u8],
) -> usize {
    let idx_lo = _mm512_loadu_si512(&BSS2_ENC_LO);
    let idx_hi = _mm512_loadu_si512(&BSS2_ENC_HI);
    let m7f = _mm512_set1_epi8(0x7F);
    let m80 = _mm512_set1_epi8(-128i8);
    let m01 = _mm512_set1_epi8(1);
    let n = exp.len() & !63;
    let (s_pairs, _) = src[..n * 2].as_chunks::<64>().0.as_chunks::<2>();
    let (exp_c, _) = exp[..n].as_chunks_mut::<64>();
    let (sm_c, _) = sm[..n].as_chunks_mut::<64>();
    for (([sa, sb], e), s) in s_pairs.iter().zip(exp_c.iter_mut()).zip(sm_c.iter_mut()) {
        let a = _mm512_loadu_si512(sa);
        let b = _mm512_loadu_si512(sb);
        let lo = _mm512_permutex2var_epi8(a, idx_lo, b);
        let hi = _mm512_permutex2var_epi8(a, idx_hi, b);
        let e_hi = _mm512_slli_epi16::<1>(_mm512_and_si512(hi, m7f));
        let e_lo = _mm512_and_si512(_mm512_srli_epi16::<7>(lo), m01);
        _mm512_storeu_si512(e, _mm512_or_si512(e_hi, e_lo));
        _mm512_storeu_si512(
            s,
            _mm512_or_si512(_mm512_and_si512(hi, m80), _mm512_and_si512(lo, m7f)),
        );
    }
    n
}

#[cfg(feature = "avx512")]
#[attune(wrap, import_intrinsics)]
pub(super) fn zjoin_bf16_avx512(_t: X64V4xToken, exp: &[u8], sm: &[u8], dst: &mut [u8]) -> usize {
    let idx0 = _mm512_loadu_si512(&BSS2_DEC_0);
    let idx1 = _mm512_loadu_si512(&BSS2_DEC_1);
    let m7f = _mm512_set1_epi8(0x7F);
    let m80 = _mm512_set1_epi8(-128i8);
    let n = exp.len() & !63;
    let (exp_c, _) = exp[..n].as_chunks::<64>();
    let (sm_c, _) = sm[..n].as_chunks::<64>();
    let (d_pairs, _) = dst[..n * 2].as_chunks_mut::<64>().0.as_chunks_mut::<2>();
    for ((e, s), [da, db]) in exp_c.iter().zip(sm_c.iter()).zip(d_pairs.iter_mut()) {
        let ev = _mm512_loadu_si512(e);
        let sv = _mm512_loadu_si512(s);
        let lo = _mm512_or_si512(
            _mm512_and_si512(_mm512_slli_epi16::<7>(ev), m80),
            _mm512_and_si512(sv, m7f),
        );
        let hi = _mm512_or_si512(
            _mm512_and_si512(sv, m80),
            _mm512_and_si512(_mm512_srli_epi16::<1>(ev), m7f),
        );
        _mm512_storeu_si512(da, _mm512_permutex2var_epi8(lo, idx0, hi));
        _mm512_storeu_si512(db, _mm512_permutex2var_epi8(lo, idx1, hi));
    }
    n
}

#[cfg(feature = "avx512")]
#[attune(wrap, import_intrinsics)]
pub(super) fn zsplit_f32_avx512(
    _t: X64V4xToken,
    src: &[u8],
    exp: &mut [u8],
    sm_hi: &mut [u8],
    m_mid: &mut [u8],
    m_lo: &mut [u8],
) -> usize {
    let idx01 = _mm512_loadu_si512(&BSS4_ENC_01);
    let idx23 = _mm512_loadu_si512(&BSS4_ENC_23);
    let m7f = _mm512_set1_epi8(0x7F);
    let m80 = _mm512_set1_epi8(-128i8);
    let m01 = _mm512_set1_epi8(1);
    let n = exp.len() & !63;
    let (s_quads, _) = src[..n * 4].as_chunks::<64>().0.as_chunks::<4>();
    let (c_exp, _) = exp[..n].as_chunks_mut::<64>();
    let (c_sm, _) = sm_hi[..n].as_chunks_mut::<64>();
    let (c_mid, _) = m_mid[..n].as_chunks_mut::<64>();
    let (c_lo, _) = m_lo[..n].as_chunks_mut::<64>();
    for (((([s0, s1, s2, s3], de), ds), dm), dl) in s_quads
        .iter()
        .zip(c_exp.iter_mut())
        .zip(c_sm.iter_mut())
        .zip(c_mid.iter_mut())
        .zip(c_lo.iter_mut())
    {
        let v0 = _mm512_loadu_si512(s0);
        let v1 = _mm512_loadu_si512(s1);
        let v2 = _mm512_loadu_si512(s2);
        let v3 = _mm512_loadu_si512(s3);

        let a01 = _mm512_permutex2var_epi8(v0, idx01, v1);
        let b01 = _mm512_permutex2var_epi8(v2, idx01, v3);
        let a23 = _mm512_permutex2var_epi8(v0, idx23, v1);
        let b23 = _mm512_permutex2var_epi8(v2, idx23, v3);

        let p0 = _mm512_shuffle_i64x2::<0x44>(a01, b01); // m_lo
        let p1 = _mm512_shuffle_i64x2::<0xEE>(a01, b01); // m_mid
        let p2 = _mm512_shuffle_i64x2::<0x44>(a23, b23); // [e0:1 | m_hi:7]
        let p3 = _mm512_shuffle_i64x2::<0xEE>(a23, b23); // [s:1 | e7..1:7]

        let e_hi = _mm512_slli_epi16::<1>(_mm512_and_si512(p3, m7f));
        let e_lo = _mm512_and_si512(_mm512_srli_epi16::<7>(p2), m01);
        _mm512_storeu_si512(de, _mm512_or_si512(e_hi, e_lo));
        _mm512_storeu_si512(
            ds,
            _mm512_or_si512(_mm512_and_si512(p3, m80), _mm512_and_si512(p2, m7f)),
        );
        _mm512_storeu_si512(dm, p1);
        _mm512_storeu_si512(dl, p0);
    }
    n
}

#[cfg(feature = "avx512")]
#[attune(wrap, import_intrinsics)]
pub(super) fn zjoin_f32_avx512(
    _t: X64V4xToken,
    exp: &[u8],
    sm_hi: &[u8],
    m_mid: &[u8],
    m_lo: &[u8],
    dst: &mut [u8],
) -> usize {
    let idx0 = _mm512_loadu_si512(&BSS2_DEC_0);
    let idx1 = _mm512_loadu_si512(&BSS2_DEC_1);
    let w0 = _mm512_loadu_si512(&BSS4_DEC_W0);
    let w1 = _mm512_loadu_si512(&BSS4_DEC_W1);
    let m7f = _mm512_set1_epi8(0x7F);
    let m80 = _mm512_set1_epi8(-128i8);
    let n = exp.len() & !63;
    let (c_exp, _) = exp[..n].as_chunks::<64>();
    let (c_sm, _) = sm_hi[..n].as_chunks::<64>();
    let (c_mid, _) = m_mid[..n].as_chunks::<64>();
    let (c_lo, _) = m_lo[..n].as_chunks::<64>();
    let (d_quads, _) = dst[..n * 4].as_chunks_mut::<64>().0.as_chunks_mut::<4>();
    for ((((se, ss), sm), sl), [d0, d1, d2, d3]) in c_exp
        .iter()
        .zip(c_sm.iter())
        .zip(c_mid.iter())
        .zip(c_lo.iter())
        .zip(d_quads.iter_mut())
    {
        let ev = _mm512_loadu_si512(se);
        let sv = _mm512_loadu_si512(ss);
        let p1 = _mm512_loadu_si512(sm);
        let p0 = _mm512_loadu_si512(sl);

        let p2 = _mm512_or_si512(
            _mm512_and_si512(_mm512_slli_epi16::<7>(ev), m80),
            _mm512_and_si512(sv, m7f),
        );
        let p3 = _mm512_or_si512(
            _mm512_and_si512(sv, m80),
            _mm512_and_si512(_mm512_srli_epi16::<1>(ev), m7f),
        );

        let u01_0 = _mm512_permutex2var_epi8(p0, idx0, p1);
        let u01_1 = _mm512_permutex2var_epi8(p0, idx1, p1);
        let u23_0 = _mm512_permutex2var_epi8(p2, idx0, p3);
        let u23_1 = _mm512_permutex2var_epi8(p2, idx1, p3);

        _mm512_storeu_si512(d0, _mm512_permutex2var_epi16(u01_0, w0, u23_0));
        _mm512_storeu_si512(d1, _mm512_permutex2var_epi16(u01_0, w1, u23_0));
        _mm512_storeu_si512(d2, _mm512_permutex2var_epi16(u01_1, w0, u23_1));
        _mm512_storeu_si512(d3, _mm512_permutex2var_epi16(u01_1, w1, u23_1));
    }
    n
}

#[cfg(feature = "avx512")]
#[attune(wrap, import_intrinsics)]
pub(super) fn zigzag_encode_i8_avx512(_t: X64V4xToken, src: &[u8], dst: &mut [u8]) -> usize {
    let zero = _mm512_setzero_si512();
    let n = src.len() & !63;
    let (src_c, _) = src[..n].as_chunks::<64>();
    let (dst_c, _) = dst[..n].as_chunks_mut::<64>();
    for (s, d) in src_c.iter().zip(dst_c.iter_mut()) {
        let v = _mm512_loadu_si512(s);
        let sign = _mm512_movm_epi8(_mm512_cmpgt_epi8_mask(zero, v));
        _mm512_storeu_si512(d, _mm512_xor_si512(_mm512_add_epi8(v, v), sign));
    }
    n
}

#[cfg(feature = "avx512")]
#[attune(wrap, import_intrinsics)]
pub(super) fn zigzag_decode_i8_avx512(_t: X64V4xToken, src: &[u8], dst: &mut [u8]) -> usize {
    let zero = _mm512_setzero_si512();
    let m7f = _mm512_set1_epi8(0x7F);
    let m01 = _mm512_set1_epi8(1);
    let n = src.len() & !63;
    let (src_c, _) = src[..n].as_chunks::<64>();
    let (dst_c, _) = dst[..n].as_chunks_mut::<64>();
    for (s, d) in src_c.iter().zip(dst_c.iter_mut()) {
        let v = _mm512_loadu_si512(s);
        let shr = _mm512_and_si512(_mm512_srli_epi16::<1>(v), m7f);
        let neg = _mm512_sub_epi8(zero, _mm512_and_si512(v, m01));
        _mm512_storeu_si512(d, _mm512_xor_si512(shr, neg));
    }
    n
}

#[cfg(feature = "avx512")]
#[attune(wrap, import_intrinsics)]
pub(super) fn delta_encode_u8_avx512(_t: X64V4xToken, src: &[u8], dst: &mut [u8]) -> usize {
    if src.len() < 65 {
        return 0;
    }
    dst[0] = src[0];
    let end = 1 + ((src.len() - 1) & !63);
    let (cur_c, _) = src[1..end].as_chunks::<64>();
    let (prev_c, _) = src[..end - 1].as_chunks::<64>();
    let (dst_c, _) = dst[1..end].as_chunks_mut::<64>();
    for ((cur, prev), d) in cur_c.iter().zip(prev_c.iter()).zip(dst_c.iter_mut()) {
        _mm512_storeu_si512(
            d,
            _mm512_sub_epi8(_mm512_loadu_si512(cur), _mm512_loadu_si512(prev)),
        );
    }
    end
}

#[cfg(feature = "avx512")]
#[attune(wrap, import_intrinsics)]
pub(super) fn delta_decode_u8_avx512(_t: X64V4xToken, src: &[u8], dst: &mut [u8]) -> usize {
    let n = src.len() & !63;
    if n == 0 {
        return 0;
    }
    let bcast15 = _mm_set1_epi8(15);
    let mut carry = _mm_setzero_si128();
    let (src_c, _) = src[..n].as_chunks::<64>();
    let (dst_q, _) = dst[..n].as_chunks_mut::<16>().0.as_chunks_mut::<4>();
    for (s, [d0, d1, d2, d3]) in src_c.iter().zip(dst_q.iter_mut()) {
        let mut v = _mm512_loadu_si512(s);
        // Kogge-Stone parallel byte prefix sum inside all four 128-bit lanes at once.
        v = _mm512_add_epi8(v, _mm512_bslli_epi128::<1>(v));
        v = _mm512_add_epi8(v, _mm512_bslli_epi128::<2>(v));
        v = _mm512_add_epi8(v, _mm512_bslli_epi128::<4>(v));
        v = _mm512_add_epi8(v, _mm512_bslli_epi128::<8>(v));

        let l0 = _mm_add_epi8(_mm512_castsi512_si128(v), carry);
        let c0 = _mm_shuffle_epi8(l0, bcast15);
        let l1 = _mm_add_epi8(_mm512_extracti32x4_epi32::<1>(v), c0);
        let c1 = _mm_shuffle_epi8(l1, bcast15);
        let l2 = _mm_add_epi8(_mm512_extracti32x4_epi32::<2>(v), c1);
        let c2 = _mm_shuffle_epi8(l2, bcast15);
        let l3 = _mm_add_epi8(_mm512_extracti32x4_epi32::<3>(v), c2);
        carry = _mm_shuffle_epi8(l3, bcast15);

        _mm_storeu_si128(d0, l0);
        _mm_storeu_si128(d1, l1);
        _mm_storeu_si128(d2, l2);
        _mm_storeu_si128(d3, l3);
    }
    n
}

// ============================================================================
// x86_64 AVX2 (X64V3Token)
// ============================================================================

#[attune(wrap, import_intrinsics)]
pub(super) fn bss2_encode_avx2(_t: X64V3Token, src: &[u8], lo: &mut [u8], hi: &mut [u8]) -> usize {
    let shuf = _mm256_setr_epi8(
        0, 2, 4, 6, 8, 10, 12, 14, 1, 3, 5, 7, 9, 11, 13, 15, 0, 2, 4, 6, 8, 10, 12, 14, 1, 3, 5,
        7, 9, 11, 13, 15,
    );
    let n = lo.len() & !31;
    let (s_pairs, _) = src[..n * 2].as_chunks::<32>().0.as_chunks::<2>();
    let (lo_c, _) = lo[..n].as_chunks_mut::<32>();
    let (hi_c, _) = hi[..n].as_chunks_mut::<32>();
    for (([sa, sb], l), h) in s_pairs.iter().zip(lo_c.iter_mut()).zip(hi_c.iter_mut()) {
        let sa = _mm256_shuffle_epi8(_mm256_loadu_si256(sa), shuf);
        let sb = _mm256_shuffle_epi8(_mm256_loadu_si256(sb), shuf);
        _mm256_storeu_si256(
            l,
            _mm256_permute4x64_epi64::<0xD8>(_mm256_unpacklo_epi64(sa, sb)),
        );
        _mm256_storeu_si256(
            h,
            _mm256_permute4x64_epi64::<0xD8>(_mm256_unpackhi_epi64(sa, sb)),
        );
    }
    n
}

#[attune(wrap, import_intrinsics)]
pub(super) fn bss2_decode_avx2(_t: X64V3Token, lo: &[u8], hi: &[u8], dst: &mut [u8]) -> usize {
    let n = lo.len() & !31;
    let (lo_c, _) = lo[..n].as_chunks::<32>();
    let (hi_c, _) = hi[..n].as_chunks::<32>();
    let (d_pairs, _) = dst[..n * 2].as_chunks_mut::<32>().0.as_chunks_mut::<2>();
    for ((l, h), [da, db]) in lo_c.iter().zip(hi_c.iter()).zip(d_pairs.iter_mut()) {
        let lv = _mm256_loadu_si256(l);
        let hv = _mm256_loadu_si256(h);
        let u0 = _mm256_unpacklo_epi8(lv, hv);
        let u1 = _mm256_unpackhi_epi8(lv, hv);
        _mm256_storeu_si256(da, _mm256_permute2x128_si256::<0x20>(u0, u1));
        _mm256_storeu_si256(db, _mm256_permute2x128_si256::<0x31>(u0, u1));
    }
    n
}

#[attune(wrap, import_intrinsics)]
pub(super) fn bss4_encode_avx2(
    _t: X64V3Token,
    src: &[u8],
    b0: &mut [u8],
    b1: &mut [u8],
    b2: &mut [u8],
    b3: &mut [u8],
) -> usize {
    let shuf = _mm256_setr_epi8(
        0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15, 0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10,
        14, 3, 7, 11, 15,
    );
    let idx = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
    let n = b0.len() & !31;
    let (s_quads, _) = src[..n * 4].as_chunks::<32>().0.as_chunks::<4>();
    let (c0, _) = b0[..n].as_chunks_mut::<32>();
    let (c1, _) = b1[..n].as_chunks_mut::<32>();
    let (c2, _) = b2[..n].as_chunks_mut::<32>();
    let (c3, _) = b3[..n].as_chunks_mut::<32>();
    for (((([s0, s1, s2, s3], d0), d1), d2), d3) in s_quads
        .iter()
        .zip(c0.iter_mut())
        .zip(c1.iter_mut())
        .zip(c2.iter_mut())
        .zip(c3.iter_mut())
    {
        let v0 = _mm256_shuffle_epi8(_mm256_loadu_si256(s0), shuf);
        let v1 = _mm256_shuffle_epi8(_mm256_loadu_si256(s1), shuf);
        let v2 = _mm256_shuffle_epi8(_mm256_loadu_si256(s2), shuf);
        let v3 = _mm256_shuffle_epi8(_mm256_loadu_si256(s3), shuf);
        let t01_lo = _mm256_unpacklo_epi32(v0, v1);
        let t01_hi = _mm256_unpackhi_epi32(v0, v1);
        let t23_lo = _mm256_unpacklo_epi32(v2, v3);
        let t23_hi = _mm256_unpackhi_epi32(v2, v3);

        _mm256_storeu_si256(
            d0,
            _mm256_permutevar8x32_epi32(_mm256_unpacklo_epi64(t01_lo, t23_lo), idx),
        );
        _mm256_storeu_si256(
            d1,
            _mm256_permutevar8x32_epi32(_mm256_unpackhi_epi64(t01_lo, t23_lo), idx),
        );
        _mm256_storeu_si256(
            d2,
            _mm256_permutevar8x32_epi32(_mm256_unpacklo_epi64(t01_hi, t23_hi), idx),
        );
        _mm256_storeu_si256(
            d3,
            _mm256_permutevar8x32_epi32(_mm256_unpackhi_epi64(t01_hi, t23_hi), idx),
        );
    }
    n
}

#[attune(wrap, import_intrinsics)]
pub(super) fn bss4_decode_avx2(
    _t: X64V3Token,
    b0: &[u8],
    b1: &[u8],
    b2: &[u8],
    b3: &[u8],
    dst: &mut [u8],
) -> usize {
    let n = b0.len() & !31;
    let (c0, _) = b0[..n].as_chunks::<32>();
    let (c1, _) = b1[..n].as_chunks::<32>();
    let (c2, _) = b2[..n].as_chunks::<32>();
    let (c3, _) = b3[..n].as_chunks::<32>();
    let (d_quads, _) = dst[..n * 4].as_chunks_mut::<32>().0.as_chunks_mut::<4>();
    for ((((s0, s1), s2), s3), [d0, d1, d2, d3]) in c0
        .iter()
        .zip(c1.iter())
        .zip(c2.iter())
        .zip(c3.iter())
        .zip(d_quads.iter_mut())
    {
        let p0 = _mm256_loadu_si256(s0);
        let p1 = _mm256_loadu_si256(s1);
        let p2 = _mm256_loadu_si256(s2);
        let p3 = _mm256_loadu_si256(s3);

        let u01_lo = _mm256_unpacklo_epi8(p0, p1);
        let u01_hi = _mm256_unpackhi_epi8(p0, p1);
        let u23_lo = _mm256_unpacklo_epi8(p2, p3);
        let u23_hi = _mm256_unpackhi_epi8(p2, p3);

        let q0 = _mm256_unpacklo_epi16(u01_lo, u23_lo);
        let q1 = _mm256_unpackhi_epi16(u01_lo, u23_lo);
        let q2 = _mm256_unpacklo_epi16(u01_hi, u23_hi);
        let q3 = _mm256_unpackhi_epi16(u01_hi, u23_hi);

        _mm256_storeu_si256(d0, _mm256_permute2x128_si256::<0x20>(q0, q1));
        _mm256_storeu_si256(d1, _mm256_permute2x128_si256::<0x20>(q2, q3));
        _mm256_storeu_si256(d2, _mm256_permute2x128_si256::<0x31>(q0, q1));
        _mm256_storeu_si256(d3, _mm256_permute2x128_si256::<0x31>(q2, q3));
    }
    n
}

#[attune(wrap, import_intrinsics)]
pub(super) fn bss8_encode_avx2(_t: X64V3Token, src: &[u8], planes: &mut [&mut [u8]; 8]) -> usize {
    let shuf = _mm256_setr_epi8(
        0, 8, 1, 9, 2, 10, 3, 11, 4, 12, 5, 13, 6, 14, 7, 15, 0, 8, 1, 9, 2, 10, 3, 11, 4, 12, 5,
        13, 6, 14, 7, 15,
    );
    let n = planes[0].len() & !15;
    let k = n / 16;
    let (s_quads, _) = src[..n * 8].as_chunks::<32>().0.as_chunks::<4>();
    let [p0, p1, p2, p3, p4, p5, p6, p7] = planes;
    let (c0, _) = p0[..n].as_chunks_mut::<16>();
    let (c1, _) = p1[..n].as_chunks_mut::<16>();
    let (c2, _) = p2[..n].as_chunks_mut::<16>();
    let (c3, _) = p3[..n].as_chunks_mut::<16>();
    let (c4, _) = p4[..n].as_chunks_mut::<16>();
    let (c5, _) = p5[..n].as_chunks_mut::<16>();
    let (c6, _) = p6[..n].as_chunks_mut::<16>();
    let (c7, _) = p7[..n].as_chunks_mut::<16>();
    if s_quads.len() < k
        || c0.len() < k
        || c1.len() < k
        || c2.len() < k
        || c3.len() < k
        || c4.len() < k
        || c5.len() < k
        || c6.len() < k
        || c7.len() < k
    {
        return 0;
    }
    for j in 0..k {
        let [s0, s1, s2, s3] = &s_quads[j];
        let v0 = _mm256_loadu_si256(s0);
        let v1 = _mm256_loadu_si256(s1);
        let v2 = _mm256_loadu_si256(s2);
        let v3 = _mm256_loadu_si256(s3);

        // Pair 128-bit lanes so lane0 holds elems 0..8 and lane1 holds elems 8..16 in order.
        let a0 = _mm256_shuffle_epi8(_mm256_permute2x128_si256::<0x20>(v0, v2), shuf);
        let a1 = _mm256_shuffle_epi8(_mm256_permute2x128_si256::<0x31>(v0, v2), shuf);
        let a2 = _mm256_shuffle_epi8(_mm256_permute2x128_si256::<0x20>(v1, v3), shuf);
        let a3 = _mm256_shuffle_epi8(_mm256_permute2x128_si256::<0x31>(v1, v3), shuf);

        let t01_lo = _mm256_unpacklo_epi16(a0, a1);
        let t01_hi = _mm256_unpackhi_epi16(a0, a1);
        let t23_lo = _mm256_unpacklo_epi16(a2, a3);
        let t23_hi = _mm256_unpackhi_epi16(a2, a3);

        let u01 = _mm256_permute4x64_epi64::<0xD8>(_mm256_unpacklo_epi32(t01_lo, t23_lo));
        let u23 = _mm256_permute4x64_epi64::<0xD8>(_mm256_unpackhi_epi32(t01_lo, t23_lo));
        let u45 = _mm256_permute4x64_epi64::<0xD8>(_mm256_unpacklo_epi32(t01_hi, t23_hi));
        let u67 = _mm256_permute4x64_epi64::<0xD8>(_mm256_unpackhi_epi32(t01_hi, t23_hi));

        _mm_storeu_si128(&mut c0[j], _mm256_castsi256_si128(u01));
        _mm_storeu_si128(&mut c1[j], _mm256_extracti128_si256::<1>(u01));
        _mm_storeu_si128(&mut c2[j], _mm256_castsi256_si128(u23));
        _mm_storeu_si128(&mut c3[j], _mm256_extracti128_si256::<1>(u23));
        _mm_storeu_si128(&mut c4[j], _mm256_castsi256_si128(u45));
        _mm_storeu_si128(&mut c5[j], _mm256_extracti128_si256::<1>(u45));
        _mm_storeu_si128(&mut c6[j], _mm256_castsi256_si128(u67));
        _mm_storeu_si128(&mut c7[j], _mm256_extracti128_si256::<1>(u67));
    }
    n
}

#[attune(wrap, import_intrinsics)]
pub(super) fn bss8_decode_avx2(_t: X64V3Token, planes: [&[u8]; 8], dst: &mut [u8]) -> usize {
    let n = planes[0].len() & !31;
    let k = n / 32;
    let (c0, _) = planes[0][..n].as_chunks::<32>();
    let (c1, _) = planes[1][..n].as_chunks::<32>();
    let (c2, _) = planes[2][..n].as_chunks::<32>();
    let (c3, _) = planes[3][..n].as_chunks::<32>();
    let (c4, _) = planes[4][..n].as_chunks::<32>();
    let (c5, _) = planes[5][..n].as_chunks::<32>();
    let (c6, _) = planes[6][..n].as_chunks::<32>();
    let (c7, _) = planes[7][..n].as_chunks::<32>();
    let (d_octs, _) = dst[..n * 8].as_chunks_mut::<32>().0.as_chunks_mut::<8>();
    if d_octs.len() < k
        || c0.len() < k
        || c1.len() < k
        || c2.len() < k
        || c3.len() < k
        || c4.len() < k
        || c5.len() < k
        || c6.len() < k
        || c7.len() < k
    {
        return 0;
    }
    for j in 0..k {
        let p0 = _mm256_loadu_si256(&c0[j]);
        let p1 = _mm256_loadu_si256(&c1[j]);
        let p2 = _mm256_loadu_si256(&c2[j]);
        let p3 = _mm256_loadu_si256(&c3[j]);
        let p4 = _mm256_loadu_si256(&c4[j]);
        let p5 = _mm256_loadu_si256(&c5[j]);
        let p6 = _mm256_loadu_si256(&c6[j]);
        let p7 = _mm256_loadu_si256(&c7[j]);

        let a01_l = _mm256_unpacklo_epi8(p0, p1);
        let a01_h = _mm256_unpackhi_epi8(p0, p1);
        let a23_l = _mm256_unpacklo_epi8(p2, p3);
        let a23_h = _mm256_unpackhi_epi8(p2, p3);
        let a45_l = _mm256_unpacklo_epi8(p4, p5);
        let a45_h = _mm256_unpackhi_epi8(p4, p5);
        let a67_l = _mm256_unpacklo_epi8(p6, p7);
        let a67_h = _mm256_unpackhi_epi8(p6, p7);

        let lo0 = _mm256_unpacklo_epi16(a01_l, a23_l);
        let lo1 = _mm256_unpackhi_epi16(a01_l, a23_l);
        let lo2 = _mm256_unpacklo_epi16(a01_h, a23_h);
        let lo3 = _mm256_unpackhi_epi16(a01_h, a23_h);
        let hi0 = _mm256_unpacklo_epi16(a45_l, a67_l);
        let hi1 = _mm256_unpackhi_epi16(a45_l, a67_l);
        let hi2 = _mm256_unpacklo_epi16(a45_h, a67_h);
        let hi3 = _mm256_unpackhi_epi16(a45_h, a67_h);

        let [d0, d1, d2, d3, d4, d5, d6, d7] = &mut d_octs[j];

        let r0 = _mm256_unpacklo_epi32(lo0, hi0);
        let r1 = _mm256_unpackhi_epi32(lo0, hi0);
        _mm256_storeu_si256(d0, _mm256_permute2x128_si256::<0x20>(r0, r1));
        _mm256_storeu_si256(d4, _mm256_permute2x128_si256::<0x31>(r0, r1));

        let r0 = _mm256_unpacklo_epi32(lo1, hi1);
        let r1 = _mm256_unpackhi_epi32(lo1, hi1);
        _mm256_storeu_si256(d1, _mm256_permute2x128_si256::<0x20>(r0, r1));
        _mm256_storeu_si256(d5, _mm256_permute2x128_si256::<0x31>(r0, r1));

        let r0 = _mm256_unpacklo_epi32(lo2, hi2);
        let r1 = _mm256_unpackhi_epi32(lo2, hi2);
        _mm256_storeu_si256(d2, _mm256_permute2x128_si256::<0x20>(r0, r1));
        _mm256_storeu_si256(d6, _mm256_permute2x128_si256::<0x31>(r0, r1));

        let r0 = _mm256_unpacklo_epi32(lo3, hi3);
        let r1 = _mm256_unpackhi_epi32(lo3, hi3);
        _mm256_storeu_si256(d3, _mm256_permute2x128_si256::<0x20>(r0, r1));
        _mm256_storeu_si256(d7, _mm256_permute2x128_si256::<0x31>(r0, r1));
    }
    n
}

#[attune(wrap, import_intrinsics)]
pub(super) fn zsplit_bf16_avx2(_t: X64V3Token, src: &[u8], exp: &mut [u8], sm: &mut [u8]) -> usize {
    let shuf = _mm256_setr_epi8(
        0, 2, 4, 6, 8, 10, 12, 14, 1, 3, 5, 7, 9, 11, 13, 15, 0, 2, 4, 6, 8, 10, 12, 14, 1, 3, 5,
        7, 9, 11, 13, 15,
    );
    let m7f = _mm256_set1_epi8(0x7F);
    let m80 = _mm256_set1_epi8(-128i8);
    let m01 = _mm256_set1_epi8(1);
    let n = exp.len() & !31;
    let (s_pairs, _) = src[..n * 2].as_chunks::<32>().0.as_chunks::<2>();
    let (exp_c, _) = exp[..n].as_chunks_mut::<32>();
    let (sm_c, _) = sm[..n].as_chunks_mut::<32>();
    for (([sa, sb], e), s) in s_pairs.iter().zip(exp_c.iter_mut()).zip(sm_c.iter_mut()) {
        let sa = _mm256_shuffle_epi8(_mm256_loadu_si256(sa), shuf);
        let sb = _mm256_shuffle_epi8(_mm256_loadu_si256(sb), shuf);
        let lo = _mm256_permute4x64_epi64::<0xD8>(_mm256_unpacklo_epi64(sa, sb));
        let hi = _mm256_permute4x64_epi64::<0xD8>(_mm256_unpackhi_epi64(sa, sb));
        let e_hi = _mm256_slli_epi16::<1>(_mm256_and_si256(hi, m7f));
        let e_lo = _mm256_and_si256(_mm256_srli_epi16::<7>(lo), m01);
        _mm256_storeu_si256(e, _mm256_or_si256(e_hi, e_lo));
        _mm256_storeu_si256(
            s,
            _mm256_or_si256(_mm256_and_si256(hi, m80), _mm256_and_si256(lo, m7f)),
        );
    }
    n
}

#[attune(wrap, import_intrinsics)]
pub(super) fn zjoin_bf16_avx2(_t: X64V3Token, exp: &[u8], sm: &[u8], dst: &mut [u8]) -> usize {
    let m7f = _mm256_set1_epi8(0x7F);
    let m80 = _mm256_set1_epi8(-128i8);
    let n = exp.len() & !31;
    let (exp_c, _) = exp[..n].as_chunks::<32>();
    let (sm_c, _) = sm[..n].as_chunks::<32>();
    let (d_pairs, _) = dst[..n * 2].as_chunks_mut::<32>().0.as_chunks_mut::<2>();
    for ((e, s), [da, db]) in exp_c.iter().zip(sm_c.iter()).zip(d_pairs.iter_mut()) {
        let ev = _mm256_loadu_si256(e);
        let sv = _mm256_loadu_si256(s);
        let lo = _mm256_or_si256(
            _mm256_and_si256(_mm256_slli_epi16::<7>(ev), m80),
            _mm256_and_si256(sv, m7f),
        );
        let hi = _mm256_or_si256(
            _mm256_and_si256(sv, m80),
            _mm256_and_si256(_mm256_srli_epi16::<1>(ev), m7f),
        );
        let u0 = _mm256_unpacklo_epi8(lo, hi);
        let u1 = _mm256_unpackhi_epi8(lo, hi);
        _mm256_storeu_si256(da, _mm256_permute2x128_si256::<0x20>(u0, u1));
        _mm256_storeu_si256(db, _mm256_permute2x128_si256::<0x31>(u0, u1));
    }
    n
}

#[attune(wrap, import_intrinsics)]
pub(super) fn zsplit_f32_avx2(
    _t: X64V3Token,
    src: &[u8],
    exp: &mut [u8],
    sm_hi: &mut [u8],
    m_mid: &mut [u8],
    m_lo: &mut [u8],
) -> usize {
    let shuf = _mm256_setr_epi8(
        0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15, 0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10,
        14, 3, 7, 11, 15,
    );
    let idx = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
    let m7f = _mm256_set1_epi8(0x7F);
    let m80 = _mm256_set1_epi8(-128i8);
    let m01 = _mm256_set1_epi8(1);
    let n = exp.len() & !31;
    let (s_quads, _) = src[..n * 4].as_chunks::<32>().0.as_chunks::<4>();
    let (c_exp, _) = exp[..n].as_chunks_mut::<32>();
    let (c_sm, _) = sm_hi[..n].as_chunks_mut::<32>();
    let (c_mid, _) = m_mid[..n].as_chunks_mut::<32>();
    let (c_lo, _) = m_lo[..n].as_chunks_mut::<32>();
    for (((([s0, s1, s2, s3], de), ds), dm), dl) in s_quads
        .iter()
        .zip(c_exp.iter_mut())
        .zip(c_sm.iter_mut())
        .zip(c_mid.iter_mut())
        .zip(c_lo.iter_mut())
    {
        let v0 = _mm256_shuffle_epi8(_mm256_loadu_si256(s0), shuf);
        let v1 = _mm256_shuffle_epi8(_mm256_loadu_si256(s1), shuf);
        let v2 = _mm256_shuffle_epi8(_mm256_loadu_si256(s2), shuf);
        let v3 = _mm256_shuffle_epi8(_mm256_loadu_si256(s3), shuf);
        let t01_lo = _mm256_unpacklo_epi32(v0, v1);
        let t01_hi = _mm256_unpackhi_epi32(v0, v1);
        let t23_lo = _mm256_unpacklo_epi32(v2, v3);
        let t23_hi = _mm256_unpackhi_epi32(v2, v3);

        let p0 = _mm256_permutevar8x32_epi32(_mm256_unpacklo_epi64(t01_lo, t23_lo), idx);
        let p1 = _mm256_permutevar8x32_epi32(_mm256_unpackhi_epi64(t01_lo, t23_lo), idx);
        let p2 = _mm256_permutevar8x32_epi32(_mm256_unpacklo_epi64(t01_hi, t23_hi), idx);
        let p3 = _mm256_permutevar8x32_epi32(_mm256_unpackhi_epi64(t01_hi, t23_hi), idx);

        let e_hi = _mm256_slli_epi16::<1>(_mm256_and_si256(p3, m7f));
        let e_lo = _mm256_and_si256(_mm256_srli_epi16::<7>(p2), m01);
        _mm256_storeu_si256(de, _mm256_or_si256(e_hi, e_lo));
        _mm256_storeu_si256(
            ds,
            _mm256_or_si256(_mm256_and_si256(p3, m80), _mm256_and_si256(p2, m7f)),
        );
        _mm256_storeu_si256(dm, p1);
        _mm256_storeu_si256(dl, p0);
    }
    n
}

#[attune(wrap, import_intrinsics)]
pub(super) fn zjoin_f32_avx2(
    _t: X64V3Token,
    exp: &[u8],
    sm_hi: &[u8],
    m_mid: &[u8],
    m_lo: &[u8],
    dst: &mut [u8],
) -> usize {
    let m7f = _mm256_set1_epi8(0x7F);
    let m80 = _mm256_set1_epi8(-128i8);
    let n = exp.len() & !31;
    let (c_exp, _) = exp[..n].as_chunks::<32>();
    let (c_sm, _) = sm_hi[..n].as_chunks::<32>();
    let (c_mid, _) = m_mid[..n].as_chunks::<32>();
    let (c_lo, _) = m_lo[..n].as_chunks::<32>();
    let (d_quads, _) = dst[..n * 4].as_chunks_mut::<32>().0.as_chunks_mut::<4>();
    for ((((se, ss), sm), sl), [d0, d1, d2, d3]) in c_exp
        .iter()
        .zip(c_sm.iter())
        .zip(c_mid.iter())
        .zip(c_lo.iter())
        .zip(d_quads.iter_mut())
    {
        let ev = _mm256_loadu_si256(se);
        let sv = _mm256_loadu_si256(ss);
        let p1 = _mm256_loadu_si256(sm);
        let p0 = _mm256_loadu_si256(sl);

        let p2 = _mm256_or_si256(
            _mm256_and_si256(_mm256_slli_epi16::<7>(ev), m80),
            _mm256_and_si256(sv, m7f),
        );
        let p3 = _mm256_or_si256(
            _mm256_and_si256(sv, m80),
            _mm256_and_si256(_mm256_srli_epi16::<1>(ev), m7f),
        );

        let u01_lo = _mm256_unpacklo_epi8(p0, p1);
        let u01_hi = _mm256_unpackhi_epi8(p0, p1);
        let u23_lo = _mm256_unpacklo_epi8(p2, p3);
        let u23_hi = _mm256_unpackhi_epi8(p2, p3);

        let q0 = _mm256_unpacklo_epi16(u01_lo, u23_lo);
        let q1 = _mm256_unpackhi_epi16(u01_lo, u23_lo);
        let q2 = _mm256_unpacklo_epi16(u01_hi, u23_hi);
        let q3 = _mm256_unpackhi_epi16(u01_hi, u23_hi);

        _mm256_storeu_si256(d0, _mm256_permute2x128_si256::<0x20>(q0, q1));
        _mm256_storeu_si256(d1, _mm256_permute2x128_si256::<0x20>(q2, q3));
        _mm256_storeu_si256(d2, _mm256_permute2x128_si256::<0x31>(q0, q1));
        _mm256_storeu_si256(d3, _mm256_permute2x128_si256::<0x31>(q2, q3));
    }
    n
}

#[attune(wrap, import_intrinsics)]
pub(super) fn zigzag_encode_i8_avx2(_t: X64V3Token, src: &[u8], dst: &mut [u8]) -> usize {
    let zero = _mm256_setzero_si256();
    let n = src.len() & !31;
    let (src_c, _) = src[..n].as_chunks::<32>();
    let (dst_c, _) = dst[..n].as_chunks_mut::<32>();
    for (s, d) in src_c.iter().zip(dst_c.iter_mut()) {
        let v = _mm256_loadu_si256(s);
        let sign = _mm256_cmpgt_epi8(zero, v);
        _mm256_storeu_si256(d, _mm256_xor_si256(_mm256_add_epi8(v, v), sign));
    }
    n
}

#[attune(wrap, import_intrinsics)]
pub(super) fn zigzag_decode_i8_avx2(_t: X64V3Token, src: &[u8], dst: &mut [u8]) -> usize {
    let zero = _mm256_setzero_si256();
    let m7f = _mm256_set1_epi8(0x7F);
    let m01 = _mm256_set1_epi8(1);
    let n = src.len() & !31;
    let (src_c, _) = src[..n].as_chunks::<32>();
    let (dst_c, _) = dst[..n].as_chunks_mut::<32>();
    for (s, d) in src_c.iter().zip(dst_c.iter_mut()) {
        let v = _mm256_loadu_si256(s);
        let shr = _mm256_and_si256(_mm256_srli_epi16::<1>(v), m7f);
        let neg = _mm256_sub_epi8(zero, _mm256_and_si256(v, m01));
        _mm256_storeu_si256(d, _mm256_xor_si256(shr, neg));
    }
    n
}

#[attune(wrap, import_intrinsics)]
pub(super) fn delta_encode_u8_avx2(_t: X64V3Token, src: &[u8], dst: &mut [u8]) -> usize {
    if src.len() < 33 {
        return 0;
    }
    dst[0] = src[0];
    let end = 1 + ((src.len() - 1) & !31);
    let (cur_c, _) = src[1..end].as_chunks::<32>();
    let (prev_c, _) = src[..end - 1].as_chunks::<32>();
    let (dst_c, _) = dst[1..end].as_chunks_mut::<32>();
    for ((cur, prev), d) in cur_c.iter().zip(prev_c.iter()).zip(dst_c.iter_mut()) {
        _mm256_storeu_si256(
            d,
            _mm256_sub_epi8(_mm256_loadu_si256(cur), _mm256_loadu_si256(prev)),
        );
    }
    end
}

#[attune(wrap, import_intrinsics)]
pub(super) fn delta_decode_u8_avx2(_t: X64V3Token, src: &[u8], dst: &mut [u8]) -> usize {
    let n = src.len() & !31;
    if n == 0 {
        return 0;
    }
    let bcast15 = _mm_set1_epi8(15);
    let mut carry = _mm_setzero_si128();
    let (src_c, _) = src[..n].as_chunks::<32>();
    let (dst_p, _) = dst[..n].as_chunks_mut::<16>().0.as_chunks_mut::<2>();
    for (s, [d0, d1]) in src_c.iter().zip(dst_p.iter_mut()) {
        let mut v = _mm256_loadu_si256(s);
        v = _mm256_add_epi8(v, _mm256_slli_si256::<1>(v));
        v = _mm256_add_epi8(v, _mm256_slli_si256::<2>(v));
        v = _mm256_add_epi8(v, _mm256_slli_si256::<4>(v));
        v = _mm256_add_epi8(v, _mm256_slli_si256::<8>(v));

        let lo = _mm_add_epi8(_mm256_castsi256_si128(v), carry);
        let c0 = _mm_shuffle_epi8(lo, bcast15);
        let hi = _mm_add_epi8(_mm256_extracti128_si256::<1>(v), c0);
        carry = _mm_shuffle_epi8(hi, bcast15);

        _mm_storeu_si128(d0, lo);
        _mm_storeu_si128(d1, hi);
    }
    n
}
