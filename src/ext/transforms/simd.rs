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

//! Pure safe-Rust `archmage` SIMD kernels for `bss2`, `bss4`, `zsplit_bf16`, and `zsplit_f32`.

#[cfg(any(
    target_arch = "x86_64",
    all(target_arch = "aarch64", target_endian = "little"),
    all(target_arch = "wasm32", target_feature = "simd128")
))]
use archmage::prelude::*;

pub(super) fn bss2_encode_simd(src: &[u8], lo: &mut [u8], hi: &mut [u8]) -> usize {
    #[cfg(target_arch = "x86_64")]
    if let Some(tok) = X64V3Token::summon() {
        return bss2_encode_avx2(tok, src, lo, hi);
    }
    #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
    if let Some(tok) = NeonToken::summon() {
        return bss2_encode_neon(tok, src, lo, hi);
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    if let Some(tok) = Wasm128Token::summon() {
        return bss2_encode_wasm(tok, src, lo, hi);
    }
    let _ = (src, lo, hi);
    0
}

pub(super) fn bss2_decode_simd(lo: &[u8], hi: &[u8], dst: &mut [u8]) -> usize {
    #[cfg(target_arch = "x86_64")]
    if let Some(tok) = X64V3Token::summon() {
        return bss2_decode_avx2(tok, lo, hi, dst);
    }
    #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
    if let Some(tok) = NeonToken::summon() {
        return bss2_decode_neon(tok, lo, hi, dst);
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    if let Some(tok) = Wasm128Token::summon() {
        return bss2_decode_wasm(tok, lo, hi, dst);
    }
    let _ = (lo, hi, dst);
    0
}

pub(super) fn bss4_encode_simd(
    src: &[u8],
    b0: &mut [u8],
    b1: &mut [u8],
    b2: &mut [u8],
    b3: &mut [u8],
) -> usize {
    #[cfg(target_arch = "x86_64")]
    if let Some(tok) = X64V3Token::summon() {
        return bss4_encode_avx2(tok, src, b0, b1, b2, b3);
    }
    #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
    if let Some(tok) = NeonToken::summon() {
        return bss4_encode_neon(tok, src, b0, b1, b2, b3);
    }
    let _ = (src, b0, b1, b2, b3);
    0
}

pub(super) fn bss4_decode_simd(
    b0: &[u8],
    b1: &[u8],
    b2: &[u8],
    b3: &[u8],
    dst: &mut [u8],
) -> usize {
    #[cfg(target_arch = "x86_64")]
    if let Some(tok) = X64V3Token::summon() {
        return bss4_decode_avx2(tok, b0, b1, b2, b3, dst);
    }
    #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
    if let Some(tok) = NeonToken::summon() {
        return bss4_decode_neon(tok, b0, b1, b2, b3, dst);
    }
    let _ = (b0, b1, b2, b3, dst);
    0
}

pub(super) fn zsplit_bf16_simd(src: &[u8], exp: &mut [u8], sm: &mut [u8]) -> usize {
    #[cfg(target_arch = "x86_64")]
    if let Some(tok) = X64V3Token::summon() {
        return zsplit_bf16_avx2(tok, src, exp, sm);
    }
    #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
    if let Some(tok) = NeonToken::summon() {
        return zsplit_bf16_neon(tok, src, exp, sm);
    }
    let _ = (src, exp, sm);
    0
}

pub(super) fn zjoin_bf16_simd(exp: &[u8], sm: &[u8], dst: &mut [u8]) -> usize {
    #[cfg(target_arch = "x86_64")]
    if let Some(tok) = X64V3Token::summon() {
        return zjoin_bf16_avx2(tok, exp, sm, dst);
    }
    #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
    if let Some(tok) = NeonToken::summon() {
        return zjoin_bf16_neon(tok, exp, sm, dst);
    }
    let _ = (exp, sm, dst);
    0
}

pub(super) fn zsplit_f32_simd(
    src: &[u8],
    exp: &mut [u8],
    sm_hi: &mut [u8],
    m_mid: &mut [u8],
    m_lo: &mut [u8],
) -> usize {
    #[cfg(target_arch = "x86_64")]
    if let Some(tok) = X64V3Token::summon() {
        return zsplit_f32_avx2(tok, src, exp, sm_hi, m_mid, m_lo);
    }
    let _ = (src, exp, sm_hi, m_mid, m_lo);
    0
}

pub(super) fn zjoin_f32_simd(
    exp: &[u8],
    sm_hi: &[u8],
    m_mid: &[u8],
    m_lo: &[u8],
    dst: &mut [u8],
) -> usize {
    #[cfg(target_arch = "x86_64")]
    if let Some(tok) = X64V3Token::summon() {
        return zjoin_f32_avx2(tok, exp, sm_hi, m_mid, m_lo, dst);
    }
    let _ = (exp, sm_hi, m_mid, m_lo, dst);
    0
}

// ============================================================================
// x86_64 AVX2 (X64V3Token)
// ============================================================================

#[cfg(target_arch = "x86_64")]
#[attune(wrap, import_intrinsics)]
fn bss2_encode_avx2(_t: X64V3Token, src: &[u8], lo: &mut [u8], hi: &mut [u8]) -> usize {
    let shuf = _mm256_setr_epi8(
        0, 2, 4, 6, 8, 10, 12, 14, 1, 3, 5, 7, 9, 11, 13, 15, 0, 2, 4, 6, 8, 10, 12, 14, 1, 3, 5,
        7, 9, 11, 13, 15,
    );
    let n = lo.len() & !31;
    let mut i = 0usize;
    while i < n {
        let a = _mm256_loadu_si256(<&[u8; 32]>::try_from(&src[i * 2..i * 2 + 32]).unwrap());
        let b = _mm256_loadu_si256(<&[u8; 32]>::try_from(&src[i * 2 + 32..i * 2 + 64]).unwrap());
        let sa = _mm256_shuffle_epi8(a, shuf);
        let sb = _mm256_shuffle_epi8(b, shuf);
        // sa lanes: [lo0(8), hi0(8) | lo1(8), hi1(8)]
        // sb lanes: [lo2(8), hi2(8) | lo3(8), hi3(8)]
        let lo_p = _mm256_permute4x64_epi64::<0xD8>(_mm256_unpacklo_epi64(sa, sb));
        let hi_p = _mm256_permute4x64_epi64::<0xD8>(_mm256_unpackhi_epi64(sa, sb));
        // wait: unpacklo_epi64(sa, sb) = [lo0, lo2 | lo1, lo3]; permute4x64(0xD8 = 3,1,2,0) -> [lo0, lo1, lo2, lo3]!
        _mm256_storeu_si256(<&mut [u8; 32]>::try_from(&mut lo[i..i + 32]).unwrap(), lo_p);
        _mm256_storeu_si256(<&mut [u8; 32]>::try_from(&mut hi[i..i + 32]).unwrap(), hi_p);
        i += 32;
    }
    n
}

#[cfg(target_arch = "x86_64")]
#[attune(wrap, import_intrinsics)]
fn bss2_decode_avx2(_t: X64V3Token, lo: &[u8], hi: &[u8], dst: &mut [u8]) -> usize {
    let n = lo.len() & !31;
    let mut i = 0usize;
    while i < n {
        let lv = _mm256_loadu_si256(<&[u8; 32]>::try_from(&lo[i..i + 32]).unwrap());
        let hv = _mm256_loadu_si256(<&[u8; 32]>::try_from(&hi[i..i + 32]).unwrap());
        let u0 = _mm256_unpacklo_epi8(lv, hv); // [pairs 0..8 | pairs 16..24]
        let u1 = _mm256_unpackhi_epi8(lv, hv); // [pairs 8..16 | pairs 24..32]
        let out0 = _mm256_permute2x128_si256::<0x20>(u0, u1);
        let out1 = _mm256_permute2x128_si256::<0x31>(u0, u1);
        _mm256_storeu_si256(
            <&mut [u8; 32]>::try_from(&mut dst[i * 2..i * 2 + 32]).unwrap(),
            out0,
        );
        _mm256_storeu_si256(
            <&mut [u8; 32]>::try_from(&mut dst[i * 2 + 32..i * 2 + 64]).unwrap(),
            out1,
        );
        i += 32;
    }
    n
}

#[cfg(target_arch = "x86_64")]
#[attune(wrap, import_intrinsics)]
fn bss4_encode_avx2(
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
    let n = b0.len() & !31;
    let mut i = 0usize;
    while i < n {
        let v0 = _mm256_shuffle_epi8(
            _mm256_loadu_si256(<&[u8; 32]>::try_from(&src[i * 4..i * 4 + 32]).unwrap()),
            shuf,
        );
        let v1 = _mm256_shuffle_epi8(
            _mm256_loadu_si256(<&[u8; 32]>::try_from(&src[i * 4 + 32..i * 4 + 64]).unwrap()),
            shuf,
        );
        let v2 = _mm256_shuffle_epi8(
            _mm256_loadu_si256(<&[u8; 32]>::try_from(&src[i * 4 + 64..i * 4 + 96]).unwrap()),
            shuf,
        );
        let v3 = _mm256_shuffle_epi8(
            _mm256_loadu_si256(<&[u8; 32]>::try_from(&src[i * 4 + 96..i * 4 + 128]).unwrap()),
            shuf,
        );
        // Each vk has [b0(4), b1(4), b2(4), b3(4) | b0'(4), b1'(4), b2'(4), b3'(4)] as u32s.
        let t01_lo = _mm256_unpacklo_epi32(v0, v1); // [b0_0, b0_2, b1_0, b1_2 | b0_1, b0_3, b1_1, b1_3]
        let t01_hi = _mm256_unpackhi_epi32(v0, v1); // [b2_0, b2_2, b3_0, b3_2 | b2_1, b2_3, b3_1, b3_3]
        let t23_lo = _mm256_unpacklo_epi32(v2, v3); // [b0_4, b0_6, b1_4, b1_6 | b0_5, b0_7, b1_5, b1_7]
        let t23_hi = _mm256_unpackhi_epi32(v2, v3);

        // Permute u32 lanes cleanly:
        // Wait: unpacklo_epi32(v0, v1) gives lane0: [v0.0, v1.0, v0.1, v1.1], lane1: [v0.4, v1.4, v0.5, v1.5]
        // Note v0.0 = elems 0..4, v0.4 = elems 4..8, v1.0 = elems 8..12, v1.4 = elems 12..16!
        // So let's use permute4x64 / unpacklo_epi64 after reordering:
        let idx = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
        let p0 = _mm256_permutevar8x32_epi32(_mm256_unpacklo_epi64(t01_lo, t23_lo), idx);
        let p1 = _mm256_permutevar8x32_epi32(_mm256_unpackhi_epi64(t01_lo, t23_lo), idx);
        let p2 = _mm256_permutevar8x32_epi32(_mm256_unpacklo_epi64(t01_hi, t23_hi), idx);
        let p3 = _mm256_permutevar8x32_epi32(_mm256_unpackhi_epi64(t01_hi, t23_hi), idx);
        // Verify lane order of unpacklo_epi64(t01_lo, t23_lo):
        // u32 slots: [v0.0(0..4), v1.0(8..12), v2.0(16..20), v3.0(24..28),
        //             v0.4(4..8), v1.4(12..16), v2.4(20..24), v3.4(28..32)]
        // Permuted by [0, 4, 1, 5, 2, 6, 3, 7]:
        // [0..4, 4..8, 8..12, 12..16, 16..20, 20..24, 24..28, 28..32]! Exact!
        _mm256_storeu_si256(<&mut [u8; 32]>::try_from(&mut b0[i..i + 32]).unwrap(), p0);
        _mm256_storeu_si256(<&mut [u8; 32]>::try_from(&mut b1[i..i + 32]).unwrap(), p1);
        _mm256_storeu_si256(<&mut [u8; 32]>::try_from(&mut b2[i..i + 32]).unwrap(), p2);
        _mm256_storeu_si256(<&mut [u8; 32]>::try_from(&mut b3[i..i + 32]).unwrap(), p3);
        i += 32;
    }
    n
}

#[cfg(target_arch = "x86_64")]
#[attune(wrap, import_intrinsics)]
fn bss4_decode_avx2(
    _t: X64V3Token,
    b0: &[u8],
    b1: &[u8],
    b2: &[u8],
    b3: &[u8],
    dst: &mut [u8],
) -> usize {
    let n = b0.len() & !31;
    let mut i = 0usize;
    while i < n {
        let p0 = _mm256_loadu_si256(<&[u8; 32]>::try_from(&b0[i..i + 32]).unwrap());
        let p1 = _mm256_loadu_si256(<&[u8; 32]>::try_from(&b1[i..i + 32]).unwrap());
        let p2 = _mm256_loadu_si256(<&[u8; 32]>::try_from(&b2[i..i + 32]).unwrap());
        let p3 = _mm256_loadu_si256(<&[u8; 32]>::try_from(&b3[i..i + 32]).unwrap());

        let u01_lo = _mm256_unpacklo_epi8(p0, p1); // [0..8 | 16..24] (b0,b1)
        let u01_hi = _mm256_unpackhi_epi8(p0, p1); // [8..16 | 24..32] (b0,b1)
        let u23_lo = _mm256_unpacklo_epi8(p2, p3); // [0..8 | 16..24] (b2,b3)
        let u23_hi = _mm256_unpackhi_epi8(p2, p3); // [8..16 | 24..32] (b2,b3)

        let q0 = _mm256_unpacklo_epi16(u01_lo, u23_lo); // [0..4 | 16..20]
        let q1 = _mm256_unpackhi_epi16(u01_lo, u23_lo); // [4..8 | 20..24]
        let q2 = _mm256_unpacklo_epi16(u01_hi, u23_hi); // [8..12 | 24..28]
        let q3 = _mm256_unpackhi_epi16(u01_hi, u23_hi); // [12..16 | 28..32]

        let out0 = _mm256_permute2x128_si256::<0x20>(q0, q1); // [0..4 | 4..8]
        let out1 = _mm256_permute2x128_si256::<0x20>(q2, q3); // [8..12 | 12..16]
        let out2 = _mm256_permute2x128_si256::<0x31>(q0, q1); // [16..20 | 20..24]
        let out3 = _mm256_permute2x128_si256::<0x31>(q2, q3); // [24..28 | 28..32]

        _mm256_storeu_si256(
            <&mut [u8; 32]>::try_from(&mut dst[i * 4..i * 4 + 32]).unwrap(),
            out0,
        );
        _mm256_storeu_si256(
            <&mut [u8; 32]>::try_from(&mut dst[i * 4 + 32..i * 4 + 64]).unwrap(),
            out1,
        );
        _mm256_storeu_si256(
            <&mut [u8; 32]>::try_from(&mut dst[i * 4 + 64..i * 4 + 96]).unwrap(),
            out2,
        );
        _mm256_storeu_si256(
            <&mut [u8; 32]>::try_from(&mut dst[i * 4 + 96..i * 4 + 128]).unwrap(),
            out3,
        );
        i += 32;
    }
    n
}

#[cfg(target_arch = "x86_64")]
#[attune(wrap, import_intrinsics)]
fn zsplit_bf16_avx2(_t: X64V3Token, src: &[u8], exp: &mut [u8], sm: &mut [u8]) -> usize {
    let shuf = _mm256_setr_epi8(
        0, 2, 4, 6, 8, 10, 12, 14, 1, 3, 5, 7, 9, 11, 13, 15, 0, 2, 4, 6, 8, 10, 12, 14, 1, 3, 5,
        7, 9, 11, 13, 15,
    );
    let m7f = _mm256_set1_epi8(0x7F);
    let m80 = _mm256_set1_epi8(-128i8);
    let m01 = _mm256_set1_epi8(1);
    let n = exp.len() & !31;
    let mut i = 0usize;
    while i < n {
        let a = _mm256_loadu_si256(<&[u8; 32]>::try_from(&src[i * 2..i * 2 + 32]).unwrap());
        let b = _mm256_loadu_si256(<&[u8; 32]>::try_from(&src[i * 2 + 32..i * 2 + 64]).unwrap());
        let sa = _mm256_shuffle_epi8(a, shuf);
        let sb = _mm256_shuffle_epi8(b, shuf);
        // lo = [e0:1 | m:7], hi = [s:1 | e7..1:7]
        let lo = _mm256_permute4x64_epi64::<0xD8>(_mm256_unpacklo_epi64(sa, sb));
        let hi = _mm256_permute4x64_epi64::<0xD8>(_mm256_unpackhi_epi64(sa, sb));
        // exp = ((hi & 0x7F) << 1) | (lo >> 7)
        let e_hi = _mm256_slli_epi16::<1>(_mm256_and_si256(hi, m7f));
        let e_lo = _mm256_and_si256(_mm256_srli_epi16::<7>(lo), m01);
        let exp_v = _mm256_or_si256(e_hi, e_lo);
        // sm = (hi & 0x80) | (lo & 0x7F)
        let sm_v = _mm256_or_si256(_mm256_and_si256(hi, m80), _mm256_and_si256(lo, m7f));
        _mm256_storeu_si256(
            <&mut [u8; 32]>::try_from(&mut exp[i..i + 32]).unwrap(),
            exp_v,
        );
        _mm256_storeu_si256(<&mut [u8; 32]>::try_from(&mut sm[i..i + 32]).unwrap(), sm_v);
        i += 32;
    }
    n
}

#[cfg(target_arch = "x86_64")]
#[attune(wrap, import_intrinsics)]
fn zjoin_bf16_avx2(_t: X64V3Token, exp: &[u8], sm: &[u8], dst: &mut [u8]) -> usize {
    let m7f = _mm256_set1_epi8(0x7F);
    let m80 = _mm256_set1_epi8(-128i8);
    let n = exp.len() & !31;
    let mut i = 0usize;
    while i < n {
        let ev = _mm256_loadu_si256(<&[u8; 32]>::try_from(&exp[i..i + 32]).unwrap());
        let sv = _mm256_loadu_si256(<&[u8; 32]>::try_from(&sm[i..i + 32]).unwrap());
        // lo = ((ev & 1) << 7) | (sv & 0x7F)
        let lo = _mm256_or_si256(
            _mm256_and_si256(_mm256_slli_epi16::<7>(ev), m80),
            _mm256_and_si256(sv, m7f),
        );
        // hi = (sv & 0x80) | (ev >> 1)
        let hi = _mm256_or_si256(
            _mm256_and_si256(sv, m80),
            _mm256_and_si256(_mm256_srli_epi16::<1>(ev), m7f),
        );
        let u0 = _mm256_unpacklo_epi8(lo, hi);
        let u1 = _mm256_unpackhi_epi8(lo, hi);
        let out0 = _mm256_permute2x128_si256::<0x20>(u0, u1);
        let out1 = _mm256_permute2x128_si256::<0x31>(u0, u1);
        _mm256_storeu_si256(
            <&mut [u8; 32]>::try_from(&mut dst[i * 2..i * 2 + 32]).unwrap(),
            out0,
        );
        _mm256_storeu_si256(
            <&mut [u8; 32]>::try_from(&mut dst[i * 2 + 32..i * 2 + 64]).unwrap(),
            out1,
        );
        i += 32;
    }
    n
}

#[cfg(target_arch = "x86_64")]
#[attune(wrap, import_intrinsics)]
fn zsplit_f32_avx2(
    _t: X64V3Token,
    src: &[u8],
    exp: &mut [u8],
    sm_hi: &mut [u8],
    m_mid: &mut [u8],
    m_lo: &mut [u8],
) -> usize {
    // Same 4-byte transpose as bss4_encode_avx2, plus 1-bit sign/exp swap between byte 2 and byte 3!
    let shuf = _mm256_setr_epi8(
        0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15, 0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10,
        14, 3, 7, 11, 15,
    );
    let idx = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
    let m7f = _mm256_set1_epi8(0x7F);
    let m80 = _mm256_set1_epi8(-128i8);
    let m01 = _mm256_set1_epi8(1);
    let n = exp.len() & !31;
    let mut i = 0usize;
    while i < n {
        let v0 = _mm256_shuffle_epi8(
            _mm256_loadu_si256(<&[u8; 32]>::try_from(&src[i * 4..i * 4 + 32]).unwrap()),
            shuf,
        );
        let v1 = _mm256_shuffle_epi8(
            _mm256_loadu_si256(<&[u8; 32]>::try_from(&src[i * 4 + 32..i * 4 + 64]).unwrap()),
            shuf,
        );
        let v2 = _mm256_shuffle_epi8(
            _mm256_loadu_si256(<&[u8; 32]>::try_from(&src[i * 4 + 64..i * 4 + 96]).unwrap()),
            shuf,
        );
        let v3 = _mm256_shuffle_epi8(
            _mm256_loadu_si256(<&[u8; 32]>::try_from(&src[i * 4 + 96..i * 4 + 128]).unwrap()),
            shuf,
        );
        let t01_lo = _mm256_unpacklo_epi32(v0, v1);
        let t01_hi = _mm256_unpackhi_epi32(v0, v1);
        let t23_lo = _mm256_unpacklo_epi32(v2, v3);
        let t23_hi = _mm256_unpackhi_epi32(v2, v3);

        let p0 = _mm256_permutevar8x32_epi32(_mm256_unpacklo_epi64(t01_lo, t23_lo), idx); // m_lo
        let p1 = _mm256_permutevar8x32_epi32(_mm256_unpackhi_epi64(t01_lo, t23_lo), idx); // m_mid
        let p2 = _mm256_permutevar8x32_epi32(_mm256_unpacklo_epi64(t01_hi, t23_hi), idx); // [e0:1 | m_hi:7]
        let p3 = _mm256_permutevar8x32_epi32(_mm256_unpackhi_epi64(t01_hi, t23_hi), idx); // [s:1 | e7..1:7]

        let e_hi = _mm256_slli_epi16::<1>(_mm256_and_si256(p3, m7f));
        let e_lo = _mm256_and_si256(_mm256_srli_epi16::<7>(p2), m01);
        let exp_v = _mm256_or_si256(e_hi, e_lo);
        let sm_v = _mm256_or_si256(_mm256_and_si256(p3, m80), _mm256_and_si256(p2, m7f));

        _mm256_storeu_si256(
            <&mut [u8; 32]>::try_from(&mut exp[i..i + 32]).unwrap(),
            exp_v,
        );
        _mm256_storeu_si256(
            <&mut [u8; 32]>::try_from(&mut sm_hi[i..i + 32]).unwrap(),
            sm_v,
        );
        _mm256_storeu_si256(
            <&mut [u8; 32]>::try_from(&mut m_mid[i..i + 32]).unwrap(),
            p1,
        );
        _mm256_storeu_si256(<&mut [u8; 32]>::try_from(&mut m_lo[i..i + 32]).unwrap(), p0);
        i += 32;
    }
    n
}

#[cfg(target_arch = "x86_64")]
#[attune(wrap, import_intrinsics)]
fn zjoin_f32_avx2(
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
    let mut i = 0usize;
    while i < n {
        let ev = _mm256_loadu_si256(<&[u8; 32]>::try_from(&exp[i..i + 32]).unwrap());
        let sv = _mm256_loadu_si256(<&[u8; 32]>::try_from(&sm_hi[i..i + 32]).unwrap());
        let p1 = _mm256_loadu_si256(<&[u8; 32]>::try_from(&m_mid[i..i + 32]).unwrap());
        let p0 = _mm256_loadu_si256(<&[u8; 32]>::try_from(&m_lo[i..i + 32]).unwrap());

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

        let out0 = _mm256_permute2x128_si256::<0x20>(q0, q1);
        let out1 = _mm256_permute2x128_si256::<0x20>(q2, q3);
        let out2 = _mm256_permute2x128_si256::<0x31>(q0, q1);
        let out3 = _mm256_permute2x128_si256::<0x31>(q2, q3);

        _mm256_storeu_si256(
            <&mut [u8; 32]>::try_from(&mut dst[i * 4..i * 4 + 32]).unwrap(),
            out0,
        );
        _mm256_storeu_si256(
            <&mut [u8; 32]>::try_from(&mut dst[i * 4 + 32..i * 4 + 64]).unwrap(),
            out1,
        );
        _mm256_storeu_si256(
            <&mut [u8; 32]>::try_from(&mut dst[i * 4 + 64..i * 4 + 96]).unwrap(),
            out2,
        );
        _mm256_storeu_si256(
            <&mut [u8; 32]>::try_from(&mut dst[i * 4 + 96..i * 4 + 128]).unwrap(),
            out3,
        );
        i += 32;
    }
    n
}

// ============================================================================
// aarch64 NEON (NeonToken)
// ============================================================================

#[cfg(all(target_arch = "aarch64", target_endian = "little"))]
#[attune(wrap, import_intrinsics)]
fn bss2_encode_neon(_t: NeonToken, src: &[u8], lo: &mut [u8], hi: &mut [u8]) -> usize {
    let n = lo.len() & !15;
    let mut i = 0usize;
    while i < n {
        let a = vld1q_u8(<&[u8; 16]>::try_from(&src[i * 2..i * 2 + 16]).unwrap());
        let b = vld1q_u8(<&[u8; 16]>::try_from(&src[i * 2 + 16..i * 2 + 32]).unwrap());
        vst1q_u8(
            <&mut [u8; 16]>::try_from(&mut lo[i..i + 16]).unwrap(),
            vuzp1q_u8(a, b),
        );
        vst1q_u8(
            <&mut [u8; 16]>::try_from(&mut hi[i..i + 16]).unwrap(),
            vuzp2q_u8(a, b),
        );
        i += 16;
    }
    n
}

#[cfg(all(target_arch = "aarch64", target_endian = "little"))]
#[attune(wrap, import_intrinsics)]
fn bss2_decode_neon(_t: NeonToken, lo: &[u8], hi: &[u8], dst: &mut [u8]) -> usize {
    let n = lo.len() & !15;
    let mut i = 0usize;
    while i < n {
        let lv = vld1q_u8(<&[u8; 16]>::try_from(&lo[i..i + 16]).unwrap());
        let hv = vld1q_u8(<&[u8; 16]>::try_from(&hi[i..i + 16]).unwrap());
        vst1q_u8(
            <&mut [u8; 16]>::try_from(&mut dst[i * 2..i * 2 + 16]).unwrap(),
            vzip1q_u8(lv, hv),
        );
        vst1q_u8(
            <&mut [u8; 16]>::try_from(&mut dst[i * 2 + 16..i * 2 + 32]).unwrap(),
            vzip2q_u8(lv, hv),
        );
        i += 16;
    }
    n
}

#[cfg(all(target_arch = "aarch64", target_endian = "little"))]
#[attune(wrap, import_intrinsics)]
fn bss4_encode_neon(
    _t: NeonToken,
    src: &[u8],
    b0: &mut [u8],
    b1: &mut [u8],
    b2: &mut [u8],
    b3: &mut [u8],
) -> usize {
    let n = b0.len() & !15;
    let mut i = 0usize;
    while i < n {
        let v0 = vld1q_u8(<&[u8; 16]>::try_from(&src[i * 4..i * 4 + 16]).unwrap());
        let v1 = vld1q_u8(<&[u8; 16]>::try_from(&src[i * 4 + 16..i * 4 + 32]).unwrap());
        let v2 = vld1q_u8(<&[u8; 16]>::try_from(&src[i * 4 + 32..i * 4 + 48]).unwrap());
        let v3 = vld1q_u8(<&[u8; 16]>::try_from(&src[i * 4 + 48..i * 4 + 64]).unwrap());
        let ev01 = vuzp1q_u8(v0, v1);
        let od01 = vuzp2q_u8(v0, v1);
        let ev23 = vuzp1q_u8(v2, v3);
        let od23 = vuzp2q_u8(v2, v3);
        vst1q_u8(
            <&mut [u8; 16]>::try_from(&mut b0[i..i + 16]).unwrap(),
            vuzp1q_u8(ev01, ev23),
        );
        vst1q_u8(
            <&mut [u8; 16]>::try_from(&mut b2[i..i + 16]).unwrap(),
            vuzp2q_u8(ev01, ev23),
        );
        vst1q_u8(
            <&mut [u8; 16]>::try_from(&mut b1[i..i + 16]).unwrap(),
            vuzp1q_u8(od01, od23),
        );
        vst1q_u8(
            <&mut [u8; 16]>::try_from(&mut b3[i..i + 16]).unwrap(),
            vuzp2q_u8(od01, od23),
        );
        i += 16;
    }
    n
}

#[cfg(all(target_arch = "aarch64", target_endian = "little"))]
#[attune(wrap, import_intrinsics)]
fn bss4_decode_neon(
    _t: NeonToken,
    b0: &[u8],
    b1: &[u8],
    b2: &[u8],
    b3: &[u8],
    dst: &mut [u8],
) -> usize {
    let n = b0.len() & !15;
    let mut i = 0usize;
    while i < n {
        let p0 = vld1q_u8(<&[u8; 16]>::try_from(&b0[i..i + 16]).unwrap());
        let p1 = vld1q_u8(<&[u8; 16]>::try_from(&b1[i..i + 16]).unwrap());
        let p2 = vld1q_u8(<&[u8; 16]>::try_from(&b2[i..i + 16]).unwrap());
        let p3 = vld1q_u8(<&[u8; 16]>::try_from(&b3[i..i + 16]).unwrap());
        let u01_lo = vreinterpretq_u16_u8(vzip1q_u8(p0, p1));
        let u01_hi = vreinterpretq_u16_u8(vzip2q_u8(p0, p1));
        let u23_lo = vreinterpretq_u16_u8(vzip1q_u8(p2, p3));
        let u23_hi = vreinterpretq_u16_u8(vzip2q_u8(p2, p3));
        vst1q_u8(
            <&mut [u8; 16]>::try_from(&mut dst[i * 4..i * 4 + 16]).unwrap(),
            vreinterpretq_u8_u16(vzip1q_u16(u01_lo, u23_lo)),
        );
        vst1q_u8(
            <&mut [u8; 16]>::try_from(&mut dst[i * 4 + 16..i * 4 + 32]).unwrap(),
            vreinterpretq_u8_u16(vzip2q_u16(u01_lo, u23_lo)),
        );
        vst1q_u8(
            <&mut [u8; 16]>::try_from(&mut dst[i * 4 + 32..i * 4 + 48]).unwrap(),
            vreinterpretq_u8_u16(vzip1q_u16(u01_hi, u23_hi)),
        );
        vst1q_u8(
            <&mut [u8; 16]>::try_from(&mut dst[i * 4 + 48..i * 4 + 64]).unwrap(),
            vreinterpretq_u8_u16(vzip2q_u16(u01_hi, u23_hi)),
        );
        i += 16;
    }
    n
}

#[cfg(all(target_arch = "aarch64", target_endian = "little"))]
#[attune(wrap, import_intrinsics)]
fn zsplit_bf16_neon(_t: NeonToken, src: &[u8], exp: &mut [u8], sm: &mut [u8]) -> usize {
    let m7f = vdupq_n_u8(0x7F);
    let m80 = vdupq_n_u8(0x80);
    let n = exp.len() & !15;
    let mut i = 0usize;
    while i < n {
        let a = vld1q_u8(<&[u8; 16]>::try_from(&src[i * 2..i * 2 + 16]).unwrap());
        let b = vld1q_u8(<&[u8; 16]>::try_from(&src[i * 2 + 16..i * 2 + 32]).unwrap());
        let lo = vuzp1q_u8(a, b);
        let hi = vuzp2q_u8(a, b);
        let exp_v = vorrq_u8(vshlq_n_u8::<1>(hi), vshrq_n_u8::<7>(lo));
        let sm_v = vorrq_u8(vandq_u8(hi, m80), vandq_u8(lo, m7f));
        vst1q_u8(
            <&mut [u8; 16]>::try_from(&mut exp[i..i + 16]).unwrap(),
            exp_v,
        );
        vst1q_u8(<&mut [u8; 16]>::try_from(&mut sm[i..i + 16]).unwrap(), sm_v);
        i += 16;
    }
    n
}

#[cfg(all(target_arch = "aarch64", target_endian = "little"))]
#[attune(wrap, import_intrinsics)]
fn zjoin_bf16_neon(_t: NeonToken, exp: &[u8], sm: &[u8], dst: &mut [u8]) -> usize {
    let m7f = vdupq_n_u8(0x7F);
    let m80 = vdupq_n_u8(0x80);
    let n = exp.len() & !15;
    let mut i = 0usize;
    while i < n {
        let ev = vld1q_u8(<&[u8; 16]>::try_from(&exp[i..i + 16]).unwrap());
        let sv = vld1q_u8(<&[u8; 16]>::try_from(&sm[i..i + 16]).unwrap());
        let lo = vorrq_u8(vshlq_n_u8::<7>(ev), vandq_u8(sv, m7f));
        let hi = vorrq_u8(vandq_u8(sv, m80), vshrq_n_u8::<1>(ev));
        vst1q_u8(
            <&mut [u8; 16]>::try_from(&mut dst[i * 2..i * 2 + 16]).unwrap(),
            vzip1q_u8(lo, hi),
        );
        vst1q_u8(
            <&mut [u8; 16]>::try_from(&mut dst[i * 2 + 16..i * 2 + 32]).unwrap(),
            vzip2q_u8(lo, hi),
        );
        i += 16;
    }
    n
}

// ============================================================================
// WASM128 (Wasm128Token)
// ============================================================================

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[attune(wrap, import_intrinsics)]
fn bss2_encode_wasm(_t: Wasm128Token, src: &[u8], lo: &mut [u8], hi: &mut [u8]) -> usize {
    let n = lo.len() & !15;
    let mut i = 0usize;
    while i < n {
        let a = v128_load(<&[u8; 16]>::try_from(&src[i * 2..i * 2 + 16]).unwrap());
        let b = v128_load(<&[u8; 16]>::try_from(&src[i * 2 + 16..i * 2 + 32]).unwrap());
        let lv = i8x16_shuffle::<0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30>(a, b);
        let hv = i8x16_shuffle::<1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31>(a, b);
        v128_store(<&mut [u8; 16]>::try_from(&mut lo[i..i + 16]).unwrap(), lv);
        v128_store(<&mut [u8; 16]>::try_from(&mut hi[i..i + 16]).unwrap(), hv);
        i += 16;
    }
    n
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[attune(wrap, import_intrinsics)]
fn bss2_decode_wasm(_t: Wasm128Token, lo: &[u8], hi: &[u8], dst: &mut [u8]) -> usize {
    let n = lo.len() & !15;
    let mut i = 0usize;
    while i < n {
        let lv = v128_load(<&[u8; 16]>::try_from(&lo[i..i + 16]).unwrap());
        let hv = v128_load(<&[u8; 16]>::try_from(&hi[i..i + 16]).unwrap());
        let out0 = i8x16_shuffle::<0, 16, 1, 17, 2, 18, 3, 19, 4, 20, 5, 21, 6, 22, 7, 23>(lv, hv);
        let out1 =
            i8x16_shuffle::<8, 24, 9, 25, 10, 26, 11, 27, 12, 28, 13, 29, 14, 30, 15, 31>(lv, hv);
        v128_store(
            <&mut [u8; 16]>::try_from(&mut dst[i * 2..i * 2 + 16]).unwrap(),
            out0,
        );
        v128_store(
            <&mut [u8; 16]>::try_from(&mut dst[i * 2 + 16..i * 2 + 32]).unwrap(),
            out1,
        );
        i += 16;
    }
    n
}
