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

//! Pure safe-Rust `archmage` SIMD dispatchers for `ext::transforms`.
//!
//! Dispatches across AVX-512 (`X64V4xToken`, opt-in `avx512` feature), AVX2 (`X64V3Token`),
//! ARM64 NEON (`NeonToken`), and WASM128 (`Wasm128Token`), falling back to scalar tails.

#[cfg(all(target_arch = "aarch64", target_endian = "little"))]
use super::simd_neon;
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
use super::simd_wasm;
#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
use super::simd_x86;

#[cfg(not(any(
    all(target_arch = "x86_64", target_feature = "sse2"),
    all(target_arch = "aarch64", target_endian = "little"),
    all(target_arch = "wasm32", target_feature = "simd128")
)))]
use archmage as _;
#[cfg(any(
    all(target_arch = "x86_64", target_feature = "sse2"),
    all(target_arch = "aarch64", target_endian = "little"),
    all(target_arch = "wasm32", target_feature = "simd128")
))]
use archmage::prelude::*;

pub(super) fn bss2_encode_simd(src: &[u8], lo: &mut [u8], hi: &mut [u8]) -> usize {
    #[cfg(all(target_arch = "x86_64", target_feature = "sse2", feature = "avx512"))]
    if let Some(tok) = X64V4xToken::summon() {
        return simd_x86::bss2_encode_avx512(tok, src, lo, hi);
    }
    #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
    if let Some(tok) = X64V3Token::summon() {
        return simd_x86::bss2_encode_avx2(tok, src, lo, hi);
    }
    #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
    if let Some(tok) = NeonToken::summon() {
        return simd_neon::bss2_encode_neon(tok, src, lo, hi);
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    if let Some(tok) = Wasm128Token::summon() {
        return simd_wasm::bss2_encode_wasm(tok, src, lo, hi);
    }
    let _ = (src, lo, hi);
    0
}

pub(super) fn bss2_decode_simd(lo: &[u8], hi: &[u8], dst: &mut [u8]) -> usize {
    #[cfg(all(target_arch = "x86_64", target_feature = "sse2", feature = "avx512"))]
    if let Some(tok) = X64V4xToken::summon() {
        return simd_x86::bss2_decode_avx512(tok, lo, hi, dst);
    }
    #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
    if let Some(tok) = X64V3Token::summon() {
        return simd_x86::bss2_decode_avx2(tok, lo, hi, dst);
    }
    #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
    if let Some(tok) = NeonToken::summon() {
        return simd_neon::bss2_decode_neon(tok, lo, hi, dst);
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    if let Some(tok) = Wasm128Token::summon() {
        return simd_wasm::bss2_decode_wasm(tok, lo, hi, dst);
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
    #[cfg(all(target_arch = "x86_64", target_feature = "sse2", feature = "avx512"))]
    if let Some(tok) = X64V4xToken::summon() {
        return simd_x86::bss4_encode_avx512(tok, src, b0, b1, b2, b3);
    }
    #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
    if let Some(tok) = X64V3Token::summon() {
        return simd_x86::bss4_encode_avx2(tok, src, b0, b1, b2, b3);
    }
    #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
    if let Some(tok) = NeonToken::summon() {
        return simd_neon::bss4_encode_neon(tok, src, b0, b1, b2, b3);
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    if let Some(tok) = Wasm128Token::summon() {
        return simd_wasm::bss4_encode_wasm(tok, src, b0, b1, b2, b3);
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
    #[cfg(all(target_arch = "x86_64", target_feature = "sse2", feature = "avx512"))]
    if let Some(tok) = X64V4xToken::summon() {
        return simd_x86::bss4_decode_avx512(tok, b0, b1, b2, b3, dst);
    }
    #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
    if let Some(tok) = X64V3Token::summon() {
        return simd_x86::bss4_decode_avx2(tok, b0, b1, b2, b3, dst);
    }
    #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
    if let Some(tok) = NeonToken::summon() {
        return simd_neon::bss4_decode_neon(tok, b0, b1, b2, b3, dst);
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    if let Some(tok) = Wasm128Token::summon() {
        return simd_wasm::bss4_decode_wasm(tok, b0, b1, b2, b3, dst);
    }
    let _ = (b0, b1, b2, b3, dst);
    0
}

pub(super) fn bss8_encode_simd(src: &[u8], planes: &mut [&mut [u8]; 8]) -> usize {
    #[cfg(all(target_arch = "x86_64", target_feature = "sse2", feature = "avx512"))]
    if let Some(tok) = X64V4xToken::summon() {
        return simd_x86::bss8_encode_avx512(tok, src, planes);
    }
    #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
    if let Some(tok) = X64V3Token::summon() {
        return simd_x86::bss8_encode_avx2(tok, src, planes);
    }
    #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
    if let Some(tok) = NeonToken::summon() {
        return simd_neon::bss8_encode_neon(tok, src, planes);
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    if let Some(tok) = Wasm128Token::summon() {
        return simd_wasm::bss8_encode_wasm(tok, src, planes);
    }
    let _ = (src, planes);
    0
}

pub(super) fn bss8_decode_simd(planes: [&[u8]; 8], dst: &mut [u8]) -> usize {
    #[cfg(all(target_arch = "x86_64", target_feature = "sse2", feature = "avx512"))]
    if let Some(tok) = X64V4xToken::summon() {
        return simd_x86::bss8_decode_avx512(tok, planes, dst);
    }
    #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
    if let Some(tok) = X64V3Token::summon() {
        return simd_x86::bss8_decode_avx2(tok, planes, dst);
    }
    #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
    if let Some(tok) = NeonToken::summon() {
        return simd_neon::bss8_decode_neon(tok, planes, dst);
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    if let Some(tok) = Wasm128Token::summon() {
        return simd_wasm::bss8_decode_wasm(tok, planes, dst);
    }
    let _ = (planes, dst);
    0
}

pub(super) fn zsplit_bf16_simd(src: &[u8], exp: &mut [u8], sm: &mut [u8]) -> usize {
    #[cfg(all(target_arch = "x86_64", target_feature = "sse2", feature = "avx512"))]
    if let Some(tok) = X64V4xToken::summon() {
        return simd_x86::zsplit_bf16_avx512(tok, src, exp, sm);
    }
    #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
    if let Some(tok) = X64V3Token::summon() {
        return simd_x86::zsplit_bf16_avx2(tok, src, exp, sm);
    }
    #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
    if let Some(tok) = NeonToken::summon() {
        return simd_neon::zsplit_bf16_neon(tok, src, exp, sm);
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    if let Some(tok) = Wasm128Token::summon() {
        return simd_wasm::zsplit_bf16_wasm(tok, src, exp, sm);
    }
    let _ = (src, exp, sm);
    0
}

pub(super) fn zjoin_bf16_simd(exp: &[u8], sm: &[u8], dst: &mut [u8]) -> usize {
    #[cfg(all(target_arch = "x86_64", target_feature = "sse2", feature = "avx512"))]
    if let Some(tok) = X64V4xToken::summon() {
        return simd_x86::zjoin_bf16_avx512(tok, exp, sm, dst);
    }
    #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
    if let Some(tok) = X64V3Token::summon() {
        return simd_x86::zjoin_bf16_avx2(tok, exp, sm, dst);
    }
    #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
    if let Some(tok) = NeonToken::summon() {
        return simd_neon::zjoin_bf16_neon(tok, exp, sm, dst);
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    if let Some(tok) = Wasm128Token::summon() {
        return simd_wasm::zjoin_bf16_wasm(tok, exp, sm, dst);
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
    #[cfg(all(target_arch = "x86_64", target_feature = "sse2", feature = "avx512"))]
    if let Some(tok) = X64V4xToken::summon() {
        return simd_x86::zsplit_f32_avx512(tok, src, exp, sm_hi, m_mid, m_lo);
    }
    #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
    if let Some(tok) = X64V3Token::summon() {
        return simd_x86::zsplit_f32_avx2(tok, src, exp, sm_hi, m_mid, m_lo);
    }
    #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
    if let Some(tok) = NeonToken::summon() {
        return simd_neon::zsplit_f32_neon(tok, src, exp, sm_hi, m_mid, m_lo);
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    if let Some(tok) = Wasm128Token::summon() {
        return simd_wasm::zsplit_f32_wasm(tok, src, exp, sm_hi, m_mid, m_lo);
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
    #[cfg(all(target_arch = "x86_64", target_feature = "sse2", feature = "avx512"))]
    if let Some(tok) = X64V4xToken::summon() {
        return simd_x86::zjoin_f32_avx512(tok, exp, sm_hi, m_mid, m_lo, dst);
    }
    #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
    if let Some(tok) = X64V3Token::summon() {
        return simd_x86::zjoin_f32_avx2(tok, exp, sm_hi, m_mid, m_lo, dst);
    }
    #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
    if let Some(tok) = NeonToken::summon() {
        return simd_neon::zjoin_f32_neon(tok, exp, sm_hi, m_mid, m_lo, dst);
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    if let Some(tok) = Wasm128Token::summon() {
        return simd_wasm::zjoin_f32_wasm(tok, exp, sm_hi, m_mid, m_lo, dst);
    }
    let _ = (exp, sm_hi, m_mid, m_lo, dst);
    0
}

pub(super) fn zigzag_encode_i8_simd(src: &[u8], dst: &mut [u8]) -> usize {
    #[cfg(all(target_arch = "x86_64", target_feature = "sse2", feature = "avx512"))]
    if let Some(tok) = X64V4xToken::summon() {
        return simd_x86::zigzag_encode_i8_avx512(tok, src, dst);
    }
    #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
    if let Some(tok) = X64V3Token::summon() {
        return simd_x86::zigzag_encode_i8_avx2(tok, src, dst);
    }
    #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
    if let Some(tok) = NeonToken::summon() {
        return simd_neon::zigzag_encode_i8_neon(tok, src, dst);
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    if let Some(tok) = Wasm128Token::summon() {
        return simd_wasm::zigzag_encode_i8_wasm(tok, src, dst);
    }
    let _ = (src, dst);
    0
}

pub(super) fn zigzag_decode_i8_simd(src: &[u8], dst: &mut [u8]) -> usize {
    #[cfg(all(target_arch = "x86_64", target_feature = "sse2", feature = "avx512"))]
    if let Some(tok) = X64V4xToken::summon() {
        return simd_x86::zigzag_decode_i8_avx512(tok, src, dst);
    }
    #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
    if let Some(tok) = X64V3Token::summon() {
        return simd_x86::zigzag_decode_i8_avx2(tok, src, dst);
    }
    #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
    if let Some(tok) = NeonToken::summon() {
        return simd_neon::zigzag_decode_i8_neon(tok, src, dst);
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    if let Some(tok) = Wasm128Token::summon() {
        return simd_wasm::zigzag_decode_i8_wasm(tok, src, dst);
    }
    let _ = (src, dst);
    0
}

pub(super) fn delta_encode_u8_simd(src: &[u8], dst: &mut [u8]) -> usize {
    #[cfg(all(target_arch = "x86_64", target_feature = "sse2", feature = "avx512"))]
    if let Some(tok) = X64V4xToken::summon() {
        return simd_x86::delta_encode_u8_avx512(tok, src, dst);
    }
    #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
    if let Some(tok) = X64V3Token::summon() {
        return simd_x86::delta_encode_u8_avx2(tok, src, dst);
    }
    #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
    if let Some(tok) = NeonToken::summon() {
        return simd_neon::delta_encode_u8_neon(tok, src, dst);
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    if let Some(tok) = Wasm128Token::summon() {
        return simd_wasm::delta_encode_u8_wasm(tok, src, dst);
    }
    let _ = (src, dst);
    0
}

pub(super) fn delta_decode_u8_simd(src: &[u8], dst: &mut [u8]) -> usize {
    #[cfg(all(target_arch = "x86_64", target_feature = "sse2", feature = "avx512"))]
    if let Some(tok) = X64V4xToken::summon() {
        return simd_x86::delta_decode_u8_avx512(tok, src, dst);
    }
    #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
    if let Some(tok) = X64V3Token::summon() {
        return simd_x86::delta_decode_u8_avx2(tok, src, dst);
    }
    #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
    if let Some(tok) = NeonToken::summon() {
        return simd_neon::delta_decode_u8_neon(tok, src, dst);
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    if let Some(tok) = Wasm128Token::summon() {
        return simd_wasm::delta_decode_u8_wasm(tok, src, dst);
    }
    let _ = (src, dst);
    0
}
