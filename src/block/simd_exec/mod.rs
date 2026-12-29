// Copyright 2026 MinIO Inc.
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
//
// Modifications by Imazen: Pure safe-Rust (`#![forbid(unsafe_code)]`), granular `simd`/`avx512`
// feature gates, split per-ISA submodules.

//! MinLZ v1.1 SIMD chunk stats & execution dispatcher across AVX-512, AVX2, NEON, WASM128, and scalar.

#[cfg(all(feature = "simd", target_arch = "x86_64", target_feature = "sse2"))]
mod avx2;
#[cfg(all(feature = "avx512", target_arch = "x86_64", target_feature = "sse2"))]
mod avx512;
#[cfg(all(feature = "simd", target_arch = "aarch64", target_endian = "little"))]
mod neon;
#[cfg(all(feature = "simd", target_arch = "wasm32", target_feature = "simd128"))]
mod wasm;

use super::simd_decode::Chunk;
pub(super) use crate::varint::{MAX_LEN, OFF_TAB};

#[cfg(all(
    feature = "simd",
    any(
        all(target_arch = "x86_64", target_feature = "sse2"),
        all(target_arch = "aarch64", target_endian = "little"),
        all(target_arch = "wasm32", target_feature = "simd128")
    )
))]
#[cold]
#[inline(always)]
pub(super) fn cold_hint() {}

#[cfg(all(
    feature = "simd",
    any(
        all(target_arch = "x86_64", target_feature = "sse2"),
        all(target_arch = "aarch64", target_endian = "little"),
        all(target_arch = "wasm32", target_feature = "simd128")
    )
))]
use archmage::SimdToken;

#[cfg(all(
    feature = "simd",
    any(
        all(target_arch = "x86_64", target_feature = "sse2"),
        all(target_arch = "aarch64", target_endian = "little"),
        all(target_arch = "wasm32", target_feature = "simd128")
    )
))]
pub(super) static OFF_TAB_NEON: [u64; 256] = {
    let mut t = [0u64; 256];
    let mut s = 1usize;
    while s < 256 {
        let (v, nb) = (OFF_TAB[s] as u64, (OFF_TAB[s] as u64) >> 24);
        t[s] = ((1u64 << nb) - 1) | (nb << 32) | ((v & 0xffffff) << 40);
        s += 1;
    }
    t
};

#[cfg(all(feature = "simd", target_arch = "aarch64", target_endian = "little"))]
#[repr(align(64))]
pub(super) struct PermTabNeon(pub(super) [[u8; 32]; 64]);

#[cfg(all(feature = "simd", target_arch = "aarch64", target_endian = "little"))]
pub(super) static PERM_TAB_NEON: PermTabNeon = {
    let mut t = [[0u8; 32]; 64];
    let mut r = 2usize;
    while r < 64 {
        let mut i = 0usize;
        while i < 32 {
            t[r][i] = if r < 32 { (i % r) as u8 } else { i as u8 };
            i += 1;
        }
        r += 1;
    }
    PermTabNeon(t)
};

#[derive(Clone, Copy, Debug)]
pub(super) enum Tier {
    Portable,
    #[cfg(all(feature = "avx512", target_arch = "x86_64", target_feature = "sse2"))]
    Avx512(archmage::X64V4xToken),
    #[cfg(all(feature = "simd", target_arch = "x86_64", target_feature = "sse2"))]
    Avx2(archmage::X64V3Token),
    #[cfg(all(feature = "simd", target_arch = "aarch64", target_endian = "little"))]
    Neon(archmage::NeonToken),
    #[cfg(all(feature = "simd", target_arch = "wasm32", target_feature = "simd128"))]
    Wasm128(archmage::Wasm128Token),
}

impl Tier {
    pub(super) fn best() -> Self {
        #[cfg(all(feature = "avx512", target_arch = "x86_64", target_feature = "sse2"))]
        if let Some(tok) = archmage::X64V4xToken::summon() {
            return Tier::Avx512(tok);
        }
        #[cfg(all(feature = "simd", target_arch = "x86_64", target_feature = "sse2"))]
        if let Some(tok) = archmage::X64V3Token::summon() {
            return Tier::Avx2(tok);
        }
        #[cfg(all(feature = "simd", target_arch = "aarch64", target_endian = "little"))]
        if let Some(tok) = archmage::NeonToken::summon() {
            return Tier::Neon(tok);
        }
        #[cfg(all(feature = "simd", target_arch = "wasm32", target_feature = "simd128"))]
        if let Some(tok) = archmage::Wasm128Token::summon() {
            return Tier::Wasm128(tok);
        }
        Tier::Portable
    }

    pub(super) fn exec(
        self,
        dst: &mut [u8],
        lits: &[u8],
        c: &Chunk<'_>,
        n: usize,
        st: &mut [usize; 4],
    ) {
        match self {
            #[cfg(all(feature = "avx512", target_arch = "x86_64", target_feature = "sse2"))]
            Tier::Avx512(tok) => {
                use avx512::{ESC_BRANCH, ESC_NONE, ESC_WIDE, exec_v4x};
                let many_esc = c.n_esc * 8 >= c.n_tok;
                match (many_esc, c.n_esc == 0, c.delta) {
                    (true, _, true) => exec_v4x::<true, false, ESC_WIDE>(
                        tok, dst, lits, c.tok, c.ll, c.offc, c.raw, c.esc, n, 0, st,
                    ),
                    (true, _, false) => exec_v4x::<false, false, ESC_WIDE>(
                        tok, dst, lits, c.tok, c.ll, c.offc, c.raw, c.esc, n, 0, st,
                    ),
                    (false, true, true) => exec_v4x::<true, false, ESC_NONE>(
                        tok, dst, lits, c.tok, c.ll, c.offc, c.raw, c.esc, n, 0, st,
                    ),
                    (false, true, false) => exec_v4x::<false, false, ESC_NONE>(
                        tok, dst, lits, c.tok, c.ll, c.offc, c.raw, c.esc, n, 0, st,
                    ),
                    (false, false, true) => exec_v4x::<true, false, ESC_BRANCH>(
                        tok, dst, lits, c.tok, c.ll, c.offc, c.raw, c.esc, n, 0, st,
                    ),
                    (false, false, false) => exec_v4x::<false, false, ESC_BRANCH>(
                        tok, dst, lits, c.tok, c.ll, c.offc, c.raw, c.esc, n, 0, st,
                    ),
                }
            }
            #[cfg(all(feature = "simd", target_arch = "x86_64", target_feature = "sse2"))]
            Tier::Avx2(tok) => match (c.delta, c.n_esc == 0) {
                (true, true) => avx2::exec_batch_avx2::<true, false, true>(
                    tok, dst, lits, c.tok, c.ll, c.offc, c.raw, c.esc, n, 0, st,
                ),
                (true, false) => avx2::exec_batch_avx2::<true, false, false>(
                    tok, dst, lits, c.tok, c.ll, c.offc, c.raw, c.esc, n, 0, st,
                ),
                (false, true) => avx2::exec_batch_avx2::<false, false, true>(
                    tok, dst, lits, c.tok, c.ll, c.offc, c.raw, c.esc, n, 0, st,
                ),
                (false, false) => avx2::exec_batch_avx2::<false, false, false>(
                    tok, dst, lits, c.tok, c.ll, c.offc, c.raw, c.esc, n, 0, st,
                ),
            },
            #[cfg(all(feature = "simd", target_arch = "aarch64", target_endian = "little"))]
            Tier::Neon(tok) => match (c.delta, c.n_esc == 0) {
                (true, true) => neon::exec_batch_neon::<true, false, true>(
                    tok, dst, lits, c.tok, c.ll, c.offc, c.raw, c.esc, n, 0, st,
                ),
                (true, false) => neon::exec_batch_neon::<true, false, false>(
                    tok, dst, lits, c.tok, c.ll, c.offc, c.raw, c.esc, n, 0, st,
                ),
                (false, true) => neon::exec_batch_neon::<false, false, true>(
                    tok, dst, lits, c.tok, c.ll, c.offc, c.raw, c.esc, n, 0, st,
                ),
                (false, false) => neon::exec_batch_neon::<false, false, false>(
                    tok, dst, lits, c.tok, c.ll, c.offc, c.raw, c.esc, n, 0, st,
                ),
            },
            #[cfg(all(feature = "simd", target_arch = "wasm32", target_feature = "simd128"))]
            Tier::Wasm128(tok) => {
                use wasm::{ESC_DIRECT, ESC_NONE, ESC_SWAR, exec_batch_wasm};
                let esc_mode = if c.n_esc == 0 {
                    ESC_NONE
                } else if c.n_esc * 8 >= c.n_tok {
                    ESC_DIRECT
                } else {
                    ESC_SWAR
                };
                match (c.delta, esc_mode) {
                    (true, ESC_NONE) => exec_batch_wasm::<true, false, ESC_NONE>(
                        tok, dst, lits, c.tok, c.ll, c.offc, c.raw, c.esc, n, 0, st,
                    ),
                    (true, ESC_SWAR) => exec_batch_wasm::<true, false, ESC_SWAR>(
                        tok, dst, lits, c.tok, c.ll, c.offc, c.raw, c.esc, n, 0, st,
                    ),
                    (true, _) => exec_batch_wasm::<true, false, ESC_DIRECT>(
                        tok, dst, lits, c.tok, c.ll, c.offc, c.raw, c.esc, n, 0, st,
                    ),
                    (false, ESC_NONE) => exec_batch_wasm::<false, false, ESC_NONE>(
                        tok, dst, lits, c.tok, c.ll, c.offc, c.raw, c.esc, n, 0, st,
                    ),
                    (false, ESC_SWAR) => exec_batch_wasm::<false, false, ESC_SWAR>(
                        tok, dst, lits, c.tok, c.ll, c.offc, c.raw, c.esc, n, 0, st,
                    ),
                    (false, _) => exec_batch_wasm::<false, false, ESC_DIRECT>(
                        tok, dst, lits, c.tok, c.ll, c.offc, c.raw, c.esc, n, 0, st,
                    ),
                }
            }
            Tier::Portable => exec_go(dst, lits, c, n, st),
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn exec_flat(
        self,
        dst: &mut [u8],
        lits: &[u8],
        c: &Chunk<'_>,
        k0: usize,
        k: usize,
        cur: [usize; 4],
        st: &mut [usize; 4],
    ) {
        #[cfg(all(
            feature = "simd",
            any(
                all(target_arch = "x86_64", target_feature = "sse2"),
                all(target_arch = "aarch64", target_endian = "little"),
                all(target_arch = "wasm32", target_feature = "simd128")
            )
        ))]
        let (n, tok_s, ll_s, offc_s, esc_s, pos) = (
            k - k0,
            &c.tok[k0..],
            &c.ll[cur[0]..],
            &c.offc[cur[1]..],
            &c.esc[cur[2]..],
            cur[3],
        );
        match self {
            #[cfg(all(feature = "avx512", target_arch = "x86_64", target_feature = "sse2"))]
            Tier::Avx512(tok) => {
                use avx512::{ESC_BRANCH, ESC_NONE, ESC_WIDE, exec_v4x};
                let many_esc = c.n_esc * 8 >= c.n_tok;
                match (many_esc, c.n_esc == 0, c.delta) {
                    (true, _, true) => exec_v4x::<true, true, ESC_WIDE>(
                        tok, dst, lits, tok_s, ll_s, offc_s, c.raw, esc_s, n, pos, st,
                    ),
                    (true, _, false) => exec_v4x::<false, true, ESC_WIDE>(
                        tok, dst, lits, tok_s, ll_s, offc_s, c.raw, esc_s, n, pos, st,
                    ),
                    (false, true, true) => exec_v4x::<true, true, ESC_NONE>(
                        tok, dst, lits, tok_s, ll_s, offc_s, c.raw, esc_s, n, pos, st,
                    ),
                    (false, true, false) => exec_v4x::<false, true, ESC_NONE>(
                        tok, dst, lits, tok_s, ll_s, offc_s, c.raw, esc_s, n, pos, st,
                    ),
                    (false, false, true) => exec_v4x::<true, true, ESC_BRANCH>(
                        tok, dst, lits, tok_s, ll_s, offc_s, c.raw, esc_s, n, pos, st,
                    ),
                    (false, false, false) => exec_v4x::<false, true, ESC_BRANCH>(
                        tok, dst, lits, tok_s, ll_s, offc_s, c.raw, esc_s, n, pos, st,
                    ),
                }
            }
            #[cfg(all(feature = "simd", target_arch = "x86_64", target_feature = "sse2"))]
            Tier::Avx2(tok) => match (c.delta, c.n_esc == 0) {
                (true, true) => avx2::exec_batch_avx2::<true, true, true>(
                    tok, dst, lits, tok_s, ll_s, offc_s, c.raw, esc_s, n, pos, st,
                ),
                (true, false) => avx2::exec_batch_avx2::<true, true, false>(
                    tok, dst, lits, tok_s, ll_s, offc_s, c.raw, esc_s, n, pos, st,
                ),
                (false, true) => avx2::exec_batch_avx2::<false, true, true>(
                    tok, dst, lits, tok_s, ll_s, offc_s, c.raw, esc_s, n, pos, st,
                ),
                (false, false) => avx2::exec_batch_avx2::<false, true, false>(
                    tok, dst, lits, tok_s, ll_s, offc_s, c.raw, esc_s, n, pos, st,
                ),
            },
            #[cfg(all(feature = "simd", target_arch = "aarch64", target_endian = "little"))]
            Tier::Neon(tok) => match (c.delta, c.n_esc == 0) {
                (true, true) => neon::exec_batch_neon::<true, true, true>(
                    tok, dst, lits, tok_s, ll_s, offc_s, c.raw, esc_s, n, pos, st,
                ),
                (true, false) => neon::exec_batch_neon::<true, true, false>(
                    tok, dst, lits, tok_s, ll_s, offc_s, c.raw, esc_s, n, pos, st,
                ),
                (false, true) => neon::exec_batch_neon::<false, true, true>(
                    tok, dst, lits, tok_s, ll_s, offc_s, c.raw, esc_s, n, pos, st,
                ),
                (false, false) => neon::exec_batch_neon::<false, true, false>(
                    tok, dst, lits, tok_s, ll_s, offc_s, c.raw, esc_s, n, pos, st,
                ),
            },
            #[cfg(all(feature = "simd", target_arch = "wasm32", target_feature = "simd128"))]
            Tier::Wasm128(tok) => {
                use wasm::{ESC_DIRECT, ESC_NONE, ESC_SWAR, exec_batch_wasm};
                let esc_mode = if c.n_esc == 0 {
                    ESC_NONE
                } else if c.n_esc * 8 >= c.n_tok {
                    ESC_DIRECT
                } else {
                    ESC_SWAR
                };
                match (c.delta, esc_mode) {
                    (true, ESC_NONE) => exec_batch_wasm::<true, true, ESC_NONE>(
                        tok, dst, lits, tok_s, ll_s, offc_s, c.raw, esc_s, n, pos, st,
                    ),
                    (true, ESC_SWAR) => exec_batch_wasm::<true, true, ESC_SWAR>(
                        tok, dst, lits, tok_s, ll_s, offc_s, c.raw, esc_s, n, pos, st,
                    ),
                    (true, _) => exec_batch_wasm::<true, true, ESC_DIRECT>(
                        tok, dst, lits, tok_s, ll_s, offc_s, c.raw, esc_s, n, pos, st,
                    ),
                    (false, ESC_NONE) => exec_batch_wasm::<false, true, ESC_NONE>(
                        tok, dst, lits, tok_s, ll_s, offc_s, c.raw, esc_s, n, pos, st,
                    ),
                    (false, ESC_SWAR) => exec_batch_wasm::<false, true, ESC_SWAR>(
                        tok, dst, lits, tok_s, ll_s, offc_s, c.raw, esc_s, n, pos, st,
                    ),
                    (false, _) => exec_batch_wasm::<false, true, ESC_DIRECT>(
                        tok, dst, lits, tok_s, ll_s, offc_s, c.raw, esc_s, n, pos, st,
                    ),
                }
            }
            Tier::Portable => exec_flat_go(dst, lits, c, k0, k, cur, st),
        }
    }
}

#[inline(always)]
pub(super) fn load64(b: &[u8], i: usize) -> u64 {
    u64::from_le_bytes(b[i..i + 8].try_into().unwrap())
}

#[inline(always)]
fn load256(b: &[u8], i: usize) -> [u8; 32] {
    b[i..i + 32].try_into().unwrap()
}

#[inline(always)]
fn store256(b: &mut [u8], i: usize, v: [u8; 32]) {
    b[i..i + 32].copy_from_slice(&v);
}

#[inline(always)]
fn raw_bits(raw: &[u8], pos: usize, nb: usize) -> usize {
    ((load64(raw, pos >> 3) >> (pos & 7)) & ((1u64 << nb) - 1)) as usize
}

const LO: u64 = 0x0101010101010101;
const LO7: u64 = 0x7f7f7f7f7f7f7f7f;
const HI: u64 = 0x8080808080808080;

pub(super) fn tok_stats(tier: Tier, tok: &[u8]) -> (usize, usize, usize, usize, bool) {
    match tier {
        #[cfg(all(feature = "avx512", target_arch = "x86_64", target_feature = "sse2"))]
        Tier::Avx512(t) if !tok.is_empty() => {
            let (out, lit2, rep, esc4, ok) = avx512::tok_stats_v4x(t, tok);
            return (out, lit2 >> 1, tok.len() - rep, esc4 >> 2, ok);
        }
        #[cfg(all(feature = "simd", target_arch = "x86_64", target_feature = "sse2"))]
        Tier::Avx2(t) if tok.len() >= 32 => {
            let n = tok.len() & !31;
            let (mut out, mut n_lit, mut n_rep, mut n_esc, ok) = avx2::tok_stats_avx2(t, &tok[..n]);
            let mut bad = if ok { 0u64 } else { HI };
            for &b in &tok[n..] {
                out += usize::from(b >> 2);
                n_lit += usize::from((b >> 1) & 1);
                n_rep += usize::from(b & 1);
                n_esc += usize::from((b >> 7) & (b >> 2) & 1);
                bad |= u64::from(b) & ((u64::from(b) & 0x78) + 0x78);
            }
            return (out, n_lit, tok.len() - n_rep, n_esc, bad & HI == 0);
        }
        #[cfg(all(feature = "simd", target_arch = "aarch64", target_endian = "little"))]
        Tier::Neon(t) if tok.len() >= 16 => {
            let n = tok.len() & !15;
            let (mut out, mut n_lit, mut n_rep, mut n_esc, ok) = neon::tok_stats_neon(t, &tok[..n]);
            let mut bad = if ok { 0u64 } else { HI };
            for &b in &tok[n..] {
                out += usize::from(b >> 2);
                n_lit += usize::from((b >> 1) & 1);
                n_rep += usize::from(b & 1);
                n_esc += usize::from((b >> 7) & (b >> 2) & 1);
                bad |= u64::from(b) & ((u64::from(b) & 0x78) + 0x78);
            }
            return (out, n_lit, tok.len() - n_rep, n_esc, bad & HI == 0);
        }
        #[cfg(all(feature = "simd", target_arch = "wasm32", target_feature = "simd128"))]
        Tier::Wasm128(t) if tok.len() >= 16 => {
            let n = tok.len() & !15;
            let (mut out, mut n_lit, mut n_rep, mut n_esc, ok) = wasm::tok_stats_wasm(t, &tok[..n]);
            let mut bad = if ok { 0u64 } else { HI };
            for &b in &tok[n..] {
                out += usize::from(b >> 2);
                n_lit += usize::from((b >> 1) & 1);
                n_rep += usize::from(b & 1);
                n_esc += usize::from((b >> 7) & (b >> 2) & 1);
                bad |= u64::from(b) & ((u64::from(b) & 0x78) + 0x78);
            }
            return (out, n_lit, tok.len() - n_rep, n_esc, bad & HI == 0);
        }
        _ => {}
    }
    let (mut out, mut n_lit, mut n_rep, mut n_esc, mut i) = (0, 0, 0, 0, 0);
    let mut bad = 0u64;
    while i + 8 <= tok.len() {
        let x = load64(tok, i);
        n_lit += (x & (LO << 1)).count_ones() as usize;
        n_rep += (x & LO).count_ones() as usize;
        n_esc += (x & (x << 5) & HI).count_ones() as usize;
        bad |= x & ((x & 0x7878787878787878) + 0x7878787878787878);
        let y = (x >> 2) & 0x3f3f3f3f3f3f3f3f;
        let y = (y & 0x00ff00ff00ff00ff) + ((y >> 8) & 0x00ff00ff00ff00ff);
        out += (y.wrapping_mul(0x0001000100010001) >> 48) as usize;
        i += 8;
    }
    for &b in &tok[i..] {
        out += usize::from(b >> 2);
        n_lit += usize::from((b >> 1) & 1);
        n_rep += usize::from(b & 1);
        n_esc += usize::from((b >> 7) & (b >> 2) & 1);
        bad |= u64::from(b) & ((u64::from(b) & 0x78) + 0x78);
    }
    (out, n_lit, tok.len() - n_rep, n_esc, bad & HI == 0)
}

pub(super) fn ll_stats(tier: Tier, ll: &[u8]) -> (usize, usize, bool) {
    match tier {
        #[cfg(all(feature = "avx512", target_arch = "x86_64", target_feature = "sse2"))]
        Tier::Avx512(t) if !ll.is_empty() => return avx512::ll_stats_v4x(t, ll),
        #[cfg(all(feature = "simd", target_arch = "x86_64", target_feature = "sse2"))]
        Tier::Avx2(t) if ll.len() >= 32 => {
            let n = ll.len() & !31;
            let (mut sum, mut n_esc, ok) = avx2::ll_stats_avx2(t, &ll[..n]);
            let mut bad = if ok { 0u64 } else { HI };
            for &v in &ll[n..] {
                sum += usize::from(v);
                if usize::from(v) == MAX_LEN + 1 {
                    n_esc += 1;
                }
                if usize::from(v.wrapping_sub(1)) > MAX_LEN {
                    bad = HI;
                }
            }
            return (sum, n_esc, bad & HI == 0);
        }
        #[cfg(all(feature = "simd", target_arch = "aarch64", target_endian = "little"))]
        Tier::Neon(t) if ll.len() >= 16 => {
            let n = ll.len() & !15;
            let (mut sum, mut n_esc, ok) = neon::ll_stats_neon(t, &ll[..n]);
            let mut bad = if ok { 0u64 } else { HI };
            for &v in &ll[n..] {
                sum += usize::from(v);
                if usize::from(v) == MAX_LEN + 1 {
                    n_esc += 1;
                }
                if usize::from(v.wrapping_sub(1)) > MAX_LEN {
                    bad = HI;
                }
            }
            return (sum, n_esc, bad & HI == 0);
        }
        #[cfg(all(feature = "simd", target_arch = "wasm32", target_feature = "simd128"))]
        Tier::Wasm128(t) if ll.len() >= 16 => {
            let n = ll.len() & !15;
            let (mut sum, mut n_esc, ok) = wasm::ll_stats_wasm(t, &ll[..n]);
            let mut bad = if ok { 0u64 } else { HI };
            for &v in &ll[n..] {
                sum += usize::from(v);
                if usize::from(v) == MAX_LEN + 1 {
                    n_esc += 1;
                }
                if usize::from(v.wrapping_sub(1)) > MAX_LEN {
                    bad = HI;
                }
            }
            return (sum, n_esc, bad & HI == 0);
        }
        _ => {}
    }
    let (mut sum, mut n_esc, mut i) = (0, 0, 0);
    let mut bad = 0u64;
    while i + 8 <= ll.len() {
        let x = load64(ll, i);
        let z = x ^ 0x2121212121212121;
        n_esc += (!(((z & LO7) + LO7) | z) & HI).count_ones() as usize;
        bad |= !(((x & LO7) + LO7) | x) | ((x & LO7) + 0x5e5e5e5e5e5e5e5e) | x;
        let y = (x & 0x00ff00ff00ff00ff) + ((x >> 8) & 0x00ff00ff00ff00ff);
        sum += (y.wrapping_mul(0x0001000100010001) >> 48) as usize;
        i += 8;
    }
    for &v in &ll[i..] {
        sum += usize::from(v);
        if usize::from(v) == MAX_LEN + 1 {
            n_esc += 1;
        }
        if usize::from(v.wrapping_sub(1)) > MAX_LEN {
            bad = HI;
        }
    }
    (sum, n_esc, bad & HI == 0)
}

pub(super) fn off_stats(tier: Tier, offc: &[u8]) -> (usize, bool) {
    match tier {
        #[cfg(all(feature = "avx512", target_arch = "x86_64", target_feature = "sse2"))]
        Tier::Avx512(t) if !offc.is_empty() => {
            let (sum, zeros, ok) = avx512::off_stats_v4x(t, offc);
            return (sum + zeros - offc.len(), ok);
        }
        #[cfg(all(feature = "simd", target_arch = "x86_64", target_feature = "sse2"))]
        Tier::Avx2(t) if offc.len() >= 32 => {
            let n = offc.len() & !31;
            let (mut bits, ok) = avx2::off_stats_avx2(t, &offc[..n]);
            let mut bad = if ok { 0u64 } else { HI };
            for &s in &offc[n..] {
                bits += (OFF_TAB[usize::from(s)] >> 24) as usize;
                if s.wrapping_sub(1) >= 175 {
                    bad = HI;
                }
            }
            return (bits, bad & HI == 0);
        }
        #[cfg(all(feature = "simd", target_arch = "aarch64", target_endian = "little"))]
        Tier::Neon(t) if offc.len() >= 16 => {
            let n = offc.len() & !15;
            let (mut bits, ok) = neon::off_stats_neon(t, &offc[..n]);
            let mut bad = if ok { 0u64 } else { HI };
            for &s in &offc[n..] {
                bits += (OFF_TAB[usize::from(s)] >> 24) as usize;
                if s.wrapping_sub(1) >= 175 {
                    bad = HI;
                }
            }
            return (bits, bad & HI == 0);
        }
        #[cfg(all(feature = "simd", target_arch = "wasm32", target_feature = "simd128"))]
        Tier::Wasm128(t) if offc.len() >= 16 => {
            let n = offc.len() & !15;
            let (mut bits, ok) = wasm::off_stats_wasm(t, &offc[..n]);
            let mut bad = if ok { 0u64 } else { HI };
            for &s in &offc[n..] {
                bits += (OFF_TAB[usize::from(s)] >> 24) as usize;
                if s.wrapping_sub(1) >= 175 {
                    bad = HI;
                }
            }
            return (bits, bad & HI == 0);
        }
        _ => {}
    }
    let (mut n, mut i) = (0, 0);
    let mut bad = 0u64;
    while i + 8 <= offc.len() {
        let x = load64(offc, i);
        bad |= !(((x & LO7) + LO7) | x) | (x & ((x & LO7) + 0x5050505050505050));
        let y = (x >> 3) & 0x1f1f1f1f1f1f1f1f;
        n += (y.wrapping_mul(0x0101010101010101) >> 56) as usize;
        n -= ((((y & LO7) + LO7) | y) & HI).count_ones() as usize;
        i += 8;
    }
    for &s in &offc[i..] {
        n += (OFF_TAB[usize::from(s)] >> 24) as usize;
        if s.wrapping_sub(1) >= 175 {
            bad = HI;
        }
    }
    (n, bad & HI == 0)
}

fn delta_ref(lv: &mut [u8; 32], dst: &[u8], d: usize, r: usize) {
    if r >= 32 {
        for (v, x) in lv.iter_mut().zip(load256(dst, d - r)) {
            *v = v.wrapping_add(x);
        }
        return;
    }
    let (rs, r) = (d - r, r.max(1));
    let mut k = 0;
    for v in lv.iter_mut() {
        *v = v.wrapping_add(dst[rs + k]);
        k += 1;
        if k == r {
            k = 0;
        }
    }
}

fn exec_go(dst: &mut [u8], lits: &[u8], c: &Chunk<'_>, n: usize, st: &mut [usize; 4]) {
    let (mut d, mut l, mut last) = (st[0], st[1], st[2]);
    let (mut li, mut oi, mut gi, mut pos) = (0, 0, 0, 0);
    for &t in &c.tok[..n] {
        let lit = (usize::from(t) >> 1) & 1;
        let nrep = (usize::from(t) & 1) ^ 1;
        let mut ll = usize::from(c.ll[li]) & lit.wrapping_neg();
        li += lit;
        let ot = OFF_TAB[usize::from(c.offc[oi])];
        oi += nrep;
        let nb = (ot >> 24) as usize;
        let o = (ot & 0xffffff) as usize + raw_bits(c.raw, pos, nb);
        pos += nb & nrep.wrapping_neg();
        let mut lv = load256(lits, l);
        if c.delta {
            delta_ref(&mut lv, dst, d, last.min(d));
        }
        store256(dst, d, lv);
        if ll > MAX_LEN {
            ll += usize::from(c.esc[gi]);
            gi += 1;
            for j in (32..ll).step_by(32) {
                store256(dst, d + j, load256(lits, l + j));
            }
        }
        d += ll;
        l += ll;
        if nrep != 0 {
            last = o;
        }
        let r = last.min(d);
        let mut ml = usize::from(t >> 2);
        if ml > MAX_LEN {
            ml += usize::from(c.esc[gi]);
            gi += 1;
            if r < MAX_LEN {
                st[3] = 1;
            }
        }
        if r < ml.min(MAX_LEN) {
            for j in 0..ml {
                dst[d + j] = dst[d - r + j];
            }
        } else {
            for j in (0..ml.max(1)).step_by(32) {
                store256(dst, d + j, load256(dst, d - r + j));
            }
        }
        d += ml;
    }
    st[..3].copy_from_slice(&[d, l, last]);
}

#[allow(clippy::too_many_arguments)]
fn exec_flat_go(
    dst: &mut [u8],
    lits: &[u8],
    c: &Chunk<'_>,
    k0: usize,
    k: usize,
    cur: [usize; 4],
    st: &mut [usize; 4],
) {
    let (mut d, mut l, mut last) = (st[0], st[1], st[2]);
    let [mut li, mut oi, mut gi, mut pos] = cur;
    for &t in &c.tok[k0..k] {
        let lit = (usize::from(t) >> 1) & 1;
        let nrep = (usize::from(t) & 1) ^ 1;
        let mut ll = usize::from(c.ll[li]) & lit.wrapping_neg();
        li += lit;
        let ot = OFF_TAB[usize::from(c.offc[oi])];
        oi += nrep;
        let nb = (ot >> 24) as usize;
        let o = (ot & 0xffffff) as usize + raw_bits(c.raw, pos, nb);
        pos += nb & nrep.wrapping_neg();
        let mut lv = load256(lits, l);
        if c.delta {
            let rf = load256(dst, d - last.max(MAX_LEN).min(d));
            for (v, r) in lv.iter_mut().zip(rf) {
                *v = v.wrapping_add(r);
            }
        }
        store256(dst, d, lv);
        if ll > MAX_LEN {
            ll += usize::from(c.esc[gi]);
            gi += 1;
            for j in (32..ll).step_by(32) {
                store256(dst, d + j, load256(lits, l + j));
            }
        }
        d += ll;
        l += ll;
        if nrep != 0 {
            last = o;
        }
        let mut ml = usize::from(t >> 2);
        let r = last.max(ml.min(MAX_LEN)).min(d);
        if ml > MAX_LEN {
            ml += usize::from(c.esc[gi]);
            gi += 1;
        }
        for j in (0..ml.max(1)).step_by(32) {
            store256(dst, d + j, load256(dst, d - r + j));
        }
        d += ml;
    }
    st[..3].copy_from_slice(&[d, l, last]);
}

pub(super) fn exec_exact(
    dst: &mut [u8],
    lits: &[u8],
    c: &Chunk<'_>,
    k: usize,
    end: usize,
    cur: [usize; 4],
    st: &mut [usize; 4],
) {
    let (mut d, mut l, mut last) = (st[0], st[1], st[2]);
    let [mut li, mut oi, mut gi, mut pos] = cur;
    for &t in &c.tok[k..end] {
        if t & 2 != 0 {
            let mut ll = usize::from(c.ll[li]);
            li += 1;
            if ll > MAX_LEN {
                ll += usize::from(c.esc[gi]);
                gi += 1;
            }
            dst[d..d + ll].copy_from_slice(&lits[l..l + ll]);
            let r = if c.flat {
                last.max(MAX_LEN).min(d)
            } else {
                last.min(d)
            };
            if c.delta && r > 0 {
                for j in 0..ll.min(32) {
                    dst[d + j] = dst[d + j].wrapping_add(dst[d - r + j % r]);
                }
            }
            d += ll;
            l += ll;
        }
        if t & 1 == 0 {
            let ot = OFF_TAB[usize::from(c.offc[oi])];
            oi += 1;
            let nb = (ot >> 24) as usize;
            last = (ot & 0xffffff) as usize + raw_bits(c.raw, pos, nb);
            pos += nb;
        }
        let mut ml = usize::from(t >> 2);
        let r = if c.flat {
            last.max(ml.min(MAX_LEN)).min(d)
        } else {
            last.min(d)
        };
        if ml > MAX_LEN {
            ml += usize::from(c.esc[gi]);
            gi += 1;
            if r < MAX_LEN {
                st[3] = 1;
            }
        }
        if r >= ml {
            dst.copy_within(d - r..d - r + ml, d);
        } else {
            for j in 0..ml {
                dst[d + j] = dst[d - r + j];
            }
        }
        d += ml;
    }
    st[..3].copy_from_slice(&[d, l, last]);
}
