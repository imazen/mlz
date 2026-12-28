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
// Modifications by Imazen: Pure safe-Rust (`#![forbid(unsafe_code)]`), granular feature gates,
// archmage SIMD dispatch, outlined zero-spill `WIN64K`/`WIN512K` sliding-window + zero-panic
// clamped fallback copy kernels with `any_pat` and `wide_long_l` specialization, fallible
// allocations, and DoS hardening.

use archmage::prelude::*;

use super::{MAX_LEN, cold_hint};

// ============================================================================
// Pure-safe AVX-512 (X64V4xToken) Batched 64-op Executor + Stream Stats
// ============================================================================

pub(super) const ESC_BRANCH: u8 = 0;
pub(super) const ESC_NONE: u8 = 1;
pub(super) const ESC_WIDE: u8 = 2;

const BATCH: usize = 64;
const WIN4K: usize = 4096 + 64;
const WIN32K: usize = 32768 + 64;
const WIN64K: usize = 65536 + 64;
const WIN512K: usize = 524_288 + 64;

static PERM_TAB_X86: [[u8; 32]; 64] = {
    let mut t = [[0u8; 32]; 64];
    let mut r = 0;
    while r < 64 {
        let p = if r == 0 {
            1
        } else if r > MAX_LEN {
            MAX_LEN
        } else {
            r
        };
        let mut i = 0;
        while i < 32 {
            t[r][i] = (i % p) as u8;
            i += 1;
        }
        r += 1;
    }
    t
};

/// Compact 64-byte-aligned batch buffer (640 B total -> zero STLF pressure).
#[repr(C, align(64))]
struct Batch512 {
    ll: [u8; BATCH],
    ml: [u8; BATCH],
    offx: [u32; BATCH],
    llw: [u16; BATCH],
    mlw: [u16; BATCH],
}

#[attune(wrap, import_intrinsics)]
pub(super) fn tok_stats_v4x(_t: X64V4xToken, b: &[u8]) -> (usize, usize, usize, usize, bool) {
    let zero = _mm512_setzero_si512();
    let (mut out, mut lit, mut rep, mut esc) = (zero, zero, zero, zero);
    let (m3f, m4, m2, m1) = (
        _mm512_set1_epi8(0x3f),
        _mm512_set1_epi8(4),
        _mm512_set1_epi8(2),
        _mm512_set1_epi8(1),
    );
    let max_v = _mm512_set1_epi8(135u8 as i8);
    let mut bad = 0u64;

    let (chunks, tail) = b.as_chunks::<64>();
    for chunk in chunks {
        let t = _mm512_loadu_si512(chunk);
        let x = _mm512_and_si512(_mm512_srli_epi16::<2>(t), m3f);
        out = _mm512_add_epi64(_mm512_sad_epu8(x, zero), out);
        lit = _mm512_add_epi64(_mm512_sad_epu8(_mm512_and_si512(t, m2), zero), lit);
        rep = _mm512_add_epi64(_mm512_sad_epu8(_mm512_and_si512(t, m1), zero), rep);
        let e = _mm512_and_si512(_mm512_and_si512(_mm512_srli_epi16::<5>(t), t), m4);
        esc = _mm512_add_epi64(_mm512_sad_epu8(e, zero), esc);
        bad |= _mm512_cmpgt_epu8_mask(t, max_v);
    }
    if !tail.is_empty() {
        let mut pad = [0u8; 64];
        pad[..tail.len()].copy_from_slice(tail);
        let t = _mm512_loadu_si512(&pad);
        let x = _mm512_and_si512(_mm512_srli_epi16::<2>(t), m3f);
        out = _mm512_add_epi64(_mm512_sad_epu8(x, zero), out);
        lit = _mm512_add_epi64(_mm512_sad_epu8(_mm512_and_si512(t, m2), zero), lit);
        rep = _mm512_add_epi64(_mm512_sad_epu8(_mm512_and_si512(t, m1), zero), rep);
        let e = _mm512_and_si512(_mm512_and_si512(_mm512_srli_epi16::<5>(t), t), m4);
        esc = _mm512_add_epi64(_mm512_sad_epu8(e, zero), esc);
        bad |= _mm512_cmpgt_epu8_mask(t, max_v);
    }
    (
        _mm512_reduce_add_epi64(out) as usize,
        _mm512_reduce_add_epi64(lit) as usize,
        _mm512_reduce_add_epi64(rep) as usize,
        _mm512_reduce_add_epi64(esc) as usize,
        bad == 0,
    )
}

#[attune(wrap, import_intrinsics)]
pub(super) fn ll_stats_v4x(_t: X64V4xToken, b: &[u8]) -> (usize, usize, bool) {
    let zero = _mm512_setzero_si512();
    let (mut acc, mut cnt) = (zero, 0usize);
    let c33 = _mm512_set1_epi8((MAX_LEN + 1) as i8);
    let mut bad = 0u64;

    let (chunks, tail) = b.as_chunks::<64>();
    for chunk in chunks {
        let t = _mm512_loadu_si512(chunk);
        cnt += _mm512_cmpeq_epi8_mask(t, c33).count_ones() as usize;
        acc = _mm512_add_epi64(_mm512_sad_epu8(t, zero), acc);
        bad |= _mm512_cmpgt_epu8_mask(t, c33) | _mm512_testn_epi8_mask(t, t);
    }
    if !tail.is_empty() {
        let mut pad = [0u8; 64];
        pad[..tail.len()].copy_from_slice(tail);
        let kv = (1u64 << tail.len()) - 1;
        let t = _mm512_loadu_si512(&pad);
        cnt += _mm512_cmpeq_epi8_mask(t, c33).count_ones() as usize;
        acc = _mm512_add_epi64(_mm512_sad_epu8(t, zero), acc);
        bad |= _mm512_mask_cmpgt_epu8_mask(kv, t, c33) | _mm512_mask_testn_epi8_mask(kv, t, t);
    }
    (_mm512_reduce_add_epi64(acc) as usize, cnt, bad == 0)
}

#[attune(wrap, import_intrinsics)]
pub(super) fn off_stats_v4x(_t: X64V4xToken, b: &[u8]) -> (usize, usize, bool) {
    let zero = _mm512_setzero_si512();
    let (mut acc, mut cnt) = (zero, 0usize);
    let (c175, m1f) = (_mm512_set1_epi8(175u8 as i8), _mm512_set1_epi8(0x1f));
    let mut bad = 0u64;

    let (chunks, tail) = b.as_chunks::<64>();
    for chunk in chunks {
        let t = _mm512_loadu_si512(chunk);
        let x = _mm512_and_si512(_mm512_srli_epi16::<3>(t), m1f);
        cnt += _mm512_testn_epi8_mask(x, x).count_ones() as usize;
        acc = _mm512_add_epi64(_mm512_sad_epu8(x, zero), acc);
        bad |= _mm512_cmpgt_epu8_mask(t, c175) | _mm512_testn_epi8_mask(t, t);
    }
    if !tail.is_empty() {
        let mut pad = [0u8; 64];
        pad[..tail.len()].copy_from_slice(tail);
        let kv = (1u64 << tail.len()) - 1;
        let t = _mm512_loadu_si512(&pad);
        let x = _mm512_and_si512(_mm512_srli_epi16::<3>(t), m1f);
        cnt += _mm512_mask_testn_epi8_mask(kv, x, x).count_ones() as usize;
        acc = _mm512_add_epi64(_mm512_sad_epu8(x, zero), acc);
        bad |= _mm512_mask_cmpgt_epu8_mask(kv, t, c175) | _mm512_mask_testn_epi8_mask(kv, t, t);
    }
    (_mm512_reduce_add_epi64(acc) as usize, cnt, bad == 0)
}

// ============================================================================
// Outlined Zero-Spill Windowed Copy Kernels (`WIN64K` & `WIN512K`)
// ============================================================================

/// Non-escaped, non-DELTA, no-pattern 32-byte windowed copy kernel (`ll <= 32, ml <= 32`).
///
/// 2x unrolled and inlined so `exec_v4x` keeps all 15 ZMM constants live across batches
/// without `vzeroupper` or stack spills (~17.5 instructions/op, zero inner branches).
#[attune(v4x, import_intrinsics)]
#[inline(always)]
fn copy_win_fast_v4x<const WIN: usize, const DMASK: usize>(
    _t: X64V4xToken,
    d_win: &mut [u8; WIN],
    l_win: &[u8; WIN4K],
    x: &Batch512,
    m: usize,
    mut dr: usize,
) -> (usize, usize) {
    let mut lr = 0usize;
    let lim = m.min(BATCH);
    macro_rules! step {
        ($idx:expr) => {{
            let j = $idx;
            let li = lr & 0xFFF;
            let lv = _mm256_loadu_si256(<&[u8; 32]>::try_from(&l_win[li..li + 32]).unwrap());
            let di0 = dr & DMASK;
            _mm256_storeu_si256(
                <&mut [u8; 32]>::try_from(&mut d_win[di0..di0 + 32]).unwrap(),
                lv,
            );
            let llv = usize::from(x.ll[j]);
            let o = x.offx[j] as usize;
            dr += llv;
            lr += llv;
            let si = (dr - o) & DMASK;
            let mv = _mm256_loadu_si256(<&[u8; 32]>::try_from(&d_win[si..si + 32]).unwrap());
            let di1 = dr & DMASK;
            _mm256_storeu_si256(
                <&mut [u8; 32]>::try_from(&mut d_win[di1..di1 + 32]).unwrap(),
                mv,
            );
            dr += usize::from(x.ml[j]);
        }};
    }
    let pairs = lim & !1;
    let mut j = 0usize;
    while j < pairs {
        step!(j);
        step!(j + 1);
        j += 2;
    }
    if j < lim {
        step!(j);
    }
    (dr, lr)
}

/// Checked variant (`b == 0 && max_off > d_start`), outlined so hot `exec_v4x` stays compact.
#[attune(v4x, import_intrinsics)]
#[inline(never)]
fn copy_win_fast_chk_v4x<const WIN: usize, const DMASK: usize>(
    _t: X64V4xToken,
    d_win: &mut [u8; WIN],
    l_win: &[u8; WIN4K],
    x: &Batch512,
    m: usize,
    mut dr: usize,
) -> (usize, usize) {
    let mut lr = 0usize;
    let lim = m.min(BATCH);
    macro_rules! step {
        ($idx:expr) => {{
            let j = $idx;
            let li = lr & 0xFFF;
            let lv = _mm256_loadu_si256(<&[u8; 32]>::try_from(&l_win[li..li + 32]).unwrap());
            let di0 = dr & DMASK;
            _mm256_storeu_si256(
                <&mut [u8; 32]>::try_from(&mut d_win[di0..di0 + 32]).unwrap(),
                lv,
            );
            let llv = usize::from(x.ll[j]);
            let o = x.offx[j] as usize;
            dr += llv;
            lr += llv;
            let si = dr.saturating_sub(o) & DMASK;
            let mv = _mm256_loadu_si256(<&[u8; 32]>::try_from(&d_win[si..si + 32]).unwrap());
            let di1 = dr & DMASK;
            _mm256_storeu_si256(
                <&mut [u8; 32]>::try_from(&mut d_win[di1..di1 + 32]).unwrap(),
                mv,
            );
            dr += usize::from(x.ml[j]);
        }};
    }
    let pairs = lim & !1;
    let mut j = 0usize;
    while j < pairs {
        step!(j);
        step!(j + 1);
        j += 2;
    }
    if j < lim {
        step!(j);
    }
    (dr, lr)
}

/// Wide-escape (`ESC_WIDE`), non-DELTA, no-pattern, `llw <= 64`, `mlw <= 64` 64-byte ZMM
/// windowed copy kernel. 2x unrolled, zero inner branches, zero bounds checks!
#[attune(v4x, import_intrinsics)]
#[inline(always)]
fn copy_win_wide_fast_v4x<const WIN: usize, const DMASK: usize, const CHECK: bool>(
    _t: X64V4xToken,
    d_win: &mut [u8; WIN],
    l_win: &[u8; WIN4K],
    x: &Batch512,
    m: usize,
    mut dr: usize,
) -> (usize, usize) {
    let mut lr = 0usize;
    let lim = m.min(BATCH);
    macro_rules! step {
        ($idx:expr) => {{
            let j = $idx;
            let li = lr & 0xFFF;
            let lv = _mm512_loadu_si512(<&[u8; 64]>::try_from(&l_win[li..li + 64]).unwrap());
            let di0 = dr & DMASK;
            _mm512_storeu_si512(
                <&mut [u8; 64]>::try_from(&mut d_win[di0..di0 + 64]).unwrap(),
                lv,
            );
            let llv = usize::from(x.ll[j]);
            let o = x.offx[j] as usize;
            dr += llv;
            lr += llv;
            let si = if CHECK {
                dr.saturating_sub(o) & DMASK
            } else {
                (dr - o) & DMASK
            };
            let mv = _mm512_loadu_si512(<&[u8; 64]>::try_from(&d_win[si..si + 64]).unwrap());
            let di1 = dr & DMASK;
            _mm512_storeu_si512(
                <&mut [u8; 64]>::try_from(&mut d_win[di1..di1 + 64]).unwrap(),
                mv,
            );
            dr += usize::from(x.ml[j]);
        }};
    }
    let pairs = lim & !1;
    let mut j = 0usize;
    while j < pairs {
        step!(j);
        step!(j + 1);
        j += 2;
    }
    if j < lim {
        step!(j);
    }
    (dr, lr)
}

/// Wide-escape (`ESC_WIDE`), non-DELTA, no-pattern, `llw <= 64`, arbitrary `mlw` 64-byte ZMM
/// windowed copy kernel (hot path for `geo.protodata` and long-match blocks!).
///
/// Straight-line `ml > 64` tail (max MinLZ match length is `33 + 255 = 288 <= 4*64 + 32`) avoids
/// loop/spill overhead; `CHECK` handles `b == 0 && max_off > d_start` inside `WIN64K`/`WIN512K`.
#[attune(v4x, import_intrinsics)]
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn copy_win_wide_nopat_v4x<const WIN: usize, const DMASK: usize, const CHECK: bool>(
    _t: X64V4xToken,
    d_win: &mut [u8; WIN],
    l_win: &[u8; WIN4K],
    x: &Batch512,
    m: usize,
    mut dr: usize,
    err_flag: &mut usize,
) -> (usize, usize) {
    let mut lr = 0usize;
    let lim = m.min(BATCH);
    macro_rules! ld32_d {
        ($i:expr) => {{
            let __i = ($i) & DMASK;
            _mm256_loadu_si256(<&[u8; 32]>::try_from(&d_win[__i..__i + 32]).unwrap())
        }};
    }
    macro_rules! st32_d {
        ($i:expr, $v:expr) => {{
            let __i = ($i) & DMASK;
            let __v = $v;
            _mm256_storeu_si256(
                <&mut [u8; 32]>::try_from(&mut d_win[__i..__i + 32]).unwrap(),
                __v,
            );
        }};
    }
    macro_rules! ld64_d {
        ($i:expr) => {{
            let __i = ($i) & DMASK;
            _mm512_loadu_si512(<&[u8; 64]>::try_from(&d_win[__i..__i + 64]).unwrap())
        }};
    }
    macro_rules! st64_d {
        ($i:expr, $v:expr) => {{
            let __i = ($i) & DMASK;
            let __v = $v;
            _mm512_storeu_si512(
                <&mut [u8; 64]>::try_from(&mut d_win[__i..__i + 64]).unwrap(),
                __v,
            );
        }};
    }
    for j in 0..lim {
        let li = lr & 0xFFF;
        let lv = _mm512_loadu_si512(<&[u8; 64]>::try_from(&l_win[li..li + 64]).unwrap());
        st64_d!(dr, lv);
        let llv = usize::from(x.ll[j]);
        let o = x.offx[j] as usize;
        dr += llv;
        lr += llv;
        let ml = usize::from(x.mlw[j]);
        if CHECK && o > dr {
            cold_hint();
            if dr < ml {
                if ml <= MAX_LEN {
                    let row = _mm256_loadu_si256(&PERM_TAB_X86[dr & 63]);
                    st32_d!(dr, _mm256_permutexvar_epi8(row, ld32_d!(0)));
                } else {
                    if dr < MAX_LEN {
                        *err_flag = 1;
                    }
                    let mut off = 0usize;
                    while off < ml {
                        st32_d!(dr + off, ld32_d!(off));
                        off += 32;
                    }
                }
            } else {
                st64_d!(dr, ld64_d!(0));
                if ml > 64 {
                    st64_d!(dr + 64, ld64_d!(64));
                    if ml > 128 {
                        st64_d!(dr + 128, ld64_d!(128));
                        if ml > 192 {
                            st64_d!(dr + 192, ld64_d!(192));
                            if ml > 256 {
                                st32_d!(dr + 256, ld32_d!(256));
                            }
                        }
                    }
                }
            }
            dr += ml;
            continue;
        }
        let src = dr - o;
        st64_d!(dr, ld64_d!(src));
        if ml > 64 {
            cold_hint();
            st64_d!(dr + 64, ld64_d!(src + 64));
            if ml > 128 {
                st64_d!(dr + 128, ld64_d!(src + 128));
                if ml > 192 {
                    st64_d!(dr + 192, ld64_d!(src + 192));
                    if ml > 256 {
                        st32_d!(dr + 256, ld32_d!(src + 256));
                    }
                }
            }
        }
        dr += ml;
    }
    (dr, lr)
}

/// Non-escaped windowed copy kernel with pattern-repeat and/or DELTA support.
#[attune(v4x, import_intrinsics)]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn copy_win_noesc_v4x<
    const DELTA: bool,
    const FLAT: bool,
    const WIN: usize,
    const DMASK: usize,
    const CHECK: bool,
>(
    _t: X64V4xToken,
    d_win: &mut [u8; WIN],
    l_win: &[u8; WIN4K],
    x: &Batch512,
    m: usize,
    mut dr: usize,
    mut last: usize,
) -> (usize, usize, usize) {
    let mut lr = 0usize;
    let lim = m.min(BATCH);
    for j in 0..lim {
        let li = lr & 0xFFF;
        let mut lv = _mm256_loadu_si256(<&[u8; 32]>::try_from(&l_win[li..li + 32]).unwrap());
        if DELTA {
            let mut off_d = last;
            if FLAT {
                off_d = off_d.max(MAX_LEN);
            }
            if CHECK {
                off_d = off_d.min(dr);
            }
            let rs = (dr - off_d) & DMASK;
            let rv = if !FLAT && off_d < MAX_LEN {
                cold_hint();
                let row = _mm256_loadu_si256(&PERM_TAB_X86[off_d & 63]);
                _mm256_permutexvar_epi8(
                    row,
                    _mm256_loadu_si256(<&[u8; 32]>::try_from(&d_win[rs..rs + 32]).unwrap()),
                )
            } else {
                _mm256_loadu_si256(<&[u8; 32]>::try_from(&d_win[rs..rs + 32]).unwrap())
            };
            lv = _mm256_add_epi8(lv, rv);
        }
        let di0 = dr & DMASK;
        _mm256_storeu_si256(
            <&mut [u8; 32]>::try_from(&mut d_win[di0..di0 + 32]).unwrap(),
            lv,
        );
        let llv = usize::from(x.ll[j]);
        let ml = usize::from(x.ml[j]);
        let mut o = x.offx[j] as usize;
        dr += llv;
        lr += llv;
        if DELTA {
            last = o;
            if FLAT && o < ml {
                cold_hint();
                o = ml;
            }
        }
        if CHECK && o > dr {
            cold_hint();
            o = dr;
        }
        let si = (dr - o) & DMASK;
        let mv = if !FLAT && o < ml {
            cold_hint();
            let row = _mm256_loadu_si256(&PERM_TAB_X86[o & 63]);
            _mm256_permutexvar_epi8(
                row,
                _mm256_loadu_si256(<&[u8; 32]>::try_from(&d_win[si..si + 32]).unwrap()),
            )
        } else {
            _mm256_loadu_si256(<&[u8; 32]>::try_from(&d_win[si..si + 32]).unwrap())
        };
        let di1 = dr & DMASK;
        _mm256_storeu_si256(
            <&mut [u8; 32]>::try_from(&mut d_win[di1..di1 + 32]).unwrap(),
            mv,
        );
        dr += ml;
    }
    (dr, lr, last)
}

/// Rare-escape (`ESC_BRANCH`) windowed copy kernel.
#[attune(v4x, import_intrinsics)]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn copy_win_branch_v4x<
    const DELTA: bool,
    const FLAT: bool,
    const WIN: usize,
    const DMASK: usize,
    const CHECK: bool,
>(
    _t: X64V4xToken,
    d_win: &mut [u8; WIN],
    l_win: &[u8; WIN32K],
    x: &Batch512,
    esc: &[u8],
    m: usize,
    mut dr: usize,
    mut last: usize,
    mut gi: usize,
    err_flag: &mut usize,
) -> (usize, usize, usize, usize) {
    let mut lr = 0usize;
    let esc_lim = esc.len().saturating_sub(1);
    let lim = m.min(BATCH);
    macro_rules! ld32_m {
        ($w:expr, $i:expr, $mk:expr) => {{
            let __i = ($i) & $mk;
            _mm256_loadu_si256(<&[u8; 32]>::try_from(&$w[__i..__i + 32]).unwrap())
        }};
    }
    macro_rules! st32_m {
        ($w:expr, $i:expr, $mk:expr, $v:expr) => {{
            let __i = ($i) & $mk;
            let __v = $v;
            _mm256_storeu_si256(
                <&mut [u8; 32]>::try_from(&mut $w[__i..__i + 32]).unwrap(),
                __v,
            );
        }};
    }
    for j in 0..lim {
        let mut llv = usize::from(x.ll[j]);
        let mut ml = usize::from(x.ml[j]);
        let mut lv = ld32_m!(l_win, lr, 0x7FFF);
        if DELTA {
            let mut off_d = last;
            if FLAT {
                off_d = off_d.max(MAX_LEN);
            }
            if CHECK {
                off_d = off_d.min(dr);
            }
            let rs = dr - off_d;
            let rv = if !FLAT && off_d < MAX_LEN {
                cold_hint();
                let row = _mm256_loadu_si256(&PERM_TAB_X86[off_d & 63]);
                _mm256_permutexvar_epi8(row, ld32_m!(d_win, rs, DMASK))
            } else {
                ld32_m!(d_win, rs, DMASK)
            };
            lv = _mm256_add_epi8(lv, rv);
        }
        st32_m!(d_win, dr, DMASK, lv);
        let mut o = x.offx[j] as usize;
        if llv == MAX_LEN + 1 {
            cold_hint();
            let e = usize::from(esc[gi.min(esc_lim)]);
            gi += 1;
            llv = e + MAX_LEN + 1;
            st32_m!(d_win, dr + 32, DMASK, ld32_m!(l_win, lr + 32, 0x7FFF));
            st32_m!(d_win, dr + 64, DMASK, ld32_m!(l_win, lr + 64, 0x7FFF));
            let mut off = 96usize;
            while off < llv {
                st32_m!(d_win, dr + off, DMASK, ld32_m!(l_win, lr + off, 0x7FFF));
                st32_m!(
                    d_win,
                    dr + off + 32,
                    DMASK,
                    ld32_m!(l_win, lr + off + 32, 0x7FFF)
                );
                off += 64;
            }
        }
        dr += llv;
        lr += llv;
        if DELTA {
            last = o;
        }
        if FLAT && DELTA && o < ml {
            cold_hint();
            o = if ml == MAX_LEN + 1 {
                o.max(MAX_LEN)
            } else {
                ml
            };
        }
        if CHECK && o > dr {
            cold_hint();
            o = dr;
        }
        let src = dr - o;
        let v = if !FLAT && o < ml {
            cold_hint();
            let row = _mm256_loadu_si256(&PERM_TAB_X86[o & 63]);
            _mm256_permutexvar_epi8(row, ld32_m!(d_win, src, DMASK))
        } else {
            ld32_m!(d_win, src, DMASK)
        };
        st32_m!(d_win, dr, DMASK, v);
        if ml == MAX_LEN + 1 {
            cold_hint();
            if !FLAT && dr - src < MAX_LEN {
                *err_flag = 1;
            }
            let e = usize::from(esc[gi.min(esc_lim)]);
            gi += 1;
            ml = e + MAX_LEN + 1;
            st32_m!(d_win, dr + 32, DMASK, ld32_m!(d_win, src + 32, DMASK));
            st32_m!(d_win, dr + 64, DMASK, ld32_m!(d_win, src + 64, DMASK));
            let mut off = 96usize;
            while off < ml {
                st32_m!(d_win, dr + off, DMASK, ld32_m!(d_win, src + off, DMASK));
                st32_m!(
                    d_win,
                    dr + off + 32,
                    DMASK,
                    ld32_m!(d_win, src + off + 32, DMASK)
                );
                off += 64;
            }
        }
        dr += ml;
    }
    (dr, lr, last, gi)
}

/// General wide-escape (`ESC_WIDE`) windowed copy kernel.
#[attune(v4x, import_intrinsics)]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn copy_win_wide_v4x<
    const DELTA: bool,
    const FLAT: bool,
    const WIN: usize,
    const DMASK: usize,
    const CHECK: bool,
>(
    _t: X64V4xToken,
    d_win: &mut [u8; WIN],
    l_win: &[u8; WIN32K],
    x: &Batch512,
    m: usize,
    mut dr: usize,
    mut last: usize,
    err_flag: &mut usize,
) -> (usize, usize, usize) {
    let mut lr = 0usize;
    let lim = m.min(BATCH);
    macro_rules! ld32_m {
        ($w:expr, $i:expr, $mk:expr) => {{
            let __i = ($i) & $mk;
            _mm256_loadu_si256(<&[u8; 32]>::try_from(&$w[__i..__i + 32]).unwrap())
        }};
    }
    macro_rules! st32_m {
        ($w:expr, $i:expr, $mk:expr, $v:expr) => {{
            let __i = ($i) & $mk;
            let __v = $v;
            _mm256_storeu_si256(
                <&mut [u8; 32]>::try_from(&mut $w[__i..__i + 32]).unwrap(),
                __v,
            );
        }};
    }
    macro_rules! ld64_m {
        ($w:expr, $i:expr, $mk:expr) => {{
            let __i = ($i) & $mk;
            _mm512_loadu_si512(<&[u8; 64]>::try_from(&$w[__i..__i + 64]).unwrap())
        }};
    }
    macro_rules! st64_m {
        ($w:expr, $i:expr, $mk:expr, $v:expr) => {{
            let __i = ($i) & $mk;
            let __v = $v;
            _mm512_storeu_si512(
                <&mut [u8; 64]>::try_from(&mut $w[__i..__i + 64]).unwrap(),
                __v,
            );
        }};
    }
    for j in 0..lim {
        let mut lv = ld64_m!(l_win, lr, 0x7FFF);
        if DELTA {
            let mut off_d = last;
            if FLAT {
                off_d = off_d.max(MAX_LEN);
            }
            if CHECK {
                off_d = off_d.min(dr);
            }
            let rs = dr - off_d;
            let rv = if !FLAT && off_d < MAX_LEN {
                cold_hint();
                let row = _mm256_loadu_si256(&PERM_TAB_X86[off_d & 63]);
                _mm256_permutexvar_epi8(row, ld32_m!(d_win, rs, DMASK))
            } else {
                ld32_m!(d_win, rs, DMASK)
            };
            lv = _mm512_add_epi8(lv, _mm512_zextsi256_si512(rv));
        }
        st64_m!(d_win, dr, DMASK, lv);
        let llv = usize::from(x.llw[j]);
        let mut o = x.offx[j] as usize;
        if llv > 64 {
            cold_hint();
            let mut off = 64usize;
            while off < llv {
                st64_m!(d_win, dr + off, DMASK, ld64_m!(l_win, lr + off, 0x7FFF));
                off += 64;
            }
        }
        dr += llv;
        lr += llv;
        if DELTA {
            last = o;
        }
        if FLAT && DELTA {
            let tc = usize::from(x.ml[j]);
            if o < tc {
                cold_hint();
                o = if tc == MAX_LEN + 1 {
                    o.max(MAX_LEN)
                } else {
                    tc
                };
            }
        }
        if CHECK && o > dr {
            cold_hint();
            o = dr;
        }
        let src = dr - o;
        let ml = usize::from(x.mlw[j]);
        if o < ml {
            cold_hint();
            if !FLAT && ml <= MAX_LEN {
                let row = _mm256_loadu_si256(&PERM_TAB_X86[o & 63]);
                st32_m!(
                    d_win,
                    dr,
                    DMASK,
                    _mm256_permutexvar_epi8(row, ld32_m!(d_win, src, DMASK))
                );
            } else {
                if !FLAT && o < MAX_LEN {
                    *err_flag = 1;
                }
                let mut off = 0usize;
                while off < ml {
                    st32_m!(d_win, dr + off, DMASK, ld32_m!(d_win, src + off, DMASK));
                    off += 32;
                }
            }
        } else {
            st64_m!(d_win, dr, DMASK, ld64_m!(d_win, src, DMASK));
            if ml > 64 {
                cold_hint();
                let mut off = 64usize;
                while off < ml {
                    st64_m!(d_win, dr + off, DMASK, ld64_m!(d_win, src + off, DMASK));
                    off += 64;
                }
            }
        }
        dr += ml;
    }
    (dr, lr, last)
}

// ============================================================================
// Outlined Zero-Panic-Check Clamped Fallback Kernels (offsets > window / <64K)
// ============================================================================

/// Zero-branch clamped 32-byte fallback kernel (when offset exceeds window or `dst < 64K`).
#[attune(v4x, import_intrinsics)]
#[inline(never)]
fn copy_clamp_fast_v4x(
    _t: X64V4xToken,
    dst: &mut [u8],
    l_win: &[u8; WIN4K],
    x: &Batch512,
    m: usize,
    mut d: usize,
) -> (usize, usize) {
    if dst.len() < 64 {
        return (d, 0);
    }
    let d_lim = dst.len() - 64;
    let mut lr = 0usize;
    let lim = m.min(BATCH);
    macro_rules! step {
        ($idx:expr) => {{
            let j = $idx;
            let li = lr & 0xFFF;
            let lv = _mm256_loadu_si256(<&[u8; 32]>::try_from(&l_win[li..li + 32]).unwrap());
            let d0 = d.min(d_lim);
            _mm256_storeu_si256(
                <&mut [u8; 32]>::try_from(&mut dst[d0..d0 + 32]).unwrap(),
                lv,
            );
            let llv = usize::from(x.ll[j]);
            let o = x.offx[j] as usize;
            d += llv;
            lr += llv;
            let d1 = d.min(d_lim);
            let si = d1.saturating_sub(o);
            let mv = _mm256_loadu_si256(<&[u8; 32]>::try_from(&dst[si..si + 32]).unwrap());
            _mm256_storeu_si256(
                <&mut [u8; 32]>::try_from(&mut dst[d1..d1 + 32]).unwrap(),
                mv,
            );
            d += usize::from(x.ml[j]);
        }};
    }
    let pairs = lim & !1;
    let mut j = 0usize;
    while j < pairs {
        step!(j);
        step!(j + 1);
        j += 2;
    }
    if j < lim {
        step!(j);
    }
    (d, lr)
}

/// Zero-panic-check clamped wide-escape no-pattern kernel (`llw <= 64`, `any_pat == 0`,
/// `max_off <= d`) — handles `geo_pb` `64K..118K` with zero bounds checks and zero `o < ml`!
#[attune(v4x, import_intrinsics)]
#[inline(never)]
fn copy_clamp_wide_nopat_v4x(
    _t: X64V4xToken,
    dst: &mut [u8],
    l_win: &[u8; WIN4K],
    x: &Batch512,
    m: usize,
    mut d: usize,
) -> (usize, usize) {
    if dst.len() < 64 {
        return (d, 0);
    }
    let d_lim = dst.len() - 64;
    let mut lr = 0usize;
    let lim = m.min(BATCH);
    macro_rules! ld64_d {
        ($i:expr) => {{
            let __i = ($i).min(d_lim);
            _mm512_loadu_si512(<&[u8; 64]>::try_from(&dst[__i..__i + 64]).unwrap())
        }};
    }
    macro_rules! st64_d {
        ($i:expr, $v:expr) => {{
            let __i = ($i).min(d_lim);
            let __v = $v;
            _mm512_storeu_si512(
                <&mut [u8; 64]>::try_from(&mut dst[__i..__i + 64]).unwrap(),
                __v,
            );
        }};
    }
    for j in 0..lim {
        let li = lr & 0xFFF;
        let lv = _mm512_loadu_si512(<&[u8; 64]>::try_from(&l_win[li..li + 64]).unwrap());
        let d0 = d.min(d_lim);
        _mm512_storeu_si512(
            <&mut [u8; 64]>::try_from(&mut dst[d0..d0 + 64]).unwrap(),
            lv,
        );
        let llv = usize::from(x.ll[j]);
        let o = x.offx[j] as usize;
        d += llv;
        lr += llv;
        let d1 = d.min(d_lim);
        let src = d1.saturating_sub(o);
        let v = _mm512_loadu_si512(<&[u8; 64]>::try_from(&dst[src..src + 64]).unwrap());
        _mm512_storeu_si512(<&mut [u8; 64]>::try_from(&mut dst[d1..d1 + 64]).unwrap(), v);
        let ml = usize::from(x.mlw[j]);
        if ml > 64 {
            cold_hint();
            st64_d!(d + 64, ld64_d!(src + 64));
            if ml > 128 {
                st64_d!(d + 128, ld64_d!(src + 128));
                if ml > 192 {
                    st64_d!(d + 192, ld64_d!(src + 192));
                    if ml > 256 {
                        let di = (d + 256).min(d_lim);
                        let si = (src + 256).min(d_lim);
                        let v32 =
                            _mm256_loadu_si256(<&[u8; 32]>::try_from(&dst[si..si + 32]).unwrap());
                        _mm256_storeu_si256(
                            <&mut [u8; 32]>::try_from(&mut dst[di..di + 32]).unwrap(),
                            v32,
                        );
                    }
                }
            }
        }
        d += ml;
    }
    (d, lr)
}

/// Universal zero-panic-check fallback kernel (uses `d1.saturating_sub(o)` so LLVM eliminates
/// all slice bounds checks even across cold branches).
#[attune(v4x, import_intrinsics)]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn copy_fallback_v4x<const DELTA: bool, const FLAT: bool, const ESC: u8>(
    _t: X64V4xToken,
    dst: &mut [u8],
    lits: &[u8],
    x: &Batch512,
    esc: &[u8],
    m: usize,
    mut d: usize,
    mut l_at: usize,
    mut last: usize,
    mut gi: usize,
    err_flag: &mut usize,
) -> (usize, usize, usize, usize) {
    if dst.len() < 64 || lits.len() < 64 {
        return (d, l_at, last, gi);
    }
    let d_lim = dst.len() - 64;
    let l_lim = lits.len() - 64;
    let esc_lim = esc.len().saturating_sub(1);
    let wide = ESC == ESC_WIDE;
    let lim = m.min(BATCH);

    macro_rules! ld32_c {
        ($s:expr, $lm:expr, $i:expr) => {{
            let __i = ($i).min($lm);
            _mm256_loadu_si256(<&[u8; 32]>::try_from(&$s[__i..__i + 32]).unwrap())
        }};
    }
    macro_rules! st32_c {
        ($s:expr, $lm:expr, $i:expr, $v:expr) => {{
            let __i = ($i).min($lm);
            let __v = $v;
            _mm256_storeu_si256(
                <&mut [u8; 32]>::try_from(&mut $s[__i..__i + 32]).unwrap(),
                __v,
            );
        }};
    }
    macro_rules! ld64_c {
        ($s:expr, $lm:expr, $i:expr) => {{
            let __i = ($i).min($lm);
            _mm512_loadu_si512(<&[u8; 64]>::try_from(&$s[__i..__i + 64]).unwrap())
        }};
    }
    macro_rules! st64_c {
        ($s:expr, $lm:expr, $i:expr, $v:expr) => {{
            let __i = ($i).min($lm);
            let __v = $v;
            _mm512_storeu_si512(
                <&mut [u8; 64]>::try_from(&mut $s[__i..__i + 64]).unwrap(),
                __v,
            );
        }};
    }

    for j in 0..lim {
        let d0 = d.min(d_lim);
        if wide {
            let mut lv = ld64_c!(lits, l_lim, l_at);
            if DELTA {
                let off_d = if FLAT { last.max(MAX_LEN) } else { last };
                let rs = d0.saturating_sub(off_d);
                let eff = d0 - rs;
                let rv = if !FLAT && eff < MAX_LEN {
                    cold_hint();
                    let row = _mm256_loadu_si256(&PERM_TAB_X86[eff & 63]);
                    _mm256_permutexvar_epi8(
                        row,
                        _mm256_loadu_si256(<&[u8; 32]>::try_from(&dst[rs..rs + 32]).unwrap()),
                    )
                } else {
                    _mm256_loadu_si256(<&[u8; 32]>::try_from(&dst[rs..rs + 32]).unwrap())
                };
                lv = _mm512_add_epi8(lv, _mm512_zextsi256_si512(rv));
            }
            _mm512_storeu_si512(
                <&mut [u8; 64]>::try_from(&mut dst[d0..d0 + 64]).unwrap(),
                lv,
            );
        } else {
            let mut lv = ld32_c!(lits, l_lim, l_at);
            if DELTA {
                let off_d = if FLAT { last.max(MAX_LEN) } else { last };
                let rs = d0.saturating_sub(off_d);
                let eff = d0 - rs;
                let rv = if !FLAT && eff < MAX_LEN {
                    cold_hint();
                    let row = _mm256_loadu_si256(&PERM_TAB_X86[eff & 63]);
                    _mm256_permutexvar_epi8(
                        row,
                        _mm256_loadu_si256(<&[u8; 32]>::try_from(&dst[rs..rs + 32]).unwrap()),
                    )
                } else {
                    _mm256_loadu_si256(<&[u8; 32]>::try_from(&dst[rs..rs + 32]).unwrap())
                };
                lv = _mm256_add_epi8(lv, rv);
            }
            _mm256_storeu_si256(
                <&mut [u8; 32]>::try_from(&mut dst[d0..d0 + 32]).unwrap(),
                lv,
            );
        }
        let mut llv = if wide {
            usize::from(x.llw[j])
        } else {
            usize::from(x.ll[j])
        };
        let mut o = x.offx[j] as usize;
        if wide {
            if llv > 64 {
                cold_hint();
                let mut off = 64usize;
                while off < llv {
                    st64_c!(dst, d_lim, d + off, ld64_c!(lits, l_lim, l_at + off));
                    off += 64;
                }
            }
        } else if ESC == ESC_BRANCH && llv == MAX_LEN + 1 {
            cold_hint();
            let e = usize::from(esc[gi.min(esc_lim)]);
            gi += 1;
            llv = e + MAX_LEN + 1;
            st32_c!(dst, d_lim, d + 32, ld32_c!(lits, l_lim, l_at + 32));
            st32_c!(dst, d_lim, d + 64, ld32_c!(lits, l_lim, l_at + 64));
            let mut off = 96usize;
            while off < llv {
                st32_c!(dst, d_lim, d + off, ld32_c!(lits, l_lim, l_at + off));
                st32_c!(
                    dst,
                    d_lim,
                    d + off + 32,
                    ld32_c!(lits, l_lim, l_at + off + 32)
                );
                off += 64;
            }
        }
        d += llv;
        l_at += llv;
        if DELTA {
            last = o;
        }
        let mut ml = if wide {
            if FLAT && DELTA {
                let tc = usize::from(x.ml[j]);
                if o < tc {
                    cold_hint();
                    o = if tc == MAX_LEN + 1 {
                        o.max(MAX_LEN)
                    } else {
                        tc
                    };
                }
            }
            usize::from(x.mlw[j])
        } else {
            let tc = usize::from(x.ml[j]);
            if FLAT && DELTA && o < tc {
                cold_hint();
                o = if tc == MAX_LEN + 1 {
                    o.max(MAX_LEN)
                } else {
                    tc
                };
            }
            tc
        };
        let d1 = d.min(d_lim);
        let src = d1.saturating_sub(o);
        let o_eff = d1 - src;
        if wide {
            if o_eff < ml {
                cold_hint();
                if !FLAT && ml <= MAX_LEN {
                    let row = _mm256_loadu_si256(&PERM_TAB_X86[o_eff & 63]);
                    let p = _mm256_permutexvar_epi8(
                        row,
                        _mm256_loadu_si256(<&[u8; 32]>::try_from(&dst[src..src + 32]).unwrap()),
                    );
                    _mm256_storeu_si256(
                        <&mut [u8; 32]>::try_from(&mut dst[d1..d1 + 32]).unwrap(),
                        p,
                    );
                } else {
                    if !FLAT && o_eff < MAX_LEN {
                        *err_flag = 1;
                    }
                    let mut off = 0usize;
                    while off < ml {
                        st32_c!(dst, d_lim, d + off, ld32_c!(dst, d_lim, src + off));
                        off += 32;
                    }
                }
            } else {
                let v = _mm512_loadu_si512(<&[u8; 64]>::try_from(&dst[src..src + 64]).unwrap());
                _mm512_storeu_si512(<&mut [u8; 64]>::try_from(&mut dst[d1..d1 + 64]).unwrap(), v);
                if ml > 64 {
                    cold_hint();
                    let mut off = 64usize;
                    while off < ml {
                        st64_c!(dst, d_lim, d + off, ld64_c!(dst, d_lim, src + off));
                        off += 64;
                    }
                }
            }
        } else {
            let v = if !FLAT && o_eff < ml {
                cold_hint();
                let row = _mm256_loadu_si256(&PERM_TAB_X86[o_eff & 63]);
                _mm256_permutexvar_epi8(
                    row,
                    _mm256_loadu_si256(<&[u8; 32]>::try_from(&dst[src..src + 32]).unwrap()),
                )
            } else {
                _mm256_loadu_si256(<&[u8; 32]>::try_from(&dst[src..src + 32]).unwrap())
            };
            _mm256_storeu_si256(<&mut [u8; 32]>::try_from(&mut dst[d1..d1 + 32]).unwrap(), v);
            if ESC == ESC_BRANCH && ml == MAX_LEN + 1 {
                cold_hint();
                if !FLAT && o_eff < MAX_LEN {
                    *err_flag = 1;
                }
                let e = usize::from(esc[gi.min(esc_lim)]);
                gi += 1;
                ml = e + MAX_LEN + 1;
                st32_c!(dst, d_lim, d + 32, ld32_c!(dst, d_lim, src + 32));
                st32_c!(dst, d_lim, d + 64, ld32_c!(dst, d_lim, src + 64));
                let mut off = 96usize;
                while off < ml {
                    st32_c!(dst, d_lim, d + off, ld32_c!(dst, d_lim, src + off));
                    st32_c!(
                        dst,
                        d_lim,
                        d + off + 32,
                        ld32_c!(dst, d_lim, src + off + 32)
                    );
                    off += 64;
                }
            }
        }
        d += ml;
    }
    (d, l_at, last, gi)
}

#[attune(wrap, import_intrinsics)]
#[allow(clippy::too_many_arguments)]
pub(super) fn exec_v4x<const DELTA: bool, const FLAT: bool, const ESC: u8>(
    t: X64V4xToken,
    dst: &mut [u8],
    lits: &[u8],
    tok: &[u8],
    ll: &[u8],
    offc: &[u8],
    raw: &[u8],
    esc: &[u8],
    n: usize,
    pos: usize,
    st: &mut [usize; 4],
) {
    if n == 0 || dst.len() < 64 || lits.len() < 64 {
        return;
    }
    let tok_lim = tok.len().saturating_sub(64);
    let ll_lim = ll.len().saturating_sub(64);
    let offc_lim = offc.len().saturating_sub(64);
    let raw_lim = raw.len().saturating_sub(64);
    let esc_lim = esc.len().saturating_sub(64);

    let mut d = st[0];
    let mut l_at = st[1];
    let mut last = st[2];
    let mut ti = 0usize;
    let mut li = 0usize;
    let mut oi = 0usize;
    let mut gi = 0usize;
    let mut s_pos = pos;

    // Broadcast scalar `black_box(0i64)` so `z0` stays in a ZMM register with zero stack spill.
    let z0 = _mm512_set1_epi64(core::hint::black_box(0i64));
    let zero = _mm512_setzero_si512();
    let ones = _mm512_set1_epi32(-1);
    let (c1, c2, c1f, c3f) = (
        _mm512_set1_epi32(0x01010101),
        _mm512_set1_epi32(0x02020202),
        _mm512_set1_epi32(0x1f1f1f1f),
        _mm512_set1_epi32(0x3f3f3f3f),
    );
    let (c7, c8, c15) = (
        _mm512_set1_epi32(7),
        _mm512_set1_epi32(8),
        _mm512_set1_epi32(15),
    );
    let c32 = _mm512_set1_epi32(MAX_LEN as i32);
    let c33_8 = _mm512_set1_epi8((MAX_LEN + 1) as i8);
    let c132_8 = _mm512_set1_epi8(132u8 as i8);
    let cff16 = _mm512_set1_epi16(0xff);
    let c64_16 = _mm512_set1_epi16(64);
    let one16 = _mm512_set1_epi16(1);
    let iota = _mm512_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
    let gidx = _mm512_maskz_mov_epi32(0xff00, c2);
    let c0123 = _mm512_set1_epi32(0x03020100);
    let lowb = _mm512_broadcast_i32x4(_mm_setr_epi8(
        0, 0, 0, 0, 4, 4, 4, 4, 8, 8, 8, 8, 12, 12, 12, 12,
    ));
    let mut carry = _mm512_set1_epi32(last as i32);
    let raise = FLAT && !DELTA;
    let wide = ESC == ESC_WIDE;

    let mut x = Batch512 {
        ll: [0; BATCH],
        ml: [0; BATCH],
        offx: [0; BATCH],
        llw: [0; BATCH],
        mlw: [0; BATCH],
    };

    macro_rules! ld64_c {
        ($slice:expr, $lim:expr, $idx:expr) => {{
            let __i = ($idx).min($lim);
            let a: &[u8; 64] = $slice[__i..__i + 64].try_into().unwrap();
            _mm512_loadu_si512(a)
        }};
    }

    while ti < n {
        let mut omax = carry;
        let m = (n - ti).min(BATCH);
        let kv = _bzhi_u64(u64::MAX, m as u32);
        let tokv = _mm512_maskz_mov_epi8(kv, ld64_c!(tok, tok_lim, ti));
        let k_lit = _mm512_test_epi8_mask(tokv, c2);
        let k_new = _mm512_mask_testn_epi8_mask(kv, tokv, c1);

        let ll_src = _mm512_or_si512(ld64_c!(ll, ll_lim, li), z0);
        let l_vec = _mm512_mask_expand_epi8(z0, k_lit, ll_src);
        li += k_lit.count_ones() as usize;

        let ml_vec = _mm512_and_si512(_mm512_srli_epi16::<2>(tokv), c3f);

        let (k_esc_l, k_esc_m) = if ESC == ESC_NONE {
            (0u64, 0u64)
        } else {
            (
                _mm512_cmpeq_epi8_mask(l_vec, c33_8),
                _mm512_cmpge_epu8_mask(tokv, c132_8),
            )
        };
        let batch_no_esc = (k_esc_l | k_esc_m) == 0;

        let (batch_out_est, wide_long_l, wide_long_m) = if wide && !batch_no_esc {
            macro_rules! resolve_half {
                ($h:literal, $ly:expr, $ty:expr) => {{
                    let k = _pdep_u64(k_esc_l >> (32 * $h), 0x5555555555555555)
                        | _pdep_u64(k_esc_m >> (32 * $h), 0xaaaaaaaaaaaaaaaa);
                    let es = _mm512_or_si512(ld64_c!(esc, esc_lim, gi), z0);
                    let e = _mm512_mask_expand_epi8(z0, k, es);
                    gi += k.count_ones() as usize;
                    let w_ll =
                        _mm512_add_epi16(_mm512_cvtepu8_epi16($ly), _mm512_and_si512(e, cff16));
                    _mm512_storeu_si512(
                        <&mut [u16; 32]>::try_from(&mut x.llw[32 * $h..32 * $h + 32]).unwrap(),
                        w_ll,
                    );
                    let w_ml = _mm512_add_epi16(
                        _mm512_srli_epi16::<2>(_mm512_cvtepu8_epi16($ty)),
                        _mm512_srli_epi16::<8>(e),
                    );
                    _mm512_storeu_si512(
                        <&mut [u16; 32]>::try_from(&mut x.mlw[32 * $h..32 * $h + 32]).unwrap(),
                        w_ml,
                    );
                    (w_ll, w_ml)
                }};
            }
            let (w_ll0, w_ml0) = resolve_half!(
                0,
                _mm512_castsi512_si256(l_vec),
                _mm512_castsi512_si256(tokv)
            );
            let (w_ll1, w_ml1) = resolve_half!(
                1,
                _mm512_extracti64x4_epi64::<1>(l_vec),
                _mm512_extracti64x4_epi64::<1>(tokv)
            );
            let s0 = _mm512_madd_epi16(_mm512_add_epi16(w_ll0, w_ml0), one16);
            let s1 = _mm512_madd_epi16(_mm512_add_epi16(w_ll1, w_ml1), one16);
            let est = _mm512_reduce_add_epi32(_mm512_add_epi32(s0, s1)) as usize + 64;
            let long_l = _mm512_cmpgt_epu16_mask(_mm512_max_epu16(w_ll0, w_ll1), c64_16) != 0;
            let long_m = _mm512_cmpgt_epu16_mask(_mm512_max_epu16(w_ml0, w_ml1), c64_16) != 0;
            if !long_l && !DELTA {
                _mm256_storeu_si256(
                    <&mut [u8; 32]>::try_from(&mut x.ll[0..32]).unwrap(),
                    _mm512_cvtepi16_epi8(w_ll0),
                );
                _mm256_storeu_si256(
                    <&mut [u8; 32]>::try_from(&mut x.ll[32..64]).unwrap(),
                    _mm512_cvtepi16_epi8(w_ll1),
                );
                if !long_m {
                    _mm256_storeu_si256(
                        <&mut [u8; 32]>::try_from(&mut x.ml[0..32]).unwrap(),
                        _mm512_cvtepi16_epi8(w_ml0),
                    );
                    _mm256_storeu_si256(
                        <&mut [u8; 32]>::try_from(&mut x.ml[32..64]).unwrap(),
                        _mm512_cvtepi16_epi8(w_ml1),
                    );
                }
            } else if FLAT && DELTA {
                _mm512_storeu_si512(&mut x.ml, ml_vec);
            }
            (est, long_l, long_m)
        } else {
            _mm512_storeu_si512(&mut x.ll, l_vec);
            _mm512_storeu_si512(&mut x.ml, ml_vec);
            if wide && l_at + WIN4K > lits.len() {
                _mm512_storeu_si512(
                    <&mut [u16; 32]>::try_from(&mut x.llw[0..32]).unwrap(),
                    _mm512_cvtepu8_epi16(_mm512_castsi512_si256(l_vec)),
                );
                _mm512_storeu_si512(
                    <&mut [u16; 32]>::try_from(&mut x.llw[32..64]).unwrap(),
                    _mm512_cvtepu8_epi16(_mm512_extracti64x4_epi64::<1>(l_vec)),
                );
                _mm512_storeu_si512(
                    <&mut [u16; 32]>::try_from(&mut x.mlw[0..32]).unwrap(),
                    _mm512_cvtepu8_epi16(_mm512_castsi512_si256(ml_vec)),
                );
                _mm512_storeu_si512(
                    <&mut [u16; 32]>::try_from(&mut x.mlw[32..64]).unwrap(),
                    _mm512_cvtepu8_epi16(_mm512_extracti64x4_epi64::<1>(ml_vec)),
                );
            }
            let base_out =
                _mm512_reduce_add_epi64(_mm512_sad_epu8(_mm512_add_epi8(l_vec, ml_vec), zero))
                    as usize;
            let n_esc_batch = (k_esc_l.count_ones() + k_esc_m.count_ones()) as usize;
            (base_out + 256 * n_esc_batch + 64, false, false)
        };

        let off_src = _mm512_or_si512(ld64_c!(offc, offc_lim, oi), z0);
        let sym = _mm512_mask_expand_epi8(z0, k_new, off_src);
        oi += k_new.count_ones() as usize;

        let nb8 = _mm512_subs_epu8(_mm512_and_si512(_mm512_srli_epi16::<3>(sym), c1f), c1);
        let mut y = nb8;
        y = _mm512_add_epi8(y, _mm512_slli_epi64::<8>(y));
        y = _mm512_add_epi8(y, _mm512_slli_epi64::<16>(y));
        y = _mm512_add_epi8(y, _mm512_slli_epi64::<32>(y));
        let exc8 = _mm512_sub_epi8(y, nb8);
        let t8 = _mm512_sad_epu8(nb8, zero);
        let mut q = t8;
        q = _mm512_add_epi64(q, _mm512_alignr_epi64::<7>(q, zero));
        q = _mm512_add_epi64(q, _mm512_alignr_epi64::<6>(q, zero));
        q = _mm512_add_epi64(q, _mm512_alignr_epi64::<4>(q, zero));
        let qabs = _mm512_add_epi64(_mm512_sub_epi64(q, t8), _mm512_set1_epi64(s_pos as i64));
        s_pos += _mm_cvtsi128_si64(_mm512_castsi512_si128(_mm512_alignr_epi64::<7>(q, q))) as usize;

        let mut any_pat = 0u16;
        let check_wide_pat = wide && !batch_no_esc && !wide_long_l && !DELTA;
        macro_rules! group {
            ($h:literal) => {{
                let kg = (k_new >> (16 * $h)) as u16;
                let mut from = _mm512_mask_mov_epi32(ones, kg, iota);
                from = _mm512_max_epi32(_mm512_alignr_epi32::<15>(from, ones), from);
                from = _mm512_max_epi32(_mm512_alignr_epi32::<14>(from, ones), from);
                from = _mm512_max_epi32(_mm512_alignr_epi32::<12>(from, ones), from);
                from = _mm512_max_epi32(_mm512_alignr_epi32::<8>(from, ones), from);
                let s = _mm512_cvtepu8_epi32(_mm512_extracti32x4_epi32::<$h>(sym));
                let nb = _mm512_cvtepu8_epi32(_mm512_extracti32x4_epi32::<$h>(nb8));
                let mut bp = _mm512_cvtepu8_epi32(_mm512_extracti32x4_epi32::<$h>(exc8));
                let qs = _mm512_alignr_epi64::<{ 2 * $h }>(qabs, qabs);
                bp = _mm512_add_epi32(_mm512_permutexvar_epi32(gidx, qs), bp);
                let wb = (_mm_cvtsi128_si64(_mm512_castsi512_si128(qs)) as usize) >> 3;
                let mut w = ld64_c!(raw, raw_lim, wb);
                let mut xi = _mm512_sub_epi32(bp, _mm512_set1_epi32((wb << 3) as i32));
                xi = _mm512_shuffle_epi8(_mm512_srli_epi32::<3>(xi), lowb);
                xi = _mm512_add_epi8(c0123, xi);
                w = _mm512_permutexvar_epi8(xi, w);
                w = _mm512_srlv_epi32(w, _mm512_and_si512(c7, bp));
                w = _mm512_andnot_si512(_mm512_sllv_epi32(ones, nb), w);
                let base = _mm512_ternarylogic_epi32::<0xd8>(_mm512_min_epu32(c8, s), s, c7);
                w = _mm512_add_epi32(_mm512_sllv_epi32(base, nb), w);
                let from = _mm512_permutex2var_epi32(w, from, carry);
                omax = _mm512_max_epu32(from, omax);
                let o = if raise {
                    let ml = _mm512_cvtepu8_epi32(_mm512_extracti32x4_epi32::<$h>(ml_vec));
                    let ml = _mm512_min_epu32(c32, ml);
                    _mm512_max_epu32(from, ml)
                } else {
                    from
                };
                if check_wide_pat {
                    let mlw_g = _mm512_cvtepu16_epi32(_mm256_loadu_si256(
                        <&[u16; 16]>::try_from(&x.mlw[16 * $h..16 * $h + 16]).unwrap(),
                    ));
                    any_pat |= _mm512_cmplt_epu32_mask(o, mlw_g);
                } else if batch_no_esc && !FLAT && !DELTA {
                    let ml_g = _mm512_cvtepu8_epi32(_mm512_extracti32x4_epi32::<$h>(ml_vec));
                    any_pat |= _mm512_cmplt_epu32_mask(o, ml_g);
                }
                _mm512_storeu_si512(
                    <&mut [u32; 16]>::try_from(&mut x.offx[16 * $h..16 * $h + 16]).unwrap(),
                    o,
                );
                carry = _mm512_permutexvar_epi32(c15, from);
            }};
        }
        group!(0);
        if m > 16 {
            group!(1);
            if m > 32 {
                group!(2);
                if m > 48 {
                    group!(3);
                }
            }
        }

        let max_off = _mm512_reduce_max_epu32(omax) as usize;
        let need_off = max_off.max(MAX_LEN);
        let b64 = (d + batch_out_est).saturating_sub(65535);
        let b512 = (d + batch_out_est).saturating_sub(524_287);

        macro_rules! dispatch_win {
            ($win_len:expr, $d_mask:expr, $base:expr, $chk:expr) => {{
                let d_win: &mut [u8; $win_len] =
                    (&mut dst[$base..$base + $win_len]).try_into().unwrap();
                if batch_no_esc {
                    let l_win: &[u8; WIN4K] = lits[l_at..l_at + WIN4K].try_into().unwrap();
                    if !DELTA && (FLAT || (any_pat == 0 && (!$chk || d >= MAX_LEN))) {
                        let (dr, lr) = if $chk {
                            copy_win_fast_chk_v4x::<$win_len, $d_mask>(
                                t, d_win, l_win, &x, m, d - $base,
                            )
                        } else {
                            copy_win_fast_v4x::<$win_len, $d_mask>(
                                t, d_win, l_win, &x, m, d - $base,
                            )
                        };
                        d = $base + dr;
                        l_at += lr;
                    } else {
                        let (dr, lr, nl) =
                            copy_win_noesc_v4x::<DELTA, FLAT, $win_len, $d_mask, $chk>(
                                t, d_win, l_win, &x, m, d - $base, last,
                            );
                        d = $base + dr;
                        l_at += lr;
                        last = nl;
                    }
                } else if wide {
                    if !wide_long_l && !DELTA && any_pat == 0 && l_at + WIN4K <= lits.len() {
                        let l_win: &[u8; WIN4K] = lits[l_at..l_at + WIN4K].try_into().unwrap();
                        if !wide_long_m && (!$chk || d >= 64) {
                            let (dr, lr) = copy_win_wide_fast_v4x::<$win_len, $d_mask, $chk>(
                                t, d_win, l_win, &x, m, d - $base,
                            );
                            d = $base + dr;
                            l_at += lr;
                        } else {
                            let (dr, lr) = copy_win_wide_nopat_v4x::<$win_len, $d_mask, $chk>(
                                t, d_win, l_win, &x, m, d - $base, &mut st[3],
                            );
                            d = $base + dr;
                            l_at += lr;
                        }
                    } else if l_at + WIN32K <= lits.len() {
                        let l_win: &[u8; WIN32K] = lits[l_at..l_at + WIN32K].try_into().unwrap();
                        let (dr, lr, nl) =
                            copy_win_wide_v4x::<DELTA, FLAT, $win_len, $d_mask, $chk>(
                                t, d_win, l_win, &x, m, d - $base, last, &mut st[3],
                            );
                        d = $base + dr;
                        l_at += lr;
                        last = nl;
                    } else {
                        let (nd, nl_at, nlast, ngi) = copy_fallback_v4x::<DELTA, FLAT, ESC>(
                            t, dst, lits, &x, esc, m, d, l_at, last, gi, &mut st[3],
                        );
                        d = nd;
                        l_at = nl_at;
                        last = nlast;
                        gi = ngi;
                    }
                } else {
                    let l_win: &[u8; WIN32K] = lits[l_at..l_at + WIN32K].try_into().unwrap();
                    let (dr, lr, nl, ng) =
                        copy_win_branch_v4x::<DELTA, FLAT, $win_len, $d_mask, $chk>(
                            t, d_win, l_win, &x, esc, m, d - $base, last, gi, &mut st[3],
                        );
                    d = $base + dr;
                    l_at += lr;
                    last = nl;
                    gi = ng;
                }
            }};
        }

        let need_lwin = if batch_no_esc || (wide && !wide_long_l && !DELTA && any_pat == 0) {
            WIN4K
        } else {
            WIN32K
        };
        if l_at + need_lwin <= lits.len() {
            if dst.len() >= WIN64K && b64 + WIN64K <= dst.len() && need_off <= d - b64 {
                dispatch_win!(WIN64K, 0xFFFF, b64, false);
            } else if dst.len() >= WIN512K && b512 + WIN512K <= dst.len() && need_off <= d - b512 {
                dispatch_win!(WIN512K, 0x7FFFF, b512, false);
            } else if b64 == 0 && dst.len() >= WIN64K && d + batch_out_est <= 65535 {
                dispatch_win!(WIN64K, 0xFFFF, 0, true);
            } else if b512 == 0 && dst.len() >= WIN512K && d + batch_out_est <= 524_287 {
                dispatch_win!(WIN512K, 0x7FFFF, 0, true);
            } else if batch_no_esc
                && !DELTA
                && (FLAT || (any_pat == 0 && d >= MAX_LEN && dst.len() >= 96))
            {
                let l_win: &[u8; WIN4K] = lits[l_at..l_at + WIN4K].try_into().unwrap();
                let (nd, lr) = copy_clamp_fast_v4x(t, dst, l_win, &x, m, d);
                d = nd;
                l_at += lr;
            } else if wide
                && !batch_no_esc
                && !wide_long_l
                && !DELTA
                && any_pat == 0
                && max_off <= d
            {
                let l_win: &[u8; WIN4K] = lits[l_at..l_at + WIN4K].try_into().unwrap();
                let (nd, lr) = copy_clamp_wide_nopat_v4x(t, dst, l_win, &x, m, d);
                d = nd;
                l_at += lr;
            } else {
                let (nd, nl_at, nlast, ngi) = copy_fallback_v4x::<DELTA, FLAT, ESC>(
                    t, dst, lits, &x, esc, m, d, l_at, last, gi, &mut st[3],
                );
                d = nd;
                l_at = nl_at;
                last = nlast;
                gi = ngi;
            }
        } else {
            let (nd, nl_at, nlast, ngi) = copy_fallback_v4x::<DELTA, FLAT, ESC>(
                t, dst, lits, &x, esc, m, d, l_at, last, gi, &mut st[3],
            );
            d = nd;
            l_at = nl_at;
            last = nlast;
            gi = ngi;
        }
        ti += m;
    }

    st[0] = d;
    st[1] = l_at;
    st[2] = if DELTA {
        last
    } else {
        _mm_cvtsi128_si32(_mm512_castsi512_si128(carry)) as u32 as usize
    };
}
