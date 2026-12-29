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
// Modifications by Imazen: Pure safe-Rust (`#![forbid(unsafe_code)]`), de-monomorphized
// non-delta 8-op batched AVX2 executor (`WIN64K`/`WIN512K` + zero-panic clamped continuation
// loop with `WIN32K` literal window), compact remainder loop, and 3-instruction
// `PATTERN_TAB` repeat.

use archmage::prelude::*;

use super::{MAX_LEN, OFF_TAB_NEON, cold_hint, load64};

// ============================================================================
// Pure-safe AVX2 (X64V3Token) Register-Only 8-op Batched Executor + Stream Stats
// ============================================================================

const WIN32K: usize = 32768 + 64;
const WIN64K: usize = 65536 + 64;
const WIN512K: usize = 524_288 + 64;

/// Rows of 32 bytes, indexed by min(offset, 32): byte `i` of row `r` is `0x80` (keep plain
/// loaded byte) when `i < r` or `r >= 32`, otherwise `i % r` (index first 16 bytes broadcast).
#[repr(align(32))]
struct PatternTab([[u8; 32]; 64]);

static PATTERN_TAB: PatternTab = {
    let mut t = [[0x80u8; 32]; 64];
    let mut r = 0usize;
    while r < MAX_LEN {
        let p = if r > 1 { r } else { 1 };
        let mut i = p;
        while i < 32 {
            t[r][i] = (i % p) as u8;
            i += 1;
        }
        r += 1;
    }
    PatternTab(t)
};

#[attune(wrap, import_intrinsics)]
pub(super) fn tok_stats_avx2(_t: X64V3Token, b: &[u8]) -> (usize, usize, usize, usize, bool) {
    let z = _mm256_setzero_si256();
    let c1 = _mm256_set1_epi8(1);
    let c2 = _mm256_set1_epi8(2);
    let c33 = _mm256_set1_epi8(33);
    let m63 = _mm256_set1_epi8(63);
    let mut mx = z;
    let mut tot_out = z;
    let mut tot_lit = z;
    let mut tot_rep = z;
    let mut tot_esc = z;

    for c in b.as_chunks::<32>().0 {
        let v = _mm256_loadu_si256(c);
        mx = _mm256_max_epu8(v, mx);
        let ml = _mm256_and_si256(_mm256_srli_epi16::<2>(v), m63);
        tot_out = _mm256_add_epi64(tot_out, _mm256_sad_epu8(ml, z));
        tot_lit = _mm256_add_epi64(tot_lit, _mm256_sad_epu8(_mm256_and_si256(v, c2), z));
        tot_rep = _mm256_add_epi64(tot_rep, _mm256_sad_epu8(_mm256_and_si256(v, c1), z));
        let is_esc = _mm256_and_si256(_mm256_cmpeq_epi8(ml, c33), c1);
        tot_esc = _mm256_add_epi64(tot_esc, _mm256_sad_epu8(is_esc, z));
    }
    let sum64 = |v: __m256i| -> usize {
        let a: [u64; 4] = bytemuck::cast(v);
        (a[0] + a[1] + a[2] + a[3]) as usize
    };
    let ok = _mm256_movemask_epi8(_mm256_cmpeq_epi8(
        _mm256_max_epu8(mx, _mm256_set1_epi8(135u8 as i8)),
        _mm256_set1_epi8(135u8 as i8),
    )) == -1;
    (
        sum64(tot_out),
        sum64(tot_lit) >> 1,
        sum64(tot_rep),
        sum64(tot_esc),
        ok,
    )
}

#[attune(wrap, import_intrinsics)]
pub(super) fn ll_stats_avx2(_t: X64V3Token, b: &[u8]) -> (usize, usize, bool) {
    let z = _mm256_setzero_si256();
    let c1 = _mm256_set1_epi8(1);
    let c33 = _mm256_set1_epi8(33);
    let mut mx = z;
    let mut tot = z;
    let mut esc = z;

    for c in b.as_chunks::<32>().0 {
        let v = _mm256_loadu_si256(c);
        mx = _mm256_max_epu8(_mm256_sub_epi8(v, c1), mx);
        tot = _mm256_add_epi64(tot, _mm256_sad_epu8(v, z));
        let is_esc = _mm256_and_si256(_mm256_cmpeq_epi8(v, c33), c1);
        esc = _mm256_add_epi64(esc, _mm256_sad_epu8(is_esc, z));
    }
    let sum64 = |v: __m256i| -> usize {
        let a: [u64; 4] = bytemuck::cast(v);
        (a[0] + a[1] + a[2] + a[3]) as usize
    };
    let ok = _mm256_movemask_epi8(_mm256_cmpeq_epi8(
        _mm256_max_epu8(mx, _mm256_set1_epi8(32)),
        _mm256_set1_epi8(32),
    )) == -1;
    (sum64(tot), sum64(esc), ok)
}

#[attune(wrap, import_intrinsics)]
pub(super) fn off_stats_avx2(_t: X64V3Token, b: &[u8]) -> (usize, bool) {
    let z = _mm256_setzero_si256();
    let c1 = _mm256_set1_epi8(1);
    let m31 = _mm256_set1_epi8(31);
    let mut mx = z;
    let mut tot = z;

    for c in b.as_chunks::<32>().0 {
        let v = _mm256_loadu_si256(c);
        mx = _mm256_max_epu8(_mm256_sub_epi8(v, c1), mx);
        let q = _mm256_and_si256(_mm256_srli_epi16::<3>(v), m31);
        tot = _mm256_add_epi64(tot, _mm256_sad_epu8(_mm256_max_epu8(q, c1), z));
    }
    let a: [u64; 4] = bytemuck::cast(tot);
    let sum = (a[0] + a[1] + a[2] + a[3]) as usize;
    let ok = _mm256_movemask_epi8(_mm256_cmpeq_epi8(
        _mm256_max_epu8(mx, _mm256_set1_epi8(174u8 as i8)),
        _mm256_set1_epi8(174u8 as i8),
    )) == -1;
    (sum - b.len(), ok)
}

struct Avx2Cursors {
    d: usize,
    l_at: usize,
    last: usize,
    pos: usize,
    ti: usize,
    li: usize,
    oi: usize,
    gi: usize,
    left: usize,
    err: usize,
}

/// Outlined zero-bounds-check `b == 0` fixed-window 8-op loop (`WIN64K` / `WIN512K`).
#[attune(v3, import_intrinsics)]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn run_win_avx2<const WIN: usize, const DMASK: usize>(
    _t: X64V3Token,
    dst: &mut [u8],
    lits: &[u8],
    tok: &[u8],
    ll: &[u8],
    offc: &[u8],
    raw: &[u8],
    esc: &[u8],
    flat: bool,
    cur: &mut Avx2Cursors,
) {
    if dst.len() < WIN || raw.len() < 8 {
        return;
    }
    let esc_safe: &[u8] = if esc.is_empty() { &[0] } else { esc };
    let tok_lim = tok.len().saturating_sub(8);
    let ll_lim = ll.len().saturating_sub(8);
    let offc_lim = offc.len().saturating_sub(8);
    let raw_lim = raw.len() - 8;
    let esc_lim = esc_safe.len() - 1;
    let ones = core::hint::black_box(0x0101010101010101u64);

    let mut d = cur.d;
    let mut l_at = cur.l_at;
    let mut last = cur.last;
    let mut pos = cur.pos;
    let mut ti = cur.ti;
    let mut li = cur.li;
    let mut oi = cur.oi;
    let mut gi = cur.gi;
    let mut left = cur.left;
    let d_lim_w = DMASK - 4672;
    let l_lim_w = 0x7FFF - 2368;

    macro_rules! load64_c {
        ($slice:expr, $lim:expr, $idx:expr) => {{
            let __i = ($idx).min($lim);
            u64::from_le_bytes($slice[__i..__i + 8].try_into().unwrap())
        }};
    }
    macro_rules! ld32_m {
        ($win:expr, $idx:expr, $mask:expr) => {{
            let __i = ($idx) & $mask;
            let b: &[u8; 32] = $win[__i..__i + 32].try_into().unwrap();
            _mm256_loadu_si256(b)
        }};
    }
    macro_rules! st32_m {
        ($win:expr, $idx:expr, $mask:expr, $v:expr) => {{
            let __i = ($idx) & $mask;
            let __v = $v;
            let b: &mut [u8; 32] = (&mut $win[__i..__i + 32]).try_into().unwrap();
            _mm256_storeu_si256(b, __v);
        }};
    }
    macro_rules! pattern_m {
        ($win:expr, $idx:expr, $mask:expr, $r:expr) => {{
            let __s = ($idx) & $mask;
            let out = _mm256_loadu_si256(<&[u8; 32]>::try_from(&$win[__s..__s + 32]).unwrap());
            let a16: &[u8; 16] = $win[__s..__s + 16].try_into().unwrap();
            let bv = _mm256_broadcastsi128_si256(_mm_loadu_si128(a16));
            let tv = _mm256_loadu_si256(&PATTERN_TAB.0[$r & 63]);
            _mm256_blendv_epi8(_mm256_shuffle_epi8(bv, tv), out, tv)
        }};
    }
    macro_rules! expand1a {
        ($f:expr, $slice:expr, $lim:expr, $idx:ident) => {{
            let f = $f;
            let c = f.wrapping_mul(ones);
            let idx = c.wrapping_sub(f) | ((f ^ ones) << 7);
            let v = _mm_cvtsi64_si128(load64_c!($slice, $lim, $idx) as i64);
            $idx += (c >> 56) as usize;
            _mm_cvtsi128_si64(_mm_shuffle_epi8(v, _mm_cvtsi64_si128(idx as i64))) as u64
        }};
    }

    while left >= 8 && d <= d_lim_w && l_at + WIN32K <= lits.len() {
        let d_win: &mut [u8; WIN] = (&mut dst[0..WIN]).try_into().unwrap();
        let l_win: &[u8; WIN32K] = lits[l_at..l_at + WIN32K].try_into().unwrap();
        let mut dr = d;
        let mut lr = 0usize;
        let mut rw = 0u64;

        let mut t_next = load64_c!(tok, tok_lim, ti);
        let mut lwn = expand1a!((t_next >> 1) & ones, ll, ll_lim, li);
        let mut swn = expand1a!(!t_next & ones, offc, offc_lim, oi);

        macro_rules! run_op_z {
            ($no_esc_op:expr, $ml_expr:expr, $len_expr:expr, $sym_expr:expr, $load_raw:expr) => {{
                st32_m!(d_win, dr, DMASK, ld32_m!(l_win, lr, 0x7FFF));
                let mut len = $len_expr;
                if !$no_esc_op && len >= 33 {
                    cold_hint();
                    let e = usize::from(esc_safe[gi.min(esc_lim)]);
                    gi += 1;
                    len = 33 + e;
                    st32_m!(d_win, dr + 32, DMASK, ld32_m!(l_win, lr + 32, 0x7FFF));
                    st32_m!(d_win, dr + 64, DMASK, ld32_m!(l_win, lr + 64, 0x7FFF));
                    let mut off = 96usize;
                    while off < len {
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
                dr += len;
                lr += len;

                let e = OFF_TAB_NEON[$sym_expr];
                if $load_raw {
                    rw = load64_c!(raw, raw_lim, pos >> 3) >> (pos & 7);
                }
                let r_bits = u64::from((rw as u32) & (e as u32));
                let nb = ((e >> 32) as u8) as usize;
                rw >>= nb;
                pos += nb;
                let cand = (r_bits + (e >> 40)) as usize;
                if cand != 0 {
                    last = cand;
                }

                let mut ml = $ml_expr;
                let sr: usize;
                if last > dr {
                    cold_hint();
                    sr = 0;
                    st32_m!(
                        d_win,
                        dr,
                        DMASK,
                        if !flat && dr < ml {
                            pattern_m!(d_win, 0, DMASK, dr)
                        } else {
                            ld32_m!(d_win, 0, DMASK)
                        }
                    );
                } else {
                    let s0 = dr - last;
                    if last < ml {
                        cold_hint();
                        if flat {
                            sr = dr - last.max(ml.min(MAX_LEN)).min(dr);
                            st32_m!(d_win, dr, DMASK, ld32_m!(d_win, sr, DMASK));
                        } else {
                            sr = s0;
                            st32_m!(d_win, dr, DMASK, pattern_m!(d_win, sr, DMASK, last));
                        }
                    } else {
                        sr = s0;
                        st32_m!(d_win, dr, DMASK, ld32_m!(d_win, sr, DMASK));
                    }
                }
                if !$no_esc_op && ml >= 33 {
                    cold_hint();
                    if !flat && dr - sr < MAX_LEN {
                        cur.err = 1;
                    }
                    let e = usize::from(esc_safe[gi.min(esc_lim)]);
                    gi += 1;
                    ml = 33 + e;
                    st32_m!(d_win, dr + 32, DMASK, ld32_m!(d_win, sr + 32, DMASK));
                    st32_m!(d_win, dr + 64, DMASK, ld32_m!(d_win, sr + 64, DMASK));
                    let mut off = 96usize;
                    while off < ml {
                        st32_m!(d_win, dr + off, DMASK, ld32_m!(d_win, sr + off, DMASK));
                        st32_m!(
                            d_win,
                            dr + off + 32,
                            DMASK,
                            ld32_m!(d_win, sr + off + 32, DMASK)
                        );
                        off += 64;
                    }
                }
                dr += ml;
            }};
        }

        loop {
            let tw = t_next;
            let (lw, sw) = (lwn, swn);
            ti += 8;
            left -= 8;

            macro_rules! run8_z {
                ($no_esc8:expr) => {{
                    macro_rules! step_z {
                        ($k:literal, $ld:literal) => {
                            run_op_z!(
                                $no_esc8,
                                (((tw >> (8 * $k)) as u8) >> 2) as usize,
                                ((lw >> (8 * $k)) as u8) as usize,
                                ((sw >> (8 * $k)) as u8) as usize,
                                $ld
                            );
                        };
                    }
                    step_z!(0, true);
                    step_z!(1, false);
                    step_z!(2, true);
                    step_z!(3, false);
                    step_z!(4, true);
                    step_z!(5, false);
                    step_z!(6, true);
                    step_z!(7, false);
                }};
            }

            if (((tw & (tw << 5)) | lw.wrapping_add(0x5f5f_5f5f_5f5f_5f5f)) & 0x8080_8080_8080_8080)
                == 0
            {
                run8_z!(true);
            } else {
                cold_hint();
                run8_z!(false);
            }

            if left >= 8 && dr <= d_lim_w && lr <= l_lim_w {
                t_next = load64_c!(tok, tok_lim, ti);
                lwn = expand1a!((t_next >> 1) & ones, ll, ll_lim, li);
                swn = expand1a!(!t_next & ones, offc, offc_lim, oi);
            } else {
                break;
            }
        }
        d = dr;
        l_at += lr;
    }

    cur.d = d;
    cur.l_at = l_at;
    cur.last = last;
    cur.pos = pos;
    cur.ti = ti;
    cur.li = li;
    cur.oi = oi;
    cur.gi = gi;
    cur.left = left;
}

/// Outlined zero-panic-check clamped 8-op loop for `d > WIN`.
#[attune(v3, import_intrinsics)]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn run_clamp_avx2(
    _t: X64V3Token,
    dst: &mut [u8],
    lits: &[u8],
    tok: &[u8],
    ll: &[u8],
    offc: &[u8],
    raw: &[u8],
    esc: &[u8],
    flat: bool,
    cur: &mut Avx2Cursors,
) {
    if dst.len() < 96 || raw.len() < 8 {
        return;
    }
    let esc_safe: &[u8] = if esc.is_empty() { &[0] } else { esc };
    let d_lim = dst.len() - 64;
    let tok_lim = tok.len().saturating_sub(8);
    let ll_lim = ll.len().saturating_sub(8);
    let offc_lim = offc.len().saturating_sub(8);
    let raw_lim = raw.len() - 8;
    let esc_lim = esc_safe.len() - 1;
    let ones = core::hint::black_box(0x0101010101010101u64);
    let l_lim_w = 0x7FFF - 2368;

    let mut d = cur.d;
    let mut l_at = cur.l_at;
    let mut last = cur.last;
    let mut pos = cur.pos;
    let mut ti = cur.ti;
    let mut li = cur.li;
    let mut oi = cur.oi;
    let mut gi = cur.gi;
    let mut left = cur.left;

    macro_rules! load64_c {
        ($slice:expr, $lim:expr, $idx:expr) => {{
            let __i = ($idx).min($lim);
            u64::from_le_bytes($slice[__i..__i + 8].try_into().unwrap())
        }};
    }
    macro_rules! ld32_l {
        ($win:expr, $idx:expr) => {{
            let __i = ($idx) & 0x7FFF;
            let b: &[u8; 32] = $win[__i..__i + 32].try_into().unwrap();
            _mm256_loadu_si256(b)
        }};
    }
    macro_rules! ld32_d {
        ($idx:expr) => {{
            let __i = ($idx).min(d_lim);
            let b: &[u8; 32] = dst[__i..__i + 32].try_into().unwrap();
            _mm256_loadu_si256(b)
        }};
    }
    macro_rules! st32_d {
        ($idx:expr, $v:expr) => {{
            let __i = ($idx).min(d_lim);
            let __v = $v;
            let b: &mut [u8; 32] = (&mut dst[__i..__i + 32]).try_into().unwrap();
            _mm256_storeu_si256(b, __v);
        }};
    }
    macro_rules! pattern_d {
        ($src:expr, $r:expr) => {{
            let __s = $src;
            let out = _mm256_loadu_si256(<&[u8; 32]>::try_from(&dst[__s..__s + 32]).unwrap());
            let a16: &[u8; 16] = dst[__s..__s + 16].try_into().unwrap();
            let bv = _mm256_broadcastsi128_si256(_mm_loadu_si128(a16));
            let tv = _mm256_loadu_si256(&PATTERN_TAB.0[$r & 63]);
            _mm256_blendv_epi8(_mm256_shuffle_epi8(bv, tv), out, tv)
        }};
    }
    macro_rules! expand1a {
        ($f:expr, $slice:expr, $lim:expr, $idx:ident) => {{
            let f = $f;
            let c = f.wrapping_mul(ones);
            let idx = c.wrapping_sub(f) | ((f ^ ones) << 7);
            let v = _mm_cvtsi64_si128(load64_c!($slice, $lim, $idx) as i64);
            $idx += (c >> 56) as usize;
            _mm_cvtsi128_si64(_mm_shuffle_epi8(v, _mm_cvtsi64_si128(idx as i64))) as u64
        }};
    }

    while left >= 8 && d >= 33 && l_at + WIN32K <= lits.len() {
        let l_win: &[u8; WIN32K] = lits[l_at..l_at + WIN32K].try_into().unwrap();
        let mut lr = 0usize;
        let mut rw = 0u64;

        let mut t_next = load64_c!(tok, tok_lim, ti);
        let mut lwn = expand1a!((t_next >> 1) & ones, ll, ll_lim, li);
        let mut swn = expand1a!(!t_next & ones, offc, offc_lim, oi);

        macro_rules! run_op_cl {
            ($no_esc_op:expr, $ml_expr:expr, $len_expr:expr, $sym_expr:expr, $load_raw:expr) => {{
                let d0 = d.min(d_lim);
                _mm256_storeu_si256(
                    <&mut [u8; 32]>::try_from(&mut dst[d0..d0 + 32]).unwrap(),
                    ld32_l!(l_win, lr),
                );
                let mut len = $len_expr;
                if !$no_esc_op && len >= 33 {
                    cold_hint();
                    let e = usize::from(esc_safe[gi.min(esc_lim)]);
                    gi += 1;
                    len = 33 + e;
                    st32_d!(d + 32, ld32_l!(l_win, lr + 32));
                    st32_d!(d + 64, ld32_l!(l_win, lr + 64));
                    let mut off = 96usize;
                    while off < len {
                        st32_d!(d + off, ld32_l!(l_win, lr + off));
                        st32_d!(d + off + 32, ld32_l!(l_win, lr + off + 32));
                        off += 64;
                    }
                }
                d += len;
                lr += len;

                let e = OFF_TAB_NEON[$sym_expr];
                if $load_raw {
                    rw = load64_c!(raw, raw_lim, pos >> 3) >> (pos & 7);
                }
                let r_bits = u64::from((rw as u32) & (e as u32));
                let nb = ((e >> 32) as u8) as usize;
                rw >>= nb;
                pos += nb;
                let cand = (r_bits + (e >> 40)) as usize;
                if cand != 0 {
                    last = cand;
                }

                let mut ml = $ml_expr;
                let d1 = d.min(d_lim);
                let src: usize;
                if last < ml {
                    cold_hint();
                    if flat {
                        src = d1.saturating_sub(last.max(ml.min(MAX_LEN)));
                        let mv =
                            _mm256_loadu_si256(<&[u8; 32]>::try_from(&dst[src..src + 32]).unwrap());
                        _mm256_storeu_si256(
                            <&mut [u8; 32]>::try_from(&mut dst[d1..d1 + 32]).unwrap(),
                            mv,
                        );
                    } else {
                        src = d1.saturating_sub(last);
                        let mv = pattern_d!(src, last);
                        _mm256_storeu_si256(
                            <&mut [u8; 32]>::try_from(&mut dst[d1..d1 + 32]).unwrap(),
                            mv,
                        );
                    }
                } else {
                    src = d1.saturating_sub(last);
                    let mv =
                        _mm256_loadu_si256(<&[u8; 32]>::try_from(&dst[src..src + 32]).unwrap());
                    _mm256_storeu_si256(
                        <&mut [u8; 32]>::try_from(&mut dst[d1..d1 + 32]).unwrap(),
                        mv,
                    );
                }
                if !$no_esc_op && ml >= 33 {
                    cold_hint();
                    if !flat && d1 - src < MAX_LEN {
                        cur.err = 1;
                    }
                    let e = usize::from(esc_safe[gi.min(esc_lim)]);
                    gi += 1;
                    ml = 33 + e;
                    st32_d!(d + 32, ld32_d!(src + 32));
                    st32_d!(d + 64, ld32_d!(src + 64));
                    let mut off = 96usize;
                    while off < ml {
                        st32_d!(d + off, ld32_d!(src + off));
                        st32_d!(d + off + 32, ld32_d!(src + off + 32));
                        off += 64;
                    }
                }
                d += ml;
            }};
        }

        loop {
            let tw = t_next;
            let (lw, sw) = (lwn, swn);
            ti += 8;
            left -= 8;

            macro_rules! run8_cl {
                ($no_esc8:expr) => {{
                    macro_rules! step_cl {
                        ($k:literal, $ld:literal) => {
                            run_op_cl!(
                                $no_esc8,
                                (((tw >> (8 * $k)) as u8) >> 2) as usize,
                                ((lw >> (8 * $k)) as u8) as usize,
                                ((sw >> (8 * $k)) as u8) as usize,
                                $ld
                            );
                        };
                    }
                    step_cl!(0, true);
                    step_cl!(1, false);
                    step_cl!(2, true);
                    step_cl!(3, false);
                    step_cl!(4, true);
                    step_cl!(5, false);
                    step_cl!(6, true);
                    step_cl!(7, false);
                }};
            }

            if (((tw & (tw << 5)) | lw.wrapping_add(0x5f5f_5f5f_5f5f_5f5f)) & 0x8080_8080_8080_8080)
                == 0
            {
                run8_cl!(true);
            } else {
                cold_hint();
                run8_cl!(false);
            }

            if left >= 8 && lr <= l_lim_w {
                t_next = load64_c!(tok, tok_lim, ti);
                lwn = expand1a!((t_next >> 1) & ones, ll, ll_lim, li);
                swn = expand1a!(!t_next & ones, offc, offc_lim, oi);
            } else {
                break;
            }
        }
        l_at += lr;
    }

    cur.d = d;
    cur.l_at = l_at;
    cur.last = last;
    cur.pos = pos;
    cur.ti = ti;
    cur.li = li;
    cur.oi = oi;
    cur.gi = gi;
    cur.left = left;
}

#[attune(wrap, import_intrinsics)]
#[allow(clippy::too_many_arguments)]
pub(super) fn exec_batch_avx2(
    t: X64V3Token,
    dst: &mut [u8],
    lits: &[u8],
    tok: &[u8],
    ll: &[u8],
    offc: &[u8],
    raw: &[u8],
    esc: &[u8],
    n: usize,
    pos0: usize,
    flat: bool,
    st: &mut [usize; 4],
) {
    if n == 0 || dst.len() < 64 || lits.len() < 64 || raw.len() < 8 {
        return;
    }
    let mut cur = Avx2Cursors {
        d: st[0],
        l_at: st[1],
        last: st[2],
        pos: pos0,
        ti: 0,
        li: 0,
        oi: 0,
        gi: 0,
        left: n,
        err: st[3],
    };

    if dst.len() >= WIN512K {
        run_win_avx2::<WIN512K, 0x7FFFF>(t, dst, lits, tok, ll, offc, raw, esc, flat, &mut cur);
    } else if dst.len() >= WIN64K {
        run_win_avx2::<WIN64K, 0xFFFF>(t, dst, lits, tok, ll, offc, raw, esc, flat, &mut cur);
    }

    if cur.left >= 8 && cur.d >= 33 && dst.len() >= 96 && cur.l_at + WIN32K <= lits.len() {
        run_clamp_avx2(t, dst, lits, tok, ll, offc, raw, esc, flat, &mut cur);
    }

    // Compact remainder (<8 ops, <96 B dst, or stored-literal tail without WIN32K slack).
    if cur.left > 0 {
        let mut d = cur.d;
        let mut l_at = cur.l_at;
        let mut last = cur.last;
        let mut pos = cur.pos;
        let mut ti = cur.ti;
        let mut li = cur.li;
        let mut oi = cur.oi;
        let mut gi = cur.gi;
        let mut left = cur.left;
        let d_lim = dst.len() - 64;
        let l_lim = lits.len() - 64;
        let tok_lim = tok.len().saturating_sub(8);
        let ll_lim = ll.len().saturating_sub(8);
        let offc_lim = offc.len().saturating_sub(8);
        let raw_lim = raw.len() - 8;
        let ones = core::hint::black_box(0x0101010101010101u64);

        macro_rules! load64_c {
            ($slice:expr, $lim:expr, $idx:expr) => {{
                let __i = ($idx).min($lim);
                u64::from_le_bytes($slice[__i..__i + 8].try_into().unwrap())
            }};
        }
        macro_rules! ld32_c {
            ($slice:expr, $lim:expr, $idx:expr) => {{
                let __i = ($idx).min($lim);
                let b: &[u8; 32] = $slice[__i..__i + 32].try_into().unwrap();
                _mm256_loadu_si256(b)
            }};
        }
        macro_rules! st32_c {
            ($slice:expr, $lim:expr, $idx:expr, $v:expr) => {{
                let __i = ($idx).min($lim);
                let __v = $v;
                let b: &mut [u8; 32] = (&mut $slice[__i..__i + 32]).try_into().unwrap();
                _mm256_storeu_si256(b, __v);
            }};
        }
        macro_rules! pattern_c {
            ($idx:expr, $r:expr) => {{
                let __s = ($idx).min(d_lim);
                let out = _mm256_loadu_si256(<&[u8; 32]>::try_from(&dst[__s..__s + 32]).unwrap());
                let a16: &[u8; 16] = dst[__s..__s + 16].try_into().unwrap();
                let bv = _mm256_broadcastsi128_si256(_mm_loadu_si128(a16));
                let tv = _mm256_loadu_si256(&PATTERN_TAB.0[$r & 63]);
                _mm256_blendv_epi8(_mm256_shuffle_epi8(bv, tv), out, tv)
            }};
        }
        macro_rules! expand1a {
            ($f:expr, $slice:expr, $lim:expr, $idx:ident) => {{
                let f = $f;
                let c = f.wrapping_mul(ones);
                let idx = c.wrapping_sub(f) | ((f ^ ones) << 7);
                let v = _mm_cvtsi64_si128(load64_c!($slice, $lim, $idx) as i64);
                $idx += (c >> 56) as usize;
                _mm_cvtsi128_si64(_mm_shuffle_epi8(v, _mm_cvtsi64_si128(idx as i64))) as u64
            }};
        }

        while left > 0 {
            let batch = left.min(8);
            let mut tw = load64_c!(tok, tok_lim, ti);
            let mut lw = expand1a!((tw >> 1) & ones, ll, ll_lim, li);
            let mut sw = expand1a!(!tw & ones, offc, offc_lim, oi);
            ti += batch;
            left -= batch;
            for _ in 0..batch {
                st32_c!(dst, d_lim, d, ld32_c!(lits, l_lim, l_at));
                let mut len = (lw as u8) as usize;
                if len >= 33 {
                    cold_hint();
                    let e = usize::from(esc.get(gi).copied().unwrap_or(0));
                    gi += 1;
                    len = 33 + e;
                    let mut off = 32usize;
                    while off < len {
                        st32_c!(dst, d_lim, d + off, ld32_c!(lits, l_lim, l_at + off));
                        off += 32;
                    }
                }
                d += len;
                l_at += len;

                let e = OFF_TAB_NEON[(sw as u8) as usize];
                let rw = load64(raw, (pos >> 3).min(raw_lim)) >> (pos & 7);
                let r_bits = u64::from((rw as u32) & (e as u32));
                let nb = ((e >> 32) as u8) as usize;
                pos += nb;
                let cand = (r_bits + (e >> 40)) as usize;
                if cand != 0 {
                    last = cand;
                }

                let mut ml = ((tw as u8) >> 2) as usize;
                let r = if flat {
                    last.max(ml.min(MAX_LEN)).min(d)
                } else {
                    last.min(d)
                };
                let src = d - r;
                if !flat && r < ml.min(MAX_LEN) {
                    cold_hint();
                    st32_c!(dst, d_lim, d, pattern_c!(src, r));
                } else {
                    st32_c!(dst, d_lim, d, ld32_c!(dst, d_lim, src));
                }
                if ml >= 33 {
                    cold_hint();
                    if !flat && r < MAX_LEN {
                        cur.err = 1;
                    }
                    let e = usize::from(esc.get(gi).copied().unwrap_or(0));
                    gi += 1;
                    ml = 33 + e;
                    let mut off = 32usize;
                    while off < ml {
                        st32_c!(dst, d_lim, d + off, ld32_c!(dst, d_lim, src + off));
                        off += 32;
                    }
                }
                d += ml;
                tw >>= 8;
                lw >>= 8;
                sw >>= 8;
            }
        }
        cur.d = d;
        cur.l_at = l_at;
        cur.last = last;
    }

    st[0] = cur.d;
    st[1] = cur.l_at;
    st[2] = cur.last;
    st[3] = cur.err;
}
