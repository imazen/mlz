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
// Modifications by Imazen: Pure safe-Rust (`#![forbid(unsafe_code)]`), compact non-delta
// zero-bounds-check 8-op batched WASM128 executor (`WIN64K`/`WIN512K` + clamped
// continuation) with entry-guarded zero-panic stream loads, single-branch `r = last.min(dr)`
// repeat dispatch, per-8-op SWAR escape-free fast paths + inline 4-pair escape paths,
// `i8x16_bitmask` stream stats, and outlined cold short-offset repeat handler.

use archmage::prelude::*;

use super::{MAX_LEN, OFF_TAB_NEON, cold_hint};

// ============================================================================
// Pure-safe WASM128 (Wasm128Token) Register-Only 8-op Batched Executor + Stats
// ============================================================================

const WIN32K: usize = 32768 + 64;
const WIN64K: usize = 65536 + 64;
const WIN512K: usize = 524_288 + 64;

/// 16-byte-aligned pattern-repeat swizzle tables for `1 <= r < 16`.
#[repr(align(16))]
struct PermTab16([[u8; 16]; 16]);

const fn make_perm16() -> ([[u8; 16]; 16], [[u8; 16]; 16]) {
    let mut p0 = [[0u8; 16]; 16];
    let mut p1 = [[0u8; 16]; 16];
    let mut r = 1usize;
    while r < 16 {
        let mut i = 0usize;
        while i < 16 {
            p0[r][i] = (i % r) as u8;
            p1[r][i] = ((16 + i) % r) as u8;
            i += 1;
        }
        r += 1;
    }
    (p0, p1)
}

static PERM0: PermTab16 = PermTab16(make_perm16().0);
static PERM1: PermTab16 = PermTab16(make_perm16().1);

#[attune(wasm128, import_intrinsics)]
#[inline(always)]
fn hsum_u32x4(_t: Wasm128Token, v: v128) -> usize {
    (u32x4_extract_lane::<0>(v)
        + u32x4_extract_lane::<1>(v)
        + u32x4_extract_lane::<2>(v)
        + u32x4_extract_lane::<3>(v)) as usize
}

#[attune(wrap, import_intrinsics)]
pub(super) fn tok_stats_wasm(t: Wasm128Token, b: &[u8]) -> (usize, usize, usize, usize, bool) {
    let (chunks, _) = b.as_chunks::<16>();
    let (mut out, mut lit, mut rep, mut esc) = (u32x4_splat(0), 0usize, 0usize, 0usize);
    let mut bad = u8x16_splat(0);
    let max135 = u8x16_splat(135);
    // Over <= 256 vectors, max u16 lane sum is 256 * 2 * 63 = 32,256 <= u16::MAX.
    for grp in chunks.chunks(256) {
        let mut acc16 = u16x8_splat(0);
        for c in grp {
            let v = v128_load(c);
            lit += i8x16_bitmask(i16x8_shl(v, 6)).count_ones() as usize;
            rep += i8x16_bitmask(i16x8_shl(v, 7)).count_ones() as usize;
            esc += i8x16_bitmask(v128_and(i16x8_shl(v, 5), v)).count_ones() as usize;
            bad = v128_or(bad, u8x16_sub_sat(v, max135));
            acc16 = i16x8_add(acc16, u16x8_extadd_pairwise_u8x16(u8x16_shr(v, 2)));
        }
        out = i32x4_add(out, u32x4_extadd_pairwise_u16x8(acc16));
    }
    (hsum_u32x4(t, out), lit, rep, esc, !v128_any_true(bad))
}

#[attune(wrap, import_intrinsics)]
pub(super) fn ll_stats_wasm(t: Wasm128Token, b: &[u8]) -> (usize, usize, bool) {
    let (chunks, _) = b.as_chunks::<16>();
    let (mut sum, mut esc) = (u32x4_splat(0), 0usize);
    let mut bad = u8x16_splat(0);
    let (one, max_m1, v33) = (u8x16_splat(1), u8x16_splat(32), u8x16_splat(33));
    // Over <= 128 vectors, max u16 lane sum is 128 * 2 * 255 = 65,280 <= u16::MAX.
    for grp in chunks.chunks(128) {
        let mut acc16 = u16x8_splat(0);
        for c in grp {
            let v = v128_load(c);
            acc16 = i16x8_add(acc16, u16x8_extadd_pairwise_u8x16(v));
            esc += i8x16_bitmask(u8x16_eq(v, v33)).count_ones() as usize;
            bad = v128_or(bad, u8x16_sub_sat(i8x16_sub(v, one), max_m1));
        }
        sum = i32x4_add(sum, u32x4_extadd_pairwise_u16x8(acc16));
    }
    (hsum_u32x4(t, sum), esc, !v128_any_true(bad))
}

#[attune(wrap, import_intrinsics)]
pub(super) fn off_stats_wasm(t: Wasm128Token, b: &[u8]) -> (usize, bool) {
    let (chunks, _) = b.as_chunks::<16>();
    let mut bits = u32x4_splat(0);
    let mut bad = u8x16_splat(0);
    let (one, max_m1) = (u8x16_splat(1), u8x16_splat(174));
    // Over <= 512 vectors, max u16 lane sum is 512 * 2 * 30 = 30,720 <= u16::MAX.
    for grp in chunks.chunks(512) {
        let mut acc16 = u16x8_splat(0);
        for c in grp {
            let v = v128_load(c);
            acc16 = i16x8_add(
                acc16,
                u16x8_extadd_pairwise_u8x16(u8x16_sub_sat(u8x16_shr(v, 3), one)),
            );
            bad = v128_or(bad, u8x16_sub_sat(i8x16_sub(v, one), max_m1));
        }
        bits = i32x4_add(bits, u32x4_extadd_pairwise_u16x8(acc16));
    }
    (hsum_u32x4(t, bits), !v128_any_true(bad))
}

struct WasmCursors {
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

/// Outlined cold short-offset / flat-clamped match store (`r < ml`) on clamped `dst`.
/// Shared by both fixed-window and clamped executors to avoid per-`WIN` duplication.
#[attune(wasm128, import_intrinsics)]
#[cold]
#[inline(never)]
fn store_match_slow_clamp(
    _t: Wasm128Token,
    dst: &mut [u8],
    d_lim: usize,
    d: usize,
    last: usize,
    ml: usize,
    flat: bool,
) {
    let di = d.min(d_lim);
    if flat {
        let r = last.max(ml.min(MAX_LEN)).min(di);
        let si = (di - r).min(d_lim);
        let v0 = v128_load(<&[u8; 16]>::try_from(&dst[si..si + 16]).unwrap());
        let v1 = v128_load(<&[u8; 16]>::try_from(&dst[si + 16..si + 32]).unwrap());
        v128_store(
            <&mut [u8; 16]>::try_from(&mut dst[di..di + 16]).unwrap(),
            v0,
        );
        v128_store(
            <&mut [u8; 16]>::try_from(&mut dst[di + 16..di + 32]).unwrap(),
            v1,
        );
        return;
    }
    let r = last.min(di);
    let si = (di - r).min(d_lim);
    let v0 = v128_load(<&[u8; 16]>::try_from(&dst[si..si + 16]).unwrap());
    if r == 0 || r >= 32 {
        let v1 = v128_load(<&[u8; 16]>::try_from(&dst[si + 16..si + 32]).unwrap());
        v128_store(
            <&mut [u8; 16]>::try_from(&mut dst[di..di + 16]).unwrap(),
            v0,
        );
        v128_store(
            <&mut [u8; 16]>::try_from(&mut dst[di + 16..di + 32]).unwrap(),
            v1,
        );
    } else if r < 16 {
        let a = u8x16_swizzle(v0, v128_load(&PERM0.0[r]));
        let b = u8x16_swizzle(v0, v128_load(&PERM1.0[r]));
        v128_store(<&mut [u8; 16]>::try_from(&mut dst[di..di + 16]).unwrap(), a);
        v128_store(
            <&mut [u8; 16]>::try_from(&mut dst[di + 16..di + 32]).unwrap(),
            b,
        );
    } else {
        v128_store(
            <&mut [u8; 16]>::try_from(&mut dst[di..di + 16]).unwrap(),
            v0,
        );
        let s1 = (si + 16).min(d_lim);
        let v1 = v128_load(<&[u8; 16]>::try_from(&dst[s1..s1 + 16]).unwrap());
        v128_store(
            <&mut [u8; 16]>::try_from(&mut dst[di + 16..di + 32]).unwrap(),
            v1,
        );
    }
}

/// Outlined zero-bounds-check `b == 0` fixed-window 8-op WASM128 loop.
/// Entry-guards `tok/ll/offc/raw.len() >= 8` so LLVM eliminates all per-batch panic checks,
/// uses a single-branch `r = last.min(dr)` repeat check, and shares the cold repeat helper.
#[attune(wasm128, import_intrinsics)]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn run_win_wasm<const WIN: usize, const DMASK: usize>(
    t: Wasm128Token,
    dst: &mut [u8],
    lits: &[u8],
    tok: &[u8],
    ll: &[u8],
    offc: &[u8],
    raw: &[u8],
    esc: &[u8],
    flat: bool,
    cur: &mut WasmCursors,
) {
    if dst.len() < WIN || tok.len() < 8 || ll.len() < 8 || offc.len() < 8 || raw.len() < 8 {
        return;
    }
    let tok_lim = tok.len() - 8;
    let ll_lim = ll.len() - 8;
    let offc_lim = offc.len() - 8;
    let raw_lim = raw.len() - 8;
    let esc_safe = if esc.is_empty() { &[0u8][..] } else { esc };
    let esc_lim = esc_safe.len() - 1;
    const ONES: u64 = 0x0101_0101_0101_0101;

    let mut d = cur.d;
    let mut l_at = cur.l_at;
    let mut last = cur.last;
    let mut pos = cur.pos;
    let mut ti = cur.ti;
    let mut li = cur.li;
    let mut oi = cur.oi;
    let mut gi = cur.gi;
    let mut left = cur.left;
    let d_lim_w = DMASK - 4736;
    let l_lim_w = 0x7FFF - 2432;

    macro_rules! load64_c {
        ($slice:expr, $lim:expr, $idx:expr) => {{
            let __i = ($idx).min($lim);
            u64::from_le_bytes($slice[__i..__i + 8].try_into().unwrap())
        }};
    }
    macro_rules! ld32_m {
        ($win:expr, $idx:expr, $mask:expr) => {{
            let __i = ($idx) & $mask;
            (
                v128_load(<&[u8; 16]>::try_from(&$win[__i..__i + 16]).unwrap()),
                v128_load(<&[u8; 16]>::try_from(&$win[__i + 16..__i + 32]).unwrap()),
            )
        }};
    }
    macro_rules! st32_m {
        ($win:expr, $idx:expr, $mask:expr, $a:expr, $b:expr) => {{
            let __i = ($idx) & $mask;
            v128_store(
                <&mut [u8; 16]>::try_from(&mut $win[__i..__i + 16]).unwrap(),
                $a,
            );
            v128_store(
                <&mut [u8; 16]>::try_from(&mut $win[__i + 16..__i + 32]).unwrap(),
                $b,
            );
        }};
    }
    macro_rules! expand1w {
        ($f:expr, $slice:expr, $lim:expr, $idx:ident) => {{
            let f = $f;
            let idx = f.wrapping_mul(ONES - 1) | ((f ^ ONES) << 7);
            let __i = ($idx).min($lim);
            let v = v128_load64_zero(<&[u8; 8]>::try_from(&$slice[__i..__i + 8]).unwrap());
            $idx += f.count_ones() as usize;
            u64x2_extract_lane::<0>(u8x16_swizzle(v, u64x2(idx, 0)))
        }};
    }

    while left >= 8 && d <= d_lim_w && l_at + WIN32K <= lits.len() {
        let d_win: &mut [u8; WIN] = (&mut dst[0..WIN]).try_into().unwrap();
        let l_win: &[u8; WIN32K] = lits[l_at..l_at + WIN32K].try_into().unwrap();
        let mut dr = d;
        let mut lr = 0usize;

        macro_rules! run_op_z {
            ($no_esc_op:expr, $ml_expr:expr, $len_expr:expr, $o_expr:expr) => {{
                let (la, lb) = ld32_m!(l_win, lr, 0x7FFF);
                st32_m!(d_win, dr, DMASK, la, lb);
                let mut len = $len_expr;
                if !$no_esc_op && len >= 33 {
                    let e = usize::from(esc_safe[gi.min(esc_lim)]);
                    gi += 1;
                    len = 33 + e;
                    let mut off = 32usize;
                    while off < len {
                        let (ca, cb) = ld32_m!(l_win, lr + off, 0x7FFF);
                        st32_m!(d_win, dr + off, DMASK, ca, cb);
                        off += 32;
                    }
                }
                dr += len;
                lr += len;

                let cand = $o_expr;
                if cand != 0 {
                    last = cand;
                }

                let mut ml = $ml_expr;
                let r = last.min(dr);
                let sr = dr - r;
                if ($no_esc_op && r < ml) || (!$no_esc_op && r < ml.min(MAX_LEN)) {
                    cold_hint();
                    store_match_slow_clamp(t, d_win, WIN - 32, dr, last, ml, flat);
                } else {
                    let (ma, mb) = ld32_m!(d_win, sr, DMASK);
                    st32_m!(d_win, dr, DMASK, ma, mb);
                }
                if !$no_esc_op && ml >= 33 {
                    if !flat && r < MAX_LEN {
                        cur.err = 1;
                    }
                    let sr_e = if flat {
                        dr - last.max(MAX_LEN).min(dr)
                    } else {
                        sr
                    };
                    let e = usize::from(esc_safe[gi.min(esc_lim)]);
                    gi += 1;
                    ml = 33 + e;
                    let mut off = 32usize;
                    while off < ml {
                        let (ca, cb) = ld32_m!(d_win, sr_e + off, DMASK);
                        st32_m!(d_win, dr + off, DMASK, ca, cb);
                        off += 32;
                    }
                }
                dr += ml;
            }};
        }

        loop {
            let tw = load64_c!(tok, tok_lim, ti);
            ti += 8;
            left -= 8;
            let lw = expand1w!((tw >> 1) & ONES, ll, ll_lim, li);
            let sw = expand1w!(!tw & ONES, offc, offc_lim, oi);

            macro_rules! run_pair32_z {
                ($no_esc8:expr, $t32:expr, $l32:expr, $s32:expr) => {{
                    let mut rw = load64_c!(raw, raw_lim, pos >> 3) >> (pos & 7);
                    let e0 = OFF_TAB_NEON[($s32 & 0xFF) as usize];
                    let e1 = OFF_TAB_NEON[(($s32 >> 8) & 0xFF) as usize];
                    let nb0 = ((e0 >> 32) as u8) as usize;
                    let nb1 = ((e1 >> 32) as u8) as usize;
                    let o0 = (u64::from((rw as u32) & (e0 as u32)) + (e0 >> 40)) as usize;
                    rw >>= nb0;
                    let o1 = (u64::from((rw as u32) & (e1 as u32)) + (e1 >> 40)) as usize;
                    pos += nb0 + nb1;
                    run_op_z!(
                        $no_esc8,
                        (($t32 & 0xFF) >> 2) as usize,
                        ($l32 & 0xFF) as usize,
                        o0
                    );
                    run_op_z!(
                        $no_esc8,
                        ((($t32 >> 8) & 0xFF) >> 2) as usize,
                        (($l32 >> 8) & 0xFF) as usize,
                        o1
                    );
                }};
            }

            if (((tw & (tw << 5)) | lw.wrapping_add(0x5f5f_5f5f_5f5f_5f5f)) & 0x8080_8080_8080_8080)
                == 0
            {
                let (mut tw_r, mut lw_r, mut sw_r) = (tw, lw, sw);
                for _ in 0..4 {
                    run_pair32_z!(true, tw_r as u32, lw_r as u32, sw_r as u32);
                    tw_r >>= 16;
                    lw_r >>= 16;
                    sw_r >>= 16;
                }
            } else {
                let (mut tw_r, mut lw_r, mut sw_r) = (tw, lw, sw);
                for _ in 0..4 {
                    run_pair32_z!(false, tw_r as u32, lw_r as u32, sw_r as u32);
                    tw_r >>= 16;
                    lw_r >>= 16;
                    sw_r >>= 16;
                }
            }

            if !(left >= 8 && dr <= d_lim_w && lr <= l_lim_w) {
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

/// Outlined zero-panic-check clamped 8-op WASM128 loop for `d > WIN`.
#[attune(wasm128, import_intrinsics)]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn run_clamp_wasm(
    t: Wasm128Token,
    dst: &mut [u8],
    lits: &[u8],
    tok: &[u8],
    ll: &[u8],
    offc: &[u8],
    raw: &[u8],
    esc: &[u8],
    flat: bool,
    cur: &mut WasmCursors,
) {
    if dst.len() < 96 || tok.len() < 8 || ll.len() < 8 || offc.len() < 8 || raw.len() < 8 {
        return;
    }
    let d_lim = dst.len() - 32;
    let tok_lim = tok.len() - 8;
    let ll_lim = ll.len() - 8;
    let offc_lim = offc.len() - 8;
    let raw_lim = raw.len() - 8;
    let esc_safe = if esc.is_empty() { &[0u8][..] } else { esc };
    let esc_lim = esc_safe.len() - 1;
    const ONES: u64 = 0x0101_0101_0101_0101;
    let l_lim_w = 0x7FFF - 2432;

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
            (
                v128_load(<&[u8; 16]>::try_from(&$win[__i..__i + 16]).unwrap()),
                v128_load(<&[u8; 16]>::try_from(&$win[__i + 16..__i + 32]).unwrap()),
            )
        }};
    }
    macro_rules! expand1w {
        ($f:expr, $slice:expr, $lim:expr, $idx:ident) => {{
            let f = $f;
            let idx = f.wrapping_mul(ONES - 1) | ((f ^ ONES) << 7);
            let __i = ($idx).min($lim);
            let v = v128_load64_zero(<&[u8; 8]>::try_from(&$slice[__i..__i + 8]).unwrap());
            $idx += f.count_ones() as usize;
            u64x2_extract_lane::<0>(u8x16_swizzle(v, u64x2(idx, 0)))
        }};
    }

    while left >= 8 && d >= 33 && l_at + WIN32K <= lits.len() {
        let l_win: &[u8; WIN32K] = lits[l_at..l_at + WIN32K].try_into().unwrap();
        let mut lr = 0usize;

        macro_rules! run_op_cl {
            ($no_esc_op:expr, $ml_expr:expr, $len_expr:expr, $o_expr:expr) => {{
                let (la, lb) = ld32_l!(l_win, lr);
                let d0 = d.min(d_lim);
                v128_store(
                    <&mut [u8; 16]>::try_from(&mut dst[d0..d0 + 16]).unwrap(),
                    la,
                );
                v128_store(
                    <&mut [u8; 16]>::try_from(&mut dst[d0 + 16..d0 + 32]).unwrap(),
                    lb,
                );
                let mut len = $len_expr;
                if !$no_esc_op && len >= 33 {
                    let e = usize::from(esc_safe[gi.min(esc_lim)]);
                    gi += 1;
                    len = 33 + e;
                    let mut off = 32usize;
                    while off < len {
                        let (ca, cb) = ld32_l!(l_win, lr + off);
                        let di = (d + off).min(d_lim);
                        v128_store(
                            <&mut [u8; 16]>::try_from(&mut dst[di..di + 16]).unwrap(),
                            ca,
                        );
                        v128_store(
                            <&mut [u8; 16]>::try_from(&mut dst[di + 16..di + 32]).unwrap(),
                            cb,
                        );
                        off += 32;
                    }
                }
                d += len;
                lr += len;

                let cand = $o_expr;
                if cand != 0 {
                    last = cand;
                }

                let mut ml = $ml_expr;
                let d1 = d.min(d_lim);
                let src = d1.saturating_sub(last);
                if ($no_esc_op && last < ml) || (!$no_esc_op && last < ml.min(MAX_LEN)) {
                    cold_hint();
                    store_match_slow_clamp(t, dst, d_lim, d1, last, ml, flat);
                } else {
                    let ma = v128_load(<&[u8; 16]>::try_from(&dst[src..src + 16]).unwrap());
                    let mb = v128_load(<&[u8; 16]>::try_from(&dst[src + 16..src + 32]).unwrap());
                    v128_store(
                        <&mut [u8; 16]>::try_from(&mut dst[d1..d1 + 16]).unwrap(),
                        ma,
                    );
                    v128_store(
                        <&mut [u8; 16]>::try_from(&mut dst[d1 + 16..d1 + 32]).unwrap(),
                        mb,
                    );
                }
                if !$no_esc_op && ml >= 33 {
                    if !flat && last < MAX_LEN {
                        cur.err = 1;
                    }
                    let src_e = if flat {
                        d1.saturating_sub(last.max(MAX_LEN))
                    } else {
                        src
                    };
                    let e = usize::from(esc_safe[gi.min(esc_lim)]);
                    gi += 1;
                    ml = 33 + e;
                    let mut off = 32usize;
                    while off < ml {
                        let si = (src_e + off).min(d_lim);
                        let di = (d + off).min(d_lim);
                        let ca = v128_load(<&[u8; 16]>::try_from(&dst[si..si + 16]).unwrap());
                        let cb = v128_load(<&[u8; 16]>::try_from(&dst[si + 16..si + 32]).unwrap());
                        v128_store(
                            <&mut [u8; 16]>::try_from(&mut dst[di..di + 16]).unwrap(),
                            ca,
                        );
                        v128_store(
                            <&mut [u8; 16]>::try_from(&mut dst[di + 16..di + 32]).unwrap(),
                            cb,
                        );
                        off += 32;
                    }
                }
                d += ml;
            }};
        }

        loop {
            let tw = load64_c!(tok, tok_lim, ti);
            ti += 8;
            left -= 8;
            let lw = expand1w!((tw >> 1) & ONES, ll, ll_lim, li);
            let sw = expand1w!(!tw & ONES, offc, offc_lim, oi);

            macro_rules! run_pair32_cl {
                ($no_esc8:expr, $t32:expr, $l32:expr, $s32:expr) => {{
                    let mut rw = load64_c!(raw, raw_lim, pos >> 3) >> (pos & 7);
                    let e0 = OFF_TAB_NEON[($s32 & 0xFF) as usize];
                    let e1 = OFF_TAB_NEON[(($s32 >> 8) & 0xFF) as usize];
                    let nb0 = ((e0 >> 32) as u8) as usize;
                    let nb1 = ((e1 >> 32) as u8) as usize;
                    let o0 = (u64::from((rw as u32) & (e0 as u32)) + (e0 >> 40)) as usize;
                    rw >>= nb0;
                    let o1 = (u64::from((rw as u32) & (e1 as u32)) + (e1 >> 40)) as usize;
                    pos += nb0 + nb1;
                    run_op_cl!(
                        $no_esc8,
                        (($t32 & 0xFF) >> 2) as usize,
                        ($l32 & 0xFF) as usize,
                        o0
                    );
                    run_op_cl!(
                        $no_esc8,
                        ((($t32 >> 8) & 0xFF) >> 2) as usize,
                        (($l32 >> 8) & 0xFF) as usize,
                        o1
                    );
                }};
            }

            if (((tw & (tw << 5)) | lw.wrapping_add(0x5f5f_5f5f_5f5f_5f5f)) & 0x8080_8080_8080_8080)
                == 0
            {
                let (mut tw_r, mut lw_r, mut sw_r) = (tw, lw, sw);
                for _ in 0..4 {
                    run_pair32_cl!(true, tw_r as u32, lw_r as u32, sw_r as u32);
                    tw_r >>= 16;
                    lw_r >>= 16;
                    sw_r >>= 16;
                }
            } else {
                let (mut tw_r, mut lw_r, mut sw_r) = (tw, lw, sw);
                for _ in 0..4 {
                    run_pair32_cl!(false, tw_r as u32, lw_r as u32, sw_r as u32);
                    tw_r >>= 16;
                    lw_r >>= 16;
                    sw_r >>= 16;
                }
            }

            if !(left >= 8 && lr <= l_lim_w) {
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
pub(super) fn exec_batch_wasm(
    t: Wasm128Token,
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
    let mut cur = WasmCursors {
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
        run_win_wasm::<WIN512K, 0x7FFFF>(t, dst, lits, tok, ll, offc, raw, esc, flat, &mut cur);
    } else if dst.len() >= WIN64K {
        run_win_wasm::<WIN64K, 0xFFFF>(t, dst, lits, tok, ll, offc, raw, esc, flat, &mut cur);
    }

    if cur.left >= 8 && cur.d >= 33 && dst.len() >= 96 && cur.l_at + WIN32K <= lits.len() {
        run_clamp_wasm(t, dst, lits, tok, ll, offc, raw, esc, flat, &mut cur);
    }

    // Remainder (<8 ops, <96 B dst, or stored-literal tail without WIN32K slack).
    if cur.left > 0 && tok.len() >= 8 && ll.len() >= 8 && offc.len() >= 8 {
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
        let tok_lim = tok.len() - 8;
        let ll_lim = ll.len() - 8;
        let offc_lim = offc.len() - 8;
        let raw_lim = raw.len() - 8;
        const ONES: u64 = 0x0101_0101_0101_0101;

        macro_rules! load64_c {
            ($slice:expr, $lim:expr, $idx:expr) => {{
                let __i = ($idx).min($lim);
                u64::from_le_bytes($slice[__i..__i + 8].try_into().unwrap())
            }};
        }
        macro_rules! ld32_c {
            ($slice:expr, $lim:expr, $idx:expr) => {{
                let __i = ($idx).min($lim);
                (
                    v128_load(<&[u8; 16]>::try_from(&$slice[__i..__i + 16]).unwrap()),
                    v128_load(<&[u8; 16]>::try_from(&$slice[__i + 16..__i + 32]).unwrap()),
                )
            }};
        }
        macro_rules! st32_c {
            ($slice:expr, $lim:expr, $idx:expr, $a:expr, $b:expr) => {{
                let __i = ($idx).min($lim);
                v128_store(
                    <&mut [u8; 16]>::try_from(&mut $slice[__i..__i + 16]).unwrap(),
                    $a,
                );
                v128_store(
                    <&mut [u8; 16]>::try_from(&mut $slice[__i + 16..__i + 32]).unwrap(),
                    $b,
                );
            }};
        }
        macro_rules! expand1w {
            ($f:expr, $slice:expr, $lim:expr, $idx:ident) => {{
                let f = $f;
                let idx = f.wrapping_mul(ONES - 1) | ((f ^ ONES) << 7);
                let __i = ($idx).min($lim);
                let v = v128_load64_zero(<&[u8; 8]>::try_from(&$slice[__i..__i + 8]).unwrap());
                $idx += f.count_ones() as usize;
                u64x2_extract_lane::<0>(u8x16_swizzle(v, u64x2(idx, 0)))
            }};
        }

        while left > 0 {
            let batch = left.min(8);
            let mut tw = load64_c!(tok, tok_lim, ti);
            let mut lw = expand1w!((tw >> 1) & ONES, ll, ll_lim, li);
            let mut sw = expand1w!(!tw & ONES, offc, offc_lim, oi);
            ti += batch;
            left -= batch;
            for _ in 0..batch {
                let (la, lb) = ld32_c!(lits, l_lim, l_at);
                st32_c!(dst, d_lim, d, la, lb);

                let mut len = (lw as u8) as usize;
                if len >= 33 {
                    cold_hint();
                    let e = usize::from(esc.get(gi).copied().unwrap_or(0));
                    gi += 1;
                    len = 33 + e;
                    let mut off = 32usize;
                    while off < len {
                        let (ca, cb) = ld32_c!(lits, l_lim, l_at + off);
                        st32_c!(dst, d_lim, d + off, ca, cb);
                        off += 32;
                    }
                }
                d += len;
                l_at += len;

                let e = OFF_TAB_NEON[(sw as u8) as usize];
                let rw = load64_c!(raw, raw_lim, pos >> 3) >> (pos & 7);
                let nb = ((e >> 32) as u8) as usize;
                pos += nb;
                let cand = (u64::from((rw as u32) & (e as u32)) + (e >> 40)) as usize;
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
                    store_match_slow_clamp(t, dst, d_lim, d, last, ml, false);
                } else {
                    let (ma, mb) = ld32_c!(dst, d_lim, src);
                    st32_c!(dst, d_lim, d, ma, mb);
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
                        let (ca, cb) = ld32_c!(dst, d_lim, src + off);
                        st32_c!(dst, d_lim, d + off, ca, cb);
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
