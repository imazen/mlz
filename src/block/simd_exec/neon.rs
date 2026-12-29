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
// Modifications by Imazen: Pure safe-Rust (`#![forbid(unsafe_code)]`), outlined zero-panic
// zero-call 8-op batched AArch64 NEON executor (`SLIDE = false` `base == 0` fixed windows +
// `SLIDE = true` sliding windows with inline `vqtbl4q_u8` seam straddle), GPR-pipelined
// `(lwn, swn)` expansion (zero `umov.b`, zero `bl` on hot paths), per-batch 40-byte `raw`
// window, and 2x-unrolled NEON stream stats.

use archmage::prelude::*;

use super::{MAX_LEN, OFF_TAB_NEON, PERM_TAB_NEON, cold_hint};

// ============================================================================
// Pure-safe AArch64 NEON (NeonToken) Zero-Panic 8-op Batched Executor + Stats
// ============================================================================

// 320 B tail slack covers an unrolled 288-byte escape copy from any `i & DMASK` without
// LLVM re-emitting bounds checks after simplifying `(dr + off) & DMASK -> dr + off`.
const WIN32K: usize = 32768 + 320;
const WIN64K: usize = 65536 + 320;
const WIN256K: usize = 262_144 + 320;
const WIN512K: usize = 524_288 + 320;
const WIN1M: usize = 1_048_576 + 320;

const IOTA0: [u8; 16] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15];
const IOTA16: [u8; 16] = [
    16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31,
];

#[attune(wrap, import_intrinsics)]
pub(super) fn tok_stats_neon(_t: NeonToken, b: &[u8]) -> (usize, usize, usize, usize, bool) {
    let (c1, c2, c33) = (vdupq_n_u8(1), vdupq_n_u8(2), vdupq_n_u8(33));
    let (mut mx0, mut mx1) = (vdupq_n_u8(0), vdupq_n_u8(0));
    let mut tot_out = vdupq_n_u32(0);
    let (mut lit, mut rep, mut esc) = (0usize, 0usize, 0usize);

    // Process up to 126 vectors per run (max u8 lane in fl_l is 126*2 = 252 <= 255).
    for run in b.chunks(16 * 126) {
        let (mut acc0, mut acc1) = (vdupq_n_u16(0), vdupq_n_u16(0));
        let (mut fl_l0, mut fl_l1) = (vdupq_n_u8(0), vdupq_n_u8(0));
        let (mut fl_r0, mut fl_r1) = (vdupq_n_u8(0), vdupq_n_u8(0));
        let (mut fl_e0, mut fl_e1) = (vdupq_n_u8(0), vdupq_n_u8(0));
        let (pairs, rem) = run.as_chunks::<16>().0.as_chunks::<2>();
        for [c0, c1_arr] in pairs {
            let v0 = vld1q_u8(c0);
            let v1 = vld1q_u8(c1_arr);
            mx0 = vmaxq_u8(v0, mx0);
            mx1 = vmaxq_u8(v1, mx1);
            let ml0 = vshrq_n_u8::<2>(v0);
            let ml1 = vshrq_n_u8::<2>(v1);
            acc0 = vpadalq_u8(acc0, ml0);
            acc1 = vpadalq_u8(acc1, ml1);
            fl_l0 = vaddq_u8(fl_l0, vandq_u8(v0, c2));
            fl_l1 = vaddq_u8(fl_l1, vandq_u8(v1, c2));
            fl_r0 = vaddq_u8(fl_r0, vandq_u8(v0, c1));
            fl_r1 = vaddq_u8(fl_r1, vandq_u8(v1, c1));
            fl_e0 = vsubq_u8(fl_e0, vceqq_u8(ml0, c33));
            fl_e1 = vsubq_u8(fl_e1, vceqq_u8(ml1, c33));
        }
        for c in rem {
            let v = vld1q_u8(c);
            mx0 = vmaxq_u8(v, mx0);
            let ml = vshrq_n_u8::<2>(v);
            acc0 = vpadalq_u8(acc0, ml);
            fl_l0 = vaddq_u8(fl_l0, vandq_u8(v, c2));
            fl_r0 = vaddq_u8(fl_r0, vandq_u8(v, c1));
            fl_e0 = vsubq_u8(fl_e0, vceqq_u8(ml, c33));
        }
        tot_out = vpadalq_u16(tot_out, vaddq_u16(acc0, acc1));
        lit += usize::from(vaddlvq_u8(vaddq_u8(fl_l0, fl_l1)));
        rep += usize::from(vaddlvq_u8(vaddq_u8(fl_r0, fl_r1)));
        esc += usize::from(vaddlvq_u8(vaddq_u8(fl_e0, fl_e1)));
    }
    (
        vaddlvq_u32(tot_out) as usize,
        lit >> 1,
        rep,
        esc,
        vmaxvq_u8(vmaxq_u8(mx0, mx1)) <= 135,
    )
}

#[attune(wrap, import_intrinsics)]
pub(super) fn ll_stats_neon(_t: NeonToken, b: &[u8]) -> (usize, usize, bool) {
    let (c1, c33) = (vdupq_n_u8(1), vdupq_n_u8(33));
    let (mut mx0, mut mx1) = (vdupq_n_u8(0), vdupq_n_u8(0));
    let mut tot = vdupq_n_u32(0);
    let mut esc = 0usize;

    for run in b.chunks(16 * 126) {
        let (mut acc0, mut acc1) = (vdupq_n_u16(0), vdupq_n_u16(0));
        let (mut fl0, mut fl1) = (vdupq_n_u8(0), vdupq_n_u8(0));
        let (pairs, rem) = run.as_chunks::<16>().0.as_chunks::<2>();
        for [c0, c1_arr] in pairs {
            let v0 = vld1q_u8(c0);
            let v1 = vld1q_u8(c1_arr);
            mx0 = vmaxq_u8(vsubq_u8(v0, c1), mx0);
            mx1 = vmaxq_u8(vsubq_u8(v1, c1), mx1);
            acc0 = vpadalq_u8(acc0, v0);
            acc1 = vpadalq_u8(acc1, v1);
            fl0 = vsubq_u8(fl0, vceqq_u8(v0, c33));
            fl1 = vsubq_u8(fl1, vceqq_u8(v1, c33));
        }
        for c in rem {
            let v = vld1q_u8(c);
            mx0 = vmaxq_u8(vsubq_u8(v, c1), mx0);
            acc0 = vpadalq_u8(acc0, v);
            fl0 = vsubq_u8(fl0, vceqq_u8(v, c33));
        }
        tot = vpadalq_u16(tot, vaddq_u16(acc0, acc1));
        esc += usize::from(vaddlvq_u8(vaddq_u8(fl0, fl1)));
    }
    (
        vaddlvq_u32(tot) as usize,
        esc,
        vmaxvq_u8(vmaxq_u8(mx0, mx1)) <= 32,
    )
}

#[attune(wrap, import_intrinsics)]
pub(super) fn off_stats_neon(_t: NeonToken, b: &[u8]) -> (usize, bool) {
    let c1 = vdupq_n_u8(1);
    let (mut mx0, mut mx1) = (vdupq_n_u8(0), vdupq_n_u8(0));
    let mut tot = vdupq_n_u32(0);

    for run in b.chunks(16 * 126) {
        let (mut acc0, mut acc1) = (vdupq_n_u16(0), vdupq_n_u16(0));
        let (pairs, rem) = run.as_chunks::<16>().0.as_chunks::<2>();
        for [c0, c1_arr] in pairs {
            let v0 = vld1q_u8(c0);
            let v1 = vld1q_u8(c1_arr);
            mx0 = vmaxq_u8(vsubq_u8(v0, c1), mx0);
            mx1 = vmaxq_u8(vsubq_u8(v1, c1), mx1);
            acc0 = vpadalq_u8(acc0, vmaxq_u8(vshrq_n_u8::<3>(v0), c1));
            acc1 = vpadalq_u8(acc1, vmaxq_u8(vshrq_n_u8::<3>(v1), c1));
        }
        for c in rem {
            let v = vld1q_u8(c);
            mx0 = vmaxq_u8(vsubq_u8(v, c1), mx0);
            acc0 = vpadalq_u8(acc0, vmaxq_u8(vshrq_n_u8::<3>(v), c1));
        }
        tot = vpadalq_u16(tot, vaddq_u16(acc0, acc1));
    }
    (
        vaddlvq_u32(tot) as usize - b.len(),
        vmaxvq_u8(vmaxq_u8(mx0, mx1)) <= 174,
    )
}

struct NeonCursors {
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

/// Inline zero-call 32-byte load from `hist` (`hist.len() >= 32`) or straddling the
/// `hist`/`d_win` seam via a 5-instruction `vqtbl4q_u8` over the 64 seam bytes.
#[attune(neon, import_intrinsics)]
#[inline(always)]
fn ld32_far_inline<const WIN: usize>(
    _t: NeonToken,
    hist: &[u8],
    h_lim: usize,
    d_win: &[u8; WIN],
    sr_abs: usize,
) -> uint8x16x2_t {
    if sr_abs <= h_lim {
        let b: &[u8; 32] = hist[sr_abs..sr_abs + 32].try_into().unwrap();
        let h: &[[u8; 16]; 2] = bytemuck::cast_ref(b);
        uint8x16x2_t(vld1q_u8(&h[0]), vld1q_u8(&h[1]))
    } else if sr_abs >= hist.len() {
        let di = (sr_abs - hist.len()).min(WIN - 32);
        let b: &[u8; 32] = d_win[di..di + 32].try_into().unwrap();
        let h: &[[u8; 16]; 2] = bytemuck::cast_ref(b);
        uint8x16x2_t(vld1q_u8(&h[0]), vld1q_u8(&h[1]))
    } else {
        cold_hint();
        // `h_lim < sr_abs < hist.len()`, so `shift = sr_abs - h_lim` is in `1..=31`.
        let ht: &[u8; 32] = hist[h_lim..h_lim + 32].try_into().unwrap();
        let dh: &[u8; 32] = d_win[0..32].try_into().unwrap();
        let hh: &[[u8; 16]; 2] = bytemuck::cast_ref(ht);
        let hd: &[[u8; 16]; 2] = bytemuck::cast_ref(dh);
        let all64 = uint8x16x4_t(
            vld1q_u8(&hh[0]),
            vld1q_u8(&hh[1]),
            vld1q_u8(&hd[0]),
            vld1q_u8(&hd[1]),
        );
        let sh = vdupq_n_u8((sr_abs - h_lim) as u8);
        uint8x16x2_t(
            vqtbl4q_u8(all64, vaddq_u8(vld1q_u8(&IOTA0), sh)),
            vqtbl4q_u8(all64, vaddq_u8(vld1q_u8(&IOTA16), sh)),
        )
    }
}

/// Outlined zero-panic zero-call 8-op NEON loop (`SLIDE = false`: `base == 0`;
/// `SLIDE = true`: sliding `base >= 32` with `>= WIN/2` in-window lookback and inline
/// zero-call far-match history fallback).
#[attune(neon, import_intrinsics)]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn run_win_neon<
    const DELTA: bool,
    const FLAT: bool,
    const NO_ESC: bool,
    const SLIDE: bool,
    const WIN: usize,
    const DMASK: usize,
>(
    t: NeonToken,
    dst: &mut [u8],
    lits: &[u8],
    tok: &[u8],
    ll: &[u8],
    offc: &[u8],
    raw: &[u8],
    esc: &[u8],
    cur: &mut NeonCursors,
) {
    let min_dst = if SLIDE { WIN + 32 } else { WIN };
    if dst.len() < min_dst
        || tok.len() < 8
        || ll.len() < 8
        || offc.len() < 8
        || raw.len() < 40
        || (!NO_ESC && esc.is_empty())
    {
        return;
    }
    const { assert!(WIN >= DMASK + 1 + 320) };
    let half = (DMASK + 1) >> 1;
    let d_lim_w = if NO_ESC { DMASK - 512 } else { DMASK - 4608 };
    let l_lim_w = if NO_ESC { 0x7FFF - 256 } else { 0x7FFF - 2304 };
    let max_base = dst.len() - WIN;
    let d_max_total = if SLIDE { max_base + d_lim_w } else { d_lim_w };

    let tok_lim = tok.len() - 8;
    let ll_lim = ll.len() - 8;
    let offc_lim = offc.len() - 8;
    let raw_lim40 = raw.len() - 40;
    let esc_lim = if NO_ESC { 0 } else { esc.len() - 1 };
    let ones = core::hint::black_box(0x0101_0101_0101_0101u64);
    let z8 = vdup_n_u8(0);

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
    macro_rules! ld32_m {
        ($win:expr, $idx:expr, $mask:expr) => {{
            let __i = ($idx) & $mask;
            let b: &[u8; 32] = $win[__i..__i + 32].try_into().unwrap();
            let halves: &[[u8; 16]; 2] = bytemuck::cast_ref(b);
            uint8x16x2_t(vld1q_u8(&halves[0]), vld1q_u8(&halves[1]))
        }};
    }
    macro_rules! st32_m {
        ($win:expr, $idx:expr, $mask:expr, $v:expr) => {{
            let __i = ($idx) & $mask;
            let __v = $v;
            let b: &mut [u8; 32] = (&mut $win[__i..__i + 32]).try_into().unwrap();
            let halves: &mut [[u8; 16]; 2] = bytemuck::cast_mut(b);
            vst1q_u8(&mut halves[0], __v.0);
            vst1q_u8(&mut halves[1], __v.1);
        }};
    }
    macro_rules! perm_m {
        ($v:expr, $r:expr) => {{
            let row = &PERM_TAB_NEON.0[$r & 63];
            let halves: &[[u8; 16]; 2] = bytemuck::cast_ref(row);
            uint8x16x2_t(
                vqtbl2q_u8($v, vld1q_u8(&halves[0])),
                vqtbl2q_u8($v, vld1q_u8(&halves[1])),
            )
        }};
    }
    macro_rules! expand1a {
        ($f:expr, $slice:expr, $lim:expr, $idx:ident) => {{
            let f = $f;
            let c = f.wrapping_mul(ones);
            let idx = c.wrapping_sub(f) | ((f ^ ones) << 7);
            let __i = ($idx).min($lim);
            let a8: &[u8; 8] = $slice[__i..__i + 8].try_into().unwrap();
            $idx += (c >> 56) as usize;
            let v = vcombine_u8(vld1_u8(a8), z8);
            vget_lane_u64::<0>(vreinterpret_u64_u8(vqtbl1_u8(v, vcreate_u8(idx))))
        }};
    }

    while left >= 8 && d <= d_max_total && l_at + WIN32K <= lits.len() {
        let base = if SLIDE {
            if d <= d_lim_w {
                break;
            }
            (d - half).min(max_base)
        } else {
            0
        };
        let mut dr = d - base;
        if dr > d_lim_w {
            break;
        }
        let (hist, d_rest) = dst.split_at_mut(base);
        let d_win: &mut [u8; WIN] = (&mut d_rest[..WIN]).try_into().unwrap();
        let l_win: &[u8; WIN32K] = lits[l_at..l_at + WIN32K].try_into().unwrap();
        let mut lr = 0usize;

        let mut tw_cur = load64_c!(tok, tok_lim, ti);
        let mut lwn = expand1a!((tw_cur >> 1) & ones, ll, ll_lim, li);
        let mut swn = expand1a!(!tw_cur & ones, offc, offc_lim, oi);

        loop {
            let tw = tw_cur;
            let lw = lwn;
            let sw = swn;
            ti += 8;
            left -= 8;
            if left >= 8 {
                tw_cur = load64_c!(tok, tok_lim, ti);
                lwn = expand1a!((tw_cur >> 1) & ones, ll, ll_lim, li);
                swn = expand1a!(!tw_cur & ones, offc, offc_lim, oi);
            }

            let pb = (pos >> 3).min(raw_lim40);
            let rwin: &[u8; 40] = raw[pb..pb + 40].try_into().unwrap();
            let pos_base = pos & !7;
            let mut rpos = pos & 7;
            let mut rw: u64;

            macro_rules! raw_load {
                (0, $rw:ident, $rwin:ident, $rpos:ident) => {};
                (1, $rw:ident, $rwin:ident, $rpos:ident) => {
                    $rw = u64::from_le_bytes($rwin[0..8].try_into().unwrap()) >> $rpos;
                };
                (2, $rw:ident, $rwin:ident, $rpos:ident) => {
                    let roff = ($rpos >> 3) & 31;
                    $rw = u64::from_le_bytes($rwin[roff..roff + 8].try_into().unwrap())
                        >> ($rpos & 7);
                };
            }
            macro_rules! raw_shift {
                (0, $rw:ident, $nb:ident) => {};
                ($m:tt, $rw:ident, $nb:ident) => {
                    $rw >>= $nb;
                };
            }

            macro_rules! copy_far_esc {
                ($sr_abs:expr, $ml:expr) => {{
                    let mut off = 32usize;
                    while off < $ml {
                        let p = $sr_abs + off;
                        let di = (dr + off) & DMASK;
                        if p + 8 <= hist.len() {
                            let w = u64::from_le_bytes(hist[p..p + 8].try_into().unwrap());
                            d_win[di..di + 8].copy_from_slice(&w.to_le_bytes());
                            off += 8;
                        } else {
                            d_win[di] = if p < hist.len() {
                                hist[p]
                            } else {
                                d_win[(p - hist.len()) & DMASK]
                            };
                            off += 1;
                        }
                    }
                }};
            }

            macro_rules! run_op_z {
                ($ml_expr:expr, $len_expr:expr, $sym_expr:expr, $raw_mode:tt) => {{
                    let mut v = ld32_m!(l_win, lr, 0x7FFF);
                    if DELTA {
                        let r = if FLAT { last.max(MAX_LEN) } else { last };
                        let rv = if r > dr {
                            cold_hint();
                            if !SLIDE {
                                let rv0 = ld32_m!(d_win, 0, DMASK);
                                if !FLAT && dr < MAX_LEN {
                                    perm_m!(rv0, dr)
                                } else {
                                    rv0
                                }
                            } else {
                                let sr_abs = (base + dr).saturating_sub(r);
                                ld32_far_inline(t, hist, hist.len() - 32, d_win, sr_abs)
                            }
                        } else {
                            let rv0 = ld32_m!(d_win, dr - r, DMASK);
                            if !FLAT && r < MAX_LEN {
                                cold_hint();
                                perm_m!(rv0, r)
                            } else {
                                rv0
                            }
                        };
                        v = uint8x16x2_t(vaddq_u8(v.0, rv.0), vaddq_u8(v.1, rv.1));
                    }
                    st32_m!(d_win, dr, DMASK, v);

                    let mut len = $len_expr;
                    if !NO_ESC && len >= 33 {
                        cold_hint();
                        let e = usize::from(esc[gi.min(esc_lim)]);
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
                    raw_load!($raw_mode, rw, rwin, rpos);
                    let r_bits = u64::from((rw as u32) & (e as u32));
                    let nb = ((e >> 32) as u8) as usize;
                    raw_shift!($raw_mode, rw, nb);
                    rpos += nb;
                    let cand = (r_bits + (e >> 40)) as usize;
                    if cand != 0 {
                        last = cand;
                    }

                    let mut ml = $ml_expr;
                    if FLAT {
                        if last > dr {
                            cold_hint();
                            if !SLIDE {
                                let m = if NO_ESC { ml } else { ml.min(MAX_LEN) };
                                let sr = dr - last.max(m).min(dr);
                                st32_m!(d_win, dr, DMASK, ld32_m!(d_win, sr, DMASK));
                                if !NO_ESC && ml >= 33 {
                                    let e = usize::from(esc[gi.min(esc_lim)]);
                                    gi += 1;
                                    ml = 33 + e;
                                    st32_m!(d_win, dr + 32, DMASK, ld32_m!(d_win, sr + 32, DMASK));
                                    st32_m!(d_win, dr + 64, DMASK, ld32_m!(d_win, sr + 64, DMASK));
                                    let mut off = 96usize;
                                    while off < ml {
                                        st32_m!(
                                            d_win,
                                            dr + off,
                                            DMASK,
                                            ld32_m!(d_win, sr + off, DMASK)
                                        );
                                        st32_m!(
                                            d_win,
                                            dr + off + 32,
                                            DMASK,
                                            ld32_m!(d_win, sr + off + 32, DMASK)
                                        );
                                        off += 64;
                                    }
                                }
                            } else {
                                let sr_abs = (base + dr).saturating_sub(last);
                                st32_m!(
                                    d_win,
                                    dr,
                                    DMASK,
                                    ld32_far_inline(t, hist, hist.len() - 32, d_win, sr_abs)
                                );
                                if !NO_ESC && ml >= 33 {
                                    let e = usize::from(esc[gi.min(esc_lim)]);
                                    gi += 1;
                                    ml = 33 + e;
                                    copy_far_esc!(sr_abs, ml);
                                }
                            }
                        } else if last < ml {
                            cold_hint();
                            let m = if NO_ESC { ml } else { ml.min(MAX_LEN) };
                            let sr = dr - last.max(m).min(dr);
                            st32_m!(d_win, dr, DMASK, ld32_m!(d_win, sr, DMASK));
                            if !NO_ESC && ml >= 33 {
                                let e = usize::from(esc[gi.min(esc_lim)]);
                                gi += 1;
                                ml = 33 + e;
                                st32_m!(d_win, dr + 32, DMASK, ld32_m!(d_win, sr + 32, DMASK));
                                st32_m!(d_win, dr + 64, DMASK, ld32_m!(d_win, sr + 64, DMASK));
                                let mut off = 96usize;
                                while off < ml {
                                    st32_m!(
                                        d_win,
                                        dr + off,
                                        DMASK,
                                        ld32_m!(d_win, sr + off, DMASK)
                                    );
                                    st32_m!(
                                        d_win,
                                        dr + off + 32,
                                        DMASK,
                                        ld32_m!(d_win, sr + off + 32, DMASK)
                                    );
                                    off += 64;
                                }
                            }
                        } else {
                            let sr = dr - last;
                            st32_m!(d_win, dr, DMASK, ld32_m!(d_win, sr, DMASK));
                            if !NO_ESC && ml >= 33 {
                                cold_hint();
                                let e = usize::from(esc[gi.min(esc_lim)]);
                                gi += 1;
                                ml = 33 + e;
                                st32_m!(d_win, dr + 32, DMASK, ld32_m!(d_win, sr + 32, DMASK));
                                st32_m!(d_win, dr + 64, DMASK, ld32_m!(d_win, sr + 64, DMASK));
                                let mut off = 96usize;
                                while off < ml {
                                    st32_m!(
                                        d_win,
                                        dr + off,
                                        DMASK,
                                        ld32_m!(d_win, sr + off, DMASK)
                                    );
                                    st32_m!(
                                        d_win,
                                        dr + off + 32,
                                        DMASK,
                                        ld32_m!(d_win, sr + off + 32, DMASK)
                                    );
                                    off += 64;
                                }
                            }
                        }
                    } else if last > dr {
                        cold_hint();
                        if !SLIDE {
                            let mv = ld32_m!(d_win, 0, DMASK);
                            st32_m!(d_win, dr, DMASK, if dr < ml { perm_m!(mv, dr) } else { mv });
                            if !NO_ESC && ml >= 33 {
                                if dr < MAX_LEN {
                                    cur.err = 1;
                                }
                                let e = usize::from(esc[gi.min(esc_lim)]);
                                gi += 1;
                                ml = 33 + e;
                                st32_m!(d_win, dr + 32, DMASK, ld32_m!(d_win, 32, DMASK));
                                st32_m!(d_win, dr + 64, DMASK, ld32_m!(d_win, 64, DMASK));
                                let mut off = 96usize;
                                while off < ml {
                                    st32_m!(d_win, dr + off, DMASK, ld32_m!(d_win, off, DMASK));
                                    st32_m!(
                                        d_win,
                                        dr + off + 32,
                                        DMASK,
                                        ld32_m!(d_win, off + 32, DMASK)
                                    );
                                    off += 64;
                                }
                            }
                        } else {
                            // SLIDE => base >= 32 => dr >= HALF >= 32_768 => last > 32_768 >> MAX_LEN!
                            let sr_abs = (base + dr).saturating_sub(last);
                            st32_m!(
                                d_win,
                                dr,
                                DMASK,
                                ld32_far_inline(t, hist, hist.len() - 32, d_win, sr_abs)
                            );
                            if !NO_ESC && ml >= 33 {
                                let e = usize::from(esc[gi.min(esc_lim)]);
                                gi += 1;
                                ml = 33 + e;
                                copy_far_esc!(sr_abs, ml);
                            }
                        }
                    } else {
                        let sr = dr - last;
                        let mv = ld32_m!(d_win, sr, DMASK);
                        if last < ml {
                            cold_hint();
                            if NO_ESC || last < MAX_LEN {
                                st32_m!(d_win, dr, DMASK, perm_m!(mv, last));
                            } else {
                                st32_m!(d_win, dr, DMASK, mv);
                            }
                        } else {
                            st32_m!(d_win, dr, DMASK, mv);
                        }
                        if !NO_ESC && ml >= 33 {
                            cold_hint();
                            if last < MAX_LEN {
                                cur.err = 1;
                            }
                            let e = usize::from(esc[gi.min(esc_lim)]);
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
                    }
                    dr += ml;
                }};
            }

            macro_rules! step_z {
                ($k:literal, $rm:tt) => {
                    run_op_z!(
                        (((tw >> (8 * $k)) as u8) >> 2) as usize,
                        ((lw >> (8 * $k)) as u8) as usize,
                        ((sw >> (8 * $k)) as u8) as usize,
                        $rm
                    );
                };
            }
            step_z!(0, 1);
            step_z!(1, 0);
            step_z!(2, 2);
            step_z!(3, 0);
            step_z!(4, 2);
            step_z!(5, 0);
            step_z!(6, 2);
            step_z!(7, 0);

            pos = pos_base + rpos;

            if !(left >= 8 && dr <= d_lim_w && lr <= l_lim_w) {
                if left >= 8 {
                    // Undo the prefetched batch's ll/offc advances on rare window exit.
                    li -= ((tw_cur >> 1) & ones).count_ones() as usize;
                    oi -= (!tw_cur & ones).count_ones() as usize;
                }
                break;
            }
        }
        d = base + dr;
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
pub(super) fn exec_batch_neon<const DELTA: bool, const FLAT: bool, const NO_ESC: bool>(
    t: NeonToken,
    dst: &mut [u8],
    lits: &[u8],
    tok: &[u8],
    ll: &[u8],
    offc: &[u8],
    raw: &[u8],
    esc: &[u8],
    n: usize,
    pos0: usize,
    st: &mut [usize; 4],
) {
    if n == 0 || dst.len() < 64 || lits.len() < 64 || raw.len() < 8 {
        return;
    }
    let mut cur = NeonCursors {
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

    if dst.len() >= WIN1M {
        run_win_neon::<DELTA, FLAT, NO_ESC, false, WIN1M, 0xFFFFF>(
            t, dst, lits, tok, ll, offc, raw, esc, &mut cur,
        );
        if cur.left >= 8 && dst.len() >= WIN1M + 32 {
            run_win_neon::<DELTA, FLAT, NO_ESC, true, WIN1M, 0xFFFFF>(
                t, dst, lits, tok, ll, offc, raw, esc, &mut cur,
            );
        }
    } else if dst.len() >= WIN512K {
        run_win_neon::<DELTA, FLAT, NO_ESC, false, WIN512K, 0x7FFFF>(
            t, dst, lits, tok, ll, offc, raw, esc, &mut cur,
        );
        if cur.left >= 8 && dst.len() >= WIN512K + 32 {
            run_win_neon::<DELTA, FLAT, NO_ESC, true, WIN512K, 0x7FFFF>(
                t, dst, lits, tok, ll, offc, raw, esc, &mut cur,
            );
        }
    } else if dst.len() >= WIN256K {
        run_win_neon::<DELTA, FLAT, NO_ESC, false, WIN256K, 0x3FFFF>(
            t, dst, lits, tok, ll, offc, raw, esc, &mut cur,
        );
        if cur.left >= 8 && dst.len() >= WIN256K + 32 {
            run_win_neon::<DELTA, FLAT, NO_ESC, true, WIN256K, 0x3FFFF>(
                t, dst, lits, tok, ll, offc, raw, esc, &mut cur,
            );
        }
    } else if dst.len() >= WIN64K {
        run_win_neon::<DELTA, FLAT, NO_ESC, false, WIN64K, 0xFFFF>(
            t, dst, lits, tok, ll, offc, raw, esc, &mut cur,
        );
        if cur.left >= 8 && dst.len() >= WIN64K + 32 {
            run_win_neon::<DELTA, FLAT, NO_ESC, true, WIN64K, 0xFFFF>(
                t, dst, lits, tok, ll, offc, raw, esc, &mut cur,
            );
        }
    }

    // Remainder (last ~5 KB of a block, tiny <64 KB blocks, or stored-literal tail without WIN32K slack).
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
        let d_lim = dst.len() - 32;
        let l_lim = lits.len() - 32;
        let tok_lim = tok.len() - 8;
        let ll_lim = ll.len() - 8;
        let offc_lim = offc.len() - 8;
        let raw_lim = raw.len() - 8;
        let esc_lim = esc.len().saturating_sub(1);
        let ones = core::hint::black_box(0x0101_0101_0101_0101u64);
        let z8 = vdup_n_u8(0);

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
                let halves: &[[u8; 16]; 2] = bytemuck::cast_ref(b);
                uint8x16x2_t(vld1q_u8(&halves[0]), vld1q_u8(&halves[1]))
            }};
        }
        macro_rules! st32_c {
            ($slice:expr, $lim:expr, $idx:expr, $v:expr) => {{
                let __i = ($idx).min($lim);
                let __v = $v;
                let b: &mut [u8; 32] = (&mut $slice[__i..__i + 32]).try_into().unwrap();
                let halves: &mut [[u8; 16]; 2] = bytemuck::cast_mut(b);
                vst1q_u8(&mut halves[0], __v.0);
                vst1q_u8(&mut halves[1], __v.1);
            }};
        }
        macro_rules! perm_c {
            ($v:expr, $r:expr) => {{
                let row = &PERM_TAB_NEON.0[$r & 63];
                let halves: &[[u8; 16]; 2] = bytemuck::cast_ref(row);
                uint8x16x2_t(
                    vqtbl2q_u8($v, vld1q_u8(&halves[0])),
                    vqtbl2q_u8($v, vld1q_u8(&halves[1])),
                )
            }};
        }
        macro_rules! expand1a {
            ($f:expr, $slice:expr, $lim:expr, $idx:ident) => {{
                let f = $f;
                let c = f.wrapping_mul(ones);
                let idx = c.wrapping_sub(f) | ((f ^ ones) << 7);
                let __i = ($idx).min($lim);
                let a8: &[u8; 8] = $slice[__i..__i + 8].try_into().unwrap();
                $idx += (c >> 56) as usize;
                let v = vcombine_u8(vld1_u8(a8), z8);
                vget_lane_u64::<0>(vreinterpret_u64_u8(vqtbl1_u8(v, vcreate_u8(idx))))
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
                let mut v = ld32_c!(lits, l_lim, l_at);
                if DELTA {
                    let r = if FLAT {
                        last.max(MAX_LEN).min(d)
                    } else {
                        last.min(d)
                    };
                    let rv = ld32_c!(dst, d_lim, d - r);
                    let rv = if !FLAT && r < MAX_LEN {
                        cold_hint();
                        perm_c!(rv, r)
                    } else {
                        rv
                    };
                    v = uint8x16x2_t(vaddq_u8(v.0, rv.0), vaddq_u8(v.1, rv.1));
                }
                st32_c!(dst, d_lim, d, v);

                let mut len = (lw as u8) as usize;
                if !NO_ESC && len >= 33 {
                    cold_hint();
                    let e = usize::from(esc[gi.min(esc_lim)]);
                    gi += 1;
                    len = 33 + e;
                    st32_c!(dst, d_lim, d + 32, ld32_c!(lits, l_lim, l_at + 32));
                    st32_c!(dst, d_lim, d + 64, ld32_c!(lits, l_lim, l_at + 64));
                    let mut off = 96usize;
                    while off < len {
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
                d += len;
                l_at += len;

                let e = OFF_TAB_NEON[(sw as u8) as usize];
                let rw = load64_c!(raw, raw_lim, pos >> 3) >> (pos & 7);
                let r_bits = u64::from((rw as u32) & (e as u32));
                let nb = ((e >> 32) as u8) as usize;
                pos += nb;
                let cand = (r_bits + (e >> 40)) as usize;
                if cand != 0 {
                    last = cand;
                }

                let mut ml = ((tw as u8) >> 2) as usize;
                let r = if FLAT {
                    let m = if NO_ESC { ml } else { ml.min(MAX_LEN) };
                    last.max(m).min(d)
                } else {
                    last.min(d)
                };
                let src = d - r;
                let mv = ld32_c!(dst, d_lim, src);
                let mv = if !FLAT && (NO_ESC && r < ml || !NO_ESC && r < ml.min(MAX_LEN)) {
                    cold_hint();
                    perm_c!(mv, r)
                } else {
                    mv
                };
                st32_c!(dst, d_lim, d, mv);
                if !NO_ESC && ml >= 33 {
                    cold_hint();
                    if !FLAT && r < MAX_LEN {
                        cur.err = 1;
                    }
                    let e = usize::from(esc[gi.min(esc_lim)]);
                    gi += 1;
                    ml = 33 + e;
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
