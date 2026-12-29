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
// Modifications by Imazen: Pure safe-Rust (`#![forbid(unsafe_code)]`), outlined register-only
// 8-op batched AArch64 NEON executor with zero-bounds-check `WIN64K`/`WIN512K`/`WIN1M`
// windows, zero-panic clamped continuation loop with `WIN32K` literal window, per-8-op SWAR
// escape-free fast path, and `vld1q_u8_x2`/`vst1q_u8_x2` paired 32-byte transfers.

use archmage::prelude::*;

use super::{MAX_LEN, OFF_TAB_NEON, PERM_TAB_NEON, cold_hint};

// ============================================================================
// Pure-safe AArch64 NEON (NeonToken) Register-Only 8-op Batched Executor + Stats
// ============================================================================

const WIN32K: usize = 32768 + 64;
const WIN64K: usize = 65536 + 64;
const WIN256K: usize = 262_144 + 64;
const WIN512K: usize = 524_288 + 64;
const WIN1M: usize = 1_048_576 + 64;

#[attune(wrap, import_intrinsics)]
pub(super) fn tok_stats_neon(_t: NeonToken, b: &[u8]) -> (usize, usize, usize, usize, bool) {
    let (c1, c2, c33) = (vdupq_n_u8(1), vdupq_n_u8(2), vdupq_n_u8(33));
    let mut mx = vdupq_n_u8(0);
    let mut tot_out = vdupq_n_u32(0);
    let (mut lit, mut rep, mut esc) = (0usize, 0usize, 0usize);

    for run in b.chunks(16 * 126) {
        let mut acc_out = vdupq_n_u16(0);
        let (mut fl_l, mut fl_r, mut fl_e) = (vdupq_n_u8(0), vdupq_n_u8(0), vdupq_n_u8(0));
        for c in run.as_chunks::<16>().0 {
            let v = vld1q_u8(c);
            mx = vmaxq_u8(v, mx);
            let ml = vshrq_n_u8::<2>(v);
            acc_out = vpadalq_u8(acc_out, ml);
            fl_l = vaddq_u8(fl_l, vandq_u8(v, c2));
            fl_r = vaddq_u8(fl_r, vandq_u8(v, c1));
            fl_e = vaddq_u8(fl_e, vandq_u8(vceqq_u8(ml, c33), c1));
        }
        tot_out = vpadalq_u16(tot_out, acc_out);
        lit += usize::from(vaddlvq_u8(fl_l));
        rep += usize::from(vaddlvq_u8(fl_r));
        esc += usize::from(vaddlvq_u8(fl_e));
    }
    (
        vaddlvq_u32(tot_out) as usize,
        lit >> 1,
        rep,
        esc,
        vmaxvq_u8(mx) <= 135,
    )
}

#[attune(wrap, import_intrinsics)]
pub(super) fn ll_stats_neon(_t: NeonToken, b: &[u8]) -> (usize, usize, bool) {
    let (c1, c33) = (vdupq_n_u8(1), vdupq_n_u8(33));
    let mut mx = vdupq_n_u8(0);
    let mut tot = vdupq_n_u32(0);
    let mut esc = 0usize;

    for run in b.chunks(16 * 126) {
        let mut acc = vdupq_n_u16(0);
        let mut fl = vdupq_n_u8(0);
        for c in run.as_chunks::<16>().0 {
            let v = vld1q_u8(c);
            mx = vmaxq_u8(vsubq_u8(v, c1), mx);
            acc = vpadalq_u8(acc, v);
            fl = vaddq_u8(fl, vandq_u8(vceqq_u8(v, c33), c1));
        }
        tot = vpadalq_u16(tot, acc);
        esc += usize::from(vaddlvq_u8(fl));
    }
    (vaddlvq_u32(tot) as usize, esc, vmaxvq_u8(mx) <= 32)
}

#[attune(wrap, import_intrinsics)]
pub(super) fn off_stats_neon(_t: NeonToken, b: &[u8]) -> (usize, bool) {
    let c1 = vdupq_n_u8(1);
    let mut mx = vdupq_n_u8(0);
    let mut tot = vdupq_n_u32(0);

    for run in b.chunks(16 * 126) {
        let mut acc = vdupq_n_u16(0);
        for c in run.as_chunks::<16>().0 {
            let v = vld1q_u8(c);
            mx = vmaxq_u8(vsubq_u8(v, c1), mx);
            acc = vpadalq_u8(acc, vmaxq_u8(vshrq_n_u8::<3>(v), c1));
        }
        tot = vpadalq_u16(tot, acc);
    }
    (vaddlvq_u32(tot) as usize - b.len(), vmaxvq_u8(mx) <= 174)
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

/// Outlined zero-bounds-check `b == 0` fixed-window 8-op NEON loop (`WIN64K` / `WIN512K` / `WIN1M`).
#[attune(neon, import_intrinsics)]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn run_win_neon<
    const DELTA: bool,
    const FLAT: bool,
    const NO_ESC: bool,
    const WIN: usize,
    const DMASK: usize,
>(
    _t: NeonToken,
    dst: &mut [u8],
    lits: &[u8],
    tok: &[u8],
    ll: &[u8],
    offc: &[u8],
    raw: &[u8],
    esc: &[u8],
    cur: &mut NeonCursors,
) {
    if dst.len() < WIN || raw.len() < 8 {
        return;
    }
    let tok_lim = tok.len().saturating_sub(8);
    let ll_lim = ll.len().saturating_sub(8);
    let offc_lim = offc.len().saturating_sub(8);
    let raw_lim = raw.len() - 8;
    let esc_lim = esc.len().saturating_sub(1);
    let ones = core::hint::black_box(0x0101010101010101u64);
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
                let mut v = ld32_m!(l_win, lr, 0x7FFF);
                if DELTA {
                    let r = if FLAT {
                        last.max(MAX_LEN).min(dr)
                    } else {
                        last.min(dr)
                    };
                    let rv = ld32_m!(d_win, dr - r, DMASK);
                    let rv = if !FLAT && r < MAX_LEN {
                        cold_hint();
                        perm_m!(rv, r)
                    } else {
                        rv
                    };
                    v = uint8x16x2_t(vaddq_u8(v.0, rv.0), vaddq_u8(v.1, rv.1));
                }
                st32_m!(d_win, dr, DMASK, v);

                let mut len = $len_expr;
                if !$no_esc_op && len >= 33 {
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
                if FLAT {
                    let r = if last < ml {
                        cold_hint();
                        last.max(ml.min(MAX_LEN)).min(dr)
                    } else if last > dr {
                        cold_hint();
                        dr
                    } else {
                        last
                    };
                    sr = dr - r;
                    st32_m!(d_win, dr, DMASK, ld32_m!(d_win, sr, DMASK));
                } else if last > dr {
                    cold_hint();
                    sr = 0;
                    let mv = ld32_m!(d_win, 0, DMASK);
                    st32_m!(d_win, dr, DMASK, if dr < ml { perm_m!(mv, dr) } else { mv });
                } else {
                    sr = dr - last;
                    if last < ml {
                        cold_hint();
                        let mv = ld32_m!(d_win, sr, DMASK);
                        st32_m!(d_win, dr, DMASK, perm_m!(mv, last));
                    } else {
                        st32_m!(d_win, dr, DMASK, ld32_m!(d_win, sr, DMASK));
                    }
                }
                if !$no_esc_op && ml >= 33 {
                    cold_hint();
                    if !FLAT && dr - sr < MAX_LEN {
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
            if NO_ESC
                || (((tw & (tw << 5)) | lw.wrapping_add(0x5f5f_5f5f_5f5f_5f5f))
                    & 0x8080_8080_8080_8080)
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

/// Outlined zero-panic-check clamped 8-op NEON loop for `d > WIN` (`twain_100k`/`geo_pb`
/// 64K..118K, `twain_4m` 1M..4M, `stream_8m` 1M..2M). Uses `WIN32K` literal window (`& 0x7FFF`)
/// and `d1.saturating_sub(last)` to eliminate slice bounds checks and the `last > d` branch.
#[attune(neon, import_intrinsics)]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn run_clamp_neon<const DELTA: bool, const FLAT: bool, const NO_ESC: bool>(
    _t: NeonToken,
    dst: &mut [u8],
    lits: &[u8],
    tok: &[u8],
    ll: &[u8],
    offc: &[u8],
    raw: &[u8],
    esc: &[u8],
    cur: &mut NeonCursors,
) {
    if dst.len() < 96 || raw.len() < 8 {
        return;
    }
    let d_lim = dst.len() - 64;
    let tok_lim = tok.len().saturating_sub(8);
    let ll_lim = ll.len().saturating_sub(8);
    let offc_lim = offc.len().saturating_sub(8);
    let raw_lim = raw.len() - 8;
    let esc_lim = esc.len().saturating_sub(1);
    let ones = core::hint::black_box(0x0101010101010101u64);
    let z8 = vdup_n_u8(0);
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
            let halves: &[[u8; 16]; 2] = bytemuck::cast_ref(b);
            uint8x16x2_t(vld1q_u8(&halves[0]), vld1q_u8(&halves[1]))
        }};
    }
    macro_rules! ld32_d {
        ($idx:expr) => {{
            let __i = ($idx).min(d_lim);
            let b: &[u8; 32] = dst[__i..__i + 32].try_into().unwrap();
            let halves: &[[u8; 16]; 2] = bytemuck::cast_ref(b);
            uint8x16x2_t(vld1q_u8(&halves[0]), vld1q_u8(&halves[1]))
        }};
    }
    macro_rules! st32_d {
        ($idx:expr, $v:expr) => {{
            let __i = ($idx).min(d_lim);
            let __v = $v;
            let b: &mut [u8; 32] = (&mut dst[__i..__i + 32]).try_into().unwrap();
            let halves: &mut [[u8; 16]; 2] = bytemuck::cast_mut(b);
            vst1q_u8(&mut halves[0], __v.0);
            vst1q_u8(&mut halves[1], __v.1);
        }};
    }
    macro_rules! perm_d {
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

    while left >= 8 && d >= 33 && l_at + WIN32K <= lits.len() {
        let l_win: &[u8; WIN32K] = lits[l_at..l_at + WIN32K].try_into().unwrap();
        let mut lr = 0usize;
        let mut rw = 0u64;

        let mut t_next = load64_c!(tok, tok_lim, ti);
        let mut lwn = expand1a!((t_next >> 1) & ones, ll, ll_lim, li);
        let mut swn = expand1a!(!t_next & ones, offc, offc_lim, oi);

        macro_rules! run_op_cl {
            ($no_esc_op:expr, $ml_expr:expr, $len_expr:expr, $sym_expr:expr, $load_raw:expr) => {{
                let mut v = ld32_l!(l_win, lr);
                let d0 = d.min(d_lim);
                if DELTA {
                    let r = if FLAT { last.max(MAX_LEN) } else { last };
                    let rs = d0.saturating_sub(r);
                    let eff = d0 - rs;
                    let rv = {
                        let b: &[u8; 32] = dst[rs..rs + 32].try_into().unwrap();
                        let h: &[[u8; 16]; 2] = bytemuck::cast_ref(b);
                        uint8x16x2_t(vld1q_u8(&h[0]), vld1q_u8(&h[1]))
                    };
                    let rv = if !FLAT && eff < MAX_LEN {
                        cold_hint();
                        perm_d!(rv, eff)
                    } else {
                        rv
                    };
                    v = uint8x16x2_t(vaddq_u8(v.0, rv.0), vaddq_u8(v.1, rv.1));
                }
                {
                    let b: &mut [u8; 32] = (&mut dst[d0..d0 + 32]).try_into().unwrap();
                    let h: &mut [[u8; 16]; 2] = bytemuck::cast_mut(b);
                    vst1q_u8(&mut h[0], v.0);
                    vst1q_u8(&mut h[1], v.1);
                }

                let mut len = $len_expr;
                if !$no_esc_op && len >= 33 {
                    cold_hint();
                    let e = usize::from(esc[gi.min(esc_lim)]);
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
                let src = if FLAT {
                    let r = if last < ml {
                        cold_hint();
                        last.max(ml.min(MAX_LEN))
                    } else {
                        last
                    };
                    d1.saturating_sub(r)
                } else {
                    d1.saturating_sub(last)
                };
                let mv = {
                    let b: &[u8; 32] = dst[src..src + 32].try_into().unwrap();
                    let h: &[[u8; 16]; 2] = bytemuck::cast_ref(b);
                    uint8x16x2_t(vld1q_u8(&h[0]), vld1q_u8(&h[1]))
                };
                let mv = if !FLAT && last < ml {
                    cold_hint();
                    perm_d!(mv, last)
                } else {
                    mv
                };
                {
                    let b: &mut [u8; 32] = (&mut dst[d1..d1 + 32]).try_into().unwrap();
                    let h: &mut [[u8; 16]; 2] = bytemuck::cast_mut(b);
                    vst1q_u8(&mut h[0], mv.0);
                    vst1q_u8(&mut h[1], mv.1);
                }
                if !$no_esc_op && ml >= 33 {
                    cold_hint();
                    if !FLAT && d1 - src < MAX_LEN {
                        cur.err = 1;
                    }
                    let e = usize::from(esc[gi.min(esc_lim)]);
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
            if NO_ESC
                || (((tw & (tw << 5)) | lw.wrapping_add(0x5f5f_5f5f_5f5f_5f5f))
                    & 0x8080_8080_8080_8080)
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
        run_win_neon::<DELTA, FLAT, NO_ESC, WIN1M, 0xFFFFF>(
            t, dst, lits, tok, ll, offc, raw, esc, &mut cur,
        );
    } else if dst.len() >= WIN512K {
        run_win_neon::<DELTA, FLAT, NO_ESC, WIN512K, 0x7FFFF>(
            t, dst, lits, tok, ll, offc, raw, esc, &mut cur,
        );
    } else if dst.len() >= WIN256K {
        run_win_neon::<DELTA, FLAT, NO_ESC, WIN256K, 0x3FFFF>(
            t, dst, lits, tok, ll, offc, raw, esc, &mut cur,
        );
    } else if dst.len() >= WIN64K {
        run_win_neon::<DELTA, FLAT, NO_ESC, WIN64K, 0xFFFF>(
            t, dst, lits, tok, ll, offc, raw, esc, &mut cur,
        );
    }

    if cur.left >= 8 && cur.d >= 33 && dst.len() >= 96 && cur.l_at + WIN32K <= lits.len() {
        run_clamp_neon::<DELTA, FLAT, NO_ESC>(t, dst, lits, tok, ll, offc, raw, esc, &mut cur);
    }

    // Remainder (<8 ops, <96 B dst, or stored-literal tail without WIN32K slack).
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
        let esc_lim = esc.len().saturating_sub(1);
        let ones = core::hint::black_box(0x0101010101010101u64);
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
        macro_rules! run_op_rem {
            ($ml_expr:expr, $len_expr:expr, $sym_expr:expr, $load_raw:expr, $rw:ident) => {{
                let mut v = ld32_c!(lits, l_lim, l_at);
                if DELTA {
                    let rv = if FLAT {
                        let r = last.max(MAX_LEN).min(d);
                        ld32_c!(dst, d_lim, d - r)
                    } else {
                        let r = last.min(d);
                        let rv = ld32_c!(dst, d_lim, d - r);
                        if r < MAX_LEN {
                            cold_hint();
                            perm_c!(rv, r)
                        } else {
                            rv
                        }
                    };
                    v = uint8x16x2_t(vaddq_u8(v.0, rv.0), vaddq_u8(v.1, rv.1));
                }
                st32_c!(dst, d_lim, d, v);

                let mut len = $len_expr;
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

                let e = OFF_TAB_NEON[$sym_expr];
                if $load_raw {
                    $rw = load64_c!(raw, raw_lim, pos >> 3) >> (pos & 7);
                }
                let r_bits = u64::from(($rw as u32) & (e as u32));
                let nb = ((e >> 32) as u8) as usize;
                $rw >>= nb;
                pos += nb;
                let cand = (r_bits + (e >> 40)) as usize;
                if cand != 0 {
                    last = cand;
                }

                let mut ml = $ml_expr;
                let src: usize;
                if FLAT {
                    let r = if last < ml {
                        cold_hint();
                        last.max(ml.min(MAX_LEN)).min(d)
                    } else if last > d {
                        cold_hint();
                        d
                    } else {
                        last
                    };
                    src = d - r;
                    st32_c!(dst, d_lim, d, ld32_c!(dst, d_lim, src));
                } else if last > d {
                    cold_hint();
                    src = 0;
                    let mv = ld32_c!(dst, d_lim, 0);
                    st32_c!(dst, d_lim, d, if d < ml { perm_c!(mv, d) } else { mv });
                } else {
                    src = d - last;
                    if last < ml {
                        cold_hint();
                        let mv = ld32_c!(dst, d_lim, src);
                        st32_c!(dst, d_lim, d, perm_c!(mv, last));
                    } else {
                        st32_c!(dst, d_lim, d, ld32_c!(dst, d_lim, src));
                    }
                }
                if !NO_ESC && ml >= 33 {
                    cold_hint();
                    if !FLAT && d - src < MAX_LEN {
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
            }};
        }

        let mut rw = 0u64;
        let mut t_next = load64_c!(tok, tok_lim, ti);
        let mut lwn = expand1a!((t_next >> 1) & ones, ll, ll_lim, li);
        let mut swn = expand1a!(!t_next & ones, offc, offc_lim, oi);

        while left >= 8 {
            let tw = t_next;
            let (lw, sw) = (lwn, swn);
            ti += 8;
            left -= 8;
            if left != 0 {
                t_next = load64_c!(tok, tok_lim, ti);
                lwn = expand1a!((t_next >> 1) & ones, ll, ll_lim, li);
                swn = expand1a!(!t_next & ones, offc, offc_lim, oi);
            }
            macro_rules! step_r {
                ($k:literal, $ld:literal) => {
                    run_op_rem!(
                        (((tw >> (8 * $k)) as u8) >> 2) as usize,
                        ((lw >> (8 * $k)) as u8) as usize,
                        ((sw >> (8 * $k)) as u8) as usize,
                        $ld,
                        rw
                    );
                };
            }
            step_r!(0, true);
            step_r!(1, false);
            step_r!(2, true);
            step_r!(3, false);
            step_r!(4, true);
            step_r!(5, false);
            step_r!(6, true);
            step_r!(7, false);
        }

        if left != 0 {
            let (mut tw, mut lw, mut sw) = (t_next, lwn, swn);
            while left != 0 {
                run_op_rem!(
                    ((tw as u8) >> 2) as usize,
                    (lw as u8) as usize,
                    (sw as u8) as usize,
                    true,
                    rw
                );
                tw >>= 8;
                lw >>= 8;
                sw >>= 8;
                left -= 1;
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
