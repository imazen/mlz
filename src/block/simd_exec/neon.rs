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
// archmage SIMD dispatch, fallible allocations, and DoS hardening.

use archmage::prelude::*;

use super::{OFF_TAB_NEON, PERM_TAB_NEON, cold_hint, load64};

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

#[attune(wrap, import_intrinsics)]
#[allow(clippy::too_many_arguments)]
pub(super) fn exec_batch_neon<const DELTA: bool, const FLAT: bool, const NO_ESC: bool>(
    _t: NeonToken,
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
    if n == 0 {
        return;
    }
    let mut d = st[0];
    let mut l_at = st[1];
    let mut last = st[2];
    let mut pos = pos0;
    let mut ti = 0usize;
    let mut li = 0usize;
    let mut oi = 0usize;
    let mut gi = 0usize;
    let mut left = n;

    let ones = core::hint::black_box(0x0101010101010101u64);
    let z8 = vdup_n_u8(0);

    macro_rules! ld32n {
        ($slice:expr, $idx:expr) => {{
            let b: &[u8; 32] = $slice[$idx..$idx + 32].try_into().unwrap();
            let halves: &[[u8; 16]; 2] = bytemuck::cast_ref(b);
            uint8x16x2_t(vld1q_u8(&halves[0]), vld1q_u8(&halves[1]))
        }};
    }
    macro_rules! st32n {
        ($slice:expr, $idx:expr, $v:expr) => {{
            let __v = $v;
            let b: &mut [u8; 32] = (&mut $slice[$idx..$idx + 32]).try_into().unwrap();
            let halves: &mut [[u8; 16]; 2] = bytemuck::cast_mut(b);
            vst1q_u8(&mut halves[0], __v.0);
            vst1q_u8(&mut halves[1], __v.1);
        }};
    }
    macro_rules! perm_neon {
        ($v:expr, $r:expr) => {{
            let row = &PERM_TAB_NEON.0[$r];
            let halves: &[[u8; 16]; 2] = bytemuck::cast_ref(row);
            uint8x16x2_t(
                vqtbl2q_u8($v, vld1q_u8(&halves[0])),
                vqtbl2q_u8($v, vld1q_u8(&halves[1])),
            )
        }};
    }
    macro_rules! expand1 {
        ($f:expr, $slice:expr, $idx:ident) => {{
            let f = $f;
            let c = f.wrapping_mul(ones);
            let idx = c.wrapping_sub(f) | ((f ^ ones) << 7);
            let a8: &[u8; 8] = $slice[$idx..$idx + 8].try_into().unwrap();
            $idx += (c >> 56) as usize;
            let v = vcombine_u8(vld1_u8(a8), z8);
            vget_lane_u64::<0>(vreinterpret_u64_u8(vqtbl1_u8(v, vcreate_u8(idx))))
        }};
    }
    macro_rules! run_op {
        ($ml_expr:expr, $len_expr:expr, $sym_expr:expr, $load_raw:expr, $rw:ident) => {{
            let mut v = ld32n!(lits, l_at);
            if DELTA {
                let rv = if FLAT {
                    let r = last.max(32).min(d);
                    ld32n!(dst, d - r)
                } else {
                    let r = last.min(d);
                    let rv = ld32n!(dst, d - r);
                    if r < 32 {
                        cold_hint();
                        perm_neon!(rv, r)
                    } else {
                        rv
                    }
                };
                v = uint8x16x2_t(vaddq_u8(v.0, rv.0), vaddq_u8(v.1, rv.1));
            }
            st32n!(dst, d, v);

            let mut len = $len_expr;
            if !NO_ESC && len >= 33 {
                cold_hint();
                let e = usize::from(esc[gi]);
                gi += 1;
                len = 33 + e;
                let mut off = 32usize;
                for _ in 0..((e + 32) >> 5) {
                    st32n!(dst, d + off, ld32n!(lits, l_at + off));
                    off += 32;
                }
            }
            d += len;
            l_at += len;

            let e = OFF_TAB_NEON[$sym_expr];
            if $load_raw {
                $rw = load64(raw, pos >> 3) >> (pos & 7);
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
                    last.max(ml.min(32)).min(d)
                } else if last > d {
                    cold_hint();
                    d
                } else {
                    last
                };
                src = d - r;
                st32n!(dst, d, ld32n!(dst, src));
            } else if last > d {
                cold_hint();
                src = 0;
                let mv = ld32n!(dst, 0);
                st32n!(dst, d, if d < ml { perm_neon!(mv, d) } else { mv });
            } else {
                src = d - last;
                if last < ml {
                    cold_hint();
                    st32n!(dst, d, perm_neon!(ld32n!(dst, src), last));
                } else {
                    st32n!(dst, d, ld32n!(dst, src));
                }
            }
            if !NO_ESC && ml >= 33 {
                cold_hint();
                if !FLAT && d - src < 32 {
                    st[3] = 1;
                }
                let e = usize::from(esc[gi]);
                gi += 1;
                ml = 33 + e;
                let mut off = 32usize;
                for _ in 0..((e + 32) >> 5) {
                    st32n!(dst, d + off, ld32n!(dst, src + off));
                    off += 32;
                }
            }
            d += ml;
        }};
    }

    let mut rw = 0u64;
    let mut t_next = load64(tok, ti);
    let mut lwn = expand1!((t_next >> 1) & ones, ll, li);
    let mut swn = expand1!(!t_next & ones, offc, oi);

    while left >= 8 {
        let tw = t_next;
        let (lw, sw) = (lwn, swn);
        ti += 8;
        left -= 8;
        if left != 0 {
            t_next = load64(tok, ti);
            lwn = expand1!((t_next >> 1) & ones, ll, li);
            swn = expand1!(!t_next & ones, offc, oi);
        }
        macro_rules! step {
            ($k:literal, $ld:literal) => {
                run_op!(
                    (((tw >> (8 * $k)) as u8) >> 2) as usize,
                    ((lw >> (8 * $k)) as u8) as usize,
                    ((sw >> (8 * $k)) as u8) as usize,
                    $ld,
                    rw
                );
            };
        }
        step!(0, true);
        step!(1, false);
        step!(2, true);
        step!(3, false);
        step!(4, true);
        step!(5, false);
        step!(6, true);
        step!(7, false);
    }

    if left != 0 {
        let (mut tw, mut lw, mut sw) = (t_next, lwn, swn);
        while left != 0 {
            run_op!(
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

    st[0] = d;
    st[1] = l_at;
    st[2] = last;
}
