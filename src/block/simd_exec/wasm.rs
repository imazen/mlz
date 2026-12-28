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

// ============================================================================
// Pure-safe WASM128 (Wasm128Token) Batched 8-op Executor + Stream Stats
// ============================================================================

#[attune(wasm128, import_intrinsics)]
fn hsum_u32x4(_t: Wasm128Token, v: v128) -> usize {
    (u32x4_extract_lane::<0>(v)
        + u32x4_extract_lane::<1>(v)
        + u32x4_extract_lane::<2>(v)
        + u32x4_extract_lane::<3>(v)) as usize
}

#[attune(wasm128, import_intrinsics)]
fn hsum_u8x16(t: Wasm128Token, v: v128) -> usize {
    hsum_u32x4(
        t,
        u32x4_extadd_pairwise_u16x8(u16x8_extadd_pairwise_u8x16(v)),
    )
}

#[attune(wrap, import_intrinsics)]
pub(super) fn tok_stats_wasm(t: Wasm128Token, b: &[u8]) -> (usize, usize, usize, usize, bool) {
    let (c1, c2, c33) = (u8x16_splat(1), u8x16_splat(2), u8x16_splat(33));
    let mut mx = u8x16_splat(0);
    let mut tot_out = u32x4_splat(0);
    let (mut lit, mut rep, mut esc) = (0usize, 0usize, 0usize);

    for run in b.chunks(16 * 126) {
        let mut acc_out = u16x8_splat(0);
        let (mut fl_l, mut fl_r, mut fl_e) = (u8x16_splat(0), u8x16_splat(0), u8x16_splat(0));
        for c in run.as_chunks::<16>().0 {
            let v = v128_load(c);
            mx = u8x16_max(v, mx);
            let ml = u8x16_shr(v, 2);
            acc_out = i16x8_add(acc_out, u16x8_extadd_pairwise_u8x16(ml));
            fl_l = i8x16_add(fl_l, v128_and(v, c2));
            fl_r = i8x16_add(fl_r, v128_and(v, c1));
            fl_e = i8x16_add(fl_e, v128_and(u8x16_eq(ml, c33), c1));
        }
        tot_out = i32x4_add(tot_out, u32x4_extadd_pairwise_u16x8(acc_out));
        lit += hsum_u8x16(t, fl_l);
        rep += hsum_u8x16(t, fl_r);
        esc += hsum_u8x16(t, fl_e);
    }
    (
        hsum_u32x4(t, tot_out),
        lit >> 1,
        rep,
        esc,
        !v128_any_true(u8x16_gt(mx, u8x16_splat(135))),
    )
}

#[attune(wrap, import_intrinsics)]
pub(super) fn ll_stats_wasm(t: Wasm128Token, b: &[u8]) -> (usize, usize, bool) {
    let (c1, c33) = (u8x16_splat(1), u8x16_splat(33));
    let mut mx = u8x16_splat(0);
    let mut tot = u32x4_splat(0);
    let mut esc = 0usize;

    for run in b.chunks(16 * 126) {
        let mut acc = u16x8_splat(0);
        let mut fl = u8x16_splat(0);
        for c in run.as_chunks::<16>().0 {
            let v = v128_load(c);
            mx = u8x16_max(i8x16_sub(v, c1), mx);
            acc = i16x8_add(acc, u16x8_extadd_pairwise_u8x16(v));
            fl = i8x16_add(fl, v128_and(u8x16_eq(v, c33), c1));
        }
        tot = i32x4_add(tot, u32x4_extadd_pairwise_u16x8(acc));
        esc += hsum_u8x16(t, fl);
    }
    (
        hsum_u32x4(t, tot),
        esc,
        !v128_any_true(u8x16_gt(mx, u8x16_splat(32))),
    )
}

#[attune(wrap, import_intrinsics)]
pub(super) fn off_stats_wasm(t: Wasm128Token, b: &[u8]) -> (usize, bool) {
    let c1 = u8x16_splat(1);
    let mut mx = u8x16_splat(0);
    let mut tot = u32x4_splat(0);

    for run in b.chunks(16 * 126) {
        let mut acc = u16x8_splat(0);
        for c in run.as_chunks::<16>().0 {
            let v = v128_load(c);
            mx = u8x16_max(i8x16_sub(v, c1), mx);
            acc = i16x8_add(
                acc,
                u16x8_extadd_pairwise_u8x16(u8x16_max(u8x16_shr(v, 3), c1)),
            );
        }
        tot = i32x4_add(tot, u32x4_extadd_pairwise_u16x8(acc));
    }
    (
        hsum_u32x4(t, tot) - b.len(),
        !v128_any_true(u8x16_gt(mx, u8x16_splat(174))),
    )
}

#[attune(wrap, import_intrinsics, inline(never))]
#[allow(clippy::too_many_arguments)]
pub(super) fn exec_batch_wasm<const DELTA: bool>(
    _t: Wasm128Token,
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
    let s16 = u8x16_splat(16);

    macro_rules! ld32w {
        ($slice:expr, $idx:expr) => {{
            let b: &[u8; 32] = $slice[$idx..$idx + 32].try_into().unwrap();
            let halves: &[[u8; 16]; 2] = bytemuck::cast_ref(b);
            (v128_load(&halves[0]), v128_load(&halves[1]))
        }};
    }
    macro_rules! st32w {
        ($slice:expr, $idx:expr, $v:expr) => {{
            let __v = $v;
            let b: &mut [u8; 32] = (&mut $slice[$idx..$idx + 32]).try_into().unwrap();
            let halves: &mut [[u8; 16]; 2] = bytemuck::cast_mut(b);
            v128_store(&mut halves[0], __v.0);
            v128_store(&mut halves[1], __v.1);
        }};
    }
    macro_rules! perm_wasm {
        ($v:expr, $r:expr) => {{
            let __v = $v;
            let row = &PERM_TAB_NEON.0[$r];
            let halves: &[[u8; 16]; 2] = bytemuck::cast_ref(row);
            let m0 = v128_load(&halves[0]);
            let m1 = v128_load(&halves[1]);
            (
                v128_or(
                    u8x16_swizzle(__v.0, m0),
                    u8x16_swizzle(__v.1, i8x16_sub(m0, s16)),
                ),
                v128_or(
                    u8x16_swizzle(__v.0, m1),
                    u8x16_swizzle(__v.1, i8x16_sub(m1, s16)),
                ),
            )
        }};
    }
    macro_rules! expand1w {
        ($f:expr, $slice:expr, $idx:ident) => {{
            let f = $f;
            let c = f.wrapping_mul(ones);
            let idx = c.wrapping_sub(f) | ((f ^ ones) << 7);
            let v = u64x2(load64($slice, $idx), 0);
            $idx += (c >> 56) as usize;
            u64x2_extract_lane::<0>(u8x16_swizzle(v, u64x2(idx, 0)))
        }};
    }

    let mut rw = 0u64;
    let mut t_next = load64(tok, ti);
    let mut lwn = expand1w!((t_next >> 1) & ones, ll, li);
    let mut swn = expand1w!(!t_next & ones, offc, oi);

    while left != 0 {
        let mut tw = t_next;
        let (mut lw, mut sw) = (lwn, swn);
        let batch = left.min(8);
        ti += batch;
        left -= batch;
        if left != 0 {
            t_next = load64(tok, ti);
            lwn = expand1w!((t_next >> 1) & ones, ll, li);
            swn = expand1w!(!t_next & ones, offc, oi);
        }
        for k in 0..batch {
            let mut v = ld32w!(lits, l_at);
            if DELTA {
                let rv = if flat {
                    let r = last.max(32).min(d);
                    ld32w!(dst, d - r)
                } else {
                    let r = last.min(d);
                    let rv = ld32w!(dst, d - r);
                    if r < 32 {
                        cold_hint();
                        perm_wasm!(rv, r)
                    } else {
                        rv
                    }
                };
                v = (i8x16_add(v.0, rv.0), i8x16_add(v.1, rv.1));
            }
            st32w!(dst, d, v);

            let mut len = (lw as u8) as usize;
            if len >= 33 {
                cold_hint();
                let e = usize::from(esc[gi]);
                gi += 1;
                len = 33 + e;
                let mut off = 32usize;
                for _ in 0..((e + 32) >> 5) {
                    st32w!(dst, d + off, ld32w!(lits, l_at + off));
                    off += 32;
                }
            }
            d += len;
            l_at += len;

            let e = OFF_TAB_NEON[(sw as u8) as usize];
            if (k & 1) == 0 {
                rw = load64(raw, pos >> 3) >> (pos & 7);
            }
            let r_bits = u64::from((rw as u32) & (e as u32));
            let nb = ((e >> 32) as u8) as usize;
            rw >>= nb;
            pos += nb;
            let cand = (r_bits + (e >> 40)) as usize;
            if cand != 0 {
                last = cand;
            }

            let mut ml = ((tw as u8) >> 2) as usize;
            let src: usize;
            if flat {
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
                st32w!(dst, d, ld32w!(dst, src));
            } else if last > d {
                cold_hint();
                src = 0;
                let mv = ld32w!(dst, 0);
                st32w!(dst, d, if d < ml { perm_wasm!(mv, d) } else { mv });
            } else {
                src = d - last;
                if last < ml {
                    cold_hint();
                    st32w!(dst, d, perm_wasm!(ld32w!(dst, src), last));
                } else {
                    st32w!(dst, d, ld32w!(dst, src));
                }
            }
            if ml >= 33 {
                cold_hint();
                if !flat && d - src < 32 {
                    st[3] = 1;
                }
                let e = usize::from(esc[gi]);
                gi += 1;
                ml = 33 + e;
                let mut off = 32usize;
                for _ in 0..((e + 32) >> 5) {
                    st32w!(dst, d + off, ld32w!(dst, src + off));
                    off += 32;
                }
            }
            d += ml;
            tw >>= 8;
            lw >>= 8;
            sw >>= 8;
        }
    }

    st[0] = d;
    st[1] = l_at;
    st[2] = last;
}
