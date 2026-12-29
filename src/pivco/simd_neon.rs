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
// archmage SIMD dispatch, fallible allocations, DoS hardening, zero-panic outlined NEON
// kernels (`WIN16_LEN = 65536 + 80` single-window 64B merge, specialized `vert_unpack_d`,
// 32B `merge_cc_neon`, fast `d == 4` and `< 16` natural unpack, stack-free `tail_store`).

// Pure-safe (`#![forbid(unsafe_code)]`) AArch64 NEON PivCo decode kernels via `archmage`.
//
// Derived from MinIO's Apache-2.0 `minlz::pivco::kernel::neon` / Marcin Zukowski's
// Apache-2.0 PivCo-Huffman NEON primitives, adapted to strictly disjoint ping-pong slices
// with zero raw pointers.

use archmage::prelude::*;

use super::decode::{ExecBufs, MergeShuf};
use super::scalar::{select_out, select_src_out};
use super::{ARENA_SLACK, OP_CC, OP_COPY, OP_CV, OP_NAT, OP_V128, OP_V512, OP_VV, Op};

#[repr(align(16))]
struct AlignedNatTabs([[[u8; 16]; 4]; 8]);

static NAT_UNPACK_TAB: AlignedNatTabs = AlignedNatTabs(nat_unpack_tabs());
const BIT_WEIGHTS: [u8; 16] = [1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128];
const CC_SEL0: [u8; 16] = [0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1];
const CC_SEL1: [u8; 16] = [2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3];

const WIN16_LEN: usize = 65536 + 80;

/// Lazily initializes the 8 KiB NEON merge shuffle table inside `pivco::Decoder`
/// so zero static `.rodata` bytes are embedded in linked binaries.
#[inline(never)]
pub(crate) fn init_merge_shuf(t: &mut MergeShuf) {
    for i in 0..256usize {
        let mut pop = 0u8;
        for j in 0..8usize {
            if (i >> j) & 1 != 0 {
                t[0][i][j] = pop;
                t[1][i][j + 8] = pop.wrapping_neg();
                pop += 1;
            } else {
                let v = pop.wrapping_sub(16).wrapping_sub(j as u8);
                t[0][i][j] = v;
                t[1][i][j + 8] = 8u8.wrapping_sub(v);
            }
        }
        t[0][i][8..16].fill(pop);
    }
}

const fn nat_unpack_tabs() -> [[[u8; 16]; 4]; 8] {
    let mut t = [[[0u8; 16]; 4]; 8];
    let mut d = 2;
    while d <= 7 {
        let mut k = 0;
        while k < 16 {
            let (b, s) = (k * d / 8, k * d % 8);
            (t[d][k / 8][k % 8 * 2], t[d][k / 8][k % 8 * 2 + 1]) = (b as u8, b as u8 + 1);
            t[d][2][k % 8 * 2] = (s as u8).wrapping_neg();
            t[d][3][k] = (1 << d) - 1;
            k += 1;
        }
        d += 1;
    }
    t
}

#[attune(wrap, import_intrinsics)]
pub(crate) fn exec_neon(
    t: NeonToken,
    ops: &[Op],
    bufs: &mut ExecBufs<'_>,
    shuf: &MergeShuf,
) -> Result<(), usize> {
    for (i, op) in ops.iter().enumerate() {
        if !exec_op(t, bufs, op, shuf) {
            return Err(i);
        }
    }
    Ok(())
}

#[attune(neon, import_intrinsics)]
#[inline(always)]
fn exec_op(t: NeonToken, bufs: &mut ExecBufs<'_>, op: &Op, shuf: &MergeShuf) -> bool {
    let (k, d, bm_off, out_off) = (
        op.k as usize,
        usize::from(op.d),
        op.bm as usize,
        op.out as usize,
    );
    match op.kind {
        OP_VV | OP_CV => {
            let vv = op.kind == OP_VV;
            let Some(bm) = bufs.input.get(bm_off..bm_off + k.div_ceil(8)) else {
                return false;
            };
            let Some((src_buf, out_buf)) = select_src_out(bufs, op.src_bank, op.out_bank) else {
                return false;
            };
            let alen = src_buf.len().saturating_sub(ARENA_SLACK);
            let (lo, ro) = (op.l as usize, op.r as usize);
            if (vv && lo + WIN16_LEN > src_buf.len())
                || ro + WIN16_LEN > src_buf.len()
                || (vv && lo + k > alen)
                || ro + k > alen
                || out_off + k > out_buf.len()
            {
                return false;
            }
            let out = &mut out_buf[out_off..out_off + k];
            let r: &[u8; WIN16_LEN] = src_buf[ro..ro + WIN16_LEN].try_into().unwrap();
            if vv {
                let l: &[u8; WIN16_LEN] = src_buf[lo..lo + WIN16_LEN].try_into().unwrap();
                merge_neon::<true>(t, shuf, out, bm, l, r, 0, op.kr)
            } else {
                merge_neon::<false>(t, shuf, out, bm, r, r, op.p, op.kr)
            }
        }
        OP_CC => {
            let Some(bm) = bufs.input.get(bm_off..bm_off + k.div_ceil(8)) else {
                return false;
            };
            let Some(out_buf) = select_out(bufs, op.out_bank) else {
                return false;
            };
            let Some(out) = out_buf.get_mut(out_off..out_off + k) else {
                return false;
            };
            merge_cc_neon(t, out, bm, op.p, op.q);
            true
        }
        OP_V512 | OP_V128 => {
            let wide = op.kind == OP_V512;
            let blk = if wide { 512 } else { 128 };
            if !(2..=7).contains(&d) || !k.is_multiple_of(blk) {
                return false;
            }
            let Some(region) = bufs.input.get(bm_off..bm_off + k * d / 8) else {
                return false;
            };
            let p = usize::from(op.p);
            let need_lut = if d == 7 { 128 } else { 64 };
            let Some(lut) = bufs.r2s.get(p..p + need_lut) else {
                return false;
            };
            let Some(out_buf) = select_out(bufs, op.out_bank) else {
                return false;
            };
            let Some(out) = out_buf.get_mut(out_off..out_off + k) else {
                return false;
            };
            vert_unpack_neon(t, out, region, d, wide, lut);
            true
        }
        OP_NAT => {
            if !(2..=8).contains(&d) {
                return false;
            }
            let need = (k * d).div_ceil(8);
            if bm_off + need > bufs.input.len() {
                return false;
            }
            let region = &bufs.input[bm_off..];
            let p = usize::from(op.p);
            let need_lut = (1usize << d).max(64);
            let Some(lut) = bufs.r2s.get(p..p + need_lut) else {
                return false;
            };
            let Some(out_buf) = select_out(bufs, op.out_bank) else {
                return false;
            };
            let Some(out) = out_buf.get_mut(out_off..out_off + k) else {
                return false;
            };
            nat_unpack_neon(t, out, region, d, lut);
            true
        }
        OP_COPY => {
            if d != 8 {
                return false;
            }
            let Some(region) = bufs.input.get(bm_off..bm_off + k) else {
                return false;
            };
            let Some(out_buf) = select_out(bufs, op.out_bank) else {
                return false;
            };
            let Some(out) = out_buf.get_mut(out_off..out_off + k) else {
                return false;
            };
            out.copy_from_slice(region);
            true
        }
        _ => false,
    }
}

#[attune(neon, import_intrinsics)]
#[inline(always)]
fn ld16_win(_t: NeonToken, s: &[u8; WIN16_LEN], off: usize) -> uint8x16_t {
    let i = off & 0xFFFF;
    let a: &[u8; 16] = s[i..i + 16].try_into().unwrap();
    vld1q_u8(a)
}

#[attune(neon, import_intrinsics)]
#[inline(always)]
fn merge_idx(_t: NeonToken, shuf: &MergeShuf, m: u64) -> uint8x16_t {
    let t0 = &shuf[0][(m & 0xFF) as usize];
    let t1 = &shuf[1][((m >> 8) & 0xFF) as usize];
    vsubq_u8(vld1q_u8(t0), vld1q_u8(t1))
}

#[inline(always)]
fn tail_bits(bm: &[u8], n: usize) -> u64 {
    let b0 = bm[0];
    let b1 = bm[usize::from(n > 8)];
    (u64::from(b0) | (u64::from(b1) << 8)) & ((1u64 << n) - 1)
}

/// Stores the `1..=15` low bytes of `v` into `dst` without a stack buffer or `memcpy`.
#[attune(neon, import_intrinsics)]
#[inline(always)]
fn tail_store(_t: NeonToken, mut dst: &mut [u8], v: uint8x16_t) {
    let n = dst.len();
    debug_assert!((1..=15).contains(&n));
    let u = vreinterpretq_u64_u8(v);
    let mut w = vgetq_lane_u64::<0>(u);
    if n & 8 != 0 {
        let (head, tail) = dst.split_at_mut(8);
        head.copy_from_slice(&w.to_le_bytes());
        dst = tail;
        w = vgetq_lane_u64::<1>(u);
    }
    if n & 4 != 0 {
        let (head, tail) = dst.split_at_mut(4);
        head.copy_from_slice(&(w as u32).to_le_bytes());
        dst = tail;
        w >>= 32;
    }
    if n & 2 != 0 {
        let (head, tail) = dst.split_at_mut(2);
        head.copy_from_slice(&(w as u16).to_le_bytes());
        dst = tail;
        w >>= 16;
    }
    if n & 1 != 0 {
        dst[0] = w as u8;
    }
}

#[attune(neon, import_intrinsics)]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn merge_neon<const VV: bool>(
    t: NeonToken,
    shuf: &MergeShuf,
    out: &mut [u8],
    bm: &[u8],
    l: &[u8; WIN16_LEN],
    r: &[u8; WIN16_LEN],
    p: u8,
    kr: u32,
) -> bool {
    let pv = vdupq_n_u8(p);
    let v240 = vdupq_n_u8(240);
    let mut nl = 0usize;
    let mut nr = 0usize;

    // 64-byte unrolled merge with ONE fixed 80-byte window per child per 64 B:
    // masks `& 0xFFFF` once per 64 B (not 4x), preloads chunk 0 before `vcnt+mul`,
    // and keeps every chunk offset in `0..=63` (`+ 16 <= 79 < 80`, zero panics).
    let (out64, out_rest) = out.as_chunks_mut::<64>();
    let (bm_main64, bm_rest) = bm.split_at(out64.len() * 8);
    let (bm8, _) = bm_main64.as_chunks::<8>();
    for (o, b) in out64.iter_mut().zip(bm8) {
        let rb = nr & 0xFFFF;
        let lb = nl & 0xFFFF;
        let rwin: &[u8; 80] = r[rb..rb + 80].try_into().unwrap();
        let lwin: &[u8; 80] = l[lb..lb + 80].try_into().unwrap();

        let r0 = vld1q_u8(<&[u8; 16]>::try_from(&rwin[0..16]).unwrap());
        let l0 = if VV {
            vld1q_u8(<&[u8; 16]>::try_from(&lwin[0..16]).unwrap())
        } else {
            pv
        };

        let m = u64::from_le_bytes(*b);
        let pc = vget_lane_u64::<0>(vreinterpret_u64_u8(vcnt_u8(vcreate_u8(m))))
            .wrapping_mul(0x0101_0101_0101_0101);

        let i0 = merge_idx(t, shuf, m);
        let x0 = if VV {
            vqtbl1q_u8(l0, vsubq_u8(v240, i0))
        } else {
            pv
        };
        vst1q_u8(
            <&mut [u8; 16]>::try_from(&mut o[0..16]).unwrap(),
            vqtbx1q_u8(x0, r0, i0),
        );

        let c1 = usize::from((pc >> 8) as u8) & 63;
        let i1 = merge_idx(t, shuf, m >> 16);
        let r1 = vld1q_u8(<&[u8; 16]>::try_from(&rwin[c1..c1 + 16]).unwrap());
        let x1 = if VV {
            let l1_off = 16usize.wrapping_sub(c1) & 63;
            let l1 = vld1q_u8(<&[u8; 16]>::try_from(&lwin[l1_off..l1_off + 16]).unwrap());
            vqtbl1q_u8(l1, vsubq_u8(v240, i1))
        } else {
            pv
        };
        vst1q_u8(
            <&mut [u8; 16]>::try_from(&mut o[16..32]).unwrap(),
            vqtbx1q_u8(x1, r1, i1),
        );

        let c2 = usize::from((pc >> 24) as u8) & 63;
        let i2 = merge_idx(t, shuf, m >> 32);
        let r2 = vld1q_u8(<&[u8; 16]>::try_from(&rwin[c2..c2 + 16]).unwrap());
        let x2 = if VV {
            let l2_off = 32usize.wrapping_sub(c2) & 63;
            let l2 = vld1q_u8(<&[u8; 16]>::try_from(&lwin[l2_off..l2_off + 16]).unwrap());
            vqtbl1q_u8(l2, vsubq_u8(v240, i2))
        } else {
            pv
        };
        vst1q_u8(
            <&mut [u8; 16]>::try_from(&mut o[32..48]).unwrap(),
            vqtbx1q_u8(x2, r2, i2),
        );

        let c3 = usize::from((pc >> 40) as u8) & 63;
        let i3 = merge_idx(t, shuf, m >> 48);
        let r3 = vld1q_u8(<&[u8; 16]>::try_from(&rwin[c3..c3 + 16]).unwrap());
        let x3 = if VV {
            let l3_off = 48usize.wrapping_sub(c3) & 63;
            let l3 = vld1q_u8(<&[u8; 16]>::try_from(&lwin[l3_off..l3_off + 16]).unwrap());
            vqtbl1q_u8(l3, vsubq_u8(v240, i3))
        } else {
            pv
        };
        vst1q_u8(
            <&mut [u8; 16]>::try_from(&mut o[48..64]).unwrap(),
            vqtbx1q_u8(x3, r3, i3),
        );

        let tot = (pc >> 56) as usize;
        nr += tot;
        nl += 64 - tot;
    }

    let (out16, out_tail) = out_rest.as_chunks_mut::<16>();
    let (bm_main16, bm_tail) = bm_rest.split_at(out16.len() * 2);
    let (bm2, _) = bm_main16.as_chunks::<2>();
    for (o, b) in out16.iter_mut().zip(bm2) {
        let m = u64::from(u16::from_le_bytes(*b));
        let idx = merge_idx(t, shuf, m);
        let x = if VV {
            vqtbl1q_u8(ld16_win(t, l, nl), vsubq_u8(v240, idx))
        } else {
            pv
        };
        vst1q_u8(o, vqtbx1q_u8(x, ld16_win(t, r, nr), idx));
        let pc = m.count_ones() as usize;
        nr += pc;
        nl += 16 - pc;
    }

    let rem = out_tail.len();
    let mut tail_v = vdupq_n_u8(0);
    if rem != 0 {
        let m = tail_bits(bm_tail, rem);
        let idx = merge_idx(t, shuf, m);
        let x = if VV {
            vqtbl1q_u8(ld16_win(t, l, nl), vsubq_u8(v240, idx))
        } else {
            pv
        };
        tail_v = vqtbx1q_u8(x, ld16_win(t, r, nr), idx);
        nr += m.count_ones() as usize;
    }
    if nr != kr as usize {
        return false;
    }
    if rem != 0 {
        tail_store(t, out_tail, tail_v);
    }
    true
}

#[attune(neon, import_intrinsics)]
#[inline(never)]
fn merge_cc_neon(t: NeonToken, out: &mut [u8], bm: &[u8], p: u8, q: u8) {
    let pv = vdupq_n_u8(p);
    let qv = vdupq_n_u8(q);
    let w = vld1q_u8(&BIT_WEIGHTS);
    let sel0 = vld1q_u8(&CC_SEL0);
    let sel1 = vld1q_u8(&CC_SEL1);

    let (out32, out_rest) = out.as_chunks_mut::<32>();
    let (bm_main32, bm_rest) = bm.split_at(out32.len() * 4);
    let (bm4, _) = bm_main32.as_chunks::<4>();
    for (o, b) in out32.iter_mut().zip(bm4) {
        let m = u32::from_le_bytes(*b);
        let mv = vreinterpretq_u8_u32(vdupq_n_u32(m));
        let x0 = vqtbl1q_u8(mv, sel0);
        let x1 = vqtbl1q_u8(mv, sel1);
        vst1q_u8(
            <&mut [u8; 16]>::try_from(&mut o[0..16]).unwrap(),
            vbslq_u8(vtstq_u8(x0, w), qv, pv),
        );
        vst1q_u8(
            <&mut [u8; 16]>::try_from(&mut o[16..32]).unwrap(),
            vbslq_u8(vtstq_u8(x1, w), qv, pv),
        );
    }

    let (out16, out_tail) = out_rest.as_chunks_mut::<16>();
    let (bm_main16, bm_tail) = bm_rest.split_at(out16.len() * 2);
    let (bm2, _) = bm_main16.as_chunks::<2>();
    for (o, b) in out16.iter_mut().zip(bm2) {
        let m = u16::from_le_bytes(*b);
        let x = vqtbl1q_u8(vreinterpretq_u8_u16(vdupq_n_u16(m)), sel0);
        vst1q_u8(o, vbslq_u8(vtstq_u8(x, w), qv, pv));
    }
    let rem = out_tail.len();
    if rem != 0 {
        let m = tail_bits(bm_tail, rem) as u16;
        let x = vqtbl1q_u8(vreinterpretq_u8_u16(vdupq_n_u16(m)), sel0);
        tail_store(t, out_tail, vbslq_u8(vtstq_u8(x, w), qv, pv));
    }
}

#[attune(neon, import_intrinsics)]
#[inline(always)]
fn load_luts<const D: usize>(_t: NeonToken, lut: &[u8]) -> (uint8x16x4_t, uint8x16x4_t) {
    let lo_arr: &[[u8; 16]; 4] = lut[0..64].as_chunks::<16>().0.try_into().unwrap();
    let lo = vld1q_u8_x4(lo_arr);
    let hi = if D == 7 {
        let hi_arr: &[[u8; 16]; 4] = lut[64..128].as_chunks::<16>().0.try_into().unwrap();
        vld1q_u8_x4(hi_arr)
    } else {
        lo
    };
    (lo, hi)
}

#[attune(neon, import_intrinsics)]
#[inline(always)]
fn lut_map<const D: usize>(
    _t: NeonToken,
    x: uint8x16_t,
    lo: uint8x16x4_t,
    hi: uint8x16x4_t,
) -> uint8x16_t {
    match D {
        0..=4 => vqtbl1q_u8(lo.0, x),
        5 => vqtbl2q_u8(uint8x16x2_t(lo.0, lo.1), x),
        6 => vqtbl4q_u8(lo, x),
        _ => vorrq_u8(
            vqtbl4q_u8(hi, vsubq_u8(x, vdupq_n_u8(64))),
            vqtbl4q_u8(lo, x),
        ),
    }
}

macro_rules! low {
    ($a:expr, $m:expr) => {
        vandq_u8($a, $m)
    };
}
macro_rules! mid {
    ($r:literal, $a:expr, $m:expr) => {
        vandq_u8(vshrq_n_u8::<$r>($a), $m)
    };
}
macro_rules! top {
    ($r:literal, $a:expr) => {
        vshrq_n_u8::<$r>($a)
    };
}
macro_rules! cross {
    ($r:literal, $a:expr, $b:expr, $m:expr) => {
        vandq_u8(vsliq_n_u8::<{ 8 - $r }>(vshrq_n_u8::<$r>($a), $b), $m)
    };
}

/// Zero-panic specialized vertical unpacker (`QN = 4` for V512, `QN = 1` for V128;
/// `OB = 8 * QN`, `SB = D * QN`). Fixed `as_chunks::<OB>()` / `as_chunks::<SB>()`
/// prove every `sb[j * QN + q]` and `ob[s * QN + q]` index statically at compile time.
#[attune(neon, import_intrinsics)]
#[inline(never)]
fn vu_loop_d<const D: usize, const QN: usize, const OB: usize, const SB: usize>(
    t: NeonToken,
    out: &mut [u8],
    src: &[u8],
    lut: &[u8],
) {
    let (lo, hi) = load_luts::<D>(t, lut);
    let m = vdupq_n_u8(((1u32 << D) - 1) as u8);
    let (out16, _) = out.as_chunks_mut::<16>();
    let (src16, _) = src.as_chunks::<16>();
    let (out_blks, _) = out16.as_chunks_mut::<OB>();
    let (src_blks, _) = src16.as_chunks::<SB>();

    for (ob, sb) in out_blks.iter_mut().zip(src_blks.iter()) {
        for q in 0..QN {
            let rows = match D {
                2 => {
                    let c0 = vld1q_u8(&sb[q]);
                    let c1 = vld1q_u8(&sb[QN + q]);
                    [
                        low!(c0, m),
                        mid!(2, c0, m),
                        mid!(4, c0, m),
                        top!(6, c0),
                        low!(c1, m),
                        mid!(2, c1, m),
                        mid!(4, c1, m),
                        top!(6, c1),
                    ]
                }
                3 => {
                    let c0 = vld1q_u8(&sb[q]);
                    let c1 = vld1q_u8(&sb[QN + q]);
                    let c2 = vld1q_u8(&sb[2 * QN + q]);
                    [
                        low!(c0, m),
                        mid!(3, c0, m),
                        cross!(6, c0, c1, m),
                        mid!(1, c1, m),
                        mid!(4, c1, m),
                        cross!(7, c1, c2, m),
                        mid!(2, c2, m),
                        top!(5, c2),
                    ]
                }
                4 => {
                    let c0 = vld1q_u8(&sb[q]);
                    let c1 = vld1q_u8(&sb[QN + q]);
                    let c2 = vld1q_u8(&sb[2 * QN + q]);
                    let c3 = vld1q_u8(&sb[3 * QN + q]);
                    [
                        low!(c0, m),
                        top!(4, c0),
                        low!(c1, m),
                        top!(4, c1),
                        low!(c2, m),
                        top!(4, c2),
                        low!(c3, m),
                        top!(4, c3),
                    ]
                }
                5 => {
                    let c0 = vld1q_u8(&sb[q]);
                    let c1 = vld1q_u8(&sb[QN + q]);
                    let c2 = vld1q_u8(&sb[2 * QN + q]);
                    let c3 = vld1q_u8(&sb[3 * QN + q]);
                    let c4 = vld1q_u8(&sb[4 * QN + q]);
                    [
                        low!(c0, m),
                        cross!(5, c0, c1, m),
                        mid!(2, c1, m),
                        cross!(7, c1, c2, m),
                        cross!(4, c2, c3, m),
                        mid!(1, c3, m),
                        cross!(6, c3, c4, m),
                        top!(3, c4),
                    ]
                }
                6 => {
                    let c0 = vld1q_u8(&sb[q]);
                    let c1 = vld1q_u8(&sb[QN + q]);
                    let c2 = vld1q_u8(&sb[2 * QN + q]);
                    let c3 = vld1q_u8(&sb[3 * QN + q]);
                    let c4 = vld1q_u8(&sb[4 * QN + q]);
                    let c5 = vld1q_u8(&sb[5 * QN + q]);
                    [
                        low!(c0, m),
                        cross!(6, c0, c1, m),
                        cross!(4, c1, c2, m),
                        top!(2, c2),
                        low!(c3, m),
                        cross!(6, c3, c4, m),
                        cross!(4, c4, c5, m),
                        top!(2, c5),
                    ]
                }
                _ => {
                    let c0 = vld1q_u8(&sb[q]);
                    let c1 = vld1q_u8(&sb[QN + q]);
                    let c2 = vld1q_u8(&sb[2 * QN + q]);
                    let c3 = vld1q_u8(&sb[3 * QN + q]);
                    let c4 = vld1q_u8(&sb[4 * QN + q]);
                    let c5 = vld1q_u8(&sb[5 * QN + q]);
                    let c6 = vld1q_u8(&sb[6 * QN + q]);
                    [
                        low!(c0, m),
                        cross!(7, c0, c1, m),
                        cross!(6, c1, c2, m),
                        cross!(5, c2, c3, m),
                        cross!(4, c3, c4, m),
                        cross!(3, c4, c5, m),
                        cross!(2, c5, c6, m),
                        top!(1, c6),
                    ]
                }
            };
            vst1q_u8(&mut ob[q], lut_map::<D>(t, rows[0], lo, hi));
            vst1q_u8(&mut ob[QN + q], lut_map::<D>(t, rows[1], lo, hi));
            vst1q_u8(&mut ob[2 * QN + q], lut_map::<D>(t, rows[2], lo, hi));
            vst1q_u8(&mut ob[3 * QN + q], lut_map::<D>(t, rows[3], lo, hi));
            vst1q_u8(&mut ob[4 * QN + q], lut_map::<D>(t, rows[4], lo, hi));
            vst1q_u8(&mut ob[5 * QN + q], lut_map::<D>(t, rows[5], lo, hi));
            vst1q_u8(&mut ob[6 * QN + q], lut_map::<D>(t, rows[6], lo, hi));
            vst1q_u8(&mut ob[7 * QN + q], lut_map::<D>(t, rows[7], lo, hi));
        }
    }
}

#[attune(neon, import_intrinsics)]
#[inline(always)]
fn vert_unpack_neon(t: NeonToken, out: &mut [u8], src: &[u8], d: usize, wide: bool, lut: &[u8]) {
    match (d, wide) {
        (2, true) => vu_loop_d::<2, 4, 32, 8>(t, out, src, lut),
        (3, true) => vu_loop_d::<3, 4, 32, 12>(t, out, src, lut),
        (4, true) => vu_loop_d::<4, 4, 32, 16>(t, out, src, lut),
        (5, true) => vu_loop_d::<5, 4, 32, 20>(t, out, src, lut),
        (6, true) => vu_loop_d::<6, 4, 32, 24>(t, out, src, lut),
        (7, true) => vu_loop_d::<7, 4, 32, 28>(t, out, src, lut),
        (2, false) => vu_loop_d::<2, 1, 8, 2>(t, out, src, lut),
        (3, false) => vu_loop_d::<3, 1, 8, 3>(t, out, src, lut),
        (4, false) => vu_loop_d::<4, 1, 8, 4>(t, out, src, lut),
        (5, false) => vu_loop_d::<5, 1, 8, 5>(t, out, src, lut),
        (6, false) => vu_loop_d::<6, 1, 8, 6>(t, out, src, lut),
        (7, false) => vu_loop_d::<7, 1, 8, 7>(t, out, src, lut),
        _ => {}
    }
}

#[inline(always)]
fn load_le_upto7(s: &[u8]) -> u64 {
    let mut w = 0u64;
    let mut sh = 0u32;
    let mut i = 0usize;
    let len = s.len().min(7);
    if len & 4 != 0 {
        w = u64::from(u32::from_le_bytes(s[0..4].try_into().unwrap()));
        i = 4;
        sh = 32;
    }
    if len & 2 != 0 {
        w |= u64::from(u16::from_le_bytes(s[i..i + 2].try_into().unwrap())) << sh;
        i += 2;
        sh += 16;
    }
    if len & 1 != 0 {
        w |= u64::from(s[i]) << sh;
    }
    w
}

/// Fast natural-layout scalar tail for `< 16` symbols (zero NEON setup).
#[inline(never)]
fn nat_unpack_tail(out: &mut [u8], src: &[u8], du: usize, lut: &[u8]) {
    let mask = (1usize << du) - 1;
    let mut o = 0usize;
    let mut s = 0usize;
    let n = out.len();
    if n >= 8 {
        let mut x = if s + 8 <= src.len() {
            u64::from_le_bytes(src[s..s + 8].try_into().unwrap())
        } else {
            load_le_upto7(&src[s..])
        };
        for dst in &mut out[..8] {
            *dst = lut[(x as usize) & mask];
            x >>= du;
        }
        o = 8;
        s = du;
    }
    if o < n {
        let mut x = if s + 8 <= src.len() {
            u64::from_le_bytes(src[s..s + 8].try_into().unwrap())
        } else {
            load_le_upto7(&src[s..])
        };
        for dst in &mut out[o..] {
            *dst = lut[(x as usize) & mask];
            x >>= du;
        }
    }
}

#[attune(neon, import_intrinsics)]
#[inline(always)]
fn nat_unpack_neon(t: NeonToken, out: &mut [u8], src: &[u8], d: usize, lut: &[u8]) {
    if !(2..=7).contains(&d) {
        for (o, &c) in out.iter_mut().zip(src) {
            *o = lut[usize::from(c)];
        }
        return;
    }
    if out.len() < 16 {
        nat_unpack_tail(out, src, d, lut);
        return;
    }
    match d {
        2 => nat_loop::<2>(t, out, src, lut),
        3 => nat_loop::<3>(t, out, src, lut),
        4 => nat_loop_d4(t, out, src, lut),
        5 => nat_loop::<5>(t, out, src, lut),
        6 => nat_loop::<6>(t, out, src, lut),
        7 => nat_loop::<7>(t, out, src, lut),
        _ => {}
    }
}

/// Fast nibble unpacker for `d == 4` (2 codes per byte -> `vzip1`/`vzip2` + `vqtbl1q_u8`).
#[attune(neon, import_intrinsics)]
#[inline(never)]
fn nat_loop_d4(_t: NeonToken, out: &mut [u8], src: &[u8], lut: &[u8]) {
    let t0 = vld1q_u8(<&[u8; 16]>::try_from(&lut[0..16]).unwrap());
    let m0f = vdup_n_u8(0x0f);
    let (out16, out_tail) = out.as_chunks_mut::<16>();
    let (src8, _) = src.as_chunks::<8>();
    for (o, s) in out16.iter_mut().zip(src8) {
        let raw = vld1_u8(s);
        let lo = vand_u8(raw, m0f);
        let hi = vshr_n_u8::<4>(raw);
        let code = vcombine_u8(vzip1_u8(lo, hi), vzip2_u8(lo, hi));
        vst1q_u8(o, vqtbl1q_u8(t0, code));
    }
    if !out_tail.is_empty() {
        nat_unpack_tail(out_tail, &src[out16.len() * 8..], 4, lut);
    }
}

#[attune(neon, import_intrinsics)]
#[inline(never)]
fn nat_loop<const D: usize>(t: NeonToken, out: &mut [u8], src: &[u8], lut: &[u8]) {
    let tab = &NAT_UNPACK_TAB.0[D];
    let g0 = vld1q_u8(&tab[0]);
    let g1 = vld1q_u8(&tab[1]);
    let sh = vreinterpretq_s16_u8(vld1q_u8(&tab[2]));
    let mask = vld1q_u8(&tab[3]);
    let (lo, hi) = load_luts::<D>(t, lut);

    let (out16, out_tail) = out.as_chunks_mut::<16>();
    let w = if D <= 4 { 8 } else { 16 };
    let stride = 2 * D;
    let max_full = if src.len() >= w {
        ((src.len() - w) / stride + 1).min(out16.len())
    } else {
        0
    };
    let mut s = 0usize;
    let z8 = vdup_n_u8(0);
    for o in &mut out16[..max_full] {
        let v = if D <= 4 {
            let a8: &[u8; 8] = src[s..s + 8].try_into().unwrap();
            vcombine_u8(vld1_u8(a8), z8)
        } else {
            let a16: &[u8; 16] = src[s..s + 16].try_into().unwrap();
            vld1q_u8(a16)
        };
        let a = vshlq_u16(vreinterpretq_u16_u8(vqtbl1q_u8(v, g0)), sh);
        let b = vshlq_u16(vreinterpretq_u16_u8(vqtbl1q_u8(v, g1)), sh);
        let x = vuzp1q_u8(vreinterpretq_u8_u16(a), vreinterpretq_u8_u16(b));
        vst1q_u8(o, lut_map::<D>(t, vandq_u8(x, mask), lo, hi));
        s += stride;
    }

    let rem_full = out16.len() - max_full;
    if rem_full != 0 || !out_tail.is_empty() {
        let done_out = max_full * 16;
        let rem_slice = &mut out[done_out..];
        let mut o_off = 0usize;
        while rem_slice.len() - o_off >= 16 {
            nat_unpack_tail(&mut rem_slice[o_off..o_off + 16], &src[s..], D, lut);
            o_off += 16;
            s += stride;
        }
        if o_off < rem_slice.len() {
            nat_unpack_tail(&mut rem_slice[o_off..], &src[s..], D, lut);
        }
    }
}
