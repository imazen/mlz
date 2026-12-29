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
// archmage SIMD dispatch, fallible allocations, DoS hardening, and zero-panic fixed-window
// NEON partition/pack kernels.

// Pure-safe (`#![forbid(unsafe_code)]`) AArch64 NEON PivCo encode kernels.
//
// Derived from MinIO's Apache-2.0 `minlz::pivco::kernel::neon` / Marcin Zukowski's
// Apache-2.0 PivCo-Huffman NEON primitives, adapted to zero-panic fixed-window slices and
// zero raw pointers.

use archmage::prelude::*;

use super::vert_split;

#[repr(align(16))]
struct AlignedP16A([[u8; 16]; 256]);
#[repr(align(16))]
struct AlignedP16B([[u8; 32]; 256]);
#[repr(align(16))]
struct AlignedCtab([[[u8; 8]; 256]; 2]);
#[repr(align(16))]
struct AlignedNatPack([[[u8; 16]; 5]; 8]);

/// P16_A[m0] with P16_B[m1][pc0..] compacts the left ranks of 16 lanes forward
/// and the right ranks backward, as upstream's NEON partition tables.
static P16_A: AlignedP16A = AlignedP16A(p16_tabs().0);
static P16_B: AlignedP16B = AlignedP16B(p16_tabs().1);
/// CTAB[0/1][m] compacts right ranks of the low/high eight lanes forward.
static CTAB: AlignedCtab = AlignedCtab(ctabs());
/// Natural-pack compacting table and per-level variable shift counts.
static NAT_PACK_TAB: AlignedNatPack = AlignedNatPack(nat_pack_tabs());

const BIT_WEIGHTS: [u8; 16] = [1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128];

const fn p16_tabs() -> ([[u8; 16]; 256], [[u8; 32]; 256]) {
    let (mut a, mut b) = ([[0u8; 16]; 256], [[0u8; 32]; 256]);
    let mut m = 0;
    while m < 256 {
        let (mut la, mut ra, mut lb, mut rb) = (0usize, 15usize, 8usize, 15usize);
        let mut k = 0;
        while k < 8 {
            if (m >> k) & 1 != 0 {
                a[m][ra] = k as u8;
                b[m][rb] = 8 + k as u8;
                ra -= 1;
                rb -= 1;
            } else {
                a[m][la] = k as u8;
                b[m][lb] = 8 + k as u8;
                la += 1;
                lb += 1;
            }
            k += 1;
        }
        m += 1;
    }
    (a, b)
}

const fn ctabs() -> [[[u8; 8]; 256]; 2] {
    let mut t = [[[0u8; 8]; 256]; 2];
    let mut m = 0;
    while m < 256 {
        let mut q = 0usize;
        let mut k = 0;
        while k < 8 {
            if (m >> k) & 1 != 0 {
                t[0][m][q] = k as u8;
                t[1][m][q] = 8 + k as u8;
                q += 1;
            }
            k += 1;
        }
        while q < 8 {
            t[0][m][q] = 0xff;
            t[1][m][q] = 0xff;
            q += 1;
        }
        m += 1;
    }
    t
}

const fn nat_pack_tabs() -> [[[u8; 16]; 5]; 8] {
    let mut t = [[[0u8; 16]; 5]; 8];
    let mut d = 2;
    while d <= 7 {
        let (s, sr) = ((8 - d) as u8, (4 * (d & 1)) as u8);
        let b0 = (32 - 4 * d - sr as usize) / 8;
        t[d][0] = [0xff; 16];
        let mut i = 0;
        while i < d {
            t[d][0][i] = (b0 + i) as u8;
            t[d][0][d + i] = (8 + b0 + i) as u8;
            i += 1;
        }
        let mut i = 0;
        while i < 16 {
            t[d][1][i] = s;
            t[d][1][i + 2] = s;
            t[d][2][i] = s;
            t[d][2][i + 2] = s.wrapping_neg();
            i += 4;
        }
        let mut i = 0;
        while i < 16 {
            t[d][3][i] = 2 * s;
            t[d][3][i + 4] = (2 * s).wrapping_neg();
            t[d][4][i] = sr.wrapping_neg();
            i += 8;
        }
        d += 1;
    }
    t
}

#[attune(neon, import_intrinsics)]
#[inline(always)]
fn ld8(_t: NeonToken, s: &[u8], off: usize) -> uint8x8_t {
    vld1_u8(s[off..off + 8].try_into().unwrap())
}

#[attune(neon, import_intrinsics)]
#[inline(always)]
fn st8(_t: NeonToken, s: &mut [u8], off: usize, v: uint8x8_t) {
    vst1_u8((&mut s[off..off + 8]).try_into().unwrap(), v);
}

/// Sets `ranks[i] = s2r[src[i]]` and returns the largest rank written.
#[attune(wrap, import_intrinsics)]
pub(crate) fn gather_neon(t: NeonToken, ranks: &mut [u8], src: &[u8], s2r: &[u8; 256]) -> u8 {
    if src.len() == super::MAX_BLOCK_SIZE {
        gather_neon_impl::<{ super::MAX_BLOCK_SIZE }>(t, ranks, src, s2r)
    } else {
        gather_neon_impl::<0>(t, ranks, src, s2r)
    }
}

#[attune(wrap, import_intrinsics)]
fn gather_neon_impl<const EXACT_LEN: usize>(
    _t: NeonToken,
    ranks: &mut [u8],
    src: &[u8],
    s2r: &[u8; 256],
) -> u8 {
    let n = if EXACT_LEN == 0 {
        src.len()
    } else {
        assert!(src.len() == EXACT_LEN);
        EXACT_LEN
    };
    let ranks = &mut ranks[..n];
    let s2r_chunks = s2r.as_chunks::<16>().0;
    let t0 = vld1q_u8_x4(s2r_chunks[0..4].try_into().unwrap());
    let t1 = vld1q_u8_x4(s2r_chunks[4..8].try_into().unwrap());
    let t2 = vld1q_u8_x4(s2r_chunks[8..12].try_into().unwrap());
    let t3 = vld1q_u8_x4(s2r_chunks[12..16].try_into().unwrap());
    let c64 = vdupq_n_u8(64);
    let mut mx = vdupq_n_u8(0);
    let (src64, src_rem) = src.as_chunks::<64>();
    let (dst64, dst_rem) = ranks.as_chunks_mut::<64>();
    for (s, d) in src64.iter().zip(dst64.iter_mut()) {
        let vs = vld1q_u8_x4(s.as_chunks::<16>().0.try_into().unwrap());
        let mut r0 = vqtbl4q_u8(t0, vs.0);
        let mut r1 = vqtbl4q_u8(t0, vs.1);
        let mut r2 = vqtbl4q_u8(t0, vs.2);
        let mut r3 = vqtbl4q_u8(t0, vs.3);
        let v0 = vsubq_u8(vs.0, c64);
        let v1 = vsubq_u8(vs.1, c64);
        let v2 = vsubq_u8(vs.2, c64);
        let v3 = vsubq_u8(vs.3, c64);
        r0 = vqtbx4q_u8(r0, t1, v0);
        r1 = vqtbx4q_u8(r1, t1, v1);
        r2 = vqtbx4q_u8(r2, t1, v2);
        r3 = vqtbx4q_u8(r3, t1, v3);
        let v0 = vsubq_u8(v0, c64);
        let v1 = vsubq_u8(v1, c64);
        let v2 = vsubq_u8(v2, c64);
        let v3 = vsubq_u8(v3, c64);
        r0 = vqtbx4q_u8(r0, t2, v0);
        r1 = vqtbx4q_u8(r1, t2, v1);
        r2 = vqtbx4q_u8(r2, t2, v2);
        r3 = vqtbx4q_u8(r3, t2, v3);
        r0 = vqtbx4q_u8(r0, t3, vsubq_u8(v0, c64));
        r1 = vqtbx4q_u8(r1, t3, vsubq_u8(v1, c64));
        r2 = vqtbx4q_u8(r2, t3, vsubq_u8(v2, c64));
        r3 = vqtbx4q_u8(r3, t3, vsubq_u8(v3, c64));
        mx = vmaxq_u8(vmaxq_u8(vmaxq_u8(r0, r1), vmaxq_u8(r2, r3)), mx);
        vst1q_u8_x4(
            d.as_chunks_mut::<16>().0.try_into().unwrap(),
            uint8x16x4_t(r0, r1, r2, r3),
        );
    }
    let (src16, src_tail) = src_rem.as_chunks::<16>();
    let (dst16, dst_tail) = dst_rem.as_chunks_mut::<16>();
    for (s, d) in src16.iter().zip(dst16.iter_mut()) {
        let mut v = vld1q_u8(s);
        let mut r = vqtbl4q_u8(t0, v);
        v = vsubq_u8(v, c64);
        r = vqtbx4q_u8(r, t1, v);
        v = vsubq_u8(v, c64);
        r = vqtbx4q_u8(r, t2, v);
        v = vsubq_u8(v, c64);
        r = vqtbx4q_u8(r, t3, v);
        mx = vmaxq_u8(r, mx);
        vst1q_u8(d, r);
    }
    let mut m = vmaxvq_u8(mx);
    for (r, &b) in dst_tail.iter_mut().zip(src_tail.iter()) {
        let v = s2r[usize::from(b)];
        *r = v;
        m = m.max(v);
    }
    m
}

/// The partition masks of four vectors, one byte per eight input lanes.
#[attune(neon, import_intrinsics)]
#[inline(always)]
fn masks64(_t: NeonToken, v: uint8x16x4_t, thr: uint8x16_t, w: uint8x16_t) -> uint8x8_t {
    let a = vpaddq_u8(
        vandq_u8(vcgtq_u8(v.0, thr), w),
        vandq_u8(vcgtq_u8(v.1, thr), w),
    );
    let b = vpaddq_u8(
        vandq_u8(vcgtq_u8(v.2, thr), w),
        vandq_u8(vcgtq_u8(v.3, thr), w),
    );
    let a = vpaddq_u8(a, b);
    vget_low_u8(vpaddq_u8(a, a))
}

#[attune(neon, import_intrinsics)]
#[inline(always)]
fn mask8(_t: NeonToken, v: uint8x16_t, thr: uint8x16_t, w: uint8x16_t) -> u8 {
    vaddv_u8(vget_low_u8(vandq_u8(vcgtq_u8(v, thr), w)))
}

/// Zero-panic P16 shuffle into fixed 80-byte windows (`off <= 63`, `+ 16 <= 79 < 80`).
#[attune(neon, import_intrinsics)]
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn p16_win(
    _t: NeonToken,
    v: uint8x16_t,
    m: u64,
    pops: u64,
    rev: uint8x16_t,
    lwin: &mut [u8; 80],
    left_off: usize,
    rwin: &mut [u8; 80],
    right_off: usize,
) {
    let m0 = usize::from(m as u8);
    let m1 = usize::from((m >> 8) as u8);
    // `pops as u8` is in `0..=8`; `& 15` proves `pc0 + 16 <= 31 < 32` with zero csel/panic.
    let pc0 = usize::from(pops as u8) & 15;
    let a = vld1q_u8(&P16_A.0[m0]);
    let b: &[u8; 16] = P16_B.0[m1][pc0..pc0 + 16].try_into().unwrap();
    let x = vqtbl1q_u8(v, vorrq_u8(a, vld1q_u8(b)));
    let lo = left_off & 63;
    let ro = right_off & 63;
    vst1q_u8((&mut lwin[lo..lo + 16]).try_into().unwrap(), x);
    vst1q_u8(
        (&mut rwin[ro..ro + 16]).try_into().unwrap(),
        vqtbl1q_u8(x, rev),
    );
}

/// Partitions ranks in place by rank > thr, compacting the right side.
#[attune(wrap, import_intrinsics)]
#[inline(never)]
pub(crate) fn part_full_neon(
    t: NeonToken,
    n: usize,
    ranks: &mut [u8],
    right: &mut [u8],
    bm: &mut [u8],
    thr: u8,
) -> usize {
    assert!(n <= super::MAX_BLOCK_SIZE);
    assert!(n + 64 <= ranks.len());
    assert!(n + 64 <= right.len());
    assert!(n.div_ceil(8) + 8 <= bm.len());
    let vt = vdupq_n_u8(thr);
    let w = vld1q_u8(&BIT_WEIGHTS);
    let rev = vcombine_u8(
        vcreate_u8(0x0809_0a0b_0c0d_0e0f),
        vcreate_u8(0x0001_0203_0405_0607),
    );
    let ones = core::hint::black_box(0x0101_0101_0101_0101u64);
    let eights = core::hint::black_box(0x0808_0808_0808_0808u64);
    let (mut i, mut nl, mut nr) = (0usize, 0usize, 0usize);
    if ranks.len() >= 80 && right.len() >= 80 {
        let l_lim64 = ranks.len() - 64;
        let l_lim80 = ranks.len() - 80;
        let r_lim80 = right.len() - 80;
        let steps = n >> 6;
        let (bm8, _) = bm[..steps * 8].as_chunks_mut::<8>();
        for b in bm8 {
            let ii = i.min(l_lim64);
            let src64: &[u8; 64] = ranks[ii..ii + 64].try_into().unwrap();
            let v = vld1q_u8_x4(src64.as_chunks::<16>().0.try_into().unwrap());
            let mv = masks64(t, v, vt, w);
            let m = vget_lane_u64::<0>(vreinterpret_u64_u8(mv));
            *b = m.to_le_bytes();
            let pops = vget_lane_u64::<0>(vreinterpret_u64_u8(vcnt_u8(mv)));
            let pc = pops.wrapping_mul(ones);
            let pc_l = eights.wrapping_sub(pops).wrapping_mul(ones);

            let ll = nl.min(l_lim80);
            let rr = nr.min(r_lim80);
            let lwin: &mut [u8; 80] = (&mut ranks[ll..ll + 80]).try_into().unwrap();
            let rwin: &mut [u8; 80] = (&mut right[rr..rr + 80]).try_into().unwrap();

            p16_win(t, v.0, m, pops, rev, lwin, 0, rwin, 0);
            p16_win(
                t,
                v.1,
                m >> 16,
                pops >> 16,
                rev,
                lwin,
                usize::from((pc_l >> 8) as u8),
                rwin,
                usize::from((pc >> 8) as u8),
            );
            p16_win(
                t,
                v.2,
                m >> 32,
                pops >> 32,
                rev,
                lwin,
                usize::from((pc_l >> 24) as u8),
                rwin,
                usize::from((pc >> 24) as u8),
            );
            p16_win(
                t,
                v.3,
                m >> 48,
                pops >> 48,
                rev,
                lwin,
                usize::from((pc_l >> 40) as u8),
                rwin,
                usize::from((pc >> 40) as u8),
            );

            nl += (pc_l >> 56) as usize;
            nr += (pc >> 56) as usize;
            i += 64;
        }
    }
    while i < n {
        if i.is_multiple_of(8) {
            bm[i / 8] = 0;
        }
        let v = ranks[i];
        let g = usize::from(v > thr);
        bm[i / 8] |= (g << (i % 8)) as u8;
        right[nr] = v;
        ranks[nl] = v;
        nr += g;
        nl += g ^ 1;
        i += 1;
    }
    nr
}

/// Zero-panic 8-lane right compaction into a fixed 80-byte window (`off & 63`, `+ 8 <= 71 < 80`).
#[attune(neon, import_intrinsics)]
#[inline(always)]
fn c8_win(_t: NeonToken, v: uint8x16_t, high: bool, m: u8, rwin: &mut [u8; 80], off: usize) {
    let tab = &CTAB.0[usize::from(high)][usize::from(m)];
    let x = vqtbl1_u8(v, vld1_u8(tab));
    let o = off & 63;
    vst1_u8((&mut rwin[o..o + 8]).try_into().unwrap(), x);
}

/// Partitions ranks by rank > thr without compacting the left side.
#[attune(wrap, import_intrinsics)]
#[inline(never)]
pub(crate) fn part_right_neon(
    t: NeonToken,
    n: usize,
    ranks: &[u8],
    right: &mut [u8],
    bm: &mut [u8],
    thr: u8,
) -> usize {
    assert!(n <= super::MAX_BLOCK_SIZE);
    assert!(n <= ranks.len());
    assert!(n + 64 <= right.len());
    assert!(n.div_ceil(8) + 8 <= bm.len());
    let vt = vdupq_n_u8(thr);
    let w = vld1q_u8(&BIT_WEIGHTS);
    let ones = core::hint::black_box(0x0101_0101_0101_0101u64);
    let (mut i, mut nr) = (0usize, 0usize);
    if right.len() >= 80 {
        let r_lim80 = right.len() - 80;
        let steps = n >> 6;
        let (r64, _) = ranks[..steps * 64].as_chunks::<64>();
        let (bm8, _) = bm[..steps * 8].as_chunks_mut::<8>();
        for (src64, b) in r64.iter().zip(bm8.iter_mut()) {
            let v = vld1q_u8_x4(src64.as_chunks::<16>().0.try_into().unwrap());
            let mv = masks64(t, v, vt, w);
            let m = vget_lane_u64::<0>(vreinterpret_u64_u8(mv));
            *b = m.to_le_bytes();
            let pops = vget_lane_u64::<0>(vreinterpret_u64_u8(vcnt_u8(mv)));
            let pc = pops.wrapping_mul(ones);
            let rr = nr.min(r_lim80);
            let rwin: &mut [u8; 80] = (&mut right[rr..rr + 80]).try_into().unwrap();
            c8_win(t, v.0, false, m as u8, rwin, 0);
            c8_win(t, v.0, true, (m >> 8) as u8, rwin, usize::from(pc as u8));
            c8_win(
                t,
                v.1,
                false,
                (m >> 16) as u8,
                rwin,
                usize::from((pc >> 8) as u8),
            );
            c8_win(
                t,
                v.1,
                true,
                (m >> 24) as u8,
                rwin,
                usize::from((pc >> 16) as u8),
            );
            c8_win(
                t,
                v.2,
                false,
                (m >> 32) as u8,
                rwin,
                usize::from((pc >> 24) as u8),
            );
            c8_win(
                t,
                v.2,
                true,
                (m >> 40) as u8,
                rwin,
                usize::from((pc >> 32) as u8),
            );
            c8_win(
                t,
                v.3,
                false,
                (m >> 48) as u8,
                rwin,
                usize::from((pc >> 40) as u8),
            );
            c8_win(
                t,
                v.3,
                true,
                (m >> 56) as u8,
                rwin,
                usize::from((pc >> 48) as u8),
            );
            nr += (pc >> 56) as usize;
            i += 64;
        }
    }
    while i + 8 <= n {
        let v = vcombine_u8(ld8(t, ranks, i), vdup_n_u8(0));
        let m = mask8(t, v, vt, w);
        bm[i / 8] = m;
        let tab = &CTAB.0[0][usize::from(m)];
        st8(t, right, nr, vqtbl1_u8(v, vld1_u8(tab)));
        nr += m.count_ones() as usize;
        i += 8;
    }
    while i < n {
        if i.is_multiple_of(8) {
            bm[i / 8] = 0;
        }
        let v = ranks[i];
        let g = usize::from(v > thr);
        bm[i / 8] |= (g << (i % 8)) as u8;
        right[nr] = v;
        nr += g;
        i += 1;
    }
    nr
}

/// Writes only the bitmap of ranks and returns the number of right ranks.
#[attune(wrap, import_intrinsics)]
#[inline(never)]
pub(crate) fn part_none_neon(
    t: NeonToken,
    n: usize,
    ranks: &[u8],
    bm: &mut [u8],
    thr: u8,
) -> usize {
    let vt = vdupq_n_u8(thr);
    let w = vld1q_u8(&BIT_WEIGHTS);
    let (mut i, mut nr) = (0usize, 0usize);
    let steps = n >> 6;
    let (r64, _) = ranks[..steps * 64].as_chunks::<64>();
    let (bm8, _) = bm[..steps * 8].as_chunks_mut::<8>();
    for (src64, b) in r64.iter().zip(bm8.iter_mut()) {
        let v = vld1q_u8_x4(src64.as_chunks::<16>().0.try_into().unwrap());
        let mv = masks64(t, v, vt, w);
        vst1_u8(b, mv);
        nr += usize::from(vaddlv_u8(vcnt_u8(mv)));
        i += 64;
    }
    while i + 8 <= n {
        let v = vcombine_u8(ld8(t, ranks, i), vdup_n_u8(0));
        let m = mask8(t, v, vt, w);
        bm[i / 8] = m;
        nr += m.count_ones() as usize;
        i += 8;
    }
    while i < n {
        if i.is_multiple_of(8) {
            bm[i / 8] = 0;
        }
        let g = usize::from(ranks[i] > thr);
        bm[i / 8] |= (g << (i % 8)) as u8;
        nr += g;
        i += 1;
    }
    nr
}

/// VSLI chain: insert each following vector at the given bit position.
macro_rules! sli {
    ($a:expr $(, $n:literal: $b:expr)*) => {{
        let x = $a;
        $(let x = vsliq_n_u8::<$n>(x, $b);)*
        x
    }};
}

/// Zero-panic specialized vertical pack loop (`QN = 4` for 64-lane V512, `QN = 1` for 16-lane V128;
/// `IB = 8 * QN`, `OB = D * QN`).
#[attune(neon, import_intrinsics)]
#[inline(never)]
fn vp_loop_d<const D: usize, const QN: usize, const IB: usize, const OB: usize>(
    _t: NeonToken,
    dst: &mut [u8],
    ranks: &[u8],
    base: u8,
) {
    let b = vdupq_n_u8(base);
    let (in16, _) = ranks.as_chunks::<16>();
    let (out16, _) = dst.as_chunks_mut::<16>();
    let (in_blks, _) = in16.as_chunks::<IB>();
    let (out_blks, _) = out16.as_chunks_mut::<OB>();
    for (ib, ob) in in_blks.iter().zip(out_blks.iter_mut()) {
        for q in 0..QN {
            let v0 = vsubq_u8(vld1q_u8(&ib[q]), b);
            let v1 = vsubq_u8(vld1q_u8(&ib[QN + q]), b);
            let v2 = vsubq_u8(vld1q_u8(&ib[2 * QN + q]), b);
            let v3 = vsubq_u8(vld1q_u8(&ib[3 * QN + q]), b);
            let v4 = vsubq_u8(vld1q_u8(&ib[4 * QN + q]), b);
            let v5 = vsubq_u8(vld1q_u8(&ib[5 * QN + q]), b);
            let v6 = vsubq_u8(vld1q_u8(&ib[6 * QN + q]), b);
            let v7 = vsubq_u8(vld1q_u8(&ib[7 * QN + q]), b);
            match D {
                2 => {
                    vst1q_u8(&mut ob[q], sli!(v0, 2: v1, 4: v2, 6: v3));
                    vst1q_u8(&mut ob[QN + q], sli!(v4, 2: v5, 4: v6, 6: v7));
                }
                3 => {
                    vst1q_u8(&mut ob[q], sli!(v0, 3: v1, 6: v2));
                    vst1q_u8(
                        &mut ob[QN + q],
                        sli!(vshrq_n_u8::<2>(v2), 1: v3, 4: v4, 7: v5),
                    );
                    vst1q_u8(&mut ob[2 * QN + q], sli!(vshrq_n_u8::<1>(v5), 2: v6, 5: v7));
                }
                4 => {
                    vst1q_u8(&mut ob[q], sli!(v0, 4: v1));
                    vst1q_u8(&mut ob[QN + q], sli!(v2, 4: v3));
                    vst1q_u8(&mut ob[2 * QN + q], sli!(v4, 4: v5));
                    vst1q_u8(&mut ob[3 * QN + q], sli!(v6, 4: v7));
                }
                5 => {
                    vst1q_u8(&mut ob[q], sli!(v0, 5: v1));
                    vst1q_u8(&mut ob[QN + q], sli!(vshrq_n_u8::<3>(v1), 2: v2, 7: v3));
                    vst1q_u8(&mut ob[2 * QN + q], sli!(vshrq_n_u8::<1>(v3), 4: v4));
                    vst1q_u8(&mut ob[3 * QN + q], sli!(vshrq_n_u8::<4>(v4), 1: v5, 6: v6));
                    vst1q_u8(&mut ob[4 * QN + q], sli!(vshrq_n_u8::<2>(v6), 3: v7));
                }
                6 => {
                    vst1q_u8(&mut ob[q], sli!(v0, 6: v1));
                    vst1q_u8(&mut ob[QN + q], sli!(vshrq_n_u8::<2>(v1), 4: v2));
                    vst1q_u8(&mut ob[2 * QN + q], sli!(vshrq_n_u8::<4>(v2), 2: v3));
                    vst1q_u8(&mut ob[3 * QN + q], sli!(v4, 6: v5));
                    vst1q_u8(&mut ob[4 * QN + q], sli!(vshrq_n_u8::<2>(v5), 4: v6));
                    vst1q_u8(&mut ob[5 * QN + q], sli!(vshrq_n_u8::<4>(v6), 2: v7));
                }
                _ => {
                    vst1q_u8(&mut ob[q], sli!(v0, 7: v1));
                    vst1q_u8(&mut ob[QN + q], sli!(vshrq_n_u8::<1>(v1), 6: v2));
                    vst1q_u8(&mut ob[2 * QN + q], sli!(vshrq_n_u8::<2>(v2), 5: v3));
                    vst1q_u8(&mut ob[3 * QN + q], sli!(vshrq_n_u8::<3>(v3), 4: v4));
                    vst1q_u8(&mut ob[4 * QN + q], sli!(vshrq_n_u8::<4>(v4), 3: v5));
                    vst1q_u8(&mut ob[5 * QN + q], sli!(vshrq_n_u8::<5>(v5), 2: v6));
                    vst1q_u8(&mut ob[6 * QN + q], sli!(vshrq_n_u8::<6>(v6), 1: v7));
                }
            }
        }
    }
}

/// Packs vertical 512/128-value blocks for one flat depth.
#[attune(wrap, import_intrinsics)]
pub(crate) fn vert_pack_neon(
    t: NeonToken,
    dst: &mut [u8],
    ranks: &[u8],
    n: usize,
    ln: usize,
    d: u8,
    base: u8,
) {
    debug_assert_eq!(n % (8 * ln), 0);
    let wide = ln == 64;
    match (d, wide) {
        (2, true) => vp_loop_d::<2, 4, 32, 8>(t, dst, ranks, base),
        (3, true) => vp_loop_d::<3, 4, 32, 12>(t, dst, ranks, base),
        (4, true) => vp_loop_d::<4, 4, 32, 16>(t, dst, ranks, base),
        (5, true) => vp_loop_d::<5, 4, 32, 20>(t, dst, ranks, base),
        (6, true) => vp_loop_d::<6, 4, 32, 24>(t, dst, ranks, base),
        (_, true) => vp_loop_d::<7, 4, 32, 28>(t, dst, ranks, base),
        (2, false) => vp_loop_d::<2, 1, 8, 2>(t, dst, ranks, base),
        (3, false) => vp_loop_d::<3, 1, 8, 3>(t, dst, ranks, base),
        (4, false) => vp_loop_d::<4, 1, 8, 4>(t, dst, ranks, base),
        (5, false) => vp_loop_d::<5, 1, 8, 5>(t, dst, ranks, base),
        (6, false) => vp_loop_d::<6, 1, 8, 6>(t, dst, ranks, base),
        (_, false) => vp_loop_d::<7, 1, 8, 7>(t, dst, ranks, base),
    }
}

/// Vector natural packing. Returns the number of input codes completed.
#[attune(neon, import_intrinsics)]
#[inline(never)]
fn nat_pack_neon_kernel(_t: NeonToken, dst: &mut [u8], ranks: &[u8], d: u8, base: u8) -> usize {
    let n = ranks.len();
    let b = vdupq_n_u8(base);
    if d == 8 {
        let (r64, r_rem) = ranks.as_chunks::<64>();
        let (d64, d_rem) = dst[..n].as_chunks_mut::<64>();
        for (s, o) in r64.iter().zip(d64.iter_mut()) {
            let v = vld1q_u8_x4(s.as_chunks::<16>().0.try_into().unwrap());
            vst1q_u8_x4(
                o.as_chunks_mut::<16>().0.try_into().unwrap(),
                uint8x16x4_t(
                    vsubq_u8(v.0, b),
                    vsubq_u8(v.1, b),
                    vsubq_u8(v.2, b),
                    vsubq_u8(v.3, b),
                ),
            );
        }
        let (r16, _) = r_rem.as_chunks::<16>();
        let (d16, _) = d_rem.as_chunks_mut::<16>();
        for (s, o) in r16.iter().zip(d16.iter_mut()) {
            vst1q_u8(o, vsubq_u8(vld1q_u8(s), b));
        }
        return r64.len() * 64 + r16.len() * 16;
    }
    if d == 4 {
        let (r16, _) = ranks.as_chunks::<16>();
        let (d8, _) = dst.as_chunks_mut::<8>();
        let pairs = r16.len().min(d8.len());
        for (s, o) in r16[..pairs].iter().zip(d8[..pairs].iter_mut()) {
            let v = vsubq_u8(vld1q_u8(s), b);
            let lo = vuzp1_u8(vget_low_u8(v), vget_high_u8(v));
            let hi = vuzp2_u8(vget_low_u8(v), vget_high_u8(v));
            vst1_u8(o, vsli_n_u8::<4>(lo, hi));
        }
        return pairs * 16;
    }
    let du = usize::from(d);
    let tb = vld1q_u8(&NAT_PACK_TAB.0[du][0]);
    let s8 = vreinterpretq_s8_u8(vld1q_u8(&NAT_PACK_TAB.0[du][1]));
    let s16 = vreinterpretq_s16_u8(vld1q_u8(&NAT_PACK_TAB.0[du][2]));
    let s32 = vreinterpretq_s32_u8(vld1q_u8(&NAT_PACK_TAB.0[du][3]));
    let s64 = vreinterpretq_s64_u8(vld1q_u8(&NAT_PACK_TAB.0[du][4]));
    let w = 2 * du;
    let (r16, _) = ranks.as_chunks::<16>();
    let max_steps = if dst.len() >= 16 {
        ((dst.len() - 16) / w + 1).min(r16.len())
    } else {
        0
    };
    let mut di = 0usize;
    for s in &r16[..max_steps] {
        let v = vshlq_u8(vsubq_u8(vld1q_u8(s), b), s8);
        let v = vshlq_u16(vreinterpretq_u16_u8(v), s16);
        let v = vshlq_u32(vreinterpretq_u32_u16(v), s32);
        let v = vshlq_u64(vreinterpretq_u64_u32(v), s64);
        vst1q_u8(
            (&mut dst[di..di + 16]).try_into().unwrap(),
            vqtbl1q_u8(vreinterpretq_u8_u64(v), tb),
        );
        di += w;
    }
    max_steps * 16
}

/// Scalar natural packing tail, identical to the portable encoder.
fn nat_pack_tail(dst: &mut [u8], ranks: &[u8], d: u8, base: u8) {
    if d == 8 {
        for (o, &r) in dst.iter_mut().zip(ranks) {
            *o = r.wrapping_sub(base);
        }
        return;
    }
    let mask = (1u64 << d) - 1;
    let du = usize::from(d);
    for (i, g) in ranks.chunks(8).enumerate() {
        let mut w = 0u64;
        for (k, &r) in g.iter().enumerate() {
            w |= (u64::from(r.wrapping_sub(base)) & mask) << (k * du);
        }
        let o = &mut dst[i * du..];
        if o.len() >= 8 {
            o[..8].copy_from_slice(&w.to_le_bytes());
        } else {
            for (j, x) in o[..(g.len() * du).div_ceil(8)].iter_mut().enumerate() {
                *x = (w >> (8 * j)) as u8;
            }
        }
    }
}

/// Packs the codes of a flat region in PivCo's vertical/natural layout.
#[attune(wrap, import_intrinsics)]
pub(crate) fn pack_neon(t: NeonToken, dst: &mut [u8], ranks: &[u8], d: u8, base: u8) {
    let n = ranks.len();
    if n == 0 || !(2..=8).contains(&d) {
        nat_pack_tail(dst, ranks, d, base);
        return;
    }
    let du = usize::from(d);
    let (n512, n128) = vert_split(n, d);
    if n512 > 0 {
        vert_pack_neon(
            t,
            &mut dst[..n512 * du / 8],
            &ranks[..n512],
            n512,
            64,
            d,
            base,
        );
    }
    let mut si = n512;
    let mut di = n512 * du / 8;
    if n128 > 0 {
        vert_pack_neon(
            t,
            &mut dst[di..di + n128 * du / 8],
            &ranks[si..si + n128],
            n128,
            16,
            d,
            base,
        );
        si += n128;
        di += n128 * du / 8;
    }
    let rest = &ranks[si..];
    let mut done = 0usize;
    if rest.len() >= 16 {
        done = nat_pack_neon_kernel(t, &mut dst[di..], rest, d, base);
    }
    nat_pack_tail(&mut dst[di + done * du / 8..], &rest[done..], d, base);
}
