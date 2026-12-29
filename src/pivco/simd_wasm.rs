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

// Pure-safe (`#![forbid(unsafe_code)]`) WASM128 PivCo decode kernels via `archmage`.
//
// Key WASM128 microarchitecture choices (x86-64 V8 TurboFan / JSC B3 / ARM64):
// - Uses native `u16::count_ones()` (`i32.popcnt`) instead of `u8x16_popcnt`.
// - Uses 16-byte-aligned `SHUF0`/`SHUF1` tables so the left-merge index is `v128_not(x)`
//   and `OP_CV` uses `u8x16_le(x, v15)` + `v128_andnot`.
// - Uses fixed-size `as_chunks::<OB>()` / `as_chunks::<SB>()` in `vert_unpack_d` to avoid
//   both entry `i32.div_u` and inner `br_table` bounds checks.
// - Keeps XMM pressure strictly within 15 allocatable registers on x86-64 V8: `D <= 5` holds
//   all LUT rows in regs, `D == 6` holds `tab0..tab3` in regs, and `D == 7` splits into
//   `code` (`tab0..tab3` in regs) + `code - 64` (loading `lut[4..8]` from L1D with the same
//   `-16/-32/-48` offsets, preventing LLVM from materializing 7 offset constants + 8 LUTs).

use archmage::prelude::*;

use super::decode::ExecBufs;
use super::scalar::{select_out, select_src_out};
use super::{ARENA_SLACK, OP_CC, OP_COPY, OP_CV, OP_NAT, OP_V128, OP_V512, OP_VV, Op};

macro_rules! unroll8 {
    ($s:ident => $body:block) => {
        unroll8!(@ $s $body 0 1 2 3 4 5 6 7)
    };
    (@ $s:ident $body:block $($v:literal)*) => {
        $({
            const $s: usize = $v;
            $body
        })*
    };
}

/// 16-byte-aligned merge shuffle tables (`SHUF0[m0] + SHUF1[m1]` gives R-indices in `0..16`
/// and L-indices as `255 - l_idx`, so `!x` gives L-indices in `0..16` and `>= 240` for R).
#[repr(align(16))]
struct AlignedMergeTab([[u8; 16]; 256]);

const fn merge_tabs() -> ([[u8; 16]; 256], [[u8; 16]; 256]) {
    let mut t0 = [[0u8; 16]; 256];
    let mut t1 = [[0u8; 16]; 256];
    let mut m = 0usize;
    while m < 256 {
        let pop = (m as u32).count_ones() as u8;
        let (mut rs, mut rc) = (0u8, 0u8);
        let mut i = 0usize;
        while i < 8 {
            if (m >> i) & 1 != 0 {
                t0[m][i] = rs;
                rs += 1;
            } else {
                t0[m][i] = 255 - rc;
                rc += 1;
            }
            t0[m][8 + i] = pop;
            i += 1;
        }
        (rs, rc) = (0, 0);
        i = 0;
        while i < 8 {
            if (m >> i) & 1 != 0 {
                t1[m][8 + i] = rs;
                rs += 1;
            } else {
                t1[m][8 + i] = 247 - rc;
                rc += 1;
            }
            i += 1;
        }
        m += 1;
    }
    (t0, t1)
}

const MERGE_TABS: ([[u8; 16]; 256], [[u8; 16]; 256]) = merge_tabs();
static SHUF0: AlignedMergeTab = AlignedMergeTab(MERGE_TABS.0);
static SHUF1: AlignedMergeTab = AlignedMergeTab(MERGE_TABS.1);

#[repr(align(16))]
struct AlignedNatTabs {
    idx: [[[u8; 16]; 2]; 8],
    mul: [[[u8; 16]; 2]; 8],
}

const fn nat_unpack_tabs() -> AlignedNatTabs {
    let mut idx = [[[0u8; 16]; 2]; 8];
    let mut mul = [[[0u8; 16]; 2]; 8];
    let mut d = 2usize;
    while d <= 7 {
        let mut half = 0usize;
        while half < 2 {
            let mut k = 0usize;
            while k < 8 {
                let bit = (half * 8 + k) * d;
                let b = bit >> 3;
                let r = bit & 7;
                idx[d][half][2 * k] = b as u8;
                idx[d][half][2 * k + 1] = (b + 1) as u8;
                let m = 1u16 << (8 - r);
                mul[d][half][2 * k] = m as u8;
                mul[d][half][2 * k + 1] = (m >> 8) as u8;
                k += 1;
            }
            half += 1;
        }
        d += 1;
    }
    AlignedNatTabs { idx, mul }
}

static NAT_TABS: AlignedNatTabs = nat_unpack_tabs();

const WIN16_LEN: usize = 65536 + 80;

#[attune(wrap, import_intrinsics)]
pub(crate) fn exec_wasm(t: Wasm128Token, ops: &[Op], bufs: &mut ExecBufs<'_>) -> Result<(), usize> {
    for (i, op) in ops.iter().enumerate() {
        if !exec_op(t, bufs, op) {
            return Err(i);
        }
    }
    Ok(())
}

#[attune(wasm128, import_intrinsics)]
fn exec_op(t: Wasm128Token, bufs: &mut ExecBufs<'_>, op: &Op) -> bool {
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
            let nr = if vv {
                let l: &[u8; WIN16_LEN] = src_buf[lo..lo + WIN16_LEN].try_into().unwrap();
                merge_vv_wasm(t, out, bm, l, r)
            } else {
                merge_cv_wasm(t, out, bm, r, op.p)
            };
            nr == op.kr as usize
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
            merge_cc_wasm(t, out, bm, op.p, op.q);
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
            vert_unpack_wasm(t, out, region, d, wide, lut);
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
            nat_unpack_wasm(t, out, region, d, lut);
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
            copy_flat_wasm(t, out, region);
            true
        }
        _ => false,
    }
}

#[attune(wasm128, import_intrinsics)]
#[inline(always)]
fn ld16_win(_t: Wasm128Token, s: &[u8; WIN16_LEN], off: usize) -> v128 {
    let i = off & 0xFFFF;
    let a: &[u8; 16] = s[i..i + 16].try_into().unwrap();
    v128_load(a)
}

#[attune(wasm128, import_intrinsics)]
#[inline(always)]
fn merge_idx(_t: Wasm128Token, m: u16) -> v128 {
    let a = v128_load(&SHUF0.0[usize::from(m as u8)]);
    let b = v128_load(&SHUF1.0[usize::from(m >> 8)]);
    i8x16_add(a, b)
}

#[inline(always)]
fn tail_bits(bm: &[u8], rem: usize) -> u16 {
    let m = if rem > 8 {
        u16::from_le_bytes([bm[0], bm[1]])
    } else {
        u16::from(bm[0])
    };
    m & ((1u16 << rem) - 1)
}

/// Stores the `1..=15` low bytes of `v` into `dst` without a stack buffer or `memory.copy`.
#[attune(wasm128, import_intrinsics)]
#[inline(never)]
fn store_exact(_t: Wasm128Token, dst: &mut [u8], v: v128) {
    let n = dst.len();
    debug_assert!((1..=15).contains(&n));
    let lo = u64x2_extract_lane::<0>(v);
    if n >= 8 {
        dst[..8].copy_from_slice(&lo.to_le_bytes());
        if n > 8 {
            let hi = u64x2_extract_lane::<1>(v);
            let sh = (n - 8) * 8;
            let tail = (lo >> sh) | (hi << (64 - sh));
            dst[n - 8..].copy_from_slice(&tail.to_le_bytes());
        }
    } else if n >= 4 {
        dst[..4].copy_from_slice(&(lo as u32).to_le_bytes());
        let tail = (lo >> ((n - 4) * 8)) as u32;
        dst[n - 4..].copy_from_slice(&tail.to_le_bytes());
    } else {
        dst[0] = lo as u8;
        let mid = n >> 1;
        dst[mid] = (lo >> (mid * 8)) as u8;
        dst[n - 1] = (lo >> ((n - 1) * 8)) as u8;
    }
}

#[attune(wasm128, import_intrinsics)]
#[inline(never)]
fn merge_vv_wasm(
    t: Wasm128Token,
    out: &mut [u8],
    bm: &[u8],
    l: &[u8; WIN16_LEN],
    r: &[u8; WIN16_LEN],
) -> usize {
    let mut nl = 0usize;
    let mut nr = 0usize;

    // 64-byte (4x16) unrolled merge with ONE fixed 80-byte window slice per child per 64 B:
    // since `u16::count_ones() <= 16`, offsets `0, pc0, pc0+pc1, pc0+pc1+pc2` are statically
    // `<= 48` (`+ 16 <= 64 < 80`), eliminating 75% of `& 0xFFFF` masks and base adds while
    // issuing all 4 child loads through a parallel prefix sum with zero bounds checks.
    let (out64, out_rest) = out.as_chunks_mut::<64>();
    let (bm_main, bm_rest) = bm.split_at(out64.len() * 8);
    let (bm8, _) = bm_main.as_chunks::<8>();
    for (o, b) in out64.iter_mut().zip(bm8) {
        let rb = nr & 0xFFFF;
        let lb = nl & 0xFFFF;
        let rwin: &[u8; 80] = r[rb..rb + 80].try_into().unwrap();
        let lwin: &[u8; 80] = l[lb..lb + 80].try_into().unwrap();

        let r0 = v128_load(<&[u8; 16]>::try_from(&rwin[0..16]).unwrap());
        let l0 = v128_load(<&[u8; 16]>::try_from(&lwin[0..16]).unwrap());

        let w0 = u32::from_le_bytes(b[0..4].try_into().unwrap());
        let w1 = u32::from_le_bytes(b[4..8].try_into().unwrap());
        let m0 = w0 as u16;
        let m1 = (w0 >> 16) as u16;
        let m2 = w1 as u16;
        let m3 = (w1 >> 16) as u16;

        let pc0 = m0.count_ones() as usize;
        let pc1 = m1.count_ones() as usize;
        let pc2 = m2.count_ones() as usize;
        let pc3 = m3.count_ones() as usize;
        let o1 = pc0;
        let o2 = o1 + pc1;
        let o3 = o2 + pc2;
        let tot = o3 + pc3;

        let x0 = merge_idx(t, m0);
        let v0 = v128_or(u8x16_swizzle(r0, x0), u8x16_swizzle(l0, v128_not(x0)));
        v128_store(<&mut [u8; 16]>::try_from(&mut o[0..16]).unwrap(), v0);

        let x1 = merge_idx(t, m1);
        let r1 = v128_load(<&[u8; 16]>::try_from(&rwin[o1..o1 + 16]).unwrap());
        let l1 = v128_load(<&[u8; 16]>::try_from(&lwin[16 - o1..32 - o1]).unwrap());
        let v1 = v128_or(u8x16_swizzle(r1, x1), u8x16_swizzle(l1, v128_not(x1)));
        v128_store(<&mut [u8; 16]>::try_from(&mut o[16..32]).unwrap(), v1);

        let x2 = merge_idx(t, m2);
        let r2 = v128_load(<&[u8; 16]>::try_from(&rwin[o2..o2 + 16]).unwrap());
        let l2 = v128_load(<&[u8; 16]>::try_from(&lwin[32 - o2..48 - o2]).unwrap());
        let v2 = v128_or(u8x16_swizzle(r2, x2), u8x16_swizzle(l2, v128_not(x2)));
        v128_store(<&mut [u8; 16]>::try_from(&mut o[32..48]).unwrap(), v2);

        let x3 = merge_idx(t, m3);
        let r3 = v128_load(<&[u8; 16]>::try_from(&rwin[o3..o3 + 16]).unwrap());
        let l3 = v128_load(<&[u8; 16]>::try_from(&lwin[48 - o3..64 - o3]).unwrap());
        let v3 = v128_or(u8x16_swizzle(r3, x3), u8x16_swizzle(l3, v128_not(x3)));
        v128_store(<&mut [u8; 16]>::try_from(&mut o[48..64]).unwrap(), v3);

        nr += tot;
        nl += 64 - tot;
    }

    let (mut oi, mut bi) = (0usize, 0usize);
    while out_rest.len() - oi >= 16 {
        let m = u16::from_le_bytes([bm_rest[bi], bm_rest[bi + 1]]);
        let x = merge_idx(t, m);
        let y = u8x16_swizzle(ld16_win(t, r, nr), x);
        let z = u8x16_swizzle(ld16_win(t, l, nl), v128_not(x));
        v128_store(
            <&mut [u8; 16]>::try_from(&mut out_rest[oi..oi + 16]).unwrap(),
            v128_or(y, z),
        );
        let pc = m.count_ones() as usize;
        nr += pc;
        nl += 16 - pc;
        oi += 16;
        bi += 2;
    }
    let rem = out_rest.len() - oi;
    if rem != 0 {
        let m = tail_bits(&bm_rest[bi..], rem);
        let x = merge_idx(t, m);
        let y = u8x16_swizzle(ld16_win(t, r, nr), x);
        let z = u8x16_swizzle(ld16_win(t, l, nl), v128_not(x));
        nr += m.count_ones() as usize;
        store_exact(t, &mut out_rest[oi..], v128_or(y, z));
    }
    nr
}

#[attune(wasm128, import_intrinsics)]
#[inline(never)]
fn merge_cv_wasm(t: Wasm128Token, out: &mut [u8], bm: &[u8], r: &[u8; WIN16_LEN], p: u8) -> usize {
    let pv = u8x16_splat(p);
    let v15 = u8x16_splat(15);
    let mut nr = 0usize;

    let (out64, out_rest) = out.as_chunks_mut::<64>();
    let (bm_main, bm_rest) = bm.split_at(out64.len() * 8);
    let (bm8, _) = bm_main.as_chunks::<8>();
    for (o, b) in out64.iter_mut().zip(bm8) {
        let rb = nr & 0xFFFF;
        let rwin: &[u8; 80] = r[rb..rb + 80].try_into().unwrap();
        let r0 = v128_load(<&[u8; 16]>::try_from(&rwin[0..16]).unwrap());

        let w0 = u32::from_le_bytes(b[0..4].try_into().unwrap());
        let w1 = u32::from_le_bytes(b[4..8].try_into().unwrap());
        let m0 = w0 as u16;
        let m1 = (w0 >> 16) as u16;
        let m2 = w1 as u16;
        let m3 = (w1 >> 16) as u16;

        let pc0 = m0.count_ones() as usize;
        let pc1 = m1.count_ones() as usize;
        let pc2 = m2.count_ones() as usize;
        let pc3 = m3.count_ones() as usize;
        let o1 = pc0;
        let o2 = o1 + pc1;
        let o3 = o2 + pc2;

        let x0 = merge_idx(t, m0);
        let v0 = v128_or(u8x16_swizzle(r0, x0), v128_andnot(pv, u8x16_le(x0, v15)));
        v128_store(<&mut [u8; 16]>::try_from(&mut o[0..16]).unwrap(), v0);

        let x1 = merge_idx(t, m1);
        let r1 = v128_load(<&[u8; 16]>::try_from(&rwin[o1..o1 + 16]).unwrap());
        let v1 = v128_or(u8x16_swizzle(r1, x1), v128_andnot(pv, u8x16_le(x1, v15)));
        v128_store(<&mut [u8; 16]>::try_from(&mut o[16..32]).unwrap(), v1);

        let x2 = merge_idx(t, m2);
        let r2 = v128_load(<&[u8; 16]>::try_from(&rwin[o2..o2 + 16]).unwrap());
        let v2 = v128_or(u8x16_swizzle(r2, x2), v128_andnot(pv, u8x16_le(x2, v15)));
        v128_store(<&mut [u8; 16]>::try_from(&mut o[32..48]).unwrap(), v2);

        let x3 = merge_idx(t, m3);
        let r3 = v128_load(<&[u8; 16]>::try_from(&rwin[o3..o3 + 16]).unwrap());
        let v3 = v128_or(u8x16_swizzle(r3, x3), v128_andnot(pv, u8x16_le(x3, v15)));
        v128_store(<&mut [u8; 16]>::try_from(&mut o[48..64]).unwrap(), v3);

        nr += o3 + pc3;
    }

    let (mut oi, mut bi) = (0usize, 0usize);
    while out_rest.len() - oi >= 16 {
        let m = u16::from_le_bytes([bm_rest[bi], bm_rest[bi + 1]]);
        let x = merge_idx(t, m);
        let y = u8x16_swizzle(ld16_win(t, r, nr), x);
        let v = v128_or(y, v128_andnot(pv, u8x16_le(x, v15)));
        v128_store(
            <&mut [u8; 16]>::try_from(&mut out_rest[oi..oi + 16]).unwrap(),
            v,
        );
        nr += m.count_ones() as usize;
        oi += 16;
        bi += 2;
    }
    let rem = out_rest.len() - oi;
    if rem != 0 {
        let m = tail_bits(&bm_rest[bi..], rem);
        let x = merge_idx(t, m);
        let y = u8x16_swizzle(ld16_win(t, r, nr), x);
        let v = v128_or(y, v128_andnot(pv, u8x16_le(x, v15)));
        nr += m.count_ones() as usize;
        store_exact(t, &mut out_rest[oi..], v);
    }
    nr
}

#[attune(wasm128, import_intrinsics)]
#[inline(never)]
fn merge_cc_wasm(t: Wasm128Token, out: &mut [u8], bm: &[u8], p: u8, q: u8) {
    let pv = u8x16_splat(p);
    let diff = v128_xor(pv, u8x16_splat(q));
    let bits = u64x2_splat(0x8040_2010_0804_0201);

    let (out32, out_rest) = out.as_chunks_mut::<32>();
    let (bm_main, bm_rest) = bm.split_at(out32.len() * 4);
    let (bm4, _) = bm_main.as_chunks::<4>();
    for (o, b) in out32.iter_mut().zip(bm4) {
        let v = v128_load32_zero(b);
        let s0 = i8x16_shuffle::<0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1>(v, v);
        let s1 = i8x16_shuffle::<2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3>(v, v);
        let m0 = u8x16_eq(v128_and(s0, bits), bits);
        let m1 = u8x16_eq(v128_and(s1, bits), bits);
        v128_store(
            <&mut [u8; 16]>::try_from(&mut o[0..16]).unwrap(),
            v128_xor(pv, v128_and(diff, m0)),
        );
        v128_store(
            <&mut [u8; 16]>::try_from(&mut o[16..32]).unwrap(),
            v128_xor(pv, v128_and(diff, m1)),
        );
    }

    let (mut oi, mut bi) = (0usize, 0usize);
    if out_rest.len() >= 16 {
        let b2: &[u8; 2] = bm_rest[0..2].try_into().unwrap();
        let v = v128_load16_splat(b2);
        let spread = i8x16_shuffle::<0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1>(v, v);
        let mask = u8x16_eq(v128_and(spread, bits), bits);
        v128_store(
            <&mut [u8; 16]>::try_from(&mut out_rest[0..16]).unwrap(),
            v128_xor(pv, v128_and(diff, mask)),
        );
        oi = 16;
        bi = 2;
    }
    let rem = out_rest.len() - oi;
    if rem != 0 {
        let m = tail_bits(&bm_rest[bi..], rem);
        let v = u32x4_splat(u32::from(m));
        let spread = i8x16_shuffle::<0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1>(v, v);
        let mask = u8x16_eq(v128_and(spread, bits), bits);
        store_exact(t, &mut out_rest[oi..], v128_xor(pv, v128_and(diff, mask)));
    }
}

/// Maps 16 `D`-bit codes through `lut` using zeroing `u8x16_swizzle`.
/// - `D <= 4`: 1 reg (`tab0`)
/// - `D == 5`: 2 regs (`tab0, tab1`)
/// - `D == 6`: 4 regs (`tab0..tab3`) + 3 offsets (`-16, -32, -48`)
/// - `D == 7`: `tab0..tab3` in regs for low half + `code - 64` reusing the SAME `-16/-32/-48`
///   offsets with L1D loads of `lut_hi[0..4]` (keeps total XMM pressure <= 13 regs, zero spills!).
#[attune(wasm128, import_intrinsics)]
#[inline(always)]
fn lut_lookup<const D: usize>(
    _t: Wasm128Token,
    code: v128,
    tabs: [v128; 4],
    lut_lo: &[[u8; 16]; 4],
    lut_hi: Option<&[[u8; 16]; 4]>,
) -> v128 {
    let mut sym = u8x16_swizzle(tabs[0], code);
    if D == 5 {
        sym = v128_or(
            sym,
            u8x16_swizzle(tabs[1], i8x16_sub(code, u8x16_splat(16))),
        );
    } else if D == 6 {
        let m16 = u8x16_splat(16);
        let m32 = u8x16_splat(32);
        let m48 = u8x16_splat(48);
        sym = v128_or(sym, u8x16_swizzle(tabs[1], i8x16_sub(code, m16)));
        sym = v128_or(sym, u8x16_swizzle(tabs[2], i8x16_sub(code, m32)));
        sym = v128_or(sym, u8x16_swizzle(tabs[3], i8x16_sub(code, m48)));
    } else if D == 7
        && let Some(hi) = lut_hi
    {
        // Keep only `tab0` pinned in reg for `D == 7` so total XMM pressure stays <= 14 regs
        // on x86-64 V8 (zero XMM spills!), while reusing `-16/-32/-48` for both halves.
        let m16 = u8x16_splat(16);
        let m32 = u8x16_splat(32);
        let m48 = u8x16_splat(48);
        sym = v128_or(
            sym,
            u8x16_swizzle(v128_load(&lut_lo[1]), i8x16_sub(code, m16)),
        );
        sym = v128_or(
            sym,
            u8x16_swizzle(v128_load(&lut_lo[2]), i8x16_sub(code, m32)),
        );
        sym = v128_or(
            sym,
            u8x16_swizzle(v128_load(&lut_lo[3]), i8x16_sub(code, m48)),
        );
        let c_hi = i8x16_sub(code, u8x16_splat(64));
        sym = v128_or(sym, u8x16_swizzle(v128_load(&hi[0]), c_hi));
        sym = v128_or(sym, u8x16_swizzle(v128_load(&hi[1]), i8x16_sub(c_hi, m16)));
        sym = v128_or(sym, u8x16_swizzle(v128_load(&hi[2]), i8x16_sub(c_hi, m32)));
        sym = v128_or(sym, u8x16_swizzle(v128_load(&hi[3]), i8x16_sub(c_hi, m48)));
    }
    sym
}

/// Vertical unpacker for depth `D` (`2..=7`), `QN = LN / 16` (`4` for V512, `1` for V128),
/// `OB = 8 * QN`, `SB = D * QN`.
///
/// Using fixed-size `as_chunks::<OB>()` / `as_chunks::<SB>()` eliminates entry `i32.div_u`
/// and every inner bounds check (`br_table`) across `q in 0..QN` and `S in 0..8`.
#[attune(wasm128, import_intrinsics)]
#[inline(never)]
fn vert_unpack_d<const D: usize, const QN: usize, const OB: usize, const SB: usize>(
    t: Wasm128Token,
    out: &mut [u8],
    src: &[u8],
    lut: &[u8],
) {
    let lut_lo: &[[u8; 16]; 4] = lut[0..64].as_chunks::<16>().0.try_into().unwrap();
    let tab0 = v128_load(&lut_lo[0]);
    let tab1 = if D == 5 || D == 6 {
        v128_load(&lut_lo[1])
    } else {
        tab0
    };
    let tab2 = if D == 6 { v128_load(&lut_lo[2]) } else { tab0 };
    let tab3 = if D == 6 { v128_load(&lut_lo[3]) } else { tab0 };
    let lut_hi: Option<&[[u8; 16]; 4]> = if D == 7 {
        Some(lut[64..128].as_chunks::<16>().0.try_into().unwrap())
    } else {
        None
    };
    let mask = u8x16_splat(((1u32 << D) - 1) as u8);

    let (out16, _) = out.as_chunks_mut::<16>();
    let (src16, _) = src.as_chunks::<16>();
    let (out_blks, _) = out16.as_chunks_mut::<OB>();
    let (src_blks, _) = src16.as_chunks::<SB>();

    for (ob, sb) in out_blks.iter_mut().zip(src_blks.iter()) {
        for q in 0..QN {
            let mut c_cur = v128_load(&sb[q]);
            unroll8!(S => {
                let bit = S * D;
                let b0 = bit >> 3;
                let r0 = (bit & 7) as u32;
                let prev_end_col = if S == 0 {
                    0
                } else {
                    let pb = (S - 1) * D;
                    (pb >> 3) + usize::from(((pb & 7) + D) > 8)
                };
                if b0 > prev_end_col {
                    c_cur = v128_load(&sb[b0 * QN + q]);
                }
                let code = if r0 == 0 {
                    v128_and(c_cur, mask)
                } else if r0 + (D as u32) == 8 {
                    u8x16_shr(c_cur, r0)
                } else if r0 + (D as u32) < 8 {
                    v128_and(u16x8_shr(c_cur, r0), mask)
                } else {
                    let c_next = v128_load(&sb[(b0 + 1) * QN + q]);
                    let lo_mask = ((1u32 << (8 - r0)) - 1) as u8;
                    let hi_mask = (((1u32 << D) - 1) as u8) & !lo_mask;
                    let lo = u8x16_shr(c_cur, r0);
                    let hi = v128_and(i16x8_shl(c_next, 8 - r0), u8x16_splat(hi_mask));
                    c_cur = c_next;
                    v128_or(lo, hi)
                };
                let sym = lut_lookup::<D>(t, code, [tab0, tab1, tab2, tab3], lut_lo, lut_hi);
                v128_store(&mut ob[S * QN + q], sym);
            });
        }
    }
}

#[attune(wasm128, import_intrinsics)]
fn vert_unpack_wasm(t: Wasm128Token, out: &mut [u8], src: &[u8], d: usize, wide: bool, lut: &[u8]) {
    match (d, wide) {
        (2, true) => vert_unpack_d::<2, 4, 32, 8>(t, out, src, lut),
        (3, true) => vert_unpack_d::<3, 4, 32, 12>(t, out, src, lut),
        (4, true) => vert_unpack_d::<4, 4, 32, 16>(t, out, src, lut),
        (5, true) => vert_unpack_d::<5, 4, 32, 20>(t, out, src, lut),
        (6, true) => vert_unpack_d::<6, 4, 32, 24>(t, out, src, lut),
        (7, true) => vert_unpack_d::<7, 4, 32, 28>(t, out, src, lut),
        (2, false) => vert_unpack_d::<2, 1, 8, 2>(t, out, src, lut),
        (3, false) => vert_unpack_d::<3, 1, 8, 3>(t, out, src, lut),
        (4, false) => vert_unpack_d::<4, 1, 8, 4>(t, out, src, lut),
        (5, false) => vert_unpack_d::<5, 1, 8, 5>(t, out, src, lut),
        (6, false) => vert_unpack_d::<6, 1, 8, 6>(t, out, src, lut),
        (7, false) => vert_unpack_d::<7, 1, 8, 7>(t, out, src, lut),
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

/// Fast natural-layout scalar tail for `< 16` symbols (zero SIMD setup).
#[inline(always)]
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

#[attune(wasm128, import_intrinsics)]
fn nat_unpack_wasm(t: Wasm128Token, out: &mut [u8], src: &[u8], d: usize, lut: &[u8]) {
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

#[attune(wasm128, import_intrinsics)]
#[inline(never)]
fn nat_loop_d4(_t: Wasm128Token, out: &mut [u8], src: &[u8], lut: &[u8]) {
    let t0 = v128_load(<&[u8; 16]>::try_from(&lut[0..16]).unwrap());
    let m0f = u8x16_splat(0x0f);
    let (out16, out_tail) = out.as_chunks_mut::<16>();
    let (src8, _) = src.as_chunks::<8>();
    for (o, s) in out16.iter_mut().zip(src8) {
        let raw = v128_load64_zero(s);
        let lo = v128_and(raw, m0f);
        let hi = u8x16_shr(raw, 4);
        let code = i8x16_shuffle::<0, 16, 1, 17, 2, 18, 3, 19, 4, 20, 5, 21, 6, 22, 7, 23>(lo, hi);
        v128_store(o, u8x16_swizzle(t0, code));
    }
    if !out_tail.is_empty() {
        nat_unpack_tail(out_tail, &src[out16.len() * 8..], 4, lut);
    }
}

#[attune(wasm128, import_intrinsics)]
#[inline(never)]
fn nat_loop<const D: usize>(t: Wasm128Token, out: &mut [u8], src: &[u8], lut: &[u8]) {
    let idx0 = v128_load(&NAT_TABS.idx[D][0]);
    let idx1 = v128_load(&NAT_TABS.idx[D][1]);
    let mul0 = v128_load(&NAT_TABS.mul[D][0]);
    let mul1 = v128_load(&NAT_TABS.mul[D][1]);
    let mask = u8x16_splat(((1u32 << D) - 1) as u8);
    let lut_lo: &[[u8; 16]; 4] = lut[0..64].as_chunks::<16>().0.try_into().unwrap();
    let tab0 = v128_load(&lut_lo[0]);
    let tab1 = if D == 5 || D == 6 {
        v128_load(&lut_lo[1])
    } else {
        tab0
    };
    let tab2 = if D == 6 { v128_load(&lut_lo[2]) } else { tab0 };
    let tab3 = if D == 6 { v128_load(&lut_lo[3]) } else { tab0 };
    let lut_hi: Option<&[[u8; 16]; 4]> = if D == 7 {
        Some(lut[64..128].as_chunks::<16>().0.try_into().unwrap())
    } else {
        None
    };

    let step = 2 * D;
    let n = out.len();
    let slen = src.len();
    let mut o = 0usize;
    let mut s = 0usize;

    macro_rules! nat_step16 {
        ($raw:expr) => {{
            let lo16 = i16x8_mul(u8x16_swizzle($raw, idx0), mul0);
            let hi16 = i16x8_mul(u8x16_swizzle($raw, idx1), mul1);
            let packed = i8x16_shuffle::<1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31>(
                lo16, hi16,
            );
            let code = v128_and(packed, mask);
            let sym = lut_lookup::<D>(t, code, [tab0, tab1, tab2, tab3], lut_lo, lut_hi);
            v128_store(<&mut [u8; 16]>::try_from(&mut out[o..o + 16]).unwrap(), sym);
            o += 16;
            s += step;
        }};
    }

    while o + 16 <= n && s + 16 <= slen {
        let raw = v128_load(<&[u8; 16]>::try_from(&src[s..s + 16]).unwrap());
        nat_step16!(raw);
    }
    while o + 16 <= n {
        let raw = if D == 2 {
            v128_load32_zero(<&[u8; 4]>::try_from(&src[s..s + 4]).unwrap())
        } else if D == 3 {
            let lo = u32::from_le_bytes(src[s..s + 4].try_into().unwrap());
            let hi = u16::from_le_bytes(src[s + 4..s + 6].try_into().unwrap());
            u64x2(u64::from(lo) | (u64::from(hi) << 32), 0)
        } else {
            let lo = u64::from_le_bytes(src[s..s + 8].try_into().unwrap());
            let hi = u64::from_le_bytes(src[s + step - 8..s + step].try_into().unwrap())
                >> ((16 - step) * 8);
            u64x2(lo, hi)
        };
        nat_step16!(raw);
    }
    if o < n {
        nat_unpack_tail(&mut out[o..], &src[s..], D, lut);
    }
}

#[attune(wasm128, import_intrinsics)]
#[inline(never)]
fn copy_flat_wasm(_t: Wasm128Token, out: &mut [u8], src: &[u8]) {
    let (out32, out_rem) = out.as_chunks_mut::<32>();
    let (src32, src_rem) = src.as_chunks::<32>();
    for (o, s) in out32.iter_mut().zip(src32) {
        let a = v128_load(<&[u8; 16]>::try_from(&s[0..16]).unwrap());
        let b = v128_load(<&[u8; 16]>::try_from(&s[16..32]).unwrap());
        v128_store(<&mut [u8; 16]>::try_from(&mut o[0..16]).unwrap(), a);
        v128_store(<&mut [u8; 16]>::try_from(&mut o[16..32]).unwrap(), b);
    }
    if !out_rem.is_empty() {
        out_rem.copy_from_slice(src_rem);
    }
}
