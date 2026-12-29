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

// Pure-safe (`#![forbid(unsafe_code)]`) WASM128 PivCo encode kernels via `archmage`.
//
// Key WASM128 microarchitecture choices:
// - `gather_wasm`: packs 16 symbol->rank lookups into 128-bit `v128_store` + in-register
//   `u8x16_max` (zero store-to-load stalls, zero bounds checks via `as_chunks::<16>()`).
// - `part_full_wasm` & `part_right_wasm`: 32-rank unrolled loop using 16-lane `P16A`/`P16B`
//   (12 KiB L1D footprint) so each 16 ranks uses ONE dynamic `u8x16_swizzle` + ONE constant
//   reverse `i8x16_shuffle` + 128-bit `v128_store` into fixed 32-byte windows (zero inner
//   bounds checks and zero XMM->GPR lane extracts).
// - `vert_pack_wasm`: specialized `<D, QN>` (`QN=4` for V512, `QN=1` for V128) with
//   `i16x8_shl` wherever `sh + D <= 8` to avoid x86-64 byte-shift masking.

use archmage::prelude::*;

use super::vert_split;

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

/// 16-lane partition compaction tables (`P16A[m0] | P16B[m1][pc0..pc0+16]`):
/// left lanes (`rank <= thr`) compacted forward from lane 0,
/// right lanes (`rank > thr`) compacted backward from lane 15.
#[repr(align(16))]
struct AlignedP16A([[u8; 16]; 256]);

#[repr(align(16))]
struct AlignedP16B([[u8; 32]; 256]);

const fn make_p16_tabs() -> ([[u8; 16]; 256], [[u8; 32]; 256]) {
    let mut ta = [[0u8; 16]; 256];
    let mut tb = [[0u8; 32]; 256];
    let mut m = 0usize;
    while m < 256 {
        let (mut al, mut ar, mut bl, mut br) = (0usize, 15usize, 8usize, 15usize);
        let mut k = 0usize;
        while k < 8 {
            if (m >> k) & 1 != 0 {
                ta[m][ar] = k as u8;
                tb[m][br] = (8 + k) as u8;
                ar -= 1;
                br -= 1;
            } else {
                ta[m][al] = k as u8;
                tb[m][bl] = (8 + k) as u8;
                al += 1;
                bl += 1;
            }
            k += 1;
        }
        m += 1;
    }
    (ta, tb)
}

const P16_TABS: ([[u8; 16]; 256], [[u8; 32]; 256]) = make_p16_tabs();
static P16A: AlignedP16A = AlignedP16A(P16_TABS.0);
static P16B: AlignedP16B = AlignedP16B(P16_TABS.1);

#[attune(wasm128, import_intrinsics)]
#[inline(always)]
fn u8x16_le_mask(_t: Wasm128Token, v: v128, tv: v128, zero: v128) -> u16 {
    u8x16_bitmask(u8x16_eq(u8x16_sub_sat(v, tv), zero))
}

#[attune(wasm128, import_intrinsics)]
#[inline(always)]
fn p16_wasm(_t: Wasm128Token, v: v128, m: u16) -> v128 {
    let m0 = (m & 0xFF) as usize;
    let m1 = (m >> 8) as usize;
    let pc0 = ((m0 as u32).count_ones() as usize).min(8);
    let a = v128_load(&P16A.0[m0]);
    let b = v128_load(<&[u8; 16]>::try_from(&P16B.0[m1][pc0..pc0 + 16]).unwrap());
    u8x16_swizzle(v, v128_or(a, b))
}

#[attune(wasm128, import_intrinsics)]
#[inline(always)]
fn rev16(_t: Wasm128Token, v: v128) -> v128 {
    i8x16_shuffle::<15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0>(v, v)
}

/// Sets `ranks[i] = s2r[src[i]]` and returns the largest rank written.
///
/// Builds a 512-byte shifted high-byte table in 16 WASM128 steps, then performs 8 pairwise
/// `u16` lookups per 16 bytes packed into one `v128_store` + in-register `u8x16_max`.
#[attune(wrap, import_intrinsics)]
pub(crate) fn gather_wasm(_t: Wasm128Token, ranks: &mut [u8], src: &[u8], s2r: &[u8; 256]) -> u8 {
    let mut hi_bytes = [0u8; 512];
    let (s2r16, _) = s2r.as_chunks::<16>();
    let (hi32, _) = hi_bytes.as_chunks_mut::<32>();
    for (s, h) in s2r16.iter().zip(hi32.iter_mut()) {
        let v = v128_load(s);
        let lo = i16x8_shl(u16x8_extend_low_u8x16(v), 8);
        let hi = i16x8_shl(u16x8_extend_high_u8x16(v), 8);
        v128_store(<&mut [u8; 16]>::try_from(&mut h[0..16]).unwrap(), lo);
        v128_store(<&mut [u8; 16]>::try_from(&mut h[16..32]).unwrap(), hi);
    }
    let hi: &[u16; 256] = bytemuck::cast_ref(&hi_bytes);

    let n = src.len();
    let (r_chunks, r_tail) = ranks[..n].as_chunks_mut::<16>();
    let (s_chunks, s_tail) = src.as_chunks::<16>();
    let mut maxv = u8x16_splat(0);
    for (dst, s) in r_chunks.iter_mut().zip(s_chunks) {
        let w0 = u16::from(s2r[usize::from(s[0])]) + hi[usize::from(s[1])];
        let w1 = u16::from(s2r[usize::from(s[2])]) + hi[usize::from(s[3])];
        let w2 = u16::from(s2r[usize::from(s[4])]) + hi[usize::from(s[5])];
        let w3 = u16::from(s2r[usize::from(s[6])]) + hi[usize::from(s[7])];
        let w4 = u16::from(s2r[usize::from(s[8])]) + hi[usize::from(s[9])];
        let w5 = u16::from(s2r[usize::from(s[10])]) + hi[usize::from(s[11])];
        let w6 = u16::from(s2r[usize::from(s[12])]) + hi[usize::from(s[13])];
        let w7 = u16::from(s2r[usize::from(s[14])]) + hi[usize::from(s[15])];
        let v = u32x4(
            u32::from(w0) | (u32::from(w1) << 16),
            u32::from(w2) | (u32::from(w3) << 16),
            u32::from(w4) | (u32::from(w5) << 16),
            u32::from(w6) | (u32::from(w7) << 16),
        );
        v128_store(dst, v);
        maxv = u8x16_max(maxv, v);
    }
    let v = u8x16_max(
        maxv,
        i8x16_shuffle::<8, 9, 10, 11, 12, 13, 14, 15, 0, 1, 2, 3, 4, 5, 6, 7>(maxv, maxv),
    );
    let v = u8x16_max(
        v,
        i8x16_shuffle::<4, 5, 6, 7, 0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3>(v, v),
    );
    let v = u8x16_max(
        v,
        i8x16_shuffle::<2, 3, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1>(v, v),
    );
    let v = u8x16_max(
        v,
        i8x16_shuffle::<1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0>(v, v),
    );
    let mut mx = u8x16_extract_lane::<0>(v);
    for (dst, &s) in r_tail.iter_mut().zip(s_tail) {
        let r = s2r[usize::from(s)];
        *dst = r;
        mx = mx.max(r);
    }
    mx
}

/// Writes only the bitmap of `rank > thr` and returns the right count.
#[attune(wrap, import_intrinsics)]
#[inline(never)]
pub(crate) fn part_none_wasm(
    t: Wasm128Token,
    n: usize,
    ranks: &[u8],
    bm: &mut [u8],
    thr: u8,
) -> usize {
    let ranks = &ranks[..n];
    let bm = &mut bm[..n.div_ceil(8)];
    let tv = u8x16_splat(thr);
    let zero = u8x16_splat(0);
    let mut nr = 0usize;

    let (r32, mut r_rem) = ranks.as_chunks::<32>();
    let (b_head, mut b_rem) = bm.split_at_mut(r32.len() * 4);
    let (b4, _) = b_head.as_chunks_mut::<4>();
    for (b, r) in b4.iter_mut().zip(r32) {
        let r0: &[u8; 16] = r[0..16].try_into().unwrap();
        let r1: &[u8; 16] = r[16..32].try_into().unwrap();
        let m0 = u32::from(u8x16_le_mask(t, v128_load(r0), tv, zero));
        let m1 = u32::from(u8x16_le_mask(t, v128_load(r1), tv, zero));
        let bits = !(m0 | (m1 << 16));
        *b = bits.to_le_bytes();
        nr += bits.count_ones() as usize;
    }
    if let Some((r16, tail)) = r_rem.split_first_chunk::<16>() {
        let bits = !u8x16_le_mask(t, v128_load(r16), tv, zero);
        let (b2, bt) = b_rem.split_at_mut(2);
        b2.copy_from_slice(&bits.to_le_bytes());
        nr += bits.count_ones() as usize;
        r_rem = tail;
        b_rem = bt;
    }
    if let Some((r8, tail)) = r_rem.split_first_chunk::<8>() {
        let bits = !(u8x16_le_mask(t, v128_load64_zero(r8), tv, zero) as u8);
        b_rem[0] = bits;
        nr += bits.count_ones() as usize;
        r_rem = tail;
        b_rem = &mut b_rem[1..];
    }
    if !r_rem.is_empty() {
        let mut m = 0u8;
        for (k, &r) in r_rem.iter().enumerate() {
            if r > thr {
                m |= 1 << k;
                nr += 1;
            }
        }
        b_rem[0] = m;
    }
    nr
}

/// Partitions `ranks` by `rank > thr` into `right`, writing the bitmap without compacting left.
#[attune(wrap, import_intrinsics)]
#[inline(never)]
pub(crate) fn part_right_wasm(
    t: Wasm128Token,
    n: usize,
    ranks: &[u8],
    right: &mut [u8],
    bm: &mut [u8],
    thr: u8,
) -> usize {
    assert!(n <= u16::MAX as usize);
    assert!(n <= ranks.len());
    assert!(n + 64 <= right.len());
    assert!(n.div_ceil(8) + 8 <= bm.len());
    let tv = u8x16_splat(thr);
    let zero = u8x16_splat(0);
    let mut nr = 0usize;
    let mut i = 0usize;
    let mut bi = 0usize;

    let r_lim = right.len() - 32;
    let steps = n >> 5;
    let (r32, _) = ranks[..steps * 32].as_chunks::<32>();
    let (b4, _) = bm[..steps * 4].as_chunks_mut::<4>();
    for (r, b) in r32.iter().zip(b4.iter_mut()) {
        let v0 = v128_load(<&[u8; 16]>::try_from(&r[0..16]).unwrap());
        let v1 = v128_load(<&[u8; 16]>::try_from(&r[16..32]).unwrap());
        let m0 = !u8x16_le_mask(t, v0, tv, zero);
        let m1 = !u8x16_le_mask(t, v1, tv, zero);
        let bits = u32::from(m0) | (u32::from(m1) << 16);
        *b = bits.to_le_bytes();
        let pc0 = (m0.count_ones() as usize).min(16);
        let rr = nr.min(r_lim);
        let rwin: &mut [u8; 32] = (&mut right[rr..rr + 32]).try_into().unwrap();
        let c0 = rev16(t, p16_wasm(t, v0, m0));
        v128_store(<&mut [u8; 16]>::try_from(&mut rwin[0..16]).unwrap(), c0);
        let c1 = rev16(t, p16_wasm(t, v1, m1));
        v128_store(
            <&mut [u8; 16]>::try_from(&mut rwin[pc0..pc0 + 16]).unwrap(),
            c1,
        );
        nr += bits.count_ones() as usize;
        i += 32;
        bi += 4;
    }
    if i + 16 <= n {
        let v = v128_load(<&[u8; 16]>::try_from(&ranks[i..i + 16]).unwrap());
        let m = !u8x16_le_mask(t, v, tv, zero);
        bm[bi..bi + 2].copy_from_slice(&m.to_le_bytes());
        let c = rev16(t, p16_wasm(t, v, m));
        v128_store(
            <&mut [u8; 16]>::try_from(&mut right[nr..nr + 16]).unwrap(),
            c,
        );
        nr += m.count_ones() as usize;
        i += 16;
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

/// Partitions `ranks` in place (`rank <= thr` -> left in `ranks`, `rank > thr` -> `right`).
#[attune(wrap, import_intrinsics)]
#[inline(never)]
pub(crate) fn part_full_wasm(
    t: Wasm128Token,
    n: usize,
    ranks: &mut [u8],
    right: &mut [u8],
    bm: &mut [u8],
    thr: u8,
) -> usize {
    assert!(n <= u16::MAX as usize);
    assert!(n + 64 <= ranks.len());
    assert!(n + 64 <= right.len());
    assert!(n.div_ceil(8) + 8 <= bm.len());
    let tv = u8x16_splat(thr);
    let zero = u8x16_splat(0);
    let (mut i, mut nl, mut nr, mut bi) = (0usize, 0usize, 0usize, 0usize);

    let l_lim = ranks.len() - 32;
    let r_lim = right.len() - 32;
    let steps = n >> 5;
    let (b4, _) = bm[..steps * 4].as_chunks_mut::<4>();
    for b in b4 {
        let ii = i.min(l_lim);
        let v0 = v128_load(<&[u8; 16]>::try_from(&ranks[ii..ii + 16]).unwrap());
        let v1 = v128_load(<&[u8; 16]>::try_from(&ranks[ii + 16..ii + 32]).unwrap());
        let m0 = !u8x16_le_mask(t, v0, tv, zero);
        let m1 = !u8x16_le_mask(t, v1, tv, zero);
        let bits = u32::from(m0) | (u32::from(m1) << 16);
        *b = bits.to_le_bytes();
        let pc0 = (m0.count_ones() as usize).min(16);
        let l1 = 16 - pc0;
        let ll = nl.min(l_lim);
        let rr = nr.min(r_lim);
        let lwin: &mut [u8; 32] = (&mut ranks[ll..ll + 32]).try_into().unwrap();
        let rwin: &mut [u8; 32] = (&mut right[rr..rr + 32]).try_into().unwrap();
        let c0 = p16_wasm(t, v0, m0);
        v128_store(<&mut [u8; 16]>::try_from(&mut lwin[0..16]).unwrap(), c0);
        v128_store(
            <&mut [u8; 16]>::try_from(&mut rwin[0..16]).unwrap(),
            rev16(t, c0),
        );
        let c1 = p16_wasm(t, v1, m1);
        v128_store(
            <&mut [u8; 16]>::try_from(&mut lwin[l1..l1 + 16]).unwrap(),
            c1,
        );
        v128_store(
            <&mut [u8; 16]>::try_from(&mut rwin[pc0..pc0 + 16]).unwrap(),
            rev16(t, c1),
        );
        let pc = bits.count_ones() as usize;
        nr += pc;
        nl += 32 - pc;
        i += 32;
        bi += 4;
    }
    if i + 16 <= n {
        let v = v128_load(<&[u8; 16]>::try_from(&ranks[i..i + 16]).unwrap());
        let m = !u8x16_le_mask(t, v, tv, zero);
        bm[bi..bi + 2].copy_from_slice(&m.to_le_bytes());
        let c = p16_wasm(t, v, m);
        v128_store(
            <&mut [u8; 16]>::try_from(&mut ranks[nl..nl + 16]).unwrap(),
            c,
        );
        v128_store(
            <&mut [u8; 16]>::try_from(&mut right[nr..nr + 16]).unwrap(),
            rev16(t, c),
        );
        let pc = m.count_ones() as usize;
        nr += pc;
        nl += 16 - pc;
        i += 16;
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

#[attune(wasm128, import_intrinsics)]
#[inline(never)]
fn vert_pack_d<const D: usize, const QN: usize>(
    _t: Wasm128Token,
    dst: &mut [u8],
    ranks: &[u8],
    base: u8,
) {
    let bias = u8x16_splat(base);
    let mask = u8x16_splat(((1u32 << D) - 1) as u8);
    let (in16, _) = ranks.as_chunks::<16>();
    let (out16, _) = dst.as_chunks_mut::<16>();
    for (ob, ib) in out16
        .chunks_exact_mut(D * QN)
        .zip(in16.chunks_exact(8 * QN))
    {
        for q in 0..QN {
            let mut cols = [u8x16_splat(0); 8];
            unroll8!(S => {
                let bit = S * D;
                let j = bit >> 3;
                let o = (bit & 7) as u32;
                let v = v128_and(i8x16_sub(v128_load(&ib[S * QN + q]), bias), mask);
                if o == 0 {
                    cols[j] = v;
                } else if o + (D as u32) <= 8 {
                    // `v` is masked to low `D` bits and `o + D <= 8`, so `i16x8_shl` cannot
                    // bleed across byte lanes (saves byte-shift mask on x86-64).
                    cols[j] = v128_or(cols[j], i16x8_shl(v, o));
                } else {
                    cols[j] = v128_or(cols[j], i8x16_shl(v, o));
                    cols[j + 1] = u8x16_shr(v, 8 - o);
                }
            });
            for (j, &c) in cols.iter().enumerate().take(D) {
                v128_store(&mut ob[j * QN + q], c);
            }
        }
    }
}

#[inline(always)]
fn pack8_swar(x: u64, d: usize) -> u64 {
    let p1 = (x & 0x00ff_00ff_00ff_00ff) | (((x >> 8) & 0x00ff_00ff_00ff_00ff) << d);
    let p2 = (p1 & 0x0000_ffff_0000_ffff) | (((p1 >> 16) & 0x0000_ffff_0000_ffff) << (2 * d));
    (p2 & 0x0000_0000_ffff_ffff) | ((p2 >> 32) << (4 * d))
}

#[inline(always)]
fn store_le_upto7(mut dst: &mut [u8], mut w: u64) {
    debug_assert!(dst.len() <= 7);
    if dst.len() & 4 != 0 {
        let (head, tail) = dst.split_at_mut(4);
        head.copy_from_slice(&(w as u32).to_le_bytes());
        dst = tail;
        w >>= 32;
    }
    if dst.len() & 2 != 0 {
        let (head, tail) = dst.split_at_mut(2);
        head.copy_from_slice(&(w as u16).to_le_bytes());
        dst = tail;
        w >>= 16;
    }
    if dst.len() & 1 != 0 {
        dst[0] = w as u8;
    }
}

#[attune(wasm128, import_intrinsics)]
#[inline(never)]
fn nat_pack_wasm(_t: Wasm128Token, dst: &mut [u8], ranks: &[u8], d: usize, base: u8) {
    let n = ranks.len();
    if n == 0 {
        return;
    }
    let mask_u8 = ((1u32 << d) - 1) as u8;
    let bias = u8x16_splat(base);
    let mask = u8x16_splat(mask_u8);
    let (mut i, mut o) = (0usize, 0usize);

    if d == 4 {
        let (r16, _) = ranks.as_chunks::<16>();
        let (d8, _) = dst.as_chunks_mut::<8>();
        for (out8, r) in d8.iter_mut().zip(r16) {
            let v = v128_and(i8x16_sub(v128_load(r), bias), mask);
            let lo = i8x16_shuffle::<0, 2, 4, 6, 8, 10, 12, 14, 0, 0, 0, 0, 0, 0, 0, 0>(v, v);
            let hi = i8x16_shuffle::<1, 3, 5, 7, 9, 11, 13, 15, 0, 0, 0, 0, 0, 0, 0, 0>(v, v);
            let packed = v128_or(lo, i16x8_shl(hi, 4));
            *out8 = u64x2_extract_lane::<0>(packed).to_le_bytes();
        }
        i = r16.len() * 16;
        o = r16.len() * 8;
    } else {
        while i + 16 <= n && o + d + 8 <= dst.len() {
            let r: &[u8; 16] = ranks[i..i + 16].try_into().unwrap();
            let v = v128_and(i8x16_sub(v128_load(r), bias), mask);
            let w0 = pack8_swar(u64x2_extract_lane::<0>(v), d);
            let w1 = pack8_swar(u64x2_extract_lane::<1>(v), d);
            dst[o..o + 8].copy_from_slice(&w0.to_le_bytes());
            dst[o + d..o + d + 8].copy_from_slice(&w1.to_le_bytes());
            i += 16;
            o += 2 * d;
        }
    }
    while i + 8 <= n {
        let r: &[u8; 8] = ranks[i..i + 8].try_into().unwrap();
        let v = v128_and(i8x16_sub(v128_load64_zero(r), bias), mask);
        let w0 = pack8_swar(u64x2_extract_lane::<0>(v), d);
        if let Some(slot) = dst.get_mut(o..o + 8) {
            slot.copy_from_slice(&w0.to_le_bytes());
        } else {
            store_le_upto7(&mut dst[o..o + d], w0);
        }
        i += 8;
        o += d;
    }
    if i < n {
        let mut acc = 0u64;
        let mut bit = 0u32;
        for &r in &ranks[i..] {
            let c = r.wrapping_sub(base) & mask_u8;
            acc |= u64::from(c) << bit;
            bit += d as u32;
        }
        store_le_upto7(&mut dst[o..], acc);
    }
}

/// Packs the codes of a flat region in PivCo's vertical/natural layout.
#[attune(wrap, import_intrinsics)]
pub(crate) fn pack_wasm(t: Wasm128Token, dst: &mut [u8], ranks: &[u8], d: u8, base: u8) {
    let n = ranks.len();
    if n == 0 {
        return;
    }
    if d == 8 {
        let bias = u8x16_splat(base);
        let (d16, d_tail) = dst[..n].as_chunks_mut::<16>();
        let (r16, r_tail) = ranks.as_chunks::<16>();
        for (o, r) in d16.iter_mut().zip(r16) {
            v128_store(o, i8x16_sub(v128_load(r), bias));
        }
        for (o, &r) in d_tail.iter_mut().zip(r_tail) {
            *o = r.wrapping_sub(base);
        }
        return;
    }
    if !(2..=7).contains(&d) {
        return;
    }
    let du = usize::from(d);
    let dst = &mut dst[..(n * du).div_ceil(8)];
    let (n512, n128) = vert_split(n, d);
    let (dst512, dst) = dst.split_at_mut(n512 * du / 8);
    if n512 > 0 {
        let src512 = &ranks[..n512];
        match du {
            2 => vert_pack_d::<2, 4>(t, dst512, src512, base),
            3 => vert_pack_d::<3, 4>(t, dst512, src512, base),
            4 => vert_pack_d::<4, 4>(t, dst512, src512, base),
            5 => vert_pack_d::<5, 4>(t, dst512, src512, base),
            6 => vert_pack_d::<6, 4>(t, dst512, src512, base),
            7 => vert_pack_d::<7, 4>(t, dst512, src512, base),
            _ => {}
        }
    }
    let ranks = &ranks[n512..];
    let (dst128, dst_nat) = dst.split_at_mut(n128 * du / 8);
    if n128 > 0 {
        let src128 = &ranks[..n128];
        match du {
            2 => vert_pack_d::<2, 1>(t, dst128, src128, base),
            3 => vert_pack_d::<3, 1>(t, dst128, src128, base),
            4 => vert_pack_d::<4, 1>(t, dst128, src128, base),
            5 => vert_pack_d::<5, 1>(t, dst128, src128, base),
            6 => vert_pack_d::<6, 1>(t, dst128, src128, base),
            7 => vert_pack_d::<7, 1>(t, dst128, src128, base),
            _ => {}
        }
    }
    nat_pack_wasm(t, dst_nat, &ranks[n128..], du, base);
}
