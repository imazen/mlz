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
// Modifications by Imazen: Pure safe-Rust (`#![forbid(unsafe_code)]`), full AVX2 V3
// merge + vertical (OP_V512/OP_V128) + natural (OP_NAT) + copy (OP_COPY) decode kernels.

//! Pure safe-Rust x86_64 AVX2 (V3) PivCo decode kernels.

use archmage::prelude::*;

use super::decode::ExecBufs;
use super::scalar::{select_out, select_src_out};
use super::{ARENA_SLACK, OP_CC, OP_COPY, OP_CV, OP_NAT, OP_V128, OP_V512, OP_VV, Op, load16};

macro_rules! unroll8 {
    ($s:ident => $body:block) => {
        unroll8!(@ $s $body 0 1 2 3 4 5 6 7)
    };
    (@ $s:ident $body:block $($v:literal)*) => {
        $({
            let $s: usize = $v;
            $body
        })*
    };
}

static AVX2_SHUF: [[[u8; 16]; 256]; 2] = avx2_merge_tabs();

const fn avx2_merge_tabs() -> [[[u8; 16]; 256]; 2] {
    let mut t = [[[0u8; 16]; 256]; 2];
    let mut m = 0;
    while m < 256 {
        let pop = (m as u32).count_ones() as u8;
        let (mut rs, mut rc) = (0u8, 0u8);
        let mut i = 0;
        while i < 8 {
            if (m >> i) & 1 != 0 {
                (t[0][m][i], rs) = (rs, rs + 1);
            } else {
                (t[0][m][i], rc) = (255 - rc, rc + 1);
            }
            t[0][m][8 + i] = pop;
            i += 1;
        }
        (rs, rc) = (0, 0);
        i = 0;
        while i < 8 {
            if (m >> i) & 1 != 0 {
                (t[1][m][8 + i], rs) = (rs, rs + 1);
            } else {
                (t[1][m][8 + i], rc) = (247 - rc, rc + 1);
            }
            i += 1;
        }
        m += 1;
    }
    t
}

/// Natural-layout AVX2 unpack tables for `D = 2..=7`:
/// `NAT_SHUF[D][0]` = low-8 code byte pairs, `NAT_SHUF[D][1]` = high-8 code byte pairs,
/// `NAT_SHUF[D][2]` = per-lane u16 multipliers shifting each D-bit code to the top of its word.
#[repr(align(32))]
struct NatTab([[[u8; 32]; 3]; 8]);

static NAT_TAB: NatTab = {
    let mut t = [[[0u8; 32]; 3]; 8];
    let mut d = 2usize;
    while d <= 7 {
        let mut l = 0usize;
        while l < 32 {
            let mut e = 0usize;
            while e < 8 {
                let pos = d * e;
                let b = pos >> 3;
                t[d][0][l + 2 * e] = b as u8;
                t[d][0][l + 2 * e + 1] = (b + 1) as u8;
                t[d][1][l + 2 * e] = (d + b) as u8;
                t[d][1][l + 2 * e + 1] = (d + b + 1) as u8;
                let mul = 1u16 << (16 - d - (pos & 7));
                t[d][2][l + 2 * e] = mul as u8;
                t[d][2][l + 2 * e + 1] = (mul >> 8) as u8;
                e += 1;
            }
            l += 16;
        }
        d += 1;
    }
    NatTab(t)
};

/// Fixed 65536 + 32 window so `s[idx & 0xFFFF .. (idx & 0xFFFF) + 16]` is statically in-bounds.
const WIN32_LEN: usize = 65536 + 32;

#[inline(always)]
fn tail_bits_u64(bm: &[u8], off: usize, rem: usize) -> u64 {
    let nb = rem.div_ceil(8);
    let mut w = 0u64;
    for i in 0..nb {
        w |= u64::from(bm[off + i]) << (8 * i);
    }
    w & ((1u64 << rem) - 1)
}

#[inline(always)]
fn load32(b: &[u8], i: usize) -> u32 {
    u32::from_le_bytes(b[i..i + 4].try_into().unwrap())
}

// ============================================================================
// AVX2 V3 Full Executor (merge_vv / merge_cv / merge_cc / V512 / V128 / NAT / COPY)
// ============================================================================

#[attune(wrap, import_intrinsics)]
pub(crate) fn exec_avx2(t: X64V3Token, ops: &[Op], bufs: &mut ExecBufs<'_>) -> Result<(), usize> {
    for (i, op) in ops.iter().enumerate() {
        if !exec_op_avx2(t, bufs, op) {
            return Err(i);
        }
    }
    Ok(())
}

#[attune(v3, import_intrinsics)]
fn shuf16_v3(_t: X64V3Token, m: u32, sh: u32) -> __m128i {
    let a = _mm_loadu_si128(&AVX2_SHUF[0][((m >> sh) & 0xFF) as usize]);
    let b = _mm_loadu_si128(&AVX2_SHUF[1][((m >> (sh + 8)) & 0xFF) as usize]);
    _mm_add_epi8(a, b)
}

#[attune(v3, import_intrinsics)]
fn shuf32_v3(t: X64V3Token, m: u32) -> (__m256i, usize) {
    let lo = shuf16_v3(t, m, 0);
    let hi = shuf16_v3(t, m, 16);
    let x = _mm256_inserti128_si256::<1>(_mm256_castsi128_si256(lo), hi);
    (x, (m & 0xFFFF).count_ones() as usize)
}

#[attune(v3, import_intrinsics)]
fn ld128_win(_t: X64V3Token, s: &[u8; WIN32_LEN], off: usize) -> __m128i {
    let i = off & 0xFFFF;
    let a: &[u8; 16] = s[i..i + 16].try_into().unwrap();
    _mm_loadu_si128(a)
}

#[attune(v3, import_intrinsics)]
fn ld2_win(t: X64V3Token, s: &[u8; WIN32_LEN], off0: usize, off1: usize) -> __m256i {
    let a = ld128_win(t, s, off0);
    let b = ld128_win(t, s, off1);
    _mm256_inserti128_si256::<1>(_mm256_castsi128_si256(a), b)
}

#[attune(v3, import_intrinsics)]
fn ld128_v3(_t: X64V3Token, s: &[u8], off: usize) -> __m128i {
    let a: &[u8; 16] = s[off..off + 16].try_into().unwrap();
    _mm_loadu_si128(a)
}

#[attune(v3, import_intrinsics)]
fn ld256_v3(_t: X64V3Token, s: &[u8], off: usize) -> __m256i {
    let a: &[u8; 32] = s[off..off + 32].try_into().unwrap();
    _mm256_loadu_si256(a)
}

#[attune(v3, import_intrinsics)]
fn st128_v3(_t: X64V3Token, s: &mut [u8], off: usize, v: __m128i) {
    let a: &mut [u8; 16] = (&mut s[off..off + 16]).try_into().unwrap();
    _mm_storeu_si128(a, v);
}

#[attune(v3, import_intrinsics)]
fn st256_v3(_t: X64V3Token, s: &mut [u8], off: usize, v: __m256i) {
    let a: &mut [u8; 32] = (&mut s[off..off + 32]).try_into().unwrap();
    _mm256_storeu_si256(a, v);
}

#[attune(v3, import_intrinsics)]
fn ld2_slice(t: X64V3Token, s: &[u8], off0: usize, off1: usize) -> __m256i {
    let a = ld128_v3(t, s, off0);
    let b = ld128_v3(t, s, off1);
    _mm256_inserti128_si256::<1>(_mm256_castsi128_si256(a), b)
}

#[attune(v3, import_intrinsics)]
fn srl16_v3(_t: X64V3Token, v: __m256i, n: usize) -> __m256i {
    match n {
        1 => _mm256_srli_epi16::<1>(v),
        2 => _mm256_srli_epi16::<2>(v),
        3 => _mm256_srli_epi16::<3>(v),
        4 => _mm256_srli_epi16::<4>(v),
        5 => _mm256_srli_epi16::<5>(v),
        6 => _mm256_srli_epi16::<6>(v),
        7 => _mm256_srli_epi16::<7>(v),
        9 => _mm256_srli_epi16::<9>(v),
        10 => _mm256_srli_epi16::<10>(v),
        11 => _mm256_srli_epi16::<11>(v),
        12 => _mm256_srli_epi16::<12>(v),
        13 => _mm256_srli_epi16::<13>(v),
        14 => _mm256_srli_epi16::<14>(v),
        _ => v,
    }
}

#[attune(v3, import_intrinsics)]
fn sll16_v3(_t: X64V3Token, v: __m256i, n: usize) -> __m256i {
    match n {
        1 => _mm256_slli_epi16::<1>(v),
        2 => _mm256_slli_epi16::<2>(v),
        3 => _mm256_slli_epi16::<3>(v),
        4 => _mm256_slli_epi16::<4>(v),
        5 => _mm256_slli_epi16::<5>(v),
        6 => _mm256_slli_epi16::<6>(v),
        7 => _mm256_slli_epi16::<7>(v),
        _ => v,
    }
}

#[attune(v3, import_intrinsics)]
fn exec_op_avx2(t: X64V3Token, bufs: &mut ExecBufs<'_>, op: &Op) -> bool {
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
            if (vv && lo + WIN32_LEN > src_buf.len())
                || ro + WIN32_LEN > src_buf.len()
                || (vv && lo + k > alen)
                || ro + k > alen
                || out_off + k > out_buf.len()
            {
                return false;
            }
            let out = &mut out_buf[out_off..out_off + k];
            let r: &[u8; WIN32_LEN] = src_buf[ro..ro + WIN32_LEN].try_into().unwrap();
            let nr = if vv {
                let l: &[u8; WIN32_LEN] = src_buf[lo..lo + WIN32_LEN].try_into().unwrap();
                merge_vv_v3(t, out, bm, l, r)
            } else {
                merge_cv_v3(t, out, bm, r, op.p)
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
            merge_cc_v3(t, out, bm, op.p, op.q);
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
            if p + (1 << d) > bufs.r2s.len() {
                return false;
            }
            let lut = &bufs.r2s[p..];
            let Some(out_buf) = select_out(bufs, op.out_bank) else {
                return false;
            };
            let Some(out) = out_buf.get_mut(out_off..out_off + k) else {
                return false;
            };
            vertical_v3(t, out, region, lut, d, wide);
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
            let p = usize::from(op.p);
            if p + (1 << d) > bufs.r2s.len() {
                return false;
            }
            let lut = &bufs.r2s[p..];
            let region = &bufs.input[bm_off..];
            let Some(out_buf) = select_out(bufs, op.out_bank) else {
                return false;
            };
            let Some(out) = out_buf.get_mut(out_off..out_off + k) else {
                return false;
            };
            natural_unpack_v3(t, out, region, lut, d);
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
            copy_flat_v3(t, out, region);
            true
        }
        _ => false,
    }
}

#[attune(v3, import_intrinsics)]
#[inline(never)]
fn merge_vv_v3(
    t: X64V3Token,
    out: &mut [u8],
    bm: &[u8],
    l: &[u8; WIN32_LEN],
    r: &[u8; WIN32_LEN],
) -> usize {
    let k = out.len();
    let ones = _mm256_set1_epi8(-1);
    let (mut li, mut ri) = (0usize, 0usize);

    let (out64, out_rest) = out.as_chunks_mut::<64>();
    let (bm_main, bm_rest) = bm.split_at(out64.len() * 8);
    let (bm8, _) = bm_main.as_chunks::<8>();
    for (o, b) in out64.iter_mut().zip(bm8) {
        let m0 = u32::from_le_bytes(b[0..4].try_into().unwrap());
        let (x0, lo0) = shuf32_v3(t, m0);
        let y0 = _mm256_shuffle_epi8(ld2_win(t, r, ri, ri + lo0), x0);
        let z0 = _mm256_shuffle_epi8(
            ld2_win(t, l, li, li + (16 - lo0)),
            _mm256_xor_si256(x0, ones),
        );
        _mm256_storeu_si256(
            <&mut [u8; 32]>::try_from(&mut o[0..32]).unwrap(),
            _mm256_or_si256(y0, z0),
        );
        let pc0 = m0.count_ones() as usize;
        ri += pc0;
        li += 32 - pc0;

        let m1 = u32::from_le_bytes(b[4..8].try_into().unwrap());
        let (x1, lo1) = shuf32_v3(t, m1);
        let y1 = _mm256_shuffle_epi8(ld2_win(t, r, ri, ri + lo1), x1);
        let z1 = _mm256_shuffle_epi8(
            ld2_win(t, l, li, li + (16 - lo1)),
            _mm256_xor_si256(x1, ones),
        );
        _mm256_storeu_si256(
            <&mut [u8; 32]>::try_from(&mut o[32..64]).unwrap(),
            _mm256_or_si256(y1, z1),
        );
        let pc1 = m1.count_ones() as usize;
        ri += pc1;
        li += 32 - pc1;
    }

    let (mut oi, mut bi) = (0usize, 0usize);
    if out_rest.len() >= 32 {
        let m = load32(bm_rest, 0);
        let (x, lo_pc) = shuf32_v3(t, m);
        let y = _mm256_shuffle_epi8(ld2_win(t, r, ri, ri + lo_pc), x);
        let z = _mm256_shuffle_epi8(
            ld2_win(t, l, li, li + (16 - lo_pc)),
            _mm256_xor_si256(x, ones),
        );
        st256_v3(t, out_rest, 0, _mm256_or_si256(y, z));
        let pc = m.count_ones() as usize;
        ri += pc;
        li += 32 - pc;
        oi = 32;
        bi = 4;
    }
    if out_rest.len() - oi >= 16 {
        let m = u32::from(load16(bm_rest, bi));
        let x = shuf16_v3(t, m, 0);
        let rv = ld128_win(t, r, ri);
        let lv = ld128_win(t, l, li);
        let y = _mm_shuffle_epi8(rv, x);
        let z = _mm_shuffle_epi8(lv, _mm_xor_si128(x, _mm256_castsi256_si128(ones)));
        st128_v3(t, out_rest, oi, _mm_or_si128(y, z));
        let pc = m.count_ones() as usize;
        ri += pc;
        li += 16 - pc;
        oi += 16;
        bi += 2;
    }
    let rem = k & 15;
    if rem != 0 {
        let m = tail_bits_u64(bm_rest, bi, rem) as u32;
        let x = shuf16_v3(t, m, 0);
        let rv = ld128_win(t, r, ri);
        let lv = ld128_win(t, l, li);
        let y = _mm_shuffle_epi8(rv, x);
        let z = _mm_shuffle_epi8(lv, _mm_xor_si128(x, _mm256_castsi256_si128(ones)));
        let mut tmp = [0u8; 16];
        _mm_storeu_si128(&mut tmp, _mm_or_si128(y, z));
        out_rest[oi..].copy_from_slice(&tmp[..rem]);
        ri += m.count_ones() as usize;
    }
    ri
}

#[attune(v3, import_intrinsics)]
#[inline(never)]
fn merge_cv_v3(t: X64V3Token, out: &mut [u8], bm: &[u8], r: &[u8; WIN32_LEN], c: u8) -> usize {
    let k = out.len();
    let cv = _mm256_set1_epi8(c as i8);
    let mut ri = 0usize;

    let (out64, out_rest) = out.as_chunks_mut::<64>();
    let (bm_main, bm_rest) = bm.split_at(out64.len() * 8);
    let (bm8, _) = bm_main.as_chunks::<8>();
    for (o, b) in out64.iter_mut().zip(bm8) {
        let m0 = u32::from_le_bytes(b[0..4].try_into().unwrap());
        let (x0, lo0) = shuf32_v3(t, m0);
        let y0 = _mm256_shuffle_epi8(ld2_win(t, r, ri, ri + lo0), x0);
        _mm256_storeu_si256(
            <&mut [u8; 32]>::try_from(&mut o[0..32]).unwrap(),
            _mm256_blendv_epi8(y0, cv, x0),
        );
        ri += m0.count_ones() as usize;

        let m1 = u32::from_le_bytes(b[4..8].try_into().unwrap());
        let (x1, lo1) = shuf32_v3(t, m1);
        let y1 = _mm256_shuffle_epi8(ld2_win(t, r, ri, ri + lo1), x1);
        _mm256_storeu_si256(
            <&mut [u8; 32]>::try_from(&mut o[32..64]).unwrap(),
            _mm256_blendv_epi8(y1, cv, x1),
        );
        ri += m1.count_ones() as usize;
    }

    let (mut oi, mut bi) = (0usize, 0usize);
    if out_rest.len() >= 32 {
        let m = load32(bm_rest, 0);
        let (x, lo_pc) = shuf32_v3(t, m);
        let y = _mm256_shuffle_epi8(ld2_win(t, r, ri, ri + lo_pc), x);
        st256_v3(t, out_rest, 0, _mm256_blendv_epi8(y, cv, x));
        ri += m.count_ones() as usize;
        oi = 32;
        bi = 4;
    }
    if out_rest.len() - oi >= 16 {
        let m = u32::from(load16(bm_rest, bi));
        let x = shuf16_v3(t, m, 0);
        let rv = ld128_win(t, r, ri);
        let y = _mm_blendv_epi8(_mm_shuffle_epi8(rv, x), _mm256_castsi256_si128(cv), x);
        st128_v3(t, out_rest, oi, y);
        ri += m.count_ones() as usize;
        oi += 16;
        bi += 2;
    }
    let rem = k & 15;
    if rem != 0 {
        let m = tail_bits_u64(bm_rest, bi, rem) as u32;
        let x = shuf16_v3(t, m, 0);
        let rv = ld128_win(t, r, ri);
        let y = _mm_blendv_epi8(_mm_shuffle_epi8(rv, x), _mm256_castsi256_si128(cv), x);
        let mut tmp = [0u8; 16];
        _mm_storeu_si128(&mut tmp, y);
        out_rest[oi..].copy_from_slice(&tmp[..rem]);
        ri += m.count_ones() as usize;
    }
    ri
}

#[attune(v3, import_intrinsics)]
#[inline(never)]
fn merge_cc_v3(t: X64V3Token, out: &mut [u8], bm: &[u8], p: u8, q: u8) {
    let pv = _mm256_set1_epi8(p as i8);
    let qv = _mm256_set1_epi8(q as i8);
    let shuf = _mm256_setr_epi64x(
        0,
        0x0101_0101_0101_0101,
        0x0202_0202_0202_0202,
        0x0303_0303_0303_0303,
    );
    let bits = _mm256_set1_epi64x(0x8040_2010_0804_0201u64 as i64);

    let (out32, out_rest) = out.as_chunks_mut::<32>();
    let (bm_main, bm_rest) = bm.split_at(out32.len() * 4);
    let (bm4, _) = bm_main.as_chunks::<4>();
    for (o, b) in out32.iter_mut().zip(bm4) {
        let m = u32::from_le_bytes(*b);
        let x = _mm256_shuffle_epi8(_mm256_set1_epi32(m as i32), shuf);
        let mask = _mm256_cmpeq_epi8(_mm256_and_si256(x, bits), bits);
        _mm256_storeu_si256(o, _mm256_blendv_epi8(pv, qv, mask));
    }

    let (mut oi, mut bi) = (0usize, 0usize);
    if out_rest.len() >= 16 {
        let m = u32::from(load16(bm_rest, 0));
        let x = _mm_shuffle_epi8(_mm_cvtsi32_si128(m as i32), _mm256_castsi256_si128(shuf));
        let b128 = _mm256_castsi256_si128(bits);
        let mask = _mm_cmpeq_epi8(_mm_and_si128(x, b128), b128);
        st128_v3(
            t,
            out_rest,
            0,
            _mm_blendv_epi8(_mm256_castsi256_si128(pv), _mm256_castsi256_si128(qv), mask),
        );
        oi = 16;
        bi = 2;
    }
    let rem = out_rest.len() - oi;
    if rem != 0 {
        let m = tail_bits_u64(bm_rest, bi, rem) as u32;
        let x = _mm_shuffle_epi8(_mm_cvtsi32_si128(m as i32), _mm256_castsi256_si128(shuf));
        let b128 = _mm256_castsi256_si128(bits);
        let mask = _mm_cmpeq_epi8(_mm_and_si128(x, b128), b128);
        let mut tmp = [0u8; 16];
        _mm_storeu_si128(
            &mut tmp,
            _mm_blendv_epi8(_mm256_castsi256_si128(pv), _mm256_castsi256_si128(qv), mask),
        );
        out_rest[oi..].copy_from_slice(&tmp[..rem]);
    }
}

// ============================================================================
// AVX2 Flat Unpack Kernels (OP_V512, OP_V128, OP_NAT, OP_COPY)
// ============================================================================

#[attune(v3, import_intrinsics)]
fn load_tables_v3<const D: usize>(t: X64V3Token, lut: &[u8]) -> [__m256i; 8] {
    let mut tab = [_mm256_setzero_si256(); 8];
    let nq = (1usize << D >> 4).max(1);
    for (i, q) in tab.iter_mut().enumerate().take(nq) {
        *q = _mm256_broadcastsi128_si256(ld128_v3(t, lut, 16 * i));
    }
    tab
}

#[attune(v3, import_intrinsics)]
fn lookup_v3<const D: usize>(t: X64V3Token, v: __m256i, tab: &[__m256i; 8]) -> __m256i {
    if D <= 4 {
        return _mm256_shuffle_epi8(tab[0], v);
    }
    let s4 = sll16_v3(t, v, 3);
    let s5 = sll16_v3(t, v, 2);
    let s6 = sll16_v3(t, v, 1);
    let pair = |i: usize| {
        let a = _mm256_shuffle_epi8(tab[i], v);
        let b = _mm256_shuffle_epi8(tab[i + 1], v);
        _mm256_blendv_epi8(a, b, s4)
    };
    match D {
        5 => pair(0),
        6 => _mm256_blendv_epi8(pair(0), pair(2), s5),
        _ => {
            let lo = _mm256_blendv_epi8(pair(0), pair(2), s5);
            let hi = _mm256_blendv_epi8(pair(4), pair(6), s5);
            _mm256_blendv_epi8(lo, hi, s6)
        }
    }
}

#[attune(v3, import_intrinsics)]
fn extract_vert_codes<const D: usize>(
    t: X64V3Token,
    s: usize,
    col: impl Fn(usize) -> __m256i,
) -> __m256i {
    let mask = ((1usize << D) - 1) as u8;
    let (j, o) = ((s * D) >> 3, (s * D) & 7);
    let c = col(j);
    if o == 0 {
        return _mm256_and_si256(c, _mm256_set1_epi8(mask as i8));
    }
    let v = srl16_v3(t, c, o);
    if o + D <= 8 {
        return _mm256_and_si256(v, _mm256_set1_epi8(mask as i8));
    }
    let v = _mm256_and_si256(v, _mm256_set1_epi8((0xFFu8 >> o) as i8));
    let m2 = ((0xFFu8 << (8 - o)) & mask) as i8;
    let hi = _mm256_and_si256(sll16_v3(t, col(j + 1), 8 - o), _mm256_set1_epi8(m2));
    _mm256_or_si256(v, hi)
}

#[attune(v3, import_intrinsics)]
fn vertical_v3(t: X64V3Token, out: &mut [u8], src: &[u8], lut: &[u8], d: usize, wide: bool) {
    match (d, wide) {
        (2, true) => vert_512_v3::<2>(t, out, src, lut),
        (3, true) => vert_512_v3::<3>(t, out, src, lut),
        (4, true) => vert_512_v3::<4>(t, out, src, lut),
        (5, true) => vert_512_v3::<5>(t, out, src, lut),
        (6, true) => vert_512_v3::<6>(t, out, src, lut),
        (7, true) => vert_512_v3::<7>(t, out, src, lut),
        (2, false) => vert_128_v3::<2>(t, out, src, lut),
        (3, false) => vert_128_v3::<3>(t, out, src, lut),
        (4, false) => vert_128_v3::<4>(t, out, src, lut),
        (5, false) => vert_128_v3::<5>(t, out, src, lut),
        (6, false) => vert_128_v3::<6>(t, out, src, lut),
        (7, false) => vert_128_v3::<7>(t, out, src, lut),
        _ => {}
    }
}

#[attune(v3, import_intrinsics)]
#[inline(never)]
fn vert_512_v3<const D: usize>(t: X64V3Token, out: &mut [u8], src: &[u8], lut: &[u8]) {
    const COLS_REG: usize = 6;
    let tab = load_tables_v3::<D>(t, lut);
    for (ob, sb) in out
        .as_chunks_mut::<512>()
        .0
        .iter_mut()
        .zip(src.chunks_exact(64 * D))
    {
        let (sc, _) = sb.as_chunks::<32>();
        let (oc, _) = ob.as_chunks_mut::<32>();
        assert!(sc.len() == 2 * D);
        for h in 0..2 {
            let mut cols = [_mm256_setzero_si256(); 8];
            if D < COLS_REG {
                for (j, slot) in cols.iter_mut().enumerate().take(D) {
                    *slot = _mm256_loadu_si256(&sc[2 * j + h]);
                }
            }
            let col = |j: usize| {
                if D < COLS_REG {
                    cols[j]
                } else {
                    _mm256_loadu_si256(&sc[2 * j + h])
                }
            };
            unroll8!(s => {
                let v = lookup_v3::<D>(t, extract_vert_codes::<D>(t, s, col), &tab);
                _mm256_storeu_si256(&mut oc[2 * s + h], v);
            });
        }
    }
}

#[attune(v3, import_intrinsics)]
#[inline(never)]
fn vert_128_v3<const D: usize>(t: X64V3Token, out: &mut [u8], src: &[u8], lut: &[u8]) {
    const COLS_REG: usize = 6;
    let tab = load_tables_v3::<D>(t, lut);
    for (ob, sb) in out
        .as_chunks_mut::<128>()
        .0
        .iter_mut()
        .zip(src.chunks_exact(16 * D))
    {
        let (sc, _) = sb.as_chunks::<16>();
        let (oc, _) = ob.as_chunks_mut::<16>();
        assert!(sc.len() == D);
        let mut cols = [_mm256_setzero_si256(); 8];
        if D < COLS_REG {
            for (j, slot) in cols.iter_mut().enumerate().take(D) {
                *slot = _mm256_castsi128_si256(_mm_loadu_si128(&sc[j]));
            }
        }
        let col = |j: usize| {
            if D < COLS_REG {
                cols[j]
            } else {
                _mm256_castsi128_si256(_mm_loadu_si128(&sc[j]))
            }
        };
        unroll8!(s => {
            let v = lookup_v3::<D>(t, extract_vert_codes::<D>(t, s, col), &tab);
            _mm_storeu_si128(&mut oc[s], _mm256_castsi256_si128(v));
        });
    }
}

#[attune(v3, import_intrinsics)]
fn nat_unpack_vec<const D: usize>(t: X64V3Token, v: __m256i, mul: __m256i) -> __m256i {
    let ia = _mm256_loadu_si256(&NAT_TAB.0[D][0]);
    let ib = _mm256_loadu_si256(&NAT_TAB.0[D][1]);
    let a = srl16_v3(
        t,
        _mm256_mullo_epi16(_mm256_shuffle_epi8(v, ia), mul),
        16 - D,
    );
    let b = srl16_v3(
        t,
        _mm256_mullo_epi16(_mm256_shuffle_epi8(v, ib), mul),
        16 - D,
    );
    _mm256_packus_epi16(a, b)
}

#[attune(v3, import_intrinsics)]
fn natural_unpack_v3(t: X64V3Token, out: &mut [u8], src: &[u8], lut: &[u8], d: usize) {
    match d {
        2 => nat_d_v3::<2>(t, out, src, lut),
        3 => nat_d_v3::<3>(t, out, src, lut),
        4 => nat_d_v3::<4>(t, out, src, lut),
        5 => nat_d_v3::<5>(t, out, src, lut),
        6 => nat_d_v3::<6>(t, out, src, lut),
        7 => nat_d_v3::<7>(t, out, src, lut),
        _ => {
            for (o, &b) in out.iter_mut().zip(src.iter()) {
                *o = lut[usize::from(b)];
            }
        }
    }
}

#[attune(v3, import_intrinsics)]
#[inline(never)]
fn nat_d_v3<const D: usize>(t: X64V3Token, out: &mut [u8], src: &[u8], lut: &[u8]) {
    let tab = load_tables_v3::<D>(t, lut);
    let mul = core::hint::black_box(_mm256_loadu_si256(&NAT_TAB.0[D][2]));
    let k_total = out.len();
    let (mut oi, mut si) = (0usize, 0usize);

    while k_total - oi >= 32 && src.len() - si >= 2 * D + 16 {
        let v = lookup_v3::<D>(
            t,
            nat_unpack_vec::<D>(t, ld2_slice(t, src, si, si + 2 * D), mul),
            &tab,
        );
        st256_v3(t, out, oi, v);
        oi += 32;
        si += 4 * D;
    }
    while k_total - oi >= 16 && src.len() - si >= 16 {
        let v = lookup_v3::<D>(
            t,
            nat_unpack_vec::<D>(t, _mm256_castsi128_si256(ld128_v3(t, src, si)), mul),
            &tab,
        );
        st128_v3(t, out, oi, _mm256_castsi256_si128(v));
        oi += 16;
        si += 2 * D;
    }
    while oi < k_total {
        let rem = (k_total - oi).min(16);
        let need = (rem * D).div_ceil(8);
        let mut tmp_in = [0u8; 16];
        tmp_in[..need].copy_from_slice(&src[si..si + need]);
        let v = lookup_v3::<D>(
            t,
            nat_unpack_vec::<D>(t, _mm256_castsi128_si256(_mm_loadu_si128(&tmp_in)), mul),
            &tab,
        );
        let mut tmp_out = [0u8; 16];
        _mm_storeu_si128(&mut tmp_out, _mm256_castsi256_si128(v));
        out[oi..oi + rem].copy_from_slice(&tmp_out[..rem]);
        oi += rem;
        si += 2 * D;
    }
}

#[attune(v3, import_intrinsics)]
#[inline(never)]
fn copy_flat_v3(_t: X64V3Token, out: &mut [u8], src: &[u8]) {
    let (out64, out_rem) = out.as_chunks_mut::<64>();
    let (src64, src_rem) = src.as_chunks::<64>();
    for (o, s) in out64.iter_mut().zip(src64) {
        let a = _mm256_loadu_si256(<&[u8; 32]>::try_from(&s[0..32]).unwrap());
        let b = _mm256_loadu_si256(<&[u8; 32]>::try_from(&s[32..64]).unwrap());
        _mm256_storeu_si256(<&mut [u8; 32]>::try_from(&mut o[0..32]).unwrap(), a);
        _mm256_storeu_si256(<&mut [u8; 32]>::try_from(&mut o[32..64]).unwrap(), b);
    }
    if !out_rem.is_empty() {
        out_rem.copy_from_slice(src_rem);
    }
}
