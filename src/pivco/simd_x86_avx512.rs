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

//! Pure safe-Rust x86_64 AVX-512 (V4x) PivCo decode kernels.

use archmage::prelude::*;

use super::decode::ExecBufs;
use super::scalar::{select_out, select_src_out};
use super::{ARENA_SLACK, OP_CC, OP_COPY, OP_CV, OP_NAT, OP_V128, OP_V512, OP_VV, Op};

macro_rules! table64 {
    ($n:expr, |$k:ident, $j:ident| $e:expr) => {{
        let mut t = [[0u8; 64]; $n];
        let mut $k = 0;
        while $k < $n {
            let mut $j = 0;
            while $j < 64 {
                t[$k][$j] = $e;
                $j += 1;
            }
            $k += 1;
        }
        t
    }};
}

static PERIODIC: [[u8; 64]; 4] = table64!(4, |d, i| (i & ((4 << d) - 1)) as u8);
static NAT_SHUF: [[u8; 64]; 6] = table64!(6, |d, i| ((d + 2) * (i / 8) + i % 8) as u8);

const NAT_CTRL: [u64; 6] = {
    let mut c = [0u64; 6];
    let mut d = 0;
    while d < 6 {
        let mut k = 0;
        while k < 8 {
            c[d] |= (((d + 2) * k) as u64) << (8 * k);
            k += 1;
        }
        d += 1;
    }
    c
};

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

#[inline(always)]
fn tail_bits_u64(bm: &[u8], off: usize, rem: usize) -> u64 {
    if let Some(bytes) = bm.get(off..off + 8) {
        let w = u64::from_le_bytes(bytes.try_into().unwrap());
        return w & ((1u64 << rem) - 1);
    }
    let nb = rem.div_ceil(8);
    let mut w = 0u64;
    for i in 0..nb {
        w |= u64::from(bm[off + i]) << (8 * i);
    }
    w & ((1u64 << rem) - 1)
}

// ============================================================================
// AVX-512 V4x (F/BW/VL/VBMI/VBMI2/VPOPCNTDQ)
// ============================================================================

#[attune(wrap, import_intrinsics)]
pub(crate) fn exec_avx512(
    t: X64V4xToken,
    ops: &[Op],
    bufs: &mut ExecBufs<'_>,
) -> Result<(), usize> {
    for (i, op) in ops.iter().enumerate() {
        if !exec_op_512(t, bufs, op) {
            return Err(i);
        }
    }
    Ok(())
}

/// Fixed 65536 + 64 window so `l[idx & 0xFFFF .. (idx & 0xFFFF) + 64]` is statically in-bounds.
const WIN64_LEN: usize = 65536 + 64;

#[attune(v4x, import_intrinsics)]
fn ld512_win(_t: X64V4xToken, s: &[u8; WIN64_LEN], off: usize) -> __m512i {
    let i = off & 0xFFFF;
    let a: &[u8; 64] = s[i..i + 64].try_into().unwrap();
    _mm512_loadu_si512(a)
}

#[attune(v4x, import_intrinsics)]
fn ld512(_t: X64V4xToken, s: &[u8], off: usize) -> __m512i {
    let a: &[u8; 64] = s[off..off + 64].try_into().unwrap();
    _mm512_loadu_si512(a)
}

#[attune(v4x, import_intrinsics)]
fn st512(_t: X64V4xToken, s: &mut [u8], off: usize, v: __m512i) {
    let a: &mut [u8; 64] = (&mut s[off..off + 64]).try_into().unwrap();
    _mm512_storeu_si512(a, v);
}

/// Full-width store at a u16 offset. PivCo ranks are at most 65535 bytes, so
/// all valid partition offsets fit u16. When the backing scratch exposes the
/// full 64 KiB plus slack, LLVM can use that type range to prove the store in
/// bounds; small test slices use the ordinarily checked form.
#[attune(v4x, import_intrinsics)]
fn st512_u16(_t: X64V4xToken, s: &mut [u8], off: u16, v: __m512i) {
    if s.len() >= u16::MAX as usize + 64 {
        let a: &mut [u8; 64] = (&mut s[off as usize..off as usize + 64])
            .try_into()
            .unwrap();
        _mm512_storeu_si512(a, v);
    } else {
        st512(_t, s, off as usize, v);
    }
}

/// Load counterpart of [`st512_u16`].
#[attune(v4x, import_intrinsics)]
fn ld512_u16(_t: X64V4xToken, s: &[u8], off: u16) -> __m512i {
    if s.len() >= u16::MAX as usize + 64 {
        let a: &[u8; 64] = s[off as usize..off as usize + 64].try_into().unwrap();
        _mm512_loadu_si512(a)
    } else {
        ld512(_t, s, off as usize)
    }
}

#[attune(v4x, import_intrinsics)]
fn ld128_512(_t: X64V4xToken, s: &[u8], off: usize) -> __m128i {
    let a: &[u8; 16] = s[off..off + 16].try_into().unwrap();
    _mm_loadu_si128(a)
}

#[attune(v4x, import_intrinsics)]
fn st128_512(_t: X64V4xToken, s: &mut [u8], off: usize, v: __m128i) {
    let a: &mut [u8; 16] = (&mut s[off..off + 16]).try_into().unwrap();
    _mm_storeu_si128(a, v);
}

#[attune(v4x, import_intrinsics)]
fn load_lut_512<const D: usize>(t: X64V4xToken, lut: &[u8]) -> [__m512i; 4] {
    let mut out = [_mm512_setzero_si512(); 4];
    if D <= 5 {
        let mut tmp = [0u8; 64];
        let n = 1usize << D;
        tmp[..n].copy_from_slice(&lut[..n]);
        let v = _mm512_loadu_si512(&tmp);
        out[0] = _mm512_permutexvar_epi8(_mm512_loadu_si512(&PERIODIC[D - 2]), v);
    } else {
        let nv = (1usize << D) / 64;
        for (i, slot) in out.iter_mut().enumerate().take(nv) {
            *slot = ld512(t, lut, 64 * i);
        }
    }
    out
}

#[attune(v4x, import_intrinsics)]
fn lookup_512<const D: usize>(_t: X64V4xToken, v: __m512i, lut: &[__m512i; 4]) -> __m512i {
    if D == 7 {
        _mm512_permutex2var_epi8(lut[0], v, lut[1])
    } else {
        _mm512_permutexvar_epi8(v, lut[0])
    }
}

#[attune(v4x, import_intrinsics)]
fn lookup256_512(_t: X64V4xToken, c: __m512i, lut: &[__m512i; 4]) -> __m512i {
    let hib = _mm512_movepi8_mask(c);
    let lo = _mm512_permutex2var_epi8(lut[0], c, lut[1]);
    let hi = _mm512_permutex2var_epi8(lut[2], c, lut[3]);
    _mm512_mask_blend_epi8(hib, lo, hi)
}

#[attune(v4x, import_intrinsics)]
fn lookup_128<const D: usize>(t: X64V4xToken, v: __m128i, lut: &[__m512i; 4]) -> __m128i {
    match D {
        6 | 7 => _mm512_castsi512_si128(lookup_512::<D>(t, _mm512_castsi128_si512(v), lut)),
        5 => _mm256_castsi256_si128(_mm256_permutexvar_epi8(
            _mm256_castsi128_si256(v),
            _mm512_castsi512_si256(lut[0]),
        )),
        _ => _mm_permutexvar_epi8(v, _mm512_castsi512_si128(lut[0])),
    }
}

#[attune(v4x, import_intrinsics)]
fn exec_op_512(t: X64V4xToken, bufs: &mut ExecBufs<'_>, op: &Op) -> bool {
    let (k, d, bm_off, out_off) = (
        op.k as usize,
        usize::from(op.d),
        op.bm as usize,
        op.out as usize,
    );
    match op.kind {
        OP_VV | OP_CV => {
            let vv = op.kind == OP_VV;
            if bm_off + k.div_ceil(8) > bufs.input.len() {
                return false;
            }
            let bm = &bufs.input[bm_off..];
            let Some((src_buf, out_buf)) = select_src_out(bufs, op.src_bank, op.out_bank) else {
                return false;
            };
            let alen = src_buf.len().saturating_sub(ARENA_SLACK);
            let (lo, ro) = (op.l as usize, op.r as usize);
            if (vv && lo + WIN64_LEN > src_buf.len())
                || ro + WIN64_LEN > src_buf.len()
                || (vv && lo + k > alen)
                || ro + k > alen
                || out_off + k > out_buf.len()
            {
                return false;
            }
            let out_slack = &mut out_buf[out_off..];
            let r: &[u8; WIN64_LEN] = src_buf[ro..ro + WIN64_LEN].try_into().unwrap();
            let nr = if vv {
                let l: &[u8; WIN64_LEN] = src_buf[lo..lo + WIN64_LEN].try_into().unwrap();
                merge_512::<true>(t, out_slack, k, bm, l, r, 0)
            } else {
                merge_512::<false>(t, out_slack, k, bm, r, r, op.p)
            };
            nr == op.kr as usize
        }
        OP_CC => {
            if bm_off + k.div_ceil(8) > bufs.input.len() {
                return false;
            }
            let bm = &bufs.input[bm_off..];
            let Some(out_buf) = select_out(bufs, op.out_bank) else {
                return false;
            };
            if out_off + k > out_buf.len() {
                return false;
            }
            merge_cc_512(t, &mut out_buf[out_off..], k, bm, op.p, op.q);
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
            let Some(lut) = bufs.r2s.get(p..p + (1 << d)) else {
                return false;
            };
            let Some(out_buf) = select_out(bufs, op.out_bank) else {
                return false;
            };
            let Some(out) = out_buf.get_mut(out_off..out_off + k) else {
                return false;
            };
            if wide {
                vert_512(t, out, region, d, lut);
            } else {
                vert_128_512(t, out, region, d, lut);
            }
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
            let Some(lut) = bufs.r2s.get(p..p + (1 << d)) else {
                return false;
            };
            let Some(out_buf) = select_out(bufs, op.out_bank) else {
                return false;
            };
            let Some(out) = out_buf.get_mut(out_off..out_off + k) else {
                return false;
            };
            nat_512(t, out, region, d, lut);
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
            copy_flat_512(t, out, region);
            true
        }
        _ => false,
    }
}

#[attune(v4x, import_intrinsics)]
#[inline(never)]
fn copy_flat_512(_tok: X64V4xToken, out: &mut [u8], src: &[u8]) {
    let (out256, out_rem) = out.as_chunks_mut::<256>();
    let (src256, src_rem) = src.as_chunks::<256>();
    for (o, s) in out256.iter_mut().zip(src256) {
        let v0 = _mm512_loadu_si512(<&[u8; 64]>::try_from(&s[0..64]).unwrap());
        let v1 = _mm512_loadu_si512(<&[u8; 64]>::try_from(&s[64..128]).unwrap());
        let v2 = _mm512_loadu_si512(<&[u8; 64]>::try_from(&s[128..192]).unwrap());
        let v3 = _mm512_loadu_si512(<&[u8; 64]>::try_from(&s[192..256]).unwrap());
        _mm512_storeu_si512(<&mut [u8; 64]>::try_from(&mut o[0..64]).unwrap(), v0);
        _mm512_storeu_si512(<&mut [u8; 64]>::try_from(&mut o[64..128]).unwrap(), v1);
        _mm512_storeu_si512(<&mut [u8; 64]>::try_from(&mut o[128..192]).unwrap(), v2);
        _mm512_storeu_si512(<&mut [u8; 64]>::try_from(&mut o[192..256]).unwrap(), v3);
    }
    let (out64, out_tail) = out_rem.as_chunks_mut::<64>();
    let (src64, src_tail) = src_rem.as_chunks::<64>();
    for (o, s) in out64.iter_mut().zip(src64) {
        _mm512_storeu_si512(o, _mm512_loadu_si512(s));
    }
    if !out_tail.is_empty() {
        out_tail.copy_from_slice(src_tail);
    }
}

#[attune(v4x, import_intrinsics)]
fn srl16_512(_t: X64V4xToken, v: __m512i, n: usize) -> __m512i {
    match n {
        1 => _mm512_srli_epi16::<1>(v),
        2 => _mm512_srli_epi16::<2>(v),
        3 => _mm512_srli_epi16::<3>(v),
        4 => _mm512_srli_epi16::<4>(v),
        5 => _mm512_srli_epi16::<5>(v),
        6 => _mm512_srli_epi16::<6>(v),
        7 => _mm512_srli_epi16::<7>(v),
        _ => v,
    }
}

#[attune(v4x, import_intrinsics)]
fn sll16_512(_t: X64V4xToken, v: __m512i, n: usize) -> __m512i {
    match n {
        1 => _mm512_slli_epi16::<1>(v),
        2 => _mm512_slli_epi16::<2>(v),
        3 => _mm512_slli_epi16::<3>(v),
        4 => _mm512_slli_epi16::<4>(v),
        5 => _mm512_slli_epi16::<5>(v),
        6 => _mm512_slli_epi16::<6>(v),
        7 => _mm512_slli_epi16::<7>(v),
        _ => v,
    }
}

#[attune(v4x, import_intrinsics)]
fn srl16_128(_t: X64V4xToken, v: __m128i, n: usize) -> __m128i {
    match n {
        1 => _mm_srli_epi16::<1>(v),
        2 => _mm_srli_epi16::<2>(v),
        3 => _mm_srli_epi16::<3>(v),
        4 => _mm_srli_epi16::<4>(v),
        5 => _mm_srli_epi16::<5>(v),
        6 => _mm_srli_epi16::<6>(v),
        7 => _mm_srli_epi16::<7>(v),
        _ => v,
    }
}

#[attune(v4x, import_intrinsics)]
fn sll16_128(_t: X64V4xToken, v: __m128i, n: usize) -> __m128i {
    match n {
        1 => _mm_slli_epi16::<1>(v),
        2 => _mm_slli_epi16::<2>(v),
        3 => _mm_slli_epi16::<3>(v),
        4 => _mm_slli_epi16::<4>(v),
        5 => _mm_slli_epi16::<5>(v),
        6 => _mm_slli_epi16::<6>(v),
        7 => _mm_slli_epi16::<7>(v),
        _ => v,
    }
}

#[allow(clippy::too_many_arguments)]
#[attune(v4x, import_intrinsics)]
fn expand_step_512<const VV: bool>(
    tok: X64V4xToken,
    m: u64,
    nm: u64,
    l: &[u8; WIN64_LEN],
    li: usize,
    r: &[u8; WIN64_LEN],
    ri: usize,
    cv: __m512i,
    z0: __m512i,
) -> __m512i {
    // Fused `vporq zmm, z0, [mem]` loads into a register in one micro-op so LLVM never folds
    // loads into Zen 4/5's slow memory-form `vpexpandb [mem]`, and merging into opaque `z0`
    // avoids Zen 4/5's slow zero-masking `vpexpandb {k}{z}` dependency without stack spills.
    let z = if VV {
        let lv = _mm512_or_si512(ld512_win(tok, l, li), z0);
        _mm512_mask_expand_epi8(z0, nm, lv)
    } else {
        cv
    };
    let rv = _mm512_or_si512(ld512_win(tok, r, ri), z0);
    _mm512_mask_expand_epi8(z, m, rv)
}

#[attune(v4x, import_intrinsics)]
#[inline]
#[allow(clippy::too_many_arguments)]
fn merge_512<const VV: bool>(
    tok: X64V4xToken,
    out_buf: &mut [u8],
    k: usize,
    bm: &[u8],
    l: &[u8; WIN64_LEN],
    r: &[u8; WIN64_LEN],
    c: u8,
) -> usize {
    let cv = _mm512_set1_epi8(c as i8);
    // Broadcast scalar `black_box(0i64)` so `z0` stays in a ZMM register with zero stack spill.
    let z0 = _mm512_set1_epi64(core::hint::black_box(0i64));
    let (mut li, mut ri) = (0usize, 0usize);

    let k128 = k & !127;
    let (out_main, out_rest_slack) = out_buf.split_at_mut(k128);
    let (out128, _) = out_main.as_chunks_mut::<128>();
    let n128 = out128.len();
    let (bm_main, bm_rest) = bm.split_at(n128 * 16);
    let (bm16, _) = bm_main.as_chunks::<16>();
    for (o, b) in out128.iter_mut().zip(bm16) {
        let m0 = u64::from_le_bytes(b[0..8].try_into().unwrap());
        let v0 = expand_step_512::<VV>(tok, m0, !m0, l, li, r, ri, cv, z0);
        let o0: &mut [u8; 64] = (&mut o[0..64]).try_into().unwrap();
        _mm512_storeu_si512(o0, v0);
        let p0 = m0.count_ones() as usize;
        li += 64 - p0;
        ri += p0;

        let m1 = u64::from_le_bytes(b[8..16].try_into().unwrap());
        let v1 = expand_step_512::<VV>(tok, m1, !m1, l, li, r, ri, cv, z0);
        let o1: &mut [u8; 64] = (&mut o[64..128]).try_into().unwrap();
        _mm512_storeu_si512(o1, v1);
        let p1 = m1.count_ones() as usize;
        li += 64 - p1;
        ri += p1;
    }

    let k_rem_all = k - k128;
    let mut oi = 0usize;
    let mut bi = 0usize;
    if k_rem_all >= 64 {
        let m = u64::from_le_bytes(bm_rest[0..8].try_into().unwrap());
        let v = expand_step_512::<VV>(tok, m, !m, l, li, r, ri, cv, z0);
        let o0: &mut [u8; 64] = (&mut out_rest_slack[0..64]).try_into().unwrap();
        _mm512_storeu_si512(o0, v);
        let p = m.count_ones() as usize;
        li += 64 - p;
        ri += p;
        oi = 64;
        bi = 8;
    }

    let rem = k & 63;
    if rem != 0 {
        let m = tail_bits_u64(bm_rest, bi, rem);
        let kv = (1u64 << rem) - 1;
        let v = expand_step_512::<VV>(tok, m, !m & kv, l, li, r, ri, cv, z0);
        if out_rest_slack.len() >= oi + 64 {
            // Internal scratch banks always have >= 64 B slack past `out_off + k` (never live).
            let dst64: &mut [u8; 64] = (&mut out_rest_slack[oi..oi + 64]).try_into().unwrap();
            _mm512_storeu_si512(dst64, v);
        } else {
            let mut tmp = [0u8; 64];
            _mm512_storeu_si512(&mut tmp, v);
            out_rest_slack[oi..oi + rem].copy_from_slice(&tmp[..rem]);
        }
        ri += m.count_ones() as usize;
    }
    ri
}

#[attune(v4x, import_intrinsics)]
#[inline]
fn merge_cc_512(_tok: X64V4xToken, out_buf: &mut [u8], k: usize, bm: &[u8], p: u8, q: u8) {
    let pv = _mm512_set1_epi8(p as i8);
    let qv = _mm512_set1_epi8(q as i8);
    let k64 = k & !63;
    let (out_main, out_rest_slack) = out_buf.split_at_mut(k64);
    let (out64, _) = out_main.as_chunks_mut::<64>();
    let (bm_main, bm_rem) = bm.split_at(out64.len() * 8);
    let (bm8, _) = bm_main.as_chunks::<8>();
    for (o, b) in out64.iter_mut().zip(bm8) {
        let m = u64::from_le_bytes(*b);
        _mm512_storeu_si512(o, _mm512_mask_blend_epi8(m, pv, qv));
    }
    let rem = k & 63;
    if rem != 0 {
        let m = tail_bits_u64(bm_rem, 0, rem);
        let v = _mm512_mask_blend_epi8(m, pv, qv);
        if out_rest_slack.len() >= 64 {
            let dst64: &mut [u8; 64] = (&mut out_rest_slack[..64]).try_into().unwrap();
            _mm512_storeu_si512(dst64, v);
        } else {
            let mut tmp = [0u8; 64];
            _mm512_storeu_si512(&mut tmp, v);
            out_rest_slack[..rem].copy_from_slice(&tmp[..rem]);
        }
    }
}

#[attune(v4x, import_intrinsics)]
fn vert_512(tok: X64V4xToken, out: &mut [u8], src: &[u8], d: usize, lut: &[u8]) {
    match d {
        2 => vert_dec_512::<2>(tok, out, src, lut),
        3 => vert_dec_512::<3>(tok, out, src, lut),
        4 => vert_dec_512::<4>(tok, out, src, lut),
        5 => vert_dec_512::<5>(tok, out, src, lut),
        6 => vert_dec_512::<6>(tok, out, src, lut),
        _ => vert_dec_512::<7>(tok, out, src, lut),
    }
}

#[attune(v4x, import_intrinsics)]
#[inline(never)]
fn vert_dec_512<const D: usize>(tok: X64V4xToken, out: &mut [u8], src: &[u8], lut: &[u8]) {
    let tab = load_lut_512::<D>(tok, lut);
    for (ob, sb) in out
        .as_chunks_mut::<512>()
        .0
        .iter_mut()
        .zip(src.chunks_exact(64 * D))
    {
        let (sc, _) = sb.as_chunks::<64>();
        let (oc, _) = ob.as_chunks_mut::<64>();
        let mut c = [_mm512_setzero_si512(); 8];
        for j in 0..D {
            c[j] = _mm512_loadu_si512(&sc[j]);
        }
        unroll8!(s => {
            let (j, off) = ((s * D) >> 3, (s * D) & 7);
            let v = if off == 0 {
                c[j]
            } else if off + D <= 8 {
                srl16_512(tok, c[j], off)
            } else {
                let a = srl16_512(tok, c[j], off);
                let b = sll16_512(tok, c[j + 1], 8 - off);
                _mm512_ternarylogic_epi32::<0xE4>(a, b, _mm512_set1_epi8((0xFFu8 >> off) as i8))
            };
            _mm512_storeu_si512(&mut oc[s], lookup_512::<D>(tok, v, &tab));
        });
    }
}

#[attune(v4x, import_intrinsics)]
fn vert_128_512(tok: X64V4xToken, out: &mut [u8], src: &[u8], d: usize, lut: &[u8]) {
    match d {
        2 => vert_dec_128_512::<2>(tok, out, src, lut),
        3 => vert_dec_128_512::<3>(tok, out, src, lut),
        4 => vert_dec_128_512::<4>(tok, out, src, lut),
        5 => vert_dec_128_512::<5>(tok, out, src, lut),
        6 => vert_dec_128_512::<6>(tok, out, src, lut),
        _ => vert_dec_128_512::<7>(tok, out, src, lut),
    }
}

#[attune(v4x, import_intrinsics)]
#[inline(never)]
fn vert_dec_128_512<const D: usize>(tok: X64V4xToken, out: &mut [u8], src: &[u8], lut: &[u8]) {
    let tab = load_lut_512::<D>(tok, lut);
    for (ob, sb) in out
        .as_chunks_mut::<128>()
        .0
        .iter_mut()
        .zip(src.chunks_exact(16 * D))
    {
        let (sc, _) = sb.as_chunks::<16>();
        let (oc, _) = ob.as_chunks_mut::<16>();
        let mut c = [_mm_setzero_si128(); 8];
        for j in 0..D {
            c[j] = _mm_loadu_si128(&sc[j]);
        }
        unroll8!(s => {
            let (j, off) = ((s * D) >> 3, (s * D) & 7);
            let v = if off == 0 {
                c[j]
            } else if off + D <= 8 {
                srl16_128(tok, c[j], off)
            } else {
                let a = srl16_128(tok, c[j], off);
                let b = sll16_128(tok, c[j + 1], 8 - off);
                _mm_ternarylogic_epi32::<0xE4>(a, b, _mm_set1_epi8((0xFFu8 >> off) as i8))
            };
            _mm_storeu_si128(&mut oc[s], lookup_128::<D>(tok, v, &tab));
        });
    }
}

#[attune(v4x, import_intrinsics)]
fn nat_512(tok: X64V4xToken, out: &mut [u8], src: &[u8], d: usize, lut: &[u8]) {
    match d {
        2 => nat_dec_512::<2>(tok, out, src, lut),
        3 => nat_dec_512::<3>(tok, out, src, lut),
        4 => nat_dec_512::<4>(tok, out, src, lut),
        5 => nat_dec_512::<5>(tok, out, src, lut),
        6 => nat_dec_512::<6>(tok, out, src, lut),
        7 => nat_dec_512::<7>(tok, out, src, lut),
        _ => nat_dec_512::<8>(tok, out, src, lut),
    }
}

#[attune(v4x, import_intrinsics)]
fn nat_codes_512<const D: usize>(
    tok: X64V4xToken,
    z: __m512i,
    shuf: __m512i,
    ctrl: __m512i,
    tab: &[__m512i; 4],
) -> __m512i {
    if D < 8 {
        let g = _mm512_permutexvar_epi8(shuf, z);
        let codes = _mm512_multishift_epi64_epi8(ctrl, g);
        lookup_512::<D>(tok, codes, tab)
    } else {
        lookup256_512(tok, z, tab)
    }
}

#[attune(v4x, import_intrinsics)]
#[inline(never)]
fn nat_dec_512<const D: usize>(tok: X64V4xToken, out: &mut [u8], src: &[u8], lut: &[u8]) {
    let tab = load_lut_512::<D>(tok, lut);
    let (shuf, ctrl) = if D < 8 {
        (
            _mm512_loadu_si512(&NAT_SHUF[D - 2]),
            _mm512_set1_epi64(NAT_CTRL[D - 2] as i64),
        )
    } else {
        (_mm512_setzero_si512(), _mm512_setzero_si512())
    };
    let k_total = out.len();
    let (out64, _) = out.as_chunks_mut::<64>();
    let fast_steps = if src.len() >= 64 {
        ((src.len() - 64) / (8 * D) + 1).min(out64.len())
    } else {
        0
    };
    let mut si = 0usize;
    for ob in &mut out64[..fast_steps] {
        let z = ld512(tok, src, si);
        _mm512_storeu_si512(ob, nat_codes_512::<D>(tok, z, shuf, ctrl, &tab));
        si += 8 * D;
    }
    let mut oi = fast_steps * 64;

    while oi < k_total {
        let rem = k_total - oi;
        let step_k = rem.min(64);
        let need = (step_k * D).div_ceil(8);
        let z = if src.len() - si >= 64 {
            ld512(tok, src, si)
        } else {
            let mut tmp = [0u8; 64];
            tmp[..need].copy_from_slice(&src[si..si + need]);
            _mm512_loadu_si512(&tmp)
        };
        let res = nat_codes_512::<D>(tok, z, shuf, ctrl, &tab);
        if rem < 64 {
            let mut tmp = [0u8; 64];
            _mm512_storeu_si512(&mut tmp, res);
            out[oi..k_total].copy_from_slice(&tmp[..rem]);
            return;
        }
        st512(tok, out, oi, res);
        oi += 64;
        si += 8 * D;
    }
}
