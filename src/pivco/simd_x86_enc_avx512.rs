// Copyright 2026 MinIO Inc.
// Copyright 2026 Imazen
// Copyright (c) 2026 Harold Aptroot (AVX-512 byte histogram, MIT License — see LICENSE-histogram)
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

//! Pure safe-Rust x86_64 AVX-512 (V4x) PivCo encode kernels and byte histogram.
//!
//! The AVX-512 byte histogram (`histogram_avx512`) is derived from Harold Aptroot's
//! MIT-licensed AVX-512 histogram (see `LICENSE-histogram` and `NOTICE`).

use archmage::prelude::*;

use super::vert_split;

const RANK_SLACK: usize = 64;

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
fn lookup256_512(_t: X64V4xToken, c: __m512i, lut: &[__m512i; 4]) -> __m512i {
    let hib = _mm512_movepi8_mask(c);
    let lo = _mm512_permutex2var_epi8(lut[0], c, lut[1]);
    let hi = _mm512_permutex2var_epi8(lut[2], c, lut[3]);
    _mm512_mask_blend_epi8(hib, lo, hi)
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

// ============================================================================
// AVX-512 V4x encode kernels (gather / partition)
// ============================================================================

#[inline(always)]
fn low64(n: usize) -> u64 {
    if n >= 64 { u64::MAX } else { (1u64 << n) - 1 }
}

#[attune(v4x, import_intrinsics)]
fn ld512_padded(_t: X64V4xToken, s: &[u8], off: usize, len: usize) -> __m512i {
    if len >= 64 {
        let a: &[u8; 64] = s[off..off + 64].try_into().unwrap();
        _mm512_loadu_si512(a)
    } else {
        let mut tmp = [0u8; 64];
        tmp[..len].copy_from_slice(&s[off..off + len]);
        _mm512_loadu_si512(&tmp)
    }
}

/// Stores a full vector when the slice has 64 bytes of spare capacity; otherwise stores to a
/// temporary and copies only the `valid` compressed output bytes. The spare bytes a full
/// store may overwrite are internal scratch positions that later partition steps rewrite.
#[attune(v4x, import_intrinsics)]
fn st512_compact(_t: X64V4xToken, s: &mut [u8], off: usize, v: __m512i, valid: usize) {
    if off + 64 <= s.len() {
        let a: &mut [u8; 64] = (&mut s[off..off + 64]).try_into().unwrap();
        _mm512_storeu_si512(a, v);
    } else {
        let mut tmp = [0u8; 64];
        _mm512_storeu_si512(&mut tmp, v);
        s[off..off + valid].copy_from_slice(&tmp[..valid]);
    }
}

/// Masked variant of `st512_compact` for the in-place left compaction. In the direct form the
/// mask is the lane-valid mask, exactly as upstream; in the tail fallback only the compressed
/// valid prefix is copied, which is the only part later reads can observe.
#[attune(v4x, import_intrinsics)]
fn st512_compact_masked(
    _t: X64V4xToken,
    s: &mut [u8],
    off: usize,
    mask: u64,
    v: __m512i,
    valid: usize,
) {
    if off + 64 <= s.len() {
        let a: &mut [u8; 64] = (&mut s[off..off + 64]).try_into().unwrap();
        _mm512_mask_storeu_epi8(a, mask, v);
    } else {
        let mut tmp = [0u8; 64];
        _mm512_storeu_si512(&mut tmp, v);
        s[off..off + valid].copy_from_slice(&tmp[..valid]);
    }
}

#[inline(always)]
fn store_bm(bm: &mut [u8], off: usize, bits: u64, _lanes: usize) {
    // Bitmap scratch has 64 bytes of slack, so the whole little-endian word can be
    // stored even for a short tail. Only ceil(lanes/8) leading bytes are observable.
    bm[off..off + 8].copy_from_slice(&bits.to_le_bytes());
}

/// Sets `ranks[i] = s2r[src[i]]` and returns the largest rank written.
#[attune(wrap, import_intrinsics)]
pub(crate) fn gather_avx512(t: X64V4xToken, ranks: &mut [u8], src: &[u8], s2r: &[u8; 256]) -> u8 {
    let n = src.len();
    if n == 0 {
        return 0;
    }
    let lut = [
        ld512(t, s2r, 0),
        ld512(t, s2r, 64),
        ld512(t, s2r, 128),
        ld512(t, s2r, 192),
    ];
    let mut mx = _mm512_setzero_si512();
    let ranks_n = &mut ranks[..n];
    let (src128, src_rem) = src.as_chunks::<128>();
    let (dst128, dst_rem) = ranks_n.as_chunks_mut::<128>();
    for (s, d) in src128.iter().zip(dst128.iter_mut()) {
        let r0 = lookup256_512(
            t,
            _mm512_loadu_si512(<&[u8; 64]>::try_from(&s[0..64]).unwrap()),
            &lut,
        );
        let r1 = lookup256_512(
            t,
            _mm512_loadu_si512(<&[u8; 64]>::try_from(&s[64..128]).unwrap()),
            &lut,
        );
        _mm512_storeu_si512(<&mut [u8; 64]>::try_from(&mut d[0..64]).unwrap(), r0);
        _mm512_storeu_si512(<&mut [u8; 64]>::try_from(&mut d[64..128]).unwrap(), r1);
        mx = _mm512_max_epu8(_mm512_max_epu8(r0, r1), mx);
    }
    let mut i = 0usize;
    if src_rem.len() >= 64 {
        let r = lookup256_512(t, ld512(t, src_rem, 0), &lut);
        mx = _mm512_max_epu8(r, mx);
        st512(t, dst_rem, 0, r);
        i = 64;
    }
    let mut tail_mx = 0u8;
    if i < src_rem.len() {
        let rem = src_rem.len() - i;
        let x = ld512_padded(t, src_rem, i, rem);
        let r = lookup256_512(t, x, &lut);
        let mut tmp = [0u8; 64];
        _mm512_storeu_si512(&mut tmp, r);
        dst_rem[i..].copy_from_slice(&tmp[..rem]);
        tail_mx = tmp[..rem].iter().copied().max().unwrap_or(0);
    }
    let y = _mm256_max_epu8(
        _mm512_extracti64x4_epi64::<1>(mx),
        _mm512_castsi512_si256(mx),
    );
    let mut x = _mm_max_epu8(_mm256_extracti32x4_epi32::<1>(y), _mm256_castsi256_si128(y));
    x = _mm_max_epu8(_mm_srli_si128::<8>(x), x);
    x = _mm_max_epu8(_mm_srli_si128::<4>(x), x);
    x = _mm_max_epu8(_mm_srli_si128::<2>(x), x);
    x = _mm_max_epu8(_mm_srli_si128::<1>(x), x);
    (_mm_cvtsi128_si32(x) as u8).max(tail_mx)
}

/// Partitions `ranks` in place by `rank > thr`, compacting the right side into `right` and
/// writing the bitmap. Returns the right count.
#[attune(wrap, import_intrinsics)]
pub(crate) fn part_full_avx512(
    t: X64V4xToken,
    n: usize,
    ranks: &mut [u8],
    right: &mut [u8],
    bm: &mut [u8],
    thr: u8,
) -> usize {
    assert!(n <= u16::MAX as usize);
    assert!(n + RANK_SLACK <= ranks.len());
    assert!(n + RANK_SLACK <= right.len());
    assert!(n.div_ceil(8) + RANK_SLACK <= bm.len());
    let vt = _mm512_set1_epi8(thr as i8);
    let z0 = _mm512_set1_epi64(core::hint::black_box(0i64));
    let steps = n >> 6;
    let (mut nr, mut nl, mut i) = (0usize, 0usize, 0usize);
    let (bm8s, _) = bm[..steps * 8].as_chunks_mut::<8>();
    if ranks.len() >= u16::MAX as usize + 64 && right.len() >= u16::MAX as usize + 64 {
        let ranks_w: &mut [u8; u16::MAX as usize + 64] =
            (&mut ranks[..u16::MAX as usize + 64]).try_into().unwrap();
        let right_w: &mut [u8; u16::MAX as usize + 64] =
            (&mut right[..u16::MAX as usize + 64]).try_into().unwrap();
        let (mut nr16, mut nl16, mut i16) = (0u16, 0u16, 0u16);
        for bm8 in bm8s {
            let v = _mm512_or_si512(
                _mm512_loadu_si512(
                    <&[u8; 64]>::try_from(&ranks_w[usize::from(i16)..usize::from(i16) + 64])
                        .unwrap(),
                ),
                z0,
            );
            let k = _mm512_mask_cmpgt_epu8_mask(u64::MAX, v, vt);
            let kl = _mm512_mask_cmple_epu8_mask(u64::MAX, v, vt);
            *bm8 = k.to_le_bytes();
            let p = k.count_ones() as u16;
            let rv = _mm512_mask_compress_epi8(v, k, v);
            _mm512_storeu_si512(
                <&mut [u8; 64]>::try_from(&mut right_w[usize::from(nr16)..usize::from(nr16) + 64])
                    .unwrap(),
                rv,
            );
            nr16 += p;
            let lv = _mm512_mask_compress_epi8(v, kl, v);
            _mm512_storeu_si512(
                <&mut [u8; 64]>::try_from(&mut ranks_w[usize::from(nl16)..usize::from(nl16) + 64])
                    .unwrap(),
                lv,
            );
            nl16 += 64 - p;
            i16 += 64;
        }
        nr = usize::from(nr16);
        nl = usize::from(nl16);
        i = usize::from(i16);
    } else {
        for bm8 in bm8s {
            let ic = i.min(n);
            let v = _mm512_or_si512(
                _mm512_loadu_si512(<&[u8; 64]>::try_from(&ranks[ic..ic + 64]).unwrap()),
                z0,
            );
            let k = _mm512_mask_cmpgt_epu8_mask(u64::MAX, v, vt);
            let kl = _mm512_mask_cmple_epu8_mask(u64::MAX, v, vt);
            *bm8 = k.to_le_bytes();
            let p = k.count_ones() as usize;
            let rv = _mm512_mask_compress_epi8(v, k, v);
            let rc = nr.min(n);
            _mm512_storeu_si512(
                <&mut [u8; 64]>::try_from(&mut right[rc..rc + 64]).unwrap(),
                rv,
            );
            nr += p;
            let lv = _mm512_mask_compress_epi8(v, kl, v);
            let lc = nl.min(n);
            _mm512_storeu_si512(
                <&mut [u8; 64]>::try_from(&mut ranks[lc..lc + 64]).unwrap(),
                lv,
            );
            nl += 64 - p;
            i += 64;
        }
    }
    let rem = n - i;
    if rem != 0 {
        let kv = low64(rem);
        let v = ld512_padded(t, ranks, i, rem);
        let k = _mm512_mask_cmpgt_epu8_mask(kv, v, vt);
        let kl = _mm512_mask_cmple_epu8_mask(kv, v, vt);
        store_bm(bm, steps * 8, k, rem);
        let p = k.count_ones() as usize;
        let rv = _mm512_mask_compress_epi8(v, k, v);
        let rc = nr.min(n);
        _mm512_storeu_si512(
            <&mut [u8; 64]>::try_from(&mut right[rc..rc + 64]).unwrap(),
            rv,
        );
        nr += p;
        let lv = _mm512_mask_compress_epi8(v, kl, v);
        let lc = nl.min(n);
        _mm512_storeu_si512(
            <&mut [u8; 64]>::try_from(&mut ranks[lc..lc + 64]).unwrap(),
            lv,
        );
    }
    nr
}

/// Writes the right compaction and bitmap of `ranks`, leaving `ranks` unchanged.
#[attune(wrap, import_intrinsics)]
pub(crate) fn part_right_avx512(
    t: X64V4xToken,
    n: usize,
    ranks: &[u8],
    right: &mut [u8],
    bm: &mut [u8],
    thr: u8,
) -> usize {
    assert!(n <= u16::MAX as usize);
    assert!(n <= ranks.len());
    assert!(n + RANK_SLACK <= right.len());
    assert!(n.div_ceil(8) + RANK_SLACK <= bm.len());
    let vt = _mm512_set1_epi8(thr as i8);
    let z0 = _mm512_set1_epi64(core::hint::black_box(0i64));
    let steps = n >> 6;
    let mut nr = 0usize;
    let (r64s, _) = ranks[..steps * 64].as_chunks::<64>();
    let (bm8s, _) = bm[..steps * 8].as_chunks_mut::<8>();
    if right.len() >= u16::MAX as usize + 64 {
        let right_w: &mut [u8; u16::MAX as usize + 64] =
            (&mut right[..u16::MAX as usize + 64]).try_into().unwrap();
        let mut nr16 = 0u16;
        for (r64, bm8) in r64s.iter().zip(bm8s.iter_mut()) {
            let v = _mm512_or_si512(_mm512_loadu_si512(r64), z0);
            let k = _mm512_mask_cmpgt_epu8_mask(u64::MAX, v, vt);
            *bm8 = k.to_le_bytes();
            let p = k.count_ones() as u16;
            let rv = _mm512_mask_compress_epi8(v, k, v);
            _mm512_storeu_si512(
                <&mut [u8; 64]>::try_from(&mut right_w[usize::from(nr16)..usize::from(nr16) + 64])
                    .unwrap(),
                rv,
            );
            nr16 += p;
        }
        nr = usize::from(nr16);
    } else {
        for (r64, bm8) in r64s.iter().zip(bm8s.iter_mut()) {
            let v = _mm512_or_si512(_mm512_loadu_si512(r64), z0);
            let k = _mm512_mask_cmpgt_epu8_mask(u64::MAX, v, vt);
            *bm8 = k.to_le_bytes();
            let p = k.count_ones() as usize;
            let rv = _mm512_mask_compress_epi8(v, k, v);
            let rc = nr.min(n);
            _mm512_storeu_si512(
                <&mut [u8; 64]>::try_from(&mut right[rc..rc + 64]).unwrap(),
                rv,
            );
            nr += p;
        }
    }
    let i = steps * 64;
    let rem = n - i;
    if rem != 0 {
        let kv = low64(rem);
        let v = ld512_padded(t, ranks, i, rem);
        let k = _mm512_mask_cmpgt_epu8_mask(kv, v, vt);
        store_bm(bm, steps * 8, k, rem);
        let p = k.count_ones() as usize;
        let rv = _mm512_mask_compress_epi8(v, k, v);
        let rc = nr.min(n);
        _mm512_storeu_si512(
            <&mut [u8; 64]>::try_from(&mut right[rc..rc + 64]).unwrap(),
            rv,
        );
        nr += p;
    }
    nr
}

/// Writes only the partition bitmap of `ranks` and returns the number of set bits.
#[attune(wrap, import_intrinsics)]
pub(crate) fn part_none_avx512(
    t: X64V4xToken,
    n: usize,
    ranks: &[u8],
    bm: &mut [u8],
    thr: u8,
) -> usize {
    assert!(n <= u16::MAX as usize);
    assert!(n <= ranks.len());
    assert!(n.div_ceil(8) + RANK_SLACK <= bm.len());
    let vt = _mm512_set1_epi8(thr as i8);
    let z0 = _mm512_set1_epi64(core::hint::black_box(0i64));
    let steps = n >> 6;
    let mut nr = 0usize;
    let (r64s, _) = ranks[..steps * 64].as_chunks::<64>();
    let (bm8s, _) = bm[..steps * 8].as_chunks_mut::<8>();
    for (r64, bm8) in r64s.iter().zip(bm8s.iter_mut()) {
        let v = _mm512_or_si512(_mm512_loadu_si512(r64), z0);
        let k = _mm512_mask_cmpgt_epu8_mask(u64::MAX, v, vt);
        *bm8 = k.to_le_bytes();
        nr += k.count_ones() as usize;
    }
    let i = steps * 64;
    let rem = n - i;
    if rem != 0 {
        let kv = low64(rem);
        let v = ld512_padded(t, ranks, i, rem);
        let k = _mm512_mask_cmpgt_epu8_mask(kv, v, vt);
        store_bm(bm, steps * 8, k, rem);
        nr += k.count_ones() as usize;
    }
    nr
}

// ============================================================================
// AVX-512 V4x encode kernels (flat-region bit packing)
// ============================================================================

/// packShufD2: 4 VPERMB index vectors: codes k, k+4, ..., k+60.
static PACK_SHUF_D2: [[u8; 64]; 4] = table64!(4, |k, j| if j < 16 { (k + 4 * j) as u8 } else { 0 });
/// packShufD4: 2 VPERMB index vectors: even, odd codes.
static PACK_SHUF_D4: [[u8; 64]; 2] = table64!(2, |k, j| if j < 32 { (k + 2 * j) as u8 } else { 0 });
/// packCompact, indexed by D (3, 5, 6, 7): bytes 0..D-1 of each qword, then zero.
static PACK_COMPACT: [[u8; 64]; 8] = table64!(8, |d, j| {
    if matches!(d, 3 | 5 | 6 | 7) && j < 8 * d {
        (j / d * 8 + j % d) as u8
    } else {
        0
    }
});
/// packD3: qwords: masks A..D, multishift controls A..D.
const PACK_D3: [u64; 8] = [
    0x0000000700000007,
    0x0000070000000700,
    0x0007000000070000,
    0x0700000007000000,
    0x0000000000081C00,
    0x0000000000292105,
    0x00000000002E120A,
    0x0000000000331700,
];

#[derive(Clone, Copy)]
struct PackGroup {
    a: [__m512i; 4],
    c3: [__m512i; 4],
    cmp: __m512i,
}

#[attune(v4x, import_intrinsics)]
fn pack_group_of<const D: usize>(_t: X64V4xToken) -> PackGroup {
    let z = _mm512_setzero_si512();
    let mut g = PackGroup {
        a: [z; 4],
        c3: [z; 4],
        cmp: z,
    };
    match D {
        2 => {
            for (a, tab) in g.a.iter_mut().zip(&PACK_SHUF_D2) {
                *a = _mm512_loadu_si512(tab);
            }
        }
        4 => {
            for (a, tab) in g.a.iter_mut().zip(&PACK_SHUF_D4) {
                *a = _mm512_loadu_si512(tab);
            }
        }
        3 => {
            for k in 0..4 {
                g.a[k] = _mm512_set1_epi64(PACK_D3[k] as i64);
                g.c3[k] = _mm512_set1_epi64(PACK_D3[4 + k] as i64);
            }
            g.cmp = _mm512_loadu_si512(&PACK_COMPACT[D]);
        }
        5..=7 => {
            g.cmp = _mm512_loadu_si512(&PACK_COMPACT[D]);
            g.a[0] = _mm512_set1_epi16(((1 << D) << 8 | 1) as i16);
            g.a[1] = _mm512_set1_epi32((1 << (2 * D)) << 16 | 1);
            g.a[2] = _mm512_set1_epi64(((1u64 << (4 * D)) - 1) as i64);
        }
        _ => {}
    }
    g
}

/// Packs the 64 codes in cb (zero past the valid ones) into the low 8*D bytes.
#[attune(v4x, import_intrinsics)]
fn pack_group<const D: usize>(_t: X64V4xToken, g: &PackGroup, cb: __m512i) -> __m512i {
    match D {
        2 => {
            let g0 = _mm512_permutexvar_epi8(g.a[0], cb);
            let g1 = _mm512_slli_epi32::<2>(_mm512_permutexvar_epi8(g.a[1], cb));
            let g2 = _mm512_slli_epi32::<4>(_mm512_permutexvar_epi8(g.a[2], cb));
            let g3 = _mm512_slli_epi32::<6>(_mm512_permutexvar_epi8(g.a[3], cb));
            _mm512_or_si512(_mm512_ternarylogic_epi32::<0xFE>(g0, g1, g2), g3)
        }
        4 => {
            let g0 = _mm512_permutexvar_epi8(g.a[0], cb);
            let g1 = _mm512_slli_epi32::<4>(_mm512_permutexvar_epi8(g.a[1], cb));
            _mm512_or_si512(g0, g1)
        }
        3 => {
            let g0 = _mm512_multishift_epi64_epi8(g.c3[0], _mm512_and_si512(g.a[0], cb));
            let g1 = _mm512_multishift_epi64_epi8(g.c3[1], _mm512_and_si512(g.a[1], cb));
            let g2 = _mm512_multishift_epi64_epi8(g.c3[2], _mm512_and_si512(g.a[2], cb));
            let g3 = _mm512_multishift_epi64_epi8(g.c3[3], _mm512_and_si512(g.a[3], cb));
            let o = _mm512_or_si512(_mm512_ternarylogic_epi32::<0xFE>(g0, g1, g2), g3);
            _mm512_permutexvar_epi8(g.cmp, o)
        }
        8 => cb,
        _ => {
            // ryg multiply-as-shift pyramid (pack_d5..7_avx512).
            let x = _mm512_maddubs_epi16(g.a[0], cb);
            let x = _mm512_madd_epi16(x, g.a[1]);
            let xs = match D {
                5 => _mm512_srli_epi64::<12>(x),
                6 => _mm512_srli_epi64::<8>(x),
                _ => _mm512_srli_epi64::<4>(x),
            };
            let x = _mm512_ternarylogic_epi64::<0xE4>(x, xs, g.a[2]);
            _mm512_permutexvar_epi8(g.cmp, x)
        }
    }
}

/// Masked byte store of the first `nbytes` of a packed vector. Uses the direct masked store
/// when 64 bytes of output allocation exist; otherwise stages through a temporary. Only the
/// masked bytes are ever written in the direct form.
#[attune(v4x, import_intrinsics)]
fn st512_pack_masked(
    _t: X64V4xToken,
    dst: &mut [u8],
    off: usize,
    mask: u64,
    v: __m512i,
    nbytes: usize,
) {
    if off + 64 <= dst.len() {
        let a: &mut [u8; 64] = (&mut dst[off..off + 64]).try_into().unwrap();
        _mm512_mask_storeu_epi8(a, mask, v);
    } else {
        let mut tmp = [0u8; 64];
        _mm512_storeu_si512(&mut tmp, v);
        dst[off..off + nbytes].copy_from_slice(&tmp[..nbytes]);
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

/// Packs vertical blocks of 8*64 values. In each block, code v sits in lane v%64 at bits
/// D*(v/64); lane l's D bytes are stored at a stride of 64.
#[attune(v4x, import_intrinsics)]
#[inline(never)]
fn vert_pack512<const D: usize>(
    t: X64V4xToken,
    dst: &mut [u8],
    src: &[u8],
    blocks: usize,
    neg: __m512i,
) {
    let (src_blk, _) = src[..blocks * 512].as_chunks::<512>();
    for (sb, db) in src_blk
        .iter()
        .zip(dst[..blocks * 64 * D].chunks_exact_mut(64 * D))
    {
        let (sc, _) = sb.as_chunks::<64>();
        let (dc, _) = db.as_chunks_mut::<64>();
        let mut cols = [neg; 8];
        unroll8!(s => {
            let (j, off) = ((s * D) >> 3, (s * D) & 7);
            let v = _mm512_add_epi8(_mm512_loadu_si512(&sc[s]), neg);
            if off == 0 {
                cols[j] = v;
            } else {
                let x = sll16_512(t, v, off);
                cols[j] = _mm512_ternarylogic_epi32::<0xF8>(
                    cols[j],
                    x,
                    _mm512_set1_epi8((0xFFu8 << off) as i8),
                );
                if off + D > 8 {
                    cols[j + 1] = _mm512_and_si512(
                        srl16_512(t, v, 8 - off),
                        _mm512_set1_epi8((0xFFu8 >> (8 - off)) as i8),
                    );
                }
            }
        });
        for (dst_c, &c) in dc.iter_mut().zip(cols.iter()).take(D) {
            _mm512_storeu_si512(dst_c, c);
        }
    }
}

/// The 16-lane vertical-block form of [`vert_pack512`].
#[attune(v4x, import_intrinsics)]
#[inline(never)]
fn vert_pack128<const D: usize>(
    t: X64V4xToken,
    dst: &mut [u8],
    src: &[u8],
    blocks: usize,
    neg: __m128i,
) {
    let (src_blk, _) = src[..blocks * 128].as_chunks::<128>();
    for (sb, db) in src_blk
        .iter()
        .zip(dst[..blocks * 16 * D].chunks_exact_mut(16 * D))
    {
        let (sc, _) = sb.as_chunks::<16>();
        let (dc, _) = db.as_chunks_mut::<16>();
        let mut cols = [neg; 8];
        unroll8!(s => {
            let (j, off) = ((s * D) >> 3, (s * D) & 7);
            let v = _mm_add_epi8(_mm_loadu_si128(&sc[s]), neg);
            if off == 0 {
                cols[j] = v;
            } else {
                let x = sll16_128(t, v, off);
                cols[j] = _mm_ternarylogic_epi32::<0xF8>(
                    cols[j],
                    x,
                    _mm_set1_epi8((0xFFu8 << off) as i8),
                );
                if off + D > 8 {
                    cols[j + 1] = _mm_and_si128(
                        srl16_128(t, v, 8 - off),
                        _mm_set1_epi8((0xFFu8 >> (8 - off)) as i8),
                    );
                }
            }
        });
        for (dst_c, &c) in dc.iter_mut().zip(cols.iter()).take(D) {
            _mm_storeu_si128(dst_c, c);
        }
    }
}

/// Packs codes in natural order, 64 per iteration plus one padded tail.
#[attune(v4x, import_intrinsics)]
fn nat_pack512<const D: usize>(t: X64V4xToken, dst: &mut [u8], src: &[u8], neg: __m512i) {
    let mut n = src.len();
    if n == 0 {
        return;
    }
    let g = pack_group_of::<D>(t);
    let ks = low64(8 * D);
    let (mut si, mut di) = (0usize, 0usize);
    while n >= 64 {
        let cb = _mm512_add_epi8(ld512(t, src, si), neg);
        let p = pack_group::<D>(t, &g, cb);
        match D {
            2 => {
                let a: &mut [u8; 16] = (&mut dst[di..di + 16]).try_into().unwrap();
                _mm_storeu_si128(a, _mm512_castsi512_si128(p));
            }
            4 => {
                let a: &mut [u8; 32] = (&mut dst[di..di + 32]).try_into().unwrap();
                _mm256_storeu_si256(a, _mm512_castsi512_si256(p));
            }
            8 => st512(t, dst, di, p),
            _ => st512_pack_masked(t, dst, di, ks, p, 8 * D),
        }
        si += 64;
        di += 8 * D;
        n -= 64;
    }
    if n != 0 {
        let rem = n;
        let mut inp = [0u8; 64];
        inp[..rem].copy_from_slice(&src[si..si + rem]);
        let x = _mm512_loadu_si512(&inp);
        let kv = low64(rem);
        let cb = _mm512_maskz_add_epi8(kv, x, neg);
        let p = pack_group::<D>(t, &g, cb);
        let bytes = (rem * D).div_ceil(8);
        let k = if D == 8 { kv } else { low64(bytes) };
        st512_pack_masked(t, dst, di, k, p, bytes);
    }
}

#[attune(v4x, import_intrinsics)]
fn pack_d_avx512<const D: usize>(t: X64V4xToken, dst: &mut [u8], ranks: &[u8], base: u8) {
    let n = ranks.len();
    let (n512, n128) = vert_split(n, D as u8);
    let neg = _mm512_set1_epi8(base.wrapping_neg() as i8);
    let (mut so, mut dof) = (0usize, 0usize);
    if D < 8 && (n512 | n128) != 0 {
        vert_pack512::<D>(t, &mut dst[dof..], &ranks[so..], n512 / 512, neg);
        so += n512;
        dof += n512 * D / 8;
        vert_pack128::<D>(
            t,
            &mut dst[dof..],
            &ranks[so..],
            n128 / 128,
            _mm512_castsi512_si128(neg),
        );
        so += n128;
        dof += n128 * D / 8;
    }
    nat_pack512::<D>(t, &mut dst[dof..], &ranks[so..], neg);
}

/// Packs `ranks[i]-base` in the exact PivCo vertical/natural layout.
#[attune(wrap, import_intrinsics)]
pub(crate) fn pack_avx512(t: X64V4xToken, dst: &mut [u8], ranks: &[u8], d: u8, base: u8) {
    if ranks.is_empty() || !(2..=8).contains(&d) {
        return;
    }
    match d {
        2 => pack_d_avx512::<2>(t, dst, ranks, base),
        3 => pack_d_avx512::<3>(t, dst, ranks, base),
        4 => pack_d_avx512::<4>(t, dst, ranks, base),
        5 => pack_d_avx512::<5>(t, dst, ranks, base),
        6 => pack_d_avx512::<6>(t, dst, ranks, base),
        7 => pack_d_avx512::<7>(t, dst, ranks, base),
        _ => pack_d_avx512::<8>(t, dst, ranks, base),
    }
}

// ============================================================================
// AVX-512 GFNI/BITALG byte histogram
// ============================================================================
//
// A safe port of the histogram idea used by upstream MinLZ (itself a port of Harold
// Aptroot's MIT-licensed AVX-512 histogram). Bytes are binned by their top two bits with
// VPCOMPRESSB; within a bin, the low six bits select bit positions in per-row one-bit
// vectors. Full adders and an 8x8 bit transpose turn those bit planes into byte counts.
//
// Unlike upstream this walks unaligned rows and pads only the final partial row with
// zeroes, subtracting that padding from symbol zero at the end. The resulting counts are
// identical, while the safe implementation uses unaligned slice loads instead of aligned
// pointer arithmetic.

const HIST_BIN_SIZE: usize = 16 << 10;
const HIST_BIN_LIMIT: usize = HIST_BIN_SIZE - 64;
/// Bin pitch with sixty-four bytes of store slack. Count masking is a no-op
/// under the kernel's bounds, but proves the full-vector stores in range.
const HIST_BIN_STRIDE: usize = HIST_BIN_SIZE + 64;
/// 1023 rows of 64 bytes: no u16 counter of one round can overflow.
const HIST_ROUND_ROWS: usize = 1023;
/// Four stride-spaced bins plus enough slack to 64-byte align their base.
pub(crate) const HIST_SCRATCH: usize = 4 * HIST_BIN_STRIDE + 64;

macro_rules! hist_table64 {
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

static HIST_TRANSPOSE: [[u8; 64]; 1] = hist_table64!(1, |_k, i| (i % 8 * 8 + i / 8) as u8);

struct HistConsts {
    aff: __m512i,
    gf: __m512i,
    one: __m512i,
    lo8: __m512i,
    tp: __m512i,
    top2: __m512i,
    b40: __m512i,
    b80: __m512i,
}

#[attune(v4x, import_intrinsics)]
fn hist_consts(t: X64V4xToken) -> HistConsts {
    HistConsts {
        aff: _mm512_set1_epi64(0x2010010204080000),
        gf: _mm512_set1_epi64(0x8040201008040201u64 as i64),
        one: _mm512_set1_epi64(1),
        lo8: _mm512_set1_epi16(0xFF),
        tp: ld512(t, &HIST_TRANSPOSE[0], 0),
        top2: _mm512_set1_epi8(0xC0u8 as i8),
        b40: _mm512_set1_epi8(0x40),
        b80: _mm512_set1_epi8(0x80u8 as i8),
    }
}

/// HIST_FA: returns (majority(a,b,c), a^b^c), in upstream's operand order.
#[attune(v4x, import_intrinsics)]
fn hist_fa(_t: X64V4xToken, a: __m512i, b: __m512i, c: __m512i) -> (__m512i, __m512i) {
    let c = _mm512_ternarylogic_epi32::<0x96>(c, b, a);
    (_mm512_ternarylogic_epi32::<0xB2>(b, c, a), c)
}

#[attune(v4x, import_intrinsics)]
fn hist_transpose(_t: X64V4xToken, c: &HistConsts, v: __m512i) -> __m512i {
    let v = _mm512_permutexvar_epi8(c.tp, v);
    _mm512_popcnt_epi8(_mm512_gf2p8affine_epi64_epi8::<0>(c.gf, v))
}

/// Bins a row whose bytes are all below 0x40. Every byte goes to bin zero, so no
/// compress or mask-count chain is needed.
#[attune(v4x, import_intrinsics)]
fn hist_bin1(t: X64V4xToken, c: &HistConsts, d: __m512i, bins: &mut [u8], cnt: &mut [usize; 4]) {
    let x = _mm512_gf2p8affine_epi64_epi8::<0>(d, c.aff);
    st512(t, bins, cnt[0] & (HIST_BIN_SIZE - 1), x);
    cnt[0] += 64;
}

/// Bins a row whose bytes are all below 0x80 into bins zero and one.
#[attune(v4x, import_intrinsics)]
fn hist_bin2(t: X64V4xToken, c: &HistConsts, d: __m512i, bins: &mut [u8], cnt: &mut [usize; 4]) {
    let k6 = _mm512_test_epi8_mask(c.b40, d);
    let k0 = _mm512_testn_epi8_mask(c.b40, d);
    let x = _mm512_gf2p8affine_epi64_epi8::<0>(d, c.aff);
    st512(
        t,
        bins,
        cnt[0] & (HIST_BIN_SIZE - 1),
        _mm512_mask_compress_epi8(x, k0, x),
    );
    st512(
        t,
        bins,
        HIST_BIN_STRIDE + (cnt[1] & (HIST_BIN_SIZE - 1)),
        _mm512_mask_compress_epi8(x, k6, x),
    );
    let p = k6.count_ones() as usize;
    cnt[1] += p;
    cnt[0] += 64 - p;
}

/// Bins one full 64-byte row by its top two bits. Every cnt entry is at most
/// HIST_BIN_LIMIT, so each full-vector store has 64 bytes of room even when only its
/// compressed prefix is meaningful.
#[attune(v4x, import_intrinsics)]
fn hist_bin4(t: X64V4xToken, c: &HistConsts, d: __m512i, bins: &mut [u8], cnt: &mut [usize; 4]) {
    let top = _mm512_and_si512(c.top2, d);
    let ks = [
        _mm512_testn_epi8_mask(top, top),
        _mm512_cmpeq_epi8_mask(c.b40, top),
        _mm512_cmpeq_epi8_mask(c.b80, top),
        _mm512_cmpeq_epi8_mask(c.top2, top),
    ];
    let d = _mm512_gf2p8affine_epi64_epi8::<0>(d, c.aff);
    for (i, (&k, n)) in ks.iter().zip(cnt.iter_mut()).enumerate() {
        let v = _mm512_mask_compress_epi8(d, k, d);
        st512(t, bins, i * HIST_BIN_STRIDE + (*n & (HIST_BIN_SIZE - 1)), v);
        *n += k.count_ones() as usize;
    }
}

/// Consumes one bin of nb transformed six-bit morsels into hp's 64 u16 counters.
/// rows is exactly the 256 fixed rows of a bin.
#[attune(v4x, import_intrinsics)]
fn hist_consume(
    t: X64V4xToken,
    c: &HistConsts,
    rows_buf: &mut [[u8; 64]],
    nb: usize,
    hp: &mut [u16; 64],
) {
    let tail = nb & 63;
    if tail != 0 {
        rows_buf[nb >> 6][tail..].fill(0xFF);
    }
    let mut rows = nb.div_ceil(64);
    let mut rowi = 0usize;
    let z = _mm512_setzero_si512();
    let (mut h0, mut h1, mut w0, mut w1, mut w2) = (z, z, z, z, z);
    loop {
        let mr = rows.min(31); // 31 rows of popcounts <= 8 fit a byte
        rows -= mr;
        let mut w = z;
        for _ in 0..mr {
            let row = &rows_buf[rowi];
            rowi += 1;
            let mut x = [z; 8];
            for (r, x) in x.iter_mut().enumerate() {
                let bytes: &[u8; 8] = row[8 * r..8 * r + 8].try_into().unwrap();
                let m = _mm_cvtsi64_si128(i64::from_le_bytes(*bytes));
                *x = _mm512_sllv_epi64(c.one, _mm512_cvtepu8_epi64(m));
            }
            let [x0, x1, x2, x3, x4, x5, x6, x7] = x;
            let (x1, x2) = hist_fa(t, x0, x1, x2);
            let (x4, x5) = hist_fa(t, x3, x4, x5);
            let (x7, n0) = hist_fa(t, x6, x7, w0);
            let (x5, n0) = hist_fa(t, x2, x5, n0);
            let (x4, x7) = hist_fa(t, x1, x4, x7);
            let (x5, n1) = hist_fa(t, x7, x5, w1);
            let (w3, n2) = hist_fa(t, x5, x4, w2);
            (w0, w1, w2) = (n0, n1, n2);
            w = _mm512_add_epi8(hist_transpose(t, c, w3), w);
        }
        h0 = _mm512_add_epi16(_mm512_and_si512(c.lo8, w), h0);
        h1 = _mm512_add_epi16(_mm512_srli_epi16::<8>(w), h1);
        if rows == 0 {
            break;
        }
    }
    let (t1, t2) = (hist_transpose(t, c, w1), hist_transpose(t, c, w2));
    let w0 = _mm512_add_epi8(_mm512_add_epi8(hist_transpose(t, c, w0), t1), t1);
    let w0 = _mm512_add_epi8(_mm512_slli_epi64::<2>(t2), w0);
    let h0 = _mm512_add_epi16(_mm512_and_si512(c.lo8, w0), _mm512_slli_epi16::<3>(h0));
    let h1 = _mm512_add_epi16(_mm512_srli_epi16::<8>(w0), _mm512_slli_epi16::<3>(h1));
    let (lo, hi) = hp.split_at_mut(32);
    let hp0: &mut [u16; 32] = lo.try_into().unwrap();
    let hp1: &mut [u16; 32] = hi.try_into().unwrap();
    let cur0 = _mm512_loadu_si512(&*hp0);
    let cur1 = _mm512_loadu_si512(&*hp1);
    _mm512_storeu_si512(hp0, _mm512_add_epi16(cur0, h0));
    _mm512_storeu_si512(hp1, _mm512_add_epi16(cur1, h1));
}

/// Consumes bins holding at least thr bytes.
#[attune(v4x, import_intrinsics)]
fn hist_flush(
    t: X64V4xToken,
    c: &HistConsts,
    bins: &mut [u8],
    cnt: &mut [usize; 4],
    thr: usize,
    h16: &mut [u16; 256],
) {
    for (b, (n, hp)) in cnt
        .iter_mut()
        .zip(h16.as_chunks_mut::<64>().0.iter_mut())
        .enumerate()
    {
        if *n >= thr {
            let bin = &mut bins[b * HIST_BIN_STRIDE..b * HIST_BIN_STRIDE + HIST_BIN_SIZE];
            let (rows, rest) = bin.as_chunks_mut::<64>();
            debug_assert!(rest.is_empty());
            hist_consume(t, c, rows, *n, hp);
            *n = 0;
        }
    }
}

/// Widens and adds one round's u16 counts into h.
#[attune(v4x, import_intrinsics)]
fn hist_widen(_t: X64V4xToken, h: &mut [u32; 256], h16: &[u16; 256]) {
    let lo16 = _mm512_set1_epi32(0xFFFF);
    for (o, v) in h
        .as_chunks_mut::<32>()
        .0
        .iter_mut()
        .zip(h16.as_chunks::<32>().0)
    {
        let vv = _mm512_loadu_si512(v);
        let (lo_o, hi_o) = o.split_at_mut(16);
        let o0: &mut [u32; 16] = lo_o.try_into().unwrap();
        let o1: &mut [u32; 16] = hi_o.try_into().unwrap();
        let lo = _mm512_add_epi32(_mm512_loadu_si512(&*o0), _mm512_and_si512(lo16, vv));
        let hi = _mm512_add_epi32(_mm512_loadu_si512(&*o1), _mm512_srli_epi32::<16>(vv));
        _mm512_storeu_si512(o0, lo);
        _mm512_storeu_si512(o1, hi);
    }
}

/// Adds the byte counts of src to h. scratch must have at least HIST_SCRATCH bytes.
#[attune(wrap, import_intrinsics)]
pub(crate) fn histogram_avx512(t: X64V4xToken, h: &mut [u32; 256], src: &[u8], scratch: &mut [u8]) {
    if src.is_empty() {
        return;
    }
    assert!(scratch.len() >= HIST_SCRATCH);
    let align = (scratch.as_ptr() as usize).wrapping_neg() & 63;
    let bins_len = 4 * HIST_BIN_STRIDE;
    let bins = &mut scratch[align..align + bins_len];
    let c = hist_consts(t);

    // Align the vector rows to cache lines. The short edge pieces are counted
    // directly; full rows then use aligned loads, matching the upstream kernel's
    // important property without masked raw-memory loads.
    let src_off = src.as_ptr() as usize & 63;
    let prefix = ((64 - src_off) & 63).min(src.len());
    for &b in &src[..prefix] {
        h[usize::from(b)] += 1;
    }
    let rest = &src[prefix..];
    let body_len = rest.len() & !63;
    let body = &rest[..body_len];
    for &b in &rest[body_len..] {
        h[usize::from(b)] += 1;
    }

    let mut pos = 0usize;
    let mut h16 = [0u16; 256];
    while pos < body.len() {
        h16.fill(0);
        let mut cnt = [0usize; 4];
        let rows = ((body.len() - pos) / 64).min(HIST_ROUND_ROWS);
        let round = &body[pos..pos + rows * 64];
        let mut row = 0usize;
        // Keep rows in specialized one/two/four-bin loops as upstream does.
        // Loading the next row before the current row's stores hides much of
        // the load latency, and long same-class input runs avoid reclassifying
        // every row through the complete branch ladder.
        'recheck: while row < rows {
            let mx = cnt.into_iter().fold(0, usize::max);
            if mx >= HIST_BIN_LIMIT {
                hist_flush(t, &c, bins, &mut cnt, HIST_BIN_LIMIT, &mut h16);
                continue;
            }
            let mut left = (((HIST_BIN_LIMIT - mx) >> 6) + 1).min(rows - row);
            let mut d;
            loop {
                d = ld512(t, round, 64 * row);
                if _mm512_test_epi8_mask(c.top2, d) != 0 {
                    break;
                }
                hist_bin1(t, &c, d, bins, &mut cnt);
                row += 1;
                left -= 1;
                if left == 0 {
                    continue 'recheck;
                }
            }
            loop {
                let ahead_row = (row + 1).min(rows - 1);
                let nxt = ld512(t, round, 64 * ahead_row);
                if _mm512_movepi8_mask(d) != 0 {
                    break;
                }
                hist_bin2(t, &c, d, bins, &mut cnt);
                d = nxt;
                row += 1;
                left -= 1;
                if left == 0 {
                    continue 'recheck;
                }
            }
            loop {
                let ahead_row = (row + 1).min(rows - 1);
                let nxt = ld512(t, round, 64 * ahead_row);
                hist_bin4(t, &c, d, bins, &mut cnt);
                d = nxt;
                row += 1;
                left -= 1;
                if left == 0 {
                    continue 'recheck;
                }
            }
        }
        hist_flush(t, &c, bins, &mut cnt, 1, &mut h16);
        hist_widen(t, h, &h16);
        pos += rows * 64;
    }
}
