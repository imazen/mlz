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

//! Pure safe-Rust x86_64 AVX2 (V3) PivCo encode kernels.

use archmage::prelude::*;

use super::vert_split;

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

#[attune(v3, import_intrinsics)]
fn ld128_v3(_t: X64V3Token, s: &[u8], off: usize) -> __m128i {
    let a: &[u8; 16] = s[off..off + 16].try_into().unwrap();
    _mm_loadu_si128(a)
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

// ============================================================================
// AVX2 encode kernels
// ============================================================================

#[allow(clippy::type_complexity)]
const fn p16_tabs() -> ([[u8; 16]; 256], [[u8; 32]; 256], [[u8; 16]; 256]) {
    let (mut ta, mut tb, mut tc) = ([[0; 16]; 256], [[0; 32]; 256], [[0x80; 16]; 256]);
    let mut m = 0;
    while m < 256 {
        let (mut al, mut ar, mut bl, mut br, mut nr) = (0usize, 15usize, 8usize, 15usize, 0usize);
        let mut k = 0;
        while k < 8 {
            if (m >> k) & 1 != 0 {
                ta[m][ar] = k as u8;
                tb[m][br] = 8 + k as u8;
                tc[m][nr] = k as u8;
                ar -= 1;
                br -= 1;
                nr += 1;
            } else {
                ta[m][al] = k as u8;
                tb[m][bl] = 8 + k as u8;
                al += 1;
                bl += 1;
            }
            k += 1;
        }
        m += 1;
    }
    (ta, tb, tc)
}

const fn pre_r() -> [[[u8; 16]; 256]; 9] {
    let mut t = [[[0x80; 16]; 256]; 9];
    let mut nlo = 0;
    while nlo < 9 {
        let mut m = 0;
        while m < 256 {
            let (mut pos, mut k) = (nlo, 0);
            while k < 8 {
                if (m >> k) & 1 != 0 {
                    t[nlo][m][pos] = 8 + k as u8;
                    pos += 1;
                }
                k += 1;
            }
            m += 1;
        }
        nlo += 1;
    }
    t
}

#[repr(align(64))]
struct AlignedP16A([[u8; 16]; 256]);
#[repr(align(64))]
struct AlignedP16B([[u8; 32]; 256]);
#[repr(align(64))]
struct AlignedPrer([[[u8; 16]; 256]; 9]);

#[allow(clippy::type_complexity)]
const P16T: ([[u8; 16]; 256], [[u8; 32]; 256], [[u8; 16]; 256]) = p16_tabs();
static P16A: AlignedP16A = AlignedP16A(P16T.0);
static P16B: AlignedP16B = AlignedP16B(P16T.1);
static CTABR: AlignedP16A = AlignedP16A(P16T.2);
static PRER: AlignedPrer = AlignedPrer(pre_r());

#[attune(v3, import_intrinsics)]
fn ld256_v3(_t: X64V3Token, s: &[u8], off: usize) -> __m256i {
    let a: &[u8; 32] = s[off..off + 32].try_into().unwrap();
    _mm256_loadu_si256(a)
}

#[attune(v3, import_intrinsics)]
fn mask32_v3(_t: X64V3Token, v: __m256i, thr: __m256i) -> u32 {
    !(_mm256_movemask_epi8(_mm256_cmpeq_epi8(thr, _mm256_max_epu8(v, thr))) as u32)
}

#[attune(v3, import_intrinsics)]
fn mask16_v3(_t: X64V3Token, v: __m128i, thr: __m128i) -> u32 {
    (_mm_movemask_epi8(_mm_cmpeq_epi8(thr, _mm_max_epu8(v, thr))) as u32) ^ 0xFFFF
}

/// Compacts 16 lanes as upstream's x86 `P16`: lefts forward from lane zero,
/// rights backward from lane fifteen.
#[attune(v3, import_intrinsics)]
fn p16_v3(_t: X64V3Token, v: __m128i, m: u32, sh: u32) -> __m128i {
    let a = ((m >> sh) & 0xFF) as usize;
    let b = ((m >> (sh + 8)) & 0xFF) as usize;
    let off = ((a as u32).count_ones() as usize) & 15;
    let tb: &[u8; 16] = P16B.0[b][off..off + 16].try_into().unwrap();
    let av = _mm_loadu_si128(&P16A.0[a]);
    let bv = _mm_loadu_si128(tb);
    _mm_shuffle_epi8(v, _mm_or_si128(av, bv))
}

/// Compacts the right lanes of v in order to its low lanes.
#[attune(v3, import_intrinsics)]
fn pc16_v3(_t: X64V3Token, v: __m128i, m: u32, sh: u32) -> __m128i {
    let a = ((m >> sh) & 0xFF) as usize;
    let b = ((m >> (sh + 8)) & 0xFF) as usize;
    let pre = &PRER.0[((a as u32).count_ones() as usize).min(8)][b];
    let av = _mm_loadu_si128(&CTABR.0[a]);
    let pv = _mm_loadu_si128(pre);
    _mm_shuffle_epi8(v, _mm_min_epu8(av, pv))
}

const PART_KIND_FULL: u8 = 0;
const PART_KIND_RIGHT: u8 = 1;
const PART_KIND_NONE: u8 = 2;

/// Scalar tail for the AVX2 partition kernels. `i` is a multiple of 16, hence
/// bitmap-byte aligned.
#[allow(clippy::too_many_arguments)]
fn part_tail_scalar<const KIND: u8>(
    n: usize,
    mut i: usize,
    ranks: &mut [u8],
    right: &mut [u8],
    bm: &mut [u8],
    thr: u8,
    mut nl: usize,
    mut nr: usize,
) -> usize {
    while i < n {
        if i.is_multiple_of(8) {
            bm[i / 8] = 0;
        }
        let v = ranks[i];
        let g = usize::from(v > thr);
        bm[i / 8] |= (g << (i % 8)) as u8;
        if KIND != PART_KIND_NONE {
            right[nr] = v;
        }
        if KIND == PART_KIND_FULL {
            ranks[nl] = v;
        }
        nr += g;
        nl += g ^ 1;
        i += 1;
    }
    nr
}

#[attune(v3, import_intrinsics)]
fn part_avx2<const KIND: u8>(
    t: X64V3Token,
    n: usize,
    ranks: &mut [u8],
    right: &mut [u8],
    bm: &mut [u8],
    thr: u8,
) -> usize {
    assert!(n <= u16::MAX as usize);
    assert!(n + 64 <= ranks.len());
    assert!(KIND == PART_KIND_NONE || n + 64 <= right.len());
    assert!(n.div_ceil(8) + 8 <= bm.len());
    let vthr = _mm256_set1_epi8(thr as i8);
    let thr16 = _mm256_castsi256_si128(vthr);
    let rev = _mm_setr_epi8(15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0);
    let (mut i, mut nl, mut nr, mut bi) = (0usize, 0usize, 0usize, 0usize);

    let steps = n >> 5;
    let bm_steps = &mut bm[..steps * 4];
    for bm4 in bm_steps.as_chunks_mut::<4>().0 {
        let v0 = ld256_v3(t, ranks, i);
        let m = mask32_v3(t, v0, vthr);
        *bm4 = m.to_le_bytes();
        if KIND != PART_KIND_NONE {
            let lo = ((m & 0xFFFF).count_ones() as usize).min(16);
            let x0 = _mm256_castsi256_si128(v0);
            let x1 = _mm256_extracti128_si256::<1>(v0);
            if KIND == PART_KIND_FULL {
                // Both 16-byte stores per side stay within a fixed 32-byte window at every
                // tree depth (`lo <= 16` => `16 - lo <= 16`), collapsing 4 dynamic checks to 2.
                let lwin: &mut [u8; 32] = (&mut ranks[nl..nl + 32]).try_into().unwrap();
                let rwin: &mut [u8; 32] = (&mut right[nr..nr + 32]).try_into().unwrap();
                let c0 = p16_v3(t, x0, m, 0);
                _mm_storeu_si128(<&mut [u8; 16]>::try_from(&mut lwin[0..16]).unwrap(), c0);
                _mm_storeu_si128(
                    <&mut [u8; 16]>::try_from(&mut rwin[0..16]).unwrap(),
                    _mm_shuffle_epi8(c0, rev),
                );
                let c1 = p16_v3(t, x1, m, 16);
                let l1 = 16 - lo;
                _mm_storeu_si128(
                    <&mut [u8; 16]>::try_from(&mut lwin[l1..l1 + 16]).unwrap(),
                    c1,
                );
                _mm_storeu_si128(
                    <&mut [u8; 16]>::try_from(&mut rwin[lo..lo + 16]).unwrap(),
                    _mm_shuffle_epi8(c1, rev),
                );
            } else {
                let rwin: &mut [u8; 32] = (&mut right[nr..nr + 32]).try_into().unwrap();
                _mm_storeu_si128(
                    <&mut [u8; 16]>::try_from(&mut rwin[0..16]).unwrap(),
                    pc16_v3(t, x0, m, 0),
                );
                _mm_storeu_si128(
                    <&mut [u8; 16]>::try_from(&mut rwin[lo..lo + 16]).unwrap(),
                    pc16_v3(t, x1, m, 16),
                );
            }
        }
        let pc = m.count_ones() as usize;
        nr += pc;
        nl += 32 - pc;
        i += 32;
        bi += 4;
    }
    if i + 16 <= n {
        let v = ld128_v3(t, ranks, i);
        let m = mask16_v3(t, v, thr16);
        bm[bi..bi + 2].copy_from_slice(&(m as u16).to_le_bytes());
        if KIND == PART_KIND_FULL {
            let c = p16_v3(t, v, m, 0);
            st128_v3(t, ranks, nl, c);
            st128_v3(t, right, nr, _mm_shuffle_epi8(c, rev));
        } else if KIND == PART_KIND_RIGHT {
            st128_v3(t, right, nr, pc16_v3(t, v, m, 0));
        }
        let pc = m.count_ones() as usize;
        nr += pc;
        nl += 16 - pc;
        i += 16;
    }
    part_tail_scalar::<KIND>(n, i, ranks, right, bm, thr, nl, nr)
}

/// Partitions `ranks` in place by `rank > thr`, compacting the right side into `right`.
#[attune(wrap, import_intrinsics)]
pub(crate) fn part_full_avx2(
    t: X64V3Token,
    n: usize,
    ranks: &mut [u8],
    right: &mut [u8],
    bm: &mut [u8],
    thr: u8,
) -> usize {
    part_avx2::<PART_KIND_FULL>(t, n, ranks, right, bm, thr)
}

/// Partitions without compacting the left side.
#[attune(wrap, import_intrinsics)]
pub(crate) fn part_right_avx2(
    t: X64V3Token,
    n: usize,
    ranks: &[u8],
    right: &mut [u8],
    bm: &mut [u8],
    thr: u8,
) -> usize {
    part_right_readonly(t, n, ranks, right, bm, thr)
}

#[attune(v3, import_intrinsics)]
fn part_right_readonly(
    t: X64V3Token,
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
    let vthr = _mm256_set1_epi8(thr as i8);
    let thr16 = _mm256_castsi256_si128(vthr);
    let steps = n >> 5;
    let (mut nr, mut i, mut bi) = (0usize, 0usize, 0usize);
    let (rank32, _) = ranks[..steps * 32].as_chunks::<32>();
    let (bm4s, _) = bm[..steps * 4].as_chunks_mut::<4>();
    for (r32, bm4) in rank32.iter().zip(bm4s.iter_mut()) {
        let v0 = _mm256_loadu_si256(r32);
        let m = mask32_v3(t, v0, vthr);
        *bm4 = m.to_le_bytes();
        let lo = ((m & 0xFFFF).count_ones() as usize).min(16);
        let x0 = _mm256_castsi256_si128(v0);
        let x1 = _mm256_extracti128_si256::<1>(v0);
        let rwin: &mut [u8; 32] = (&mut right[nr..nr + 32]).try_into().unwrap();
        _mm_storeu_si128(
            <&mut [u8; 16]>::try_from(&mut rwin[0..16]).unwrap(),
            pc16_v3(t, x0, m, 0),
        );
        _mm_storeu_si128(
            <&mut [u8; 16]>::try_from(&mut rwin[lo..lo + 16]).unwrap(),
            pc16_v3(t, x1, m, 16),
        );
        nr += m.count_ones() as usize;
        i += 32;
        bi += 4;
    }
    if i + 16 <= n {
        let v = ld128_v3(t, ranks, i);
        let m = mask16_v3(t, v, thr16);
        bm[bi..bi + 2].copy_from_slice(&(m as u16).to_le_bytes());
        st128_v3(t, right, nr, pc16_v3(t, v, m, 0));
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

/// Writes only the bitmap and returns the right count.
#[attune(wrap, import_intrinsics)]
pub(crate) fn part_none_avx2(
    t: X64V3Token,
    n: usize,
    ranks: &[u8],
    bm: &mut [u8],
    thr: u8,
) -> usize {
    assert!(n <= u16::MAX as usize);
    assert!(n <= ranks.len());
    assert!(n.div_ceil(8) + 8 <= bm.len());
    let vthr = _mm256_set1_epi8(thr as i8);
    let thr16 = _mm256_castsi256_si128(vthr);
    let steps = n >> 5;
    let (mut nr, mut i, mut bi) = (0usize, 0usize, 0usize);
    let (rank32, _) = ranks[..steps * 32].as_chunks::<32>();
    let (bm4s, _) = bm[..steps * 4].as_chunks_mut::<4>();
    for (r32, bm4) in rank32.iter().zip(bm4s.iter_mut()) {
        let m = mask32_v3(t, _mm256_loadu_si256(r32), vthr);
        *bm4 = m.to_le_bytes();
        nr += m.count_ones() as usize;
        i += 32;
        bi += 4;
    }
    if i + 16 <= n {
        let m = mask16_v3(t, ld128_v3(t, ranks, i), thr16);
        bm[bi..bi + 2].copy_from_slice(&(m as u16).to_le_bytes());
        nr += m.count_ones() as usize;
        i += 16;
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

/// The byte-shuffle controls that compact each 128-bit lane's packed qwords
/// for multiply-as-shift natural packing.
static RYG_CMP_BYTES: [[u8; 32]; 9] = {
    let mut t = [[0x80u8; 32]; 9];
    let mut d = 2;
    while d <= 7 {
        let mut k = 0;
        while k < 32 {
            let e = k % 16;
            t[d][k] = if e < d {
                e as u8
            } else if e < 2 * d {
                (8 + e - d) as u8
            } else {
                0x80
            };
            k += 1;
        }
        d += 1;
    }
    t
};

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
fn srl16_v3(_t: X64V3Token, v: __m256i, n: usize) -> __m256i {
    match n {
        1 => _mm256_srli_epi16::<1>(v),
        2 => _mm256_srli_epi16::<2>(v),
        3 => _mm256_srli_epi16::<3>(v),
        4 => _mm256_srli_epi16::<4>(v),
        5 => _mm256_srli_epi16::<5>(v),
        6 => _mm256_srli_epi16::<6>(v),
        7 => _mm256_srli_epi16::<7>(v),
        _ => v,
    }
}

#[attune(v3, import_intrinsics)]
fn srl64_v3(_t: X64V3Token, v: __m256i, n: usize) -> __m256i {
    match n {
        4 => _mm256_srli_epi64::<4>(v),
        8 => _mm256_srli_epi64::<8>(v),
        12 => _mm256_srli_epi64::<12>(v),
        16 => _mm256_srli_epi64::<16>(v),
        20 => _mm256_srli_epi64::<20>(v),
        24 => _mm256_srli_epi64::<24>(v),
        _ => v,
    }
}

#[attune(v3, import_intrinsics)]
fn ldw_v3(t: X64V3Token, s: &[u8], off: usize, w: usize) -> __m256i {
    if w == 32 {
        ld256_v3(t, s, off)
    } else {
        _mm256_castsi128_si256(ld128_v3(t, s, off))
    }
}

#[attune(v3, import_intrinsics)]
fn stw_v3(t: X64V3Token, s: &mut [u8], off: usize, w: usize, v: __m256i) {
    if w == 32 {
        st256_v3(t, s, off, v);
    } else {
        st128_v3(t, s, off, _mm256_castsi256_si128(v));
    }
}

/// Packs one vertical-block body. Code `s*stride+l` contributes D bits at
/// bit offset `s*D` of output lane l.
#[attune(v3, import_intrinsics)]
fn vert_body_v3<const D: usize>(
    t: X64V3Token,
    dst: &mut [u8],
    src: &[u8],
    w: usize,
    stride: usize,
    off: usize,
    base: __m256i,
) {
    let mut cols = [_mm256_setzero_si256(); 8];
    unroll8!(s => {
        let (j, o) = ((s * D) >> 3, (s * D) & 7);
        let v = _mm256_subs_epu8(ldw_v3(t, src, stride * s + off, w), base);
        if o == 0 {
            cols[j] = v;
        } else {
            let hi_mask = _mm256_set1_epi8(((0xFFu16 << o) as u8) as i8);
            let x = _mm256_and_si256(sll16_v3(t, v, o), hi_mask);
            cols[j] = _mm256_or_si256(cols[j], x);
            if o + D > 8 {
                let lo_mask = _mm256_set1_epi8(((0xFFu16 >> (8 - o)) as u8) as i8);
                cols[j + 1] = _mm256_and_si256(srl16_v3(t, v, 8 - o), lo_mask);
            }
        }
    });
    for (j, &c) in cols.iter().enumerate().take(D) {
        stw_v3(t, dst, stride * j + off, w, c);
    }
}

/// Turns 16 or 32 codes in v into 2D packed bytes per 128-bit lane (or the
/// natural byte order for D=4/8), using upstream's multiply-as-shift form.
#[attune(v3, import_intrinsics)]
fn code16_v3<const D: usize>(t: X64V3Token, v: __m256i) -> __m256i {
    match D {
        8 => v,
        4 => {
            let v = _mm256_maddubs_epi16(_mm256_set1_epi16(0x1001), v);
            _mm256_packus_epi16(v, v)
        }
        _ => {
            let c0 = _mm256_set1_epi16((1usize | (1usize << (D + 8))) as i16);
            let c1 = _mm256_set1_epi32((1usize | (1usize << (2 * D + 16))) as i32);
            let c3 = _mm256_set1_epi64x(((1u64 << (4 * D)) - 1) as i64);
            let v = _mm256_madd_epi16(_mm256_maddubs_epi16(c0, v), c1);
            let xs = _mm256_andnot_si256(c3, srl64_v3(t, v, 32 - 4 * D));
            let v = _mm256_or_si256(_mm256_and_si256(v, c3), xs);
            let cmp = _mm256_loadu_si256(&RYG_CMP_BYTES[D]);
            _mm256_shuffle_epi8(v, cmp)
        }
    }
}

#[attune(v3, import_intrinsics)]
fn store_exact_v3(_t: X64V3Token, dst: &mut [u8], off: usize, n: usize, v: __m128i) {
    let mut tmp = [0u8; 16];
    _mm_storeu_si128(&mut tmp, v);
    dst[off..off + n].copy_from_slice(&tmp[..n]);
}

/// Natural-order packing for the tail of a flat region.
#[attune(v3, import_intrinsics)]
fn natural_v3<const D: usize>(t: X64V3Token, dst: &mut [u8], src: &[u8], base: __m256i) {
    let mut cnt = src.len();
    if cnt == 0 {
        return;
    }
    let (per32, per16) = if D == 8 { (32, 16) } else { (4 * D, 2 * D) };
    let end = (cnt * D).div_ceil(8);
    let (mut si, mut o) = (0usize, 0usize);
    while cnt >= 32 {
        if D != 4 && D != 8 && end - o < 2 * D + 16 {
            break;
        }
        let v = code16_v3::<D>(t, _mm256_subs_epu8(ld256_v3(t, src, si), base));
        match D {
            8 => st256_v3(t, dst, o, v),
            4 => {
                let x = _mm256_castsi256_si128(_mm256_permute4x64_epi64::<0x08>(v));
                st128_v3(t, dst, o, x);
            }
            _ => {
                st128_v3(t, dst, o, _mm256_castsi256_si128(v));
                st128_v3(t, dst, o + 2 * D, _mm256_extracti128_si256::<1>(v));
            }
        }
        si += 32;
        o += per32;
        cnt -= 32;
    }
    while cnt >= 16 {
        let x = _mm256_castsi128_si256(ld128_v3(t, src, si));
        let v = _mm256_castsi256_si128(code16_v3::<D>(t, _mm256_subs_epu8(x, base)));
        store_exact_v3(t, dst, o, per16, v);
        si += 16;
        o += per16;
        cnt -= 16;
    }
    if cnt > 0 {
        let mut inp = [0u8; 16];
        inp[..cnt].copy_from_slice(&src[si..si + cnt]);
        let x = _mm256_castsi128_si256(_mm_loadu_si128(&inp));
        let v = _mm256_castsi256_si128(code16_v3::<D>(t, _mm256_subs_epu8(x, base)));
        let bytes = if D == 8 { cnt } else { (cnt * D).div_ceil(8) };
        store_exact_v3(t, dst, o, bytes, v);
    }
}

/// Packs `ranks[i]-base` in the exact PivCo vertical/natural layout.
#[attune(wrap, import_intrinsics)]
pub(crate) fn pack_avx2(t: X64V3Token, dst: &mut [u8], ranks: &[u8], d: u8, base: u8) {
    if ranks.is_empty() || !(2..=8).contains(&d) {
        return;
    }
    match d {
        2 => pack_d_avx2::<2>(t, dst, ranks, base),
        3 => pack_d_avx2::<3>(t, dst, ranks, base),
        4 => pack_d_avx2::<4>(t, dst, ranks, base),
        5 => pack_d_avx2::<5>(t, dst, ranks, base),
        6 => pack_d_avx2::<6>(t, dst, ranks, base),
        7 => pack_d_avx2::<7>(t, dst, ranks, base),
        _ => pack_d_avx2::<8>(t, dst, ranks, base),
    }
}

#[attune(v3, import_intrinsics)]
fn pack_d_avx2<const D: usize>(t: X64V3Token, dst: &mut [u8], ranks: &[u8], base: u8) {
    let n = ranks.len();
    let (n512, n128) = vert_split(n, D as u8);
    let vb = _mm256_set1_epi8(base as i8);
    let (mut so, mut dof) = (0usize, 0usize);
    if D < 8 {
        if n512 > 0 {
            let d_bytes = n512 * D / 8;
            for (sb, db) in ranks[..n512]
                .as_chunks::<512>()
                .0
                .iter()
                .zip(dst[..d_bytes].chunks_exact_mut(64 * D))
            {
                if D == 7 {
                    vert_body_v3::<D>(t, db, sb, 16, 64, 0, vb);
                    vert_body_v3::<D>(t, db, sb, 16, 64, 16, vb);
                    vert_body_v3::<D>(t, db, sb, 16, 64, 32, vb);
                    vert_body_v3::<D>(t, db, sb, 16, 64, 48, vb);
                } else {
                    vert_body_v3::<D>(t, db, sb, 32, 64, 0, vb);
                    vert_body_v3::<D>(t, db, sb, 32, 64, 32, vb);
                }
            }
            so += n512;
            dof += d_bytes;
        }
        if n128 > 0 {
            let d_bytes = n128 * D / 8;
            for (sb, db) in ranks[so..so + n128]
                .as_chunks::<128>()
                .0
                .iter()
                .zip(dst[dof..dof + d_bytes].chunks_exact_mut(16 * D))
            {
                vert_body_v3::<D>(t, db, sb, 16, 16, 0, vb);
            }
            so += n128;
            dof += d_bytes;
        }
    }
    natural_v3::<D>(t, &mut dst[dof..], &ranks[so..], vb);
}

/// Sets `ranks[i] = s2r[src[i]]` and returns the largest rank written.
#[attune(wrap, import_intrinsics)]
pub(crate) fn gather_avx2(t: X64V3Token, ranks: &mut [u8], src: &[u8], s2r: &[u8; 256]) -> u8 {
    // Vectorized hi-table init (16 AVX2 steps) + zero-bounds-check pairwise u16 writes
    // (3 load / 2 store ports per cycle, no shift-chain serialization) + AVX2 max scan in L1.
    let mut hi_bytes = [0u8; 512];
    let (s2r16, _) = s2r.as_chunks::<16>();
    let (hi32, _) = hi_bytes.as_chunks_mut::<32>();
    for (s, h) in s2r16.iter().zip(hi32.iter_mut()) {
        let v = _mm256_cvtepu8_epi16(_mm_loadu_si128(s));
        _mm256_storeu_si256(h, _mm256_slli_epi16::<8>(v));
    }
    let hi: &[u16; 256] = bytemuck::cast_ref(&hi_bytes);

    let n = src.len();
    let ranks = &mut ranks[..n];
    let (src16, src_rem) = src.as_chunks::<16>();
    let (dst16, dst_rem) = ranks.as_chunks_mut::<16>();
    for (s, d) in src16.iter().zip(dst16.iter_mut()) {
        let sp: &[[u8; 2]; 8] = bytemuck::cast_ref(s);
        let dp: &mut [[u8; 2]; 8] = bytemuck::cast_mut(d);
        for p in 0..4 {
            let x = u16::from(s2r[usize::from(sp[p][0])]) + hi[usize::from(sp[p][1])];
            dp[p] = x.to_le_bytes();
            let y = u16::from(s2r[usize::from(sp[p + 4][0])]) + hi[usize::from(sp[p + 4][1])];
            dp[p + 4] = y.to_le_bytes();
        }
    }
    for (r, &b) in dst_rem.iter_mut().zip(src_rem.iter()) {
        *r = s2r[usize::from(b)];
    }

    if n < 32 {
        return ranks.iter().copied().max().unwrap_or(0);
    }
    let mut m = _mm256_setzero_si256();
    for c in ranks.as_chunks::<32>().0 {
        m = _mm256_max_epu8(m, _mm256_loadu_si256(c));
    }
    m = _mm256_max_epu8(m, ld256_v3(t, ranks, n - 32));
    let mut x = _mm_max_epu8(_mm256_castsi256_si128(m), _mm256_extracti128_si256::<1>(m));
    x = _mm_max_epu8(x, _mm_srli_si128::<8>(x));
    x = _mm_max_epu8(x, _mm_srli_si128::<4>(x));
    x = _mm_max_epu8(x, _mm_srli_si128::<2>(x));
    x = _mm_max_epu8(x, _mm_srli_si128::<1>(x));
    _mm_cvtsi128_si32(x) as u8
}
