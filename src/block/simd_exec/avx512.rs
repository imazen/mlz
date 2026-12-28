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

use super::{MAX_LEN, cold_hint};

// ============================================================================
// Pure-safe AVX-512 (X64V4xToken) Batched 64-op Executor + Stream Stats
// ============================================================================

pub(super) const ESC_BRANCH: u8 = 0;
pub(super) const ESC_NONE: u8 = 1;
pub(super) const ESC_WIDE: u8 = 2;

const BATCH: usize = 64;

static PERM_TAB_X86: [[u8; 32]; 64] = {
    let mut t = [[0u8; 32]; 64];
    let mut r = 0;
    while r < 64 {
        let p = if r == 0 {
            1
        } else if r > MAX_LEN {
            MAX_LEN
        } else {
            r
        };
        let mut i = 0;
        while i < 32 {
            t[r][i] = (i % p) as u8;
            i += 1;
        }
        r += 1;
    }
    t
};

#[repr(C, align(64))]
struct Batch512 {
    llx: [u8; BATCH],
    offx: [u32; BATCH],
    llw: [u16; BATCH],
    mlw: [u16; BATCH],
}

#[attune(wrap, import_intrinsics)]
pub(super) fn tok_stats_v4x(_t: X64V4xToken, b: &[u8]) -> (usize, usize, usize, usize, bool) {
    let zero = _mm512_setzero_si512();
    let (mut out, mut lit, mut rep, mut esc) = (zero, zero, zero, zero);
    let (m3f, m4, m2, m1) = (
        _mm512_set1_epi8(0x3f),
        _mm512_set1_epi8(4),
        _mm512_set1_epi8(2),
        _mm512_set1_epi8(1),
    );
    let max_v = _mm512_set1_epi8(135u8 as i8);
    let mut bad = 0u64;

    let (chunks, tail) = b.as_chunks::<64>();
    for chunk in chunks {
        let t = _mm512_loadu_si512(chunk);
        let x = _mm512_and_si512(_mm512_srli_epi16::<2>(t), m3f);
        out = _mm512_add_epi64(_mm512_sad_epu8(x, zero), out);
        lit = _mm512_add_epi64(_mm512_sad_epu8(_mm512_and_si512(t, m2), zero), lit);
        rep = _mm512_add_epi64(_mm512_sad_epu8(_mm512_and_si512(t, m1), zero), rep);
        let e = _mm512_and_si512(_mm512_and_si512(_mm512_srli_epi16::<5>(t), t), m4);
        esc = _mm512_add_epi64(_mm512_sad_epu8(e, zero), esc);
        bad |= _mm512_cmpgt_epu8_mask(t, max_v);
    }
    if !tail.is_empty() {
        let mut pad = [0u8; 64];
        pad[..tail.len()].copy_from_slice(tail);
        let t = _mm512_loadu_si512(&pad);
        let x = _mm512_and_si512(_mm512_srli_epi16::<2>(t), m3f);
        out = _mm512_add_epi64(_mm512_sad_epu8(x, zero), out);
        lit = _mm512_add_epi64(_mm512_sad_epu8(_mm512_and_si512(t, m2), zero), lit);
        rep = _mm512_add_epi64(_mm512_sad_epu8(_mm512_and_si512(t, m1), zero), rep);
        let e = _mm512_and_si512(_mm512_and_si512(_mm512_srli_epi16::<5>(t), t), m4);
        esc = _mm512_add_epi64(_mm512_sad_epu8(e, zero), esc);
        bad |= _mm512_cmpgt_epu8_mask(t, max_v);
    }
    (
        _mm512_reduce_add_epi64(out) as usize,
        _mm512_reduce_add_epi64(lit) as usize,
        _mm512_reduce_add_epi64(rep) as usize,
        _mm512_reduce_add_epi64(esc) as usize,
        bad == 0,
    )
}

#[attune(wrap, import_intrinsics)]
pub(super) fn ll_stats_v4x(_t: X64V4xToken, b: &[u8]) -> (usize, usize, bool) {
    let zero = _mm512_setzero_si512();
    let (mut acc, mut cnt) = (zero, 0usize);
    let c33 = _mm512_set1_epi8((MAX_LEN + 1) as i8);
    let mut bad = 0u64;

    let (chunks, tail) = b.as_chunks::<64>();
    for chunk in chunks {
        let t = _mm512_loadu_si512(chunk);
        cnt += _mm512_cmpeq_epi8_mask(t, c33).count_ones() as usize;
        acc = _mm512_add_epi64(_mm512_sad_epu8(t, zero), acc);
        bad |= _mm512_cmpgt_epu8_mask(t, c33) | _mm512_testn_epi8_mask(t, t);
    }
    if !tail.is_empty() {
        let mut pad = [0u8; 64];
        pad[..tail.len()].copy_from_slice(tail);
        let kv = (1u64 << tail.len()) - 1;
        let t = _mm512_loadu_si512(&pad);
        cnt += _mm512_cmpeq_epi8_mask(t, c33).count_ones() as usize;
        acc = _mm512_add_epi64(_mm512_sad_epu8(t, zero), acc);
        bad |= _mm512_mask_cmpgt_epu8_mask(kv, t, c33) | _mm512_mask_testn_epi8_mask(kv, t, t);
    }
    (_mm512_reduce_add_epi64(acc) as usize, cnt, bad == 0)
}

#[attune(wrap, import_intrinsics)]
pub(super) fn off_stats_v4x(_t: X64V4xToken, b: &[u8]) -> (usize, usize, bool) {
    let zero = _mm512_setzero_si512();
    let (mut acc, mut cnt) = (zero, 0usize);
    let (c175, m1f) = (_mm512_set1_epi8(175u8 as i8), _mm512_set1_epi8(0x1f));
    let mut bad = 0u64;

    let (chunks, tail) = b.as_chunks::<64>();
    for chunk in chunks {
        let t = _mm512_loadu_si512(chunk);
        let x = _mm512_and_si512(_mm512_srli_epi16::<3>(t), m1f);
        cnt += _mm512_testn_epi8_mask(x, x).count_ones() as usize;
        acc = _mm512_add_epi64(_mm512_sad_epu8(x, zero), acc);
        bad |= _mm512_cmpgt_epu8_mask(t, c175) | _mm512_testn_epi8_mask(t, t);
    }
    if !tail.is_empty() {
        let mut pad = [0u8; 64];
        pad[..tail.len()].copy_from_slice(tail);
        let kv = (1u64 << tail.len()) - 1;
        let t = _mm512_loadu_si512(&pad);
        let x = _mm512_and_si512(_mm512_srli_epi16::<3>(t), m1f);
        cnt += _mm512_mask_testn_epi8_mask(kv, x, x).count_ones() as usize;
        acc = _mm512_add_epi64(_mm512_sad_epu8(x, zero), acc);
        bad |= _mm512_mask_cmpgt_epu8_mask(kv, t, c175) | _mm512_mask_testn_epi8_mask(kv, t, t);
    }
    (_mm512_reduce_add_epi64(acc) as usize, cnt, bad == 0)
}

#[attune(wrap, import_intrinsics)]
#[allow(clippy::too_many_arguments)]
pub(super) fn exec_v4x<const DELTA: bool, const FLAT: bool, const ESC: u8>(
    _t: X64V4xToken,
    dst: &mut [u8],
    lits: &[u8],
    tok: &[u8],
    ll: &[u8],
    offc: &[u8],
    raw: &[u8],
    esc: &[u8],
    n: usize,
    pos: usize,
    st: &mut [usize; 4],
) {
    if n == 0 {
        return;
    }
    let mut d = st[0];
    let mut l_at = st[1];
    let mut last = st[2];
    let mut ti = 0usize;
    let mut li = 0usize;
    let mut oi = 0usize;
    let mut gi = 0usize;
    let mut s_pos = pos;

    // Broadcast scalar `black_box(0i64)` so `z0` stays in a ZMM register with zero stack spill.
    // Merging into `z0` avoids Zen 4/5's zero-masking `vpexpandb {k}{z}` dependency, and
    // `_mm512_or_si512(ld64!(...), z0)` emits one fused load-ALU `vporq` so LLVM never folds
    // loads into Zen 4/5's slow memory-form `vpexpandb [mem]`.
    let z0 = _mm512_set1_epi64(core::hint::black_box(0i64));
    let zero = _mm512_setzero_si512();
    let ones = _mm512_set1_epi32(-1);
    let (c1, c2, c1f) = (
        _mm512_set1_epi32(0x01010101),
        _mm512_set1_epi32(0x02020202),
        _mm512_set1_epi32(0x1f1f1f1f),
    );
    let (c7, c8, c15) = (
        _mm512_set1_epi32(7),
        _mm512_set1_epi32(8),
        _mm512_set1_epi32(15),
    );
    let c32 = _mm512_set1_epi32(MAX_LEN as i32);
    let c33_8 = _mm512_set1_epi8((MAX_LEN + 1) as i8);
    let c132_8 = _mm512_set1_epi8(132u8 as i8);
    let cff16 = _mm512_set1_epi16(0xff);
    let iota = _mm512_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
    let gidx = _mm512_maskz_mov_epi32(0xff00, c2);
    let c0123 = _mm512_set1_epi32(0x03020100);
    let lowb = _mm512_broadcast_i32x4(_mm_setr_epi8(
        0, 0, 0, 0, 4, 4, 4, 4, 8, 8, 8, 8, 12, 12, 12, 12,
    ));
    let mut carry = _mm512_set1_epi32(last as i32);
    let raise = FLAT && !DELTA;
    let wide = ESC == ESC_WIDE;

    let mut x = Batch512 {
        llx: [0; BATCH],
        offx: [0; BATCH],
        llw: [0; BATCH],
        mlw: [0; BATCH],
    };

    macro_rules! ld32 {
        ($slice:expr, $idx:expr) => {{
            let a: &[u8; 32] = $slice[$idx..$idx + 32].try_into().unwrap();
            _mm256_loadu_si256(a)
        }};
    }
    macro_rules! st32 {
        ($slice:expr, $idx:expr, $v:expr) => {{
            let __v = $v;
            let a: &mut [u8; 32] = (&mut $slice[$idx..$idx + 32]).try_into().unwrap();
            _mm256_storeu_si256(a, __v);
        }};
    }
    macro_rules! ld64 {
        ($slice:expr, $idx:expr) => {{
            let a: &[u8; 64] = $slice[$idx..$idx + 64].try_into().unwrap();
            _mm512_loadu_si512(a)
        }};
    }
    macro_rules! st64 {
        ($slice:expr, $idx:expr, $v:expr) => {{
            let __v = $v;
            let a: &mut [u8; 64] = (&mut $slice[$idx..$idx + 64]).try_into().unwrap();
            _mm512_storeu_si512(a, __v);
        }};
    }
    macro_rules! pattern32 {
        ($r:expr, $src:expr) => {{
            let row = _mm256_loadu_si256(&PERM_TAB_X86[$r]);
            _mm256_permutexvar_epi8(row, ld32!(dst, $src))
        }};
    }

    while ti < n {
        let mut omax = carry;
        let m = (n - ti).min(BATCH);
        let kv = _bzhi_u64(u64::MAX, m as u32);
        let tok_b: &[u8; 64] = tok[ti..ti + 64].try_into().unwrap();
        let tokv = _mm512_maskz_mov_epi8(kv, _mm512_loadu_si512(tok_b));
        let k_lit = _mm512_test_epi8_mask(tokv, c2);
        let k_new = _mm512_mask_testn_epi8_mask(kv, tokv, c1);

        let ll_src = _mm512_or_si512(ld64!(ll, li), z0);
        let l_vec = _mm512_mask_expand_epi8(z0, k_lit, ll_src);
        li += k_lit.count_ones() as usize;

        let batch_no_esc = if ESC == ESC_NONE {
            true
        } else if ESC == ESC_BRANCH {
            _mm512_cmpeq_epi8_mask(l_vec, c33_8) == 0 && _mm512_cmpge_epu8_mask(tokv, c132_8) == 0
        } else {
            false
        };

        if wide {
            let a = _mm512_cmpeq_epi8_mask(l_vec, c33_8);
            let b = _mm512_cmpge_epu8_mask(tokv, c132_8);
            macro_rules! resolve_half {
                ($h:literal, $ly:expr, $ty:expr) => {{
                    let k = _pdep_u64(a >> (32 * $h), 0x5555555555555555)
                        | _pdep_u64(b >> (32 * $h), 0xaaaaaaaaaaaaaaaa);
                    let es = _mm512_or_si512(ld64!(esc, gi), z0);
                    let e = _mm512_mask_expand_epi8(z0, k, es);
                    gi += k.count_ones() as usize;
                    let w_ll =
                        _mm512_add_epi16(_mm512_cvtepu8_epi16($ly), _mm512_and_si512(e, cff16));
                    let ll_out: &mut [u16; 32] =
                        (&mut x.llw[32 * $h..32 * $h + 32]).try_into().unwrap();
                    _mm512_storeu_si512(ll_out, w_ll);
                    let w_ml = _mm512_add_epi16(
                        _mm512_srli_epi16::<2>(_mm512_cvtepu8_epi16($ty)),
                        _mm512_srli_epi16::<8>(e),
                    );
                    let ml_out: &mut [u16; 32] =
                        (&mut x.mlw[32 * $h..32 * $h + 32]).try_into().unwrap();
                    _mm512_storeu_si512(ml_out, w_ml);
                }};
            }
            resolve_half!(
                0,
                _mm512_castsi512_si256(l_vec),
                _mm512_castsi512_si256(tokv)
            );
            resolve_half!(
                1,
                _mm512_extracti64x4_epi64::<1>(l_vec),
                _mm512_extracti64x4_epi64::<1>(tokv)
            );
        } else {
            _mm512_storeu_si512(&mut x.llx, l_vec);
        }

        let off_src = _mm512_or_si512(ld64!(offc, oi), z0);
        let sym = _mm512_mask_expand_epi8(z0, k_new, off_src);
        oi += k_new.count_ones() as usize;

        let nb8 = _mm512_subs_epu8(_mm512_and_si512(_mm512_srli_epi16::<3>(sym), c1f), c1);
        let mut y = nb8;
        y = _mm512_add_epi8(y, _mm512_slli_epi64::<8>(y));
        y = _mm512_add_epi8(y, _mm512_slli_epi64::<16>(y));
        y = _mm512_add_epi8(y, _mm512_slli_epi64::<32>(y));
        let exc8 = _mm512_sub_epi8(y, nb8);
        let t8 = _mm512_sad_epu8(nb8, zero);
        let mut q = t8;
        q = _mm512_add_epi64(q, _mm512_alignr_epi64::<7>(q, zero));
        q = _mm512_add_epi64(q, _mm512_alignr_epi64::<6>(q, zero));
        q = _mm512_add_epi64(q, _mm512_alignr_epi64::<4>(q, zero));
        let qabs = _mm512_add_epi64(_mm512_sub_epi64(q, t8), _mm512_set1_epi64(s_pos as i64));
        s_pos += _mm_cvtsi128_si64(_mm512_castsi512_si128(_mm512_alignr_epi64::<7>(q, q))) as usize;

        macro_rules! group {
            ($h:literal) => {{
                let kg = (k_new >> (16 * $h)) as u16;
                let mut from = _mm512_mask_mov_epi32(ones, kg, iota);
                from = _mm512_max_epi32(_mm512_alignr_epi32::<15>(from, ones), from);
                from = _mm512_max_epi32(_mm512_alignr_epi32::<14>(from, ones), from);
                from = _mm512_max_epi32(_mm512_alignr_epi32::<12>(from, ones), from);
                from = _mm512_max_epi32(_mm512_alignr_epi32::<8>(from, ones), from);
                let s = _mm512_cvtepu8_epi32(_mm512_extracti32x4_epi32::<$h>(sym));
                let nb = _mm512_cvtepu8_epi32(_mm512_extracti32x4_epi32::<$h>(nb8));
                let mut bp = _mm512_cvtepu8_epi32(_mm512_extracti32x4_epi32::<$h>(exc8));
                let qs = _mm512_alignr_epi64::<{ 2 * $h }>(qabs, qabs);
                bp = _mm512_add_epi32(_mm512_permutexvar_epi32(gidx, qs), bp);
                let wb = (_mm_cvtsi128_si64(_mm512_castsi512_si128(qs)) as usize) >> 3;
                let mut w = ld64!(raw, wb);
                let mut xi = _mm512_sub_epi32(bp, _mm512_set1_epi32((wb << 3) as i32));
                xi = _mm512_shuffle_epi8(_mm512_srli_epi32::<3>(xi), lowb);
                xi = _mm512_add_epi8(c0123, xi);
                w = _mm512_permutexvar_epi8(xi, w);
                w = _mm512_srlv_epi32(w, _mm512_and_si512(c7, bp));
                w = _mm512_andnot_si512(_mm512_sllv_epi32(ones, nb), w);
                let base = _mm512_ternarylogic_epi32::<0xd8>(_mm512_min_epu32(c8, s), s, c7);
                w = _mm512_add_epi32(_mm512_sllv_epi32(base, nb), w);
                let from = _mm512_permutex2var_epi32(w, from, carry);
                omax = _mm512_max_epu32(from, omax);
                let o = if raise {
                    let ml = _mm512_cvtepu8_epi32(_mm512_extracti32x4_epi32::<$h>(tokv));
                    let ml = _mm512_min_epu32(c32, _mm512_srli_epi32::<2>(ml));
                    _mm512_max_epu32(from, ml)
                } else {
                    from
                };
                let off_out: &mut [u32; 16] =
                    (&mut x.offx[16 * $h..16 * $h + 16]).try_into().unwrap();
                _mm512_storeu_si512(off_out, o);
                carry = _mm512_permutexvar_epi32(c15, from);
            }};
        }
        group!(0);
        if m > 16 {
            group!(1);
            if m > 32 {
                group!(2);
                if m > 48 {
                    group!(3);
                }
            }
        }

        macro_rules! delta_ref_512 {
            ($check:literal) => {{
                let mut dr = last;
                if FLAT {
                    dr = dr.max(MAX_LEN);
                }
                if $check {
                    dr = dr.min(d);
                }
                let rs = d - dr;
                if !FLAT && dr < MAX_LEN {
                    cold_hint();
                    pattern32!(dr, rs)
                } else {
                    ld32!(dst, rs)
                }
            }};
        }

        macro_rules! copy_loop {
            ($check:literal) => {
                for j in 0..m {
                    let mut t = if !wide || (FLAT && DELTA) {
                        usize::from(tok_b[j])
                    } else {
                        0
                    };
                    if wide {
                        let mut lv = ld64!(lits, l_at);
                        if DELTA {
                            lv =
                                _mm512_add_epi8(lv, _mm512_zextsi256_si512(delta_ref_512!($check)));
                        }
                        st64!(dst, d, lv);
                    } else {
                        let mut lv = ld32!(lits, l_at);
                        if DELTA {
                            lv = _mm256_add_epi8(lv, delta_ref_512!($check));
                        }
                        st32!(dst, d, lv);
                    }
                    let mut llv = if wide {
                        usize::from(x.llw[j])
                    } else {
                        usize::from(x.llx[j])
                    };
                    let mut o = x.offx[j] as usize;
                    if wide {
                        if llv > 64 {
                            cold_hint();
                            let mut off = 64usize;
                            while off < llv {
                                st64!(dst, d + off, ld64!(lits, l_at + off));
                                off += 64;
                            }
                        }
                    } else if ESC == ESC_BRANCH && llv == MAX_LEN + 1 {
                        cold_hint();
                        let e = usize::from(esc[gi]);
                        gi += 1;
                        llv = e + MAX_LEN + 1;
                        st32!(dst, d + 32, ld32!(lits, l_at + 32));
                        st32!(dst, d + 64, ld32!(lits, l_at + 64));
                        let mut off = 96usize;
                        while off < llv {
                            st32!(dst, d + off, ld32!(lits, l_at + off));
                            st32!(dst, d + off + 32, ld32!(lits, l_at + off + 32));
                            off += 64;
                        }
                    }
                    d += llv;
                    l_at += llv;
                    if DELTA {
                        last = o;
                    }
                    if FLAT && DELTA {
                        t >>= 2;
                        if o < t {
                            cold_hint();
                            o = if t == MAX_LEN + 1 { o.max(MAX_LEN) } else { t };
                        }
                    }
                    if $check && o > d {
                        cold_hint();
                        o = d;
                    }
                    let src = d - o;
                    if wide {
                        t = usize::from(x.mlw[j]);
                        if o < t {
                            cold_hint();
                            if !FLAT && t <= MAX_LEN {
                                st32!(dst, d, pattern32!(o, src));
                            } else {
                                if !FLAT && o < MAX_LEN {
                                    st[3] = 1;
                                }
                                let mut off = 0usize;
                                while off < t {
                                    st32!(dst, d + off, ld32!(dst, src + off));
                                    off += 32;
                                }
                            }
                        } else {
                            st64!(dst, d, ld64!(dst, src));
                            if t > 64 {
                                cold_hint();
                                let mut off = 64usize;
                                while off < t {
                                    st64!(dst, d + off, ld64!(dst, src + off));
                                    off += 64;
                                }
                            }
                        }
                    } else {
                        if !(FLAT && DELTA) {
                            t >>= 2;
                        }
                        let v = if !FLAT && o < t {
                            cold_hint();
                            pattern32!(o, src)
                        } else {
                            ld32!(dst, src)
                        };
                        st32!(dst, d, v);
                        if ESC == ESC_BRANCH && t == MAX_LEN + 1 {
                            cold_hint();
                            if !FLAT && d - src < MAX_LEN {
                                st[3] = 1;
                            }
                            let e = usize::from(esc[gi]);
                            gi += 1;
                            let full = e + MAX_LEN + 1;
                            st32!(dst, d + 32, ld32!(dst, src + 32));
                            st32!(dst, d + 64, ld32!(dst, src + 64));
                            let mut off = 96usize;
                            while off < full {
                                st32!(dst, d + off, ld32!(dst, src + off));
                                st32!(dst, d + off + 32, ld32!(dst, src + off + 32));
                                off += 64;
                            }
                            d += e;
                        }
                    }
                    d += t;
                }
            };
        }

        macro_rules! ld32_m {
            ($win:expr, $idx:expr, $mask:expr) => {{
                let __i = ($idx) & $mask;
                let a: &[u8; 32] = $win[__i..__i + 32].try_into().unwrap();
                _mm256_loadu_si256(a)
            }};
        }
        macro_rules! st32_m {
            ($win:expr, $idx:expr, $mask:expr, $v:expr) => {{
                let __i = ($idx) & $mask;
                let __v = $v;
                let a: &mut [u8; 32] = (&mut $win[__i..__i + 32]).try_into().unwrap();
                _mm256_storeu_si256(a, __v);
            }};
        }
        macro_rules! ld64_m {
            ($win:expr, $idx:expr, $mask:expr) => {{
                let __i = ($idx) & $mask;
                let a: &[u8; 64] = $win[__i..__i + 64].try_into().unwrap();
                _mm512_loadu_si512(a)
            }};
        }
        macro_rules! st64_m {
            ($win:expr, $idx:expr, $mask:expr, $v:expr) => {{
                let __i = ($idx) & $mask;
                let __v = $v;
                let a: &mut [u8; 64] = (&mut $win[__i..__i + 64]).try_into().unwrap();
                _mm512_storeu_si512(a, __v);
            }};
        }
        macro_rules! pattern32_m {
            ($win:expr, $r:expr, $src:expr, $mask:expr) => {{
                let row = _mm256_loadu_si256(&PERM_TAB_X86[$r]);
                _mm256_permutexvar_epi8(row, ld32_m!($win, $src, $mask))
            }};
        }
        // Zero-bounds-check copy loop for non-escaped batches inside a power-of-two window.
        macro_rules! copy_loop_noesc_win {
            ($d_win:expr, $d_mask:expr, $l_win:expr, $base:expr) => {{
                let mut dr = d - $base;
                let mut lr = 0usize;
                for j in 0..m {
                    let mut t = usize::from(tok_b[j]);
                    let mut lv = ld32_m!($l_win, lr, 0xFFF);
                    if DELTA {
                        let mut off_d = last;
                        if FLAT {
                            off_d = off_d.max(MAX_LEN);
                        }
                        let rs = dr - off_d;
                        let rv = if !FLAT && off_d < MAX_LEN {
                            cold_hint();
                            pattern32_m!($d_win, off_d, rs, $d_mask)
                        } else {
                            ld32_m!($d_win, rs, $d_mask)
                        };
                        lv = _mm256_add_epi8(lv, rv);
                    }
                    st32_m!($d_win, dr, $d_mask, lv);
                    let llv = usize::from(x.llx[j]);
                    let mut o = x.offx[j] as usize;
                    dr += llv;
                    lr += llv;
                    if DELTA {
                        last = o;
                    }
                    t >>= 2;
                    if FLAT && DELTA && o < t {
                        cold_hint();
                        o = t;
                    }
                    let src = dr - o;
                    let v = if !FLAT && o < t {
                        cold_hint();
                        pattern32_m!($d_win, o, src, $d_mask)
                    } else {
                        ld32_m!($d_win, src, $d_mask)
                    };
                    st32_m!($d_win, dr, $d_mask, v);
                    dr += t;
                }
                d = $base + dr;
                l_at += lr;
            }};
        }
        // Zero-bounds-check copy loop for `ESC_WIDE` batches inside a power-of-two window.
        macro_rules! copy_loop_wide_win {
            ($d_win:expr, $d_mask:expr, $l_win:expr, $base:expr) => {{
                let mut dr = d - $base;
                let mut lr = 0usize;
                for j in 0..m {
                    let mut lv = ld64_m!($l_win, lr, 0x7FFF);
                    if DELTA {
                        let mut off_d = last;
                        if FLAT {
                            off_d = off_d.max(MAX_LEN);
                        }
                        let rs = dr - off_d;
                        let rv = if !FLAT && off_d < MAX_LEN {
                            cold_hint();
                            pattern32_m!($d_win, off_d, rs, $d_mask)
                        } else {
                            ld32_m!($d_win, rs, $d_mask)
                        };
                        lv = _mm512_add_epi8(lv, _mm512_zextsi256_si512(rv));
                    }
                    st64_m!($d_win, dr, $d_mask, lv);
                    let llv = usize::from(x.llw[j]);
                    let mut o = x.offx[j] as usize;
                    if llv > 64 {
                        cold_hint();
                        let mut off = 64usize;
                        while off < llv {
                            st64_m!($d_win, dr + off, $d_mask, ld64_m!($l_win, lr + off, 0x7FFF));
                            off += 64;
                        }
                    }
                    dr += llv;
                    lr += llv;
                    if DELTA {
                        last = o;
                    }
                    if FLAT && DELTA {
                        let tc = usize::from(tok_b[j]) >> 2;
                        if o < tc {
                            cold_hint();
                            o = if tc == MAX_LEN + 1 {
                                o.max(MAX_LEN)
                            } else {
                                tc
                            };
                        }
                    }
                    let src = dr - o;
                    let t = usize::from(x.mlw[j]);
                    if o < t {
                        cold_hint();
                        if !FLAT && t <= MAX_LEN {
                            st32_m!($d_win, dr, $d_mask, pattern32_m!($d_win, o, src, $d_mask));
                        } else {
                            if !FLAT && o < MAX_LEN {
                                st[3] = 1;
                            }
                            let mut off = 0usize;
                            while off < t {
                                st32_m!(
                                    $d_win,
                                    dr + off,
                                    $d_mask,
                                    ld32_m!($d_win, src + off, $d_mask)
                                );
                                off += 32;
                            }
                        }
                    } else {
                        st64_m!($d_win, dr, $d_mask, ld64_m!($d_win, src, $d_mask));
                        if t > 64 {
                            cold_hint();
                            let mut off = 64usize;
                            while off < t {
                                st64_m!(
                                    $d_win,
                                    dr + off,
                                    $d_mask,
                                    ld64_m!($d_win, src + off, $d_mask)
                                );
                                off += 64;
                            }
                        }
                    }
                    dr += t;
                }
                d = $base + dr;
                l_at += lr;
            }};
        }

        // Zero-bounds-check copy loop for `ESC_BRANCH` batches (handles rare escapes inline).
        macro_rules! copy_loop_branch_win {
            ($d_win:expr, $d_mask:expr, $l_win:expr, $base:expr) => {{
                let mut dr = d - $base;
                let mut lr = 0usize;
                for j in 0..m {
                    let mut t = usize::from(tok_b[j]);
                    let mut lv = ld32_m!($l_win, lr, 0x7FFF);
                    if DELTA {
                        let mut off_d = last;
                        if FLAT {
                            off_d = off_d.max(MAX_LEN);
                        }
                        let rs = dr - off_d;
                        let rv = if !FLAT && off_d < MAX_LEN {
                            cold_hint();
                            pattern32_m!($d_win, off_d, rs, $d_mask)
                        } else {
                            ld32_m!($d_win, rs, $d_mask)
                        };
                        lv = _mm256_add_epi8(lv, rv);
                    }
                    st32_m!($d_win, dr, $d_mask, lv);
                    let mut llv = usize::from(x.llx[j]);
                    let mut o = x.offx[j] as usize;
                    if llv == MAX_LEN + 1 {
                        cold_hint();
                        let e = usize::from(esc[gi]);
                        gi += 1;
                        llv = e + MAX_LEN + 1;
                        st32_m!($d_win, dr + 32, $d_mask, ld32_m!($l_win, lr + 32, 0x7FFF));
                        st32_m!($d_win, dr + 64, $d_mask, ld32_m!($l_win, lr + 64, 0x7FFF));
                        let mut off = 96usize;
                        while off < llv {
                            st32_m!($d_win, dr + off, $d_mask, ld32_m!($l_win, lr + off, 0x7FFF));
                            st32_m!(
                                $d_win,
                                dr + off + 32,
                                $d_mask,
                                ld32_m!($l_win, lr + off + 32, 0x7FFF)
                            );
                            off += 64;
                        }
                    }
                    dr += llv;
                    lr += llv;
                    if DELTA {
                        last = o;
                    }
                    t >>= 2;
                    if FLAT && DELTA && o < t {
                        cold_hint();
                        o = if t == MAX_LEN + 1 { o.max(MAX_LEN) } else { t };
                    }
                    let src = dr - o;
                    let v = if !FLAT && o < t {
                        cold_hint();
                        pattern32_m!($d_win, o, src, $d_mask)
                    } else {
                        ld32_m!($d_win, src, $d_mask)
                    };
                    st32_m!($d_win, dr, $d_mask, v);
                    if t == MAX_LEN + 1 {
                        cold_hint();
                        if !FLAT && dr - src < MAX_LEN {
                            st[3] = 1;
                        }
                        let e = usize::from(esc[gi]);
                        gi += 1;
                        let full = e + MAX_LEN + 1;
                        st32_m!($d_win, dr + 32, $d_mask, ld32_m!($d_win, src + 32, $d_mask));
                        st32_m!($d_win, dr + 64, $d_mask, ld32_m!($d_win, src + 64, $d_mask));
                        let mut off = 96usize;
                        while off < full {
                            st32_m!(
                                $d_win,
                                dr + off,
                                $d_mask,
                                ld32_m!($d_win, src + off, $d_mask)
                            );
                            st32_m!(
                                $d_win,
                                dr + off + 32,
                                $d_mask,
                                ld32_m!($d_win, src + off + 32, $d_mask)
                            );
                            off += 64;
                        }
                        dr += e;
                    }
                    dr += t;
                }
                d = $base + dr;
                l_at += lr;
            }};
        }

        let max_off = _mm512_reduce_max_epu32(omax) as usize;
        let need_off = max_off.max(MAX_LEN);
        const WIN256K: usize = 262144 + 64;
        if !wide && batch_no_esc && l_at + 4160 <= lits.len() {
            let b256 = d.saturating_sub(258047);
            if need_off <= d - b256 && b256 + WIN256K <= dst.len() {
                let d_win: &mut [u8; WIN256K] =
                    (&mut dst[b256..b256 + WIN256K]).try_into().unwrap();
                let l_win: &[u8; 4160] = lits[l_at..l_at + 4160].try_into().unwrap();
                copy_loop_noesc_win!(d_win, 0x3FFFF, l_win, b256);
            } else if max_off <= d {
                copy_loop!(false);
            } else {
                copy_loop!(true);
            }
        } else if !wide && ESC == ESC_BRANCH && l_at + 32832 <= lits.len() {
            let b256 = d.saturating_sub(225279);
            if need_off <= d - b256 && b256 + WIN256K <= dst.len() {
                let d_win: &mut [u8; WIN256K] =
                    (&mut dst[b256..b256 + WIN256K]).try_into().unwrap();
                let l_win: &[u8; 32832] = lits[l_at..l_at + 32832].try_into().unwrap();
                copy_loop_branch_win!(d_win, 0x3FFFF, l_win, b256);
            } else if max_off <= d {
                copy_loop!(false);
            } else {
                copy_loop!(true);
            }
        } else if wide && l_at + 32832 <= lits.len() {
            let b256 = d.saturating_sub(225279);
            if need_off <= d - b256 && b256 + WIN256K <= dst.len() {
                let d_win: &mut [u8; WIN256K] =
                    (&mut dst[b256..b256 + WIN256K]).try_into().unwrap();
                let l_win: &[u8; 32832] = lits[l_at..l_at + 32832].try_into().unwrap();
                copy_loop_wide_win!(d_win, 0x3FFFF, l_win, b256);
            } else if max_off <= d {
                copy_loop!(false);
            } else {
                copy_loop!(true);
            }
        } else if max_off <= d {
            copy_loop!(false);
        } else {
            copy_loop!(true);
        }
        ti += m;
    }

    st[0] = d;
    st[1] = l_at;
    st[2] = if DELTA {
        last
    } else {
        _mm_cvtsi128_si32(_mm512_castsi512_si128(carry)) as u32 as usize
    };
}
