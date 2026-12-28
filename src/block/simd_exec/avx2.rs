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
// Modifications by Imazen: Pure safe-Rust (`#![forbid(unsafe_code)]`), 8-op batched AVX2
// executor with 3-instruction `PATTERN_TAB` repeat and unrolled escaped copies.

use archmage::prelude::*;

use super::{MAX_LEN, OFF_TAB_NEON, cold_hint, load64};

// ============================================================================
// Pure-safe AVX2 (X64V3Token) Batched 8-op Executor + Stream Stats
// ============================================================================

/// Rows of 32 bytes, indexed by min(offset, 32): byte `i` of row `r` is `0x80` (keep plain
/// loaded byte) when `i < r` or `r >= 32`, otherwise `i % r` (index first 16 bytes broadcast).
#[repr(align(32))]
struct PatternTab([[u8; 32]; 64]);

static PATTERN_TAB: PatternTab = {
    let mut t = [[0x80u8; 32]; 64];
    let mut r = 0usize;
    while r < MAX_LEN {
        let p = if r > 1 { r } else { 1 };
        let mut i = p;
        while i < 32 {
            t[r][i] = (i % p) as u8;
            i += 1;
        }
        r += 1;
    }
    PatternTab(t)
};

#[attune(wrap, import_intrinsics)]
pub(super) fn tok_stats_avx2(_t: X64V3Token, b: &[u8]) -> (usize, usize, usize, usize, bool) {
    let z = _mm256_setzero_si256();
    let c1 = _mm256_set1_epi8(1);
    let c2 = _mm256_set1_epi8(2);
    let c33 = _mm256_set1_epi8(33);
    let m63 = _mm256_set1_epi8(63);
    let mut mx = z;
    let mut tot_out = z;
    let mut tot_lit = z;
    let mut tot_rep = z;
    let mut tot_esc = z;

    for c in b.as_chunks::<32>().0 {
        let v = _mm256_loadu_si256(c);
        mx = _mm256_max_epu8(v, mx);
        let ml = _mm256_and_si256(_mm256_srli_epi16::<2>(v), m63);
        tot_out = _mm256_add_epi64(tot_out, _mm256_sad_epu8(ml, z));
        tot_lit = _mm256_add_epi64(tot_lit, _mm256_sad_epu8(_mm256_and_si256(v, c2), z));
        tot_rep = _mm256_add_epi64(tot_rep, _mm256_sad_epu8(_mm256_and_si256(v, c1), z));
        let is_esc = _mm256_and_si256(_mm256_cmpeq_epi8(ml, c33), c1);
        tot_esc = _mm256_add_epi64(tot_esc, _mm256_sad_epu8(is_esc, z));
    }
    let sum64 = |v: __m256i| -> usize {
        let a: [u64; 4] = bytemuck::cast(v);
        (a[0] + a[1] + a[2] + a[3]) as usize
    };
    let ok = _mm256_movemask_epi8(_mm256_cmpeq_epi8(
        _mm256_max_epu8(mx, _mm256_set1_epi8(135u8 as i8)),
        _mm256_set1_epi8(135u8 as i8),
    )) == -1;
    (
        sum64(tot_out),
        sum64(tot_lit) >> 1,
        sum64(tot_rep),
        sum64(tot_esc),
        ok,
    )
}

#[attune(wrap, import_intrinsics)]
pub(super) fn ll_stats_avx2(_t: X64V3Token, b: &[u8]) -> (usize, usize, bool) {
    let z = _mm256_setzero_si256();
    let c1 = _mm256_set1_epi8(1);
    let c33 = _mm256_set1_epi8(33);
    let mut mx = z;
    let mut tot = z;
    let mut esc = z;

    for c in b.as_chunks::<32>().0 {
        let v = _mm256_loadu_si256(c);
        mx = _mm256_max_epu8(_mm256_sub_epi8(v, c1), mx);
        tot = _mm256_add_epi64(tot, _mm256_sad_epu8(v, z));
        let is_esc = _mm256_and_si256(_mm256_cmpeq_epi8(v, c33), c1);
        esc = _mm256_add_epi64(esc, _mm256_sad_epu8(is_esc, z));
    }
    let sum64 = |v: __m256i| -> usize {
        let a: [u64; 4] = bytemuck::cast(v);
        (a[0] + a[1] + a[2] + a[3]) as usize
    };
    let ok = _mm256_movemask_epi8(_mm256_cmpeq_epi8(
        _mm256_max_epu8(mx, _mm256_set1_epi8(32)),
        _mm256_set1_epi8(32),
    )) == -1;
    (sum64(tot), sum64(esc), ok)
}

#[attune(wrap, import_intrinsics)]
pub(super) fn off_stats_avx2(_t: X64V3Token, b: &[u8]) -> (usize, bool) {
    let z = _mm256_setzero_si256();
    let c1 = _mm256_set1_epi8(1);
    let m31 = _mm256_set1_epi8(31);
    let mut mx = z;
    let mut tot = z;

    for c in b.as_chunks::<32>().0 {
        let v = _mm256_loadu_si256(c);
        mx = _mm256_max_epu8(_mm256_sub_epi8(v, c1), mx);
        let q = _mm256_and_si256(_mm256_srli_epi16::<3>(v), m31);
        tot = _mm256_add_epi64(tot, _mm256_sad_epu8(_mm256_max_epu8(q, c1), z));
    }
    let a: [u64; 4] = bytemuck::cast(tot);
    let sum = (a[0] + a[1] + a[2] + a[3]) as usize;
    let ok = _mm256_movemask_epi8(_mm256_cmpeq_epi8(
        _mm256_max_epu8(mx, _mm256_set1_epi8(174u8 as i8)),
        _mm256_set1_epi8(174u8 as i8),
    )) == -1;
    (sum - b.len(), ok)
}

#[attune(wrap, import_intrinsics)]
#[allow(clippy::too_many_arguments)]
pub(super) fn exec_batch_avx2<const DELTA: bool, const FLAT: bool, const NO_ESC: bool>(
    _t: X64V3Token,
    dst: &mut [u8],
    lits: &[u8],
    tok: &[u8],
    ll: &[u8],
    offc: &[u8],
    raw: &[u8],
    esc: &[u8],
    n: usize,
    pos0: usize,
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

    macro_rules! ld32a {
        ($slice:expr, $idx:expr) => {{
            let b: &[u8; 32] = $slice[$idx..$idx + 32].try_into().unwrap();
            _mm256_loadu_si256(b)
        }};
    }
    macro_rules! st32a {
        ($slice:expr, $idx:expr, $v:expr) => {{
            let __v = $v;
            let b: &mut [u8; 32] = (&mut $slice[$idx..$idx + 32]).try_into().unwrap();
            _mm256_storeu_si256(b, __v);
        }};
    }
    macro_rules! pattern_avx2 {
        ($slice:expr, $idx:expr, $r:expr) => {{
            let out = ld32a!($slice, $idx);
            let a16: &[u8; 16] = $slice[$idx..$idx + 16].try_into().unwrap();
            let bv = _mm256_broadcastsi128_si256(_mm_loadu_si128(a16));
            let tv = _mm256_loadu_si256(&PATTERN_TAB.0[$r & 63]);
            _mm256_blendv_epi8(_mm256_shuffle_epi8(bv, tv), out, tv)
        }};
    }
    macro_rules! expand1a {
        ($f:expr, $slice:expr, $idx:ident) => {{
            let f = $f;
            let c = f.wrapping_mul(ones);
            let idx = c.wrapping_sub(f) | ((f ^ ones) << 7);
            let v = _mm_cvtsi64_si128(load64($slice, $idx) as i64);
            $idx += (c >> 56) as usize;
            _mm_cvtsi128_si64(_mm_shuffle_epi8(v, _mm_cvtsi64_si128(idx as i64))) as u64
        }};
    }
    macro_rules! run_op_avx2 {
        ($ml_expr:expr, $len_expr:expr, $sym_expr:expr, $load_raw:expr, $rw:ident) => {{
            let mut v = ld32a!(lits, l_at);
            if DELTA {
                let rv = if FLAT {
                    let r = last.max(32).min(d);
                    ld32a!(dst, d - r)
                } else {
                    let r = last.min(d);
                    if r < 32 {
                        cold_hint();
                        pattern_avx2!(dst, d - r, r)
                    } else {
                        ld32a!(dst, d - r)
                    }
                };
                v = _mm256_add_epi8(v, rv);
            }
            st32a!(dst, d, v);

            let mut len = $len_expr;
            if !NO_ESC && len >= 33 {
                cold_hint();
                let e = usize::from(esc[gi]);
                gi += 1;
                len = 33 + e;
                st32a!(dst, d + 32, ld32a!(lits, l_at + 32));
                st32a!(dst, d + 64, ld32a!(lits, l_at + 64));
                let mut off = 96usize;
                while off < len {
                    st32a!(dst, d + off, ld32a!(lits, l_at + off));
                    st32a!(dst, d + off + 32, ld32a!(lits, l_at + off + 32));
                    off += 64;
                }
            }
            d += len;
            l_at += len;

            let e = OFF_TAB_NEON[$sym_expr];
            if $load_raw {
                $rw = load64(raw, pos >> 3) >> (pos & 7);
            }
            let r_bits = u64::from(($rw as u32) & (e as u32));
            let nb = ((e >> 32) as u8) as usize;
            $rw >>= nb;
            pos += nb;
            let cand = (r_bits + (e >> 40)) as usize;
            if cand != 0 {
                last = cand;
            }

            let mut ml = $ml_expr;
            let src: usize;
            if FLAT {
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
                st32a!(dst, d, ld32a!(dst, src));
            } else if last > d {
                cold_hint();
                src = 0;
                st32a!(
                    dst,
                    d,
                    if d < ml {
                        pattern_avx2!(dst, 0, d)
                    } else {
                        ld32a!(dst, 0)
                    }
                );
            } else {
                src = d - last;
                if last < ml {
                    cold_hint();
                    st32a!(dst, d, pattern_avx2!(dst, src, last));
                } else {
                    st32a!(dst, d, ld32a!(dst, src));
                }
            }
            if !NO_ESC && ml >= 33 {
                cold_hint();
                if !FLAT && d - src < 32 {
                    st[3] = 1;
                }
                let e = usize::from(esc[gi]);
                gi += 1;
                ml = 33 + e;
                st32a!(dst, d + 32, ld32a!(dst, src + 32));
                st32a!(dst, d + 64, ld32a!(dst, src + 64));
                let mut off = 96usize;
                while off < ml {
                    st32a!(dst, d + off, ld32a!(dst, src + off));
                    st32a!(dst, d + off + 32, ld32a!(dst, src + off + 32));
                    off += 64;
                }
            }
            d += ml;
        }};
    }

    let mut rw = 0u64;
    let mut t_next = load64(tok, ti);
    let mut lwn = expand1a!((t_next >> 1) & ones, ll, li);
    let mut swn = expand1a!(!t_next & ones, offc, oi);

    while left >= 8 {
        let tw = t_next;
        let (lw, sw) = (lwn, swn);
        ti += 8;
        left -= 8;
        if left != 0 {
            t_next = load64(tok, ti);
            lwn = expand1a!((t_next >> 1) & ones, ll, li);
            swn = expand1a!(!t_next & ones, offc, oi);
        }
        macro_rules! step {
            ($k:literal, $ld:literal) => {
                run_op_avx2!(
                    (((tw >> (8 * $k)) as u8) >> 2) as usize,
                    ((lw >> (8 * $k)) as u8) as usize,
                    ((sw >> (8 * $k)) as u8) as usize,
                    $ld,
                    rw
                );
            };
        }
        step!(0, true);
        step!(1, false);
        step!(2, true);
        step!(3, false);
        step!(4, true);
        step!(5, false);
        step!(6, true);
        step!(7, false);
    }

    if left != 0 {
        let (mut tw, mut lw, mut sw) = (t_next, lwn, swn);
        while left != 0 {
            run_op_avx2!(
                ((tw as u8) >> 2) as usize,
                (lw as u8) as usize,
                (sw as u8) as usize,
                true,
                rw
            );
            tw >>= 8;
            lw >>= 8;
            sw >>= 8;
            left -= 1;
        }
    }

    st[0] = d;
    st[1] = l_at;
    st[2] = last;
}
