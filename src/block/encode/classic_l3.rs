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
// Modifications by Imazen: Pure safe-Rust (`#![forbid(unsafe_code)]`), reusable caller-owned
// `BestTables` shared with `SmallestSimd`, cooperative cancellation (`const CANCEL: bool`).

//! L3 / Smallest classic encoder (`Level::Smallest`, numeric level 3).
//!
//! Port of `encode_l3.go:encodeBlockBest`. Multi-candidate search with exact encoded-size scoring
//! over two 2-slot hash tables (20-bit long, 18-bit short).

use super::BestTables;
use super::emit::{
    emit_copy, emit_copy_lits2, emit_copy_lits3, emit_copy_size, emit_literal, emit_literal_size_n,
    emit_repeat, emit_repeat_size, encode_copy2,
};
use super::format::{
    COPY2_LIT_MAX_LEN, MAX_COPY1_OFFSET, MAX_COPY2_LITS, MAX_COPY2_OFFSET, MAX_COPY3_LITS,
    MAX_COPY3_OFFSET, MIN_NON_LITERAL_BLOCK_SIZE,
};
use super::hash::{hash4, hash8};
use super::load_store::{
    INPUT_CANCEL_STEP, extend_match_full, input_progress, load32_candidate, load64_exact,
    match_back,
};
use crate::error::Error;

const INPUT_MARGIN_L3: usize = 8 + 2;
const L_TABLE_BITS: u32 = 20;
const S_TABLE_BITS: u32 = 18;
const MAX_SKIP: usize = 64;

#[inline(always)]
fn get_cur(x: u64, base: u32) -> usize {
    (x as u32).saturating_sub(base) as usize
}

#[inline(always)]
fn get_prev(x: u64, base: u32) -> usize {
    ((x >> 32) as u32).saturating_sub(base) as usize
}

#[inline(always)]
fn pack_entry(new_cur: usize, prev_entry: u64, base: u32) -> u64 {
    ((new_cur as u32).wrapping_add(base) as u64) | (prev_entry << 32)
}

#[derive(Clone, Copy, Default)]
struct Match {
    offset: usize,
    s: usize,
    length: usize,
    score: i64,
    rep: bool,
    nextrep: bool,
}

/// Encodes `src` into `dst` at `Level::Smallest`, returning bytes written or `0` if incompressible.
pub(super) fn encode_block<F, const CANCEL: bool>(
    dst: &mut [u8],
    src: &[u8],
    best_tables: &mut BestTables,
    check: &mut F,
) -> Result<usize, Error>
where
    F: FnMut() -> Result<(), Error>,
{
    if src.len() < MIN_NON_LITERAL_BLOCK_SIZE {
        return Ok(0);
    }
    let epoch = best_tables.prepare(src.len());
    inner::<F, CANCEL>(
        dst,
        src,
        &mut best_tables.l_table,
        &mut best_tables.s_table,
        epoch,
        check,
    )
}

#[inline(never)]
fn inner<F, const CANCEL: bool>(
    dst: &mut [u8],
    src: &[u8],
    l_table: &mut [u64; 1 << L_TABLE_BITS],
    s_table: &mut [u64; 1 << S_TABLE_BITS],
    epoch: u32,
    check: &mut F,
) -> Result<usize, Error>
where
    F: FnMut() -> Result<(), Error>,
{
    let s_limit = src.len() - INPUT_MARGIN_L3;
    let dst_limit = src.len() - 5;

    let mut next_emit: usize = 0;
    let mut s: usize = 1;
    let mut repeat: usize = 1;
    let mut cv = load64_exact(src, s);
    let mut d: usize = 0;
    let mut next_cancel = INPUT_CANCEL_STEP;

    'outer: loop {
        let mut best = Match::default();
        loop {
            let step = (s - next_emit) >> 8;
            let next_s = if step + 1 > MAX_SKIP {
                s + MAX_SKIP
            } else {
                s + step + 1
            };
            if next_s > s_limit {
                break 'outer;
            }
            if CANCEL {
                input_progress(s, &mut next_cancel, check)?;
            }

            let hash_l = hash8(cv, L_TABLE_BITS) as usize;
            let hash_s = hash4(cv, S_TABLE_BITS) as usize;
            let cand_l_entry = l_table[hash_l];
            let cand_s_entry = s_table[hash_s];

            if s > 0 {
                best = best_of(
                    best,
                    match_at(
                        src,
                        get_cur(cand_l_entry, epoch),
                        s,
                        cv as u32,
                        &best,
                        next_emit,
                        s_limit,
                    ),
                );
                best = best_of(
                    best,
                    match_at(
                        src,
                        get_prev(cand_l_entry, epoch),
                        s,
                        cv as u32,
                        &best,
                        next_emit,
                        s_limit,
                    ),
                );
                best = best_of(
                    best,
                    match_at(
                        src,
                        get_cur(cand_s_entry, epoch),
                        s,
                        cv as u32,
                        &best,
                        next_emit,
                        s_limit,
                    ),
                );
                best = best_of(
                    best,
                    match_at(
                        src,
                        get_prev(cand_s_entry, epoch),
                        s,
                        cv as u32,
                        &best,
                        next_emit,
                        s_limit,
                    ),
                );
            }

            if repeat > 0 && s >= repeat {
                best = best_of(
                    best,
                    match_at_repeat(src, s - repeat, s, cv as u32, &best, next_emit, s_limit),
                );
                if s + 1 >= repeat && s < s_limit {
                    best = best_of(
                        best,
                        match_at_repeat(
                            src,
                            s + 1 - repeat,
                            s + 1,
                            (cv >> 8) as u32,
                            &best,
                            next_emit,
                            s_limit,
                        ),
                    );
                }
            }

            if best.length > 0 {
                let s_fwd1 = s + 1;
                if s_fwd1 + 8 <= src.len() {
                    let hash_s1 = hash4(cv >> 8, S_TABLE_BITS) as usize;
                    let next_short = s_table[hash_s1];
                    let cv1 = load64_exact(src, s_fwd1);
                    let hash_l1 = hash8(cv1, L_TABLE_BITS) as usize;
                    let next_long = l_table[hash_l1];
                    best = best_of(
                        best,
                        match_at(
                            src,
                            get_cur(next_short, epoch),
                            s_fwd1,
                            cv1 as u32,
                            &best,
                            next_emit,
                            s_limit,
                        ),
                    );
                    best = best_of(
                        best,
                        match_at(
                            src,
                            get_prev(next_short, epoch),
                            s_fwd1,
                            cv1 as u32,
                            &best,
                            next_emit,
                            s_limit,
                        ),
                    );
                    best = best_of(
                        best,
                        match_at(
                            src,
                            get_cur(next_long, epoch),
                            s_fwd1,
                            cv1 as u32,
                            &best,
                            next_emit,
                            s_limit,
                        ),
                    );
                    best = best_of(
                        best,
                        match_at(
                            src,
                            get_prev(next_long, epoch),
                            s_fwd1,
                            cv1 as u32,
                            &best,
                            next_emit,
                            s_limit,
                        ),
                    );

                    let s_fwd2 = s + 2;
                    if s_fwd2 + 8 <= src.len() {
                        let cv2 = load64_exact(src, s_fwd2);
                        let hash_l2 = hash8(cv2, L_TABLE_BITS) as usize;
                        let next_long2 = l_table[hash_l2];
                        if repeat > 0 && s_fwd2 >= repeat {
                            best = best_of(
                                best,
                                match_at_repeat(
                                    src,
                                    s_fwd2 - repeat,
                                    s_fwd2,
                                    cv2 as u32,
                                    &best,
                                    next_emit,
                                    s_limit,
                                ),
                            );
                        }
                        let hash_s2 = hash4(cv2, S_TABLE_BITS) as usize;
                        let next_short2 = s_table[hash_s2];
                        best = best_of(
                            best,
                            match_at(
                                src,
                                get_cur(next_short2, epoch),
                                s_fwd2,
                                cv2 as u32,
                                &best,
                                next_emit,
                                s_limit,
                            ),
                        );
                        best = best_of(
                            best,
                            match_at(
                                src,
                                get_prev(next_short2, epoch),
                                s_fwd2,
                                cv2 as u32,
                                &best,
                                next_emit,
                                s_limit,
                            ),
                        );
                        best = best_of(
                            best,
                            match_at(
                                src,
                                get_cur(next_long2, epoch),
                                s_fwd2,
                                cv2 as u32,
                                &best,
                                next_emit,
                                s_limit,
                            ),
                        );
                        best = best_of(
                            best,
                            match_at(
                                src,
                                get_prev(next_long2, epoch),
                                s_fwd2,
                                cv2 as u32,
                                &best,
                                next_emit,
                                s_limit,
                            ),
                        );
                    }
                }

                const SKIP_BEGIN: usize = 2;
                const SKIP_END: usize = 1;
                let s_at = best.s + best.length - SKIP_END;
                if s_at < s_limit {
                    let s_back = best.s + SKIP_BEGIN - SKIP_END;
                    let back_l = best.length - SKIP_BEGIN;
                    if s_back + 8 <= src.len() && s_at + 8 <= src.len() {
                        let cv_back = load64_exact(src, s_back);
                        let cv_at = load64_exact(src, s_at);
                        let h_l = hash8(cv_at, L_TABLE_BITS) as usize;
                        let next = l_table[h_l];
                        if let Some(check_at) = get_cur(next, epoch).checked_sub(back_l)
                            && check_at > 0
                        {
                            best = best_of(
                                best,
                                match_at(
                                    src,
                                    check_at,
                                    s_back,
                                    cv_back as u32,
                                    &best,
                                    next_emit,
                                    s_limit,
                                ),
                            );
                        }
                        if let Some(check_at) = get_prev(next, epoch).checked_sub(back_l)
                            && check_at > 0
                        {
                            best = best_of(
                                best,
                                match_at(
                                    src,
                                    check_at,
                                    s_back,
                                    cv_back as u32,
                                    &best,
                                    next_emit,
                                    s_limit,
                                ),
                            );
                        }
                        let h_s = hash4(cv_at, S_TABLE_BITS) as usize;
                        let next_s_tbl = s_table[h_s];
                        if let Some(check_at) = get_cur(next_s_tbl, epoch).checked_sub(back_l)
                            && check_at > 0
                        {
                            best = best_of(
                                best,
                                match_at(
                                    src,
                                    check_at,
                                    s_back,
                                    cv_back as u32,
                                    &best,
                                    next_emit,
                                    s_limit,
                                ),
                            );
                        }
                        if let Some(check_at) = get_prev(next_s_tbl, epoch).checked_sub(back_l)
                            && check_at > 0
                        {
                            best = best_of(
                                best,
                                match_at(
                                    src,
                                    check_at,
                                    s_back,
                                    cv_back as u32,
                                    &best,
                                    next_emit,
                                    s_limit,
                                ),
                            );
                        }
                    }
                }
            }

            l_table[hash_l] = pack_entry(s, cand_l_entry, epoch);
            s_table[hash_s] = pack_entry(s, cand_s_entry, epoch);

            if best.length > 0 {
                break;
            }
            cv = load64_exact(src, next_s);
            s = next_s;
        }

        let start_idx = s + 1;
        s = best.s;

        if d + (s - next_emit) > dst_limit {
            return Ok(0);
        }
        let base = s;
        let offset = s - best.offset;
        let mut s_after = s + best.length;

        if !best.rep
            && best.length <= 4
            && (offset > 65535
                || (offset > MAX_COPY1_OFFSET
                    && offset <= MAX_COPY2_OFFSET
                    && base - next_emit > MAX_COPY2_LITS))
        {
            s = start_idx + 1;
            if s >= s_limit {
                break 'outer;
            }
            cv = load64_exact(src, s);
            continue;
        }

        if best.rep {
            d += emit_literal(&mut dst[d..], &src[next_emit..base]);
            if best.length == 30 {
                best.length -= 1;
                s_after -= 1;
            }
            d += emit_repeat(&mut dst[d..], best.length);
        } else {
            let lits = &src[next_emit..base];
            if !lits.is_empty() {
                if offset <= MAX_COPY2_OFFSET {
                    let must_split_emit = lits.len() > MAX_COPY2_LITS
                        || offset < 64
                        || (offset <= MAX_COPY1_OFFSET && best.length > COPY2_LIT_MAX_LEN);
                    if must_split_emit {
                        d += emit_literal(&mut dst[d..], lits);
                        if best.length > 18 && best.length <= 64 && offset >= 64 {
                            d += encode_copy2(&mut dst[d..], offset, best.length);
                        } else {
                            if best.length == 19 {
                                best.length -= 1;
                                s_after -= 1;
                            }
                            d += emit_copy(&mut dst[d..], offset, best.length);
                        }
                    } else if best.length > 11 {
                        d += emit_copy_lits2(&mut dst[d..], lits, offset, 11);
                        s_after = best.s + 11;
                    } else {
                        d += emit_copy_lits2(&mut dst[d..], lits, offset, best.length);
                    }
                } else {
                    if best.length == 65 {
                        best.length -= 1;
                        s_after -= 1;
                    }
                    if lits.len() > MAX_COPY3_LITS {
                        d += emit_literal(&mut dst[d..], lits);
                        d += emit_copy(&mut dst[d..], offset, best.length);
                    } else {
                        d += emit_copy_lits3(&mut dst[d..], lits, offset, best.length);
                    }
                }
            } else if best.length > 18 {
                if offset <= MAX_COPY2_OFFSET {
                    if best.length <= 64 && offset >= 64 {
                        d += encode_copy2(&mut dst[d..], offset, best.length);
                    } else {
                        if offset <= MAX_COPY1_OFFSET {
                            if best.length == 19 {
                                best.length -= 1;
                                s_after -= 1;
                            }
                        } else if best.length == 65 {
                            best.length -= 1;
                            s_after -= 1;
                        }
                        d += emit_copy(&mut dst[d..], offset, best.length);
                    }
                } else {
                    if best.length == 65 {
                        best.length -= 1;
                        s_after -= 1;
                    }
                    d += emit_copy(&mut dst[d..], offset, best.length);
                }
            } else {
                d += emit_copy(&mut dst[d..], offset, best.length);
            }
        }
        repeat = offset;

        s = s_after;
        next_emit = s;
        if s >= s_limit {
            break 'outer;
        }
        if d > dst_limit {
            return Ok(0);
        }

        let mut i = start_idx;
        while i < s {
            if CANCEL && (i & 0x3fff) == 0 {
                input_progress(i, &mut next_cancel, check)?;
            }
            let cv0 = load64_exact(src, i);
            let long0 = hash8(cv0, L_TABLE_BITS) as usize;
            let short0 = hash4(cv0, S_TABLE_BITS) as usize;
            l_table[long0] = pack_entry(i, l_table[long0], epoch);
            s_table[short0] = pack_entry(i, s_table[short0], epoch);
            i += 1;
        }
        cv = load64_exact(src, s);
    }

    if next_emit < src.len() {
        let lit_len = src.len() - next_emit;
        if d + lit_len + emit_literal_size_n(lit_len) > dst_limit {
            return Ok(0);
        }
        d += emit_literal(&mut dst[d..], &src[next_emit..]);
    }
    Ok(d)
}

#[inline]
fn score(m: &Match, next_emit: usize) -> i64 {
    let ll = (m.s - next_emit) as i64;
    let mut score =
        (m.length as i64) - (emit_literal_size_n(m.s - next_emit) as i64) - (m.s as i64);
    let offset = (m.s as i64) - (m.offset as i64);
    if m.rep {
        return score - (emit_repeat_size(m.length) as i64);
    }
    if ll > 0 && offset > 1024 {
        let fused_copy2 =
            ll <= MAX_COPY2_LITS as i64 && offset < 65536 + 63 && m.length <= COPY2_LIT_MAX_LEN;
        let fused_copy3 = ll <= MAX_COPY3_LITS as i64;
        if fused_copy2 || fused_copy3 {
            score += 1;
        }
    }
    if offset <= 0 {
        return i64::MIN;
    }
    score - (emit_copy_size(offset as usize, m.length) as i64)
}

#[inline]
fn match_at(
    src: &[u8],
    offset: usize,
    s: usize,
    first: u32,
    best: &Match,
    next_emit: usize,
    s_limit: usize,
) -> Match {
    if (best.length != 0 && best.s.wrapping_sub(best.offset) == s.wrapping_sub(offset))
        || s.saturating_sub(offset) >= MAX_COPY3_OFFSET
        || s <= offset
        || offset + 4 > src.len()
    {
        return Match {
            offset,
            s,
            ..Match::default()
        };
    }
    if load32_candidate(src, offset) != first {
        return Match {
            offset,
            s,
            ..Match::default()
        };
    }

    let end = extend_match_full(src, s + 4, offset + 4);
    let back = match_back(src, s, offset, offset.min(s - next_emit));
    let mut m = Match {
        offset: offset - back,
        s: s - back,
        length: (end - s) + back,
        rep: false,
        ..Match::default()
    };

    m.score = score(&m, next_emit);
    if m.score <= -(m.s as i64) {
        m.length = 0;
    }
    if m.s + m.length < s_limit {
        const CHECKOFF: usize = 1;
        let a = m.s + m.length + CHECKOFF;
        let b = m.offset + m.length + CHECKOFF;
        if a + 4 <= src.len() && b + 4 <= src.len() {
            m.nextrep = load32_candidate(src, a) == load32_candidate(src, b);
        }
    }
    m
}

#[inline]
fn match_at_repeat(
    src: &[u8],
    offset: usize,
    s: usize,
    first: u32,
    best: &Match,
    next_emit: usize,
    s_limit: usize,
) -> Match {
    if best.rep || s <= offset || offset + 4 > src.len() {
        return Match {
            offset,
            s,
            ..Match::default()
        };
    }
    const CHECKBYTES: usize = 3;
    let mask: u32 = (1 << (8 * CHECKBYTES)) - 1;
    if (load32_candidate(src, offset) & mask) != (first & mask) {
        return Match {
            offset,
            s,
            ..Match::default()
        };
    }

    let end = extend_match_full(src, s + CHECKBYTES, offset + CHECKBYTES);
    let back = match_back(src, s, offset, offset.min(s - next_emit));
    let mut m = Match {
        offset: offset - back,
        s: s - back,
        length: (end - s) + back,
        rep: true,
        ..Match::default()
    };

    if m.s + m.length < s_limit {
        const CHECKOFF: usize = 1;
        let a = m.s + m.length + CHECKOFF;
        let b = m.offset + m.length + CHECKOFF;
        if a + 4 <= src.len() && b + 4 <= src.len() {
            m.nextrep = load32_candidate(src, a) == load32_candidate(src, b);
        }
    }
    m.score = score(&m, next_emit);
    m
}

#[inline]
fn best_of(a: Match, b: Match) -> Match {
    if b.length == 0 {
        return a;
    }
    if a.length == 0 {
        return b;
    }
    if a.score > b.score {
        return a;
    }
    if b.score > a.score {
        return b;
    }
    if a.s != b.s {
        return if a.s < b.s { a } else { b };
    }
    if a.nextrep != b.nextrep {
        return if a.nextrep { a } else { b };
    }
    if a.offset > b.offset { a } else { b }
}
