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
// Modifications by Imazen: Pure safe-Rust (`#![forbid(unsafe_code)]`), monotonic epoch-based
// table reuse, `no_std + alloc`, fallible allocations, and cooperative cancellation.

//! Pure-safe (`#![forbid(unsafe_code)]`, `no_std + alloc`) parser for `Level::SmallestSimd`
//! (MinLZ Level 7), ported from MinIO `minlz-rs::block::simd::parse_best` (Apache-2.0).

use super::BestTables;
use super::hash::{hash4, hash8};
use super::load_store::{input_progress, load8, load32, load64, match_back};
use super::simd_encode::{BLOCK_BITS, Encoder, OP_COSTS};
use crate::error::Error;
use crate::varint::MAX_LEN;

/// Long hash matches (`1 << 20` entries of `u64` = 8 MiB, allocated lazily).
pub(crate) const L_TABLE_BITS: u32 = 20;
/// Short hash matches (`1 << 18` entries of `u64` = 2 MiB, allocated lazily).
pub(crate) const S_TABLE_BITS: u32 = 18;
const INPUT_MARGIN: usize = 8 + 2;
/// Estimated sizes in 1/16 bits.
const ESCAPE_BITS: isize = 6 * 16;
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
fn pack_entry(pos: usize, prev_entry: u64, base: u32) -> u64 {
    ((pos as u32).wrapping_add(base) as u64) | (prev_entry << 32)
}

#[derive(Clone, Copy, Default)]
struct Match {
    offset: usize,
    s: usize,
    length: usize,
    score: isize,
    rep: bool,
    nextrep: bool,
}

struct Scorer<'s> {
    src: &'s [u8],
    s_limit: usize,
    next_emit: usize,
    lit_bits: isize,
    token_bits: isize,
    symbol_bits: isize,
    ll_bits: isize,
    split_cost: bool,
    best: Match,
}

impl Scorer<'_> {
    fn extend(&mut self, offset: usize, s: usize, n: usize, rep: bool) {
        let src = self.src;
        debug_assert!(offset < s && s + n <= src.len());
        let (mut p, mut end) = (s + n, offset + n);
        while p < src.len() {
            if src.len() - p < 8 {
                if load8(src, p) == load8(src, end) {
                    end += 1;
                    p += 1;
                    continue;
                }
                break;
            }
            let diff = load64(src, p) ^ load64(src, end);
            if diff != 0 {
                end += diff.trailing_zeros() as usize >> 3;
                break;
            }
            p += 8;
            end += 8;
        }
        let back = match_back(src, s, offset, offset.min(s - self.next_emit));
        let (m_offset, m_s) = (offset - back, s - back);
        let length = end - m_offset;

        let mut score = self.lit_bits * (length as isize - m_s as isize) - self.token_bits;
        let lits = m_s - self.next_emit;
        if lits > MAX_LEN {
            score -= ESCAPE_BITS;
        }
        if m_s > self.next_emit {
            score -= self.ll_bits;
        }
        let dist = m_s - m_offset;
        if !rep {
            let raw = (usize::BITS - dist.leading_zeros()).saturating_sub(4);
            score -= self.symbol_bits + 16 * raw as isize;
        }
        if self.split_cost && dist < length && dist < MAX_LEN {
            let (mut o, mut c) = (dist, dist);
            while c < length && o < MAX_LEN {
                if length - c > o {
                    o *= 2;
                    score -= self.symbol_bits;
                }
                score -= self.token_bits;
                c += o;
            }
        } else if dist < MAX_LEN {
            score -= self.token_bits * ((length - 1) / MAX_LEN) as isize;
        } else if length > MAX_LEN {
            score -= ESCAPE_BITS;
        }
        if !rep && score <= -self.lit_bits * m_s as isize {
            return;
        }
        let mut nextrep = false;
        if m_s + length < self.s_limit {
            const CHECKOFF: usize = 1;
            nextrep =
                load32(src, m_s + length + CHECKOFF) == load32(src, m_offset + length + CHECKOFF);
        }

        let b = &self.best;
        if b.length != 0 {
            let keep = if b.score != score {
                b.score > score
            } else if b.s != m_s {
                b.s < m_s
            } else if b.nextrep != nextrep {
                b.nextrep
            } else {
                b.offset > m_offset
            };
            if keep {
                return;
            }
        }
        self.best = Match {
            offset: m_offset,
            s: m_s,
            length,
            score,
            rep,
            nextrep,
        };
    }

    #[inline(always)]
    fn match_at(&mut self, offset: usize, s: usize, first: u32) {
        let b = &self.best;
        if s > offset
            && (b.length == 0 || b.s - b.offset != s - offset)
            && load32(self.src, offset) == first
        {
            self.extend(offset, s, 4, false);
        }
    }

    #[inline(always)]
    fn match_at_repeat(&mut self, offset: usize, s: usize, first: u32) {
        const CHECKBYTES: usize = 3;
        const MASK: u32 = (1 << (8 * CHECKBYTES)) - 1;
        if !self.best.rep && load32(self.src, offset) & MASK == first & MASK {
            self.extend(offset, s, CHECKBYTES, true);
        }
    }
}

impl<'a> Encoder<'a> {
    #[inline(never)]
    pub(super) fn encode_block_best<F, const CANCEL: bool>(
        &mut self,
        src: &'a [u8],
        best_tables: &mut BestTables,
        check: &mut F,
    ) -> Result<(), Error>
    where
        F: FnMut() -> Result<(), Error>,
    {
        let epoch = best_tables.prepare(src.len());
        let l_table = &mut *best_tables.l_table;
        let s_table = &mut *best_tables.s_table;

        let block = &src[self.pos..];
        let (mut token_bits, mut symbol_bits, mut ll_bits) = (4 * 16, 7 * 16, 0);
        if block.len() <= 2 << 10 {
            (token_bits, symbol_bits, ll_bits) = (7 * 16, 8 * 16, 6 * 16);
        }
        let op_step = (self.knobs.op_cost as usize).min(OP_COSTS.len() - 1);
        token_bits += 16 * OP_COSTS[op_step] as isize;

        let mut lit_bits = 8 * 16;
        let n = self.lit_bits(block);
        if n + BLOCK_BITS + self.table_bits() < 8 * block.len() {
            lit_bits = (16 * n / block.len()) as isize;
        }

        let s_limit = src.len() - INPUT_MARGIN;
        let mut m = Scorer {
            src,
            s_limit,
            next_emit: self.pos,
            lit_bits,
            token_bits,
            symbol_bits,
            ll_bits,
            split_cost: self.knobs.split_cost && self.no_overlap,
            best: Match::default(),
        };
        let (mut s, mut repeat) = (self.pos.max(1), self.rep);
        let mut cv = load64(src, s);
        let mut next_check = 0usize;

        'outer: loop {
            if CANCEL {
                input_progress(s, &mut next_check, check)?;
            }
            m.best = Match::default();
            loop {
                let mut next_s = ((s - m.next_emit) >> 8) + 1;
                if next_s > MAX_SKIP {
                    next_s = s + MAX_SKIP;
                } else {
                    next_s += s;
                }
                if next_s > s_limit {
                    break 'outer;
                }
                let hash_l = hash8(cv, L_TABLE_BITS) as usize;
                let hash_s = hash4(cv, S_TABLE_BITS) as usize;
                let candidate_l = l_table[hash_l];
                let candidate_s = s_table[hash_s];

                m.match_at(get_cur(candidate_l, epoch), s, cv as u32);
                m.match_at(get_prev(candidate_l, epoch), s, cv as u32);
                m.match_at(get_cur(candidate_s, epoch), s, cv as u32);
                m.match_at(get_prev(candidate_s, epoch), s, cv as u32);
                m.match_at_repeat(s - repeat, s, cv as u32);
                m.match_at_repeat(s - repeat + 1, s + 1, (cv >> 8) as u32);

                if m.best.length > 0 {
                    let next_short = s_table[hash4(cv >> 8, S_TABLE_BITS) as usize];
                    let mut s_fwd = s + 1;
                    let mut cv_fwd = load64(src, s_fwd);
                    let next_long = l_table[hash8(cv_fwd, L_TABLE_BITS) as usize];
                    m.match_at(get_cur(next_short, epoch), s_fwd, cv_fwd as u32);
                    m.match_at(get_prev(next_short, epoch), s_fwd, cv_fwd as u32);
                    m.match_at(get_cur(next_long, epoch), s_fwd, cv_fwd as u32);
                    m.match_at(get_prev(next_long, epoch), s_fwd, cv_fwd as u32);

                    s_fwd += 1;
                    cv_fwd = load64(src, s_fwd);
                    let next_long = l_table[hash8(cv_fwd, L_TABLE_BITS) as usize];
                    m.match_at_repeat(s_fwd - repeat, s_fwd, cv_fwd as u32);
                    let next_short = s_table[hash4(cv_fwd, S_TABLE_BITS) as usize];
                    m.match_at(get_cur(next_short, epoch), s_fwd, cv_fwd as u32);
                    m.match_at(get_prev(next_short, epoch), s_fwd, cv_fwd as u32);
                    m.match_at(get_cur(next_long, epoch), s_fwd, cv_fwd as u32);
                    m.match_at(get_prev(next_long, epoch), s_fwd, cv_fwd as u32);

                    const SKIP_BEGINNING: usize = 2;
                    const SKIP_END: usize = 1;
                    let s_at = m.best.s + m.best.length - SKIP_END;
                    if s_at < s_limit {
                        let s_back = m.best.s + SKIP_BEGINNING - SKIP_END;
                        let back_l = m.best.length - SKIP_BEGINNING;
                        let cv_b = load64(src, s_back);
                        let at = load64(src, s_at);

                        let next = l_table[hash8(at, L_TABLE_BITS) as usize];
                        let nc = get_cur(next, epoch);
                        if nc > back_l {
                            m.match_at(nc - back_l, s_back, cv_b as u32);
                        }
                        let np = get_prev(next, epoch);
                        if np > back_l {
                            m.match_at(np - back_l, s_back, cv_b as u32);
                        }
                        let next = s_table[hash4(at, S_TABLE_BITS) as usize];
                        let nc = get_cur(next, epoch);
                        if nc > back_l {
                            m.match_at(nc - back_l, s_back, cv_b as u32);
                        }
                        let np = get_prev(next, epoch);
                        if np > back_l {
                            m.match_at(np - back_l, s_back, cv_b as u32);
                        }
                    }
                }

                l_table[hash_l] = pack_entry(s, candidate_l, epoch);
                s_table[hash_s] = pack_entry(s, candidate_s, epoch);

                if m.best.length > 0 {
                    break;
                }

                cv = load64(src, next_s);
                s = next_s;
            }

            let start_idx = s + 1;
            let best = m.best;
            s = best.s;
            let base = s;
            let mut offset = s - best.offset;
            s += best.length;
            let mut n = best.length;
            if offset < MAX_LEN && n > 2 * MAX_LEN {
                n = MAX_LEN;
            }
            if best.rep {
                self.emit_repeat_lits(&src[m.next_emit..base], n);
            } else {
                self.emit_copy_lits(&src[m.next_emit..base], offset, n);
            }
            if n < best.length {
                offset *= MAX_LEN.div_ceil(offset);
                self.emit_copy(offset, best.length - n);
            }
            repeat = self.rep;

            m.next_emit = s;
            if s >= s_limit {
                break 'outer;
            }
            for i in start_idx..s {
                let cv0 = load64(src, i);
                let long0 = hash8(cv0, L_TABLE_BITS) as usize;
                let short0 = hash4(cv0, S_TABLE_BITS) as usize;
                l_table[long0] = pack_entry(i, l_table[long0], epoch);
                s_table[short0] = pack_entry(i, s_table[short0], epoch);
            }
            cv = load64(src, s);
        }

        if m.next_emit < src.len() {
            self.emit_literals(&src[m.next_emit..]);
        }
        Ok(())
    }
}
