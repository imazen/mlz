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
// Modifications by Imazen: Pure safe-Rust (`#![forbid(unsafe_code)]`), caller-owned reusable
// `BalancedTables`, cooperative cancellation (`const CANCEL: bool`).

//! Parser for `Level::BalancedSimd` (MinLZ Level 6), ported from Go's `encode_l2.go`
//! (`encodeBlockBetterGo` / `encodeBlockBetterGo64K`).

use super::format::INPUT_MARGIN;
use super::hash::{hash4, hash7};
use super::load_store::{
    INPUT_CANCEL_STEP, extend_match_full_checked, input_progress, load32_candidate, load64_exact,
    match_back,
};
use super::parse_block::Entry;
use super::simd_encode::Encoder;
use crate::error::Error;
use crate::varint::MAX_LEN;

/// Returns the largest offsets of new 4- and 5-byte matches accepted by `BalancedSimd` in a block
/// of `n` bytes, indexed by `length & 1`.
fn better_max_off(n: usize) -> [usize; 2] {
    if n <= 2 << 10 {
        [127, 511]
    } else if n <= 8 << 10 {
        [2047, 16383]
    } else {
        [1023, 16383]
    }
}

impl<'a> Encoder<'a> {
    /// Parses `src` at `Level::BalancedSimd` for blocks > 64 KiB.
    pub(super) fn encode_block_better<F, const CANCEL: bool>(
        &mut self,
        src: &'a [u8],
        l_table: &mut [u32; 1 << 17],
        s_table: &mut [u32; 1 << 14],
        check: &mut F,
    ) -> Result<(), Error>
    where
        F: FnMut() -> Result<(), Error>,
    {
        l_table.fill(0);
        s_table.fill(0);
        self.parse_better::<_, _, _, F, CANCEL>(src, l_table, s_table, check)
    }

    /// Parses `src` at `Level::BalancedSimd` for blocks <= 64 KiB.
    pub(super) fn encode_block_better_64k<F, const CANCEL: bool>(
        &mut self,
        src: &'a [u8],
        l_table: &mut [u16; 1 << 16],
        s_table: &mut [u16; 1 << 13],
        check: &mut F,
    ) -> Result<(), Error>
    where
        F: FnMut() -> Result<(), Error>,
    {
        l_table.fill(0);
        s_table.fill(0);
        self.parse_better::<_, _, _, F, CANCEL>(src, l_table, s_table, check)
    }

    #[inline(never)]
    fn parse_better<E: Entry, const L: usize, const S: usize, F, const CANCEL: bool>(
        &mut self,
        src: &'a [u8],
        l_table: &mut [E; L],
        s_table: &mut [E; S],
        check: &mut F,
    ) -> Result<(), Error>
    where
        F: FnMut() -> Result<(), Error>,
    {
        const CHECK_REP: usize = 1;
        const WANT_REPEAT_BYTES: usize = 4;
        const REPEAT_MASK: u64 = ((1 << (WANT_REPEAT_BYTES * 8)) - 1) << (8 * CHECK_REP);
        let (l_bits, s_bits) = (L.trailing_zeros(), S.trailing_zeros());
        let s_limit = src.len() - INPUT_MARGIN;
        let mut next_emit = 0;
        let mut s = 1;
        let mut cv = load64_exact(src, s);
        let mut repeat = 1;
        let mut next_cancel = INPUT_CANCEL_STEP;

        let max_off = better_max_off(src.len());
        'outer: loop {
            let mut candidate_l;
            let mut next_s;
            let (mut base, mut offset, mut length, mut rep) = (0, 0, 0, false);
            loop {
                next_s = s + 100.min(((s - next_emit) >> 7) + 1);
                if next_s > s_limit {
                    break 'outer;
                }
                if CANCEL {
                    input_progress(s, &mut next_cancel, check)?;
                }
                let mut hash_l = hash7(cv, l_bits) as usize;
                let hash_s = hash4(cv, s_bits) as usize;
                candidate_l = l_table[hash_l].get();
                let candidate_s = s_table[hash_s].get();
                l_table[hash_l] = E::new(s);
                s_table[hash_s] = E::new(s);

                let val_long = load64_exact(src, candidate_l);
                let val_short = load64_exact(src, candidate_s);
                if cv == val_long {
                    break;
                }

                if cv & REPEAT_MASK == load64_exact(src, s - repeat) & REPEAT_MASK {
                    base = s + CHECK_REP;
                    let i = base - repeat;
                    base -= match_back(src, base, i, i.min(base - next_emit));
                    let end = extend_match_full_checked::<CANCEL, _, _>(
                        src,
                        base,
                        base - repeat,
                        &mut next_cancel,
                        check,
                    )?;
                    (offset, length, rep) = (repeat, end - base, true);
                    break;
                }

                if cv as u32 == val_long as u32 {
                    break;
                }
                if cv as u32 == val_short as u32 {
                    hash_l = hash7(cv >> 8, l_bits) as usize;
                    candidate_l = l_table[hash_l].get();
                    l_table[hash_l] = E::new(s + 1);
                    if (cv >> 8) as u32 == load32_candidate(src, candidate_l) {
                        s += 1;
                        break;
                    }
                    candidate_l = candidate_s;
                    break;
                }
                cv = load64_exact(src, next_s);
                s = next_s;
            }

            if !rep {
                let n = match_back(src, s, candidate_l, candidate_l.min(s - next_emit));
                (candidate_l, s) = (candidate_l - n, s - n);
                base = s;
                offset = base - candidate_l;
                let end = extend_match_full_checked::<CANCEL, _, _>(
                    src,
                    base,
                    candidate_l,
                    &mut next_cancel,
                    check,
                )?;
                length = end - base;
                if length <= 5 && offset > max_off[length & 1] && repeat != offset {
                    s = next_s + 1;
                    if s >= s_limit {
                        break 'outer;
                    }
                    cv = load64_exact(src, s);
                    continue;
                }
            }

            if length == MAX_LEN + 1 {
                length -= 1;
            }
            if !self.fast(src, next_emit, base, base + length, offset) {
                if rep {
                    self.emit_repeat_lits(&src[next_emit..base], length);
                } else {
                    self.emit_copy_lits(&src[next_emit..base], offset, length);
                }
            } else if rep {
                self.put_lits(src, next_emit, base - next_emit);
                let t = 1 | self.put_ll(base - next_emit);
                if self.put_match(t, offset, length) {
                    self.end_chunk();
                }
            } else {
                let b = self.put_offset(offset);
                self.put_bits(b);
                self.put_lits(src, next_emit, base - next_emit);
                let t = self.put_ll(base - next_emit);
                if self.put_match(t, offset, length) {
                    self.end_chunk();
                }
            }
            repeat = self.rep;
            s = base + length;
            next_emit = s;
            if s >= s_limit {
                break 'outer;
            }

            let (mut index0, mut index1) = (base + 1, s - 2);
            if rep {
                while index0 < index1 {
                    let (cv0, cv1) = (load64_exact(src, index0), load64_exact(src, index1));
                    l_table[hash7(cv0, l_bits) as usize] = E::new(index0);
                    s_table[hash4(cv0 >> 8, s_bits) as usize] = E::new(index0 + 1);
                    l_table[hash7(cv1, l_bits) as usize] = E::new(index1);
                    s_table[hash4(cv1 >> 8, s_bits) as usize] = E::new(index1 + 1);
                    index0 += 2;
                    index1 = index1.saturating_sub(2);
                }
                cv = load64_exact(src, s);
                continue;
            }

            let (cv0, cv1) = (load64_exact(src, index0), load64_exact(src, index1));
            l_table[hash7(cv0, l_bits) as usize] = E::new(index0);
            s_table[hash4(cv0 >> 8, s_bits) as usize] = E::new(index0 + 1);
            l_table[hash7(cv1, l_bits) as usize] = E::new(index1);
            s_table[hash4(cv1 >> 8, s_bits) as usize] = E::new(index1 + 1);
            index0 += 1;
            index1 = index1.saturating_sub(1);
            cv = load64_exact(src, s);

            let mut index2 = (index0 + index1 + 1) >> 1;
            while index2 < index1 {
                let (cv0, cv2) = (load64_exact(src, index0), load64_exact(src, index2));
                l_table[hash7(cv0, l_bits) as usize] = E::new(index0);
                l_table[hash7(cv2, l_bits) as usize] = E::new(index2);
                index0 += 2;
                index2 += 2;
            }
        }

        if next_emit < src.len() {
            self.emit_literals(&src[next_emit..]);
        }
        Ok(())
    }
}
