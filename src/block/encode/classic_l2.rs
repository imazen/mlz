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
// tables, cooperative cancellation (`const CANCEL: bool`).

//! L2 / Balanced classic encoder (`Level::Balanced`, numeric level 2).
//!
//! Port of `encode_l2.go:encodeBlockBetterGo` (inputs > 64 KiB) and
//! `encodeBlockBetterGo64K` (inputs <= 64 KiB).

use super::BalancedTables;
use super::emit::{emit_copy, emit_copy_lits2, emit_copy_lits3, emit_literal, emit_repeat};
use super::format::{
    INPUT_MARGIN, MAX_COPY2_LITS, MAX_COPY2_OFFSET, MAX_COPY3_LITS, MAX_COPY3_OFFSET,
    MIN_NON_LITERAL_BLOCK_SIZE,
};
use super::hash::{hash4, hash6, hash7};
use super::load_store::{
    INPUT_CANCEL_STEP, extend_match_full, extend_match_full_checked, input_progress,
    load32_candidate, load64_exact, match_back,
};
use crate::error::Error;

const L_TABLE_BITS_BIG: u32 = 17;
const L_TABLE_SIZE_BIG: usize = 1 << L_TABLE_BITS_BIG;
const S_TABLE_BITS_BIG: u32 = 14;
const S_TABLE_SIZE_BIG: usize = 1 << S_TABLE_BITS_BIG;
const L_TABLE_BITS_64K: u32 = 15;
const L_TABLE_SIZE_64K: usize = 1 << L_TABLE_BITS_64K;
const S_TABLE_BITS_64K: u32 = 12;
const S_TABLE_SIZE_64K: usize = 1 << S_TABLE_BITS_64K;

/// Encodes `src` (<= 64 KiB) into `dst` at `Level::Balanced`, returning bytes written or `0`.
pub(super) fn encode_block_64k(
    dst: &mut [u8],
    src: &[u8],
    balanced: &mut BalancedTables,
    s_table_64k: &mut [u16; S_TABLE_SIZE_64K],
) -> usize {
    if src.len() < MIN_NON_LITERAL_BLOCK_SIZE {
        return 0;
    }
    let l_table: &mut [u16; L_TABLE_SIZE_64K] = (&mut balanced.u16_16[..L_TABLE_SIZE_64K])
        .try_into()
        .expect("u16_16 covers 32768 entries");
    l_table.fill(0);
    s_table_64k.fill(0);
    encode_better_inner_64k(dst, src, l_table, s_table_64k)
}

/// Encodes `src` (> 64 KiB) into `dst` at `Level::Balanced`, returning bytes written or `0`.
pub(super) fn encode_block_big<F, const CANCEL: bool>(
    dst: &mut [u8],
    src: &[u8],
    balanced: &mut BalancedTables,
    check: &mut F,
) -> Result<usize, Error>
where
    F: FnMut() -> Result<(), Error>,
{
    if src.len() < MIN_NON_LITERAL_BLOCK_SIZE {
        return Ok(0);
    }
    balanced.u32_17.fill(0);
    balanced.u32_14.fill(0);
    encode_better_inner_big::<F, CANCEL>(
        dst,
        src,
        &mut balanced.u32_17,
        &mut balanced.u32_14,
        check,
    )
}

#[inline(never)]
fn encode_better_inner_big<F, const CANCEL: bool>(
    dst: &mut [u8],
    src: &[u8],
    l_table: &mut [u32; L_TABLE_SIZE_BIG],
    s_table: &mut [u32; S_TABLE_SIZE_BIG],
    check: &mut F,
) -> Result<usize, Error>
where
    F: FnMut() -> Result<(), Error>,
{
    const S_TABLE_BITS: u32 = S_TABLE_BITS_BIG;
    let s_limit = src.len() - INPUT_MARGIN;
    let dst_limit = src.len() - (src.len() >> 5) - 6;

    let mut next_emit: usize = 0;
    let mut s: usize = 1;
    let mut cv = load64_exact(src, s);
    let mut repeat: usize = 1;
    let mut d: usize = 0;
    let mut next_cancel = INPUT_CANCEL_STEP;

    'outer: loop {
        let candidate_l;
        let mut next_s: usize;
        loop {
            next_s = s + (((s - next_emit) >> 7) + 1).min(100);
            if next_s > s_limit {
                break 'outer;
            }
            if CANCEL {
                input_progress(s, &mut next_cancel, check)?;
            }
            let min_src_pos = (s as isize) - (MAX_COPY3_OFFSET as isize) + 1;
            let hash_l = hash7(cv, L_TABLE_BITS_BIG) as usize;
            let hash_s = hash4(cv, S_TABLE_BITS) as usize;
            let cand_l = l_table[hash_l] as usize;
            let cand_s = s_table[hash_s] as usize;
            l_table[hash_l] = s as u32;
            s_table[hash_s] = s as u32;

            let val_long = load64_exact(src, cand_l);
            let val_short = load64_exact(src, cand_s);

            if (cand_l as isize) > min_src_pos && cv == val_long {
                candidate_l = cand_l;
                break;
            }

            let repeat_mask: u64 = 0x0000_00ff_ffff_ff00;
            if repeat > 0 && s >= repeat {
                let prev_v = load64_exact(src, s - repeat);
                if cv & repeat_mask == prev_v & repeat_mask {
                    let base_end = s + 1;
                    let back = match_back(
                        src,
                        base_end,
                        base_end - repeat,
                        (base_end - repeat).min(base_end - next_emit),
                    );
                    let base = base_end - back;
                    if d + (base - next_emit) > dst_limit {
                        return Ok(0);
                    }
                    d += emit_literal(&mut dst[d..], &src[next_emit..base]);

                    let cand = s - repeat + 5;
                    s = extend_match_full_checked::<CANCEL, _, _>(
                        src,
                        s + 5,
                        cand,
                        &mut next_cancel,
                        check,
                    )?;
                    d += emit_repeat(&mut dst[d..], s - base);
                    next_emit = s;
                    if s >= s_limit {
                        break 'outer;
                    }
                    let mut idx0 = base + 1;
                    let mut idx1 = s.saturating_sub(2);
                    while idx0 < idx1 {
                        let cv0 = load64_exact(src, idx0);
                        let cv1 = load64_exact(src, idx1);
                        l_table[hash7(cv0, L_TABLE_BITS_BIG) as usize] = idx0 as u32;
                        s_table[hash4(cv0 >> 8, S_TABLE_BITS) as usize] = (idx0 + 1) as u32;
                        l_table[hash7(cv1, L_TABLE_BITS_BIG) as usize] = idx1 as u32;
                        s_table[hash4(cv1 >> 8, S_TABLE_BITS) as usize] = (idx1 + 1) as u32;
                        idx0 += 2;
                        idx1 = idx1.saturating_sub(2);
                    }
                    cv = load64_exact(src, s);
                    continue;
                }
            }

            if (cand_l as isize) >= min_src_pos && (cv as u32) == (val_long as u32) {
                candidate_l = cand_l;
                break;
            }

            if (cand_s as isize) >= min_src_pos && (cv as u32) == (val_short as u32) {
                let hash_l2 = hash7(cv >> 8, L_TABLE_BITS_BIG) as usize;
                let cand_l2 = l_table[hash_l2] as usize;
                l_table[hash_l2] = (s + 1) as u32;
                if (cand_l2 as isize) > min_src_pos
                    && ((cv >> 8) as u32) == load32_candidate(src, cand_l2)
                {
                    candidate_l = cand_l2;
                    s += 1;
                    break;
                }
                candidate_l = cand_s;
                break;
            }

            cv = load64_exact(src, next_s);
            s = next_s;
        }

        let back = match_back(src, s, candidate_l, candidate_l.min(s - next_emit));
        let candidate_pos = candidate_l - back;
        s -= back;

        if d + (s - next_emit) > dst_limit {
            return Ok(0);
        }

        let base = s;
        let offset = base - candidate_pos;

        s = extend_match_full_checked::<CANCEL, _, _>(
            src,
            s + 4,
            candidate_pos + 4,
            &mut next_cancel,
            check,
        )?;

        if offset > 65535 && s - base <= 4 && repeat != offset {
            s = next_s + 1;
            if s >= s_limit {
                break 'outer;
            }
            cv = load64_exact(src, s);
            continue;
        }

        let lits = &src[next_emit..base];
        let match_len = s - base;
        if !lits.is_empty() {
            if offset <= MAX_COPY2_OFFSET {
                if lits.len() > MAX_COPY2_LITS || offset < 64 {
                    d += emit_literal(&mut dst[d..], lits);
                    d += emit_copy(&mut dst[d..], offset, match_len);
                } else {
                    d += emit_copy_lits2(&mut dst[d..], lits, offset, match_len);
                }
            } else if lits.len() > MAX_COPY3_LITS {
                d += emit_literal(&mut dst[d..], lits);
                d += emit_copy(&mut dst[d..], offset, match_len);
            } else {
                d += emit_copy_lits3(&mut dst[d..], lits, offset, match_len);
            }
        } else {
            d += emit_copy(&mut dst[d..], offset, match_len);
        }
        repeat = offset;

        next_emit = s;
        if s >= s_limit {
            break 'outer;
        }
        if d > dst_limit {
            return Ok(0);
        }

        let mut idx0 = base + 1;
        let mut idx1 = s - 2;
        let cv0 = load64_exact(src, idx0);
        let cv1 = load64_exact(src, idx1);
        l_table[hash7(cv0, L_TABLE_BITS_BIG) as usize] = idx0 as u32;
        s_table[hash4(cv0 >> 8, S_TABLE_BITS) as usize] = (idx0 + 1) as u32;
        l_table[hash7(cv1, L_TABLE_BITS_BIG) as usize] = idx1 as u32;
        s_table[hash4(cv1 >> 8, S_TABLE_BITS) as usize] = (idx1 + 1) as u32;
        idx0 += 1;
        idx1 = idx1.saturating_sub(1);

        cv = load64_exact(src, s);

        let mut idx2 = (idx0 + idx1 + 1) >> 1;
        while idx2 < idx1 {
            l_table[hash7(load64_exact(src, idx0), L_TABLE_BITS_BIG) as usize] = idx0 as u32;
            l_table[hash7(load64_exact(src, idx2), L_TABLE_BITS_BIG) as usize] = idx2 as u32;
            idx0 += 2;
            idx2 += 2;
        }
    }

    if next_emit < src.len() {
        if d + src.len() - next_emit > dst_limit {
            return Ok(0);
        }
        d += emit_literal(&mut dst[d..], &src[next_emit..]);
    }
    Ok(d)
}

#[inline(never)]
fn encode_better_inner_64k(
    dst: &mut [u8],
    src: &[u8],
    l_table: &mut [u16; L_TABLE_SIZE_64K],
    s_table: &mut [u16; S_TABLE_SIZE_64K],
) -> usize {
    const S_TABLE_BITS: u32 = S_TABLE_BITS_64K;
    let s_limit = src.len() - INPUT_MARGIN;
    let dst_limit = src.len() - (src.len() >> 5) - 6;

    let mut next_emit: usize = 0;
    let mut s: usize = 1;
    let mut cv = load64_exact(src, s);
    let mut repeat: usize = 1;
    let mut d: usize = 0;

    'outer: loop {
        let candidate_l;
        let mut next_s: usize;
        loop {
            next_s = s + ((s - next_emit) >> 7) + 1;
            if next_s > s_limit {
                break 'outer;
            }
            let hash_l = hash6(cv, L_TABLE_BITS_64K) as usize;
            let hash_s = hash4(cv, S_TABLE_BITS) as usize;
            let cand_l = l_table[hash_l] as usize;
            let cand_s = s_table[hash_s] as usize;
            l_table[hash_l] = s as u16;
            s_table[hash_s] = s as u16;

            let val_long = load64_exact(src, cand_l);
            let val_short = load64_exact(src, cand_s);

            if cv == val_long {
                candidate_l = cand_l;
                break;
            }

            let repeat_mask: u64 = 0x0000_00ff_ffff_ff00;
            if repeat > 0 && s >= repeat {
                let prev_v = load64_exact(src, s - repeat);
                if cv & repeat_mask == prev_v & repeat_mask {
                    let base_end = s + 1;
                    let back = match_back(
                        src,
                        base_end,
                        base_end - repeat,
                        (base_end - repeat).min(base_end - next_emit),
                    );
                    let base = base_end - back;
                    if d + (base - next_emit) > dst_limit {
                        return 0;
                    }
                    d += emit_literal(&mut dst[d..], &src[next_emit..base]);

                    let cand = s - repeat + 5;
                    s = extend_match_full(src, s + 5, cand);
                    d += emit_repeat(&mut dst[d..], s - base);
                    next_emit = s;
                    if s >= s_limit {
                        break 'outer;
                    }
                    let mut idx0 = base + 1;
                    let mut idx1 = s.saturating_sub(2);
                    while idx0 < idx1 {
                        let cv0 = load64_exact(src, idx0);
                        let cv1 = load64_exact(src, idx1);
                        l_table[hash6(cv0, L_TABLE_BITS_64K) as usize] = idx0 as u16;
                        s_table[hash4(cv0 >> 8, S_TABLE_BITS) as usize] = (idx0 + 1) as u16;
                        l_table[hash6(cv1, L_TABLE_BITS_64K) as usize] = idx1 as u16;
                        s_table[hash4(cv1 >> 8, S_TABLE_BITS) as usize] = (idx1 + 1) as u16;
                        idx0 += 2;
                        idx1 = idx1.saturating_sub(2);
                    }
                    cv = load64_exact(src, s);
                    continue;
                }
            }

            if (cv as u32) == (val_long as u32) {
                candidate_l = cand_l;
                break;
            }

            if (cv as u32) == (val_short as u32) {
                let hash_l2 = hash6(cv >> 8, L_TABLE_BITS_64K) as usize;
                let cand_l2 = l_table[hash_l2] as usize;
                l_table[hash_l2] = (s + 1) as u16;
                if ((cv >> 8) as u32) == load32_candidate(src, cand_l2) {
                    candidate_l = cand_l2;
                    s += 1;
                    break;
                }
                candidate_l = cand_s;
                break;
            }

            cv = load64_exact(src, next_s);
            s = next_s;
        }

        let back = match_back(src, s, candidate_l, candidate_l.min(s - next_emit));
        let candidate_pos = candidate_l - back;
        s -= back;

        if d + (s - next_emit) > dst_limit {
            return 0;
        }
        let base = s;
        let offset = base - candidate_pos;
        s = extend_match_full(src, s + 4, candidate_pos + 4);

        let lits = &src[next_emit..base];
        let match_len = s - base;
        if !lits.is_empty() {
            if lits.len() > MAX_COPY2_LITS || offset < 64 {
                d += emit_literal(&mut dst[d..], lits);
                d += emit_copy(&mut dst[d..], offset, match_len);
            } else {
                d += emit_copy_lits2(&mut dst[d..], lits, offset, match_len);
            }
        } else {
            d += emit_copy(&mut dst[d..], offset, match_len);
        }
        repeat = offset;
        next_emit = s;
        if s >= s_limit {
            break 'outer;
        }
        if d > dst_limit {
            return 0;
        }

        let mut idx0 = base + 1;
        let mut idx1 = s - 2;
        let cv0 = load64_exact(src, idx0);
        let cv1 = load64_exact(src, idx1);
        l_table[hash6(cv0, L_TABLE_BITS_64K) as usize] = idx0 as u16;
        s_table[hash4(cv0 >> 8, S_TABLE_BITS) as usize] = (idx0 + 1) as u16;
        l_table[hash6(cv1, L_TABLE_BITS_64K) as usize] = idx1 as u16;
        s_table[hash4(cv1 >> 8, S_TABLE_BITS) as usize] = (idx1 + 1) as u16;
        idx0 += 1;
        idx1 = idx1.saturating_sub(1);

        cv = load64_exact(src, s);

        let mut idx2 = (idx0 + idx1 + 1) >> 1;
        while idx2 < idx1 {
            l_table[hash6(load64_exact(src, idx0), L_TABLE_BITS_64K) as usize] = idx0 as u16;
            l_table[hash6(load64_exact(src, idx2), L_TABLE_BITS_64K) as usize] = idx2 as u16;
            idx0 += 2;
            idx2 += 2;
        }
    }

    if next_emit < src.len() {
        if d + src.len() - next_emit > dst_limit {
            return 0;
        }
        d += emit_literal(&mut dst[d..], &src[next_emit..]);
    }
    d
}
