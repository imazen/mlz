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
// Modifications by Imazen: Pure safe-Rust (`#![forbid(unsafe_code)]`), fallible Vec writes,
// whereat error tracing.

//! PivCo coding table and compact nibble code-length serialization.

use alloc::vec::Vec;
use whereat::at;

use crate::error::{CoreResult, Error, Result};

use super::{
    ERR_CODE_LEN, ERR_KRAFT, ERR_NO_SYMBOLS, ERR_TRUNCATED, KIND_BOTH, KIND_FLAT, KIND_FULL,
    KIND_LEAF_LEFT, MAX_CODE_LEN, R2S_LEN, Rec, load64, store64,
};

/// Compiled PivCo-Huffman coding tree built from 256 symbol code lengths (`0..=11`).
#[derive(Clone, Debug)]
pub struct Table {
    pub(crate) lens: [u8; 256],
    pub(crate) s2r: [u8; 256],
    pub(crate) r2s: [u8; R2S_LEN],
    pub(crate) sched: [Rec; 255],
    pub(crate) nsched: u16,
    pub(crate) nranks: u16,
    #[cfg_attr(not(feature = "encode-pivco"), allow(dead_code))]
    pub(crate) max_len: u8,
}

impl Default for Table {
    fn default() -> Self {
        Self {
            lens: [0; 256],
            s2r: [0; 256],
            r2s: [0; R2S_LEN],
            sched: [Rec::default(); 255],
            nsched: 0,
            nranks: 0,
            max_len: 0,
        }
    }
}

#[derive(Clone, Copy, Default)]
struct Chunk {
    depth: u8,
    bit: u8,
    idx: u8,
}

#[derive(Clone, Copy, Default)]
struct Open {
    this: usize,
    lrank: usize,
    rrec: usize,
    rrank: usize,
    depth: u8,
    right: bool,
}

impl Table {
    /// Builds a new PivCo coding tree from code lengths `lengths` (`0..=11`).
    pub fn from_lengths(lengths: &[u8; 256]) -> Result<Self> {
        let mut t = Self::default();
        t.set_lengths_raw(lengths).map_err(|e| at!(e))?;
        Ok(t)
    }

    /// Rebuilds this coding tree in place from `lengths` (`0..=11`), matching upstream wire trees.
    pub fn set_lengths(&mut self, lengths: &[u8; 256]) -> Result<()> {
        self.set_lengths_raw(lengths).map_err(|e| at!(e))
    }

    pub(crate) fn set_lengths_raw(&mut self, lens: &[u8; 256]) -> CoreResult<()> {
        // Neighboring blocks often share a code-length table; the schedule is a pure
        // function of `lens`, so a 256-byte compare skips rebuilding it.
        if self.nsched != 0 && self.lens == *lens {
            return Ok(());
        }
        self.nsched = 0;
        let or = lens
            .as_chunks::<8>()
            .0
            .iter()
            .fold(0u64, |a, c| a | load64(c, 0));
        if or & 0xF0F0_F0F0_F0F0_F0F0 != 0 {
            return Err(ERR_CODE_LEN);
        }
        self.lens = *lens;
        self.build()
    }

    /// Appends a compact nibble-packed header (`1 byte max_sym + ceil((max_sym+1)/2) nibble bytes`).
    pub fn write_nibble_header(&self, out: &mut Vec<u8>) -> Result<()> {
        if !self.valid() {
            return Err(at!(Error::InvalidConfig("pivco table is not initialized")));
        }
        let mut last = 0usize;
        for (i, &l) in self.lens.iter().enumerate() {
            if l != 0 {
                last = i;
            }
        }
        let n = last + 1;
        let nb = n.div_ceil(2);
        out.try_reserve(1 + nb)
            .map_err(|_| at!(Error::AllocationFailed))?;
        out.push(last as u8);
        let mut i = 0;
        while i < n {
            let lo = self.lens[i] & 15;
            let hi = if i + 1 < n { self.lens[i + 1] & 15 } else { 0 };
            out.push(lo | (hi << 4));
            i += 2;
        }
        Ok(())
    }

    /// Parses a nibble-packed header written by [`Self::write_nibble_header`], returning `(table, consumed)`.
    pub fn read_nibble_header(src: &[u8]) -> Result<(Self, usize)> {
        let mut t = Self::default();
        let n = t.read_nibble_header_into(src)?;
        Ok((t, n))
    }

    /// Reads a nibble-packed header into an existing `Table`, returning bytes consumed.
    pub fn read_nibble_header_into(&mut self, src: &[u8]) -> Result<usize> {
        if src.is_empty() {
            return Err(at!(ERR_TRUNCATED));
        }
        let n = usize::from(src[0]) + 1;
        let nb = n.div_ceil(2);
        if src.len() < 1 + nb {
            return Err(at!(ERR_TRUNCATED));
        }
        let mut lens = [0u8; 256];
        for (i, &b) in src[1..1 + nb].iter().enumerate() {
            lens[2 * i] = b & 15;
            if 2 * i + 1 < n {
                lens[2 * i + 1] = b >> 4;
            } else if (b >> 4) != 0 {
                return Err(at!(Error::CorruptData(
                    "pivco: non-zero table padding nibble"
                )));
            }
        }
        self.set_lengths_raw(&lens).map_err(|e| at!(e))?;
        Ok(1 + nb)
    }

    /// Returns `true` if the table has been built with valid code lengths.
    #[inline(always)]
    pub const fn valid(&self) -> bool {
        self.nsched != 0
    }

    /// Returns the 256 symbol code lengths (`0` = unused, `1..=11` = code length in bits).
    #[inline]
    pub const fn lengths(&self) -> &[u8; 256] {
        &self.lens
    }

    /// Exact encoded block byte length for symbol histogram `counts`, or `None` if a symbol is missing.
    pub fn encoded_block_len(&self, counts: &[u64]) -> Option<usize> {
        self.block_size(counts)
    }

    /// Conservative O(1) upper bound on encoded bytes for any `n`-byte block using this table.
    #[cfg(feature = "encode-pivco")]
    #[inline]
    pub(crate) fn max_encoded_len(&self, n: usize) -> usize {
        (n * usize::from(self.max_len)).div_ceil(8) + usize::from(self.nsched) * 3 + 16
    }

    pub(crate) fn block_size(&self, h: &[u64]) -> Option<usize> {
        if !self.valid() {
            return None;
        }
        let nr = usize::from(self.nranks);
        let mut cum = [0u32; 257];
        let (lens, s2r) = (
            &self.lens[..h.len().min(256)],
            &self.s2r[..h.len().min(256)],
        );
        for (s, &f) in h.iter().take(256).enumerate() {
            if f != 0 {
                if lens[s] == 0 {
                    return None;
                }
                cum[usize::from(s2r[s]) + 1] += f as u32;
            }
        }
        let c = &mut cum[..nr + 1];
        for r in 1..c.len() {
            c[r] += c[r - 1];
        }
        Some(self.node_size(c, 0, 0, nr))
    }

    fn node_size(&self, cum: &[u32], mut rec: usize, mut lo: usize, hi: usize) -> usize {
        let mut total = 0usize;
        loop {
            let n = (cum[hi] - cum[lo]) as usize;
            if n == 0 {
                return total;
            }
            let r = self.sched[rec];
            let bm = (n + 7) >> 3;
            match r.kind() {
                KIND_FLAT => return total + ((n * usize::from(r.flat_depth()) + 7) >> 3),
                KIND_BOTH => return total + bm,
                KIND_LEAF_LEFT => {
                    total += 2 + bm;
                    rec += 1;
                    lo += 1;
                }
                _ => {
                    let mid = usize::from(r.param) + 1;
                    total += 2 + bm;
                    if cum[mid] != cum[lo] {
                        total += self.node_size(cum, rec + 1, lo, mid);
                    }
                    rec += usize::from(r.right);
                    lo = mid;
                }
            }
        }
    }

    fn build(&mut self) -> CoreResult<()> {
        let l = &self.lens;
        let mut q = 32;
        while q > 1 && load64(l, 8 * q - 8) == 0 {
            q -= 1;
        }
        let mut h = [[0u8; 16]; 8];
        for i in 0..q {
            h[0][usize::from(l[i] & 15)] += 1;
            h[1][usize::from(l[q + i] & 15)] += 1;
            h[2][usize::from(l[2 * q + i] & 15)] += 1;
            h[3][usize::from(l[3 * q + i] & 15)] += 1;
            h[4][usize::from(l[4 * q + i] & 15)] += 1;
            h[5][usize::from(l[5 * q + i] & 15)] += 1;
            h[6][usize::from(l[6 * q + i] & 15)] += 1;
            h[7][usize::from(l[7 * q + i] & 15)] += 1;
        }
        h[0][0] = h[0][0].wrapping_add((256 - 8 * q) as u8);

        let mut count = [0u16; MAX_CODE_LEN + 1];
        let mut base = [0u8; 16];
        let (mut n, mut kraft, mut max_len) = (0usize, 0usize, 0u8);
        for ln in 1..=MAX_CODE_LEN {
            let c: usize = h.iter().map(|s| usize::from(s[ln])).sum();
            base[ln] = n as u8;
            count[ln] = c as u16;
            n += c;
            kraft += c << (MAX_CODE_LEN - ln);
            if c != 0 {
                max_len = ln as u8;
            }
        }
        self.max_len = max_len;
        let zeros: usize = h.iter().map(|s| usize::from(s[0])).sum();
        if n + zeros != 256 {
            return Err(ERR_CODE_LEN);
        }
        if n == 0 {
            return Err(ERR_NO_SYMBOLS);
        }

        let mut cur = [[0u8; 16]; 8];
        let (mut b0, mut b1, mut z) = (load64(&base, 0), load64(&base, 8), n as u8);
        for (c, hk) in cur.iter_mut().zip(&h) {
            store64(c, 0, b0);
            store64(c, 8, b1);
            c[0] = z;
            z = z.wrapping_add(hk[0]);
            b0 = b0.wrapping_add(load64(hk, 0));
            b1 = b1.wrapping_add(load64(hk, 8));
        }
        let mut items = [0u8; 256];
        for i in 0..q {
            macro_rules! place {
                ($s:literal, $sym:expr) => {{
                    let ln = usize::from(l[$sym] & 15);
                    let p = cur[$s][ln];
                    items[usize::from(p)] = ($sym) as u8;
                    cur[$s][ln] = p.wrapping_add(1);
                }};
            }
            place!(0, i);
            place!(1, q + i);
            place!(2, 2 * q + i);
            place!(3, 3 * q + i);
            place!(4, 4 * q + i);
            place!(5, 5 * q + i);
            place!(6, 6 * q + i);
            place!(7, 7 * q + i);
        }

        self.s2r = [0xFF; 256];
        if n == 1 {
            let s = items[0];
            self.sched[0] = Rec {
                op: KIND_BOTH,
                param: 0,
                right: 0,
            };
            self.r2s = [0; R2S_LEN];
            self.r2s[..2].fill(s);
            self.s2r[usize::from(s)] = 0;
            (self.nranks, self.nsched) = (2, 1);
            return Ok(());
        }
        if kraft != 1 << MAX_CODE_LEN {
            return Err(ERR_KRAFT);
        }

        let mut chunks = [Chunk::default(); MAX_CODE_LEN * 8];
        let (mut nc, mut idx) = (0, 0usize);
        for ln in 1..=MAX_CODE_LEN as u8 {
            let mut c = count[usize::from(ln)];
            while c != 0 {
                let b = (15 - c.leading_zeros()) as u8;
                let d = if b > 0 { ln - b } else { ln };
                chunks[nc] = Chunk {
                    depth: d,
                    bit: b,
                    idx: idx as u8,
                };
                nc += 1;
                idx += 1 << b;
                c &= !(1 << b);
            }
        }
        for i in 1..nc {
            let x = chunks[i];
            let mut j = i;
            while j > 0 && chunks[j - 1].depth > x.depth {
                chunks[j] = chunks[j - 1];
                j -= 1;
            }
            chunks[j] = x;
        }

        let mut stack = [Open::default(); MAX_CODE_LEN];
        let (mut sp, mut nrec, mut rank, mut depth) = (0, 0, 0usize, 0u8);
        for c in &chunks[..nc] {
            while depth < c.depth {
                stack[sp] = Open {
                    this: nrec,
                    lrank: rank,
                    depth,
                    ..Open::default()
                };
                sp += 1;
                nrec += 1;
                depth += 1;
            }
            if c.bit == 0 {
                let s = items[usize::from(c.idx)];
                self.r2s[rank] = s;
                self.s2r[usize::from(s)] = rank as u8;
                rank += 1;
            } else {
                let op = if c.bit > 1 {
                    KIND_FLAT | (c.bit << 2)
                } else {
                    KIND_BOTH
                };
                self.sched[nrec] = Rec {
                    op,
                    param: rank as u8,
                    right: 0,
                };
                nrec += 1;
                let syms = &items[usize::from(c.idx)..][..1 << c.bit];
                self.r2s[rank..rank + syms.len()].copy_from_slice(syms);
                for (i, &s) in syms.iter().enumerate() {
                    self.s2r[usize::from(s)] = (rank + i) as u8;
                }
                rank += syms.len();
            }
            while sp > 0 {
                let f = &mut stack[sp - 1];
                if !f.right {
                    (f.right, f.rrec, f.rrank) = (true, nrec, rank);
                    depth = f.depth + 1;
                    break;
                }
                let op = if f.rrec == f.this + 1 && f.rrank == f.lrank + 1 {
                    KIND_LEAF_LEFT
                } else {
                    KIND_FULL
                };
                self.sched[f.this] = Rec {
                    op,
                    param: (f.rrank - 1) as u8,
                    right: (f.rrec - f.this) as u8,
                };
                sp -= 1;
            }
        }
        self.r2s[rank..].fill(0);
        (self.nranks, self.nsched) = (rank as u16, nrec as u16);
        Ok(())
    }
}
