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
// Modifications by Imazen: Pure safe-Rust (`#![forbid(unsafe_code)]`), granular `simd`/`avx512`
// feature gates, fallible allocations, whereat traces, and how-far cancellation.

//! Pure safe-Rust PivCo block encoder (wire-exact with `minlz::pivco::Encoder`).

use alloc::vec::Vec;
#[cfg(all(
    feature = "simd",
    any(
        all(target_arch = "x86_64", target_feature = "sse2"),
        all(target_arch = "aarch64", target_endian = "little"),
        all(target_arch = "wasm32", target_feature = "simd128")
    )
))]
use archmage::SimdToken;
use how_far::Pulse;
use whereat::at;

use crate::error::{CoreResult, Error, Result};

use super::{
    KIND_BOTH, KIND_FLAT, KIND_LEAF_LEFT, MAX_BLOCK_SIZE, MAX_CODE_LEN, Table, vert_split,
};

const STAGE_SLOTS: usize = MAX_CODE_LEN;
const RANK_SLACK: usize = 64;
const RS: usize = MAX_BLOCK_SIZE + RANK_SLACK;
const TS: usize = (MAX_CODE_LEN - 1) * MAX_BLOCK_SIZE + MAX_CODE_LEN * RANK_SLACK;
const BS: usize = MAX_BLOCK_SIZE.div_ceil(8) + RANK_SLACK;
const SCRATCH_ALIGN: usize = 64;

/// Reusable standalone PivCo-Huffman block encoder (`1..=65,535` bytes per block).
///
/// Construction via [`Encoder::new`] allocates nothing. On first use, lazily allocates an
/// aligned scratch slab (`~750 KiB`) and reuses it across calls with zero steady-state allocations.
#[derive(Default)]
pub struct Encoder {
    slab: Vec<u8>,
    tier: Option<EncTier>,
    #[cfg(all(feature = "avx512", target_arch = "x86_64", target_feature = "sse2"))]
    hscratch: Vec<u8>,
}

impl core::fmt::Debug for Encoder {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("Encoder")
            .field("slab_capacity", &self.slab.capacity())
            .finish_non_exhaustive()
    }
}

#[derive(Clone, Copy)]
enum EncTier {
    Scalar,
    #[cfg(all(feature = "simd", target_arch = "x86_64", target_feature = "sse2"))]
    Avx2(archmage::X64V3Token),
    #[cfg(all(feature = "avx512", target_arch = "x86_64", target_feature = "sse2"))]
    Avx512(archmage::X64V4xToken),
    #[cfg(all(feature = "simd", target_arch = "aarch64", target_endian = "little"))]
    Neon(archmage::NeonToken),
    #[cfg(all(feature = "simd", target_arch = "wasm32", target_feature = "simd128"))]
    Wasm128(archmage::Wasm128Token),
}

fn select_enc_tier() -> EncTier {
    #[cfg(all(feature = "avx512", target_arch = "x86_64", target_feature = "sse2"))]
    if let Some(tok) = archmage::X64V4xToken::summon() {
        return EncTier::Avx512(tok);
    }
    #[cfg(all(feature = "simd", target_arch = "x86_64", target_feature = "sse2"))]
    if let Some(tok) = archmage::X64V3Token::summon() {
        return EncTier::Avx2(tok);
    }
    #[cfg(all(feature = "simd", target_arch = "aarch64", target_endian = "little"))]
    if let Some(tok) = archmage::NeonToken::summon() {
        return EncTier::Neon(tok);
    }
    #[cfg(all(feature = "simd", target_arch = "wasm32", target_feature = "simd128"))]
    if let Some(tok) = archmage::Wasm128Token::summon() {
        return EncTier::Wasm128(tok);
    }
    EncTier::Scalar
}

impl Encoder {
    /// Creates a new reusable PivCo encoder without allocating.
    #[inline]
    pub const fn new() -> Self {
        Self {
            slab: Vec::new(),
            tier: None,
            #[cfg(all(feature = "avx512", target_arch = "x86_64", target_feature = "sse2"))]
            hscratch: Vec::new(),
        }
    }

    #[inline(always)]
    fn tier(&mut self) -> EncTier {
        *self.tier.get_or_insert_with(select_enc_tier)
    }

    /// Approximate heap bytes currently retained by internal encoder scratch buffers.
    #[inline]
    pub fn retained_bytes(&self) -> usize {
        let base = self.slab.capacity();
        #[cfg(all(feature = "avx512", target_arch = "x86_64", target_feature = "sse2"))]
        {
            base.saturating_add(self.hscratch.capacity())
        }
        #[cfg(not(all(feature = "avx512", target_arch = "x86_64", target_feature = "sse2")))]
        {
            base
        }
    }

    pub(crate) fn setup(&mut self) -> CoreResult<()> {
        if self.slab.is_empty() {
            let n = RS + TS + STAGE_SLOTS * BS + SCRATCH_ALIGN;
            let mut slab = Vec::new();
            slab.try_reserve_exact(n)
                .map_err(|_| Error::AllocationFailed)?;
            slab.resize(n, 0);
            self.slab = slab;
        }
        #[cfg(all(feature = "avx512", target_arch = "x86_64", target_feature = "sse2"))]
        if self.hscratch.is_empty() {
            let mut hscratch = Vec::new();
            hscratch
                .try_reserve_exact(super::simd_x86_enc_avx512::HIST_SCRATCH)
                .map_err(|_| Error::AllocationFailed)?;
            hscratch.resize(super::simd_x86_enc_avx512::HIST_SCRATCH, 0);
            self.hscratch = hscratch;
        }
        Ok(())
    }

    fn scratch(&mut self) -> (&mut [u8], &mut [u8], &mut [u8]) {
        debug_assert!(!self.slab.is_empty());
        let align = (self.slab.as_ptr() as usize).wrapping_neg() & (SCRATCH_ALIGN - 1);
        let ranks_start = align;
        let tmp_start = ranks_start + RS;
        let stage_start = tmp_start + TS;
        let (head, stage) = self.slab.split_at_mut(stage_start);
        let (ranks_pad, tmp) = head.split_at_mut(tmp_start);
        (&mut ranks_pad[ranks_start..], tmp, stage)
    }

    /// Adds byte counts of `src` into `hist`. Uses the AVX-512 GFNI/BITALG histogram when
    /// `avx512` is enabled and supported at runtime (`>= 512` bytes), otherwise 4-way scalar.
    pub fn histogram(&mut self, hist: &mut [u64; 256], src: &[u8]) {
        if src.len() < 512 {
            for &b in src {
                let h = &mut hist[usize::from(b)];
                *h = h.wrapping_add(1);
            }
            return;
        }
        #[cfg(all(feature = "avx512", target_arch = "x86_64", target_feature = "sse2"))]
        if let EncTier::Avx512(tok) = self.tier() {
            if self.hscratch.is_empty() {
                let _ = self.setup();
            }
            if !self.hscratch.is_empty() {
                for src in src.chunks(u32::MAX as usize) {
                    let mut c = [0u32; 256];
                    super::simd_x86_enc_avx512::histogram_avx512(
                        tok,
                        &mut c,
                        src,
                        &mut self.hscratch,
                    );
                    for (i, h) in hist.iter_mut().enumerate() {
                        *h = h.wrapping_add(u64::from(c[i]));
                    }
                }
                return;
            }
        }
        for src in src.chunks(u32::MAX as usize) {
            let mut c = [[0u32; 256]; 4];
            let (chunks, rest) = src.as_chunks::<16>();
            for s in chunks {
                c[0][usize::from(s[0])] += 1;
                c[1][usize::from(s[1])] += 1;
                c[2][usize::from(s[2])] += 1;
                c[3][usize::from(s[3])] += 1;
                c[0][usize::from(s[4])] += 1;
                c[1][usize::from(s[5])] += 1;
                c[2][usize::from(s[6])] += 1;
                c[3][usize::from(s[7])] += 1;
                c[0][usize::from(s[8])] += 1;
                c[1][usize::from(s[9])] += 1;
                c[2][usize::from(s[10])] += 1;
                c[3][usize::from(s[11])] += 1;
                c[0][usize::from(s[12])] += 1;
                c[1][usize::from(s[13])] += 1;
                c[2][usize::from(s[14])] += 1;
                c[3][usize::from(s[15])] += 1;
            }
            for &b in rest {
                c[0][usize::from(b)] += 1;
            }
            for (i, h) in hist.iter_mut().enumerate() {
                *h = h
                    .wrapping_add(u64::from(c[0][i]))
                    .wrapping_add(u64::from(c[1][i]))
                    .wrapping_add(u64::from(c[2][i]))
                    .wrapping_add(u64::from(c[3][i]));
            }
        }
    }

    /// Encodes `src` (`1..=65,535` bytes) using `table` and appends the encoded block to `dst`.
    /// Returns the number of bytes appended.
    pub fn encode_append(
        &mut self,
        src: &[u8],
        table: &Table,
        dst: &mut Vec<u8>,
        pulse: Option<&dyn Pulse>,
    ) -> Result<usize> {
        if let Some(p) = pulse {
            p.check().map_err(|r| at!(Error::Stopped(r)))?;
        }
        let n = src.len();
        if n == 0 || n > MAX_BLOCK_SIZE {
            return Err(at!(Error::InvalidConfig(
                "pivco block size must be 1..=65535"
            )));
        }
        if !table.valid() {
            return Err(at!(Error::InvalidConfig("pivco table is not initialized")));
        }
        let max_bound = table.max_encoded_len(n);
        let start = dst.len();
        if dst.try_reserve(max_bound).is_ok() {
            dst.resize(start + max_bound, 0);
            match self.encode_raw_impl::<true>(&mut dst[start..], src, table) {
                Ok(Some(written)) => {
                    dst.truncate(start + written);
                    return Ok(written);
                }
                Ok(None) => {
                    // Unreachable under mathematical upper bound, fall back to exact sizing.
                    dst.truncate(start);
                }
                Err(e) => {
                    dst.truncate(start);
                    return Err(at!(e));
                }
            }
        }
        let mut hist = [0u64; 256];
        self.histogram(&mut hist, src);
        let size = table
            .block_size(&hist)
            .ok_or_else(|| at!(Error::InvalidConfig("pivco: symbol missing from table")))?;
        dst.try_reserve(size)
            .map_err(|_| at!(Error::AllocationFailed))?;
        dst.resize(start + size, 0);
        if let Err(e) = self.encode_raw(&mut dst[start..start + size], src, table) {
            dst.truncate(start);
            return Err(at!(e));
        }
        Ok(size)
    }

    /// Encodes `src` (`1..=65,535` bytes) using `table` into a newly allocated `Vec<u8>`.
    pub fn encode_to_vec(
        &mut self,
        src: &[u8],
        table: &Table,
        pulse: Option<&dyn Pulse>,
    ) -> Result<Vec<u8>> {
        let mut out = Vec::new();
        self.encode_append(src, table, &mut out, pulse)?;
        Ok(out)
    }

    /// Encodes `src` (`1..=65,535` bytes) into caller-provided `dst`, returning the number of
    /// bytes written.
    ///
    /// Returns [`Error::InsufficientSpace`] without panicking if `dst` is smaller than the
    /// encoded block size.
    pub fn encode_into(
        &mut self,
        src: &[u8],
        table: &Table,
        dst: &mut [u8],
        pulse: Option<&dyn Pulse>,
    ) -> Result<usize> {
        if let Some(p) = pulse {
            p.check().map_err(|r| at!(Error::Stopped(r)))?;
        }
        match self
            .encode_raw_impl::<true>(dst, src, table)
            .map_err(|e| at!(e))?
        {
            Some(written) => Ok(written),
            None => {
                // Cold path: `dst` was smaller than the encoded block; compute exact needed size.
                let mut hist = [0u64; 256];
                self.histogram(&mut hist, src);
                let needed = table
                    .block_size(&hist)
                    .ok_or_else(|| at!(Error::InvalidConfig("pivco: symbol missing from table")))?;
                Err(at!(Error::InsufficientSpace {
                    needed,
                    available: dst.len(),
                }))
            }
        }
    }

    /// Fast crate-internal encode path used by MinLZ v1.1 SIMD block encoding.
    pub(crate) fn encode_raw(&mut self, dst: &mut [u8], src: &[u8], t: &Table) -> CoreResult<()> {
        let _ = self.encode_raw_impl::<false>(dst, src, t)?;
        Ok(())
    }

    fn encode_raw_impl<const CHECKED: bool>(
        &mut self,
        dst: &mut [u8],
        src: &[u8],
        t: &Table,
    ) -> CoreResult<Option<usize>> {
        let n = src.len();
        if n == 0 || n > MAX_BLOCK_SIZE {
            return Err(Error::InvalidConfig("pivco block size must be 1..=65535"));
        }
        if !t.valid() {
            return Err(Error::InvalidConfig("pivco table is not initialized"));
        }
        self.setup()?;
        let enc_tier = self.tier();
        let (ranks, tmp, stage) = self.scratch();
        let mx = match enc_tier {
            #[cfg(all(feature = "avx512", target_arch = "x86_64", target_feature = "sse2"))]
            EncTier::Avx512(tok) => {
                super::simd_x86_enc_avx512::gather_avx512(tok, ranks, src, &t.s2r)
            }
            #[cfg(all(feature = "simd", target_arch = "x86_64", target_feature = "sse2"))]
            EncTier::Avx2(tok) => super::simd_x86_enc_avx2::gather_avx2(tok, ranks, src, &t.s2r),
            #[cfg(all(feature = "simd", target_arch = "aarch64", target_endian = "little"))]
            EncTier::Neon(tok) => super::simd_neon_encode::gather_neon(tok, ranks, src, &t.s2r),
            #[cfg(all(feature = "simd", target_arch = "wasm32", target_feature = "simd128"))]
            EncTier::Wasm128(tok) => super::simd_wasm_encode::gather_wasm(tok, ranks, src, &t.s2r),
            EncTier::Scalar => {
                let mut mx = 0u8;
                for (r, &s) in ranks.iter_mut().zip(src) {
                    let v = t.s2r[usize::from(s)];
                    *r = v;
                    mx = mx.max(v);
                }
                mx
            }
        };
        if mx == 0xFF && t.nranks < 256 {
            return Err(Error::InvalidConfig("pivco: symbol missing from table"));
        }
        let mut w = EncWalk {
            t,
            tier: enc_tier,
            stage,
            out: dst,
            pos: 0,
            overflow: false,
        };
        w.node::<CHECKED>(0, n, ranks, tmp, 0);
        if CHECKED && w.overflow {
            return Ok(None);
        }
        if !CHECKED {
            debug_assert_eq!(w.pos, w.out.len(), "pivco: dst is not exact block size");
        }
        Ok(Some(w.pos))
    }
}

struct EncWalk<'a> {
    t: &'a Table,
    tier: EncTier,
    stage: &'a mut [u8],
    out: &'a mut [u8],
    pos: usize,
    overflow: bool,
}

impl EncWalk<'_> {
    fn node<const CHECKED: bool>(
        &mut self,
        rec: usize,
        n: usize,
        ranks: &mut [u8],
        tmp: &mut [u8],
        depth: usize,
    ) {
        if n == 0 || (CHECKED && self.overflow) {
            return;
        }
        let r = self.t.sched[rec];
        let kind = r.kind();
        if kind == KIND_FLAT {
            let d = r.flat_depth();
            let tb = (n * usize::from(d)).div_ceil(8);
            if CHECKED && tb > self.out.len() - self.pos {
                self.overflow = true;
                return;
            }
            let dst = &mut self.out[self.pos..self.pos + tb];
            match self.tier {
                #[cfg(all(feature = "avx512", target_arch = "x86_64", target_feature = "sse2"))]
                EncTier::Avx512(tok) => {
                    super::simd_x86_enc_avx512::pack_avx512(tok, dst, &ranks[..n], d, r.param)
                }
                #[cfg(all(feature = "simd", target_arch = "x86_64", target_feature = "sse2"))]
                EncTier::Avx2(tok) => {
                    super::simd_x86_enc_avx2::pack_avx2(tok, dst, &ranks[..n], d, r.param)
                }
                #[cfg(all(feature = "simd", target_arch = "aarch64", target_endian = "little"))]
                EncTier::Neon(tok) => {
                    super::simd_neon_encode::pack_neon(tok, dst, &ranks[..n], d, r.param)
                }
                #[cfg(all(feature = "simd", target_arch = "wasm32", target_feature = "simd128"))]
                EncTier::Wasm128(tok) => {
                    super::simd_wasm_encode::pack_wasm(tok, dst, &ranks[..n], d, r.param)
                }
                EncTier::Scalar => pack_safe(dst, &ranks[..n], d, r.param),
            }
            self.pos += tb;
            return;
        }
        let nb = n.div_ceil(8);
        if CHECKED && (usize::from(kind != KIND_BOTH) * 2 + nb) > self.out.len() - self.pos {
            self.overflow = true;
            return;
        }
        let bm = &mut self.stage[depth * BS..];
        let nr = match (kind, self.tier) {
            #[cfg(all(feature = "avx512", target_arch = "x86_64", target_feature = "sse2"))]
            (KIND_BOTH, EncTier::Avx512(tok)) => {
                super::simd_x86_enc_avx512::part_none_avx512(tok, n, ranks, bm, r.param)
            }
            #[cfg(all(feature = "avx512", target_arch = "x86_64", target_feature = "sse2"))]
            (KIND_LEAF_LEFT, EncTier::Avx512(tok)) => {
                super::simd_x86_enc_avx512::part_right_avx512(tok, n, ranks, tmp, bm, r.param)
            }
            #[cfg(all(feature = "avx512", target_arch = "x86_64", target_feature = "sse2"))]
            (_, EncTier::Avx512(tok)) => {
                super::simd_x86_enc_avx512::part_full_avx512(tok, n, ranks, tmp, bm, r.param)
            }
            #[cfg(all(feature = "simd", target_arch = "x86_64", target_feature = "sse2"))]
            (KIND_BOTH, EncTier::Avx2(tok)) => {
                super::simd_x86_enc_avx2::part_none_avx2(tok, n, ranks, bm, r.param)
            }
            #[cfg(all(feature = "simd", target_arch = "x86_64", target_feature = "sse2"))]
            (KIND_LEAF_LEFT, EncTier::Avx2(tok)) => {
                super::simd_x86_enc_avx2::part_right_avx2(tok, n, ranks, tmp, bm, r.param)
            }
            #[cfg(all(feature = "simd", target_arch = "x86_64", target_feature = "sse2"))]
            (_, EncTier::Avx2(tok)) => {
                super::simd_x86_enc_avx2::part_full_avx2(tok, n, ranks, tmp, bm, r.param)
            }
            #[cfg(all(feature = "simd", target_arch = "aarch64", target_endian = "little"))]
            (KIND_BOTH, EncTier::Neon(tok)) => {
                super::simd_neon_encode::part_none_neon(tok, n, ranks, bm, r.param)
            }
            #[cfg(all(feature = "simd", target_arch = "aarch64", target_endian = "little"))]
            (KIND_LEAF_LEFT, EncTier::Neon(tok)) => {
                super::simd_neon_encode::part_right_neon(tok, n, ranks, tmp, bm, r.param)
            }
            #[cfg(all(feature = "simd", target_arch = "aarch64", target_endian = "little"))]
            (_, EncTier::Neon(tok)) => {
                super::simd_neon_encode::part_full_neon(tok, n, ranks, tmp, bm, r.param)
            }
            #[cfg(all(feature = "simd", target_arch = "wasm32", target_feature = "simd128"))]
            (KIND_BOTH, EncTier::Wasm128(tok)) => {
                super::simd_wasm_encode::part_none_wasm(tok, n, ranks, bm, r.param)
            }
            #[cfg(all(feature = "simd", target_arch = "wasm32", target_feature = "simd128"))]
            (KIND_LEAF_LEFT, EncTier::Wasm128(tok)) => {
                super::simd_wasm_encode::part_right_wasm(tok, n, ranks, tmp, bm, r.param)
            }
            #[cfg(all(feature = "simd", target_arch = "wasm32", target_feature = "simd128"))]
            (_, EncTier::Wasm128(tok)) => {
                super::simd_wasm_encode::part_full_wasm(tok, n, ranks, tmp, bm, r.param)
            }
            (KIND_BOTH, EncTier::Scalar) => part_none_safe(n, ranks, bm, r.param),
            (KIND_LEAF_LEFT, EncTier::Scalar) => part_right_safe(n, ranks, tmp, bm, r.param),
            (_, EncTier::Scalar) => part_full_safe(n, ranks, tmp, bm, r.param),
        };
        let nl = n - nr;
        if kind != KIND_BOTH {
            self.out[self.pos..self.pos + 2].copy_from_slice(&(nr as u16).to_le_bytes());
            self.pos += 2;
            let (rr, sub) = tmp.split_at_mut(nr + RANK_SLACK);
            let right = rec + usize::from(r.right);
            if kind == KIND_LEAF_LEFT {
                self.node::<CHECKED>(rec + 1, nr, rr, sub, depth + 1);
            } else if nr > nl {
                self.node::<CHECKED>(right, nr, rr, sub, depth + 1);
                self.node::<CHECKED>(rec + 1, nl, &mut *ranks, sub, depth + 1);
            } else {
                self.node::<CHECKED>(rec + 1, nl, &mut *ranks, sub, depth + 1);
                self.node::<CHECKED>(right, nr, rr, sub, depth + 1);
            }
            if CHECKED && self.overflow {
                return;
            }
        }
        if CHECKED && nb > self.out.len() - self.pos {
            self.overflow = true;
            return;
        }
        self.out[self.pos..self.pos + nb].copy_from_slice(&self.stage[depth * BS..depth * BS + nb]);
        self.pos += nb;
    }
}

fn part_full_safe(n: usize, ranks: &mut [u8], right: &mut [u8], bm: &mut [u8], thr: u8) -> usize {
    let right = &mut right[..n];
    let (mut nl, mut nr) = (0usize, 0usize);
    for (i, b) in bm[..n.div_ceil(8)].iter_mut().enumerate() {
        let mut m = 0u8;
        let rem = (n - i * 8).min(8);
        for k in 0..rem {
            let v = ranks[i * 8 + k];
            let g = usize::from(v > thr);
            m |= (g << k) as u8;
            right[nr] = v;
            ranks[nl] = v;
            nr += g;
            nl += g ^ 1;
        }
        *b = m;
    }
    nr
}

fn part_right_safe(n: usize, ranks: &[u8], right: &mut [u8], bm: &mut [u8], thr: u8) -> usize {
    let right = &mut right[..n];
    let mut nr = 0usize;
    for (b, g8) in bm[..n.div_ceil(8)].iter_mut().zip(ranks[..n].chunks(8)) {
        let mut m = 0u8;
        for (k, &v) in g8.iter().enumerate() {
            let g = usize::from(v > thr);
            m |= (g << k) as u8;
            right[nr] = v;
            nr += g;
        }
        *b = m;
    }
    nr
}

fn part_none_safe(n: usize, ranks: &[u8], bm: &mut [u8], thr: u8) -> usize {
    let mut nr = 0usize;
    for (b, g8) in bm[..n.div_ceil(8)].iter_mut().zip(ranks[..n].chunks(8)) {
        let mut m = 0u8;
        for (k, &v) in g8.iter().enumerate() {
            let g = usize::from(v > thr);
            m |= (g << k) as u8;
            nr += g;
        }
        *b = m;
    }
    nr
}

fn pack_safe(dst: &mut [u8], ranks: &[u8], d: u8, base: u8) {
    let (n, du) = (ranks.len(), usize::from(d));
    let dst = &mut dst[..(n * du).div_ceil(8)];
    let (n512, n128) = vert_split(n, d);
    vert_pack::<64>(dst, &ranks[..n512], d, base);
    let (dst, ranks) = (&mut dst[n512 * du / 8..], &ranks[n512..]);
    vert_pack::<16>(dst, &ranks[..n128], d, base);
    nat_pack(&mut dst[n128 * du / 8..], &ranks[n128..], d, base);
}

fn vert_pack<const LN: usize>(dst: &mut [u8], ranks: &[u8], d: u8, base: u8) {
    if ranks.is_empty() {
        return;
    }
    let mask = (1u64 << d) - 1;
    let du = usize::from(d);
    for (blk, src) in dst
        .chunks_exact_mut(LN * du)
        .zip(ranks.chunks_exact(8 * LN))
    {
        for l in 0..LN {
            let mut w = 0u64;
            for s in 0..8 {
                w |= (u64::from(src[s * LN + l].wrapping_sub(base)) & mask) << (s * du);
            }
            for j in 0..du {
                blk[j * LN + l] = (w >> (8 * j)) as u8;
            }
        }
    }
}

fn nat_pack(dst: &mut [u8], ranks: &[u8], d: u8, base: u8) {
    if d == 8 {
        for (o, &r) in dst.iter_mut().zip(ranks) {
            *o = r.wrapping_sub(base);
        }
        return;
    }
    let mask = (1u64 << d) - 1;
    let du = usize::from(d);
    for (i, g) in ranks.chunks(8).enumerate() {
        let mut w = 0u64;
        for (k, &r) in g.iter().enumerate() {
            w |= (u64::from(r.wrapping_sub(base)) & mask) << (k * du);
        }
        let o = &mut dst[i * du..];
        if o.len() >= 8 {
            o[..8].copy_from_slice(&w.to_le_bytes());
        } else {
            for (j, x) in o[..(g.len() * du).div_ceil(8)].iter_mut().enumerate() {
                *x = (w >> (8 * j)) as u8;
            }
        }
    }
}
