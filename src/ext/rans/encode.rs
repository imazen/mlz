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

//! Reusable 4-way 12-bit order-0 byte rANS encoder with deterministic pure-integer normalization.

use alloc::vec::Vec;
use how_far::Pulse;
use whereat::at;

use super::{
    DEFAULT_CHUNK_SIZE, DENSE_TABLE_BYTES, FRAME_MAGIC, FRAME_VERSION, MAX_CHUNK_SIZE, MODE_DENSE,
    MODE_RAW, MODE_RLE, MODE_SPARSE, PROB_BITS, PROB_SCALE, RANS_L, max_encoded_chunk_len,
    max_encoded_len,
};
use crate::error::{Error, Result};
use crate::varint::{put_uvarint_slice, put_uvarint_vec};

/// Minimum chunk size worth attempting entropy coding (`< 16` bytes cannot beat Mode 0 raw).
const MIN_RANS_LEN: usize = 16;

/// Sparse table uses `2 + 3 * n_syms` bytes; dense uses `1 + 384 = 385` bytes.
/// Sparse is strictly smaller iff `n_syms <= 127`.
const MAX_SPARSE_SYMS: usize = 127;

/// Configuration for framed `mlz::ext::rans` encoding.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub struct Config {
    chunk_size: usize,
}

impl Default for Config {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

impl Config {
    /// Creates default encoder configuration (`chunk_size = 65,535`).
    #[inline]
    pub const fn new() -> Self {
        Self {
            chunk_size: DEFAULT_CHUNK_SIZE,
        }
    }

    /// Sets the chunk size in uncompressed bytes (must be `1..=MAX_CHUNK_SIZE`).
    #[inline]
    pub const fn with_chunk_size(mut self, chunk_size: usize) -> Self {
        self.chunk_size = chunk_size;
        self
    }

    /// Returns the configured chunk size in bytes.
    #[inline]
    pub const fn chunk_size(&self) -> usize {
        self.chunk_size
    }

    #[inline]
    fn validate(self) -> Result<usize> {
        if self.chunk_size == 0 || self.chunk_size > MAX_CHUNK_SIZE {
            return Err(at!(Error::InvalidConfig(
                "rANS chunk_size must be in 1..=MAX_CHUNK_SIZE"
            )));
        }
        Ok(self.chunk_size)
    }
}

/// Deterministic pure-integer normalization of 256 symbol counts to `sum(freq) == 4096`
/// with `1 <= freq[s] <= 4095` for every active symbol (`hist[s] > 0`).
///
/// Requires `n_active >= 2` and `total > 0`.
fn normalize_12bit(hist: &[u32; 256], active: &[u8], total: u32, freq: &mut [u16; 256]) {
    freq.fill(0);
    let total64 = u64::from(total);
    let half = total64 >> 1;
    let mut sum = 0i32;

    for &sym in active {
        let s = usize::from(sym);
        let c = u64::from(hist[s]);
        let f = ((c * u64::from(PROB_SCALE) + half) / total64).clamp(1, u64::from(PROB_SCALE - 1))
            as u16;
        freq[s] = f;
        sum += i32::from(f);
    }

    // Greedily adjust by +/-1 minimizing exact KL-divergence cost `c / (2f +/- 1)` using pure u64.
    while sum < PROB_SCALE as i32 {
        let mut best_s = 0usize;
        let mut best_c = 0u64;
        let mut best_d = 1u64;
        let mut found = false;
        for &sym in active {
            let s = usize::from(sym);
            let f = freq[s];
            if u32::from(f) < PROB_SCALE - 1 {
                let c = u64::from(hist[s]);
                let d = 2 * u64::from(f) + 1;
                if !found || c * best_d > best_c * d {
                    best_s = s;
                    best_c = c;
                    best_d = d;
                    found = true;
                }
            }
        }
        debug_assert!(found);
        freq[best_s] += 1;
        sum += 1;
    }

    while sum > PROB_SCALE as i32 {
        let mut best_s = 0usize;
        let mut best_c = 0u64;
        let mut best_d = 1u64;
        let mut found = false;
        for &sym in active {
            let s = usize::from(sym);
            let f = freq[s];
            if f > 1 {
                let c = u64::from(hist[s]);
                let d = 2 * u64::from(f) - 1;
                if !found || c * best_d < best_c * d {
                    best_s = s;
                    best_c = c;
                    best_d = d;
                    found = true;
                }
            }
        }
        debug_assert!(found);
        freq[best_s] -= 1;
        sum -= 1;
    }
}

/// Exact 44-bit reciprocal for `u32` division by `f` (`1 <= f <= 4095`).
#[inline]
const fn rcp44(f: u16) -> u64 {
    (1u64 << 44).div_ceil(f as u64)
}

/// Reusable 4-way 12-bit order-0 byte rANS encoder.
///
/// Construction via [`Encoder::new`] allocates nothing. On first use, lazily allocates a
/// reusable renormalization word buffer and reuses it across chunks with zero steady-state
/// heap allocations.
#[derive(Debug, Default)]
pub struct Encoder {
    config: Config,
    words: Vec<u16>,
    chunk_scratch: Vec<u8>,
}

impl Encoder {
    /// Creates a new reusable rANS encoder with default [`Config`] without allocating.
    #[inline]
    pub const fn new() -> Self {
        Self {
            config: Config::new(),
            words: Vec::new(),
            chunk_scratch: Vec::new(),
        }
    }

    /// Creates a new reusable rANS encoder with the given [`Config`] without allocating.
    #[inline]
    pub const fn with_config(config: Config) -> Self {
        Self {
            config,
            words: Vec::new(),
            chunk_scratch: Vec::new(),
        }
    }

    /// Returns the configured [`Config`].
    #[inline]
    pub const fn config(&self) -> Config {
        self.config
    }

    /// Updates [`Config`] in place while retaining scratch allocations.
    #[inline]
    pub fn set_config(&mut self, config: Config) {
        self.config = config;
    }

    /// Approximate heap bytes currently retained by internal scratch buffers.
    #[inline]
    pub fn retained_bytes(&self) -> usize {
        self.words
            .capacity()
            .saturating_mul(core::mem::size_of::<u16>())
            .saturating_add(self.chunk_scratch.capacity())
    }

    /// Encodes a single raw rANS chunk from `src` into `dst`, returning exact bytes written.
    ///
    /// Never writes more than `max_encoded_chunk_len(src.len())` (`src.len() + 1` for non-empty
    /// input, `0` for empty input). Automatically selects the smallest representation among
    /// RLE (Mode 2), Sparse rANS (Mode 1), Dense 12-bit rANS (Mode 3), and Raw bypass (Mode 0).
    pub fn encode_chunk_into(&mut self, src: &[u8], dst: &mut [u8]) -> Result<usize> {
        let n = src.len();
        if n == 0 {
            return Ok(0);
        }
        let max_len = max_encoded_chunk_len(n).ok_or_else(|| {
            at!(Error::InputTooLarge {
                len: n,
                max: usize::MAX - 1,
            })
        })?;
        if dst.len() < max_len {
            return Err(at!(Error::InsufficientSpace {
                needed: max_len,
                available: dst.len(),
            }));
        }
        if n > u32::MAX as usize {
            return Err(at!(Error::InputTooLarge {
                len: n,
                max: u32::MAX as usize,
            }));
        }

        // Single-pass histogram.
        let mut hist = [0u32; 256];
        for &b in src {
            hist[usize::from(b)] += 1;
        }
        let mut active = [0u8; 256];
        let mut n_active = 0usize;
        for (sym, &count) in hist.iter().enumerate() {
            if count > 0 {
                active[n_active] = sym as u8;
                n_active += 1;
            }
        }

        // Single-symbol RLE (always 2 bytes; strictly smaller than raw for n >= 2, ties at n == 1).
        if n_active == 1 {
            if n >= 2 {
                dst[0] = MODE_RLE;
                dst[1] = active[0];
                return Ok(2);
            }
            dst[0] = MODE_RAW;
            dst[1] = src[0];
            return Ok(2);
        }

        if n < MIN_RANS_LEN {
            dst[0] = MODE_RAW;
            dst[1..1 + n].copy_from_slice(src);
            return Ok(1 + n);
        }

        let mut freq = [0u16; 256];
        normalize_12bit(&hist, &active[..n_active], n as u32, &mut freq);

        let mut cdf = [0u16; 256];
        let mut rcp = [0u64; 256];
        let mut cum = 0u16;
        for s in 0..256 {
            let f = freq[s];
            cdf[s] = cum;
            if f != 0 {
                rcp[s] = rcp44(f);
                cum += f;
            }
        }
        debug_assert_eq!(u32::from(cum), PROB_SCALE);

        let header_bytes = if n_active <= MAX_SPARSE_SYMS {
            2 + n_active * 3
        } else {
            1 + DENSE_TABLE_BYTES
        };

        // Worst-case word count before we give up and emit MODE_RAW:
        // if `header_bytes + 16 + words.len() * 2 >= n + 1`, raw bypass is already smaller.
        let max_useful_bytes = n; // strictly < n + 1
        if header_bytes + 16 > max_useful_bytes {
            dst[0] = MODE_RAW;
            dst[1..1 + n].copy_from_slice(src);
            return Ok(1 + n);
        }
        let max_useful_words = (max_useful_bytes - header_bytes - 16) / 2;

        self.words.clear();
        let need_cap = max_useful_words.saturating_add(4);
        if self.words.capacity() < need_cap {
            self.words
                .try_reserve(need_cap - self.words.len())
                .map_err(|_| at!(Error::AllocationFailed))?;
        }

        let mut states = [RANS_L; 4];
        let mut exceeded = false;
        for (i, &sym) in src.iter().enumerate().rev() {
            let s_idx = usize::from(sym);
            let f = u32::from(freq[s_idx]);
            let c = u32::from(cdf[s_idx]);
            let lane = i & 3;
            let mut st = states[lane];
            if st >= (f << 20) {
                if self.words.len() >= max_useful_words {
                    exceeded = true;
                    break;
                }
                self.words.push(st as u16);
                st >>= 16;
            }
            let q = ((u128::from(st) * u128::from(rcp[s_idx])) >> 44) as u32;
            let r = st - q * f;
            states[lane] = (q << PROB_BITS) + r + c;
        }

        let wire_len = header_bytes + 16 + self.words.len() * 2;
        if exceeded || wire_len > n {
            dst[0] = MODE_RAW;
            dst[1..1 + n].copy_from_slice(src);
            return Ok(1 + n);
        }

        let mut pos;
        if n_active <= MAX_SPARSE_SYMS {
            dst[0] = MODE_SPARSE;
            dst[1] = (n_active - 1) as u8;
            pos = 2;
            for &sym in &active[..n_active] {
                let f = freq[usize::from(sym)].to_le_bytes();
                dst[pos] = sym;
                dst[pos + 1] = f[0];
                dst[pos + 2] = f[1];
                pos += 3;
            }
        } else {
            dst[0] = MODE_DENSE;
            pos = 1;
            for pair in 0..128 {
                let f0 = freq[pair * 2];
                let f1 = freq[pair * 2 + 1];
                dst[pos] = f0 as u8;
                dst[pos + 1] = ((f0 >> 8) as u8) | (((f1 & 0x0F) as u8) << 4);
                dst[pos + 2] = (f1 >> 4) as u8;
                pos += 3;
            }
        }

        for st in states {
            dst[pos..pos + 4].copy_from_slice(&st.to_le_bytes());
            pos += 4;
        }
        for &w in self.words.iter().rev() {
            dst[pos..pos + 2].copy_from_slice(&w.to_le_bytes());
            pos += 2;
        }
        debug_assert_eq!(pos, wire_len);
        Ok(pos)
    }

    /// Encodes a single raw rANS chunk into a newly allocated `Vec<u8>`.
    pub fn encode_chunk_to_vec(&mut self, src: &[u8]) -> Result<Vec<u8>> {
        let max_len = max_encoded_chunk_len(src.len()).ok_or_else(|| {
            at!(Error::InputTooLarge {
                len: src.len(),
                max: usize::MAX - 1,
            })
        })?;
        let mut out = Vec::new();
        out.try_reserve_exact(max_len)
            .map_err(|_| at!(Error::AllocationFailed))?;
        out.resize(max_len, 0);
        let written = self.encode_chunk_into(src, &mut out)?;
        out.truncate(written);
        Ok(out)
    }

    /// Encodes `src` into a framed `mlz::ext::rans` stream in `dst`, returning exact bytes written.
    pub fn encode_into(
        &mut self,
        src: &[u8],
        dst: &mut [u8],
        pulse: Option<&dyn Pulse>,
    ) -> Result<usize> {
        let chunk_size = self.config.validate()?;
        if let Some(p) = pulse {
            p.check().map_err(|r| at!(Error::Stopped(r)))?;
        }
        let max_len = max_encoded_len(src.len(), chunk_size).ok_or_else(|| {
            at!(Error::InputTooLarge {
                len: src.len(),
                max: usize::MAX,
            })
        })?;
        if dst.len() < max_len {
            return Err(at!(Error::InsufficientSpace {
                needed: max_len,
                available: dst.len(),
            }));
        }
        dst[0] = FRAME_MAGIC;
        dst[1] = FRAME_VERSION;
        let mut pos = 2usize;
        pos += put_uvarint_slice(&mut dst[pos..], src.len() as u64).unwrap();
        if src.is_empty() {
            return Ok(pos);
        }
        pos += put_uvarint_slice(&mut dst[pos..], chunk_size as u64).unwrap();

        let scratch_need = chunk_size + 1;
        if self.chunk_scratch.len() < scratch_need {
            self.chunk_scratch
                .try_reserve_exact(scratch_need - self.chunk_scratch.len())
                .map_err(|_| at!(Error::AllocationFailed))?;
            self.chunk_scratch.resize(scratch_need, 0);
        }

        for chunk in src.chunks(chunk_size) {
            if let Some(p) = pulse {
                p.check().map_err(|r| at!(Error::Stopped(r)))?;
            }
            // Temporarily detach `chunk_scratch` so `encode_chunk_into` can borrow `&mut self`.
            let mut scratch = core::mem::take(&mut self.chunk_scratch);
            let res = self.encode_chunk_into(chunk, &mut scratch[..chunk.len() + 1]);
            let wire_len = match res {
                Ok(n) => n,
                Err(e) => {
                    self.chunk_scratch = scratch;
                    return Err(e);
                }
            };
            pos += put_uvarint_slice(&mut dst[pos..], wire_len as u64).unwrap();
            dst[pos..pos + wire_len].copy_from_slice(&scratch[..wire_len]);
            self.chunk_scratch = scratch;
            pos += wire_len;
        }
        Ok(pos)
    }

    /// Encodes `src` into a newly allocated framed `mlz::ext::rans` `Vec<u8>`.
    pub fn encode_to_vec(&mut self, src: &[u8], pulse: Option<&dyn Pulse>) -> Result<Vec<u8>> {
        let chunk_size = self.config.validate()?;
        if let Some(p) = pulse {
            p.check().map_err(|r| at!(Error::Stopped(r)))?;
        }
        if src.is_empty() {
            let mut out = Vec::new();
            out.try_reserve_exact(3)
                .map_err(|_| at!(Error::AllocationFailed))?;
            out.extend_from_slice(&[FRAME_MAGIC, FRAME_VERSION, 0]);
            return Ok(out);
        }

        let scratch_need = chunk_size + 1;
        if self.chunk_scratch.len() < scratch_need {
            self.chunk_scratch
                .try_reserve_exact(scratch_need - self.chunk_scratch.len())
                .map_err(|_| at!(Error::AllocationFailed))?;
            self.chunk_scratch.resize(scratch_need, 0);
        }

        let mut out = Vec::new();
        // Reserve a modest initial estimate (25% of input + framing overhead) without over-allocating.
        let initial_cap = (src.len() / 4).saturating_add(64);
        out.try_reserve(initial_cap)
            .map_err(|_| at!(Error::AllocationFailed))?;
        out.push(FRAME_MAGIC);
        out.push(FRAME_VERSION);
        put_uvarint_vec(&mut out, src.len() as u64);
        put_uvarint_vec(&mut out, chunk_size as u64);

        for chunk in src.chunks(chunk_size) {
            if let Some(p) = pulse {
                p.check().map_err(|r| at!(Error::Stopped(r)))?;
            }
            let mut scratch = core::mem::take(&mut self.chunk_scratch);
            let res = self.encode_chunk_into(chunk, &mut scratch[..chunk.len() + 1]);
            let wire_len = match res {
                Ok(n) => n,
                Err(e) => {
                    self.chunk_scratch = scratch;
                    return Err(e);
                }
            };
            if out.try_reserve(wire_len + 10).is_err() {
                self.chunk_scratch = scratch;
                return Err(at!(Error::AllocationFailed));
            }
            put_uvarint_vec(&mut out, wire_len as u64);
            out.extend_from_slice(&scratch[..wire_len]);
            self.chunk_scratch = scratch;
        }
        Ok(out)
    }
}

/// One-shot framed `mlz::ext::rans` compression with default [`Config`].
///
/// For repeated calls, prefer reusing an [`Encoder`] to avoid reallocating scratch buffers.
#[inline]
pub fn compress(src: &[u8]) -> Result<Vec<u8>> {
    Encoder::new().encode_to_vec(src, None)
}
