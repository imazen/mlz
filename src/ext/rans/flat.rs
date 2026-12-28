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

//! Ultra-compact 4-stream 12-bit-precision 16-bit-renormalization order-0 byte rANS (`FlatRans16`).
//!
//! Designed for tiny scalar WASM codegen (~2.5 KiB) with near-Shannon order-0 compression
//! ratio, fallible heap allocation, cooperative `how-far::Pulse` cancellation, and zero
//! panics on malformed or truncated inputs.

use alloc::boxed::Box;
use alloc::vec::Vec;
use how_far::Pulse;
use whereat::at;

use crate::error::{CoreResult, DecodeOutcome, Error, Limits, Result};
use crate::varint::get_uvarint;

const PROB_BITS: u32 = 12;
const SCALE: usize = 1 << PROB_BITS; // 4096
const SCALE_MASK: u32 = (SCALE as u32) - 1;
const RANS_L: u32 = 1 << 16;
const STREAMS: usize = 4;
const CANCEL_STEP: usize = 65_536;

const MODE_RAW: u8 = 0;
const MODE_CONST: u8 = 1;
const MODE_RANS: u8 = 2;

/// Reusable 4-stream order-0 byte rANS encoder & decoder.
///
/// Retains its 16 KiB flat decode table (`Box<[u32; 4096]>`) across decode calls for zero
/// steady-state allocation when decoding into a caller buffer.
#[derive(Default)]
pub struct FlatRans16 {
    lut: Option<Box<[u32; SCALE]>>,
    limits: Limits,
}

impl core::fmt::Debug for FlatRans16 {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("FlatRans16")
            .field("limits", &self.limits)
            .finish_non_exhaustive()
    }
}

impl FlatRans16 {
    /// Creates a new `FlatRans16` codec without allocating.
    #[inline]
    pub const fn new() -> Self {
        Self {
            lut: None,
            limits: Limits::new(),
        }
    }

    /// Configures resource and compression-bomb [`Limits`] for framed decoding.
    #[inline]
    pub const fn with_limits(mut self, limits: Limits) -> Self {
        self.limits = limits;
        self
    }

    /// Encodes `src` into a compact self-contained block (mode byte + payload; caller tracks
    /// uncompressed length, e.g. via [`Self::encode_framed`] or an outer envelope).
    pub fn encode_block(&self, src: &[u8], pulse: Option<&dyn Pulse>) -> Result<Vec<u8>> {
        if let Some(p) = pulse {
            p.check().map_err(|r| at!(Error::Stopped(r)))?;
        }
        if src.len() <= 1 {
            let mut out = Vec::new();
            out.try_reserve_exact(src.len() + 1)
                .map_err(|_| at!(Error::AllocationFailed))?;
            out.push(MODE_RAW);
            out.extend_from_slice(src);
            return Ok(out);
        }

        let mut counts = [0u64; 256];
        for (idx, &b) in src.iter().enumerate() {
            if let Some(p) = pulse
                && (idx & (CANCEL_STEP - 1)) == 0
            {
                p.check().map_err(|r| at!(Error::Stopped(r)))?;
            }
            counts[usize::from(b)] += 1;
        }
        let n_sym = counts.iter().filter(|&&c| c > 0).count();
        if n_sym == 1 {
            let sym = counts.iter().position(|&c| c > 0).unwrap() as u8;
            let mut out = Vec::new();
            out.try_reserve_exact(2)
                .map_err(|_| at!(Error::AllocationFailed))?;
            out.push(MODE_CONST);
            out.push(sym);
            return Ok(out);
        }

        let freqs = normalize_freqs(&counts);
        let mut cum = [0u16; 256];
        let mut acc = 0u32;
        for s in 0..256 {
            cum[s] = acc as u16;
            acc += u32::from(freqs[s]);
        }

        let mut states = [RANS_L; STREAMS];
        let mut words: Vec<u16> = Vec::new();
        words
            .try_reserve(src.len() / 2 + 16)
            .map_err(|_| at!(Error::AllocationFailed))?;

        for i in (0..src.len()).rev() {
            if let Some(p) = pulse
                && (i & (CANCEL_STEP - 1)) == 0
            {
                p.check().map_err(|r| at!(Error::Stopped(r)))?;
            }
            let lane = i & 3;
            let s = usize::from(src[i]);
            let f = u32::from(freqs[s]);
            let c = u32::from(cum[s]);
            let x_max = (u64::from(RANS_L >> PROB_BITS) << 16) * u64::from(f);
            let mut x = states[lane];
            if u64::from(x) >= x_max {
                words
                    .try_reserve(1)
                    .map_err(|_| at!(Error::AllocationFailed))?;
                words.push((x & 0xFFFF) as u16);
                x >>= 16;
            }
            states[lane] = ((x / f) << PROB_BITS) + (x % f) + c;
        }

        let hdr_len = 2 + 3 * n_sym;
        let total = hdr_len + 16 + words.len() * 2;
        if total > src.len() {
            let mut out = Vec::new();
            out.try_reserve_exact(src.len() + 1)
                .map_err(|_| at!(Error::AllocationFailed))?;
            out.push(MODE_RAW);
            out.extend_from_slice(src);
            return Ok(out);
        }

        let mut out = Vec::new();
        out.try_reserve_exact(total)
            .map_err(|_| at!(Error::AllocationFailed))?;
        out.push(MODE_RANS);
        out.push((n_sym - 1) as u8);
        for (s, &f) in freqs.iter().enumerate() {
            if f > 0 {
                out.push(s as u8);
                out.extend_from_slice(&f.to_le_bytes());
            }
        }
        for &st in &states {
            out.extend_from_slice(&st.to_le_bytes());
        }
        for &w in words.iter().rev() {
            out.extend_from_slice(&w.to_le_bytes());
        }
        Ok(out)
    }

    /// Decodes a `FlatRans16` block `src` into exact-sized `dst`.
    pub fn decode_block_into(
        &mut self,
        src: &[u8],
        dst: &mut [u8],
        pulse: Option<&dyn Pulse>,
    ) -> Result<DecodeOutcome> {
        self.decode_block_raw(src, dst, pulse).map_err(|e| at!(e))?;
        Ok(DecodeOutcome::new(src.len(), dst.len()))
    }

    /// Encodes `src` with a leading `uvarint(src.len())` length prefix.
    pub fn encode_framed(&self, src: &[u8], pulse: Option<&dyn Pulse>) -> Result<Vec<u8>> {
        let body = self.encode_block(src, pulse)?;
        let mut out = Vec::new();
        out.try_reserve_exact(10 + body.len())
            .map_err(|_| at!(Error::AllocationFailed))?;
        let mut v = src.len() as u64;
        while v >= 0x80 {
            out.push((v as u8) | 0x80);
            v >>= 7;
        }
        out.push(v as u8);
        out.extend_from_slice(&body);
        Ok(out)
    }

    /// Decodes a framed `FlatRans16` buffer (leading `uvarint(decoded_len)`) enforcing [`Limits`]
    /// before allocating the output buffer.
    pub fn decode_framed(&mut self, src: &[u8], pulse: Option<&dyn Pulse>) -> Result<Vec<u8>> {
        let (dlen_u64, n) = get_uvarint(src).ok_or_else(|| at!(Error::InvalidHeader))?;
        let dlen = usize::try_from(dlen_u64).map_err(|_| {
            at!(Error::OutputLimitExceeded {
                declared: dlen_u64,
                limit: self.limits.max_output_size().unwrap_or(usize::MAX as u64),
            })
        })?;
        self.limits
            .check_stream_output(src.len(), dlen_u64)
            .map_err(|e| at!(e))?;
        let mut out = bytemuck::allocation::try_zeroed_vec::<u8>(dlen)
            .map_err(|_| at!(Error::AllocationFailed))?;
        self.decode_block_raw(&src[n..], &mut out, pulse)
            .map_err(|e| at!(e))?;
        Ok(out)
    }

    fn decode_block_raw(
        &mut self,
        src: &[u8],
        dst: &mut [u8],
        pulse: Option<&dyn Pulse>,
    ) -> CoreResult<()> {
        if let Some(p) = pulse {
            p.check()?;
        }
        let (&mode, rest) = src
            .split_first()
            .ok_or(Error::CorruptData("empty rans16"))?;
        match mode {
            MODE_RAW => {
                if rest.len() != dst.len() {
                    return Err(Error::CorruptData("rans16 raw length mismatch"));
                }
                dst.copy_from_slice(rest);
                Ok(())
            }
            MODE_CONST => {
                if rest.len() != 1 {
                    return Err(Error::CorruptData("rans16 invalid const payload"));
                }
                dst.fill(rest[0]);
                Ok(())
            }
            MODE_RANS => {
                if rest.is_empty() {
                    return Err(Error::CorruptData("rans16 truncated header"));
                }
                let n_sym = usize::from(rest[0]) + 1;
                let mut pos = 1usize;
                if pos + 3 * n_sym + 16 > rest.len() {
                    return Err(Error::CorruptData("rans16 truncated symbol table"));
                }
                let mut freqs = [0u16; 256];
                let mut seen = [false; 256];
                for _ in 0..n_sym {
                    let s = usize::from(rest[pos]);
                    let f = u16::from_le_bytes([rest[pos + 1], rest[pos + 2]]);
                    if seen[s] || f == 0 {
                        return Err(Error::CorruptData("rans16 duplicate or zero frequency"));
                    }
                    seen[s] = true;
                    freqs[s] = f;
                    pos += 3;
                }

                let lut = match self.lut.as_deref_mut() {
                    Some(l) => l,
                    None => {
                        let b = bytemuck::allocation::try_zeroed_box::<[u32; SCALE]>()
                            .map_err(|_| Error::AllocationFailed)?;
                        self.lut = Some(b);
                        self.lut.as_deref_mut().unwrap()
                    }
                };

                let mut cum = 0usize;
                for (s, &f) in freqs.iter().enumerate() {
                    let fu = usize::from(f);
                    if fu == 0 {
                        continue;
                    }
                    if cum + fu > SCALE {
                        return Err(Error::CorruptData("rans16 frequency sum overflow"));
                    }
                    let base = (s as u32) | ((fu as u32) << 8);
                    for j in 0..fu {
                        lut[cum + j] = base | ((j as u32) << 20);
                    }
                    cum += fu;
                }
                if cum != SCALE {
                    return Err(Error::CorruptData("rans16 frequency sum != 4096"));
                }

                let mut states = [0u32; STREAMS];
                for st in &mut states {
                    let x = u32::from_le_bytes(rest[pos..pos + 4].try_into().unwrap());
                    if x < RANS_L {
                        return Err(Error::CorruptData("rans16 invalid initial state"));
                    }
                    *st = x;
                    pos += 4;
                }
                let stream = &rest[pos..];
                if !stream.len().is_multiple_of(2) {
                    return Err(Error::CorruptData("rans16 odd stream length"));
                }
                let mut sp = 0usize;
                let n4 = dst.len() & !3;
                let mut i = 0usize;
                while i < n4 {
                    if let Some(p) = pulse
                        && (i & (CANCEL_STEP - 1)) == 0
                    {
                        p.check()?;
                    }
                    for lane in 0..STREAMS {
                        let x = states[lane];
                        let e = lut[(x & SCALE_MASK) as usize];
                        let sym = (e & 0xFF) as u8;
                        let freq = (e >> 8) & 0xFFF;
                        let bias = e >> 20;
                        let mut nx = freq * (x >> PROB_BITS) + bias;
                        if nx < RANS_L {
                            if sp + 2 > stream.len() {
                                return Err(Error::CorruptData("rans16 truncated word stream"));
                            }
                            let w = u16::from_le_bytes([stream[sp], stream[sp + 1]]);
                            sp += 2;
                            nx = (nx << 16) | u32::from(w);
                        }
                        states[lane] = nx;
                        dst[i + lane] = sym;
                    }
                    i += 4;
                }
                for lane in 0..(dst.len() - n4) {
                    let x = states[lane];
                    let e = lut[(x & SCALE_MASK) as usize];
                    let sym = (e & 0xFF) as u8;
                    let freq = (e >> 8) & 0xFFF;
                    let bias = e >> 20;
                    let mut nx = freq * (x >> PROB_BITS) + bias;
                    if nx < RANS_L {
                        if sp + 2 > stream.len() {
                            return Err(Error::CorruptData("rans16 truncated word stream"));
                        }
                        let w = u16::from_le_bytes([stream[sp], stream[sp + 1]]);
                        sp += 2;
                        nx = (nx << 16) | u32::from(w);
                    }
                    states[lane] = nx;
                    dst[n4 + lane] = sym;
                }
                if sp != stream.len() || states != [RANS_L; STREAMS] {
                    return Err(Error::CorruptData(
                        "rans16 trailing data or bad final state",
                    ));
                }
                Ok(())
            }
            _ => Err(Error::CorruptData("rans16 unknown mode")),
        }
    }
}

/// Pure integer frequency normalization summing to `SCALE = 4096` (no floating-point `std` math
/// needed, deterministic across all targets!).
fn normalize_freqs(counts: &[u64; 256]) -> [u16; 256] {
    let mut freqs = [0u16; 256];
    let total: u64 = counts.iter().sum();
    if total == 0 {
        return freqs;
    }
    let mut active = [0u8; 256];
    let mut n_active = 0usize;
    for (s, &c) in counts.iter().enumerate() {
        if c > 0 {
            active[n_active] = s as u8;
            n_active += 1;
        }
    }
    if n_active == 1 {
        freqs[usize::from(active[0])] = SCALE as u16;
        return freqs;
    }

    let mut sum = 0u32;
    let mut rem = [0u64; 256];
    for &s_u8 in &active[..n_active] {
        let s = usize::from(s_u8);
        let num = u128::from(counts[s]) * (SCALE as u128);
        let q = (num / u128::from(total)) as u32;
        let r = (num % u128::from(total)) as u64;
        let f = q.max(1);
        freqs[s] = f as u16;
        sum += f;
        // If clamped up from 0 -> 1, zero its remainder so it won't get extra bumps before true remainders.
        rem[s] = if q == 0 { 0 } else { r };
    }

    let target = SCALE as u32;
    if sum < target {
        let mut need = (target - sum) as usize;
        // Sort active indices by descending remainder, tie-breaking by symbol index.
        let act = &mut active[..n_active];
        act.sort_unstable_by(|&a, &b| {
            rem[usize::from(b)]
                .cmp(&rem[usize::from(a)])
                .then_with(|| a.cmp(&b))
        });
        let mut idx = 0usize;
        while need > 0 {
            let s = usize::from(act[idx % n_active]);
            if usize::from(freqs[s]) < SCALE - 1 {
                freqs[s] += 1;
                need -= 1;
            }
            idx += 1;
        }
    } else if sum > target {
        let mut excess = (sum - target) as usize;
        let act = &mut active[..n_active];
        act.sort_unstable_by(|&a, &b| {
            freqs[usize::from(b)]
                .cmp(&freqs[usize::from(a)])
                .then_with(|| a.cmp(&b))
        });
        let mut idx = 0usize;
        while excess > 0 {
            let s = usize::from(act[idx % n_active]);
            if freqs[s] > 1 {
                freqs[s] -= 1;
                excess -= 1;
            }
            idx += 1;
        }
    }
    freqs
}
