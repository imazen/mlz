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

//! 16-lane interleaved SIMD rANS engine (`#![forbid(unsafe_code)]`, pure `archmage`).
//!
//! Uses 10-bit probability precision (`M = 1024`) with unified 32-bit packed decode LUT entries:
//! - bits `0..=9`:   `freq - 1` (`0..=1023`)
//! - bits `10..=19`: `bias` (`slot - cum[sym]`, `0..=1023`)
//! - bits `20..=27`: `sym` (`0..=255`)
//!
//! Supports both order-0 byte streams and 1D multi-context (`1..=16` contexts) streams,
//! dispatching 16-lane decode across AVX-512 (`X64V4Token`), AVX2 (`X64V3Token`),
//! NEON (`NeonToken`), WASM128 (`Wasm128Token`), and portable scalar.

use alloc::boxed::Box;
use alloc::vec::Vec;
use how_far::Pulse;
use whereat::at;

use crate::error::{CoreResult, DecodeOutcome, Error, Limits, Result};
use crate::varint::get_uvarint;

/// Number of interleaved rANS lanes.
const NL: usize = 16;
/// Log2 probability scale (`M = 1024`).
const LOG_M: u32 = 10;
const SCALE: usize = 1 << LOG_M; // 1024
const SCALE_MASK: u32 = (SCALE as u32) - 1;
const RANS_L: u32 = 1 << 16;
const CANCEL_STEP: usize = 65_536;

/// Maximum number of contexts supported by [`SimdRans16::encode_nctx`] / [`SimdRans16::decode_nctx_into`].
pub const MAX_CONTEXTS: usize = 16;

const MODE_RAW: u8 = 0;
const MODE_CONST: u8 = 1;
const MODE_SIMD_RANS: u8 = 2;

#[inline(always)]
const fn pack_entry(freq: u32, bias: u32, sym: u32) -> u32 {
    (freq - 1) | (bias << 10) | (sym << 20)
}

#[derive(Clone, Copy, Default)]
struct EncSymbol {
    freq: u32,
    cum: u32,
    recip: u64,
}

impl EncSymbol {
    #[inline(always)]
    const fn new(freq: u32, cum: u32) -> Self {
        let recip = if freq <= 1 {
            0
        } else {
            (u64::MAX / freq as u64) + 1
        };
        Self { freq, cum, recip }
    }

    #[inline(always)]
    const fn div(self, x: u32) -> u32 {
        if self.freq == 1 {
            x
        } else {
            ((x as u128 * self.recip as u128) >> 64) as u32
        }
    }
}

/// Zero-padded 16-bit renormalization word stream allowing branchless 32-byte SIMD refills.
struct Words<'a> {
    body: &'a [u8],
    len: usize,
    tail_start: usize,
    tail: [u8; 128],
}

impl<'a> Words<'a> {
    fn from_body(body: &'a [u8]) -> CoreResult<Self> {
        if !body.len().is_multiple_of(2) {
            return Err(Error::CorruptData("simd rans odd word stream"));
        }
        let len = body.len() / 2;
        let tail_start = len.saturating_sub(16);
        let mut tail = [0u8; 128];
        tail[..2 * (len - tail_start)].copy_from_slice(&body[2 * tail_start..]);
        Ok(Self {
            body,
            len,
            tail_start,
            tail,
        })
    }

    #[inline(always)]
    fn chunk(&self, wp: usize) -> &[u8; 32] {
        if let Some(off) = wp.checked_mul(2)
            && let Some(c) = self.body.get(off..).and_then(|s| s.first_chunk::<32>())
        {
            return c;
        }
        self.chunk_tail(wp)
    }

    #[cold]
    #[inline(never)]
    fn chunk_tail(&self, wp: usize) -> &[u8; 32] {
        let o = wp.saturating_sub(self.tail_start).min(48);
        self.tail[2 * o..2 * o + 32].try_into().unwrap()
    }

    #[inline(always)]
    fn word(&self, wp: usize) -> u16 {
        let c = self.chunk(wp);
        u16::from_le_bytes([c[0], c[1]])
    }
}

/// Reusable 16-lane interleaved SIMD rANS encoder and decoder.
///
/// Supports both single-context order-0 coding and 1D multi-context (`1..=16` contexts) coding.
/// Retains its decode LUT buffer across calls for zero steady-state heap allocations.
#[derive(Default)]
pub struct SimdRans16 {
    order0_lut: Option<Box<[u32; SCALE]>>,
    nctx_lut: Vec<u32>,
    limits: Limits,
}

impl core::fmt::Debug for SimdRans16 {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("SimdRans16")
            .field("limits", &self.limits)
            .finish_non_exhaustive()
    }
}

impl SimdRans16 {
    /// Creates a new `SimdRans16` codec without allocating.
    #[inline]
    pub const fn new() -> Self {
        Self {
            order0_lut: None,
            nctx_lut: Vec::new(),
            limits: Limits::new(),
        }
    }

    /// Configures resource and compression-bomb [`Limits`] for framed decoding.
    #[inline]
    pub const fn with_limits(mut self, limits: Limits) -> Self {
        self.limits = limits;
        self
    }

    /// Encodes `src` using 16-lane interleaved order-0 rANS (mode byte + payload).
    pub fn encode_block(&self, src: &[u8], pulse: Option<&dyn Pulse>) -> Result<Vec<u8>> {
        if let Some(p) = pulse {
            p.check().map_err(|r| at!(Error::Stopped(r)))?;
        }
        if src.is_empty() {
            let mut out = Vec::new();
            out.try_reserve_exact(1)
                .map_err(|_| at!(Error::AllocationFailed))?;
            out.push(MODE_RAW);
            return Ok(out);
        }
        let mut counts = [0u64; 256];
        for (i, &b) in src.iter().enumerate() {
            if let Some(p) = pulse
                && (i & (CANCEL_STEP - 1)) == 0
            {
                p.check().map_err(|r| at!(Error::Stopped(r)))?;
            }
            counts[usize::from(b)] += 1;
        }
        let n_sym = counts.iter().filter(|&&c| c > 0).count();
        if n_sym == 1 {
            let sym = counts.iter().position(|&c| c > 0).unwrap() as u8;
            if 2 < src.len() + 1 {
                let mut out = Vec::new();
                out.try_reserve_exact(2)
                    .map_err(|_| at!(Error::AllocationFailed))?;
                out.push(MODE_CONST);
                out.push(sym);
                return Ok(out);
            }
        }

        let freqs = normalize_freqs_1024(&counts);
        let mut syms = [EncSymbol::default(); 256];
        let mut cum = 0u32;
        for s in 0..256 {
            let f = u32::from(freqs[s]);
            if f > 0 {
                syms[s] = EncSymbol::new(f, cum);
                cum += f;
            }
        }

        // Encode in strict reverse of decode order:
        // Decode processes full 16-byte groups forward (lane 0..16), then tail lanes 0..rem.
        // Within each 16-byte step, refill pulls words in lane 0..16 order, so encode pushes
        // lane 15 down to 0 so reversing `words` restores exact lane 0..16 order!
        let mut states = [RANS_L; NL];
        let mut words: Vec<u16> = Vec::new();
        words
            .try_reserve(src.len() / 2 + 32)
            .map_err(|_| at!(Error::AllocationFailed))?;

        let n16 = src.len() & !15;
        let rem = src.len() - n16;
        for lane in (0..rem).rev() {
            let sym = syms[usize::from(src[n16 + lane])];
            enc_push(&mut states[lane], sym, &mut words)?;
        }
        let mut off = n16;
        while off > 0 {
            if let Some(p) = pulse
                && (off & (CANCEL_STEP - 1)) == 0
            {
                p.check().map_err(|r| at!(Error::Stopped(r)))?;
            }
            off -= NL;
            for lane in (0..NL).rev() {
                let sym = syms[usize::from(src[off + lane])];
                enc_push(&mut states[lane], sym, &mut words)?;
            }
        }

        let hdr_len = 2 + 3 * n_sym;
        let total = hdr_len + 4 * NL + words.len() * 2;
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
        out.push(MODE_SIMD_RANS);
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

    /// Decodes a 16-lane order-0 `SimdRans16` block into exact-sized `dst`.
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

    /// Decodes a framed `SimdRans16` buffer enforcing [`Limits`] before allocating output.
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

    /// Encodes `src` using `n_ctx` (`1..=16`) independent probability tables selected per byte by
    /// `ctx_ids[i] < n_ctx` (caller supplies the identical `ctx_ids` on decode).
    pub fn encode_nctx(
        &self,
        src: &[u8],
        ctx_ids: &[u8],
        n_ctx: usize,
        pulse: Option<&dyn Pulse>,
    ) -> Result<Vec<u8>> {
        if n_ctx == 0 || n_ctx > MAX_CONTEXTS {
            return Err(at!(Error::InvalidConfig("n_ctx must be in 1..=16")));
        }
        if ctx_ids.len() != src.len() {
            return Err(at!(Error::InvalidConfig(
                "ctx_ids length must match src length"
            )));
        }
        if let Some(p) = pulse {
            p.check().map_err(|r| at!(Error::Stopped(r)))?;
        }
        if src.is_empty() {
            let mut out = Vec::new();
            out.try_reserve_exact(1)
                .map_err(|_| at!(Error::AllocationFailed))?;
            out.push(MODE_RAW);
            return Ok(out);
        }

        let mut counts = alloc::vec![[0u64; 256]; n_ctx];
        for (i, (&b, &c)) in src.iter().zip(ctx_ids.iter()).enumerate() {
            if let Some(p) = pulse
                && (i & (CANCEL_STEP - 1)) == 0
            {
                p.check().map_err(|r| at!(Error::Stopped(r)))?;
            }
            let ci = usize::from(c);
            if ci >= n_ctx {
                return Err(at!(Error::InvalidConfig("ctx_id out of range")));
            }
            counts[ci][usize::from(b)] += 1;
        }

        let mut freqs = alloc::vec![[0u16; 256]; n_ctx];
        let mut syms = alloc::vec![[EncSymbol::default(); 256]; n_ctx];
        let mut hdr_bytes = 2usize; // mode + (n_ctx - 1)
        for c in 0..n_ctx {
            if counts[c].iter().all(|&x| x == 0) {
                // Unused context: store uniform single dummy symbol 0 with freq 1024.
                freqs[c][0] = SCALE as u16;
                syms[c][0] = EncSymbol::new(SCALE as u32, 0);
                hdr_bytes += 1 + 3;
            } else {
                freqs[c] = normalize_freqs_1024(&counts[c]);
                let mut cum = 0u32;
                let mut n_sym = 0usize;
                for s in 0..256 {
                    let f = u32::from(freqs[c][s]);
                    if f > 0 {
                        syms[c][s] = EncSymbol::new(f, cum);
                        cum += f;
                        n_sym += 1;
                    }
                }
                hdr_bytes += 1 + 3 * n_sym;
            }
        }

        let mut states = [RANS_L; NL];
        let mut words: Vec<u16> = Vec::new();
        words
            .try_reserve(src.len() / 2 + 32)
            .map_err(|_| at!(Error::AllocationFailed))?;

        let n16 = src.len() & !15;
        let rem = src.len() - n16;
        for lane in (0..rem).rev() {
            let idx = n16 + lane;
            let sym = syms[usize::from(ctx_ids[idx])][usize::from(src[idx])];
            enc_push(&mut states[lane], sym, &mut words)?;
        }
        let mut off = n16;
        while off > 0 {
            if let Some(p) = pulse
                && (off & (CANCEL_STEP - 1)) == 0
            {
                p.check().map_err(|r| at!(Error::Stopped(r)))?;
            }
            off -= NL;
            for lane in (0..NL).rev() {
                let idx = off + lane;
                let sym = syms[usize::from(ctx_ids[idx])][usize::from(src[idx])];
                enc_push(&mut states[lane], sym, &mut words)?;
            }
        }

        let total = hdr_bytes + 4 * NL + words.len() * 2;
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
        out.push(MODE_SIMD_RANS);
        out.push((n_ctx - 1) as u8);
        for freq_row in freqs.iter().take(n_ctx) {
            let n_sym = freq_row.iter().filter(|&&f| f > 0).count();
            out.push((n_sym - 1) as u8);
            for (s, &f) in freq_row.iter().enumerate() {
                if f > 0 {
                    out.push(s as u8);
                    out.extend_from_slice(&f.to_le_bytes());
                }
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

    /// Decodes a 1D multi-context `SimdRans16` block encoded by [`Self::encode_nctx`].
    pub fn decode_nctx_into(
        &mut self,
        src: &[u8],
        ctx_ids: &[u8],
        dst: &mut [u8],
        pulse: Option<&dyn Pulse>,
    ) -> Result<DecodeOutcome> {
        if ctx_ids.len() != dst.len() {
            return Err(at!(Error::InvalidConfig(
                "ctx_ids length must match dst length"
            )));
        }
        self.decode_nctx_raw(src, ctx_ids, dst, pulse)
            .map_err(|e| at!(e))?;
        Ok(DecodeOutcome::new(src.len(), dst.len()))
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
            .ok_or(Error::CorruptData("empty simd rans"))?;
        match mode {
            MODE_RAW => {
                if rest.len() != dst.len() {
                    return Err(Error::CorruptData("simd rans raw len mismatch"));
                }
                dst.copy_from_slice(rest);
                Ok(())
            }
            MODE_CONST => {
                if rest.len() != 1 {
                    return Err(Error::CorruptData("simd rans bad const payload"));
                }
                dst.fill(rest[0]);
                Ok(())
            }
            MODE_SIMD_RANS => {
                let lut = match self.order0_lut.as_deref_mut() {
                    Some(l) => l,
                    None => {
                        let b = bytemuck::allocation::try_zeroed_box::<[u32; SCALE]>()
                            .map_err(|_| Error::AllocationFailed)?;
                        self.order0_lut = Some(b);
                        self.order0_lut.as_deref_mut().unwrap()
                    }
                };
                let (mut states, body) = parse_single_table_and_states(rest, lut)?;
                let words = Words::from_body(body)?;
                let mut wp = 0usize;
                let n16 = dst.len() & !15;
                if n16 > 0 {
                    decode_order0_16(lut, &mut states, &words, &mut wp, &mut dst[..n16], pulse)?;
                }
                for (lane, out) in dst[n16..].iter_mut().enumerate() {
                    let x = states[lane];
                    let e = lut[(x & SCALE_MASK) as usize];
                    let f = (e & 1023) + 1;
                    let bias = (e >> 10) & 1023;
                    *out = ((e >> 20) & 255) as u8;
                    let mut nx = f * (x >> LOG_M) + bias;
                    if nx < RANS_L {
                        nx = (nx << 16) | u32::from(words.word(wp));
                        wp += 1;
                    }
                    states[lane] = nx;
                }
                if wp != words.len || states != [RANS_L; NL] {
                    return Err(Error::CorruptData(
                        "simd rans stream overrun or bad final state",
                    ));
                }
                Ok(())
            }
            _ => Err(Error::CorruptData("simd rans unknown mode")),
        }
    }

    fn decode_nctx_raw(
        &mut self,
        src: &[u8],
        ctx_ids: &[u8],
        dst: &mut [u8],
        pulse: Option<&dyn Pulse>,
    ) -> CoreResult<()> {
        if let Some(p) = pulse {
            p.check()?;
        }
        let (&mode, rest) = src
            .split_first()
            .ok_or(Error::CorruptData("empty simd rans nctx"))?;
        match mode {
            MODE_RAW => {
                if rest.len() != dst.len() {
                    return Err(Error::CorruptData("simd rans nctx raw len mismatch"));
                }
                dst.copy_from_slice(rest);
                Ok(())
            }
            MODE_SIMD_RANS => {
                let (&n_ctx_m1, mut cur) = rest
                    .split_first()
                    .ok_or(Error::CorruptData("simd rans nctx truncated"))?;
                let n_ctx = usize::from(n_ctx_m1) + 1;
                if n_ctx > MAX_CONTEXTS {
                    return Err(Error::CorruptData("simd rans nctx > 16"));
                }
                let need = n_ctx * SCALE;
                if self.nctx_lut.len() < need {
                    self.nctx_lut
                        .try_reserve_exact(need - self.nctx_lut.len())
                        .map_err(|_| Error::AllocationFailed)?;
                    self.nctx_lut.resize(need, 0);
                }
                for c in 0..n_ctx {
                    cur = parse_table_into(cur, &mut self.nctx_lut[c * SCALE..(c + 1) * SCALE])?;
                }
                if cur.len() < 4 * NL {
                    return Err(Error::CorruptData("simd rans nctx truncated states"));
                }
                let mut states = [0u32; NL];
                for (l, st) in states.iter_mut().enumerate() {
                    let x = u32::from_le_bytes(cur[4 * l..4 * l + 4].try_into().unwrap());
                    if x < RANS_L {
                        return Err(Error::CorruptData("simd rans nctx invalid initial state"));
                    }
                    *st = x;
                }
                let words = Words::from_body(&cur[4 * NL..])?;
                let mut wp = 0usize;
                let lut = &self.nctx_lut[..need];
                let n16 = dst.len() & !15;
                let mut off = 0usize;
                while off < n16 {
                    if let Some(p) = pulse
                        && (off & (CANCEL_STEP - 1)) == 0
                    {
                        p.check()?;
                    }
                    for lane in 0..NL {
                        let c = usize::from(ctx_ids[off + lane]);
                        if c >= n_ctx {
                            return Err(Error::InvalidConfig("ctx_id out of range"));
                        }
                        let x = states[lane];
                        let e = lut[(c << LOG_M) | (x & SCALE_MASK) as usize];
                        let f = (e & 1023) + 1;
                        let bias = (e >> 10) & 1023;
                        dst[off + lane] = ((e >> 20) & 255) as u8;
                        let mut nx = f * (x >> LOG_M) + bias;
                        if nx < RANS_L {
                            nx = (nx << 16) | u32::from(words.word(wp));
                            wp += 1;
                        }
                        states[lane] = nx;
                    }
                    off += NL;
                }
                for (lane, st) in states.iter_mut().enumerate().take(dst.len() - n16) {
                    let idx = n16 + lane;
                    let c = usize::from(ctx_ids[idx]);
                    if c >= n_ctx {
                        return Err(Error::InvalidConfig("ctx_id out of range"));
                    }
                    let x = *st;
                    let e = lut[(c << LOG_M) | (x & SCALE_MASK) as usize];
                    let f = (e & 1023) + 1;
                    let bias = (e >> 10) & 1023;
                    dst[idx] = ((e >> 20) & 255) as u8;
                    let mut nx = f * (x >> LOG_M) + bias;
                    if nx < RANS_L {
                        nx = (nx << 16) | u32::from(words.word(wp));
                        wp += 1;
                    }
                    *st = nx;
                }
                if wp != words.len || states != [RANS_L; NL] {
                    return Err(Error::CorruptData(
                        "simd rans nctx stream overrun or bad final state",
                    ));
                }
                Ok(())
            }
            _ => Err(Error::CorruptData("simd rans nctx unknown mode")),
        }
    }
}

#[inline(always)]
fn enc_push(x: &mut u32, sym: EncSymbol, words: &mut Vec<u16>) -> Result<()> {
    let x_max = u64::from(sym.freq) << (32 - LOG_M);
    if u64::from(*x) >= x_max {
        words
            .try_reserve(1)
            .map_err(|_| at!(Error::AllocationFailed))?;
        words.push(*x as u16);
        *x >>= 16;
    }
    let q = sym.div(*x);
    *x = (q << LOG_M) + (*x - q * sym.freq) + sym.cum;
    Ok(())
}

fn parse_table_into<'a>(src: &'a [u8], lut: &mut [u32]) -> CoreResult<&'a [u8]> {
    let (&n_sym_m1, rest) = src
        .split_first()
        .ok_or(Error::CorruptData("simd rans truncated symbol count"))?;
    let n_sym = usize::from(n_sym_m1) + 1;
    if rest.len() < 3 * n_sym {
        return Err(Error::CorruptData("simd rans truncated symbol table"));
    }
    let mut freqs = [0u16; 256];
    let mut seen = [false; 256];
    let mut pos = 0usize;
    for _ in 0..n_sym {
        let s = usize::from(rest[pos]);
        let f = u16::from_le_bytes([rest[pos + 1], rest[pos + 2]]);
        if seen[s] || f == 0 {
            return Err(Error::CorruptData("simd rans duplicate or zero freq"));
        }
        seen[s] = true;
        freqs[s] = f;
        pos += 3;
    }
    let mut cum = 0usize;
    for (s, &f) in freqs.iter().enumerate() {
        let fu = usize::from(f);
        if fu == 0 {
            continue;
        }
        if cum + fu > SCALE {
            return Err(Error::CorruptData("simd rans freq sum overflow"));
        }
        for bias in 0..fu {
            lut[cum + bias] = pack_entry(fu as u32, bias as u32, s as u32);
        }
        cum += fu;
    }
    if cum != SCALE {
        return Err(Error::CorruptData("simd rans freq sum != 1024"));
    }
    Ok(&rest[pos..])
}

fn parse_single_table_and_states<'a>(
    src: &'a [u8],
    lut: &mut [u32; SCALE],
) -> CoreResult<([u32; NL], &'a [u8])> {
    let after_tbl = parse_table_into(src, lut)?;
    if after_tbl.len() < 4 * NL {
        return Err(Error::CorruptData("simd rans truncated initial states"));
    }
    let mut states = [0u32; NL];
    for (l, st) in states.iter_mut().enumerate() {
        let x = u32::from_le_bytes(after_tbl[4 * l..4 * l + 4].try_into().unwrap());
        if x < RANS_L {
            return Err(Error::CorruptData("simd rans invalid initial state"));
        }
        *st = x;
    }
    Ok((states, &after_tbl[4 * NL..]))
}

/// Pure integer frequency normalization summing to `SCALE = 1024`.
fn normalize_freqs_1024(counts: &[u64; 256]) -> [u16; 256] {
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
        rem[s] = if q == 0 { 0 } else { r };
    }
    let target = SCALE as u32;
    if sum < target {
        let mut need = (target - sum) as usize;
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

// ============================================================================
// 16-lane Order-0 SIMD Dispatcher (AVX-512 / AVX2 / NEON / WASM128 / Scalar)
// ============================================================================

fn decode_order0_16(
    lut: &[u32; SCALE],
    states: &mut [u32; NL],
    words: &Words<'_>,
    wp: &mut usize,
    dst: &mut [u8],
    pulse: Option<&dyn Pulse>,
) -> CoreResult<()> {
    // Process in CANCEL_STEP chunks so inner SIMD loops stay zero-branch on cancellation!
    for chunk in dst.chunks_mut(CANCEL_STEP) {
        if let Some(p) = pulse {
            p.check()?;
        }
        decode_order0_16_chunk(lut, states, words, wp, chunk);
    }
    Ok(())
}

fn decode_order0_16_chunk(
    lut: &[u32; SCALE],
    states: &mut [u32; NL],
    words: &Words<'_>,
    wp: &mut usize,
    dst: &mut [u8],
) {
    #[cfg(all(feature = "avx512", target_arch = "x86_64", target_feature = "sse2"))]
    if let Some(tok) = <archmage::X64V4Token as archmage::SimdToken>::summon() {
        decode_order0_avx512(tok, lut, states, words, wp, dst);
        return;
    }
    #[cfg(all(feature = "simd", target_arch = "x86_64", target_feature = "sse2"))]
    if let Some(tok) = <archmage::X64V3Token as archmage::SimdToken>::summon() {
        decode_order0_avx2(tok, lut, states, words, wp, dst);
        return;
    }
    #[cfg(all(feature = "simd", target_arch = "aarch64", target_endian = "little"))]
    if let Some(tok) = <archmage::NeonToken as archmage::SimdToken>::summon() {
        decode_order0_neon(tok, lut, states, words, wp, dst);
        return;
    }
    #[cfg(all(feature = "simd", target_arch = "wasm32", target_feature = "simd128"))]
    if let Some(tok) = <archmage::Wasm128Token as archmage::SimdToken>::summon() {
        decode_order0_wasm(tok, lut, states, words, wp, dst);
        return;
    }
    decode_order0_scalar(lut, states, words, wp, dst);
}

fn decode_order0_scalar(
    lut: &[u32; SCALE],
    states: &mut [u32; NL],
    words: &Words<'_>,
    wp: &mut usize,
    dst: &mut [u8],
) {
    for out in dst.as_chunks_mut::<NL>().0 {
        for lane in 0..NL {
            let x = states[lane];
            let e = lut[(x & SCALE_MASK) as usize];
            let f = (e & 1023) + 1;
            let bias = (e >> 10) & 1023;
            out[lane] = ((e >> 20) & 255) as u8;
            let mut nx = f * (x >> LOG_M) + bias;
            if nx < RANS_L {
                nx = (nx << 16) | u32::from(words.word(*wp));
                *wp += 1;
            }
            states[lane] = nx;
        }
    }
}

#[cfg(all(feature = "avx512", target_arch = "x86_64", target_feature = "sse2"))]
#[archmage::attune(wrap, import_intrinsics)]
fn decode_order0_avx512(
    _t: archmage::X64V4Token,
    lut: &[u32; SCALE],
    states: &mut [u32; NL],
    words: &Words<'_>,
    wp: &mut usize,
    dst: &mut [u8],
) {
    let one = _mm512_set1_epi32(1);
    let c1023 = _mm512_set1_epi32(1023);
    let lim = _mm512_set1_epi32(RANS_L as i32);
    let mut x = _mm512_loadu_si512(states);

    for out in dst.as_chunks_mut::<NL>().0 {
        let mut ia = [0u64; 8];
        _mm512_storeu_si512(&mut ia, _mm512_and_si512(x, c1023));
        let mut ev = [0u64; 8];
        for j in 0..8 {
            let p = ia[j];
            let lo = lut[(p as usize) & (SCALE - 1)] as u64;
            let hi = lut[((p >> 32) as usize) & (SCALE - 1)] as u64;
            ev[j] = lo | (hi << 32);
        }
        let e = _mm512_loadu_si512(&ev);
        let syms = _mm512_cvtepi32_epi8(_mm512_srli_epi32::<20>(e));
        _mm_storeu_si128(out, syms);

        let f = _mm512_add_epi32(_mm512_and_si512(e, c1023), one);
        let bias = _mm512_and_si512(_mm512_srli_epi32::<10>(e), c1023);
        let nx = _mm512_add_epi32(_mm512_mullo_epi32(f, _mm512_srli_epi32::<10>(x)), bias);
        let need = _mm512_cmplt_epu32_mask(nx, lim);
        let wv = words.chunk(*wp);
        let v = _mm512_maskz_expand_epi32(need, _mm512_cvtepu16_epi32(_mm256_loadu_si256(wv)));
        *wp += need.count_ones() as usize;
        x = _mm512_mask_mov_epi32(nx, need, _mm512_or_si512(_mm512_slli_epi32::<16>(nx), v));
    }
    _mm512_storeu_si512(states, x);
}

#[cfg(all(feature = "simd", target_arch = "x86_64", target_feature = "sse2"))]
static EXPAND8_AVX2: [[u8; 16]; 256] = {
    let mut table = [[0x80u8; 16]; 256];
    let mut mask = 0usize;
    while mask < 256 {
        let mut word = 0u8;
        let mut lane = 0usize;
        while lane < 8 {
            if (mask & (1 << lane)) != 0 {
                table[mask][2 * lane] = word;
                table[mask][2 * lane + 1] = word + 1;
                word += 2;
            }
            lane += 1;
        }
        mask += 1;
    }
    table
};

#[cfg(all(feature = "simd", target_arch = "x86_64", target_feature = "sse2"))]
#[archmage::attune(wrap, import_intrinsics)]
fn decode_order0_avx2(
    _t: archmage::X64V3Token,
    lut: &[u32; SCALE],
    states: &mut [u32; NL],
    words: &Words<'_>,
    wp: &mut usize,
    dst: &mut [u8],
) {
    let zero = _mm256_setzero_si256();
    let one = _mm256_set1_epi32(1);
    let c1023 = _mm256_set1_epi32(1023);
    let pack_shuf = _mm256_setr_epi8(
        0, 4, 8, 12, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, 0, 4, 8, 12, -1, -1, -1, -1,
        -1, -1, -1, -1, -1, -1, -1, -1,
    );

    let mut x0 = _mm256_loadu_si256(<&[u32; 8]>::try_from(&states[..8]).unwrap());
    let mut x1 = _mm256_loadu_si256(<&[u32; 8]>::try_from(&states[8..]).unwrap());

    for out in dst.as_chunks_mut::<NL>().0 {
        let mut ia = [0u64; 8];
        _mm256_storeu_si256(
            <&mut [u64; 4]>::try_from(&mut ia[..4]).unwrap(),
            _mm256_and_si256(x0, c1023),
        );
        _mm256_storeu_si256(
            <&mut [u64; 4]>::try_from(&mut ia[4..]).unwrap(),
            _mm256_and_si256(x1, c1023),
        );
        let mut ev = [0u64; 8];
        for j in 0..8 {
            let p = ia[j];
            let lo = lut[(p as usize) & (SCALE - 1)] as u64;
            let hi = lut[((p >> 32) as usize) & (SCALE - 1)] as u64;
            ev[j] = lo | (hi << 32);
        }
        let e0 = _mm256_loadu_si256(<&[u64; 4]>::try_from(&ev[..4]).unwrap());
        let e1 = _mm256_loadu_si256(<&[u64; 4]>::try_from(&ev[4..]).unwrap());

        // Pack 16 symbols (bits 20..27 of each u32) into 16 contiguous bytes!
        let s0 = _mm256_shuffle_epi8(_mm256_srli_epi32::<20>(e0), pack_shuf);
        let s1 = _mm256_shuffle_epi8(_mm256_srli_epi32::<20>(e1), pack_shuf);
        let lo0 = _mm256_castsi256_si128(s0);
        let hi0 = _mm256_extracti128_si256::<1>(s0);
        let lo1 = _mm256_castsi256_si128(s1);
        let hi1 = _mm256_extracti128_si256::<1>(s1);
        let b0 = _mm_unpacklo_epi32(lo0, hi0); // 8 bytes
        let b1 = _mm_unpacklo_epi32(lo1, hi1); // 8 bytes
        let packed = _mm_unpacklo_epi64(b0, b1);
        _mm_storeu_si128(out, packed);

        // Advance + refill lanes 0..8
        let f0 = _mm256_add_epi32(_mm256_and_si256(e0, c1023), one);
        let bias0 = _mm256_and_si256(_mm256_srli_epi32::<10>(e0), c1023);
        let nx0 = _mm256_add_epi32(_mm256_mullo_epi32(f0, _mm256_srli_epi32::<10>(x0)), bias0);
        let need0 = _mm256_cmpeq_epi32(_mm256_srli_epi32::<16>(nx0), zero);
        let m0 = _mm256_movemask_ps(_mm256_castsi256_ps(need0)) as usize;
        let wv0: &[u8; 16] = words.chunk(*wp)[..16].try_into().unwrap();
        let v0 = _mm256_cvtepu16_epi32(_mm_shuffle_epi8(
            _mm_loadu_si128(wv0),
            _mm_loadu_si128(&EXPAND8_AVX2[m0]),
        ));
        *wp += m0.count_ones() as usize;
        x0 = _mm256_blendv_epi8(
            nx0,
            _mm256_or_si256(_mm256_slli_epi32::<16>(nx0), v0),
            need0,
        );

        // Advance + refill lanes 8..16
        let f1 = _mm256_add_epi32(_mm256_and_si256(e1, c1023), one);
        let bias1 = _mm256_and_si256(_mm256_srli_epi32::<10>(e1), c1023);
        let nx1 = _mm256_add_epi32(_mm256_mullo_epi32(f1, _mm256_srli_epi32::<10>(x1)), bias1);
        let need1 = _mm256_cmpeq_epi32(_mm256_srli_epi32::<16>(nx1), zero);
        let m1 = _mm256_movemask_ps(_mm256_castsi256_ps(need1)) as usize;
        let wv1: &[u8; 16] = words.chunk(*wp)[..16].try_into().unwrap();
        let v1 = _mm256_cvtepu16_epi32(_mm_shuffle_epi8(
            _mm_loadu_si128(wv1),
            _mm_loadu_si128(&EXPAND8_AVX2[m1]),
        ));
        *wp += m1.count_ones() as usize;
        x1 = _mm256_blendv_epi8(
            nx1,
            _mm256_or_si256(_mm256_slli_epi32::<16>(nx1), v1),
            need1,
        );
    }

    _mm256_storeu_si256(<&mut [u32; 8]>::try_from(&mut states[..8]).unwrap(), x0);
    _mm256_storeu_si256(<&mut [u32; 8]>::try_from(&mut states[8..]).unwrap(), x1);
}

#[cfg(all(feature = "simd", target_arch = "aarch64", target_endian = "little"))]
static PERM4_W_NEON: [[u8; 16]; 16] = {
    let mut t = [[0x80u8; 16]; 16];
    let mut m = 0;
    while m < 16 {
        let mut r = 0;
        let mut i = 0;
        while i < 4 {
            if m & (1 << i) != 0 {
                t[m][i * 4] = (2 * r) as u8;
                t[m][i * 4 + 1] = (2 * r + 1) as u8;
                r += 1;
            }
            i += 1;
        }
        m += 1;
    }
    t
};

#[cfg(all(feature = "simd", target_arch = "aarch64", target_endian = "little"))]
#[archmage::attune(wrap, import_intrinsics)]
fn decode_order0_neon(
    _t: archmage::NeonToken,
    lut: &[u32; SCALE],
    states: &mut [u32; NL],
    words: &Words<'_>,
    wp: &mut usize,
    dst: &mut [u8],
) {
    let q = bytemuck::cast_ref::<[u32; NL], [[u32; 4]; 4]>(states);
    let mut x = [
        vld1q_u32(&q[0]),
        vld1q_u32(&q[1]),
        vld1q_u32(&q[2]),
        vld1q_u32(&q[3]),
    ];
    let c1023 = vdupq_n_u32(1023);
    let one = vdupq_n_u32(1);
    let lim = vdupq_n_u32(RANS_L);
    let m1248_8 = vld1q_u8(&[1, 2, 4, 8, 1, 2, 4, 8, 1, 2, 4, 8, 1, 2, 4, 8]);

    for out in dst.as_chunks_mut::<NL>().0 {
        let mut e = [c1023; 4];
        let mut nx = [c1023; 4];
        let mut need = [c1023; 4];
        for g in 0..4 {
            let idx64 = vreinterpretq_u64_u32(vandq_u32(x[g], c1023));
            let p0 = vgetq_lane_u64::<0>(idx64);
            let p1 = vgetq_lane_u64::<1>(idx64);
            let e0 = lut[(p0 as usize) & (SCALE - 1)] as u64;
            let e1 = lut[((p0 >> 32) as usize) & (SCALE - 1)] as u64;
            let e2 = lut[(p1 as usize) & (SCALE - 1)] as u64;
            let e3 = lut[((p1 >> 32) as usize) & (SCALE - 1)] as u64;
            e[g] = vreinterpretq_u32_u64(vcombine_u64(
                vcreate_u64(e0 | (e1 << 32)),
                vcreate_u64(e2 | (e3 << 32)),
            ));
            let f = vaddq_u32(vandq_u32(e[g], c1023), one);
            let bias = vandq_u32(vshrq_n_u32::<10>(e[g]), c1023);
            nx[g] = vmlaq_u32(bias, f, vshrq_n_u32::<10>(x[g]));
            need[g] = vcltq_u32(nx[g], lim);
        }
        // Narrow 16 symbols directly to 16 bytes
        let s01 = vmovn_high_u32(vmovn_u32(vshrq_n_u32::<20>(e[0])), vshrq_n_u32::<20>(e[1]));
        let s23 = vmovn_high_u32(vmovn_u32(vshrq_n_u32::<20>(e[2])), vshrq_n_u32::<20>(e[3]));
        let s16 = vmovn_high_u16(vmovn_u16(s01), s23);
        vst1q_u8(out, s16);

        // Single-chunk 16-lane NEON refill
        let n01 = vmovn_high_u32(vmovn_u32(need[0]), need[1]);
        let n23 = vmovn_high_u32(vmovn_u32(need[2]), need[3]);
        let n8 = vmovn_high_u16(vmovn_u16(n01), n23);
        let bits = vandq_u8(n8, m1248_8);
        let p1 = vpaddq_u8(bits, bits);
        let p2 = vpaddq_u8(p1, p1);
        let m4 = vgetq_lane_u32::<0>(vreinterpretq_u32_u8(p2));
        let pairs = m4 - ((m4 >> 1) & 0x5555_5555);
        let counts = (pairs & 0x3333_3333) + ((pairs >> 2) & 0x3333_3333);
        let running = (counts * 2).wrapping_mul(0x0101_0101).to_le_bytes();
        let masks = m4.to_le_bytes();
        let chunk = words.chunk(*wp);
        *wp += usize::from(running[3]) >> 1;
        let [lo16, hi16] = bytemuck::cast_ref::<[u8; 32], [[u8; 16]; 2]>(chunk);
        let chunk2 = uint8x16x2_t(vld1q_u8(lo16), vld1q_u8(hi16));
        let w0 = vreinterpretq_u32_u8(vqtbl2q_u8(
            chunk2,
            vld1q_u8(&PERM4_W_NEON[usize::from(masks[0] & 0xF)]),
        ));
        let w1 = vreinterpretq_u32_u8(vqtbl2q_u8(
            chunk2,
            vaddq_u8(
                vld1q_u8(&PERM4_W_NEON[usize::from(masks[1] & 0xF)]),
                vdupq_n_u8(running[0]),
            ),
        ));
        let w2 = vreinterpretq_u32_u8(vqtbl2q_u8(
            chunk2,
            vaddq_u8(
                vld1q_u8(&PERM4_W_NEON[usize::from(masks[2] & 0xF)]),
                vdupq_n_u8(running[1]),
            ),
        ));
        let w3 = vreinterpretq_u32_u8(vqtbl2q_u8(
            chunk2,
            vaddq_u8(
                vld1q_u8(&PERM4_W_NEON[usize::from(masks[3] & 0xF)]),
                vdupq_n_u8(running[2]),
            ),
        ));
        x[0] = vbslq_u32(need[0], vsliq_n_u32::<16>(w0, nx[0]), nx[0]);
        x[1] = vbslq_u32(need[1], vsliq_n_u32::<16>(w1, nx[1]), nx[1]);
        x[2] = vbslq_u32(need[2], vsliq_n_u32::<16>(w2, nx[2]), nx[2]);
        x[3] = vbslq_u32(need[3], vsliq_n_u32::<16>(w3, nx[3]), nx[3]);
    }

    let qm = bytemuck::cast_mut::<[u32; NL], [[u32; 4]; 4]>(states);
    for g in 0..4 {
        vst1q_u32(&mut qm[g], x[g]);
    }
}

#[cfg(all(feature = "simd", target_arch = "wasm32", target_feature = "simd128"))]
static REFILL_SHUFFLES_WASM: [[u8; 16]; 256] = {
    let mut table = [[128; 16]; 256];
    let mut mask = 0;
    while mask < 256 {
        let mut rank = 0;
        let mut lane = 0;
        while lane < 8 {
            if mask & (1 << lane) != 0 {
                table[mask][2 * lane] = 2 * rank;
                table[mask][2 * lane + 1] = 2 * rank + 1;
                rank += 1;
            }
            lane += 1;
        }
        mask += 1;
    }
    table
};

#[cfg(all(feature = "simd", target_arch = "wasm32", target_feature = "simd128"))]
#[archmage::attune(wrap, import_intrinsics)]
fn decode_order0_wasm(
    _t: archmage::Wasm128Token,
    lut: &[u32; SCALE],
    states: &mut [u32; NL],
    words: &Words<'_>,
    wp: &mut usize,
    dst: &mut [u8],
) {
    let q = bytemuck::cast_ref::<[u32; NL], [[u32; 4]; 4]>(states);
    let mut x = [
        v128_load(&q[0]),
        v128_load(&q[1]),
        v128_load(&q[2]),
        v128_load(&q[3]),
    ];
    let c1023 = u32x4_splat(1023);
    let one = u32x4_splat(1);
    let lim = u32x4_splat(RANS_L);

    for out in dst.as_chunks_mut::<NL>().0 {
        let mut e = [c1023; 4];
        let mut nx = [c1023; 4];
        for g in 0..4 {
            let idx = v128_and(x[g], c1023);
            let e0 = lut[u32x4_extract_lane::<0>(idx) as usize & (SCALE - 1)];
            let e1 = lut[u32x4_extract_lane::<1>(idx) as usize & (SCALE - 1)];
            let e2 = lut[u32x4_extract_lane::<2>(idx) as usize & (SCALE - 1)];
            let e3 = lut[u32x4_extract_lane::<3>(idx) as usize & (SCALE - 1)];
            e[g] = u32x4(e0, e1, e2, e3);
            let f = i32x4_add(v128_and(e[g], c1023), one);
            let bias = v128_and(u32x4_shr(e[g], 10), c1023);
            nx[g] = i32x4_add(i32x4_mul(f, u32x4_shr(x[g], 10)), bias);
        }
        let s01 = u16x8_narrow_i32x4(u32x4_shr(e[0], 20), u32x4_shr(e[1], 20));
        let s23 = u16x8_narrow_i32x4(u32x4_shr(e[2], 20), u32x4_shr(e[3], 20));
        v128_store(out, u8x16_narrow_i16x8(s01, s23));

        // Two 8-lane refills
        for half in 0..2 {
            let lo = nx[half * 2];
            let hi = nx[half * 2 + 1];
            let need0 = u32x4_lt(lo, lim);
            let need1 = u32x4_lt(hi, lim);
            let mask = (i32x4_bitmask(need0) | (i32x4_bitmask(need1) << 4)) as usize;
            if mask == 0 {
                x[half * 2] = lo;
                x[half * 2 + 1] = hi;
            } else {
                let chunk: &[u8; 16] = words.chunk(*wp)[..16].try_into().unwrap();
                let packed = u8x16_swizzle(
                    v128_load(chunk),
                    v128_load(&REFILL_SHUFFLES_WASM[mask & 255]),
                );
                let w0 = u32x4_extend_low_u16x8(packed);
                let w1 = u32x4_extend_high_u16x8(packed);
                *wp += mask.count_ones() as usize;
                x[half * 2] = v128_bitselect(v128_or(i32x4_shl(lo, 16), w0), lo, need0);
                x[half * 2 + 1] = v128_bitselect(v128_or(i32x4_shl(hi, 16), w1), hi, need1);
            }
        }
    }

    let qm = bytemuck::cast_mut::<[u32; NL], [[u32; 4]; 4]>(states);
    for g in 0..4 {
        v128_store(&mut qm[g], x[g]);
    }
}
