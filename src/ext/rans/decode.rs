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

//! Zero-allocation `core`-only 4-way 12-bit order-0 byte rANS decoder.

#[cfg(feature = "alloc")]
use alloc::vec::Vec;
use enough::Stop;
#[cfg(feature = "alloc")]
use how_far::Pulse;
#[cfg(feature = "alloc")]
use whereat::at;

use super::{
    DENSE_TABLE_BYTES, Header, MODE_DENSE, MODE_RAW, MODE_RLE, MODE_SPARSE, PROB_BITS, PROB_SCALE,
    RANS_L, parse_header,
};
#[cfg(feature = "alloc")]
use crate::error::Result;
use crate::error::{CoreResult, DecodeOutcome, Error, Limits, ResourceEstimate};
use crate::varint::get_uvarint;

const BAD_RANS: Error = Error::CorruptData("invalid rANS chunk");
const PROB_MASK: u32 = PROB_SCALE - 1;

/// Fills `f` consecutive slots starting at `cum` in the 4096-entry lookup table.
#[inline]
fn fill_sym(
    table: &mut [u32; PROB_SCALE as usize],
    cum: usize,
    sym: u8,
    f: u16,
) -> CoreResult<usize> {
    let next_cum = cum + usize::from(f);
    let Some(slot) = table.get_mut(cum..next_cum) else {
        return Err(BAD_RANS);
    };
    let base = u32::from(sym) | (u32::from(f) << 8);
    for (bias, dst) in slot.iter_mut().enumerate() {
        *dst = base | ((bias as u32) << 20);
    }
    Ok(next_cum)
}

/// Decodes one rANS lane, consuming one `u16` LE renormalization word if `s < RANS_L`.
#[inline(always)]
fn step_lane(
    table: &[u32; PROB_SCALE as usize],
    s: &mut u32,
    wbytes: &mut &[u8],
) -> CoreResult<u8> {
    let e = table[(*s & PROB_MASK) as usize];
    let sym = e as u8;
    // Guaranteed overflow-free for all `s: u32`, `1 <= f <= 4095`, `0 <= bias <= 4094`:
    // `4095 * ((1 << 20) - 1) + 4094 = 4,293,918,719 < u32::MAX`, and `s >= 16` since `s_in >= 1 << 16`.
    let mut ns = ((e >> 8) & PROB_MASK) * (*s >> PROB_BITS) + (e >> 20);
    if ns < RANS_L {
        let Some((w, rest)) = wbytes.split_first_chunk::<2>() else {
            return Err(BAD_RANS);
        };
        *wbytes = rest;
        ns = (ns << 16) | u32::from(u16::from_le_bytes(*w));
    }
    *s = ns;
    Ok(sym)
}

/// Decodes a single raw 4-way 12-bit order-0 rANS chunk into an exact-sized `dst` slice.
///
/// Uses zero heap allocation (fixed 16 KiB stack lookup table) and strictly validates:
/// - mode byte (`0..=3`),
/// - strictly ascending sparse symbols with `1 <= freq <= 4095` and `sum(freq) == 4096`,
/// - exact dense 12-bit table sum `== 4096`,
/// - initial states `s0..s3 >= RANS_L`,
/// - final states `s0..s3 == RANS_L` and zero unread renormalization words.
pub fn decode_chunk_into(src: &[u8], dst: &mut [u8]) -> CoreResult<()> {
    if dst.is_empty() {
        return if src.is_empty() {
            Ok(())
        } else {
            Err(Error::TrailingData)
        };
    }
    let (&mode, rest) = src.split_first().ok_or(BAD_RANS)?;
    match mode {
        MODE_RAW => {
            if rest.len() != dst.len() {
                return Err(BAD_RANS);
            }
            dst.copy_from_slice(rest);
            Ok(())
        }
        MODE_RLE => {
            if rest.len() != 1 {
                return Err(BAD_RANS);
            }
            dst.fill(rest[0]);
            Ok(())
        }
        MODE_SPARSE | MODE_DENSE => {
            let mut table = [0u32; PROB_SCALE as usize];
            let wbytes: &[u8];
            let mut cum = 0usize;

            if mode == MODE_SPARSE {
                let (&n_m1, after_n) = rest.split_first().ok_or(BAD_RANS)?;
                let n_syms = usize::from(n_m1) + 1;
                // Single-symbol chunks must use MODE_RLE (`freq == 4096` is invalid in sparse mode).
                if n_syms < 2 {
                    return Err(BAD_RANS);
                }
                let table_bytes = n_syms * 3;
                let Some((entries, tail)) = after_n.split_at_checked(table_bytes) else {
                    return Err(BAD_RANS);
                };
                wbytes = tail;
                let (triples, _) = entries.as_chunks::<3>();
                let mut prev_sym = 0u8;
                for (idx, &[sym, lo, hi]) in triples.iter().enumerate() {
                    if idx > 0 && sym <= prev_sym {
                        return Err(BAD_RANS);
                    }
                    prev_sym = sym;
                    let f = u16::from_le_bytes([lo, hi]);
                    if f == 0 || u32::from(f) >= PROB_SCALE {
                        return Err(BAD_RANS);
                    }
                    cum = fill_sym(&mut table, cum, sym, f)?;
                }
            } else {
                let Some((packed, tail)) = rest.split_at_checked(DENSE_TABLE_BYTES) else {
                    return Err(BAD_RANS);
                };
                wbytes = tail;
                let (pairs, _) = packed.as_chunks::<3>();
                for (pair_idx, &[b0, b1, b2]) in pairs.iter().enumerate() {
                    let f0 = u16::from(b0) | (u16::from(b1 & 0x0F) << 8);
                    let f1 = u16::from(b1 >> 4) | (u16::from(b2) << 4);
                    let s0 = (pair_idx * 2) as u8;
                    if f0 != 0 {
                        cum = fill_sym(&mut table, cum, s0, f0)?;
                    }
                    if f1 != 0 {
                        cum = fill_sym(&mut table, cum, s0 + 1, f1)?;
                    }
                }
            }

            if cum != PROB_SCALE as usize {
                return Err(BAD_RANS);
            }
            let Some((hdr16, words)) = wbytes.split_first_chunk::<16>() else {
                return Err(BAD_RANS);
            };
            if !words.len().is_multiple_of(2) {
                return Err(BAD_RANS);
            }
            let mut s0 = u32::from_le_bytes([hdr16[0], hdr16[1], hdr16[2], hdr16[3]]);
            let mut s1 = u32::from_le_bytes([hdr16[4], hdr16[5], hdr16[6], hdr16[7]]);
            let mut s2 = u32::from_le_bytes([hdr16[8], hdr16[9], hdr16[10], hdr16[11]]);
            let mut s3 = u32::from_le_bytes([hdr16[12], hdr16[13], hdr16[14], hdr16[15]]);
            if s0 < RANS_L || s1 < RANS_L || s2 < RANS_L || s3 < RANS_L {
                return Err(BAD_RANS);
            }
            let mut w = words;

            let (chunks, rem) = dst.as_chunks_mut::<4>();
            for out in chunks {
                out[0] = step_lane(&table, &mut s0, &mut w)?;
                out[1] = step_lane(&table, &mut s1, &mut w)?;
                out[2] = step_lane(&table, &mut s2, &mut w)?;
                out[3] = step_lane(&table, &mut s3, &mut w)?;
            }
            let mut st = [s0, s1, s2, s3];
            for (o, lane_s) in rem.iter_mut().zip(&mut st) {
                *o = step_lane(&table, lane_s, &mut w)?;
            }

            if !w.is_empty() || st != [RANS_L; 4] {
                return Err(BAD_RANS);
            }
            Ok(())
        }
        _ => Err(BAD_RANS),
    }
}

/// Zero-allocation structural prescan of framed rANS chunk records before allocating output.
#[cfg(feature = "alloc")]
fn prescan_frame(src: &[u8], hdr: Header, dlen: usize) -> CoreResult<()> {
    let mut pos = hdr.body_offset();
    if dlen == 0 {
        return if pos == src.len() {
            Ok(())
        } else {
            Err(Error::TrailingData)
        };
    }
    let mut remaining = dlen;
    let chunk_size = hdr.chunk_size();
    while remaining > 0 {
        let out_n = chunk_size.min(remaining);
        let (wire_u64, n) = get_uvarint(&src[pos..]).ok_or(BAD_RANS)?;
        pos += n;
        if wire_u64 == 0 || wire_u64 > (out_n as u64) + 1 {
            return Err(BAD_RANS);
        }
        let wire_len = wire_u64 as usize;
        if src.len() - pos < wire_len {
            return Err(BAD_RANS);
        }
        let mode = src[pos];
        let min_len = match mode {
            MODE_RAW => out_n + 1,
            MODE_RLE => 2,
            MODE_SPARSE => {
                if wire_len < 2 {
                    return Err(BAD_RANS);
                }
                let n_syms = usize::from(src[pos + 1]) + 1;
                if n_syms < 2 {
                    return Err(BAD_RANS);
                }
                2 + n_syms * 3 + 16
            }
            MODE_DENSE => 1 + DENSE_TABLE_BYTES + 16,
            _ => return Err(BAD_RANS),
        };
        if wire_len < min_len || (mode == MODE_RLE && wire_len != 2) {
            return Err(BAD_RANS);
        }
        pos += wire_len;
        remaining -= out_n;
    }
    if pos != src.len() {
        return Err(Error::TrailingData);
    }
    Ok(())
}

/// Zero-allocation `core`-only (`no_alloc`) framed rANS decoder with compression-bomb [`Limits`].
///
/// Defaults to [`Limits::stream_default()`] (`64 MiB` max output). `decode_into` performs
/// `0` heap allocations and works even with `--no-default-features --features ext-rans-decode`.
#[derive(Debug, Clone, Copy)]
pub struct Decoder {
    limits: Limits,
}

impl Default for Decoder {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

impl Decoder {
    /// Creates a new framed rANS decoder with [`Limits::stream_default()`].
    #[inline]
    pub const fn new() -> Self {
        Self {
            limits: Limits::stream_default(),
        }
    }

    /// Configures resource and compression-bomb [`Limits`].
    #[inline]
    pub const fn with_limits(mut self, limits: Limits) -> Self {
        self.limits = limits;
        self
    }

    /// Convenience setter for [`Limits::with_max_output_size`].
    #[inline]
    pub const fn with_max_output_size(mut self, max: Option<u64>) -> Self {
        self.limits = self.limits.with_max_output_size(max);
        self
    }

    /// Returns the configured [`Limits`].
    #[inline]
    pub const fn limits(&self) -> Limits {
        self.limits
    }

    /// Updates resource and compression-bomb [`Limits`] in place.
    #[inline]
    pub fn set_limits(&mut self, limits: Limits) {
        self.limits = limits;
    }

    /// Estimates decoder heap working memory (always `0`, excluding caller's output buffer).
    #[inline]
    pub const fn estimate_resources(header: &Header) -> ResourceEstimate {
        header.estimate_decode_memory()
    }

    /// Decodes a framed `mlz::ext::rans` stream from `src` into `dst` with zero heap allocation.
    ///
    /// Checks `stop` before each chunk and enforces [`Limits::max_output_size`] and
    /// [`Limits::max_expansion_ratio`].
    pub fn decode_into(
        &self,
        src: &[u8],
        dst: &mut [u8],
        stop: Option<&dyn Stop>,
    ) -> CoreResult<DecodeOutcome> {
        let hdr = parse_header(src)?;
        self.limits
            .check_stream_output(src.len(), hdr.decoded_len())?;
        let Ok(dlen) = usize::try_from(hdr.decoded_len()) else {
            return Err(Error::InsufficientSpace {
                needed: usize::MAX,
                available: dst.len(),
            });
        };
        if dlen > dst.len() {
            return Err(Error::InsufficientSpace {
                needed: dlen,
                available: dst.len(),
            });
        }
        let Some(mut src_rem) = src.get(hdr.body_offset()..) else {
            return Err(BAD_RANS);
        };
        if dlen == 0 {
            if !src_rem.is_empty() {
                return Err(Error::TrailingData);
            }
            return Ok(DecodeOutcome::new(src.len(), 0));
        }

        let chunk_size = hdr.chunk_size();
        let Some(mut dst_rem) = dst.get_mut(..dlen) else {
            return Err(Error::InsufficientSpace {
                needed: dlen,
                available: dst.len(),
            });
        };
        while !dst_rem.is_empty() {
            if let Some(s) = stop {
                s.check()?;
            }
            let out_n = chunk_size.min(dst_rem.len());
            let (wire_u64, n) = get_uvarint(src_rem).ok_or(BAD_RANS)?;
            let Some((_, after_varint)) = src_rem.split_at_checked(n) else {
                return Err(BAD_RANS);
            };
            if wire_u64 == 0 || wire_u64 > (out_n as u64) + 1 {
                return Err(BAD_RANS);
            }
            let Some((chunk_src, next_src)) = after_varint.split_at_checked(wire_u64 as usize)
            else {
                return Err(BAD_RANS);
            };
            let (chunk_dst, next_dst) = dst_rem.split_at_mut(out_n);
            decode_chunk_into(chunk_src, chunk_dst)?;
            src_rem = next_src;
            dst_rem = next_dst;
        }
        if !src_rem.is_empty() {
            return Err(Error::TrailingData);
        }
        Ok(DecodeOutcome::new(src.len(), dlen))
    }

    /// Decodes a framed `mlz::ext::rans` stream into a newly allocated `Vec<u8>`.
    ///
    /// Performs a zero-allocation header, limit, and chunk-framing prescan *before* allocating
    /// the output vector so truncated or malformed bombs allocate zero bytes.
    #[cfg(feature = "alloc")]
    pub fn decode_to_vec(&self, src: &[u8], pulse: Option<&dyn Pulse>) -> Result<Vec<u8>> {
        let hdr = parse_header(src).map_err(|e| at!(e))?;
        self.limits
            .check_stream_output(src.len(), hdr.decoded_len())
            .map_err(|e| at!(e))?;
        let dlen = usize::try_from(hdr.decoded_len()).map_err(|_| at!(Error::AllocationFailed))?;
        prescan_frame(src, hdr, dlen).map_err(|e| at!(e))?;
        if let Some(p) = pulse {
            p.check().map_err(|r| at!(Error::Stopped(r)))?;
        }
        if dlen == 0 {
            return Ok(Vec::new());
        }
        let mut out = Vec::new();
        out.try_reserve_exact(dlen)
            .map_err(|_| at!(Error::AllocationFailed))?;
        out.resize(dlen, 0);

        let mut pos = hdr.body_offset();
        let chunk_size = hdr.chunk_size();
        let mut written = 0usize;
        while written < dlen {
            if let Some(p) = pulse {
                p.check().map_err(|r| at!(Error::Stopped(r)))?;
            }
            let out_n = chunk_size.min(dlen - written);
            let (wire_u64, n) = get_uvarint(&src[pos..]).ok_or_else(|| at!(BAD_RANS))?;
            pos += n;
            let wire_len = wire_u64 as usize;
            decode_chunk_into(
                &src[pos..pos + wire_len],
                &mut out[written..written + out_n],
            )
            .map_err(|e| at!(e))?;
            pos += wire_len;
            written += out_n;
        }
        Ok(out)
    }
}

/// One-shot decompression of a framed `mlz::ext::rans` stream enforcing `max_output_size`
/// before allocating.
#[cfg(feature = "alloc")]
#[inline]
pub fn decompress(src: &[u8], max_output_size: usize) -> Result<Vec<u8>> {
    Decoder::new()
        .with_max_output_size(Some(max_output_size as u64))
        .decode_to_vec(src, None)
}
