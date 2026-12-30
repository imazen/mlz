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

//! Framed multi-chunk PivCo-Huffman container (`[b'P', 0x01]`) for arbitrary-length byte planes.
//!
//! Wraps standard wire-exact PivCo PH blocks (`1..=65,535` bytes each) with:
//! - Automatic `<= 65,535`-byte chunking,
//! - Cross-chunk [`Table`] reuse (skipping both nibble headers and tree rebuilds on stationary
//!   planes),
//! - Optional [`Shaper`] table reshaping for faster decoding,
//! - 2-byte single-symbol RLE chunks and raw bypass on incompressible chunks,
//! - [`Limits`] compression-bomb enforcement with zero-allocation structural prescan before
//!   allocating output,
//! - Per-chunk [`how_far::Pulse`] cooperative cancellation.

#[cfg(any(feature = "decode-pivco", feature = "encode-pivco"))]
use alloc::boxed::Box;
#[cfg(any(feature = "decode-pivco", feature = "encode-pivco"))]
use alloc::vec::Vec;
#[cfg(any(feature = "decode-pivco", feature = "encode-pivco"))]
use how_far::Pulse;
#[cfg(any(feature = "decode-pivco", feature = "encode-pivco"))]
use whereat::at;

#[cfg(feature = "decode-pivco")]
use super::Decoder;
#[cfg(feature = "encode-pivco")]
use super::{Encoder, Shaper, build_lengths};
use super::{MAX_BLOCK_SIZE, Table};
#[cfg(any(feature = "decode-pivco", feature = "encode-pivco"))]
use crate::error::Result;
use crate::error::{CoreResult, Error, ResourceEstimate};
#[cfg(feature = "decode-pivco")]
use crate::error::{DecodeOutcome, Limits};
use crate::varint::{get_uvarint, uvarint_len};
#[cfg(feature = "encode-pivco")]
use crate::varint::{put_uvarint_slice, put_uvarint_vec};

/// Default uncompressed chunk size for framed PivCo streams (`65,535` bytes = [`MAX_BLOCK_SIZE`]).
pub const DEFAULT_FRAMED_CHUNK_SIZE: usize = MAX_BLOCK_SIZE;

const FRAME_MAGIC: u8 = b'P';
const FRAME_VERSION: u8 = 0x01;

const TAG_RAW: u8 = 0x00;
const TAG_NEW_TABLE: u8 = 0x01;
const TAG_REUSE_TABLE: u8 = 0x02;
const TAG_RLE: u8 = 0x03;

#[cfg(feature = "decode-pivco")]
const BAD_FRAME: Error = Error::CorruptData("invalid framed PivCo payload");

/// Parsed header of a framed `mlz::pivco` multi-chunk stream (`[b'P', 0x01]`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub struct FramedHeader {
    decoded_len: u64,
    chunk_size: usize,
    body_offset: usize,
}

impl FramedHeader {
    /// Total declared uncompressed payload length in bytes.
    #[inline]
    pub const fn decoded_len(&self) -> u64 {
        self.decoded_len
    }

    /// Maximum uncompressed bytes per chunk (`0` when `decoded_len == 0`, otherwise `1..=65,535`).
    #[inline]
    pub const fn chunk_size(&self) -> usize {
        self.chunk_size
    }

    /// Total number of chunks in the framed payload (`0` when `decoded_len == 0`).
    #[inline]
    pub const fn chunk_count(&self) -> u64 {
        if self.decoded_len == 0 {
            0
        } else {
            self.decoded_len.div_ceil(self.chunk_size as u64)
        }
    }

    #[cfg(feature = "decode-pivco")]
    #[inline]
    const fn body_offset(&self) -> usize {
        self.body_offset
    }

    /// Estimates decoder working memory in bytes (excluding caller's output buffer).
    #[inline]
    pub const fn estimate_decode_memory(&self) -> ResourceEstimate {
        if self.decoded_len == 0 {
            return ResourceEstimate::new(0, 0);
        }
        #[cfg(feature = "decode-pivco")]
        {
            let max = Decoder::working_memory_bound().saturating_add(core::mem::size_of::<Table>());
            ResourceEstimate::new(max, max)
        }
        #[cfg(not(feature = "decode-pivco"))]
        {
            let max = 300_000usize.saturating_add(core::mem::size_of::<Table>());
            ResourceEstimate::new(max, max)
        }
    }
}

/// Parses a framed `mlz::pivco` header (`[b'P', 0x01, ...]`) without allocating or decoding.
pub fn parse_framed_header(src: &[u8]) -> CoreResult<FramedHeader> {
    if src.len() < 3 || src[0] != FRAME_MAGIC {
        return Err(Error::InvalidHeader);
    }
    if src[1] != FRAME_VERSION {
        return Err(Error::UnsupportedFeature("unsupported PivCo frame version"));
    }
    let (decoded_len, n) = get_uvarint(&src[2..]).ok_or(Error::InvalidHeader)?;
    let mut off = 2 + n;
    if decoded_len == 0 {
        return Ok(FramedHeader {
            decoded_len: 0,
            chunk_size: 0,
            body_offset: off,
        });
    }
    let (chunk_size_u64, m) = get_uvarint(&src[off..]).ok_or(Error::InvalidHeader)?;
    off += m;
    if chunk_size_u64 == 0 || chunk_size_u64 > MAX_BLOCK_SIZE as u64 {
        return Err(Error::InvalidHeader);
    }
    Ok(FramedHeader {
        decoded_len,
        chunk_size: chunk_size_u64 as usize,
        body_offset: off,
    })
}

/// Worst-case encoded byte length for a framed `mlz::pivco` stream of `input_len` bytes with
/// `chunk_size` (`1..=MAX_BLOCK_SIZE`).
///
/// Returns `None` if `chunk_size == 0`, `chunk_size > MAX_BLOCK_SIZE`, or the size overflows `usize`.
pub const fn max_framed_encoded_len(input_len: usize, chunk_size: usize) -> Option<usize> {
    if chunk_size == 0 || chunk_size > MAX_BLOCK_SIZE {
        return None;
    }
    if input_len == 0 {
        return Some(3);
    }
    let header_len = 2 + uvarint_len(input_len as u64) + uvarint_len(chunk_size as u64);
    let full_chunks = input_len / chunk_size;
    let rem = input_len % chunk_size;
    let full_chunk_max = match (chunk_size + 1).checked_add(uvarint_len((chunk_size + 1) as u64)) {
        Some(v) => v,
        None => return None,
    };
    let full_total = match full_chunks.checked_mul(full_chunk_max) {
        Some(v) => v,
        None => return None,
    };
    let rem_total = if rem == 0 {
        0
    } else {
        match (rem + 1).checked_add(uvarint_len((rem + 1) as u64)) {
            Some(v) => v,
            None => return None,
        }
    };
    match header_len.checked_add(full_total) {
        Some(v) => v.checked_add(rem_total),
        None => None,
    }
}

/// Zero-allocation structural prescan of framed PivCo chunk records before allocating output.
#[cfg(feature = "decode-pivco")]
fn prescan_frame(src: &[u8], hdr: FramedHeader, dlen: usize) -> CoreResult<()> {
    let Some(mut rem_src) = src.get(hdr.body_offset()..) else {
        return Err(BAD_FRAME);
    };
    if dlen == 0 {
        return if rem_src.is_empty() {
            Ok(())
        } else {
            Err(Error::TrailingData)
        };
    }
    let mut remaining = dlen;
    let chunk_size = hdr.chunk_size();
    let mut saw_table = false;
    while remaining > 0 {
        let out_n = chunk_size.min(remaining);
        let (wire_u64, n) = get_uvarint(rem_src).ok_or(BAD_FRAME)?;
        let Some((_, after_len)) = rem_src.split_at_checked(n) else {
            return Err(BAD_FRAME);
        };
        if wire_u64 == 0 || wire_u64 > (out_n as u64) + 1 {
            return Err(BAD_FRAME);
        }
        let wire_len = wire_u64 as usize;
        let Some((chunk, next_src)) = after_len.split_at_checked(wire_len) else {
            return Err(BAD_FRAME);
        };
        let tag = chunk[0];
        match tag {
            TAG_RAW => {
                if wire_len != out_n + 1 {
                    return Err(BAD_FRAME);
                }
            }
            TAG_RLE => {
                if wire_len != 2 {
                    return Err(BAD_FRAME);
                }
            }
            TAG_NEW_TABLE => {
                if wire_len < 4 {
                    return Err(BAD_FRAME);
                }
                let tbl_bytes = 1 + (usize::from(chunk[1]) + 1).div_ceil(2);
                if 1 + tbl_bytes >= wire_len {
                    return Err(BAD_FRAME);
                }
                saw_table = true;
            }
            TAG_REUSE_TABLE => {
                if !saw_table || wire_len < 2 {
                    return Err(BAD_FRAME);
                }
            }
            _ => return Err(BAD_FRAME),
        }
        rem_src = next_src;
        remaining -= out_n;
    }
    if !rem_src.is_empty() {
        return Err(Error::TrailingData);
    }
    Ok(())
}

/// Reusable framed multi-chunk PivCo-Huffman decoder with [`Limits`] compression-bomb protection.
///
/// Construction via [`FramedDecoder::new`] allocates nothing and defaults to
/// [`Limits::stream_default()`] (`64 MiB` max output). On first non-trivial decode, lazily
/// allocates PivCo ping-pong scratch banks and a reusable [`Table`] and retains them across calls
/// with zero steady-state allocations.
#[cfg(feature = "decode-pivco")]
pub struct FramedDecoder {
    limits: Limits,
    decoder: Decoder,
    table: Option<Box<Table>>,
}

#[cfg(feature = "decode-pivco")]
impl Default for FramedDecoder {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(feature = "decode-pivco")]
impl core::fmt::Debug for FramedDecoder {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("FramedDecoder")
            .field("limits", &self.limits)
            .field("retained_bytes", &self.retained_bytes())
            .finish_non_exhaustive()
    }
}

#[cfg(feature = "decode-pivco")]
impl FramedDecoder {
    /// Creates a new reusable framed PivCo decoder with [`Limits::stream_default()`] without
    /// allocating.
    #[inline]
    pub const fn new() -> Self {
        Self {
            limits: Limits::stream_default(),
            decoder: Decoder::new(),
            table: None,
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

    /// Updates resource and compression-bomb [`Limits`] in place while retaining scratch.
    #[inline]
    pub fn set_limits(&mut self, limits: Limits) {
        self.limits = limits;
    }

    /// Estimates working memory required to decode `header` (excluding caller's output buffer).
    #[inline]
    pub const fn estimate_resources(header: &FramedHeader) -> ResourceEstimate {
        header.estimate_decode_memory()
    }

    /// Approximate heap bytes currently retained by internal decoder scratch and cached table.
    #[inline]
    pub fn retained_bytes(&self) -> usize {
        self.decoder.retained_bytes().saturating_add(
            self.table
                .as_deref()
                .map_or(0, |_| core::mem::size_of::<Table>()),
        )
    }

    /// Decodes a framed `mlz::pivco` stream from `src` directly into `dst`.
    ///
    /// Performs zero steady-state allocations once warm, enforces [`Limits`], and checks `pulse`
    /// before every chunk.
    pub fn decode_into(
        &mut self,
        src: &[u8],
        dst: &mut [u8],
        pulse: Option<&dyn Pulse>,
    ) -> Result<DecodeOutcome> {
        let hdr = parse_framed_header(src).map_err(|e| at!(e))?;
        self.limits
            .check_stream_output(src.len(), hdr.decoded_len())
            .map_err(|e| at!(e))?;
        let Ok(dlen) = usize::try_from(hdr.decoded_len()) else {
            return Err(at!(Error::InsufficientSpace {
                needed: usize::MAX,
                available: dst.len(),
            }));
        };
        let Some(dst_slice) = dst.get_mut(..dlen) else {
            return Err(at!(Error::InsufficientSpace {
                needed: dlen,
                available: dst.len(),
            }));
        };
        self.decode_body(src, hdr, dst_slice, pulse)?;
        Ok(DecodeOutcome::new(src.len(), dlen))
    }

    /// Decodes a framed `mlz::pivco` stream into a newly allocated `Vec<u8>`.
    ///
    /// Runs a zero-allocation header, limit, and chunk-framing prescan *before* allocating the
    /// output buffer so truncated or malformed bombs allocate zero output bytes.
    pub fn decode_to_vec(&mut self, src: &[u8], pulse: Option<&dyn Pulse>) -> Result<Vec<u8>> {
        let hdr = parse_framed_header(src).map_err(|e| at!(e))?;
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
        self.decode_body(src, hdr, &mut out, pulse)?;
        Ok(out)
    }

    fn decode_body(
        &mut self,
        src: &[u8],
        hdr: FramedHeader,
        mut dst_rem: &mut [u8],
        pulse: Option<&dyn Pulse>,
    ) -> Result<()> {
        let Some(mut src_rem) = src.get(hdr.body_offset()..) else {
            return Err(at!(BAD_FRAME));
        };
        if dst_rem.is_empty() {
            if !src_rem.is_empty() {
                return Err(at!(Error::TrailingData));
            }
            return Ok(());
        }

        let chunk_size = hdr.chunk_size();
        // Every framed stream is strictly self-contained: never allow TAG_REUSE_TABLE to read a
        // table left over from a previous call.
        let mut has_table = false;

        while !dst_rem.is_empty() {
            if let Some(p) = pulse {
                p.check().map_err(|r| at!(Error::Stopped(r)))?;
            }
            let out_n = chunk_size.min(dst_rem.len());
            let (wire_u64, n) = get_uvarint(src_rem).ok_or_else(|| at!(BAD_FRAME))?;
            let Some((_, after_len)) = src_rem.split_at_checked(n) else {
                return Err(at!(BAD_FRAME));
            };
            if wire_u64 == 0 || wire_u64 > (out_n as u64) + 1 {
                return Err(at!(BAD_FRAME));
            }
            let Some((chunk_src, next_src)) = after_len.split_at_checked(wire_u64 as usize) else {
                return Err(at!(BAD_FRAME));
            };
            let (chunk_dst, next_dst) = dst_rem.split_at_mut(out_n);

            let (&tag, payload) = chunk_src.split_first().ok_or_else(|| at!(BAD_FRAME))?;
            match tag {
                TAG_RAW => {
                    if payload.len() != out_n {
                        return Err(at!(BAD_FRAME));
                    }
                    chunk_dst.copy_from_slice(payload);
                }
                TAG_RLE => {
                    if payload.len() != 1 {
                        return Err(at!(BAD_FRAME));
                    }
                    chunk_dst.fill(payload[0]);
                }
                TAG_NEW_TABLE => {
                    let tbl = self.table.get_or_insert_with(|| Box::new(Table::default()));
                    let used = tbl.read_nibble_header_into(payload)?;
                    self.decoder
                        .decode_raw(chunk_dst, &payload[used..], tbl)
                        .map_err(|e| at!(e))?;
                    has_table = true;
                }
                TAG_REUSE_TABLE => {
                    if !has_table {
                        return Err(at!(BAD_FRAME));
                    }
                    let tbl = self.table.as_deref().ok_or_else(|| at!(BAD_FRAME))?;
                    self.decoder
                        .decode_raw(chunk_dst, payload, tbl)
                        .map_err(|e| at!(e))?;
                }
                _ => return Err(at!(BAD_FRAME)),
            }

            src_rem = next_src;
            dst_rem = next_dst;
        }
        if !src_rem.is_empty() {
            return Err(at!(Error::TrailingData));
        }
        Ok(())
    }
}

/// One-shot decompression of a framed `mlz::pivco` stream enforcing `max_output_size` before
/// allocating.
#[cfg(feature = "decode-pivco")]
#[inline]
pub fn decompress_framed(src: &[u8], max_output_size: usize) -> Result<Vec<u8>> {
    FramedDecoder::new()
        .with_max_output_size(Some(max_output_size as u64))
        .decode_to_vec(src, None)
}

/// Configuration for [`FramedEncoder`] (`mlz::pivco` multi-chunk framing).
#[cfg(feature = "encode-pivco")]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub struct FramedConfig {
    chunk_size: usize,
    shape_tables: bool,
    reuse_tables: bool,
}

#[cfg(feature = "encode-pivco")]
impl Default for FramedConfig {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(feature = "encode-pivco")]
impl FramedConfig {
    /// Creates default framed PivCo encoder configuration:
    /// - `chunk_size`: [`DEFAULT_FRAMED_CHUNK_SIZE`] (`65,535` bytes),
    /// - `shape_tables`: `false`,
    /// - `reuse_tables`: `true`.
    #[inline]
    pub const fn new() -> Self {
        Self {
            chunk_size: DEFAULT_FRAMED_CHUNK_SIZE,
            shape_tables: false,
            reuse_tables: true,
        }
    }

    /// Sets the chunk size in uncompressed bytes (must be `1..=MAX_BLOCK_SIZE`).
    #[inline]
    pub const fn with_chunk_size(mut self, chunk_size: usize) -> Self {
        self.chunk_size = chunk_size;
        self
    }

    /// Enables or disables [`Shaper`] code-length reshaping (`<= 1.5%` size for `>= 10%` modeled
    /// decode-time reduction).
    #[inline]
    pub const fn with_shape_tables(mut self, enable: bool) -> Self {
        self.shape_tables = enable;
        self
    }

    /// Enables or disables cross-chunk [`Table`] reuse (enabled by default).
    #[inline]
    pub const fn with_reuse_tables(mut self, enable: bool) -> Self {
        self.reuse_tables = enable;
        self
    }

    /// Configured uncompressed chunk size in bytes.
    #[inline]
    pub const fn chunk_size(&self) -> usize {
        self.chunk_size
    }

    /// Whether [`Shaper`] code-length reshaping is enabled.
    #[inline]
    pub const fn shape_tables(&self) -> bool {
        self.shape_tables
    }

    /// Whether cross-chunk [`Table`] reuse is enabled.
    #[inline]
    pub const fn reuse_tables(&self) -> bool {
        self.reuse_tables
    }

    #[inline]
    fn validate(self) -> Result<usize> {
        if self.chunk_size == 0 || self.chunk_size > MAX_BLOCK_SIZE {
            return Err(at!(Error::InvalidConfig(
                "pivco framed chunk_size must be in 1..=65535"
            )));
        }
        Ok(self.chunk_size)
    }
}

#[cfg(feature = "encode-pivco")]
#[inline]
fn nibble_header_len(lens: &[u8; 256]) -> usize {
    let mut last = 0usize;
    for (i, &l) in lens.iter().enumerate() {
        if l != 0 {
            last = i;
        }
    }
    1 + (last + 1).div_ceil(2)
}

/// Reusable framed multi-chunk PivCo-Huffman encoder.
///
/// Construction via [`FramedEncoder::new`] or [`FramedEncoder::with_config`] allocates nothing.
/// Lazily allocates internal PivCo encoder scratch (and [`Shaper`] only when
/// [`FramedConfig::shape_tables`] is enabled) and reuses them across chunks and frames with zero
/// steady-state heap allocations.
#[cfg(feature = "encode-pivco")]
pub struct FramedEncoder {
    config: FramedConfig,
    encoder: Encoder,
    shaper: Option<Box<Shaper>>,
    table: Option<Box<Table>>,
    cand_table: Option<Box<Table>>,
    chunk_buf: Vec<u8>,
}

#[cfg(feature = "encode-pivco")]
impl Default for FramedEncoder {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(feature = "encode-pivco")]
impl core::fmt::Debug for FramedEncoder {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("FramedEncoder")
            .field("config", &self.config)
            .field("retained_bytes", &self.retained_bytes())
            .finish_non_exhaustive()
    }
}

#[cfg(feature = "encode-pivco")]
impl FramedEncoder {
    /// Creates a new reusable framed PivCo encoder with default [`FramedConfig`] without
    /// allocating.
    #[inline]
    pub const fn new() -> Self {
        Self::with_config(FramedConfig::new())
    }

    /// Creates a new reusable framed PivCo encoder with `config` without allocating.
    #[inline]
    pub const fn with_config(config: FramedConfig) -> Self {
        Self {
            config,
            encoder: Encoder::new(),
            shaper: None,
            table: None,
            cand_table: None,
            chunk_buf: Vec::new(),
        }
    }

    /// Returns the configured [`FramedConfig`].
    #[inline]
    pub const fn config(&self) -> FramedConfig {
        self.config
    }

    /// Updates [`FramedConfig`] in place while retaining already-allocated scratch.
    #[inline]
    pub fn set_config(&mut self, config: FramedConfig) {
        self.config = config;
    }

    /// Approximate heap bytes currently retained by internal encoder, shaper, and scratch buffers.
    #[inline]
    pub fn retained_bytes(&self) -> usize {
        let mut total = self
            .encoder
            .retained_bytes()
            .saturating_add(self.chunk_buf.capacity());
        if self.shaper.is_some() {
            total = total.saturating_add(core::mem::size_of::<Shaper>());
        }
        if self.table.is_some() {
            total = total.saturating_add(core::mem::size_of::<Table>());
        }
        if self.cand_table.is_some() {
            total = total.saturating_add(core::mem::size_of::<Table>());
        }
        total
    }

    /// Encodes one chunk (`1..=65,535` bytes) into `self.chunk_buf`, updating `has_table` and
    /// `self.table` on new-table chunks.
    fn encode_chunk_into_scratch(
        &mut self,
        chunk: &[u8],
        has_table: &mut bool,
        pulse: Option<&dyn Pulse>,
    ) -> Result<()> {
        self.chunk_buf.clear();
        let n = chunk.len();
        let mut hist = [0u64; 256];
        self.encoder.histogram(&mut hist, chunk);

        let mut n_active = 0usize;
        let mut only_sym = 0u8;
        for (s, &c) in hist.iter().enumerate() {
            if c != 0 {
                n_active += 1;
                only_sym = s as u8;
            }
        }

        // Single-symbol RLE (2 bytes) strictly beats raw for n >= 2.
        if n_active == 1 {
            if n >= 2 {
                self.chunk_buf
                    .try_reserve(2)
                    .map_err(|_| at!(Error::AllocationFailed))?;
                self.chunk_buf.push(TAG_RLE);
                self.chunk_buf.push(only_sym);
            } else {
                self.chunk_buf
                    .try_reserve(2)
                    .map_err(|_| at!(Error::AllocationFailed))?;
                self.chunk_buf.push(TAG_RAW);
                self.chunk_buf.push(only_sym);
            }
            return Ok(());
        }

        let raw_wire = 1 + n;

        // Candidate 1: exact wire length if reusing the previous chunk's Table.
        let reuse_wire = if self.config.reuse_tables && *has_table {
            self.table
                .as_deref()
                .and_then(|t| t.encoded_block_len(&hist))
                .map(|b| 1 + b)
        } else {
            None
        };

        // Candidate 2: build fresh Huffman lengths (optionally shaped) and exact wire length.
        let mut lens = [0u8; 256];
        let new_wire = if build_lengths(&hist, &mut lens) {
            if self.config.shape_tables {
                if self.shaper.is_none() {
                    self.shaper = Some(Box::new(Shaper::try_new()?));
                }
                if let Some(sh) = self.shaper.as_deref_mut() {
                    sh.shape(&hist, &mut lens);
                }
            }
            let cand = self
                .cand_table
                .get_or_insert_with(|| Box::new(Table::default()));
            cand.set_lengths_raw(&lens).map_err(|e| at!(e))?;
            let hdr_len = nibble_header_len(&lens);
            cand.encoded_block_len(&hist).map(|b| 1 + hdr_len + b)
        } else {
            None
        };

        let pick_reuse = match (reuse_wire, new_wire) {
            (Some(r), Some(nw)) => r <= nw && r < raw_wire,
            (Some(r), None) => r < raw_wire,
            _ => false,
        };
        let pick_new = !pick_reuse && matches!(new_wire, Some(nw) if nw < raw_wire);

        if pick_reuse {
            self.chunk_buf
                .try_reserve(1)
                .map_err(|_| at!(Error::AllocationFailed))?;
            self.chunk_buf.push(TAG_REUSE_TABLE);
            let tbl = self.table.as_deref().expect("table present for reuse");
            self.encoder
                .encode_append(chunk, tbl, &mut self.chunk_buf, pulse)?;
            debug_assert!(self.chunk_buf.len() < raw_wire);
        } else if pick_new {
            if self.table.is_none() {
                self.table = Some(Box::new(Table::default()));
            }
            core::mem::swap(&mut self.table, &mut self.cand_table);
            *has_table = true;
            self.chunk_buf
                .try_reserve(1)
                .map_err(|_| at!(Error::AllocationFailed))?;
            self.chunk_buf.push(TAG_NEW_TABLE);
            let tbl = self.table.as_deref().expect("table swapped in");
            tbl.write_nibble_header(&mut self.chunk_buf)?;
            self.encoder
                .encode_append(chunk, tbl, &mut self.chunk_buf, pulse)?;
            debug_assert!(self.chunk_buf.len() < raw_wire);
        } else {
            self.chunk_buf
                .try_reserve(raw_wire)
                .map_err(|_| at!(Error::AllocationFailed))?;
            self.chunk_buf.push(TAG_RAW);
            self.chunk_buf.extend_from_slice(chunk);
        }
        Ok(())
    }

    /// Encodes `src` into a framed `mlz::pivco` stream in `dst`, returning exact bytes written.
    ///
    /// Performs zero steady-state allocations once warm, and checks `pulse` before every chunk.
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
        let max_len = max_framed_encoded_len(src.len(), chunk_size).ok_or_else(|| {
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

        let mut has_table = false;
        for chunk in src.chunks(chunk_size) {
            if let Some(p) = pulse {
                p.check().map_err(|r| at!(Error::Stopped(r)))?;
            }
            self.encode_chunk_into_scratch(chunk, &mut has_table, pulse)?;
            let wire_len = self.chunk_buf.len();
            pos += put_uvarint_slice(&mut dst[pos..], wire_len as u64).unwrap();
            dst[pos..pos + wire_len].copy_from_slice(&self.chunk_buf);
            pos += wire_len;
        }
        Ok(pos)
    }

    /// Encodes `src` into a newly allocated framed `mlz::pivco` `Vec<u8>`.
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

        let mut out = Vec::new();
        let initial_cap = (src.len() / 2).saturating_add(64);
        out.try_reserve(initial_cap)
            .map_err(|_| at!(Error::AllocationFailed))?;
        out.push(FRAME_MAGIC);
        out.push(FRAME_VERSION);
        put_uvarint_vec(&mut out, src.len() as u64);
        put_uvarint_vec(&mut out, chunk_size as u64);

        let mut has_table = false;
        for chunk in src.chunks(chunk_size) {
            if let Some(p) = pulse {
                p.check().map_err(|r| at!(Error::Stopped(r)))?;
            }
            self.encode_chunk_into_scratch(chunk, &mut has_table, pulse)?;
            let wire_len = self.chunk_buf.len();
            out.try_reserve(wire_len + 10)
                .map_err(|_| at!(Error::AllocationFailed))?;
            put_uvarint_vec(&mut out, wire_len as u64);
            out.extend_from_slice(&self.chunk_buf);
        }
        Ok(out)
    }
}

/// One-shot framed `mlz::pivco` compression with default [`FramedConfig`].
///
/// For repeated calls or custom options (such as [`FramedConfig::with_shape_tables`]), prefer
/// reusing a [`FramedEncoder`].
#[cfg(feature = "encode-pivco")]
#[inline]
pub fn compress_framed(src: &[u8]) -> Result<Vec<u8>> {
    FramedEncoder::new().encode_to_vec(src, None)
}
