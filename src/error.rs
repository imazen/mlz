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

//! Error types, DoS/resource limits, and MinLZ block header inspection.
//!
//! Everything in this module works in `core`-only `no_std` builds with zero heap allocation.
//!
//! `core`-only APIs return [`CoreResult<T>`] (`Result<T, Error>`), while `alloc`-backed APIs
//! return `Result<T>` (`Result<T, whereat::At<Error>>`). Because [`Error`] is [`Copy`], callers
//! with their own error enum can unwrap the bare error with `*e.error()` (e.g.,
//! `.map_err(|e| my_err(*e.error()))`) whenever the `whereat` location trace is not needed.

use core::fmt;

use crate::varint::{BLOCK_TYPE_SIMD, MIN_SAVING, get_uvarint};

/// Maximum uncompressed MinLZ block size (8 MiB, per MinLZ specification §1.1).
pub const MAX_BLOCK_SIZE: usize = 8 << 20;

/// Default maximum total uncompressed bytes for untrusted `.mz` stream decoding (64 MiB).
pub const DEFAULT_STREAM_MAX_OUTPUT: u64 = 64 << 20;

/// Default maximum cumulative skippable/padding payload bytes per stream (16 MiB).
pub const DEFAULT_MAX_SKIPPABLE_BYTES: u64 = 16 << 20;

/// Default maximum consecutive skippable/padding chunks per stream.
pub const DEFAULT_MAX_SKIPPABLE_CHUNKS: usize = 4_096;

/// Default maximum consecutive empty EOF streams.
pub const DEFAULT_MAX_EMPTY_STREAMS: usize = 64;

/// Minimum output floor (bytes) below which `max_expansion_ratio` does not reject tiny blocks.
const EXPANSION_RATIO_FLOOR: u64 = 4_096;

/// Result type for `core`-only (`no_alloc`) operations.
pub type CoreResult<T> = core::result::Result<T, Error>;

/// Result type for `alloc`-backed operations, carrying a [`whereat::At`] error trace.
#[cfg(feature = "alloc")]
pub type Result<T> = core::result::Result<T, whereat::At<Error>>;

/// Block format identified by a MinLZ v1.1 block header.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum BlockFormat {
    /// Uncompressed literal block (`[0x00]` empty, or `[0x00, 0x00, raw...]`).
    Literal,
    /// MinLZ v1.0/v1.1 Classic LZ77 block (type 0).
    Classic,
    /// MinLZ v1.1 SIMD block (type 1, PivCo-Huffman + SIMD chunk ops).
    Simd,
}

impl fmt::Display for BlockFormat {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Literal => f.write_str("Literal"),
            Self::Classic => f.write_str("Classic"),
            Self::Simd => f.write_str("Simd"),
        }
    }
}

/// Errors returned by `mlz` decoding, encoding, streaming, and extension operations.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum Error {
    /// Block or stream header is truncated, malformed, or uses an invalid magic byte.
    InvalidHeader,
    /// Compressed payload is corrupt, truncated, or violates format invariants.
    CorruptData(&'static str),
    /// Input contains unexpected trailing bytes after a complete block or stream.
    TrailingData,
    /// Stream chunk checksum (CRC-32C or XXH3-64) did not match decoded bytes.
    ChecksumMismatch,
    /// Caller-provided output slice is too small.
    InsufficientSpace {
        /// Bytes required by the operation.
        needed: usize,
        /// Bytes available in the caller's slice.
        available: usize,
    },
    /// Declared or produced uncompressed length exceeds configured [`Limits::max_output_size`].
    OutputLimitExceeded {
        /// Declared or accumulated uncompressed byte count.
        declared: u64,
        /// Configured maximum uncompressed byte limit.
        limit: u64,
    },
    /// Expansion ratio (`declared / compressed`) exceeds configured [`Limits::max_expansion_ratio`].
    ExpansionRatioExceeded {
        /// Compressed input byte length.
        compressed: usize,
        /// Declared or accumulated uncompressed byte count.
        declared: u64,
        /// Configured maximum expansion ratio.
        max_ratio: u32,
    },
    /// Block declared size exceeds configured [`Limits::max_block_size`].
    BlockSizeLimitExceeded {
        /// Block uncompressed byte count.
        declared: usize,
        /// Configured maximum block size.
        limit: usize,
    },
    /// Stream exceeded skippable/padding chunk or empty-stream DoS guard.
    SkippableLimitExceeded,
    /// Input exceeds the format maximum (e.g., `> 8 MiB` for a single MinLZ block).
    InputTooLarge {
        /// Input length in bytes.
        len: usize,
        /// Maximum supported length in bytes.
        max: usize,
    },
    /// Valid MinLZ block format that was not compiled into this build (e.g., `Simd` without `decode-simd`).
    UnsupportedBlockFormat(BlockFormat),
    /// Unskippable or unsupported MinLZ stream chunk ID (e.g., legacy Snappy `0x00` or v1.2 dict `0x21`).
    UnsupportedChunk(u8),
    /// Feature or compression level requested is not enabled or not supported in this build.
    UnsupportedFeature(&'static str),
    /// Invalid configuration parameter (e.g., `op_cost > 4` or block size out of range).
    InvalidConfig(&'static str),
    /// Fallible heap allocation failed (OOM or capacity overflow).
    AllocationFailed,
    /// Operation was cancelled via cooperative stop/pulse signal.
    Stopped(enough::StopReason),
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidHeader => f.write_str("invalid or truncated MinLZ header"),
            Self::CorruptData(msg) => write!(f, "corrupt MinLZ data: {msg}"),
            Self::TrailingData => f.write_str("unexpected trailing bytes after MinLZ payload"),
            Self::ChecksumMismatch => f.write_str("MinLZ stream chunk checksum mismatch"),
            Self::InsufficientSpace { needed, available } => {
                write!(
                    f,
                    "output buffer too small: need {needed} bytes, have {available}"
                )
            }
            Self::OutputLimitExceeded { declared, limit } => {
                write!(
                    f,
                    "uncompressed output {declared} bytes exceeds configured limit of {limit} bytes"
                )
            }
            Self::ExpansionRatioExceeded {
                compressed,
                declared,
                max_ratio,
            } => {
                write!(
                    f,
                    "expansion {declared}B from {compressed}B exceeds max ratio {max_ratio}x"
                )
            }
            Self::BlockSizeLimitExceeded { declared, limit } => {
                write!(
                    f,
                    "block size {declared} bytes exceeds configured limit of {limit} bytes"
                )
            }
            Self::SkippableLimitExceeded => {
                f.write_str("stream exceeded skippable/padding or empty-stream DoS limit")
            }
            Self::InputTooLarge { len, max } => {
                write!(f, "input length {len} bytes exceeds maximum {max} bytes")
            }
            Self::UnsupportedBlockFormat(fmt) => {
                write!(f, "MinLZ block format {fmt} is not enabled in this build")
            }
            Self::UnsupportedChunk(id) => {
                write!(f, "unsupported MinLZ stream chunk type 0x{id:02x}")
            }
            Self::UnsupportedFeature(msg) => write!(f, "unsupported feature: {msg}"),
            Self::InvalidConfig(msg) => write!(f, "invalid configuration: {msg}"),
            Self::AllocationFailed => f.write_str("memory allocation failed"),
            Self::Stopped(reason) => write!(f, "operation stopped: {reason}"),
        }
    }
}

impl From<enough::StopReason> for Error {
    #[inline]
    fn from(reason: enough::StopReason) -> Self {
        Self::Stopped(reason)
    }
}

impl core::error::Error for Error {}

/// Resource and denial-of-service protection limits checked before allocating or decoding.
///
/// Use [`Limits::default()`] for safe general defaults, [`Limits::strict()`] for untrusted
/// network/proxy inputs (adds an explicit 100x expansion-ratio bomb guard and 16 MiB cap),
/// or [`Limits::unbounded()`] for trusted local files.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub struct Limits {
    max_output_size: Option<u64>,
    max_block_size: usize,
    max_expansion_ratio: Option<u32>,
    max_skippable_bytes: u64,
    max_skippable_chunks: usize,
    max_empty_streams: usize,
}

impl Default for Limits {
    /// Safe default limits for untrusted inputs:
    /// - `max_output_size`: `None` for single blocks (bounded by `max_block_size = 8 MiB`);
    ///   stream decoders apply [`DEFAULT_STREAM_MAX_OUTPUT`] (64 MiB) unless overridden.
    /// - `max_block_size`: `8 MiB` ([`MAX_BLOCK_SIZE`]).
    /// - `max_expansion_ratio`: `None` (enable via [`Limits::with_max_expansion_ratio`] or [`Limits::strict`]).
    /// - `max_skippable_bytes`: `16 MiB`.
    /// - `max_skippable_chunks`: `4,096`.
    /// - `max_empty_streams`: `64`.
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

impl Limits {
    /// Creates default safe limits (8 MiB max block, bounded skippable/empty-stream DoS caps).
    #[inline]
    pub const fn new() -> Self {
        Self {
            max_output_size: None,
            max_block_size: MAX_BLOCK_SIZE,
            max_expansion_ratio: None,
            max_skippable_bytes: DEFAULT_MAX_SKIPPABLE_BYTES,
            max_skippable_chunks: DEFAULT_MAX_SKIPPABLE_CHUNKS,
            max_empty_streams: DEFAULT_MAX_EMPTY_STREAMS,
        }
    }

    /// Creates default limits tailored for `.mz` stream decoding (`64 MiB` max output).
    #[inline]
    pub const fn stream_default() -> Self {
        Self::new().with_max_output_size(Some(DEFAULT_STREAM_MAX_OUTPUT))
    }

    /// Strict preset for untrusted network/proxy payloads:
    /// `16 MiB` max output, `8 MiB` max block, `100x` max expansion ratio (above a 4 KiB floor),
    /// `1 MiB` max skippable bytes, `256` max skippable chunks, `8` max consecutive empty streams.
    #[inline]
    pub const fn strict() -> Self {
        Self {
            max_output_size: Some(16 << 20),
            max_block_size: MAX_BLOCK_SIZE,
            max_expansion_ratio: Some(100),
            max_skippable_bytes: 1 << 20,
            max_skippable_chunks: 256,
            max_empty_streams: 8,
        }
    }

    /// Removes output, ratio, and skippable caps (block size still respects the 8 MiB spec ceiling).
    #[inline]
    pub const fn unbounded() -> Self {
        Self {
            max_output_size: None,
            max_block_size: MAX_BLOCK_SIZE,
            max_expansion_ratio: None,
            max_skippable_bytes: u64::MAX,
            max_skippable_chunks: usize::MAX,
            max_empty_streams: usize::MAX,
        }
    }

    /// Sets the maximum total uncompressed output size in bytes (`None` disables the cap).
    #[inline]
    pub const fn with_max_output_size(mut self, max: Option<u64>) -> Self {
        self.max_output_size = max;
        self
    }

    /// Sets the maximum single-block uncompressed size (clamped to [`MAX_BLOCK_SIZE`]).
    #[inline]
    pub const fn with_max_block_size(mut self, max: usize) -> Self {
        self.max_block_size = if max > MAX_BLOCK_SIZE {
            MAX_BLOCK_SIZE
        } else {
            max
        };
        self
    }

    /// Sets an expansion-ratio compression-bomb limit (`declared / compressed <= ratio`,
    /// applied whenever `declared > 4096` bytes so tiny inputs are never false-positived).
    #[inline]
    pub const fn with_max_expansion_ratio(mut self, ratio: Option<u32>) -> Self {
        self.max_expansion_ratio = ratio;
        self
    }

    /// Sets the maximum cumulative skippable/padding payload bytes allowed in a stream.
    #[inline]
    pub const fn with_max_skippable_bytes(mut self, max: u64) -> Self {
        self.max_skippable_bytes = max;
        self
    }

    /// Sets the maximum number of consecutive skippable/padding chunks allowed in a stream.
    #[inline]
    pub const fn with_max_skippable_chunks(mut self, max: usize) -> Self {
        self.max_skippable_chunks = max;
        self
    }

    /// Sets the maximum number of consecutive empty EOF chunks allowed in a stream.
    #[inline]
    pub const fn with_max_empty_streams(mut self, max: usize) -> Self {
        self.max_empty_streams = max;
        self
    }

    /// Configured maximum total uncompressed output size, if any.
    #[inline]
    pub const fn max_output_size(&self) -> Option<u64> {
        self.max_output_size
    }

    /// Configured maximum single-block uncompressed size.
    #[inline]
    pub const fn max_block_size(&self) -> usize {
        self.max_block_size
    }

    /// Configured maximum expansion ratio, if any.
    #[inline]
    pub const fn max_expansion_ratio(&self) -> Option<u32> {
        self.max_expansion_ratio
    }

    /// Configured maximum cumulative skippable/padding bytes per stream.
    #[inline]
    pub const fn max_skippable_bytes(&self) -> u64 {
        self.max_skippable_bytes
    }

    /// Configured maximum consecutive skippable/padding chunks per stream.
    #[inline]
    pub const fn max_skippable_chunks(&self) -> usize {
        self.max_skippable_chunks
    }

    /// Configured maximum consecutive empty EOF streams.
    #[inline]
    pub const fn max_empty_streams(&self) -> usize {
        self.max_empty_streams
    }

    /// Validates a single block's declared decoded length and compressed length against these limits.
    #[inline]
    pub const fn check_block(&self, compressed_len: usize, declared_len: usize) -> CoreResult<()> {
        if declared_len > self.max_block_size {
            return Err(Error::BlockSizeLimitExceeded {
                declared: declared_len,
                limit: self.max_block_size,
            });
        }
        let declared_u64 = declared_len as u64;
        if let Some(limit) = self.max_output_size
            && declared_u64 > limit
        {
            return Err(Error::OutputLimitExceeded {
                declared: declared_u64,
                limit,
            });
        }
        self.check_expansion(compressed_len, declared_u64)
    }

    /// Validates cumulative stream output and expansion ratio.
    #[inline]
    pub const fn check_stream_output(
        &self,
        compressed_so_far: usize,
        declared_total: u64,
    ) -> CoreResult<()> {
        if let Some(limit) = self.max_output_size
            && declared_total > limit
        {
            return Err(Error::OutputLimitExceeded {
                declared: declared_total,
                limit,
            });
        }
        self.check_expansion(compressed_so_far, declared_total)
    }

    #[inline]
    const fn check_expansion(&self, compressed_len: usize, declared: u64) -> CoreResult<()> {
        if let Some(max_ratio) = self.max_expansion_ratio
            && declared > EXPANSION_RATIO_FLOOR
        {
            let scaled = (compressed_len as u64).saturating_mul(max_ratio as u64);
            let allowed = if scaled > EXPANSION_RATIO_FLOOR {
                scaled
            } else {
                EXPANSION_RATIO_FLOOR
            };
            if declared > allowed {
                return Err(Error::ExpansionRatioExceeded {
                    compressed: compressed_len,
                    declared,
                    max_ratio,
                });
            }
        }
        Ok(())
    }
}

/// Estimated memory requirements for a decode or encode operation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub struct ResourceEstimate {
    peak_memory_bytes_est: usize,
    peak_memory_bytes_max: usize,
}

impl ResourceEstimate {
    /// Creates a new resource estimate.
    #[inline]
    pub const fn new(peak_memory_bytes_est: usize, peak_memory_bytes_max: usize) -> Self {
        Self {
            peak_memory_bytes_est,
            peak_memory_bytes_max,
        }
    }

    /// Expected peak working memory in bytes (excluding caller-owned output slice).
    #[inline]
    pub const fn peak_memory_bytes_est(&self) -> usize {
        self.peak_memory_bytes_est
    }

    /// Conservative upper bound on peak working memory in bytes (excluding caller-owned output slice).
    #[inline]
    pub const fn peak_memory_bytes_max(&self) -> usize {
        self.peak_memory_bytes_max
    }
}

/// Parsed MinLZ v1.1 block header.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub struct BlockHeader {
    format: BlockFormat,
    decoded_len: usize,
    body_offset: usize,
    simd_chunk_limit: Option<usize>,
}

impl BlockHeader {
    /// Returns the block format (`Literal`, `Classic`, or `Simd`).
    #[inline]
    pub const fn format(&self) -> BlockFormat {
        self.format
    }

    /// Returns the exact declared uncompressed byte length (`<= MAX_BLOCK_SIZE`).
    #[inline]
    pub const fn decoded_len(&self) -> usize {
        self.decoded_len
    }

    /// For `Simd` blocks, returns the declared chunk op limit (`1024..=32768`); `None` otherwise.
    #[inline]
    pub const fn simd_chunk_limit(&self) -> Option<usize> {
        self.simd_chunk_limit
    }

    /// Byte offset inside the block slice where the format-specific body begins.
    #[cfg(any(feature = "decode-classic", feature = "alloc"))]
    #[inline]
    pub(crate) const fn body_offset(&self) -> usize {
        self.body_offset
    }

    /// Estimates decoder working memory (excluding caller's output buffer) for this block.
    #[inline]
    pub const fn estimate_decode_memory(&self) -> ResourceEstimate {
        match self.format {
            BlockFormat::Literal | BlockFormat::Classic => ResourceEstimate::new(0, 0),
            BlockFormat::Simd => {
                let limit = match self.simd_chunk_limit {
                    Some(l) => l,
                    None => 32_768,
                };
                // 5 chunk buffers (tok, ll, offc, esc=2*limit) + PivCo ping-pong banks (~275 KiB)
                // + bounded literal buffer (<= decoded_len + 64).
                let fixed = 5 * limit + 300_000;
                let max = fixed.saturating_add(self.decoded_len).saturating_add(64);
                let est = fixed
                    .saturating_add(self.decoded_len / 2)
                    .saturating_add(64);
                ResourceEstimate::new(est, max)
            }
        }
    }
}

/// Parses the MinLZ v1.1 block header without allocating or decoding the payload.
///
/// Works in `core`-only `no_std` builds with zero heap allocation.
pub fn parse_block_header(src: &[u8]) -> CoreResult<BlockHeader> {
    if src.is_empty() {
        return Err(Error::InvalidHeader);
    }
    if src.len() == 1 {
        if src[0] == 0 {
            return Ok(BlockHeader {
                format: BlockFormat::Literal,
                decoded_len: 0,
                body_offset: 1,
                simd_chunk_limit: None,
            });
        }
        return Err(Error::InvalidHeader);
    }
    if src[0] != 0 {
        return Err(Error::InvalidHeader);
    }
    parse_block_header_without_indicator(&src[1..], 1, true)
}

/// Internal parser shared by standalone blocks (with leading `0x00`, `allow_literal = true`)
/// and `.mz` stream chunks `0x02`/`0x03`/`0x10` (without leading `0x00`, `allow_literal = false`).
pub(crate) fn parse_block_header_without_indicator(
    after_magic: &[u8],
    base_offset: usize,
    allow_literal: bool,
) -> CoreResult<BlockHeader> {
    let (v, n) = get_uvarint(after_magic).ok_or(Error::InvalidHeader)?;
    if v >= (1 << 24) {
        if n >= after_magic.len() || v > u32::MAX as u64 {
            return Err(Error::InvalidHeader);
        }
        let block_type = v >> 24;
        if block_type != BLOCK_TYPE_SIMD {
            return Err(Error::UnsupportedFeature(
                "unsupported MinLZ block type (e.g. v1.2 dictionary block)",
            ));
        }
        let size = (v & ((1 << 24) - 1)) as usize;
        if size == 0 || size > MAX_BLOCK_SIZE {
            return Err(Error::BlockSizeLimitExceeded {
                declared: size,
                limit: MAX_BLOCK_SIZE,
            });
        }
        let f = after_magic[n];
        if after_magic.len().saturating_add(MIN_SAVING) > size || (f & 0xe0) != 0 || (f & 7) > 6 {
            return Err(Error::InvalidHeader);
        }
        let limit = (1024usize << (f & 7)).min(65_535);
        return Ok(BlockHeader {
            format: BlockFormat::Simd,
            decoded_len: size,
            body_offset: base_offset + n,
            simd_chunk_limit: Some(limit),
        });
    }
    if v > MAX_BLOCK_SIZE as u64 {
        return Err(Error::BlockSizeLimitExceeded {
            declared: v as usize,
            limit: MAX_BLOCK_SIZE,
        });
    }
    let dlen = v as usize;
    let body = &after_magic[n..];
    if body.is_empty() {
        return Err(Error::InvalidHeader);
    }
    if dlen == 0 {
        if !allow_literal {
            return Err(Error::InvalidHeader);
        }
        if body.len() > MAX_BLOCK_SIZE {
            return Err(Error::BlockSizeLimitExceeded {
                declared: body.len(),
                limit: MAX_BLOCK_SIZE,
            });
        }
        return Ok(BlockHeader {
            format: BlockFormat::Literal,
            decoded_len: body.len(),
            body_offset: base_offset + n,
            simd_chunk_limit: None,
        });
    }
    if dlen < body.len() {
        return Err(Error::CorruptData(
            "compressed block larger than decoded size",
        ));
    }
    Ok(BlockHeader {
        format: BlockFormat::Classic,
        decoded_len: dlen,
        body_offset: base_offset + n,
        simd_chunk_limit: None,
    })
}

/// Returns the declared uncompressed length of a MinLZ block without allocating.
#[inline]
pub fn decoded_block_len(src: &[u8]) -> CoreResult<usize> {
    parse_block_header(src).map(|h| h.decoded_len)
}

/// Returns the worst-case compressed byte length for a single MinLZ block of `input_len` bytes,
/// or `None` if `input_len > MAX_BLOCK_SIZE`.
#[inline]
pub const fn max_encoded_block_len(input_len: usize) -> Option<usize> {
    if input_len > MAX_BLOCK_SIZE {
        None
    } else if input_len == 0 {
        Some(1)
    } else {
        Some(input_len + 2)
    }
}

/// Outcome of a slice-to-slice decompression operation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub struct DecodeOutcome {
    input_consumed: usize,
    output_written: usize,
}

impl DecodeOutcome {
    #[cfg(any(
        feature = "decode-classic",
        feature = "ext-rans-decode",
        feature = "alloc"
    ))]
    #[inline]
    pub(crate) const fn new(input_consumed: usize, output_written: usize) -> Self {
        Self {
            input_consumed,
            output_written,
        }
    }

    /// Number of compressed bytes consumed from `src`.
    #[inline]
    pub const fn input_consumed(&self) -> usize {
        self.input_consumed
    }

    /// Number of uncompressed bytes written into `dst`.
    #[inline]
    pub const fn output_written(&self) -> usize {
        self.output_written
    }
}
