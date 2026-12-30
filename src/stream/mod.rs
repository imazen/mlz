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
// Modifications by Imazen: Pure safe-Rust (`#![forbid(unsafe_code)]`), `no_std + alloc`,
// compression-bomb & DoS hardening (`Limits`), fallible allocations, `whereat` error traces,
// cooperative `how-far::Pulse` cancellation.

//! Wire-exact MinLZ v1.1 framed `.mz` stream encoding and decoding (SPEC §4).
//!
//! Supports:
//! - `0xff` Stream Identifier (magic `b"MinLz"` + block size log + `STREAM_FLAG_SIMD` +
//!   extension-byte validation, rejecting unsupported dictionary flags cleanly).
//! - `0x01` Uncompressed Data (masked CRC-32C).
//! - `0x02` Classic MinLZ Compressed Data (uncompressed masked CRC-32C).
//! - `0x03` Classic MinLZ Compressed Data (compressed masked CRC-32C over body after size varint).
//! - `0x10` MinLZ v1.1 SIMD Compressed Data (unmasked 64-bit XXH3 via `zenhash::xxh3_64`).
//! - `0x20` EOF marker (empty or single decoded-size varint), including concatenated streams.
//! - `0x40` Seek Index (`StreamIndex`) + `0x40..=0xbf` / `0xfe` skippable chunks (bounded by
//!   `Limits::max_skippable_bytes` and `Limits::max_skippable_chunks`).
//! - `std::io::{Read, Write}` adapters ([`StreamReader`], [`StreamWriter`]) when `std` is enabled.

#[cfg(feature = "std")]
mod concurrent;
pub(crate) mod crc32c;
mod index;
#[cfg(feature = "std")]
mod io;

pub use index::{CHUNK_TYPE_INDEX, LEGACY_INDEX_CHUNK, OffsetPair, StreamIndex};
#[cfg(all(
    feature = "std",
    any(feature = "encode-classic", feature = "encode-simd")
))]
pub use io::StreamWriter;
#[cfg(feature = "std")]
pub use io::{StreamReadSeeker, StreamReader};

use alloc::vec::Vec;
use how_far::Pulse;
use whereat::at;

use crate::block::BlockDecoder;
#[cfg(feature = "encode-simd")]
use crate::block::SimdOptions;
#[cfg(any(feature = "encode-classic", feature = "encode-simd"))]
use crate::block::{BlockEncoder, Level};
use crate::error::{
    BlockFormat, CoreResult, DecodeOutcome, Error, Limits, MAX_BLOCK_SIZE, Result,
    parse_block_header_without_indicator,
};
use crate::varint::get_uvarint;

/// Minimum allowed `.mz` stream block size (4 KiB).
pub const MIN_STREAM_BLOCK_SIZE: usize = 4 * 1024;
/// Default `.mz` stream block size (2 MiB, matching upstream MinLZ).
pub const DEFAULT_STREAM_BLOCK_SIZE: usize = 2 * 1024 * 1024;
/// Maximum allowed `.mz` stream block size (8 MiB).
pub const MAX_STREAM_BLOCK_SIZE: usize = MAX_BLOCK_SIZE;

pub(crate) const CHUNK_HEADER_SIZE: usize = 4;
pub(crate) const CHECKSUM_SIZE: usize = 4;
pub(crate) const SIMD_HASH_SIZE: usize = 8;
pub(crate) const MAX_STREAM_ID_LEN: usize = 16;
pub(crate) const MAX_BLOCK_LOG: u8 = 23;
pub(crate) const MAGIC_BODY: &[u8; 5] = b"MinLz";
pub(crate) const MAGIC_BODY_LEN: usize = 6;
#[cfg(any(feature = "encode-classic", feature = "encode-simd"))]
pub(crate) const STREAM_HEADER_LEN: usize = CHUNK_HEADER_SIZE + MAGIC_BODY_LEN;

pub(crate) const STREAM_FLAG_SIMD: u8 = 1 << 6;
pub(crate) const STREAM_FLAG_EXT: u8 = 1 << 7;
pub(crate) const STREAM_FLAG_DICT: u8 = 1 << 0;

/// Minimum user-defined skippable chunk ID (`0x80`).
pub const MIN_USER_SKIPPABLE_CHUNK: u8 = 0x80;
/// Maximum user-defined skippable chunk ID (`0xbf`).
pub const MAX_USER_SKIPPABLE_CHUNK: u8 = 0xbf;
/// Padding skippable chunk ID (`0xfe`).
pub const CHUNK_TYPE_PADDING: u8 = 0xfe;
/// Maximum payload length of a single user or padding chunk (`16 MiB - 1`).
pub const MAX_USER_CHUNK_SIZE: usize = (1 << 24) - 1;
/// Maximum stream alignment padding (`4 MiB`, matching Go `minio/minlz`).
pub const MAX_STREAM_PADDING: usize = 4 * 1024 * 1024;

pub(crate) const CHUNK_TYPE_UNCOMPRESSED: u8 = 0x01;
pub(crate) const CHUNK_TYPE_COMPRESSED: u8 = 0x02;
pub(crate) const CHUNK_TYPE_COMPRESSED_COMP_CRC: u8 = 0x03;
pub(crate) const CHUNK_TYPE_SIMD: u8 = 0x10;
pub(crate) const CHUNK_TYPE_EOF: u8 = 0x20;
pub(crate) const MAX_NON_SKIPPABLE_LOW: u8 = 0x3f;
pub(crate) const MIN_NON_SKIPPABLE_HIGH: u8 = 0xc0;
pub(crate) const MAX_NON_SKIPPABLE_HIGH: u8 = 0xfd;
pub(crate) const CHUNK_TYPE_STREAM_ID: u8 = 0xff;

#[cfg(not(any(feature = "decode-simd", feature = "encode-simd")))]
use zenhash as _;

/// Parsed `.mz` stream identifier (`0xff` chunk).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StreamHeader {
    max_block_size: usize,
    uses_simd: bool,
}

impl StreamHeader {
    /// Maximum uncompressed block size declared by this stream (`4 KiB..=8 MiB`).
    #[inline]
    pub const fn max_block_size(&self) -> usize {
        self.max_block_size
    }

    /// Whether this stream permits `0x10` MinLZ v1.1 SIMD compressed chunks.
    #[inline]
    pub const fn uses_simd(&self) -> bool {
        self.uses_simd
    }
}

#[inline]
pub(crate) const fn is_non_skippable(t: u8) -> bool {
    t <= MAX_NON_SKIPPABLE_LOW || (t >= MIN_NON_SKIPPABLE_HIGH && t <= MAX_NON_SKIPPABLE_HIGH)
}

#[inline]
pub(crate) const fn read_chunk_len(hdr_len: &[u8]) -> usize {
    (hdr_len[0] as usize) | ((hdr_len[1] as usize) << 8) | ((hdr_len[2] as usize) << 16)
}

#[cfg(any(feature = "encode-classic", feature = "encode-simd"))]
#[inline]
pub(crate) fn put_chunk_header(dst: &mut [u8], chunk_type: u8, len: usize) {
    dst[0] = chunk_type;
    dst[1] = len as u8;
    dst[2] = (len >> 8) as u8;
    dst[3] = (len >> 16) as u8;
}

#[cfg(any(feature = "encode-classic", feature = "encode-simd"))]
#[inline]
pub(crate) const fn block_size_indicator(block_size: usize) -> u8 {
    let bl = 64 - ((block_size - 1) as u64).leading_zeros() as u8;
    bl - 10
}

#[inline]
pub(crate) const fn block_size_from_indicator(indicator: u8) -> Option<usize> {
    let n = (indicator & 0x0f) + 10;
    if n > MAX_BLOCK_LOG {
        return None;
    }
    Some(1usize << n)
}

#[cfg(any(feature = "encode-classic", feature = "encode-simd"))]
pub(crate) fn make_stream_header(block_size: usize, simd: bool) -> [u8; STREAM_HEADER_LEN] {
    [
        CHUNK_TYPE_STREAM_ID,
        MAGIC_BODY_LEN as u8,
        0,
        0,
        MAGIC_BODY[0],
        MAGIC_BODY[1],
        MAGIC_BODY[2],
        MAGIC_BODY[3],
        MAGIC_BODY[4],
        block_size_indicator(block_size) | if simd { STREAM_FLAG_SIMD } else { 0 },
    ]
}

pub(crate) fn parse_stream_id_body(body: &[u8]) -> CoreResult<StreamHeader> {
    if body.len() > MAX_STREAM_ID_LEN {
        return Err(Error::UnsupportedFeature(
            "stream identifier exceeds supported length",
        ));
    }
    if body.len() < MAGIC_BODY_LEN {
        return Err(Error::InvalidHeader);
    }
    if &body[..MAGIC_BODY.len()] != MAGIC_BODY.as_slice() {
        return Err(Error::UnsupportedFeature("non-MinLZ stream magic"));
    }
    let info = body[MAGIC_BODY.len()];
    // Bits 4..=5 of the info byte are reserved in MinLZ v1.1.
    if (info & 0x30) != 0 {
        return Err(Error::UnsupportedFeature("reserved stream header flag"));
    }
    let ext = &body[MAGIC_BODY_LEN..];
    let mut n = 0usize;
    let mut more = (info & STREAM_FLAG_EXT) != 0;
    let mut has_dict = false;
    while more {
        let &e = ext.get(n).ok_or(Error::InvalidHeader)?;
        let flags = e & !STREAM_FLAG_EXT;
        if (flags & !STREAM_FLAG_DICT) != 0 || (n > 0 && flags != 0) {
            return Err(Error::UnsupportedFeature("unknown stream extension flag"));
        }
        more = (e & STREAM_FLAG_EXT) != 0;
        if !more && flags == 0 {
            return Err(Error::InvalidHeader);
        }
        has_dict |= flags != 0;
        n += 1;
    }
    if n != ext.len() {
        return Err(Error::InvalidHeader);
    }
    if has_dict {
        return Err(Error::UnsupportedFeature(
            "v1.2 dictionary streams are not supported",
        ));
    }
    let max_block_size = block_size_from_indicator(info).ok_or(Error::InvalidHeader)?;
    Ok(StreamHeader {
        max_block_size,
        uses_simd: (info & STREAM_FLAG_SIMD) != 0,
    })
}

/// Parses a `.mz` stream header from the beginning of `src` (a `0xff` chunk).
pub fn parse_stream_header(src: &[u8]) -> CoreResult<StreamHeader> {
    if src.len() < CHUNK_HEADER_SIZE {
        return Err(Error::InvalidHeader);
    }
    if src[0] != CHUNK_TYPE_STREAM_ID {
        return Err(Error::InvalidHeader);
    }
    let len = read_chunk_len(&src[1..4]);
    if src.len() < CHUNK_HEADER_SIZE + len {
        return Err(Error::InvalidHeader);
    }
    parse_stream_id_body(&src[CHUNK_HEADER_SIZE..CHUNK_HEADER_SIZE + len])
}

/// Validates and parses an optional EOF (`0x20`) payload declaring the stream's decoded size.
pub(crate) fn parse_eof_body(body: &[u8]) -> CoreResult<Option<u64>> {
    if body.is_empty() {
        return Ok(None);
    }
    if body.len() > 10 {
        return Err(Error::CorruptData("invalid EOF chunk length"));
    }
    let (v, n) = get_uvarint(body).ok_or(Error::CorruptData("invalid EOF size varint"))?;
    if n != body.len() {
        return Err(Error::CorruptData("trailing bytes in EOF chunk"));
    }
    Ok(Some(v))
}

/// Reusable `.mz` stream decoder with strict compression-bomb and DoS hardening.
///
/// Defaults to [`Limits::stream_default()`]:
/// - `max_output_size = Some(64 MiB)`
/// - `max_block_size = 8 MiB`
/// - `max_skippable_bytes = 16 MiB`
/// - `max_skippable_chunks = 1,024`
/// - `max_empty_streams = 16`
pub struct StreamDecoder {
    limits: Limits,
    verify_checksums: bool,
    block_decoder: BlockDecoder,
    #[cfg(feature = "decode-simd")]
    xxh3: Option<zenhash::Xxh3>,
}

impl Default for StreamDecoder {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

impl core::fmt::Debug for StreamDecoder {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("StreamDecoder")
            .field("limits", &self.limits)
            .field("verify_checksums", &self.verify_checksums)
            .finish_non_exhaustive()
    }
}

impl StreamDecoder {
    /// Creates a new stream decoder with safe default [`Limits::stream_default()`].
    #[inline]
    pub const fn new() -> Self {
        Self {
            limits: Limits::stream_default(),
            verify_checksums: true,
            block_decoder: BlockDecoder::new(),
            #[cfg(feature = "decode-simd")]
            xxh3: None,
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

    /// Enables or disables CRC-32C / XXH3-64 checksum verification (enabled by default).
    #[inline]
    pub const fn with_verify_checksums(mut self, verify: bool) -> Self {
        self.verify_checksums = verify;
        self
    }

    /// Returns the configured [`Limits`].
    #[inline]
    pub const fn limits(&self) -> Limits {
        self.limits
    }

    /// Decodes a complete `.mz` stream (including concatenated streams) into a newly allocated
    /// `Vec<u8>`.
    pub fn decode_to_vec(&mut self, src: &[u8], pulse: Option<&dyn Pulse>) -> Result<Vec<u8>> {
        let mut out = Vec::new();
        let mut target = OutputTarget::Vec(&mut out);
        self.decode_into_target(src, pulse, &mut target)?;
        Ok(out)
    }

    /// Decodes a complete `.mz` stream directly into `dst` using up to `concurrency` worker
    /// threads (`std::thread::scope`), enforcing all [`Limits`] up front before decoding.
    ///
    /// On any decode error, checksum mismatch, or cancellation, written bytes in `dst` are
    /// zeroed before returning `Err`. Falls back to sequential [`Self::decode_into`] when
    /// `concurrency <= 1`.
    #[cfg(feature = "std")]
    pub fn decode_into_concurrent(
        &mut self,
        src: &[u8],
        dst: &mut [u8],
        concurrency: usize,
        pulse: Option<&dyn Pulse>,
    ) -> Result<DecodeOutcome> {
        if concurrency <= 1 {
            return self.decode_into(src, dst, pulse);
        }
        concurrent::decode_into_concurrent(
            src,
            dst,
            &self.limits,
            self.verify_checksums,
            concurrency,
            pulse,
        )
    }

    /// Decodes a complete `.mz` stream into a single fallibly allocated `Vec<u8>` using up to
    /// `concurrency` worker threads.
    #[cfg(feature = "std")]
    pub fn decode_to_vec_concurrent(
        &mut self,
        src: &[u8],
        concurrency: usize,
        pulse: Option<&dyn Pulse>,
    ) -> Result<Vec<u8>> {
        if concurrency <= 1 {
            return self.decode_to_vec(src, pulse);
        }
        concurrent::decode_to_vec_concurrent(
            src,
            &self.limits,
            self.verify_checksums,
            concurrency,
            pulse,
        )
    }

    /// Decodes a complete `.mz` stream directly into `dst`, returning exact bytes consumed and
    /// produced with zero intermediate copy buffer.
    ///
    /// On error (including checksum mismatch), any partially decoded bytes of the failing chunk
    /// are cleared before returning `Err`.
    pub fn decode_into(
        &mut self,
        src: &[u8],
        dst: &mut [u8],
        pulse: Option<&dyn Pulse>,
    ) -> Result<DecodeOutcome> {
        let mut target = OutputTarget::Slice { dst, written: 0 };
        let consumed = self.decode_into_target(src, pulse, &mut target)?;
        let written = target.written();
        Ok(DecodeOutcome::new(consumed, written))
    }

    /// Core zero-copy chunk state machine shared by `decode_to_vec` and `decode_into`.
    fn decode_into_target(
        &mut self,
        src: &[u8],
        pulse: Option<&dyn Pulse>,
        target: &mut OutputTarget<'_>,
    ) -> Result<usize> {
        if src.is_empty() {
            return Err(at!(Error::CorruptData("empty stream")));
        }

        let limits = self.limits;
        let verify = self.verify_checksums;
        let mut pos = 0usize;
        let mut header: Option<StreamHeader> = None;
        let mut started = false;
        let mut expect_eof = false;
        let mut stream_decoded = 0u64;
        let mut total_decoded = 0u64;
        let mut skippable_bytes = 0u64;
        let mut skippable_chunks = 0usize;
        let mut empty_streams = 0usize;

        while pos < src.len() {
            if let Some(p) = pulse {
                p.check().map_err(|r| at!(Error::Stopped(r)))?;
            }
            if src.len() - pos < CHUNK_HEADER_SIZE {
                return Err(at!(Error::CorruptData("truncated chunk header")));
            }
            let chunk_type = src[pos];
            let chunk_len = read_chunk_len(&src[pos + 1..pos + 4]);
            pos += CHUNK_HEADER_SIZE;
            if src.len() - pos < chunk_len {
                return Err(at!(Error::CorruptData("truncated chunk payload")));
            }
            let payload = &src[pos..pos + chunk_len];
            pos += chunk_len;

            if header.is_none() {
                match chunk_type {
                    CHUNK_TYPE_STREAM_ID => {
                        let h = parse_stream_id_body(payload).map_err(|e| at!(e))?;
                        if h.max_block_size > limits.max_block_size() {
                            return Err(at!(Error::BlockSizeLimitExceeded {
                                declared: h.max_block_size,
                                limit: limits.max_block_size(),
                            }));
                        }
                        header = Some(h);
                        started = true;
                        expect_eof = true;
                        stream_decoded = 0;
                        continue;
                    }
                    CHUNK_TYPE_EOF => {
                        let declared = parse_eof_body(payload).map_err(|e| at!(e))?;
                        if let Some(d) = declared
                            && d != 0
                        {
                            return Err(at!(Error::CorruptData(
                                "EOF size mismatch on empty stream"
                            )));
                        }
                        empty_streams = empty_streams.saturating_add(1);
                        if empty_streams > limits.max_empty_streams() {
                            return Err(at!(Error::SkippableLimitExceeded));
                        }
                        started = true;
                        expect_eof = false;
                        continue;
                    }
                    t if started && !is_non_skippable(t) => {
                        skippable_chunks = skippable_chunks.saturating_add(1);
                        skippable_bytes =
                            skippable_bytes.saturating_add((CHUNK_HEADER_SIZE + chunk_len) as u64);
                        if skippable_chunks > limits.max_skippable_chunks()
                            || skippable_bytes > limits.max_skippable_bytes()
                        {
                            return Err(at!(Error::SkippableLimitExceeded));
                        }
                        continue;
                    }
                    _ => return Err(at!(Error::InvalidHeader)),
                }
            }

            let cur_hdr = header.expect("header checked above");
            let max_blk = cur_hdr.max_block_size.min(limits.max_block_size());

            match chunk_type {
                CHUNK_TYPE_STREAM_ID => {
                    return Err(at!(Error::CorruptData(
                        "unexpected stream identifier before EOF chunk"
                    )));
                }
                CHUNK_TYPE_EOF => {
                    let declared = parse_eof_body(payload).map_err(|e| at!(e))?;
                    if let Some(d) = declared
                        && d != stream_decoded
                    {
                        return Err(at!(Error::CorruptData("EOF decoded size mismatch")));
                    }
                    if stream_decoded == 0 {
                        empty_streams = empty_streams.saturating_add(1);
                        if empty_streams > limits.max_empty_streams() {
                            return Err(at!(Error::SkippableLimitExceeded));
                        }
                    } else {
                        empty_streams = 0;
                    }
                    header = None;
                    expect_eof = false;
                    stream_decoded = 0;
                }
                CHUNK_TYPE_UNCOMPRESSED => {
                    if payload.len() < CHECKSUM_SIZE {
                        return Err(at!(Error::CorruptData("truncated uncompressed chunk")));
                    }
                    let expected = u32::from_le_bytes(payload[..CHECKSUM_SIZE].try_into().unwrap());
                    let data = &payload[CHECKSUM_SIZE..];
                    if data.len() > max_blk {
                        return Err(at!(Error::BlockSizeLimitExceeded {
                            declared: data.len(),
                            limit: max_blk,
                        }));
                    }
                    total_decoded =
                        check_cumulative_limits(&limits, total_decoded, data.len(), pos)
                            .map_err(|e| at!(e))?;
                    if verify && crc32c::masked_crc32c(data) != expected {
                        return Err(at!(Error::ChecksumMismatch));
                    }
                    let slot = target.reserve_slot(data.len()).map_err(|e| at!(e))?;
                    slot.copy_from_slice(data);
                    target.commit(data.len());
                    stream_decoded += data.len() as u64;
                }
                CHUNK_TYPE_COMPRESSED | CHUNK_TYPE_COMPRESSED_COMP_CRC => {
                    if payload.len() < CHECKSUM_SIZE + 1 {
                        return Err(at!(Error::CorruptData("truncated compressed chunk")));
                    }
                    let expected = u32::from_le_bytes(payload[..CHECKSUM_SIZE].try_into().unwrap());
                    let block_bytes = &payload[CHECKSUM_SIZE..];
                    let bhdr = parse_block_header_without_indicator(block_bytes, 0, false)
                        .map_err(|e| at!(e))?;
                    if bhdr.format() != BlockFormat::Classic {
                        return Err(at!(Error::CorruptData(
                            "non-classic block in classic stream chunk"
                        )));
                    }
                    let dlen = bhdr.decoded_len();
                    if dlen > max_blk {
                        return Err(at!(Error::BlockSizeLimitExceeded {
                            declared: dlen,
                            limit: max_blk,
                        }));
                    }
                    limits
                        .check_block(payload.len(), dlen)
                        .map_err(|e| at!(e))?;
                    total_decoded = check_cumulative_limits(&limits, total_decoded, dlen, pos)
                        .map_err(|e| at!(e))?;
                    if verify && chunk_type == CHUNK_TYPE_COMPRESSED_COMP_CRC {
                        let body = &block_bytes[bhdr.body_offset()..];
                        if crc32c::masked_crc32c(body) != expected {
                            return Err(at!(Error::ChecksumMismatch));
                        }
                    }
                    let slot = target.reserve_slot(dlen).map_err(|e| at!(e))?;
                    self.block_decoder.set_max_block_size(max_blk);
                    if let Err(err) =
                        self.block_decoder
                            .decode_body_into(bhdr, block_bytes, slot, pulse)
                    {
                        target.rollback(dlen);
                        return Err(err);
                    }
                    if verify
                        && chunk_type == CHUNK_TYPE_COMPRESSED
                        && crc32c::masked_crc32c(slot) != expected
                    {
                        target.rollback(dlen);
                        return Err(at!(Error::ChecksumMismatch));
                    }
                    target.commit(dlen);
                    stream_decoded += dlen as u64;
                }
                CHUNK_TYPE_SIMD => {
                    if !cur_hdr.uses_simd {
                        return Err(at!(Error::CorruptData(
                            "SIMD chunk in stream without SIMD flag"
                        )));
                    }
                    if payload.len() < SIMD_HASH_SIZE + 2 {
                        return Err(at!(Error::CorruptData("truncated SIMD chunk")));
                    }
                    let expected =
                        u64::from_le_bytes(payload[..SIMD_HASH_SIZE].try_into().unwrap());
                    let block_bytes = &payload[SIMD_HASH_SIZE..];
                    let bhdr = parse_block_header_without_indicator(block_bytes, 0, false)
                        .map_err(|e| at!(e))?;
                    if bhdr.format() != BlockFormat::Simd {
                        return Err(at!(Error::CorruptData(
                            "non-SIMD block in 0x10 SIMD stream chunk"
                        )));
                    }
                    let dlen = bhdr.decoded_len();
                    if dlen > max_blk {
                        return Err(at!(Error::BlockSizeLimitExceeded {
                            declared: dlen,
                            limit: max_blk,
                        }));
                    }
                    limits
                        .check_block(payload.len(), dlen)
                        .map_err(|e| at!(e))?;
                    let next_total = check_cumulative_limits(&limits, total_decoded, dlen, pos)
                        .map_err(|e| at!(e))?;
                    #[cfg(feature = "decode-simd")]
                    {
                        total_decoded = next_total;
                        let body = &block_bytes[bhdr.body_offset()..];
                        let prescan = crate::block::simd_decode::prescan_simd_block(body, dlen)
                            .map_err(|e| at!(e))?;
                        let slot = target.reserve_slot(dlen).map_err(|e| at!(e))?;
                        self.block_decoder.set_max_block_size(max_blk);
                        if verify {
                            let h = self.xxh3.get_or_insert_with(zenhash::Xxh3::new);
                            h.reset();
                            if let Err(err) = self.block_decoder.decode_simd_prescanned_with(
                                body,
                                slot,
                                prescan,
                                pulse,
                                |chunk| h.update(chunk),
                            ) {
                                target.rollback(dlen);
                                return Err(err);
                            }
                            if h.digest() != expected {
                                target.rollback(dlen);
                                return Err(at!(Error::ChecksumMismatch));
                            }
                        } else if let Err(err) = self.block_decoder.decode_simd_prescanned_with(
                            body,
                            slot,
                            prescan,
                            pulse,
                            |_| {},
                        ) {
                            target.rollback(dlen);
                            return Err(err);
                        }
                        target.commit(dlen);
                        stream_decoded += dlen as u64;
                    }
                    #[cfg(not(feature = "decode-simd"))]
                    {
                        let _ = (expected, next_total);
                        return Err(at!(Error::UnsupportedBlockFormat(BlockFormat::Simd)));
                    }
                }
                t if is_non_skippable(t) => {
                    return Err(at!(Error::UnsupportedChunk(t)));
                }
                _ => {
                    // 0x40..=0xbf skippable chunks (including 0x40 Seek Index) and 0xfe padding.
                    skippable_chunks = skippable_chunks.saturating_add(1);
                    skippable_bytes =
                        skippable_bytes.saturating_add((CHUNK_HEADER_SIZE + chunk_len) as u64);
                    if skippable_chunks > limits.max_skippable_chunks()
                        || skippable_bytes > limits.max_skippable_bytes()
                    {
                        return Err(at!(Error::SkippableLimitExceeded));
                    }
                }
            }
        }

        if expect_eof || !started {
            return Err(at!(Error::CorruptData("missing EOF chunk")));
        }
        Ok(pos)
    }
}

/// Zero-copy output destination for [`StreamDecoder::decode_into`] and
/// [`StreamDecoder::decode_to_vec`].
enum OutputTarget<'a> {
    Slice { dst: &'a mut [u8], written: usize },
    Vec(&'a mut Vec<u8>),
}

impl OutputTarget<'_> {
    #[inline]
    fn written(&self) -> usize {
        match self {
            Self::Slice { written, .. } => *written,
            Self::Vec(v) => v.len(),
        }
    }

    #[inline]
    fn reserve_slot(&mut self, len: usize) -> CoreResult<&mut [u8]> {
        match self {
            Self::Slice { dst, written } => {
                let end = written.checked_add(len).ok_or(Error::InsufficientSpace {
                    needed: usize::MAX,
                    available: dst.len(),
                })?;
                if end > dst.len() {
                    return Err(Error::InsufficientSpace {
                        needed: end,
                        available: dst.len(),
                    });
                }
                Ok(&mut dst[*written..end])
            }
            Self::Vec(v) => {
                v.try_reserve(len).map_err(|_| Error::AllocationFailed)?;
                let start = v.len();
                v.resize(start + len, 0);
                Ok(&mut v[start..start + len])
            }
        }
    }

    #[inline]
    fn commit(&mut self, len: usize) {
        if let Self::Slice { written, .. } = self {
            *written += len;
        }
    }

    #[cold]
    fn rollback(&mut self, len: usize) {
        match self {
            Self::Slice { dst, written } => {
                if let Some(slot) = dst.get_mut(*written..*written + len) {
                    slot.fill(0);
                }
            }
            Self::Vec(v) => {
                let new_len = v.len().saturating_sub(len);
                v.truncate(new_len);
            }
        }
    }
}

#[inline]
pub(crate) fn check_cumulative_limits(
    limits: &Limits,
    current_total: u64,
    add: usize,
    compressed_so_far: usize,
) -> CoreResult<u64> {
    let next = current_total
        .checked_add(add as u64)
        .ok_or(Error::OutputLimitExceeded {
            declared: u64::MAX,
            limit: limits.max_output_size().unwrap_or(u64::MAX),
        })?;
    limits.check_stream_output(compressed_so_far, next)?;
    Ok(next)
}

#[cfg(feature = "std")]
#[inline]
pub(crate) fn ensure_scratch(buf: &mut Vec<u8>, need: usize) -> CoreResult<()> {
    if buf.len() < need {
        buf.try_reserve(need - buf.len())
            .map_err(|_| Error::AllocationFailed)?;
        buf.resize(need, 0);
    }
    Ok(())
}

/// Appends zero-filled `0xfe` padding chunk(s) so `current_total + added` is a multiple of `align`.
#[cfg(any(feature = "encode-classic", feature = "encode-simd"))]
pub(crate) fn append_padding_chunks(
    dst: &mut Vec<u8>,
    current_total: u64,
    align: usize,
) -> CoreResult<()> {
    if align <= 1 {
        return Ok(());
    }
    let align_u64 = align as u64;
    let rem = current_total % align_u64;
    if rem == 0 {
        return Ok(());
    }
    let mut need = align_u64 - rem;
    while need < CHUNK_HEADER_SIZE as u64 {
        need = need
            .checked_add(align_u64)
            .ok_or(Error::InvalidConfig("padding alignment overflow"))?;
    }
    let mut remaining = usize::try_from(need).map_err(|_| Error::AllocationFailed)?;
    dst.try_reserve(remaining)
        .map_err(|_| Error::AllocationFailed)?;
    while remaining > 0 {
        let max_frame = CHUNK_HEADER_SIZE + MAX_USER_CHUNK_SIZE;
        let frame_len = if remaining <= max_frame {
            remaining
        } else {
            let max_first = remaining - CHUNK_HEADER_SIZE;
            max_frame.min(max_first)
        };
        let payload_len = frame_len - CHUNK_HEADER_SIZE;
        let mut hdr = [0u8; CHUNK_HEADER_SIZE];
        put_chunk_header(&mut hdr, CHUNK_TYPE_PADDING, payload_len);
        dst.extend_from_slice(&hdr);
        dst.resize(dst.len() + payload_len, 0);
        remaining -= frame_len;
    }
    Ok(())
}

/// Configuration builder for `.mz` stream encoding.
#[cfg(any(feature = "encode-classic", feature = "encode-simd"))]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StreamConfig {
    level: Level,
    block_size: usize,
    #[cfg(feature = "encode-simd")]
    simd_options: SimdOptions,
    append_index: bool,
    compressed_crc: bool,
    uncompressed_only: bool,
    padding: usize,
    pub(crate) concurrency: usize,
}

#[cfg(any(feature = "encode-classic", feature = "encode-simd"))]
impl Default for StreamConfig {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(any(feature = "encode-classic", feature = "encode-simd"))]
impl StreamConfig {
    /// Creates default stream configuration (`FastestSimd` when `encode-simd` is enabled,
    /// otherwise `Fastest`; `2 MiB` blocks; no index).
    #[inline]
    pub const fn new() -> Self {
        #[cfg(feature = "encode-simd")]
        let default_level = Level::FastestSimd;
        #[cfg(not(feature = "encode-simd"))]
        let default_level = Level::Fastest;
        Self {
            level: default_level,
            block_size: DEFAULT_STREAM_BLOCK_SIZE,
            #[cfg(feature = "encode-simd")]
            simd_options: SimdOptions::new(),
            append_index: false,
            compressed_crc: false,
            uncompressed_only: false,
            padding: 1,
            concurrency: 1,
        }
    }

    /// Sets the block compression [`Level`].
    #[inline]
    pub const fn with_level(mut self, level: Level) -> Self {
        self.level = level;
        self
    }

    /// Sets the maximum uncompressed block size (`4 KiB..=8 MiB`, rounded up to power of two in
    /// the stream identifier).
    #[inline]
    pub const fn with_block_size(mut self, block_size: usize) -> Self {
        self.block_size = block_size;
        self
    }

    /// Sets advanced MinLZ v1.1 SIMD encoder options.
    #[cfg(feature = "encode-simd")]
    #[inline]
    pub const fn with_simd_options(mut self, options: SimdOptions) -> Self {
        self.simd_options = options;
        self
    }

    /// Appends a wire-exact `0x40` seek index after the `0x20` EOF chunk.
    #[inline]
    pub const fn with_index(mut self, append_index: bool) -> Self {
        self.append_index = append_index;
        self
    }

    /// For Classic MinLZ chunks, emits `0x03` (compressed-body CRC) instead of `0x02`
    /// (uncompressed-data CRC). Ignored for SIMD levels.
    #[inline]
    pub const fn with_compressed_crc(mut self, compressed_crc: bool) -> Self {
        self.compressed_crc = compressed_crc;
        self
    }

    /// Emits `0x01` Uncompressed chunks only (still framed with CRC-32C and `0x20` EOF).
    #[inline]
    pub const fn with_uncompressed_only(mut self, uncompressed_only: bool) -> Self {
        self.uncompressed_only = uncompressed_only;
        self
    }

    /// Pads the encoded stream with `0xfe` padding chunk(s) so total output size is a multiple
    /// of `align` bytes (`1..=4 MiB`, default `1` = no padding). Matches Go `WriterPadding`
    /// (placed before any `0x40` seek index so the index trailer remains at EOF).
    #[inline]
    pub const fn with_padding(mut self, align: usize) -> Self {
        self.padding = align;
        self
    }

    /// Sets worker thread count for multi-block stream encoding (`1` = sequential; `> 1` uses
    /// `std::thread::scope` when `std` is enabled and produces wire-identical output).
    #[inline]
    pub const fn with_concurrency(mut self, threads: usize) -> Self {
        self.concurrency = threads;
        self
    }

    /// Returns the configured compression level.
    #[inline]
    pub const fn level(&self) -> Level {
        self.level
    }

    /// Returns the configured block size.
    #[inline]
    pub const fn block_size(&self) -> usize {
        self.block_size
    }

    /// Returns the configured output alignment padding (`1` = disabled).
    #[inline]
    pub const fn padding(&self) -> usize {
        self.padding
    }

    /// Returns the configured encoder worker concurrency.
    #[inline]
    pub const fn concurrency(&self) -> usize {
        self.concurrency
    }

    #[inline]
    pub(crate) const fn uses_simd(&self) -> bool {
        !self.uncompressed_only && self.level.is_simd()
    }

    pub(crate) fn validate(&self) -> CoreResult<()> {
        if !(MIN_STREAM_BLOCK_SIZE..=MAX_STREAM_BLOCK_SIZE).contains(&self.block_size) {
            return Err(Error::InvalidConfig(
                "stream block_size must be in 4 KiB..=8 MiB",
            ));
        }
        if self.padding == 0 || self.padding > MAX_STREAM_PADDING {
            return Err(Error::InvalidConfig("stream padding must be in 1..=4 MiB"));
        }
        if !self.uncompressed_only {
            self.level.check_enabled()?;
        }
        Ok(())
    }
}

/// Reusable `.mz` stream encoder.
#[cfg(any(feature = "encode-classic", feature = "encode-simd"))]
pub struct StreamEncoder {
    config: StreamConfig,
    block_encoder: BlockEncoder,
    block_buf: Vec<u8>,
}

#[cfg(any(feature = "encode-classic", feature = "encode-simd"))]
impl core::fmt::Debug for StreamEncoder {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("StreamEncoder")
            .field("config", &self.config)
            .finish_non_exhaustive()
    }
}

#[cfg(any(feature = "encode-classic", feature = "encode-simd"))]
impl StreamEncoder {
    /// Creates a new stream encoder with `config`.
    ///
    /// Prefer [`StreamEncoder::try_new`] to validate `config` and check that `config.level()` is
    /// enabled in this build at construction time.
    pub fn new(config: StreamConfig) -> Self {
        #[cfg(feature = "encode-simd")]
        let block_encoder = BlockEncoder::new(config.level).with_simd_options(config.simd_options);
        #[cfg(not(feature = "encode-simd"))]
        let block_encoder = BlockEncoder::new(config.level);
        Self {
            config,
            block_encoder,
            block_buf: Vec::new(),
        }
    }

    /// Creates a new stream encoder with `config`, validating `block_size`, `padding`, and that
    /// `config.level()` is enabled in this build up front.
    pub fn try_new(config: StreamConfig) -> Result<Self> {
        config.validate().map_err(|e| at!(e))?;
        Ok(Self::new(config))
    }

    /// Returns the active [`StreamConfig`].
    #[inline]
    pub const fn config(&self) -> StreamConfig {
        self.config
    }

    /// Encodes `src` as a complete wire-exact `.mz` stream.
    pub fn encode_to_vec(&mut self, src: &[u8], pulse: Option<&dyn Pulse>) -> Result<Vec<u8>> {
        let (out, _) = self.encode_with_index(src, pulse)?;
        Ok(out)
    }

    /// Encodes `src` as a complete `.mz` stream and optionally returns the generated
    /// [`StreamIndex`] (populated for non-empty inputs when `with_index(true)` is configured).
    pub fn encode_with_index(
        &mut self,
        src: &[u8],
        pulse: Option<&dyn Pulse>,
    ) -> Result<(Vec<u8>, Option<StreamIndex>)> {
        let mut out = Vec::new();
        let idx = self.encode_into(src, &mut out, pulse)?;
        Ok((out, idx))
    }

    /// Encodes `src` as a wire-exact `.mz` stream, appending to `out` (which can be cleared and
    /// reused across calls for zero steady-state allocations).
    pub fn encode_into(
        &mut self,
        src: &[u8],
        out: &mut Vec<u8>,
        pulse: Option<&dyn Pulse>,
    ) -> Result<Option<StreamIndex>> {
        self.config.validate().map_err(|e| at!(e))?;
        if let Some(p) = pulse {
            p.check().map_err(|r| at!(Error::Stopped(r)))?;
        }
        if src.is_empty() {
            // Wire-exact empty stream: bare 0x20 EOF chunk (matches Go minio/minlz).
            let start = out.len();
            out.try_reserve(CHUNK_HEADER_SIZE)
                .map_err(|_| at!(Error::AllocationFailed))?;
            out.extend_from_slice(&[CHUNK_TYPE_EOF, 0, 0, 0]);
            append_padding_chunks(out, (out.len() - start) as u64, self.config.padding)
                .map_err(|e| at!(e))?;
            return Ok(None);
        }

        let start = out.len();
        let simd = self.config.uses_simd();
        let hdr = make_stream_header(self.config.block_size, simd);
        out.try_reserve(STREAM_HEADER_LEN + src.len().min(self.config.block_size) + 64)
            .map_err(|_| at!(Error::AllocationFailed))?;
        out.extend_from_slice(&hdr);

        let mut index = self
            .config
            .append_index
            .then(|| StreamIndex::new(self.config.block_size as u64));

        let mut uncomp_off = 0u64;
        #[cfg(feature = "std")]
        let used_concurrent = if self.config.concurrency > 1 && src.len() > self.config.block_size {
            let blocks: Vec<&[u8]> = src.chunks(self.config.block_size).collect();
            let batch_size = (self.config.concurrency * 4).max(4);
            for batch in blocks.chunks(batch_size) {
                concurrent::encode_blocks_concurrent(
                    self.config,
                    batch,
                    out,
                    start,
                    &mut index,
                    &mut uncomp_off,
                    pulse,
                )?;
            }
            true
        } else {
            false
        };
        #[cfg(not(feature = "std"))]
        let used_concurrent = false;

        if !used_concurrent {
            for chunk in src.chunks(self.config.block_size) {
                if let Some(p) = pulse {
                    p.check().map_err(|r| at!(Error::Stopped(r)))?;
                }
                if let Some(idx) = index.as_mut() {
                    idx.add((out.len() - start) as u64, uncomp_off)?;
                }
                self.encode_single_chunk(out, chunk, pulse)?;
                uncomp_off += chunk.len() as u64;
            }
        }

        // Mandatory 0x20 EOF chunk.
        out.try_reserve(CHUNK_HEADER_SIZE)
            .map_err(|_| at!(Error::AllocationFailed))?;
        out.extend_from_slice(&[CHUNK_TYPE_EOF, 0, 0, 0]);

        if let Some(mut idx) = index {
            let comp_total = if self.config.padding <= 1 {
                Some((out.len() - start) as u64)
            } else {
                None
            };
            let mut idx_bytes = Vec::new();
            idx.append_to(&mut idx_bytes, Some(uncomp_off), comp_total)?;
            let total_with_idx = (out.len() - start + idx_bytes.len()) as u64;
            append_padding_chunks(out, total_with_idx, self.config.padding).map_err(|e| at!(e))?;
            out.try_reserve(idx_bytes.len())
                .map_err(|_| at!(Error::AllocationFailed))?;
            out.extend_from_slice(&idx_bytes);
            return Ok(Some(idx));
        }

        append_padding_chunks(out, (out.len() - start) as u64, self.config.padding)
            .map_err(|e| at!(e))?;
        Ok(None)
    }

    pub(crate) fn encode_single_chunk(
        &mut self,
        out: &mut Vec<u8>,
        src: &[u8],
        pulse: Option<&dyn Pulse>,
    ) -> Result<()> {
        if !self.config.uncompressed_only {
            self.block_buf.clear();
            let n = self
                .block_encoder
                .encode_stream_body(&mut self.block_buf, src, pulse)
                .map_err(|e| at!(e))?;
            if n > 0 {
                let body = &self.block_buf[..n];
                if self.config.uses_simd() {
                    let hash = zenhash::xxh3_64(src);
                    let chunk_len = SIMD_HASH_SIZE + n;
                    out.try_reserve(CHUNK_HEADER_SIZE + chunk_len)
                        .map_err(|_| at!(Error::AllocationFailed))?;
                    let mut hdr = [0u8; CHUNK_HEADER_SIZE];
                    put_chunk_header(&mut hdr, CHUNK_TYPE_SIMD, chunk_len);
                    out.extend_from_slice(&hdr);
                    out.extend_from_slice(&hash.to_le_bytes());
                    out.extend_from_slice(body);
                    return Ok(());
                } else {
                    let (chunk_type, crc) = if self.config.compressed_crc {
                        let (_, var_len) = get_uvarint(body)
                            .ok_or_else(|| at!(Error::CorruptData("encoded header varint")))?;
                        (
                            CHUNK_TYPE_COMPRESSED_COMP_CRC,
                            crc32c::masked_crc32c(&body[var_len..]),
                        )
                    } else {
                        (CHUNK_TYPE_COMPRESSED, crc32c::masked_crc32c(src))
                    };
                    let chunk_len = CHECKSUM_SIZE + n;
                    out.try_reserve(CHUNK_HEADER_SIZE + chunk_len)
                        .map_err(|_| at!(Error::AllocationFailed))?;
                    let mut hdr = [0u8; CHUNK_HEADER_SIZE];
                    put_chunk_header(&mut hdr, chunk_type, chunk_len);
                    out.extend_from_slice(&hdr);
                    out.extend_from_slice(&crc.to_le_bytes());
                    out.extend_from_slice(body);
                    return Ok(());
                }
            }
        }

        // Uncompressed chunk `0x01` fallback (with masked CRC-32C).
        let crc = crc32c::masked_crc32c(src);
        let chunk_len = CHECKSUM_SIZE + src.len();
        out.try_reserve(CHUNK_HEADER_SIZE + chunk_len)
            .map_err(|_| at!(Error::AllocationFailed))?;
        let mut hdr = [0u8; CHUNK_HEADER_SIZE];
        put_chunk_header(&mut hdr, CHUNK_TYPE_UNCOMPRESSED, chunk_len);
        out.extend_from_slice(&hdr);
        out.extend_from_slice(&crc.to_le_bytes());
        out.extend_from_slice(src);
        Ok(())
    }
}

/// One-shot `.mz` stream compression using `level`.
#[cfg(any(feature = "encode-classic", feature = "encode-simd"))]
#[inline]
pub fn compress_stream(src: &[u8], level: Level) -> Result<Vec<u8>> {
    StreamEncoder::new(StreamConfig::new().with_level(level)).encode_to_vec(src, None)
}

/// One-shot `.mz` stream decompression enforcing `max_output_size` (plus default skippable &
/// empty-stream DoS limits).
#[inline]
pub fn decompress_stream(src: &[u8], max_output_size: u64) -> Result<Vec<u8>> {
    StreamDecoder::new()
        .with_max_output_size(Some(max_output_size))
        .decode_to_vec(src, None)
}
