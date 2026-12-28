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

//! Standard-library `std::io::{Read, Write}` adapters for `.mz` streams.

use alloc::boxed::Box;
use alloc::vec::Vec;
use core::sync::atomic::{AtomicBool, Ordering};
use std::io::{self, Read, Seek, SeekFrom, Write};
use std::sync::{Mutex, PoisonError};

use crate::block::BlockDecoder;
use crate::error::{BlockFormat, Error, Limits, parse_block_header_without_indicator};
use crate::stream::StreamIndex;
#[cfg(any(feature = "encode-classic", feature = "encode-simd"))]
use crate::stream::{StreamConfig, StreamEncoder};

use super::{
    CHECKSUM_SIZE, CHUNK_HEADER_SIZE, CHUNK_TYPE_COMPRESSED, CHUNK_TYPE_COMPRESSED_COMP_CRC,
    CHUNK_TYPE_EOF, CHUNK_TYPE_SIMD, CHUNK_TYPE_STREAM_ID, CHUNK_TYPE_UNCOMPRESSED,
    MAX_STREAM_ID_LEN, MAX_USER_SKIPPABLE_CHUNK, MIN_USER_SKIPPABLE_CHUNK, SIMD_HASH_SIZE,
    StreamHeader, check_cumulative_limits, crc32c, ensure_scratch, is_non_skippable,
    parse_eof_body, parse_stream_id_body, read_chunk_len,
};
#[cfg(any(feature = "encode-classic", feature = "encode-simd"))]
use super::{
    CHUNK_TYPE_PADDING, MAX_USER_CHUNK_SIZE, append_padding_chunks, concurrent, make_stream_header,
    put_chunk_header,
};

type UserChunkCb = Box<dyn FnMut(&[u8]) -> io::Result<()> + Send>;

fn map_mlz_err(err: Error) -> io::Error {
    let kind = match err {
        Error::UnsupportedFeature(_)
        | Error::UnsupportedBlockFormat(_)
        | Error::UnsupportedChunk(_) => io::ErrorKind::Unsupported,
        Error::AllocationFailed => io::ErrorKind::OutOfMemory,
        Error::Stopped(_) => io::ErrorKind::Interrupted,
        _ => io::ErrorKind::InvalidData,
    };
    io::Error::new(kind, err)
}

enum ChunkReady {
    Eof,
    Buffered,
    Direct(usize),
}

/// Streaming `.mz` reader implementing [`std::io::Read`] with bounded memory and full [`Limits`]
/// enforcement.
///
/// Errors are sticky: once a corrupt chunk, checksum failure, or limit violation occurs, later
/// reads return the same error kind rather than resuming mid-stream.
pub struct StreamReader<R> {
    inner: R,
    limits: Limits,
    verify_checksums: bool,
    ignore_stream_identifier: bool,
    user_chunk_cbs: Vec<(u8, UserChunkCb)>,
    block_decoder: BlockDecoder,
    #[cfg(feature = "decode-simd")]
    xxh3: zenhash::Xxh3,
    in_buf: Vec<u8>,
    decoded: Vec<u8>,
    decoded_len: usize,
    decoded_pos: usize,
    header: Option<StreamHeader>,
    started: bool,
    expect_eof: bool,
    finished: bool,
    compressed_read: u64,
    stream_decoded: u64,
    total_decoded: u64,
    skippable_bytes: u64,
    skippable_chunks: usize,
    empty_streams: usize,
    sticky_err: Option<(io::ErrorKind, alloc::string::String)>,
}

impl<R> core::fmt::Debug for StreamReader<R> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("StreamReader")
            .field("limits", &self.limits)
            .field("verify_checksums", &self.verify_checksums)
            .field("ignore_stream_identifier", &self.ignore_stream_identifier)
            .field("header", &self.header)
            .field("total_decoded", &self.total_decoded)
            .field("finished", &self.finished)
            .finish_non_exhaustive()
    }
}

impl<R: Read> StreamReader<R> {
    /// Wraps `inner` with safe default [`Limits::stream_default()`].
    #[inline]
    pub fn new(inner: R) -> Self {
        Self {
            inner,
            limits: Limits::stream_default(),
            verify_checksums: true,
            ignore_stream_identifier: false,
            user_chunk_cbs: Vec::new(),
            block_decoder: BlockDecoder::new(),
            #[cfg(feature = "decode-simd")]
            xxh3: zenhash::Xxh3::new(),
            in_buf: Vec::new(),
            decoded: Vec::new(),
            decoded_len: 0,
            decoded_pos: 0,
            header: None,
            started: false,
            expect_eof: false,
            finished: false,
            compressed_read: 0,
            stream_decoded: 0,
            total_decoded: 0,
            skippable_bytes: 0,
            skippable_chunks: 0,
            empty_streams: 0,
            sticky_err: None,
        }
    }

    /// Configures resource and compression-bomb [`Limits`].
    #[inline]
    pub fn with_limits(mut self, limits: Limits) -> Self {
        self.limits = limits;
        self
    }

    /// Convenience setter for [`Limits::with_max_output_size`].
    #[inline]
    pub fn with_max_output_size(mut self, max: Option<u64>) -> Self {
        self.limits = self.limits.with_max_output_size(max);
        self
    }

    /// Returns the configured [`Limits`].
    #[inline]
    pub const fn limits(&self) -> Limits {
        self.limits
    }

    /// Enables or disables CRC-32C / XXH3-64 checksum verification (enabled by default).
    #[inline]
    pub fn with_verify_checksums(mut self, verify: bool) -> Self {
        self.verify_checksums = verify;
        self
    }

    /// Allows reading chunks mid-stream without first seeing a `0xff` stream identifier chunk
    /// (matches Go `ReaderIgnoreStreamIdentifier`).
    #[inline]
    pub fn with_ignore_stream_identifier(mut self, ignore: bool) -> Self {
        self.ignore_stream_identifier = ignore;
        self
    }

    /// Registers a callback for user skippable chunk `id` (`0x80..=0xbf`, matching Go
    /// `ReaderUserChunkCB`). Skippable chunks remain subject to [`Limits`].
    pub fn with_user_chunk_cb<F>(mut self, id: u8, cb: F) -> io::Result<Self>
    where
        F: FnMut(&[u8]) -> io::Result<()> + Send + 'static,
    {
        if !(MIN_USER_SKIPPABLE_CHUNK..=MAX_USER_SKIPPABLE_CHUNK).contains(&id) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                Error::InvalidConfig("user chunk callback ID must be in 0x80..=0xbf"),
            ));
        }
        if let Some((_, existing)) = self.user_chunk_cbs.iter_mut().find(|(k, _)| *k == id) {
            *existing = Box::new(cb);
        } else {
            self.user_chunk_cbs.push((id, Box::new(cb)));
        }
        Ok(self)
    }

    /// Resets the reader to read from `inner`, retaining already-allocated scratch buffers.
    pub fn reset(&mut self, inner: R) {
        self.inner = inner;
        self.reset_state(None, 0, false);
    }

    fn reset_state(&mut self, header: Option<StreamHeader>, stream_decoded: u64, mid_stream: bool) {
        self.decoded_len = 0;
        self.decoded_pos = 0;
        self.header = header;
        self.started = mid_stream;
        self.expect_eof = mid_stream;
        self.finished = false;
        self.compressed_read = 0;
        self.stream_decoded = stream_decoded;
        self.total_decoded = 0;
        self.skippable_bytes = 0;
        self.skippable_chunks = 0;
        self.empty_streams = 0;
        self.sticky_err = None;
    }

    /// Advances the stream by `n` uncompressed bytes without copying into a caller buffer
    /// (matches Go `Reader::Skip`). Returns `UnexpectedEof` if the stream ends before `n` bytes.
    pub fn skip(&mut self, mut n: u64) -> io::Result<()> {
        if let Some((kind, ref msg)) = self.sticky_err {
            return Err(io::Error::new(kind, msg.clone()));
        }
        while n > 0 {
            let avail = (self.decoded_len - self.decoded_pos) as u64;
            if avail > 0 {
                let take = avail.min(n);
                self.decoded_pos += take as usize;
                n -= take;
                continue;
            }
            if self.finished {
                return Err(io::Error::new(
                    io::ErrorKind::UnexpectedEof,
                    Error::CorruptData("skip past end of stream"),
                ));
            }
            match self.next_chunk(&mut []) {
                Ok(ChunkReady::Eof) => {
                    return Err(io::Error::new(
                        io::ErrorKind::UnexpectedEof,
                        Error::CorruptData("skip past end of stream"),
                    ));
                }
                Ok(ChunkReady::Buffered) => {}
                Ok(ChunkReady::Direct(_)) => unreachable!("empty direct_dst cannot direct-decode"),
                Err(e) => return Err(self.fail(e)),
            }
        }
        Ok(())
    }

    /// Decodes the remainder of this `.mz` stream into `dst` using up to `concurrency` worker
    /// threads (`std::thread::scope`, matching Go `Reader::DecodeConcurrent`), returning total
    /// uncompressed bytes written.
    pub fn decode_concurrent<W: Write>(
        &mut self,
        mut dst: W,
        concurrency: usize,
    ) -> io::Result<u64> {
        if let Some((kind, ref msg)) = self.sticky_err {
            return Err(io::Error::new(kind, msg.clone()));
        }
        let mut written = 0u64;
        if self.decoded_pos < self.decoded_len {
            let slice = &self.decoded[self.decoded_pos..self.decoded_len];
            dst.write_all(slice)?;
            written += slice.len() as u64;
            self.decoded_pos = self.decoded_len;
        }
        if self.finished {
            return Ok(written);
        }
        if concurrency <= 1 {
            let copied = io::copy(self, &mut dst)?;
            return Ok(written + copied);
        }

        let batch_cap = (concurrency * 2).max(2);
        let verify = self.verify_checksums;
        loop {
            let mut batch: Vec<PendingChunk> = Vec::new();
            let mut hit_eof = false;
            while batch.len() < batch_cap {
                match self.read_next_pending_chunk() {
                    Ok(Some(job)) => batch.push(job),
                    Ok(None) => {
                        hit_eof = true;
                        break;
                    }
                    Err(e) => return Err(self.fail(e)),
                }
            }
            if batch.is_empty() {
                break;
            }
            let decoded_batch = match decode_pending_batch(&batch, verify, concurrency) {
                Ok(v) => v,
                Err(e) => return Err(self.fail(e)),
            };
            for out in decoded_batch {
                dst.write_all(&out)?;
                written = written.saturating_add(out.len() as u64);
            }
            if hit_eof {
                break;
            }
        }
        Ok(written)
    }

    /// Borrows the underlying reader.
    #[inline]
    pub fn get_ref(&self) -> &R {
        &self.inner
    }

    /// Unwraps the underlying reader.
    #[inline]
    pub fn into_inner(self) -> R {
        self.inner
    }

    fn fail(&mut self, err: io::Error) -> io::Error {
        self.sticky_err = Some((err.kind(), alloc::format!("{err}")));
        err
    }

    fn read_header_or_eof(&mut self, buf: &mut [u8; CHUNK_HEADER_SIZE]) -> io::Result<bool> {
        let mut off = 0usize;
        while off < CHUNK_HEADER_SIZE {
            match self.inner.read(&mut buf[off..]) {
                Ok(0) => {
                    if off == 0 && !self.expect_eof && self.started {
                        return Ok(false);
                    }
                    return Err(io::Error::new(
                        io::ErrorKind::UnexpectedEof,
                        Error::CorruptData("unexpected EOF in stream"),
                    ));
                }
                Ok(n) => off += n,
                Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
                Err(e) => return Err(e),
            }
        }
        self.compressed_read = self
            .compressed_read
            .saturating_add(CHUNK_HEADER_SIZE as u64);
        Ok(true)
    }

    fn read_exact_checked(&mut self, buf: &mut [u8]) -> io::Result<()> {
        let mut off = 0usize;
        while off < buf.len() {
            match self.inner.read(&mut buf[off..]) {
                Ok(0) => {
                    return Err(io::Error::new(
                        io::ErrorKind::UnexpectedEof,
                        Error::CorruptData("unexpected EOF in stream chunk"),
                    ));
                }
                Ok(n) => off += n,
                Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
                Err(e) => return Err(e),
            }
        }
        self.compressed_read = self.compressed_read.saturating_add(buf.len() as u64);
        Ok(())
    }

    fn skip_exact(&mut self, mut n: usize) -> io::Result<()> {
        let mut discard = [0u8; 4096];
        while n > 0 {
            let take = n.min(discard.len());
            self.read_exact_checked(&mut discard[..take])?;
            n -= take;
        }
        Ok(())
    }

    fn next_chunk(&mut self, direct_dst: &mut [u8]) -> io::Result<ChunkReady> {
        loop {
            let mut hdr = [0u8; CHUNK_HEADER_SIZE];
            if !self.read_header_or_eof(&mut hdr)? {
                self.finished = true;
                return Ok(ChunkReady::Eof);
            }
            let chunk_type = hdr[0];
            let chunk_len = read_chunk_len(&hdr[1..4]);

            if self.header.is_none() {
                match chunk_type {
                    CHUNK_TYPE_STREAM_ID => {
                        if chunk_len > MAX_STREAM_ID_LEN {
                            return Err(map_mlz_err(Error::UnsupportedFeature(
                                "stream identifier exceeds supported length",
                            )));
                        }
                        let mut body = [0u8; MAX_STREAM_ID_LEN];
                        self.read_exact_checked(&mut body[..chunk_len])?;
                        let h = parse_stream_id_body(&body[..chunk_len]).map_err(map_mlz_err)?;
                        if h.max_block_size > self.limits.max_block_size() {
                            return Err(map_mlz_err(Error::BlockSizeLimitExceeded {
                                declared: h.max_block_size,
                                limit: self.limits.max_block_size(),
                            }));
                        }
                        self.header = Some(h);
                        self.started = true;
                        self.expect_eof = true;
                        self.stream_decoded = 0;
                        continue;
                    }
                    CHUNK_TYPE_EOF => {
                        if chunk_len > 10 {
                            return Err(map_mlz_err(Error::CorruptData(
                                "invalid EOF chunk length",
                            )));
                        }
                        let mut body = [0u8; 10];
                        self.read_exact_checked(&mut body[..chunk_len])?;
                        let declared = parse_eof_body(&body[..chunk_len]).map_err(map_mlz_err)?;
                        if let Some(d) = declared
                            && d != 0
                        {
                            return Err(map_mlz_err(Error::CorruptData(
                                "EOF size mismatch on empty stream",
                            )));
                        }
                        self.empty_streams = self.empty_streams.saturating_add(1);
                        if self.empty_streams > self.limits.max_empty_streams() {
                            return Err(map_mlz_err(Error::SkippableLimitExceeded));
                        }
                        self.started = true;
                        self.expect_eof = false;
                        continue;
                    }
                    t if self.started && !is_non_skippable(t) => {
                        self.handle_skippable(t, chunk_len)?;
                        continue;
                    }
                    _ if self.ignore_stream_identifier => {
                        self.header = Some(StreamHeader {
                            max_block_size: self.limits.max_block_size(),
                            uses_simd: true,
                        });
                        self.started = true;
                        self.expect_eof = true;
                        self.stream_decoded = 0;
                    }
                    _ => return Err(map_mlz_err(Error::InvalidHeader)),
                }
            }

            let cur_hdr = self.header.expect("header checked above");
            let max_blk = cur_hdr.max_block_size.min(self.limits.max_block_size());

            match chunk_type {
                CHUNK_TYPE_STREAM_ID => {
                    return Err(map_mlz_err(Error::CorruptData(
                        "unexpected stream identifier before EOF chunk",
                    )));
                }
                CHUNK_TYPE_EOF => {
                    if chunk_len > 10 {
                        return Err(map_mlz_err(Error::CorruptData("invalid EOF chunk length")));
                    }
                    let mut body = [0u8; 10];
                    self.read_exact_checked(&mut body[..chunk_len])?;
                    let declared = parse_eof_body(&body[..chunk_len]).map_err(map_mlz_err)?;
                    if let Some(d) = declared
                        && d != self.stream_decoded
                    {
                        return Err(map_mlz_err(Error::CorruptData("EOF decoded size mismatch")));
                    }
                    if self.stream_decoded == 0 {
                        self.empty_streams = self.empty_streams.saturating_add(1);
                        if self.empty_streams > self.limits.max_empty_streams() {
                            return Err(map_mlz_err(Error::SkippableLimitExceeded));
                        }
                    } else {
                        self.empty_streams = 0;
                    }
                    self.header = None;
                    self.expect_eof = false;
                    self.stream_decoded = 0;
                    continue;
                }
                CHUNK_TYPE_UNCOMPRESSED => {
                    if chunk_len < CHECKSUM_SIZE {
                        return Err(map_mlz_err(Error::CorruptData(
                            "truncated uncompressed chunk",
                        )));
                    }
                    let data_len = chunk_len - CHECKSUM_SIZE;
                    if data_len > max_blk {
                        return Err(map_mlz_err(Error::BlockSizeLimitExceeded {
                            declared: data_len,
                            limit: max_blk,
                        }));
                    }
                    let mut crc_bytes = [0u8; CHECKSUM_SIZE];
                    self.read_exact_checked(&mut crc_bytes)?;
                    let expected = u32::from_le_bytes(crc_bytes);
                    let comp_so_far =
                        usize::try_from(self.compressed_read.saturating_add(data_len as u64))
                            .unwrap_or(usize::MAX);
                    self.total_decoded = check_cumulative_limits(
                        &self.limits,
                        self.total_decoded,
                        data_len,
                        comp_so_far,
                    )
                    .map_err(map_mlz_err)?;
                    if data_len > 0 && data_len <= direct_dst.len() {
                        let dst = &mut direct_dst[..data_len];
                        let mut c = 0u32;
                        for piece in dst.chunks_mut(255 * 1024) {
                            if let Err(e) = self.read_exact_checked(piece) {
                                dst.fill(0);
                                return Err(e);
                            }
                            if self.verify_checksums {
                                c = crc32c::crc32c_update(c, piece);
                            }
                        }
                        if self.verify_checksums && crc32c::mask_crc32c(c) != expected {
                            dst.fill(0);
                            return Err(map_mlz_err(Error::ChecksumMismatch));
                        }
                        self.stream_decoded += data_len as u64;
                        return Ok(ChunkReady::Direct(data_len));
                    }
                    ensure_scratch(&mut self.decoded, data_len).map_err(map_mlz_err)?;
                    let mut c = 0u32;
                    let mut tmp = core::mem::take(&mut self.decoded);
                    let mut read_res = Ok(());
                    for piece in tmp[..data_len].chunks_mut(255 * 1024) {
                        if let Err(e) = self.read_exact_checked(piece) {
                            read_res = Err(e);
                            break;
                        }
                        if self.verify_checksums {
                            c = crc32c::crc32c_update(c, piece);
                        }
                    }
                    self.decoded = tmp;
                    read_res?;
                    if self.verify_checksums && crc32c::mask_crc32c(c) != expected {
                        return Err(map_mlz_err(Error::ChecksumMismatch));
                    }
                    self.stream_decoded += data_len as u64;
                    self.decoded_len = data_len;
                    self.decoded_pos = 0;
                    if data_len > 0 {
                        return Ok(ChunkReady::Buffered);
                    }
                }
                CHUNK_TYPE_COMPRESSED | CHUNK_TYPE_COMPRESSED_COMP_CRC => {
                    if chunk_len < CHECKSUM_SIZE + 1 || chunk_len > max_blk + CHECKSUM_SIZE + 16 {
                        return Err(map_mlz_err(Error::CorruptData(
                            "invalid compressed chunk size",
                        )));
                    }
                    ensure_scratch(&mut self.in_buf, chunk_len).map_err(map_mlz_err)?;
                    let mut tmp = core::mem::take(&mut self.in_buf);
                    let read_res = self.read_exact_checked(&mut tmp[..chunk_len]);
                    self.in_buf = tmp;
                    read_res?;

                    let payload = &self.in_buf[..chunk_len];
                    let expected = u32::from_le_bytes(payload[..CHECKSUM_SIZE].try_into().unwrap());
                    let block_bytes = &payload[CHECKSUM_SIZE..];
                    let bhdr = parse_block_header_without_indicator(block_bytes, 0, false)
                        .map_err(map_mlz_err)?;
                    if bhdr.format() != BlockFormat::Classic {
                        return Err(map_mlz_err(Error::CorruptData(
                            "non-classic block in classic stream chunk",
                        )));
                    }
                    let dlen = bhdr.decoded_len();
                    if dlen > max_blk {
                        return Err(map_mlz_err(Error::BlockSizeLimitExceeded {
                            declared: dlen,
                            limit: max_blk,
                        }));
                    }
                    self.limits
                        .check_block(payload.len(), dlen)
                        .map_err(map_mlz_err)?;
                    self.total_decoded = check_cumulative_limits(
                        &self.limits,
                        self.total_decoded,
                        dlen,
                        usize::try_from(self.compressed_read).unwrap_or(usize::MAX),
                    )
                    .map_err(map_mlz_err)?;
                    if self.verify_checksums
                        && chunk_type == CHUNK_TYPE_COMPRESSED_COMP_CRC
                        && crc32c::masked_crc32c(&block_bytes[bhdr.body_offset()..]) != expected
                    {
                        return Err(map_mlz_err(Error::ChecksumMismatch));
                    }
                    if dlen > 0 && dlen <= direct_dst.len() {
                        let dst = &mut direct_dst[..dlen];
                        self.block_decoder.set_max_block_size(max_blk);
                        if let Err(e) =
                            self.block_decoder
                                .decode_body_into(bhdr, block_bytes, dst, None)
                        {
                            dst.fill(0);
                            return Err(map_mlz_err(e.decompose().0));
                        }
                        if self.verify_checksums
                            && chunk_type == CHUNK_TYPE_COMPRESSED
                            && crc32c::masked_crc32c(dst) != expected
                        {
                            dst.fill(0);
                            return Err(map_mlz_err(Error::ChecksumMismatch));
                        }
                        self.stream_decoded += dlen as u64;
                        return Ok(ChunkReady::Direct(dlen));
                    }
                    ensure_scratch(&mut self.decoded, dlen).map_err(map_mlz_err)?;
                    self.block_decoder.set_max_block_size(max_blk);
                    self.block_decoder
                        .decode_body_into(bhdr, block_bytes, &mut self.decoded[..dlen], None)
                        .map_err(|e| map_mlz_err(e.decompose().0))?;
                    if self.verify_checksums
                        && chunk_type == CHUNK_TYPE_COMPRESSED
                        && crc32c::masked_crc32c(&self.decoded[..dlen]) != expected
                    {
                        return Err(map_mlz_err(Error::ChecksumMismatch));
                    }
                    self.stream_decoded += dlen as u64;
                    self.decoded_len = dlen;
                    self.decoded_pos = 0;
                    if dlen > 0 {
                        return Ok(ChunkReady::Buffered);
                    }
                }
                CHUNK_TYPE_SIMD => {
                    if !cur_hdr.uses_simd {
                        return Err(map_mlz_err(Error::CorruptData(
                            "SIMD chunk in stream without SIMD flag",
                        )));
                    }
                    if chunk_len < SIMD_HASH_SIZE + 2 || chunk_len > max_blk + SIMD_HASH_SIZE + 16 {
                        return Err(map_mlz_err(Error::CorruptData("invalid SIMD chunk size")));
                    }
                    ensure_scratch(&mut self.in_buf, chunk_len).map_err(map_mlz_err)?;
                    let mut tmp = core::mem::take(&mut self.in_buf);
                    let read_res = self.read_exact_checked(&mut tmp[..chunk_len]);
                    self.in_buf = tmp;
                    read_res?;

                    let payload = &self.in_buf[..chunk_len];
                    let expected =
                        u64::from_le_bytes(payload[..SIMD_HASH_SIZE].try_into().unwrap());
                    let block_bytes = &payload[SIMD_HASH_SIZE..];
                    let bhdr = parse_block_header_without_indicator(block_bytes, 0, false)
                        .map_err(map_mlz_err)?;
                    if bhdr.format() != BlockFormat::Simd {
                        return Err(map_mlz_err(Error::CorruptData(
                            "non-SIMD block in 0x10 SIMD stream chunk",
                        )));
                    }
                    let dlen = bhdr.decoded_len();
                    if dlen > max_blk {
                        return Err(map_mlz_err(Error::BlockSizeLimitExceeded {
                            declared: dlen,
                            limit: max_blk,
                        }));
                    }
                    self.limits
                        .check_block(payload.len(), dlen)
                        .map_err(map_mlz_err)?;
                    self.total_decoded = check_cumulative_limits(
                        &self.limits,
                        self.total_decoded,
                        dlen,
                        usize::try_from(self.compressed_read).unwrap_or(usize::MAX),
                    )
                    .map_err(map_mlz_err)?;
                    #[cfg(feature = "decode-simd")]
                    {
                        let body = &block_bytes[bhdr.body_offset()..];
                        let prescan = crate::block::simd_decode::prescan_simd_block(body, dlen)
                            .map_err(map_mlz_err)?;
                        self.block_decoder.set_max_block_size(max_blk);
                        let direct = dlen > 0 && dlen <= direct_dst.len();
                        let dst = if direct {
                            &mut direct_dst[..dlen]
                        } else {
                            ensure_scratch(&mut self.decoded, dlen).map_err(map_mlz_err)?;
                            &mut self.decoded[..dlen]
                        };
                        if self.verify_checksums {
                            self.xxh3.reset();
                            let h = &mut self.xxh3;
                            if let Err(e) = self.block_decoder.decode_simd_prescanned_with(
                                body,
                                dst,
                                prescan,
                                None,
                                |chunk| h.update(chunk),
                            ) {
                                if direct {
                                    dst.fill(0);
                                }
                                return Err(map_mlz_err(e.decompose().0));
                            }
                            if h.digest() != expected {
                                if direct {
                                    dst.fill(0);
                                }
                                return Err(map_mlz_err(Error::ChecksumMismatch));
                            }
                        } else if let Err(e) = self.block_decoder.decode_simd_prescanned_with(
                            body,
                            dst,
                            prescan,
                            None,
                            |_| {},
                        ) {
                            if direct {
                                dst.fill(0);
                            }
                            return Err(map_mlz_err(e.decompose().0));
                        }
                        self.stream_decoded += dlen as u64;
                        if direct {
                            return Ok(ChunkReady::Direct(dlen));
                        }
                        self.decoded_len = dlen;
                        self.decoded_pos = 0;
                        if dlen > 0 {
                            return Ok(ChunkReady::Buffered);
                        }
                    }
                    #[cfg(not(feature = "decode-simd"))]
                    {
                        let _ = expected;
                        return Err(map_mlz_err(Error::UnsupportedBlockFormat(
                            BlockFormat::Simd,
                        )));
                    }
                }
                t if is_non_skippable(t) => {
                    return Err(map_mlz_err(Error::UnsupportedChunk(t)));
                }
                t => {
                    self.handle_skippable(t, chunk_len)?;
                }
            }
        }
    }

    fn handle_skippable(&mut self, chunk_type: u8, chunk_len: usize) -> io::Result<()> {
        self.account_skippable(chunk_len)?;
        if let Some(pos) = self
            .user_chunk_cbs
            .iter()
            .position(|(k, _)| *k == chunk_type)
        {
            ensure_scratch(&mut self.in_buf, chunk_len).map_err(map_mlz_err)?;
            let mut tmp = core::mem::take(&mut self.in_buf);
            let read_res = self.read_exact_checked(&mut tmp[..chunk_len]);
            let cb_res = match read_res {
                Ok(()) => (self.user_chunk_cbs[pos].1)(&tmp[..chunk_len]),
                Err(e) => Err(e),
            };
            self.in_buf = tmp;
            return cb_res;
        }
        self.skip_exact(chunk_len)
    }

    fn read_next_pending_chunk(&mut self) -> io::Result<Option<PendingChunk>> {
        loop {
            let mut hdr = [0u8; CHUNK_HEADER_SIZE];
            if !self.read_header_or_eof(&mut hdr)? {
                self.finished = true;
                return Ok(None);
            }
            let chunk_type = hdr[0];
            let chunk_len = read_chunk_len(&hdr[1..4]);

            if self.header.is_none() {
                match chunk_type {
                    CHUNK_TYPE_STREAM_ID => {
                        if chunk_len > MAX_STREAM_ID_LEN {
                            return Err(map_mlz_err(Error::UnsupportedFeature(
                                "stream identifier exceeds supported length",
                            )));
                        }
                        let mut body = [0u8; MAX_STREAM_ID_LEN];
                        self.read_exact_checked(&mut body[..chunk_len])?;
                        let h = parse_stream_id_body(&body[..chunk_len]).map_err(map_mlz_err)?;
                        if h.max_block_size > self.limits.max_block_size() {
                            return Err(map_mlz_err(Error::BlockSizeLimitExceeded {
                                declared: h.max_block_size,
                                limit: self.limits.max_block_size(),
                            }));
                        }
                        self.header = Some(h);
                        self.started = true;
                        self.expect_eof = true;
                        self.stream_decoded = 0;
                        continue;
                    }
                    CHUNK_TYPE_EOF => {
                        if chunk_len > 10 {
                            return Err(map_mlz_err(Error::CorruptData(
                                "invalid EOF chunk length",
                            )));
                        }
                        let mut body = [0u8; 10];
                        self.read_exact_checked(&mut body[..chunk_len])?;
                        let declared = parse_eof_body(&body[..chunk_len]).map_err(map_mlz_err)?;
                        if let Some(d) = declared
                            && d != 0
                        {
                            return Err(map_mlz_err(Error::CorruptData(
                                "EOF size mismatch on empty stream",
                            )));
                        }
                        self.empty_streams = self.empty_streams.saturating_add(1);
                        if self.empty_streams > self.limits.max_empty_streams() {
                            return Err(map_mlz_err(Error::SkippableLimitExceeded));
                        }
                        self.started = true;
                        self.expect_eof = false;
                        continue;
                    }
                    t if self.started && !is_non_skippable(t) => {
                        self.handle_skippable(t, chunk_len)?;
                        continue;
                    }
                    _ if self.ignore_stream_identifier => {
                        self.header = Some(StreamHeader {
                            max_block_size: self.limits.max_block_size(),
                            uses_simd: true,
                        });
                        self.started = true;
                        self.expect_eof = true;
                        self.stream_decoded = 0;
                    }
                    _ => return Err(map_mlz_err(Error::InvalidHeader)),
                }
            }

            let cur_hdr = self.header.expect("header checked above");
            let max_blk = cur_hdr.max_block_size.min(self.limits.max_block_size());

            match chunk_type {
                CHUNK_TYPE_STREAM_ID => {
                    return Err(map_mlz_err(Error::CorruptData(
                        "unexpected stream identifier before EOF chunk",
                    )));
                }
                CHUNK_TYPE_EOF => {
                    if chunk_len > 10 {
                        return Err(map_mlz_err(Error::CorruptData("invalid EOF chunk length")));
                    }
                    let mut body = [0u8; 10];
                    self.read_exact_checked(&mut body[..chunk_len])?;
                    let declared = parse_eof_body(&body[..chunk_len]).map_err(map_mlz_err)?;
                    if let Some(d) = declared
                        && d != self.stream_decoded
                    {
                        return Err(map_mlz_err(Error::CorruptData("EOF decoded size mismatch")));
                    }
                    if self.stream_decoded == 0 {
                        self.empty_streams = self.empty_streams.saturating_add(1);
                        if self.empty_streams > self.limits.max_empty_streams() {
                            return Err(map_mlz_err(Error::SkippableLimitExceeded));
                        }
                    } else {
                        self.empty_streams = 0;
                    }
                    self.header = None;
                    self.expect_eof = false;
                    self.stream_decoded = 0;
                }
                CHUNK_TYPE_UNCOMPRESSED => {
                    if chunk_len < CHECKSUM_SIZE {
                        return Err(map_mlz_err(Error::CorruptData(
                            "truncated uncompressed chunk",
                        )));
                    }
                    let data_len = chunk_len - CHECKSUM_SIZE;
                    if data_len > max_blk {
                        return Err(map_mlz_err(Error::BlockSizeLimitExceeded {
                            declared: data_len,
                            limit: max_blk,
                        }));
                    }
                    let mut payload = Vec::new();
                    payload
                        .try_reserve_exact(chunk_len)
                        .map_err(|_| map_mlz_err(Error::AllocationFailed))?;
                    payload.resize(chunk_len, 0);
                    self.read_exact_checked(&mut payload)?;
                    self.total_decoded = check_cumulative_limits(
                        &self.limits,
                        self.total_decoded,
                        data_len,
                        usize::try_from(self.compressed_read).unwrap_or(usize::MAX),
                    )
                    .map_err(map_mlz_err)?;
                    self.stream_decoded += data_len as u64;
                    if data_len > 0 || self.verify_checksums {
                        return Ok(Some(PendingChunk {
                            chunk_type,
                            payload,
                            dlen: data_len,
                            max_blk,
                        }));
                    }
                }
                CHUNK_TYPE_COMPRESSED | CHUNK_TYPE_COMPRESSED_COMP_CRC => {
                    if chunk_len < CHECKSUM_SIZE + 1 || chunk_len > max_blk + CHECKSUM_SIZE + 16 {
                        return Err(map_mlz_err(Error::CorruptData(
                            "invalid compressed chunk size",
                        )));
                    }
                    let mut payload = Vec::new();
                    payload
                        .try_reserve_exact(chunk_len)
                        .map_err(|_| map_mlz_err(Error::AllocationFailed))?;
                    payload.resize(chunk_len, 0);
                    self.read_exact_checked(&mut payload)?;
                    let bhdr =
                        parse_block_header_without_indicator(&payload[CHECKSUM_SIZE..], 0, false)
                            .map_err(map_mlz_err)?;
                    if bhdr.format() != BlockFormat::Classic {
                        return Err(map_mlz_err(Error::CorruptData(
                            "non-classic block in classic stream chunk",
                        )));
                    }
                    let dlen = bhdr.decoded_len();
                    if dlen > max_blk {
                        return Err(map_mlz_err(Error::BlockSizeLimitExceeded {
                            declared: dlen,
                            limit: max_blk,
                        }));
                    }
                    self.limits
                        .check_block(payload.len(), dlen)
                        .map_err(map_mlz_err)?;
                    self.total_decoded = check_cumulative_limits(
                        &self.limits,
                        self.total_decoded,
                        dlen,
                        usize::try_from(self.compressed_read).unwrap_or(usize::MAX),
                    )
                    .map_err(map_mlz_err)?;
                    self.stream_decoded += dlen as u64;
                    return Ok(Some(PendingChunk {
                        chunk_type,
                        payload,
                        dlen,
                        max_blk,
                    }));
                }
                CHUNK_TYPE_SIMD => {
                    if !cur_hdr.uses_simd {
                        return Err(map_mlz_err(Error::CorruptData(
                            "SIMD chunk in stream without SIMD flag",
                        )));
                    }
                    if chunk_len < SIMD_HASH_SIZE + 2 || chunk_len > max_blk + SIMD_HASH_SIZE + 16 {
                        return Err(map_mlz_err(Error::CorruptData("invalid SIMD chunk size")));
                    }
                    let mut payload = Vec::new();
                    payload
                        .try_reserve_exact(chunk_len)
                        .map_err(|_| map_mlz_err(Error::AllocationFailed))?;
                    payload.resize(chunk_len, 0);
                    self.read_exact_checked(&mut payload)?;
                    let bhdr =
                        parse_block_header_without_indicator(&payload[SIMD_HASH_SIZE..], 0, false)
                            .map_err(map_mlz_err)?;
                    if bhdr.format() != BlockFormat::Simd {
                        return Err(map_mlz_err(Error::CorruptData(
                            "non-SIMD block in 0x10 SIMD stream chunk",
                        )));
                    }
                    let dlen = bhdr.decoded_len();
                    if dlen > max_blk {
                        return Err(map_mlz_err(Error::BlockSizeLimitExceeded {
                            declared: dlen,
                            limit: max_blk,
                        }));
                    }
                    self.limits
                        .check_block(payload.len(), dlen)
                        .map_err(map_mlz_err)?;
                    self.total_decoded = check_cumulative_limits(
                        &self.limits,
                        self.total_decoded,
                        dlen,
                        usize::try_from(self.compressed_read).unwrap_or(usize::MAX),
                    )
                    .map_err(map_mlz_err)?;
                    #[cfg(not(feature = "decode-simd"))]
                    return Err(map_mlz_err(Error::UnsupportedBlockFormat(
                        BlockFormat::Simd,
                    )));
                    #[cfg(feature = "decode-simd")]
                    {
                        self.stream_decoded += dlen as u64;
                        return Ok(Some(PendingChunk {
                            chunk_type,
                            payload,
                            dlen,
                            max_blk,
                        }));
                    }
                }
                t if is_non_skippable(t) => {
                    return Err(map_mlz_err(Error::UnsupportedChunk(t)));
                }
                t => {
                    self.handle_skippable(t, chunk_len)?;
                }
            }
        }
    }

    fn account_skippable(&mut self, chunk_len: usize) -> io::Result<()> {
        self.skippable_chunks = self.skippable_chunks.saturating_add(1);
        self.skippable_bytes = self
            .skippable_bytes
            .saturating_add((CHUNK_HEADER_SIZE + chunk_len) as u64);
        if self.skippable_chunks > self.limits.max_skippable_chunks()
            || self.skippable_bytes > self.limits.max_skippable_bytes()
        {
            return Err(map_mlz_err(Error::SkippableLimitExceeded));
        }
        Ok(())
    }
}

impl<R: Read + Seek> StreamReader<R> {
    /// Upgrades this reader into a random-access [`StreamReadSeeker`] backed by `index` (or by
    /// loading the `0x40`/`0x99` seek index from the stream trailer when `index` is `None`).
    pub fn into_read_seeker(
        mut self,
        index: Option<StreamIndex>,
    ) -> io::Result<StreamReadSeeker<R>> {
        let stream_base = self.inner.stream_position()?;
        let idx = match index {
            Some(i) => i,
            None => StreamIndex::load_from_reader(&mut self.inner)?.ok_or_else(|| {
                io::Error::new(
                    io::ErrorKind::InvalidData,
                    Error::CorruptData("stream does not contain a seek index"),
                )
            })?,
        };
        let total_uncomp = idx.total_uncompressed().ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::InvalidData,
                Error::CorruptData("seek index missing total uncompressed size"),
            )
        })?;
        // Peek initial `0xff` header so mid-stream seeks preserve block-size & SIMD flags.
        let saved_header = if let Some(h) = self.header {
            Some(h)
        } else {
            let mut hdr = [0u8; CHUNK_HEADER_SIZE];
            let mut found = None;
            if self.inner.read_exact(&mut hdr).is_ok() && hdr[0] == CHUNK_TYPE_STREAM_ID {
                let len = read_chunk_len(&hdr[1..4]);
                if len <= MAX_STREAM_ID_LEN {
                    let mut body = [0u8; MAX_STREAM_ID_LEN];
                    if self.inner.read_exact(&mut body[..len]).is_ok()
                        && let Ok(parsed) = parse_stream_id_body(&body[..len])
                    {
                        found = Some(parsed);
                    }
                }
            }
            self.inner.seek(SeekFrom::Start(stream_base))?;
            found
        };
        Ok(StreamReadSeeker {
            reader: self,
            index: idx,
            stream_base,
            pos: 0,
            total_uncomp,
            saved_header,
        })
    }
}

struct PendingChunk {
    chunk_type: u8,
    payload: Vec<u8>,
    dlen: usize,
    max_blk: usize,
}

fn decode_pending_batch(
    batch: &[PendingChunk],
    verify: bool,
    concurrency: usize,
) -> io::Result<Vec<Vec<u8>>> {
    let n = batch.len();
    let workers = concurrency.max(1).min(n);
    let mut results: Vec<Vec<u8>> = Vec::new();
    results
        .try_reserve_exact(n)
        .map_err(|_| map_mlz_err(Error::AllocationFailed))?;
    results.resize_with(n, Vec::new);

    let next = core::sync::atomic::AtomicUsize::new(0);
    let abort = AtomicBool::new(false);
    let first_err: Mutex<Option<Error>> = Mutex::new(None);
    let slots = Mutex::new(results);

    std::thread::scope(|scope| {
        for _ in 0..workers {
            scope.spawn(|| {
                let mut bdec = BlockDecoder::new();
                #[cfg(feature = "decode-simd")]
                let mut xxh3 = zenhash::Xxh3::new();
                loop {
                    if abort.load(Ordering::Relaxed) {
                        break;
                    }
                    let i = next.fetch_add(1, Ordering::Relaxed);
                    if i >= n {
                        break;
                    }
                    let job = &batch[i];
                    let res = decode_one_pending(
                        job,
                        verify,
                        &mut bdec,
                        #[cfg(feature = "decode-simd")]
                        &mut xxh3,
                    );
                    match res {
                        Ok(buf) => {
                            let mut g = slots.lock().unwrap_or_else(PoisonError::into_inner);
                            g[i] = buf;
                        }
                        Err(err) => {
                            abort.store(true, Ordering::Relaxed);
                            let mut g = first_err.lock().unwrap_or_else(PoisonError::into_inner);
                            if g.is_none() {
                                *g = Some(err);
                            }
                            break;
                        }
                    }
                }
            });
        }
    });

    if let Some(err) = first_err
        .into_inner()
        .unwrap_or_else(PoisonError::into_inner)
    {
        return Err(map_mlz_err(err));
    }
    Ok(slots.into_inner().unwrap_or_else(PoisonError::into_inner))
}

fn decode_one_pending(
    job: &PendingChunk,
    verify: bool,
    bdec: &mut BlockDecoder,
    #[cfg(feature = "decode-simd")] xxh3: &mut zenhash::Xxh3,
) -> crate::error::CoreResult<Vec<u8>> {
    let mut out = bytemuck::allocation::try_zeroed_vec::<u8>(job.dlen)
        .map_err(|_| Error::AllocationFailed)?;
    match job.chunk_type {
        CHUNK_TYPE_UNCOMPRESSED => {
            let expected = u32::from_le_bytes(job.payload[..CHECKSUM_SIZE].try_into().unwrap());
            let data = &job.payload[CHECKSUM_SIZE..];
            if verify && crc32c::masked_crc32c(data) != expected {
                return Err(Error::ChecksumMismatch);
            }
            out.copy_from_slice(data);
            Ok(out)
        }
        CHUNK_TYPE_COMPRESSED | CHUNK_TYPE_COMPRESSED_COMP_CRC => {
            let expected = u32::from_le_bytes(job.payload[..CHECKSUM_SIZE].try_into().unwrap());
            let block_bytes = &job.payload[CHECKSUM_SIZE..];
            let bhdr = parse_block_header_without_indicator(block_bytes, 0, false)?;
            if verify
                && job.chunk_type == CHUNK_TYPE_COMPRESSED_COMP_CRC
                && crc32c::masked_crc32c(&block_bytes[bhdr.body_offset()..]) != expected
            {
                return Err(Error::ChecksumMismatch);
            }
            bdec.set_max_block_size(job.max_blk);
            bdec.decode_body_into(bhdr, block_bytes, &mut out, None)
                .map_err(|e| e.decompose().0)?;
            if verify
                && job.chunk_type == CHUNK_TYPE_COMPRESSED
                && crc32c::masked_crc32c(&out) != expected
            {
                return Err(Error::ChecksumMismatch);
            }
            Ok(out)
        }
        CHUNK_TYPE_SIMD => {
            #[cfg(feature = "decode-simd")]
            {
                let expected =
                    u64::from_le_bytes(job.payload[..SIMD_HASH_SIZE].try_into().unwrap());
                let block_bytes = &job.payload[SIMD_HASH_SIZE..];
                let bhdr = parse_block_header_without_indicator(block_bytes, 0, false)?;
                let body = &block_bytes[bhdr.body_offset()..];
                let prescan = crate::block::simd_decode::prescan_simd_block(body, job.dlen)?;
                bdec.set_max_block_size(job.max_blk);
                if verify {
                    xxh3.reset();
                    bdec.decode_simd_prescanned_with(body, &mut out, prescan, None, |chunk| {
                        xxh3.update(chunk)
                    })
                    .map_err(|e| e.decompose().0)?;
                    if xxh3.digest() != expected {
                        return Err(Error::ChecksumMismatch);
                    }
                } else {
                    bdec.decode_simd_prescanned_with(body, &mut out, prescan, None, |_| {})
                        .map_err(|e| e.decompose().0)?;
                }
                Ok(out)
            }
            #[cfg(not(feature = "decode-simd"))]
            {
                Err(Error::UnsupportedBlockFormat(BlockFormat::Simd))
            }
        }
        other => Err(Error::UnsupportedChunk(other)),
    }
}

/// Random-access `.mz` stream reader implementing [`std::io::Read`] + [`std::io::Seek`] via a
/// wire-exact `0x40` (or legacy `0x99`) [`StreamIndex`].
pub struct StreamReadSeeker<R> {
    reader: StreamReader<R>,
    index: StreamIndex,
    stream_base: u64,
    pos: u64,
    total_uncomp: u64,
    saved_header: Option<StreamHeader>,
}

impl<R> core::fmt::Debug for StreamReadSeeker<R> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("StreamReadSeeker")
            .field("pos", &self.pos)
            .field("total_uncomp", &self.total_uncomp)
            .field("index_entries", &self.index.entries().len())
            .finish_non_exhaustive()
    }
}

impl<R: Read + Seek> StreamReadSeeker<R> {
    /// Returns the loaded [`StreamIndex`].
    #[inline]
    pub fn index(&self) -> &StreamIndex {
        &self.index
    }

    /// Borrows the underlying seekable reader.
    #[inline]
    pub fn get_ref(&self) -> &R {
        self.reader.get_ref()
    }

    /// Unwraps the underlying seekable reader.
    #[inline]
    pub fn into_inner(self) -> R {
        self.reader.into_inner()
    }
}

impl<R: Read + Seek> Read for StreamReadSeeker<R> {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        let n = self.reader.read(buf)?;
        self.pos = self.pos.saturating_add(n as u64);
        Ok(n)
    }
}

impl<R: Read + Seek> Seek for StreamReadSeeker<R> {
    fn seek(&mut self, pos: SeekFrom) -> io::Result<u64> {
        let target: i128 = match pos {
            SeekFrom::Start(n) => i128::from(n),
            SeekFrom::Current(delta) => i128::from(self.pos) + i128::from(delta),
            SeekFrom::End(delta) => i128::from(self.total_uncomp) + i128::from(delta),
        };
        if target < 0 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "cannot seek before start of stream",
            ));
        }
        let target = u64::try_from(target).map_err(|_| {
            io::Error::new(io::ErrorKind::InvalidInput, "seek offset overflows u64")
        })?;
        if target == self.pos {
            return Ok(self.pos);
        }

        // O(1) fast path when seeking forward within the currently buffered block.
        if target > self.pos {
            let delta = target - self.pos;
            let avail = (self.reader.decoded_len - self.reader.decoded_pos) as u64;
            if delta <= avail {
                self.reader.decoded_pos += delta as usize;
                self.pos = target;
                return Ok(target);
            }
        }

        if target >= self.total_uncomp {
            self.reader.decoded_pos = self.reader.decoded_len;
            self.reader.finished = true;
            self.reader.sticky_err = None;
            self.pos = target;
            return Ok(target);
        }

        let pair = self.index.find_offset(target);
        let seek_to = self
            .stream_base
            .checked_add(pair.compressed)
            .ok_or_else(|| {
                io::Error::new(io::ErrorKind::InvalidData, "compressed offset overflow")
            })?;
        self.reader.inner.seek(SeekFrom::Start(seek_to))?;

        if pair.compressed == 0 {
            self.reader.reset_state(None, 0, false);
        } else {
            let hdr = self.saved_header.or(Some(StreamHeader {
                max_block_size: self.reader.limits.max_block_size(),
                uses_simd: true,
            }));
            self.reader.reset_state(hdr, pair.uncompressed, true);
        }

        let skip_bytes = target - pair.uncompressed;
        if skip_bytes > 0 {
            self.reader.skip(skip_bytes)?;
        }
        self.pos = target;
        Ok(target)
    }
}

impl<R: Read> Read for StreamReader<R> {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        if let Some((kind, ref msg)) = self.sticky_err {
            return Err(io::Error::new(kind, msg.clone()));
        }
        if buf.is_empty() {
            return Ok(0);
        }
        if self.decoded_pos == self.decoded_len {
            if self.finished {
                return Ok(0);
            }
            match self.next_chunk(buf) {
                Ok(ChunkReady::Eof) => return Ok(0),
                Ok(ChunkReady::Direct(n)) => return Ok(n),
                Ok(ChunkReady::Buffered) => {}
                Err(e) => return Err(self.fail(e)),
            }
        }
        let avail = self.decoded_len - self.decoded_pos;
        let take = avail.min(buf.len());
        buf[..take].copy_from_slice(&self.decoded[self.decoded_pos..self.decoded_pos + take]);
        self.decoded_pos += take;
        Ok(take)
    }
}

/// Streaming `.mz` writer implementing [`std::io::Write`].
///
/// Call [`StreamWriter::finish`] when done writing to flush buffered data and emit the mandatory
/// `0x20` EOF chunk (plus optional `0x40` seek index).
#[cfg(any(feature = "encode-classic", feature = "encode-simd"))]
pub struct StreamWriter<W> {
    inner: W,
    encoder: StreamEncoder,
    in_buf: Vec<u8>,
    out_buf: Vec<u8>,
    wrote_header: bool,
    uncomp_written: u64,
    comp_written: u64,
    index: Option<StreamIndex>,
    sticky_err: Option<(io::ErrorKind, alloc::string::String)>,
}

#[cfg(any(feature = "encode-classic", feature = "encode-simd"))]
impl<W> core::fmt::Debug for StreamWriter<W> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("StreamWriter")
            .field("config", &self.encoder.config())
            .field("wrote_header", &self.wrote_header)
            .field("uncomp_written", &self.uncomp_written)
            .field("comp_written", &self.comp_written)
            .finish_non_exhaustive()
    }
}

#[cfg(any(feature = "encode-classic", feature = "encode-simd"))]
impl<W: Write> StreamWriter<W> {
    /// Wraps `inner` with default [`StreamConfig`].
    #[inline]
    pub fn new(inner: W) -> Self {
        Self::with_config(inner, StreamConfig::new()).expect("default StreamConfig is always valid")
    }

    /// Wraps `inner` with `config`.
    pub fn with_config(inner: W, config: StreamConfig) -> io::Result<Self> {
        config.validate().map_err(map_mlz_err)?;
        let index = config
            .append_index
            .then(|| StreamIndex::new(config.block_size as u64));
        Ok(Self {
            inner,
            encoder: StreamEncoder::new(config),
            in_buf: Vec::new(),
            out_buf: Vec::new(),
            wrote_header: false,
            uncomp_written: 0,
            comp_written: 0,
            index,
            sticky_err: None,
        })
    }

    /// Borrows the underlying writer.
    #[inline]
    pub fn get_ref(&self) -> &W {
        &self.inner
    }

    fn fail(&mut self, err: io::Error) -> io::Error {
        self.sticky_err = Some((err.kind(), alloc::format!("{err}")));
        err
    }

    fn write_tracked(&mut self, data: &[u8]) -> io::Result<()> {
        self.inner.write_all(data)?;
        self.comp_written = self.comp_written.saturating_add(data.len() as u64);
        Ok(())
    }

    fn ensure_header(&mut self) -> io::Result<()> {
        if !self.wrote_header {
            let hdr = make_stream_header(
                self.encoder.config.block_size,
                self.encoder.config.uses_simd(),
            );
            self.write_tracked(&hdr)?;
            self.wrote_header = true;
        }
        Ok(())
    }

    fn emit_block(&mut self, data: &[u8]) -> io::Result<()> {
        if data.is_empty() {
            return Ok(());
        }
        self.ensure_header()?;
        if let Some(idx) = self.index.as_mut() {
            idx.add(self.comp_written, self.uncomp_written)
                .map_err(|e| map_mlz_err(e.decompose().0))?;
        }
        self.out_buf.clear();
        self.encoder
            .encode_single_chunk(&mut self.out_buf, data, None)
            .map_err(|e| map_mlz_err(e.decompose().0))?;
        let mut out = core::mem::take(&mut self.out_buf);
        let res = self.write_tracked(&out);
        out.clear();
        self.out_buf = out;
        res?;
        self.uncomp_written = self.uncomp_written.saturating_add(data.len() as u64);
        Ok(())
    }

    fn flush_buffered(&mut self) -> io::Result<()> {
        if self.in_buf.is_empty() {
            return Ok(());
        }
        let mut buf = core::mem::take(&mut self.in_buf);
        let res = self.emit_block(&buf);
        buf.clear();
        self.in_buf = buf;
        res
    }

    /// Writes a custom skippable or padding chunk (`id` in `0x80..=0xfe`, payload `<= 16 MiB - 1`,
    /// matching Go `Writer::AddUserChunk`). Flushes any buffered uncompressed data first so chunk
    /// ordering stays exact.
    pub fn write_user_chunk(&mut self, id: u8, data: &[u8]) -> io::Result<()> {
        if let Some((kind, ref msg)) = self.sticky_err {
            return Err(io::Error::new(kind, msg.clone()));
        }
        if !(MIN_USER_SKIPPABLE_CHUNK..=CHUNK_TYPE_PADDING).contains(&id) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                Error::InvalidConfig("user chunk ID must be in 0x80..=0xfe"),
            ));
        }
        if data.len() > MAX_USER_CHUNK_SIZE {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                Error::InvalidConfig("user chunk exceeds 16 MiB - 1 limit"),
            ));
        }
        if let Err(e) = self.ensure_header() {
            return Err(self.fail(e));
        }
        if let Err(e) = self.flush_buffered() {
            return Err(self.fail(e));
        }
        let mut hdr = [0u8; CHUNK_HEADER_SIZE];
        put_chunk_header(&mut hdr, id, data.len());
        if let Err(e) = self.write_tracked(&hdr) {
            return Err(self.fail(e));
        }
        if let Err(e) = self.write_tracked(data) {
            return Err(self.fail(e));
        }
        Ok(())
    }

    /// Flushes all buffered data, writes the mandatory `0x20` EOF chunk (plus optional `0xfe`
    /// padding and `0x40` seek index), flushes the underlying sink, and returns it.
    pub fn finish(self) -> io::Result<W> {
        let (w, _) = self.finish_with_index()?;
        Ok(w)
    }

    /// Like [`Self::finish`], additionally returning the generated [`StreamIndex`] if indexing
    /// was enabled and non-empty data was written.
    pub fn finish_with_index(mut self) -> io::Result<(W, Option<StreamIndex>)> {
        if let Some((kind, msg)) = self.sticky_err.take() {
            return Err(io::Error::new(kind, msg));
        }
        self.flush_buffered()?;
        self.write_tracked(&[CHUNK_TYPE_EOF, 0, 0, 0])?;

        let padding = self.encoder.config.padding();
        let (ret_idx, idx_bytes) = if let Some(mut idx) = self.index.take() {
            if self.uncomp_written > 0 {
                let comp_total = if padding <= 1 {
                    Some(self.comp_written)
                } else {
                    None
                };
                let mut bytes = Vec::new();
                idx.append_to(&mut bytes, Some(self.uncomp_written), comp_total)
                    .map_err(|e| map_mlz_err(e.decompose().0))?;
                (Some(idx), Some(bytes))
            } else {
                (None, None)
            }
        } else {
            (None, None)
        };

        if padding > 1 {
            let total_with_idx = self
                .comp_written
                .saturating_add(idx_bytes.as_ref().map_or(0, |b| b.len() as u64));
            let mut pad_buf = Vec::new();
            append_padding_chunks(&mut pad_buf, total_with_idx, padding).map_err(map_mlz_err)?;
            if !pad_buf.is_empty() {
                self.write_tracked(&pad_buf)?;
            }
        }

        if let Some(bytes) = idx_bytes {
            self.write_tracked(&bytes)?;
        }

        self.inner.flush()?;
        Ok((self.inner, ret_idx))
    }
}

#[cfg(any(feature = "encode-classic", feature = "encode-simd"))]
impl<W: Write> Write for StreamWriter<W> {
    fn write(&mut self, mut buf: &[u8]) -> io::Result<usize> {
        if let Some((kind, ref msg)) = self.sticky_err {
            return Err(io::Error::new(kind, msg.clone()));
        }
        let total = buf.len();
        let blk = self.encoder.config.block_size;
        let conc = self.encoder.config.concurrency;
        while !buf.is_empty() {
            if self.in_buf.is_empty() && conc > 1 && buf.len() >= 2 * blk {
                let full_blocks = (buf.len() / blk).min((conc * 4).max(4));
                let take = full_blocks * blk;
                let (head, tail) = buf.split_at(take);
                if let Err(e) = self.ensure_header() {
                    return Err(self.fail(e));
                }
                let blocks: Vec<&[u8]> = head.chunks(blk).collect();
                let mut batch_wire = Vec::new();
                let base_comp = self.comp_written;
                let mut dummy_uncomp = self.uncomp_written;
                let mut tmp_idx: Option<StreamIndex> = None;
                if let Err(e) = concurrent::encode_blocks_concurrent(
                    self.encoder.config,
                    &blocks,
                    &mut batch_wire,
                    0,
                    &mut tmp_idx,
                    &mut dummy_uncomp,
                    None,
                ) {
                    return Err(self.fail(map_mlz_err(e.decompose().0)));
                }
                // Record exact index offsets for every block in the batch.
                if let Some(idx) = self.index.as_mut() {
                    let mut off = 0usize;
                    let mut u = self.uncomp_written;
                    for b in &blocks {
                        if let Err(e) = idx.add(base_comp + off as u64, u) {
                            return Err(self.fail(map_mlz_err(e.decompose().0)));
                        }
                        let clen = read_chunk_len(&batch_wire[off + 1..off + 4]);
                        off += CHUNK_HEADER_SIZE + clen;
                        u += b.len() as u64;
                    }
                }
                if let Err(e) = self.write_tracked(&batch_wire) {
                    return Err(self.fail(e));
                }
                self.uncomp_written = dummy_uncomp;
                buf = tail;
                continue;
            }
            if self.in_buf.is_empty() && buf.len() >= blk {
                let (head, tail) = buf.split_at(blk);
                if let Err(e) = self.emit_block(head) {
                    return Err(self.fail(e));
                }
                buf = tail;
                continue;
            }
            let room = blk - self.in_buf.len();
            let take = buf.len().min(room);
            if self.in_buf.try_reserve(take).is_err() {
                return Err(self.fail(map_mlz_err(Error::AllocationFailed)));
            }
            self.in_buf.extend_from_slice(&buf[..take]);
            buf = &buf[take..];
            if self.in_buf.len() == blk
                && let Err(e) = self.flush_buffered()
            {
                return Err(self.fail(e));
            }
        }
        Ok(total)
    }

    fn flush(&mut self) -> io::Result<()> {
        if let Some((kind, ref msg)) = self.sticky_err {
            return Err(io::Error::new(kind, msg.clone()));
        }
        if let Err(e) = self.flush_buffered() {
            return Err(self.fail(e));
        }
        if let Err(e) = self.inner.flush() {
            return Err(self.fail(e));
        }
        Ok(())
    }
}
