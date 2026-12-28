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

use alloc::vec::Vec;
#[cfg(any(feature = "encode-classic", feature = "encode-simd"))]
use std::io::Write;
use std::io::{self, Read};

use crate::block::BlockDecoder;
use crate::error::{BlockFormat, Error, Limits, parse_block_header_without_indicator};
#[cfg(any(feature = "encode-classic", feature = "encode-simd"))]
use crate::stream::{StreamConfig, StreamEncoder, StreamIndex};

#[cfg(any(feature = "encode-classic", feature = "encode-simd"))]
use super::make_stream_header;
use super::{
    CHECKSUM_SIZE, CHUNK_HEADER_SIZE, CHUNK_TYPE_COMPRESSED, CHUNK_TYPE_COMPRESSED_COMP_CRC,
    CHUNK_TYPE_EOF, CHUNK_TYPE_SIMD, CHUNK_TYPE_STREAM_ID, CHUNK_TYPE_UNCOMPRESSED,
    MAX_STREAM_ID_LEN, SIMD_HASH_SIZE, StreamHeader, check_cumulative_limits, crc32c,
    ensure_scratch, is_non_skippable, parse_eof_body, parse_stream_id_body, read_chunk_len,
};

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

impl<R: Read> StreamReader<R> {
    /// Wraps `inner` with safe default [`Limits::stream_default()`].
    #[inline]
    pub fn new(inner: R) -> Self {
        Self::with_limits(inner, Limits::stream_default())
    }

    /// Wraps `inner` with custom [`Limits`].
    pub fn with_limits(inner: R, limits: Limits) -> Self {
        Self {
            inner,
            limits,
            verify_checksums: true,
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

    /// Enables or disables CRC-32C / XXH3-64 checksum verification (enabled by default).
    #[inline]
    pub fn with_verify_checksums(mut self, verify: bool) -> Self {
        self.verify_checksums = verify;
        self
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
                        self.account_skippable(chunk_len)?;
                        self.skip_exact(chunk_len)?;
                        continue;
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
                _ => {
                    self.account_skippable(chunk_len)?;
                    self.skip_exact(chunk_len)?;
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

    /// Flushes all buffered data, writes the mandatory `0x20` EOF chunk (and optional `0x40`
    /// seek index), flushes the underlying sink, and returns it.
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
        let ret_idx = if let Some(mut idx) = self.index.take() {
            if self.uncomp_written > 0 {
                let mut idx_bytes = Vec::new();
                idx.append_to(
                    &mut idx_bytes,
                    Some(self.uncomp_written),
                    Some(self.comp_written),
                )
                .map_err(|e| map_mlz_err(e.decompose().0))?;
                self.write_tracked(&idx_bytes)?;
                Some(idx)
            } else {
                None
            }
        } else {
            None
        };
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
        while !buf.is_empty() {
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
