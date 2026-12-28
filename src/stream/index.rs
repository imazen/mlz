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
// fallible allocations, `whereat` error traces, checked arithmetic.

//! MinLZ `0x40` Seek Index parser and builder (SPEC v1.2 §4.12).

use alloc::vec::Vec;
use whereat::at;

use crate::error::{CoreResult, Error, Result};
use crate::varint::{get_varint, put_varint_vec};

/// MinLZ standard seek index skippable chunk ID (`0x40`).
pub const CHUNK_TYPE_INDEX: u8 = 0x40;

/// Legacy S2/Snappy seek index skippable chunk ID (`0x99`, accepted on parse, never emitted).
pub const LEGACY_INDEX_CHUNK: u8 = 0x99;

const INDEX_HEADER: &[u8; 6] = b"s2idx\x00";
const INDEX_TRAILER: &[u8; 6] = b"\x00xdi2s";
const MAX_INDEX_ENTRIES: usize = 1 << 16;
const MIN_INDEX_DIST: u64 = 1 << 20;
const CHUNK_HEADER_SIZE: usize = 4;

/// A `(compressed, uncompressed)` byte-offset pair within a `.mz` stream.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct OffsetPair {
    /// Byte offset from the start of the compressed `.mz` stream.
    pub compressed: u64,
    /// Byte offset from the start of the uncompressed payload.
    pub uncompressed: u64,
}

/// Wire-exact MinLZ `0x40` seek index for random access into `.mz` streams.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct StreamIndex {
    total_uncompressed: Option<u64>,
    total_compressed: Option<u64>,
    est_block_uncomp: u64,
    offsets: Vec<OffsetPair>,
}

impl StreamIndex {
    /// Creates an empty seek index configured for `est_block_uncomp` bytes per block.
    #[inline]
    pub const fn new(est_block_uncomp: u64) -> Self {
        Self {
            total_uncompressed: None,
            total_compressed: None,
            est_block_uncomp,
            offsets: Vec::new(),
        }
    }

    /// Resets the index for reuse with a new estimated block size.
    #[inline]
    pub fn reset(&mut self, est_block_uncomp: u64) {
        self.total_uncompressed = None;
        self.total_compressed = None;
        self.est_block_uncomp = est_block_uncomp;
        self.offsets.clear();
    }

    /// Total uncompressed bytes recorded by this index, if known.
    #[inline]
    pub const fn total_uncompressed(&self) -> Option<u64> {
        self.total_uncompressed
    }

    /// Total compressed bytes recorded by this index, if known.
    #[inline]
    pub const fn total_compressed(&self) -> Option<u64> {
        self.total_compressed
    }

    /// Estimated uncompressed block size spacing recorded by this index.
    #[inline]
    pub const fn est_block_uncomp(&self) -> u64 {
        self.est_block_uncomp
    }

    /// Returns the sorted `(compressed, uncompressed)` offset table.
    #[inline]
    pub fn entries(&self) -> &[OffsetPair] {
        &self.offsets
    }

    /// Appends a block boundary `(compressed, uncompressed)` to the index, thinning entries
    /// automatically if the table reaches the wire limit (`65,536` entries).
    pub fn add(&mut self, compressed: u64, uncompressed: u64) -> Result<()> {
        if compressed > i64::MAX as u64 || uncompressed > i64::MAX as u64 {
            return Err(at!(Error::InvalidConfig(
                "index offset exceeds signed 64-bit wire range"
            )));
        }
        if let Some(&last) = self.offsets.last() {
            if compressed <= last.compressed || uncompressed <= last.uncompressed {
                return Err(at!(Error::InvalidConfig(
                    "index offsets must be strictly increasing"
                )));
            }
            if uncompressed - last.uncompressed < self.est_block_uncomp {
                return Ok(());
            }
        }
        if self.offsets.len() >= MAX_INDEX_ENTRIES {
            self.reduce_light();
        }
        self.offsets
            .try_reserve(1)
            .map_err(|_| at!(Error::AllocationFailed))?;
        self.offsets.push(OffsetPair {
            compressed,
            uncompressed,
        });
        Ok(())
    }

    /// Finds the largest indexed `(compressed, uncompressed)` entry with
    /// `entry.uncompressed <= target_uncompressed`, or `(0, 0)` if none precedes it.
    #[inline]
    pub fn find_offset(&self, target_uncompressed: u64) -> OffsetPair {
        let idx = self
            .offsets
            .partition_point(|o| o.uncompressed <= target_uncompressed);
        if idx == 0 {
            OffsetPair {
                compressed: 0,
                uncompressed: 0,
            }
        } else {
            self.offsets[idx - 1]
        }
    }

    fn reduce(&mut self) {
        if self.offsets.len() < MAX_INDEX_ENTRIES {
            return;
        }
        let mut remove_n = (self.offsets.len() + 1) / MAX_INDEX_ENTRIES;
        while self.est_block_uncomp.saturating_mul(remove_n as u64 + 1) < MIN_INDEX_DIST
            && self.offsets.len() / (remove_n + 1) > 1000
        {
            remove_n += 1;
        }
        let mut j = 0usize;
        let mut idx = 0usize;
        while idx < self.offsets.len() {
            self.offsets[j] = self.offsets[idx];
            j += 1;
            idx += 1 + remove_n;
        }
        self.offsets.truncate(j);
        self.est_block_uncomp = self
            .est_block_uncomp
            .saturating_add(self.est_block_uncomp.saturating_mul(remove_n as u64));
    }

    fn reduce_light(&mut self) {
        self.est_block_uncomp = self.est_block_uncomp.saturating_mul(2).max(1);
        let mut j = 0usize;
        let mut idx = 0usize;
        while idx < self.offsets.len() {
            let base = self.offsets[idx];
            self.offsets[j] = base;
            j += 1;
            idx += 1;
            while idx < self.offsets.len()
                && self.offsets[idx].uncompressed - base.uncompressed < self.est_block_uncomp
            {
                idx += 1;
            }
        }
        self.offsets.truncate(j);
    }

    /// Appends this index as a wire-exact `0x40` skippable chunk to `dst`.
    pub fn append_to(
        &mut self,
        dst: &mut Vec<u8>,
        total_uncompressed: Option<u64>,
        total_compressed: Option<u64>,
    ) -> Result<()> {
        for t in [total_uncompressed, total_compressed].into_iter().flatten() {
            if t > i64::MAX as u64 {
                return Err(at!(Error::InvalidConfig(
                    "index total exceeds signed 64-bit wire range"
                )));
            }
        }
        self.reduce();
        self.total_uncompressed = total_uncompressed;
        self.total_compressed = total_compressed;

        let init = dst.len();
        dst.try_reserve(64 + self.offsets.len() * 4)
            .map_err(|_| at!(Error::AllocationFailed))?;
        dst.extend_from_slice(&[CHUNK_TYPE_INDEX, 0, 0, 0]);
        dst.extend_from_slice(INDEX_HEADER);
        put_varint_vec(dst, opt_to_wire(total_uncompressed));
        put_varint_vec(dst, opt_to_wire(total_compressed));
        put_varint_vec(dst, self.est_block_uncomp as i64);
        put_varint_vec(dst, self.offsets.len() as i64);

        let est = self.est_block_uncomp;
        let mut has_uncomp = 0u8;
        for (idx, info) in self.offsets.iter().enumerate() {
            if idx == 0 {
                if info.uncompressed != 0 {
                    has_uncomp = 1;
                    break;
                }
                continue;
            }
            let prev = self.offsets[idx - 1].uncompressed;
            if info.uncompressed != prev.saturating_add(est) {
                has_uncomp = 1;
                break;
            }
        }
        dst.push(has_uncomp);

        if has_uncomp == 1 {
            for (idx, info) in self.offsets.iter().enumerate() {
                let mut u = info.uncompressed as i64;
                if idx > 0 {
                    let prev = self.offsets[idx - 1].uncompressed as i64;
                    u -= prev + est as i64;
                }
                put_varint_vec(dst, u);
            }
        }

        let mut c_predict = (est / 2) as i64;
        for (idx, info) in self.offsets.iter().enumerate() {
            let mut c = info.compressed as i64;
            if idx > 0 {
                let prev = self.offsets[idx - 1].compressed as i64;
                c -= prev + c_predict;
                c_predict += c / 2;
            }
            put_varint_vec(dst, c);
        }

        let total_size = dst.len() - init + 4 + INDEX_TRAILER.len();
        let chunk_len = total_size - CHUNK_HEADER_SIZE;
        if chunk_len >= (1 << 24) {
            dst.truncate(init);
            return Err(at!(Error::InvalidConfig("index chunk exceeds 16 MiB")));
        }
        dst.extend_from_slice(&(total_size as u32).to_le_bytes());
        dst.extend_from_slice(INDEX_TRAILER);
        dst[init + 1] = chunk_len as u8;
        dst[init + 2] = (chunk_len >> 8) as u8;
        dst[init + 3] = (chunk_len >> 16) as u8;
        Ok(())
    }

    /// Parses a `0x40` (or legacy `0x99`) seek index chunk from the start of `bytes`, returning
    /// `(index, trailing_bytes)`.
    pub fn parse(bytes: &[u8]) -> Result<(Self, &[u8])> {
        let mut idx = Self::default();
        let tail = idx.parse_into(bytes).map_err(|e| at!(e))?;
        Ok((idx, tail))
    }

    /// Parses a `0x40` (or legacy `0x99`) seek index chunk from the end of a complete `.mz`
    /// stream slice, if one is present at the trailer.
    pub fn parse_from_stream_tail(stream: &[u8]) -> Result<Option<Self>> {
        if stream.len() < CHUNK_HEADER_SIZE + INDEX_HEADER.len() + 4 + INDEX_TRAILER.len() {
            return Ok(None);
        }
        if !stream.ends_with(INDEX_TRAILER) {
            return Ok(None);
        }
        let size_pos = stream.len() - INDEX_TRAILER.len() - 4;
        let total_size =
            u32::from_le_bytes(stream[size_pos..size_pos + 4].try_into().unwrap()) as usize;
        if total_size > stream.len()
            || total_size < CHUNK_HEADER_SIZE + INDEX_HEADER.len() + 4 + INDEX_TRAILER.len()
        {
            return Err(at!(Error::CorruptData("invalid seek index trailer size")));
        }
        let start = stream.len() - total_size;
        let (idx, tail) = Self::parse(&stream[start..])?;
        if !tail.is_empty() {
            return Err(at!(Error::CorruptData("trailing bytes after seek index")));
        }
        Ok(Some(idx))
    }

    /// Loads a `0x40` (or legacy `0x99`) seek index from the trailer of a seekable stream,
    /// restoring the original seek position before returning.
    ///
    /// Returns `Ok(None)` if the stream does not end with a MinLZ seek index trailer.
    #[cfg(feature = "std")]
    pub fn load_from_reader<R: std::io::Read + std::io::Seek>(
        reader: &mut R,
    ) -> std::io::Result<Option<Self>> {
        use std::io::{ErrorKind, SeekFrom};

        let saved = reader.stream_position()?;
        let end = reader.seek(SeekFrom::End(0))?;
        let min_len = (CHUNK_HEADER_SIZE + INDEX_HEADER.len() + 4 + INDEX_TRAILER.len()) as u64;
        if end < min_len {
            reader.seek(SeekFrom::Start(saved))?;
            return Ok(None);
        }

        let tail_len = 4 + INDEX_TRAILER.len();
        reader.seek(SeekFrom::Start(end - tail_len as u64))?;
        let mut trailer = [0u8; 10];
        reader.read_exact(&mut trailer)?;
        if &trailer[4..] != INDEX_TRAILER.as_slice() {
            reader.seek(SeekFrom::Start(saved))?;
            return Ok(None);
        }
        let total_size =
            u32::from_le_bytes([trailer[0], trailer[1], trailer[2], trailer[3]]) as u64;
        let max_size = (CHUNK_HEADER_SIZE + ((1 << 24) - 1)) as u64;
        if total_size < min_len || total_size > end || total_size > max_size {
            let _ = reader.seek(SeekFrom::Start(saved));
            return Err(std::io::Error::new(
                ErrorKind::InvalidData,
                Error::CorruptData("invalid seek index trailer size"),
            ));
        }

        reader.seek(SeekFrom::Start(end - total_size))?;
        let mut buf = Vec::new();
        buf.try_reserve_exact(total_size as usize).map_err(|_| {
            let _ = reader.seek(SeekFrom::Start(saved));
            std::io::Error::new(ErrorKind::OutOfMemory, Error::AllocationFailed)
        })?;
        buf.resize(total_size as usize, 0);
        if let Err(e) = reader.read_exact(&mut buf) {
            let _ = reader.seek(SeekFrom::Start(saved));
            return Err(e);
        }
        reader.seek(SeekFrom::Start(saved))?;

        let (idx, rest) = Self::parse(&buf)
            .map_err(|e| std::io::Error::new(ErrorKind::InvalidData, e.decompose().0))?;
        if !rest.is_empty() {
            return Err(std::io::Error::new(
                ErrorKind::InvalidData,
                Error::CorruptData("trailing bytes after seek index"),
            ));
        }
        Ok(Some(idx))
    }

    fn parse_into<'a>(&mut self, bytes: &'a [u8]) -> CoreResult<&'a [u8]> {
        if bytes.len() <= CHUNK_HEADER_SIZE + INDEX_HEADER.len() + INDEX_TRAILER.len() {
            return Err(Error::CorruptData("truncated seek index"));
        }
        match bytes[0] {
            CHUNK_TYPE_INDEX | LEGACY_INDEX_CHUNK => {}
            _ => return Err(Error::CorruptData("invalid seek index chunk ID")),
        }
        let chunk_len =
            (bytes[1] as usize) | ((bytes[2] as usize) << 8) | ((bytes[3] as usize) << 16);
        if bytes.len() - CHUNK_HEADER_SIZE < chunk_len {
            return Err(Error::CorruptData("truncated seek index payload"));
        }
        let (chunk, next) = bytes[CHUNK_HEADER_SIZE..].split_at(chunk_len);
        let mut b = chunk
            .strip_prefix(INDEX_HEADER.as_slice())
            .ok_or(Error::CorruptData("invalid seek index header"))?;

        let v = read_varint(&mut b)?;
        if v < 0 {
            return Err(Error::CorruptData("negative index total_uncompressed"));
        }
        self.total_uncompressed = Some(v as u64);
        self.total_compressed = wire_to_opt(read_varint(&mut b)?);
        let v = read_varint(&mut b)?;
        if v < 0 {
            return Err(Error::CorruptData("negative index est_block_uncomp"));
        }
        self.est_block_uncomp = v as u64;

        let v = read_varint(&mut b)?;
        if v < 0 || v > MAX_INDEX_ENTRIES as i64 || v > b.len() as i64 {
            return Err(Error::CorruptData("index entry count out of range"));
        }
        let entries = v as usize;

        self.offsets.clear();
        self.offsets
            .try_reserve_exact(entries)
            .map_err(|_| Error::AllocationFailed)?;
        self.offsets.resize(entries, OffsetPair::default());

        let (&has_uncomp, rest) = b
            .split_first()
            .ok_or(Error::CorruptData("truncated seek index flags"))?;
        b = rest;
        if has_uncomp > 1 {
            return Err(Error::CorruptData("invalid index has_uncompressed flag"));
        }

        let est = self.est_block_uncomp as i64;
        for idx in 0..entries {
            let mut u_off = if has_uncomp != 0 {
                read_varint(&mut b)?
            } else {
                0
            };
            if idx > 0 {
                let prev = self.offsets[idx - 1].uncompressed as i64;
                u_off = prev
                    .checked_add(est)
                    .and_then(|s| u_off.checked_add(s))
                    .ok_or(Error::CorruptData("index uncompressed offset overflow"))?;
                if u_off <= prev {
                    return Err(Error::CorruptData(
                        "non-monotonic index uncompressed offset",
                    ));
                }
            }
            if u_off < 0 {
                return Err(Error::CorruptData("negative index uncompressed offset"));
            }
            self.offsets[idx].uncompressed = u_off as u64;
        }

        let mut c_predict = est / 2;
        for idx in 0..entries {
            let mut c_off = read_varint(&mut b)?;
            if idx > 0 {
                let predict_next = c_predict
                    .checked_add(c_off / 2)
                    .ok_or(Error::CorruptData("index compressed predictor overflow"))?;
                let prev = self.offsets[idx - 1].compressed as i64;
                c_off = prev
                    .checked_add(c_predict)
                    .and_then(|s| c_off.checked_add(s))
                    .ok_or(Error::CorruptData("index compressed offset overflow"))?;
                if c_off <= prev {
                    return Err(Error::CorruptData("non-monotonic index compressed offset"));
                }
                c_predict = predict_next;
            }
            if c_off < 0 {
                return Err(Error::CorruptData("negative index compressed offset"));
            }
            self.offsets[idx].compressed = c_off as u64;
        }

        if b.len() != 4 + INDEX_TRAILER.len() {
            return Err(Error::CorruptData("invalid seek index body length"));
        }
        let size = u32::from_le_bytes([b[0], b[1], b[2], b[3]]) as usize;
        if size != CHUNK_HEADER_SIZE + chunk_len || &b[4..] != INDEX_TRAILER.as_slice() {
            return Err(Error::CorruptData("invalid seek index trailer"));
        }
        Ok(next)
    }
}

#[inline]
fn opt_to_wire(v: Option<u64>) -> i64 {
    match v {
        Some(x) => x as i64,
        None => -1,
    }
}

#[inline]
fn wire_to_opt(v: i64) -> Option<u64> {
    if v < 0 { None } else { Some(v as u64) }
}

#[inline]
fn read_varint(b: &mut &[u8]) -> CoreResult<i64> {
    let (v, n) = get_varint(b).ok_or(Error::CorruptData("truncated or invalid index varint"))?;
    *b = &b[n..];
    Ok(v)
}
