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

//! Zero-dependency multi-threaded `.mz` stream encoding and direct-into-memory concurrent
//! decoding using `std::thread::scope`.

use alloc::vec::Vec;
#[cfg(any(feature = "encode-classic", feature = "encode-simd"))]
use core::sync::atomic::AtomicUsize;
use core::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Mutex, PoisonError};

use enough::{Stop, StopReason};
use how_far::{Pulse, StopOnly};
use whereat::at;

use crate::block::BlockDecoder;
use crate::error::{
    BlockFormat, BlockHeader, CoreResult, DecodeOutcome, Error, Limits, Result,
    parse_block_header_without_indicator,
};
#[cfg(any(feature = "encode-classic", feature = "encode-simd"))]
use crate::stream::{StreamConfig, StreamEncoder, StreamIndex};

use super::{
    CHECKSUM_SIZE, CHUNK_HEADER_SIZE, CHUNK_TYPE_COMPRESSED, CHUNK_TYPE_COMPRESSED_COMP_CRC,
    CHUNK_TYPE_EOF, CHUNK_TYPE_SIMD, CHUNK_TYPE_STREAM_ID, CHUNK_TYPE_UNCOMPRESSED, SIMD_HASH_SIZE,
    StreamHeader, check_cumulative_limits, crc32c, is_non_skippable, parse_eof_body,
    parse_stream_id_body, read_chunk_len,
};

struct SharedStop<'a> {
    abort: &'a AtomicBool,
    pulse: Option<&'a dyn Pulse>,
}

impl Stop for SharedStop<'_> {
    #[inline]
    fn check(&self) -> core::result::Result<(), StopReason> {
        if self.abort.load(Ordering::Relaxed) {
            return Err(StopReason::Cancelled);
        }
        if let Some(p) = self.pulse {
            p.check()?;
        }
        Ok(())
    }
}

enum JobKind {
    Uncompressed {
        data_start: usize,
        data_end: usize,
        expected_crc: u32,
    },
    Classic {
        block_start: usize,
        block_end: usize,
        bhdr: BlockHeader,
        expected_crc: u32,
        compressed_crc: bool,
        max_blk: usize,
    },
    #[cfg(feature = "decode-simd")]
    Simd {
        body_start: usize,
        body_end: usize,
        prescan: (usize, usize, usize),
        expected_hash: u64,
        max_blk: usize,
    },
}

struct DecodeJob {
    kind: JobKind,
    dlen: usize,
}

struct PrescanResult {
    jobs: Vec<DecodeJob>,
    total_decoded: usize,
    consumed: usize,
}

/// Pass 1: single-threaded validation and framing scan enforcing all `Limits` before decoding
/// or allocating output buffers.
fn prescan_stream(
    src: &[u8],
    limits: &Limits,
    pulse: Option<&dyn Pulse>,
) -> CoreResult<PrescanResult> {
    if let Some(p) = pulse {
        p.check()?;
    }
    let mut pos = 0usize;
    let mut header: Option<StreamHeader> = None;
    let mut started = false;
    let mut expect_eof = false;
    let mut stream_decoded: u64 = 0;
    let mut total_decoded: u64 = 0;
    let mut skippable_bytes: u64 = 0;
    let mut skippable_chunks: usize = 0;
    let mut empty_streams: usize = 0;
    let mut jobs: Vec<DecodeJob> = Vec::new();

    while pos < src.len() {
        if let Some(p) = pulse {
            p.check()?;
        }
        if src.len() - pos < CHUNK_HEADER_SIZE {
            return Err(Error::CorruptData("truncated stream chunk header"));
        }
        let chunk_type = src[pos];
        let chunk_len = read_chunk_len(&src[pos + 1..pos + 4]);
        pos += CHUNK_HEADER_SIZE;
        if src.len() - pos < chunk_len {
            return Err(Error::CorruptData("truncated stream chunk payload"));
        }
        let payload_start = pos;
        let payload_end = pos + chunk_len;
        let payload = &src[payload_start..payload_end];
        pos = payload_end;

        if header.is_none() {
            match chunk_type {
                CHUNK_TYPE_STREAM_ID => {
                    let h = parse_stream_id_body(payload)?;
                    if h.max_block_size > limits.max_block_size() {
                        return Err(Error::BlockSizeLimitExceeded {
                            declared: h.max_block_size,
                            limit: limits.max_block_size(),
                        });
                    }
                    header = Some(h);
                    started = true;
                    expect_eof = true;
                    stream_decoded = 0;
                    continue;
                }
                CHUNK_TYPE_EOF => {
                    let declared = parse_eof_body(payload)?;
                    if let Some(d) = declared
                        && d != 0
                    {
                        return Err(Error::CorruptData("EOF size mismatch on empty stream"));
                    }
                    empty_streams = empty_streams.saturating_add(1);
                    if empty_streams > limits.max_empty_streams() {
                        return Err(Error::SkippableLimitExceeded);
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
                        return Err(Error::SkippableLimitExceeded);
                    }
                    continue;
                }
                _ => return Err(Error::InvalidHeader),
            }
        }

        let cur_hdr = header.expect("header checked above");
        let max_blk = cur_hdr.max_block_size.min(limits.max_block_size());

        match chunk_type {
            CHUNK_TYPE_STREAM_ID => {
                return Err(Error::CorruptData(
                    "unexpected stream identifier before EOF chunk",
                ));
            }
            CHUNK_TYPE_EOF => {
                let declared = parse_eof_body(payload)?;
                if let Some(d) = declared
                    && d != stream_decoded
                {
                    return Err(Error::CorruptData("EOF decoded size mismatch"));
                }
                if stream_decoded == 0 {
                    empty_streams = empty_streams.saturating_add(1);
                    if empty_streams > limits.max_empty_streams() {
                        return Err(Error::SkippableLimitExceeded);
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
                    return Err(Error::CorruptData("truncated uncompressed chunk"));
                }
                let expected_crc = u32::from_le_bytes(payload[..CHECKSUM_SIZE].try_into().unwrap());
                let data_len = payload.len() - CHECKSUM_SIZE;
                if data_len > max_blk {
                    return Err(Error::BlockSizeLimitExceeded {
                        declared: data_len,
                        limit: max_blk,
                    });
                }
                total_decoded = check_cumulative_limits(limits, total_decoded, data_len, pos)?;
                jobs.try_reserve(1).map_err(|_| Error::AllocationFailed)?;
                jobs.push(DecodeJob {
                    kind: JobKind::Uncompressed {
                        data_start: payload_start + CHECKSUM_SIZE,
                        data_end: payload_end,
                        expected_crc,
                    },
                    dlen: data_len,
                });
                stream_decoded += data_len as u64;
            }
            CHUNK_TYPE_COMPRESSED | CHUNK_TYPE_COMPRESSED_COMP_CRC => {
                if payload.len() < CHECKSUM_SIZE + 1 {
                    return Err(Error::CorruptData("truncated compressed chunk"));
                }
                let expected_crc = u32::from_le_bytes(payload[..CHECKSUM_SIZE].try_into().unwrap());
                let block_start = payload_start + CHECKSUM_SIZE;
                let block_bytes = &src[block_start..payload_end];
                let bhdr = parse_block_header_without_indicator(block_bytes, 0, false)?;
                if bhdr.format() != BlockFormat::Classic {
                    return Err(Error::CorruptData(
                        "non-classic block in classic stream chunk",
                    ));
                }
                let dlen = bhdr.decoded_len();
                if dlen > max_blk {
                    return Err(Error::BlockSizeLimitExceeded {
                        declared: dlen,
                        limit: max_blk,
                    });
                }
                limits.check_block(payload.len(), dlen)?;
                total_decoded = check_cumulative_limits(limits, total_decoded, dlen, pos)?;
                jobs.try_reserve(1).map_err(|_| Error::AllocationFailed)?;
                jobs.push(DecodeJob {
                    kind: JobKind::Classic {
                        block_start,
                        block_end: payload_end,
                        bhdr,
                        expected_crc,
                        compressed_crc: chunk_type == CHUNK_TYPE_COMPRESSED_COMP_CRC,
                        max_blk,
                    },
                    dlen,
                });
                stream_decoded += dlen as u64;
            }
            CHUNK_TYPE_SIMD => {
                if !cur_hdr.uses_simd {
                    return Err(Error::CorruptData("SIMD chunk in stream without SIMD flag"));
                }
                if payload.len() < SIMD_HASH_SIZE + 2 {
                    return Err(Error::CorruptData("truncated SIMD chunk"));
                }
                let expected_hash =
                    u64::from_le_bytes(payload[..SIMD_HASH_SIZE].try_into().unwrap());
                let block_start = payload_start + SIMD_HASH_SIZE;
                let block_bytes = &src[block_start..payload_end];
                let bhdr = parse_block_header_without_indicator(block_bytes, 0, false)?;
                if bhdr.format() != BlockFormat::Simd {
                    return Err(Error::CorruptData(
                        "non-SIMD block in 0x10 SIMD stream chunk",
                    ));
                }
                let dlen = bhdr.decoded_len();
                if dlen > max_blk {
                    return Err(Error::BlockSizeLimitExceeded {
                        declared: dlen,
                        limit: max_blk,
                    });
                }
                limits.check_block(payload.len(), dlen)?;
                let next_total = check_cumulative_limits(limits, total_decoded, dlen, pos)?;
                #[cfg(feature = "decode-simd")]
                {
                    total_decoded = next_total;
                    let body_start = block_start + bhdr.body_offset();
                    let body = &src[body_start..payload_end];
                    let prescan = crate::block::simd_decode::prescan_simd_block(body, dlen)?;
                    jobs.try_reserve(1).map_err(|_| Error::AllocationFailed)?;
                    jobs.push(DecodeJob {
                        kind: JobKind::Simd {
                            body_start,
                            body_end: payload_end,
                            prescan,
                            expected_hash,
                            max_blk,
                        },
                        dlen,
                    });
                    stream_decoded += dlen as u64;
                }
                #[cfg(not(feature = "decode-simd"))]
                {
                    let _ = (expected_hash, next_total);
                    return Err(Error::UnsupportedBlockFormat(BlockFormat::Simd));
                }
            }
            t if is_non_skippable(t) => return Err(Error::UnsupportedChunk(t)),
            _ => {
                skippable_chunks = skippable_chunks.saturating_add(1);
                skippable_bytes =
                    skippable_bytes.saturating_add((CHUNK_HEADER_SIZE + chunk_len) as u64);
                if skippable_chunks > limits.max_skippable_chunks()
                    || skippable_bytes > limits.max_skippable_bytes()
                {
                    return Err(Error::SkippableLimitExceeded);
                }
            }
        }
    }

    if !started {
        return Err(Error::CorruptData("empty input is not a valid stream"));
    }
    if expect_eof {
        return Err(Error::CorruptData("stream missing mandatory EOF chunk"));
    }

    let total_usize = usize::try_from(total_decoded).map_err(|_| Error::OutputLimitExceeded {
        declared: total_decoded,
        limit: usize::MAX as u64,
    })?;
    Ok(PrescanResult {
        jobs,
        total_decoded: total_usize,
        consumed: pos,
    })
}

fn execute_decode_jobs(
    src: &[u8],
    jobs: &[DecodeJob],
    dst: &mut [u8],
    verify: bool,
    concurrency: usize,
    pulse: Option<&dyn Pulse>,
) -> CoreResult<()> {
    if jobs.is_empty() {
        return Ok(());
    }
    let workers = concurrency.max(1).min(jobs.len());
    let mut rem = dst;
    let mut work: Vec<(usize, &mut [u8])> = Vec::new();
    work.try_reserve_exact(jobs.len())
        .map_err(|_| Error::AllocationFailed)?;
    for (i, job) in jobs.iter().enumerate() {
        let (head, tail) = rem.split_at_mut(job.dlen);
        work.push((i, head));
        rem = tail;
    }

    let queue = Mutex::new(work);
    let first_err: Mutex<Option<Error>> = Mutex::new(None);
    let abort = AtomicBool::new(false);

    std::thread::scope(|scope| {
        for _ in 0..workers {
            scope.spawn(|| {
                let mut bdec = BlockDecoder::new();
                #[cfg(feature = "decode-simd")]
                let mut xxh3 = zenhash::Xxh3::new();
                let shared_stop = SharedStop {
                    abort: &abort,
                    pulse,
                };
                let worker_pulse = StopOnly::borrowed(&shared_stop);

                loop {
                    if abort.load(Ordering::Relaxed) {
                        break;
                    }
                    let item = {
                        let mut g = queue.lock().unwrap_or_else(PoisonError::into_inner);
                        g.pop()
                    };
                    let Some((idx, slot)) = item else {
                        break;
                    };
                    let res = run_one_decode_job(
                        src,
                        &jobs[idx],
                        slot,
                        verify,
                        &mut bdec,
                        #[cfg(feature = "decode-simd")]
                        &mut xxh3,
                        &worker_pulse,
                    );
                    if let Err(err) = res {
                        abort.store(true, Ordering::Relaxed);
                        let mut g = first_err.lock().unwrap_or_else(PoisonError::into_inner);
                        if g.is_none() {
                            *g = Some(err);
                        }
                        break;
                    }
                }
            });
        }
    });

    if let Some(err) = first_err
        .into_inner()
        .unwrap_or_else(PoisonError::into_inner)
    {
        return Err(err);
    }
    Ok(())
}

fn run_one_decode_job(
    src: &[u8],
    job: &DecodeJob,
    slot: &mut [u8],
    verify: bool,
    bdec: &mut BlockDecoder,
    #[cfg(feature = "decode-simd")] xxh3: &mut zenhash::Xxh3,
    pulse: &dyn Pulse,
) -> CoreResult<()> {
    pulse.check()?;
    match job.kind {
        JobKind::Uncompressed {
            data_start,
            data_end,
            expected_crc,
        } => {
            let data = &src[data_start..data_end];
            if verify && crc32c::masked_crc32c(data) != expected_crc {
                return Err(Error::ChecksumMismatch);
            }
            slot.copy_from_slice(data);
            Ok(())
        }
        JobKind::Classic {
            block_start,
            block_end,
            bhdr,
            expected_crc,
            compressed_crc,
            max_blk,
        } => {
            let block_bytes = &src[block_start..block_end];
            if verify
                && compressed_crc
                && crc32c::masked_crc32c(&block_bytes[bhdr.body_offset()..]) != expected_crc
            {
                return Err(Error::ChecksumMismatch);
            }
            bdec.set_max_block_size(max_blk);
            bdec.decode_body_into(bhdr, block_bytes, slot, Some(pulse))
                .map_err(|e| e.decompose().0)?;
            if verify && !compressed_crc && crc32c::masked_crc32c(slot) != expected_crc {
                return Err(Error::ChecksumMismatch);
            }
            Ok(())
        }
        #[cfg(feature = "decode-simd")]
        JobKind::Simd {
            body_start,
            body_end,
            prescan,
            expected_hash,
            max_blk,
        } => {
            let body = &src[body_start..body_end];
            bdec.set_max_block_size(max_blk);
            if verify {
                xxh3.reset();
                bdec.decode_simd_prescanned_with(body, slot, prescan, Some(pulse), |chunk| {
                    xxh3.update(chunk)
                })
                .map_err(|e| e.decompose().0)?;
                if xxh3.digest() != expected_hash {
                    return Err(Error::ChecksumMismatch);
                }
            } else {
                bdec.decode_simd_prescanned_with(body, slot, prescan, Some(pulse), |_| {})
                    .map_err(|e| e.decompose().0)?;
            }
            Ok(())
        }
    }
}

/// Direct-into-memory concurrent `.mz` stream decoder (`std` only).
pub(super) fn decode_into_concurrent(
    src: &[u8],
    dst: &mut [u8],
    limits: &Limits,
    verify: bool,
    concurrency: usize,
    pulse: Option<&dyn Pulse>,
) -> Result<DecodeOutcome> {
    let scan = prescan_stream(src, limits, pulse).map_err(|e| at!(e))?;
    if scan.total_decoded > dst.len() {
        return Err(at!(Error::InsufficientSpace {
            needed: scan.total_decoded,
            available: dst.len(),
        }));
    }
    let out_slice = &mut dst[..scan.total_decoded];
    if let Err(err) = execute_decode_jobs(src, &scan.jobs, out_slice, verify, concurrency, pulse) {
        out_slice.fill(0);
        return Err(at!(err));
    }
    Ok(DecodeOutcome::new(scan.consumed, scan.total_decoded))
}

/// Concurrent `.mz` stream decode into a single fallibly allocated `Vec<u8>`.
pub(super) fn decode_to_vec_concurrent(
    src: &[u8],
    limits: &Limits,
    verify: bool,
    concurrency: usize,
    pulse: Option<&dyn Pulse>,
) -> Result<Vec<u8>> {
    let scan = prescan_stream(src, limits, pulse).map_err(|e| at!(e))?;
    let mut out = bytemuck::allocation::try_zeroed_vec::<u8>(scan.total_decoded)
        .map_err(|_| at!(Error::AllocationFailed))?;
    execute_decode_jobs(src, &scan.jobs, &mut out, verify, concurrency, pulse)
        .map_err(|e| at!(e))?;
    Ok(out)
}

/// Concurrent multi-block encoding appending wire-exact chunks to `out` and updating `index`.
#[cfg(any(feature = "encode-classic", feature = "encode-simd"))]
pub(super) fn encode_blocks_concurrent(
    config: StreamConfig,
    blocks: &[&[u8]],
    out: &mut Vec<u8>,
    stream_start: usize,
    index: &mut Option<StreamIndex>,
    uncomp_off: &mut u64,
    pulse: Option<&dyn Pulse>,
) -> Result<()> {
    let n_blocks = blocks.len();
    let workers = config.concurrency.max(1).min(n_blocks);
    let mut encoded: Vec<Vec<u8>> = Vec::new();
    encoded
        .try_reserve_exact(n_blocks)
        .map_err(|_| at!(Error::AllocationFailed))?;
    encoded.resize_with(n_blocks, Vec::new);

    let next_idx = AtomicUsize::new(0);
    let abort = AtomicBool::new(false);
    let first_err: Mutex<Option<Error>> = Mutex::new(None);
    let slots = Mutex::new(encoded);

    std::thread::scope(|scope| {
        for _ in 0..workers {
            scope.spawn(|| {
                let mut local_cfg = config;
                local_cfg.concurrency = 1;
                let mut enc = StreamEncoder::new(local_cfg);
                let shared_stop = SharedStop {
                    abort: &abort,
                    pulse,
                };
                let worker_pulse = StopOnly::borrowed(&shared_stop);

                loop {
                    if abort.load(Ordering::Relaxed) {
                        break;
                    }
                    let i = next_idx.fetch_add(1, Ordering::Relaxed);
                    if i >= n_blocks {
                        break;
                    }
                    let mut chunk_wire = Vec::new();
                    match enc.encode_single_chunk(&mut chunk_wire, blocks[i], Some(&worker_pulse)) {
                        Ok(()) => {
                            let mut g = slots.lock().unwrap_or_else(PoisonError::into_inner);
                            g[i] = chunk_wire;
                        }
                        Err(err) => {
                            abort.store(true, Ordering::Relaxed);
                            let mut g = first_err.lock().unwrap_or_else(PoisonError::into_inner);
                            if g.is_none() {
                                *g = Some(err.decompose().0);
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
        return Err(at!(err));
    }

    let encoded = slots.into_inner().unwrap_or_else(PoisonError::into_inner);
    let total_wire: usize = encoded.iter().map(Vec::len).sum();
    out.try_reserve(total_wire)
        .map_err(|_| at!(Error::AllocationFailed))?;
    for (chunk_wire, &raw_block) in encoded.iter().zip(blocks.iter()) {
        if let Some(idx) = index.as_mut() {
            idx.add((out.len() - stream_start) as u64, *uncomp_off)?;
        }
        out.extend_from_slice(chunk_wire);
        *uncomp_off += raw_block.len() as u64;
    }
    Ok(())
}
