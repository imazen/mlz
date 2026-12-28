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

//! Wire-exact MinLZ v1.1 block decoders and encoders.
//!
//! - `ClassicDecoder` (`decode-classic`): zero-allocation `core`-only (`no_alloc`) decoder
//!   for Literal and Classic MinLZ blocks.
//! - `SimdBlockDecoder` (`decode-simd`): dedicated MinLZ v1.1 SIMD + Literal block decoder
//!   (never pulls in Classic LZ77 codegen).
//! - `BlockDecoder` (`alloc`): unified MinLZ v1.1 block decoder dispatching across all
//!   enabled block formats.
//! - `BlockEncoder` (`encode-classic` / `encode-simd` / `encode-ultra`): reusable encoder
//!   with outlined per-level runners and wire-exact `SimdOptions`.

#[cfg(feature = "decode-classic")]
pub(crate) mod classic;
#[cfg(any(feature = "encode-classic", feature = "encode-simd"))]
pub(crate) mod encode;
#[cfg(feature = "decode-simd")]
pub(crate) mod simd_decode;
#[cfg(feature = "decode-simd")]
mod simd_exec;

#[cfg(feature = "encode-simd")]
pub use encode::SimdOptions;
#[cfg(any(feature = "encode-classic", feature = "encode-simd"))]
pub use encode::{BlockEncoder, Level};

#[cfg(feature = "alloc")]
use alloc::vec::Vec;
#[cfg(feature = "decode-classic")]
use enough::Stop;
#[cfg(feature = "alloc")]
use how_far::Pulse;
#[cfg(feature = "alloc")]
use whereat::at;

#[cfg(feature = "decode-classic")]
use crate::error::CoreResult;
#[cfg(any(feature = "decode-classic", feature = "alloc"))]
use crate::error::{BlockFormat, DecodeOutcome, Error, Limits, parse_block_header};
#[cfg(feature = "alloc")]
use crate::error::{BlockHeader, ResourceEstimate, Result};

/// Zero-allocation `core`-only (`no_alloc`) MinLZ Classic + Literal block decoder.
///
/// Works even with `--no-default-features --features decode-classic` (no `alloc`, no `std`,
/// no proc-macros) and performs `0` heap allocations during `decode_into`.
#[cfg(feature = "decode-classic")]
#[derive(Debug, Clone, Copy, Default)]
pub struct ClassicDecoder {
    limits: Limits,
}

#[cfg(feature = "decode-classic")]
impl ClassicDecoder {
    /// Creates a new zero-allocation classic block decoder with default [`Limits`].
    #[inline]
    pub const fn new() -> Self {
        Self {
            limits: Limits::new(),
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

    /// Updates resource and compression-bomb [`Limits`] in place while keeping decoder scratch.
    #[inline]
    pub fn set_limits(&mut self, limits: Limits) {
        self.limits = limits;
    }

    /// Decodes a Literal or Classic MinLZ block from `src` into `dst` with zero heap allocation.
    ///
    /// Returns [`Error::UnsupportedBlockFormat`] if `src` is a MinLZ v1.1 SIMD block.
    pub fn decode_into(
        &self,
        src: &[u8],
        dst: &mut [u8],
        stop: Option<&dyn Stop>,
    ) -> CoreResult<DecodeOutcome> {
        let hdr = parse_block_header(src)?;
        let dlen = hdr.decoded_len();
        self.limits.check_block(src.len(), dlen)?;
        if dlen > dst.len() {
            return Err(Error::InsufficientSpace {
                needed: dlen,
                available: dst.len(),
            });
        }
        let body = &src[hdr.body_offset()..];
        match hdr.format() {
            BlockFormat::Literal => {
                if let Some(s) = stop {
                    s.check()?;
                }
                dst[..dlen].copy_from_slice(body);
                Ok(DecodeOutcome::new(src.len(), dlen))
            }
            BlockFormat::Classic => {
                classic::decode_classic(&mut dst[..dlen], body, stop)?;
                Ok(DecodeOutcome::new(src.len(), dlen))
            }
            BlockFormat::Simd => Err(Error::UnsupportedBlockFormat(BlockFormat::Simd)),
        }
    }

    /// Decodes a Literal or Classic MinLZ block into a fallibly allocated `Vec<u8>`.
    #[cfg(feature = "alloc")]
    pub fn decode_to_vec(&self, src: &[u8], pulse: Option<&dyn Pulse>) -> Result<Vec<u8>> {
        let hdr = parse_block_header(src).map_err(|e| at!(e))?;
        let dlen = hdr.decoded_len();
        self.limits
            .check_block(src.len(), dlen)
            .map_err(|e| at!(e))?;
        if hdr.format() == BlockFormat::Simd {
            return Err(at!(Error::UnsupportedBlockFormat(BlockFormat::Simd)));
        }
        let mut out = bytemuck::allocation::try_zeroed_vec::<u8>(dlen)
            .map_err(|_| at!(Error::AllocationFailed))?;
        let stop_ref: Option<&dyn Stop> = pulse.map(|p| p as &dyn Stop);
        self.decode_into(src, &mut out, stop_ref)
            .map_err(|e| at!(e))?;
        Ok(out)
    }
}

/// Dedicated MinLZ v1.1 SIMD + Literal block decoder.
///
/// Never references Classic LZ77 decoding code, keeping WASM and native binaries minimal even
/// under Cargo feature unification. Pre-validates SIMD section headers before allocating scratch.
#[cfg(feature = "decode-simd")]
pub struct SimdBlockDecoder {
    limits: Limits,
    simd: Option<alloc::boxed::Box<simd_decode::SimdDecoder>>,
}

#[cfg(feature = "decode-simd")]
impl Default for SimdBlockDecoder {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(feature = "decode-simd")]
impl core::fmt::Debug for SimdBlockDecoder {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("SimdBlockDecoder")
            .field("limits", &self.limits)
            .finish_non_exhaustive()
    }
}

#[cfg(feature = "decode-simd")]
impl SimdBlockDecoder {
    /// Creates a new reusable SIMD block decoder without allocating.
    #[inline]
    pub const fn new() -> Self {
        Self {
            limits: Limits::new(),
            simd: None,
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

    /// Updates resource and compression-bomb [`Limits`] in place while keeping decoder scratch.
    #[inline]
    pub fn set_limits(&mut self, limits: Limits) {
        self.limits = limits;
    }

    /// Estimates working memory required to decode `header` (excluding caller's output buffer).
    #[inline]
    pub const fn estimate_resources(header: &BlockHeader) -> ResourceEstimate {
        header.estimate_decode_memory()
    }

    /// Approximate heap bytes currently retained by internal decoder scratch buffers.
    #[inline]
    pub fn retained_bytes(&self) -> usize {
        self.simd.as_deref().map_or(0, |s| {
            core::mem::size_of::<simd_decode::SimdDecoder>() + s.retained_bytes()
        })
    }

    fn simd_mut(&mut self) -> Result<&mut simd_decode::SimdDecoder> {
        if self.simd.is_none() {
            self.simd = Some(alloc::boxed::Box::new(simd_decode::SimdDecoder::new()));
        }
        Ok(self.simd.as_deref_mut().expect("simd just initialized"))
    }

    /// Decodes a Literal or MinLZ v1.1 SIMD block from `src` into `dst`.
    ///
    /// Returns [`Error::UnsupportedBlockFormat`] if `src` is a Classic LZ77 block.
    pub fn decode_into(
        &mut self,
        src: &[u8],
        dst: &mut [u8],
        pulse: Option<&dyn Pulse>,
    ) -> Result<DecodeOutcome> {
        let hdr = parse_block_header(src).map_err(|e| at!(e))?;
        let dlen = hdr.decoded_len();
        self.limits
            .check_block(src.len(), dlen)
            .map_err(|e| at!(e))?;
        if dlen > dst.len() {
            return Err(at!(Error::InsufficientSpace {
                needed: dlen,
                available: dst.len(),
            }));
        }
        let body = &src[hdr.body_offset()..];
        match hdr.format() {
            BlockFormat::Literal => {
                if let Some(p) = pulse {
                    p.check().map_err(|r| at!(Error::Stopped(r)))?;
                }
                dst[..dlen].copy_from_slice(body);
                Ok(DecodeOutcome::new(src.len(), dlen))
            }
            BlockFormat::Simd => {
                let simd = self.simd_mut()?;
                simd.decode(&mut dst[..dlen], body, pulse)
                    .map_err(|e| at!(e))?;
                Ok(DecodeOutcome::new(src.len(), dlen))
            }
            BlockFormat::Classic => Err(at!(Error::UnsupportedBlockFormat(BlockFormat::Classic))),
        }
    }

    /// Decodes a Literal or MinLZ v1.1 SIMD block into a fallibly allocated `Vec<u8>`.
    ///
    /// Performs zero-allocation structural pre-validation before allocating the output vector.
    pub fn decode_to_vec(&mut self, src: &[u8], pulse: Option<&dyn Pulse>) -> Result<Vec<u8>> {
        let hdr = parse_block_header(src).map_err(|e| at!(e))?;
        let dlen = hdr.decoded_len();
        self.limits
            .check_block(src.len(), dlen)
            .map_err(|e| at!(e))?;
        let body = &src[hdr.body_offset()..];
        let prescan = match hdr.format() {
            BlockFormat::Classic => {
                return Err(at!(Error::UnsupportedBlockFormat(BlockFormat::Classic)));
            }
            BlockFormat::Simd => {
                // Reject structurally corrupt SIMD headers BEFORE allocating `dlen` bytes!
                Some(simd_decode::prescan_simd_block(body, dlen).map_err(|e| at!(e))?)
            }
            BlockFormat::Literal => None,
        };
        let mut out = bytemuck::allocation::try_zeroed_vec::<u8>(dlen)
            .map_err(|_| at!(Error::AllocationFailed))?;
        if let Some(ps) = prescan {
            let simd = self.simd_mut()?;
            simd.decode_prescanned_with(&mut out[..dlen], body, ps, pulse, |_| {})
                .map_err(|e| at!(e))?;
        } else {
            if let Some(p) = pulse {
                p.check().map_err(|r| at!(Error::Stopped(r)))?;
            }
            out[..dlen].copy_from_slice(body);
        }
        Ok(out)
    }

    /// Decodes a Literal or MinLZ v1.1 SIMD block into a caller-reused `Vec<u8>` (replacing its
    /// contents), pre-validating SIMD headers before resizing `dst`. On error, `dst` is cleared.
    pub fn decode_reuse_vec(
        &mut self,
        src: &[u8],
        dst: &mut Vec<u8>,
        pulse: Option<&dyn Pulse>,
    ) -> Result<()> {
        let hdr = match parse_block_header(src) {
            Ok(h) => h,
            Err(e) => {
                dst.clear();
                return Err(at!(e));
            }
        };
        let dlen = hdr.decoded_len();
        if let Err(e) = self.limits.check_block(src.len(), dlen) {
            dst.clear();
            return Err(at!(e));
        }
        let body = &src[hdr.body_offset()..];
        let prescan = match hdr.format() {
            BlockFormat::Classic => {
                dst.clear();
                return Err(at!(Error::UnsupportedBlockFormat(BlockFormat::Classic)));
            }
            BlockFormat::Simd => match simd_decode::prescan_simd_block(body, dlen) {
                Ok(ps) => Some(ps),
                Err(e) => {
                    dst.clear();
                    return Err(at!(e));
                }
            },
            BlockFormat::Literal => None,
        };
        if dst.len() < dlen {
            if dst.try_reserve_exact(dlen - dst.len()).is_err() {
                dst.clear();
                return Err(at!(Error::AllocationFailed));
            }
            dst.resize(dlen, 0);
        } else {
            dst.truncate(dlen);
        }
        if let Some(ps) = prescan {
            let simd = match self.simd_mut() {
                Ok(s) => s,
                Err(e) => {
                    dst.clear();
                    return Err(e);
                }
            };
            if let Err(e) = simd.decode_prescanned_with(&mut dst[..dlen], body, ps, pulse, |_| {}) {
                dst.clear();
                return Err(at!(e));
            }
        } else {
            if let Some(p) = pulse
                && let Err(r) = p.check()
            {
                dst.clear();
                return Err(at!(Error::Stopped(r)));
            }
            dst[..dlen].copy_from_slice(body);
        }
        Ok(())
    }
}

/// Unified reusable MinLZ v1.1 block decoder dispatching across all enabled block formats.
///
/// Automatically decodes Literal blocks (always), Classic blocks (`decode-classic`), and
/// MinLZ v1.1 SIMD blocks (`decode-simd`). Disabled formats return
/// [`Error::UnsupportedBlockFormat`] before allocating.
#[cfg(feature = "alloc")]
pub struct BlockDecoder {
    limits: Limits,
    #[cfg(feature = "decode-simd")]
    simd: Option<alloc::boxed::Box<simd_decode::SimdDecoder>>,
}

#[cfg(feature = "alloc")]
impl Default for BlockDecoder {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(feature = "alloc")]
impl core::fmt::Debug for BlockDecoder {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("BlockDecoder")
            .field("limits", &self.limits)
            .finish_non_exhaustive()
    }
}

#[cfg(feature = "alloc")]
impl BlockDecoder {
    /// Creates a new reusable unified block decoder without allocating.
    #[inline]
    pub const fn new() -> Self {
        Self {
            limits: Limits::new(),
            #[cfg(feature = "decode-simd")]
            simd: None,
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

    /// Updates resource and compression-bomb [`Limits`] in place while keeping decoder scratch.
    #[inline]
    pub fn set_limits(&mut self, limits: Limits) {
        self.limits = limits;
    }

    #[cfg(feature = "stream")]
    #[inline]
    pub(crate) fn set_max_block_size(&mut self, max: usize) {
        self.limits = Limits::new().with_max_block_size(max);
    }

    #[cfg(all(feature = "stream", feature = "decode-simd"))]
    pub(crate) fn decode_simd_prescanned_with<F: FnMut(&[u8])>(
        &mut self,
        body: &[u8],
        dst: &mut [u8],
        prescan: (usize, usize, usize),
        pulse: Option<&dyn Pulse>,
        on_chunk: F,
    ) -> Result<()> {
        let simd = self.simd_mut();
        simd.decode_prescanned_with(dst, body, prescan, pulse, on_chunk)
            .map_err(|e| at!(e))
    }

    /// Estimates working memory required to decode `header` (excluding caller's output buffer).
    #[inline]
    pub const fn estimate_resources(header: &BlockHeader) -> ResourceEstimate {
        header.estimate_decode_memory()
    }

    /// Approximate heap bytes currently retained by internal decoder scratch buffers.
    #[inline]
    pub fn retained_bytes(&self) -> usize {
        #[cfg(feature = "decode-simd")]
        {
            self.simd.as_deref().map_or(0, |s| {
                core::mem::size_of::<simd_decode::SimdDecoder>() + s.retained_bytes()
            })
        }
        #[cfg(not(feature = "decode-simd"))]
        {
            0
        }
    }

    #[cfg(feature = "decode-simd")]
    fn simd_mut(&mut self) -> &mut simd_decode::SimdDecoder {
        if self.simd.is_none() {
            self.simd = Some(alloc::boxed::Box::new(simd_decode::SimdDecoder::new()));
        }
        self.simd.as_deref_mut().expect("simd just initialized")
    }

    /// Decodes a complete MinLZ v1.1 block (with leading `0x00` indicator) from `src` into `dst`.
    pub fn decode_into(
        &mut self,
        src: &[u8],
        dst: &mut [u8],
        pulse: Option<&dyn Pulse>,
    ) -> Result<DecodeOutcome> {
        let hdr = parse_block_header(src).map_err(|e| at!(e))?;
        self.decode_body_into(hdr, src, dst, pulse)
    }

    /// Shared internal path for both standalone blocks and `.mz` stream block chunks.
    pub(crate) fn decode_body_into(
        &mut self,
        hdr: BlockHeader,
        src: &[u8],
        dst: &mut [u8],
        pulse: Option<&dyn Pulse>,
    ) -> Result<DecodeOutcome> {
        let dlen = hdr.decoded_len();
        self.limits
            .check_block(src.len(), dlen)
            .map_err(|e| at!(e))?;
        if dlen > dst.len() {
            return Err(at!(Error::InsufficientSpace {
                needed: dlen,
                available: dst.len(),
            }));
        }
        let body = &src[hdr.body_offset()..];
        match hdr.format() {
            BlockFormat::Literal => {
                if let Some(p) = pulse {
                    p.check().map_err(|r| at!(Error::Stopped(r)))?;
                }
                dst[..dlen].copy_from_slice(body);
                Ok(DecodeOutcome::new(src.len(), dlen))
            }
            BlockFormat::Classic => {
                #[cfg(feature = "decode-classic")]
                {
                    let stop_ref: Option<&dyn Stop> = pulse.map(|p| p as &dyn Stop);
                    classic::decode_classic(&mut dst[..dlen], body, stop_ref)
                        .map_err(|e| at!(e))?;
                    Ok(DecodeOutcome::new(src.len(), dlen))
                }
                #[cfg(not(feature = "decode-classic"))]
                {
                    let _ = (body, pulse);
                    Err(at!(Error::UnsupportedBlockFormat(BlockFormat::Classic)))
                }
            }
            BlockFormat::Simd => {
                #[cfg(feature = "decode-simd")]
                {
                    let simd = self.simd_mut();
                    simd.decode(&mut dst[..dlen], body, pulse)
                        .map_err(|e| at!(e))?;
                    Ok(DecodeOutcome::new(src.len(), dlen))
                }
                #[cfg(not(feature = "decode-simd"))]
                {
                    let _ = (body, pulse);
                    Err(at!(Error::UnsupportedBlockFormat(BlockFormat::Simd)))
                }
            }
        }
    }

    /// Decodes a MinLZ v1.1 block into a fallibly allocated `Vec<u8>`.
    ///
    /// Enforces [`Limits`] and performs zero-allocation SIMD structural pre-validation before
    /// allocating output memory (without re-scanning during decode).
    pub fn decode_to_vec(&mut self, src: &[u8], pulse: Option<&dyn Pulse>) -> Result<Vec<u8>> {
        let hdr = parse_block_header(src).map_err(|e| at!(e))?;
        let dlen = hdr.decoded_len();
        self.limits
            .check_block(src.len(), dlen)
            .map_err(|e| at!(e))?;
        #[cfg(feature = "decode-simd")]
        let mut prescan: Option<(usize, usize, usize)> = None;
        match hdr.format() {
            BlockFormat::Literal => {}
            BlockFormat::Classic => {
                #[cfg(not(feature = "decode-classic"))]
                return Err(at!(Error::UnsupportedBlockFormat(BlockFormat::Classic)));
            }
            BlockFormat::Simd => {
                #[cfg(feature = "decode-simd")]
                {
                    let body = &src[hdr.body_offset()..];
                    prescan =
                        Some(simd_decode::prescan_simd_block(body, dlen).map_err(|e| at!(e))?);
                }
                #[cfg(not(feature = "decode-simd"))]
                return Err(at!(Error::UnsupportedBlockFormat(BlockFormat::Simd)));
            }
        }
        let mut out = bytemuck::allocation::try_zeroed_vec::<u8>(dlen)
            .map_err(|_| at!(Error::AllocationFailed))?;
        #[cfg(feature = "decode-simd")]
        if let Some(ps) = prescan {
            let body = &src[hdr.body_offset()..];
            self.simd_mut()
                .decode_prescanned_with(&mut out[..dlen], body, ps, pulse, |_| {})
                .map_err(|e| at!(e))?;
            return Ok(out);
        }
        self.decode_body_into(hdr, src, &mut out, pulse)?;
        Ok(out)
    }

    /// Decodes a MinLZ v1.1 block into a caller-reused `Vec<u8>` (replacing its contents).
    /// On error, `dst` is cleared.
    pub fn decode_reuse_vec(
        &mut self,
        src: &[u8],
        dst: &mut Vec<u8>,
        pulse: Option<&dyn Pulse>,
    ) -> Result<()> {
        let hdr = match parse_block_header(src) {
            Ok(h) => h,
            Err(e) => {
                dst.clear();
                return Err(at!(e));
            }
        };
        let dlen = hdr.decoded_len();
        if let Err(e) = self.limits.check_block(src.len(), dlen) {
            dst.clear();
            return Err(at!(e));
        }
        #[cfg(feature = "decode-simd")]
        let prescan = if hdr.format() == BlockFormat::Simd {
            match simd_decode::prescan_simd_block(&src[hdr.body_offset()..], dlen) {
                Ok(ps) => Some(ps),
                Err(e) => {
                    dst.clear();
                    return Err(at!(e));
                }
            }
        } else {
            None
        };
        if dst.len() < dlen {
            if dst.try_reserve_exact(dlen - dst.len()).is_err() {
                dst.clear();
                return Err(at!(Error::AllocationFailed));
            }
            dst.resize(dlen, 0);
        } else {
            dst.truncate(dlen);
        }
        #[cfg(feature = "decode-simd")]
        if let Some(ps) = prescan {
            let body = &src[hdr.body_offset()..];
            if let Err(e) =
                self.simd_mut()
                    .decode_prescanned_with(&mut dst[..dlen], body, ps, pulse, |_| {})
            {
                dst.clear();
                return Err(at!(e));
            }
            return Ok(());
        }
        if let Err(e) = self.decode_body_into(hdr, src, &mut dst[..dlen], pulse) {
            dst.clear();
            return Err(e);
        }
        Ok(())
    }
}
