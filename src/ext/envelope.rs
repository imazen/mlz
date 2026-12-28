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

//! Composable `ByteCodec` trait and self-describing `MLZX` extension envelope.
//!
//! Strictly opt-in (`ext-envelope`) and completely separate from wire-exact MinLZ v1.1
//! blocks and `.mz` streams.
//!
//! Wire format (`MLZX` v1):
//! - `0..4`: magic `b"MLZX"`
//! - `4`:    version (`1`)
//! - `5`:    `TransformId` byte
//! - `6`:    `CodecId` byte
//! - `7`:    flags (`bit 0`: multi-plane independent coding)
//! - `uvarint(uncompressed_len)`
//! - Single-plane (`flags & 1 == 0`): raw codec payload bytes
//! - Multi-plane (`flags & 1 != 0`): `[n_planes: u8, (plane_raw_len: uvarint, plane_comp_len: uvarint, plane_codec: u8)*n_planes, plane_payloads...]`

use alloc::vec::Vec;
use how_far::Pulse;
use whereat::at;

use crate::error::{DecodeOutcome, Error, Limits, Result};
use crate::varint::get_uvarint;

/// Magic header for `mlz::ext::envelope` frames (`b"MLZX"`).
pub const MLZX_MAGIC: &[u8; 4] = b"MLZX";
const MLZX_VERSION: u8 = 1;
const FLAG_MULTI_PLANE: u8 = 1 << 0;

/// Reversible transform identifier stored in an `MLZX` header.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[repr(u8)]
#[non_exhaustive]
pub enum TransformId {
    /// Identity (no transform).
    #[default]
    None = 0,
    /// 2-byte stream split (`LsbFirst`).
    Bss2 = 1,
    /// 4-byte stream split (`LsbFirst`).
    Bss4 = 2,
    /// 8-byte stream split (`LsbFirst`).
    Bss8 = 3,
    /// IEEE-754 `f32` exponent + sign/mantissa 4-plane split.
    ZsplitF32 = 4,
    /// `bf16` exponent + sign/mantissa 2-plane split.
    ZsplitBf16 = 5,
    /// Signed `i8` zigzag encoding.
    ZigzagI8 = 6,
    /// Wrapping `u8` first-order delta.
    DeltaU8 = 7,
    /// IEEE-754 `f32` order-preserving total-order mapping.
    FloatTotalOrderF32 = 8,
    /// IEEE-754 `f64` order-preserving total-order mapping.
    FloatTotalOrderF64 = 9,
}

impl TransformId {
    #[inline]
    fn from_byte(b: u8) -> Option<Self> {
        match b {
            0 => Some(Self::None),
            1 => Some(Self::Bss2),
            2 => Some(Self::Bss4),
            3 => Some(Self::Bss8),
            4 => Some(Self::ZsplitF32),
            5 => Some(Self::ZsplitBf16),
            6 => Some(Self::ZigzagI8),
            7 => Some(Self::DeltaU8),
            8 => Some(Self::FloatTotalOrderF32),
            9 => Some(Self::FloatTotalOrderF64),
            _ => None,
        }
    }

    #[inline]
    const fn plane_count(self) -> usize {
        match self {
            Self::Bss2 | Self::ZsplitBf16 => 2,
            Self::Bss4 | Self::ZsplitF32 => 4,
            Self::Bss8 => 8,
            _ => 1,
        }
    }
}

/// Inner byte codec identifier stored in an `MLZX` header.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[repr(u8)]
#[non_exhaustive]
pub enum CodecId {
    /// Uncompressed stored bytes.
    #[default]
    Stored = 0,
    /// Single MinLZ block (Classic or SIMD, self-described by leading `0x00` header).
    MinLzBlock = 1,
    /// 4-stream `FlatRans16` order-0 byte rANS (`ext-rans-flat`).
    FlatRans16 = 2,
    /// 16-lane interleaved `SimdRans16` order-0 byte rANS (`ext-rans-simd`).
    SimdRans16 = 3,
}

impl CodecId {
    #[inline]
    fn from_byte(b: u8) -> Option<Self> {
        match b {
            0 => Some(Self::Stored),
            1 => Some(Self::MinLzBlock),
            2 => Some(Self::FlatRans16),
            3 => Some(Self::SimdRans16),
            _ => None,
        }
    }
}

/// Composable byte-slice codec interface used by [`encode_envelope`] / [`decode_envelope`].
pub trait ByteCodec {
    /// Returns the wire [`CodecId`] identifying this codec inside `MLZX` frames.
    fn codec_id(&self) -> CodecId;

    /// Compresses `src` into a newly allocated buffer.
    fn encode_to_vec(&mut self, src: &[u8], pulse: Option<&dyn Pulse>) -> Result<Vec<u8>>;

    /// Decompresses `src` into exact-sized `dst`.
    fn decode_into(
        &mut self,
        src: &[u8],
        dst: &mut [u8],
        pulse: Option<&dyn Pulse>,
    ) -> Result<DecodeOutcome>;
}

/// Pass-through uncompressed codec (`CodecId::Stored`).
#[derive(Debug, Default, Clone, Copy)]
pub struct StoredCodec;

impl ByteCodec for StoredCodec {
    #[inline]
    fn codec_id(&self) -> CodecId {
        CodecId::Stored
    }

    fn encode_to_vec(&mut self, src: &[u8], pulse: Option<&dyn Pulse>) -> Result<Vec<u8>> {
        if let Some(p) = pulse {
            p.check().map_err(|r| at!(Error::Stopped(r)))?;
        }
        let mut out = Vec::new();
        out.try_reserve_exact(src.len())
            .map_err(|_| at!(Error::AllocationFailed))?;
        out.extend_from_slice(src);
        Ok(out)
    }

    fn decode_into(
        &mut self,
        src: &[u8],
        dst: &mut [u8],
        pulse: Option<&dyn Pulse>,
    ) -> Result<DecodeOutcome> {
        if let Some(p) = pulse {
            p.check().map_err(|r| at!(Error::Stopped(r)))?;
        }
        if src.len() != dst.len() {
            return Err(at!(Error::CorruptData("stored plane length mismatch")));
        }
        dst.copy_from_slice(src);
        Ok(DecodeOutcome::new(src.len(), dst.len()))
    }
}

#[cfg(feature = "ext-rans-flat")]
impl ByteCodec for crate::ext::rans::FlatRans16 {
    #[inline]
    fn codec_id(&self) -> CodecId {
        CodecId::FlatRans16
    }

    fn encode_to_vec(&mut self, src: &[u8], pulse: Option<&dyn Pulse>) -> Result<Vec<u8>> {
        self.encode_block(src, pulse)
    }

    fn decode_into(
        &mut self,
        src: &[u8],
        dst: &mut [u8],
        pulse: Option<&dyn Pulse>,
    ) -> Result<DecodeOutcome> {
        self.decode_block_into(src, dst, pulse)
    }
}

#[cfg(feature = "ext-rans-simd")]
impl ByteCodec for crate::ext::rans::SimdRans16 {
    #[inline]
    fn codec_id(&self) -> CodecId {
        CodecId::SimdRans16
    }

    fn encode_to_vec(&mut self, src: &[u8], pulse: Option<&dyn Pulse>) -> Result<Vec<u8>> {
        self.encode_block(src, pulse)
    }

    fn decode_into(
        &mut self,
        src: &[u8],
        dst: &mut [u8],
        pulse: Option<&dyn Pulse>,
    ) -> Result<DecodeOutcome> {
        self.decode_block_into(src, dst, pulse)
    }
}

/// Composable `ByteCodec` adapter wrapping MinLZ single-block compression/decompression.
#[cfg(any(feature = "encode-classic", feature = "encode-simd"))]
#[derive(Debug)]
pub struct MinLzBlockCodec {
    encoder: crate::block::BlockEncoder,
    decoder: crate::block::BlockDecoder,
}

#[cfg(any(feature = "encode-classic", feature = "encode-simd"))]
impl MinLzBlockCodec {
    /// Creates a MinLZ block codec using `level`.
    #[inline]
    pub fn new(level: crate::block::Level) -> Self {
        Self {
            encoder: crate::block::BlockEncoder::new(level),
            decoder: crate::block::BlockDecoder::new(),
        }
    }

    /// Configures decode [`Limits`].
    #[inline]
    pub fn with_limits(mut self, limits: Limits) -> Self {
        self.decoder = self.decoder.with_limits(limits);
        self
    }
}

#[cfg(any(feature = "encode-classic", feature = "encode-simd"))]
impl ByteCodec for MinLzBlockCodec {
    #[inline]
    fn codec_id(&self) -> CodecId {
        CodecId::MinLzBlock
    }

    fn encode_to_vec(&mut self, src: &[u8], pulse: Option<&dyn Pulse>) -> Result<Vec<u8>> {
        self.encoder.encode_to_vec(src, pulse)
    }

    fn decode_into(
        &mut self,
        src: &[u8],
        dst: &mut [u8],
        pulse: Option<&dyn Pulse>,
    ) -> Result<DecodeOutcome> {
        self.decoder.decode_into(src, dst, pulse)
    }
}

/// Parsed `MLZX` extension frame header.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub struct EnvelopeHeader {
    transform: TransformId,
    codec: CodecId,
    multi_plane: bool,
    uncompressed_len: usize,
    payload_offset: usize,
}

impl EnvelopeHeader {
    /// Configured forward/inverse transform.
    #[inline]
    pub const fn transform(&self) -> TransformId {
        self.transform
    }

    /// Primary inner codec.
    #[inline]
    pub const fn codec(&self) -> CodecId {
        self.codec
    }

    /// Whether planes were encoded independently.
    #[inline]
    pub const fn is_multi_plane(&self) -> bool {
        self.multi_plane
    }

    /// Declared uncompressed byte length.
    #[inline]
    pub const fn uncompressed_len(&self) -> usize {
        self.uncompressed_len
    }
}

/// Parses an `MLZX` frame header without allocating.
pub fn parse_envelope_header(src: &[u8]) -> Result<EnvelopeHeader> {
    if src.len() < 9 || &src[..4] != MLZX_MAGIC {
        return Err(at!(Error::InvalidHeader));
    }
    if src[4] != MLZX_VERSION {
        return Err(at!(Error::UnsupportedFeature("unsupported MLZX version")));
    }
    let transform = TransformId::from_byte(src[5])
        .ok_or_else(|| at!(Error::UnsupportedFeature("unknown MLZX transform")))?;
    let codec = CodecId::from_byte(src[6])
        .ok_or_else(|| at!(Error::UnsupportedFeature("unknown MLZX codec")))?;
    let flags = src[7];
    if (flags & !FLAG_MULTI_PLANE) != 0 {
        return Err(at!(Error::UnsupportedFeature("unknown MLZX header flag")));
    }
    let (ulen_u64, n) = get_uvarint(&src[8..]).ok_or_else(|| at!(Error::InvalidHeader))?;
    let uncompressed_len = usize::try_from(ulen_u64).map_err(|_| {
        at!(Error::OutputLimitExceeded {
            declared: ulen_u64,
            limit: usize::MAX as u64,
        })
    })?;
    Ok(EnvelopeHeader {
        transform,
        codec,
        multi_plane: (flags & FLAG_MULTI_PLANE) != 0,
        uncompressed_len,
        payload_offset: 8 + n,
    })
}

/// Encodes `src` into an `MLZX` frame applying `transform` followed by `codec`.
///
/// When `multi_plane` is `true` and `transform` splits into `K > 1` planes (`Bss2`, `Bss4`,
/// `Bss8`, `ZsplitF32`, `ZsplitBf16`), each plane is compressed independently and automatically
/// falls back to [`CodecId::Stored`] if incompressible!
pub fn encode_envelope<C: ByteCodec>(
    src: &[u8],
    transform: TransformId,
    codec: &mut C,
    multi_plane: bool,
    pulse: Option<&dyn Pulse>,
) -> Result<Vec<u8>> {
    if let Some(p) = pulse {
        p.check().map_err(|r| at!(Error::Stopped(r)))?;
    }
    let transformed;
    let input: &[u8] = if transform == TransformId::None {
        src
    } else {
        let mut buf = bytemuck::allocation::try_zeroed_vec::<u8>(src.len())
            .map_err(|_| at!(Error::AllocationFailed))?;
        apply_forward_transform(transform, src, &mut buf)?;
        transformed = buf;
        &transformed
    };

    let planes = transform.plane_count();
    let use_multi =
        multi_plane && planes > 1 && input.len().is_multiple_of(planes) && !input.is_empty();

    let mut out = Vec::new();
    out.try_reserve(16 + input.len())
        .map_err(|_| at!(Error::AllocationFailed))?;
    out.extend_from_slice(MLZX_MAGIC);
    out.push(MLZX_VERSION);
    out.push(transform as u8);
    out.push(codec.codec_id() as u8);
    out.push(if use_multi { FLAG_MULTI_PLANE } else { 0 });
    push_uvarint(&mut out, src.len() as u64);

    if use_multi {
        let plane_len = input.len() / planes;
        let mut encoded_planes: Vec<(CodecId, Vec<u8>)> = Vec::new();
        encoded_planes
            .try_reserve_exact(planes)
            .map_err(|_| at!(Error::AllocationFailed))?;
        for p in 0..planes {
            let slice = &input[p * plane_len..(p + 1) * plane_len];
            let comp = codec.encode_to_vec(slice, pulse)?;
            if comp.len() < slice.len() {
                encoded_planes.push((codec.codec_id(), comp));
            } else {
                let mut raw = Vec::new();
                raw.try_reserve_exact(slice.len())
                    .map_err(|_| at!(Error::AllocationFailed))?;
                raw.extend_from_slice(slice);
                encoded_planes.push((CodecId::Stored, raw));
            }
        }
        out.push(planes as u8);
        for (cid, data) in &encoded_planes {
            push_uvarint(&mut out, plane_len as u64);
            push_uvarint(&mut out, data.len() as u64);
            out.push(*cid as u8);
        }
        for (_, data) in &encoded_planes {
            out.try_reserve(data.len())
                .map_err(|_| at!(Error::AllocationFailed))?;
            out.extend_from_slice(data);
        }
    } else {
        let comp = codec.encode_to_vec(input, pulse)?;
        if comp.len() < input.len() {
            out.try_reserve(comp.len())
                .map_err(|_| at!(Error::AllocationFailed))?;
            out.extend_from_slice(&comp);
        } else {
            out[6] = CodecId::Stored as u8;
            out.try_reserve(input.len())
                .map_err(|_| at!(Error::AllocationFailed))?;
            out.extend_from_slice(input);
        }
    }

    Ok(out)
}

/// Decodes a self-describing `MLZX` frame enforcing `limits` BEFORE allocating output or
/// intermediate transform buffers.
pub fn decode_envelope(src: &[u8], limits: Limits, pulse: Option<&dyn Pulse>) -> Result<Vec<u8>> {
    if let Some(p) = pulse {
        p.check().map_err(|r| at!(Error::Stopped(r)))?;
    }
    let hdr = parse_envelope_header(src)?;
    let ulen = hdr.uncompressed_len;
    limits
        .check_stream_output(src.len(), ulen as u64)
        .map_err(|e| at!(e))?;

    let payload = &src[hdr.payload_offset..];
    let mut work = bytemuck::allocation::try_zeroed_vec::<u8>(ulen)
        .map_err(|_| at!(Error::AllocationFailed))?;

    if hdr.multi_plane {
        let (&n_planes_u8, mut cur) = payload
            .split_first()
            .ok_or_else(|| at!(Error::CorruptData("truncated MLZX multi-plane header")))?;
        let n_planes = usize::from(n_planes_u8);
        if n_planes == 0 || n_planes > 16 {
            return Err(at!(Error::CorruptData("invalid MLZX plane count")));
        }
        let mut meta = [(0usize, 0usize, CodecId::Stored); 16];
        let mut sum_raw = 0usize;
        for slot in &mut meta[..n_planes] {
            let (rl_u64, m1) = get_uvarint(cur)
                .ok_or_else(|| at!(Error::CorruptData("truncated MLZX plane raw_len")))?;
            cur = &cur[m1..];
            let (cl_u64, m2) = get_uvarint(cur)
                .ok_or_else(|| at!(Error::CorruptData("truncated MLZX plane comp_len")))?;
            cur = &cur[m2..];
            let (&cid_b, rest) = cur
                .split_first()
                .ok_or_else(|| at!(Error::CorruptData("truncated MLZX plane codec")))?;
            cur = rest;
            let cid = CodecId::from_byte(cid_b)
                .ok_or_else(|| at!(Error::UnsupportedFeature("unknown MLZX plane codec")))?;
            let rl = usize::try_from(rl_u64)
                .map_err(|_| at!(Error::CorruptData("MLZX plane raw_len overflow")))?;
            let cl = usize::try_from(cl_u64)
                .map_err(|_| at!(Error::CorruptData("MLZX plane comp_len overflow")))?;
            sum_raw = sum_raw
                .checked_add(rl)
                .ok_or_else(|| at!(Error::CorruptData("MLZX plane raw sum overflow")))?;
            *slot = (rl, cl, cid);
        }
        if sum_raw != ulen {
            return Err(at!(Error::CorruptData(
                "MLZX plane lengths do not sum to ulen"
            )));
        }
        let mut dst_off = 0usize;
        for &(rl, cl, cid) in &meta[..n_planes] {
            if cur.len() < cl {
                return Err(at!(Error::CorruptData("truncated MLZX plane data")));
            }
            let (pdata, rest) = cur.split_at(cl);
            cur = rest;
            decode_by_codec_id(cid, pdata, &mut work[dst_off..dst_off + rl], limits, pulse)?;
            dst_off += rl;
        }
        if !cur.is_empty() {
            return Err(at!(Error::TrailingData));
        }
    } else {
        decode_by_codec_id(hdr.codec, payload, &mut work, limits, pulse)?;
    }

    if hdr.transform == TransformId::None {
        return Ok(work);
    }
    let mut out = bytemuck::allocation::try_zeroed_vec::<u8>(ulen)
        .map_err(|_| at!(Error::AllocationFailed))?;
    apply_inverse_transform(hdr.transform, &work, &mut out)?;
    Ok(out)
}

fn decode_by_codec_id(
    cid: CodecId,
    src: &[u8],
    dst: &mut [u8],
    limits: Limits,
    pulse: Option<&dyn Pulse>,
) -> Result<()> {
    match cid {
        CodecId::Stored => {
            StoredCodec.decode_into(src, dst, pulse)?;
            Ok(())
        }
        CodecId::MinLzBlock => {
            let mut dec = crate::block::BlockDecoder::new().with_limits(limits);
            dec.decode_into(src, dst, pulse)?;
            Ok(())
        }
        CodecId::FlatRans16 => {
            #[cfg(feature = "ext-rans-flat")]
            {
                let mut dec = crate::ext::rans::FlatRans16::new().with_limits(limits);
                dec.decode_block_into(src, dst, pulse)?;
                Ok(())
            }
            #[cfg(not(feature = "ext-rans-flat"))]
            {
                let _ = (src, dst, limits, pulse);
                Err(at!(Error::UnsupportedFeature(
                    "enable `ext-rans-flat` to decode FlatRans16 MLZX payload"
                )))
            }
        }
        CodecId::SimdRans16 => {
            #[cfg(feature = "ext-rans-simd")]
            {
                let mut dec = crate::ext::rans::SimdRans16::new().with_limits(limits);
                dec.decode_block_into(src, dst, pulse)?;
                Ok(())
            }
            #[cfg(not(feature = "ext-rans-simd"))]
            {
                let _ = (src, dst, limits, pulse);
                Err(at!(Error::UnsupportedFeature(
                    "enable `ext-rans-simd` to decode SimdRans16 MLZX payload"
                )))
            }
        }
    }
}

fn apply_forward_transform(t: TransformId, src: &[u8], dst: &mut [u8]) -> Result<()> {
    #[cfg(feature = "ext-transforms")]
    {
        use crate::ext::transforms::{self, BytePlaneOrder};
        let r = match t {
            TransformId::None => {
                dst.copy_from_slice(src);
                Ok(())
            }
            TransformId::Bss2 => transforms::bss2_encode(src, dst, BytePlaneOrder::LsbFirst),
            TransformId::Bss4 => transforms::bss4_encode(src, dst, BytePlaneOrder::LsbFirst),
            TransformId::Bss8 => transforms::bss8_encode(src, dst, BytePlaneOrder::LsbFirst),
            TransformId::ZsplitF32 => transforms::zsplit_f32_contiguous(src, dst),
            TransformId::ZsplitBf16 => transforms::zsplit_bf16_contiguous(src, dst),
            TransformId::ZigzagI8 => transforms::zigzag_encode_i8(src, dst),
            TransformId::DeltaU8 => transforms::delta_encode_u8(src, dst),
            TransformId::FloatTotalOrderF32 => transforms::float_total_order_f32_encode(src, dst),
            TransformId::FloatTotalOrderF64 => transforms::float_total_order_f64_encode(src, dst),
        };
        r.map_err(|e| at!(e))
    }
    #[cfg(not(feature = "ext-transforms"))]
    {
        let _ = (src, dst);
        match t {
            TransformId::None => Ok(()),
            _ => Err(at!(Error::UnsupportedFeature(
                "enable `ext-transforms` for MLZX transforms"
            ))),
        }
    }
}

fn apply_inverse_transform(t: TransformId, src: &[u8], dst: &mut [u8]) -> Result<()> {
    #[cfg(feature = "ext-transforms")]
    {
        use crate::ext::transforms::{self, BytePlaneOrder};
        let r = match t {
            TransformId::None => {
                dst.copy_from_slice(src);
                Ok(())
            }
            TransformId::Bss2 => transforms::bss2_decode(src, dst, BytePlaneOrder::LsbFirst),
            TransformId::Bss4 => transforms::bss4_decode(src, dst, BytePlaneOrder::LsbFirst),
            TransformId::Bss8 => transforms::bss8_decode(src, dst, BytePlaneOrder::LsbFirst),
            TransformId::ZsplitF32 => transforms::zjoin_f32_contiguous(src, dst),
            TransformId::ZsplitBf16 => transforms::zjoin_bf16_contiguous(src, dst),
            TransformId::ZigzagI8 => transforms::zigzag_decode_i8(src, dst),
            TransformId::DeltaU8 => transforms::delta_decode_u8(src, dst),
            TransformId::FloatTotalOrderF32 => transforms::float_total_order_f32_decode(src, dst),
            TransformId::FloatTotalOrderF64 => transforms::float_total_order_f64_decode(src, dst),
        };
        r.map_err(|e| at!(e))
    }
    #[cfg(not(feature = "ext-transforms"))]
    {
        let _ = (src, dst);
        match t {
            TransformId::None => Ok(()),
            _ => Err(at!(Error::UnsupportedFeature(
                "enable `ext-transforms` for MLZX transforms"
            ))),
        }
    }
}

#[inline]
fn push_uvarint(dst: &mut Vec<u8>, mut x: u64) {
    while x >= 0x80 {
        dst.push((x as u8) | 0x80);
        x >>= 7;
    }
    dst.push(x as u8);
}
