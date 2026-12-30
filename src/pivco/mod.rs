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
// Modifications by Imazen: Pure safe-Rust (`#![forbid(unsafe_code)]`), granular feature gates,
// archmage SIMD dispatch, fallible allocations, whereat traces, and how-far cancellation.

//! Pure safe-Rust PivCo ("pivoted coding") Huffman block codec.
//!
//! - **Standard wire-exact PH blocks** ([`Table`], `Decoder`, `Encoder`, `build_lengths`,
//!   `Shaper`): wire-exact with MinIO's `minlz::pivco` PH block format (`1..=65,535` bytes per
//!   block, derived from Marcin Zukowski's PivCo-Huffman).
//! - **Framed multi-chunk helper** ([`FramedHeader`], [`parse_framed_header`], `FramedDecoder`,
//!   `FramedEncoder`, `FramedConfig`, `compress_framed`, `decompress_framed`): lightweight
//!   Imazen versioned container (`[b'P', 0x01]`) wrapping standard PivCo PH blocks for
//!   arbitrary-length byte planes with `65,535`-byte chunking, optional [`Shaper`], cross-chunk
//!   table reuse, single-symbol RLE, raw bypass on incompressible chunks, and [`Limits`](crate::Limits)
//!   compression-bomb protection.

#[cfg(feature = "decode-pivco")]
mod decode;
#[cfg(feature = "encode-pivco")]
mod encode;
mod framed;
#[cfg(feature = "encode-pivco")]
mod huffman;
#[cfg(feature = "encode-pivco")]
mod joint;
#[cfg(feature = "decode-pivco")]
mod scalar;
#[cfg(all(
    feature = "decode-pivco",
    feature = "simd",
    target_arch = "aarch64",
    target_endian = "little"
))]
mod simd_neon;
#[cfg(all(
    feature = "encode-pivco",
    feature = "simd",
    target_arch = "aarch64",
    target_endian = "little"
))]
mod simd_neon_encode;
#[cfg(all(
    feature = "decode-pivco",
    feature = "simd",
    target_arch = "wasm32",
    target_feature = "simd128"
))]
mod simd_wasm;
#[cfg(all(
    feature = "encode-pivco",
    feature = "simd",
    target_arch = "wasm32",
    target_feature = "simd128"
))]
mod simd_wasm_encode;
#[cfg(all(
    feature = "decode-pivco",
    feature = "simd",
    target_arch = "x86_64",
    target_feature = "sse2"
))]
mod simd_x86_avx2;
#[cfg(all(
    feature = "decode-pivco",
    feature = "avx512",
    target_arch = "x86_64",
    target_feature = "sse2"
))]
mod simd_x86_avx512;
#[cfg(all(
    feature = "encode-pivco",
    feature = "simd",
    target_arch = "x86_64",
    target_feature = "sse2"
))]
mod simd_x86_enc_avx2;
#[cfg(all(
    feature = "encode-pivco",
    feature = "avx512",
    target_arch = "x86_64",
    target_feature = "sse2"
))]
mod simd_x86_enc_avx512;
mod table;

#[cfg(feature = "decode-pivco")]
pub use decode::Decoder;
#[cfg(feature = "encode-pivco")]
pub use encode::Encoder;
pub use framed::{
    DEFAULT_FRAMED_CHUNK_SIZE, FramedHeader, max_framed_encoded_len, parse_framed_header,
};
#[cfg(feature = "encode-pivco")]
pub use framed::{FramedConfig, FramedEncoder, compress_framed};
#[cfg(feature = "decode-pivco")]
pub use framed::{FramedDecoder, decompress_framed};
#[cfg(feature = "encode-pivco")]
pub use huffman::build_lengths;
#[cfg(feature = "encode-pivco")]
pub use joint::Shaper;
pub use table::Table;

use crate::error::Error;

/// Maximum number of symbols in a single PivCo block (`K_right` headers are `u16`).
pub const MAX_BLOCK_SIZE: usize = 65_535;
/// Maximum Huffman code length (`11` bits).
pub const MAX_CODE_LEN: usize = 11;
/// Padded rank-to-symbol table size (allows 64-byte SIMD table loads from any `first_rank`).
pub(crate) const R2S_LEN: usize = 256 + 64;
/// Guard slack appended to each disjoint ping-pong decode buffer for 64-byte SIMD loads.
#[cfg(feature = "decode-pivco")]
pub(crate) const ARENA_SLACK: usize = 128;

/// Pre-order schedule record.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Rec {
    pub(crate) op: u8,
    pub(crate) param: u8,
    pub(crate) right: u8,
}

pub(crate) const KIND_FULL: u8 = 0;
pub(crate) const KIND_FLAT: u8 = 1;
pub(crate) const KIND_BOTH: u8 = 2;
pub(crate) const KIND_LEAF_LEFT: u8 = 3;

impl Rec {
    #[inline(always)]
    pub(crate) const fn kind(self) -> u8 {
        self.op & 3
    }

    #[inline(always)]
    pub(crate) const fn flat_depth(self) -> u8 {
        self.op >> 2
    }
}

#[cfg(feature = "decode-pivco")]
pub(crate) const OP_VV: u8 = 0;
#[cfg(feature = "decode-pivco")]
pub(crate) const OP_CV: u8 = 1;
#[cfg(feature = "decode-pivco")]
pub(crate) const OP_CC: u8 = 2;
#[cfg(feature = "decode-pivco")]
pub(crate) const OP_V512: u8 = 3;
#[cfg(feature = "decode-pivco")]
pub(crate) const OP_V128: u8 = 4;
#[cfg(feature = "decode-pivco")]
pub(crate) const OP_NAT: u8 = 5;
#[cfg(feature = "decode-pivco")]
pub(crate) const OP_COPY: u8 = 6;

#[cfg(feature = "decode-pivco")]
pub(crate) const BANK_BUF0: u8 = 0;
#[cfg(feature = "decode-pivco")]
pub(crate) const BANK_BUF1: u8 = 1;
#[cfg(feature = "decode-pivco")]
pub(crate) const BANK_DST: u8 = 2;

/// One decoded op over strictly disjoint ping-pong banks.
#[cfg(feature = "decode-pivco")]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Op {
    pub(crate) kind: u8,
    pub(crate) out_bank: u8,
    pub(crate) src_bank: u8,
    pub(crate) d: u8,
    pub(crate) p: u8,
    pub(crate) q: u8,
    pub(crate) k: u32,
    pub(crate) kr: u32,
    pub(crate) bm: u32,
    pub(crate) out: u32,
    pub(crate) l: u32,
    pub(crate) r: u32,
}

/// Internal error constants mapped onto `crate::error::Error`.
pub(crate) const ERR_CODE_LEN: Error = Error::CorruptData("pivco: code length above 11");
pub(crate) const ERR_NO_SYMBOLS: Error = Error::CorruptData("pivco: no code lengths");
pub(crate) const ERR_KRAFT: Error =
    Error::CorruptData("pivco: code lengths are not a complete prefix code");
pub(crate) const ERR_TRUNCATED: Error = Error::CorruptData("pivco: truncated block");
#[cfg(feature = "decode-pivco")]
pub(crate) const ERR_SINGLE: Error = Error::CorruptData("pivco: set bits in single-symbol bitmap");
#[cfg(feature = "decode-pivco")]
pub(crate) const ERR_SPLIT: Error = Error::CorruptData("pivco: right count exceeds node count");
#[cfg(feature = "decode-pivco")]
pub(crate) const ERR_PADDING: Error = Error::CorruptData("pivco: non-zero padding bits");
#[cfg(feature = "decode-pivco")]
pub(crate) const ERR_MERGE: Error = Error::CorruptData("pivco: bitmap does not match right count");
#[cfg(feature = "decode-pivco")]
pub(crate) const ERR_GEOMETRY: Error = Error::CorruptData("pivco: buffer placement out of range");
#[cfg(feature = "decode-pivco")]
pub(crate) const ERR_TRAILING: Error = Error::TrailingData;

/// Exact split of an `n`-code flat region of depth `d` into 512-code (64-lane)
/// and 128-code (16-lane) vertical blocks plus a natural tail.
#[inline(always)]
pub(crate) const fn vert_split(n: usize, d: u8) -> (usize, usize) {
    if d < 2 || d > 7 {
        return (0, 0);
    }
    let n512 = if n >= 512 { n & !511 } else { 0 };
    let r = n - n512;
    let n128 = if r >= 128 { r & !127 } else { 0 };
    (n512, n128)
}

#[cfg(feature = "decode-pivco")]
#[inline(always)]
pub(crate) fn load16(b: &[u8], i: usize) -> u16 {
    u16::from_le_bytes(b[i..i + 2].try_into().unwrap())
}

#[inline(always)]
pub(crate) fn load64(b: &[u8], i: usize) -> u64 {
    u64::from_le_bytes(b[i..i + 8].try_into().unwrap())
}

#[inline(always)]
pub(crate) fn store64(b: &mut [u8], i: usize, v: u64) {
    b[i..i + 8].copy_from_slice(&v.to_le_bytes());
}
