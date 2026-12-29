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

//! Compact **Pure safe-Rust** 4-way 12-bit order-0 byte rANS entropy codec (opt-in Imazen
//! extension, default-OFF).
//!
//! Designed for skewed byte planes (such as float exponent planes from `ext::transforms::zsplit_f32`
//! or quantized lattice symbols) where fractional `< 1 bit/symbol` entropy coding outperforms
//! Huffman-based codecs while keeping linked WASM and native codegen minimal.
//!
//! # Two usage levels
//!
//! 1. **Raw single-chunk API** (`decode_chunk_into`, `Encoder::encode_chunk_into`):
//!    zero framing overhead when the caller already tracks exact uncompressed chunk length
//!    (e.g., fixed-size tensor tiles or an outer container header).
//! 2. **Self-describing framed API** ([`parse_header`], `Decoder`, `Encoder`, `compress`,
//!    `decompress`): versioned multi-chunk framing (`[b'R', 0x01]`, `decoded_len`, `chunk_size`,
//!    followed by length-prefixed chunks) supporting arbitrary-length planes with per-chunk
//!    cooperative cancellation and compression-bomb [`Limits`](crate::Limits).
//!
//! # Wire format (version 1)
//!
//! - **Single chunk** (exact `dst.len()` known out-of-band; `dst.len() == 0` encodes as `0` bytes):
//!   - `0x00`: raw bypass (`1 + n` bytes: `[0x00, raw...]`).
//!   - `0x01`: sparse table + 4-way rANS (`[0x01, n_syms - 1, (sym, freq_le16)*n_syms, s0..s3, words...]`),
//!     where symbols are strictly ascending, `1 <= freq <= 4095`, and `sum(freq) == 4096`.
//!   - `0x02`: single-symbol RLE (`[0x02, sym]`, 2 bytes).
//!   - `0x03`: dense 12-bit packed table (`384` bytes, two 12-bit frequencies per 3 bytes,
//!     `sum(freq) == 4096`) + `s0..s3` (`16` bytes LE) + `u16` LE renormalization words.
//! - **Framed stream**:
//!   - Empty (`decoded_len == 0`): `[b'R', 0x01, 0x00]`.
//!   - Non-empty: `[b'R', 0x01, decoded_len: uvarint, chunk_size: uvarint]` followed by
//!     `ceil(decoded_len / chunk_size)` chunks, each `[wire_len: uvarint, chunk_bytes...]`.

#[cfg(feature = "ext-rans-decode")]
mod decode;
#[cfg(feature = "ext-rans-encode")]
mod encode;

#[cfg(all(feature = "ext-rans-decode", feature = "alloc"))]
pub use decode::decompress;
#[cfg(feature = "ext-rans-decode")]
pub use decode::{Decoder, decode_chunk_into};
#[cfg(feature = "ext-rans-encode")]
pub use encode::{Config, Encoder, compress};

use crate::error::{CoreResult, Error, ResourceEstimate};
use crate::varint::{get_uvarint, uvarint_len};

/// Probability precision in bits (`12` bits => scale `4096`).
pub const PROB_BITS: u32 = 12;

/// Probability normalization sum (`1 << 12 = 4096`).
pub const PROB_SCALE: u32 = 1 << PROB_BITS;

/// Lower bound `L` of the 32-bit rANS state (`1 << 16 = 65,536`, 16-bit renormalization).
pub const RANS_L: u32 = 1 << 16;

/// Default framed chunk size in uncompressed bytes (`65,535` bytes).
pub const DEFAULT_CHUNK_SIZE: usize = 65_535;

/// Maximum supported framed chunk size in uncompressed bytes (`1 MiB`).
pub const MAX_CHUNK_SIZE: usize = 1 << 20;

pub(crate) const FRAME_MAGIC: u8 = b'R';
pub(crate) const FRAME_VERSION: u8 = 0x01;

pub(crate) const MODE_RAW: u8 = 0x00;
pub(crate) const MODE_SPARSE: u8 = 0x01;
pub(crate) const MODE_RLE: u8 = 0x02;
pub(crate) const MODE_DENSE: u8 = 0x03;

/// Number of bytes occupied by a dense 12-bit packed 256-symbol frequency table (`256 * 12 / 8`).
pub(crate) const DENSE_TABLE_BYTES: usize = 384;

/// Parsed header of a framed `mlz::ext::rans` stream.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub struct Header {
    decoded_len: u64,
    chunk_size: usize,
    body_offset: usize,
}

impl Header {
    /// Total declared uncompressed payload length in bytes.
    #[inline]
    pub const fn decoded_len(&self) -> u64 {
        self.decoded_len
    }

    /// Maximum uncompressed bytes per chunk (`0` when `decoded_len == 0`, otherwise `1..=MAX_CHUNK_SIZE`).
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

    /// Byte offset inside the framed slice where the first chunk record begins.
    #[cfg(feature = "ext-rans-decode")]
    #[inline]
    pub(crate) const fn body_offset(&self) -> usize {
        self.body_offset
    }

    /// Estimates decoder heap working memory (excluding caller's output buffer).
    ///
    /// `Decoder` uses a fixed 16 KiB stack lookup table and performs zero heap allocations.
    #[inline]
    pub const fn estimate_decode_memory(&self) -> ResourceEstimate {
        ResourceEstimate::new(0, 0)
    }
}

/// Parses a framed `mlz::ext::rans` header without allocating or decoding payload chunks.
///
/// Works in `core`-only `no_std` builds with zero heap allocation.
pub fn parse_header(src: &[u8]) -> CoreResult<Header> {
    if src.len() < 3 || src[0] != FRAME_MAGIC {
        return Err(Error::InvalidHeader);
    }
    if src[1] != FRAME_VERSION {
        return Err(Error::UnsupportedFeature("unsupported rANS frame version"));
    }
    let (decoded_len, n) = get_uvarint(&src[2..]).ok_or(Error::InvalidHeader)?;
    let mut off = 2 + n;
    if decoded_len == 0 {
        return Ok(Header {
            decoded_len: 0,
            chunk_size: 0,
            body_offset: off,
        });
    }
    let (chunk_size_u64, m) = get_uvarint(&src[off..]).ok_or(Error::InvalidHeader)?;
    off += m;
    if chunk_size_u64 == 0 || chunk_size_u64 > MAX_CHUNK_SIZE as u64 {
        return Err(Error::InvalidHeader);
    }
    Ok(Header {
        decoded_len,
        chunk_size: chunk_size_u64 as usize,
        body_offset: off,
    })
}

/// Worst-case encoded byte length for a single raw rANS chunk of `input_len` bytes.
///
/// Returns `0` for `input_len == 0`, otherwise `input_len + 1` (Mode 0 raw bypass),
/// or `None` on `usize` overflow.
#[inline]
pub const fn max_encoded_chunk_len(input_len: usize) -> Option<usize> {
    if input_len == 0 {
        Some(0)
    } else {
        input_len.checked_add(1)
    }
}

/// Worst-case framed byte length for encoding `input_len` bytes with `chunk_size`.
///
/// Returns `None` if `chunk_size == 0`, `chunk_size > MAX_CHUNK_SIZE`, or the size overflows `usize`.
pub const fn max_encoded_len(input_len: usize, chunk_size: usize) -> Option<usize> {
    if chunk_size == 0 || chunk_size > MAX_CHUNK_SIZE {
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
