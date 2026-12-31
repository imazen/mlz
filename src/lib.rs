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

//! **Pure safe-Rust** (`no_std`) implementation of the MinLZ specification v1.1 block format,
//! framed `.mz` streams, and PivCo-Huffman blocks with granular Cargo feature gates,
//! compression-bomb & DoS hardening, peak SIMD throughput, and strictly separated opt-in Imazen
//! extensions.
//!
//! # Specification status
//!
//! This crate implements **MinLZ specification v1.1** (2-way wire and seek parity with
//! `minio/minlz` `v1.3.3`). Support for future specification versions — including MinLZ v1.2
//! dictionaries — is planned once finalized; as of December 2026, the dictionary specification
//! remains unreleased upstream and is still being revised.
//!
//! # Two additive API layers
//!
//! 1. **Zero-`alloc` `core`-only layer** (works with `--no-default-features --features decode-classic`,
//!    `--features ext-transforms`, or `--features ext-rans-decode`, even on bare-metal targets
//!    with no global allocator):
//!    [`parse_block_header`], [`decoded_block_len`], `ClassicDecoder`, `ext::transforms::*`, and
//!    `ext::rans::Decoder` return [`CoreResult<T>`] (`Result<T, Error>`) and accept
//!    `Option<&dyn enough::Stop>`.
//! 2. **Full `alloc` layer** (`alloc`, implied by `decode-pivco`, `decode-simd`, `encode-*`,
//!    `stream`, `std`, and `default`):
//!    `BlockDecoder`, `SimdBlockDecoder`, `pivco`, `BlockEncoder`, and `stream::*` return
//!    `Result<T>` (`Result<T, whereat::At<Error>>`) and accept `Option<&dyn how_far::Pulse>`.
//!
//! ## Bridging errors into an application error type
//!
//! [`Error`] implements [`Copy`], so mapping both layers into your own error type is a one-liner:
//! - For `core`-only APIs returning [`CoreResult<T>`]: `.map_err(my_err)`
//! - For `alloc` APIs returning `Result<T>` (`whereat::At<Error>`): `.map_err(|e| my_err(*e.error()))`
//!   (or `.map_err(my_err_with_trace)` if you want to preserve `whereat`'s source-location trace).
//!
//! # Quick start
//!
//! ```
//! # #[cfg(all(feature = "encode-simd", feature = "decode-simd"))]
//! # {
//! let data = b"Hello, mlz! Hello, mlz! Hello, mlz! Hello, mlz!";
//! let compressed = mlz::compress_block(data, mlz::Level::FastestSimd).unwrap();
//! let restored = mlz::decompress_block(&compressed, 64 * 1024).unwrap();
//! assert_eq!(restored, data);
//! # }
//! ```

#![forbid(unsafe_code)]
#![cfg_attr(not(feature = "std"), no_std)]
#![cfg_attr(docsrs, feature(doc_cfg))]
#![warn(missing_docs)]

#[cfg(feature = "alloc")]
extern crate alloc;

#[cfg(feature = "simd")]
use archmage as _;

#[cfg(feature = "alloc")]
whereat::define_at_crate_info!();

pub mod block;
pub mod error;
#[cfg(any(
    feature = "ext-transforms",
    feature = "ext-rans-decode",
    feature = "ext-rans-encode"
))]
pub mod ext;
#[cfg(any(feature = "decode-pivco", feature = "encode-pivco"))]
pub mod pivco;
#[cfg(feature = "stream")]
pub mod stream;
mod varint;

#[cfg(feature = "alloc")]
pub use block::BlockDecoder;
#[cfg(feature = "decode-classic")]
pub use block::ClassicDecoder;
#[cfg(feature = "decode-simd")]
pub use block::SimdBlockDecoder;
#[cfg(feature = "encode-simd")]
pub use block::SimdOptions;
#[cfg(any(feature = "encode-classic", feature = "encode-simd"))]
pub use block::{BlockEncoder, Level};
#[cfg(all(
    feature = "stream",
    feature = "std",
    any(feature = "encode-classic", feature = "encode-simd")
))]
pub use stream::StreamWriter;
#[cfg(all(
    feature = "stream",
    any(feature = "encode-classic", feature = "encode-simd")
))]
pub use stream::{StreamConfig, StreamEncoder, compress_stream};
#[cfg(feature = "stream")]
pub use stream::{StreamDecoder, StreamHeader, StreamIndex, decompress_stream};
#[cfg(all(feature = "stream", feature = "std"))]
pub use stream::{StreamReadSeeker, StreamReader};

pub use enough::{Stop, StopReason, Unstoppable};
#[cfg(feature = "alloc")]
pub use error::Result;
pub use error::{
    BlockFormat, BlockHeader, CoreResult, DEFAULT_MAX_EMPTY_STREAMS, DEFAULT_MAX_SKIPPABLE_BYTES,
    DEFAULT_MAX_SKIPPABLE_CHUNKS, DEFAULT_STREAM_MAX_OUTPUT, DecodeOutcome, Error, Limits,
    MAX_BLOCK_SIZE, ResourceEstimate, decoded_block_len, max_encoded_block_len, parse_block_header,
};
#[cfg(feature = "alloc")]
pub use how_far::{Pulse, StopOnly};
#[cfg(feature = "alloc")]
pub use whereat::At;

/// One-shot compression of a single MinLZ v1.1 block (`<= 8 MiB`) using `level`.
///
/// For repeated calls, prefer reusing a [`BlockEncoder`] to avoid reallocating scratch tables.
#[cfg(any(feature = "encode-classic", feature = "encode-simd"))]
#[inline]
pub fn compress_block(src: &[u8], level: Level) -> Result<alloc::vec::Vec<u8>> {
    BlockEncoder::new(level).encode_to_vec(src, None)
}

/// One-shot decompression of a single MinLZ v1.1 block enforcing `max_output_size` before
/// allocating output or decoder scratch.
///
/// For repeated calls, prefer reusing a [`BlockDecoder`] (or [`SimdBlockDecoder`] /
/// [`ClassicDecoder`] for minimal linked binary size).
#[cfg(feature = "alloc")]
#[inline]
pub fn decompress_block(src: &[u8], max_output_size: usize) -> Result<alloc::vec::Vec<u8>> {
    BlockDecoder::new()
        .with_max_output_size(Some(max_output_size as u64))
        .decode_to_vec(src, None)
}
