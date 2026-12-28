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
// Modifications by Imazen: Pure safe-Rust (`#![forbid(unsafe_code)]`) translation and `no_std`
// adaptation for `mlz`.

//! Block format constants and varint writing shared by the safe encoders.

#[cfg(any(feature = "encode-classic", feature = "encode-ultra"))]
pub(crate) const TAG_LITERAL: u8 = 0b00;
#[cfg(any(feature = "encode-classic", feature = "encode-ultra"))]
pub(crate) const TAG_REPEAT: u8 = 1 << 2;
#[cfg(any(feature = "encode-classic", feature = "encode-ultra"))]
pub(crate) const TAG_COPY1: u8 = 0b01;
#[cfg(any(feature = "encode-classic", feature = "encode-ultra"))]
pub(crate) const TAG_COPY2: u8 = 0b10;
#[cfg(any(feature = "encode-classic", feature = "encode-ultra"))]
pub(crate) const TAG_COPY3: u8 = 0b11 | 0b100;
#[cfg(any(feature = "encode-classic", feature = "encode-ultra"))]
pub(crate) const TAG_COPY2_FUSED: u8 = 0b11;

#[cfg(any(feature = "encode-classic", feature = "encode-ultra"))]
pub(crate) const MAX_COPY1_OFFSET: usize = 1024;
#[cfg(any(feature = "encode-classic", feature = "encode-ultra"))]
pub(crate) const MIN_COPY2_OFFSET: usize = 64;
#[cfg(any(feature = "encode-classic", feature = "encode-ultra"))]
pub(crate) const MAX_COPY2_OFFSET: usize = MIN_COPY2_OFFSET + 65535;
#[cfg(any(feature = "encode-classic", feature = "encode-ultra"))]
pub(crate) const MIN_COPY3_OFFSET: usize = 65536;
#[cfg(any(feature = "encode-classic", feature = "encode-ultra"))]
pub(crate) const MAX_COPY3_OFFSET: usize = (2 << 20) + 65535;

#[cfg(any(feature = "encode-classic", feature = "encode-ultra"))]
pub(crate) const COPY_LIT_BITS: u32 = 2;
#[cfg(any(feature = "encode-classic", feature = "encode-ultra"))]
pub(crate) const MAX_COPY2_LITS: usize = 1 << COPY_LIT_BITS;
#[cfg(any(feature = "encode-classic", feature = "encode-ultra"))]
pub(crate) const MAX_COPY3_LITS: usize = (1 << COPY_LIT_BITS) - 1;
#[cfg(any(feature = "encode-classic", feature = "encode-ultra"))]
pub(crate) const COPY2_LIT_MAX_LEN: usize = 7 + 4;
pub(crate) const INPUT_MARGIN: usize = 8;
pub(crate) const MIN_NON_LITERAL_BLOCK_SIZE: usize = 16;

#[inline]
pub(crate) fn put_uvarint_at(dst: &mut [u8], mut v: u64) -> usize {
    let mut i = 0;
    while v >= 0x80 {
        dst[i] = (v as u8) | 0x80;
        v >>= 7;
        i += 1;
    }
    dst[i] = v as u8;
    i + 1
}

#[cfg(feature = "encode-simd")]
#[inline]
pub(crate) fn put_uvarint(dst: &mut alloc::vec::Vec<u8>, mut v: u64) {
    while v >= 0x80 {
        dst.push((v as u8) | 0x80);
        v >>= 7;
    }
    dst.push(v as u8);
}
