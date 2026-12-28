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
// Modifications by Imazen: Pure safe-Rust (`#![forbid(unsafe_code)]`), `no_std`,
// archmage safe SSE4.2 3-way pipelined hardware CRC-32C with slice-by-8 fallback.

//! Pure safe-Rust CRC-32C (Castagnoli) with the MinLZ/S2/Snappy mask.

const POLY: u32 = 0x82F6_3B78;

const TABLE: [u32; 256] = {
    let mut table = [0u32; 256];
    let mut i = 0;
    while i < 256 {
        let mut c = i as u32;
        let mut j = 0;
        while j < 8 {
            c = if (c & 1) != 0 {
                (c >> 1) ^ POLY
            } else {
                c >> 1
            };
            j += 1;
        }
        table[i] = c;
        i += 1;
    }
    table
};

/// Slice-by-8 lookup tables (8 KiB) for fast portable CRC-32C on scalar, WASM32, and ARM targets.
const SLICE_TABLE: [[u32; 256]; 8] = {
    let mut table = [[0u32; 256]; 8];
    let mut i = 0;
    while i < 256 {
        table[0][i] = TABLE[i];
        i += 1;
    }
    let mut k = 1;
    while k < 8 {
        let mut b = 0;
        while b < 256 {
            let prev = table[k - 1][b];
            table[k][b] = (prev >> 8) ^ table[0][(prev & 0xff) as usize];
            b += 1;
        }
        k += 1;
    }
    table
};

#[cfg(all(feature = "simd", target_arch = "x86_64", target_feature = "sse2"))]
const STRIDE_BYTES: usize = 1024;

#[cfg(all(feature = "simd", target_arch = "x86_64", target_feature = "sse2"))]
const SHIFT_TABLE: [[u32; 256]; 4] = {
    let mut table = [[0u32; 256]; 4];
    let mut k = 0;
    while k < 4 {
        let mut b = 0;
        while b < 256 {
            let mut c = (b as u32) << (k * 8);
            let mut j = 0;
            while j < STRIDE_BYTES {
                c = TABLE[(c & 0xff) as usize] ^ (c >> 8);
                j += 1;
            }
            table[k][b] = c;
            b += 1;
        }
        k += 1;
    }
    table
};

#[cfg(all(feature = "simd", target_arch = "x86_64", target_feature = "sse2"))]
#[inline(always)]
fn shift_crc(crc: u32) -> u32 {
    SHIFT_TABLE[0][(crc & 0xff) as usize]
        ^ SHIFT_TABLE[1][((crc >> 8) & 0xff) as usize]
        ^ SHIFT_TABLE[2][((crc >> 16) & 0xff) as usize]
        ^ SHIFT_TABLE[3][((crc >> 24) & 0xff) as usize]
}

#[cfg(all(feature = "simd", target_arch = "x86_64", target_feature = "sse2"))]
#[archmage::attune(wrap, import_intrinsics)]
fn crc32c_hw_x86_64(_t: archmage::X64V3Token, crc: u32, data: &[u8]) -> u32 {
    let mut data = data;
    let mut c = !crc;
    while data.len() >= 3 * STRIDE_BYTES {
        let (s0, rest) = data.split_at(STRIDE_BYTES);
        let (s1, rest) = rest.split_at(STRIDE_BYTES);
        let (s2, tail) = rest.split_at(STRIDE_BYTES);
        let mut c0 = u64::from(c);
        let mut c1 = 0u64;
        let mut c2 = 0u64;
        let (k0, _) = s0.as_chunks::<8>();
        let (k1, _) = s1.as_chunks::<8>();
        let (k2, _) = s2.as_chunks::<8>();
        for ((a, b), d) in k0.iter().zip(k1.iter()).zip(k2.iter()) {
            c0 = _mm_crc32_u64(c0, u64::from_le_bytes(*a));
            c1 = _mm_crc32_u64(c1, u64::from_le_bytes(*b));
            c2 = _mm_crc32_u64(c2, u64::from_le_bytes(*d));
        }
        let c_ab = shift_crc(c0 as u32) ^ (c1 as u32);
        c = shift_crc(c_ab) ^ (c2 as u32);
        data = tail;
    }
    let mut c64 = u64::from(c);
    let (chunks, rest) = data.as_chunks::<8>();
    for chunk in chunks {
        c64 = _mm_crc32_u64(c64, u64::from_le_bytes(*chunk));
    }
    let mut c32 = c64 as u32;
    for &b in rest {
        c32 = _mm_crc32_u8(c32, b);
    }
    !c32
}

/// Portable slice-by-8 Castagnoli CRC-32C.
pub(crate) fn crc32c_update_table(crc: u32, data: &[u8]) -> u32 {
    let mut c = !crc;
    let (chunks, rest) = data.as_chunks::<8>();
    for chunk in chunks {
        let v0 = u32::from_le_bytes(chunk[0..4].try_into().unwrap()) ^ c;
        let v1 = u32::from_le_bytes(chunk[4..8].try_into().unwrap());
        c = SLICE_TABLE[7][(v0 & 0xff) as usize]
            ^ SLICE_TABLE[6][((v0 >> 8) & 0xff) as usize]
            ^ SLICE_TABLE[5][((v0 >> 16) & 0xff) as usize]
            ^ SLICE_TABLE[4][((v0 >> 24) & 0xff) as usize]
            ^ SLICE_TABLE[3][(v1 & 0xff) as usize]
            ^ SLICE_TABLE[2][((v1 >> 8) & 0xff) as usize]
            ^ SLICE_TABLE[1][((v1 >> 16) & 0xff) as usize]
            ^ SLICE_TABLE[0][((v1 >> 24) & 0xff) as usize];
    }
    for &b in rest {
        c = TABLE[((c ^ u32::from(b)) & 0xff) as usize] ^ (c >> 8);
    }
    !c
}

/// Computes raw Castagnoli CRC-32C of `data`, dispatching to hardware SSE4.2 when available.
#[inline]
pub(crate) fn crc32c(data: &[u8]) -> u32 {
    crc32c_update(0, data)
}

/// Continues an incremental Castagnoli CRC-32C calculation.
#[inline]
pub(crate) fn crc32c_update(crc: u32, data: &[u8]) -> u32 {
    #[cfg(all(feature = "simd", target_arch = "x86_64", target_feature = "sse2"))]
    if let Some(tok) = <archmage::X64V3Token as archmage::SimdToken>::summon() {
        return crc32c_hw_x86_64(tok, crc, data);
    }
    crc32c_update_table(crc, data)
}

/// Applies the MinLZ / S2 / Snappy CRC mask: `rotate_right(15) + 0xa282_ead8`.
#[inline]
pub(crate) const fn mask_crc32c(c: u32) -> u32 {
    c.rotate_right(15).wrapping_add(0xa282_ead8)
}

/// Computes the masked MinLZ CRC-32C of `data`.
#[inline]
pub(crate) fn masked_crc32c(data: &[u8]) -> u32 {
    mask_crc32c(crc32c(data))
}
