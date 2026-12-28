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
// Modifications by Imazen: Pure safe-Rust (`#![forbid(unsafe_code)]`), `core`-only `no_std`,
// power-of-two doubling overlapping copy, zero-overhead `const CANCEL` cooperative stop checks.

//! Pure safe-Rust MinLZ classic block decoder (`core`-only `no_std`, zero heap allocation).

use enough::Stop;

use crate::error::{CoreResult, Error};
use crate::varint::{MIN_COPY2_OFFSET, MIN_COPY3_OFFSET};

/// Output bytes between cooperative cancellation checks when `CANCEL == true`.
const CANCEL_STEP: usize = 64 << 10;

#[inline(always)]
fn read_u16_le(src: &[u8], s: usize) -> u16 {
    u16::from_le_bytes([src[s], src[s + 1]])
}

#[inline(always)]
fn read_u32_le(src: &[u8], s: usize) -> u32 {
    u32::from_le_bytes([src[s], src[s + 1], src[s + 2], src[s + 3]])
}

#[inline(always)]
fn forward_copy(dst: &mut [u8], d: usize, offset: usize, length: usize) {
    debug_assert!(offset > 0 && d >= offset && d + length <= dst.len());
    if offset >= length {
        dst.copy_within(d - offset..d - offset + length, d);
        return;
    }
    if offset == 1 {
        let b = dst[d - 1];
        dst[d..d + length].fill(b);
        return;
    }
    if offset >= 8 && length <= 16 {
        let s = d - offset;
        let first: [u8; 8] = dst[s..s + 8].try_into().unwrap();
        dst[d..d + 8].copy_from_slice(&first);
        let rem = length - 8;
        if rem > 0 {
            dst.copy_within(s + 8..s + 8 + rem, d + 8);
        }
        return;
    }
    // Power-of-two doubling copy for arbitrary overlapping matches.
    if length >= 16 || offset >= 8 {
        let src_start = d - offset;
        let mut done = offset.min(length);
        dst.copy_within(src_start..src_start + done, d);
        while done < length {
            let chunk = done.min(length - done);
            dst.copy_within(d..d + chunk, d + done);
            done += chunk;
        }
        return;
    }
    let src_start = d - offset;
    for i in 0..length {
        dst[d + i] = dst[src_start + i];
    }
}

/// Decodes a classic MinLZ block body into `dst` (whose length must equal the header's `dlen`).
/// Dispatches `None` to `CANCEL = false` so unchecked calls compile zero stop-check branches,
/// and dispatches to an AVX2-compiled hot loop on x86_64 when `simd` is enabled.
#[inline]
pub(crate) fn decode_classic(
    dst: &mut [u8],
    src: &[u8],
    stop: Option<&dyn Stop>,
) -> CoreResult<()> {
    #[cfg(all(feature = "simd", target_arch = "x86_64", target_feature = "sse2"))]
    if let Some(tok) = <archmage::X64V3Token as archmage::SimdToken>::summon() {
        return match stop {
            Some(s) => decode_classic_v3::<true>(tok, dst, src, Some(s)),
            None => decode_classic_v3::<false>(tok, dst, src, None),
        };
    }
    match stop {
        Some(s) => decode_classic_impl::<true>(dst, src, Some(s)),
        None => decode_classic_impl::<false>(dst, src, None),
    }
}

#[cfg(all(feature = "simd", target_arch = "x86_64", target_feature = "sse2"))]
#[archmage::attune(wrap)]
fn decode_classic_v3<const CANCEL: bool>(
    _t: archmage::X64V3Token,
    dst: &mut [u8],
    src: &[u8],
    stop: Option<&dyn Stop>,
) -> CoreResult<()> {
    decode_classic_impl::<CANCEL>(dst, src, stop)
}

#[inline(always)]
fn decode_classic_impl<const CANCEL: bool>(
    dst: &mut [u8],
    src: &[u8],
    stop: Option<&dyn Stop>,
) -> CoreResult<()> {
    if CANCEL && let Some(st) = stop {
        st.check()?;
    }
    let dlen = dst.len();
    let src_len = src.len();
    let mut d: usize = 0;
    let mut s: usize = 0;
    let mut offset: usize = 1;
    let mut next_cancel = CANCEL_STEP;

    // Fast loop: invariants `s + 32 <= src_len` and `d + 32 <= dlen` eliminate tail length
    // checks from all common 16-byte and 32-byte literal and match copies.
    if src_len >= 32 && dlen >= 32 {
        let fast_src = src_len - 32;
        let fast_dst = dlen - 32;
        while s <= fast_src && d <= fast_dst {
            if CANCEL && d >= next_cancel {
                if let Some(st) = stop {
                    st.check()?;
                }
                next_cancel = d.saturating_add(CANCEL_STEP);
            }
            let tag = src[s];
            let length: usize;
            match tag & 0x03 {
                0 => {
                    let v = tag;
                    let x = v >> 3;
                    length = if x < 29 {
                        s += 1;
                        usize::from(x) + 1
                    } else if x == 29 {
                        let n = usize::from(src[s + 1]);
                        s += 2;
                        30 + n
                    } else if x == 30 {
                        let n = usize::from(read_u16_le(src, s + 1));
                        s += 3;
                        30 + n
                    } else {
                        let n = (read_u32_le(src, s) >> 8) as usize;
                        s += 4;
                        30 + n
                    };
                    if v & 4 == 0 {
                        if length <= 16 {
                            let chunk: [u8; 16] = src[s..s + 16].try_into().unwrap();
                            dst[d..d + 16].copy_from_slice(&chunk);
                        } else if length <= 28 {
                            // `s` moved by at most 4 from `fast_src = src_len - 32`, so `src[s..s+28]` is always in bounds.
                            let c16: [u8; 16] = src[s..s + 16].try_into().unwrap();
                            let c12: [u8; 16] = src[s + 12..s + 28].try_into().unwrap();
                            dst[d..d + 16].copy_from_slice(&c16);
                            dst[d + 12..d + 28].copy_from_slice(&c12);
                        } else {
                            if length > dlen - d || length > src_len - s {
                                return Err(Error::CorruptData("literal length out of bounds"));
                            }
                            dst[d..d + length].copy_from_slice(&src[s..s + length]);
                        }
                        d += length;
                        s += length;
                        continue;
                    }
                }
                1 => {
                    let lo16 = read_u16_le(src, s);
                    let len_field = usize::from((lo16 >> 2) & 15);
                    offset = usize::from(lo16 >> 6) + 1;
                    if len_field == 15 {
                        length = usize::from(src[s + 2]) + 18;
                        s += 3;
                    } else {
                        length = len_field + 4;
                        s += 2;
                    }
                }
                2 => {
                    let raw = usize::from(tag >> 2);
                    offset = usize::from(read_u16_le(src, s + 1));
                    length = if raw <= 60 {
                        s += 3;
                        raw + 4
                    } else if raw == 61 {
                        let n = usize::from(src[s + 3]);
                        s += 4;
                        n + 64
                    } else if raw == 62 {
                        let n = usize::from(read_u16_le(src, s + 3));
                        s += 5;
                        n + 64
                    } else {
                        let n = (read_u32_le(src, s + 2) >> 8) as usize;
                        s += 6;
                        n + 64
                    };
                    offset += MIN_COPY2_OFFSET;
                }
                _ => {
                    let val = read_u32_le(src, s);
                    let is_copy3 = (val & 4) != 0;
                    let mut lit_len = ((val >> 3) & 3) as usize;
                    if !is_copy3 {
                        length = 4 + (((val >> 5) & 7) as usize);
                        offset = ((val >> 8) & 0xffff) as usize + MIN_COPY2_OFFSET;
                        s += 3;
                        lit_len += 1;
                    } else {
                        let length_tmp = (val >> 5) & 63;
                        offset = (val >> 11) as usize + MIN_COPY3_OFFSET;
                        length = if length_tmp <= 60 {
                            s += 4;
                            length_tmp as usize + 4
                        } else if length_tmp == 61 {
                            let n = usize::from(src[s + 4]);
                            s += 5;
                            n + 64
                        } else if length_tmp == 62 {
                            let n = usize::from(read_u16_le(src, s + 4));
                            s += 6;
                            n + 64
                        } else {
                            let n = (read_u32_le(src, s + 3) >> 8) as usize;
                            s += 7;
                            n + 64
                        };
                    }
                    if lit_len > 0 {
                        let c4: [u8; 4] = src[s..s + 4].try_into().unwrap();
                        dst[d..d + 4].copy_from_slice(&c4);
                        s += lit_len;
                        d += lit_len;
                    }
                }
            }

            if length <= 16 && offset >= 16 && d >= offset {
                let c16: [u8; 16] = dst[d - offset..d - offset + 16].try_into().unwrap();
                dst[d..d + 16].copy_from_slice(&c16);
            } else if length <= 32 && offset >= 32 && d >= offset && dlen - d >= 32 {
                let c32: [u8; 32] = dst[d - offset..d - offset + 32].try_into().unwrap();
                dst[d..d + 32].copy_from_slice(&c32);
            } else {
                if d < offset || length > dlen - d {
                    return Err(Error::CorruptData("match copy out of bounds"));
                }
                forward_copy(dst, d, offset, length);
            }
            d += length;
        }
    }

    // Bounds-checked tail loop for the last <= 15 source bytes.
    while s < src_len {
        let tag = src[s];
        let length: usize;
        match tag & 0x03 {
            0 => {
                let v = tag;
                let x = v >> 3;
                length = if x < 29 {
                    s += 1;
                    usize::from(x) + 1
                } else if x == 29 {
                    s += 2;
                    if s > src_len {
                        return Err(Error::CorruptData("truncated input"));
                    }
                    usize::from(src[s - 1]) + 30
                } else if x == 30 {
                    s += 3;
                    if s > src_len {
                        return Err(Error::CorruptData("truncated input"));
                    }
                    (usize::from(src[s - 2]) | (usize::from(src[s - 1]) << 8)) + 30
                } else {
                    s += 4;
                    if s > src_len {
                        return Err(Error::CorruptData("truncated input"));
                    }
                    (usize::from(src[s - 3])
                        | (usize::from(src[s - 2]) << 8)
                        | (usize::from(src[s - 1]) << 16))
                        + 30
                };
                if v & 4 == 0 {
                    if length > dlen - d || length > src_len - s {
                        return Err(Error::CorruptData("literal length out of bounds"));
                    }
                    dst[d..d + length].copy_from_slice(&src[s..s + length]);
                    d += length;
                    s += length;
                    continue;
                }
            }
            1 => {
                s += 2;
                if s > src_len {
                    return Err(Error::CorruptData("truncated input"));
                }
                let lo16 = u32::from(src[s - 2]) | (u32::from(src[s - 1]) << 8);
                let len_field = usize::from((src[s - 2] >> 2) & 15);
                offset = ((lo16 >> 6) as usize) + 1;
                if len_field == 15 {
                    s += 1;
                    if s > src_len {
                        return Err(Error::CorruptData("truncated input"));
                    }
                    length = usize::from(src[s - 1]) + 18;
                } else {
                    length = len_field + 4;
                }
            }
            2 => {
                s += 3;
                if s > src_len {
                    return Err(Error::CorruptData("truncated input"));
                }
                let raw = usize::from(src[s - 3] >> 2);
                offset = usize::from(src[s - 2]) | (usize::from(src[s - 1]) << 8);
                length = if raw <= 60 {
                    raw + 4
                } else if raw == 61 {
                    s += 1;
                    if s > src_len {
                        return Err(Error::CorruptData("truncated input"));
                    }
                    usize::from(src[s - 1]) + 64
                } else if raw == 62 {
                    s += 2;
                    if s > src_len {
                        return Err(Error::CorruptData("truncated input"));
                    }
                    (usize::from(src[s - 2]) | (usize::from(src[s - 1]) << 8)) + 64
                } else {
                    s += 3;
                    if s > src_len {
                        return Err(Error::CorruptData("truncated input"));
                    }
                    (usize::from(src[s - 3])
                        | (usize::from(src[s - 2]) << 8)
                        | (usize::from(src[s - 1]) << 16))
                        + 64
                };
                offset += MIN_COPY2_OFFSET;
            }
            _ => {
                s += 4;
                if s > src_len {
                    return Err(Error::CorruptData("truncated input"));
                }
                let val = u32::from(src[s - 4])
                    | (u32::from(src[s - 3]) << 8)
                    | (u32::from(src[s - 2]) << 16)
                    | (u32::from(src[s - 1]) << 24);
                let is_copy3 = (val & 4) != 0;
                let mut lit_len = ((val >> 3) & 3) as usize;
                if !is_copy3 {
                    length = 4 + (((val >> 5) & 7) as usize);
                    offset = ((val >> 8) & 0xffff) as usize + MIN_COPY2_OFFSET;
                    s -= 1;
                    lit_len += 1;
                } else {
                    let length_tmp = (val >> 5) & 63;
                    offset = (val >> 11) as usize + MIN_COPY3_OFFSET;
                    length = if length_tmp <= 60 {
                        length_tmp as usize + 4
                    } else if length_tmp == 61 {
                        s += 1;
                        if s > src_len {
                            return Err(Error::CorruptData("truncated input"));
                        }
                        usize::from(src[s - 1]) + 64
                    } else if length_tmp == 62 {
                        s += 2;
                        if s > src_len {
                            return Err(Error::CorruptData("truncated input"));
                        }
                        (usize::from(src[s - 2]) | (usize::from(src[s - 1]) << 8)) + 64
                    } else {
                        s += 3;
                        if s > src_len {
                            return Err(Error::CorruptData("truncated input"));
                        }
                        (usize::from(src[s - 3])
                            | (usize::from(src[s - 2]) << 8)
                            | (usize::from(src[s - 1]) << 16))
                            + 64
                    };
                }
                if lit_len > 0 {
                    if lit_len > dlen - d || s + lit_len > src_len {
                        return Err(Error::CorruptData("literal length out of bounds"));
                    }
                    dst[d..d + lit_len].copy_from_slice(&src[s..s + lit_len]);
                    d += lit_len;
                    s += lit_len;
                }
            }
        }
        if offset == 0 || d < offset || length > dlen - d {
            return Err(Error::CorruptData("match offset out of bounds"));
        }
        forward_copy(dst, d, offset, length);
        d += length;
    }

    if d != dlen {
        return Err(Error::CorruptData("output length mismatch"));
    }
    Ok(())
}
