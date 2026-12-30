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

//! Reversible 1D byte-plane and numeric pre-transforms (`core`-only, zero heap allocation).
//!
//! Every forward transform has a bit-identical inverse. When `simd` is enabled, hot kernels
//! (`bss2`, `bss4`, `bss8`, `zsplit_bf16`/`zjoin_bf16`, `zsplit_f32`/`zjoin_f32`,
//! `zigzag_{encode,decode}_i8`, `delta_{encode,decode}_u8`) dispatch across Pure safe-Rust
//! AVX-512 (opt-in `avx512`), AVX2, ARM64 NEON, and WASM128 routines.

#[cfg(feature = "simd")]
mod simd;
#[cfg(all(feature = "simd", target_arch = "aarch64", target_endian = "little"))]
mod simd_neon;
#[cfg(all(feature = "simd", target_arch = "wasm32", target_feature = "simd128"))]
mod simd_wasm;
#[cfg(all(feature = "simd", target_arch = "x86_64", target_feature = "sse2"))]
mod simd_x86;

use crate::error::{CoreResult, Error};

/// Byte-plane ordering for multi-byte stream splitting (`bss2`, `bss4`, `bss8`, `byte_shuffle`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[non_exhaustive]
pub enum BytePlaneOrder {
    /// Plane 0 holds byte 0 (least significant byte on little-endian data), up to plane `width - 1`.
    #[default]
    LsbFirst,
    /// Plane 0 holds byte `width - 1` (most significant / exponent byte on little-endian floats),
    /// down to byte 0.
    MsbFirst,
}

#[inline]
fn check_same_len(src: &[u8], dst: &[u8]) -> CoreResult<()> {
    if dst.len() != src.len() {
        return Err(Error::InsufficientSpace {
            needed: src.len(),
            available: dst.len(),
        });
    }
    Ok(())
}

#[inline]
fn check_multiple(len: usize, align: usize, msg: &'static str) -> CoreResult<usize> {
    if !len.is_multiple_of(align) {
        return Err(Error::InvalidConfig(msg));
    }
    Ok(len / align)
}

/// Splits `width`-byte elements in `src` into `width` contiguous byte planes in `dst`.
/// Trailing bytes (`src.len() % width`) are copied untouched to the end of `dst`.
pub fn byte_shuffle(
    src: &[u8],
    dst: &mut [u8],
    width: usize,
    order: BytePlaneOrder,
) -> CoreResult<()> {
    if width == 0 {
        return Err(Error::InvalidConfig("byte_shuffle width must be >= 1"));
    }
    check_same_len(src, dst)?;
    match width {
        1 => {
            dst.copy_from_slice(src);
            return Ok(());
        }
        2 => return bss2_encode(src, dst, order),
        4 => return bss4_encode(src, dst, order),
        8 => return bss8_encode(src, dst, order),
        _ => {}
    }
    let n = src.len() / width;
    let tail_off = n * width;
    for i in 0..n {
        let base = i * width;
        match order {
            BytePlaneOrder::LsbFirst => {
                for w in 0..width {
                    dst[w * n + i] = src[base + w];
                }
            }
            BytePlaneOrder::MsbFirst => {
                for w in 0..width {
                    dst[(width - 1 - w) * n + i] = src[base + w];
                }
            }
        }
    }
    if tail_off < src.len() {
        dst[tail_off..].copy_from_slice(&src[tail_off..]);
    }
    Ok(())
}

/// Inverse of [`byte_shuffle`]: interleaves `width` contiguous byte planes back into elements.
pub fn byte_unshuffle(
    src: &[u8],
    dst: &mut [u8],
    width: usize,
    order: BytePlaneOrder,
) -> CoreResult<()> {
    if width == 0 {
        return Err(Error::InvalidConfig("byte_unshuffle width must be >= 1"));
    }
    check_same_len(src, dst)?;
    match width {
        1 => {
            dst.copy_from_slice(src);
            return Ok(());
        }
        2 => return bss2_decode(src, dst, order),
        4 => return bss4_decode(src, dst, order),
        8 => return bss8_decode(src, dst, order),
        _ => {}
    }
    let n = src.len() / width;
    let tail_off = n * width;
    for w in 0..width {
        let src_plane = match order {
            BytePlaneOrder::LsbFirst => &src[w * n..(w + 1) * n],
            BytePlaneOrder::MsbFirst => &src[(width - 1 - w) * n..(width - w) * n],
        };
        for (i, &b) in src_plane.iter().enumerate() {
            dst[i * width + w] = b;
        }
    }
    if tail_off < src.len() {
        dst[tail_off..].copy_from_slice(&src[tail_off..]);
    }
    Ok(())
}

#[inline]
fn check_out_planes<const N: usize>(planes: &[&mut [u8]; N], expected: usize) -> CoreResult<()> {
    let mut min_len = usize::MAX;
    let mut any_diff = false;
    for p in planes {
        if p.len() != expected {
            any_diff = true;
        }
        if p.len() < min_len {
            min_len = p.len();
        }
    }
    if any_diff {
        if min_len < expected {
            return Err(Error::InsufficientSpace {
                needed: expected,
                available: min_len,
            });
        }
        return Err(Error::InvalidConfig(
            "output plane lengths must equal element count",
        ));
    }
    Ok(())
}

#[inline]
fn check_in_planes<const N: usize>(planes: &[&[u8]; N], dst_len: usize) -> CoreResult<usize> {
    let n = planes[0].len();
    for p in &planes[1..] {
        if p.len() != n {
            return Err(Error::InvalidConfig("input plane lengths must match"));
        }
    }
    let needed = n
        .checked_mul(N)
        .ok_or(Error::InvalidConfig("interleaved output length overflow"))?;
    if dst_len != needed {
        return Err(Error::InsufficientSpace {
            needed,
            available: dst_len,
        });
    }
    Ok(n)
}

#[inline]
fn bss2_encode_inner(src: &[u8], lo: &mut [u8], hi: &mut [u8], n: usize) {
    let done = {
        #[cfg(feature = "simd")]
        {
            simd::bss2_encode_simd(src, lo, hi)
        }
        #[cfg(not(feature = "simd"))]
        {
            0usize
        }
    };
    for i in done..n {
        lo[i] = src[i * 2];
        hi[i] = src[i * 2 + 1];
    }
}

#[inline]
fn bss2_decode_inner(lo: &[u8], hi: &[u8], dst: &mut [u8], n: usize) {
    let done = {
        #[cfg(feature = "simd")]
        {
            simd::bss2_decode_simd(lo, hi, dst)
        }
        #[cfg(not(feature = "simd"))]
        {
            0usize
        }
    };
    for i in done..n {
        dst[i * 2] = lo[i];
        dst[i * 2 + 1] = hi[i];
    }
}

/// 2-byte stream split (`i16`/`u16`/`f16`/`bf16`): separates byte 0 and byte 1 into two
/// contiguous planes. Trailing odd byte (if any) is copied untouched.
pub fn bss2_encode(src: &[u8], dst: &mut [u8], order: BytePlaneOrder) -> CoreResult<()> {
    check_same_len(src, dst)?;
    let n = src.len() / 2;
    let (p0, rest) = dst.split_at_mut(n);
    let (p1, tail) = rest.split_at_mut(n);
    let (lo, hi) = match order {
        BytePlaneOrder::LsbFirst => (p0, p1),
        BytePlaneOrder::MsbFirst => (p1, p0),
    };
    bss2_encode_inner(&src[..n * 2], lo, hi, n);
    if !tail.is_empty() {
        tail[0] = src[n * 2];
    }
    Ok(())
}

/// Separate-plane variant of [`bss2_encode`]: splits `src` (length must be a multiple of `2`)
/// directly into two caller-owned plane slices ordered by `order` (`[lo, hi]` for
/// [`BytePlaneOrder::LsbFirst`], `[hi, lo]` for [`BytePlaneOrder::MsbFirst`]).
pub fn bss2_encode_planes(
    src: &[u8],
    planes: [&mut [u8]; 2],
    order: BytePlaneOrder,
) -> CoreResult<()> {
    let n = check_multiple(
        src.len(),
        2,
        "bss2_encode_planes input length must be a multiple of 2",
    )?;
    check_out_planes(&planes, n)?;
    let [p0, p1] = planes;
    let (lo, hi) = match order {
        BytePlaneOrder::LsbFirst => (p0, p1),
        BytePlaneOrder::MsbFirst => (p1, p0),
    };
    bss2_encode_inner(src, lo, hi, n);
    Ok(())
}

/// Inverse of [`bss2_encode`].
pub fn bss2_decode(src: &[u8], dst: &mut [u8], order: BytePlaneOrder) -> CoreResult<()> {
    check_same_len(src, dst)?;
    let n = src.len() / 2;
    let (p0, rest) = src.split_at(n);
    let (p1, tail) = rest.split_at(n);
    let (lo, hi) = match order {
        BytePlaneOrder::LsbFirst => (p0, p1),
        BytePlaneOrder::MsbFirst => (p1, p0),
    };
    bss2_decode_inner(lo, hi, &mut dst[..n * 2], n);
    if !tail.is_empty() {
        dst[n * 2] = tail[0];
    }
    Ok(())
}

/// Separate-plane inverse of [`bss2_encode_planes`]: interleaves two caller-owned byte planes
/// ordered by `order` directly into `dst` with zero intermediate join buffer.
pub fn bss2_decode_planes(
    planes: [&[u8]; 2],
    dst: &mut [u8],
    order: BytePlaneOrder,
) -> CoreResult<()> {
    let n = check_in_planes(&planes, dst.len())?;
    let (lo, hi) = match order {
        BytePlaneOrder::LsbFirst => (planes[0], planes[1]),
        BytePlaneOrder::MsbFirst => (planes[1], planes[0]),
    };
    bss2_decode_inner(lo, hi, dst, n);
    Ok(())
}

#[inline]
fn bss4_encode_inner(
    src: &[u8],
    b0: &mut [u8],
    b1: &mut [u8],
    b2: &mut [u8],
    b3: &mut [u8],
    n: usize,
) {
    let done = {
        #[cfg(feature = "simd")]
        {
            simd::bss4_encode_simd(src, b0, b1, b2, b3)
        }
        #[cfg(not(feature = "simd"))]
        {
            0usize
        }
    };
    for i in done..n {
        let base = i * 4;
        b0[i] = src[base];
        b1[i] = src[base + 1];
        b2[i] = src[base + 2];
        b3[i] = src[base + 3];
    }
}

#[inline]
fn bss4_decode_inner(b0: &[u8], b1: &[u8], b2: &[u8], b3: &[u8], dst: &mut [u8], n: usize) {
    let done = {
        #[cfg(feature = "simd")]
        {
            simd::bss4_decode_simd(b0, b1, b2, b3, dst)
        }
        #[cfg(not(feature = "simd"))]
        {
            0usize
        }
    };
    for i in done..n {
        let base = i * 4;
        dst[base] = b0[i];
        dst[base + 1] = b1[i];
        dst[base + 2] = b2[i];
        dst[base + 3] = b3[i];
    }
}

/// 4-byte stream split (`f32`/`i32`/`u32`): separates 4 byte lanes into 4 contiguous planes.
pub fn bss4_encode(src: &[u8], dst: &mut [u8], order: BytePlaneOrder) -> CoreResult<()> {
    check_same_len(src, dst)?;
    let n = src.len() / 4;
    let (r0, rest) = dst.split_at_mut(n);
    let (r1, rest) = rest.split_at_mut(n);
    let (r2, rest) = rest.split_at_mut(n);
    let (r3, tail) = rest.split_at_mut(n);
    let (b0, b1, b2, b3) = match order {
        BytePlaneOrder::LsbFirst => (r0, r1, r2, r3),
        BytePlaneOrder::MsbFirst => (r3, r2, r1, r0),
    };
    bss4_encode_inner(&src[..n * 4], b0, b1, b2, b3, n);
    if !tail.is_empty() {
        tail.copy_from_slice(&src[n * 4..]);
    }
    Ok(())
}

/// Separate-plane variant of [`bss4_encode`]: splits `src` (length must be a multiple of `4`)
/// directly into four caller-owned plane slices ordered by `order`.
pub fn bss4_encode_planes(
    src: &[u8],
    planes: [&mut [u8]; 4],
    order: BytePlaneOrder,
) -> CoreResult<()> {
    let n = check_multiple(
        src.len(),
        4,
        "bss4_encode_planes input length must be a multiple of 4",
    )?;
    check_out_planes(&planes, n)?;
    let [r0, r1, r2, r3] = planes;
    let (b0, b1, b2, b3) = match order {
        BytePlaneOrder::LsbFirst => (r0, r1, r2, r3),
        BytePlaneOrder::MsbFirst => (r3, r2, r1, r0),
    };
    bss4_encode_inner(src, b0, b1, b2, b3, n);
    Ok(())
}

/// Inverse of [`bss4_encode`].
pub fn bss4_decode(src: &[u8], dst: &mut [u8], order: BytePlaneOrder) -> CoreResult<()> {
    check_same_len(src, dst)?;
    let n = src.len() / 4;
    let (r0, rest) = src.split_at(n);
    let (r1, rest) = rest.split_at(n);
    let (r2, rest) = rest.split_at(n);
    let (r3, tail) = rest.split_at(n);
    let (b0, b1, b2, b3) = match order {
        BytePlaneOrder::LsbFirst => (r0, r1, r2, r3),
        BytePlaneOrder::MsbFirst => (r3, r2, r1, r0),
    };
    bss4_decode_inner(b0, b1, b2, b3, &mut dst[..n * 4], n);
    if !tail.is_empty() {
        dst[n * 4..].copy_from_slice(tail);
    }
    Ok(())
}

/// Separate-plane inverse of [`bss4_encode_planes`]: interleaves four caller-owned byte planes
/// ordered by `order` directly into `dst` with zero intermediate join buffer.
pub fn bss4_decode_planes(
    planes: [&[u8]; 4],
    dst: &mut [u8],
    order: BytePlaneOrder,
) -> CoreResult<()> {
    let n = check_in_planes(&planes, dst.len())?;
    let (b0, b1, b2, b3) = match order {
        BytePlaneOrder::LsbFirst => (planes[0], planes[1], planes[2], planes[3]),
        BytePlaneOrder::MsbFirst => (planes[3], planes[2], planes[1], planes[0]),
    };
    bss4_decode_inner(b0, b1, b2, b3, dst, n);
    Ok(())
}

#[inline]
fn bss8_encode_inner(src: &[u8], planes: &mut [&mut [u8]; 8]) {
    let done = {
        #[cfg(feature = "simd")]
        {
            simd::bss8_encode_simd(src, planes)
        }
        #[cfg(not(feature = "simd"))]
        {
            0usize
        }
    };
    for (w, plane) in planes.iter_mut().enumerate() {
        for (i, slot) in plane.iter_mut().enumerate().skip(done) {
            *slot = src[i * 8 + w];
        }
    }
}

#[inline]
fn bss8_decode_inner(planes: [&[u8]; 8], dst: &mut [u8]) {
    let done = {
        #[cfg(feature = "simd")]
        {
            simd::bss8_decode_simd(planes, dst)
        }
        #[cfg(not(feature = "simd"))]
        {
            0usize
        }
    };
    for (w, plane) in planes.into_iter().enumerate() {
        for (i, &b) in plane.iter().enumerate().skip(done) {
            dst[i * 8 + w] = b;
        }
    }
}

/// 8-byte stream split (`f64`/`i64`/`u64`): separates 8 byte lanes into 8 contiguous planes.
pub fn bss8_encode(src: &[u8], dst: &mut [u8], order: BytePlaneOrder) -> CoreResult<()> {
    check_same_len(src, dst)?;
    let n = src.len() / 8;
    let tail_off = n * 8;
    let (p0, rest) = dst.split_at_mut(n);
    let (p1, rest) = rest.split_at_mut(n);
    let (p2, rest) = rest.split_at_mut(n);
    let (p3, rest) = rest.split_at_mut(n);
    let (p4, rest) = rest.split_at_mut(n);
    let (p5, rest) = rest.split_at_mut(n);
    let (p6, rest) = rest.split_at_mut(n);
    let (p7, tail) = rest.split_at_mut(n);
    let mut planes = match order {
        BytePlaneOrder::LsbFirst => [p0, p1, p2, p3, p4, p5, p6, p7],
        BytePlaneOrder::MsbFirst => [p7, p6, p5, p4, p3, p2, p1, p0],
    };
    bss8_encode_inner(&src[..tail_off], &mut planes);
    if !tail.is_empty() {
        tail.copy_from_slice(&src[tail_off..]);
    }
    Ok(())
}

/// Separate-plane variant of [`bss8_encode`]: splits `src` (length must be a multiple of `8`)
/// directly into eight caller-owned plane slices ordered by `order`.
pub fn bss8_encode_planes(
    src: &[u8],
    planes: [&mut [u8]; 8],
    order: BytePlaneOrder,
) -> CoreResult<()> {
    let n = check_multiple(
        src.len(),
        8,
        "bss8_encode_planes input length must be a multiple of 8",
    )?;
    check_out_planes(&planes, n)?;
    let [p0, p1, p2, p3, p4, p5, p6, p7] = planes;
    let mut ordered = match order {
        BytePlaneOrder::LsbFirst => [p0, p1, p2, p3, p4, p5, p6, p7],
        BytePlaneOrder::MsbFirst => [p7, p6, p5, p4, p3, p2, p1, p0],
    };
    bss8_encode_inner(src, &mut ordered);
    Ok(())
}

/// Inverse of [`bss8_encode`].
pub fn bss8_decode(src: &[u8], dst: &mut [u8], order: BytePlaneOrder) -> CoreResult<()> {
    check_same_len(src, dst)?;
    let n = src.len() / 8;
    let tail_off = n * 8;
    let (p0, rest) = src.split_at(n);
    let (p1, rest) = rest.split_at(n);
    let (p2, rest) = rest.split_at(n);
    let (p3, rest) = rest.split_at(n);
    let (p4, rest) = rest.split_at(n);
    let (p5, rest) = rest.split_at(n);
    let (p6, rest) = rest.split_at(n);
    let (p7, tail) = rest.split_at(n);
    let planes = match order {
        BytePlaneOrder::LsbFirst => [p0, p1, p2, p3, p4, p5, p6, p7],
        BytePlaneOrder::MsbFirst => [p7, p6, p5, p4, p3, p2, p1, p0],
    };
    bss8_decode_inner(planes, &mut dst[..tail_off]);
    if !tail.is_empty() {
        dst[tail_off..].copy_from_slice(tail);
    }
    Ok(())
}

/// Separate-plane inverse of [`bss8_encode_planes`]: interleaves eight caller-owned byte planes
/// ordered by `order` directly into `dst` with zero intermediate join buffer.
pub fn bss8_decode_planes(
    planes: [&[u8]; 8],
    dst: &mut [u8],
    order: BytePlaneOrder,
) -> CoreResult<()> {
    let _n = check_in_planes(&planes, dst.len())?;
    let [p0, p1, p2, p3, p4, p5, p6, p7] = planes;
    let ordered = match order {
        BytePlaneOrder::LsbFirst => [p0, p1, p2, p3, p4, p5, p6, p7],
        BytePlaneOrder::MsbFirst => [p7, p6, p5, p4, p3, p2, p1, p0],
    };
    bss8_decode_inner(ordered, dst);
    Ok(())
}

/// Reversible IEEE-754 `f32` bit-plane split (`[s:1][e:8][m:23]` -> 4 pure byte planes):
/// - `exp`: pure 8-bit exponent `e` (isolated from the sign bit for lower entropy)
/// - `sm_hi`: `(s << 7) | ((m >> 16) as u8)`
/// - `m_mid`: `(m >> 8) as u8`
/// - `m_lo`: `m as u8`
pub fn zsplit_f32(
    src: &[u8],
    exp: &mut [u8],
    sm_hi: &mut [u8],
    m_mid: &mut [u8],
    m_lo: &mut [u8],
) -> CoreResult<()> {
    let n = check_multiple(
        src.len(),
        4,
        "zsplit_f32 input length must be a multiple of 4",
    )?;
    if exp.len() != n || sm_hi.len() != n || m_mid.len() != n || m_lo.len() != n {
        return Err(Error::InsufficientSpace {
            needed: n,
            available: exp.len().min(sm_hi.len()).min(m_mid.len()).min(m_lo.len()),
        });
    }
    let done = {
        #[cfg(feature = "simd")]
        {
            simd::zsplit_f32_simd(src, exp, sm_hi, m_mid, m_lo)
        }
        #[cfg(not(feature = "simd"))]
        {
            0usize
        }
    };
    for i in done..n {
        let u = u32::from_le_bytes(src[i * 4..i * 4 + 4].try_into().unwrap());
        exp[i] = ((u >> 23) & 0xFF) as u8;
        sm_hi[i] = (((u >> 31) as u8) << 7) | (((u >> 16) & 0x7F) as u8);
        m_mid[i] = ((u >> 8) & 0xFF) as u8;
        m_lo[i] = (u & 0xFF) as u8;
    }
    Ok(())
}

/// Inverse of [`zsplit_f32`]: reconstructs little-endian IEEE `f32` bytes bit-identically.
pub fn zjoin_f32(
    exp: &[u8],
    sm_hi: &[u8],
    m_mid: &[u8],
    m_lo: &[u8],
    dst: &mut [u8],
) -> CoreResult<()> {
    let n = exp.len();
    if sm_hi.len() != n || m_mid.len() != n || m_lo.len() != n {
        return Err(Error::InvalidConfig("zjoin_f32 plane lengths must match"));
    }
    if dst.len() != n * 4 {
        return Err(Error::InsufficientSpace {
            needed: n * 4,
            available: dst.len(),
        });
    }
    let done = {
        #[cfg(feature = "simd")]
        {
            simd::zjoin_f32_simd(exp, sm_hi, m_mid, m_lo, dst)
        }
        #[cfg(not(feature = "simd"))]
        {
            0usize
        }
    };
    for i in done..n {
        let e = u32::from(exp[i]);
        let sh = u32::from(sm_hi[i]);
        let s = sh >> 7;
        let m_hi = sh & 0x7F;
        let mm = u32::from(m_mid[i]);
        let ml = u32::from(m_lo[i]);
        let u = (s << 31) | (e << 23) | (m_hi << 16) | (mm << 8) | ml;
        dst[i * 4..i * 4 + 4].copy_from_slice(&u.to_le_bytes());
    }
    Ok(())
}

/// Contiguous single-buffer variant of [`zsplit_f32`]: writes `[exp | sm_hi | m_mid | m_lo]`.
pub fn zsplit_f32_contiguous(src: &[u8], dst: &mut [u8]) -> CoreResult<()> {
    check_same_len(src, dst)?;
    let n = check_multiple(
        src.len(),
        4,
        "zsplit_f32 input length must be a multiple of 4",
    )?;
    let (exp, rest) = dst.split_at_mut(n);
    let (sm_hi, rest) = rest.split_at_mut(n);
    let (m_mid, m_lo) = rest.split_at_mut(n);
    zsplit_f32(src, exp, sm_hi, m_mid, m_lo)
}

/// Inverse of [`zsplit_f32_contiguous`].
pub fn zjoin_f32_contiguous(src: &[u8], dst: &mut [u8]) -> CoreResult<()> {
    check_same_len(src, dst)?;
    let n = check_multiple(
        src.len(),
        4,
        "zjoin_f32 input length must be a multiple of 4",
    )?;
    let (exp, rest) = src.split_at(n);
    let (sm_hi, rest) = rest.split_at(n);
    let (m_mid, m_lo) = rest.split_at(n);
    zjoin_f32(exp, sm_hi, m_mid, m_lo, dst)
}

/// Reversible `bf16` bit-plane split (`[s:1][e:8][m:7]` -> 2 pure byte planes):
/// - `exp`: pure 8-bit exponent `e` (rotates out the sign bit!)
/// - `sm`: `(s << 7) | m`
pub fn zsplit_bf16(src: &[u8], exp: &mut [u8], sm: &mut [u8]) -> CoreResult<()> {
    let n = check_multiple(
        src.len(),
        2,
        "zsplit_bf16 input length must be a multiple of 2",
    )?;
    if exp.len() != n || sm.len() != n {
        return Err(Error::InsufficientSpace {
            needed: n,
            available: exp.len().min(sm.len()),
        });
    }
    let done = {
        #[cfg(feature = "simd")]
        {
            simd::zsplit_bf16_simd(src, exp, sm)
        }
        #[cfg(not(feature = "simd"))]
        {
            0usize
        }
    };
    for i in done..n {
        let u = u16::from_le_bytes([src[i * 2], src[i * 2 + 1]]);
        exp[i] = ((u >> 7) & 0xFF) as u8;
        sm[i] = (((u >> 15) as u8) << 7) | ((u & 0x7F) as u8);
    }
    Ok(())
}

/// Inverse of [`zsplit_bf16`]: reconstructs little-endian `bf16` bytes bit-identically.
pub fn zjoin_bf16(exp: &[u8], sm: &[u8], dst: &mut [u8]) -> CoreResult<()> {
    let n = exp.len();
    if sm.len() != n {
        return Err(Error::InvalidConfig("zjoin_bf16 plane lengths must match"));
    }
    if dst.len() != n * 2 {
        return Err(Error::InsufficientSpace {
            needed: n * 2,
            available: dst.len(),
        });
    }
    let done = {
        #[cfg(feature = "simd")]
        {
            simd::zjoin_bf16_simd(exp, sm, dst)
        }
        #[cfg(not(feature = "simd"))]
        {
            0usize
        }
    };
    for i in done..n {
        let e = u16::from(exp[i]);
        let v = u16::from(sm[i]);
        let s = v >> 7;
        let m = v & 0x7F;
        let u = (s << 15) | (e << 7) | m;
        dst[i * 2] = u as u8;
        dst[i * 2 + 1] = (u >> 8) as u8;
    }
    Ok(())
}

/// Contiguous single-buffer variant of [`zsplit_bf16`]: writes `[exp | sm]`.
pub fn zsplit_bf16_contiguous(src: &[u8], dst: &mut [u8]) -> CoreResult<()> {
    check_same_len(src, dst)?;
    let n = check_multiple(
        src.len(),
        2,
        "zsplit_bf16 input length must be a multiple of 2",
    )?;
    let (exp, sm) = dst.split_at_mut(n);
    zsplit_bf16(src, exp, sm)
}

/// Inverse of [`zsplit_bf16_contiguous`].
pub fn zjoin_bf16_contiguous(src: &[u8], dst: &mut [u8]) -> CoreResult<()> {
    check_same_len(src, dst)?;
    let n = check_multiple(
        src.len(),
        2,
        "zjoin_bf16 input length must be a multiple of 2",
    )?;
    let (exp, sm) = src.split_at(n);
    zjoin_bf16(exp, sm, dst)
}

/// Reversible IEEE-754 `f16` split (`[s:1][e:5][m:10]`):
/// - `exp`: `n` bytes (`e: 0..31`)
/// - `sign`: `n.div_ceil(8)` bit-packed bytes
/// - `m_hi2`: `(n * 2).div_ceil(8)` 2-bit-packed bytes
/// - `m_lo`: `n` bytes (`m & 0xFF`)
pub fn zsplit_f16(
    src: &[u8],
    exp: &mut [u8],
    sign: &mut [u8],
    m_hi2: &mut [u8],
    m_lo: &mut [u8],
) -> CoreResult<()> {
    let n = check_multiple(
        src.len(),
        2,
        "zsplit_f16 input length must be a multiple of 2",
    )?;
    let sign_len = n.div_ceil(8);
    let mhi_len = (n * 2).div_ceil(8);
    if exp.len() != n || sign.len() != sign_len || m_hi2.len() != mhi_len || m_lo.len() != n {
        return Err(Error::InvalidConfig(
            "zsplit_f16 plane buffer size mismatch",
        ));
    }
    sign.fill(0);
    m_hi2.fill(0);
    for i in 0..n {
        let u = u16::from_le_bytes([src[i * 2], src[i * 2 + 1]]);
        let s = (u >> 15) as u8;
        let e = ((u >> 10) & 0x1F) as u8;
        let mh = ((u >> 8) & 0x03) as u8;
        let ml = (u & 0xFF) as u8;
        exp[i] = e;
        sign[i >> 3] |= s << (i & 7);
        m_hi2[i >> 2] |= mh << ((i & 3) * 2);
        m_lo[i] = ml;
    }
    Ok(())
}

/// Inverse of [`zsplit_f16`].
pub fn zjoin_f16(
    exp: &[u8],
    sign: &[u8],
    m_hi2: &[u8],
    m_lo: &[u8],
    dst: &mut [u8],
) -> CoreResult<()> {
    let n = exp.len();
    let sign_len = n.div_ceil(8);
    let mhi_len = (n * 2).div_ceil(8);
    if sign.len() != sign_len || m_hi2.len() != mhi_len || m_lo.len() != n {
        return Err(Error::InvalidConfig("zjoin_f16 plane buffer size mismatch"));
    }
    if dst.len() != n * 2 {
        return Err(Error::InsufficientSpace {
            needed: n * 2,
            available: dst.len(),
        });
    }
    for i in 0..n {
        let s = u16::from((sign[i >> 3] >> (i & 7)) & 1);
        let e = u16::from(exp[i] & 0x1F);
        let mh = u16::from((m_hi2[i >> 2] >> ((i & 3) * 2)) & 3);
        let ml = u16::from(m_lo[i]);
        let u = (s << 15) | (e << 10) | (mh << 8) | ml;
        dst[i * 2] = u as u8;
        dst[i * 2 + 1] = (u >> 8) as u8;
    }
    Ok(())
}

/// Zigzag-encodes signed `i8` bytes into unsigned `u8` (`0 -> 0, -1 -> 1, 1 -> 2, -2 -> 3, ...`).
pub fn zigzag_encode_i8(src: &[u8], dst: &mut [u8]) -> CoreResult<()> {
    check_same_len(src, dst)?;
    let done = {
        #[cfg(feature = "simd")]
        {
            simd::zigzag_encode_i8_simd(src, dst)
        }
        #[cfg(not(feature = "simd"))]
        {
            0usize
        }
    };
    for (d, &b) in dst[done..].iter_mut().zip(&src[done..]) {
        let x = b as i8;
        *d = ((x << 1) ^ (x >> 7)) as u8;
    }
    Ok(())
}

/// Inverse of [`zigzag_encode_i8`].
pub fn zigzag_decode_i8(src: &[u8], dst: &mut [u8]) -> CoreResult<()> {
    check_same_len(src, dst)?;
    let done = {
        #[cfg(feature = "simd")]
        {
            simd::zigzag_decode_i8_simd(src, dst)
        }
        #[cfg(not(feature = "simd"))]
        {
            0usize
        }
    };
    for (d, &z) in dst[done..].iter_mut().zip(&src[done..]) {
        *d = (z >> 1) ^ ((z & 1).wrapping_neg());
    }
    Ok(())
}

/// Zigzag-encodes little-endian `i16` values into little-endian `u16`.
pub fn zigzag_encode_i16(src: &[u8], dst: &mut [u8]) -> CoreResult<()> {
    check_same_len(src, dst)?;
    let _ = check_multiple(
        src.len(),
        2,
        "zigzag_encode_i16 length must be multiple of 2",
    )?;
    for (s, d) in src
        .as_chunks::<2>()
        .0
        .iter()
        .zip(dst.as_chunks_mut::<2>().0)
    {
        let x = i16::from_le_bytes(*s);
        let z = ((x << 1) ^ (x >> 15)) as u16;
        *d = z.to_le_bytes();
    }
    Ok(())
}

/// Inverse of [`zigzag_encode_i16`].
pub fn zigzag_decode_i16(src: &[u8], dst: &mut [u8]) -> CoreResult<()> {
    check_same_len(src, dst)?;
    let _ = check_multiple(
        src.len(),
        2,
        "zigzag_decode_i16 length must be multiple of 2",
    )?;
    for (s, d) in src
        .as_chunks::<2>()
        .0
        .iter()
        .zip(dst.as_chunks_mut::<2>().0)
    {
        let z = u16::from_le_bytes(*s);
        let x = (z >> 1) ^ ((z & 1).wrapping_neg());
        *d = x.to_le_bytes();
    }
    Ok(())
}

/// Zigzag-encodes little-endian `i32` values into little-endian `u32`.
pub fn zigzag_encode_i32(src: &[u8], dst: &mut [u8]) -> CoreResult<()> {
    check_same_len(src, dst)?;
    let _ = check_multiple(
        src.len(),
        4,
        "zigzag_encode_i32 length must be multiple of 4",
    )?;
    for (s, d) in src
        .as_chunks::<4>()
        .0
        .iter()
        .zip(dst.as_chunks_mut::<4>().0)
    {
        let x = i32::from_le_bytes(*s);
        let z = ((x << 1) ^ (x >> 31)) as u32;
        *d = z.to_le_bytes();
    }
    Ok(())
}

/// Inverse of [`zigzag_encode_i32`].
pub fn zigzag_decode_i32(src: &[u8], dst: &mut [u8]) -> CoreResult<()> {
    check_same_len(src, dst)?;
    let _ = check_multiple(
        src.len(),
        4,
        "zigzag_decode_i32 length must be multiple of 4",
    )?;
    for (s, d) in src
        .as_chunks::<4>()
        .0
        .iter()
        .zip(dst.as_chunks_mut::<4>().0)
    {
        let z = u32::from_le_bytes(*s);
        let x = (z >> 1) ^ ((z & 1).wrapping_neg());
        *d = x.to_le_bytes();
    }
    Ok(())
}

/// Zigzag-encodes little-endian `i64` values into little-endian `u64`.
pub fn zigzag_encode_i64(src: &[u8], dst: &mut [u8]) -> CoreResult<()> {
    check_same_len(src, dst)?;
    let _ = check_multiple(
        src.len(),
        8,
        "zigzag_encode_i64 length must be multiple of 8",
    )?;
    for (s, d) in src
        .as_chunks::<8>()
        .0
        .iter()
        .zip(dst.as_chunks_mut::<8>().0)
    {
        let x = i64::from_le_bytes(*s);
        let z = ((x << 1) ^ (x >> 63)) as u64;
        *d = z.to_le_bytes();
    }
    Ok(())
}

/// Inverse of [`zigzag_encode_i64`].
pub fn zigzag_decode_i64(src: &[u8], dst: &mut [u8]) -> CoreResult<()> {
    check_same_len(src, dst)?;
    let _ = check_multiple(
        src.len(),
        8,
        "zigzag_decode_i64 length must be multiple of 8",
    )?;
    for (s, d) in src
        .as_chunks::<8>()
        .0
        .iter()
        .zip(dst.as_chunks_mut::<8>().0)
    {
        let z = u64::from_le_bytes(*s);
        let x = (z >> 1) ^ ((z & 1).wrapping_neg());
        *d = x.to_le_bytes();
    }
    Ok(())
}

/// First-order wrapping byte delta (`dst[i] = src[i].wrapping_sub(src[i - 1])`).
pub fn delta_encode_u8(src: &[u8], dst: &mut [u8]) -> CoreResult<()> {
    check_same_len(src, dst)?;
    let done = {
        #[cfg(feature = "simd")]
        {
            simd::delta_encode_u8_simd(src, dst)
        }
        #[cfg(not(feature = "simd"))]
        {
            0usize
        }
    };
    let mut prev = if done > 0 { src[done - 1] } else { 0u8 };
    for (d, &b) in dst[done..].iter_mut().zip(&src[done..]) {
        *d = b.wrapping_sub(prev);
        prev = b;
    }
    Ok(())
}

/// Inverse of [`delta_encode_u8`]: prefix sum mod 256.
pub fn delta_decode_u8(src: &[u8], dst: &mut [u8]) -> CoreResult<()> {
    check_same_len(src, dst)?;
    let done = {
        #[cfg(feature = "simd")]
        {
            simd::delta_decode_u8_simd(src, dst)
        }
        #[cfg(not(feature = "simd"))]
        {
            0usize
        }
    };
    let mut acc = if done > 0 { dst[done - 1] } else { 0u8 };
    for (d, &b) in dst[done..].iter_mut().zip(&src[done..]) {
        acc = acc.wrapping_add(b);
        *d = acc;
    }
    Ok(())
}

/// First-order wrapping delta over little-endian `u16` elements.
pub fn delta_encode_u16(src: &[u8], dst: &mut [u8]) -> CoreResult<()> {
    check_same_len(src, dst)?;
    let _ = check_multiple(
        src.len(),
        2,
        "delta_encode_u16 length must be multiple of 2",
    )?;
    let mut prev = 0u16;
    for (s, d) in src
        .as_chunks::<2>()
        .0
        .iter()
        .zip(dst.as_chunks_mut::<2>().0)
    {
        let v = u16::from_le_bytes(*s);
        *d = v.wrapping_sub(prev).to_le_bytes();
        prev = v;
    }
    Ok(())
}

/// Inverse of [`delta_encode_u16`].
pub fn delta_decode_u16(src: &[u8], dst: &mut [u8]) -> CoreResult<()> {
    check_same_len(src, dst)?;
    let _ = check_multiple(
        src.len(),
        2,
        "delta_decode_u16 length must be multiple of 2",
    )?;
    let mut acc = 0u16;
    for (s, d) in src
        .as_chunks::<2>()
        .0
        .iter()
        .zip(dst.as_chunks_mut::<2>().0)
    {
        acc = acc.wrapping_add(u16::from_le_bytes(*s));
        *d = acc.to_le_bytes();
    }
    Ok(())
}

/// First-order wrapping delta over little-endian `u32` elements.
pub fn delta_encode_u32(src: &[u8], dst: &mut [u8]) -> CoreResult<()> {
    check_same_len(src, dst)?;
    let _ = check_multiple(
        src.len(),
        4,
        "delta_encode_u32 length must be multiple of 4",
    )?;
    let mut prev = 0u32;
    for (s, d) in src
        .as_chunks::<4>()
        .0
        .iter()
        .zip(dst.as_chunks_mut::<4>().0)
    {
        let v = u32::from_le_bytes(*s);
        *d = v.wrapping_sub(prev).to_le_bytes();
        prev = v;
    }
    Ok(())
}

/// Inverse of [`delta_encode_u32`].
pub fn delta_decode_u32(src: &[u8], dst: &mut [u8]) -> CoreResult<()> {
    check_same_len(src, dst)?;
    let _ = check_multiple(
        src.len(),
        4,
        "delta_decode_u32 length must be multiple of 4",
    )?;
    let mut acc = 0u32;
    for (s, d) in src
        .as_chunks::<4>()
        .0
        .iter()
        .zip(dst.as_chunks_mut::<4>().0)
    {
        acc = acc.wrapping_add(u32::from_le_bytes(*s));
        *d = acc.to_le_bytes();
    }
    Ok(())
}

/// First-order wrapping delta over little-endian `u64` elements.
pub fn delta_encode_u64(src: &[u8], dst: &mut [u8]) -> CoreResult<()> {
    check_same_len(src, dst)?;
    let _ = check_multiple(
        src.len(),
        8,
        "delta_encode_u64 length must be multiple of 8",
    )?;
    let mut prev = 0u64;
    for (s, d) in src
        .as_chunks::<8>()
        .0
        .iter()
        .zip(dst.as_chunks_mut::<8>().0)
    {
        let v = u64::from_le_bytes(*s);
        *d = v.wrapping_sub(prev).to_le_bytes();
        prev = v;
    }
    Ok(())
}

/// Inverse of [`delta_encode_u64`].
pub fn delta_decode_u64(src: &[u8], dst: &mut [u8]) -> CoreResult<()> {
    check_same_len(src, dst)?;
    let _ = check_multiple(
        src.len(),
        8,
        "delta_decode_u64 length must be multiple of 8",
    )?;
    let mut acc = 0u64;
    for (s, d) in src
        .as_chunks::<8>()
        .0
        .iter()
        .zip(dst.as_chunks_mut::<8>().0)
    {
        acc = acc.wrapping_add(u64::from_le_bytes(*s));
        *d = acc.to_le_bytes();
    }
    Ok(())
}

/// Maps little-endian IEEE-754 `f32` bits bijectively into order-preserving `u32` integers
/// (preserves every NaN/subnormal/`-0.0` bit pattern). Ideal before `delta_encode_u32`.
pub fn float_total_order_f32_encode(src: &[u8], dst: &mut [u8]) -> CoreResult<()> {
    check_same_len(src, dst)?;
    let _ = check_multiple(
        src.len(),
        4,
        "float_total_order_f32 length must be multiple of 4",
    )?;
    for (s, d) in src
        .as_chunks::<4>()
        .0
        .iter()
        .zip(dst.as_chunks_mut::<4>().0)
    {
        let u = u32::from_le_bytes(*s);
        let mask = ((u as i32) >> 31) as u32 | 0x8000_0000;
        *d = (u ^ mask).to_le_bytes();
    }
    Ok(())
}

/// Exact bit-identical inverse of [`float_total_order_f32_encode`].
pub fn float_total_order_f32_decode(src: &[u8], dst: &mut [u8]) -> CoreResult<()> {
    check_same_len(src, dst)?;
    let _ = check_multiple(
        src.len(),
        4,
        "float_total_order_f32 length must be multiple of 4",
    )?;
    for (s, d) in src
        .as_chunks::<4>()
        .0
        .iter()
        .zip(dst.as_chunks_mut::<4>().0)
    {
        let u = u32::from_le_bytes(*s);
        let mask = (u >> 31).wrapping_sub(1) | 0x8000_0000;
        *d = (u ^ mask).to_le_bytes();
    }
    Ok(())
}

/// Maps little-endian IEEE-754 `f64` bits bijectively into order-preserving `u64` integers.
pub fn float_total_order_f64_encode(src: &[u8], dst: &mut [u8]) -> CoreResult<()> {
    check_same_len(src, dst)?;
    let _ = check_multiple(
        src.len(),
        8,
        "float_total_order_f64 length must be multiple of 8",
    )?;
    for (s, d) in src
        .as_chunks::<8>()
        .0
        .iter()
        .zip(dst.as_chunks_mut::<8>().0)
    {
        let u = u64::from_le_bytes(*s);
        let mask = ((u as i64) >> 63) as u64 | 0x8000_0000_0000_0000;
        *d = (u ^ mask).to_le_bytes();
    }
    Ok(())
}

/// Exact bit-identical inverse of [`float_total_order_f64_encode`].
pub fn float_total_order_f64_decode(src: &[u8], dst: &mut [u8]) -> CoreResult<()> {
    check_same_len(src, dst)?;
    let _ = check_multiple(
        src.len(),
        8,
        "float_total_order_f64 length must be multiple of 8",
    )?;
    for (s, d) in src
        .as_chunks::<8>()
        .0
        .iter()
        .zip(dst.as_chunks_mut::<8>().0)
    {
        let u = u64::from_le_bytes(*s);
        let mask = (u >> 63).wrapping_sub(1) | 0x8000_0000_0000_0000;
        *d = (u ^ mask).to_le_bytes();
    }
    Ok(())
}

/// Losslessly narrows little-endian `u16` values in `src` to `u8` in `dst` if every high byte is 0.
/// Returns `Ok(true)` if lossless narrowing succeeded, or `Ok(false)` if any value exceeds `255`.
pub fn narrow_u16_to_u8(src: &[u8], dst: &mut [u8]) -> CoreResult<bool> {
    let n = check_multiple(
        src.len(),
        2,
        "narrow_u16_to_u8 length must be multiple of 2",
    )?;
    if dst.len() != n {
        return Err(Error::InsufficientSpace {
            needed: n,
            available: dst.len(),
        });
    }
    let mut hi_or = 0u8;
    for (d, pair) in dst.iter_mut().zip(src.as_chunks::<2>().0) {
        *d = pair[0];
        hi_or |= pair[1];
    }
    Ok(hi_or == 0)
}

/// Zero-extends `u8` values in `src` back into little-endian `u16` bytes in `dst`.
pub fn widen_u8_to_u16(src: &[u8], dst: &mut [u8]) -> CoreResult<()> {
    if dst.len() != src.len() * 2 {
        return Err(Error::InsufficientSpace {
            needed: src.len() * 2,
            available: dst.len(),
        });
    }
    for (&b, out) in src.iter().zip(dst.as_chunks_mut::<2>().0) {
        *out = [b, 0];
    }
    Ok(())
}

/// Losslessly narrows little-endian `u32` values in `src` to `u16` in `dst` if all upper halves are 0.
pub fn narrow_u32_to_u16(src: &[u8], dst: &mut [u8]) -> CoreResult<bool> {
    let n = check_multiple(
        src.len(),
        4,
        "narrow_u32_to_u16 length must be multiple of 4",
    )?;
    if dst.len() != n * 2 {
        return Err(Error::InsufficientSpace {
            needed: n * 2,
            available: dst.len(),
        });
    }
    let mut hi_or = 0u8;
    for (quad, out) in src
        .as_chunks::<4>()
        .0
        .iter()
        .zip(dst.as_chunks_mut::<2>().0)
    {
        *out = [quad[0], quad[1]];
        hi_or |= quad[2] | quad[3];
    }
    Ok(hi_or == 0)
}

/// Zero-extends little-endian `u16` values in `src` back into little-endian `u32` bytes in `dst`.
pub fn widen_u16_to_u32(src: &[u8], dst: &mut [u8]) -> CoreResult<()> {
    let n = check_multiple(
        src.len(),
        2,
        "widen_u16_to_u32 length must be multiple of 2",
    )?;
    if dst.len() != n * 4 {
        return Err(Error::InsufficientSpace {
            needed: n * 4,
            available: dst.len(),
        });
    }
    for (pair, out) in src
        .as_chunks::<2>()
        .0
        .iter()
        .zip(dst.as_chunks_mut::<4>().0)
    {
        *out = [pair[0], pair[1], 0, 0];
    }
    Ok(())
}

/// Losslessly narrows little-endian `u32` values in `src` to `u8` in `dst` if bytes 1..4 are 0.
pub fn narrow_u32_to_u8(src: &[u8], dst: &mut [u8]) -> CoreResult<bool> {
    let n = check_multiple(
        src.len(),
        4,
        "narrow_u32_to_u8 length must be multiple of 4",
    )?;
    if dst.len() != n {
        return Err(Error::InsufficientSpace {
            needed: n,
            available: dst.len(),
        });
    }
    let mut hi_or = 0u8;
    for (quad, out) in src.as_chunks::<4>().0.iter().zip(dst.iter_mut()) {
        *out = quad[0];
        hi_or |= quad[1] | quad[2] | quad[3];
    }
    Ok(hi_or == 0)
}

/// Zero-extends `u8` values in `src` back into little-endian `u32` bytes in `dst`.
pub fn widen_u8_to_u32(src: &[u8], dst: &mut [u8]) -> CoreResult<()> {
    if dst.len() != src.len() * 4 {
        return Err(Error::InsufficientSpace {
            needed: src.len() * 4,
            available: dst.len(),
        });
    }
    for (&b, out) in src.iter().zip(dst.as_chunks_mut::<4>().0) {
        *out = [b, 0, 0, 0];
    }
    Ok(())
}

/// Losslessly narrows little-endian `u64` values in `src` to `u8` in `dst` if bytes 1..8 are 0.
pub fn narrow_u64_to_u8(src: &[u8], dst: &mut [u8]) -> CoreResult<bool> {
    let n = check_multiple(
        src.len(),
        8,
        "narrow_u64_to_u8 length must be multiple of 8",
    )?;
    if dst.len() != n {
        return Err(Error::InsufficientSpace {
            needed: n,
            available: dst.len(),
        });
    }
    let mut hi_or = 0u8;
    for (oct, out) in src.as_chunks::<8>().0.iter().zip(dst.iter_mut()) {
        *out = oct[0];
        hi_or |= oct[1] | oct[2] | oct[3] | oct[4] | oct[5] | oct[6] | oct[7];
    }
    Ok(hi_or == 0)
}

/// Zero-extends `u8` values in `src` back into little-endian `u64` bytes in `dst`.
pub fn widen_u8_to_u64(src: &[u8], dst: &mut [u8]) -> CoreResult<()> {
    if dst.len() != src.len() * 8 {
        return Err(Error::InsufficientSpace {
            needed: src.len() * 8,
            available: dst.len(),
        });
    }
    for (&b, out) in src.iter().zip(dst.as_chunks_mut::<8>().0) {
        *out = [b, 0, 0, 0, 0, 0, 0, 0];
    }
    Ok(())
}

/// Losslessly narrows little-endian `u64` values in `src` to `u16` in `dst` if bytes 2..8 are 0.
pub fn narrow_u64_to_u16(src: &[u8], dst: &mut [u8]) -> CoreResult<bool> {
    let n = check_multiple(
        src.len(),
        8,
        "narrow_u64_to_u16 length must be multiple of 8",
    )?;
    if dst.len() != n * 2 {
        return Err(Error::InsufficientSpace {
            needed: n * 2,
            available: dst.len(),
        });
    }
    let mut hi_or = 0u8;
    for (oct, out) in src
        .as_chunks::<8>()
        .0
        .iter()
        .zip(dst.as_chunks_mut::<2>().0)
    {
        *out = [oct[0], oct[1]];
        hi_or |= oct[2] | oct[3] | oct[4] | oct[5] | oct[6] | oct[7];
    }
    Ok(hi_or == 0)
}

/// Zero-extends little-endian `u16` values in `src` back into little-endian `u64` bytes in `dst`.
pub fn widen_u16_to_u64(src: &[u8], dst: &mut [u8]) -> CoreResult<()> {
    let n = check_multiple(
        src.len(),
        2,
        "widen_u16_to_u64 length must be multiple of 2",
    )?;
    if dst.len() != n * 8 {
        return Err(Error::InsufficientSpace {
            needed: n * 8,
            available: dst.len(),
        });
    }
    for (pair, out) in src
        .as_chunks::<2>()
        .0
        .iter()
        .zip(dst.as_chunks_mut::<8>().0)
    {
        *out = [pair[0], pair[1], 0, 0, 0, 0, 0, 0];
    }
    Ok(())
}

/// Losslessly narrows little-endian `u64` values in `src` to `u32` in `dst` if bytes 4..8 are 0.
pub fn narrow_u64_to_u32(src: &[u8], dst: &mut [u8]) -> CoreResult<bool> {
    let n = check_multiple(
        src.len(),
        8,
        "narrow_u64_to_u32 length must be multiple of 8",
    )?;
    if dst.len() != n * 4 {
        return Err(Error::InsufficientSpace {
            needed: n * 4,
            available: dst.len(),
        });
    }
    let mut hi_or = 0u8;
    for (oct, out) in src
        .as_chunks::<8>()
        .0
        .iter()
        .zip(dst.as_chunks_mut::<4>().0)
    {
        *out = [oct[0], oct[1], oct[2], oct[3]];
        hi_or |= oct[4] | oct[5] | oct[6] | oct[7];
    }
    Ok(hi_or == 0)
}

/// Zero-extends little-endian `u32` values in `src` back into little-endian `u64` bytes in `dst`.
pub fn widen_u32_to_u64(src: &[u8], dst: &mut [u8]) -> CoreResult<()> {
    let n = check_multiple(
        src.len(),
        4,
        "widen_u32_to_u64 length must be multiple of 4",
    )?;
    if dst.len() != n * 8 {
        return Err(Error::InsufficientSpace {
            needed: n * 8,
            available: dst.len(),
        });
    }
    for (quad, out) in src
        .as_chunks::<4>()
        .0
        .iter()
        .zip(dst.as_chunks_mut::<8>().0)
    {
        *out = [quad[0], quad[1], quad[2], quad[3], 0, 0, 0, 0];
    }
    Ok(())
}

/// Transposes fixed-size `block_stride`-byte records so lane `p in 0..block_stride` is contiguous
/// across all blocks (e.g., `block_stride = 32` for Q8_0 quantized weight lanes).
pub fn block_transpose(src: &[u8], dst: &mut [u8], block_stride: usize) -> CoreResult<()> {
    byte_shuffle(src, dst, block_stride, BytePlaneOrder::LsbFirst)
}

/// Inverse of [`block_transpose`].
pub fn block_untranspose(src: &[u8], dst: &mut [u8], block_stride: usize) -> CoreResult<()> {
    byte_unshuffle(src, dst, block_stride, BytePlaneOrder::LsbFirst)
}
