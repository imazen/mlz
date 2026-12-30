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
// precomputed class depth limits for fast table encoding.

//! Shared MinLZ wire constants, varints, offset table, and symbol class layouts.

#[cfg(feature = "decode-classic")]
pub(crate) const MIN_COPY2_OFFSET: usize = 64;
#[cfg(feature = "decode-classic")]
pub(crate) const MIN_COPY3_OFFSET: usize = 65_536;

pub(crate) const BLOCK_TYPE_SIMD: u64 = 1;
pub(crate) const MIN_SAVING: usize = 64;

#[cfg(feature = "decode-simd")]
pub(crate) const MAX_CHUNK: usize = 65_535;
#[cfg(any(feature = "decode-simd", feature = "encode-simd"))]
pub(crate) const MAX_CHUNKS: usize = 128;
#[cfg(any(feature = "decode-simd", feature = "encode-simd"))]
pub(crate) const MAX_LIT_BLOCKS: usize = 1024;
#[cfg(any(feature = "decode-simd", feature = "encode-simd"))]
pub(crate) const MAX_LEN: usize = 32;
#[cfg(feature = "decode-simd")]
pub(crate) const SLACK: usize = 64;
#[cfg(feature = "decode-simd")]
pub(crate) const PAD: usize = 64;

#[cfg(any(feature = "decode-simd", feature = "encode-simd"))]
pub(crate) const TOK: usize = 0;
#[cfg(any(feature = "decode-simd", feature = "encode-simd"))]
pub(crate) const LL: usize = 1;
#[cfg(any(feature = "decode-simd", feature = "encode-simd"))]
pub(crate) const OFFC: usize = 2;
#[cfg(any(feature = "decode-simd", feature = "encode-simd"))]
pub(crate) const ESC: usize = 3;
#[cfg(any(feature = "decode-simd", feature = "encode-simd"))]
pub(crate) const LITS: usize = 4;
#[cfg(any(feature = "decode-simd", feature = "encode-simd"))]
pub(crate) const DELTA: usize = 5;

#[cfg(feature = "decode-simd")]
pub(crate) const STORED: usize = 0;
#[cfg(any(feature = "decode-simd", feature = "encode-simd"))]
pub(crate) const CURRENT: usize = 1;
#[cfg(any(feature = "decode-simd", feature = "encode-simd"))]
pub(crate) const CODE_LENS: usize = 2;
#[cfg(any(feature = "decode-simd", feature = "encode-simd"))]
pub(crate) const CLASS_LENS: usize = 3;
#[cfg(any(feature = "decode-simd", feature = "encode-simd"))]
pub(crate) const DELTA_LENS: usize = 4;

#[cfg(any(feature = "decode-simd", feature = "encode-simd"))]
pub(crate) const CODE_BYTES: [usize; 5] = [68, 17, 88, 128, 128];

/// Base offset (low 24 bits) and raw bit count (top 8 bits) per offset symbol `0..256`.
#[cfg(feature = "decode-simd")]
pub(crate) static OFF_TAB: [u32; 256] = {
    let mut t = [0u32; 256];
    let mut s = 0usize;
    while s < 256 {
        t[s] = if s == 0 || s > 175 {
            1
        } else if s < 16 {
            s as u32
        } else {
            let (b, m) = ((s + 16) >> 3, (s + 16) & 7);
            ((8 + m as u32) << (b - 3)) | ((b as u32 - 3) << 24)
        };
        s += 1;
    }
    t
};

#[cfg(any(feature = "decode-simd", feature = "encode-simd"))]
pub(crate) struct Layout {
    pub(crate) class: [u8; 256],
    pub(crate) inlen: [u8; 256],
    /// Precomputed `MAX_CODE_LEN - max(inlen[v] for v in class c)` per class `0..n`.
    #[cfg(feature = "encode-simd")]
    pub(crate) lim: [u8; 24],
    pub(crate) n: usize,
}

#[cfg(any(feature = "decode-simd", feature = "encode-simd"))]
pub(crate) static LAYOUTS: [Layout; 6] = [
    new_layout(TOK, 0, 33),
    new_layout(LL, 1, 33),
    new_layout(OFFC, 1, 175),
    new_layout(ESC, 0, 255),
    new_layout(LITS, 0, 255),
    new_layout(DELTA, 0, 255),
];

#[cfg(any(feature = "decode-simd", feature = "encode-simd"))]
const fn bits_len(x: usize) -> usize {
    (usize::BITS - x.leading_zeros()) as usize
}

#[cfg(any(feature = "decode-simd", feature = "encode-simd"))]
const fn class_bounds(last: &[usize], v: usize) -> usize {
    let mut c = 0;
    while last[c] < v {
        c += 1;
    }
    c
}

#[cfg(any(feature = "decode-simd", feature = "encode-simd"))]
const fn lit_class(b: u8) -> usize {
    if b == 0 {
        0
    } else if b == b'\t' || b == b'\n' || b == b'\r' {
        1
    } else if b < b' ' || b == 0x7f {
        2
    } else if b == b' ' {
        3
    } else if b.is_ascii_digit() {
        4
    } else if matches!(b, b'a' | b'e' | b'i' | b'n' | b'o' | b'r' | b's' | b't') {
        5
    } else if b.is_ascii_lowercase() {
        6
    } else if b.is_ascii_uppercase() {
        7
    } else if matches!(b, b'"' | b',' | b'-' | b'.' | b'/' | b':' | b'_') {
        8
    } else if b < 0x7f {
        9
    } else if b < 0xc0 {
        10
    } else if b >= 0xc2 && b <= 0xf4 {
        11
    } else {
        12
    }
}

#[cfg(any(feature = "decode-simd", feature = "encode-simd"))]
const fn class_of(k: usize, v: usize) -> usize {
    match k {
        TOK => class_bounds(&[0, 3, 4, 5, 6, 7, 8, 10, 12, 16, 24, 31, 32, 33], v),
        LL => class_bounds(&[1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 33], v),
        OFFC if v < 16 => bits_len(v) - 1,
        OFFC => (v + 16) >> 3,
        ESC => class_bounds(
            &[
                0, 1, 2, 4, 6, 10, 14, 22, 30, 46, 62, 94, 126, 190, 254, 255,
            ],
            v,
        ),
        LITS => lit_class(v as u8),
        _ if v == 128 => 8,
        _ => bits_len(if v < 256 - v { v } else { 256 - v }),
    }
}

#[cfg(any(feature = "decode-simd", feature = "encode-simd"))]
const fn new_layout(k: usize, lo: usize, hi: usize) -> Layout {
    let mut l = Layout {
        class: [0xff; 256],
        inlen: [0; 256],
        #[cfg(feature = "encode-simd")]
        lim: [11; 24],
        n: 0,
    };
    let (mut cnt, mut idx) = ([0usize; 24], [0usize; 24]);
    let mut v = lo;
    while v <= hi {
        let c = class_of(k, v);
        l.class[v] = c as u8;
        cnt[c] += 1;
        if c + 1 > l.n {
            l.n = c + 1;
        }
        v += 1;
    }
    v = lo;
    while v <= hi {
        let c = l.class[v] as usize;
        let bits = bits_len(cnt[c]) - 1;
        l.inlen[v] = bits as u8;
        if idx[c] >= (1 << (bits + 1)) - cnt[c] {
            l.inlen[v] += 1;
        }
        #[cfg(feature = "encode-simd")]
        {
            let rem = 11u8 - l.inlen[v];
            if rem < l.lim[c] {
                l.lim[c] = rem;
            }
        }
        idx[c] += 1;
        v += 1;
    }
    l
}

/// Decodes a standard LEB128 unsigned 64-bit varint from the front of `src`.
#[inline]
pub(crate) fn get_uvarint(src: &[u8]) -> Option<(u64, usize)> {
    const MAX_VARINT_LEN_64: usize = 10;
    let mut x: u64 = 0;
    let mut s: u32 = 0;
    for (i, &b) in src.iter().enumerate() {
        if i == MAX_VARINT_LEN_64 {
            return None;
        }
        if b < 0x80 {
            if i == MAX_VARINT_LEN_64 - 1 && b > 1 {
                return None;
            }
            return Some((x | ((b as u64) << s), i + 1));
        }
        x |= ((b & 0x7f) as u64) << s;
        s += 7;
    }
    None
}

/// Decodes a reverse unsigned 64-bit varint from the end of `b`.
#[cfg(feature = "decode-simd")]
#[inline]
pub(crate) fn rvarint(b: &[u8]) -> Option<(u64, usize)> {
    const MAX_VARINT_LEN_64: usize = 10;
    let (mut x, mut s) = (0u64, 0u32);
    for i in 0..b.len().min(MAX_VARINT_LEN_64) {
        let c = b[b.len() - 1 - i];
        if c < 0x80 {
            if i == MAX_VARINT_LEN_64 - 1 && c > 1 {
                return None;
            }
            return Some((x | ((c as u64) << s), i + 1));
        }
        x |= ((c & 0x7f) as u64) << s;
        s += 7;
    }
    None
}

/// Byte length of `x` encoded as an unsigned LEB128 varint (`1..=10`).
#[cfg(any(
    feature = "ext-rans-decode",
    feature = "ext-rans-encode",
    feature = "decode-pivco",
    feature = "encode-pivco"
))]
#[inline]
pub(crate) const fn uvarint_len(mut x: u64) -> usize {
    let mut n = 1usize;
    while x >= 0x80 {
        x >>= 7;
        n += 1;
    }
    n
}

/// Encodes `x` as an unsigned LEB128 varint into `dst`, returning bytes written.
#[cfg(any(feature = "ext-rans-encode", feature = "encode-pivco"))]
#[inline]
pub(crate) fn put_uvarint_slice(dst: &mut [u8], mut x: u64) -> Option<usize> {
    let mut i = 0usize;
    while x >= 0x80 {
        if i >= dst.len() {
            return None;
        }
        dst[i] = (x as u8) | 0x80;
        x >>= 7;
        i += 1;
    }
    if i >= dst.len() {
        return None;
    }
    dst[i] = x as u8;
    Some(i + 1)
}

/// Appends an unsigned 64-bit varint to `dst`.
#[cfg(any(
    feature = "stream",
    feature = "ext-rans-encode",
    feature = "encode-pivco"
))]
#[inline]
pub(crate) fn put_uvarint_vec(dst: &mut alloc::vec::Vec<u8>, mut x: u64) {
    while x >= 0x80 {
        dst.push((x as u8) | 0x80);
        x >>= 7;
    }
    dst.push(x as u8);
}

/// Appends a zigzag-encoded signed 64-bit varint to `dst` (for `.mz` `0x40` stream index).
#[cfg(feature = "stream")]
#[inline]
pub(crate) fn put_varint_vec(dst: &mut alloc::vec::Vec<u8>, v: i64) {
    let ux = ((v << 1) ^ (v >> 63)) as u64;
    put_uvarint_vec(dst, ux);
}

/// Decodes a zigzag-encoded signed 64-bit varint from `src` (for `.mz` `0x40` stream index).
#[cfg(feature = "stream")]
#[inline]
pub(crate) fn get_varint(src: &[u8]) -> Option<(i64, usize)> {
    let (ux, n) = get_uvarint(src)?;
    let x = ((ux >> 1) as i64) ^ -((ux & 1) as i64);
    Some((x, n))
}
