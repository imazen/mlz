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
// fallible allocations, whereat error traces, how-far cancellation.

//! Pure safe-Rust PivCo block decoder with strictly disjoint ping-pong arena banks.

use alloc::vec::Vec;
#[cfg(all(
    feature = "simd",
    any(
        all(target_arch = "x86_64", target_feature = "sse2"),
        all(target_arch = "aarch64", target_endian = "little"),
        all(target_arch = "wasm32", target_feature = "simd128")
    )
))]
use archmage::SimdToken;
use how_far::Pulse;
use whereat::at;

use crate::error::{CoreResult, Error, Result};

use super::{
    ARENA_SLACK, BANK_BUF0, BANK_BUF1, BANK_DST, ERR_GEOMETRY, ERR_MERGE, ERR_PADDING, ERR_SINGLE,
    ERR_SPLIT, ERR_TRAILING, ERR_TRUNCATED, KIND_BOTH, KIND_FLAT, KIND_LEAF_LEFT, MAX_BLOCK_SIZE,
    OP_CC, OP_COPY, OP_CV, OP_NAT, OP_V128, OP_V512, OP_VV, Op, R2S_LEN, Rec, Table, load16,
    vert_split,
};

/// Each ping-pong bank holds up to `2 * MAX_BLOCK_SIZE + ARENA_SLACK + 64` bytes so that even
/// on a maximally corrupt all-1s bitmap, `r_off + k + 64` stays strictly inside the slice
/// before the trailing `nr == op.kr` validation rejects the corrupt block.
const BANK_LEN: usize = 2 * MAX_BLOCK_SIZE + ARENA_SLACK + 64;
const MAX_OPS: usize = 384;

#[cfg(all(
    feature = "simd",
    any(
        all(target_arch = "x86_64", target_feature = "sse2"),
        all(target_arch = "aarch64", target_endian = "little"),
        all(target_arch = "wasm32", target_feature = "simd128")
    )
))]
pub(crate) type MergeShuf = [[[u8; 16]; 256]; 2];
#[cfg(all(
    feature = "simd",
    any(
        all(target_arch = "x86_64", target_feature = "sse2"),
        all(target_arch = "aarch64", target_endian = "little"),
        all(target_arch = "wasm32", target_feature = "simd128")
    )
))]
const SHUF_BYTES: usize = core::mem::size_of::<MergeShuf>();

pub(crate) struct ExecBufs<'a> {
    pub(crate) buf0: &'a mut [u8],
    pub(crate) buf1: &'a mut [u8],
    pub(crate) dst: &'a mut [u8],
    pub(crate) input: &'a [u8],
    pub(crate) r2s: &'a [u8; R2S_LEN],
}

#[derive(Clone, Copy)]
enum PivcoTier {
    Scalar,
    #[cfg(all(feature = "avx512", target_arch = "x86_64", target_feature = "sse2"))]
    Avx512(archmage::X64V4xToken),
    #[cfg(all(feature = "simd", target_arch = "x86_64", target_feature = "sse2"))]
    Avx2(archmage::X64V3Token),
    #[cfg(all(feature = "simd", target_arch = "aarch64", target_endian = "little"))]
    Neon(archmage::NeonToken),
    #[cfg(all(feature = "simd", target_arch = "wasm32", target_feature = "simd128"))]
    Wasm128(archmage::Wasm128Token),
}

impl PivcoTier {
    fn detect() -> Self {
        #[cfg(all(feature = "avx512", target_arch = "x86_64", target_feature = "sse2"))]
        if let Some(tok) = archmage::X64V4xToken::summon() {
            return Self::Avx512(tok);
        }
        #[cfg(all(feature = "simd", target_arch = "x86_64", target_feature = "sse2"))]
        if let Some(tok) = archmage::X64V3Token::summon() {
            return Self::Avx2(tok);
        }
        #[cfg(all(feature = "simd", target_arch = "aarch64", target_endian = "little"))]
        if let Some(tok) = archmage::NeonToken::summon() {
            return Self::Neon(tok);
        }
        #[cfg(all(feature = "simd", target_arch = "wasm32", target_feature = "simd128"))]
        if let Some(tok) = archmage::Wasm128Token::summon() {
            return Self::Wasm128(tok);
        }
        Self::Scalar
    }

    #[inline(always)]
    fn exec(
        self,
        ops: &[Op],
        bufs: &mut ExecBufs<'_>,
        #[cfg(all(
            feature = "simd",
            any(
                all(target_arch = "x86_64", target_feature = "sse2"),
                all(target_arch = "aarch64", target_endian = "little"),
                all(target_arch = "wasm32", target_feature = "simd128")
            )
        ))]
        shuf: Option<&MergeShuf>,
    ) -> core::result::Result<(), usize> {
        match self {
            #[cfg(all(feature = "avx512", target_arch = "x86_64", target_feature = "sse2"))]
            Self::Avx512(tok) => super::simd_x86_avx512::exec_avx512(tok, ops, bufs),
            #[cfg(all(feature = "simd", target_arch = "x86_64", target_feature = "sse2"))]
            Self::Avx2(tok) => {
                super::simd_x86_avx2::exec_avx2(tok, ops, bufs, shuf.expect("shuf initialized"))
            }
            #[cfg(all(feature = "simd", target_arch = "aarch64", target_endian = "little"))]
            Self::Neon(tok) => {
                super::simd_neon::exec_neon(tok, ops, bufs, shuf.expect("shuf initialized"))
            }
            #[cfg(all(feature = "simd", target_arch = "wasm32", target_feature = "simd128"))]
            Self::Wasm128(tok) => {
                super::simd_wasm::exec_wasm(tok, ops, bufs, shuf.expect("shuf initialized"))
            }
            Self::Scalar => super::scalar::exec(ops, bufs),
        }
    }
}

/// Reusable standalone PivCo-Huffman block decoder (`1..=65,535` bytes per block).
///
/// Construction via [`Decoder::new`] allocates nothing. On first use, lazily allocates two
/// disjoint ping-pong scratch banks (`<= ~288 KiB` total, including any lazily generated
/// 8 KiB SIMD merge shuffle table) and reuses them across calls with zero steady-state allocations.
#[derive(Default)]
pub struct Decoder {
    buf0: Vec<u8>,
    buf1: Vec<u8>,
    ops: Vec<Op>,
    #[cfg(not(all(feature = "simd", target_arch = "wasm32", target_feature = "simd128")))]
    tier: Option<PivcoTier>,
    #[cfg(all(
        feature = "simd",
        any(
            all(target_arch = "x86_64", target_feature = "sse2"),
            all(target_arch = "aarch64", target_endian = "little"),
            all(target_arch = "wasm32", target_feature = "simd128")
        )
    ))]
    shuf: Vec<u8>,
}

impl core::fmt::Debug for Decoder {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("Decoder")
            .field("bank_capacity", &self.buf0.capacity())
            .finish_non_exhaustive()
    }
}

impl Decoder {
    /// Creates a new reusable PivCo decoder without allocating.
    #[inline]
    pub const fn new() -> Self {
        Self {
            buf0: Vec::new(),
            buf1: Vec::new(),
            ops: Vec::new(),
            #[cfg(not(all(
                feature = "simd",
                target_arch = "wasm32",
                target_feature = "simd128"
            )))]
            tier: None,
            #[cfg(all(
                feature = "simd",
                any(
                    all(target_arch = "x86_64", target_feature = "sse2"),
                    all(target_arch = "aarch64", target_endian = "little"),
                    all(target_arch = "wasm32", target_feature = "simd128")
                )
            ))]
            shuf: Vec::new(),
        }
    }

    /// Upper bound in bytes on retained internal scratch memory (~288 KiB max).
    #[inline]
    pub const fn working_memory_bound() -> usize {
        #[cfg(all(
            feature = "simd",
            any(
                all(target_arch = "x86_64", target_feature = "sse2"),
                all(target_arch = "aarch64", target_endian = "little"),
                all(target_arch = "wasm32", target_feature = "simd128")
            )
        ))]
        let shuf_bound = SHUF_BYTES + 64;
        #[cfg(not(all(
            feature = "simd",
            any(
                all(target_arch = "x86_64", target_feature = "sse2"),
                all(target_arch = "aarch64", target_endian = "little"),
                all(target_arch = "wasm32", target_feature = "simd128")
            )
        )))]
        let shuf_bound = 0;
        2 * (BANK_LEN + 64) + MAX_OPS * core::mem::size_of::<Op>() + shuf_bound
    }

    /// Approximate heap bytes currently retained by internal ping-pong scratch banks.
    #[inline]
    pub fn retained_bytes(&self) -> usize {
        #[cfg(all(
            feature = "simd",
            any(
                all(target_arch = "x86_64", target_feature = "sse2"),
                all(target_arch = "aarch64", target_endian = "little"),
                all(target_arch = "wasm32", target_feature = "simd128")
            )
        ))]
        let shuf_cap = self.shuf.capacity();
        #[cfg(not(all(
            feature = "simd",
            any(
                all(target_arch = "x86_64", target_feature = "sse2"),
                all(target_arch = "aarch64", target_endian = "little"),
                all(target_arch = "wasm32", target_feature = "simd128")
            )
        )))]
        let shuf_cap = 0;
        self.buf0
            .capacity()
            .saturating_add(self.buf1.capacity())
            .saturating_add(
                self.ops
                    .capacity()
                    .saturating_mul(core::mem::size_of::<Op>()),
            )
            .saturating_add(shuf_cap)
    }

    fn setup_for(&mut self, n: usize) -> CoreResult<usize> {
        let bank_len = (n + MAX_BLOCK_SIZE + ARENA_SLACK + 64).min(BANK_LEN);
        let need = bank_len + 64;
        if self.buf0.len() < need {
            self.buf0
                .try_reserve_exact(need - self.buf0.len())
                .map_err(|_| Error::AllocationFailed)?;
            self.buf0.resize(need, 0);
            self.buf1
                .try_reserve_exact(need - self.buf1.len())
                .map_err(|_| Error::AllocationFailed)?;
            self.buf1.resize(need, 0);
        }
        if self.ops.is_empty() {
            self.ops
                .try_reserve_exact(MAX_OPS)
                .map_err(|_| Error::AllocationFailed)?;
            self.ops.resize(MAX_OPS, Op::default());
        }
        Ok(bank_len)
    }

    /// Decodes a standalone PivCo PH block `src` using `table` into exact-sized `dst` (`1..=65,535` bytes).
    pub fn decode_into(
        &mut self,
        src: &[u8],
        dst: &mut [u8],
        table: &Table,
        pulse: Option<&dyn Pulse>,
    ) -> Result<()> {
        if let Some(p) = pulse {
            p.check().map_err(|r| at!(Error::Stopped(r)))?;
        }
        self.decode_raw(dst, src, table).map_err(|e| at!(e))
    }

    /// Fast crate-internal decode path used by MinLZ v1.1 SIMD block decoding.
    pub(crate) fn decode_raw(&mut self, dst: &mut [u8], src: &[u8], t: &Table) -> CoreResult<()> {
        let n = dst.len();
        if n == 0 || n > MAX_BLOCK_SIZE {
            return Err(Error::InvalidConfig("pivco block size must be 1..=65535"));
        }
        if !t.valid() {
            return Err(Error::InvalidConfig("pivco table is not initialized"));
        }
        let bank_len = self.setup_for(n)?;
        let mut pl = Planner {
            t,
            input: src,
            ops: &mut self.ops,
            nops: 0,
            pos: 0,
        };
        pl.node(0, n as u32, BANK_DST, 0, BANK_BUF0, 0)?;
        if pl.pos != src.len() {
            return Err(ERR_TRAILING);
        }
        let nops = pl.nops;
        let ops = &self.ops[..nops];
        let tier = {
            #[cfg(all(feature = "simd", target_arch = "wasm32", target_feature = "simd128"))]
            {
                PivcoTier::detect()
            }
            #[cfg(not(all(feature = "simd", target_arch = "wasm32", target_feature = "simd128")))]
            {
                *self.tier.get_or_insert_with(PivcoTier::detect)
            }
        };
        #[cfg(all(
            feature = "simd",
            any(
                all(target_arch = "x86_64", target_feature = "sse2"),
                all(target_arch = "aarch64", target_endian = "little"),
                all(target_arch = "wasm32", target_feature = "simd128")
            )
        ))]
        let shuf_ref: Option<&MergeShuf> = {
            let needs_shuf = {
                #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
                {
                    matches!(tier, PivcoTier::Avx2(_))
                }
                #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
                {
                    matches!(tier, PivcoTier::Neon(_))
                }
                #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
                {
                    matches!(tier, PivcoTier::Wasm128(_))
                }
            };
            if needs_shuf {
                let need_shuf = SHUF_BYTES + 64;
                if self.shuf.len() < need_shuf {
                    self.shuf
                        .try_reserve_exact(need_shuf - self.shuf.len())
                        .map_err(|_| Error::AllocationFailed)?;
                    self.shuf.resize(need_shuf, 0);
                    let off_s = self.shuf.as_ptr().align_offset(64).min(64);
                    let raw_arr: &mut [u8; SHUF_BYTES] = (&mut self.shuf
                        [off_s..off_s + SHUF_BYTES])
                        .try_into()
                        .unwrap();
                    let tab: &mut MergeShuf = bytemuck::cast_mut(raw_arr);
                    #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
                    super::simd_x86_avx2::init_merge_shuf(tab);
                    #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
                    super::simd_neon::init_merge_shuf(tab);
                    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
                    super::simd_wasm::init_merge_shuf(tab);
                }
                let off_s = self.shuf.as_ptr().align_offset(64).min(64);
                let raw_arr: &[u8; SHUF_BYTES] =
                    self.shuf[off_s..off_s + SHUF_BYTES].try_into().unwrap();
                Some(bytemuck::cast_ref(raw_arr))
            } else {
                None
            }
        };
        let off0 = self.buf0.as_ptr().align_offset(64).min(64);
        let off1 = self.buf1.as_ptr().align_offset(64).min(64);
        let mut bufs = ExecBufs {
            buf0: &mut self.buf0[off0..off0 + bank_len],
            buf1: &mut self.buf1[off1..off1 + bank_len],
            dst,
            input: src,
            r2s: &t.r2s,
        };
        #[cfg(all(
            feature = "simd",
            any(
                all(target_arch = "x86_64", target_feature = "sse2"),
                all(target_arch = "aarch64", target_endian = "little"),
                all(target_arch = "wasm32", target_feature = "simd128")
            )
        ))]
        let res = tier.exec(ops, &mut bufs, shuf_ref);
        #[cfg(not(all(
            feature = "simd",
            any(
                all(target_arch = "x86_64", target_feature = "sse2"),
                all(target_arch = "aarch64", target_endian = "little"),
                all(target_arch = "wasm32", target_feature = "simd128")
            )
        )))]
        let res = tier.exec(ops, &mut bufs);
        res.map_err(|_| ERR_MERGE)
    }
}

struct Planner<'a> {
    t: &'a Table,
    input: &'a [u8],
    ops: &'a mut [Op],
    nops: usize,
    pos: usize,
}

impl<'a> Planner<'a> {
    fn node(
        &mut self,
        rec: usize,
        k: u32,
        out_bank: u8,
        out_off: u32,
        tmp_bank: u8,
        tmp_off: u32,
    ) -> CoreResult<()> {
        if k == 0 {
            return Ok(());
        }
        let r = self.t.sched[rec];
        let kind = r.kind();
        match kind {
            KIND_FLAT => return self.flat(r, k, out_bank, out_off),
            KIND_BOTH => {
                let (b, bm) = self.bitmap(k)?;
                let (p, q) = (
                    self.t.r2s[usize::from(r.param)],
                    self.t.r2s[usize::from(r.param) + 1],
                );
                if p == q && ones(b) != 0 {
                    return Err(ERR_SINGLE);
                }
                *self.op()? = Op {
                    kind: OP_CC,
                    out_bank,
                    src_bank: 0,
                    p,
                    q,
                    k,
                    bm,
                    out: out_off,
                    ..Op::default()
                };
                return Ok(());
            }
            _ => {}
        }

        let kr = self.kr(k)?;
        let kl = k - kr;

        let (child_bank, scratch_bank, c_off, s_off) = if out_bank == BANK_DST {
            (BANK_BUF0, BANK_BUF1, 0u32, 0u32)
        } else {
            (tmp_bank, out_bank, tmp_off, out_off)
        };

        let (opk, p, l, rr) = if kind == KIND_LEAF_LEFT {
            self.node(rec + 1, kr, child_bank, c_off, scratch_bank, s_off)?;
            (OP_CV, self.t.r2s[usize::from(r.param)], 0, c_off)
        } else {
            let right_first = kr > kl;
            let (mut first, mut second, mut kf, mut ks) =
                (rec + usize::from(r.right), rec + 1, kr, kl);
            if !right_first {
                (first, second, kf, ks) = (second, first, kl, kr);
            }
            self.node(first, kf, child_bank, c_off, scratch_bank, s_off)?;
            self.node(second, ks, child_bank, c_off + kf, scratch_bank, s_off)?;
            let (l, rr) = if right_first {
                (c_off + kf, c_off)
            } else {
                (c_off, c_off + kf)
            };
            (OP_VV, 0, l, rr)
        };

        let (_, bm) = self.bitmap(k)?;
        *self.op()? = Op {
            kind: opk,
            out_bank,
            src_bank: child_bank,
            p,
            k,
            kr,
            bm,
            out: out_off,
            l,
            r: rr,
            ..Op::default()
        };
        Ok(())
    }

    fn kr(&mut self, k: u32) -> CoreResult<u32> {
        if self.input.len() - self.pos < 2 {
            return Err(ERR_TRUNCATED);
        }
        let kr = u32::from(load16(self.input, self.pos));
        self.pos += 2;
        if kr > k {
            return Err(ERR_SPLIT);
        }
        Ok(kr)
    }

    fn bitmap(&mut self, k: u32) -> CoreResult<(&'a [u8], u32)> {
        let nb = (k as usize).div_ceil(8);
        if self.input.len() - self.pos < nb {
            return Err(ERR_TRUNCATED);
        }
        let at_pos = self.pos;
        self.pos += nb;
        padding(self.input[self.pos - 1], k)?;
        Ok((&self.input[at_pos..self.pos], at_pos as u32))
    }

    fn flat(&mut self, r: Rec, k: u32, out_bank: u8, mut out_off: u32) -> CoreResult<()> {
        let d = u32::from(r.flat_depth());
        let tb = (k as usize * d as usize).div_ceil(8);
        if self.input.len() - self.pos < tb {
            return Err(ERR_TRUNCATED);
        }
        let mut bm = self.pos as u32;
        self.pos += tb;
        padding(self.input[self.pos - 1], k * d)?;
        if d == 8 {
            *self.op()? = Op {
                kind: OP_COPY,
                out_bank,
                d: 8,
                p: r.param,
                k,
                bm,
                out: out_off,
                ..Op::default()
            };
            return Ok(());
        }
        let (n512, n128) = vert_split(k as usize, r.flat_depth());
        let (n512, n128) = (n512 as u32, n128 as u32);
        if n512 != 0 {
            *self.op()? = Op {
                kind: OP_V512,
                out_bank,
                d: d as u8,
                p: r.param,
                k: n512,
                bm,
                out: out_off,
                ..Op::default()
            };
            bm += n512 * d / 8;
            out_off += n512;
        }
        if n128 != 0 {
            *self.op()? = Op {
                kind: OP_V128,
                out_bank,
                d: d as u8,
                p: r.param,
                k: n128,
                bm,
                out: out_off,
                ..Op::default()
            };
            bm += n128 * d / 8;
            out_off += n128;
        }
        let nat = k - n512 - n128;
        if nat != 0 {
            *self.op()? = Op {
                kind: OP_NAT,
                out_bank,
                d: d as u8,
                p: r.param,
                k: nat,
                bm,
                out: out_off,
                ..Op::default()
            };
        }
        Ok(())
    }

    fn op(&mut self) -> CoreResult<&mut Op> {
        let i = self.nops;
        if i >= self.ops.len() {
            return Err(ERR_GEOMETRY);
        }
        self.nops = i + 1;
        Ok(&mut self.ops[i])
    }
}

fn padding(last: u8, nbits: u32) -> CoreResult<()> {
    let rem = nbits & 7;
    if rem != 0 && (last >> rem) != 0 {
        return Err(ERR_PADDING);
    }
    Ok(())
}

fn ones(b: &[u8]) -> usize {
    b.iter().map(|&x| x.count_ones() as usize).sum()
}
