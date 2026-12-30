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
// Modifications by Imazen: Pure safe-Rust (`#![forbid(unsafe_code)]`), fallible allocations via
// `bytemuck::allocation::try_zeroed_box`, outlined `#[inline(never)]` per-level runners for
// LTO dead-code elimination, granular `encode-classic`/`encode-simd`/`encode-ultra` gates.

//! MinLZ v1.1 block encoders (Classic + SIMD + Ultra).

#[cfg(feature = "encode-classic")]
mod classic_l0;
#[cfg(feature = "encode-classic")]
mod classic_l1;
#[cfg(feature = "encode-classic")]
mod classic_l2;
#[cfg(feature = "encode-classic")]
mod classic_l3;
#[cfg(any(feature = "encode-classic", feature = "encode-ultra"))]
mod emit;
mod format;
mod hash;
mod load_store;
#[cfg(feature = "encode-simd")]
mod parse_best;
#[cfg(feature = "encode-simd")]
mod parse_better;
#[cfg(feature = "encode-simd")]
mod parse_block;
#[cfg(feature = "encode-simd")]
mod parse_fast;
#[cfg(feature = "encode-ultra")]
mod parse_ultra;
#[cfg(feature = "encode-simd")]
mod simd_encode;

use alloc::boxed::Box;
use alloc::vec::Vec;
use how_far::Pulse;
use whereat::at;

use crate::error::{CoreResult, Error, MAX_BLOCK_SIZE, Result, max_encoded_block_len};

/// Compression level selecting Classic vs SIMD block encoding and speed/ratio trade-off.
///
/// Covers all upstream MinLZ v1.1 / Go `v1.3.3` compression levels (`-1..=9`). All variants are
/// always nameable regardless of which `encode-*` Cargo features are enabled so downstream crates
/// do not break under feature unification.
///
/// Use [`Level::is_enabled`] (including in a `const { assert!(Level::Ultra.is_enabled()); }`
/// compile-time check), [`Level::required_feature`], or [`BlockEncoder::try_new`] to verify at
/// compile or construction time that the Cargo feature required by a level is enabled rather than
/// discovering [`Error::UnsupportedFeature`] during encoding.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum Level {
    /// Classic MinLZ block, upstream `LevelSuperFast` (-1).
    ///
    /// **Requires feature:** `encode-classic` (included in `encode` and default features).
    SuperFast,
    /// Uncompressed literal block / `0x01` stream chunk, upstream `LevelUncompressed` (0).
    ///
    /// **Requires feature:** any encoder feature (`encode-classic` or `encode-simd`).
    Uncompressed,
    /// Classic MinLZ block, upstream `LevelFastest` (1).
    ///
    /// **Requires feature:** `encode-classic` (included in `encode` and default features).
    Fastest,
    /// Classic MinLZ block, upstream `LevelBalanced` (2).
    ///
    /// **Requires feature:** `encode-classic` (included in `encode` and default features).
    Balanced,
    /// Classic MinLZ block, upstream `LevelSmallest` (3).
    ///
    /// **Requires feature:** `encode-classic` (included in `encode` and default features).
    Smallest,
    /// SIMD MinLZ v1.1 block, upstream `LevelSuperFastSIMD` (4).
    ///
    /// **Requires feature:** `encode-simd` (included in `encode` and default features).
    SuperFastSimd,
    /// SIMD MinLZ v1.1 block, upstream `LevelFastestSIMD` (5).
    ///
    /// **Requires feature:** `encode-simd` (included in `encode` and default features).
    FastestSimd,
    /// SIMD MinLZ v1.1 block, upstream `LevelBalancedSIMD` (6).
    ///
    /// **Requires feature:** `encode-simd` (included in `encode` and default features).
    BalancedSimd,
    /// SIMD MinLZ v1.1 block, upstream `LevelSmallestSIMD` (7).
    ///
    /// **Requires feature:** `encode-simd` (included in `encode` and default features).
    SmallestSimd,
    /// Optimal binary-tree + DP Classic MinLZ block, upstream `LevelUltra` (8).
    ///
    /// **Requires feature:** `encode-ultra` (included in `encode` and default features).
    Ultra,
    /// Optimal binary-tree + DP SIMD MinLZ v1.1 block, upstream `LevelUltraSIMD` (9).
    ///
    /// **Requires feature:** `encode-ultra` (included in `encode` and default features).
    UltraSimd,
}

impl Default for Level {
    /// Defaults to [`Level::FastestSimd`] when `encode-simd` is enabled, or [`Level::Fastest`]
    /// in classic-only builds.
    #[inline]
    fn default() -> Self {
        #[cfg(feature = "encode-simd")]
        {
            Self::FastestSimd
        }
        #[cfg(not(feature = "encode-simd"))]
        {
            Self::Fastest
        }
    }
}

impl Level {
    /// Maps an upstream MinLZ numeric level (`-1..=9`) to [`Level`].
    #[inline]
    pub const fn from_numeric(level: i32) -> Option<Self> {
        match level {
            -1 => Some(Self::SuperFast),
            0 => Some(Self::Uncompressed),
            1 => Some(Self::Fastest),
            2 => Some(Self::Balanced),
            3 => Some(Self::Smallest),
            4 => Some(Self::SuperFastSimd),
            5 => Some(Self::FastestSimd),
            6 => Some(Self::BalancedSimd),
            7 => Some(Self::SmallestSimd),
            8 => Some(Self::Ultra),
            9 => Some(Self::UltraSimd),
            _ => None,
        }
    }

    /// Returns the upstream MinLZ numeric level (`-1..=9`).
    #[inline]
    pub const fn numeric(self) -> i32 {
        match self {
            Self::SuperFast => -1,
            Self::Uncompressed => 0,
            Self::Fastest => 1,
            Self::Balanced => 2,
            Self::Smallest => 3,
            Self::SuperFastSimd => 4,
            Self::FastestSimd => 5,
            Self::BalancedSimd => 6,
            Self::SmallestSimd => 7,
            Self::Ultra => 8,
            Self::UltraSimd => 9,
        }
    }

    /// Returns `true` if this level emits MinLZ v1.1 SIMD blocks.
    #[inline]
    pub const fn is_simd(self) -> bool {
        matches!(
            self,
            Self::SuperFastSimd
                | Self::FastestSimd
                | Self::BalancedSimd
                | Self::SmallestSimd
                | Self::UltraSimd
        )
    }

    /// Returns the Cargo feature name required to encode at this level, or `None` for
    /// [`Level::Uncompressed`] (available under any encoder feature).
    #[inline]
    pub const fn required_feature(self) -> Option<&'static str> {
        match self {
            Self::Uncompressed => None,
            Self::SuperFast | Self::Fastest | Self::Balanced | Self::Smallest => {
                Some("encode-classic")
            }
            Self::SuperFastSimd | Self::FastestSimd | Self::BalancedSimd | Self::SmallestSimd => {
                Some("encode-simd")
            }
            Self::Ultra | Self::UltraSimd => Some("encode-ultra"),
        }
    }

    /// Returns `true` if the Cargo feature required to encode at this level is enabled in the
    /// current build.
    ///
    /// Because this is a `const fn`, callers can enforce feature availability at **compile time**:
    ///
    /// ```
    /// # #[cfg(feature = "encode-ultra")]
    /// const { assert!(mlz::Level::Ultra.is_enabled(), "enable mlz/encode-ultra"); }
    /// ```
    #[inline]
    pub const fn is_enabled(self) -> bool {
        match self {
            Self::Uncompressed => true,
            Self::SuperFast | Self::Fastest | Self::Balanced | Self::Smallest => {
                cfg!(feature = "encode-classic")
            }
            Self::SuperFastSimd | Self::FastestSimd | Self::BalancedSimd | Self::SmallestSimd => {
                cfg!(feature = "encode-simd")
            }
            Self::Ultra | Self::UltraSimd => cfg!(feature = "encode-ultra"),
        }
    }

    #[inline]
    pub(crate) const fn check_enabled(self) -> CoreResult<()> {
        if self.is_enabled() {
            Ok(())
        } else {
            Err(Error::UnsupportedFeature(match self {
                Self::SuperFast | Self::Fastest | Self::Balanced | Self::Smallest => {
                    "enable `encode-classic` for Classic compression levels"
                }
                Self::SuperFastSimd
                | Self::FastestSimd
                | Self::BalancedSimd
                | Self::SmallestSimd => "enable `encode-simd` for SIMD compression levels",
                Self::Ultra => "enable `encode-ultra` for Level::Ultra",
                Self::UltraSimd => "enable `encode-ultra` for Level::UltraSimd",
                Self::Uncompressed => "unreachable",
            }))
        }
    }
}

/// Wire-exact tuning options for MinLZ v1.1 SIMD block encoding.
///
/// Every combination emits 100% standard MinLZ v1.1 SIMD blocks readable by any conforming decoder.
/// Default values match upstream `minio/minlz` byte-for-byte.
#[cfg(feature = "encode-simd")]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct SimdOptions {
    no_overlap: bool,
    split_cost: bool,
    long_runs: bool,
    shape_tables: bool,
    small_chunks: bool,
    literals_only: bool,
    delta_literals: bool,
    op_cost: u8,
    tight_chunk_limit: bool,
}

#[cfg(feature = "encode-simd")]
impl SimdOptions {
    /// Creates default upstream-parity SIMD encoding options.
    #[inline]
    pub const fn new() -> Self {
        Self {
            no_overlap: false,
            split_cost: false,
            long_runs: false,
            shape_tables: false,
            small_chunks: false,
            literals_only: false,
            delta_literals: false,
            op_cost: 0,
            tight_chunk_limit: false,
        }
    }

    /// Standard-wire fast-decode archive preset (`op_cost = 2`, `shape_tables`, `small_chunks`,
    /// `tight_chunk_limit`): trades a fraction of a percent of ratio on `SmallestSimd` /
    /// `UltraSimd` for substantially faster decoding while remaining 100% standard MinLZ v1.1.
    #[inline]
    pub const fn fast_decode() -> Self {
        Self {
            no_overlap: false,
            split_cost: false,
            long_runs: false,
            shape_tables: true,
            small_chunks: true,
            literals_only: false,
            delta_literals: false,
            op_cost: 2,
            tight_chunk_limit: true,
        }
    }

    /// Enables delta-encoded literals (`LevelSIMDDelta` flag) for `SuperFastSimd`,
    /// `FastestSimd`, and `BalancedSimd`. (`SmallestSimd` and `UltraSimd` choose delta literals
    /// automatically per chunk.)
    #[inline]
    pub const fn with_delta_literals(mut self, enable: bool) -> Self {
        self.delta_literals = enable;
        self
    }

    /// Reshapes PivCo code lengths (`PIVCO_EFFORT_FASTER_DECOMPRESS`) to trade `<= 1.5%` coded
    /// bits for `>= 10%` modeled PivCo decode-time reduction.
    #[inline]
    pub const fn with_shape_tables(mut self, enable: bool) -> Self {
        self.shape_tables = enable;
        self
    }

    /// Emits SIMD chunks of at most `16,384` ops instead of `32,768` for tighter L1/L2 locality.
    #[inline]
    pub const fn with_small_chunks(mut self, enable: bool) -> Self {
        self.small_chunks = enable;
        self
    }

    /// Emits pure PivCo-Huffman literals-only SIMD blocks with zero LZ77 operations.
    #[inline]
    pub const fn with_literals_only(mut self, enable: bool) -> Self {
        self.literals_only = enable;
        self
    }

    /// Sets the operation-cost penalty step `0..=4` (`0 / 4 / 8 / 16 / 32` bits) for
    /// [`Level::SmallestSimd`] and [`Level::UltraSimd`]. Step `2` typically trades `0.1–0.3%`
    /// size for `+25–40%` faster decoding.
    pub fn with_op_cost(mut self, step: u8) -> Result<Self> {
        if step > 4 {
            return Err(at!(Error::InvalidConfig("op_cost step must be in 0..=4")));
        }
        self.op_cost = step;
        Ok(self)
    }

    /// Const-friendly variant of [`Self::with_op_cost`] clamping `step` to `0..=4`.
    #[inline]
    pub const fn with_op_cost_clamped(mut self, step: u8) -> Self {
        self.op_cost = if step > 4 { 4 } else { step };
        self
    }

    /// Tightens the SIMD block header's `chunk_limit` field (`1024 << k`) to the smallest power
    /// of two covering the largest emitted chunk, reducing decoder scratch on small blocks at
    /// zero extra wire bytes.
    #[inline]
    pub const fn with_tight_chunk_limit(mut self, enable: bool) -> Self {
        self.tight_chunk_limit = enable;
        self
    }

    /// Enables non-overlapping match mode (`no_overlap`).
    #[inline]
    pub const fn with_no_overlap(mut self, enable: bool) -> Self {
        self.no_overlap = enable;
        self
    }

    /// Enables split-cost pricing in `SmallestSimd`.
    #[inline]
    pub const fn with_split_cost(mut self, enable: bool) -> Self {
        self.split_cost = enable;
        self
    }

    /// Extends short-offset runs longer than 64 bytes at multiples of the offset.
    #[inline]
    pub const fn with_long_runs(mut self, enable: bool) -> Self {
        self.long_runs = enable;
        self
    }

    #[inline]
    pub(crate) const fn knobs(self) -> simd_encode::Knobs {
        simd_encode::Knobs {
            no_overlap: self.no_overlap,
            split_cost: self.split_cost,
            long_runs: self.long_runs,
            shape_tables: self.shape_tables,
            small_chunks: self.small_chunks,
            literals_only: self.literals_only,
            op_cost: self.op_cost,
        }
    }

    #[inline]
    pub(crate) const fn tight_chunk_limit(self) -> bool {
        self.tight_chunk_limit
    }
}

/// Spare bytes the encoders get past `max_encoded_block_len`, matching upstream.
const ENCODE_SLACK: usize = 16;

/// Reusable hash tables shared by the classic and SIMD fast parser tiers.
pub(crate) struct Tables {
    pub(crate) u32_13: Box<[u32; 1 << 13]>,
    pub(crate) u32_15: Box<[u32; 1 << 15]>,
    #[cfg(feature = "encode-classic")]
    pub(crate) u16_10: Box<[u16; 1 << 10]>,
    #[cfg(feature = "encode-classic")]
    pub(crate) u16_12: Box<[u16; 1 << 12]>,
    pub(crate) u16_13: Box<[u16; 1 << 13]>,
    #[cfg(feature = "encode-simd")]
    pub(crate) u16_14: Box<[u16; 1 << 14]>,
}

impl Tables {
    fn new() -> CoreResult<Box<Self>> {
        let b = Box::new(Self {
            u32_13: alloc_zeroed_array()?,
            u32_15: alloc_zeroed_array()?,
            #[cfg(feature = "encode-classic")]
            u16_10: alloc_zeroed_array()?,
            #[cfg(feature = "encode-classic")]
            u16_12: alloc_zeroed_array()?,
            u16_13: alloc_zeroed_array()?,
            #[cfg(feature = "encode-simd")]
            u16_14: alloc_zeroed_array()?,
        });
        Ok(b)
    }
}

/// Fallibly allocates a zeroed boxed array directly on the heap via `bytemuck::allocation`.
pub(crate) fn alloc_zeroed_array<T: bytemuck::Zeroable, const N: usize>() -> CoreResult<Box<[T; N]>>
{
    bytemuck::allocation::try_zeroed_box::<[T; N]>().map_err(|_| Error::AllocationFailed)
}

/// Fallibly allocates a default-initialized boxed array on the heap (for non-Zeroable structs).
#[cfg(feature = "encode-simd")]
pub(crate) fn alloc_array<T: Clone + Default, const N: usize>() -> CoreResult<Box<[T; N]>> {
    let mut v = Vec::new();
    v.try_reserve_exact(N)
        .map_err(|_| Error::AllocationFailed)?;
    v.resize(N, T::default());
    v.into_boxed_slice()
        .try_into()
        .map_err(|_| Error::AllocationFailed)
}

/// Reusable hash tables for `Level::Balanced` (2) and `Level::BalancedSimd` (6), allocated lazily.
pub(crate) struct BalancedTables {
    pub(crate) u32_17: Box<[u32; 1 << 17]>,
    pub(crate) u32_14: Box<[u32; 1 << 14]>,
    pub(crate) u16_16: Box<[u16; 1 << 16]>,
}

impl BalancedTables {
    fn new() -> CoreResult<Box<Self>> {
        Ok(Box::new(Self {
            u32_17: alloc_zeroed_array()?,
            u32_14: alloc_zeroed_array()?,
            u16_16: alloc_zeroed_array()?,
        }))
    }
}

/// Reusable 2-slot hash tables for `Level::Smallest` (3) and `Level::SmallestSimd` (7), allocated lazily.
///
/// Uses a monotonic `u32` epoch offset (`next_base`) so stale entries from prior blocks decode
/// to `0` via `saturating_sub(base)` with zero per-block `memset`, clearing the 10 MiB tables
/// only once per ~4 GiB of cumulative input while preserving bit-exact Go `v1.3.3` output.
pub(crate) struct BestTables {
    pub(crate) l_table: Box<[u64; 1 << 20]>,
    pub(crate) s_table: Box<[u64; 1 << 18]>,
    next_base: u32,
}

impl BestTables {
    fn new() -> CoreResult<Box<Self>> {
        Ok(Box::new(Self {
            l_table: alloc_zeroed_array()?,
            s_table: alloc_zeroed_array()?,
            next_base: 1,
        }))
    }

    /// Returns the `base` epoch offset for a block of length `src_len`, resetting the tables
    /// only when the `u32` epoch would overflow (~every 4 GiB of input).
    #[inline]
    pub(crate) fn prepare(&mut self, src_len: usize) -> u32 {
        let stride = (src_len as u32).saturating_add(1);
        if self.next_base.checked_add(stride).is_none() {
            self.l_table.fill(0);
            self.s_table.fill(0);
            self.next_base = 1;
        }
        let base = self.next_base;
        self.next_base = base + stride;
        base
    }
}

/// Lazily-allocated encoder scratch tables shared across Classic, SIMD, and Ultra presets.
pub(crate) struct EncodePool {
    tables: Option<Box<Tables>>,
    balanced: Option<Box<BalancedTables>>,
    best: Option<Box<BestTables>>,
    #[cfg(feature = "encode-ultra")]
    ultra: Option<Box<parse_ultra::UltraParser>>,
}

impl EncodePool {
    const fn new() -> Self {
        Self {
            tables: None,
            balanced: None,
            best: None,
            #[cfg(feature = "encode-ultra")]
            ultra: None,
        }
    }

    pub(crate) fn tables(&mut self) -> CoreResult<&mut Tables> {
        if self.tables.is_none() {
            self.tables = Some(Tables::new()?);
        }
        Ok(self.tables.as_deref_mut().expect("tables allocated"))
    }

    pub(crate) fn balanced(&mut self) -> CoreResult<&mut BalancedTables> {
        if self.balanced.is_none() {
            self.balanced = Some(BalancedTables::new()?);
        }
        Ok(self.balanced.as_deref_mut().expect("balanced allocated"))
    }

    pub(crate) fn tables_and_balanced(&mut self) -> CoreResult<(&mut Tables, &mut BalancedTables)> {
        if self.tables.is_none() {
            self.tables = Some(Tables::new()?);
        }
        if self.balanced.is_none() {
            self.balanced = Some(BalancedTables::new()?);
        }
        Ok((
            self.tables.as_deref_mut().expect("tables allocated"),
            self.balanced.as_deref_mut().expect("balanced allocated"),
        ))
    }

    pub(crate) fn best(&mut self) -> CoreResult<&mut BestTables> {
        if self.best.is_none() {
            self.best = Some(BestTables::new()?);
        }
        Ok(self.best.as_deref_mut().expect("best allocated"))
    }

    #[cfg(feature = "encode-ultra")]
    pub(crate) fn ultra(&mut self) -> CoreResult<&mut parse_ultra::UltraParser> {
        if self.ultra.is_none() {
            self.ultra = Some(parse_ultra::UltraParser::new()?);
        }
        Ok(self.ultra.as_deref_mut().expect("ultra allocated"))
    }
}

/// Reusable MinLZ v1.1 block encoder retaining hash tables and SIMD scratch lazily across calls.
///
/// Construction via [`BlockEncoder::new`] allocates nothing.
pub struct BlockEncoder {
    level: Level,
    pool: EncodePool,
    #[cfg(feature = "encode-simd")]
    simd_scratch: Option<Box<simd_encode::Scratch>>,
    #[cfg(feature = "encode-simd")]
    simd_options: SimdOptions,
    out_scratch: Vec<u8>,
}

impl core::fmt::Debug for BlockEncoder {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("BlockEncoder")
            .field("level", &self.level)
            .finish_non_exhaustive()
    }
}

impl BlockEncoder {
    /// Creates a reusable block encoder configured for `level` without allocating.
    ///
    /// Note that `new` is infallible and defers checking whether `level`'s Cargo feature is
    /// enabled until encoding. Prefer [`BlockEncoder::try_new`] (or a compile-time
    /// `const { assert!(level.is_enabled()); }`) to catch missing `encode-*` features up front.
    #[inline]
    pub const fn new(level: Level) -> Self {
        Self {
            level,
            pool: EncodePool::new(),
            #[cfg(feature = "encode-simd")]
            simd_scratch: None,
            #[cfg(feature = "encode-simd")]
            simd_options: SimdOptions::new(),
            out_scratch: Vec::new(),
        }
    }

    /// Creates a reusable block encoder configured for `level` without allocating, returning
    /// [`Error::UnsupportedFeature`] immediately if `level`'s required Cargo feature is disabled.
    #[inline]
    pub fn try_new(level: Level) -> Result<Self> {
        level.check_enabled().map_err(|e| at!(e))?;
        Ok(Self::new(level))
    }

    /// Configures wire-exact SIMD encoding options ([`SimdOptions`]).
    #[cfg(feature = "encode-simd")]
    #[inline]
    pub const fn with_simd_options(mut self, options: SimdOptions) -> Self {
        self.simd_options = options;
        self
    }

    /// Updates the compression level while retaining already-allocated scratch.
    #[inline]
    pub fn set_level(&mut self, level: Level) {
        self.level = level;
    }

    /// Updates the compression level while retaining already-allocated scratch, returning
    /// [`Error::UnsupportedFeature`] immediately if `level`'s required Cargo feature is disabled.
    #[inline]
    pub fn try_set_level(&mut self, level: Level) -> Result<()> {
        level.check_enabled().map_err(|e| at!(e))?;
        self.level = level;
        Ok(())
    }

    /// Updates SIMD encoding options while retaining already-allocated scratch.
    #[cfg(feature = "encode-simd")]
    #[inline]
    pub fn set_simd_options(&mut self, options: SimdOptions) {
        self.simd_options = options;
    }

    /// Returns the currently configured compression [`Level`].
    #[inline]
    pub const fn level(&self) -> Level {
        self.level
    }

    /// Approximate heap bytes currently retained by lazily allocated encoder tables and scratch.
    #[inline]
    pub fn retained_bytes(&self) -> usize {
        let mut total = self.out_scratch.capacity();
        if self.pool.tables.is_some() {
            total = total.saturating_add(core::mem::size_of::<Tables>());
            total = total.saturating_add((1 << 13) * 4 + (1 << 15) * 4 + (1 << 13) * 2);
            #[cfg(feature = "encode-classic")]
            {
                total = total.saturating_add((1 << 10) * 2 + (1 << 12) * 2);
            }
            #[cfg(feature = "encode-simd")]
            {
                total = total.saturating_add((1 << 14) * 2);
            }
        }
        if self.pool.balanced.is_some() {
            total = total.saturating_add(
                core::mem::size_of::<BalancedTables>()
                    + (1 << 17) * 4
                    + (1 << 14) * 4
                    + (1 << 16) * 2,
            );
        }
        if self.pool.best.is_some() {
            total = total
                .saturating_add(core::mem::size_of::<BestTables>() + (1 << 20) * 8 + (1 << 18) * 8);
        }
        #[cfg(feature = "encode-simd")]
        if let Some(s) = self.simd_scratch.as_deref() {
            total = total.saturating_add(s.retained_bytes());
        }
        total
    }

    /// Appends one complete MinLZ v1.1 block (with leading `0x00` indicator) for `src` to `dst`.
    /// Returns the number of compressed bytes appended.
    #[inline]
    pub fn encode_append(
        &mut self,
        src: &[u8],
        dst: &mut Vec<u8>,
        pulse: Option<&dyn Pulse>,
    ) -> Result<usize> {
        let start = dst.len();
        self.encode_block_dispatch(dst, src, true, pulse)
            .map_err(|e| at!(e))?;
        Ok(dst.len() - start)
    }

    /// Compresses `src` into a newly allocated MinLZ v1.1 block `Vec<u8>`.
    #[inline]
    pub fn encode_to_vec(&mut self, src: &[u8], pulse: Option<&dyn Pulse>) -> Result<Vec<u8>> {
        let mut out = Vec::new();
        self.encode_append(src, &mut out, pulse)?;
        Ok(out)
    }

    /// Encodes `src` into a caller-provided slice `dst`, returning bytes written.
    ///
    /// Performs zero heap allocations once the encoder is warm (and zero intermediate copies
    /// when `dst.len() >= max_encoded_block_len(src.len()) + 16`).
    #[inline]
    pub fn encode_into(
        &mut self,
        src: &[u8],
        dst: &mut [u8],
        pulse: Option<&dyn Pulse>,
    ) -> Result<usize> {
        let max = max_encoded_block_len(src.len()).ok_or_else(|| {
            at!(Error::InputTooLarge {
                len: src.len(),
                max: MAX_BLOCK_SIZE,
            })
        })?;
        // Fast path for tiny inputs without needing any scratch buffer.
        if src.len() < format::MIN_NON_LITERAL_BLOCK_SIZE {
            if dst.len() < max {
                return Err(at!(Error::InsufficientSpace {
                    needed: max,
                    available: dst.len(),
                }));
            }
            if src.is_empty() {
                dst[0] = 0;
                return Ok(1);
            }
            dst[0] = 0;
            dst[1] = 0;
            dst[2..2 + src.len()].copy_from_slice(src);
            return Ok(2 + src.len());
        }
        // Direct zero-copy, zero-alloc path when `dst` has room for `1 + max + ENCODE_SLACK`.
        if dst.len() >= 1 + max + ENCODE_SLACK {
            if let Some(p) = pulse {
                p.check().map_err(|r| at!(Error::Stopped(r)))?;
            }
            dst[0] = 0;
            let n = self
                .run_level_body(&mut dst[1..1 + max + ENCODE_SLACK], src, pulse)
                .map_err(|e| at!(e))?;
            if n > 0 {
                return Ok(1 + n);
            }
            dst[1] = 0;
            dst[2..2 + src.len()].copy_from_slice(src);
            return Ok(2 + src.len());
        }
        // Tight caller buffer: reuse `self.out_scratch` at high-water len (0 steady-state allocs or memsets!).
        let need = max + ENCODE_SLACK;
        let mut work = core::mem::take(&mut self.out_scratch);
        if work.len() < need {
            if work.try_reserve_exact(need - work.len()).is_err() {
                self.out_scratch = work;
                return Err(at!(Error::AllocationFailed));
            }
            work.resize(need, 0);
        }
        let res = self.run_level_body(&mut work[..need], src, pulse);
        let written = match res {
            Ok(n) if n > 0 => {
                let total = 1 + n;
                if total > dst.len() {
                    self.out_scratch = work;
                    return Err(at!(Error::InsufficientSpace {
                        needed: total,
                        available: dst.len(),
                    }));
                }
                dst[0] = 0;
                dst[1..total].copy_from_slice(&work[..n]);
                total
            }
            Ok(_) => {
                let total = 2 + src.len();
                if total > dst.len() {
                    self.out_scratch = work;
                    return Err(at!(Error::InsufficientSpace {
                        needed: total,
                        available: dst.len(),
                    }));
                }
                dst[0] = 0;
                dst[1] = 0;
                dst[2..total].copy_from_slice(src);
                total
            }
            Err(e) => {
                self.out_scratch = work;
                return Err(at!(e));
            }
        };
        self.out_scratch = work;
        Ok(written)
    }

    /// Internal entry point for `.mz` stream encoding: encodes `src` WITHOUT the leading `0x00`
    /// indicator, returning `Ok(0)` if the block did not shrink (so the stream writer emits `0x01`).
    #[cfg(feature = "stream")]
    pub(crate) fn encode_stream_body(
        &mut self,
        dst: &mut Vec<u8>,
        src: &[u8],
        pulse: Option<&dyn Pulse>,
    ) -> CoreResult<usize> {
        if src.len() < format::MIN_NON_LITERAL_BLOCK_SIZE {
            return Ok(0);
        }
        let max = max_encoded_block_len(src.len()).ok_or(Error::InputTooLarge {
            len: src.len(),
            max: MAX_BLOCK_SIZE,
        })?;
        let need = max + ENCODE_SLACK;
        let mut work = core::mem::take(&mut self.out_scratch);
        if work.len() < need {
            if work.try_reserve_exact(need - work.len()).is_err() {
                self.out_scratch = work;
                return Err(Error::AllocationFailed);
            }
            work.resize(need, 0);
        }
        let res = self.run_level_body(&mut work[..need], src, pulse);
        match res {
            Ok(n) if n > 0 => {
                if dst.try_reserve(n).is_err() {
                    self.out_scratch = work;
                    return Err(Error::AllocationFailed);
                }
                dst.extend_from_slice(&work[..n]);
                self.out_scratch = work;
                Ok(n)
            }
            Ok(_) => {
                self.out_scratch = work;
                Ok(0)
            }
            Err(e) => {
                self.out_scratch = work;
                Err(e)
            }
        }
    }

    #[inline]
    fn encode_block_dispatch(
        &mut self,
        dst: &mut Vec<u8>,
        src: &[u8],
        with_indicator: bool,
        pulse: Option<&dyn Pulse>,
    ) -> CoreResult<()> {
        if let Some(p) = pulse {
            p.check()?;
        }
        let max = max_encoded_block_len(src.len()).ok_or(Error::InputTooLarge {
            len: src.len(),
            max: MAX_BLOCK_SIZE,
        })?;

        if src.len() < format::MIN_NON_LITERAL_BLOCK_SIZE {
            dst.try_reserve(2 + src.len())
                .map_err(|_| Error::AllocationFailed)?;
            encode_uncompressed(dst, src);
            return Ok(());
        }

        let need = max + ENCODE_SLACK;
        let mut work = core::mem::take(&mut self.out_scratch);
        if work.len() < need {
            if work.try_reserve_exact(need - work.len()).is_err() {
                self.out_scratch = work;
                return Err(Error::AllocationFailed);
            }
            work.resize(need, 0);
        }
        let res = self.run_level_body(&mut work[..need], src, pulse);
        match res {
            Ok(n) if n > 0 => {
                let extra = usize::from(with_indicator) + n;
                if dst.try_reserve(extra).is_err() {
                    self.out_scratch = work;
                    return Err(Error::AllocationFailed);
                }
                if with_indicator {
                    dst.push(0);
                }
                dst.extend_from_slice(&work[..n]);
                self.out_scratch = work;
                Ok(())
            }
            Ok(_) => {
                self.out_scratch = work;
                dst.try_reserve(2 + src.len())
                    .map_err(|_| Error::AllocationFailed)?;
                encode_uncompressed(dst, src);
                Ok(())
            }
            Err(e) => {
                self.out_scratch = work;
                Err(e)
            }
        }
    }

    /// Thin `#[inline]` dispatcher calling `#[inline(never)]` per-level runners so fixed-level
    /// callers dead-code-eliminate unused encoders cleanly under LTO and non-LTO release builds.
    #[inline]
    fn run_level_body(
        &mut self,
        dst: &mut [u8],
        src: &[u8],
        pulse: Option<&dyn Pulse>,
    ) -> CoreResult<usize> {
        let room = dst.len() - ENCODE_SLACK;
        match self.level {
            Level::Uncompressed => Ok(0),
            Level::SuperFast => {
                #[cfg(feature = "encode-classic")]
                {
                    run_classic_l0(&mut self.pool, &mut dst[..room], src, pulse)
                }
                #[cfg(not(feature = "encode-classic"))]
                {
                    let _ = (room, src, pulse);
                    Err(Error::UnsupportedFeature(
                        "enable `encode-classic` for Level::SuperFast",
                    ))
                }
            }
            Level::Fastest => {
                #[cfg(feature = "encode-classic")]
                {
                    run_classic_l1(&mut self.pool, &mut dst[..room], src, pulse)
                }
                #[cfg(not(feature = "encode-classic"))]
                {
                    let _ = (room, src, pulse);
                    Err(Error::UnsupportedFeature(
                        "enable `encode-classic` for Level::Fastest",
                    ))
                }
            }
            Level::Balanced => {
                #[cfg(feature = "encode-classic")]
                {
                    run_classic_l2(&mut self.pool, &mut dst[..room], src, pulse)
                }
                #[cfg(not(feature = "encode-classic"))]
                {
                    let _ = (room, src, pulse);
                    Err(Error::UnsupportedFeature(
                        "enable `encode-classic` for Level::Balanced",
                    ))
                }
            }
            Level::Smallest => {
                #[cfg(feature = "encode-classic")]
                {
                    run_classic_l3(&mut self.pool, &mut dst[..room], src, pulse)
                }
                #[cfg(not(feature = "encode-classic"))]
                {
                    let _ = (room, src, pulse);
                    Err(Error::UnsupportedFeature(
                        "enable `encode-classic` for Level::Smallest",
                    ))
                }
            }
            Level::SuperFastSimd => {
                #[cfg(feature = "encode-simd")]
                {
                    run_simd_super_fast(
                        &mut self.pool,
                        &mut self.simd_scratch,
                        self.simd_options,
                        &mut dst[..room],
                        src,
                        pulse,
                    )
                }
                #[cfg(not(feature = "encode-simd"))]
                {
                    let _ = (room, src, pulse);
                    Err(Error::UnsupportedFeature(
                        "enable `encode-simd` for Level::SuperFastSimd",
                    ))
                }
            }
            Level::FastestSimd => {
                #[cfg(feature = "encode-simd")]
                {
                    run_simd_fastest(
                        &mut self.pool,
                        &mut self.simd_scratch,
                        self.simd_options,
                        &mut dst[..room],
                        src,
                        pulse,
                    )
                }
                #[cfg(not(feature = "encode-simd"))]
                {
                    let _ = (room, src, pulse);
                    Err(Error::UnsupportedFeature(
                        "enable `encode-simd` for Level::FastestSimd",
                    ))
                }
            }
            Level::BalancedSimd => {
                #[cfg(feature = "encode-simd")]
                {
                    run_simd_balanced(
                        &mut self.pool,
                        &mut self.simd_scratch,
                        self.simd_options,
                        &mut dst[..room],
                        src,
                        pulse,
                    )
                }
                #[cfg(not(feature = "encode-simd"))]
                {
                    let _ = (room, src, pulse);
                    Err(Error::UnsupportedFeature(
                        "enable `encode-simd` for Level::BalancedSimd",
                    ))
                }
            }
            Level::SmallestSimd => {
                #[cfg(feature = "encode-simd")]
                {
                    run_simd_smallest(
                        &mut self.pool,
                        &mut self.simd_scratch,
                        self.simd_options,
                        &mut dst[..room],
                        src,
                        pulse,
                    )
                }
                #[cfg(not(feature = "encode-simd"))]
                {
                    let _ = (room, src, pulse);
                    Err(Error::UnsupportedFeature(
                        "enable `encode-simd` for Level::SmallestSimd",
                    ))
                }
            }
            Level::Ultra => {
                #[cfg(feature = "encode-ultra")]
                {
                    run_classic_ultra(&mut self.pool, &mut dst[..room], src, pulse)
                }
                #[cfg(not(feature = "encode-ultra"))]
                {
                    let _ = (room, src, pulse);
                    Err(Error::UnsupportedFeature(
                        "enable `encode-ultra` for Level::Ultra",
                    ))
                }
            }
            Level::UltraSimd => {
                #[cfg(feature = "encode-ultra")]
                {
                    run_simd_ultra(
                        &mut self.pool,
                        &mut self.simd_scratch,
                        self.simd_options,
                        &mut dst[..room],
                        src,
                        pulse,
                    )
                }
                #[cfg(not(feature = "encode-ultra"))]
                {
                    let _ = (room, src, pulse);
                    Err(Error::UnsupportedFeature(
                        "enable `encode-ultra` for Level::UltraSimd",
                    ))
                }
            }
        }
    }
}

#[cfg(feature = "encode-simd")]
fn ensure_simd_scratch(
    slot: &mut Option<Box<simd_encode::Scratch>>,
) -> CoreResult<&mut simd_encode::Scratch> {
    if slot.is_none() {
        *slot = Some(simd_encode::Scratch::new()?);
    }
    Ok(slot.as_deref_mut().expect("scratch just allocated"))
}

#[cfg(feature = "encode-classic")]
#[inline(never)]
fn run_classic_l0(
    pool: &mut EncodePool,
    dst: &mut [u8],
    src: &[u8],
    pulse: Option<&dyn Pulse>,
) -> CoreResult<usize> {
    let tables = pool.tables()?;
    let room = dst.len();
    let h = format::put_uvarint_at(dst, src.len() as u64);
    let n = match pulse {
        Some(p) => classic_l0::encode_block::<_, true>(
            &mut dst[h..],
            src,
            &mut tables.u32_13,
            &mut tables.u16_12,
            &mut || p.check().map_err(Error::Stopped),
        )?,
        None => classic_l0::encode_block::<_, false>(
            &mut dst[h..],
            src,
            &mut tables.u32_13,
            &mut tables.u16_12,
            &mut || Ok(()),
        )?,
    };
    Ok(if n > 0 && h + n <= room { h + n } else { 0 })
}

#[cfg(feature = "encode-classic")]
#[inline(never)]
fn run_classic_l1(
    pool: &mut EncodePool,
    dst: &mut [u8],
    src: &[u8],
    pulse: Option<&dyn Pulse>,
) -> CoreResult<usize> {
    let tables = pool.tables()?;
    let room = dst.len();
    let h = format::put_uvarint_at(dst, src.len() as u64);
    let n = match pulse {
        Some(p) => classic_l1::encode_block::<_, true>(
            &mut dst[h..],
            src,
            &mut tables.u32_15,
            &mut tables.u16_10,
            &mut tables.u16_13,
            &mut || p.check().map_err(Error::Stopped),
        )?,
        None => classic_l1::encode_block::<_, false>(
            &mut dst[h..],
            src,
            &mut tables.u32_15,
            &mut tables.u16_10,
            &mut tables.u16_13,
            &mut || Ok(()),
        )?,
    };
    Ok(if n > 0 && h + n <= room { h + n } else { 0 })
}

#[cfg(feature = "encode-classic")]
#[inline(never)]
fn run_classic_l2(
    pool: &mut EncodePool,
    dst: &mut [u8],
    src: &[u8],
    pulse: Option<&dyn Pulse>,
) -> CoreResult<usize> {
    let room = dst.len();
    let h = format::put_uvarint_at(dst, src.len() as u64);
    let n = if src.len() <= 64 << 10 {
        let (tables, balanced) = pool.tables_and_balanced()?;
        classic_l2::encode_block_64k(&mut dst[h..], src, balanced, &mut tables.u16_12)
    } else {
        let balanced = pool.balanced()?;
        match pulse {
            Some(p) => {
                classic_l2::encode_block_big::<_, true>(&mut dst[h..], src, balanced, &mut || {
                    p.check().map_err(Error::Stopped)
                })?
            }
            None => {
                classic_l2::encode_block_big::<_, false>(&mut dst[h..], src, balanced, &mut || {
                    Ok(())
                })?
            }
        }
    };
    Ok(if n > 0 && h + n <= room { h + n } else { 0 })
}

#[cfg(feature = "encode-classic")]
#[inline(never)]
fn run_classic_l3(
    pool: &mut EncodePool,
    dst: &mut [u8],
    src: &[u8],
    pulse: Option<&dyn Pulse>,
) -> CoreResult<usize> {
    let best = pool.best()?;
    let room = dst.len();
    let h = format::put_uvarint_at(dst, src.len() as u64);
    let n = match pulse {
        Some(p) => classic_l3::encode_block::<_, true>(&mut dst[h..], src, best, &mut || {
            p.check().map_err(Error::Stopped)
        })?,
        None => classic_l3::encode_block::<_, false>(&mut dst[h..], src, best, &mut || Ok(()))?,
    };
    Ok(if n > 0 && h + n <= room { h + n } else { 0 })
}

#[cfg(feature = "encode-ultra")]
#[inline(never)]
fn run_classic_ultra(
    pool: &mut EncodePool,
    dst: &mut [u8],
    src: &[u8],
    pulse: Option<&dyn Pulse>,
) -> CoreResult<usize> {
    let ultra = pool.ultra()?;
    let room = dst.len();
    let h = format::put_uvarint_at(dst, src.len() as u64);
    let n = match pulse {
        Some(p) => ultra.encode_classic::<_, true>(&mut dst[h..], src, &mut || {
            p.check().map_err(Error::Stopped)
        })?,
        None => ultra.encode_classic::<_, false>(&mut dst[h..], src, &mut || Ok(()))?,
    };
    Ok(if n > 0 && h + n <= room { h + n } else { 0 })
}

#[cfg(feature = "encode-simd")]
#[inline(always)]
fn run_simd_level(
    pool: &mut EncodePool,
    scratch_slot: &mut Option<Box<simd_encode::Scratch>>,
    options: SimdOptions,
    level: i32,
    dst: &mut [u8],
    src: &[u8],
    pulse: Option<&dyn Pulse>,
) -> CoreResult<usize> {
    let scratch = ensure_simd_scratch(scratch_slot)?;
    let knobs = options.knobs();
    let tight = options.tight_chunk_limit();
    let level = if options.delta_literals {
        level | simd_encode::LEVEL_DELTA
    } else {
        level
    };
    match (pulse, tight) {
        (Some(p), false) => simd_encode::encode_block_simd_knobs::<_, true, false>(
            dst,
            src,
            level,
            knobs,
            scratch,
            pool,
            &mut || p.check().map_err(Error::Stopped),
        ),
        (Some(p), true) => simd_encode::encode_block_simd_knobs::<_, true, true>(
            dst,
            src,
            level,
            knobs,
            scratch,
            pool,
            &mut || p.check().map_err(Error::Stopped),
        ),
        (None, false) => simd_encode::encode_block_simd_knobs::<_, false, false>(
            dst,
            src,
            level,
            knobs,
            scratch,
            pool,
            &mut || Ok(()),
        ),
        (None, true) => simd_encode::encode_block_simd_knobs::<_, false, true>(
            dst,
            src,
            level,
            knobs,
            scratch,
            pool,
            &mut || Ok(()),
        ),
    }
}

#[cfg(feature = "encode-simd")]
#[inline(never)]
fn run_simd_super_fast(
    pool: &mut EncodePool,
    scratch: &mut Option<Box<simd_encode::Scratch>>,
    options: SimdOptions,
    dst: &mut [u8],
    src: &[u8],
    pulse: Option<&dyn Pulse>,
) -> CoreResult<usize> {
    run_simd_level(
        pool,
        scratch,
        options,
        simd_encode::LEVEL_SUPER_FAST,
        dst,
        src,
        pulse,
    )
}

#[cfg(feature = "encode-simd")]
#[inline(never)]
fn run_simd_fastest(
    pool: &mut EncodePool,
    scratch: &mut Option<Box<simd_encode::Scratch>>,
    options: SimdOptions,
    dst: &mut [u8],
    src: &[u8],
    pulse: Option<&dyn Pulse>,
) -> CoreResult<usize> {
    run_simd_level(
        pool,
        scratch,
        options,
        simd_encode::LEVEL_FASTEST,
        dst,
        src,
        pulse,
    )
}

#[cfg(feature = "encode-simd")]
#[inline(never)]
fn run_simd_balanced(
    pool: &mut EncodePool,
    scratch: &mut Option<Box<simd_encode::Scratch>>,
    options: SimdOptions,
    dst: &mut [u8],
    src: &[u8],
    pulse: Option<&dyn Pulse>,
) -> CoreResult<usize> {
    run_simd_level(
        pool,
        scratch,
        options,
        simd_encode::LEVEL_BALANCED,
        dst,
        src,
        pulse,
    )
}

#[cfg(feature = "encode-simd")]
#[inline(never)]
fn run_simd_smallest(
    pool: &mut EncodePool,
    scratch: &mut Option<Box<simd_encode::Scratch>>,
    options: SimdOptions,
    dst: &mut [u8],
    src: &[u8],
    pulse: Option<&dyn Pulse>,
) -> CoreResult<usize> {
    run_simd_level(
        pool,
        scratch,
        options,
        simd_encode::LEVEL_SMALLEST,
        dst,
        src,
        pulse,
    )
}

#[cfg(feature = "encode-ultra")]
#[inline(never)]
fn run_simd_ultra(
    pool: &mut EncodePool,
    scratch: &mut Option<Box<simd_encode::Scratch>>,
    options: SimdOptions,
    dst: &mut [u8],
    src: &[u8],
    pulse: Option<&dyn Pulse>,
) -> CoreResult<usize> {
    run_simd_level(
        pool,
        scratch,
        options,
        simd_encode::LEVEL_ULTRA,
        dst,
        src,
        pulse,
    )
}

fn encode_uncompressed(dst: &mut Vec<u8>, src: &[u8]) {
    if src.is_empty() {
        dst.push(0);
        return;
    }
    dst.push(0);
    dst.push(0);
    dst.extend_from_slice(src);
}
