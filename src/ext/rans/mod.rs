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

//! Pure safe-Rust order-0 and 1D multi-context rANS entropy coders (Imazen extension).
//!
//! - [`FlatRans16`] (`ext-rans-flat`): ultra-compact 4-stream 12-bit-prob scalar rANS (~2.5 KiB
//!   WASM codegen).
//! - [`SimdRans16`] (`ext-rans-simd`): 16-lane interleaved SIMD rANS engine (AVX-512, AVX2,
//!   NEON, WASM128, and scalar) supporting both order-0 and 1D `N`-context (`1..=16`) coding.

#[cfg(feature = "ext-rans-flat")]
mod flat;
#[cfg(feature = "ext-rans-simd")]
mod simd;

#[cfg(feature = "ext-rans-flat")]
pub use flat::FlatRans16;
#[cfg(feature = "ext-rans-simd")]
pub use simd::{MAX_CONTEXTS, SimdRans16};
