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

//! Strictly separated opt-in Imazen extensions (all default-OFF).
//!
//! Nothing in this module alters MinLZ v1.1/v1.2 wire compatibility:
//! - [`transforms`] (`ext-transforms`, `core`-only `no_alloc`): reversible 1D byte-plane &
//!   numeric transforms (`bss2`/`bss4`/`bss8`, `zsplit_f32`, `zsplit_bf16`, `zsplit_f16`,
//!   `zigzag`, `delta`, `float_total_order`, `narrow`/`widen`, `block_transpose`).
//! - [`rans`] (`ext-rans-flat`, `ext-rans-simd`): pure safe-Rust 4-stream `FlatRans16` and
//!   16-lane interleaved SIMD `SimdRans16` entropy coders.
//! - [`envelope`] (`ext-envelope`): composable `ByteCodec` trait and self-describing `MLZX`
//!   transform + codec framing.

#[cfg(feature = "ext-envelope")]
pub mod envelope;
#[cfg(any(feature = "ext-rans-flat", feature = "ext-rans-simd"))]
pub mod rans;
#[cfg(feature = "ext-transforms")]
pub mod transforms;
