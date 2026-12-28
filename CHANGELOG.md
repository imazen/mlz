# Changelog

All notable changes to `mlz` are documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### QUEUED BREAKING CHANGES

*(None.)*

### Added

- **MinLZ v1.1 block codec (Pure safe-Rust, `no_std`, edition 2024, MSRV `1.89`, `Apache-2.0 AND MIT`):**
  - Full 2-way wire parity with `minio/minlz` `v1.3.3` across all compression levels (`-1` `SuperFast`, `0` `Uncompressed`, `1` `Fastest`, `2` `Balanced`, `3` `Smallest`, `4` `SuperFastSimd`, `5` `FastestSimd`, `6` `BalancedSimd`, `7` `SmallestSimd`, `8` `Ultra`, `9` `UltraSimd`) plus delta literals (`with_delta_literals`).
  - Concrete tree-shakeable decoders: zero-`alloc` `core`-only `ClassicDecoder` (~4.1 KiB WASM `wasm-opt -Oz`), dedicated `SimdBlockDecoder`, and unified `BlockDecoder`, plus reusable `BlockEncoder` with standard-wire `SimdOptions` (`SimdOptions::fast_decode()` preset, `with_op_cost_clamped`).
  - Reusable buffer/table APIs: `decode_reuse_vec` (on `BlockDecoder` and `SimdBlockDecoder`), `retained_bytes()`, epoch-based `BestTables` reuse, and persistent encode scratch.
  - Runtime-dispatched safe SIMD via `archmage` across AVX2, opt-in AVX-512 (`avx512` feature, including AVX-512 byte histogram), ARM64 NEON, and WASM128, with soft-float `x86_64` (`-sse2`) scalar fallback.
- **Framed `.mz` streaming (`stream` feature):**
  - `StreamEncoder`, `StreamDecoder`, `StreamWriter`, `StreamReader`, `StreamReadSeeker`, and `StreamIndex` (`0x40` and legacy `0x99` seek indexes).
  - Zero-copy stream decode with chunk-interleaved XXH3-64 hashing (`zenhash`) and CRC-32C verification, output alignment padding (`0xfe`), user skippable chunks (`0x80..=0xbf`), `skip`/`reset`/`ignore_stream_identifier`, and `std::thread::scope` multi-threaded stream encode/decode.
- **Standalone 16-/64-lane SIMD PivCo-Huffman (`mlz::pivco`):**
  - First-class order-0 entropy codec (`Table`, `Encoder`, `Decoder`, `Shaper`, `build_lengths`) with nibble header serialization, bounds-checked `Encoder::encode_into -> Result<usize>`, and opt-in AVX-512 histogram/decode.
- **Compression-bomb, DoS, and cancellation hardening:**
  - `Limits` (`new`, `stream_default`, `strict`, `unbounded`) enforcing `max_output_size`, `max_block_size`, `max_expansion_ratio`, and skippable/empty-stream budgets prior to allocating output or scratch.
  - Fallible allocations everywhere (`bytemuck::allocation` + `try_reserve`), traced errors (`whereat::At<Error>` on `alloc`, bare `Error` on `core`-only), `ResourceEstimate`, and cooperative cancellation (`enough::Stop` on `core`, `how_far::Pulse` on `alloc`).
- **Strictly separated opt-in extensions (off by default):**
  - `ext-transforms` (`core`-only, `no_alloc`): reversible 1D transforms (`bss2`/`4`/`8`, `byte_shuffle`, `zsplit_f32`/`bf16`/`f16`, `zigzag`, `delta`, `float_total_order`, `narrow`/`widen`, `block_transpose`) with 4-ISA SIMD (`AVX-512`/`AVX2`/`NEON`/`WASM128`).
  - `ext-rans-flat` (`FlatRans16`) and `ext-rans-simd` (`SimdRans16` including 1D multi-context coding).
  - `ext-envelope`: `ByteCodec` trait and self-describing `MLZX` frame encoder/decoder.
- **Public API snapshots & release hygiene:**
  - Committed `docs/public-api/mlz{.txt,.features.txt,.internal.txt}` via detached `apidoc/` runner (`just api-doc` / `just api-doc-check`) and `codecov.yml`.
