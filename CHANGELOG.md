# Changelog

All notable changes to `mlz` are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- Initial Pure safe-Rust (`no_std`, edition 2024, MSRV `1.89`, `Apache-2.0 AND MIT`) implementation of **MinLZ specification v1.1**:
  - Full block encoder and decoder across all levels (`-1..=9`) plus delta literals (`SimdOptions`), verified for 2-way wire parity against `minio/minlz` `v1.3.3`.
  - Standalone 16-/64-lane SIMD pivoted-coding Huffman (`mlz::pivco`: `Table`, `Encoder`, `Decoder`, `Shaper`).
  - Wire-exact `.mz` framed streams (`mlz::stream`: CRC-32C, XXH3-64, seek index, `StreamReadSeeker`, padding, user chunks, and multi-threaded encode/decode).
  - Granular Cargo features including `core`-only zero-`alloc` `ClassicDecoder` and `ext-transforms`, plus opt-in `avx512`, `ext-rans-*`, and `ext-envelope`.
  - Compression-bomb & DoS hardening (`Limits`, structural pre-validation, fallible allocations, cooperative cancellation via `enough::Stop` / `how_far::Pulse`).
  - Reusable buffer/table APIs (`decode_reuse_vec`, `retained_bytes()`, epoch-based `BestTables` reuse).
