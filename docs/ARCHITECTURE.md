# `mlz` Architecture, Feature Matrix & Public API

`mlz` is a **Pure safe-Rust** (`no_std`, Rust edition 2024, MSRV `1.89`) implementation of **MinLZ specification v1.1** (all levels `-1..=9` + delta literals, framed `.mz` streams with seek/padding/user-chunks/concurrency, and standalone PivCo-Huffman) with granular Cargo feature gates, compression-bomb & DoS hardening, peak SIMD throughput across x86-64 / ARM64 / WASM128, and strictly separated opt-in Imazen extensions.

> **Specification roadmap:** `mlz` targets full parity with **MinLZ specification v1.1** (verified against `minio/minlz` `v1.3.3`). Future specification versions — including MinLZ v1.2 dictionaries — are planned once finalized; as of December 2026, the dictionary specification remains unreleased upstream and is still being revised.

---

## 1. Design Principles & Guarantees

1. **Pure safe-Rust:** `#![forbid(unsafe_code)]` across the entire crate. SIMD kernels use `archmage` (`#[attune]`/`attuned!`) without ever exposing `archmage` types or tokens in the public API. Zero `magetypes` dependency in core MinLZ/PivCo.
2. **Both `core`-only (`no_alloc`) AND full `alloc` (`whereat` + `how-far`) APIs — 100% additive:**
   - **Zero-`alloc` `core`-only layer** (works with `--no-default-features --features decode-classic` or `--features ext-transforms`, even on bare-metal `thumbv7em-none-eabihf` with no global allocator): `parse_block_header`, `decoded_block_len`, `ClassicDecoder`, and `ext::transforms::*` return `core::result::Result<T, Error>` and accept `Option<&dyn enough::Stop>`.
   - **Full `alloc` layer** (`alloc`, implied by `decode-pivco`, `decode-simd`, `encode-*`, `stream`, `ext-rans-*`, `ext-envelope`, `std`, `default`): `BlockDecoder`, `SimdBlockDecoder`, `pivco::*`, `BlockEncoder`, `StreamDecoder`, `StreamEncoder`, `ext::rans::*`, and `ext::envelope::*` return `core::result::Result<T, whereat::At<Error>>` (with `whereat::define_at_crate_info!()`) and accept `Option<&dyn how_far::Pulse>` (wrapping `enough::Stop` via `how_far::StopOnly`).
   - No Cargo feature ever changes an existing function's signature.
3. **Compression-bomb & DoS hardening:**
   - Mandatory/configurable `max_output_size` and optional `max_expansion_ratio` checked *before* allocating output or scratch.
   - Zero-allocation structural pre-validation of SIMD block headers and section records before sizing `lits.buf` — bounding literal scratch to the actual declared literal byte count (never blindly allocating 8 MiB from a 70-byte corrupt header).
   - Fallible allocations everywhere (`bytemuck::allocation::try_zeroed_{box,vec}` and `try_reserve_exact`), eliminating both OOM aborts and stack overflows on large tables.
   - Stream DoS limits: bounded `max_block_size` (`<= 8 MiB`), `max_skippable_bytes`, `max_skippable_chunks`, and `max_empty_streams` so adversarial padding/EOF floods cannot spin CPU indefinitely.
   - Cooperative cancellation checkpoints every `<= 20 ms` across Classic decode, SIMD decode, Stream decode, and every encoder level.
4. **Granular feature gates & tiny WASM codegen:**
   - Separate concrete decoders (`pivco::Decoder`, `SimdBlockDecoder`, `ClassicDecoder`) alongside unified `BlockDecoder` so feature unification cannot pin unused format arms in linked binaries.
   - Outlined `#[inline(never)]` per-level encoder runners behind thin `#[inline]` wrappers so fixed-level callers dead-code-eliminate unused levels under both LTO and non-LTO builds.
   - `avx512` and all `ext-*` Imazen extensions are **opt-in / off by default**.
5. **Strict wire separation:**
   - Standard MinLZ blocks start with `0x00`; MinLZ `.mz` streams start with `0xff 0x06 0x00 0x00 b"MinLz"`.
   - All `SimdOptions` tuning knobs (`shape_tables`, `small_chunks`, `literals_only`, `op_cost`, `tight_chunk_limit`, `no_overlap`, `split_cost`, `long_runs`) emit 100% standard MinLZ v1.1 wire blocks.
   - Imazen extensions live strictly under `mlz::ext::*` + `ext-*` features, with optional `b"MLZX"` extension framing (`0x4d...`) that standard MinLZ decoders reject immediately.

---

## 2. Granular Cargo Feature Matrix

Default features: `default = ["std", "decode", "encode", "stream", "simd"]`.

| Feature | Implies | Purpose |
| --- | --- | --- |
| `std` | `alloc` | Runtime x86-64 CPU detection, `std::io::{Read, Write}` stream adapters, `std::error::Error` |
| `alloc` | `bytemuck`, `whereat`, `how-far` | Heap scratch, `*_to_vec` helpers, `At<Error>` traces, `Pulse` progress |
| `decode-classic` | *(none — `core`-only!)* | `ClassicDecoder` (Literal + Classic LZ77, `0 B` runtime heap alloc) |
| `decode-pivco` | `alloc` | `pivco::Table` + `pivco::Decoder` (standalone PivCo PH blocks, `1..=65,535 B`) |
| `decode-simd` | `decode-pivco` | `SimdBlockDecoder` (MinLZ v1.1 SIMD + Literal blocks) |
| `decode` | `decode-classic`, `decode-simd` | Full MinLZ v1.1 block decode umbrella |
| `encode-pivco` | `alloc` | `pivco::Encoder`, `pivco::Shaper`, `pivco::build_lengths` |
| `encode-classic` | `alloc` | Classic encoders (`SuperFast` -1, `Uncompressed` 0, `Fastest` 1, `Balanced` 2, `Smallest` 3) |
| `encode-simd` | `encode-pivco` | SIMD encoders (`SuperFastSimd` 4, `FastestSimd` 5, `BalancedSimd` 6, `SmallestSimd` 7 + `SimdOptions` incl. `delta_literals`) |
| `encode-ultra` | `encode-simd` | Optimal binary-tree + DP encoders (`Ultra` 8 + `UltraSimd` 9) |
| `encode` | `encode-classic`, `encode-simd`, `encode-ultra` | Full MinLZ v1.1 + PivCo encode umbrella |
| `stream` | `alloc`, `zenhash` | Framed `.mz` streams (CRC-32C, chunk-interleaved XXH3-64, EOF, `0x40` Index, `StreamReadSeeker`, padding, user chunks, `std::thread::scope` concurrency) |
| `simd` | `archmage` | Safe SIMD kernels (AVX2 V3, NEON, WASM128); disable for scalar + zero proc-macros |
| `avx512` | `simd`, `archmage/avx512` | Opt-in AVX-512 V4x (`F/BW/VL/VBMI/VBMI2/VPOPCNTDQ`) + AVX-512 histogram |
| `ext-transforms` | *(none — `core`-only!)* | 1D reversible transforms (`bss2/4/8`, `zsplit_f32/bf16/f16`, `zigzag`, `delta`, `float_total_order`, `narrow`/`widen`) with 4-ISA SIMD (`AVX-512`/`AVX2`/`NEON`/`WASM128`) |
| `ext-rans-flat` | `alloc` | Ultra-small 4-stream order-0 byte rANS (`FlatRans16`) |
| `ext-rans-simd` | `alloc` | 16-lane interleaved SIMD rANS (order-0, 1D multi-context, core primitives) |
| `ext-rans` | `ext-rans-flat`, `ext-rans-simd` | Imazen rANS umbrella |
| `ext-envelope` | `alloc` | `ByteCodec` trait + self-describing `MLZX` extension frame |

---

## 3. Wire Architecture

```mermaid
flowchart TB
    subgraph Core["Standard Wire-Exact MinLZ v1.1"]
        Pivco["mlz::pivco\nStandalone PivCo PH blocks"]
        Block["mlz::block\nLiteral / Classic / SIMD blocks (0x00...)"]
        Stream["mlz::stream\nFramed .mz stream (0xff 'MinLz', CRC-32C, XXH3-64, EOF, 0x40 Index)"]
        Pivco --> Block
        Block --> Stream
    end

    subgraph Ext["Imazen Extensions (default-OFF ext-* features)"]
        Xform["mlz::ext::transforms\nzsplit_f32/bf16, bss2/4/8, zigzag, delta, total_order, narrow"]
        Rans["mlz::ext::rans\nFlatRans16 + 16-lane SimdRans16"]
        Env["mlz::ext::envelope\nByteCodec trait + MLZX frame (0x4d...)"]
        Xform --> Env
        Rans --> Env
        Pivco -.-> Env
        Block -.-> Env
    end
```

---

## 4. Source Layout

```text
src/
├── lib.rs                      # Crate docs, define_at_crate_info!(), feature-gated re-exports
├── error.rs                    # Error, Limits, BlockFormat, BlockHeader, ResourceEstimate
├── varint.rs                   # get_uvarint, put_uvarint, rvarint, OFF_TAB, LAYOUTS
├── pivco/                      # [decode-pivco / encode-pivco]
│   ├── mod.rs, table.rs, decode.rs, scalar.rs
│   ├── simd_x86_avx2.rs, simd_x86_avx512.rs, simd_neon.rs, simd_wasm.rs
│   └── huffman.rs, joint.rs, encode.rs, simd_x86_enc_avx2.rs, simd_x86_enc_avx512.rs, simd_neon_encode.rs
├── block/                      # [decode-classic / decode-simd / encode-*]
│   ├── mod.rs, classic.rs, simd_decode.rs
│   ├── simd_exec/{mod.rs, avx2.rs, avx512.rs, neon.rs, wasm.rs}
│   └── encode/{mod.rs, emit.rs, format.rs, hash.rs, load_store.rs, classic_l0.rs, classic_l1.rs, classic_l2.rs, classic_l3.rs, simd_encode.rs, parse_fast.rs, parse_block.rs, parse_better.rs, parse_best.rs, parse_ultra.rs}
├── stream/                     # [stream]
│   └── mod.rs, crc32c.rs, index.rs, io.rs, concurrent.rs
└── ext/                        # [ext-*]
    ├── mod.rs, envelope.rs
    ├── transforms/{mod.rs, simd.rs, simd_x86.rs, simd_neon.rs, simd_wasm.rs}
    └── rans/{mod.rs, flat.rs, simd.rs}
```

---

## 5. Measured WASM32 Codegen Sizes

Measured on `wasm32-unknown-unknown` `cdylib` (`opt-level = "z"`, `lto = "fat"`, `codegen-units = 1`, `panic = "abort"`, `strip = true`), post-processed with `wasm-opt -Oz`:

| Profile | `wasm-opt -Oz` | `brotli -q 11` |
| --- | ---: | ---: |
| `ext-transforms` (`core`-only) | 366 B | 241 B |
| `decode-classic` (`core`-only) | 4,055 B | 1,706 B |
| `--all-features` calling `ClassicDecoder` only | 4,138 B | 1,726 B |
| `ext-transforms,ext-rans-flat` | 3,862 B | 2,031 B |
| `decode-pivco` (scalar) | 12,866 B | 5,501 B |
| `decode-pivco,simd` (`+simd128`) | 32,697 B | 9,149 B |
| `decode-simd` (scalar) | 29,624 B | 12,011 B |
| `decode-simd,simd` (`+simd128`) | 62,936 B | 18,973 B |
| `--all-features` calling `SimdBlockDecoder` only | 63,123 B | 19,012 B |
| `decode,simd` (`BlockDecoder`, `+simd128`) | 67,098 B | 20,402 B |
| `decode,stream,simd` (`StreamDecoder`, `+simd128`) | 93,167 B | 33,729 B |

---

## 6. Licensing & Attribution

`mlz` is licensed under **`Apache-2.0 AND MIT`**: the crate is licensed under the **Apache License, Version 2.0** (`LICENSE-APACHE`), and the opt-in AVX-512 byte histogram kernel is licensed under the **MIT License** (`LICENSE-histogram`).
See `NOTICE` and `LICENSE-histogram` for required upstream attributions:
- MinLZ v1.1 block format and Pure safe-Rust translation derived from MinIO `minlz` / `minlz-rs` (Copyright 2026 MinIO Inc., Apache-2.0).
- PivCo-Huffman block format by Marcin Zukowski (Apache-2.0).
- AVX-512 byte histogram kernel derived from Harold Aptroot's AVX-512 histogram (Copyright 2026 Harold Aptroot, MIT License — `LICENSE-histogram`).
- Imazen Pure safe-Rust rewrite, `archmage` SIMD integration, DoS/compression-bomb hardening, stream framing, and `mlz::ext` extensions (Copyright 2026 Imazen, Apache-2.0).
