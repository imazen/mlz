# `mlz` Architecture, Feature Matrix & Public API

`mlz` is a **Pure safe-Rust** (`no_std`, Rust edition 2024, MSRV `1.89`) implementation of **MinLZ specification v1.1** (all levels `-1..=9` + delta literals, framed `.mz` streams with seek/padding/user-chunks/concurrency, and standalone PivCo-Huffman) with granular Cargo feature gates, compression-bomb & DoS hardening, peak SIMD throughput across x86-64 / ARM64 / WASM128, and strictly separated opt-in Imazen extensions.

> **Specification roadmap:** `mlz` targets full parity with **MinLZ specification v1.1** (verified against `minio/minlz` `v1.3.3`). Future specification versions — including MinLZ v1.2 dictionaries — are planned once finalized; as of December 2026, the dictionary specification remains unreleased upstream and is still being revised.

---

## 1. Design Principles & Guarantees

1. **Pure safe-Rust:** `#![forbid(unsafe_code)]` across the entire crate. SIMD kernels use `archmage` (`#[attune]`/`attuned!`) without ever exposing `archmage` types or tokens in the public API. Zero `magetypes` dependency in core MinLZ/PivCo.
2. **Both `core`-only (`no_alloc`) AND full `alloc` (`whereat` + `how-far`) APIs — 100% additive:**
   - **Zero-`alloc` `core`-only layer** (works with `--no-default-features --features decode-classic`, `--features ext-transforms`, or `--features ext-rans-decode`, even on bare-metal `thumbv7em-none-eabihf` with no global allocator): `parse_block_header`, `decoded_block_len`, `ClassicDecoder`, `ext::transforms::*`, and `ext::rans::{parse_header, decode_chunk_into, Decoder}` return `core::result::Result<T, Error>` and accept `Option<&dyn enough::Stop>`.
   - **Full `alloc` layer** (`alloc`, implied by `decode-pivco`, `decode-simd`, `encode-*`, `ext-rans-encode`, `stream`, `std`, `default`): `BlockDecoder`, `SimdBlockDecoder`, `pivco::*`, `BlockEncoder`, `StreamDecoder`, `StreamEncoder`, and `ext::rans::{Encoder, compress, decompress, Decoder::decode_to_vec}` return `core::result::Result<T, whereat::At<Error>>` (with `whereat::define_at_crate_info!()`) and accept `Option<&dyn how_far::Pulse>` (wrapping `enough::Stop` via `how_far::StopOnly`). Because `Error: Copy`, crates with their own error enum can bridge both layers with `.map_err(map_err)` (`CoreResult`) and `.map_err(|e| map_err(*e.error()))` (`Result`).
   - No Cargo feature ever changes an existing function's signature. `Level` is `#[non_exhaustive]` with `#[cfg]`-gated variants (`encode-classic`, `encode-simd`, `encode-ultra`), so missing encoder features fail at compile time while staying 100% additive under workspace feature unification.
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
   - Imazen extensions live strictly under `mlz::ext::*` + default-OFF `ext-*` features (`ext-transforms` stateless 1D transforms, and `ext-rans-*` standalone 4-way 12-bit order-0 byte rANS entropy codec with its own versioned `[b'R', 0x01]` framing and raw chunk API).

---

## 2. Granular Cargo Feature Matrix

Default features: `default = ["std", "decode", "encode", "stream", "simd"]`.

| Feature | Implies | Purpose |
| --- | --- | --- |
| `std` | `alloc` | Runtime x86-64 CPU detection, `std::io::{Read, Write}` stream adapters, `std::error::Error` |
| `alloc` | `bytemuck`, `whereat`, `how-far` | Heap scratch, `*_to_vec` helpers, `At<Error>` traces, `Pulse` progress |
| `decode-classic` | *(none — `core`-only!)* | `ClassicDecoder` (Literal + Classic LZ77, `0 B` runtime heap alloc) |
| `decode-pivco` | `alloc` | `pivco::Table`, `pivco::Decoder` (standalone PH blocks, `1..=65,535 B`), and `pivco::FramedDecoder` (`[b'P', 0x01]` multi-chunk framing) |
| `decode-simd` | `decode-pivco` | `SimdBlockDecoder` (MinLZ v1.1 SIMD + Literal blocks) |
| `decode` | `decode-classic`, `decode-simd` | Full MinLZ v1.1 block decode umbrella |
| `encode-pivco` | `alloc` | `pivco::Encoder`, `pivco::Shaper`, `pivco::build_lengths`, and `pivco::FramedEncoder` |
| `encode-classic` | `alloc` | Classic encoders (`SuperFast` -1, `Uncompressed` 0, `Fastest` 1, `Balanced` 2, `Smallest` 3) |
| `encode-simd` | `encode-pivco` | SIMD encoders (`SuperFastSimd` 4, `FastestSimd` 5, `BalancedSimd` 6, `SmallestSimd` 7 + `SimdOptions` incl. `delta_literals`) |
| `encode-ultra` | `encode-simd` | Optimal binary-tree + DP encoders (`Ultra` 8 + `UltraSimd` 9) |
| `encode` | `encode-classic`, `encode-simd`, `encode-ultra` | Full MinLZ v1.1 + PivCo encode umbrella |
| `stream` | `alloc`, `zenhash` | Framed `.mz` streams (CRC-32C, chunk-interleaved XXH3-64, EOF, `0x40` Index, `StreamReadSeeker`, padding, user chunks, `std::thread::scope` concurrency) |
| `simd` | `archmage` | Safe SIMD kernels (AVX2 V3, NEON, WASM128); disable for scalar + zero proc-macros |
| `avx512` | `simd`, `archmage/avx512` | Opt-in AVX-512 V4x (`F/BW/VL/VBMI/VBMI2/VPOPCNTDQ`) + AVX-512 histogram |
| `ext-transforms` | *(none — `core`-only!)* | 1D reversible transforms (`bss2/4/8` contiguous & `*_planes`, `zsplit_f32/bf16/f16`, `zigzag`, `delta`, `float_total_order`, `narrow`/`widen` `u8`/`u16`/`u32`/`u64`) with 4-ISA SIMD (`AVX-512`/`AVX2`/`NEON`/`WASM128`) |
| `ext-rans-decode` | *(none — `core`-only!)* | 4-way 12-bit order-0 byte rANS decoder (`decode_chunk_into`, `parse_header`, `Decoder`, `0 B` heap alloc; additive `decode_to_vec` / `decompress` when `alloc` is enabled) |
| `ext-rans-encode` | `alloc` | Reusable 4-way 12-bit order-0 byte rANS encoder (`Config`, `Encoder`, `compress`, deterministic pure-integer normalization) |
| `ext-rans` | `ext-rans-decode`, `ext-rans-encode` | Convenience umbrella for both `mlz::ext::rans` decode and encode |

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
        Xform["mlz::ext::transforms\nzsplit_f32/bf16/f16, bss2/4/8, zigzag, delta, total_order, narrow/widen"]
        Rans["mlz::ext::rans\n4-way 12-bit order-0 byte rANS (raw chunks & 'R'+0x01 framing)"]
        Xform -.-> Block
        Xform -.-> Pivco
        Xform -.-> Rans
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
│   ├── mod.rs, table.rs, decode.rs, framed.rs, scalar.rs
│   ├── simd_x86_avx2.rs, simd_x86_avx512.rs, simd_neon.rs, simd_wasm.rs
│   └── huffman.rs, joint.rs, encode.rs, simd_x86_enc_avx2.rs, simd_x86_enc_avx512.rs, simd_neon_encode.rs
├── block/                      # [decode-classic / decode-simd / encode-*]
│   ├── mod.rs, classic.rs, simd_decode.rs
│   ├── simd_exec/{mod.rs, avx2.rs, avx512.rs, neon.rs, wasm.rs}
│   └── encode/{mod.rs, emit.rs, format.rs, hash.rs, load_store.rs, classic_l0.rs, classic_l1.rs, classic_l2.rs, classic_l3.rs, simd_encode.rs, parse_fast.rs, parse_block.rs, parse_better.rs, parse_best.rs, parse_ultra.rs}
├── stream/                     # [stream]
│   └── mod.rs, crc32c.rs, index.rs, io.rs, concurrent.rs
└── ext/                        # [ext-*]
    ├── mod.rs
    ├── rans/{mod.rs, decode.rs, encode.rs}
    └── transforms/{mod.rs, simd.rs, simd_x86.rs, simd_neon.rs, simd_wasm.rs}
```

---

## 5. Measured WASM32 & x86-64 Linked Codegen Sizes

Measured as linked consumer binary delta above an empty harness (`opt-level = "z"`, `lto = "fat"`, `codegen-units = 1`, `panic = "abort"`, custom WASM sections stripped, `brotli -q 11`, no `wasm-opt`; `x86_64` measured with `opt-level = 3`, `lto = "fat"`). Every profile includes `zjoin_f32` alongside the listed decoder:

| Profile (paired with `zjoin_f32`) | WASM32 Raw Delta | WASM32 `br -q 11` Delta | x86-64 `.text` Delta | x86-64 `.rodata` Delta |
| --- | ---: | ---: | ---: | ---: |
| `ext::rans::decode_chunk_into` (scalar) | +5,167 B | +1,650 B | — | — |
| `ext::rans::decode_chunk_into` (`+simd128` / AVX2) | +5,840 B | +2,103 B | +3,840 B | +216 B |
| `ext::rans::Decoder` framed (scalar) | +7,080 B | +2,466 B | — | — |
| `ext::rans::Decoder` framed (`+simd128` / AVX2) | +7,681 B | +2,802 B | +5,584 B | +312 B |
| `ClassicDecoder` (`decode-classic`, scalar) | +13,608 B | +4,189 B | +5,952 B | +368 B |
| `ClassicDecoder` (`+simd128`) | +13,541 B | +4,184 B | — | — |
| `pivco::Decoder` (scalar) | +20,931 B | +7,683 B | +17,376 B | +688 B |
| `pivco::Decoder` (`simd`: `+simd128` / AVX2) | +38,156 B | +12,574 B | +39,136 B | +2,672 B |
| `SimdBlockDecoder` (scalar) | +46,453 B | +15,585 B | +40,976 B | +5,528 B |
| `SimdBlockDecoder` (`simd`: `+simd128` / AVX2) | +89,973 B | +25,247 B | +114,384 B | +11,928 B |
| `SimdBlockDecoder` (`avx512`) | — | — | +160,256 B | +18,264 B |
| `StreamDecoder` (`decode,stream,simd`) | +147,034 B | +44,575 B | +157,841 B | +27,040 B |

Key design choices keeping linked footprints compact without hurting native server decode speed:
- `DELTA = true` (`delta_literals`) routes to a single compact executor rather than doubling SIMD window monomorphizations across ISAs.
- `FLAT` (`no_overlap`) is handled only inside cold short-offset / clamp branches (mathematically identical on the hot path when `last <= dr && last >= ml`).
- `pivco::Decoder` lazily initializes its 8 KiB SIMD merge shuffle tables (`AVX2`/`NEON`/`WASM128`) on first decode so zero static 8 KiB tables are embedded in `.rodata` or WASM `Data`.
- On `wasm32 +simd128`, `SimdDecoder` and `pivco::Decoder` dispatch directly via `Wasm128Token::summon()` so LLVM dead-code-eliminates scalar fallbacks in production builds.

---

## 6. Licensing & Attribution

`mlz` is licensed under **`Apache-2.0 AND MIT`**: the crate is licensed under the **Apache License, Version 2.0** (`LICENSE-APACHE`), and the opt-in AVX-512 byte histogram kernel is licensed under the **MIT License** (`LICENSE-histogram`).
See `NOTICE` and `LICENSE-histogram` for required upstream attributions:
- MinLZ v1.1 block format and Pure safe-Rust translation derived from MinIO `minlz` / `minlz-rs` (Copyright 2026 MinIO Inc., Apache-2.0).
- PivCo-Huffman block format by Marcin Zukowski (Apache-2.0).
- AVX-512 byte histogram kernel derived from Harold Aptroot's AVX-512 histogram (Copyright 2026 Harold Aptroot, MIT License — `LICENSE-histogram`).
- Imazen Pure safe-Rust rewrite, `archmage` SIMD integration, DoS/compression-bomb hardening, stream framing, and `mlz::ext` extensions (Copyright 2026 Imazen, Apache-2.0).
