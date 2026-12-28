# mlz

**Pure safe-Rust** (`no_std`, Rust edition 2024, MSRV `1.89`, Apache-2.0) implementation of the **MinLZ specification v1.1** block format (all levels `-1..=9` + delta literals), framed `.mz` streams (CRC-32C, XXH3-64, seek index, `StreamReadSeeker`, padding, user chunks, and multi-threaded encode/decode), and standalone PivCo-Huffman blocks.

> **Specification status:** This crate implements **MinLZ specification v1.1** (verified for 2-way wire and seek parity against `minio/minlz` `v1.3.3`). Future specification versions — including MinLZ v1.2 dictionaries — are planned once finalized; as of December 2026, the dictionary specification remains unreleased upstream and is still under active revision.

- **Pure safe-Rust** with runtime-dispatched AVX2, opt-in AVX-512, NEON, and WASM128 kernels.
- **Compression-bomb & DoS hardened:** mandatory output caps, optional expansion-ratio limits, zero-allocation structural pre-validation before allocating output or scratch, fallible allocations everywhere, and bounded skippable/empty-stream budgets.
- **Granular Cargo features & tiny WASM footprint:** `core`-only zero-`alloc` `ClassicDecoder` compiles to ~4.1 KiB (`wasm-opt -Oz`, ~1.7 KiB Brotli); separate concrete decoders (`ClassicDecoder`, `SimdBlockDecoder`, `pivco::Decoder`) let LTO tree-shake unused paths even under workspace feature unification.
- **Cooperative cancellation:** `enough::Stop` on the `core`-only layer and `how_far::Pulse` on the `alloc` layer.
- **Strictly separated extensions (off by default):** reversible 1D byte/numeric transforms (`ext-transforms`), 4-stream flat rANS (`ext-rans-flat`), 16-lane interleaved SIMD rANS (`ext-rans-simd`), and self-describing `MLZX` envelopes (`ext-envelope`).

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for the full Cargo feature matrix, wire layout, and measured WASM32 codegen sizes.

## Quick start

### Compress and decompress a MinLZ block

```rust
let data = b"Hello, mlz! Hello, mlz! Hello, mlz! Hello, mlz!";

let compressed = mlz::compress_block(data, mlz::Level::FastestSimd)?;
let restored = mlz::decompress_block(&compressed, 64 * 1024)?;
assert_eq!(restored, data);
```

For repeated calls with zero steady-state allocations, reuse `BlockEncoder` and `BlockDecoder` (or `SimdBlockDecoder` / `ClassicDecoder`):

```rust
let mut enc = mlz::BlockEncoder::new(mlz::Level::FastestSimd);
let mut dec = mlz::BlockDecoder::new().with_limits(mlz::Limits::strict());

let wire = enc.encode_to_vec(data, None)?;
let out = dec.decode_to_vec(&wire, None)?;
assert_eq!(out, data);
```

### Framed `.mz` streams with checksums and seek index

```rust
let cfg = mlz::StreamConfig::new()
    .with_level(mlz::Level::FastestSimd)
    .with_block_size(1 << 20)
    .with_index(true);

let stream = mlz::StreamEncoder::new(cfg).encode_to_vec(data, None)?;
let restored = mlz::decompress_stream(&stream, 64 << 20)?;
assert_eq!(restored, data);

let index = mlz::StreamIndex::parse_from_stream_tail(&stream)?;
```

### Zero-`alloc` (`core`-only) Classic decode

With `default-features = false, features = ["decode-classic"]` (works on bare-metal `no_std` targets without a global allocator):

```rust
let hdr = mlz::parse_block_header(wire)?;
let mut dst = [0u8; 4096];
let outcome = mlz::ClassicDecoder::new().decode_into(wire, &mut dst[..hdr.decoded_len()], None)?;
```

## Feature gates

Default features: `std`, `decode`, `encode`, `stream`, `simd`.

- **Minimal decoders:** `decode-classic` (`core`-only), `decode-pivco`, `decode-simd`, `decode`
- **Minimal encoders:** `encode-pivco`, `encode-classic`, `encode-simd`, `encode-ultra`, `encode`
- **Framing & SIMD:** `stream`, `simd` (AVX2/NEON/WASM128), `avx512` *(opt-in)*
- **Extensions *(opt-in, default off)*:** `ext-transforms` (`core`-only), `ext-rans-flat`, `ext-rans-simd`, `ext-rans`, `ext-envelope`

## Production supply chain

| Dependency | Optional / Feature | Role |
| --- | --- | --- |
| `enough` | always | Zero-cost cooperative `Stop` trait (`core`-only) |
| `bytemuck` | `alloc` | Fallible zeroed heap allocations (`try_zeroed_box` / `try_zeroed_vec`) |
| `whereat` | `alloc` | Lightweight error location traces (`At<Error>`) |
| `how-far` | `alloc` | Progress & cooperative cancellation (`Pulse`) |
| `archmage` | `simd` / `avx512` | Safe SIMD capability tokens & runtime dispatch (never exposed in public API) |
| `zenhash` | `stream` | Pure safe-Rust XXH3-64 checksums for SIMD `.mz` stream chunks |

## License & attribution

Licensed under the **Apache License, Version 2.0** ([LICENSE-APACHE](LICENSE-APACHE)).

See [NOTICE](NOTICE) and [LICENSE-histogram](LICENSE-histogram) for upstream attributions:

- MinLZ v1.1 wire format and safe-Rust translation derived from MinIO's `minlz` / `minlz-rs` (Copyright 2026 MinIO Inc., Apache-2.0).
- PivCo-Huffman block format by Marcin Zukowski (Apache-2.0).
- Opt-in AVX-512 byte histogram kernel derived from Harold Aptroot's AVX-512 histogram (Copyright 2026 Harold Aptroot, MIT License — [LICENSE-histogram](LICENSE-histogram)).

## AI-Generated Code Notice

Developed with AI coding assistance. Not all code has been manually line-reviewed; review critical paths before production use.
