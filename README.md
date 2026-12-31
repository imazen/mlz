# mlz

**Pure safe-Rust** (`no_std`, Rust edition 2024, MSRV `1.89`, `Apache-2.0 AND MIT`) implementation of the **MinLZ specification v1.1** block format (all levels `-1..=9` + delta literals), framed `.mz` streams (CRC-32C, XXH3-64, seek index, `StreamReadSeeker`, padding, user chunks, and multi-threaded encode/decode), and standalone PivCo-Huffman blocks.

> **Specification status:** This crate implements **MinLZ specification v1.1** (verified for 2-way wire and seek parity against `minio/minlz` `v1.3.3`). Future specification versions — including MinLZ v1.2 dictionaries — are planned once finalized; as of December 2026, the dictionary specification remains unreleased upstream and is still under active revision.

- **Pure safe-Rust** with runtime-dispatched AVX2, opt-in AVX-512, NEON, and WASM128 kernels.
- **Standalone SIMD pivoted-coding Huffman (`mlz::pivco`):** first-class 16-/64-lane SIMD PivCo-Huffman order-0 entropy coder (`Table`, `Encoder`, `Decoder`, `Shaper`) usable independently of LZ77 for columnar data, float exponents, and custom containers — plus optional `FramedEncoder` / `FramedDecoder` multi-chunk framing with cross-chunk table reuse, RLE, raw bypass, and `Limits` enforcement. `no_std`, zero steady-state allocations, with opt-in AVX-512 histogram & decode.
- **Standard-wire decode-speed tuning (`SimdOptions`):** `op_cost`, `shape_tables`, `small_chunks`, `tight_chunk_limit`, `delta_literals`, and `literals_only` let you trade a fraction of a percent of size for significantly faster decode while emitting 100% standard MinLZ v1.1 wire blocks.
- **Compression-bomb & DoS hardened:** mandatory output caps, optional expansion-ratio limits, zero-allocation structural pre-validation before allocating output or scratch, fallible allocations everywhere, and bounded skippable/empty-stream budgets.
- **Granular Cargo features & tiny WASM footprint:** `core`-only zero-`alloc` `ClassicDecoder` compiles to ~4.1 KiB (`wasm-opt -Oz`, ~1.7 KiB Brotli); separate concrete decoders (`ClassicDecoder`, `SimdBlockDecoder`, `pivco::Decoder`) let LTO tree-shake unused paths even under workspace feature unification.
- **Cooperative cancellation:** `enough::Stop` on the `core`-only layer and `how_far::Pulse` on the `alloc` layer.
- **Strictly separated extensions (off by default):** 4-ISA SIMD reversible 1D byte/numeric transforms (`ext-transforms`, `core`-only) and compact 4-way 12-bit order-0 byte rANS (`ext-rans-decode` `core`-only, `ext-rans-encode`, `ext-rans` umbrella — ~5.8 KiB raw / ~2.1 KiB Brotli WASM paired with `zjoin_f32`).

See [docs/ARCHITECTURE.md](https://github.com/imazen/mlz/blob/main/docs/ARCHITECTURE.md) for the full Cargo feature matrix, wire layout, and measured WASM32 codegen sizes.

## Quick start

### Compress and decompress a MinLZ block

```rust
let data = b"Hello, mlz! Hello, mlz! Hello, mlz! Hello, mlz!";

let compressed = mlz::compress_block(data, mlz::Level::FastestSimd)?;
let restored = mlz::decompress_block(&compressed, 64 * 1024)?;
assert_eq!(restored, data);
```

For repeated calls with zero steady-state allocations, reuse `BlockEncoder` and `BlockDecoder` (or `SimdBlockDecoder` / `ClassicDecoder`). `Level` variants are compile-time gated on their `encode-*` feature (`#[non_exhaustive]`, additive under feature unification), so missing encoder features fail at compile time:

```rust
let mut enc = mlz::BlockEncoder::new(mlz::Level::FastestSimd);
let mut dec = mlz::BlockDecoder::new().with_limits(mlz::Limits::strict());

let wire = enc.encode_to_vec(data, None)?;
let out = dec.decode_to_vec(&wire, None)?;
assert_eq!(out, data);
```

Note on error types: `core`-only APIs (`parse_block_header`, `ClassicDecoder`, `ext::transforms::*`, `ext::rans::Decoder::decode_into`) return `CoreResult<T>` (`Result<T, mlz::Error>`), while `alloc`-backed APIs return `Result<T>` (`Result<T, whereat::At<mlz::Error>>`). Because `mlz::Error: Copy`, crates with their own error type can unwrap the bare error via `*e.error()` (`.map_err(|e| my_err(*e.error()))`).

### Standalone PivCo-Huffman (`mlz::pivco`)

Use the 16-/64-lane SIMD pivoted-coding Huffman backend directly without LZ77 (`default-features = false, features = ["encode-pivco", "decode-pivco", "simd"]`), optionally reshaping code lengths with `pivco::Shaper` for faster decoding:

```rust
use mlz::pivco;

let mut hist = [0u64; 256];
for &b in data {
    hist[usize::from(b)] += 1;
}
let mut lens = [0u8; 256];
pivco::build_lengths(&hist, &mut lens);

// Optional: reshape lengths to trade <= 1.5% size for >= 10% faster PivCo decode.
let mut shaper = pivco::Shaper::try_new()?;
shaper.shape(&hist, &mut lens);

let table = pivco::Table::from_lengths(&lens)?;
let wire = pivco::Encoder::new().encode_to_vec(data, &table, None)?;

let mut dst = vec![0u8; data.len()];
pivco::Decoder::new().decode_into(&wire, &mut dst, &table, None)?;
assert_eq!(dst, data);
```

For arbitrary-length byte planes (`> 65,535` bytes), use `pivco::FramedEncoder` and `pivco::FramedDecoder` (automatic chunking, optional `Shaper`, cross-chunk table reuse, single-symbol RLE, raw bypass, and `Limits` enforcement):

```rust
let cfg = pivco::FramedConfig::new().with_shape_tables(true);
let wire = pivco::FramedEncoder::with_config(cfg).encode_to_vec(plane, None)?;
let restored = pivco::FramedDecoder::new()
    .with_max_output_size(Some(plane.len() as u64))
    .decode_to_vec(&wire, None)?;
assert_eq!(restored, plane);
```

### Decode-speed tuning (`SimdOptions`, 100% standard v1.1 wire)

Every `SimdOptions` combination emits standard MinLZ v1.1 SIMD blocks readable by any conforming decoder:

```rust
// Fast-decode archive preset (~0.1–0.3% larger than SmallestSimd, substantially faster decode)
let mut enc = mlz::BlockEncoder::new(mlz::Level::SmallestSimd)
    .with_simd_options(mlz::SimdOptions::fast_decode());
let wire = enc.encode_to_vec(data, None)?;
```

Other standard-wire knobs: `.with_delta_literals(true)` for numeric/gradient data (`SuperFastSimd`/`FastestSimd`/`BalancedSimd`) and `.with_literals_only(true)` for pure PivCo-Huffman SIMD blocks with zero LZ77 ops.

### Framed `.mz` streams with checksums, seeking, and concurrency

```rust
let cfg = mlz::StreamConfig::new()
    .with_level(mlz::Level::FastestSimd)
    .with_block_size(1 << 20)
    .with_index(true)
    .with_concurrency(4);

let stream = mlz::StreamEncoder::new(cfg).encode_to_vec(data, None)?;
let mut dec = mlz::StreamDecoder::new();
let restored = dec.decode_to_vec_concurrent(&stream, 4, None)?;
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
- **Extensions *(opt-in, default off)*:** `ext-transforms` (`core`-only, stateless byte/numeric pre-transforms), `ext-rans-decode` (`core`-only, 4-way 12-bit order-0 byte rANS decoder), `ext-rans-encode`, `ext-rans`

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

Licensed under **`Apache-2.0 AND MIT`**: the crate is licensed under the **Apache License, Version 2.0** ([LICENSE-APACHE](https://github.com/imazen/mlz/blob/main/LICENSE-APACHE)), and the opt-in AVX-512 byte histogram kernel is licensed under the **MIT License** ([LICENSE-histogram](https://github.com/imazen/mlz/blob/main/LICENSE-histogram)).

See [NOTICE](https://github.com/imazen/mlz/blob/main/NOTICE) and [LICENSE-histogram](https://github.com/imazen/mlz/blob/main/LICENSE-histogram) for upstream attributions:

- MinLZ v1.1 wire format and Pure safe-Rust translation derived from MinIO's `minlz` / `minlz-rs` (Copyright 2026 MinIO Inc., Apache-2.0).
- PivCo-Huffman block format by Marcin Zukowski (Apache-2.0).
- Opt-in AVX-512 byte histogram kernel derived from Harold Aptroot's AVX-512 histogram (Copyright 2026 Harold Aptroot, MIT License — [LICENSE-histogram](https://github.com/imazen/mlz/blob/main/LICENSE-histogram)).

## AI-Generated Code Notice

Developed with AI coding assistance. Not all code has been manually line-reviewed; review critical paths before production use.
