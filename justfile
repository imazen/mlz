# mlz development recipes

test:
    cargo test
    cargo test --all-features

test-matrix:
    cargo test --no-default-features
    cargo test --no-default-features --features decode-classic
    cargo test --no-default-features --features decode-pivco
    cargo test --no-default-features --features decode-simd
    cargo test --no-default-features --features decode-simd,simd
    cargo test --no-default-features --features decode,simd
    cargo test --no-default-features --features decode-classic,encode-classic
    cargo test --no-default-features --features decode-pivco,encode-pivco,simd
    cargo test --no-default-features --features decode-simd,encode-simd,simd
    cargo test --no-default-features --features decode-simd,encode-ultra,simd
    cargo test --no-default-features --features decode,encode,stream,simd
    cargo test --no-default-features --features ext-transforms
    cargo test --no-default-features --features ext-transforms,simd
    cargo test --no-default-features --features ext-rans-decode
    cargo test --no-default-features --features ext-rans-decode,alloc
    cargo test --no-default-features --features ext-rans-encode
    cargo test --no-default-features --features ext-rans
    cargo test --no-default-features --features decode,encode,ext-transforms,ext-rans,simd
    cargo test --all-features

check-bare-metal:
    cargo check --target thumbv7em-none-eabihf --no-default-features
    cargo check --target thumbv7em-none-eabihf --no-default-features --features decode-classic
    cargo check --target thumbv7em-none-eabihf --no-default-features --features ext-transforms
    cargo check --target thumbv7em-none-eabihf --no-default-features --features ext-rans-decode
    cargo check --target thumbv7em-none-eabihf --no-default-features --features decode-classic,ext-transforms,ext-rans-decode

check-wasm:
    cargo check --target wasm32-unknown-unknown --no-default-features --features decode-classic
    cargo check --target wasm32-unknown-unknown --no-default-features --features decode-pivco
    cargo check --target wasm32-unknown-unknown --no-default-features --features decode-pivco,simd
    cargo check --target wasm32-unknown-unknown --no-default-features --features decode-simd,simd
    cargo check --target wasm32-unknown-unknown --no-default-features --features decode,simd
    cargo check --target wasm32-unknown-unknown --no-default-features --features decode,stream,simd
    cargo check --target wasm32-unknown-unknown --no-default-features --features ext-transforms
    cargo check --target wasm32-unknown-unknown --no-default-features --features ext-rans-decode
    cargo check --target wasm32-unknown-unknown --no-default-features --features ext-rans-decode,ext-transforms
    cargo check --target wasm32-unknown-unknown --no-default-features --features ext-rans
    cargo check --target wasm32-unknown-unknown --no-default-features --features decode,encode,ext-transforms,ext-rans,simd
    RUSTFLAGS="-C target-feature=+simd128" cargo check --target wasm32-unknown-unknown --no-default-features --features decode-pivco,simd
    RUSTFLAGS="-C target-feature=+simd128" cargo check --target wasm32-unknown-unknown --no-default-features --features decode-simd,simd
    RUSTFLAGS="-C target-feature=+simd128" cargo check --target wasm32-unknown-unknown --no-default-features --features ext-rans-decode,ext-transforms,simd
    RUSTFLAGS="-C target-feature=+simd128" cargo check --target wasm32-unknown-unknown --no-default-features --features decode,encode,ext-transforms,ext-rans,simd

clippy:
    cargo clippy --all-targets -- -D warnings
    cargo clippy --all-targets --all-features -- -D warnings
    cargo clippy --all-targets --no-default-features --features decode-classic -- -D warnings
    cargo clippy --all-targets --no-default-features --features decode-pivco,simd -- -D warnings
    cargo clippy --all-targets --no-default-features --features decode-simd,simd -- -D warnings
    cargo clippy --all-targets --no-default-features --features ext-transforms -- -D warnings
    cargo clippy --all-targets --no-default-features --features ext-rans-decode -- -D warnings
    cargo clippy --all-targets --no-default-features --features ext-rans -- -D warnings

fmt:
    cargo fmt -- --check

check-docs:
    RUSTDOCFLAGS="-D warnings" cargo doc --no-deps --all-features
    RUSTDOCFLAGS="-D warnings" cargo doc --no-deps --no-default-features --features decode-classic

api-doc:
    cargo test --manifest-path apidoc/Cargo.toml

api-doc-check:
    ZEN_API_DOC=check cargo test --manifest-path apidoc/Cargo.toml

package:
    cargo package --list
    cargo package

check: fmt clippy test-matrix check-bare-metal check-wasm check-docs api-doc-check
