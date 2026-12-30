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

//! Consolidated integration test suite for `mlz`.

#[cfg(all(feature = "std", feature = "decode", feature = "encode"))]
#[path = "suite/alloc_cancel.rs"]
mod alloc_cancel;
#[cfg(all(feature = "decode", feature = "encode"))]
#[path = "suite/blocks.rs"]
mod blocks;
#[cfg(all(feature = "decode", feature = "encode", feature = "stream"))]
#[path = "suite/dos.rs"]
mod dos;
#[cfg(feature = "ext-transforms")]
#[path = "suite/ext.rs"]
mod ext;
#[cfg(all(feature = "decode-pivco", feature = "encode-pivco"))]
#[path = "suite/pivco_framed.rs"]
mod pivco_framed;
#[cfg(all(feature = "ext-rans-decode", feature = "ext-rans-encode"))]
#[path = "suite/rans.rs"]
mod rans;
#[cfg(all(
    feature = "std",
    feature = "simd",
    feature = "decode",
    feature = "encode"
))]
#[path = "suite/simd_parity.rs"]
mod simd_parity;
#[cfg(all(
    feature = "std",
    feature = "stream",
    feature = "decode",
    feature = "encode"
))]
#[path = "suite/stream.rs"]
mod stream;

#[cfg(feature = "decode-classic")]
#[test]
fn core_only_classic_literal_decode_smoke() {
    // 1. Wire-exact MinLZ literal block: [0x00, 0x00, 'h', 'e', 'l', 'l', 'o'].
    let lit_wire = [0x00u8, 0x00, b'h', b'e', b'l', b'l', b'o'];
    let hdr = mlz::parse_block_header(&lit_wire).unwrap();
    assert_eq!(hdr.decoded_len(), 5);
    assert_eq!(hdr.format(), mlz::BlockFormat::Literal);
    let mut dst = [0u8; 5];
    let out = mlz::ClassicDecoder::new()
        .decode_into(&lit_wire, &mut dst, None)
        .unwrap();
    assert_eq!(out.output_written(), 5);
    assert_eq!(&dst, b"hello");

    // 2. Wire-exact MinLZ Classic LZ77 block: 1 literal 'A' + repeat(offset=1, len=15) => [b'A'; 16].
    let classic_wire = [0x00u8, 16, 0x00, b'A', (14 << 3) | 4];
    let hdr2 = mlz::parse_block_header(&classic_wire).unwrap();
    assert_eq!(hdr2.decoded_len(), 16);
    assert_eq!(hdr2.format(), mlz::BlockFormat::Classic);
    let mut dst2 = [0u8; 16];
    let out2 = mlz::ClassicDecoder::new()
        .decode_into(&classic_wire, &mut dst2, None)
        .unwrap();
    assert_eq!(out2.output_written(), 16);
    assert_eq!(dst2, [b'A'; 16]);
}

#[cfg(feature = "ext-transforms")]
#[test]
fn core_only_transforms_smoke() {
    let src = [1u8, 2, 3, 4, 5, 6, 7, 8];
    let mut shuf = [0u8; 8];
    let mut back = [0u8; 8];
    mlz::ext::transforms::byte_shuffle(
        &src,
        &mut shuf,
        4,
        mlz::ext::transforms::BytePlaneOrder::MsbFirst,
    )
    .unwrap();
    mlz::ext::transforms::byte_unshuffle(
        &shuf,
        &mut back,
        4,
        mlz::ext::transforms::BytePlaneOrder::MsbFirst,
    )
    .unwrap();
    assert_eq!(back, src);
}

#[cfg(feature = "ext-rans-decode")]
#[test]
fn core_only_rans_decode_smoke() {
    // 1. Empty framed stream: [b'R', 0x01, 0x00].
    let empty = [b'R', 0x01, 0x00];
    let h0 = mlz::ext::rans::parse_header(&empty).unwrap();
    assert_eq!(h0.decoded_len(), 0);
    assert_eq!(h0.chunk_count(), 0);
    let mut dst0 = [];
    let o0 = mlz::ext::rans::Decoder::new()
        .decode_into(&empty, &mut dst0, None)
        .unwrap();
    assert_eq!(o0.output_written(), 0);

    // 2. Single-chunk RLE [0x02, b'Z'] + Raw [0x00, b'a', b'b', b'c'].
    let mut rle_out = [0u8; 32];
    mlz::ext::rans::decode_chunk_into(&[0x02, b'Z'], &mut rle_out).unwrap();
    assert_eq!(rle_out, [b'Z'; 32]);

    let mut raw_out = [0u8; 3];
    mlz::ext::rans::decode_chunk_into(&[0x00, b'a', b'b', b'c'], &mut raw_out).unwrap();
    assert_eq!(&raw_out, b"abc");

    // 3. Framed RLE stream: [b'R', 0x01, len=16, chunk=16, wire_len=2, 0x02, b'Q'].
    let framed = [b'R', 0x01, 16, 16, 2, 0x02, b'Q'];
    let h1 = mlz::ext::rans::parse_header(&framed).unwrap();
    assert_eq!(h1.decoded_len(), 16);
    assert_eq!(h1.chunk_size(), 16);
    assert_eq!(h1.chunk_count(), 1);
    let mut dst1 = [0u8; 16];
    let o1 = mlz::ext::rans::Decoder::new()
        .decode_into(&framed, &mut dst1, None)
        .unwrap();
    assert_eq!(o1.input_consumed(), framed.len());
    assert_eq!(o1.output_written(), 16);
    assert_eq!(dst1, [b'Q'; 16]);
}

#[cfg(any(feature = "encode-classic", feature = "encode-simd"))]
#[test]
fn level_feature_gate_checks_match_build() {
    use mlz::{BlockEncoder, Error, Level};

    // Compile-time const evaluation check for Level::Uncompressed (always enabled under any encoder).
    const {
        assert!(Level::Uncompressed.is_enabled());
    }

    let expected = [
        (
            Level::SuperFast,
            cfg!(feature = "encode-classic"),
            Some("encode-classic"),
        ),
        (Level::Uncompressed, true, None),
        (
            Level::Fastest,
            cfg!(feature = "encode-classic"),
            Some("encode-classic"),
        ),
        (
            Level::Balanced,
            cfg!(feature = "encode-classic"),
            Some("encode-classic"),
        ),
        (
            Level::Smallest,
            cfg!(feature = "encode-classic"),
            Some("encode-classic"),
        ),
        (
            Level::SuperFastSimd,
            cfg!(feature = "encode-simd"),
            Some("encode-simd"),
        ),
        (
            Level::FastestSimd,
            cfg!(feature = "encode-simd"),
            Some("encode-simd"),
        ),
        (
            Level::BalancedSimd,
            cfg!(feature = "encode-simd"),
            Some("encode-simd"),
        ),
        (
            Level::SmallestSimd,
            cfg!(feature = "encode-simd"),
            Some("encode-simd"),
        ),
        (
            Level::Ultra,
            cfg!(feature = "encode-ultra"),
            Some("encode-ultra"),
        ),
        (
            Level::UltraSimd,
            cfg!(feature = "encode-ultra"),
            Some("encode-ultra"),
        ),
    ];

    let mut reuse = BlockEncoder::try_new(Level::Uncompressed).unwrap();
    for (lvl, enabled, feat) in expected {
        assert_eq!(lvl.is_enabled(), enabled, "is_enabled mismatch for {lvl:?}");
        assert_eq!(
            lvl.required_feature(),
            feat,
            "required_feature mismatch for {lvl:?}"
        );
        match BlockEncoder::try_new(lvl) {
            Ok(enc) => {
                assert!(enabled, "try_new succeeded for disabled {lvl:?}");
                assert_eq!(enc.level(), lvl);
                reuse.try_set_level(lvl).unwrap();
                assert_eq!(reuse.level(), lvl);
            }
            Err(e) => {
                assert!(!enabled, "try_new failed for enabled {lvl:?}: {e}");
                assert!(matches!(e.error(), Error::UnsupportedFeature(_)));
                let err2 = reuse.try_set_level(lvl).unwrap_err();
                assert!(matches!(err2.error(), Error::UnsupportedFeature(_)));
            }
        }
        #[cfg(feature = "stream")]
        {
            let cfg = mlz::StreamConfig::new().with_level(lvl);
            match mlz::StreamEncoder::try_new(cfg) {
                Ok(_) => assert!(enabled, "StreamEncoder::try_new ok for disabled {lvl:?}"),
                Err(e) => {
                    assert!(!enabled, "StreamEncoder::try_new failed for {lvl:?}: {e}");
                    assert!(matches!(e.error(), Error::UnsupportedFeature(_)));
                }
            }
        }
    }
}

/// Deterministic PRNG for reproducible test corpora.
#[allow(dead_code)]
pub(crate) struct Rng(u64);

#[allow(dead_code)]
impl Rng {
    pub(crate) const fn new(seed: u64) -> Self {
        Self(seed)
    }

    #[inline]
    pub(crate) fn next_u64(&mut self) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        self.0
    }

    pub(crate) fn fill_random(&mut self, buf: &mut [u8]) {
        for b in buf {
            *b = (self.next_u64() >> 56) as u8;
        }
    }

    /// Generates structured text/log-like data with high match density and variable offsets.
    pub(crate) fn make_structured(len: usize, seed: u64) -> Vec<u8> {
        let mut rng = Self::new(seed);
        let phrases: &[&[u8]] = &[
            b"2026-12-28T06:30:00Z INFO request_id=",
            b" status=200 latency_us=",
            b" path=/v1/objects/bucket/prefix/shard-",
            b" user_agent=imazen-client/1.2.0\n",
            b"{\"level\":\"debug\",\"codec\":\"minlz\",\"block_size\":2097152,\"ok\":true}\n",
            b"AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA",
            b"0123456789abcdef0123456789abcdef",
        ];
        let mut out = Vec::with_capacity(len);
        while out.len() < len {
            let pick = (rng.next_u64() >> 32) as usize % (phrases.len() + 2);
            if pick < phrases.len() {
                let p = phrases[pick];
                let take = p.len().min(len - out.len());
                out.extend_from_slice(&p[..take]);
            } else {
                let n = ((rng.next_u64() >> 40) as usize % 24 + 1).min(len - out.len());
                for _ in 0..n {
                    out.push(b'a' + ((rng.next_u64() >> 48) as u8 % 26));
                }
            }
        }
        out
    }
}
