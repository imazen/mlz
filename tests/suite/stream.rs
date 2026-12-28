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

//! Wire-exact `.mz` stream framing, checksums, seek index, and `std::io` tests.

use std::io::{Read, Write};

use crate::Rng;
use mlz::stream::{
    StreamConfig, StreamDecoder, StreamEncoder, StreamIndex, StreamReader, StreamWriter,
    compress_stream, decompress_stream, parse_stream_header,
};
use mlz::{Error, Level, Limits};

#[test]
fn stream_roundtrip_all_modes_and_block_sizes() {
    let data = Rng::make_structured(200_000, 0xABCD_1234);

    let configs = [
        StreamConfig::new()
            .with_level(Level::SuperFast)
            .with_block_size(16_384),
        StreamConfig::new()
            .with_level(Level::Fastest)
            .with_block_size(32_768)
            .with_compressed_crc(true),
        StreamConfig::new()
            .with_level(Level::SuperFastSimd)
            .with_block_size(32_768),
        StreamConfig::new()
            .with_level(Level::FastestSimd)
            .with_block_size(65_536)
            .with_index(true),
        StreamConfig::new()
            .with_level(Level::SmallestSimd)
            .with_block_size(65_536)
            .with_index(true),
        StreamConfig::new()
            .with_uncompressed_only(true)
            .with_block_size(32_768)
            .with_index(true),
    ];

    let mut dec = StreamDecoder::new();
    for cfg in configs {
        let mut enc = StreamEncoder::new(cfg);
        let (encoded, idx) = enc.encode_with_index(&data, None).unwrap();

        let hdr = parse_stream_header(&encoded).unwrap();
        assert_eq!(hdr.max_block_size(), cfg.block_size());

        let decoded = dec.decode_to_vec(&encoded, None).unwrap();
        assert_eq!(decoded, data, "cfg={cfg:?}");

        // Decode into fixed slice
        let mut out_buf = vec![0u8; data.len()];
        let outcome = dec.decode_into(&encoded, &mut out_buf, None).unwrap();
        assert_eq!(outcome.input_consumed(), encoded.len());
        assert_eq!(outcome.output_written(), data.len());
        assert_eq!(out_buf, data);

        // If indexed, verify index parses identically from stream tail and finds accurate offsets!
        if let Some(built_idx) = idx {
            let parsed = StreamIndex::parse_from_stream_tail(&encoded)
                .unwrap()
                .expect("index must exist at stream tail");
            assert_eq!(parsed, built_idx);
            assert_eq!(parsed.total_uncompressed(), Some(data.len() as u64));
            assert!(!parsed.entries().is_empty());
            let pair = parsed.find_offset(100_000);
            assert!(pair.uncompressed <= 100_000);
            assert!(pair.compressed < encoded.len() as u64);
        }
    }
}

#[test]
fn stream_empty_and_concatenated_streams() {
    let empty = compress_stream(b"", Level::FastestSimd).unwrap();
    assert_eq!(empty, [0x20, 0x00, 0x00, 0x00]);
    assert_eq!(decompress_stream(&empty, 1024).unwrap(), b"");

    let part1 = Rng::make_structured(40_000, 0x101);
    let part2 = Rng::make_structured(25_000, 0x202);
    let s1 = compress_stream(&part1, Level::Fastest).unwrap();
    let s2 = compress_stream(&part2, Level::FastestSimd).unwrap();

    let mut concat = Vec::new();
    concat.extend_from_slice(&s1);
    concat.extend_from_slice(&empty);
    concat.extend_from_slice(&s2);

    let got = decompress_stream(&concat, 1024 * 1024).unwrap();
    let mut expected = part1.clone();
    expected.extend_from_slice(&part2);
    assert_eq!(got, expected);

    // Also via StreamReader with tiny 13-byte read buffer!
    let mut reader = StreamReader::new(concat.as_slice());
    let mut streamed = Vec::new();
    let mut chunk = [0u8; 13];
    loop {
        let n = reader.read(&mut chunk).unwrap();
        if n == 0 {
            break;
        }
        streamed.extend_from_slice(&chunk[..n]);
    }
    assert_eq!(streamed, expected);
}

#[test]
fn stream_std_io_writer_and_reader() {
    let data = Rng::make_structured(150_000, 0x9999);
    let cfg = StreamConfig::new()
        .with_level(Level::FastestSimd)
        .with_block_size(32_768)
        .with_index(true);
    let mut writer = StreamWriter::with_config(Vec::new(), cfg).unwrap();

    // Feed irregular write sizes (7B, 1000B, 40000B, remainder)
    let mut pos = 0usize;
    let steps = [7, 1000, 40_000, 19, 32_768, 70_000];
    for &step in &steps {
        if pos >= data.len() {
            break;
        }
        let end = (pos + step).min(data.len());
        writer.write_all(&data[pos..end]).unwrap();
        pos = end;
    }
    if pos < data.len() {
        writer.write_all(&data[pos..]).unwrap();
    }
    let (wire, idx) = writer.finish_with_index().unwrap();
    assert!(idx.is_some());

    // Read back with StreamReader
    let mut reader = StreamReader::new(wire.as_slice());
    let mut out = Vec::new();
    reader.read_to_end(&mut out).unwrap();
    assert_eq!(out, data);
}

#[test]
fn stream_checksum_and_protocol_errors() {
    let data = Rng::make_structured(40_000, 0x5555);
    for cfg in [
        StreamConfig::new()
            .with_level(Level::Fastest)
            .with_block_size(32_768),
        StreamConfig::new()
            .with_level(Level::Fastest)
            .with_block_size(32_768)
            .with_compressed_crc(true),
        StreamConfig::new()
            .with_level(Level::FastestSimd)
            .with_block_size(32_768),
        StreamConfig::new()
            .with_level(Level::FastestSimd)
            .with_block_size(32_768)
            .with_simd_options(mlz::SimdOptions::new().with_literals_only(true)),
        StreamConfig::new()
            .with_uncompressed_only(true)
            .with_block_size(32_768),
    ] {
        let mut wire = StreamEncoder::new(cfg).encode_to_vec(&data, None).unwrap();
        // Flip a bit inside the first chunk's checksum (starts right after 10B stream hdr + 4B chunk hdr)
        wire[14] ^= 0x01;
        let err = decompress_stream(&wire, 1024 * 1024).unwrap_err();
        assert_eq!(*err.error(), Error::ChecksumMismatch, "cfg={cfg:?}");

        // Direct `decode_into` must also reject AND clear the unverified chunk bytes.
        let mut dst = vec![0xAAu8; data.len()];
        let err2 = StreamDecoder::new()
            .decode_into(&wire, &mut dst, None)
            .unwrap_err();
        assert_eq!(*err2.error(), Error::ChecksumMismatch, "cfg={cfg:?}");
        assert!(
            dst[..32_768].iter().all(|&b| b == 0 || b == 0xAA),
            "unverified plaintext leaked into dst on checksum mismatch for {cfg:?}"
        );

        // `StreamReader` must also reject the bad checksum on BOTH buffered (`read_to_end`)
        // and direct-decode (`read` with buffer >= chunk size) paths without leaking unverified bytes.
        let mut rdr = StreamReader::new(wire.as_slice());
        let mut sink = Vec::new();
        assert_eq!(
            rdr.read_to_end(&mut sink).unwrap_err().kind(),
            std::io::ErrorKind::InvalidData,
            "StreamReader (buffered) failed to reject checksum mismatch for {cfg:?}"
        );

        let mut rdr_direct = StreamReader::new(wire.as_slice());
        let mut direct_buf = vec![0xAAu8; data.len()];
        assert_eq!(
            rdr_direct.read(&mut direct_buf).unwrap_err().kind(),
            std::io::ErrorKind::InvalidData,
            "StreamReader (direct) failed to reject checksum mismatch for {cfg:?}"
        );
        assert!(
            direct_buf[..32_768].iter().all(|&b| b == 0 || b == 0xAA),
            "StreamReader (direct) leaked unverified plaintext on checksum mismatch for {cfg:?}"
        );

        // Valid stream round-trips cleanly via StreamReader direct-decode path (`read_exact`).
        let valid_wire = StreamEncoder::new(cfg).encode_to_vec(&data, None).unwrap();
        let mut rdr_ok = StreamReader::new(valid_wire.as_slice());
        let mut restored = vec![0u8; data.len()];
        rdr_ok.read_exact(&mut restored).unwrap();
        assert_eq!(
            restored, data,
            "StreamReader direct read mismatch for {cfg:?}"
        );
        let mut eof = [0u8; 8];
        assert_eq!(rdr_ok.read(&mut eof).unwrap(), 0);

        // With verify_checksums(false), bad checksum still decodes!
        let ok = StreamDecoder::new()
            .with_verify_checksums(false)
            .decode_to_vec(&wire, None)
            .unwrap();
        assert_eq!(ok, data);
    }

    // Reject v1.2 dictionary stream header (`0xff 0x07 0x00 0x00 MinLz 0xc6 0x01`)
    let dict_hdr = b"\xff\x07\x00\x00MinLz\xc6\x01\x20\x00\x00\x00";
    let err = decompress_stream(dict_hdr, 1024).unwrap_err();
    assert!(matches!(*err.error(), Error::UnsupportedFeature(_)));

    // Reject legacy Snappy `0x00` chunk and non-skippable `0xc0` chunk
    let mut bad_chunk = b"\xff\x06\x00\x00MinLz\x06".to_vec();
    bad_chunk.extend_from_slice(&[0x00, 0x04, 0x00, 0x00, 0, 0, 0, 0]);
    let err = decompress_stream(&bad_chunk, 1024).unwrap_err();
    assert_eq!(*err.error(), Error::UnsupportedChunk(0x00));

    // Reject `0x10` SIMD chunk inside a non-SIMD stream
    let simd_stream = compress_stream(&data, Level::FastestSimd).unwrap();
    let mut downgraded = simd_stream.clone();
    downgraded[9] &= !0x40; // clear STREAM_FLAG_SIMD
    let err = decompress_stream(&downgraded, 1024 * 1024).unwrap_err();
    assert!(matches!(*err.error(), Error::CorruptData(_)));

    // Missing EOF chunk must fail
    let truncated = &simd_stream[..simd_stream.len() - 4];
    let err = decompress_stream(truncated, 1024 * 1024).unwrap_err();
    assert!(matches!(*err.error(), Error::CorruptData(_)));

    // StreamReader enforces max_output_size and sticky errors
    let mut reader = StreamReader::with_limits(
        simd_stream.as_slice(),
        Limits::stream_default().with_max_output_size(Some(1024)),
    );
    let mut sink = Vec::new();
    let io_err = reader.read_to_end(&mut sink).unwrap_err();
    assert_eq!(io_err.kind(), std::io::ErrorKind::InvalidData);
    // Sticky error on subsequent read!
    let mut one = [0u8; 1];
    assert_eq!(
        reader.read(&mut one).unwrap_err().kind(),
        std::io::ErrorKind::InvalidData
    );
}
