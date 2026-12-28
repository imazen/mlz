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
    let mut reader = StreamReader::new(simd_stream.as_slice())
        .with_limits(Limits::stream_default().with_max_output_size(Some(1024)));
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

#[test]
fn stream_seek_padding_user_chunks_and_reader_extras() {
    use std::io::{Cursor, Seek, SeekFrom};
    use std::sync::{Arc, Mutex};

    let data = Rng::make_structured(200_000, 0x5EE4_1337);

    // 1. Padding + Index alignment (`0xfe` placed BEFORE `0x40` so trailer stays at EOF)
    for align in [16usize, 4096] {
        for with_idx in [false, true] {
            let cfg = StreamConfig::new()
                .with_level(Level::FastestSimd)
                .with_block_size(32_768)
                .with_index(with_idx)
                .with_padding(align);

            let (wire_enc, idx_enc) = StreamEncoder::new(cfg)
                .encode_with_index(&data, None)
                .unwrap();
            assert_eq!(
                wire_enc.len() % align,
                0,
                "StreamEncoder alignment failed for align={align} with_idx={with_idx}"
            );

            let mut w = StreamWriter::with_config(Vec::new(), cfg).unwrap();
            w.write_all(&data).unwrap();
            let (wire_w, idx_w) = w.finish_with_index().unwrap();
            assert_eq!(
                wire_w, wire_enc,
                "StreamWriter != StreamEncoder with padding"
            );
            assert_eq!(idx_w, idx_enc);

            assert_eq!(decompress_stream(&wire_enc, 1 << 20).unwrap(), data);
            let parsed_tail = StreamIndex::parse_from_stream_tail(&wire_enc).unwrap();
            assert_eq!(parsed_tail.is_some(), with_idx);
        }
    }

    // Empty stream padding
    let empty_pad = StreamEncoder::new(StreamConfig::new().with_padding(64))
        .encode_to_vec(&[], None)
        .unwrap();
    assert_eq!(empty_pad.len() % 64, 0);
    assert!(decompress_stream(&empty_pad, 1024).unwrap().is_empty());

    // 2. StreamReadSeeker (Read + Seek) across Classic and SIMD indexed streams + non-zero base
    for level in [Level::Fastest, Level::BalancedSimd, Level::FastestSimd] {
        let cfg = StreamConfig::new()
            .with_level(level)
            .with_block_size(32_768)
            .with_index(true)
            .with_padding(512);
        let wire = StreamEncoder::new(cfg).encode_to_vec(&data, None).unwrap();

        // Load index from seekable reader and verify cursor position is restored.
        let mut cur = Cursor::new(wire.as_slice());
        cur.seek(SeekFrom::Start(0)).unwrap();
        let loaded = StreamIndex::load_from_reader(&mut cur).unwrap().unwrap();
        assert_eq!(cur.stream_position().unwrap(), 0);
        assert_eq!(loaded.total_uncompressed(), Some(data.len() as u64));

        let mut seeker = StreamReader::new(Cursor::new(wire.as_slice()))
            .into_read_seeker(None)
            .unwrap();
        assert_eq!(seeker.index().total_uncompressed(), Some(data.len() as u64));

        // Random seeks: start, middle, in-buffer forward skip, backward, near end, EOF
        for &(seek_pos, expected_pos, read_len) in &[
            (SeekFrom::Start(0), 0u64, 100usize),
            (SeekFrom::Current(50), 150, 200), // in-buffer fast path
            (SeekFrom::Start(70_000), 70_000, 40_000), // crosses multiple blocks
            (SeekFrom::Current(-10_000), 100_000, 500), // backward seek
            (SeekFrom::End(-500), (data.len() - 500) as u64, 500),
            (SeekFrom::Start(32_768), 32_768, 128), // exact block boundary
        ] {
            let got_pos = seeker.seek(seek_pos).unwrap();
            assert_eq!(got_pos, expected_pos, "level={level:?}");
            let mut buf = vec![0u8; read_len];
            seeker.read_exact(&mut buf).unwrap();
            let s = expected_pos as usize;
            assert_eq!(buf, data[s..s + read_len], "seek data mismatch at {s}");
        }

        // Seeking to EOF yields 0 bytes on read; negative seek returns InvalidInput.
        assert_eq!(seeker.seek(SeekFrom::End(0)).unwrap(), data.len() as u64);
        let mut tiny = [0u8; 8];
        assert_eq!(seeker.read(&mut tiny).unwrap(), 0);
        assert_eq!(seeker.seek(SeekFrom::Start(0)).unwrap(), 0);
        assert_eq!(
            seeker.seek(SeekFrom::Current(-1)).unwrap_err().kind(),
            std::io::ErrorKind::InvalidInput
        );
    }

    // 3. User skippable chunks (0x80..=0xbf), StreamReader::skip, reset, ignore_stream_identifier
    let mut w = StreamWriter::with_config(
        Vec::new(),
        StreamConfig::new()
            .with_level(Level::FastestSimd)
            .with_block_size(32_768),
    )
    .unwrap();
    w.write_all(&data[..50_000]).unwrap();
    w.write_user_chunk(0x80, b"meta-chunk-alpha").unwrap();
    w.write_all(&data[50_000..]).unwrap();
    w.write_user_chunk(0x95, b"meta-chunk-beta").unwrap();
    let wire_with_user = w.finish().unwrap();

    let seen = Arc::new(Mutex::new(Vec::<(u8, Vec<u8>)>::new()));
    let s1 = Arc::clone(&seen);
    let s2 = Arc::clone(&seen);
    let mut rdr = StreamReader::new(wire_with_user.as_slice())
        .with_user_chunk_cb(0x80, move |b| {
            s1.lock().unwrap().push((0x80, b.to_vec()));
            Ok(())
        })
        .unwrap()
        .with_user_chunk_cb(0x95, move |b| {
            s2.lock().unwrap().push((0x95, b.to_vec()));
            Ok(())
        })
        .unwrap();
    let mut out = Vec::new();
    rdr.read_to_end(&mut out).unwrap();
    assert_eq!(out, data);
    assert_eq!(
        *seen.lock().unwrap(),
        vec![
            (0x80, b"meta-chunk-alpha".to_vec()),
            (0x95, b"meta-chunk-beta".to_vec())
        ]
    );

    // Reset + skip
    rdr.reset(wire_with_user.as_slice());
    rdr.skip(90_000).unwrap();
    let mut tail = Vec::new();
    rdr.read_to_end(&mut tail).unwrap();
    assert_eq!(tail, data[90_000..]);

    // Skip past EOF returns UnexpectedEof
    rdr.reset(wire_with_user.as_slice());
    assert_eq!(
        rdr.skip(data.len() as u64 + 1).unwrap_err().kind(),
        std::io::ErrorKind::UnexpectedEof
    );

    // Ignore stream identifier: strip leading 10-byte `0xff` stream identifier
    let plain_wire = StreamEncoder::new(
        StreamConfig::new()
            .with_level(Level::FastestSimd)
            .with_block_size(32_768),
    )
    .encode_to_vec(&data, None)
    .unwrap();
    let mut headless = StreamReader::new(&plain_wire[10..]).with_ignore_stream_identifier(true);
    let mut headless_out = Vec::new();
    headless.read_to_end(&mut headless_out).unwrap();
    assert_eq!(headless_out, data);
}

#[test]
fn stream_concurrent_encode_and_decode_parity_and_safety() {
    let data = Rng::make_structured(300_000, 0xC0C0_A0A0);

    for level in [
        Level::Uncompressed,
        Level::Fastest,
        Level::Balanced,
        Level::FastestSimd,
        Level::BalancedSimd,
    ] {
        let seq_cfg = StreamConfig::new()
            .with_level(level)
            .with_block_size(32_768)
            .with_index(true)
            .with_padding(256)
            .with_concurrency(1);
        let par_cfg = seq_cfg.with_concurrency(4);

        let (seq_wire, seq_idx) = StreamEncoder::new(seq_cfg)
            .encode_with_index(&data, None)
            .unwrap();
        let (par_wire, par_idx) = StreamEncoder::new(par_cfg)
            .encode_with_index(&data, None)
            .unwrap();
        assert_eq!(
            par_wire, seq_wire,
            "concurrent StreamEncoder wire diverged from sequential for {level:?}"
        );
        assert_eq!(par_idx, seq_idx);

        // StreamWriter with concurrency=4 matches byte-for-byte too!
        let mut sw = StreamWriter::with_config(Vec::new(), par_cfg).unwrap();
        sw.write_all(&data).unwrap();
        let (sw_wire, sw_idx) = sw.finish_with_index().unwrap();
        assert_eq!(
            sw_wire, seq_wire,
            "concurrent StreamWriter wire diverged for {level:?}"
        );
        assert_eq!(sw_idx, seq_idx);

        // StreamDecoder::decode_into_concurrent & decode_to_vec_concurrent
        let mut dec = StreamDecoder::new();
        let mut dst = vec![0xEEu8; data.len()];
        let outcome = dec
            .decode_into_concurrent(&par_wire, &mut dst, 4, None)
            .unwrap();
        assert_eq!(outcome.output_written(), data.len());
        assert_eq!(dst, data);

        let vec_out = dec.decode_to_vec_concurrent(&par_wire, 4, None).unwrap();
        assert_eq!(vec_out, data);

        // StreamReader::decode_concurrent
        let mut rdr = StreamReader::new(par_wire.as_slice());
        let mut sink = Vec::new();
        let written = rdr.decode_concurrent(&mut sink, 4).unwrap();
        assert_eq!(written, data.len() as u64);
        assert_eq!(sink, data);

        // Corrupt checksum in chunk 2 must fail and roll back dst to all zeros!
        let mut bad = par_wire.clone();
        bad[14] ^= 0x80;
        let mut dirty = vec![0xAAu8; data.len()];
        let err = dec
            .decode_into_concurrent(&bad, &mut dirty, 4, None)
            .unwrap_err();
        assert_eq!(*err.error(), Error::ChecksumMismatch);
        assert!(
            dirty.iter().all(|&b| b == 0),
            "concurrent decode failed to zero dst on checksum mismatch for {level:?}"
        );

        let mut bad_rdr = StreamReader::new(bad.as_slice());
        let mut bad_sink = Vec::new();
        assert_eq!(
            bad_rdr
                .decode_concurrent(&mut bad_sink, 4)
                .unwrap_err()
                .kind(),
            std::io::ErrorKind::InvalidData
        );

        // Verify checksum bypass, getters, Debug, and StreamIndex unit APIs
        let mut no_chk = StreamDecoder::new()
            .with_max_output_size(Some(64 << 20))
            .with_verify_checksums(false);
        assert_eq!(no_chk.limits().max_output_size(), Some(64 << 20));
        let bypass_out = no_chk.decode_to_vec(&bad, None).unwrap();
        assert_eq!(bypass_out, data);

        let mut no_chk_rdr = StreamReader::new(bad.as_slice())
            .with_max_output_size(Some(64 << 20))
            .with_verify_checksums(false);
        assert_eq!(no_chk_rdr.limits().max_output_size(), Some(64 << 20));
        let mut bypass_io = Vec::new();
        no_chk_rdr.read_to_end(&mut bypass_io).unwrap();
        assert_eq!(bypass_io, data);
        assert!(!format!("{no_chk:?}{no_chk_rdr:?}").is_empty());
        let _ = no_chk_rdr.get_ref();
        let _ = no_chk_rdr.into_inner();
    }

    // StreamConfig accessors + StreamEncoder::config + StreamWriter/Seeker Debug + StreamIndex APIs
    let cfg = StreamConfig::new()
        .with_level(Level::FastestSimd)
        .with_block_size(64 * 1024)
        .with_padding(256)
        .with_concurrency(2)
        .with_index(true);
    assert_eq!(cfg.level(), Level::FastestSimd);
    assert_eq!(cfg.block_size(), 64 * 1024);
    assert_eq!(cfg.padding(), 256);
    assert_eq!(cfg.concurrency(), 2);
    let mut enc = StreamEncoder::new(cfg);
    assert_eq!(enc.config(), cfg);
    let (_enc_wire, enc_idx) = enc.encode_with_index(&data[..128 * 1024], None).unwrap();
    assert_eq!(enc_idx.unwrap().total_uncompressed(), Some(128 * 1024));

    let mut sw = StreamWriter::with_config(Vec::new(), cfg).unwrap();
    let _ = sw.get_ref();
    assert!(!format!("{sw:?}").is_empty());
    sw.write_all(&data[..128 * 1024]).unwrap();
    let (wire, idx_opt) = sw.finish_with_index().unwrap();
    let idx = idx_opt.unwrap();
    assert!(!idx.entries().is_empty());
    assert_eq!(idx.est_block_uncomp(), 64 * 1024);
    assert_eq!(idx.total_uncompressed(), Some(128 * 1024));
    let pair = idx.find_offset(70_000);
    assert!(pair.uncompressed <= 70_000);

    let seeker = StreamReader::new(std::io::Cursor::new(wire.as_slice()))
        .into_read_seeker(Some(idx.clone()))
        .unwrap();
    assert_eq!(seeker.index(), &idx);
    assert!(!format!("{seeker:?}").is_empty());
    let _ = seeker.get_ref();
    let _ = seeker.into_inner();

    let mut manual_idx = StreamIndex::new(65_536);
    manual_idx.add(0, 0).unwrap();
    manual_idx.add(1000, 65_536).unwrap();
    assert_eq!(manual_idx.entries().len(), 2);
    let mut manual_wire = Vec::new();
    manual_idx
        .append_to(&mut manual_wire, Some(131_072), Some(2_048))
        .unwrap();
    let (parsed_idx, rest) = StreamIndex::parse(&manual_wire).unwrap();
    assert!(rest.is_empty());
    assert_eq!(parsed_idx.total_uncompressed(), Some(131_072));
    assert_eq!(parsed_idx.total_compressed(), Some(2_048));
    manual_idx.reset(32_768);
    assert!(manual_idx.entries().is_empty());
    assert_eq!(manual_idx.est_block_uncomp(), 32_768);
    assert!(StreamIndex::parse(&[]).is_err());
    assert!(StreamIndex::parse(&[0x40, 0x00, 0x00, 0x00]).is_err());
    assert!(mlz::stream::parse_stream_header(&[]).is_err());
    assert!(mlz::stream::parse_stream_header(b"not-a-header").is_err());
}
