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

//! Zero-allocation steady-state proofs and cooperative cancellation latency tests.

use core::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use crate::Rng;
use mlz::{
    BlockDecoder, BlockEncoder, ClassicDecoder, Error, Level, SimdBlockDecoder, Stop, StopOnly,
    StopReason, compress_block, max_encoded_block_len, pivco,
};

struct PreCancelled;

impl Stop for PreCancelled {
    fn check(&self) -> Result<(), StopReason> {
        Err(StopReason::Cancelled)
    }
}

struct GapMeterStop {
    checks: AtomicUsize,
    timing: Mutex<(Instant, Duration)>,
    cancel_after: usize,
}

impl GapMeterStop {
    fn new(cancel_after: usize) -> Self {
        Self {
            checks: AtomicUsize::new(0),
            timing: Mutex::new((Instant::now(), Duration::ZERO)),
            cancel_after,
        }
    }

    fn count(&self) -> usize {
        self.checks.load(Ordering::Relaxed)
    }

    fn max_gap(&self) -> Duration {
        let g = self.timing.lock().unwrap();
        g.1.max(g.0.elapsed())
    }
}

impl Stop for GapMeterStop {
    fn check(&self) -> Result<(), StopReason> {
        let now = Instant::now();
        let mut g = self.timing.lock().unwrap();
        let gap = now.duration_since(g.0);
        if gap > g.1 {
            g.1 = gap;
        }
        g.0 = now;
        drop(g);
        let n = self.checks.fetch_add(1, Ordering::Relaxed) + 1;
        if n > self.cancel_after {
            Err(StopReason::Cancelled)
        } else {
            Ok(())
        }
    }
}

#[test]
fn zero_alloc_classic_and_warm_steady_state() {
    let data = Rng::make_structured(65_536, 0x5150);
    let classic_comp = compress_block(&data, Level::Fastest).unwrap();
    let simd_comp = compress_block(&data, Level::FastestSimd).unwrap();

    // 1. ClassicDecoder::decode_into performs ZERO heap allocations even cold!
    let cdec = ClassicDecoder::new();
    let mut dst = vec![0u8; data.len()];
    let info = allocation_counter::measure(|| {
        cdec.decode_into(&classic_comp, &mut dst, None).unwrap();
    });
    assert_eq!(info.count_total, 0, "ClassicDecoder allocated!");
    assert_eq!(dst, data);

    // 2. Warm SimdBlockDecoder::decode_into performs ZERO steady-state allocations!
    let mut sdec = SimdBlockDecoder::new();
    sdec.decode_into(&simd_comp, &mut dst, None).unwrap(); // warmup
    let info = allocation_counter::measure(|| {
        sdec.decode_into(&simd_comp, &mut dst, None).unwrap();
    });
    assert_eq!(
        info.count_total, 0,
        "Warm SimdBlockDecoder allocated {} times ({} bytes)",
        info.count_total, info.bytes_total
    );
    assert_eq!(dst, data);

    // 3. Warm BlockDecoder::decode_into performs ZERO steady-state allocations!
    let mut bdec = BlockDecoder::new();
    bdec.decode_into(&simd_comp, &mut dst, None).unwrap();
    let info = allocation_counter::measure(|| {
        bdec.decode_into(&simd_comp, &mut dst, None).unwrap();
    });
    assert_eq!(info.count_total, 0, "Warm BlockDecoder allocated!");

    // 4. Warm pivco::Decoder::decode_into performs ZERO steady-state allocations!
    let pv_src = &data[..32_768];
    let mut hist = [0u64; 256];
    for &b in pv_src {
        hist[usize::from(b)] += 1;
    }
    let mut lens = [0u8; 256];
    pivco::build_lengths(&hist, &mut lens);
    let tab = pivco::Table::from_lengths(&lens).unwrap();
    let pv_wire = pivco::Encoder::new()
        .encode_to_vec(pv_src, &tab, None)
        .unwrap();
    let mut pv_dec = pivco::Decoder::new();
    let mut pv_out = vec![0u8; pv_src.len()];
    pv_dec
        .decode_into(&pv_wire, &mut pv_out, &tab, None)
        .unwrap();
    let info = allocation_counter::measure(|| {
        pv_dec
            .decode_into(&pv_wire, &mut pv_out, &tab, None)
            .unwrap();
    });
    assert_eq!(info.count_total, 0, "Warm pivco::Decoder allocated!");

    // 5. Warm BlockEncoder::encode_into (Classic & SIMD) performs ZERO steady-state allocations!
    let mut enc_dst = vec![0u8; max_encoded_block_len(data.len()).unwrap()];
    for level in [
        Level::SuperFast,
        Level::Uncompressed,
        Level::Fastest,
        Level::Balanced,
        Level::Smallest,
        Level::SuperFastSimd,
        Level::FastestSimd,
        Level::BalancedSimd,
        Level::SmallestSimd,
    ] {
        let mut enc = BlockEncoder::new(level);
        let _ = enc.encode_into(&data, &mut enc_dst, None).unwrap(); // warmup
        let info = allocation_counter::measure(|| {
            let n = enc.encode_into(&data, &mut enc_dst, None).unwrap();
            assert!(n > 0);
        });
        assert_eq!(
            info.count_total, 0,
            "Warm BlockEncoder({level:?}) allocated {} times ({} bytes)",
            info.count_total, info.bytes_total
        );
    }

    // 6. Warm StreamEncoder::encode_into, StreamDecoder::decode_into, and StreamReader::read
    //    (direct path) perform ZERO steady-state allocations!
    #[cfg(feature = "stream")]
    {
        use mlz::{StreamConfig, StreamDecoder, StreamEncoder};
        for level in [Level::Fastest, Level::FastestSimd] {
            let cfg = StreamConfig::new()
                .with_level(level)
                .with_block_size(32_768);
            let mut senc = StreamEncoder::new(cfg);
            let mut wire = Vec::with_capacity(data.len() + 256);
            senc.encode_into(&data, &mut wire, None).unwrap(); // warmup
            let info = allocation_counter::measure(|| {
                wire.clear();
                senc.encode_into(&data, &mut wire, None).unwrap();
            });
            assert_eq!(
                info.count_total, 0,
                "Warm StreamEncoder({level:?}) allocated {} times ({} bytes)",
                info.count_total, info.bytes_total
            );

            let mut sdec = StreamDecoder::new();
            let mut out = vec![0u8; data.len()];
            assert_eq!(
                sdec.decode_into(&wire, &mut out, None)
                    .unwrap()
                    .output_written(),
                data.len()
            ); // warmup
            let info = allocation_counter::measure(|| {
                let n = sdec
                    .decode_into(&wire, &mut out, None)
                    .unwrap()
                    .output_written();
                assert_eq!(n, data.len());
            });
            assert_eq!(
                info.count_total, 0,
                "Warm StreamDecoder({level:?}) allocated {} times ({} bytes)",
                info.count_total, info.bytes_total
            );
            assert_eq!(out, data);

            // StreamReader direct-decode path: chunk 1 warms in_buf + block_decoder scratch,
            // chunk 2 decodes directly into caller buf with ZERO allocations!
            #[cfg(feature = "std")]
            {
                use std::io::Read;
                let mut repeated = Vec::with_capacity(65_536);
                repeated.extend_from_slice(&data[..32_768]);
                repeated.extend_from_slice(&data[..32_768]);
                let rep_wire = StreamEncoder::new(cfg)
                    .encode_to_vec(&repeated, None)
                    .unwrap();
                let mut rdr = mlz::StreamReader::new(rep_wire.as_slice());
                let mut chunk_buf = vec![0u8; 32_768];
                let n1 = rdr.read(&mut chunk_buf).unwrap();
                assert_eq!(n1, 32_768);
                assert_eq!(&chunk_buf[..n1], &data[..32_768]);
                let mut n2 = 0usize;
                let info = allocation_counter::measure(|| {
                    n2 = rdr.read(&mut chunk_buf).unwrap();
                });
                assert_eq!(
                    info.count_total, 0,
                    "Warm StreamReader({level:?}) direct read allocated {} times ({} bytes)",
                    info.count_total, info.bytes_total
                );
                assert_eq!(n2, 32_768);
                assert_eq!(&chunk_buf[..n2], &data[..32_768]);
            }
        }
    }

    // 7. ext::transforms perform ZERO heap allocations!
    #[cfg(feature = "ext-transforms")]
    {
        use mlz::ext::transforms::{
            BytePlaneOrder, bss4_decode, bss4_encode, zjoin_f32_contiguous, zsplit_f32_contiguous,
        };
        let mut mid = vec![0u8; data.len()];
        let info = allocation_counter::measure(|| {
            bss4_encode(&data, &mut mid, BytePlaneOrder::LsbFirst).unwrap();
            bss4_decode(&mid, &mut dst, BytePlaneOrder::LsbFirst).unwrap();
            zsplit_f32_contiguous(&data, &mut mid).unwrap();
            zjoin_f32_contiguous(&mid, &mut dst).unwrap();
        });
        assert_eq!(info.count_total, 0, "ext::transforms allocated!");
    }
}

#[test]
fn cooperative_cancellation_and_spacing() {
    let data = Rng::make_structured(512 * 1024, 0xC001_CAFE);
    let cancelled = StopOnly::new(&PreCancelled);

    // Pre-cancelled ClassicDecoder
    let ccomp = compress_block(&data, Level::Fastest).unwrap();
    let mut dst = vec![0u8; data.len()];
    let err = ClassicDecoder::new()
        .decode_into(&ccomp, &mut dst, Some(&PreCancelled))
        .unwrap_err();
    assert_eq!(err, Error::Stopped(StopReason::Cancelled));

    // Pre-cancelled BlockEncoder across all levels
    for level in [
        Level::SuperFast,
        Level::Uncompressed,
        Level::Fastest,
        Level::Balanced,
        Level::Smallest,
        Level::SuperFastSimd,
        Level::FastestSimd,
        Level::BalancedSimd,
        Level::SmallestSimd,
        Level::Ultra,
        Level::UltraSimd,
    ] {
        let mut enc = BlockEncoder::new(level);
        let err = enc.encode_to_vec(&data, Some(&cancelled)).unwrap_err();
        assert_eq!(*err.error(), Error::Stopped(StopReason::Cancelled));
    }

    // Pre-cancelled SimdBlockDecoder
    let scomp = compress_block(&data, Level::FastestSimd).unwrap();
    let mut sdec = SimdBlockDecoder::new();
    let err = sdec
        .decode_into(&scomp, &mut dst, Some(&cancelled))
        .unwrap_err();
    assert_eq!(*err.error(), Error::Stopped(StopReason::Cancelled));

    // Verify cooperative check spacing on a 1 MiB encode + decode!
    let big = Rng::make_structured(1024 * 1024, 0x900D);
    let enc_meter = Arc::new(GapMeterStop::new(usize::MAX));
    let enc_pulse = StopOnly::new(Arc::clone(&enc_meter));
    let mut enc = BlockEncoder::new(Level::FastestSimd);
    let comp = enc.encode_to_vec(&big, Some(&enc_pulse)).unwrap();
    assert!(
        enc_meter.count() >= 4,
        "expected >= 4 cooperative checks on 1 MiB encode, saw {}",
        enc_meter.count()
    );
    assert!(
        enc_meter.max_gap() < Duration::from_millis(200),
        "encode check gap too large: {:?}",
        enc_meter.max_gap()
    );

    // Mid-encode cancellation after 2 checks!
    let mid_stop = Arc::new(GapMeterStop::new(2));
    let mid_pulse = StopOnly::new(Arc::clone(&mid_stop));
    let err = enc.encode_to_vec(&big, Some(&mid_pulse)).unwrap_err();
    assert_eq!(*err.error(), Error::Stopped(StopReason::Cancelled));

    let dec_meter = Arc::new(GapMeterStop::new(usize::MAX));
    let dec_pulse = StopOnly::new(Arc::clone(&dec_meter));
    let mut bdec = BlockDecoder::new();
    let restored = bdec.decode_to_vec(&comp, Some(&dec_pulse)).unwrap();
    assert_eq!(restored, big);
    assert!(
        dec_meter.count() >= 2,
        "expected >= 2 cooperative checks on 1 MiB SIMD decode, saw {}",
        dec_meter.count()
    );
}
