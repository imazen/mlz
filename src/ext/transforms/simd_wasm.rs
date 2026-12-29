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

//! Pure safe-Rust WASM128 (`Wasm128Token`) kernels for `ext::transforms`:
//! `bss2`, `bss4`, `bss8`, `zsplit_bf16`, `zsplit_f32`, `zigzag_i8`, `delta_u8`.

use archmage::prelude::*;

#[attune(wrap, import_intrinsics)]
pub(super) fn bss2_encode_wasm(
    _t: Wasm128Token,
    src: &[u8],
    lo: &mut [u8],
    hi: &mut [u8],
) -> usize {
    let n = lo.len() & !15;
    let (s_pairs, _) = src[..n * 2].as_chunks::<16>().0.as_chunks::<2>();
    let (lo_c, _) = lo[..n].as_chunks_mut::<16>();
    let (hi_c, _) = hi[..n].as_chunks_mut::<16>();
    for (([sa, sb], l), h) in s_pairs.iter().zip(lo_c.iter_mut()).zip(hi_c.iter_mut()) {
        let a = v128_load(sa);
        let b = v128_load(sb);
        let lv = i8x16_shuffle::<0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30>(a, b);
        let hv = i8x16_shuffle::<1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31>(a, b);
        v128_store(l, lv);
        v128_store(h, hv);
    }
    n
}

#[attune(wrap, import_intrinsics)]
pub(super) fn bss2_decode_wasm(_t: Wasm128Token, lo: &[u8], hi: &[u8], dst: &mut [u8]) -> usize {
    let n = lo.len() & !15;
    let (lo_c, _) = lo[..n].as_chunks::<16>();
    let (hi_c, _) = hi[..n].as_chunks::<16>();
    let (d_pairs, _) = dst[..n * 2].as_chunks_mut::<16>().0.as_chunks_mut::<2>();
    for ((l, h), [da, db]) in lo_c.iter().zip(hi_c.iter()).zip(d_pairs.iter_mut()) {
        let lv = v128_load(l);
        let hv = v128_load(h);
        let out0 = i8x16_shuffle::<0, 16, 1, 17, 2, 18, 3, 19, 4, 20, 5, 21, 6, 22, 7, 23>(lv, hv);
        let out1 =
            i8x16_shuffle::<8, 24, 9, 25, 10, 26, 11, 27, 12, 28, 13, 29, 14, 30, 15, 31>(lv, hv);
        v128_store(da, out0);
        v128_store(db, out1);
    }
    n
}

#[attune(wrap, import_intrinsics)]
pub(super) fn bss4_encode_wasm(
    _t: Wasm128Token,
    src: &[u8],
    b0: &mut [u8],
    b1: &mut [u8],
    b2: &mut [u8],
    b3: &mut [u8],
) -> usize {
    let n = b0.len() & !15;
    let (s_quads, _) = src[..n * 4].as_chunks::<16>().0.as_chunks::<4>();
    let (c0, _) = b0[..n].as_chunks_mut::<16>();
    let (c1, _) = b1[..n].as_chunks_mut::<16>();
    let (c2, _) = b2[..n].as_chunks_mut::<16>();
    let (c3, _) = b3[..n].as_chunks_mut::<16>();
    for (((([s0, s1, s2, s3], d0), d1), d2), d3) in s_quads
        .iter()
        .zip(c0.iter_mut())
        .zip(c1.iter_mut())
        .zip(c2.iter_mut())
        .zip(c3.iter_mut())
    {
        let v0 = v128_load(s0);
        let v1 = v128_load(s1);
        let v2 = v128_load(s2);
        let v3 = v128_load(s3);
        let ev01 =
            i8x16_shuffle::<0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30>(v0, v1);
        let od01 =
            i8x16_shuffle::<1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31>(v0, v1);
        let ev23 =
            i8x16_shuffle::<0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30>(v2, v3);
        let od23 =
            i8x16_shuffle::<1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31>(v2, v3);

        let p0 =
            i8x16_shuffle::<0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30>(ev01, ev23);
        let p2 =
            i8x16_shuffle::<1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31>(ev01, ev23);
        let p1 =
            i8x16_shuffle::<0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30>(od01, od23);
        let p3 =
            i8x16_shuffle::<1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31>(od01, od23);

        v128_store(d0, p0);
        v128_store(d1, p1);
        v128_store(d2, p2);
        v128_store(d3, p3);
    }
    n
}

#[attune(wrap, import_intrinsics)]
pub(super) fn bss4_decode_wasm(
    _t: Wasm128Token,
    b0: &[u8],
    b1: &[u8],
    b2: &[u8],
    b3: &[u8],
    dst: &mut [u8],
) -> usize {
    let n = b0.len() & !15;
    let (c0, _) = b0[..n].as_chunks::<16>();
    let (c1, _) = b1[..n].as_chunks::<16>();
    let (c2, _) = b2[..n].as_chunks::<16>();
    let (c3, _) = b3[..n].as_chunks::<16>();
    let (d_quads, _) = dst[..n * 4].as_chunks_mut::<16>().0.as_chunks_mut::<4>();
    for ((((s0, s1), s2), s3), [d0, d1, d2, d3]) in c0
        .iter()
        .zip(c1.iter())
        .zip(c2.iter())
        .zip(c3.iter())
        .zip(d_quads.iter_mut())
    {
        let p0 = v128_load(s0);
        let p1 = v128_load(s1);
        let p2 = v128_load(s2);
        let p3 = v128_load(s3);

        let u01_l = i8x16_shuffle::<0, 16, 1, 17, 2, 18, 3, 19, 4, 20, 5, 21, 6, 22, 7, 23>(p0, p1);
        let u01_h =
            i8x16_shuffle::<8, 24, 9, 25, 10, 26, 11, 27, 12, 28, 13, 29, 14, 30, 15, 31>(p0, p1);
        let u23_l = i8x16_shuffle::<0, 16, 1, 17, 2, 18, 3, 19, 4, 20, 5, 21, 6, 22, 7, 23>(p2, p3);
        let u23_h =
            i8x16_shuffle::<8, 24, 9, 25, 10, 26, 11, 27, 12, 28, 13, 29, 14, 30, 15, 31>(p2, p3);

        v128_store(d0, u16x8_shuffle::<0, 8, 1, 9, 2, 10, 3, 11>(u01_l, u23_l));
        v128_store(
            d1,
            u16x8_shuffle::<4, 12, 5, 13, 6, 14, 7, 15>(u01_l, u23_l),
        );
        v128_store(d2, u16x8_shuffle::<0, 8, 1, 9, 2, 10, 3, 11>(u01_h, u23_h));
        v128_store(
            d3,
            u16x8_shuffle::<4, 12, 5, 13, 6, 14, 7, 15>(u01_h, u23_h),
        );
    }
    n
}

#[attune(wrap, import_intrinsics)]
pub(super) fn bss8_encode_wasm(_t: Wasm128Token, src: &[u8], planes: &mut [&mut [u8]; 8]) -> usize {
    let n = planes[0].len() & !15;
    let k = n / 16;
    let (s_octs, _) = src[..n * 8].as_chunks::<16>().0.as_chunks::<8>();
    let [p0, p1, p2, p3, p4, p5, p6, p7] = planes;
    let (c0, _) = p0[..n].as_chunks_mut::<16>();
    let (c1, _) = p1[..n].as_chunks_mut::<16>();
    let (c2, _) = p2[..n].as_chunks_mut::<16>();
    let (c3, _) = p3[..n].as_chunks_mut::<16>();
    let (c4, _) = p4[..n].as_chunks_mut::<16>();
    let (c5, _) = p5[..n].as_chunks_mut::<16>();
    let (c6, _) = p6[..n].as_chunks_mut::<16>();
    let (c7, _) = p7[..n].as_chunks_mut::<16>();
    if s_octs.len() < k
        || c0.len() < k
        || c1.len() < k
        || c2.len() < k
        || c3.len() < k
        || c4.len() < k
        || c5.len() < k
        || c6.len() < k
        || c7.len() < k
    {
        return 0;
    }
    for j in 0..k {
        let [s0, s1, s2, s3, s4, s5, s6, s7] = &s_octs[j];
        let v0 = v128_load(s0);
        let v1 = v128_load(s1);
        let v2 = v128_load(s2);
        let v3 = v128_load(s3);
        let v4 = v128_load(s4);
        let v5 = v128_load(s5);
        let v6 = v128_load(s6);
        let v7 = v128_load(s7);

        let e01 =
            i8x16_shuffle::<0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30>(v0, v1);
        let o01 =
            i8x16_shuffle::<1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31>(v0, v1);
        let e23 =
            i8x16_shuffle::<0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30>(v2, v3);
        let o23 =
            i8x16_shuffle::<1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31>(v2, v3);
        let e45 =
            i8x16_shuffle::<0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30>(v4, v5);
        let o45 =
            i8x16_shuffle::<1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31>(v4, v5);
        let e67 =
            i8x16_shuffle::<0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30>(v6, v7);
        let o67 =
            i8x16_shuffle::<1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31>(v6, v7);

        let p04_a =
            i8x16_shuffle::<0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30>(e01, e23);
        let p26_a =
            i8x16_shuffle::<1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31>(e01, e23);
        let p04_b =
            i8x16_shuffle::<0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30>(e45, e67);
        let p26_b =
            i8x16_shuffle::<1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31>(e45, e67);

        let p15_a =
            i8x16_shuffle::<0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30>(o01, o23);
        let p37_a =
            i8x16_shuffle::<1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31>(o01, o23);
        let p15_b =
            i8x16_shuffle::<0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30>(o45, o67);
        let p37_b =
            i8x16_shuffle::<1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31>(o45, o67);

        v128_store(
            &mut c0[j],
            i8x16_shuffle::<0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30>(
                p04_a, p04_b,
            ),
        );
        v128_store(
            &mut c4[j],
            i8x16_shuffle::<1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31>(
                p04_a, p04_b,
            ),
        );
        v128_store(
            &mut c2[j],
            i8x16_shuffle::<0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30>(
                p26_a, p26_b,
            ),
        );
        v128_store(
            &mut c6[j],
            i8x16_shuffle::<1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31>(
                p26_a, p26_b,
            ),
        );
        v128_store(
            &mut c1[j],
            i8x16_shuffle::<0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30>(
                p15_a, p15_b,
            ),
        );
        v128_store(
            &mut c5[j],
            i8x16_shuffle::<1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31>(
                p15_a, p15_b,
            ),
        );
        v128_store(
            &mut c3[j],
            i8x16_shuffle::<0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30>(
                p37_a, p37_b,
            ),
        );
        v128_store(
            &mut c7[j],
            i8x16_shuffle::<1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31>(
                p37_a, p37_b,
            ),
        );
    }
    n
}

#[attune(wrap, import_intrinsics)]
pub(super) fn bss8_decode_wasm(_t: Wasm128Token, planes: [&[u8]; 8], dst: &mut [u8]) -> usize {
    let n = planes[0].len() & !15;
    let k = n / 16;
    let (c0, _) = planes[0][..n].as_chunks::<16>();
    let (c1, _) = planes[1][..n].as_chunks::<16>();
    let (c2, _) = planes[2][..n].as_chunks::<16>();
    let (c3, _) = planes[3][..n].as_chunks::<16>();
    let (c4, _) = planes[4][..n].as_chunks::<16>();
    let (c5, _) = planes[5][..n].as_chunks::<16>();
    let (c6, _) = planes[6][..n].as_chunks::<16>();
    let (c7, _) = planes[7][..n].as_chunks::<16>();
    let (d_octs, _) = dst[..n * 8].as_chunks_mut::<16>().0.as_chunks_mut::<8>();
    if d_octs.len() < k
        || c0.len() < k
        || c1.len() < k
        || c2.len() < k
        || c3.len() < k
        || c4.len() < k
        || c5.len() < k
        || c6.len() < k
        || c7.len() < k
    {
        return 0;
    }
    for j in 0..k {
        let p0 = v128_load(&c0[j]);
        let p1 = v128_load(&c1[j]);
        let p2 = v128_load(&c2[j]);
        let p3 = v128_load(&c3[j]);
        let p4 = v128_load(&c4[j]);
        let p5 = v128_load(&c5[j]);
        let p6 = v128_load(&c6[j]);
        let p7 = v128_load(&c7[j]);

        let u01_l = i8x16_shuffle::<0, 16, 1, 17, 2, 18, 3, 19, 4, 20, 5, 21, 6, 22, 7, 23>(p0, p1);
        let u01_h =
            i8x16_shuffle::<8, 24, 9, 25, 10, 26, 11, 27, 12, 28, 13, 29, 14, 30, 15, 31>(p0, p1);
        let u23_l = i8x16_shuffle::<0, 16, 1, 17, 2, 18, 3, 19, 4, 20, 5, 21, 6, 22, 7, 23>(p2, p3);
        let u23_h =
            i8x16_shuffle::<8, 24, 9, 25, 10, 26, 11, 27, 12, 28, 13, 29, 14, 30, 15, 31>(p2, p3);
        let u45_l = i8x16_shuffle::<0, 16, 1, 17, 2, 18, 3, 19, 4, 20, 5, 21, 6, 22, 7, 23>(p4, p5);
        let u45_h =
            i8x16_shuffle::<8, 24, 9, 25, 10, 26, 11, 27, 12, 28, 13, 29, 14, 30, 15, 31>(p4, p5);
        let u67_l = i8x16_shuffle::<0, 16, 1, 17, 2, 18, 3, 19, 4, 20, 5, 21, 6, 22, 7, 23>(p6, p7);
        let u67_h =
            i8x16_shuffle::<8, 24, 9, 25, 10, 26, 11, 27, 12, 28, 13, 29, 14, 30, 15, 31>(p6, p7);

        let lo0 = u16x8_shuffle::<0, 8, 1, 9, 2, 10, 3, 11>(u01_l, u23_l);
        let lo1 = u16x8_shuffle::<4, 12, 5, 13, 6, 14, 7, 15>(u01_l, u23_l);
        let lo2 = u16x8_shuffle::<0, 8, 1, 9, 2, 10, 3, 11>(u01_h, u23_h);
        let lo3 = u16x8_shuffle::<4, 12, 5, 13, 6, 14, 7, 15>(u01_h, u23_h);
        let hi0 = u16x8_shuffle::<0, 8, 1, 9, 2, 10, 3, 11>(u45_l, u67_l);
        let hi1 = u16x8_shuffle::<4, 12, 5, 13, 6, 14, 7, 15>(u45_l, u67_l);
        let hi2 = u16x8_shuffle::<0, 8, 1, 9, 2, 10, 3, 11>(u45_h, u67_h);
        let hi3 = u16x8_shuffle::<4, 12, 5, 13, 6, 14, 7, 15>(u45_h, u67_h);

        let [d0, d1, d2, d3, d4, d5, d6, d7] = &mut d_octs[j];
        v128_store(d0, u32x4_shuffle::<0, 4, 1, 5>(lo0, hi0));
        v128_store(d1, u32x4_shuffle::<2, 6, 3, 7>(lo0, hi0));
        v128_store(d2, u32x4_shuffle::<0, 4, 1, 5>(lo1, hi1));
        v128_store(d3, u32x4_shuffle::<2, 6, 3, 7>(lo1, hi1));
        v128_store(d4, u32x4_shuffle::<0, 4, 1, 5>(lo2, hi2));
        v128_store(d5, u32x4_shuffle::<2, 6, 3, 7>(lo2, hi2));
        v128_store(d6, u32x4_shuffle::<0, 4, 1, 5>(lo3, hi3));
        v128_store(d7, u32x4_shuffle::<2, 6, 3, 7>(lo3, hi3));
    }
    n
}

#[attune(wrap, import_intrinsics)]
pub(super) fn zsplit_bf16_wasm(
    _t: Wasm128Token,
    src: &[u8],
    exp: &mut [u8],
    sm: &mut [u8],
) -> usize {
    let m7f = u8x16_splat(0x7F);
    let m80 = u8x16_splat(0x80);
    let n = exp.len() & !15;
    let (s_pairs, _) = src[..n * 2].as_chunks::<16>().0.as_chunks::<2>();
    let (exp_c, _) = exp[..n].as_chunks_mut::<16>();
    let (sm_c, _) = sm[..n].as_chunks_mut::<16>();
    for (([sa, sb], e), s) in s_pairs.iter().zip(exp_c.iter_mut()).zip(sm_c.iter_mut()) {
        let a = v128_load(sa);
        let b = v128_load(sb);
        let lo = i8x16_shuffle::<0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30>(a, b);
        let hi = i8x16_shuffle::<1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31>(a, b);
        v128_store(e, v128_or(i8x16_shl(hi, 1), u8x16_shr(lo, 7)));
        v128_store(s, v128_or(v128_and(hi, m80), v128_and(lo, m7f)));
    }
    n
}

#[attune(wrap, import_intrinsics)]
pub(super) fn zjoin_bf16_wasm(_t: Wasm128Token, exp: &[u8], sm: &[u8], dst: &mut [u8]) -> usize {
    let m7f = u8x16_splat(0x7F);
    let m80 = u8x16_splat(0x80);
    let n = exp.len() & !15;
    let (exp_c, _) = exp[..n].as_chunks::<16>();
    let (sm_c, _) = sm[..n].as_chunks::<16>();
    let (d_pairs, _) = dst[..n * 2].as_chunks_mut::<16>().0.as_chunks_mut::<2>();
    for ((e, s), [da, db]) in exp_c.iter().zip(sm_c.iter()).zip(d_pairs.iter_mut()) {
        let ev = v128_load(e);
        let sv = v128_load(s);
        let lo = v128_or(i8x16_shl(ev, 7), v128_and(sv, m7f));
        let hi = v128_or(v128_and(sv, m80), u8x16_shr(ev, 1));
        v128_store(
            da,
            i8x16_shuffle::<0, 16, 1, 17, 2, 18, 3, 19, 4, 20, 5, 21, 6, 22, 7, 23>(lo, hi),
        );
        v128_store(
            db,
            i8x16_shuffle::<8, 24, 9, 25, 10, 26, 11, 27, 12, 28, 13, 29, 14, 30, 15, 31>(lo, hi),
        );
    }
    n
}

#[attune(wrap, import_intrinsics)]
pub(super) fn zsplit_f32_wasm(
    _t: Wasm128Token,
    src: &[u8],
    exp: &mut [u8],
    sm_hi: &mut [u8],
    m_mid: &mut [u8],
    m_lo: &mut [u8],
) -> usize {
    let m7f = u8x16_splat(0x7F);
    let m80 = u8x16_splat(0x80);
    let n = exp.len() & !15;
    let (s_quads, _) = src[..n * 4].as_chunks::<16>().0.as_chunks::<4>();
    let (c_exp, _) = exp[..n].as_chunks_mut::<16>();
    let (c_sm, _) = sm_hi[..n].as_chunks_mut::<16>();
    let (c_mid, _) = m_mid[..n].as_chunks_mut::<16>();
    let (c_lo, _) = m_lo[..n].as_chunks_mut::<16>();
    for (((([s0, s1, s2, s3], de), ds), dm), dl) in s_quads
        .iter()
        .zip(c_exp.iter_mut())
        .zip(c_sm.iter_mut())
        .zip(c_mid.iter_mut())
        .zip(c_lo.iter_mut())
    {
        let v0 = v128_load(s0);
        let v1 = v128_load(s1);
        let v2 = v128_load(s2);
        let v3 = v128_load(s3);
        let ev01 =
            i8x16_shuffle::<0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30>(v0, v1);
        let od01 =
            i8x16_shuffle::<1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31>(v0, v1);
        let ev23 =
            i8x16_shuffle::<0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30>(v2, v3);
        let od23 =
            i8x16_shuffle::<1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31>(v2, v3);

        let p0 =
            i8x16_shuffle::<0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30>(ev01, ev23);
        let p2 =
            i8x16_shuffle::<1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31>(ev01, ev23);
        let p1 =
            i8x16_shuffle::<0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30>(od01, od23);
        let p3 =
            i8x16_shuffle::<1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31>(od01, od23);

        v128_store(de, v128_or(i8x16_add(p3, p3), u8x16_shr(p2, 7)));
        v128_store(ds, v128_or(v128_and(p3, m80), v128_and(p2, m7f)));
        v128_store(dm, p1);
        v128_store(dl, p0);
    }
    n
}

#[attune(wrap, import_intrinsics)]
pub(super) fn zjoin_f32_wasm(
    _t: Wasm128Token,
    exp: &[u8],
    sm_hi: &[u8],
    m_mid: &[u8],
    m_lo: &[u8],
    dst: &mut [u8],
) -> usize {
    let m7f = u8x16_splat(0x7F);
    let m80 = u8x16_splat(0x80);
    let n = exp.len() & !15;
    let (c_exp, _) = exp[..n].as_chunks::<16>();
    let (c_sm, _) = sm_hi[..n].as_chunks::<16>();
    let (c_mid, _) = m_mid[..n].as_chunks::<16>();
    let (c_lo, _) = m_lo[..n].as_chunks::<16>();
    let (d_quads, _) = dst[..n * 4].as_chunks_mut::<16>().0.as_chunks_mut::<4>();
    for ((((se, ss), sm), sl), [d0, d1, d2, d3]) in c_exp
        .iter()
        .zip(c_sm.iter())
        .zip(c_mid.iter())
        .zip(c_lo.iter())
        .zip(d_quads.iter_mut())
    {
        let ev = v128_load(se);
        let sv = v128_load(ss);
        let p1 = v128_load(sm);
        let p0 = v128_load(sl);

        let p2 = v128_or(v128_and(i16x8_shl(ev, 7), m80), v128_and(sv, m7f));
        let p3 = v128_or(v128_and(sv, m80), u8x16_shr(ev, 1));

        let u01_l = i8x16_shuffle::<0, 16, 1, 17, 2, 18, 3, 19, 4, 20, 5, 21, 6, 22, 7, 23>(p0, p1);
        let u01_h =
            i8x16_shuffle::<8, 24, 9, 25, 10, 26, 11, 27, 12, 28, 13, 29, 14, 30, 15, 31>(p0, p1);
        let u23_l = i8x16_shuffle::<0, 16, 1, 17, 2, 18, 3, 19, 4, 20, 5, 21, 6, 22, 7, 23>(p2, p3);
        let u23_h =
            i8x16_shuffle::<8, 24, 9, 25, 10, 26, 11, 27, 12, 28, 13, 29, 14, 30, 15, 31>(p2, p3);

        v128_store(d0, u16x8_shuffle::<0, 8, 1, 9, 2, 10, 3, 11>(u01_l, u23_l));
        v128_store(
            d1,
            u16x8_shuffle::<4, 12, 5, 13, 6, 14, 7, 15>(u01_l, u23_l),
        );
        v128_store(d2, u16x8_shuffle::<0, 8, 1, 9, 2, 10, 3, 11>(u01_h, u23_h));
        v128_store(
            d3,
            u16x8_shuffle::<4, 12, 5, 13, 6, 14, 7, 15>(u01_h, u23_h),
        );
    }
    n
}

#[attune(wrap, import_intrinsics)]
pub(super) fn zigzag_encode_i8_wasm(_t: Wasm128Token, src: &[u8], dst: &mut [u8]) -> usize {
    let n = src.len() & !15;
    let (src_c, _) = src[..n].as_chunks::<16>();
    let (dst_c, _) = dst[..n].as_chunks_mut::<16>();
    for (s, d) in src_c.iter().zip(dst_c.iter_mut()) {
        let v = v128_load(s);
        let sign = i8x16_shr(v, 7);
        v128_store(d, v128_xor(i8x16_add(v, v), sign));
    }
    n
}

#[attune(wrap, import_intrinsics)]
pub(super) fn zigzag_decode_i8_wasm(_t: Wasm128Token, src: &[u8], dst: &mut [u8]) -> usize {
    let zero = u8x16_splat(0);
    let one = u8x16_splat(1);
    let n = src.len() & !15;
    let (src_c, _) = src[..n].as_chunks::<16>();
    let (dst_c, _) = dst[..n].as_chunks_mut::<16>();
    for (s, d) in src_c.iter().zip(dst_c.iter_mut()) {
        let v = v128_load(s);
        let neg = i8x16_sub(zero, v128_and(v, one));
        v128_store(d, v128_xor(u8x16_shr(v, 1), neg));
    }
    n
}

#[attune(wrap, import_intrinsics)]
pub(super) fn delta_encode_u8_wasm(_t: Wasm128Token, src: &[u8], dst: &mut [u8]) -> usize {
    if src.len() < 17 {
        return 0;
    }
    dst[0] = src[0];
    let end = 1 + ((src.len() - 1) & !15);
    let (cur_c, _) = src[1..end].as_chunks::<16>();
    let (prev_c, _) = src[..end - 1].as_chunks::<16>();
    let (dst_c, _) = dst[1..end].as_chunks_mut::<16>();
    for ((cur, prev), d) in cur_c.iter().zip(prev_c.iter()).zip(dst_c.iter_mut()) {
        v128_store(d, i8x16_sub(v128_load(cur), v128_load(prev)));
    }
    end
}

#[attune(wasm128, import_intrinsics)]
#[inline(always)]
fn prefix_sum_u8x16(_t: Wasm128Token, mut v: v128, zero: v128) -> v128 {
    // Contiguous cross-vector ranges `(16 - k)..(32 - k)` lower to single-instruction
    // `vpalignr` on x86-64 V8/JSC and `ext` on ARM64 (unlike non-contiguous `0, 16..`).
    v = i8x16_add(
        v,
        i8x16_shuffle::<15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30>(zero, v),
    );
    v = i8x16_add(
        v,
        i8x16_shuffle::<14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29>(zero, v),
    );
    v = i8x16_add(
        v,
        i8x16_shuffle::<12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27>(zero, v),
    );
    i8x16_add(
        v,
        i8x16_shuffle::<8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23>(zero, v),
    )
}

#[attune(wrap, import_intrinsics)]
pub(super) fn delta_decode_u8_wasm(t: Wasm128Token, src: &[u8], dst: &mut [u8]) -> usize {
    let n = src.len() & !15;
    if n == 0 {
        return 0;
    }
    let zero = u8x16_splat(0);
    let mut carry = zero;
    let (src_c, _) = src[..n].as_chunks::<16>();
    let (dst_c, _) = dst[..n].as_chunks_mut::<16>();
    let (src4, src_rem) = src_c.as_chunks::<4>();
    let (dst4, dst_rem) = dst_c.as_chunks_mut::<4>();
    // Compute 4 independent intra-vector prefix sums + a parallel carry tree so the
    // loop-carried dependency on `carry` is a single `i8x16_add` per 64 bytes.
    for ([s0, s1, s2, s3], [d0, d1, d2, d3]) in src4.iter().zip(dst4.iter_mut()) {
        let p0 = prefix_sum_u8x16(t, v128_load(s0), zero);
        let p1 = prefix_sum_u8x16(t, v128_load(s1), zero);
        let p2 = prefix_sum_u8x16(t, v128_load(s2), zero);
        let p3 = prefix_sum_u8x16(t, v128_load(s3), zero);

        let e0 =
            i8x16_shuffle::<15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15>(p0, p0);
        let e1 =
            i8x16_shuffle::<15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15>(p1, p1);
        let e2 =
            i8x16_shuffle::<15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15>(p2, p2);
        let e3 =
            i8x16_shuffle::<15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15>(p3, p3);

        let e01 = i8x16_add(e0, e1);
        let e23 = i8x16_add(e2, e3);
        let e03 = i8x16_add(e01, e23);

        let c1 = i8x16_add(carry, e0);
        let c2 = i8x16_add(carry, e01);
        let c3 = i8x16_add(c2, e2);

        v128_store(d0, i8x16_add(p0, carry));
        v128_store(d1, i8x16_add(p1, c1));
        v128_store(d2, i8x16_add(p2, c2));
        v128_store(d3, i8x16_add(p3, c3));
        carry = i8x16_add(carry, e03);
    }
    for (s, d) in src_rem.iter().zip(dst_rem.iter_mut()) {
        let p = prefix_sum_u8x16(t, v128_load(s), zero);
        let v = i8x16_add(p, carry);
        carry =
            i8x16_shuffle::<15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15>(v, v);
        v128_store(d, v);
    }
    n
}
