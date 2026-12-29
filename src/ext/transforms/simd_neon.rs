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

//! Pure safe-Rust ARM64 NEON (`NeonToken`) kernels for `ext::transforms`:
//! `bss2`, `bss4`, `bss8`, `zsplit_bf16`, `zsplit_f32`, `zigzag_i8`, `delta_u8`.

use archmage::prelude::*;

#[attune(wrap, import_intrinsics)]
pub(super) fn bss2_encode_neon(_t: NeonToken, src: &[u8], lo: &mut [u8], hi: &mut [u8]) -> usize {
    let n = lo.len() & !15;
    let (s_pairs, _) = src[..n * 2].as_chunks::<16>().0.as_chunks::<2>();
    let (lo_c, _) = lo[..n].as_chunks_mut::<16>();
    let (hi_c, _) = hi[..n].as_chunks_mut::<16>();
    for (([sa, sb], l), h) in s_pairs.iter().zip(lo_c.iter_mut()).zip(hi_c.iter_mut()) {
        let a = vld1q_u8(sa);
        let b = vld1q_u8(sb);
        vst1q_u8(l, vuzp1q_u8(a, b));
        vst1q_u8(h, vuzp2q_u8(a, b));
    }
    n
}

#[attune(wrap, import_intrinsics)]
pub(super) fn bss2_decode_neon(_t: NeonToken, lo: &[u8], hi: &[u8], dst: &mut [u8]) -> usize {
    let n = lo.len() & !15;
    let (lo_c, _) = lo[..n].as_chunks::<16>();
    let (hi_c, _) = hi[..n].as_chunks::<16>();
    let (d_pairs, _) = dst[..n * 2].as_chunks_mut::<16>().0.as_chunks_mut::<2>();
    for ((l, h), [da, db]) in lo_c.iter().zip(hi_c.iter()).zip(d_pairs.iter_mut()) {
        let lv = vld1q_u8(l);
        let hv = vld1q_u8(h);
        vst1q_u8(da, vzip1q_u8(lv, hv));
        vst1q_u8(db, vzip2q_u8(lv, hv));
    }
    n
}

#[attune(wrap, import_intrinsics)]
pub(super) fn bss4_encode_neon(
    _t: NeonToken,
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
        let v0 = vld1q_u8(s0);
        let v1 = vld1q_u8(s1);
        let v2 = vld1q_u8(s2);
        let v3 = vld1q_u8(s3);
        let ev01 = vuzp1q_u8(v0, v1);
        let od01 = vuzp2q_u8(v0, v1);
        let ev23 = vuzp1q_u8(v2, v3);
        let od23 = vuzp2q_u8(v2, v3);
        vst1q_u8(d0, vuzp1q_u8(ev01, ev23));
        vst1q_u8(d2, vuzp2q_u8(ev01, ev23));
        vst1q_u8(d1, vuzp1q_u8(od01, od23));
        vst1q_u8(d3, vuzp2q_u8(od01, od23));
    }
    n
}

#[attune(wrap, import_intrinsics)]
pub(super) fn bss4_decode_neon(
    _t: NeonToken,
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
        let p0 = vld1q_u8(s0);
        let p1 = vld1q_u8(s1);
        let p2 = vld1q_u8(s2);
        let p3 = vld1q_u8(s3);
        let u01_lo = vreinterpretq_u16_u8(vzip1q_u8(p0, p1));
        let u01_hi = vreinterpretq_u16_u8(vzip2q_u8(p0, p1));
        let u23_lo = vreinterpretq_u16_u8(vzip1q_u8(p2, p3));
        let u23_hi = vreinterpretq_u16_u8(vzip2q_u8(p2, p3));
        vst1q_u8(d0, vreinterpretq_u8_u16(vzip1q_u16(u01_lo, u23_lo)));
        vst1q_u8(d1, vreinterpretq_u8_u16(vzip2q_u16(u01_lo, u23_lo)));
        vst1q_u8(d2, vreinterpretq_u8_u16(vzip1q_u16(u01_hi, u23_hi)));
        vst1q_u8(d3, vreinterpretq_u8_u16(vzip2q_u16(u01_hi, u23_hi)));
    }
    n
}

#[attune(wrap, import_intrinsics)]
pub(super) fn bss8_encode_neon(_t: NeonToken, src: &[u8], planes: &mut [&mut [u8]; 8]) -> usize {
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
        let v0 = vld1q_u8(s0);
        let v1 = vld1q_u8(s1);
        let v2 = vld1q_u8(s2);
        let v3 = vld1q_u8(s3);
        let v4 = vld1q_u8(s4);
        let v5 = vld1q_u8(s5);
        let v6 = vld1q_u8(s6);
        let v7 = vld1q_u8(s7);

        let e01 = vuzp1q_u8(v0, v1);
        let o01 = vuzp2q_u8(v0, v1);
        let e23 = vuzp1q_u8(v2, v3);
        let o23 = vuzp2q_u8(v2, v3);
        let e45 = vuzp1q_u8(v4, v5);
        let o45 = vuzp2q_u8(v4, v5);
        let e67 = vuzp1q_u8(v6, v7);
        let o67 = vuzp2q_u8(v6, v7);

        let p04_a = vuzp1q_u8(e01, e23);
        let p26_a = vuzp2q_u8(e01, e23);
        let p04_b = vuzp1q_u8(e45, e67);
        let p26_b = vuzp2q_u8(e45, e67);

        let p15_a = vuzp1q_u8(o01, o23);
        let p37_a = vuzp2q_u8(o01, o23);
        let p15_b = vuzp1q_u8(o45, o67);
        let p37_b = vuzp2q_u8(o45, o67);

        vst1q_u8(&mut c0[j], vuzp1q_u8(p04_a, p04_b));
        vst1q_u8(&mut c4[j], vuzp2q_u8(p04_a, p04_b));
        vst1q_u8(&mut c2[j], vuzp1q_u8(p26_a, p26_b));
        vst1q_u8(&mut c6[j], vuzp2q_u8(p26_a, p26_b));
        vst1q_u8(&mut c1[j], vuzp1q_u8(p15_a, p15_b));
        vst1q_u8(&mut c5[j], vuzp2q_u8(p15_a, p15_b));
        vst1q_u8(&mut c3[j], vuzp1q_u8(p37_a, p37_b));
        vst1q_u8(&mut c7[j], vuzp2q_u8(p37_a, p37_b));
    }
    n
}

#[attune(wrap, import_intrinsics)]
pub(super) fn bss8_decode_neon(_t: NeonToken, planes: [&[u8]; 8], dst: &mut [u8]) -> usize {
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
        let p0 = vld1q_u8(&c0[j]);
        let p1 = vld1q_u8(&c1[j]);
        let p2 = vld1q_u8(&c2[j]);
        let p3 = vld1q_u8(&c3[j]);
        let p4 = vld1q_u8(&c4[j]);
        let p5 = vld1q_u8(&c5[j]);
        let p6 = vld1q_u8(&c6[j]);
        let p7 = vld1q_u8(&c7[j]);

        let u01_l = vreinterpretq_u16_u8(vzip1q_u8(p0, p1));
        let u01_h = vreinterpretq_u16_u8(vzip2q_u8(p0, p1));
        let u23_l = vreinterpretq_u16_u8(vzip1q_u8(p2, p3));
        let u23_h = vreinterpretq_u16_u8(vzip2q_u8(p2, p3));
        let u45_l = vreinterpretq_u16_u8(vzip1q_u8(p4, p5));
        let u45_h = vreinterpretq_u16_u8(vzip2q_u8(p4, p5));
        let u67_l = vreinterpretq_u16_u8(vzip1q_u8(p6, p7));
        let u67_h = vreinterpretq_u16_u8(vzip2q_u8(p6, p7));

        let lo0 = vreinterpretq_u32_u16(vzip1q_u16(u01_l, u23_l));
        let lo1 = vreinterpretq_u32_u16(vzip2q_u16(u01_l, u23_l));
        let lo2 = vreinterpretq_u32_u16(vzip1q_u16(u01_h, u23_h));
        let lo3 = vreinterpretq_u32_u16(vzip2q_u16(u01_h, u23_h));
        let hi0 = vreinterpretq_u32_u16(vzip1q_u16(u45_l, u67_l));
        let hi1 = vreinterpretq_u32_u16(vzip2q_u16(u45_l, u67_l));
        let hi2 = vreinterpretq_u32_u16(vzip1q_u16(u45_h, u67_h));
        let hi3 = vreinterpretq_u32_u16(vzip2q_u16(u45_h, u67_h));

        let [d0, d1, d2, d3, d4, d5, d6, d7] = &mut d_octs[j];
        vst1q_u8(d0, vreinterpretq_u8_u32(vzip1q_u32(lo0, hi0)));
        vst1q_u8(d1, vreinterpretq_u8_u32(vzip2q_u32(lo0, hi0)));
        vst1q_u8(d2, vreinterpretq_u8_u32(vzip1q_u32(lo1, hi1)));
        vst1q_u8(d3, vreinterpretq_u8_u32(vzip2q_u32(lo1, hi1)));
        vst1q_u8(d4, vreinterpretq_u8_u32(vzip1q_u32(lo2, hi2)));
        vst1q_u8(d5, vreinterpretq_u8_u32(vzip2q_u32(lo2, hi2)));
        vst1q_u8(d6, vreinterpretq_u8_u32(vzip1q_u32(lo3, hi3)));
        vst1q_u8(d7, vreinterpretq_u8_u32(vzip2q_u32(lo3, hi3)));
    }
    n
}

#[attune(wrap, import_intrinsics)]
pub(super) fn zsplit_bf16_neon(_t: NeonToken, src: &[u8], exp: &mut [u8], sm: &mut [u8]) -> usize {
    let m80 = vdupq_n_u8(0x80);
    let n = exp.len() & !15;
    let (s_pairs, _) = src[..n * 2].as_chunks::<16>().0.as_chunks::<2>();
    let (exp_c, _) = exp[..n].as_chunks_mut::<16>();
    let (sm_c, _) = sm[..n].as_chunks_mut::<16>();
    for (([sa, sb], e), s) in s_pairs.iter().zip(exp_c.iter_mut()).zip(sm_c.iter_mut()) {
        let a = vld1q_u8(sa);
        let b = vld1q_u8(sb);
        let lo = vuzp1q_u8(a, b);
        let hi = vuzp2q_u8(a, b);
        vst1q_u8(e, vsriq_n_u8::<7>(vaddq_u8(hi, hi), lo));
        vst1q_u8(s, vbslq_u8(m80, hi, lo));
    }
    n
}

#[attune(wrap, import_intrinsics)]
pub(super) fn zjoin_bf16_neon(_t: NeonToken, exp: &[u8], sm: &[u8], dst: &mut [u8]) -> usize {
    let n = exp.len() & !15;
    let (exp_c, _) = exp[..n].as_chunks::<16>();
    let (sm_c, _) = sm[..n].as_chunks::<16>();
    let (d_pairs, _) = dst[..n * 2].as_chunks_mut::<16>().0.as_chunks_mut::<2>();
    for ((e, s), [da, db]) in exp_c.iter().zip(sm_c.iter()).zip(d_pairs.iter_mut()) {
        let ev = vld1q_u8(e);
        let sv = vld1q_u8(s);
        let lo = vsliq_n_u8::<7>(sv, ev);
        let hi = vsriq_n_u8::<1>(sv, ev);
        vst1q_u8(da, vzip1q_u8(lo, hi));
        vst1q_u8(db, vzip2q_u8(lo, hi));
    }
    n
}

#[attune(wrap, import_intrinsics)]
pub(super) fn zsplit_f32_neon(
    _t: NeonToken,
    src: &[u8],
    exp: &mut [u8],
    sm_hi: &mut [u8],
    m_mid: &mut [u8],
    m_lo: &mut [u8],
) -> usize {
    let m80 = vdupq_n_u8(0x80);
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
        let v0 = vld1q_u8(s0);
        let v1 = vld1q_u8(s1);
        let v2 = vld1q_u8(s2);
        let v3 = vld1q_u8(s3);
        let ev01 = vuzp1q_u8(v0, v1);
        let od01 = vuzp2q_u8(v0, v1);
        let ev23 = vuzp1q_u8(v2, v3);
        let od23 = vuzp2q_u8(v2, v3);

        let p0 = vuzp1q_u8(ev01, ev23); // m_lo
        let p2 = vuzp2q_u8(ev01, ev23); // [e0:1 | m_hi:7]
        let p1 = vuzp1q_u8(od01, od23); // m_mid
        let p3 = vuzp2q_u8(od01, od23); // [s:1 | e7..1:7]

        vst1q_u8(de, vsriq_n_u8::<7>(vaddq_u8(p3, p3), p2));
        vst1q_u8(ds, vbslq_u8(m80, p3, p2));
        vst1q_u8(dm, p1);
        vst1q_u8(dl, p0);
    }
    n
}

#[attune(wrap, import_intrinsics)]
pub(super) fn zjoin_f32_neon(
    _t: NeonToken,
    exp: &[u8],
    sm_hi: &[u8],
    m_mid: &[u8],
    m_lo: &[u8],
    dst: &mut [u8],
) -> usize {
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
        let ev = vld1q_u8(se);
        let sv = vld1q_u8(ss);
        let p1 = vld1q_u8(sm);
        let p0 = vld1q_u8(sl);

        let p2 = vsliq_n_u8::<7>(sv, ev);
        let p3 = vsriq_n_u8::<1>(sv, ev);

        let u01_lo = vreinterpretq_u16_u8(vzip1q_u8(p0, p1));
        let u01_hi = vreinterpretq_u16_u8(vzip2q_u8(p0, p1));
        let u23_lo = vreinterpretq_u16_u8(vzip1q_u8(p2, p3));
        let u23_hi = vreinterpretq_u16_u8(vzip2q_u8(p2, p3));

        vst1q_u8(d0, vreinterpretq_u8_u16(vzip1q_u16(u01_lo, u23_lo)));
        vst1q_u8(d1, vreinterpretq_u8_u16(vzip2q_u16(u01_lo, u23_lo)));
        vst1q_u8(d2, vreinterpretq_u8_u16(vzip1q_u16(u01_hi, u23_hi)));
        vst1q_u8(d3, vreinterpretq_u8_u16(vzip2q_u16(u01_hi, u23_hi)));
    }
    n
}

#[attune(wrap, import_intrinsics)]
pub(super) fn zigzag_encode_i8_neon(_t: NeonToken, src: &[u8], dst: &mut [u8]) -> usize {
    let n = src.len() & !15;
    let (src_c, _) = src[..n].as_chunks::<16>();
    let (dst_c, _) = dst[..n].as_chunks_mut::<16>();
    for (s, d) in src_c.iter().zip(dst_c.iter_mut()) {
        let v = vld1q_u8(s);
        let sign = vreinterpretq_u8_s8(vshrq_n_s8::<7>(vreinterpretq_s8_u8(v)));
        vst1q_u8(d, veorq_u8(vaddq_u8(v, v), sign));
    }
    n
}

#[attune(wrap, import_intrinsics)]
pub(super) fn zigzag_decode_i8_neon(_t: NeonToken, src: &[u8], dst: &mut [u8]) -> usize {
    let zero = vdupq_n_u8(0);
    let one = vdupq_n_u8(1);
    let n = src.len() & !15;
    let (src_c, _) = src[..n].as_chunks::<16>();
    let (dst_c, _) = dst[..n].as_chunks_mut::<16>();
    for (s, d) in src_c.iter().zip(dst_c.iter_mut()) {
        let v = vld1q_u8(s);
        let neg = vsubq_u8(zero, vandq_u8(v, one));
        vst1q_u8(d, veorq_u8(vshrq_n_u8::<1>(v), neg));
    }
    n
}

#[attune(wrap, import_intrinsics)]
pub(super) fn delta_encode_u8_neon(_t: NeonToken, src: &[u8], dst: &mut [u8]) -> usize {
    if src.len() < 17 {
        return 0;
    }
    dst[0] = src[0];
    let end = 1 + ((src.len() - 1) & !15);
    let (cur_c, _) = src[1..end].as_chunks::<16>();
    let (prev_c, _) = src[..end - 1].as_chunks::<16>();
    let (dst_c, _) = dst[1..end].as_chunks_mut::<16>();
    for ((cur, prev), d) in cur_c.iter().zip(prev_c.iter()).zip(dst_c.iter_mut()) {
        vst1q_u8(d, vsubq_u8(vld1q_u8(cur), vld1q_u8(prev)));
    }
    end
}

#[attune(neon, import_intrinsics)]
#[inline(always)]
fn prefix_sum_u8x16(_t: NeonToken, mut v: uint8x16_t, zero: uint8x16_t) -> uint8x16_t {
    v = vaddq_u8(v, vextq_u8::<15>(zero, v));
    v = vaddq_u8(v, vextq_u8::<14>(zero, v));
    v = vaddq_u8(v, vextq_u8::<12>(zero, v));
    vaddq_u8(v, vextq_u8::<8>(zero, v))
}

#[attune(wrap, import_intrinsics)]
pub(super) fn delta_decode_u8_neon(t: NeonToken, src: &[u8], dst: &mut [u8]) -> usize {
    let n = src.len() & !15;
    if n == 0 {
        return 0;
    }
    let zero = vdupq_n_u8(0);
    let mut carry = zero;
    let (src_c, _) = src[..n].as_chunks::<16>();
    let (dst_c, _) = dst[..n].as_chunks_mut::<16>();
    let (src4, src_rem) = src_c.as_chunks::<4>();
    let (dst4, dst_rem) = dst_c.as_chunks_mut::<4>();
    // 4-way parallel prefix sum + carry tree: loop-carried dependency on `carry` is
    // a single `vaddq_u8` per 64 bytes instead of a 16-byte serial chain.
    for ([s0, s1, s2, s3], [d0, d1, d2, d3]) in src4.iter().zip(dst4.iter_mut()) {
        let p0 = prefix_sum_u8x16(t, vld1q_u8(s0), zero);
        let p1 = prefix_sum_u8x16(t, vld1q_u8(s1), zero);
        let p2 = prefix_sum_u8x16(t, vld1q_u8(s2), zero);
        let p3 = prefix_sum_u8x16(t, vld1q_u8(s3), zero);

        let e0 = vdupq_laneq_u8::<15>(p0);
        let e1 = vdupq_laneq_u8::<15>(p1);
        let e2 = vdupq_laneq_u8::<15>(p2);
        let e3 = vdupq_laneq_u8::<15>(p3);

        let e01 = vaddq_u8(e0, e1);
        let e23 = vaddq_u8(e2, e3);
        let e03 = vaddq_u8(e01, e23);

        let c1 = vaddq_u8(carry, e0);
        let c2 = vaddq_u8(carry, e01);
        let c3 = vaddq_u8(c2, e2);

        vst1q_u8(d0, vaddq_u8(p0, carry));
        vst1q_u8(d1, vaddq_u8(p1, c1));
        vst1q_u8(d2, vaddq_u8(p2, c2));
        vst1q_u8(d3, vaddq_u8(p3, c3));
        carry = vaddq_u8(carry, e03);
    }
    for (s, d) in src_rem.iter().zip(dst_rem.iter_mut()) {
        let v = vaddq_u8(prefix_sum_u8x16(t, vld1q_u8(s), zero), carry);
        carry = vdupq_laneq_u8::<15>(v);
        vst1q_u8(d, v);
    }
    n
}
