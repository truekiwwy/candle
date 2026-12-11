//! The ggml i-quants (IQ1_S to IQ4_XS): block layouts and exact dequantization, ported from
//! llama.cpp `ggml-quants.c`. They are load-only: `QTensor::quantize` refuses them. CUDA and HIP
//! storage take IQ3_XXS, IQ3_S, IQ4_NL and IQ4_XS blocks as they are, for callers that bring their
//! own kernels, and refuse the others (dequantize or repack first). On the CPU those four dot
//! integer weights with the Q8 activation blocks (AVX2 on x86); the others dequantize each block.

use super::iq_grids::*;
use super::k_quants::{BlockQ8K, BlockQ8_0, GgmlType, QK_K};
use super::GgmlDType;
use half::f16;

pub const QK4_NL: usize = 32;
const IQ1S_DELTA: f32 = 0.125;

#[derive(Debug, Clone, PartialEq)]
#[repr(C)]
pub struct BlockIQ2xxs {
    pub(crate) d: f16,
    pub(crate) qs: [u16; QK_K / 8],
}
const _: () = assert!(std::mem::size_of::<BlockIQ2xxs>() == 66);

#[derive(Debug, Clone, PartialEq)]
#[repr(C)]
pub struct BlockIQ2xs {
    pub(crate) d: f16,
    pub(crate) qs: [u16; QK_K / 8],
    pub(crate) scales: [u8; QK_K / 32],
}
const _: () = assert!(std::mem::size_of::<BlockIQ2xs>() == 74);

#[derive(Debug, Clone, PartialEq)]
#[repr(C)]
pub struct BlockIQ2s {
    pub(crate) d: f16,
    /// Grid indices (low 8 bits) then signs.
    pub(crate) qs: [u8; QK_K / 4],
    pub(crate) qh: [u8; QK_K / 32],
    pub(crate) scales: [u8; QK_K / 32],
}
const _: () = assert!(std::mem::size_of::<BlockIQ2s>() == 82);

#[derive(Debug, Clone, PartialEq)]
#[repr(C)]
pub struct BlockIQ3xxs {
    pub(crate) d: f16,
    /// Grid indices then scales and signs.
    pub(crate) qs: [u8; 3 * QK_K / 8],
}
const _: () = assert!(std::mem::size_of::<BlockIQ3xxs>() == 98);

#[derive(Debug, Clone, PartialEq)]
#[repr(C)]
pub struct BlockIQ3s {
    pub(crate) d: f16,
    pub(crate) qs: [u8; QK_K / 4],
    pub(crate) qh: [u8; QK_K / 32],
    pub(crate) signs: [u8; QK_K / 8],
    pub(crate) scales: [u8; QK_K / 64],
}
const _: () = assert!(std::mem::size_of::<BlockIQ3s>() == 110);

#[derive(Debug, Clone, PartialEq)]
#[repr(C)]
pub struct BlockIQ1s {
    pub(crate) d: f16,
    pub(crate) qs: [u8; QK_K / 8],
    pub(crate) qh: [u16; QK_K / 32],
}
const _: () = assert!(std::mem::size_of::<BlockIQ1s>() == 50);

#[derive(Debug, Clone, PartialEq)]
#[repr(C)]
pub struct BlockIQ1m {
    pub(crate) qs: [u8; QK_K / 8],
    pub(crate) qh: [u8; QK_K / 16],
    /// 3-bit sub-block scales; the f16 block scale is spread over their top nibbles.
    pub(crate) scales: [u8; QK_K / 32],
}
const _: () = assert!(std::mem::size_of::<BlockIQ1m>() == 56);

#[derive(Debug, Clone, PartialEq)]
#[repr(C)]
pub struct BlockIQ4nl {
    pub(crate) d: f16,
    pub(crate) qs: [u8; QK4_NL / 2],
}
const _: () = assert!(std::mem::size_of::<BlockIQ4nl>() == 18);

#[derive(Debug, Clone, PartialEq)]
#[repr(C)]
pub struct BlockIQ4xs {
    pub(crate) d: f16,
    pub(crate) scales_h: u16,
    pub(crate) scales_l: [u8; QK_K / 64],
    pub(crate) qs: [u8; QK_K / 2],
}
const _: () = assert!(std::mem::size_of::<BlockIQ4xs>() == 136);

/// `sum(grid[j] * q8[j])` over 8 values, negated where bit `j` of `signs` is set.
fn signed_dot(grid: &[u8; 8], signs: u8, q8: &[i8]) -> i32 {
    grid.iter()
        .zip(q8)
        .enumerate()
        .map(|(j, (&g, &q))| {
            let v = g as i32 * q as i32;
            if signs & (1 << j) != 0 {
                -v
            } else {
                v
            }
        })
        .sum()
}

/// `sum(kvalues[lo nibble] * q8[j] + kvalues[hi nibble] * q8[j + 16])` over 16 packed bytes.
fn iq4_dot(qs: &[u8], q8: &[i8]) -> i32 {
    qs.iter()
        .enumerate()
        .map(|(j, &q)| {
            KVALUES_IQ4NL[(q & 0xf) as usize] as i32 * q8[j] as i32
                + KVALUES_IQ4NL[(q >> 4) as usize] as i32 * q8[j + 16] as i32
        })
        .sum()
}

/// `y[j] = d * grid[j]`, negated where bit `j` of `signs` is set.
fn signed_grid(y: &mut [f32], d: f32, grid: &[u8], signs: u8) {
    for (j, (y, &g)) in y.iter_mut().zip(grid).enumerate() {
        let v = d * g as f32;
        *y = if signs & (1 << j) != 0 { -v } else { v };
    }
}

/// Two 4-byte grid entries as one row of 8.
fn grid_pair(a: u32, b: u32) -> [u8; 8] {
    let mut g = [0u8; 8];
    g[..4].copy_from_slice(&a.to_le_bytes());
    g[4..].copy_from_slice(&b.to_le_bytes());
    g
}

/// `y[j] = dl * (grid[j] + delta)` over a signed IQ1 grid row.
fn iq1_row(y: &mut [f32], dl: f32, idx: usize, delta: f32) {
    let grid = IQ1S_GRID[idx].to_le_bytes();
    for (y, &g) in y.iter_mut().zip(&grid) {
        *y = dl * (g as i8 as f32 + delta);
    }
}

impl BlockIQ2xxs {
    fn dequant(&self, y: &mut [f32]) {
        let d = self.d.to_f32();
        for (ib, y) in y.chunks_exact_mut(32).enumerate() {
            let q = &self.qs[4 * ib..4 * ib + 4];
            let aux0 = q[0] as u32 | (q[1] as u32) << 16;
            let aux1 = q[2] as u32 | (q[3] as u32) << 16;
            let db = d * (0.5 + (aux1 >> 28) as f32) * 0.25;
            for (l, y) in y.chunks_exact_mut(8).enumerate() {
                let grid = IQ2XXS_GRID[(aux0 >> (8 * l)) as usize & 0xff].to_le_bytes();
                signed_grid(y, db, &grid, KSIGNS_IQ2XS[(aux1 >> (7 * l)) as usize & 127]);
            }
        }
    }
}

impl BlockIQ2xs {
    fn dequant(&self, y: &mut [f32]) {
        let d = self.d.to_f32();
        for (ib, y) in y.chunks_exact_mut(32).enumerate() {
            let s = self.scales[ib];
            let db = [
                d * (0.5 + (s & 0xf) as f32) * 0.25,
                d * (0.5 + (s >> 4) as f32) * 0.25,
            ];
            for (l, y) in y.chunks_exact_mut(8).enumerate() {
                let q = self.qs[4 * ib + l];
                let grid = IQ2XS_GRID[(q & 511) as usize].to_le_bytes();
                signed_grid(y, db[l / 2], &grid, KSIGNS_IQ2XS[(q >> 9) as usize]);
            }
        }
    }
}

impl BlockIQ2s {
    fn dequant(&self, y: &mut [f32]) {
        let d = self.d.to_f32();
        let (qs, signs) = self.qs.split_at(QK_K / 8);
        for (ib, y) in y.chunks_exact_mut(32).enumerate() {
            let s = self.scales[ib];
            let db = [
                d * (0.5 + (s & 0xf) as f32) * 0.25,
                d * (0.5 + (s >> 4) as f32) * 0.25,
            ];
            let qh = self.qh[ib] as usize;
            for (l, y) in y.chunks_exact_mut(8).enumerate() {
                let idx = qs[4 * ib + l] as usize | ((qh << (8 - 2 * l)) & 0x300);
                let grid = IQ2S_GRID[idx].to_le_bytes();
                signed_grid(y, db[l / 2], &grid, signs[4 * ib + l]);
            }
        }
    }
}

impl BlockIQ3xxs {
    fn dequant(&self, y: &mut [f32]) {
        let d = self.d.to_f32();
        let (qs, scales_and_signs) = self.qs.split_at(QK_K / 4);
        for (ib, y) in y.chunks_exact_mut(32).enumerate() {
            let aux = u32::from_le_bytes(scales_and_signs[4 * ib..4 * ib + 4].try_into().unwrap());
            let db = d * (0.5 + (aux >> 28) as f32) * 0.5;
            let qs = &qs[8 * ib..8 * ib + 8];
            for (l, y) in y.chunks_exact_mut(8).enumerate() {
                let grid = grid_pair(
                    IQ3XXS_GRID[qs[2 * l] as usize],
                    IQ3XXS_GRID[qs[2 * l + 1] as usize],
                );
                signed_grid(y, db, &grid, KSIGNS_IQ2XS[(aux >> (7 * l)) as usize & 127]);
            }
        }
    }
}

impl BlockIQ3xxs {
    fn int_dot(&self, y: &BlockQ8K) -> f32 {
        let (qs, scales_and_signs) = self.qs.split_at(QK_K / 4);
        let mut bsum = 0i32;
        for (ib, q8) in y.qs.chunks_exact(32).enumerate() {
            let aux = u32::from_le_bytes(scales_and_signs[4 * ib..4 * ib + 4].try_into().unwrap());
            let qs = &qs[8 * ib..8 * ib + 8];
            let sumi: i32 = q8
                .chunks_exact(8)
                .enumerate()
                .map(|(l, q8)| {
                    let grid = grid_pair(
                        IQ3XXS_GRID[qs[2 * l] as usize],
                        IQ3XXS_GRID[qs[2 * l + 1] as usize],
                    );
                    signed_dot(&grid, KSIGNS_IQ2XS[(aux >> (7 * l)) as usize & 127], q8)
                })
                .sum();
            bsum += sumi * (2 * (aux >> 28) as i32 + 1);
        }
        0.25 * self.d.to_f32() * y.d * bsum as f32
    }
}

impl BlockIQ3s {
    fn int_dot(&self, y: &BlockQ8K) -> f32 {
        let mut bsum = 0i32;
        for (ib, q8) in y.qs.chunks_exact(32).enumerate() {
            let s = (self.scales[ib / 2] >> (4 * (ib % 2))) & 0xf;
            let qh = self.qh[ib] as usize;
            let qs = &self.qs[8 * ib..8 * ib + 8];
            let sumi: i32 = q8
                .chunks_exact(8)
                .enumerate()
                .map(|(l, q8)| {
                    let grid = grid_pair(
                        IQ3S_GRID[qs[2 * l] as usize | ((qh << (8 - 2 * l)) & 256)],
                        IQ3S_GRID[qs[2 * l + 1] as usize | ((qh << (7 - 2 * l)) & 256)],
                    );
                    signed_dot(&grid, self.signs[4 * ib + l], q8)
                })
                .sum();
            bsum += sumi * (1 + 2 * s as i32);
        }
        self.d.to_f32() * y.d * bsum as f32
    }

    fn dequant(&self, y: &mut [f32]) {
        let d = self.d.to_f32();
        for (ib, y) in y.chunks_exact_mut(32).enumerate() {
            let s = (self.scales[ib / 2] >> (4 * (ib % 2))) & 0xf;
            let db = d * (1 + 2 * s as u32) as f32;
            let qh = self.qh[ib] as usize;
            let qs = &self.qs[8 * ib..8 * ib + 8];
            for (l, y) in y.chunks_exact_mut(8).enumerate() {
                let grid = grid_pair(
                    IQ3S_GRID[qs[2 * l] as usize | ((qh << (8 - 2 * l)) & 256)],
                    IQ3S_GRID[qs[2 * l + 1] as usize | ((qh << (7 - 2 * l)) & 256)],
                );
                signed_grid(y, db, &grid, self.signs[4 * ib + l]);
            }
        }
    }
}

impl BlockIQ1s {
    fn dequant(&self, y: &mut [f32]) {
        let d = self.d.to_f32();
        for (ib, y) in y.chunks_exact_mut(32).enumerate() {
            let qh = self.qh[ib] as usize;
            let dl = d * (2 * ((qh >> 12) & 7) + 1) as f32;
            let delta = if qh & 0x8000 != 0 {
                -IQ1S_DELTA
            } else {
                IQ1S_DELTA
            };
            for (l, y) in y.chunks_exact_mut(8).enumerate() {
                let idx = self.qs[4 * ib + l] as usize | (((qh >> (3 * l)) & 7) << 8);
                iq1_row(y, dl, idx, delta);
            }
        }
    }
}

impl BlockIQ1m {
    fn dequant(&self, y: &mut [f32]) {
        let sc: [u16; 4] = std::array::from_fn(|i| {
            u16::from_le_bytes([self.scales[2 * i], self.scales[2 * i + 1]])
        });
        let scale =
            (sc[0] >> 12) | ((sc[1] >> 8) & 0x00f0) | ((sc[2] >> 4) & 0x0f00) | (sc[3] & 0xf000);
        let d = f16::from_bits(scale).to_f32();
        for (ib, y) in y.chunks_exact_mut(32).enumerate() {
            let s = (sc[ib / 2] >> (6 * (ib % 2))) as usize;
            let dl = [
                d * (2 * (s & 7) + 1) as f32,
                d * (2 * ((s >> 3) & 7) + 1) as f32,
            ];
            for (l, y) in y.chunks_exact_mut(8).enumerate() {
                let qh = self.qh[2 * ib + l / 2] as usize;
                let (shift, sign_bit) = if l % 2 == 0 { (8, 0x08) } else { (4, 0x80) };
                let idx = self.qs[4 * ib + l] as usize | ((qh << shift) & 0x700);
                let delta = if qh & sign_bit != 0 {
                    -IQ1S_DELTA
                } else {
                    IQ1S_DELTA
                };
                iq1_row(y, dl[l / 2], idx, delta);
            }
        }
    }
}

impl BlockIQ4nl {
    fn int_dot(&self, y: &BlockQ8_0) -> f32 {
        self.d.to_f32() * y.d.to_f32() * iq4_dot(&self.qs, &y.qs) as f32
    }

    fn dequant(&self, y: &mut [f32]) {
        let d = self.d.to_f32();
        let (lo, hi) = y.split_at_mut(QK4_NL / 2);
        for ((&q, lo), hi) in self.qs.iter().zip(lo).zip(hi) {
            *lo = d * KVALUES_IQ4NL[(q & 0xf) as usize] as f32;
            *hi = d * KVALUES_IQ4NL[(q >> 4) as usize] as f32;
        }
    }
}

impl BlockIQ4xs {
    fn int_dot(&self, y: &BlockQ8K) -> f32 {
        let bsum: i32 =
            y.qs.chunks_exact(32)
                .enumerate()
                .map(|(ib, q8)| {
                    let ls = ((self.scales_l[ib / 2] >> (4 * (ib % 2))) & 0xf) as i32
                        | (((self.scales_h >> (2 * ib)) & 3) as i32) << 4;
                    iq4_dot(&self.qs[16 * ib..16 * ib + 16], q8) * (ls - 32)
                })
                .sum();
        self.d.to_f32() * y.d * bsum as f32
    }

    fn dequant(&self, y: &mut [f32]) {
        let d = self.d.to_f32();
        for (ib, y) in y.chunks_exact_mut(32).enumerate() {
            let ls = ((self.scales_l[ib / 2] >> (4 * (ib % 2))) & 0xf) as i32
                | (((self.scales_h >> (2 * ib)) & 3) as i32) << 4;
            let dl = d * (ls - 32) as f32;
            let (lo, hi) = y.split_at_mut(16);
            for ((&q, lo), hi) in self.qs[16 * ib..16 * ib + 16].iter().zip(lo).zip(hi) {
                *lo = dl * KVALUES_IQ4NL[(q & 0xf) as usize] as f32;
                *hi = dl * KVALUES_IQ4NL[(q >> 4) as usize] as f32;
            }
        }
    }
}

macro_rules! iq_ggml_type {
    ($block:ty, $dtype:ident, $blck:expr, $vec_dot:ty) => {
        iq_ggml_type!(@impl $block, $dtype, $blck, $vec_dot);

        impl $block {
            fn vec_dot_any(n: usize, xs: &[Self], ys: &[$vec_dot]) -> f32 {
                let (mut x, mut y) = ([0f32; $blck], [0f32; $blck]);
                let mut sum = 0f32;
                for (xb, yb) in xs.iter().zip(ys).take(n / $blck) {
                    xb.dequant(&mut x);
                    <$vec_dot>::to_float(std::slice::from_ref(yb), &mut y);
                    sum += x.iter().zip(&y).map(|(a, b)| a * b).sum::<f32>();
                }
                sum
            }

            fn vec_dot_fast(n: usize, xs: &[Self], ys: &[$vec_dot]) -> f32 {
                Self::vec_dot_any(n, xs, ys)
            }
        }
    };
    ($block:ty, $dtype:ident, $blck:expr, $vec_dot:ty, avx = $avx:ident) => {
        iq_ggml_type!(@impl $block, $dtype, $blck, $vec_dot);

        impl $block {
            fn vec_dot_any(n: usize, xs: &[Self], ys: &[$vec_dot]) -> f32 {
                xs.iter()
                    .zip(ys)
                    .take(n / $blck)
                    .map(|(x, y)| x.int_dot(y))
                    .sum()
            }

            fn vec_dot_fast(n: usize, xs: &[Self], ys: &[$vec_dot]) -> f32 {
                #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
                if super::k_quants::has_avx2_fma() {
                    return unsafe { super::avx::$avx(n, xs, ys) };
                }
                Self::vec_dot_any(n, xs, ys)
            }
        }
    };
    (@impl $block:ty, $dtype:ident, $blck:expr, $vec_dot:ty) => {
        impl GgmlType for $block {
            const DTYPE: GgmlDType = GgmlDType::$dtype;
            const BLCK_SIZE: usize = $blck;
            type VecDotType = $vec_dot;

            fn to_float(xs: &[Self], ys: &mut [f32]) {
                for (x, y) in xs.iter().zip(ys.chunks_exact_mut($blck)) {
                    x.dequant(y);
                }
            }

            fn from_float(_xs: &[f32], _ys: &mut [Self]) {
                panic!(
                    "{:?} is load-only: quantizing to it is not supported",
                    Self::DTYPE
                )
            }

            fn vec_dot(n: usize, xs: &[Self], ys: &[Self::VecDotType]) -> f32 {
                Self::vec_dot_fast(n, xs, ys)
            }

            fn vec_dot_unopt(n: usize, xs: &[Self], ys: &[Self::VecDotType]) -> f32 {
                Self::vec_dot_any(n, xs, ys)
            }
        }
    };
}

iq_ggml_type!(BlockIQ2xxs, IQ2XXS, QK_K, BlockQ8K);
iq_ggml_type!(BlockIQ2xs, IQ2XS, QK_K, BlockQ8K);
iq_ggml_type!(BlockIQ2s, IQ2S, QK_K, BlockQ8K);
iq_ggml_type!(
    BlockIQ3xxs,
    IQ3XXS,
    QK_K,
    BlockQ8K,
    avx = vec_dot_iq3xxs_q8k
);
iq_ggml_type!(BlockIQ3s, IQ3S, QK_K, BlockQ8K, avx = vec_dot_iq3s_q8k);
iq_ggml_type!(BlockIQ1s, IQ1S, QK_K, BlockQ8K);
iq_ggml_type!(BlockIQ1m, IQ1M, QK_K, BlockQ8K);
iq_ggml_type!(
    BlockIQ4nl,
    IQ4NL,
    QK4_NL,
    BlockQ8_0,
    avx = vec_dot_iq4nl_q8_0
);
iq_ggml_type!(BlockIQ4xs, IQ4XS, QK_K, BlockQ8K, avx = vec_dot_iq4xs_q8k);

#[cfg(test)]
mod tests {
    use super::GgmlType;
    use crate::quantized::{GgmlDType, QMatMul, QStorage, QTensor};
    use crate::{Device, Module, Result, Tensor};
    use std::borrow::Cow;

    /// llama.cpp `dequantize_row_*` on the blocks of `random_row`: 16 samples (stride 17) and
    /// `sum(y[i] * (i + 1))` of one 256-element row.
    #[rustfmt::skip]
    const REFERENCE: [(GgmlDType, [f32; 16], f64); 9] = [
        (GgmlDType::IQ2XXS, [-4.68635559, -1.49963379, 1.69958496, 1.69958496, -2.69934082, -2.69934082, 1.61210632, -0.299926758, -9.13526917, -1.69958496, 1.89953613, -10.2100067, 10.2100067, 1.89953613, 2.81181335, -4.83631897], -1373.464599609375),
        (GgmlDType::IQ2XS, [-2.29943848, 14.5089569, 14.5089569, -9.68513489, -1.09973145, 7.18574524, -0.299926758, -0.49987793, 1.61210632, 1.56211853, -1.49963379, 1.49963379, 3.76158142, -3.09924316, -1.56211853, -2.29943848], 22240.05647277832),
        (GgmlDType::IQ3XXS, [2.29943848, -6.89831543, 9.89758301, 11.6971436, 27.8931885, -21.6947021, 6.29846191, -14.6964111, 25.2938232, 2.29943848, 9.89758301, -3.29919434, 0.899780273, 3.29919434, -1.49963379, -0.299926758], -3742.885986328125),
        (GgmlDType::IQ1S, [-0.0624847412, -0.562362671, -0.0624847412, -0.0624847412, -0.112472534, -0.0124969482, -0.962265015, 1.23719788, 0.262435913, -0.0374908447, -1.13722229, -1.13722229, -0.0624847412, -0.0624847412, 0.0374908447, -0.262435913], 248.7392578125),
        (GgmlDType::IQ4NL, [-0.999755859, -12.6968994, -2.19946289, 6.89831543, -8.29797363, 5.29870605, -4.89880371, 8.89782715, 3.79907227, -4.89880371, 5.29870605, 8.89782715, 0.0999755859, -4.89880371, 6.89831543, 6.89831543], 408.8001708984375),
        (GgmlDType::IQ3S, [8.09802246, -4.49890137, 18.8953857, 10.4974365, -5.49865723, -1.09973145, -12.4969482, -22.4945068, 22.4945068, 4.49890137, 21.6947021, -3.09924316, -15.4962158, 21.6947021, -1.49963379, -0.899780273], -19275.892822265625),
        (GgmlDType::IQ2S, [-2.29943848, -0.899780273, 4.68635559, 5.93605042, -1.69958496, 3.09924316, -0.299926758, 8.06053162, 1.61210632, -3.76158142, 4.06150818, -2.89929199, -2.49938965, -1.69958496, -16.658432, -9.06028748], -7220.9616394042969),
        (GgmlDType::IQ4XS, [218.34668, -79.7805176, 115.671753, 49.3879395, 8.79785156, -9.99755859, -16.5959473, 7.59814453, -0.0, -0.0, -0.0, 0.0, 2.79931641, 316.322754, -270.333984, 33.791748], -380972.86633300781),
        (GgmlDType::IQ1M, [0.0374908447, -0.337417603, -0.612350464, -1.46214294, -0.137466431, -0.137466431, 0.612350464, 0.112472534, 1.23719788, 0.137466431, -0.337417603, 0.787307739, 0.162460327, 0.0874786377, 1.68708801, 0.0124969482], 4438.1162109375),
    ];

    /// One 256-element row of LCG bytes seeded with the type id, every f16 scale set to 0x2E66.
    fn random_row(dtype: GgmlDType) -> Vec<u8> {
        let mut lcg = dtype.to_u32() as u64;
        let len = 256 / dtype.block_size() * dtype.type_size();
        let mut row: Vec<u8> = (0..len)
            .map(|_| {
                lcg = lcg
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                (lcg >> 56) as u8
            })
            .collect();
        for block in row.chunks_exact_mut(dtype.type_size()) {
            if dtype == GgmlDType::IQ1M {
                // The scale rides the top nibbles of the four u16 of `scales` (offset 48).
                for (i, nibble) in [0x6u8, 0x6, 0xE, 0x2].into_iter().enumerate() {
                    block[49 + 2 * i] = (block[49 + 2 * i] & 0x0f) | nibble << 4;
                }
            } else {
                block[..2].copy_from_slice(&[0x66, 0x2e]);
            }
        }
        row
    }

    fn iq_tensor(dtype: GgmlDType, rows: usize) -> Result<QTensor> {
        let data: Vec<u8> = (0..rows).flat_map(|_| random_row(dtype)).collect();
        let storage = QStorage::from_data(Cow::Owned(data), &Device::Cpu, dtype)?;
        QTensor::new(storage, (rows, 256))
    }

    #[test]
    fn i_quants_dequantize_like_ggml() -> Result<()> {
        for (dtype, samples, checksum) in REFERENCE {
            let y = iq_tensor(dtype, 1)?
                .dequantize(&Device::Cpu)?
                .flatten_all()?
                .to_vec1::<f32>()?;
            let got: Vec<f32> = y.iter().step_by(17).copied().collect();
            assert_eq!(got, samples, "{dtype:?}");
            let sum: f64 = y
                .iter()
                .enumerate()
                .map(|(i, &v)| v as f64 * (i + 1) as f64)
                .sum();
            assert_eq!(sum, checksum, "{dtype:?}");
        }
        Ok(())
    }

    #[test]
    fn i_quant_matmul_matches_the_dequantized_weights() -> Result<()> {
        let dev = Device::Cpu;
        // Fixed activations: the CPU device ignores `set_seed`, so `randn` made the test flaky.
        let mut lcg = 0xac7_u64;
        let values: Vec<f32> = (0..3 * 256)
            .map(|_| {
                lcg = lcg
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                (lcg >> 40) as f32 / (1u32 << 23) as f32 - 1.0
            })
            .collect();
        let x = Tensor::from_vec(values, (3, 256), &dev)?;
        for (dtype, _, _) in REFERENCE {
            let w = iq_tensor(dtype, 4)?;
            let reference = x.matmul(&w.dequantize(&dev)?.t()?)?;
            let got = QMatMul::from_qtensor(w)?.forward(&x)?;
            let err = (got - &reference)?
                .sqr()?
                .sum_all()?
                .to_scalar::<f32>()?
                .sqrt();
            let norm = reference.sqr()?.sum_all()?.to_scalar::<f32>()?.sqrt();
            // The activations go through Q8_K (Q8_0 for IQ4_NL): about 1% relative error.
            assert!(
                err / norm < 0.02,
                "{dtype:?}: relative error {}",
                err / norm
            );
        }
        Ok(())
    }

    /// The SIMD and the integer dot products agree, and both match the dequantized weights.
    #[test]
    fn i_quant_dot_products_agree() -> Result<()> {
        fn check<T: GgmlType>(blocks: &[T], x: &[f32]) -> Result<()> {
            let n = x.len();
            let mut q8 = vec![T::VecDotType::zeros(); n / T::VecDotType::BLCK_SIZE];
            T::VecDotType::from_float(x, &mut q8);
            let fast = T::vec_dot(n, blocks, &q8);
            let int = T::vec_dot_unopt(n, blocks, &q8);
            let mut w = vec![0f32; n];
            T::to_float(blocks, &mut w);
            let mut y = vec![0f32; n];
            T::VecDotType::to_float(&q8, &mut y);
            let exact: f32 = w.iter().zip(&y).map(|(a, b)| a * b).sum();
            let scale = w.iter().zip(&y).map(|(a, b)| (a * b).abs()).sum::<f32>();
            assert!(
                (fast - int).abs() <= 1e-5 * scale,
                "{:?}: {fast} vs {int}",
                T::DTYPE
            );
            assert!(
                (int - exact).abs() <= 1e-5 * scale,
                "{:?}: {int} vs {exact}",
                T::DTYPE
            );
            Ok(())
        }
        let x: Vec<f32> = (0..1024)
            .map(|i| ((i * 37 % 101) as f32 - 50.0) / 7.0)
            .collect();
        let blocks =
            |dtype: GgmlDType| -> Vec<u8> { (0..4).flat_map(|_| random_row(dtype)).collect() };
        fn cast<T: GgmlType>(bytes: &[u8]) -> Vec<T> {
            let mut out = vec![T::zeros(); bytes.len() / std::mem::size_of::<T>()];
            assert_eq!(out.len() * std::mem::size_of::<T>(), bytes.len());
            // SAFETY: the i-quant blocks are `repr(C)` plain-data structs and `out` holds exactly
            // `bytes.len()` bytes.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    bytes.as_ptr(),
                    out.as_mut_ptr() as *mut u8,
                    bytes.len(),
                )
            };
            out
        }
        let iq3xxs = blocks(GgmlDType::IQ3XXS);
        check::<super::BlockIQ3xxs>(&cast(&iq3xxs), &x)?;
        let iq3s = blocks(GgmlDType::IQ3S);
        check::<super::BlockIQ3s>(&cast(&iq3s), &x)?;
        let iq4nl = blocks(GgmlDType::IQ4NL);
        check::<super::BlockIQ4nl>(&cast(&iq4nl), &x)?;
        let iq4xs = blocks(GgmlDType::IQ4XS);
        check::<super::BlockIQ4xs>(&cast(&iq4xs), &x)?;
        Ok(())
    }

    /// The vec_dot fallback of `indexed_gemv` reads each pair's own expert: every row gets its
    /// own block scale, so a wrong expert or row shows up as a large error.
    #[test]
    fn indexed_gemv_reads_the_routed_experts() -> Result<()> {
        let (experts, n_out, k) = (3, 4, 256);
        let dev = Device::Cpu;
        for dtype in [GgmlDType::IQ3XXS, GgmlDType::IQ4XS] {
            let mut data = Vec::new();
            for r in 0..experts * n_out {
                let mut row = random_row(dtype);
                let scale = half::f16::from_f32(0.01 * (r + 1) as f32).to_le_bytes();
                for block in row.chunks_exact_mut(dtype.type_size()) {
                    block[..2].copy_from_slice(&scale);
                }
                data.extend(row);
            }
            let storage = QStorage::from_data(Cow::Owned(data), &dev, dtype)?;
            let w = QTensor::new(storage, (experts, n_out, k))?;
            let values: Vec<f32> = (0..2 * k)
                .map(|i| ((i * 29 % 61) as f32 - 30.0) / 9.0)
                .collect();
            let x = Tensor::from_vec(values, (2, 1, k), &dev)?;
            let ids = Tensor::new(&[[2u32, 0], [1, 2]], &dev)?;
            let got = w.indexed_gemv(&x, &ids)?.expect("served on the CPU");
            let wd = w.dequantize(&dev)?;
            let mut want = Vec::new();
            for (t, pair) in [[2usize, 0], [1, 2]].iter().enumerate() {
                for &e in pair {
                    want.push(x.get(t)?.matmul(&wd.get(e)?.t()?)?);
                }
            }
            let want = Tensor::cat(&want, 0)?.reshape((2, 2, n_out))?;
            let err = (&got - &want)?.sqr()?.sum_all()?.to_scalar::<f32>()?.sqrt();
            let norm = want.sqr()?.sum_all()?.to_scalar::<f32>()?.sqrt();
            assert!(
                err / norm < 0.02,
                "{dtype:?}: relative error {}",
                err / norm
            );
        }
        Ok(())
    }

    #[test]
    fn quantizing_to_an_i_quant_is_refused() -> Result<()> {
        let x = Tensor::zeros((4, 256), crate::DType::F32, &Device::Cpu)?;
        let err = QTensor::quantize(&x, GgmlDType::IQ4XS).unwrap_err();
        assert!(err.to_string().contains("load-only"), "{err}");
        Ok(())
    }
}
