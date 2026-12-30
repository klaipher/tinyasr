//! Matrix kernels. Float: the micro-kernel is explicit NEON on aarch64; elsewhere it is written so LLVM
//! auto-vectorizes it (SIMD128 on wasm, SSE on x86-64); with the `accelerate` feature on Apple targets, `Packed`
//! products go to Accelerate instead (`accelerate.rs`). Integer weights (`Quant`): see below.

use alloc::vec;
use alloc::vec::Vec;

#[cfg(not(feature = "std"))]
use crate::compat::F32Ext;

// Micro-kernel tile: MR rows x NR columns of accumulators. aarch64 has 32 vector registers
// (4x16 = 16 accumulators); wasm SIMD / x86-64 SSE have 16 (2x16 = 8).
const NR: usize = 16; // output columns per panel
#[cfg(all(target_arch = "arm", any(target_os = "android", target_os = "linux")))]
const MR: usize = 2; // output rows per micro-kernel call (16 q registers: 2x16 = 8 accumulators)
#[cfg(target_arch = "aarch64")]
const MR: usize = 5; // output rows per micro-kernel call (5 x 4 sums + 5 rows of `a` + 4 of the panel: 29 of 32 q registers)
#[cfg(not(any(target_arch = "aarch64", all(target_arch = "arm", any(target_os = "android", target_os = "linux")))))]
const MR: usize = 6; // output rows per micro-kernel call
const MB: usize = 64; // rows per cache block
/// Rows up to which x86-64 multiplies integer weights widened in registers (more: widened once per cache block).
#[cfg(target_arch = "x86_64")]
const SMALL: usize = 16;

#[cfg(all(feature = "accelerate", target_vendor = "apple"))]
mod accelerate;

mod elementwise;
pub use elementwise::{sigmoid_inplace, silu, softmax, sum_diff_sq, sum_sq, swoosh};
#[cfg(target_arch = "aarch64")]
mod reg;
#[cfg(target_arch = "x86_64")]
mod reg_x86;
mod view;
#[cfg(target_arch = "aarch64")]
use view::{Table, TableMut, array, array_mut};

#[cfg(all(target_arch = "aarch64", target_vendor = "apple"))]
pub mod sme;

/// The matrix unit for the integer products (`sme`, Apple's SME2): turned on or off with `set`, and the state after:
/// 0 this CPU or system has no usable one (or not an ARM one), 1 there but off, 2 on.
#[cfg(target_vendor = "apple")]
#[cfg_attr(not(feature = "c-api"), allow(dead_code))]
pub fn matrix_unit(set: Option<bool>) -> i32 {
    #[cfg(all(target_arch = "aarch64", target_vendor = "apple"))]
    return sme::state(set);
    #[cfg(not(all(target_arch = "aarch64", target_vendor = "apple")))]
    {
        let _ = set;
        0
    }
}

/// Right-hand matrix packed into panels of NR output columns, k-major inside a panel, so the
/// micro-kernel reads NR contiguous weights per k step (outer-product form, no reductions). With Accelerate: the
/// n x k rows as given.
pub struct Packed {
    pub n: usize,
    pub k: usize,
    data: Vec<f32>, // ceil(n / NR) panels x k x NR, zero-padded (Accelerate: n x k)
}

impl Packed {
    /// From b (n x k): row j holds the weights of output column j (PyTorch Linear layout).
    #[cfg(all(feature = "accelerate", target_vendor = "apple"))]
    pub fn from_rows(b: &[f32], n: usize, k: usize) -> Packed {
        Packed { n, k, data: b[..n * k].to_vec() }
    }

    /// From b (n x k): row j holds the weights of output column j (PyTorch Linear layout).
    #[cfg(not(all(feature = "accelerate", target_vendor = "apple")))]
    pub fn from_rows(b: &[f32], n: usize, k: usize) -> Packed {
        Self::from_view(View { data: b, stride: k }, Right::Rows, n, k)
    }

    #[cfg(not(all(feature = "accelerate", target_vendor = "apple")))]
    fn from_view(b: View, right: Right, n: usize, k: usize) -> Packed {
        let mut data = vec![0.0; n.div_ceil(NR) * k * NR];
        match right {
            Right::Rows => {
                for j in 0..n {
                    let (panel, l) = (j / NR, j % NR);
                    for (p, v) in b.data[j * b.stride..j * b.stride + k].iter().enumerate() {
                        data[(panel * k + p) * NR + l] = *v;
                    }
                }
            }
            Right::Cols => {
                for p in 0..k {
                    for (panel, v) in b.data[p * b.stride..p * b.stride + n].chunks(NR).enumerate() {
                        data[(panel * k + p) * NR..][..v.len()].copy_from_slice(v);
                    }
                }
            }
        }
        Packed { n, k, data }
    }

    #[cfg(not(all(feature = "accelerate", target_vendor = "apple")))]
    fn panel(&self, i: usize) -> &[f32] {
        &self.data[i * self.k * NR..(i + 1) * self.k * NR]
    }
}

/// out (m x n) = a (m x k) * B (+ bias per column).
pub fn gemm(a: &[f32], m: usize, b: &Packed, bias: Option<&[f32]>) -> Vec<f32> {
    let (n, k) = (b.n, b.k);
    assert!(a.len() >= m * k);
    let mut out = crate::pool::any(m * n); // every value is written
    gemm_rows(&a[..m * k], b, bias, &mut out);
    out
}

/// `gemm` into out (m x n, written whole).
pub fn gemm_into(a: &[f32], m: usize, b: &Packed, bias: Option<&[f32]>, out: &mut [f32]) {
    assert!(a.len() >= m * b.k && out.len() == m * b.n);
    gemm_rows(&a[..m * b.k], b, bias, out);
}

#[cfg(not(all(feature = "accelerate", target_vendor = "apple")))]
fn gemm_rows(a: &[f32], b: &Packed, bias: Option<&[f32]>, out: &mut [f32]) {
    blocked(a, b, bias, out);
}

#[cfg(all(feature = "accelerate", target_vendor = "apple"))]
fn gemm_rows(a: &[f32], b: &Packed, bias: Option<&[f32]>, out: &mut [f32]) {
    let (n, k) = (b.n, b.k);
    accelerate::gemm(a.len() / k, n, k, 1.0, View { data: a, stride: k }, View { data: &b.data, stride: k }, Right::Rows, bias, out);
}

/// A matrix that lies in rows `stride` apart; `data` starts at its first value.
#[derive(Clone, Copy)]
pub struct View<'a> {
    pub data: &'a [f32],
    pub stride: usize,
}

/// How `gemm_view` reads its right-hand matrix.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Right {
    /// n rows of k: a b^T
    Rows,
    /// k rows of n: a b
    Cols,
}

/// out (m x n, written whole; m = out.len() / n) = `scale` a (m x k) times b, for matrices of one pass (attention)
/// inside wider ones: Accelerate reads them where they are, the panel kernel packs `b`.
#[allow(clippy::too_many_arguments)]
pub fn gemm_view(a: View, k: usize, scale: f32, b: View, right: Right, n: usize, out: &mut [f32]) {
    assert!(k > 0 && n > 0 && out.len() % n == 0);
    let m = out.len() / n;
    #[cfg(all(feature = "accelerate", target_vendor = "apple"))]
    accelerate::gemm(m, n, k, scale, a, b, right, None, out);
    #[cfg(not(all(feature = "accelerate", target_vendor = "apple")))]
    {
        let packed = Packed::from_view(b, right, n, k);
        if a.stride == k && scale == 1.0 {
            return gemm_into(a.data, m, &packed, None, out);
        }
        let mut rows = crate::pool::any(m * k); // every value is written
        for (r, row) in rows.chunks_exact_mut(k).enumerate() {
            row.iter_mut().zip(&a.data[r * a.stride..r * a.stride + k]).for_each(|(o, v)| *o = scale * v);
        }
        gemm_into(&rows, m, &packed, None, out);
        crate::pool::give(rows);
    }
}

/// Weights as panels of NR output columns, k-major inside a panel (see `Packed`).
trait Panels {
    fn n(&self) -> usize;
    fn k(&self) -> usize;
    /// Panel `jp`: stored, or widened into `scratch` (k x NR).
    fn panel<'s>(&'s self, jp: usize, scratch: &'s mut [f32]) -> &'s [f32];
    /// Whether `panel` needs the scratch (false: it may be empty).
    fn widens(&self) -> bool {
        true
    }
}

#[cfg(not(all(feature = "accelerate", target_vendor = "apple")))]
impl Panels for Packed {
    fn n(&self) -> usize {
        self.n
    }
    fn k(&self) -> usize {
        self.k
    }
    fn panel<'s>(&'s self, jp: usize, _: &'s mut [f32]) -> &'s [f32] {
        Packed::panel(self, jp)
    }
    fn widens(&self) -> bool {
        false
    }
}

/// The cache-blocked loop around the micro-kernel: blocks of MB rows of `a`, one weight panel at a time.
fn blocked(a: &[f32], b: &(impl Panels + Sync), bias: Option<&[f32]>, out: &mut [f32]) {
    let (n, k) = (b.n(), b.k());
    let m = a.len() / k;
    // blocks of rows are independent: one task each
    let mb = crate::par::block_rows(m, MB);
    crate::par::chunks_mut(out, mb * n, m * n * k, |blk, out| {
        let i0 = blk * mb;
        let i1 = (i0 + mb).min(m);
        let mut scratch = vec![0f32; if b.widens() { k * NR } else { 0 }];
        for jp in 0..n.div_ceil(NR) {
            let panel = b.panel(jp, &mut scratch);
            let j0 = jp * NR;
            let cols = NR.min(n - j0);
            let mut init = [0f32; NR];
            if let Some(bias) = bias {
                init[..cols].copy_from_slice(&bias[j0..j0 + cols]);
            }
            let o = &mut out[j0..];
            #[cfg(target_arch = "x86_64")]
            #[allow(unsafe_code)]
            // SAFETY: the level was detected on this CPU (`x86`)
            match x86() {
                // SAFETY: `x86()` found Avx512 on this CPU.
                X86::Avx512 => unsafe { x86::rows_avx512(&a[i0 * k..i1 * k], k, panel, &init, o, n, cols) },
                // SAFETY: `x86()` found Avx2 | Avx on this CPU.
                X86::Avx2 | X86::Avx => unsafe { x86::rows_avx(&a[i0 * k..i1 * k], k, panel, &init, o, n, cols) },
                X86::Sse2 => rows(&a[i0 * k..i1 * k], k, panel, &init, o, n, cols),
            }
            #[cfg(not(target_arch = "x86_64"))]
            rows(&a[i0 * k..i1 * k], k, panel, &init, o, n, cols);
        }
    });
}

/// Rows of `a` (k each) x one panel into the first `cols` columns of `out` (row r at r * stride), MR rows per
/// micro-kernel call.
#[inline(always)]
fn rows(a: &[f32], k: usize, panel: &[f32], init: &[f32; NR], out: &mut [f32], stride: usize, cols: usize) {
    let m = a.len() / k;
    // whole panels: straight from the registers into `out`
    #[cfg(target_arch = "aarch64")]
    if cols == NR {
        for (i, a) in a.chunks(MR * k).enumerate() {
            let out = &mut out[i * MR * stride..];
            match a.len() / k {
                5 => kernel_store::<5>(a, k, panel, init, out, stride),
                4 => kernel_store::<4>(a, k, panel, init, out, stride),
                3 => kernel_store::<3>(a, k, panel, init, out, stride),
                2 => kernel_store::<2>(a, k, panel, init, out, stride),
                _ => kernel_store::<1>(a, k, panel, init, out, stride),
            }
        }
        return;
    }
    let mut tile = [[0f32; NR]; MR];
    let mut i = 0;
    while i < m {
        let rows = MR.min(m - i);
        if rows == MR {
            kernel::<MR>(&a[i * k..(i + MR) * k], k, panel, init, &mut tile);
        } else {
            for r in 0..rows {
                let mut one = [[0f32; NR]; 1];
                kernel::<1>(&a[(i + r) * k..(i + r + 1) * k], k, panel, init, &mut one);
                tile[r] = one[0];
            }
        }
        for r in 0..rows {
            out[(i + r) * stride..(i + r) * stride + cols].copy_from_slice(&tile[r][..cols]);
        }
        i += rows;
    }
}

/// out = init + rows(a) x panel, for R rows of `a` (each k long) and one panel of NR columns.
#[cfg(not(any(target_arch = "aarch64", all(target_arch = "arm", any(target_os = "android", target_os = "linux")))))]
#[inline(always)]
fn kernel<const R: usize>(a: &[f32], k: usize, panel: &[f32], init: &[f32; NR], out: &mut [[f32; NR]; R]) {
    let rows: [&[f32]; R] = core::array::from_fn(|r| &a[r * k..(r + 1) * k]);
    let mut acc = [*init; R];
    for (p, b) in panel[..k * NR].chunks_exact(NR).enumerate() {
        for r in 0..R {
            let x = rows[r][p];
            for l in 0..NR {
                acc[r][l] += x * b[l];
            }
        }
    }
    *out = acc;
}

/// ARMv7 NEON version: R x 16 accumulators in q registers (R <= 2: 8 accumulators + 4 panel vectors + 2 broadcasts = 14 of 16 q registers).
#[cfg(all(target_arch = "arm", any(target_os = "android", target_os = "linux")))]
#[inline(always)]
#[allow(unsafe_code)]
fn kernel<const R: usize>(a: &[f32], k: usize, panel: &[f32], init: &[f32; NR], out: &mut [[f32; NR]; R]) {
    const { assert!(NR == 16 && (R == 1 || R == 2)) };
    assert!(a.len() >= R * k && panel.len() >= k * NR);
    if k == 0 {
        *out = [*init; R];
        return;
    }
    // what the loops below read
    let (row, panel) = (|r: usize| &a[r * k..][..k], &panel[..k * NR]);
    if R == 2 {
        // SAFETY: ARMv7 NEON is enabled; k > 0 rounds read the rows and the panel to their ends, `init` is read and
        // the rows of `out` are written whole, and every register it touches is named.
        unsafe {
            core::arch::asm!(
                "vld1.32 {{d0, d1, d2, d3}}, [{ip}]!",
                "vld1.32 {{d4, d5, d6, d7}}, [{ip}]",
                "vmov q4, q0",
                "vmov q5, q1",
                "vmov q6, q2",
                "vmov q7, q3",
                "2:",
                "vld1.32 {{d16, d17, d18, d19}}, [{bp}]!",
                "vld1.32 {{d20, d21, d22, d23}}, [{bp}]!",
                "vld1.32 {{d24[], d25[]}}, [{ap0}]!",
                "vld1.32 {{d26[], d27[]}}, [{ap1}]!",
                "vmla.f32 q0, q8, q12",
                "vmla.f32 q1, q9, q12",
                "vmla.f32 q2, q10, q12",
                "vmla.f32 q3, q11, q12",
                "vmla.f32 q4, q8, q13",
                "vmla.f32 q5, q9, q13",
                "vmla.f32 q6, q10, q13",
                "vmla.f32 q7, q11, q13",
                "subs {rem}, {rem}, #1",
                "bne 2b",
                "vst1.32 {{d0, d1, d2, d3}}, [{op0}]!",
                "vst1.32 {{d4, d5, d6, d7}}, [{op0}]",
                "vst1.32 {{d8, d9, d10, d11}}, [{op1}]!",
                "vst1.32 {{d12, d13, d14, d15}}, [{op1}]",
                ip = inout(reg) init.as_ptr() => _,
                bp = inout(reg) panel.as_ptr() => _,
                ap0 = inout(reg) row(0).as_ptr() => _,
                ap1 = inout(reg) row(1).as_ptr() => _,
                op0 = inout(reg) out[0].as_mut_ptr() => _,
                op1 = inout(reg) out[1].as_mut_ptr() => _,
                rem = inout(reg) k => _,
                out("q0") _, out("q1") _, out("q2") _, out("q3") _,
                out("q4") _, out("q5") _, out("q6") _, out("q7") _,
                out("q8") _, out("q9") _, out("q10") _, out("q11") _,
                out("q12") _, out("q13") _,
                options(nostack),
            );
        }
    } else {
        // SAFETY: ARMv7 NEON is enabled; k > 0 rounds read the rows and the panel to their ends, `init` is read and
        // the rows of `out` are written whole, and every register it touches is named.
        unsafe {
            core::arch::asm!(
                "vld1.32 {{d0, d1, d2, d3}}, [{ip}]!",
                "vld1.32 {{d4, d5, d6, d7}}, [{ip}]",
                "2:",
                "vld1.32 {{d16, d17, d18, d19}}, [{bp}]!",
                "vld1.32 {{d20, d21, d22, d23}}, [{bp}]!",
                "vld1.32 {{d24[], d25[]}}, [{ap0}]!",
                "vmla.f32 q0, q8, q12",
                "vmla.f32 q1, q9, q12",
                "vmla.f32 q2, q10, q12",
                "vmla.f32 q3, q11, q12",
                "subs {rem}, {rem}, #1",
                "bne 2b",
                "vst1.32 {{d0, d1, d2, d3}}, [{op0}]!",
                "vst1.32 {{d4, d5, d6, d7}}, [{op0}]",
                ip = inout(reg) init.as_ptr() => _,
                bp = inout(reg) panel.as_ptr() => _,
                ap0 = inout(reg) row(0).as_ptr() => _,
                op0 = inout(reg) out[0].as_mut_ptr() => _,
                rem = inout(reg) k => _,
                out("q0") _, out("q1") _, out("q2") _, out("q3") _,
                out("q8") _, out("q9") _, out("q10") _, out("q11") _,
                out("q12") _,
                options(nostack),
            );
        }
    }
}

/// The sums of `kernel` on NEON: R x 16 accumulators in q registers, fused multiply-add (fmla by element).
#[cfg(target_arch = "aarch64")]
#[inline]
#[target_feature(enable = "neon")]
fn kernel_acc<const R: usize>(a: &[f32], k: usize, panel: &[f32], init: &[f32; NR]) -> [[core::arch::aarch64::float32x4_t; 4]; R] {
    use core::arch::aarch64::{float32x4_t, vdupq_n_f32, vfmaq_f32, vfmaq_laneq_f32};
    const { assert!(NR == 16) };
    let mut acc = [reg::f32x16(init); R];
    // 4 k at a time: one load of each row's 4 values, used by lane (the same multiply-adds in the same order)
    let (fours, rest) = panel.as_chunks::<NR>().0[..k].as_chunks::<4>();
    let rows = Table::<f32, 4>::new(a, R, k, 1, fours.len()).rows::<R>(0, 1, fours.len()).group(0);
    for p in 0..fours.len() {
        let av: [float32x4_t; R] = core::array::from_fn(|r| reg::f32x4(rows.at(r, p)));
        macro_rules! step {
            ($l:literal) => {
                let b = reg::f32x16(&fours[p][$l]);
                for (acc, x) in acc.iter_mut().zip(av.iter()) {
                    acc[0] = vfmaq_laneq_f32::<$l>(acc[0], b[0], *x);
                    acc[1] = vfmaq_laneq_f32::<$l>(acc[1], b[1], *x);
                    acc[2] = vfmaq_laneq_f32::<$l>(acc[2], b[2], *x);
                    acc[3] = vfmaq_laneq_f32::<$l>(acc[3], b[3], *x);
                }
            };
        }
        step!(0);
        step!(1);
        step!(2);
        step!(3);
    }
    let rows = Table::<f32, 1>::new(&a[4 * fours.len()..], R, k, 1, rest.len()).rows::<R>(0, 1, rest.len()).group(0);
    for p in 0..rest.len() {
        let b = reg::f32x16(&rest[p]);
        for (r, acc) in acc.iter_mut().enumerate() {
            let x = vdupq_n_f32(rows.at(r, p)[0]);
            for j in 0..4 {
                acc[j] = vfmaq_f32(acc[j], b[j], x);
            }
        }
    }
    acc
}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
#[allow(unsafe_code)]
fn kernel<const R: usize>(a: &[f32], k: usize, panel: &[f32], init: &[f32; NR], out: &mut [[f32; NR]; R]) {
    #[inline]
    #[target_feature(enable = "neon")]
    fn run<const R: usize>(a: &[f32], k: usize, panel: &[f32], init: &[f32; NR], out: &mut [[f32; NR]; R]) {
        let acc = kernel_acc::<R>(a, k, panel, init);
        for (o, acc) in out.iter_mut().zip(&acc) {
            reg::put_f32x16(o, acc);
        }
    }
    // SAFETY: NEON is mandatory on aarch64.
    unsafe { run(a, k, panel, init, out) }
}

/// `kernel` straight into `out`, row r at r * stride.
#[cfg(target_arch = "aarch64")]
#[inline(always)]
#[allow(unsafe_code)]
fn kernel_store<const R: usize>(a: &[f32], k: usize, panel: &[f32], init: &[f32; NR], out: &mut [f32], stride: usize) {
    #[inline]
    #[target_feature(enable = "neon")]
    fn run<const R: usize>(a: &[f32], k: usize, panel: &[f32], init: &[f32; NR], out: &mut [f32], stride: usize) {
        let mut out = TableMut::<f32, NR>::new(out, R, stride, 1);
        let mut out = out.rows::<R>(0);
        let acc = kernel_acc::<R>(a, k, panel, init);
        for (r, acc) in acc.iter().enumerate() {
            reg::put_f32x16(out.at(r, 0), acc);
        }
    }
    // SAFETY: NEON is mandatory on aarch64.
    unsafe { run::<R>(a, k, panel, init, out, stride) }
}

/// exp for x <= ~88 via 2^x = 2^i * 2^f with a degree-5 polynomial (rel. err ~2e-7).
/// Branch-free so loops over it vectorize, unlike the libm call.
#[inline(always)]
#[allow(clippy::approx_constant)] // polynomial coefficients, not ln 2
pub fn exp(x: f32) -> f32 {
    let t = (x * core::f32::consts::LOG2_E).clamp(-126.0, 126.0);
    #[cfg(not(target_arch = "x86_64"))]
    let i = t.floor();
    // floor without SSE4.1 (a libm call): t rounded to an integer by adding and taking away 1.5 * 2^23 (exact for
    // |t| < 2^22), one less if that rounded up; the same bits (for t = -0, f below is the same 0)
    #[cfg(target_arch = "x86_64")]
    let i = {
        let r = (t + 12_582_912.0) - 12_582_912.0;
        if r > t { r - 1.0 } else { r }
    };
    let f = t - i;
    let p = 1.0 + f * (0.693_147_2 + f * (0.240_226_5 + f * (0.055_504_11 + f * (0.009_618_129 + f * 0.001_333_355))));
    // 2^i: the biased exponent i + 127 (an integer in 1..=253) read off the mantissa of i + 127 + 2^23, which is exact;
    // the same bits as `(i as i32 + 127) << 23`, but a saturating float -> int cast does not vectorize
    f32::from_bits(((i + 127.0 + 8_388_608.0).to_bits() - 0x4b00_0000) << 23) * p
}

/// ln for x > 0 (normal): x = m 2^e with m in [sqrt(1/2), sqrt 2), ln m = 2 atanh(s), s = (m - 1) / (m + 1), as an odd
/// series to s^11 (|s| < 0.172: rel. err < 1e-8). Branch-free so loops over it vectorize, unlike the libm call.
#[inline(always)]
#[cfg_attr(target_arch = "aarch64", allow(dead_code))] // arm64: `elementwise`
pub fn ln(x: f32) -> f32 {
    let b = x.to_bits();
    // exponent relative to sqrt(1/2), so the mantissa lands in [sqrt(1/2), sqrt 2)
    let e = ((b.wrapping_sub(0x3f35_04f3)) as i32) >> 23;
    let m = f32::from_bits(b.wrapping_sub((e as u32) << 23));
    let s = (m - 1.0) / (m + 1.0);
    let z = s * s;
    let p = 2.0 + z * (0.666_666_7 + z * (0.4 + z * (0.285_714_3 + z * (0.222_222_2 + z * 0.181_818_2))));
    e as f32 * core::f32::consts::LN_2 + s * p
}

/// Runs `f` (inlined) with this CPU's vector extensions on, so the loops in it that LLVM vectorizes use them (x86-64:
/// AVX / AVX2 / AVX-512, detected at run time). The same operations per value: the same bits.
#[inline(always)]
pub fn vector<R>(f: impl FnOnce() -> R) -> R {
    #[cfg(target_arch = "x86_64")]
    {
        #[target_feature(enable = "avx")]
        fn avx<R>(f: impl FnOnce() -> R) -> R {
            f()
        }
        #[target_feature(enable = "avx2,fma")]
        fn avx2<R>(f: impl FnOnce() -> R) -> R {
            f()
        }
        #[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx2,fma")]
        fn avx512<R>(f: impl FnOnce() -> R) -> R {
            f()
        }
        #[allow(unsafe_code)]
        // SAFETY: the level was detected on this CPU (`x86`).
        match x86() {
            // SAFETY: `x86()` found Avx512 on this CPU.
            X86::Avx512 => return unsafe { avx512(f) },
            // SAFETY: `x86()` found Avx2 on this CPU.
            X86::Avx2 => return unsafe { avx2(f) },
            // SAFETY: `x86()` found Avx on this CPU.
            X86::Avx => return unsafe { avx(f) },
            X86::Sse2 => {}
        }
    }
    f()
}

/// x = f(x) for every value, vectorized (`vector`).
#[inline(always)]
#[cfg_attr(target_arch = "aarch64", allow(dead_code))] // arm64: `elementwise`
pub fn map(x: &mut [f32], f: impl Fn(f32) -> f32) {
    vector(#[inline(always)] || x.iter_mut().for_each(|v| *v = f(*v)));
}

/// log(sum(e^v)) of v with its maximum m (the exponentials vectorized, summed in order).
#[inline(always)]
pub fn log_sum_exp(v: &[f32], m: f32) -> f32 {
    let mut e = vec![0f32; v.len()];
    vector(#[inline(always)] || e.iter_mut().zip(v).for_each(|(e, x)| *e = exp(x - m)));
    m + e.iter().sum::<f32>().ln()
}

/// Grouped 1D conv (group size 4) with ReLU for the decoder:
/// `w` is packed as `(d / 4) * k1 * 16` where for group `g`, tap `k`, input `i in 0..4`, the 4 floats are `o = 4*g + 0..4`.
/// `rows` is `k1` consecutive rows of length `d`, starting at the desired time offset.
/// Writes `out[0..d] = relu(sum_{k,i} w[g,k,i,o] * rows[k*d + 4*g + i])`.
pub fn dec_conv_g4(w: &[f32], rows: &[f32], d: usize, k1: usize, out: &mut [f32]) {
    assert!(d % 4 == 0 && out.len() >= d && rows.len() >= k1 * d && w.len() >= (d / 4) * k1 * 16);
    #[cfg(target_arch = "aarch64")]
    #[allow(unsafe_code)]
    {
        use core::arch::aarch64::*;
        #[target_feature(enable = "neon")]
        fn run(w: &[f32], rows: &[f32], d: usize, k1: usize, out: &mut [f32]) {
            let zero = vdupq_n_f32(0.0);
            let taps = Table::<f32, 16>::new(w, 1, 0, d / 4, k1).rows::<1>(0, d / 4, k1);
            let rows = Table::<f32, 4>::new(rows, k1, d, d / 4, 1);
            let mut out = TableMut::<f32, 4>::new(out, d / 4, 4, 1);
            for g in 0..d / 4 {
                let mut acc = zero;
                let taps = taps.group(g);
                for k in 0..k1 {
                    let x = reg::f32x4(rows.rows::<1>(k, d / 4, 1).group(g).at(0, 0));
                    let w = reg::f32x16(taps.at(0, k));
                    acc = vfmaq_laneq_f32::<0>(acc, w[0], x);
                    acc = vfmaq_laneq_f32::<1>(acc, w[1], x);
                    acc = vfmaq_laneq_f32::<2>(acc, w[2], x);
                    acc = vfmaq_laneq_f32::<3>(acc, w[3], x);
                }
                reg::put_f32x4(out.rows::<1>(g).at(0, 0), vmaxq_f32(acc, zero));
            }
        }
        // SAFETY: NEON is mandatory on aarch64.
        unsafe { run(w, rows, d, k1, out) }
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        let ng = d / 4;
        for g in 0..ng {
            let mut acc = [0.0f32; 4];
            for k in 0..k1 {
                let x = &rows[k * d + g * 4..k * d + g * 4 + 4];
                let wb = (g * k1 + k) * 16;
                for i in 0..4 {
                    let xi = x[i];
                    for l in 0..4 {
                        acc[l] += w[wb + i * 4 + l] * xi;
                    }
                }
            }
            for l in 0..4 {
                out[g * 4 + l] = acc[l].max(0.0);
            }
        }
    }
}

#[inline(always)]
pub fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + exp(-x))
}

#[inline(always)]
pub fn tanh(x: f32) -> f32 {
    1.0 - 2.0 / (exp(2.0 * x) + 1.0)
}

// ---------------------------------------------------------------------------------------------- integer weights
//
// `Quant`: weights as int4 (two per byte, as in the file) or int8 codes with one f32 scale per `group` weights of a row,
// repacked at load into panels of 8 output rows that every integer kernel reads directly:
//
// - a panel is k-major; for every 8 k (int8) it holds 4 vectors of 16 bytes, one per pair of outputs (2p, 2p + 1):
//   [output 2p: k..k+8 | output 2p+1: k..k+8] - the operand layout of `smmla` (i8mm), also used by the `sdot`,
//   plain NEON and wasm kernels;
// - int4: one 16-byte vector per pair for every 16 k: its low nibbles are the 8 k-step at k, its high nibbles the one at
//   k + 8 (two's complement nibbles). The kernels unpack `v << 4` and `v & 0xf0`: the weights times 16 (exact int8), so
//   int4 scales are stored / 16;
// - scales: per panel, per group, 8 f32 (one per output).
//
// Activations are quantized per call to int8 per row and per group (`pack_act`), interleaved the same way in pairs of
// rows, so one 16-byte load is [row 2r: k..k+8 | row 2r+1: k..k+8]. A kernel call computes 2 x 2 output blocks for 1 to
// 4 row pairs x the 4 output pairs of a panel; int32 sums are scaled into f32 at every group end.
//
// The `sdot` path (dotprod without i8mm, and every Apple CPU with dotprod: as many multiply-adds a cycle there as with
// `smmla`) has its own panel layout instead (`Lay::Dot4`, chosen at load): for every 4 k, two 16-byte vectors of 4 outputs x those 4 k ([o0: k..k+4 | o1 | o2 | o3], then o4..o7) - the operand of `sdot` by
// element, which multiplies them by 4 k of one activation row (a lane) into the 4 outputs' sums. int4: one vector per
// 4 outputs and 8 k, low nibbles the 4 k at k, high nibbles those at k + 4. Activations: plain int8 rows (`pack_rows`).
//
// Plain NEON (no dotprod) takes the same driver for int4 weights (`Lay::Col4`): 8 outputs side by side per k, `mla` by
// element of one activation into them with int16 accumulators (8 products an instruction, no `sadalp` per step). int8
// weights on plain NEON stay in the pair layout: only two of their products fit an int16.

/// How `Quant` multiplies, picked once from the CPU.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[allow(dead_code)] // each target builds only its own paths
pub enum Path {
    /// Weights widened to f32, float micro-kernel (exact; no activation quantization).
    F32,
    /// Portable integer arithmetic (to check accuracy off-device).
    Scalar,
    /// aarch64 without the dot-product extension: smull + sadalp.
    Neon,
    /// aarch64 `sdot` (ARMv8.2 dotprod).
    Dot,
    /// aarch64 `smmla` (ARMv8.6 i8mm).
    Mmla,
    /// wasm SIMD128: widening multiplies (`i16x8.extmul_*_i8x16_s`).
    Wasm,
    /// x86-64 AVX / AVX2 (`vpmaddubsw`), AVX-VNNI or AVX-512 VNNI (`vpdpbusd`): `IntX86`.
    X86,
}

/// Row pairs per kernel call at most (i8mm: 4, the others 2).
const RPMAX: usize = 4;

/// Lanes of a 2 x 2 result block (row offset, output offset), the `smmla` order: every pair-layout kernel hands it back.
const MMLA_LANES: [(usize, usize); 4] = [(0, 0), (0, 1), (1, 0), (1, 1)];

/// The integer kernel of this CPU. std builds: TINYASR_KERNEL=f32|scalar|neon|dot|i8mm forces one (for tests;
/// one the CPU lacks is ignored); INT8_DOT=0 is TINYASR_KERNEL=f32.
pub fn path() -> Path {
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    return Path::Wasm;
    #[cfg(all(target_arch = "aarch64", feature = "std"))]
    {
        static P: std::sync::OnceLock<Path> = std::sync::OnceLock::new();
        *P.get_or_init(|| {
            let mmla = std::arch::is_aarch64_feature_detected!("i8mm");
            let dot = std::arch::is_aarch64_feature_detected!("dotprod");
            if std::env::var("INT8_DOT").is_ok_and(|v| v == "0") {
                return Path::F32;
            }
            match std::env::var("TINYASR_KERNEL").as_deref() {
                Ok("f32") => return Path::F32,
                Ok("scalar") => return Path::Scalar,
                Ok("neon") => return Path::Neon,
                Ok("dot") if dot => return Path::Dot,
                Ok("i8mm") if mmla && dot => return Path::Mmla,
                _ => {}
            }
            // On Apple Silicon, sdot matches smmla's peak int8 MACs/cycle without row-pair interleaving or m=1 waste.
            if mmla && dot && !cfg!(target_vendor = "apple") {
                Path::Mmla
            } else if dot {
                Path::Dot
            } else {
                Path::Neon
            }
        })
    }
    #[cfg(all(target_arch = "aarch64", not(feature = "std")))]
    {
        // 0 not known yet, else Path as u8 + 1
        use core::sync::atomic::{AtomicU8, Ordering};
        static P: AtomicU8 = AtomicU8::new(0);
        let v = P.load(Ordering::Relaxed);
        if v != 0 {
            return [Path::F32, Path::Scalar, Path::Neon, Path::Dot, Path::Mmla, Path::Wasm, Path::X86][v as usize - 1];
        }
        let (mmla, dot) = cpu_features();
        let p = if mmla && dot && !cfg!(target_vendor = "apple") {
            Path::Mmla
        } else if dot {
            Path::Dot
        } else {
            Path::Neon
        };
        P.store(p as u8 + 1, Ordering::Relaxed);
        p
    }
    #[cfg(all(target_arch = "arm", any(target_os = "android", target_os = "linux"), feature = "std"))]
    {
        static P: std::sync::OnceLock<Path> = std::sync::OnceLock::new();
        *P.get_or_init(|| {
            if std::env::var("INT8_DOT").is_ok_and(|v| v == "0") {
                return Path::F32;
            }
            match std::env::var("TINYASR_KERNEL").as_deref() {
                Ok("f32") => Path::F32,
                Ok("scalar") => Path::Scalar,
                _ => Path::Neon,
            }
        })
    }
    #[cfg(all(target_arch = "arm", any(target_os = "android", target_os = "linux"), not(feature = "std")))]
    return Path::Neon;
    #[cfg(not(any(target_arch = "aarch64", all(target_arch = "arm", any(target_os = "android", target_os = "linux")), all(target_arch = "wasm32", target_feature = "simd128"))))]
    {
        // the integer arithmetic of the ARM kernels: x86-64 with AVX by default (its own kernels, the same results),
        // TINYASR_INT8=scalar (portable); TINYASR_INT8=0 or no AVX: f32
        #[cfg(feature = "std")]
        {
            static P: std::sync::OnceLock<Path> = std::sync::OnceLock::new();
            *P.get_or_init(|| match std::env::var("TINYASR_INT8").as_deref() {
                Ok("0") => Path::F32,
                Ok("scalar") => Path::Scalar,
                #[cfg(target_arch = "x86_64")]
                _ if x86() >= X86::Avx => Path::X86,
                Ok("1") => Path::Scalar,
                _ => Path::F32,
            })
        }
        #[cfg(not(feature = "std"))]
        {
            #[cfg(target_arch = "x86_64")]
            if x86() >= X86::Avx {
                return Path::X86;
            }
            Path::F32
        }
    }
}

/// Whether the CPU has i8mm (with dotprod).
#[cfg(target_arch = "aarch64")]
fn has_i8mm() -> bool {
    #[cfg(feature = "std")]
    return std::arch::is_aarch64_feature_detected!("i8mm") && std::arch::is_aarch64_feature_detected!("dotprod");
    #[cfg(not(feature = "std"))]
    {
        let (mmla, dot) = cpu_features();
        mmla && dot
    }
}

/// (i8mm, dotprod) without std: what the kernel reports (Linux, Android: auxiliary vector), sysctl (Apple), else what
/// the build targets.
#[cfg(all(target_arch = "aarch64", not(feature = "std")))]
#[allow(unsafe_code)]
fn cpu_features() -> (bool, bool) {
    #[cfg(any(target_os = "linux", target_os = "android"))]
    {
        unsafe extern "C" {
            fn getauxval(t: core::ffi::c_ulong) -> core::ffi::c_ulong;
        }
        const AT_HWCAP: core::ffi::c_ulong = 16;
        const AT_HWCAP2: core::ffi::c_ulong = 26;
        const HWCAP_ASIMDDP: core::ffi::c_ulong = 1 << 20;
        const HWCAP2_I8MM: core::ffi::c_ulong = 1 << 13;
        // SAFETY: getauxval only reads the auxiliary vector.
        let h1 = unsafe { getauxval(AT_HWCAP) };
        // SAFETY: as above.
        let h2 = unsafe { getauxval(AT_HWCAP2) };
        (cfg!(target_feature = "i8mm") || h2 & HWCAP2_I8MM != 0, cfg!(target_feature = "dotprod") || h1 & HWCAP_ASIMDDP != 0)
    }
    #[cfg(target_vendor = "apple")]
    {
        unsafe extern "C" {
            fn sysctlbyname(name: *const core::ffi::c_char, old: *mut core::ffi::c_void, oldlen: *mut usize, new: *const core::ffi::c_void, newlen: usize) -> i32;
        }
        let has = |name: &core::ffi::CStr| {
            let mut v: u32 = 0;
            let mut n = core::mem::size_of::<u32>();
            // SAFETY: v holds n bytes; sysctlbyname writes at most n.
            let r = unsafe { sysctlbyname(name.as_ptr(), &mut v as *mut u32 as *mut core::ffi::c_void, &mut n, core::ptr::null(), 0) };
            r == 0 && v != 0
        };
        (cfg!(target_feature = "i8mm") || has(c"hw.optional.arm.FEAT_I8MM"), cfg!(target_feature = "dotprod") || has(c"hw.optional.arm.FEAT_DotProd"))
    }
    #[cfg(not(any(target_os = "linux", target_os = "android", target_vendor = "apple")))]
    {
        (cfg!(target_feature = "i8mm"), cfg!(target_feature = "dotprod"))
    }
}

/// Integer weights (n x k, PyTorch Linear layout), packed as described above.
pub struct Quant {
    pub n: usize,
    pub k: usize,
    group: usize,
    int4: bool,
    lay: Lay,
    w: Vec<u8>,   // ceil(n / 8) panels of k * 8 (int8) or k * 4 (int4) bytes
    s: Vec<f32>, // ceil(n / 8) panels x k / group groups x 8 scales
}

/// The weight layout, chosen at load for the path that multiplies it.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Lay {
    /// Panels of 8 outputs in pairs (`smmla`, plain NEON, wasm, portable).
    Pair,
    /// Panels of 8 outputs, 4 outputs x 4 k per vector (`sdot` by element).
    Dot4,
    /// int4 on plain NEON: panels of 8 outputs, 8 outputs x 4 k per vector (`mla` by element). Per 4 k: 8 bytes with
    /// the k at +0 (low nibbles) and +1 (high), output by output, then 8 bytes with +2 and +3.
    Col4,
}

impl Lay {
    /// Outputs per panel.
    fn width(self) -> usize {
        8
    }
}

/// Where weight (output o of a panel, k index kk) is in the panel: (byte, in the high nibble) - int4: nibbles.
#[inline(always)]
fn place(lay: Lay, int4: bool, o: usize, kk: usize) -> (usize, bool) {
    match (lay, int4) {
        (Lay::Pair, false) => ((o / 2) * 16 + (o % 2) * 8 + (kk / 8) * 64 + kk % 8, false),
        (Lay::Pair, true) => ((o / 2) * 16 + (o % 2) * 8 + (kk / 16) * 64 + kk % 8, (kk / 8) % 2 == 1),
        (Lay::Dot4, false) => ((kk / 4) * 32 + (o / 4) * 16 + (o % 4) * 4 + kk % 4, false),
        (Lay::Dot4, true) => ((kk / 8) * 32 + (o / 4) * 16 + (o % 4) * 4 + kk % 4, (kk / 4) % 2 == 1),
        (Lay::Col4, _) => ((kk / 4) * 16 + (kk % 4 / 2) * 8 + o, kk % 2 == 1),
    }
}

/// Tasks' columns into the m x n `out`: part i holds m rows from column i * `each` on (a last one can be too wide).
#[cfg(target_arch = "x86_64")]
fn put_columns(parts: &[Vec<f32>], m: usize, n: usize, each: usize, out: &mut [f32]) {
    for (i, part) in parts.iter().enumerate() {
        let (j0, w) = (i * each, part.len() / m);
        let c = w.min(n - j0);
        for r in 0..m {
            out[r * n + j0..][..c].copy_from_slice(&part[r * w..][..c]);
        }
    }
}

/// Activations quantized to int8 per row and per group, rows interleaved in pairs (see above).
struct Act {
    q: Vec<i8>,   // ceil(m / 2) pairs x 2k
    s: Vec<f32>, // pairs x k / group x 4: the scale of each lane of a 2 x 2 block (the row's part of it)
}

impl Quant {
    /// From codes (int8 values, or int4 in -8..=7) and the scale of each (row, group); `group` divides k and is a
    /// multiple of 16.
    pub fn new(n: usize, k: usize, group: usize, int4: bool, code: impl Fn(usize, usize) -> i8, scale: impl Fn(usize, usize) -> f32) -> Quant {
        let lay = match path() {
            Path::Dot => Lay::Dot4,
            Path::Neon if int4 && cfg!(target_arch = "aarch64") => Lay::Col4,
            _ => Lay::Pair,
        };
        Quant::with_layout(n, k, group, int4, lay, code, scale)
    }

    /// `lay`: the layout of the path that will multiply it.
    fn with_layout(n: usize, k: usize, group: usize, int4: bool, lay: Lay, code: impl Fn(usize, usize) -> i8, scale: impl Fn(usize, usize) -> f32) -> Quant {
        assert!(n > 0 && group > 0 && group % 16 == 0 && k % group == 0);
        let wd = lay.width();
        let pb = k * wd / if int4 { 2 } else { 1 };
        let ng = k / group;
        let np = n.div_ceil(wd);
        let mut w = vec![0u8; np * pb];
        let mut s = vec![0f32; np * ng * wd];
        for j in 0..n {
            let (jp, o) = (j / wd, j % wd);
            for kk in 0..k {
                let v = code(j, kk);
                let (b, hi) = place(lay, int4, o, kk);
                if int4 {
                    debug_assert!((-8..=7).contains(&v));
                    let nib = v as u8 & 15;
                    w[jp * pb + b] |= if hi { nib << 4 } else { nib };
                } else {
                    w[jp * pb + b] = v as u8;
                }
            }
            for c in 0..ng {
                s[(jp * ng + c) * wd + o] = scale(j, c) / if int4 { 16.0 } else { 1.0 };
            }
        }
        Quant { n, k, group, int4, lay, w, s }
    }

    fn panel_bytes(&self) -> usize {
        self.k * self.lay.width() / if self.int4 { 2 } else { 1 }
    }

    /// Weight (j, kk) as the kernels see it (int4: times 16) and its scale.
    fn at(&self, j: usize, kk: usize) -> (i8, f32) {
        let wd = self.lay.width();
        let (jp, o) = (j / wd, j % wd);
        let (b, hi) = place(self.lay, self.int4, o, kk);
        let b = self.w[jp * self.panel_bytes() + b];
        let v = if self.int4 { (if hi { b & 0xf0 } else { b << 4 }) as i8 } else { b as i8 };
        (v, self.s[(jp * (self.k / self.group) + kk / self.group) * wd + o])
    }

    /// out (m x n) = a (m x k) * W^T (+ bias).
    fn gemm(&self, a: &[f32], m: usize, bias: Option<&[f32]>) -> Vec<f32> {
        self.gemm_as(a, m, bias, false)
    }

    /// `gemm` with the activations at 16-bit precision, for layers where int8 activations would cost accuracy: every
    /// row x becomes two int8 rows, x ~ (255 hi + lo) * max / 32512 (`quant16`), multiplied by the same integer kernels
    /// (twice the work of `gemm`), and the two products are added. Integer paths only.
    fn gemm_wide(&self, a: &[f32], m: usize, bias: Option<&[f32]>) -> Vec<f32> {
        let n = self.n;
        let two = self.gemm_as(a, 2 * m, None, true);
        let mut out = crate::pool::any(m * n); // every value is written
        for (r, o) in out.chunks_exact_mut(n).enumerate() {
            let (hi, lo) = (&two[2 * r * n..(2 * r + 1) * n], &two[(2 * r + 1) * n..(2 * r + 2) * n]);
            match bias {
                Some(b) => o.iter_mut().zip(hi).zip(lo).zip(b).for_each(|(((o, h), l), b)| *o = h + l + b),
                None => o.iter_mut().zip(hi).zip(lo).for_each(|((o, h), l)| *o = h + l),
            }
        }
        crate::pool::give(two);
        out
    }

    /// `gemm` of m rows; `wide`: they are the m / 2 rows of `a` as (hi, lo) pairs of int8 rows (`gemm_wide`).
    fn gemm_as(&self, a: &[f32], m: usize, bias: Option<&[f32]>, wide: bool) -> Vec<f32> {
        let per = if wide { 2 } else { 1 }; // rows of the product per row of `a`
        assert!(m % per == 0 && a.len() >= m / per * self.k);
        // the kernels read whole panels of it
        assert!(bias.is_none_or(|b| b.len() >= self.n), "a bias value per output");
        let a = &a[..m / per * self.k];
        let path = path();
        assert!(!wide || !matches!(path, Path::F32 | Path::X86), "16-bit activations: integer kernels only");
        if !matches!(path, Path::F32 | Path::X86) && self.lay != Lay::Pair {
            return self.gemm4(a, m, bias, wide);
        }
        let mut out = crate::pool::any(m * self.n); // every value is written (blocks of rows, or groups of columns)
        if path == Path::F32 {
            #[cfg(target_arch = "x86_64")]
            if m <= SMALL && x86() >= X86::Avx2 {
                self.gemm_small(a, m, bias, &mut out);
                return out;
            }
            blocked(a, self, bias, &mut out);
            return out;
        }
        #[cfg(target_arch = "x86_64")]
        if path == Path::X86 {
            self.gemm_x86(a, m, bias, &mut out);
            return out;
        }
        // the pair layout's own kernels (its layout follows the path; the others meet it only in tests)
        #[cfg(target_arch = "aarch64")]
        let path = match path {
            Path::Dot if has_i8mm() => Path::Mmla,
            Path::Dot => Path::Neon,
            p => p,
        };
        let (n, k, g) = (self.n, self.k, self.group);
        let pairs = m.div_ceil(2);
        let np = n.div_ceil(8);
        static ZERO_BIAS: [f32; 4096] = [0.0; 4096];
        let zero = if bias.is_some() || np * 8 <= ZERO_BIAS.len() { Vec::new() } else { crate::pool::zeros(np * 8) };
        let bias = bias.unwrap_or(if zero.is_empty() { &ZERO_BIAS[..np * 8] } else { &zero });
        let work = m * n * k;
        const MBP: usize = 16; // row pairs per cache block (32 rows: 16 KiB of activations at k = 512)
        let mbp = crate::par::block_rows(2 * pairs, 2 * MBP) / 2;
        let threads = crate::par::threads();
        if threads > 1 && pairs.div_ceil(mbp) < 2 * threads && np >= 2 * threads && work >= crate::par::MIN_WORK {
            // few rows (streaming chunks, decoding): groups of output panels instead, one task each, into their own
            // columns
            let act = if wide { pack_act16(a, m / 2, k, g) } else { pack_act(a, m, k, g) };
            let pg = np.div_ceil(4 * threads);
            let parts = crate::par::map(np.div_ceil(pg), work, |grp| {
                let (jp0, jp1) = (grp * pg, (grp * pg + pg).min(np));
                let w = (jp1 - jp0) * 8;
                let mut o = vec![0f32; m * w];
                self.block(path, &act, 0, pairs, m, jp0, jp1, bias, &mut o, 0, jp0 * 8, w);
                o
            });
            for (grp, o) in parts.iter().enumerate() {
                let j0 = grp * pg * 8;
                let w = o.len() / m;
                let c = w.min(n - j0);
                for r in 0..m {
                    out[r * n + j0..r * n + j0 + c].copy_from_slice(&o[r * w..r * w + c]);
                }
            }
            crate::pool::give_i8(act.q);
            crate::pool::give(act.s);
            if !zero.is_empty() {
                crate::pool::give(zero);
            }
            return out;
        }
        // blocks of row pairs are independent: one task each, which quantizes its own rows
        crate::par::chunks_mut(&mut out, 2 * mbp * n, work, |blk, out| {
            let (p0, r0) = (blk * mbp, 2 * blk * mbp); // first pair, first row of the block
            let rows = out.len() / n;
            let act = if wide { pack_act16(&a[r0 / 2 * k..(r0 + rows) / 2 * k], rows / 2, k, g) } else { pack_act(&a[r0 * k..(r0 + rows) * k], rows, k, g) };
            self.block(path, &act, p0, (p0 + mbp).min(pairs), m, 0, np, bias, out, r0, 0, n);
            crate::pool::give_i8(act.q);
            crate::pool::give(act.s);
        });
        if !zero.is_empty() {
            crate::pool::give(zero);
        }
        out
    }

    /// The f32 product for few rows, the weights widened in registers (x86-64 AVX2 / AVX-512): groups of output panels,
    /// one task each, into their own columns. The same bits as `blocked`.
    #[cfg(target_arch = "x86_64")]
    fn gemm_small(&self, a: &[f32], m: usize, bias: Option<&[f32]>, out: &mut [f32]) {
        let (n, k) = (self.n, self.k);
        let np = n.div_ceil(8);
        // bias per output, padded to whole pairs of panels
        let mut init = vec![0f32; np.div_ceil(2) * 16];
        if let Some(b) = bias {
            init[..n].copy_from_slice(&b[..n]);
        }
        const PG: usize = 8; // panels per task (even)
        let lvl = x86();
        assert!(lvl >= X86::Avx2);
        let cols = crate::par::map(np.div_ceil(PG), m * n * k, |grp| {
            let (jp0, jp1) = (grp * PG, (grp * PG + PG).min(np));
            let w = (jp1 - jp0).div_ceil(2) * 16;
            let mut o = vec![0f32; m * w];
            #[allow(unsafe_code)]
            if lvl == X86::Avx512 {
                // SAFETY: `x86()` found AVX-512 on this CPU.
                unsafe { x86::quant_avx512(self, a, m, &init, jp0, jp1, &mut o, w) }
            } else {
                // SAFETY: the caller takes this path from AVX2 on (asserted).
                unsafe { x86::quant_avx2(self, a, m, &init, jp0, jp1, &mut o, w) }
            }
            o
        });
        put_columns(&cols, m, n, PG * 8, out);
    }

    /// The integer product on x86-64 (`IntX86`): blocks of rows (each quantizes its own), or for few rows groups of
    /// output panels, one task each. The results of `tile_scalar` (exact integer sums, then the same float steps).
    #[cfg(target_arch = "x86_64")]
    fn gemm_x86(&self, a: &[f32], m: usize, bias: Option<&[f32]>, out: &mut [f32]) {
        let (n, k, g) = (self.n, self.k, self.group);
        let np = n.div_ceil(8);
        let mut init = vec![0f32; np * 8];
        if let Some(b) = bias {
            init[..n].copy_from_slice(&b[..n]);
        }
        let work = m * n * k;
        let kern = int_x86();
        const MBX: usize = 32; // rows per cache block
        let mb = crate::par::block_rows(m, MBX);
        let threads = crate::par::threads();
        if threads > 1 && m.div_ceil(mb) < 2 * threads && np >= 2 * threads && work >= crate::par::MIN_WORK {
            let act = ActX::new(a, m, k, g);
            let pg = np.div_ceil(4 * threads);
            let cols = crate::par::map(np.div_ceil(pg), work, |grp| {
                let (jp0, jp1) = (grp * pg, (grp * pg + pg).min(np));
                let w = ((jp1 - jp0) * 8).min(n - jp0 * 8);
                let mut o = vec![0f32; m * w];
                x86::int(kern, self, &act, &init, jp0, jp1, w, &mut o, w);
                o
            });
            put_columns(&cols, m, n, pg * 8, out);
            return;
        }
        crate::par::chunks_mut(out, mb * n, work, |blk, out| {
            let (r0, rows) = (blk * mb, out.len() / n);
            let act = ActX::new(&a[r0 * k..(r0 + rows) * k], rows, k, g);
            x86::int(kern, self, &act, &init, 0, np, n, out, n);
        });
    }

    /// Row pairs p0..p1 x output panels jp0..jp1 into `out` (row r, column j at (r - r0) * stride + j - c0). `act`
    /// holds the rows from pair p0 on; `m`: all rows of the product.
    #[allow(clippy::too_many_arguments)]
    #[inline(never)]
    fn block(&self, path: Path, act: &Act, p0: usize, p1: usize, m: usize, jp0: usize, jp1: usize, bias: &[f32], out: &mut [f32], r0: usize, c0: usize, stride: usize) {
        let (n, k, g) = (self.n, self.k, self.group);
        let ng = k / g;
        let pb = self.panel_bytes();
        #[cfg(target_arch = "aarch64")]
        if path == Path::Mmla || path == Path::Neon {
            // the block's own rows of `out`
            let (rows, out) = ((2 * p1).min(m) - 2 * p0, &mut out[(2 * p0 - r0) * stride..]);
            return if self.int4 {
                self.block_neon::<{ neon::W4 }>(path == Path::Mmla, act, p1 - p0, rows, jp0, jp1, bias, out, c0, stride)
            } else {
                self.block_neon::<{ neon::W8 }>(path == Path::Mmla, act, p1 - p0, rows, jp0, jp1, bias, out, c0, stride)
            };
        }
        for jp in jp0..jp1 {
            let w = &self.w[jp * pb..(jp + 1) * pb];
            let sw = &self.s[jp * ng * 8..(jp + 1) * ng * 8];
            let j0 = jp * 8;
            let mut p = p0;
            while p < p1 {
                let rp = if p1 - p >= 2 { 2 } else { 1 };
                let (a, sa) = (&act.q[(p - p0) * 2 * k..(p - p0 + rp) * 2 * k], &act.s[(p - p0) * ng * 4..(p - p0 + rp) * ng * 4]);
                let mut t = [[[0f32; 4]; 4]; RPMAX];
                tile(path, rp, self.int4, a, sa, w, sw, k, g, &mut t);
                for (r, t) in t.iter().enumerate().take(rp) {
                    let rr = 2 * (p + r);
                    if rr + 2 <= m && j0 + 8 <= n {
                        // whole block: row rr is lanes 0, 1 of every pair, row rr + 1 lanes 2, 3
                        let b = &bias[j0..j0 + 8];
                        for h in 0..2 {
                            let o0 = (rr + h - r0) * stride + j0 - c0;
                            let o = &mut out[o0..o0 + 8];
                            for pp in 0..4 {
                                o[2 * pp] = t[pp][2 * h] + b[2 * pp];
                                o[2 * pp + 1] = t[pp][2 * h + 1] + b[2 * pp + 1];
                            }
                        }
                        continue;
                    }
                    for (pp, t) in t.iter().enumerate() {
                        for (lane, &(ri, oi)) in MMLA_LANES.iter().enumerate() {
                            let (row, o) = (rr + ri, j0 + 2 * pp + oi);
                            if row < m && o < n {
                                out[(row - r0) * stride + o - c0] = t[lane] + bias[o];
                            }
                        }
                    }
                }
                p += rp;
            }
        }
    }

    /// `block` with NEON, or with i8mm if `mmla` (only where `path` found it): the first `rows` rows of the `pairs` row
    /// pairs of `act`, into `out` from its start on.
    #[cfg(target_arch = "aarch64")]
    #[allow(clippy::too_many_arguments, unsafe_code)]
    fn block_neon<const W: usize>(&self, mmla: bool, act: &Act, pairs: usize, rows: usize, jp0: usize, jp1: usize, bias: &[f32], out: &mut [f32], c0: usize, stride: usize) {
        let p = neon::Product::<32, 4, W>::new(&act.q, &act.s, pairs, 2 * self.k, &self.w, &self.s, self.k, self.group);
        let mut jp = jp0;
        if mmla && (pairs == 1 || pairs == 2) && rows == 2 * pairs {
            // pairs of whole panels
            let two = jp1.min(self.n / 8).saturating_sub(jp0) / 2;
            if two > 0 {
                // SAFETY: `path` found i8mm on this CPU.
                unsafe { neon::panel_mm2(&p, pairs, jp0, two, &bias[jp0 * 8..], &mut out[jp0 * 8 - c0..], stride) }
                jp += 2 * two;
            }
        }
        self.each_panel(jp, jp1, 2 * pairs, rows, bias, out, c0, stride, |jp, bias, out, stride| {
            if mmla {
                // SAFETY: as above.
                unsafe { neon::panel_mm(&p, pairs, jp, bias, out, stride) }
            } else {
                // SAFETY: NEON is mandatory on aarch64.
                unsafe { neon::panel_pairs(&p, pairs, jp, bias, out, stride) }
            }
        });
    }

    /// Calls `kernel` (panel, its bias, output, stride) for output panels jp0..jp1. It writes 8 outputs of `made` rows:
    /// straight into `out`; when fewer rows or, in the last panel, fewer outputs are wanted, through a buffer.
    #[cfg(target_arch = "aarch64")]
    #[allow(clippy::too_many_arguments)]
    #[inline(always)]
    fn each_panel(&self, jp0: usize, jp1: usize, made: usize, rows: usize, bias: &[f32], out: &mut [f32], c0: usize, stride: usize, kernel: impl Fn(usize, &[f32; 8], &mut [f32], usize)) {
        if made == 0 {
            return;
        }
        // the panels written straight into `out`
        let whole = if rows == made { jp1.min(self.n / 8).max(jp0) } else { jp0 };
        for jp in jp0..whole {
            kernel(jp, array(&bias[jp * 8..]), &mut out[jp * 8 - c0..], stride);
        }
        if whole == jp1 {
            return;
        }
        let mut part_stk = [0f32; 256];
        let mut part_vec = if made * 8 <= part_stk.len() { Vec::new() } else { vec![0f32; made * 8] };
        let part: &mut [f32] = if part_vec.is_empty() { &mut part_stk[..made * 8] } else { &mut part_vec };
        for jp in whole..jp1 {
            let j0 = jp * 8;
            let cols = 8.min(self.n - j0);
            let mut b8 = [0f32; 8];
            b8[..cols].copy_from_slice(&bias[j0..j0 + cols]);
            kernel(jp, &b8, &mut *part, 8);
            for (r, p) in part.chunks_exact(8).take(rows).enumerate() {
                out[r * stride + j0 - c0..][..cols].copy_from_slice(&p[..cols]);
            }
        }
    }
}

impl Quant {
    /// `gemm` for the `sdot` layout: blocks of rows (or, few rows, groups of output panels), one task each.
    #[inline(never)]
    fn gemm4(&self, a: &[f32], m: usize, bias: Option<&[f32]>, wide: bool) -> Vec<f32> {
        let (n, k, g) = (self.n, self.k, self.group);
        let np = n.div_ceil(8);
        static ZERO_BIAS: [f32; 4096] = [0.0; 4096];
        let zero = if bias.is_some() || np * 8 <= ZERO_BIAS.len() { Vec::new() } else { crate::pool::zeros(np * 8) };
        let bias = bias.unwrap_or(if zero.is_empty() { &ZERO_BIAS[..np * 8] } else { &zero });
        let mut out = crate::pool::any(m * n); // every value is written
        // Arm's matrix unit (`sme`): the whole product on this thread, the same bits
        #[cfg(all(target_arch = "aarch64", target_vendor = "apple"))]
        if sme::gemm(self, a, m, bias, wide, &mut out) {
            if !zero.is_empty() {
                crate::pool::give(zero);
            }
            return out;
        }
        let work = m * n * k;
        let mb = crate::par::block_rows(m, 32);
        let threads = crate::par::threads();
        if threads > 1 && m.div_ceil(mb) < 2 * threads && np >= 2 * threads && work >= crate::par::MIN_WORK {
            let (q, sa) = if wide { pack_rows16(a, m / 2, k, g) } else { pack_rows(a, m, k, g) };
            let pg = np.div_ceil(4 * threads);
            let parts = crate::par::map(np.div_ceil(pg), work, |grp| {
                let (jp0, jp1) = (grp * pg, (grp * pg + pg).min(np));
                let w = (jp1 - jp0) * 8;
                let mut o = vec![0f32; m * w];
                self.block4(&q, &sa, m, jp0, jp1, bias, &mut o, jp0 * 8, w);
                o
            });
            for (grp, o) in parts.iter().enumerate() {
                let j0 = grp * pg * 8;
                let w = o.len() / m;
                let c = w.min(n - j0);
                for r in 0..m {
                    out[r * n + j0..r * n + j0 + c].copy_from_slice(&o[r * w..r * w + c]);
                }
            }
            crate::pool::give_i8(q);
            crate::pool::give(sa);
            if !zero.is_empty() {
                crate::pool::give(zero);
            }
            return out;
        }
        crate::par::chunks_mut(&mut out, mb * n, work, |blk, out| {
            let (r0, rows) = (blk * mb, out.len() / n);
            let (q, sa) = if wide { pack_rows16(&a[r0 / 2 * k..(r0 + rows) / 2 * k], rows / 2, k, g) } else { pack_rows(&a[r0 * k..(r0 + rows) * k], rows, k, g) };
            self.block4(&q, &sa, rows, 0, np, bias, out, 0, n);
            crate::pool::give_i8(q);
            crate::pool::give(sa);
        });
        if !zero.is_empty() {
            crate::pool::give(zero);
        }
        out
    }

    /// `rows` activation rows (`q`, `sa`) x output panels jp0..jp1 into `out` (row r, column j at r * stride + j - c0).
    #[allow(clippy::too_many_arguments)]
    #[inline(never)]
    fn block4(&self, q: &[i8], sa: &[f32], rows: usize, jp0: usize, jp1: usize, bias: &[f32], out: &mut [f32], c0: usize, stride: usize) {
        #[cfg(target_arch = "aarch64")]
        #[allow(unsafe_code)]
        if self.lay == Lay::Col4 {
            let p = neon::Product::<8, 1, 32>::new(q, sa, rows, self.k, &self.w, &self.s, self.k, self.group);
            self.each_panel(jp0, jp1, rows, rows, bias, out, c0, stride, |jp, bias, out, stride| {
                // SAFETY: NEON is mandatory on aarch64.
                unsafe { neon::panel_col(&p, rows, jp, bias, out, stride) }
            });
        } else if self.int4 {
            self.block_dot::<{ neon::W4 }>(q, sa, rows, jp0, jp1, bias, out, c0, stride)
        } else {
            self.block_dot::<{ neon::W8 }>(q, sa, rows, jp0, jp1, bias, out, c0, stride)
        }
        #[cfg(not(target_arch = "aarch64"))]
        {
            let (n, k, g) = (self.n, self.k, self.group);
            let ng = k / g;
            let pb = self.panel_bytes();
            assert!(q.len() >= rows * k && sa.len() >= rows * ng && g % 16 == 0);
            for jp in jp0..jp1 {
                let w = &self.w[jp * pb..(jp + 1) * pb];
                let sw = &self.s[jp * ng * 8..(jp + 1) * ng * 8];
                let j0 = jp * 8;
                let cols = 8.min(n - j0);
                let mut r = 0;
                while r < rows {
                    let rr = 4.min(rows - r);
                    let mut t = [[0f32; 8]; 4];
                    tile4(rr, self.int4, &q[r * k..(r + rr) * k], &sa[r * ng..(r + rr) * ng], w, sw, k, g, &mut t);
                    for (i, t) in t.iter().enumerate().take(rr) {
                        let o = (r + i) * stride + j0 - c0;
                        for l in 0..cols {
                            out[o + l] = t[l] + bias[j0 + l];
                        }
                    }
                    r += rr;
                }
            }
        }
    }

    /// `block4` in the `sdot` layout, which is built only where there is dotprod (`Quant::new`).
    #[cfg(target_arch = "aarch64")]
    #[allow(clippy::too_many_arguments, unsafe_code)]
    fn block_dot<const W: usize>(&self, q: &[i8], sa: &[f32], rows: usize, jp0: usize, jp1: usize, bias: &[f32], out: &mut [f32], c0: usize, stride: usize) {
        let p = neon::Product::<16, 1, W>::new(q, sa, rows, self.k, &self.w, &self.s, self.k, self.group);
        let mut jp = jp0;
        if rows == 1 || rows == 2 {
            // pairs of whole panels
            let two = jp1.min(self.n / 8).saturating_sub(jp0) / 2;
            if two > 0 {
                let (bias, out) = (&bias[jp0 * 8..], &mut out[jp0 * 8 - c0..]);
                if rows == 1 {
                    // SAFETY: the layout is built only where there is dotprod.
                    unsafe { neon::dot4_2p::<1, W>(&p, jp0, two, bias, out, stride) }
                } else {
                    // SAFETY: as above.
                    unsafe { neon::dot4_2p::<2, W>(&p, jp0, two, bias, out, stride) }
                }
                jp += 2 * two;
            }
        }
        self.each_panel(jp, jp1, rows, rows, bias, out, c0, stride, |jp, bias, out, stride| {
            // SAFETY: as above.
            unsafe { neon::panel4(&p, rows, jp, bias, out, stride) }
        });
    }
}

/// `rr` (1..=4) activation rows x one panel (8 outputs) in the `sdot` layout -> t[row][output], portable (the layout
/// is built only for the aarch64 `sdot` path, which has its own loop: `neon::panel4`; this keeps other targets compiling).
#[cfg(not(target_arch = "aarch64"))]
#[allow(clippy::too_many_arguments)]
fn tile4(rr: usize, int4: bool, a: &[i8], sa: &[f32], w: &[u8], sw: &[f32], k: usize, g: usize, t: &mut [[f32; 8]; 4]) {
    let ng = k / g;
    assert!((1..=4).contains(&rr) && a.len() >= rr * k && sa.len() >= rr * ng);
    assert!(w.len() >= k * if int4 { 4 } else { 8 } && sw.len() >= ng * 8 && g % 16 == 0 && k % g == 0);
    for r in 0..rr {
        for o in 0..8 {
            let mut f = 0f32;
            for c in 0..ng {
                let mut d = 0i32;
                for kk in c * g..(c + 1) * g {
                    let (b, hi) = place(Lay::Dot4, int4, o, kk);
                    let v = if int4 { (if hi { w[b] & 0xf0 } else { w[b] << 4 }) as i8 } else { w[b] as i8 };
                    d += a[r * k + kk] as i32 * v as i32;
                }
                f += d as f32 * (sw[c * 8 + o] * sa[r * ng + c]);
            }
            t[r][o] = f;
        }
    }
}

/// Rows of `a` (k each) -> int8 per `g` values, interleaved in row pairs; lane scales in the order of the kernel's
/// 2 x 2 blocks (MMLA_LANES).
fn pack_act(a: &[f32], m: usize, k: usize, g: usize) -> Act {
    let pairs = m.div_ceil(2);
    let ng = k / g;
    let mut q = if m % 2 == 0 { crate::pool::any_i8(pairs * 2 * k) } else { crate::pool::zeros_i8(pairs * 2 * k) };
    let mut s = if m % 2 == 0 { crate::pool::any(pairs * ng * 4) } else { crate::pool::zeros(pairs * ng * 4) };
    for p in 0..pairs {
        let r0 = 2 * p;
        let dst = &mut q[p * 2 * k..(p + 1) * 2 * k];
        if r0 + 1 < m {
            let r1 = r0 + 1;
            for c in 0..ng {
                let x0 = &a[r0 * k + c * g..r0 * k + (c + 1) * g];
                let x1 = &a[r1 * k + c * g..r1 * k + (c + 1) * g];
                let max0 = absmax(x0);
                let max1 = absmax(x1);
                let inv0 = if max0 > 0.0 { 127.0 / max0 } else { 0.0 };
                let inv1 = if max1 > 0.0 { 127.0 / max1 } else { 0.0 };
                for st in 0..g / 8 {
                    let o = (c * g / 8 + st) * 16;
                    let (d0, d1) = dst[o..o + 16].split_at_mut(8);
                    quant8(&x0[st * 8..st * 8 + 8], inv0, d0);
                    quant8(&x1[st * 8..st * 8 + 8], inv1, d1);
                }
                let sv = &mut s[(p * ng + c) * 4..(p * ng + c + 1) * 4];
                let (s0, s1) = (max0 / 127.0, max1 / 127.0);
                sv[0] = s0;
                sv[1] = s0;
                sv[2] = s1;
                sv[3] = s1;
            }
        } else {
            for c in 0..ng {
                let x = &a[r0 * k + c * g..r0 * k + (c + 1) * g];
                let max = absmax(x);
                let inv = if max > 0.0 { 127.0 / max } else { 0.0 };
                for st in 0..g / 8 {
                    let o = (c * g / 8 + st) * 16;
                    quant8(&x[st * 8..st * 8 + 8], inv, &mut dst[o..o + 8]);
                }
                let sv = &mut s[(p * ng + c) * 4..(p * ng + c + 1) * 4];
                let s0 = max / 127.0;
                sv[0] = s0;
                sv[1] = s0;
            }
        }
    }
    Act { q, s }
}

/// Rows of `a` (k each) -> plain int8 rows (m x k) and one scale per row and group (m x k / g): the `sdot` path's
/// activations, quantized exactly as `pack_act` does.
fn pack_rows(a: &[f32], m: usize, k: usize, g: usize) -> (Vec<i8>, Vec<f32>) {
    let ng = k / g;
    let mut q = crate::pool::any_i8(m * k);
    let mut s = crate::pool::any(m * ng);
    for r in 0..m {
        for c in 0..ng {
            let x = &a[r * k + c * g..r * k + (c + 1) * g];
            let max = absmax(x);
            let inv = if max > 0.0 { 127.0 / max } else { 0.0 };
            #[cfg(target_arch = "aarch64")]
            {
                let dst = &mut q[r * k + c * g..r * k + (c + 1) * g];
                quant_group_neon(x, inv, dst);
            }
            #[cfg(not(target_arch = "aarch64"))]
            for st in 0..g / 8 {
                let o = r * k + c * g + st * 8;
                quant8(&x[st * 8..st * 8 + 8], inv, &mut q[o..o + 8]);
            }
            s[r * ng + c] = max / 127.0;
        }
    }
    (q, s)
}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
#[allow(unsafe_code)]
fn quant_group_neon(x: &[f32], inv: f32, out: &mut [i8]) {
    use core::arch::aarch64::*;
    #[inline]
    #[target_feature(enable = "neon")]
    fn run(x: &[[f32; 16]], inv: f32, out: &mut [[i8; 16]]) {
        let v = vdupq_n_f32(inv);
        for (x, out) in x.iter().zip(out) {
            let a = reg::f32x16(x).map(|x| vcvtaq_s32_f32(vmulq_f32(x, v)));
            let h0 = vcombine_s16(vqmovn_s32(a[0]), vqmovn_s32(a[1]));
            let h1 = vcombine_s16(vqmovn_s32(a[2]), vqmovn_s32(a[3]));
            reg::put_s8x16(out, vcombine_s8(vqmovn_s16(h0), vqmovn_s16(h1)));
        }
    }
    assert!(x.len() == out.len() && x.len() % 16 == 0);
    // SAFETY: NEON is mandatory on aarch64.
    unsafe { run(x.as_chunks().0, inv, out.as_chunks_mut().0) }
}

/// `pack_act` at 16-bit precision: row r of `a` becomes the pair (hi, lo) of int8 rows (`quant16`), their lane scales
/// 255 s and s with s = max / 32512.
fn pack_act16(a: &[f32], m: usize, k: usize, g: usize) -> Act {
    let ng = k / g;
    let mut q = crate::pool::any_i8(m * 2 * k);
    let mut s = crate::pool::any(m * ng * 4);
    for r in 0..m {
        let dst = &mut q[r * 2 * k..(r + 1) * 2 * k];
        for c in 0..ng {
            let x = &a[r * k + c * g..r * k + (c + 1) * g];
            let max = absmax(x);
            let inv = if max > 0.0 { W16 / max } else { 0.0 };
            for st in 0..g / 8 {
                let o = (c * g / 8 + st) * 16;
                let (hi, lo) = dst[o..o + 16].split_at_mut(8);
                quant16(&x[st * 8..st * 8 + 8], inv, hi, lo);
            }
            let sv = &mut s[(r * ng + c) * 4..(r * ng + c + 1) * 4];
            for (l, &(ri, _)) in MMLA_LANES.iter().enumerate() {
                sv[l] = max / W16 * if ri == 0 { 255.0 } else { 1.0 };
            }
        }
    }
    Act { q, s }
}

/// `pack_rows` at 16-bit precision: row r of `a` becomes rows 2r (hi) and 2r + 1 (lo), as `pack_act16`.
fn pack_rows16(a: &[f32], m: usize, k: usize, g: usize) -> (Vec<i8>, Vec<f32>) {
    let ng = k / g;
    let mut q = crate::pool::any_i8(2 * m * k);
    let mut s = crate::pool::any(2 * m * ng);
    for r in 0..m {
        let (hi, lo) = q[2 * r * k..(2 * r + 2) * k].split_at_mut(k);
        for c in 0..ng {
            let x = &a[r * k + c * g..r * k + (c + 1) * g];
            let max = absmax(x);
            let inv = if max > 0.0 { W16 / max } else { 0.0 };
            for st in 0..g / 8 {
                let o = c * g + st * 8;
                quant16(&x[st * 8..st * 8 + 8], inv, &mut hi[o..o + 8], &mut lo[o..o + 8]);
            }
            s[2 * r * ng + c] = 255.0 * max / W16;
            s[(2 * r + 1) * ng + c] = max / W16;
        }
    }
    (q, s)
}

/// The largest 16-bit activation code: 127 * 255 + 127 (two digits in -127..=127, base 255).
const W16: f32 = 32512.0;

/// 8 values times `inv` (at most 32512 in size) as v ~ 255 hi + lo, both in -127..=127 (so every integer kernel takes
/// them as it takes `quant8`'s): hi = round(v / 255), lo = round(v - 255 hi).
#[inline(always)]
fn quant16(x: &[f32], inv: f32, hi: &mut [i8], lo: &mut [i8]) {
    assert!(x.len() >= 8 && hi.len() >= 8 && lo.len() >= 8);
    #[cfg(target_arch = "aarch64")]
    #[allow(unsafe_code)]
    {
        use core::arch::aarch64::*;
        #[inline]
        #[target_feature(enable = "neon")]
        fn run(x: &[f32; 8], inv: f32, hi: &mut [i8; 8], lo: &mut [i8; 8]) {
            let (iv, b, ib, lim) = (vdupq_n_f32(inv), vdupq_n_f32(255.0), vdupq_n_f32(1.0 / 255.0), vdupq_n_s32(127));
            let mut h = [vdupq_n_s32(0); 2];
            let mut l = [vdupq_n_s32(0); 2];
            for (i, x) in x.as_chunks::<4>().0.iter().enumerate() {
                let v = vmulq_f32(reg::f32x4(x), iv);
                let hv = vcvtaq_s32_f32(vmulq_f32(v, ib));
                let lv = vcvtaq_s32_f32(vfmsq_f32(v, vcvtq_f32_s32(hv), b));
                h[i] = hv;
                l[i] = vmaxq_s32(vminq_s32(lv, lim), vnegq_s32(lim));
            }
            reg::put_s8x8(hi, vqmovn_s16(vcombine_s16(vqmovn_s32(h[0]), vqmovn_s32(h[1]))));
            reg::put_s8x8(lo, vqmovn_s16(vcombine_s16(vqmovn_s32(l[0]), vqmovn_s32(l[1]))));
        }
        // SAFETY: NEON is mandatory on aarch64.
        unsafe { run(array(x), inv, array_mut(hi), array_mut(lo)) }
    }
    #[cfg(not(target_arch = "aarch64"))]
    for i in 0..8 {
        let v = x[i] * inv;
        let h = (v * (1.0 / 255.0)).round();
        hi[i] = h as i8;
        lo[i] = (v - 255.0 * h).round().clamp(-127.0, 127.0) as i8;
    }
}

#[inline(always)]
fn absmax(x: &[f32]) -> f32 {
    #[cfg(target_arch = "aarch64")]
    #[allow(unsafe_code)]
    {
        use core::arch::aarch64::*;
        #[inline]
        #[target_feature(enable = "neon")]
        fn run(x: &[f32]) -> f32 {
            let mut m = [vdupq_n_f32(0.0); 4];
            let (blocks, rest) = x.as_chunks::<16>();
            for c in blocks {
                let v = reg::f32x16(c);
                for i in 0..4 {
                    m[i] = vmaxnmq_f32(m[i], vabsq_f32(v[i]));
                }
            }
            if let Some(c) = rest.first_chunk::<8>() {
                let c = c.as_chunks::<4>().0;
                m[0] = vmaxnmq_f32(m[0], vabsq_f32(reg::f32x4(&c[0])));
                m[1] = vmaxnmq_f32(m[1], vabsq_f32(reg::f32x4(&c[1])));
            }
            vmaxnmvq_f32(vmaxnmq_f32(vmaxnmq_f32(m[0], m[1]), vmaxnmq_f32(m[2], m[3])))
        }
        // SAFETY: NEON is mandatory on aarch64.
        unsafe { run(x) }
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        // 16 independent lanes so the reduction vectorizes (max is exact in any order); `v > m` skips NaN as `max` does,
        // and is one instruction
        let mut m = [0f32; 16];
        let mut it = x.chunks_exact(16);
        for c in &mut it {
            for l in 0..16 {
                let v = c[l].abs();
                m[l] = if v > m[l] { v } else { m[l] };
            }
        }
        for c in it.remainder().chunks_exact(8) {
            for l in 0..8 {
                let v = c[l].abs();
                m[l] = if v > m[l] { v } else { m[l] };
            }
        }
        m.iter().fold(0f32, |a, &b| a.max(b))
    }
}

/// 8 values times `inv`, rounded half away from zero, to int8.
#[inline(always)]
fn quant8(x: &[f32], inv: f32, out: &mut [i8]) {
    #[cfg(target_arch = "aarch64")]
    #[allow(unsafe_code)]
    {
        use core::arch::aarch64::*;
        #[inline]
        #[target_feature(enable = "neon")]
        fn run(x: &[f32; 8], inv: f32, out: &mut [i8; 8]) {
            let v = vdupq_n_f32(inv);
            let x = x.as_chunks::<4>().0;
            let a = vcvtaq_s32_f32(vmulq_f32(reg::f32x4(&x[0]), v));
            let b = vcvtaq_s32_f32(vmulq_f32(reg::f32x4(&x[1]), v));
            reg::put_s8x8(out, vqmovn_s16(vcombine_s16(vqmovn_s32(a), vqmovn_s32(b))));
        }
        // SAFETY: NEON is mandatory on aarch64.
        unsafe { run(array(x), inv, array_mut(out)) }
    }
    #[cfg(not(target_arch = "aarch64"))]
    for (v, o) in x[..8].iter().zip(out[..8].iter_mut()) {
        let r = v * inv;
        *o = (r + if r >= 0.0 { 0.5 } else { -0.5 }) as i8; // round half away from zero
    }
}

/// One kernel call: rp (1, 2) row pairs x the 4 output pairs of one panel, 2 x 2 blocks of f32 into t[row pair][pair].
#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn tile(path: Path, rp: usize, int4: bool, a: &[i8], sa: &[f32], w: &[u8], sw: &[f32], k: usize, g: usize, t: &mut [[[f32; 4]; 4]; RPMAX]) {
    let ng = k / g;
    assert!((1..=RPMAX).contains(&rp) && (rp <= 2 || path == Path::Mmla) && a.len() >= rp * 2 * k && sa.len() >= rp * ng * 4);
    assert!(w.len() >= k * if int4 { 4 } else { 8 } && sw.len() >= ng * 8 && g % 16 == 0 && k % g == 0);
    match path {
        // `block_neon` takes whole panels and does not come here; the tests look at single blocks
        #[cfg(all(test, target_arch = "aarch64"))]
        Path::Mmla | Path::Neon => {
            macro_rules! go {
                ($f:ident, $w:ident) => {{
                    let p = neon::Product::<32, 4, { neon::$w }>::new(a, sa, 1, 2 * k, w, sw, k, g);
                    #[allow(unsafe_code)]
                    // SAFETY: NEON is mandatory on aarch64, and `path` found i8mm on this CPU for `mmla`.
                    unsafe { neon::$f(&p, &mut t[0]) }
                }};
            }
            assert!(rp == 1);
            match (path, int4) {
                (Path::Mmla, true) => go!(mmla, W4),
                (Path::Mmla, false) => go!(mmla, W8),
                (_, true) => go!(plain, W4),
                (_, false) => go!(plain, W8),
            }
        }
        #[cfg(all(target_arch = "arm", any(target_os = "android", target_os = "linux")))]
        Path::Neon => {
            match (rp, int4) {
                (2, true) => neon_arm::plain::<2, true>(a, sa, w, sw, k, g, t),
                (2, false) => neon_arm::plain::<2, false>(a, sa, w, sw, k, g, t),
                (_, true) => neon_arm::plain::<1, true>(a, sa, w, sw, k, g, t),
                (_, false) => neon_arm::plain::<1, false>(a, sa, w, sw, k, g, t),
            }
        }
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        Path::Wasm => {
            match (rp, int4) {
                (2, true) => wasm::tile::<2, true>(a, sa, w, sw, k, g, t),
                (2, false) => wasm::tile::<2, false>(a, sa, w, sw, k, g, t),
                (_, true) => wasm::tile::<1, true>(a, sa, w, sw, k, g, t),
                (_, false) => wasm::tile::<1, false>(a, sa, w, sw, k, g, t),
            }
        }
        _ => tile_scalar(rp, int4, a, sa, w, sw, k, g, t),
    }
}

/// The integer product in plain Rust, same layout and lane order (MMLA_LANES).
#[allow(clippy::too_many_arguments)]
fn tile_scalar(rp: usize, int4: bool, a: &[i8], sa: &[f32], w: &[u8], sw: &[f32], k: usize, g: usize, t: &mut [[[f32; 4]; 4]; RPMAX]) {
    let ng = k / g;
    let wv = |o: usize, kk: usize| -> i32 {
        let base = (o / 2) * 16 + (o % 2) * 8 + kk % 8;
        if int4 {
            let b = w[base + (kk / 16) * 64];
            (if (kk / 8) % 2 == 0 { b << 4 } else { b & 0xf0 }) as i8 as i32
        } else {
            w[base + (kk / 8) * 64] as i8 as i32
        }
    };
    for r in 0..rp {
        for pp in 0..4 {
            for (lane, &(ri, oi)) in MMLA_LANES.iter().enumerate() {
                let o = 2 * pp + oi;
                let mut f = 0f32;
                for c in 0..ng {
                    let mut d = 0i32;
                    for kk in c * g..(c + 1) * g {
                        d += a[r * 2 * k + (kk / 8) * 16 + ri * 8 + kk % 8] as i32 * wv(o, kk);
                    }
                    f += d as f32 * (sa[(r * ng + c) * 4 + lane] * sw[c * 8 + o]);
                }
                t[r][pp][lane] = f;
            }
        }
    }
}

#[cfg(target_arch = "aarch64")]
#[allow(unsafe_code, clippy::needless_range_loop)]
mod neon {
    use super::reg::*;
    use super::view::{RowsMut, Table, TableMut};
    use core::arch::aarch64::*;

    /// [scale of output 2p, 2p + 1] twice: the weight half of a 2 x 2 block's lane scales (both lane orders).
    #[inline]
    #[target_feature(enable = "neon")]
    fn wscale(sw: &[f32; 2]) -> float32x4_t {
        let v = f32x2(sw);
        vcombine_f32(v, v)
    }

    /// int4 vector -> (low nibbles, high nibbles), times 16.
    #[inline]
    #[target_feature(enable = "neon")]
    fn unpack(v: int8x16_t) -> (int8x16_t, int8x16_t) {
        (vshlq_n_s8::<4>(v), vandq_s8(v, vdupq_n_s8(0xf0u8 as i8)))
    }

    /// The 2 x 2 blocks of one row pair (a whole block of `tile`) + 8 bias values into rows 0 and 1 of `o`, from block `at` on: row 0 is
    /// lanes 0, 1 of every pair, row 1 lanes 2, 3.
    #[inline]
    #[target_feature(enable = "neon")]
    fn put_pair(t: &[float32x4_t; 4], b0: float32x4_t, b1: float32x4_t, at: usize, mut o: RowsMut<f32, 2, 4>) {
        put_f32x4(o.at(0, at), vaddq_f32(vcombine_f32(vget_low_f32(t[0]), vget_low_f32(t[1])), b0));
        put_f32x4(o.at(0, at + 1), vaddq_f32(vcombine_f32(vget_low_f32(t[2]), vget_low_f32(t[3])), b1));
        put_f32x4(o.at(1, at), vaddq_f32(vcombine_f32(vget_high_f32(t[0]), vget_high_f32(t[1])), b0));
        put_f32x4(o.at(1, at + 1), vaddq_f32(vcombine_f32(vget_high_f32(t[2]), vget_high_f32(t[3])), b1));
    }

    macro_rules! smmla {
        ($acc:expr, $a:expr, $w:expr) => {
            // smmla (the i8mm intrinsics are still unstable in core::arch)
            // SAFETY: one instruction on the three registers named, in a function that enables i8mm; no memory.
            unsafe { core::arch::asm!("smmla {acc:v}.4s, {a:v}.16b, {w:v}.16b", acc = inout(vreg) $acc, a = in(vreg) $a, w = in(vreg) $w, options(pure, nomem, nostack)) }
        };
    }
    /// The weights of 16 k x 8 outputs in bytes: int4 and int8.
    pub const W4: usize = 64;
    pub const W8: usize = 128;

    /// What the kernels multiply: rows (or row pairs) of codes in blocks of `A` with their scales (`S` a group), and
    /// panels of 8 outputs, `W` bytes of weights for a block and 8 scales a group; all in `ng` groups of `steps` blocks.
    pub struct Product<'a, const A: usize, const S: usize, const W: usize> {
        a: Table<'a, i8, A>,
        sa: Table<'a, f32, S>,
        w: Table<'a, u8, W>,
        sw: Table<'a, f32, 8>,
        ng: usize,
        steps: usize,
    }

    impl<'a, const A: usize, const S: usize, const W: usize> Product<'a, A, S, W> {
        /// `rows` rows, `stride` codes each, by all the panels in `w` and `sw`; `k` inputs in groups of `g`.
        #[allow(clippy::too_many_arguments)]
        pub fn new(a: &'a [i8], sa: &'a [f32], rows: usize, stride: usize, w: &'a [u8], sw: &'a [f32], k: usize, g: usize) -> Self {
            // a block is 8 or 16 inputs of a row or a row pair
            let block = A.min(16);
            assert!(g > 0 && g % 16 == 0 && k % g == 0);
            let (ng, steps) = (k / g, g / block);
            let panels = (w.len() / (ng * steps * W).max(1)).min(sw.len() / (ng * 8).max(1));
            Product {
                a: Table::new(a, rows, stride, ng, steps),
                sa: Table::new(sa, rows, S * ng, ng, 1),
                w: Table::new(w, panels, ng * steps * W, ng, steps),
                sw: Table::new(sw, panels, ng * 8, ng, 1),
                ng,
                steps,
            }
        }
    }

    /// i8mm: one smmla per (row pair, output pair) and 8 k gives the whole 2 x 2 block: row pairs `from .. from + RP` x
    /// the 4 output pairs of panel `jp`, each block's lanes in MMLA_LANES order.
    #[inline]
    #[target_feature(enable = "neon,i8mm")]
    fn mmla_acc<const RP: usize, const W: usize>(p: &Product<32, 4, W>, from: usize, jp: usize) -> [[float32x4_t; 4]; RP] {
        let mut accf = [[vdupq_n_f32(0.0); 4]; RP];
        // a step: 16 k, and 4 vectors of weights for all of them (int4) or twice 4 for 8 k each (int8)
        let (ng, steps) = (p.ng, p.steps);
        assert!(steps > 0);
        let (a, sa, w, sw) = (p.a.rows::<RP>(from, ng, steps), p.sa.rows::<RP>(from, ng, 1), p.w.rows::<1>(jp, ng, steps), p.sw.rows::<1>(jp, ng, 1));
        for c in 0..ng {
            let mut acc = [[vdupq_n_s32(0); 4]; RP];
            let (a, sa, w) = (a.group(c), sa.group(c), w.group(c));
            for i in 0..steps {
                let w = w.at(0, i).as_chunks::<16>().0;
                if W == W4 {
                    let (l0, h0) = unpack(codes(&w[0]));
                    let (l1, h1) = unpack(codes(&w[1]));
                    let (l2, h2) = unpack(codes(&w[2]));
                    let (l3, h3) = unpack(codes(&w[3]));
                    for r in 0..RP {
                        let a = a.at(r, i).as_chunks::<16>().0;
                        let (a0, a1) = (s8x16(&a[0]), s8x16(&a[1]));
                        smmla!(acc[r][0], a0, l0);
                        smmla!(acc[r][1], a0, l1);
                        smmla!(acc[r][2], a0, l2);
                        smmla!(acc[r][3], a0, l3);
                        smmla!(acc[r][0], a1, h0);
                        smmla!(acc[r][1], a1, h1);
                        smmla!(acc[r][2], a1, h2);
                        smmla!(acc[r][3], a1, h3);
                    }
                } else {
                    for (h, w) in w.as_chunks::<4>().0.iter().enumerate() {
                        let w: [int8x16_t; 4] = [codes(&w[0]), codes(&w[1]), codes(&w[2]), codes(&w[3])];
                        for r in 0..RP {
                            let a0 = s8x16(&a.at(r, i).as_chunks::<16>().0[h]);
                            smmla!(acc[r][0], a0, w[0]);
                            smmla!(acc[r][1], a0, w[1]);
                            smmla!(acc[r][2], a0, w[2]);
                            smmla!(acc[r][3], a0, w[3]);
                        }
                    }
                }
            }
            let s = sw.group(c).at(0, 0).as_chunks::<2>().0;
            let s = [wscale(&s[0]), wscale(&s[1]), wscale(&s[2]), wscale(&s[3])];
            for r in 0..RP {
                let sav = f32x4(sa.at(r, 0));
                for p in 0..4 {
                    accf[r][p] = vfmaq_f32(accf[r][p], vcvtq_f32_s32(acc[r][p]), vmulq_f32(sav, s[p]));
                }
            }
        }
        accf
    }

    /// The first row pair by the first panel, as `tile` gives it.
    #[cfg(test)]
    #[target_feature(enable = "neon,i8mm")]
    pub fn mmla<const W: usize>(p: &Product<32, 4, W>, t: &mut [[f32; 4]; 4]) {
        *t = mmla_acc::<1, W>(p, 0, 0)[0].map(|v| vgetq(v));
    }

    /// `mmla` with plain NEON.
    #[cfg(test)]
    #[target_feature(enable = "neon")]
    pub fn plain<const W: usize>(p: &Product<32, 4, W>, t: &mut [[f32; 4]; 4]) {
        *t = plain_acc::<1, W>(p, 0, 0)[0].map(|v| vgetq(v));
    }

    #[cfg(test)]
    #[inline]
    #[target_feature(enable = "neon")]
    fn vgetq(v: float32x4_t) -> [f32; 4] {
        let mut t = [0f32; 4];
        put_f32x4(&mut t, v);
        t
    }

    /// `pairs` row pairs of a `Product` by `$kern`, the first of `$most` that is left per call (else 1), x panel `$jp`: rows 2p and 2p + 1
    /// of the sums + bias at out[2p * stride..] and one row further.
    macro_rules! by_pairs {
        ($kern:ident, [$($most:literal)*], $product:ident, $jp:ident, $bias:ident, $pairs:ident, $out:ident, $stride:ident) => {
            let b = $bias.as_chunks::<4>().0;
            let (b0, b1) = (f32x4(&b[0]), f32x4(&b[1]));
            let mut out = TableMut::new($out, 2 * $pairs, $stride, 2);
            let mut p = 0;
            macro_rules! go {
                ($n:literal) => {{
                    let acc = $kern::<$n, W>($product, p, $jp);
                    for (r, t) in acc.iter().enumerate() {
                        put_pair(t, b0, b1, 0, out.rows(2 * (p + r)));
                    }
                    p += $n;
                }};
            }
            while p < $pairs {
                match $pairs - p {
                    $($most.. => go!($most),)*
                    _ => go!(1),
                }
            }
        };
    }

    /// i8mm: `pairs` row pairs x one panel of 8 outputs, 4 pairs per `mmla_acc` while they last (then 2, 1).
    #[target_feature(enable = "neon,i8mm")]
    pub fn panel_mm<const W: usize>(p: &Product<32, 4, W>, pairs: usize, jp: usize, bias: &[f32; 8], out: &mut [f32], stride: usize) {
        by_pairs!(mmla_acc, [4 2], p, jp, bias, pairs, out, stride);
    }

    /// Plain NEON: `pairs` row pairs x one panel of 8 outputs, 2 pairs per `plain_acc` while they last.
    #[target_feature(enable = "neon")]
    pub fn panel_pairs<const W: usize>(p: &Product<32, 4, W>, pairs: usize, jp: usize, bias: &[f32; 8], out: &mut [f32], stride: usize) {
        by_pairs!(plain_acc, [2], p, jp, bias, pairs, out, stride);
    }

    /// i8mm: `pairs` row pairs x `two` pairs of panels (16 outputs) from `jp0` on: reuses each activation load across
    /// both panels.
    #[inline(never)]
    #[target_feature(enable = "neon,i8mm")]
    pub fn panel_mm2<const W: usize>(p: &Product<32, 4, W>, pairs: usize, jp0: usize, two: usize, bias: &[f32], out: &mut [f32], stride: usize) {
        let mut out = TableMut::<f32, 4>::new(out, 2 * pairs, stride, 4 * two);
        let (ng, steps) = (p.ng, p.steps);
        assert!(steps > 0);
        for (n, bias) in bias.as_chunks::<16>().0[..two].iter().enumerate() {
            let jp = jp0 + 2 * n;
            for pair in 0..pairs {
                let mut accf0 = [vdupq_n_f32(0.0); 4];
                let mut accf1 = [vdupq_n_f32(0.0); 4];
                let (a, sa) = (p.a.rows::<1>(pair, ng, steps), p.sa.rows::<1>(pair, ng, 1));
                let (w0, w1, sw0, sw1) = (p.w.rows::<1>(jp, ng, steps), p.w.rows::<1>(jp + 1, ng, steps), p.sw.rows::<1>(jp, ng, 1), p.sw.rows::<1>(jp + 1, ng, 1));
                for c in 0..ng {
                    let mut acc0 = [vdupq_n_s32(0); 4];
                    let mut acc1 = [vdupq_n_s32(0); 4];
                    let (a, sa, w0, w1) = (a.group(c), sa.group(c), w0.group(c), w1.group(c));
                    for i in 0..steps {
                        let a = a.at(0, i).as_chunks::<16>().0;
                        let (a0, a1) = (s8x16(&a[0]), s8x16(&a[1]));
                        macro_rules! panel {
                            ($w:expr, $acc:ident) => {
                                let w = $w.at(0, i).as_chunks::<16>().0;
                                if W == W4 {
                                    // each nibble next to its use: unpacking all of them first costs the small cores a sixth
                                    let v = [codes(&w[0]), codes(&w[1]), codes(&w[2]), codes(&w[3])];
                                    for p in 0..4 {
                                        smmla!($acc[p], a0, unpack(v[p]).0);
                                    }
                                    for p in 0..4 {
                                        smmla!($acc[p], a1, unpack(v[p]).1);
                                    }
                                } else {
                                    for p in 0..4 {
                                        smmla!($acc[p], a0, codes(&w[p]));
                                    }
                                    for p in 0..4 {
                                        smmla!($acc[p], a1, codes(&w[p + 4]));
                                    }
                                }
                            };
                        }
                        panel!(w0, acc0);
                        panel!(w1, acc1);
                    }
                    let sav = f32x4(sa.at(0, 0));
                    let (s0, s1) = (sw0.group(c).at(0, 0).as_chunks::<2>().0, sw1.group(c).at(0, 0).as_chunks::<2>().0);
                    for p in 0..4 {
                        accf0[p] = vfmaq_f32(accf0[p], vcvtq_f32_s32(acc0[p]), vmulq_f32(sav, wscale(&s0[p])));
                        accf1[p] = vfmaq_f32(accf1[p], vcvtq_f32_s32(acc1[p]), vmulq_f32(sav, wscale(&s1[p])));
                    }
                }
                let b = f32x16(bias);
                put_pair(&accf0, b[0], b[1], 4 * n, out.rows(2 * pair));
                put_pair(&accf1, b[2], b[3], 4 * n + 2, out.rows(2 * pair));
            }
        }
    }

    macro_rules! sdot_lane {
        ($acc:expr, $w:expr, $a:expr, $l:literal) => {
            // sdot by element (vdotq_laneq_s32 is still unstable in core::arch)
            // SAFETY: one instruction on the three registers named, in a function that enables dotprod; no memory.
            unsafe { core::arch::asm!(concat!("sdot {acc:v}.4s, {w:v}.16b, {a:v}.4b[", $l, "]"), acc = inout(vreg) $acc, w = in(vreg) $w, a = in(vreg) $a, options(pure, nomem, nostack)) }
        };
    }

    /// `rows` rows of a `Product` x panel `$jp` by `$kern`, 8 per call while they last (then 4, 2, 1): row r's 8 sums + bias at
    /// out[r * stride..].
    macro_rules! by_rows {
        ($kern:ident $(::<$w:ident>)?, $product:ident, $jp:ident, $bias:ident, $rows:ident, $out:ident, $stride:ident) => {
            let b = $bias.as_chunks::<4>().0;
            let b = [f32x4(&b[0]), f32x4(&b[1])];
            let mut out = TableMut::<f32, 4>::new($out, $rows, $stride, 2);
            let mut r = 0;
            macro_rules! go {
                ($n:literal) => {{
                    $kern::<$n $(, $w)?>($product, r, $jp, b, out.rows(r));
                    r += $n;
                }};
            }
            while r < $rows {
                match $rows - r {
                    8.. => go!(8),
                    4..8 => go!(4),
                    2..4 => go!(2),
                    _ => go!(1),
                }
            }
        };
    }

    /// dotprod, `sdot` layout: `rows` rows x one panel of 8 outputs.
    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "neon,dotprod")]
    pub fn panel4<const W: usize>(p: &Product<16, 1, W>, rows: usize, jp: usize, bias: &[f32; 8], out: &mut [f32], stride: usize) {
        by_rows!(dot4::<W>, p, jp, bias, rows, out, stride);
    }

    /// dotprod, `sdot` layout: R (1, 2, 4, 8) rows x 8 outputs. Per 16 k: each row's 16 activations in one register,
    /// used by lane (4 k each) against 2 vectors of 4 outputs x 4 k, two k-steps' weights loaded at a time (R = 8: 16
    /// accumulators, 8 activation rows and 4 weight vectors live); one accumulator per (row, 4 outputs), lane = output.
    /// Each row's sums are the same whatever R is.
    #[inline]
    #[target_feature(enable = "neon,dotprod")]
    fn dot4<const R: usize, const W: usize>(p: &Product<16, 1, W>, from: usize, jp: usize, b: [float32x4_t; 2], mut out: RowsMut<f32, R, 4>) {
        let mut accf = [[vdupq_n_f32(0.0); 2]; R];
        let (ng, steps) = (p.ng, p.steps);
        assert!(steps > 0);
        let (a, sa, w, sw) = (p.a.rows::<R>(from, ng, steps), p.sa.rows::<R>(from, ng, 1), p.w.rows::<1>(jp, ng, steps), p.sw.rows::<1>(jp, ng, 1));
        for c in 0..ng {
            let mut acc = [[vdupq_n_s32(0); 2]; R];
            let (a, sa, w) = (a.group(c), sa.group(c), w.group(c));
            for i in 0..steps {
                let w = w.at(0, i).as_chunks::<16>().0;
                let av: [int8x16_t; R] = core::array::from_fn(|r| s8x16(a.at(r, i)));
                // two k-steps (4 k each): their weights for outputs 0..4 and 4..8, against lanes $l0, $l1
                macro_rules! half {
                    ($w0:expr, $w1:expr, $l0:literal, $l1:literal) => {
                        let (w0, w1) = ($w0, $w1);
                        for r in 0..R {
                            sdot_lane!(acc[r][0], w0.0, av[r], $l0);
                            sdot_lane!(acc[r][1], w0.1, av[r], $l0);
                        }
                        for r in 0..R {
                            sdot_lane!(acc[r][0], w1.0, av[r], $l1);
                            sdot_lane!(acc[r][1], w1.1, av[r], $l1);
                        }
                    };
                }
                if W == W4 {
                    // per 8 k: low nibbles the 4 k at k, high nibbles those at k + 4
                    let (v0, v1) = (unpack(codes(&w[0])), unpack(codes(&w[1])));
                    half!((v0.0, v1.0), (v0.1, v1.1), "0", "1");
                    let (v2, v3) = (unpack(codes(&w[2])), unpack(codes(&w[3])));
                    half!((v2.0, v3.0), (v2.1, v3.1), "2", "3");
                } else {
                    half!((codes(&w[0]), codes(&w[1])), (codes(&w[2]), codes(&w[3])), "0", "1");
                    half!((codes(&w[4]), codes(&w[5])), (codes(&w[6]), codes(&w[7])), "2", "3");
                }
            }
            let s = sw.group(c).at(0, 0).as_chunks::<4>().0;
            let (s0, s1) = (f32x4(&s[0]), f32x4(&s[1]));
            for r in 0..R {
                let x = sa.at(r, 0)[0];
                accf[r][0] = vfmaq_f32(accf[r][0], vcvtq_f32_s32(acc[r][0]), vmulq_n_f32(s0, x));
                accf[r][1] = vfmaq_f32(accf[r][1], vcvtq_f32_s32(acc[r][1]), vmulq_n_f32(s1, x));
            }
        }
        for r in 0..R {
            put_f32x4(out.at(r, 0), vaddq_f32(accf[r][0], b[0]));
            put_f32x4(out.at(r, 1), vaddq_f32(accf[r][1], b[1]));
        }
    }

    macro_rules! mla_lane {
        ($acc:expr, $w:expr, $a:expr, $l:literal) => {
            // mla by element: the intrinsic (`vmlaq_laneq_s16`) of two sign-extended int8 vectors is turned back into
            // dup + smlal + smlal2. The element form takes v0..v15.
            // SAFETY: one NEON instruction on the three registers named; no memory.
            unsafe { core::arch::asm!(concat!("mla {acc:v}.8h, {w:v}.8h, {a:v}.h[", $l, "]"), acc = inout(vreg) $acc, w = in(vreg) $w, a = in(vreg_low16) $a, options(pure, nomem, nostack)) }
        };
    }

    /// Plain NEON, int4 in the `Col4` layout: `rows` rows x one panel of 8 outputs. The sums of the other paths.
    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "neon")]
    pub fn panel_col(p: &Product<8, 1, 32>, rows: usize, jp: usize, bias: &[f32; 8], out: &mut [f32], stride: usize) {
        by_rows!(col4, p, jp, bias, rows, out, stride);
    }

    /// R (1, 2, 4, 8) rows x 8 outputs: per 8 k each row's 8 codes widened to int16, used by lane against one vector
    /// of 8 outputs' codes (`mla` by element, 8 products), one int16 accumulator per row. A product is at most
    /// 127 * 8 (`quant8`, `quant16` keep |a| <= 127), so an accumulator takes 32 k; then it is added into int32. The
    /// int32 sum is shifted left by 4 (the other paths multiply codes times 16).
    #[inline]
    #[target_feature(enable = "neon")]
    fn col4<const R: usize>(p: &Product<8, 1, 32>, from: usize, jp: usize, b: [float32x4_t; 2], mut out: RowsMut<f32, R, 4>) {
        let mut accf = [[vdupq_n_f32(0.0); 2]; R];
        let (ng, steps) = (p.ng, p.steps);
        assert!(steps > 0);
        let (a, sa, w, sw) = (p.a.rows::<R>(from, ng, steps), p.sa.rows::<R>(from, ng, 1), p.w.rows::<1>(jp, ng, steps), p.sw.rows::<1>(jp, ng, 1));
        for c in 0..ng {
            let mut acc = [[vdupq_n_s32(0); 2]; R];
            let (a, sa, w) = (a.group(c), sa.group(c), w.group(c));
            // 8 k a step: 8 codes of every row, 2 vectors of weights
            for from in (0..steps).step_by(4) {
                let mut short = [vdupq_n_s16(0); R];
                for i in from..steps.min(from + 4) {
                    let w = w.at(0, i).as_chunks::<16>().0;
                    let av: [int16x8_t; R] = core::array::from_fn(|r| vmovl_s8(s8x8(a.at(r, i))));
                    macro_rules! four {
                        ($v:expr, $l0:literal, $l1:literal, $l2:literal, $l3:literal) => {{
                            let v = codes($v);
                            let (lo, hi) = (vshrq_n_s8::<4>(vshlq_n_s8::<4>(v)), vshrq_n_s8::<4>(v));
                            let (w0, w2) = (vmovl_s8(vget_low_s8(lo)), vmovl_high_s8(lo));
                            let (w1, w3) = (vmovl_s8(vget_low_s8(hi)), vmovl_high_s8(hi));
                            for r in 0..R {
                                let mut s = short[r];
                                mla_lane!(s, w0, av[r], $l0);
                                mla_lane!(s, w1, av[r], $l1);
                                mla_lane!(s, w2, av[r], $l2);
                                mla_lane!(s, w3, av[r], $l3);
                                short[r] = s;
                            }
                        }};
                    }
                    four!(&w[0], 0, 1, 2, 3);
                    four!(&w[1], 4, 5, 6, 7);
                }
                for r in 0..R {
                    acc[r][0] = vaddw_s16(acc[r][0], vget_low_s16(short[r]));
                    acc[r][1] = vaddw_high_s16(acc[r][1], short[r]);
                }
            }
            let s = sw.group(c).at(0, 0).as_chunks::<4>().0;
            let (s0, s1) = (f32x4(&s[0]), f32x4(&s[1]));
            for r in 0..R {
                let x = sa.at(r, 0)[0];
                accf[r][0] = vfmaq_f32(accf[r][0], vcvtq_f32_s32(vshlq_n_s32::<4>(acc[r][0])), vmulq_n_f32(s0, x));
                accf[r][1] = vfmaq_f32(accf[r][1], vcvtq_f32_s32(vshlq_n_s32::<4>(acc[r][1])), vmulq_n_f32(s1, x));
            }
        }
        for r in 0..R {
            put_f32x4(out.at(r, 0), vaddq_f32(accf[r][0], b[0]));
            put_f32x4(out.at(r, 1), vaddq_f32(accf[r][1], b[1]));
        }
    }

    /// dotprod, 2 panels (16 outputs) at once for small row counts (R = 1 or 2 rows of k codes and ng scales): reuses
    /// each activation load across both panels.
    #[inline(never)]
    #[target_feature(enable = "neon,dotprod")]
    pub fn dot4_2p<const R: usize, const W: usize>(p: &Product<16, 1, W>, jp0: usize, two: usize, bias: &[f32], out: &mut [f32], stride: usize) {
        let mut out = TableMut::<f32, 16>::new(out, R, stride, two);
        let mut out = out.rows::<R>(0);
        let (ng, steps) = (p.ng, p.steps);
        assert!(steps > 0);
        let (a, sa) = (p.a.rows::<R>(0, ng, steps), p.sa.rows::<R>(0, ng, 1));
        for (pair, bias) in bias.as_chunks::<16>().0[..two].iter().enumerate() {
            let jp = jp0 + 2 * pair;
            let mut accf = [[vdupq_n_f32(0.0); 4]; R];
            let (w0, w1, sw0, sw1) = (p.w.rows::<1>(jp, ng, steps), p.w.rows::<1>(jp + 1, ng, steps), p.sw.rows::<1>(jp, ng, 1), p.sw.rows::<1>(jp + 1, ng, 1));
            for c in 0..ng {
                let mut acc = [[vdupq_n_s32(0); 4]; R];
                let (a, sa, w0, w1) = (a.group(c), sa.group(c), w0.group(c), w1.group(c));
                macro_rules! half2 {
                    ($av:ident, $p0:expr, $p1:expr, $q0:expr, $q1:expr, $l0:literal, $l1:literal) => {
                        for r in 0..R {
                            sdot_lane!(acc[r][0], $p0.0, $av[r], $l0);
                            sdot_lane!(acc[r][1], $p0.1, $av[r], $l0);
                            sdot_lane!(acc[r][2], $q0.0, $av[r], $l0);
                            sdot_lane!(acc[r][3], $q0.1, $av[r], $l0);
                        }
                        for r in 0..R {
                            sdot_lane!(acc[r][0], $p1.0, $av[r], $l1);
                            sdot_lane!(acc[r][1], $p1.1, $av[r], $l1);
                            sdot_lane!(acc[r][2], $q1.0, $av[r], $l1);
                            sdot_lane!(acc[r][3], $q1.1, $av[r], $l1);
                        }
                    };
                }
                for i in 0..steps {
                    let (p, q) = (w0.at(0, i).as_chunks::<16>().0, w1.at(0, i).as_chunks::<16>().0);
                    let av: [int8x16_t; R] = core::array::from_fn(|r| s8x16(a.at(r, i)));
                    if W == W4 {
                        let (a0, a1, b0, b1) = (unpack(codes(&p[0])), unpack(codes(&p[1])), unpack(codes(&q[0])), unpack(codes(&q[1])));
                        half2!(av, (a0.0, a1.0), (a0.1, a1.1), (b0.0, b1.0), (b0.1, b1.1), "0", "1");
                        let (a2, a3, b2, b3) = (unpack(codes(&p[2])), unpack(codes(&p[3])), unpack(codes(&q[2])), unpack(codes(&q[3])));
                        half2!(av, (a2.0, a3.0), (a2.1, a3.1), (b2.0, b3.0), (b2.1, b3.1), "2", "3");
                    } else {
                        half2!(av, (codes(&p[0]), codes(&p[1])), (codes(&p[2]), codes(&p[3])), (codes(&q[0]), codes(&q[1])), (codes(&q[2]), codes(&q[3])), "0", "1");
                        half2!(av, (codes(&p[4]), codes(&p[5])), (codes(&p[6]), codes(&p[7])), (codes(&q[4]), codes(&q[5])), (codes(&q[6]), codes(&q[7])), "2", "3");
                    }
                }
                let (s, u) = (sw0.group(c).at(0, 0).as_chunks::<4>().0, sw1.group(c).at(0, 0).as_chunks::<4>().0);
                let s = [f32x4(&s[0]), f32x4(&s[1]), f32x4(&u[0]), f32x4(&u[1])];
                for r in 0..R {
                    let x = sa.at(r, 0)[0];
                    for p in 0..4 {
                        accf[r][p] = vfmaq_f32(accf[r][p], vcvtq_f32_s32(acc[r][p]), vmulq_n_f32(s[p], x));
                    }
                }
            }
            let b = f32x16(bias);
            for r in 0..R {
                put_f32x16(out.at(r, pair), &core::array::from_fn(|p| vaddq_f32(accf[r][p], b[p])));
            }
        }
    }

    /// Plain ARMv8.0 NEON: per lane of the 2 x 2 block, smull of 8-byte halves into int16 and smlal of the next k-step
    /// into the same int16 (|a| <= 127, |w| <= 128: two products fit), then sadalp into int32; the accumulators are
    /// reduced pairwise at the group end (MMLA_LANES). Two output pairs at a time.
    #[inline]
    #[target_feature(enable = "neon")]
    fn plain_acc<const RP: usize, const W: usize>(p: &Product<32, 4, W>, from: usize, jp: usize) -> [[float32x4_t; 4]; RP] {
        /// Two 8-k steps (a0, w0), (a1, w1) of one 2 x 2 block.
        #[inline]
        #[target_feature(enable = "neon")]
        fn mac2(acc: &mut [int32x4_t; 4], a0: int8x16_t, w0: int8x16_t, a1: int8x16_t, w1: int8x16_t) {
            let (al, ah, wl, wh) = (vget_low_s8(a0), vget_high_s8(a0), vget_low_s8(w0), vget_high_s8(w0));
            let (bl, bh, vl, vh) = (vget_low_s8(a1), vget_high_s8(a1), vget_low_s8(w1), vget_high_s8(w1));
            acc[0] = vpadalq_s16(acc[0], vmlal_s8(vmull_s8(al, wl), bl, vl));
            acc[1] = vpadalq_s16(acc[1], vmlal_s8(vmull_s8(al, wh), bl, vh));
            acc[2] = vpadalq_s16(acc[2], vmlal_s8(vmull_s8(ah, wl), bh, vl));
            acc[3] = vpadalq_s16(acc[3], vmlal_s8(vmull_s8(ah, wh), bh, vh));
        }
        // 16 k a step: 32 codes of every row pair, 4 (int4) or 8 vectors of weights
        let (ng, steps) = (p.ng, p.steps);
        assert!(steps > 0);
        let (a, sa, w, sw) = (p.a.rows::<RP>(from, ng, steps), p.sa.rows::<RP>(from, ng, 1), p.w.rows::<1>(jp, ng, steps), p.sw.rows::<1>(jp, ng, 1));
        let mut accf = [[vdupq_n_f32(0.0); 4]; RP];
        for half in 0..2 {
            for c in 0..ng {
                let mut acc = [[[vdupq_n_s32(0); 4]; 2]; RP];
                let (a, sa, w) = (a.group(c), sa.group(c), w.group(c));
                for i in 0..steps {
                    let w = w.at(0, i).as_chunks::<16>().0;
                    // the two output pairs' weights of both 8-k steps
                    let w: [(int8x16_t, int8x16_t); 2] = if W == W4 {
                        [unpack(codes(&w[2 * half])), unpack(codes(&w[2 * half + 1]))]
                    } else {
                        let p = |p: usize| (codes(&w[2 * half + p]), codes(&w[2 * half + p + 4]));
                        [p(0), p(1)]
                    };
                    for r in 0..RP {
                        let a = a.at(r, i).as_chunks::<16>().0;
                        let (a0, a1) = (s8x16(&a[0]), s8x16(&a[1]));
                        for p in 0..2 {
                            mac2(&mut acc[r][p], a0, w[p].0, a1, w[p].1);
                        }
                    }
                }
                let s = sw.group(c).at(0, 0).as_chunks::<4>().0[half].as_chunks::<2>().0;
                for p in 0..2 {
                    let s = wscale(&s[p]);
                    for r in 0..RP {
                        let q = &acc[r][p];
                        let sum = vpaddq_s32(vpaddq_s32(q[0], q[1]), vpaddq_s32(q[2], q[3]));
                        let to = &mut accf[r][2 * half + p];
                        *to = vfmaq_f32(*to, vcvtq_f32_s32(sum), vmulq_f32(f32x4(sa.at(r, 0)), s));
                    }
                }
            }
        }
        accf
    }
}

#[cfg(all(target_arch = "arm", any(target_os = "android", target_os = "linux")))]
#[allow(unsafe_code, clippy::needless_range_loop)]
mod neon_arm {
    use super::view::array;

    /// ARMv7 NEON: same widening multiply-accumulate as aarch64 `neon::plain` (vmull.s8 + vmlal.s8 + vpadal.s16),
    /// one output pair at a time so RP <= 2 row pairs hold at most 8 int32x4 accumulators in the 16 q registers.
    #[inline(never)]
    pub fn plain<const RP: usize, const INT4: bool>(a: &[i8], sa: &[f32], w: &[u8], sw: &[f32], k: usize, g: usize, t: &mut [[[f32; 4]; 4]; super::RPMAX]) {
        const { assert!(RP == 1 || RP == 2) };
        assert!(g >= 16 && g % 16 == 0);
        let ng = k / g;
        let steps = g / 16;
        // a group's bytes of a panel, and the 16-byte pieces that an output pair has in it, 64 bytes apart
        let (group, pieces) = if INT4 { (4 * g, steps) } else { (8 * g, 2 * steps) };
        let mut accf = [[[0f32; 4]; 4]; RP];
        for pp in 0..4 {
            for c in 0..ng {
                let mut sums = [[0i32; 4]; RP];
                // what the loops below read: all pieces of the pair, and the group's 2g codes of every row pair
                let w = &w[c * group + 16 * pp..][..64 * (pieces - 1) + 16];
                let row = |r: usize| &a[r * 2 * k + c * g * 2..][..2 * g];
                let stride_w: usize = 64;
                if RP == 2 {
                    let [s0, s1] = [0, 1].map(|r| sums[r].as_mut_ptr());
                    if INT4 {
                        // SAFETY: ARMv7 NEON is enabled; `steps` > 0 rounds read `w` and `row` to their ends, 4 sums a row are
                        // written, and every register it touches is named.
                        unsafe {
                            core::arch::asm!(
                                "vmov.i32 q0, #0",
                                "vmov.i32 q1, #0",
                                "vmov.i32 q2, #0",
                                "vmov.i32 q3, #0",
                                "vmov.i32 q4, #0",
                                "vmov.i32 q5, #0",
                                "vmov.i32 q6, #0",
                                "vmov.i32 q7, #0",
                                "vmov.i8 q12, #0xf0",
                                "2:",
                                "pld [{wp}, #128]",
                                "vld1.8 {{d18, d19}}, [{wp}], {sw}",
                                "vld1.8 {{d20, d21, d22, d23}}, [{ap0}]!",
                                "vshl.i8 q8, q9, #4",
                                "vand q9, q9, q12",
                                "vmull.s8 q13, d20, d16",
                                "vmull.s8 q14, d20, d17",
                                "vmull.s8 q15, d21, d16",
                                "vmlal.s8 q13, d22, d18",
                                "vmlal.s8 q14, d22, d19",
                                "vmlal.s8 q15, d23, d18",
                                "vpadal.s16 q0, q13",
                                "vmull.s8 q13, d21, d17",
                                "vpadal.s16 q1, q14",
                                "vmlal.s8 q13, d23, d19",
                                "vpadal.s16 q2, q15",
                                "vld1.8 {{d20, d21, d22, d23}}, [{ap1}]!",
                                "vpadal.s16 q3, q13",
                                "vmull.s8 q13, d20, d16",
                                "vmull.s8 q14, d20, d17",
                                "vmull.s8 q15, d21, d16",
                                "vmlal.s8 q13, d22, d18",
                                "vmlal.s8 q14, d22, d19",
                                "vmlal.s8 q15, d23, d18",
                                "vpadal.s16 q4, q13",
                                "vmull.s8 q13, d21, d17",
                                "vpadal.s16 q5, q14",
                                "vmlal.s8 q13, d23, d19",
                                "vpadal.s16 q6, q15",
                                "subs {rem}, {rem}, #1",
                                "vpadal.s16 q7, q13",
                                "bne 2b",
                                "vpadd.i32 d0, d0, d1",
                                "vpadd.i32 d2, d2, d3",
                                "vpadd.i32 d0, d0, d2",
                                "vpadd.i32 d4, d4, d5",
                                "vpadd.i32 d6, d6, d7",
                                "vpadd.i32 d1, d4, d6",
                                "vst1.32 {{d0, d1}}, [{s0}]",
                                "vpadd.i32 d8, d8, d9",
                                "vpadd.i32 d10, d10, d11",
                                "vpadd.i32 d8, d8, d10",
                                "vpadd.i32 d12, d12, d13",
                                "vpadd.i32 d14, d14, d15",
                                "vpadd.i32 d9, d12, d14",
                                "vst1.32 {{d8, d9}}, [{s1}]",
                                wp = inout(reg) w.as_ptr() => _,
                                sw = in(reg) stride_w,
                                ap0 = inout(reg) row(0).as_ptr() => _,
                                ap1 = inout(reg) row(1).as_ptr() => _,
                                rem = inout(reg) steps => _,
                                s0 = in(reg) s0,
                                s1 = in(reg) s1,
                                out("q0") _, out("q1") _, out("q2") _, out("q3") _,
                                out("q4") _, out("q5") _, out("q6") _, out("q7") _,
                                out("q8") _, out("q9") _, out("q10") _, out("q11") _,
                                out("q12") _, out("q13") _, out("q14") _, out("q15") _,
                                options(nostack),
                            );
                        }
                    } else {
                        // SAFETY: ARMv7 NEON is enabled; `steps` > 0 rounds read `w` and `row` to their ends, 4 sums a row are
                        // written, and every register it touches is named.
                        unsafe {
                            core::arch::asm!(
                                "vmov.i32 q0, #0",
                                "vmov.i32 q1, #0",
                                "vmov.i32 q2, #0",
                                "vmov.i32 q3, #0",
                                "vmov.i32 q4, #0",
                                "vmov.i32 q5, #0",
                                "vmov.i32 q6, #0",
                                "vmov.i32 q7, #0",
                                "2:",
                                "pld [{wp}, #128]",
                                "vld1.8 {{d16, d17}}, [{wp}], {sw}",
                                "vld1.8 {{d18, d19}}, [{wp}], {sw}",
                                "vld1.8 {{d20, d21, d22, d23}}, [{ap0}]!",
                                "vmull.s8 q13, d20, d16",
                                "vmull.s8 q14, d20, d17",
                                "vmull.s8 q15, d21, d16",
                                "vmlal.s8 q13, d22, d18",
                                "vmlal.s8 q14, d22, d19",
                                "vmlal.s8 q15, d23, d18",
                                "vpadal.s16 q0, q13",
                                "vmull.s8 q13, d21, d17",
                                "vpadal.s16 q1, q14",
                                "vmlal.s8 q13, d23, d19",
                                "vpadal.s16 q2, q15",
                                "vld1.8 {{d20, d21, d22, d23}}, [{ap1}]!",
                                "vpadal.s16 q3, q13",
                                "vmull.s8 q13, d20, d16",
                                "vmull.s8 q14, d20, d17",
                                "vmull.s8 q15, d21, d16",
                                "vmlal.s8 q13, d22, d18",
                                "vmlal.s8 q14, d22, d19",
                                "vmlal.s8 q15, d23, d18",
                                "vpadal.s16 q4, q13",
                                "vmull.s8 q13, d21, d17",
                                "vpadal.s16 q5, q14",
                                "vmlal.s8 q13, d23, d19",
                                "vpadal.s16 q6, q15",
                                "subs {rem}, {rem}, #1",
                                "vpadal.s16 q7, q13",
                                "bne 2b",
                                "vpadd.i32 d0, d0, d1",
                                "vpadd.i32 d2, d2, d3",
                                "vpadd.i32 d0, d0, d2",
                                "vpadd.i32 d4, d4, d5",
                                "vpadd.i32 d6, d6, d7",
                                "vpadd.i32 d1, d4, d6",
                                "vst1.32 {{d0, d1}}, [{s0}]",
                                "vpadd.i32 d8, d8, d9",
                                "vpadd.i32 d10, d10, d11",
                                "vpadd.i32 d8, d8, d10",
                                "vpadd.i32 d12, d12, d13",
                                "vpadd.i32 d14, d14, d15",
                                "vpadd.i32 d9, d12, d14",
                                "vst1.32 {{d8, d9}}, [{s1}]",
                                wp = inout(reg) w.as_ptr() => _,
                                sw = in(reg) stride_w,
                                ap0 = inout(reg) row(0).as_ptr() => _,
                                ap1 = inout(reg) row(1).as_ptr() => _,
                                rem = inout(reg) steps => _,
                                s0 = in(reg) s0,
                                s1 = in(reg) s1,
                                out("q0") _, out("q1") _, out("q2") _, out("q3") _,
                                out("q4") _, out("q5") _, out("q6") _, out("q7") _,
                                out("q8") _, out("q9") _, out("q10") _, out("q11") _,
                                out("q13") _, out("q14") _, out("q15") _,
                                options(nostack),
                            );
                        }
                    }
                } else {
                    let s0 = sums[0].as_mut_ptr();
                    if INT4 {
                        // SAFETY: ARMv7 NEON is enabled; `steps` > 0 rounds read `w` and `row` to their ends, 4 sums a row are
                        // written, and every register it touches is named.
                        unsafe {
                            core::arch::asm!(
                                "vmov.i32 q0, #0",
                                "vmov.i32 q1, #0",
                                "vmov.i32 q2, #0",
                                "vmov.i32 q3, #0",
                                "vmov.i8 q12, #0xf0",
                                "2:",
                                "pld [{wp}, #128]",
                                "vld1.8 {{d18, d19}}, [{wp}], {sw}",
                                "vld1.8 {{d20, d21, d22, d23}}, [{ap0}]!",
                                "vshl.i8 q8, q9, #4",
                                "vand q9, q9, q12",
                                "vmull.s8 q13, d20, d16",
                                "vmull.s8 q14, d20, d17",
                                "vmull.s8 q15, d21, d16",
                                "vmlal.s8 q13, d22, d18",
                                "vmlal.s8 q14, d22, d19",
                                "vmlal.s8 q15, d23, d18",
                                "vpadal.s16 q0, q13",
                                "vmull.s8 q13, d21, d17",
                                "vpadal.s16 q1, q14",
                                "vmlal.s8 q13, d23, d19",
                                "vpadal.s16 q2, q15",
                                "subs {rem}, {rem}, #1",
                                "vpadal.s16 q3, q13",
                                "bne 2b",
                                "vpadd.i32 d0, d0, d1",
                                "vpadd.i32 d2, d2, d3",
                                "vpadd.i32 d0, d0, d2",
                                "vpadd.i32 d4, d4, d5",
                                "vpadd.i32 d6, d6, d7",
                                "vpadd.i32 d1, d4, d6",
                                "vst1.32 {{d0, d1}}, [{s0}]",
                                wp = inout(reg) w.as_ptr() => _,
                                sw = in(reg) stride_w,
                                ap0 = inout(reg) row(0).as_ptr() => _,
                                rem = inout(reg) steps => _,
                                s0 = in(reg) s0,
                                out("q0") _, out("q1") _, out("q2") _, out("q3") _,
                                out("q8") _, out("q9") _, out("q10") _, out("q11") _,
                                out("q12") _, out("q13") _, out("q14") _, out("q15") _,
                                options(nostack),
                            );
                        }
                    } else {
                        // SAFETY: ARMv7 NEON is enabled; `steps` > 0 rounds read `w` and `row` to their ends, 4 sums a row are
                        // written, and every register it touches is named.
                        unsafe {
                            core::arch::asm!(
                                "vmov.i32 q0, #0",
                                "vmov.i32 q1, #0",
                                "vmov.i32 q2, #0",
                                "vmov.i32 q3, #0",
                                "2:",
                                "pld [{wp}, #128]",
                                "vld1.8 {{d16, d17}}, [{wp}], {sw}",
                                "vld1.8 {{d18, d19}}, [{wp}], {sw}",
                                "vld1.8 {{d20, d21, d22, d23}}, [{ap0}]!",
                                "vmull.s8 q13, d20, d16",
                                "vmull.s8 q14, d20, d17",
                                "vmull.s8 q15, d21, d16",
                                "vmlal.s8 q13, d22, d18",
                                "vmlal.s8 q14, d22, d19",
                                "vmlal.s8 q15, d23, d18",
                                "vpadal.s16 q0, q13",
                                "vmull.s8 q13, d21, d17",
                                "vpadal.s16 q1, q14",
                                "vmlal.s8 q13, d23, d19",
                                "vpadal.s16 q2, q15",
                                "subs {rem}, {rem}, #1",
                                "vpadal.s16 q3, q13",
                                "bne 2b",
                                "vpadd.i32 d0, d0, d1",
                                "vpadd.i32 d2, d2, d3",
                                "vpadd.i32 d0, d0, d2",
                                "vpadd.i32 d4, d4, d5",
                                "vpadd.i32 d6, d6, d7",
                                "vpadd.i32 d1, d4, d6",
                                "vst1.32 {{d0, d1}}, [{s0}]",
                                wp = inout(reg) w.as_ptr() => _,
                                sw = in(reg) stride_w,
                                ap0 = inout(reg) row(0).as_ptr() => _,
                                rem = inout(reg) steps => _,
                                s0 = in(reg) s0,
                                out("q0") _, out("q1") _, out("q2") _, out("q3") _,
                                out("q8") _, out("q9") _, out("q10") _, out("q11") _,
                                out("q13") _, out("q14") _, out("q15") _,
                                options(nostack),
                            );
                        }
                    }
                }
                let sw: &[f32; 2] = array(&sw[c * 8 + 2 * pp..]);
                for r in 0..RP {
                    let sa: &[f32; 4] = array(&sa[(r * ng + c) * 4..]);
                    for i in 0..4 {
                        accf[r][pp][i] += sums[r][i] as f32 * (sa[i] * sw[i % 2]);
                    }
                }
            }
        }
        for r in 0..RP {
            t[r] = accf[r];
        }
    }
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[allow(unsafe_code, clippy::needless_range_loop)]
mod wasm {
    use super::view::{Table, array};
    use core::arch::wasm32::*;

    /// 2 x 2 block accumulators [r0 o0, r0 o1, r1 o0, r1 o1], one i32x4 each, summed across their lanes at the end.
    #[derive(Clone, Copy)]
    struct Blk(v128, v128, v128, v128);

    impl Blk {
        #[inline(always)]
        fn zero() -> Blk {
            Blk(i32x4_splat(0), i32x4_splat(0), i32x4_splat(0), i32x4_splat(0))
        }
        /// Two 8-k steps: a = [row 0 | row 1], x = the same halves swapped, w = [output 0 | output 1], per step.
        /// Widening multiplies (smull / pmullw), two steps' int16 products added (|a| <= 127, |w| <= 128: no
        /// overflow), then widened pairwise into the int32 sums.
        #[inline(always)]
        fn mac2(&mut self, a0: v128, x0: v128, w0: v128, a1: v128, x1: v128, w1: v128) {
            let d00 = i16x8_add(i16x8_extmul_low_i8x16(a0, w0), i16x8_extmul_low_i8x16(a1, w1));
            let d11 = i16x8_add(i16x8_extmul_high_i8x16(a0, w0), i16x8_extmul_high_i8x16(a1, w1));
            let d10 = i16x8_add(i16x8_extmul_low_i8x16(x0, w0), i16x8_extmul_low_i8x16(x1, w1));
            let d01 = i16x8_add(i16x8_extmul_high_i8x16(x0, w0), i16x8_extmul_high_i8x16(x1, w1));
            self.0 = i32x4_add(self.0, i32x4_extadd_pairwise_i16x8(d00));
            self.1 = i32x4_add(self.1, i32x4_extadd_pairwise_i16x8(d01));
            self.2 = i32x4_add(self.2, i32x4_extadd_pairwise_i16x8(d10));
            self.3 = i32x4_add(self.3, i32x4_extadd_pairwise_i16x8(d11));
        }
        /// [r0 o0, r0 o1, r1 o0, r1 o1] (MMLA_LANES)
        #[inline(always)]
        fn sum(&self) -> v128 {
            let u = i32x4_add(i32x4_shuffle::<0, 4, 2, 6>(self.0, self.1), i32x4_shuffle::<1, 5, 3, 7>(self.0, self.1));
            let v = i32x4_add(i32x4_shuffle::<0, 4, 2, 6>(self.2, self.3), i32x4_shuffle::<1, 5, 3, 7>(self.2, self.3));
            i32x4_add(i32x4_shuffle::<0, 1, 4, 5>(u, v), i32x4_shuffle::<2, 3, 6, 7>(u, v))
        }
    }

    #[inline(always)]
    fn swap(v: v128) -> v128 {
        i64x2_shuffle::<1, 0>(v, v)
    }

    /// int4 on relaxed SIMD: `i32x4.relaxed_dot_i8x16_i7x16_add_s` (sdot / pmaddubsw-like). Its second operand is
    /// exact on every engine only with the top bit clear (0..=127), so the weights go in + 8 (0..=15) and 8 x the sum
    /// of the activations comes off (`sum`). d = [r0 o0, r0 o0, r1 o1, r1 o1] (a: [row 0 | row 1] x w: [output 0 |
    /// output 1], 4-k halves), x = the same with the rows swapped: [r1 o0, r1 o0, r0 o1, r0 o1].
    #[cfg(target_feature = "relaxed-simd")]
    #[derive(Clone, Copy)]
    struct Dot(v128, v128);

    #[cfg(target_feature = "relaxed-simd")]
    impl Dot {
        #[inline(always)]
        fn zero() -> Dot {
            Dot(i32x4_splat(0), i32x4_splat(0))
        }
        #[inline(always)]
        fn mac(&mut self, a: v128, x: v128, w: v128) {
            self.0 = i32x4_relaxed_dot_i8x16_i7x16_add(a, w, self.0);
            self.1 = i32x4_relaxed_dot_i8x16_i7x16_add(x, w, self.1);
        }
        /// [r0 o0, r0 o1, r1 o0, r1 o1] (MMLA_LANES), x 16: the sums with the weights x 16 as `Blk` makes them. sa:
        /// the activations' sums [r0, r0, r1, r1] (4-k halves), the same dot with ones.
        #[inline(always)]
        fn sum(&self, sa: v128) -> v128 {
            let (d, x) = (i32x4_sub(self.0, i32x4_shl(sa, 3)), i32x4_sub(self.1, i32x4_shl(swap(sa), 3)));
            let e = i32x4_shuffle::<0, 2, 4, 6>(d, x); // r0o0 r1o1 r1o0 r0o1 (first halves)
            let o = i32x4_shuffle::<1, 3, 5, 7>(d, x);
            let s = i32x4_add(e, o);
            i32x4_shl(i32x4_shuffle::<0, 3, 2, 1>(s, s), 4)
        }
    }

    /// Loads and stores on arrays: the pointer of each is an array's, good for all its lanes (wasm has no alignment).
    #[inline(always)]
    fn codes(v: &[i8; 16]) -> v128 {
        // SAFETY: as above.
        unsafe { v128_load(v.as_ptr().cast()) }
    }
    #[inline(always)]
    fn weights(v: &[u8; 64], at: usize) -> v128 {
        let v: &[u8; 16] = array(&v[at..]);
        // SAFETY: as above.
        unsafe { v128_load(v.as_ptr().cast()) }
    }
    #[inline(always)]
    fn four(v: &[f32; 4]) -> v128 {
        // SAFETY: as above.
        unsafe { v128_load(v.as_ptr().cast()) }
    }
    /// [v0, v1, v0, v1]
    #[inline(always)]
    fn twice(v: &[f32; 2]) -> v128 {
        // SAFETY: as above, the 8 bytes of both.
        unsafe { v128_load64_splat(v.as_ptr().cast()) }
    }
    #[inline(always)]
    fn put(to: &mut [f32; 4], v: v128) {
        // SAFETY: as above, borrowed mutably.
        unsafe { v128_store(to.as_mut_ptr().cast(), v) }
    }

    /// wasm SIMD128 kernel: one row pair x two output pairs (8 accumulators: x86, which runs most wasm, has 16 vector
    /// registers), 16 k per iteration.
    pub fn tile<const RP: usize, const INT4: bool>(a: &[i8], sa: &[f32], w: &[u8], sw: &[f32], k: usize, g: usize, t: &mut [[[f32; 4]; 4]; super::RPMAX]) {
        assert!(g % 16 == 0 && k % g == 0);
        let (ng, steps) = (k / g, g / 16);
        // 16-byte blocks of codes and 64-byte blocks of weights in a group
        let (na, nw) = (2 * steps, if INT4 { steps } else { 2 * steps });
        let (a, sa) = (Table::<i8, 16>::new(a, RP, 2 * k, ng, na), Table::<f32, 4>::new(sa, RP, 4 * ng, ng, 1));
        let w = Table::<u8, 64>::new(w, 1, 0, ng, nw).rows::<1>(0, ng, nw);
        let sw = Table::<f32, 8>::new(sw, 1, 0, ng, 1).rows::<1>(0, ng, 1);
        let mask = i8x16_splat(0xf0u8 as i8);
        for r in 0..RP {
            let (a, sa) = (a.rows::<1>(r, ng, na), sa.rows::<1>(r, ng, 1));
            for half in 0..2 {
                let at = 32 * half;
                let (mut f0, mut f1) = (f32x4_splat(0.0), f32x4_splat(0.0));
                for c in 0..ng {
                    let (a, w) = (a.group(c), w.group(c));
                    let (sa, sw) = (four(sa.group(c).at(0, 0)), sw.group(c).at(0, 0));
                    let s0 = f32x4_mul(sa, twice(array(&sw[4 * half..])));
                    let s1 = f32x4_mul(sa, twice(array(&sw[4 * half + 2..])));
                    #[cfg(target_feature = "relaxed-simd")]
                    if INT4 {
                        let (mut d0, mut d1, mut asum) = (Dot::zero(), Dot::zero(), i32x4_splat(0));
                        let (m0f, m08, one) = (i8x16_splat(0x0f), i8x16_splat(8), i8x16_splat(1));
                        for i in 0..steps {
                            let (a0, a1) = (codes(a.at(0, 2 * i)), codes(a.at(0, 2 * i + 1)));
                            let (x0, x1) = (swap(a0), swap(a1));
                            asum = i32x4_relaxed_dot_i8x16_i7x16_add(a1, one, i32x4_relaxed_dot_i8x16_i7x16_add(a0, one, asum));
                            let w = w.at(0, i);
                            let (v0, v1) = (weights(w, at), weights(w, at + 16));
                            // low nibbles (k .. k + 8), high nibbles (k + 8 .. k + 16): two's complement + 8
                            d0.mac(a0, x0, v128_xor(v128_and(v0, m0f), m08));
                            d0.mac(a1, x1, v128_xor(u8x16_shr(v0, 4), m08));
                            d1.mac(a0, x0, v128_xor(v128_and(v1, m0f), m08));
                            d1.mac(a1, x1, v128_xor(u8x16_shr(v1, 4), m08));
                        }
                        f0 = f32x4_add(f0, f32x4_mul(f32x4_convert_i32x4(d0.sum(asum)), s0));
                        f1 = f32x4_add(f1, f32x4_mul(f32x4_convert_i32x4(d1.sum(asum)), s1));
                        continue;
                    }
                    let (mut b0, mut b1) = (Blk::zero(), Blk::zero());
                    for i in 0..steps {
                        let (a0, a1) = (codes(a.at(0, 2 * i)), codes(a.at(0, 2 * i + 1)));
                        let (x0, x1) = (swap(a0), swap(a1));
                        if INT4 {
                            let w = w.at(0, i);
                            let (v0, v1) = (weights(w, at), weights(w, at + 16));
                            b0.mac2(a0, x0, i8x16_shl(v0, 4), a1, x1, v128_and(v0, mask));
                            b1.mac2(a0, x0, i8x16_shl(v1, 4), a1, x1, v128_and(v1, mask));
                        } else {
                            let (w0, w1) = (w.at(0, 2 * i), w.at(0, 2 * i + 1));
                            b0.mac2(a0, x0, weights(w0, at), a1, x1, weights(w1, at));
                            b1.mac2(a0, x0, weights(w0, at + 16), a1, x1, weights(w1, at + 16));
                        }
                    }
                    f0 = f32x4_add(f0, f32x4_mul(f32x4_convert_i32x4(b0.sum()), s0));
                    f1 = f32x4_add(f1, f32x4_mul(f32x4_convert_i32x4(b1.sum()), s1));
                }
                put(&mut t[r][2 * half], f0);
                put(&mut t[r][2 * half + 1], f1);
            }
        }
    }
}

impl Panels for Quant {
    fn n(&self) -> usize {
        self.n
    }
    fn k(&self) -> usize {
        self.k
    }
    fn panel<'s>(&'s self, jp: usize, scratch: &'s mut [f32]) -> &'s [f32] {
        const { assert!(NR == 16) };
        let (k, g) = (self.k, self.group);
        if self.lay != Lay::Pair {
            // another layout (met here only when the path is forced to f32, and in tests): weight by weight
            let j0 = jp * NR;
            let cols = NR.min(self.n - j0);
            if cols < NR {
                scratch.fill(0.0);
            }
            for l in 0..cols {
                for p in 0..k {
                    let (q, s) = self.at(j0 + l, p);
                    scratch[p * NR + l] = q as f32 * s;
                }
            }
            return scratch;
        }
        let (ng, pb) = (k / g, self.panel_bytes());
        // f32 panel jp (16 columns) = integer panels 2jp, 2jp + 1 (8 outputs each); a missing second one is zeros
        for h in 0..2 {
            let jq = 2 * jp + h;
            if jq >= self.n.div_ceil(8) {
                scratch[..k * NR].chunks_exact_mut(NR).for_each(|r| r[8..].fill(0.0));
                continue;
            }
            widen8(self.int4, &self.w[jq * pb..(jq + 1) * pb], &self.s[jq * ng * 8..(jq + 1) * ng * 8], k, g, &mut scratch[..k * NR], 8 * h);
        }
        scratch
    }
}

/// One integer panel (8 outputs) widened to f32 (q * scale, as the integer kernels see them) into columns c0..c0 + 8
/// of a k x NR panel.
#[inline(always)]
fn widen8(int4: bool, w: &[u8], s: &[f32], k: usize, g: usize, out: &mut [f32], c0: usize) {
    assert!(w.len() >= k * if int4 { 4 } else { 8 } && s.len() >= k / g * 8 && out.len() >= k * NR && c0 + 8 <= NR);
    #[cfg(target_arch = "x86_64")]
    if x86() >= X86::Avx2 {
        #[allow(unsafe_code)]
        // SAFETY: `x86()` found AVX2 and FMA on this CPU.
        unsafe { x86::widen8(int4, w, s, k, g, out, c0) };
        return;
    }
    widen8_plain(int4, w, s, k, g, out, c0);
}

#[inline(always)]
fn widen8_plain(int4: bool, w: &[u8], s: &[f32], k: usize, g: usize, out: &mut [f32], c0: usize) {
    // per block of 64 bytes: 8 (int8) or 16 (int4) k-steps of the 8 outputs
    let ks = if int4 { 16 } else { 8 };
    for (b, blk) in w[..k / ks * 64].chunks_exact(64).enumerate() {
        let k0 = b * ks;
        let sc: &[f32; 8] = s[k0 / g * 8..k0 / g * 8 + 8].try_into().unwrap();
        for i in 0..8 {
            let byte = |o: usize| blk[(o / 2) * 16 + (o % 2) * 8 + i];
            if int4 {
                let lo = &mut out[(k0 + i) * NR + c0..(k0 + i) * NR + c0 + 8];
                for o in 0..8 {
                    lo[o] = ((byte(o) << 4) as i8) as f32 * sc[o];
                }
                let hi = &mut out[(k0 + 8 + i) * NR + c0..(k0 + 8 + i) * NR + c0 + 8];
                for o in 0..8 {
                    hi[o] = ((byte(o) & 0xf0) as i8) as f32 * sc[o];
                }
            } else {
                let r = &mut out[(k0 + i) * NR + c0..(k0 + i) * NR + c0 + 8];
                for o in 0..8 {
                    r[o] = (byte(o) as i8) as f32 * sc[o];
                }
            }
        }
    }
}

/// int8 weights with one scale per output row, multiplied in f32: a quarter of the memory of `Packed`. Many rows: each
/// weight widened to q * scale (the dequantized f32 matrix, same results as `Packed`); few rows (decoding): the sums of
/// a * q scaled once per output (equal up to float rounding). For layers where activation
/// quantization would cost accuracy (the joiner's output, the front end's projection).
pub struct QuantF {
    pub n: usize,
    pub k: usize,
    q: Vec<i8>,  // ceil(n / NR) panels x k x NR (k-major, as `Packed`)
    s: Vec<f32>, // ceil(n / NR) * NR
    /// The weights for the integer kernels instead (then `q`, `s` are empty): see `QuantF::new`.
    wide: Option<Quant>,
}

impl QuantF {
    /// On aarch64 with an integer kernel (`path`), the product runs on it with the activations at 16-bit precision
    /// (`Quant::gemm_wide`: within ~1e-4 of the f32 product relative to the row's largest term, 3-7x faster) and the
    /// weights are stored for it alone.
    pub fn new(n: usize, k: usize, code: impl Fn(usize, usize) -> i8, scale: impl Fn(usize) -> f32) -> QuantF {
        let int = (cfg!(target_arch = "aarch64") || cfg!(all(target_arch = "arm", any(target_os = "android", target_os = "linux"))))
            && matches!(path(), Path::Neon | Path::Dot | Path::Mmla)
            && k % 16 == 0;
        QuantF::new_as(n, k, int, code, scale)
    }

    /// `wide`: for the integer kernels (see `new`); else multiplied in f32.
    fn new_as(n: usize, k: usize, wide: bool, code: impl Fn(usize, usize) -> i8, scale: impl Fn(usize) -> f32) -> QuantF {
        if wide {
            return QuantF { n, k, q: Vec::new(), s: Vec::new(), wide: Some(Quant::new(n, k, k, false, code, |j, _| scale(j))) };
        }
        let mut q = vec![0i8; n.div_ceil(NR) * k * NR];
        let mut s = vec![0f32; n.div_ceil(NR) * NR];
        for j in 0..n {
            let (panel, l) = (j / NR, j % NR);
            for p in 0..k {
                q[(panel * k + p) * NR + l] = code(j, p);
            }
            s[j] = scale(j);
        }
        QuantF { n, k, q, s, wide: None }
    }

    fn gemm(&self, a: &[f32], m: usize, bias: Option<&[f32]>) -> Vec<f32> {
        assert!(a.len() >= m * self.k);
        if let Some(w) = &self.wide {
            return w.gemm_wide(a, m, bias);
        }
        let mut out = vec![0.0; m * self.n];
        if m <= 8 {
            // few rows (decoding): widen in registers instead of a scratch panel per call; groups of panels are
            // independent (one task each when worth it), each into its own columns
            let (n, k) = (self.n, self.k);
            let np = n.div_ceil(NR);
            const PG: usize = 8; // panels per task
            let cols = crate::par::map(np.div_ceil(PG), m * n * k, |grp| {
                let (jp0, jp1) = (grp * PG, (grp * PG + PG).min(np));
                let w = (jp1 - jp0) * NR;
                let mut o = vec![0f32; m * w];
                #[cfg(target_arch = "x86_64")]
                {
                    #[target_feature(enable = "avx")]
                    fn avx(q: &QuantF, a: &[f32], m: usize, bias: Option<&[f32]>, jp0: usize, jp1: usize, o: &mut [f32]) {
                        q.panels_small(a, m, bias, jp0, jp1, o)
                    }
                    #[target_feature(enable = "avx2,fma")]
                    fn avx2(q: &QuantF, a: &[f32], m: usize, bias: Option<&[f32]>, jp0: usize, jp1: usize, o: &mut [f32]) {
                        q.panels_small(a, m, bias, jp0, jp1, o)
                    }
                    #[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx2,fma")]
                    fn avx512(q: &QuantF, a: &[f32], m: usize, bias: Option<&[f32]>, jp0: usize, jp1: usize, o: &mut [f32]) {
                        q.panels_small(a, m, bias, jp0, jp1, o)
                    }
                    #[allow(unsafe_code)]
                    // SAFETY: the level was detected on this CPU (`x86`).
                    match x86() {
                        // SAFETY: `x86()` found Avx512 on this CPU.
                        X86::Avx512 => unsafe { avx512(self, a, m, bias, jp0, jp1, &mut o) },
                        // SAFETY: `x86()` found Avx2 on this CPU.
                        X86::Avx2 => unsafe { avx2(self, a, m, bias, jp0, jp1, &mut o) },
                        // SAFETY: `x86()` found Avx on this CPU.
                        X86::Avx => unsafe { avx(self, a, m, bias, jp0, jp1, &mut o) },
                        X86::Sse2 => self.panels_small(a, m, bias, jp0, jp1, &mut o),
                    }
                }
                #[cfg(not(target_arch = "x86_64"))]
                self.panels_small(a, m, bias, jp0, jp1, &mut o);
                o
            });
            for (grp, o) in cols.iter().enumerate() {
                let j0 = grp * PG * NR;
                let w = o.len() / m;
                let c = w.min(n - j0);
                for r in 0..m {
                    out[r * n + j0..r * n + j0 + c].copy_from_slice(&o[r * w..r * w + c]);
                }
            }
            return out;
        }
        blocked(&a[..m * self.k], self, bias, &mut out);
        out
    }
}

/// `kernel_q8` written for auto-vectorization (wasm SIMD128, SSE): b = q * scale per weight, then the same sums.
#[cfg(not(target_arch = "aarch64"))]
#[inline(always)]
fn kernel_q8<const R: usize>(a: &[f32], k: usize, panel: &[i8], sc: &[f32; NR], init: &[f32; NR], out: &mut [[f32; NR]; R]) {
    let rows: [&[f32]; R] = core::array::from_fn(|r| &a[r * k..(r + 1) * k]);
    let mut acc = [[0f32; NR]; R];
    for (p, q) in panel[..k * NR].chunks_exact(NR).enumerate() {
        let mut b = [0f32; NR];
        for l in 0..NR {
            b[l] = q[l] as f32;
        }
        for r in 0..R {
            let x = rows[r][p];
            for l in 0..NR {
                acc[r][l] += x * b[l];
            }
        }
    }
    // the column scales once, at the end
    for r in 0..R {
        for l in 0..NR {
            out[r][l] = init[l] + acc[r][l] * sc[l];
        }
    }
}

/// `kernel` with the panel widened in registers: b = (int8 -> f32) * scale, then the same fused multiply-adds.
#[cfg(target_arch = "aarch64")]
#[inline(always)]
#[allow(unsafe_code)]
fn kernel_q8<const R: usize>(a: &[f32], k: usize, panel: &[i8], sc: &[f32; NR], init: &[f32; NR], out: &mut [[f32; NR]; R]) {
    use core::arch::aarch64::*;
    #[inline]
    #[target_feature(enable = "neon")]
    fn run<const R: usize>(a: &[f32], k: usize, panel: &[i8], sc: &[f32; NR], init: &[f32; NR], out: &mut [[f32; NR]; R]) {
        let (start, s) = (reg::f32x16(init), reg::f32x16(sc));
        let mut acc = [[vdupq_n_f32(0.0); 4]; R];
        let rows = Table::<f32, 1>::new(a, R, k, 1, k).rows::<R>(0, 1, k).group(0);
        let panel = &panel.as_chunks::<NR>().0[..k];
        for p in 0..k {
            let q = reg::s8x16(&panel[p]);
            let (lo, hi) = (vmovl_s8(vget_low_s8(q)), vmovl_high_s8(q));
            let b = [
                vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo))),
                vcvtq_f32_s32(vmovl_high_s16(lo)),
                vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi))),
                vcvtq_f32_s32(vmovl_high_s16(hi)),
            ];
            for (r, acc) in acc.iter_mut().enumerate() {
                let x = vdupq_n_f32(rows.at(r, p)[0]);
                for j in 0..4 {
                    acc[j] = vfmaq_f32(acc[j], b[j], x);
                }
            }
        }
        // the column scales once, at the end
        for (o, acc) in out.iter_mut().zip(&acc) {
            reg::put_f32x16(o, &core::array::from_fn(|j| vfmaq_f32(start[j], acc[j], s[j])));
        }
    }
    // SAFETY: NEON is mandatory on aarch64.
    unsafe { run(a, k, panel, sc, init, out) }
}

impl QuantF {
    /// Panels jp0..jp1 of m (<= 8) rows into o (m x (jp1 - jp0) * NR), weights widened in registers.
    #[inline(always)]
    fn panels_small(&self, a: &[f32], m: usize, bias: Option<&[f32]>, jp0: usize, jp1: usize, o: &mut [f32]) {
        let (n, k) = (self.n, self.k);
        let w = (jp1 - jp0) * NR;
        // few rows on x86-64: several panels at a time, as many sums as there are registers for: four panels for one
        // row (two rows on AVX-512), two for two (four)
        #[cfg(target_arch = "x86_64")]
        let start = {
            let mut jp = jp0;
            let lvl = x86();
            let pp = match lvl {
                X86::Sse2 => 0,
                X86::Avx | X86::Avx2 => [4, 4, 2].get(m).copied().unwrap_or(0),
                X86::Avx512 => [4, 4, 4, 2, 2].get(m).copied().unwrap_or(0),
            };
            if pp > 0 {
                let zero = [0f32; 4 * NR];
                while jp + pp <= jp1 && (jp + pp) * NR <= n {
                    let init = bias.map_or(&zero[..], |b| &b[jp * NR..(jp + pp) * NR]);
                    let c0 = (jp - jp0) * NR;
                    let (q, sc, o) = (&self.q[jp * k * NR..], &self.s[jp * NR..], &mut o[c0..]);
                    #[allow(unsafe_code)]
                    match (lvl, m) {
                        // SAFETY: `x86()` found AVX-512 on this CPU.
                        (X86::Avx512, 4) => unsafe { x86::q8p_avx512::<4, 2>(a, k, q, sc, init, o, w) },
                        // SAFETY: as above.
                        (X86::Avx512, 3) => unsafe { x86::q8p_avx512::<3, 2>(a, k, q, sc, init, o, w) },
                        // SAFETY: as above.
                        (X86::Avx512, 2) => unsafe { x86::q8p_avx512::<2, 4>(a, k, q, sc, init, o, w) },
                        // SAFETY: as above.
                        (X86::Avx512, _) => unsafe { x86::q8p_avx512::<1, 4>(a, k, q, sc, init, o, w) },
                        // SAFETY: `x86()` found AVX2 and FMA on this CPU.
                        (X86::Avx2, 2) => unsafe { x86::q8p_avx2::<2, 2>(a, k, q, sc, init, o, w) },
                        // SAFETY: as above.
                        (X86::Avx2, _) => unsafe { x86::q8p_avx2::<1, 4>(a, k, q, sc, init, o, w) },
                        // SAFETY: AVX is there from this level on.
                        (_, 2) => unsafe { x86::q8p_avx::<2, 2>(a, k, q, sc, init, o, w) },
                        // SAFETY: as above.
                        _ => unsafe { x86::q8p_avx::<1, 4>(a, k, q, sc, init, o, w) },
                    }
                    jp += pp;
                }
            }
            jp
        };
        #[cfg(not(target_arch = "x86_64"))]
        let start = jp0;
        for jp in start..jp1 {
            let j0 = jp * NR;
            let cols = NR.min(n - j0);
            let mut init = [0f32; NR];
            if let Some(b) = bias {
                init[..cols].copy_from_slice(&b[j0..j0 + cols]);
            }
            let panel = &self.q[jp * k * NR..(jp + 1) * k * NR];
            let sc: &[f32; NR] = self.s[j0..j0 + NR].try_into().unwrap();
            let mut i = 0;
            while i < m {
                let rows = 4.min(m - i);
                let mut tile = [[0f32; NR]; 4];
                let a = &a[i * k..(i + rows) * k];
                match rows {
                    4 => kernel_q8::<4>(a, k, panel, sc, &init, &mut tile),
                    3 => kernel_q8::<3>(a, k, panel, sc, &init, (&mut tile[..3]).try_into().unwrap()),
                    2 => kernel_q8::<2>(a, k, panel, sc, &init, (&mut tile[..2]).try_into().unwrap()),
                    _ => kernel_q8::<1>(a, k, panel, sc, &init, (&mut tile[..1]).try_into().unwrap()),
                }
                for r in 0..rows {
                    let o0 = (i + r) * w + (jp - jp0) * NR;
                    o[o0..o0 + NR].copy_from_slice(&tile[r]);
                }
                i += rows;
            }
        }
    }
}

impl Panels for QuantF {
    fn n(&self) -> usize {
        self.n
    }
    fn k(&self) -> usize {
        self.k
    }
    fn panel<'s>(&'s self, jp: usize, scratch: &'s mut [f32]) -> &'s [f32] {
        let k = self.k;
        let q = &self.q[jp * k * NR..(jp + 1) * k * NR];
        let s = &self.s[jp * NR..(jp + 1) * NR];
        for (o, q) in scratch[..k * NR].chunks_exact_mut(NR).zip(q.chunks_exact(NR)) {
            for l in 0..NR {
                o[l] = q[l] as f32 * s[l];
            }
        }
        scratch
    }
}

pub enum Weight {
    F32(Packed),
    Int(Quant),
    I8(QuantF),
}

/// y = x W^T + b, with W in PyTorch Linear layout (n x k).
pub struct Linear {
    pub w: Weight,
    pub b: Option<Vec<f32>>,
}

impl Linear {
    pub fn n(&self) -> usize {
        match &self.w {
            Weight::F32(p) => p.n,
            Weight::Int(q) => q.n,
            Weight::I8(q) => q.n,
        }
    }

    /// x: m rows of k.
    pub fn apply(&self, x: &[f32], m: usize) -> Vec<f32> {
        match &self.w {
            Weight::F32(p) => gemm(x, m, p, self.b.as_deref()),
            Weight::Int(q) => q.gemm(x, m, self.b.as_deref()),
            Weight::I8(q) => q.gemm(x, m, self.b.as_deref()),
        }
    }
}

// ---------------------------------------------------------------------------------------------- x86-64

/// SIMD level of an x86-64 CPU, detected at run time: SSE2 (every x86-64; what the plain Rust auto-vectorizes to),
/// AVX without AVX2 (Sandy Bridge, Ivy Bridge, Bulldozer), AVX2 with FMA (Haswell, Zen 1 on), AVX-512 F/BW/DQ/VL
/// (Skylake-X, Ice Lake, Zen 4 on). Every level computes the same products and sums in the same order: the same bits.
/// std builds: TINYASR_X86=sse2|avx|avx2 caps it (for tests).
#[cfg(target_arch = "x86_64")]
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug)]
pub enum X86 {
    Sse2,
    Avx,
    Avx2,
    Avx512,
}

#[cfg(target_arch = "x86_64")]
pub fn x86() -> X86 {
    use core::sync::atomic::{AtomicU8, Ordering};
    // 0 not known yet, else X86 as u8 + 1
    static L: AtomicU8 = AtomicU8::new(0);
    let v = L.load(Ordering::Relaxed);
    if v != 0 {
        return [X86::Sse2, X86::Avx, X86::Avx2, X86::Avx512][v as usize - 1];
    }
    #[cfg(feature = "std")]
    let l = {
        use std::arch::is_x86_feature_detected as has;
        let avx2 = has!("avx2") && has!("fma");
        let avx512 = avx2 && has!("avx512f") && has!("avx512bw") && has!("avx512dq") && has!("avx512vl");
        let l = if avx512 { X86::Avx512 } else if avx2 { X86::Avx2 } else if has!("avx") { X86::Avx } else { X86::Sse2 };
        match std::env::var("TINYASR_X86").as_deref() {
            Ok("sse2") => X86::Sse2,
            Ok("avx") => l.min(X86::Avx),
            Ok("avx2") => l.min(X86::Avx2),
            _ => l,
        }
    };
    #[cfg(not(feature = "std"))]
    let l = if cfg!(all(target_feature = "avx512f", target_feature = "avx512bw", target_feature = "avx512dq", target_feature = "avx512vl")) {
        X86::Avx512
    } else if cfg!(all(target_feature = "avx2", target_feature = "fma")) {
        X86::Avx2
    } else if cfg!(target_feature = "avx") {
        X86::Avx
    } else {
        X86::Sse2
    };
    L.store(l as u8 + 1, Ordering::Relaxed);
    l
}

/// Activations for the x86-64 integer kernels: rows of int8 codes (quantized as `pack_act`), per row and group the
/// scale (max / 127) and the sum of the codes.
#[cfg(target_arch = "x86_64")]
struct ActX {
    q: Vec<i8>,
    s: Vec<f32>,
    sum: Vec<i32>,
    k: usize,
    ng: usize,
}

#[cfg(target_arch = "x86_64")]
impl ActX {
    fn new(a: &[f32], m: usize, k: usize, g: usize) -> ActX {
        let ng = k / g;
        let (mut q, mut s, mut sum) = (vec![0i8; m * k], vec![0f32; m * ng], vec![0i32; m * ng]);
        if g % 16 == 0 && x86() >= X86::Avx {
            #[allow(unsafe_code)]
            if x86() >= X86::Avx512 {
                // SAFETY: `x86()` found AVX-512 on this CPU.
                unsafe { x86::act_avx512(a, m, k, g, &mut q, &mut s, &mut sum) }
            } else {
                // SAFETY: `x86()` found AVX on this CPU.
                unsafe { x86::act_avx(a, m, k, g, &mut q, &mut s, &mut sum) }
            }
            return ActX { q, s, sum, k, ng };
        }
        vector(#[inline(always)] || {
            for r in 0..m {
                for c in 0..ng {
                    let x = &a[r * k + c * g..r * k + (c + 1) * g];
                    let max = absmax(x);
                    let inv = if max > 0.0 { 127.0 / max } else { 0.0 };
                    let qr = &mut q[r * k + c * g..r * k + (c + 1) * g];
                    // `quant8`, vectorizable: half away from zero, truncated, to int through the float's bits (exact
                    // for |v| < 2^22; finite activations give |v| <= 127.5)
                    let mut sm = 0i32;
                    for (o, v) in qr.iter_mut().zip(x) {
                        let r = v * inv;
                        let y = r + 0.5f32.copysign(r);
                        // y truncated: rounded to nearest by adding and taking away 1.5 * 2^23, then one step back
                        // toward zero if that went past y
                        let n = (y + 12_582_912.0) - 12_582_912.0;
                        let t = if y >= 0.0 { if n > y { n - 1.0 } else { n } } else if n < y { n + 1.0 } else { n };
                        let i = (t + 12_582_912.0).to_bits() as i32 - 0x4b40_0000;
                        *o = i as i8;
                        sm += i;
                    }
                    s[r * ng + c] = max / 127.0;
                    sum[r * ng + c] = sm;
                }
            }
        });
        ActX { q, s, sum, k, ng }
    }

    fn rows(&self) -> usize {
        self.q.len() / self.k
    }
}

/// The x86-64 integer kernel of this CPU (`Path::X86`).
#[cfg(target_arch = "x86_64")]
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum IntX86 {
    /// AVX without AVX2 (Sandy Bridge, Ivy Bridge, Bulldozer): `vpmaddubsw` + `vpmaddwd` on xmm.
    Avx,
    /// AVX2: `vpmaddubsw` (unsigned weight x signed activation pairs into int16) + `vpmaddwd`.
    Avx2,
    /// AVX-VNNI (Alder Lake, Zen 5 on): `vpdpbusd` on ymm.
    AvxVnni,
    /// AVX-512 VNNI (Ice Lake, Zen 4 on): `vpdpbusd` on zmm.
    Avx512Vnni,
}

#[cfg(target_arch = "x86_64")]
impl IntX86 {
    /// Does this CPU have the kernel's instructions?
    fn here(self) -> bool {
        #[cfg(feature = "std")]
        {
            use std::arch::is_x86_feature_detected as has;
            let avx2 = || has!("avx2") && has!("fma");
            match self {
                IntX86::Avx => has!("avx"),
                IntX86::Avx2 => avx2(),
                IntX86::AvxVnni => avx2() && has!("avxvnni"),
                IntX86::Avx512Vnni => avx2() && has!("avx512f") && has!("avx512bw") && has!("avx512dq") && has!("avx512vl") && has!("avx512vnni"),
            }
        }
        #[cfg(not(feature = "std"))]
        {
            self == int_x86() && x86() >= X86::Avx
        }
    }
}

#[cfg(target_arch = "x86_64")]
pub fn int_x86() -> IntX86 {
    #[cfg(feature = "std")]
    {
        static K: std::sync::OnceLock<IntX86> = std::sync::OnceLock::new();
        *K.get_or_init(|| {
            use std::arch::is_x86_feature_detected as has;
            let lvl = x86();
            let forced = std::env::var("TINYASR_INT_X86");
            if lvl >= X86::Avx512 && has!("avx512vnni") && forced.as_deref().is_err() {
                IntX86::Avx512Vnni
            } else if lvl >= X86::Avx2 && has!("avxvnni") && forced.as_deref() != Ok("avx2") {
                IntX86::AvxVnni
            } else if lvl >= X86::Avx2 {
                IntX86::Avx2
            } else {
                IntX86::Avx
            }
        })
    }
    #[cfg(not(feature = "std"))]
    if cfg!(all(target_feature = "avx512f", target_feature = "avx512bw", target_feature = "avx512dq", target_feature = "avx512vl", target_feature = "avx512vnni")) {
        IntX86::Avx512Vnni
    } else if cfg!(all(target_feature = "avxvnni", target_feature = "avx2", target_feature = "fma")) {
        IntX86::AvxVnni
    } else if cfg!(all(target_feature = "avx2", target_feature = "fma")) {
        IntX86::Avx2
    } else {
        IntX86::Avx
    }
}

#[cfg(target_arch = "x86_64")]
#[allow(unsafe_code, clippy::needless_range_loop)]
mod x86 {
    use super::reg_x86::*;
    use super::view::{Group, Rows, RowsMut, Table, TableMut, array, array_mut};
    use super::{ActX, IntX86, NR, Quant};
    use alloc::vec;
    use core::arch::x86_64::*;

    /// `kernel` on AVX: R rows (from `i` on) x 16 columns in 2R ymm accumulators; product, then sum (not fused): the same bits.
    #[inline]
    #[target_feature(enable = "avx")]
    fn kernel_avx<const R: usize>(a: &Table<f32, 1>, i: usize, k: usize, panel: &Table<f32, NR>, init: &[f32; NR], out: &mut [[f32; NR]]) {
        let (a, panel) = (a.rows::<R>(i, k, 1), panel.rows::<1>(0, k, 1));
        let halves = |v: &[f32; NR]| [f32x8(array(&v[..8])), f32x8(array(&v[8..]))];
        let mut acc = [halves(init); R];
        for p in 0..k {
            let [b0, b1] = halves(panel.group(p).at(0, 0));
            let a = a.group(p);
            for r in 0..R {
                let x = _mm256_set1_ps(a.at(r, 0)[0]);
                acc[r][0] = _mm256_add_ps(acc[r][0], _mm256_mul_ps(x, b0));
                acc[r][1] = _mm256_add_ps(acc[r][1], _mm256_mul_ps(x, b1));
            }
        }
        for (out, acc) in out.iter_mut().zip(&acc) {
            put_f32x8(array_mut(&mut out[..8]), acc[0]);
            put_f32x8(array_mut(&mut out[8..]), acc[1]);
        }
    }

    /// `kernel` on AVX-512: R rows x 16 columns, one zmm accumulator per row.
    #[inline]
    #[target_feature(enable = "avx512f")]
    fn kernel_avx512<const R: usize>(a: &Table<f32, 1>, i: usize, k: usize, panel: &Table<f32, NR>, init: &[f32; NR], out: &mut [[f32; NR]]) {
        let (a, panel) = (a.rows::<R>(i, k, 1), panel.rows::<1>(0, k, 1));
        let mut acc = [f32x16(init); R];
        for p in 0..k {
            let b = f32x16(panel.group(p).at(0, 0));
            let a = a.group(p);
            for r in 0..R {
                acc[r] = _mm512_add_ps(acc[r], _mm512_mul_ps(_mm512_set1_ps(a.at(r, 0)[0]), b));
            }
        }
        for (out, acc) in out.iter_mut().zip(&acc) {
            put_f32x16(out, *acc);
        }
    }

    /// `super::rows` with MR rows per call (fewer for the last ones).
    macro_rules! rows {
        ($name:ident, $feat:literal, $kernel:ident, $mr:literal, $($r:literal)*) => {
            #[target_feature(enable = $feat)]
            pub fn $name(a: &[f32], k: usize, panel: &[f32], init: &[f32; NR], out: &mut [f32], stride: usize, cols: usize) {
                let m = a.len() / k;
                let a = Table::<f32, 1>::new(a, m, k, k, 1);
                let panel = Table::<f32, NR>::new(panel, 1, 0, k, 1);
                let mut tile = [[0f32; NR]; $mr];
                let mut i = 0;
                while i < m {
                    let rows = (m - i).min($mr);
                    match rows {
                        $($r => $kernel::<$r>(&a, i, k, &panel, init, &mut tile),)*
                        _ => unreachable!(),
                    }
                    for r in 0..rows {
                        out[(i + r) * stride..(i + r) * stride + cols].copy_from_slice(&tile[r][..cols]);
                    }
                    i += rows;
                }
            }
        };
    }
    rows!(rows_avx, "avx", kernel_avx, 6, 1 2 3 4 5 6);
    rows!(rows_avx512, "avx512f,avx512bw,avx512dq,avx512vl,avx2,fma", kernel_avx512, 12, 1 2 3 4 5 6 7 8 9 10 11 12);

    /// k-steps per 64-byte block of an integer panel (8 outputs): what the kernels know the weights' type by.
    const INT4: usize = 16;
    const INT8: usize = 8;

    /// `q.k` in `ng` groups of `nb` blocks of KS, the panels' weights and scales; one check for all of them.
    struct Weights<'a, const KS: usize> {
        w: Table<'a, u8, 64>,
        s: Table<'a, f32, 8>,
        ng: usize,
        nb: usize,
    }

    impl<'a, const KS: usize> Weights<'a, KS> {
        #[inline(always)]
        fn new(q: &'a Quant) -> Self {
            const { assert!(KS == INT4 || KS == INT8) };
            assert!(q.int4 == (KS == INT4) && q.group % KS == 0 && q.k % q.group == 0);
            let (ng, nb, np) = (q.k / q.group, q.group / KS, q.n.div_ceil(8));
            Weights { w: Table::new(&q.w, np, q.panel_bytes(), ng, nb), s: Table::new(&q.s, np, ng * 8, ng, 1), ng, nb }
        }

        /// Panel `jp`: its blocks of weights and its scales, group by group.
        #[inline(always)]
        fn panel(&self, jp: usize) -> (Rows<'a, u8, 1, 64>, Rows<'a, f32, 1, 8>) {
            (self.w.rows(jp, self.ng, self.nb), self.s.rows(jp, self.ng, 1))
        }
    }

    /// One 64-byte block of an integer panel (8 outputs x 8 bytes, in pairs [output 2p | output 2p + 1]) transposed:
    /// vector j holds byte 2j of outputs 0..8 (low half), byte 2j + 1 (high half).
    #[inline]
    #[target_feature(enable = "avx")]
    fn transpose(block: &[u8; 64]) -> [__m128i; 4] {
        // 16-bit lanes (output 2p, 2p + 1) of byte i
        let il = _mm_setr_epi8(0, 8, 1, 9, 2, 10, 3, 11, 4, 12, 5, 13, 6, 14, 7, 15);
        let p = block.as_chunks::<16>().0;
        let q = [0, 1, 2, 3].map(|i| _mm_shuffle_epi8(u8x16(&p[i]), il));
        // 32-bit lanes: outputs 0..4 (resp. 4..8) of bytes 0..4 and 4..8
        let (l01, h01) = (_mm_unpacklo_epi16(q[0], q[1]), _mm_unpackhi_epi16(q[0], q[1]));
        let (l23, h23) = (_mm_unpacklo_epi16(q[2], q[3]), _mm_unpackhi_epi16(q[2], q[3]));
        [_mm_unpacklo_epi32(l01, l23), _mm_unpackhi_epi32(l01, l23), _mm_unpacklo_epi32(h01, h23), _mm_unpackhi_epi32(h01, h23)]
    }

    /// The int4 codes x 16 in the low (h = 0) or high nibbles.
    #[inline]
    #[target_feature(enable = "sse2")]
    fn nibbles(v: __m128i, h: usize) -> __m128i {
        let mask = _mm_set1_epi8(0xf0u8 as i8);
        _mm_and_si128(if h == 0 { _mm_slli_epi16::<4>(v) } else { v }, mask)
    }

    /// `Quant` times R rows (from `i` on) with the weights widened in registers (no f32 panel), AVX2: 8 outputs (one integer panel,
    /// ymm). Per output the sum of the panel path (init, then + x * w in k order, product then sum): the same bits.
    #[inline]
    #[target_feature(enable = "avx2,fma")]
    fn quant8_avx2<const R: usize, const KS: usize>(a: &Table<f32, KS>, i: usize, q: &Weights<KS>, jp: usize, init: &[f32; 8], mut out: RowsMut<f32, R, 8>, to: usize) {
        let (a, (w, s)) = (a.rows::<R>(i, q.ng, q.nb), q.panel(jp));
        let mut acc = [f32x8(init); R];
        for c in 0..q.ng {
            let (a, w, sc) = (a.group(c), w.group(c), f32x8(s.group(c).at(0, 0)));
            for b in 0..q.nb {
                let t = transpose(w.at(0, b));
                for h in 0..KS / 8 {
                    for i in 0..8 {
                        let v = if i % 2 == 0 { t[i / 2] } else { _mm_unpackhi_epi64(t[i / 2], t[i / 2]) };
                        let v = if KS == INT4 { nibbles(v, h) } else { v };
                        let wf = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(v)), sc);
                        for r in 0..R {
                            acc[r] = _mm256_add_ps(acc[r], _mm256_mul_ps(_mm256_set1_ps(a.at(r, b)[8 * h + i]), wf));
                        }
                    }
                }
            }
        }
        for r in 0..R {
            put_f32x8(out.at(r, to), acc[r]);
        }
    }

    /// As `quant8_avx2` on AVX-512: 16 outputs (two integer panels, zmm): panel `j` and the next one, or `j` again with
    /// the scales `zero` when there is no next one.
    #[inline]
    #[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx2,fma")]
    #[allow(clippy::too_many_arguments)]
    fn quant16_avx512<const R: usize, const KS: usize>(a: &Table<f32, KS>, i: usize, q: &Weights<KS>, j: usize, zero: Option<&Table<f32, 8>>, init: &[f32; 16], mut out: RowsMut<f32, R, 16>, to: usize) {
        let (ng, nb) = (q.ng, q.nb);
        let (a, p0) = (a.rows::<R>(i, ng, nb), q.panel(j));
        let p1 = match zero {
            None => q.panel(j + 1),
            Some(zero) => (q.panel(j).0, zero.rows(0, ng, 1)),
        };
        let mut acc = [f32x16(init); R];
        for c in 0..ng {
            let (a, w0, w1) = (a.group(c), p0.0.group(c), p1.0.group(c));
            let sc = _mm512_insertf32x8::<1>(_mm512_castps256_ps512(f32x8(p0.1.group(c).at(0, 0))), f32x8(p1.1.group(c).at(0, 0)));
            for b in 0..nb {
                let (t0, t1) = (transpose(w0.at(0, b)), transpose(w1.at(0, b)));
                for h in 0..KS / 8 {
                    for i in 0..8 {
                        // byte i of outputs 0..8 (low half), 8..16 (high half)
                        let v = if i % 2 == 0 { _mm_unpacklo_epi64(t0[i / 2], t1[i / 2]) } else { _mm_unpackhi_epi64(t0[i / 2], t1[i / 2]) };
                        let v = if KS == INT4 { nibbles(v, h) } else { v };
                        let wf = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(v)), sc);
                        for r in 0..R {
                            acc[r] = _mm512_add_ps(acc[r], _mm512_mul_ps(_mm512_set1_ps(a.at(r, b)[8 * h + i]), wf));
                        }
                    }
                }
            }
        }
        for r in 0..R {
            put_f32x16(out.at(r, to), acc[r]);
        }
    }

    /// `$kern::<rows, KS>(args)` for rows 1..=8.
    macro_rules! by_rows {
        ($rows:expr, |$r:ident| $call:expr) => {
            by_rows!(@ $rows, $r, $call, 1 2 3 4 5 6 7 8)
        };
        (@ $rows:expr, $r:ident, $call:expr, $($n:literal)*) => {
            match $rows {
                $($n => {
                    const $r: usize = $n;
                    $call
                })*
                _ => unreachable!(),
            }
        };
    }

    /// `Quant` panels jp0..jp1 (of 8 outputs) times m rows into o (row r at r * stride, panel jp at (jp - jp0) * 8;
    /// whole panels: o is wide enough), bias in `init` (8 per panel), weights widened in registers.
    #[target_feature(enable = "avx2,fma")]
    #[allow(clippy::too_many_arguments)]
    pub fn quant_avx2(q: &Quant, a: &[f32], m: usize, init: &[f32], jp0: usize, jp1: usize, o: &mut [f32], stride: usize) {
        if q.int4 { run::<INT4>(q, a, m, init, jp0, jp1, o, stride) } else { run::<INT8>(q, a, m, init, jp0, jp1, o, stride) }

        #[target_feature(enable = "avx2,fma")]
        #[allow(clippy::too_many_arguments)]
        fn run<const KS: usize>(q: &Quant, a: &[f32], m: usize, init: &[f32], jp0: usize, jp1: usize, o: &mut [f32], stride: usize) {
            let k = q.k;
            let q = Weights::<KS>::new(q);
            let a = Table::<f32, KS>::new(a, m, k, q.ng, q.nb);
            let mut out = TableMut::<f32, 8>::new(o, m, stride, jp1 - jp0);
            for jp in jp0..jp1 {
                let init = array(&init[jp * 8..]);
                for i in (0..m).step_by(8) {
                    by_rows!((m - i).min(8), |ROWS| quant8_avx2::<ROWS, KS>(&a, i, &q, jp, init, out.rows(i), jp - jp0));
                }
            }
        }
    }

    /// `quant_avx2` on AVX-512, two panels at a time (jp0 even; a last odd panel pairs with zero scales, so its
    /// missing outputs are zeros: o must be wide enough for whole pairs).
    #[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx2,fma")]
    #[allow(clippy::too_many_arguments)]
    pub fn quant_avx512(q: &Quant, a: &[f32], m: usize, init: &[f32], jp0: usize, jp1: usize, o: &mut [f32], stride: usize) {
        if q.int4 { run::<INT4>(q, a, m, init, jp0, jp1, o, stride) } else { run::<INT8>(q, a, m, init, jp0, jp1, o, stride) }

        #[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx2,fma")]
        #[allow(clippy::too_many_arguments)]
        fn run<const KS: usize>(q: &Quant, a: &[f32], m: usize, init: &[f32], jp0: usize, jp1: usize, o: &mut [f32], stride: usize) {
            let k = q.k;
            let q = Weights::<KS>::new(q);
            let (ng, nb) = (q.ng, q.nb);
            let pairs = (jp1 - jp0).div_ceil(2);
            let a = Table::<f32, KS>::new(a, m, k, ng, nb);
            let mut out = TableMut::<f32, 16>::new(o, m, stride, pairs);
            let zero = vec![0f32; ng * 8];
            let zero = Table::<f32, 8>::new(&zero, 1, 0, ng, 1);
            for pp in 0..pairs {
                let j = jp0 + 2 * pp;
                let init = array(&init[j * 8..]);
                let zero = if j + 1 < jp1 { None } else { Some(&zero) };
                for i in (0..m).step_by(8) {
                    by_rows!((m - i).min(8), |ROWS| quant16_avx512::<ROWS, KS>(&a, i, &q, j, zero, init, out.rows(i), pp));
                }
            }
        }
    }

    // ------------------------------------------------------------------ integer weights x int8 activations
    //
    // A 64-byte block of an integer panel is 8 outputs x 8 bytes (output o at byte 8o): its 32-bit lanes 2o, 2o + 1
    // hold k-steps 0..4, 4..8 of output o, so a row's 8 activation bytes broadcast to every 64-bit lane line up with
    // them. Weights become the unsigned operand: int4 nibble + 8 (0..=15), int8 code + 128; offset x (sum of the
    // row's codes in the group) comes off at the group end. Integer sums are exact in any order: the same int32 as
    // `tile_scalar`, then the same float steps (int4: x 16, times sa * sw, added group by group).

    /// An integer product: the weights, and the activations with their scales and sums, group by group.
    struct Product<'a, const KS: usize> {
        q: Weights<'a, KS>,
        a: Table<'a, i8, KS>,
        sa: Table<'a, f32, 1>,
        sum: Table<'a, i32, 1>,
    }

    impl<'a, const KS: usize> Product<'a, KS> {
        #[inline(always)]
        fn new(q: &'a Quant, act: &'a ActX) -> Self {
            assert!(act.k == q.k && act.ng == q.k / q.group);
            let (k, m, q) = (q.k, act.rows(), Weights::<KS>::new(q));
            let (ng, nb) = (q.ng, q.nb);
            Product { q, a: Table::new(&act.q, m, k, ng, nb), sa: Table::new(&act.s, m, ng, ng, 1), sum: Table::new(&act.sum, m, ng, ng, 1) }
        }

        /// Rows `r0 .. r0 + R`.
        #[inline(always)]
        fn rows<const R: usize>(&self, r0: usize) -> (Rows<'a, i8, R, KS>, Rows<'a, f32, R, 1>, Rows<'a, i32, R, 1>) {
            (self.a.rows(r0, self.q.ng, self.q.nb), self.sa.rows(r0, self.q.ng, 1), self.sum.rows(r0, self.q.ng, 1))
        }
    }

    /// Codes 8h..8h + 8 of a row's block, for every 64-bit lane.
    #[inline(always)]
    fn eight<const KS: usize>(v: &[i8; KS], h: usize) -> i64 {
        lane(array(&v[8 * h..]))
    }

    /// The offset of the unsigned weights.
    const fn offset(ks: usize) -> i32 {
        if ks == INT4 { 8 } else { 128 }
    }

    /// R rows x one panel (8 outputs) on AVX-512 VNNI: per row one zmm of lane pairs.
    #[inline]
    #[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx512vnni,avx2,fma")]
    fn int512<const R: usize, const KS: usize>(p: &Product<KS>, r0: usize, jp: usize, init: &[f32; 8], mut out: RowsMut<f32, R, 8>) {
        let ((a, sa, sum), (w, sw)) = (p.rows::<R>(r0), p.q.panel(jp));
        let (m0f, m88, m80) = (_mm512_set1_epi8(0x0f), _mm512_set1_epi8(0x88u8 as i8), _mm512_set1_epi8(0x80u8 as i8));
        let mut f = [_mm256_setzero_ps(); R];
        for c in 0..p.q.ng {
            let mut acc = [_mm512_setzero_si512(); R];
            let (ag, wg) = (a.group(c), w.group(c));
            for b in 0..p.q.nb {
                let v = u8x64(wg.at(0, b));
                let a8 = |r: usize, h: usize| _mm512_set1_epi64(eight(ag.at(r, b), h));
                if KS == INT4 {
                    let lo = _mm512_and_si512(_mm512_xor_si512(v, m88), m0f);
                    let hi = _mm512_and_si512(_mm512_srli_epi16::<4>(_mm512_xor_si512(v, m88)), m0f);
                    for r in 0..R {
                        acc[r] = _mm512_dpbusd_epi32(acc[r], lo, a8(r, 0));
                        acc[r] = _mm512_dpbusd_epi32(acc[r], hi, a8(r, 1));
                    }
                } else {
                    let u = _mm512_xor_si512(v, m80);
                    for r in 0..R {
                        acc[r] = _mm512_dpbusd_epi32(acc[r], u, a8(r, 0));
                    }
                }
            }
            let sw8 = f32x8(sw.group(c).at(0, 0));
            let (sa, sum) = (sa.group(c), sum.group(c));
            for r in 0..R {
                // lane pairs added: output o in the low half of 64-bit lane o
                let d = _mm512_cvtepi64_epi32(_mm512_add_epi32(acc[r], _mm512_srli_epi64::<32>(acc[r])));
                f[r] = step::<KS>(f[r], d, offset(KS) * sum.at(r, 0)[0], sa.at(r, 0)[0], sw8);
            }
        }
        let b = f32x8(init);
        for r in 0..R {
            put_f32x8(out.at(r, 0), _mm256_add_ps(f[r], b));
        }
    }

    /// `ActX::new` on AVX-512 (g a multiple of 16): per group absmax (NaN skipped, as `max`), codes rounded half away
    /// from zero and truncated (`vcvttps2dq`: the same integers as `quant8`, |v| <= 127.5), their sum.
    #[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx2,fma")]
    pub fn act_avx512(a: &[f32], m: usize, k: usize, g: usize, q: &mut [i8], s: &mut [f32], sum: &mut [i32]) {
        let n = m * (k / g);
        assert!(g % 16 == 0);
        let (half, sign) = (_mm512_set1_ps(0.5), _mm512_set1_ps(-0.0));
        let groups = a[..n * g].chunks_exact(g).zip(q[..n * g].chunks_exact_mut(g));
        for ((x, q), (s, sum)) in groups.zip(s[..n].iter_mut().zip(&mut sum[..n])) {
            let (x, q) = (x.as_chunks::<16>().0, q.as_chunks_mut::<16>().0);
            let mut mx = _mm512_setzero_ps();
            for x in x {
                // max(v, mx) is mx when v is NaN
                mx = _mm512_max_ps(_mm512_andnot_ps(sign, f32x16(x)), mx);
            }
            let max = _mm512_reduce_max_ps(mx);
            let inv = if max > 0.0 { 127.0 / max } else { 0.0 };
            let vi = _mm512_set1_ps(inv);
            let mut sm = _mm512_setzero_si512();
            for (x, q) in x.iter().zip(q) {
                let r = _mm512_mul_ps(f32x16(x), vi);
                let y = _mm512_add_ps(r, _mm512_or_ps(half, _mm512_and_ps(r, sign)));
                let t = _mm512_cvttps_epi32(y);
                sm = _mm512_add_epi32(sm, t);
                put_s8x16(q, _mm512_cvtepi32_epi8(t));
            }
            *s = max / 127.0;
            *sum = _mm512_reduce_add_epi32(sm);
        }
    }

    /// `act_avx512` on AVX (integer steps on xmm halves).
    #[target_feature(enable = "avx")]
    pub fn act_avx(a: &[f32], m: usize, k: usize, g: usize, q: &mut [i8], s: &mut [f32], sum: &mut [i32]) {
        let n = m * (k / g);
        assert!(g % 16 == 0);
        let (half, sign) = (_mm256_set1_ps(0.5), _mm256_set1_ps(-0.0));
        let groups = a[..n * g].chunks_exact(g).zip(q[..n * g].chunks_exact_mut(g));
        for ((x, q), (s, sum)) in groups.zip(s[..n].iter_mut().zip(&mut sum[..n])) {
            let (x, q) = (x.as_chunks::<16>().0, q.as_chunks_mut::<16>().0);
            let mut mx = [_mm256_setzero_ps(); 2];
            for x in x {
                for h in 0..2 {
                    mx[h] = _mm256_max_ps(_mm256_andnot_ps(sign, f32x8(array(&x[8 * h..]))), mx[h]);
                }
            }
            // every lane is a non-NaN value >= 0: the maximum in any order
            let m8 = _mm256_max_ps(mx[0], mx[1]);
            let m4 = _mm_max_ps(_mm256_castps256_ps128(m8), _mm256_extractf128_ps::<1>(m8));
            let m2 = _mm_max_ps(m4, _mm_movehl_ps(m4, m4));
            let max = _mm_cvtss_f32(_mm_max_ss(m2, _mm_shuffle_ps::<1>(m2, m2)));
            let inv = if max > 0.0 { 127.0 / max } else { 0.0 };
            let vi = _mm256_set1_ps(inv);
            let mut s4 = _mm_setzero_si128();
            for (x, q) in x.iter().zip(q) {
                // codes 0..4, 4..8, 8..12, 12..16
                let mut t = [_mm_setzero_si128(); 4];
                for h in 0..2 {
                    let r = _mm256_mul_ps(f32x8(array(&x[8 * h..])), vi);
                    let c = _mm256_cvttps_epi32(_mm256_add_ps(r, _mm256_or_ps(half, _mm256_and_ps(r, sign))));
                    (t[2 * h], t[2 * h + 1]) = (_mm256_castsi256_si128(c), _mm256_extractf128_si256::<1>(c));
                }
                s4 = _mm_add_epi32(s4, _mm_add_epi32(_mm_add_epi32(t[0], t[1]), _mm_add_epi32(t[2], t[3])));
                // int32 -> int16 -> int8; |t| <= 127
                put_s8x16(q, _mm_packs_epi16(_mm_packs_epi32(t[0], t[1]), _mm_packs_epi32(t[2], t[3])));
            }
            *s = max / 127.0;
            let s2 = _mm_add_epi32(s4, _mm_unpackhi_epi64(s4, s4));
            *sum = _mm_cvtsi128_si32(_mm_add_epi32(s2, _mm_shuffle_epi32::<1>(s2)));
        }
    }

    /// `kernel_q8` (non-aarch64) for R rows x P consecutive panels (q: P x k x NR codes, sc, init: P x NR) on
    /// AVX-512, the PR sums independent; per output the same operations in the same order: the same bits. o: a row
    /// every `stride`.
    #[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx2,fma")]
    #[allow(clippy::too_many_arguments)]
    pub fn q8p_avx512<const R: usize, const P: usize>(a: &[f32], k: usize, q: &[i8], sc: &[f32], init: &[f32], o: &mut [f32], stride: usize) {
        let a = Table::<f32, 1>::new(a, R, k, k, 1).rows::<R>(0, k, 1);
        let q = Table::<i8, NR>::new(q, P, k * NR, k, 1).rows::<P>(0, k, 1);
        let mut out = TableMut::<f32, NR>::new(o, R, stride, P);
        let mut out = out.rows::<R>(0);
        let (sc, init) = (array::<_, P>(sc.as_chunks::<NR>().0), array::<_, P>(init.as_chunks::<NR>().0));
        let mut acc = [[_mm512_setzero_ps(); P]; R];
        for p in 0..k {
            let (a, q) = (a.group(p), q.group(p));
            let mut b = [_mm512_setzero_ps(); P];
            for j in 0..P {
                b[j] = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(s8x16(q.at(j, 0))));
            }
            for r in 0..R {
                let x = _mm512_set1_ps(a.at(r, 0)[0]);
                for j in 0..P {
                    acc[r][j] = _mm512_add_ps(acc[r][j], _mm512_mul_ps(x, b[j]));
                }
            }
        }
        for r in 0..R {
            for j in 0..P {
                put_f32x16(out.at(r, j), _mm512_add_ps(f32x16(&init[j]), _mm512_mul_ps(acc[r][j], f32x16(&sc[j]))));
            }
        }
    }

    /// Eight codes to f32 on AVX2, or in two SSE4.1 halves on AVX without it.
    #[inline]
    #[target_feature(enable = "avx2")]
    fn widen_avx2(v: &[i8; 8]) -> __m256 {
        _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(s8x8(v)))
    }
    #[inline]
    #[target_feature(enable = "avx")]
    fn widen_avx(v: &[i8; 8]) -> __m256 {
        let v = s8x8(v);
        _mm256_cvtepi32_ps(_mm256_set_m128i(_mm_cvtepi8_epi32(_mm_srli_si128::<4>(v)), _mm_cvtepi8_epi32(v)))
    }

    /// `q8p_avx512` on ymm: every NR = 16 columns as two halves of 8.
    macro_rules! q8p256 {
        ($name:ident, $feat:literal, $widen:ident) => {
            #[target_feature(enable = $feat)]
            #[allow(clippy::too_many_arguments)]
            pub fn $name<const R: usize, const P: usize>(a: &[f32], k: usize, q: &[i8], sc: &[f32], init: &[f32], o: &mut [f32], stride: usize) {
                let a = Table::<f32, 1>::new(a, R, k, k, 1).rows::<R>(0, k, 1);
                let q = Table::<i8, 8>::new(q, P, k * NR, k, 2).rows::<P>(0, k, 2);
                let mut out = TableMut::<f32, 8>::new(o, R, stride, 2 * P);
                let mut out = out.rows::<R>(0);
                let (sc, init) = (&sc.as_chunks::<8>().0[..2 * P], &init.as_chunks::<8>().0[..2 * P]);
                let mut acc = [[[_mm256_setzero_ps(); 2]; P]; R];
                for p in 0..k {
                    let (a, q) = (a.group(p), q.group(p));
                    let mut b = [[_mm256_setzero_ps(); 2]; P];
                    for j in 0..P {
                        b[j] = [$widen(q.at(j, 0)), $widen(q.at(j, 1))];
                    }
                    for r in 0..R {
                        let x = _mm256_set1_ps(a.at(r, 0)[0]);
                        for j in 0..P {
                            for h in 0..2 {
                                acc[r][j][h] = _mm256_add_ps(acc[r][j][h], _mm256_mul_ps(x, b[j][h]));
                            }
                        }
                    }
                }
                for r in 0..R {
                    for j in 0..P {
                        for h in 0..2 {
                            let i = 2 * j + h;
                            put_f32x8(out.at(r, i), _mm256_add_ps(f32x8(&init[i]), _mm256_mul_ps(acc[r][j][h], f32x8(&sc[i]))));
                        }
                    }
                }
            }
        };
    }
    q8p256!(q8p_avx2, "avx2,fma", widen_avx2);
    q8p256!(q8p_avx, "avx", widen_avx);

    /// `int512` for two panels (jp, jp + 1) at once: 16 outputs per zmm, the activation broadcasts and the group ends
    /// shared. The same integer sums and float steps per output: the same bits.
    #[inline]
    #[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx512vnni,avx2,fma")]
    fn int512x2<const R: usize, const KS: usize>(p: &Product<KS>, r0: usize, jp: usize, init: &[f32; 16], mut out: RowsMut<f32, R, 16>) {
        let (a, sa, sum) = p.rows::<R>(r0);
        let ((wa, swa), (wb, swb)) = (p.q.panel(jp), p.q.panel(jp + 1));
        let (m0f, m88, m80) = (_mm512_set1_epi8(0x0f), _mm512_set1_epi8(0x88u8 as i8), _mm512_set1_epi8(0x80u8 as i8));
        // the low and high 32-bit lane of every 64-bit lane, panel a then panel b
        let ev = _mm512_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30);
        let od = _mm512_setr_epi32(1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31);
        let mut f = [_mm512_setzero_ps(); R];
        for c in 0..p.q.ng {
            let mut acc = [[_mm512_setzero_si512(); 2]; R];
            // one or two rows: the blocks alternate between two sets of sums, so the vpdpbusd are not one chain
            // (integer sums: exact in any order)
            let mut acc2 = [[_mm512_setzero_si512(); 2]; R];
            let (ag, wa, wb) = (a.group(c), wa.group(c), wb.group(c));
            macro_rules! blk {
                ($b:expr, $acc:ident) => {{
                    let (b, acc) = ($b, &mut $acc);
                    let a8 = |r: usize, h: usize| _mm512_set1_epi64(eight(ag.at(r, b), h));
                    let v = [u8x64(wa.at(0, b)), u8x64(wb.at(0, b))];
                    if KS == INT4 {
                        let v = v.map(|v| _mm512_xor_si512(v, m88));
                        let lo = v.map(|v| _mm512_and_si512(v, m0f));
                        let hi = v.map(|v| _mm512_and_si512(_mm512_srli_epi16::<4>(v), m0f));
                        for r in 0..R {
                            let (x, y) = (a8(r, 0), a8(r, 1));
                            for p in 0..2 {
                                acc[r][p] = _mm512_dpbusd_epi32(acc[r][p], lo[p], x);
                                acc[r][p] = _mm512_dpbusd_epi32(acc[r][p], hi[p], y);
                            }
                        }
                    } else {
                        let u = v.map(|v| _mm512_xor_si512(v, m80));
                        for r in 0..R {
                            let x = a8(r, 0);
                            for p in 0..2 {
                                acc[r][p] = _mm512_dpbusd_epi32(acc[r][p], u[p], x);
                            }
                        }
                    }
                }};
            }
            let nb = p.q.nb;
            if R <= 2 {
                let mut b = 0;
                while b + 2 <= nb {
                    blk!(b, acc);
                    blk!(b + 1, acc2);
                    b += 2;
                }
                if b < nb {
                    blk!(b, acc);
                }
                for r in 0..R {
                    for p in 0..2 {
                        acc[r][p] = _mm512_add_epi32(acc[r][p], acc2[r][p]);
                    }
                }
            } else {
                for b in 0..nb {
                    blk!(b, acc);
                }
            }
            let sw16 = _mm512_insertf32x8::<1>(_mm512_castps256_ps512(f32x8(swa.group(c).at(0, 0))), f32x8(swb.group(c).at(0, 0)));
            let (sa, sum) = (sa.group(c), sum.group(c));
            for r in 0..R {
                let (x, y) = (acc[r][0], acc[r][1]);
                let d = _mm512_add_epi32(_mm512_permutex2var_epi32(x, ev, y), _mm512_permutex2var_epi32(x, od, y));
                let d = _mm512_sub_epi32(d, _mm512_set1_epi32(offset(KS) * sum.at(r, 0)[0]));
                let d = if KS == INT4 { _mm512_slli_epi32::<4>(d) } else { d };
                f[r] = _mm512_add_ps(f[r], _mm512_mul_ps(_mm512_cvtepi32_ps(d), _mm512_mul_ps(_mm512_set1_ps(sa.at(r, 0)[0]), sw16)));
            }
        }
        let b = f32x16(init);
        for r in 0..R {
            put_f32x16(out.at(r, 0), _mm512_add_ps(f[r], b));
        }
    }

    /// Group end: f + (d - off) (x 16 for int4) as f32 x (sa x sw).
    #[inline]
    #[target_feature(enable = "avx2")]
    fn step<const KS: usize>(f: __m256, d: __m256i, off: i32, sa: f32, sw8: __m256) -> __m256 {
        let d = _mm256_sub_epi32(d, _mm256_set1_epi32(off));
        let d = if KS == INT4 { _mm256_slli_epi32::<4>(d) } else { d };
        _mm256_add_ps(f, _mm256_mul_ps(_mm256_cvtepi32_ps(d), _mm256_mul_ps(_mm256_set1_ps(sa), sw8)))
    }

    /// The two ymm of lane pairs of a row added: outputs 0..8 in order.
    #[inline]
    #[target_feature(enable = "avx2")]
    fn pairs256(acc: [__m256i; 2]) -> __m256i {
        // [o0 o1 o4 o5 | o2 o3 o6 o7], then the 64-bit lanes in order
        _mm256_permute4x64_epi64::<0b11_01_10_00>(_mm256_hadd_epi32(acc[0], acc[1]))
    }

    /// R rows x one panel on AVX-VNNI (`vpdpbusd`): per row two ymm (outputs 0..4, 4..8) of lane pairs.
    #[inline]
    #[target_feature(enable = "avxvnni,avx2,fma")]
    fn int256_vnni<const R: usize, const KS: usize>(p: &Product<KS>, r0: usize, jp: usize, init: &[f32; 8], mut out: RowsMut<f32, R, 8>) {
        let ((a, sa, sum), (w, sw)) = (p.rows::<R>(r0), p.q.panel(jp));
        let (m0f, m88, m80) = (_mm256_set1_epi8(0x0f), _mm256_set1_epi8(0x88u8 as i8), _mm256_set1_epi8(0x80u8 as i8));
        let mut f = [_mm256_setzero_ps(); R];
        for c in 0..p.q.ng {
            let mut acc = [[_mm256_setzero_si256(); 2]; R];
            let (ag, wg) = (a.group(c), w.group(c));
            for b in 0..p.q.nb {
                let a8 = |r: usize, h: usize| _mm256_set1_epi64x(eight(ag.at(r, b), h));
                for h in 0..2 {
                    let v = u8x32(array(&wg.at(0, b)[32 * h..]));
                    if KS == INT4 {
                        let lo = _mm256_and_si256(_mm256_xor_si256(v, m88), m0f);
                        let hi = _mm256_and_si256(_mm256_srli_epi16::<4>(_mm256_xor_si256(v, m88)), m0f);
                        for r in 0..R {
                            acc[r][h] = _mm256_dpbusd_avx_epi32(acc[r][h], lo, a8(r, 0));
                            acc[r][h] = _mm256_dpbusd_avx_epi32(acc[r][h], hi, a8(r, 1));
                        }
                    } else {
                        let u = _mm256_xor_si256(v, m80);
                        for r in 0..R {
                            acc[r][h] = _mm256_dpbusd_avx_epi32(acc[r][h], u, a8(r, 0));
                        }
                    }
                }
            }
            let sw8 = f32x8(sw.group(c).at(0, 0));
            let (sa, sum) = (sa.group(c), sum.group(c));
            for r in 0..R {
                f[r] = step::<KS>(f[r], pairs256(acc[r]), offset(KS) * sum.at(r, 0)[0], sa.at(r, 0)[0], sw8);
            }
        }
        let b = f32x8(init);
        for r in 0..R {
            put_f32x8(out.at(r, 0), _mm256_add_ps(f[r], b));
        }
    }

    /// `int256_vnni` on plain AVX2: `vpmaddubsw` + `vpmaddwd`, exact while the pairs of products fit int16. int4: up to
    /// 4 blocks of them in int16 (8 x 2 x 15 x 127 < 2^15). int8: weight + 128 times a would overflow it, so |w| x (a
    /// with w's sign) instead (pairs <= 2 x 128 x 127 < 2^15).
    #[inline]
    #[target_feature(enable = "avx2,fma")]
    fn int256<const R: usize, const KS: usize>(p: &Product<KS>, r0: usize, jp: usize, init: &[f32; 8], mut out: RowsMut<f32, R, 8>) {
        let ((a, sa, sum), (w, sw)) = (p.rows::<R>(r0), p.q.panel(jp));
        let (m0f, m88, ones) = (_mm256_set1_epi8(0x0f), _mm256_set1_epi8(0x88u8 as i8), _mm256_set1_epi16(1));
        let mut f = [_mm256_setzero_ps(); R];
        let nb = p.q.nb;
        for c in 0..p.q.ng {
            let mut acc = [[_mm256_setzero_si256(); 2]; R];
            let (ag, wg) = (a.group(c), w.group(c));
            // int4: blocks b0..b1 (up to 4) in int16 sums
            macro_rules! sums16 {
                ($b0:expr, $b1:expr) => {{
                    let mut s16 = [[_mm256_setzero_si256(); 2]; R];
                    for b in $b0..$b1 {
                        for h in 0..2 {
                            let v = u8x32(array(&wg.at(0, b)[32 * h..]));
                            let lo = _mm256_and_si256(_mm256_xor_si256(v, m88), m0f);
                            let hi = _mm256_and_si256(_mm256_srli_epi16::<4>(_mm256_xor_si256(v, m88)), m0f);
                            for r in 0..R {
                                let x = _mm256_set1_epi64x(eight(ag.at(r, b), 0));
                                let y = _mm256_set1_epi64x(eight(ag.at(r, b), 1));
                                s16[r][h] = _mm256_add_epi16(s16[r][h], _mm256_add_epi16(_mm256_maddubs_epi16(lo, x), _mm256_maddubs_epi16(hi, y)));
                            }
                        }
                    }
                    s16
                }};
            }
            if KS == INT4 && nb <= 4 {
                // the whole group: no int32 accumulator alive across blocks (16 ymm registers)
                let s16 = sums16!(0, nb);
                for r in 0..R {
                    for h in 0..2 {
                        acc[r][h] = _mm256_madd_epi16(s16[r][h], ones);
                    }
                }
            } else if KS == INT4 {
                for b in (0..nb).step_by(4) {
                    let s16 = sums16!(b, (b + 4).min(nb));
                    for r in 0..R {
                        for h in 0..2 {
                            acc[r][h] = _mm256_add_epi32(acc[r][h], _mm256_madd_epi16(s16[r][h], ones));
                        }
                    }
                }
            } else {
                for b in 0..nb {
                    for h in 0..2 {
                        let v = u8x32(array(&wg.at(0, b)[32 * h..]));
                        let va = _mm256_abs_epi8(v);
                        for r in 0..R {
                            let x = _mm256_sign_epi8(_mm256_set1_epi64x(eight(ag.at(r, b), 0)), v);
                            acc[r][h] = _mm256_add_epi32(acc[r][h], _mm256_madd_epi16(_mm256_maddubs_epi16(va, x), ones));
                        }
                    }
                }
            }
            let sw8 = f32x8(sw.group(c).at(0, 0));
            let (sa, sum) = (sa.group(c), sum.group(c));
            for r in 0..R {
                // int8 works on the codes themselves: no offset
                let off = if KS == INT4 { offset(KS) * sum.at(r, 0)[0] } else { 0 };
                f[r] = step::<KS>(f[r], pairs256(acc[r]), off, sa.at(r, 0)[0], sw8);
            }
        }
        let b = f32x8(init);
        for r in 0..R {
            put_f32x8(out.at(r, 0), _mm256_add_ps(f[r], b));
        }
    }

    /// The int32 lane pairs of one output pair (the 16-byte quarter `pair` of each block of a group) for the R rows of
    /// codes `a`: `int256`'s integer steps on xmm.
    #[inline]
    #[target_feature(enable = "avx")]
    fn pair128<const R: usize, const KS: usize>(a: &Group<i8, R, KS>, w: &Group<u8, 1, 64>, pair: usize, nb: usize) -> [__m128i; R] {
        let (m0f, m88, ones) = (_mm_set1_epi8(0x0f), _mm_set1_epi8(0x88u8 as i8), _mm_set1_epi16(1));
        // a row's 8 codes in both 64-bit lanes
        let a8 = |r: usize, b: usize, h: usize| _mm_set1_epi64x(eight(a.at(r, b), h));
        let weights = |b: usize| u8x16(array(&w.at(0, b)[16 * pair..]));
        let mut acc = [_mm_setzero_si128(); R];
        if KS == INT4 {
            // `vpmaddubsw` sums kept in int16 over up to 4 blocks, as `int256`
            let mut b0 = 0;
            while b0 < nb {
                let b1 = (b0 + 4).min(nb);
                let mut s16 = [_mm_setzero_si128(); R];
                for b in b0..b1 {
                    let v = _mm_xor_si128(weights(b), m88);
                    let (lo, hi) = (_mm_and_si128(v, m0f), _mm_and_si128(_mm_srli_epi16::<4>(v), m0f));
                    for r in 0..R {
                        let p = _mm_add_epi16(_mm_maddubs_epi16(lo, a8(r, b, 0)), _mm_maddubs_epi16(hi, a8(r, b, 1)));
                        s16[r] = _mm_add_epi16(s16[r], p);
                    }
                }
                for r in 0..R {
                    acc[r] = _mm_add_epi32(acc[r], _mm_madd_epi16(s16[r], ones));
                }
                b0 = b1;
            }
        } else {
            for b in 0..nb {
                // |w| x (a with w's sign), as `int256`
                let v = weights(b);
                let va = _mm_abs_epi8(v);
                for r in 0..R {
                    acc[r] = _mm_add_epi32(acc[r], _mm_madd_epi16(_mm_maddubs_epi16(va, _mm_sign_epi8(a8(r, b, 0), v)), ones));
                }
            }
        }
        acc
    }

    /// `int256` on xmm, for AVX without AVX2: a 16-byte quarter of a block is one output pair, so per row and half of
    /// the panel (outputs 0..4, 4..8) the integer sums of its two pairs, then one float step.
    #[inline]
    #[target_feature(enable = "avx")]
    fn int128<const R: usize, const KS: usize>(p: &Product<KS>, r0: usize, jp: usize, init: &[f32; 8], mut out: RowsMut<f32, R, 8>) {
        let ((a, sa, sum), (w, sw)) = (p.rows::<R>(r0), p.q.panel(jp));
        let mut f = [[_mm_setzero_ps(); 2]; R];
        for c in 0..p.q.ng {
            let (a, w, sw, sa, sum) = (a.group(c), w.group(c), sw.group(c), sa.group(c), sum.group(c));
            for half in 0..2 {
                let acc = [pair128::<R, KS>(&a, &w, 2 * half, p.q.nb), pair128::<R, KS>(&a, &w, 2 * half + 1, p.q.nb)];
                let sw4 = f32x4(array(&sw.at(0, 0)[4 * half..]));
                for r in 0..R {
                    // lane pairs added: outputs 4 half .. 4 half + 4 in order
                    let d = _mm_hadd_epi32(acc[0][r], acc[1][r]);
                    // `step`; int8 works on the codes themselves: no offset
                    let d = if KS == INT4 { _mm_slli_epi32::<4>(_mm_sub_epi32(d, _mm_set1_epi32(offset(KS) * sum.at(r, 0)[0]))) } else { d };
                    let s = _mm_mul_ps(_mm_set1_ps(sa.at(r, 0)[0]), sw4);
                    f[r][half] = _mm_add_ps(f[r][half], _mm_mul_ps(_mm_cvtepi32_ps(d), s));
                }
            }
        }
        let b = [f32x4(array(&init[..4])), f32x4(array(&init[4..]))];
        for r in 0..R {
            let out = out.at(r, 0);
            for half in 0..2 {
                put_f32x4(array_mut(&mut out[4 * half..]), _mm_add_ps(f[r][half], b[half]));
            }
        }
    }

    /// The panels of `int` from column `c0` on, W outputs at a time while more than W - 8 are left (W: 8, or 16 for
    /// two panels at once), up to MR rows per call; fewer than W go through `part`. Returns the first column left.
    macro_rules! panels {
        ($name:ident, $feat:literal, $kern:ident, $w:literal, $mr:literal) => {
            #[target_feature(enable = $feat)]
            #[allow(clippy::too_many_arguments)]
            fn $name<const KS: usize>(q: &Quant, act: &ActX, init: &[f32], jp0: usize, mut c0: usize, cols: usize, o: &mut [f32], stride: usize) -> usize {
                let (p, m) = (Product::<KS>::new(q, act), act.rows());
                let mut part = [0f32; $w * 8];
                while c0 + $w - 8 < cols {
                    let (jp, c) = (jp0 + c0 / 8, (cols - c0).min($w));
                    let init = array(&init[jp * 8..]);
                    for i in (0..m).step_by($mr) {
                        let rows = (m - i).min($mr);
                        let o = &mut o[i * stride + c0..];
                        let (to, step) = if c == $w { (&mut *o, stride) } else { (&mut part[..], $w) };
                        by_rows!(rows, |ROWS| $kern::<ROWS, KS>(&p, i, jp, init, TableMut::new(to, ROWS, step, 1).rows(0)));
                        if c < $w {
                            for (r, part) in part.chunks_exact($w).take(rows).enumerate() {
                                o[r * stride..][..c].copy_from_slice(&part[..c]);
                            }
                        }
                    }
                    c0 += $w;
                }
                c0
            }
        };
    }
    panels!(panels512, "avx512f,avx512bw,avx512dq,avx512vl,avx512vnni,avx2,fma", int512, 8, 8);
    panels!(panels512x2, "avx512f,avx512bw,avx512dq,avx512vl,avx512vnni,avx2,fma", int512x2, 16, 6);
    panels!(panels256_vnni, "avxvnni,avx2,fma", int256_vnni, 8, 4);
    panels!(panels256, "avx2,fma", int256, 8, 4);
    panels!(panels128, "avx", int128, 8, 4);

    /// Panels jp0..jp1 of q times all rows of `act` into o (row r at r * stride, panel jp at (jp - jp0) * 8, the first
    /// `cols` columns), + init (bias per output).
    #[allow(clippy::too_many_arguments)]
    pub fn int(kern: IntX86, q: &Quant, act: &ActX, init: &[f32], jp0: usize, jp1: usize, cols: usize, o: &mut [f32], stride: usize) {
        assert!(kern.here(), "an integer kernel for another CPU");
        assert!(cols <= (jp1 - jp0) * 8);
        if q.int4 { run::<INT4>(kern, q, act, init, jp0, cols, o, stride) } else { run::<INT8>(kern, q, act, init, jp0, cols, o, stride) }

        #[allow(clippy::too_many_arguments)]
        fn run<const KS: usize>(kern: IntX86, q: &Quant, act: &ActX, init: &[f32], jp0: usize, cols: usize, o: &mut [f32], stride: usize) {
            match kern {
                IntX86::Avx512Vnni => {
                    // SAFETY: this CPU has the kernel's features (`int`).
                    let c0 = unsafe { panels512x2::<KS>(q, act, init, jp0, 0, cols, o, stride) };
                    // SAFETY: as above.
                    unsafe { panels512::<KS>(q, act, init, jp0, c0, cols, o, stride) };
                }
                // SAFETY: as above.
                IntX86::AvxVnni => _ = unsafe { panels256_vnni::<KS>(q, act, init, jp0, 0, cols, o, stride) },
                // SAFETY: as above.
                IntX86::Avx2 => _ = unsafe { panels256::<KS>(q, act, init, jp0, 0, cols, o, stride) },
                // SAFETY: as above.
                IntX86::Avx => _ = unsafe { panels128::<KS>(q, act, init, jp0, 0, cols, o, stride) },
            }
        }
    }

    /// `super::widen8` on AVX2: every 64-byte block (8 outputs x 8 bytes, in pairs) transposed in registers to 8
    /// vectors of one byte of each output, widened to f32 and scaled (the same product: the same bits).
    #[target_feature(enable = "avx2,fma")]
    pub fn widen8(int4: bool, w: &[u8], s: &[f32], k: usize, g: usize, out: &mut [f32], c0: usize) {
        if int4 { run::<INT4>(w, s, k, g, out, c0) } else { run::<INT8>(w, s, k, g, out, c0) }

        #[target_feature(enable = "avx2,fma")]
        fn run<const KS: usize>(w: &[u8], s: &[f32], k: usize, g: usize, out: &mut [f32], c0: usize) {
            assert!(g % KS == 0 && k % g == 0 && c0 + 8 <= NR);
            let (w, out) = (w[..k / KS * 64].as_chunks::<64>().0, out[..k * NR].as_chunks_mut::<NR>().0.as_chunks_mut::<KS>().0);
            for ((w, out), s) in w.chunks_exact(g / KS).zip(out.chunks_exact_mut(g / KS)).zip(s[..k / g * 8].as_chunks::<8>().0) {
                let sc = f32x8(s);
                for (w, out) in w.iter().zip(out) {
                    let t = transpose(w);
                    for i in 0..8 {
                        let v = if i % 2 == 0 { t[i / 2] } else { _mm_unpackhi_epi64(t[i / 2], t[i / 2]) };
                        for h in 0..KS / 8 {
                            let v = if KS == INT4 { nibbles(v, h) } else { v };
                            put_f32x8(array_mut(&mut out[8 * h + i][c0..]), _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(v)), sc));
                        }
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rnd(seed: &mut u64) -> f32 {
        *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((*seed >> 33) as f32 / (1u64 << 31) as f32) * 2.0 - 1.0
    }

    /// Too many products for the interpreter (Miri, which can run the AVX-512 kernels that this machine lacks).
    #[cfg(all(target_arch = "x86_64", feature = "std"))]
    fn long(products: usize) -> bool {
        cfg!(miri) && products > 30_000
    }

    /// Whether the pair layout's products run on kernels that fuse each multiply-add, as the other layouts' do: with
    /// TINYASR_KERNEL=f32 or scalar they round differently, and are not the same bits.
    #[cfg(target_arch = "aarch64")]
    fn fused() -> bool {
        matches!(path(), Path::Neon | Path::Dot | Path::Mmla)
    }

    /// Every integer kernel this CPU has agrees with the f32 product of the dequantized weights (within int8
    /// activation rounding) and with the portable one (to float rounding).
    #[test]
    fn quant_kernels() {
        let mut seed = 1;
        for &(m, n, k, g, int4) in &[(1, 8, 64, 64, true), (5, 19, 128, 64, true), (33, 40, 512, 64, true), (3, 13, 512, 512, false), (36, 24, 96, 32, false), (2, 7, 32, 16, true)] {
            let codes: Vec<i8> = (0..n * k).map(|_| (rnd(&mut seed) * if int4 { 8.0 } else { 127.0 }).floor().clamp(if int4 { -8.0 } else { -127.0 }, if int4 { 7.0 } else { 127.0 }) as i8).collect();
            let scales: Vec<f32> = (0..n * k / g).map(|_| 0.01 + rnd(&mut seed).abs() * 0.05).collect();
            let q = Quant::with_layout(n, k, g, int4, Lay::Pair, |j, p| codes[j * k + p], |j, c| scales[j * (k / g) + c]);
            let a: Vec<f32> = (0..m * k).map(|_| rnd(&mut seed)).collect();
            let bias: Vec<f32> = (0..n).map(|_| rnd(&mut seed)).collect();
            let dense: Vec<f32> = (0..n * k).map(|i| codes[i] as f32 * scales[(i / k) * (k / g) + (i % k) / g]).collect();
            let want_f32 = gemm(&a, m, &Packed::from_rows(&dense, n, k), Some(&bias));
            // the exact product with the activations quantized as the kernels do
            let mut want = vec![0f32; m * n];
            for r in 0..m {
                for j in 0..n {
                    let mut f = bias[j] as f64;
                    for c in 0..k / g {
                        let x = &a[r * k + c * g..r * k + (c + 1) * g];
                        let max = x.iter().fold(0f32, |m, v| m.max(v.abs()));
                        let inv = if max > 0.0 { 127.0 / max } else { 0.0 };
                        let d: i64 = (0..g).map(|p| (x[p] * inv).round() as i64 * codes[j * k + c * g + p] as i64).sum();
                        f += d as f64 * (max / 127.0) as f64 * scales[j * (k / g) + c] as f64;
                    }
                    want[r * n + j] = f as f32;
                    // and that is close to the f32 product
                    assert!((want[r * n + j] - want_f32[r * n + j]).abs() < 0.05 * (k as f32).sqrt() * if int4 { 0.1 } else { 1.0 });
                }
            }
            #[cfg_attr(target_arch = "x86_64", allow(unused_mut))]
            let mut paths = vec![Path::Scalar];
            #[cfg(target_arch = "aarch64")]
            {
                paths.push(Path::Neon);
                if std::arch::is_aarch64_feature_detected!("i8mm") {
                    paths.push(Path::Mmla);
                }
            }
            #[cfg(all(target_arch = "arm", any(target_os = "android", target_os = "linux")))]
            paths.push(Path::Neon);
            let mut first: Option<Vec<f32>> = None;
            for &path in &paths {
                let act = pack_act(&a, m, k, g);
                let lanes = &MMLA_LANES;
                let mut got = vec![0f32; m * n];
                let pb = k * if int4 { 4 } else { 8 };
                let ng = k / g;
                for p in 0..m.div_ceil(2) {
                    for jp in 0..n.div_ceil(8) {
                        let mut t = [[[0f32; 4]; 4]; RPMAX];
                        tile(path, 1, int4, &act.q[p * 2 * k..], &act.s[p * ng * 4..], &q.w[jp * pb..], &q.s[jp * ng * 8..], k, g, &mut t);
                        for pp in 0..4 {
                            for (l, &(ri, oi)) in lanes.iter().enumerate() {
                                let (r, o) = (2 * p + ri, jp * 8 + 2 * pp + oi);
                                if r < m && o < n {
                                    got[r * n + o] = t[0][pp][l] + bias[o];
                                }
                            }
                        }
                    }
                }
                // the 2-row-pair kernels, through the driver
                let full = if path == super::path() { Some(q.gemm(&a, m, Some(&bias))) } else { None };
                for i in 0..m * n {
                    let tol = 1e-3 * (1.0 + want[i].abs());
                    assert!((got[i] - want[i]).abs() < tol, "{path:?} m{m} n{n} k{k} g{g} int4 {int4} [{i}]: {} vs {}", got[i], want[i]);
                    if let Some(f) = &full {
                        assert!((f[i] - got[i]).abs() < 1e-4 * (1.0 + got[i].abs()), "{path:?} driver [{i}]");
                    }
                    if let Some(f) = &first {
                        assert!((f[i] - got[i]).abs() < 1e-4 * (1.0 + got[i].abs()), "{path:?} vs scalar [{i}]: {} vs {}", got[i], f[i]);
                    }
                }
                first.get_or_insert(got);
            }
            // the `sdot` layout, through its driver (dotprod CPUs), and its f32 view
            let q4 = Quant::with_layout(n, k, g, int4, Lay::Dot4, |j, p| codes[j * k + p], |j, c| scales[j * (k / g) + c]);
            #[cfg(target_arch = "aarch64")]
            if std::arch::is_aarch64_feature_detected!("dotprod") {
                let got = q4.gemm4(&a, m, Some(&bias), false);
                let f = first.as_ref().unwrap();
                for i in 0..m * n {
                    assert!((got[i] - want[i]).abs() < 1e-3 * (1.0 + want[i].abs()), "sdot m{m} n{n} k{k} [{i}]: {} vs {}", got[i], want[i]);
                    assert!((got[i] - f[i]).abs() < 1e-4 * (1.0 + f[i].abs()), "sdot vs scalar [{i}]");
                }
            }
            let mut scratch4 = vec![0f32; k * NR];
            for jp in 0..n.div_ceil(NR) {
                let pnl = Panels::panel(&q4, jp, &mut scratch4).to_vec();
                for l in 0..NR.min(n - jp * NR) {
                    for p in 0..k {
                        assert_eq!(pnl[p * NR + l], dense[(jp * NR + l) * k + p]);
                    }
                }
            }
            // the f32 view of the packed weights is the dense matrix exactly
            let mut scratch = vec![0f32; k * NR];
            for jp in 0..n.div_ceil(NR) {
                let pnl = Panels::panel(&q, jp, &mut scratch).to_vec();
                for l in 0..NR.min(n - jp * NR) {
                    for p in 0..k {
                        assert_eq!(pnl[p * NR + l], dense[(jp * NR + l) * k + p]);
                    }
                }
            }
        }
    }

    /// The plain NEON int4 layout (`Col4`, `mla` by element into int16) gives the bits of the pair layout's kernels:
    /// every row-count tail of the kernel, a narrow last panel, groups longer than one int16 flush, and the codes and
    /// activations that fill the int16 accumulators most.
    #[cfg(target_arch = "aarch64")]
    #[test]
    fn neon_int4_columns_same_bits() {
        let mut seed = 7;
        for &(n, k, g) in &[(8, 64, 64), (19, 384, 64), (16, 256, 128), (9, 512, 512), (7, 32, 16)] {
            for extreme in [false, true] {
                let codes: Vec<i8> = (0..n * k).map(|_| if extreme { -8 } else { (rnd(&mut seed) * 8.0).floor().clamp(-8.0, 7.0) as i8 }).collect();
                let scales: Vec<f32> = (0..n * k / g).map(|_| 0.01 + rnd(&mut seed).abs() * 0.05).collect();
                let new = |lay| Quant::with_layout(n, k, g, true, lay, |j, p| codes[j * k + p], |j, c| scales[j * (k / g) + c]);
                let (pair, col) = (new(Lay::Pair), new(Lay::Col4));
                for j in 0..n {
                    for p in 0..k {
                        assert_eq!(col.at(j, p).0, pair.at(j, p).0, "layout ({j}, {p})");
                    }
                }
                for m in [1, 2, 3, 4, 7, 8, 13, 33] {
                    let a: Vec<f32> = (0..m * k).map(|i| if extreme { if i / k % 2 == 0 { 1.0 } else { -1.0 } } else { rnd(&mut seed) }).collect();
                    let bias: Vec<f32> = (0..n).map(|_| rnd(&mut seed)).collect();
                    let want = pair.gemm(&a, m, Some(&bias));
                    let got = col.gemm4(&a, m, Some(&bias), false);
                    for i in 0..m * n {
                        // (the f32 path does not quantize the activations: nothing to compare)
                        let same = if fused() { got[i].to_bits() == want[i].to_bits() } else { path() == Path::F32 || (got[i] - want[i]).abs() <= 1e-5 * (1.0 + want[i].abs()) };
                        assert!(same, "n{n} k{k} g{g} m{m} extreme {extreme} [{i}]: {} vs {}", got[i], want[i]);
                    }
                }
            }
        }
    }

    /// The x86-64 integer kernels give the bits of the portable integer product (`tile_scalar`).
    #[cfg(all(target_arch = "x86_64", feature = "std"))]
    #[test]
    fn x86_int_same_bits() {
        if x86() < X86::Avx {
            return;
        }
        let mut kerns = vec![IntX86::Avx];
        if x86() >= X86::Avx2 {
            kerns.push(IntX86::Avx2);
            if std::arch::is_x86_feature_detected!("avxvnni") {
                kerns.push(IntX86::AvxVnni);
            }
        }
        if x86() >= X86::Avx512 && std::arch::is_x86_feature_detected!("avx512vnni") {
            kerns.push(IntX86::Avx512Vnni);
        }
        let mut seed = 13;
        for &(m, n, k, g, int4) in &[(1, 8, 64, 64, true), (5, 19, 128, 64, true), (33, 40, 512, 64, true), (3, 13, 512, 512, false), (36, 24, 96, 32, false), (2, 7, 32, 16, true), (17, 70, 1152, 1152, true), (9, 16, 64, 32, false), (1, 32, 512, 512, false), (2, 24, 1024, 64, true), (1, 40, 96, 32, false), (2, 16, 48, 48, true), (3, 9, 160, 80, true), (7, 21, 192, 96, true), (2, 11, 64, 32, false)] {
            if long(m * n * k) {
                continue;
            }
            let codes: Vec<i8> = (0..n * k).map(|_| (rnd(&mut seed) * if int4 { 8.0 } else { 128.0 }).floor().clamp(if int4 { -8.0 } else { -128.0 }, if int4 { 7.0 } else { 127.0 }) as i8).collect();
            let scales: Vec<f32> = (0..n * k / g).map(|_| 0.01 + rnd(&mut seed).abs() * 0.05).collect();
            let q = Quant::new(n, k, g, int4, |j, p| codes[j * k + p], |j, c| scales[j * (k / g) + c]);
            let a: Vec<f32> = (0..m * k).map(|i| if i % 97 == 3 { 0.0 } else { rnd(&mut seed) * 3.0 }).collect();
            let bias: Vec<f32> = (0..n).map(|_| rnd(&mut seed)).collect();
            // the portable product, kernel call by kernel call
            let act = pack_act(&a, m, k, g);
            let (pb, ng) = (q.panel_bytes(), k / g);
            let mut want = vec![0f32; m * n];
            for p in 0..m.div_ceil(2) {
                for jp in 0..n.div_ceil(8) {
                    let mut t = [[[0f32; 4]; 4]; RPMAX];
                    tile_scalar(1, int4, &act.q[p * 2 * k..], &act.s[p * ng * 4..], &q.w[jp * pb..], &q.s[jp * ng * 8..], k, g, &mut t);
                    for pp in 0..4 {
                        for (l, &(ri, oi)) in MMLA_LANES.iter().enumerate() {
                            let (r, o) = (2 * p + ri, jp * 8 + 2 * pp + oi);
                            if r < m && o < n {
                                want[r * n + o] = t[0][pp][l] + bias[o];
                            }
                        }
                    }
                }
            }
            let ax = ActX::new(&a, m, k, g);
            let np = n.div_ceil(8);
            let mut init = vec![0f32; np * 8];
            init[..n].copy_from_slice(&bias);
            for &kern in &kerns {
                let mut got = vec![0f32; m * n];
                x86::int(kern, &q, &ax, &init, 0, np, n, &mut got, n);
                for i in 0..m * n {
                    assert_eq!(got[i].to_bits(), want[i].to_bits(), "{kern:?} m{m} n{n} k{k} g{g} int4 {int4} [{i}]: {} vs {}", got[i], want[i]);
                }
            }
        }
    }

    /// x86-64 activation codes are `quant8`'s, ties (half away from zero) and signed zeros included.
    #[cfg(target_arch = "x86_64")]
    #[test]
    #[allow(unsafe_code)]
    fn x86_act_codes() {
        let mut seed = 21;
        // max 127: inv 1, so v * inv is v exactly
        let mut a: Vec<f32> = vec![127.0, -0.0, 0.5, -0.5, 1.5, -1.5, 2.5, -2.5, 126.5, -126.5, 0.49999997, -0.49999997, 3.0, -127.0, 0.0, 64.5];
        a.extend((0..48).map(|_| rnd(&mut seed) * 127.0));
        let ax = ActX::new(&a, 1, 64, 16);
        for c in 0..4 {
            let x = &a[c * 16..(c + 1) * 16];
            let max = absmax(x);
            let inv = if max > 0.0 { 127.0 / max } else { 0.0 };
            let mut want = [0i8; 16];
            quant8(&x[..8], inv, &mut want[..8]);
            quant8(&x[8..], inv, &mut want[8..]);
            assert_eq!(&ax.q[c * 16..(c + 1) * 16], &want, "group {c}");
            assert_eq!(ax.sum[c], want.iter().map(|&v| v as i32).sum::<i32>());
        }
        // both x86 routines against `quant8` per group: codes, sums, scales
        for &(m, k, g) in &[(1, 64, 16), (3, 384, 64), (5, 512, 512), (2, 96, 32), (4, 1152, 1152)] {
            let a: Vec<f32> = (0..m * k).map(|i| if i % 37 == 5 { 0.0 } else if i % 41 == 7 { -0.0 } else { rnd(&mut seed) * if i % 3 == 0 { 0.01 } else { 4.0 } }).collect();
            let ng = k / g;
            for lvl in [X86::Avx, X86::Avx512] {
                if x86() < lvl {
                    continue;
                }
                let (mut q, mut s, mut sum) = (vec![0i8; m * k], vec![0f32; m * ng], vec![0i32; m * ng]);
                if lvl == X86::Avx512 {
                    // SAFETY: the CPU has the level (checked above).
                    unsafe { x86::act_avx512(&a, m, k, g, &mut q, &mut s, &mut sum) }
                } else {
                    // SAFETY: as above.
                    unsafe { x86::act_avx(&a, m, k, g, &mut q, &mut s, &mut sum) }
                }
                for i in 0..m * ng {
                    let x = &a[i * g..(i + 1) * g];
                    let max = absmax(x);
                    let inv = if max > 0.0 { 127.0 / max } else { 0.0 };
                    let mut want = vec![0i8; g];
                    for (o, x) in want.chunks_exact_mut(8).zip(x.chunks_exact(8)) {
                        quant8(x, inv, o);
                    }
                    assert_eq!(&q[i * g..(i + 1) * g], &want[..], "{lvl:?} m{m} k{k} g{g} group {i}");
                    assert_eq!(sum[i], want.iter().map(|&v| v as i32).sum::<i32>());
                    assert_eq!(s[i].to_bits(), (max / 127.0).to_bits());
                }
            }
        }
    }

    /// `exp` gives the bits of its plain form (floor, then a float -> int cast) over the whole range.
    #[test]
    #[allow(clippy::approx_constant)] // the polynomial's coefficients, as in `exp`
    fn exp_same_bits() {
        let plain = |x: f32| {
            let t = (x * core::f32::consts::LOG2_E).clamp(-126.0, 126.0);
            let i = t.floor();
            let f = t - i;
            let p = 1.0 + f * (0.693_147_2 + f * (0.240_226_5 + f * (0.055_504_11 + f * (0.009_618_129 + f * 0.001_333_355))));
            f32::from_bits(((i as i32 + 127) as u32) << 23) * p
        };
        let mut seed = 9;
        let special = [0.0, -0.0, 1.0, -1.0, 87.0, -87.0, 88.7, -88.0, 1e30, -1e30, f32::MAX, f32::MIN, f32::MIN_POSITIVE, -f32::MIN_POSITIVE, 1e-40, f32::INFINITY, f32::NEG_INFINITY];
        let xs = special.into_iter().chain((0..2_000_000).map(|i| if i % 2 == 0 { rnd(&mut seed) * 100.0 } else { f32::from_bits((i as u32).wrapping_mul(2_654_435_761)) }));
        for x in xs {
            if x.is_nan() {
                continue;
            }
            assert_eq!(exp(x).to_bits(), plain(x).to_bits(), "{x}");
        }
    }

    /// The matrix unit's products are the `sdot` kernel's to the bit (CPUs with SME2; elsewhere nothing to compare).
    #[cfg(all(target_arch = "aarch64", target_vendor = "apple", feature = "std"))]
    #[test]
    fn sme_same_bits() {
        if !sme::supported() || path() != Path::Dot {
            eprintln!("sme_same_bits: no usable matrix unit, nothing compared");
            return;
        }
        let mut seed = 21;
        let mut shapes = vec![(1, 2048, 512, 512, false), (2, 2080, 512, 512, false), (8, 2080, 512, 512, false), (57, 384, 128, 128, false), (57, 128, 384, 384, false), (64, 768, 384, 64, true), (64, 1280, 384, 64, true), (244, 192, 2432, 2432, false), (893, 128, 288, 288, false)];
        // every remainder of rows (16-row blocks, 32-row passes), columns (panels of 8, blocks of 16 and 32) and groups
        for m in [1, 2, 3, 5, 15, 16, 17, 31, 32, 33, 47, 48, 49, 65] {
            for n in [1, 7, 8, 9, 16, 17, 24, 31, 32, 33, 40, 41, 56, 64, 65] {
                shapes.push((m, n, 64, 64, (m + n) % 2 == 0));
            }
        }
        for (i, g) in [16, 32, 48, 64, 96, 128].into_iter().enumerate() {
            shapes.push((19, 43, 3 * g, g, false));
            if g % 32 == 0 {
                shapes.push((19 + i, 43, 2 * g, g, true));
            }
        }
        // few rows (their own kernel): several groups per row
        for m in 1..=5 {
            for (k, g, int4) in [(64, 32, false), (192, 96, false), (384, 128, false), (384, 64, true), (512, 128, true), (512, 512, false)] {
                shapes.push((m, 3 + 13 * m, k, g, int4));
            }
        }
        let mut done = 0;
        for &(m, n, k, g, int4) in &shapes {
            let codes: Vec<i8> = (0..n * k).map(|_| if int4 { (rnd(&mut seed) * 8.0).floor().clamp(-8.0, 7.0) as i8 } else { (rnd(&mut seed) * 128.0).floor().clamp(-128.0, 127.0) as i8 }).collect();
            let scales: Vec<f32> = (0..n * k / g).map(|_| 0.001 + rnd(&mut seed).abs() * 0.05).collect();
            let q = Quant::with_layout(n, k, g, int4, Lay::Dot4, |j, p| codes[j * k + p], |j, c| scales[j * (k / g) + c]);
            let mut a: Vec<f32> = (0..m * k).map(|_| rnd(&mut seed)).collect();
            a[..g].fill(0.0); // a group of zeros
            let bias: Vec<f32> = (0..n).map(|_| rnd(&mut seed)).collect();
            for bias in [Some(&bias[..]), None] {
                for wide in [false, true] {
                    let run = || if wide { q.gemm_wide(&a, m, bias) } else { q.gemm(&a, m, bias) };
                    // (every size goes to the unit, then none does)
                    sme::TEST_MIN.set(Some(usize::MAX));
                    let want = run();
                    sme::TEST_MIN.set(Some(0));
                    let before = sme::products();
                    let got = run();
                    done += sme::products() - before;
                    for i in 0..m * n {
                        assert!(want[i].to_bits() == got[i].to_bits(), "m{m} n{n} k{k} g{g} int4 {int4} wide {wide} [{},{}]: {} vs {}", i / n, i % n, got[i], want[i]);
                    }
                }
            }
        }
        sme::TEST_MIN.set(None);
        assert_eq!(done, 4 * shapes.len(), "products on the matrix unit");
    }

    /// Every layout and kernel of the integer products against one plain reference: exact integer sums per group, then the
    /// same float steps, for all row counts of the micro-kernels (single and two-panel ones), panels cut short by n, and
    /// blocks of rows and of columns on several threads. The pair layout runs on this process's path (TINYASR_KERNEL).
    #[cfg(all(target_arch = "aarch64", feature = "std"))]
    #[test]
    fn integer_layouts_match_the_reference() {
        use crate::par::{Exec, Pool, enter};
        if path() == Path::F32 {
            return;
        }
        let ex = std::sync::Arc::new(Exec::Pool(Pool::new(3)));
        let mut seed = 17;
        let mut shapes = vec![(1, 2048, 64, 64), (2, 2050, 64, 32), (3, 2040, 64, 64), (66, 40, 64, 16)];
        for m in 1..=11 {
            for n in [1, 7, 8, 9, 15, 16, 17, 23, 24, 25, 32, 41] {
                shapes.extend([(m, n, 16, 16), (m, n, 96, 32), (m, n, 64, 64)]);
            }
        }
        for (m, n, k, g) in shapes {
            for (int4, wide) in [(false, false), (true, false), (false, true), (true, true)] {
                let m = if wide { 2 * m } else { m }; // rows of the product
                let ng = k / g;
                let codes: Vec<i8> = (0..n * k).map(|_| (rnd(&mut seed) * if int4 { 8.0 } else { 128.0 }).floor() as i8).collect();
                let scales: Vec<f32> = (0..n * ng).map(|_| 0.01 + rnd(&mut seed).abs() * 0.05).collect();
                let mut a: Vec<f32> = (0..m * k).map(|_| rnd(&mut seed)).collect();
                a[..g].fill(0.0); // a silent group
                let bias: Vec<f32> = (0..n).map(|_| rnd(&mut seed)).collect();
                let (q, sa) = if wide { pack_rows16(&a, m / 2, k, g) } else { pack_rows(&a, m, k, g) };
                let mut want = Vec::new();
                for r in 0..m {
                    for j in 0..n {
                        let mut v = 0f32;
                        for c in 0..ng {
                            let sum: i32 = (c * g..(c + 1) * g).map(|p| q[r * k + p] as i32 * codes[j * k + p] as i32).sum();
                            let (sum, sw) = if int4 { (16 * sum, scales[j * ng + c] / 16.0) } else { (sum, scales[j * ng + c]) };
                            v = (sum as f32).mul_add(sw * sa[r * ng + c], v);
                        }
                        want.push(v + bias[j]);
                    }
                }
                let mut lays = vec![Lay::Pair];
                if std::arch::is_aarch64_feature_detected!("dotprod") {
                    lays.push(Lay::Dot4);
                }
                if int4 {
                    lays.push(Lay::Col4);
                }
                for lay in lays {
                    let w = Quant::with_layout(n, k, g, int4, lay, |j, p| codes[j * k + p], |j, c| scales[j * ng + c]);
                    let run = || w.gemm_as(&a, m, Some(&bias), wide);
                    for got in [run(), enter(Some(&ex), run)] {
                        for (i, (g, w)) in got.iter().zip(&want).enumerate() {
                            // the pair layout rounds the scales of 16-bit activations in the other order
                            let same = if (wide || !fused()) && lay == Lay::Pair { (g - w).abs() <= 1e-5 * (1.0 + w.abs()) } else { g.to_bits() == w.to_bits() };
                            assert!(same, "{} m{m} n{n} k{k} g{ng} int4 {int4} wide {wide} [{},{}]: {g} vs {w}", lay.width(), i / n, i % n);
                        }
                    }
                }
            }
        }
    }

    /// The decoder's grouped convolution against its definition.
    #[test]
    fn grouped_conv_matches_the_definition() {
        let mut seed = 3;
        for (d, k1) in [(4, 1), (12, 2), (32, 5)] {
            let w: Vec<f32> = (0..d * k1 * 4).map(|_| rnd(&mut seed)).collect();
            let rows: Vec<f32> = (0..d * k1).map(|_| rnd(&mut seed)).collect();
            let mut got = vec![f32::NAN; d];
            dec_conv_g4(&w, &rows, d, k1, &mut got);
            for o in 0..d {
                let sum: f64 = (0..k1).flat_map(|k| (0..4).map(move |i| (k, i))).map(|(k, i)| w[(o / 4 * k1 + k) * 16 + i * 4 + o % 4] as f64 * rows[k * d + o / 4 * 4 + i] as f64).sum();
                assert!((got[o] as f64 - sum.max(0.0)).abs() < 1e-5, "d{d} k{k1} [{o}]: {} vs {sum}", got[o]);
            }
        }
    }

    /// Any number of threads gives the same bits (row blocks, column groups, the few-rows paths).
    #[cfg(feature = "std")]
    #[test]
    fn threads_same_bits() {
        use crate::par::{Exec, Pool, enter};
        let ex = std::sync::Arc::new(Exec::Pool(Pool::new(3)));
        let mut seed = 11;
        for &(m, n, k, g, int4) in &[(1, 2080, 512, 512, false), (4, 2048, 512, 512, false), (16, 1536, 512, 64, true), (300, 768, 256, 64, true), (77, 384, 128, 128, false)] {
            let codes: Vec<i8> = (0..n * k).map(|_| (rnd(&mut seed) * 7.9).floor() as i8).collect();
            let sc: Vec<f32> = (0..n * k / g).map(|_| 0.01 + rnd(&mut seed).abs() * 0.05).collect();
            let q = Quant::with_layout(n, k, g, int4, Lay::Pair, |j, p| codes[j * k + p], |j, c| sc[j * (k / g) + c]);
            let qf = QuantF::new_as(n, k, false, |j, p| codes[j * k + p], |j| sc[j * (k / g)]);
            if cfg!(target_arch = "aarch64") && path() != Path::F32 {
                let qw = QuantF::new_as(n, k, true, |j, p| codes[j * k + p], |j| sc[j * (k / g)]);
                assert!(qw.gemm(&a_w(m, k), m, None) == enter(Some(&ex), || qw.gemm(&a_w(m, k), m, None)), "wide m{m} n{n} k{k}");
            }
            let a: Vec<f32> = (0..m * k).map(|_| rnd(&mut seed)).collect();
            let bias: Vec<f32> = (0..n).map(|_| rnd(&mut seed)).collect();
            let one = (q.gemm(&a, m, Some(&bias)), qf.gemm(&a, m, Some(&bias)), gemm(&a, m, &Packed::from_rows(&qf_dense(&qf), n, k), None));
            let three = enter(Some(&ex), || (q.gemm(&a, m, Some(&bias)), qf.gemm(&a, m, Some(&bias)), gemm(&a, m, &Packed::from_rows(&qf_dense(&qf), n, k), None)));
            assert!(one == three, "m{m} n{n} k{k}");
            #[cfg(target_arch = "aarch64")]
            if std::arch::is_aarch64_feature_detected!("dotprod") {
                let q4 = Quant::with_layout(n, k, g, int4, Lay::Dot4, |j, p| codes[j * k + p], |j, c| sc[j * (k / g) + c]);
                let (one, three) = (q4.gemm4(&a, m, Some(&bias), false), enter(Some(&ex), || q4.gemm4(&a, m, Some(&bias), false)));
                assert!(one == three, "sdot m{m} n{n} k{k}");
                // and the same bits as the pair layout's integer kernels
                assert!(!fused() || one == q.gemm(&a, m, Some(&bias)), "sdot vs pair layout m{m} n{n} k{k}");
            }
        }
    }

    #[cfg(feature = "std")]
    fn a_w(m: usize, k: usize) -> Vec<f32> {
        let mut seed = 5;
        (0..m * k).map(|_| rnd(&mut seed)).collect()
    }

    /// 16-bit activations on the integer kernels against the f32 product of the same int8 weights.
    #[cfg(any(target_arch = "aarch64", all(target_arch = "arm", any(target_os = "android", target_os = "linux"))))]
    #[test]
    fn quantf_wide_matches_f32() {
        if path() == Path::F32 {
            return;
        }
        let mut seed = 3;
        for &(m, n, k) in &[(1, 37, 64), (4, 2080, 512), (3, 5, 16), (9, 33, 96), (70, 192, 2432)] {
            let codes: Vec<i8> = (0..n * k).map(|_| (rnd(&mut seed) * 127.0) as i8).collect();
            let sc: Vec<f32> = (0..n).map(|_| 0.01 + rnd(&mut seed).abs()).collect();
            let dense: Vec<f32> = (0..n * k).map(|i| codes[i] as f32 * sc[i / k]).collect();
            let a: Vec<f32> = (0..m * k).map(|_| rnd(&mut seed) * 3.0).collect();
            let bias: Vec<f32> = (0..n).map(|_| rnd(&mut seed)).collect();
            let q = QuantF::new_as(n, k, true, |j, p| codes[j * k + p], |j| sc[j]);
            let (got, want) = (q.gemm(&a, m, Some(&bias)), gemm(&a, m, &Packed::from_rows(&dense, n, k), Some(&bias)));
            for (i, (g, w)) in got.iter().zip(&want).enumerate() {
                // per activation: half a code of 3 / 32512; times |w| <= 127 sc, sqrt(k) of them (random signs), x8 margin
                let tol = 8.0 * 0.5 * 3.0 / 32512.0 * 127.0 * sc[i % n] * (k as f32).sqrt() + 1e-4 * w.abs();
                assert!((g - w).abs() < tol, "m{m} n{n} k{k}: {g} vs {w} (tol {tol})");
            }
        }
    }

    #[cfg(feature = "std")]
    fn qf_dense(q: &QuantF) -> Vec<f32> {
        let mut s = vec![0f32; q.k * NR];
        let mut d = vec![0f32; q.n * q.k];
        for jp in 0..q.n.div_ceil(NR) {
            let p = Panels::panel(q, jp, &mut s);
            for l in 0..NR.min(q.n - jp * NR) {
                for kk in 0..q.k {
                    d[(jp * NR + l) * q.k + kk] = p[kk * NR + l];
                }
            }
        }
        d
    }

    /// Every x86-64 level gives the bits of the plain Rust (float micro-kernels, integer panels widened).
    #[cfg(all(target_arch = "x86_64", feature = "std"))]
    #[test]
    #[allow(unsafe_code)]
    fn x86_levels_same_bits() {
        let mut seed = 5;
        let lvl = x86();
        for &(m, k) in &[(1, 16), (5, 64), (13, 512), (64, 96), (7, 1536), (30, 48)] {
            if long(m * k * NR) {
                continue;
            }
            let a: Vec<f32> = (0..m * k).map(|_| rnd(&mut seed)).collect();
            let panel: Vec<f32> = (0..k * NR).map(|_| rnd(&mut seed)).collect();
            let init: [f32; NR] = core::array::from_fn(|_| rnd(&mut seed));
            for cols in [16, 5] {
                let stride = 21;
                let mut want = vec![0f32; m * stride];
                rows(&a, k, &panel, &init, &mut want, stride, cols);
                let mut got = vec![0f32; m * stride];
                if lvl >= X86::Avx {
                    // SAFETY: the CPU has the level (checked above).
                    unsafe { x86::rows_avx(&a, k, &panel, &init, &mut got, stride, cols) };
                    assert!(got == want, "avx m{m} k{k}");
                }
                if lvl >= X86::Avx512 {
                    got.fill(0.0);
                    // SAFETY: the CPU has the level (checked above).
                    unsafe { x86::rows_avx512(&a, k, &panel, &init, &mut got, stride, cols) };
                    assert!(got == want, "avx512 m{m} k{k}");
                }
            }
        }
        // `QuantF`, few rows, four (or two) panels at a time: the bits of `kernel_q8`
        for &(m, k) in &[(1, 64), (2, 100), (2, 512), (3, 64), (4, 96)] {
            let n = 4 * NR;
            if long(m * n * k) {
                continue;
            }
            let codes: Vec<i8> = (0..n * k).map(|_| (rnd(&mut seed) * 127.0) as i8).collect();
            let sc: Vec<f32> = (0..n).map(|_| 0.01 + rnd(&mut seed).abs()).collect();
            let q = QuantF::new(n, k, |j, p| codes[j * k + p], |j| sc[j]);
            let a: Vec<f32> = (0..m * k).map(|_| rnd(&mut seed)).collect();
            let bias: Vec<f32> = (0..n).map(|_| rnd(&mut seed)).collect();
            let mut want = vec![0f32; m * n];
            for jp in 0..4 {
                let (s, init) = (q.s[jp * NR..(jp + 1) * NR].try_into().unwrap(), bias[jp * NR..(jp + 1) * NR].try_into().unwrap());
                for r in 0..m {
                    let mut t = [[0f32; NR]; 1];
                    kernel_q8::<1>(&a[r * k..(r + 1) * k], k, &q.q[jp * k * NR..(jp + 1) * k * NR], s, init, &mut t);
                    want[r * n + jp * NR..r * n + (jp + 1) * NR].copy_from_slice(&t[0]);
                }
            }
            for l in [X86::Avx, X86::Avx2, X86::Avx512] {
                if lvl < l || (m > 2 && l < X86::Avx512) {
                    continue;
                }
                let mut got = vec![0f32; m * n];
                let (q, s) = (&q.q[..], &q.s[..]);
                match (l, m) {
                    // SAFETY: the CPU has the level (checked above).
                    (X86::Avx, 1) => unsafe { x86::q8p_avx::<1, 4>(&a, k, q, s, &bias, &mut got, n) },
                    // SAFETY: as above.
                    (X86::Avx, _) => unsafe { x86::q8p_avx::<2, 4>(&a, k, q, s, &bias, &mut got, n) },
                    // SAFETY: as above.
                    (X86::Avx512, 1) => unsafe { x86::q8p_avx512::<1, 4>(&a, k, q, s, &bias, &mut got, n) },
                    // SAFETY: as above.
                    (X86::Avx512, 2) => unsafe { x86::q8p_avx512::<2, 4>(&a, k, q, s, &bias, &mut got, n) },
                    (X86::Avx512, _) => {
                        for j in [0, 2] {
                            let (q, s, b, o) = (&q[j * k * NR..], &s[j * NR..], &bias[j * NR..], &mut got[j * NR..]);
                            if m == 3 {
                                // SAFETY: as above.
                                unsafe { x86::q8p_avx512::<3, 2>(&a, k, q, s, b, o, n) }
                            } else {
                                // SAFETY: as above.
                                unsafe { x86::q8p_avx512::<4, 2>(&a, k, q, s, b, o, n) }
                            }
                        }
                    }
                    // SAFETY: as above.
                    (_, 1) => unsafe { x86::q8p_avx2::<1, 4>(&a, k, q, s, &bias, &mut got, n) },
                    // SAFETY: as above.
                    _ => unsafe { x86::q8p_avx2::<2, 4>(&a, k, q, s, &bias, &mut got, n) },
                }
                assert!(got.iter().zip(&want).all(|(a, b)| a.to_bits() == b.to_bits()), "q8p {l:?} m{m} k{k}");
            }
        }
        // integer weights widened in registers: the bits of the f32 panels
        for &(m, n, k, g, int4) in &[(1, 8, 64, 64, true), (5, 19, 128, 64, true), (16, 40, 512, 64, true), (3, 13, 512, 512, false), (8, 24, 96, 32, false), (2, 7, 32, 16, true), (11, 1536, 256, 128, true)] {
            if long(m * n * k) {
                continue;
            }
            let codes: Vec<i8> = (0..n * k).map(|_| (rnd(&mut seed) * if int4 { 8.0 } else { 127.0 }).floor().clamp(if int4 { -8.0 } else { -127.0 }, if int4 { 7.0 } else { 127.0 }) as i8).collect();
            let scales: Vec<f32> = (0..n * k / g).map(|_| 0.01 + rnd(&mut seed).abs() * 0.05).collect();
            let q = Quant::new(n, k, g, int4, |j, p| codes[j * k + p], |j, c| scales[j * (k / g) + c]);
            let a: Vec<f32> = (0..m * k).map(|_| rnd(&mut seed)).collect();
            let bias: Vec<f32> = (0..n).map(|_| rnd(&mut seed)).collect();
            let mut want = vec![0f32; m * n];
            blocked(&a, &q, Some(&bias), &mut want);
            let np = n.div_ceil(8);
            let mut init = vec![0f32; np.div_ceil(2) * 16];
            init[..n].copy_from_slice(&bias);
            let w = np.div_ceil(2) * 16;
            for l in [X86::Avx2, X86::Avx512] {
                if lvl < l {
                    continue;
                }
                let mut o = vec![0f32; m * w];
                if l == X86::Avx2 {
                    // SAFETY: the CPU has the level (checked above).
                    unsafe { x86::quant_avx2(&q, &a, m, &init, 0, np, &mut o, w) }
                } else {
                    // SAFETY: as above.
                    unsafe { x86::quant_avx512(&q, &a, m, &init, 0, np, &mut o, w) }
                }
                for r in 0..m {
                    assert!(o[r * w..r * w + n] == want[r * n..(r + 1) * n], "{l:?} m{m} n{n} k{k} g{g} int4 {int4}");
                }
            }
            if lvl >= X86::Avx2 && m <= SMALL && path() == Path::F32 {
                assert!(q.gemm(&a, m, Some(&bias)) == want, "gemm_small m{m} n{n}");
            }
        }
        for &(k, g, int4) in &[(64, 64, true), (512, 32, true), (96, 32, false), (512, 512, false), (16, 16, true)] {
            let w: Vec<u8> = (0..k * 8).map(|_| (rnd(&mut seed) * 1000.0) as i32 as u8).collect();
            let s: Vec<f32> = (0..k / g * 8).map(|_| rnd(&mut seed)).collect();
            for c0 in [0, 8] {
                let mut want = vec![0f32; k * NR];
                widen8_plain(int4, &w, &s, k, g, &mut want, c0);
                if lvl >= X86::Avx2 {
                    let mut got = vec![0f32; k * NR];
                    // SAFETY: the CPU has the level (checked above).
                    unsafe { x86::widen8(int4, &w, &s, k, g, &mut got, c0) };
                    assert!(got.iter().zip(&want).all(|(a, b)| a.to_bits() == b.to_bits()), "widen8 k{k} g{g} int4 {int4}");
                }
            }
        }
    }

    /// `gemm`, `gemm_into` and `gemm_view` (both ways to read b, from inside wider rows) against the f64 product, for the shape classes a pass uses: one row (decoding), fewer rows
    /// than a micro-tile, columns not a multiple of the panel width, k from 1 up (attention's head dims, VAD's taps).
    #[test]
    fn gemm_matches_the_reference() {
        let mut seed = 13;
        for &(m, n, k) in &[(1, 37, 64), (3, 5, 7), (6, 16, 16), (7, 1, 3), (37, 50, 64), (130, 17, 1), (65, 384, 384), (250, 250, 32)] {
            let a: Vec<f32> = (0..m * k).map(|_| rnd(&mut seed)).collect();
            let w: Vec<f32> = (0..n * k).map(|_| rnd(&mut seed)).collect(); // n x k
            let bias: Vec<f32> = (0..n).map(|_| rnd(&mut seed)).collect();
            let packed = Packed::from_rows(&w, n, k);
            for b in [None, Some(&bias[..])] {
                let got = gemm(&a, m, &packed, b);
                let mut into = vec![f32::NAN; m * n]; // written whole
                gemm_into(&a, m, &packed, b, &mut into);
                assert!(got == into, "m{m} n{n} k{k}");
                if b.is_none() {
                    // the same matrices inside wider rows; what is around them must not be read
                    let wide = |rows: usize, cols: usize, stride: usize, at: &dyn Fn(usize, usize) -> f32| -> Vec<f32> {
                        let mut v = vec![f32::NAN; (rows - 1) * stride + cols];
                        (0..rows).for_each(|r| (0..cols).for_each(|c| v[r * stride + c] = at(r, c)));
                        v
                    };
                    for (sa, sb, scale) in [(k, 0, 1.0), (k + 3, 5, 0.5)] {
                        let va = wide(m, k, sa, &|i, p| a[i * k + p]);
                        let (rows, cols) = (wide(n, k, k + sb, &|j, p| w[j * k + p]), wide(k, n, n + sb, &|p, j| w[j * k + p]));
                        for (right, data, stride) in [(Right::Rows, &rows, k + sb), (Right::Cols, &cols, n + sb)] {
                            let mut out = vec![f32::NAN; m * n];
                            gemm_view(View { data: &va, stride: sa }, k, scale, View { data, stride }, right, n, &mut out);
                            for (i, (o, g)) in out.iter().zip(&got).enumerate() {
                                assert!((o - scale * g).abs() <= 1e-6 * k as f32 + 1e-6, "{right:?} m{m} n{n} k{k} [{i}]: {o} vs {scale} x {g}");
                            }
                        }
                    }
                }
                for i in 0..m {
                    for j in 0..n {
                        let want = (0..k).map(|p| a[i * k + p] as f64 * w[j * k + p] as f64).sum::<f64>() + b.map_or(0.0, |b| b[j] as f64);
                        let g = got[i * n + j] as f64;
                        assert!((g - want).abs() <= 1e-6 * k as f64 + 1e-6, "m{m} n{n} k{k} ({i}, {j}): {g} vs {want}");
                    }
                }
            }
        }
    }

    /// A bias shorter than the outputs is refused before a kernel reads it: the two-panel kernels load 16 values at once.
    #[cfg(feature = "std")]
    #[test]
    fn short_bias_is_refused() {
        for lay in [Lay::Pair, Lay::Dot4] {
            #[cfg(target_arch = "aarch64")]
            if lay == Lay::Dot4 && !std::arch::is_aarch64_feature_detected!("dotprod") {
                continue;
            }
            let q = Quant::with_layout(64, 64, 64, false, lay, |_, _| 1, |_, _| 1.0);
            for m in [1, 2, 4] {
                let a = vec![1f32; m * 64];
                // the last pair of whole panels starts inside this bias and ends past it
                let r = std::panic::catch_unwind(|| q.gemm(&a, m, Some(&[0.5; 56])));
                assert!(r.is_err(), "{lay:?} m{m}: a product with 56 of 64 bias values");
            }
        }
    }

    #[test]
    fn quantf_matches_f32() {
        let mut seed = 7;
        for &(m, n, k) in &[(1, 37, 64), (4, 16, 512), (3, 5, 8), (9, 33, 100), (70, 20, 48)] {
            let codes: Vec<i8> = (0..n * k).map(|_| (rnd(&mut seed) * 127.0) as i8).collect();
            let sc: Vec<f32> = (0..n).map(|_| 0.01 + rnd(&mut seed).abs()).collect();
            let q = QuantF::new_as(n, k, false, |j, p| codes[j * k + p], |j| sc[j]);
            let dense: Vec<f32> = (0..n * k).map(|i| codes[i] as f32 * sc[i / k]).collect();
            let a: Vec<f32> = (0..m * k).map(|_| rnd(&mut seed)).collect();
            let bias: Vec<f32> = (0..n).map(|_| rnd(&mut seed)).collect();
            let (got, want) = (q.gemm(&a, m, Some(&bias)), gemm(&a, m, &Packed::from_rows(&dense, n, k), Some(&bias)));
            for (g, w) in got.iter().zip(&want) {
                // (Accelerate sums in its own order)
                if m > 8 && !cfg!(all(feature = "accelerate", target_vendor = "apple")) {
                    assert_eq!(g, w);
                } else {
                    assert!((g - w).abs() < 1e-5 * (1.0 + w.abs()) * k as f32, "{g} vs {w}");
                }
            }
        }
    }
}
