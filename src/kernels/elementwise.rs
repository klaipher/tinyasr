//! Activations, softmax and sums over whole rows. On arm64 16 values (4 vectors) go through each step together: with
//! one vector at a time the CPU waits for each multiply-add before the next. What is left of 16 goes through the same
//! steps in a padded block, so a value's result does not depend on its place in the row (`FrontCache`, and blocks of
//! rows on any number of threads, rely on that). Elsewhere the scalar forms, vectorized by the compiler.
#![allow(unsafe_code)]

use super::exp;
#[cfg(not(target_arch = "aarch64"))]
use super::{ln, map, sigmoid};

#[cfg(target_arch = "aarch64")]
mod neon {
    use core::arch::aarch64::*;

    /// 16 values.
    pub type V = [float32x4_t; 4];

    // SAFETY (all of them): NEON is mandatory on aarch64; `load` and `store` take 16 values behind the pointer.
    #[inline(always)]
    pub unsafe fn load(p: *const f32) -> V {
        // SAFETY: the caller's: 16 values behind p.
        unsafe { [vld1q_f32(p), vld1q_f32(p.add(4)), vld1q_f32(p.add(8)), vld1q_f32(p.add(12))] }
    }

    #[inline(always)]
    pub unsafe fn store(p: *mut f32, v: V) {
        // SAFETY: the caller's: room for 16 values behind p.
        unsafe { (0..4).for_each(|i| vst1q_f32(p.add(4 * i), v[i])) }
    }

    #[inline(always)]
    pub fn all(v: f32) -> float32x4_t {
        // SAFETY: NEON is mandatory on aarch64.
        unsafe { vdupq_n_f32(v) }
    }

    /// c[0] + x (c[1] + x (c[2] + ...)): the last coefficient first.
    #[inline(always)]
    pub fn poly<const N: usize>(x: V, top: f32, rest: [f32; N]) -> V {
        let mut p = [all(top); 4];
        for k in rest {
            let k = all(k);
            for i in 0..4 {
                // SAFETY: NEON is mandatory on aarch64; arithmetic only.
                p[i] = unsafe { vfmaq_f32(k, p[i], x[i]) };
            }
        }
        p
    }

    /// e^x for x <= 0, as `exp`: 2^i 2^f.
    #[inline(always)]
    pub fn exp_neg(x: V) -> V {
        // SAFETY: NEON is mandatory on aarch64; arithmetic only.
        unsafe {
            let t: V = core::array::from_fn(|i| vmaxq_f32(vmulq_f32(x[i], all(core::f32::consts::LOG2_E)), all(-126.0)));
            pow2(t)
        }
    }

    /// 2^t for t in -126..=126.
    #[inline(always)]
    #[allow(clippy::approx_constant)] // polynomial coefficients, not ln 2
    pub fn pow2(t: V) -> V {
        // SAFETY: NEON is mandatory on aarch64; arithmetic only.
        unsafe {
            let n: V = core::array::from_fn(|i| vrndmq_f32(t[i]));
            let p = poly(core::array::from_fn(|i| vsubq_f32(t[i], n[i])), 0.001_333_355, [0.009_618_129, 0.055_504_11, 0.240_226_5, 0.693_147_2, 1.0]);
            core::array::from_fn(|i| vmulq_f32(vreinterpretq_f32_s32(vshlq_n_s32::<23>(vaddq_s32(vcvtq_s32_f32(n[i]), vdupq_n_s32(127)))), p[i]))
        }
    }

    /// `f` over all of x, 16 values at a time, the last ones in a block padded with zeros.
    #[inline(always)]
    pub fn blocks(x: &mut [f32], f: impl Fn(V) -> V) {
        let mut it = x.chunks_exact_mut(16);
        for c in &mut it {
            // SAFETY: c holds 16 values.
            unsafe { store(c.as_mut_ptr(), f(load(c.as_ptr()))) }
        }
        let rest = it.into_remainder();
        if !rest.is_empty() {
            let mut b = [0f32; 16];
            b[..rest.len()].copy_from_slice(rest);
            // SAFETY: b holds 16 values.
            unsafe { store(b.as_mut_ptr(), f(load(b.as_ptr()))) }
            rest.copy_from_slice(&b[..rest.len()]);
        }
    }
}

/// a softplus(b v - shift) - 0.08 v - c in place (SwooshL, SwooshR; Swash of zapformer.rs), softplus(y) = max(y, 0) +
/// ln(1 + e^-|y|). On arm64 ln(1 + e) is one polynomial in e (e <= 1), within ~2e-7 of the scalar form.
#[inline(never)]
pub fn swoosh(x: &mut [f32], a: f32, b: f32, shift: f32, c: f32) {
    #[cfg(target_arch = "aarch64")]
    #[allow(clippy::approx_constant)]
    {
        use core::arch::aarch64::*;
        use neon::{V, all, blocks, exp_neg, poly};
        // SAFETY: NEON is mandatory on aarch64; arithmetic only.
        blocks(x, |v| unsafe {
            let y: V = core::array::from_fn(|i| vfmaq_f32(all(-shift), v[i], all(b)));
            let e = exp_neg(core::array::from_fn(|i| vnegq_f32(vabsq_f32(y[i]))));
            // ln(1 + e) for e in (0, 1]: e q(e), q of degree 7 (near-minimax fit, abs. err ~1e-7 with the rounding)
            let q = poly(e, -0.006_452_612_6, [0.036_084_52, -0.095_322_49, 0.167_647_85, -0.240_730_76, 0.331_798_26, -0.499_874_06, 0.999_996_4]);
            core::array::from_fn(|i| {
                let sp = vfmaq_f32(vmaxq_f32(y[i], all(0.0)), e[i], q[i]);
                vfmsq_f32(vfmaq_f32(all(-c), all(a), sp), all(0.08), v[i])
            })
        });
    }
    #[cfg(not(target_arch = "aarch64"))]
    map(x, |v| {
        let y = b * v - shift;
        a * (y.max(0.0) + ln(1.0 + exp(-y.abs()))) - 0.08 * v - c
    });
}

/// `sigmoid` in place.
pub fn sigmoid_inplace(x: &mut [f32]) {
    logistic(x, false);
}

/// v sigmoid(v) in place.
pub fn silu(x: &mut [f32]) {
    logistic(x, true);
}

#[inline(never)]
fn logistic(x: &mut [f32], times_x: bool) {
    #[cfg(target_arch = "aarch64")]
    {
        use core::arch::aarch64::*;
        use neon::{V, all, blocks, pow2};
        // SAFETY: NEON is mandatory on aarch64; arithmetic only.
        blocks(x, |v| unsafe {
            let t: V = core::array::from_fn(|i| vmaxq_f32(vminq_f32(vmulq_f32(v[i], all(-core::f32::consts::LOG2_E)), all(126.0)), all(-126.0)));
            let e = pow2(t);
            core::array::from_fn(|i| vdivq_f32(if times_x { v[i] } else { all(1.0) }, vaddq_f32(all(1.0), e[i])))
        });
    }
    #[cfg(not(target_arch = "aarch64"))]
    if times_x { map(x, |v| v * sigmoid(v)) } else { map(x, sigmoid) }
}

/// Softmax of x in place.
#[inline(never)]
pub fn softmax(x: &mut [f32]) {
    #[cfg(target_arch = "aarch64")]
    let sum = {
        use core::arch::aarch64::*;
        use neon::{V, all, exp_neg, load, store};
        // SAFETY: NEON is mandatory on aarch64; every load and store is a whole block of 16 values of x.
        unsafe {
            let mut m = [all(f32::MIN); 4];
            let it = x.chunks_exact(16);
            let mut max = it.remainder().iter().copied().fold(f32::MIN, f32::max);
            for c in it {
                let v = load(c.as_ptr());
                m = core::array::from_fn(|i| vmaxq_f32(m[i], v[i]));
            }
            max = max.max(vmaxvq_f32(vmaxq_f32(vmaxq_f32(m[0], m[1]), vmaxq_f32(m[2], m[3]))));
            let mut s: V = [all(0.0); 4];
            let mut it = x.chunks_exact_mut(16);
            for c in &mut it {
                let v = load(c.as_ptr());
                let e = exp_neg(core::array::from_fn(|i| vsubq_f32(v[i], all(max))));
                store(c.as_mut_ptr(), e);
                s = core::array::from_fn(|i| vaddq_f32(s[i], e[i]));
            }
            let mut sum = vaddvq_f32(vaddq_f32(vaddq_f32(s[0], s[1]), vaddq_f32(s[2], s[3])));
            for v in it.into_remainder() {
                *v = exp(*v - max);
                sum += *v;
            }
            sum
        }
    };
    #[cfg(not(target_arch = "aarch64"))]
    let sum = {
        let max = x.iter().copied().fold(f32::MIN, f32::max);
        map(x, |v| exp(v - max));
        x.iter().sum::<f32>()
    };
    let inv = 1.0 / sum;
    x.iter_mut().for_each(|v| *v *= inv);
}

/// Sum of x[i]^2.
#[inline(always)]
pub fn sum_sq(x: &[f32]) -> f32 {
    sums(x.chunks_exact(16).map(|c| <[f32; 16]>::try_from(c).unwrap_or([0.0; 16])), x.chunks_exact(16).remainder().iter().map(|v| v * v))
}

/// Sum of (x[i] - b[i])^2.
#[inline(always)]
pub fn sum_diff_sq(x: &[f32], b: &[f32]) -> f32 {
    assert!(x.len() == b.len());
    let (cx, cb) = (x.chunks_exact(16), b.chunks_exact(16));
    let rest = cx.remainder().iter().zip(cb.remainder()).map(|(v, b)| (v - b) * (v - b));
    sums(cx.zip(cb).map(|(x, b)| core::array::from_fn(|i| x[i] - b[i])), rest)
}

/// Sum of the squares of blocks of 16 values, in 16 running sums, and of `rest`.
#[inline(always)]
fn sums(blocks: impl Iterator<Item = [f32; 16]>, rest: impl Iterator<Item = f32>) -> f32 {
    let mut s = [0f32; 16];
    #[cfg(target_arch = "aarch64")]
    // SAFETY: NEON is mandatory on aarch64; loads and the store are whole arrays of 16 values.
    unsafe {
        let mut acc = neon::load(s.as_ptr());
        for c in blocks {
            let v = neon::load(c.as_ptr());
            acc = core::array::from_fn(|i| core::arch::aarch64::vfmaq_f32(acc[i], v[i], v[i]));
        }
        neon::store(s.as_mut_ptr(), acc);
    }
    #[cfg(not(target_arch = "aarch64"))]
    for c in blocks {
        for i in 0..16 {
            s[i] += c[i] * c[i];
        }
    }
    s.iter().sum::<f32>() + rest.sum::<f32>()
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::vec::Vec;

    fn values(n: usize) -> Vec<f32> {
        (0..n).map(|i| ((i * 7919) % 1009) as f32 * 0.04 - 20.0).collect()
    }

    /// Every activation against its scalar form (`exp` is a short polynomial, within 2e-5), for lengths with and without a rest; and a value gives the same
    /// bits wherever it stands.
    #[test]
    fn activations_match_the_definition() {
        type F = fn(&mut [f32]);
        type D = fn(f32) -> f32;
        fn sp(y: f32) -> f32 {
            y.max(0.0) + super::super::ln(1.0 + exp(-y.abs()))
        }
        let all: [(&str, F, D); 5] = [
            ("swoosh l", |x| swoosh(x, 1.0, 1.0, 4.0, 0.035), |v| sp(v - 4.0) - 0.08 * v - 0.035),
            ("swoosh r", |x| swoosh(x, 1.0, 1.0, 1.0, 0.313_261_7), |v| sp(v - 1.0) - 0.08 * v - 0.313_261_7),
            ("swash", |x| swoosh(x, 0.25, 4.0, 1.0, 0.078_315_42), |v| 0.25 * sp(4.0 * v - 1.0) - 0.08 * v - 0.078_315_42),
            ("silu", silu, |v| v / (1.0 + exp(-v))),
            ("sigmoid", sigmoid_inplace, |v| 1.0 / (1.0 + exp(-v))),
        ];
        for (name, f, d) in all {
            let x = values(1009);
            let mut y = x.clone();
            f(&mut y);
            for (&y, &x) in y.iter().zip(&x) {
                let want = d(x);
                assert!((y - want).abs() <= 5e-7 * (1.0 + want.abs()), "{name}({x}): {y} vs {want}");
            }
            for (from, n) in [(0, 1), (3, 16), (5, 31), (40, 100)] {
                let mut part = x[from..from + n].to_vec();
                f(&mut part);
                assert!(!cfg!(target_arch = "aarch64") || part.iter().zip(&y[from..]).all(|(a, b)| a.to_bits() == b.to_bits()), "{name}: {n} values from {from}");
            }
        }
    }

    #[test]
    fn softmax_and_sums_match_the_definition() {
        for n in [1, 15, 16, 17, 64, 137, 750] {
            let x = values(n);
            let mut y = x.clone();
            // most of an attention row may be masked
            if n > 20 {
                y[..n / 2].fill(-1000.0);
            }
            let max = y.iter().copied().fold(f32::MIN, f32::max);
            let e: Vec<f64> = y.iter().map(|&v| exp(v - max) as f64).collect();
            let sum: f64 = e.iter().sum();
            softmax(&mut y);
            for (y, e) in y.iter().zip(&e) {
                assert!((*y as f64 - e / sum).abs() < 1e-6, "softmax of {n}: {y} vs {}", e / sum);
            }
            let b: Vec<f32> = x.iter().rev().copied().collect();
            let (sq, diff) = (x.iter().map(|&v| (v as f64).powi(2)).sum::<f64>(), x.iter().zip(&b).map(|(&v, &b)| (v as f64 - b as f64).powi(2)).sum::<f64>());
            assert!((sum_sq(&x) as f64 - sq).abs() <= 1e-6 * sq && (sum_diff_sq(&x, &b) as f64 - diff).abs() <= 1e-6 * diff + 1e-9, "sums of {n}");
        }
    }
}
