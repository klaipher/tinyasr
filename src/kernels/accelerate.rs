//! `Packed` products on Accelerate (`accelerate` feature, Apple targets): `cblas_sgemm`, which Apple runs on the CPU's
//! matrix unit (AMX from A13 / M1, SME on M4 / A18 class) where there is one, and on NEON elsewhere. A product is one
//! call, not split by `par` (a cluster's cores share the matrix unit), so results are the same for any thread count.
//! On an M4 Accelerate stays on the calling thread up to about half a billion multiply-adds (the products of a pass
//! with integer weights are far smaller) and adds threads of its own from about a billion. Sums run in another order
//! than the panel kernel's: results agree with it to float rounding, not bit for bit. The host links
//! Accelerate.framework.
#![allow(unsafe_code)]

use super::{Right, View};

#[link(name = "Accelerate", kind = "framework")]
unsafe extern "C" {
    // cblas.h: C = alpha op(A) op(B) + beta C
    fn cblas_sgemm(
        order: i32,
        trans_a: i32,
        trans_b: i32,
        m: i32,
        n: i32,
        k: i32,
        alpha: f32,
        a: *const f32,
        lda: i32,
        b: *const f32,
        ldb: i32,
        beta: f32,
        c: *mut f32,
        ldc: i32,
    );
}

const ROW_MAJOR: i32 = 101;
const NO_TRANS: i32 = 111;
const TRANS: i32 = 112;

/// A matrix dimension as cblas takes it (the model's and a piece's sizes are far below i32::MAX; more is a bug).
fn dim(v: usize) -> i32 {
    i32::try_from(v).expect("tinyasr: matrix dimension out of range")
}

/// out (m x n, written whole) = `scale` a (m x k) times b^T (n rows of k) or b (k rows of n), + `bias` per column.
#[allow(clippy::too_many_arguments)]
pub fn gemm(m: usize, n: usize, k: usize, scale: f32, a: View, b: View, right: Right, bias: Option<&[f32]>, out: &mut [f32]) {
    if m == 0 || n == 0 || k == 0 {
        return out.fill(0.0);
    }
    let (trans, b_rows, b_cols) = if right == Right::Rows { (TRANS, n, k) } else { (NO_TRANS, k, n) };
    // rows `stride` apart end inside the slice
    let fits = |len: usize, rows: usize, cols: usize, stride: usize| cols <= stride && len >= cols && (len - cols) / stride >= rows - 1;
    assert!(fits(a.data.len(), m, k, a.stride) && fits(b.data.len(), b_rows, b_cols, b.stride) && fits(out.len(), m, n, n));
    let out = &mut out[..m * n];
    match bias {
        Some(bias) => out.chunks_exact_mut(n).for_each(|r| r.copy_from_slice(&bias[..n])),
        None => out.fill(0.0),
    }
    let beta = if bias.is_some() { 1.0 } else { 0.0 };
    // SAFETY: the rows of a, b and out lie inside their slices (asserted), cblas reads and writes only those, and every
    // dimension is at least 1.
    unsafe {
        cblas_sgemm(ROW_MAJOR, NO_TRANS, trans, dim(m), dim(n), dim(k), scale, a.data.as_ptr(), dim(a.stride), b.data.as_ptr(), dim(b.stride), beta, out.as_mut_ptr(), dim(n));
    }
}
