//! x86-64 loads and stores on arrays: the pointer of each is an array's, so it is good for all its lanes. (The
//! intrinsics on values are safe inside functions that enable their feature.)
#![allow(unsafe_code)]

use core::arch::x86_64::*;

macro_rules! load {
    ($($name:ident: [$t:ty; $n:literal] -> $v:ty, $f:ident, $feat:literal;)*) => {$(
        #[inline]
        #[target_feature(enable = $feat)]
        pub fn $name(v: &[$t; $n]) -> $v {
            // SAFETY: the pointer of an array of all the lanes; an unaligned load.
            unsafe { $f(v.as_ptr().cast()) }
        }
    )*};
}
load! {
    f32x4: [f32; 4] -> __m128, _mm_loadu_ps, "sse2";
    u8x16: [u8; 16] -> __m128i, _mm_loadu_si128, "sse2";
    s8x16: [i8; 16] -> __m128i, _mm_loadu_si128, "sse2";
    s8x8: [i8; 8] -> __m128i, _mm_loadl_epi64, "sse2";
    f32x8: [f32; 8] -> __m256, _mm256_loadu_ps, "avx";
    u8x32: [u8; 32] -> __m256i, _mm256_loadu_si256, "avx";
    f32x16: [f32; 16] -> __m512, _mm512_loadu_ps, "avx512f";
    u8x64: [u8; 64] -> __m512i, _mm512_loadu_si512, "avx512f";
}

macro_rules! store {
    ($($name:ident: $v:ty => [$t:ty; $n:literal], $f:ident, $feat:literal;)*) => {$(
        #[inline]
        #[target_feature(enable = $feat)]
        pub fn $name(to: &mut [$t; $n], v: $v) {
            // SAFETY: the pointer of an array of all the lanes, borrowed mutably; an unaligned store.
            unsafe { $f(to.as_mut_ptr().cast(), v) }
        }
    )*};
}
store! {
    put_f32x4: __m128 => [f32; 4], _mm_storeu_ps, "sse2";
    put_s8x16: __m128i => [i8; 16], _mm_storeu_si128, "sse2";
    put_f32x8: __m256 => [f32; 8], _mm256_storeu_ps, "avx";
    put_f32x16: __m512 => [f32; 16], _mm512_storeu_ps, "avx512f";
}

/// Eight codes as one 64-bit lane.
#[inline(always)]
pub fn lane(v: &[i8; 8]) -> i64 {
    // SAFETY: the eight bytes of an array, read without alignment; every bit pattern is an i64.
    unsafe { v.as_ptr().cast::<i64>().read_unaligned() }
}
