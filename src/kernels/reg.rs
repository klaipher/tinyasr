//! NEON loads and stores on arrays: the pointer of each is an array's, so it is good for all its lanes. (The intrinsics
//! on values are safe inside functions that enable NEON.)
#![allow(unsafe_code)]

use core::arch::aarch64::*;

macro_rules! load {
    ($($name:ident: [$t:ty; $n:literal] -> $v:ty, $f:ident;)*) => {$(
        #[inline]
        #[target_feature(enable = "neon")]
        pub fn $name(v: &[$t; $n]) -> $v {
            // SAFETY: the pointer of an array of all the lanes.
            unsafe { $f(v.as_ptr()) }
        }
    )*};
}
load! {
    f32x4: [f32; 4] -> float32x4_t, vld1q_f32;
    f32x2: [f32; 2] -> float32x2_t, vld1_f32;
    s8x16: [i8; 16] -> int8x16_t, vld1q_s8;
    s8x8: [i8; 8] -> int8x8_t, vld1_s8;
    u8x16: [u8; 16] -> uint8x16_t, vld1q_u8;
}

macro_rules! store {
    ($($name:ident: $v:ty => [$t:ty; $n:literal], $f:ident;)*) => {$(
        #[inline]
        #[target_feature(enable = "neon")]
        pub fn $name(to: &mut [$t; $n], v: $v) {
            // SAFETY: the pointer of an array of all the lanes, borrowed mutably.
            unsafe { $f(to.as_mut_ptr(), v) }
        }
    )*};
}
store! {
    put_f32x4: float32x4_t => [f32; 4], vst1q_f32;
    put_s8x16: int8x16_t => [i8; 16], vst1q_s8;
    put_s8x8: int8x8_t => [i8; 8], vst1_s8;
}

/// 16 bytes of weights as signed codes.
#[inline]
#[target_feature(enable = "neon")]
pub fn codes(v: &[u8; 16]) -> int8x16_t {
    vreinterpretq_s8_u8(u8x16(v))
}

/// 16 values in 4 registers.
#[inline]
#[target_feature(enable = "neon")]
pub fn f32x16(v: &[f32; 16]) -> [float32x4_t; 4] {
    let v = v.as_chunks::<4>().0;
    [f32x4(&v[0]), f32x4(&v[1]), f32x4(&v[2]), f32x4(&v[3])]
}

#[inline]
#[target_feature(enable = "neon")]
pub fn put_f32x16(to: &mut [f32; 16], v: &[float32x4_t; 4]) {
    for (to, v) in to.as_chunks_mut::<4>().0.iter_mut().zip(v) {
        put_f32x4(to, *v);
    }
}
