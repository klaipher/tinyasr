//! Silero VAD v5 / v6 (16 kHz branch of silero_vad.onnx): speech probability per 512-sample chunk.
//!
//! STFT as a convolution (256-sample window, hop 128) -> magnitude -> 4 convolutions (k=3) with ReLU -> LSTM cell
//! (128) -> ReLU -> linear -> sigmoid. The model sees 64 samples of the previous chunk before each chunk.

#![forbid(unsafe_code)]

use alloc::vec;
use alloc::vec::Vec;

use crate::kernels::{Packed, gemm, sigmoid, tanh};

#[cfg(not(feature = "std"))]
use crate::compat::F32Ext;
use crate::onnx::Graph;

pub const CHUNK: usize = 512;
const CTX: usize = 64;
const H: usize = 128;
/// Chunks `next_probs` takes at once (8 s).
pub const BLOCK: usize = 256;

struct Conv {
    w: Packed, // out x (in * 3), [in channel][tap]
    b: Vec<f32>,
    stride: usize,
}

pub struct Vad {
    basis: Packed, // 258 x 256: rows 0..129 real, 129..258 imaginary
    convs: Vec<Conv>,
    w_ih: Packed,
    w_hh: Packed,
    b: Vec<f32>, // b_ih + b_hh
    out_w: Vec<f32>,
    out_b: f32,
}

/// The running state of one audio stream.
#[derive(Clone)]
pub struct VadState {
    h: Vec<f32>,
    c: Vec<f32>,
    ctx: Vec<f32>,
}

impl VadState {
    pub fn new() -> VadState {
        VadState { h: vec![0.0; H], c: vec![0.0; H], ctx: vec![0.0; CTX] }
    }
}

impl Default for VadState {
    fn default() -> VadState {
        VadState::new()
    }
}

impl Vad {
    pub fn from_onnx(b: &[u8]) -> Result<Vad, &'static str> {
        let g = Graph::parse(b)?;
        // weights of the 16 kHz branch: v6 prefixes them with "16k/", v5 with "If_0_then_branch__Inline_0__"
        let pfx = if g.tensor("16k/stft.forward_basis_buffer").is_ok() {
            "16k/"
        } else {
            "If_0_then_branch__Inline_0__"
        };
        let w = |name: &str| -> Result<Vec<f32>, &'static str> {
            let mut key = alloc::string::String::from(pfx);
            key.push_str(name);
            Ok(g.tensor(&key).map_err(|_| "silero_vad.onnx: weights not found (Silero VAD v5 or v6 expected)")?.f32s())
        };
        // a weight of exactly n values
        let wn = |name: &str, n: usize| -> Result<Vec<f32>, &'static str> {
            let v = w(name)?;
            if v.len() == n { Ok(v) } else { Err("silero_vad.onnx: a weight has an unexpected size (Silero VAD v5 or v6 expected)") }
        };
        let basis = wn("stft.forward_basis_buffer", 258 * 256)?;
        let mut convs = Vec::new();
        for (i, (cin, cout, stride)) in [(129, 128, 1), (128, 64, 2), (64, 64, 2), (64, 128, 1)].into_iter().enumerate() {
            let wt = wn(&alloc::format!("encoder.{i}.reparam_conv.weight"), cout * cin * 3)?;
            convs.push(Conv { w: Packed::from_rows(&wt, cout, cin * 3), b: wn(&alloc::format!("encoder.{i}.reparam_conv.bias"), cout)?, stride });
        }
        let (bi, bh) = (wn("decoder.rnn.bias_ih", 4 * H)?, wn("decoder.rnn.bias_hh", 4 * H)?);
        Ok(Vad {
            basis: Packed::from_rows(&basis, 258, 256),
            convs,
            w_ih: Packed::from_rows(&wn("decoder.rnn.weight_ih", 4 * H * H)?, 4 * H, H),
            w_hh: Packed::from_rows(&wn("decoder.rnn.weight_hh", 4 * H * H)?, 4 * H, H),
            b: bi.iter().zip(&bh).map(|(a, b)| a + b).collect(),
            out_w: wn("decoder.decoder.2.weight", H)?,
            out_b: wn("decoder.decoder.2.bias", 1)?[0],
        })
    }

    /// Speech probability of the next 512 samples.
    pub fn chunk(&self, st: &mut VadState, x: &[f32]) -> f32 {
        assert_eq!(x.len(), CHUNK);
        // context + chunk, reflect-padded by 64 on the right
        let n = CTX + CHUNK;
        let mut a = vec![0.0; n + 64];
        a[..CTX].copy_from_slice(&st.ctx);
        a[CTX..n].copy_from_slice(x);
        for i in 0..64 {
            a[n + i] = a[n - 2 - i];
        }
        st.ctx.copy_from_slice(&x[CHUNK - CTX..]);
        // STFT magnitudes: 4 frames x 129 bins (time-major)
        let t = (a.len() - 256) / 128 + 1;
        let mut frames = vec![0.0; t * 256];
        for (i, f) in frames.chunks_exact_mut(256).enumerate() {
            f.copy_from_slice(&a[i * 128..i * 128 + 256]);
        }
        let spec = gemm(&frames, t, &self.basis, None);
        let mut h: Vec<f32> = spec.chunks_exact(258).flat_map(|r| (0..129).map(move |k| (r[k] * r[k] + r[129 + k] * r[129 + k]).sqrt())).collect();
        let (mut frames, mut ch) = (t, 129);
        for c in &self.convs {
            let out_t = (frames - 1) / c.stride + 1;
            let col = im2col(&h, frames, ch, out_t, c.stride);
            h = gemm(&col, out_t, &c.w, Some(&c.b));
            h.iter_mut().for_each(|v| *v = v.max(0.0));
            (frames, ch) = (out_t, c.w.n);
        }
        // one frame of 128 left: LSTM cell (gates i, f, g, o)
        let gi = gemm(&h[..H], 1, &self.w_ih, Some(&self.b));
        let gh = gemm(&st.h, 1, &self.w_hh, None);
        for j in 0..H {
            let g = |k: usize| gi[k * H + j] + gh[k * H + j];
            let (i, f, c, o) = (sigmoid(g(0)), sigmoid(g(1)), tanh(g(2)), sigmoid(g(3)));
            st.c[j] = f * st.c[j] + i * c;
            st.h[j] = o * tanh(st.c[j]);
        }
        let z: f32 = st.h.iter().zip(&self.out_w).map(|(h, w)| h.max(0.0) * w).sum::<f32>() + self.out_b;
        sigmoid(z)
    }
}

/// Rows of [channel][tap] for a k=3, pad=1 convolution over time-major input (frames x ch).
pub fn im2col(x: &[f32], frames: usize, ch: usize, out_frames: usize, stride: usize) -> Vec<f32> {
    let mut col = vec![0.0; out_frames * ch * 3];
    for (t, row) in col.chunks_exact_mut(ch * 3).enumerate() {
        for j in 0..3 {
            let src = (t * stride + j) as isize - 1;
            if src < 0 || src as usize >= frames {
                continue;
            }
            let s = &x[src as usize * ch..(src as usize + 1) * ch];
            for (i, v) in s.iter().enumerate() {
                row[i * 3 + j] = *v;
            }
        }
    }
    col
}

impl Vad {
    /// Speech probabilities of every whole 512-sample chunk of `a`, as `chunk` gives them one by one from a fresh
    /// state, to the bit: everything before the LSTM cell depends only on the audio (the 64 samples of context are the
    /// previous chunk's), so it runs for all chunks at once as a few large products; only the cell's recurrence runs
    /// chunk by chunk (with Accelerate to rounding, not to the bit: it rounds a row by the size of its batch). A
    /// whole-file pass's VAD in about a third of the time.
    #[cfg(test)]
    pub fn probs(&self, a: &[f32]) -> Vec<f32> {
        self.next_probs(&mut VadState::new(), a)
    }

    /// `probs`, going on from the stream's state `st` and leaving it as `chunk` would after the last whole chunk: a
    /// recording heard a stretch at a time. `BLOCK` chunks at once, so what it needs of memory does not grow with `a`.
    pub fn next_probs(&self, st: &mut VadState, a: &[f32]) -> Vec<f32> {
        let mut out = Vec::with_capacity(a.len() / CHUNK);
        for a in a.chunks(BLOCK * CHUNK) {
            self.block_probs(st, &a[..a.len() / CHUNK * CHUNK], &mut out);
        }
        out
    }

    /// At most `BLOCK` whole chunks for `next_probs`.
    fn block_probs(&self, st: &mut VadState, a: &[f32], out: &mut Vec<f32>) {
        let nc = a.len() / CHUNK;
        if nc == 0 {
            return;
        }
        const T: usize = 4; // STFT frames per chunk: (64 + 512 + 64 - 256) / 128 + 1
        // every chunk's STFT frames: context + chunk, reflect-padded by 64 on the right
        let mut frames = vec![0.0; nc * T * 256];
        let mut buf = [0.0f32; CTX + CHUNK + 64];
        for k in 0..nc {
            if k == 0 {
                buf[..CTX].copy_from_slice(&st.ctx);
            } else {
                buf[..CTX].copy_from_slice(&a[k * CHUNK - CTX..k * CHUNK]);
            }
            buf[CTX..CTX + CHUNK].copy_from_slice(&a[k * CHUNK..(k + 1) * CHUNK]);
            let n = CTX + CHUNK;
            for i in 0..64 {
                buf[n + i] = buf[n - 2 - i];
            }
            for i in 0..T {
                frames[(k * T + i) * 256..(k * T + i + 1) * 256].copy_from_slice(&buf[i * 128..i * 128 + 256]);
            }
        }
        st.ctx.copy_from_slice(&a[nc * CHUNK - CTX..]);
        let spec = gemm(&frames, nc * T, &self.basis, None);
        drop(frames);
        let mut h: Vec<f32> = spec.chunks_exact(258).flat_map(|r| (0..129).map(move |k| (r[k] * r[k] + r[129 + k] * r[129 + k]).sqrt())).collect();
        drop(spec);
        // the 4 convolutions, each chunk's frames on their own (padding inside the chunk)
        let (mut fr, mut ch) = (T, 129);
        for c in &self.convs {
            let out_t = (fr - 1) / c.stride + 1;
            let per = out_t * ch * 3; // one chunk's rows
            let g = 64; // chunks per task
            let mut col = crate::pool::any(nc * per);
            crate::par::chunks_mut(&mut col, g * per, nc * per, |blk, dst| {
                for (i, d) in dst.chunks_exact_mut(per).enumerate() {
                    let k = blk * g + i;
                    im2col_into(&h[k * fr * ch..(k + 1) * fr * ch], fr, ch, c.stride, d);
                }
            });
            h = gemm(&col, nc * out_t, &c.w, Some(&c.b));
            h.iter_mut().for_each(|v| *v = v.max(0.0));
            (fr, ch) = (out_t, c.w.n);
        }
        // one frame of 128 per chunk: the cell's input product for all chunks, then the recurrence
        let gi = gemm(&h, nc, &self.w_ih, Some(&self.b));
        let (hs, cs) = (&mut st.h, &mut st.c);
        for k in 0..nc {
            let gh = gemm(hs, 1, &self.w_hh, None);
            let g0 = &gi[k * 4 * H..(k + 1) * 4 * H];
            for j in 0..H {
                let g = |q: usize| g0[q * H + j] + gh[q * H + j];
                let (i, f, c, o) = (sigmoid(g(0)), sigmoid(g(1)), tanh(g(2)), sigmoid(g(3)));
                cs[j] = f * cs[j] + i * c;
                hs[j] = o * tanh(cs[j]);
            }
            let z: f32 = hs.iter().zip(&self.out_w).map(|(h, w)| h.max(0.0) * w).sum::<f32>() + self.out_b;
            out.push(sigmoid(z));
        }
    }
}

/// `im2col` into `col` (output frames x ch * 3, written whole).
fn im2col_into(x: &[f32], frames: usize, ch: usize, stride: usize, col: &mut [f32]) {
    for (t, row) in col.chunks_exact_mut(ch * 3).enumerate() {
        for j in 0..3 {
            let src = (t * stride + j) as isize - 1;
            if src < 0 || src as usize >= frames {
                for i in 0..ch {
                    row[i * 3 + j] = 0.0;
                }
                continue;
            }
            let s = &x[src as usize * ch..(src as usize + 1) * ch];
            for (i, v) in s.iter().enumerate() {
                row[i * 3 + j] = *v;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Speech, then 30 s of synthetic audio (tones, noise, silence, a 0.2 s burst), so the VAD's probabilities swing
    /// both ways: Silero hears no speech in the synthetic part alone (0.09 at most). The speech is a 16 kHz mono 16-bit
    /// WAV at `TINYASR_TEST_SPEECH` (the dictation engine's `en-talk.wav`: about a minute, with pauses).
    fn audio() -> Vec<f32> {
        let Some(path) = std::env::var_os("TINYASR_TEST_SPEECH") else {
            panic!("TINYASR_TEST_SPEECH: the path of a 16 kHz mono 16-bit WAV of speech");
        };
        let wav = std::fs::read(path).unwrap();
        let data = wav.windows(4).position(|w| w == b"data").expect("a WAV data chunk") + 8;
        let mut a: Vec<f32> = wav[data..].chunks_exact(2).map(|b| i16::from_le_bytes([b[0], b[1]]) as f32 / 32768.0).collect();
        let sr = 16000;
        let mut s: u32 = 12345;
        for i in 0..30 * sr {
            let t = i as f32 / sr as f32;
            s = s.wrapping_mul(1664525).wrapping_add(1013904223);
            let noise = (s >> 8) as f32 / (1u32 << 24) as f32 * 2.0 - 1.0;
            let v = match (i / sr) % 6 {
                0 => 0.3 * (2.0 * core::f32::consts::PI * 220.0 * t).sin() + 0.2 * (2.0 * core::f32::consts::PI * 660.0 * t).sin(),
                1 => 0.2 * noise,
                2 => 0.0,
                3 => 0.5 * (2.0 * core::f32::consts::PI * (150.0 + 100.0 * (3.0 * t).sin()) * t).sin() * (1.0 + (7.0 * t).sin()) / 2.0,
                4 => if i % sr < sr / 5 { 0.8 * noise } else { 0.001 * noise },
                _ => 0.05 * noise + 0.3 * (2.0 * core::f32::consts::PI * 440.0 * t).sin() * ((t * 2.0).floor() as i32 % 2) as f32,
            };
            a.push(v);
        }
        a
    }

    /// The batched pass gives every chunk the probability `chunk` gives it from a fresh state, bit for bit (with
    /// Accelerate to rounding), over more than one block and heard in stretches too.
    #[test]
    fn batched_probs_equal_chunked() {
        let Some(path) = std::env::var_os("TINYASR_TEST_VAD") else {
            panic!("TINYASR_TEST_VAD: the path of silero_vad.onnx");
        };
        let vad = Vad::from_onnx(&std::fs::read(path).unwrap()).unwrap();
        let a = audio();
        let batched = vad.probs(&a);
        let mut st = VadState::new();
        let one: Vec<f32> = (0..a.len() / CHUNK).map(|k| vad.chunk(&mut st, &a[k * CHUNK..(k + 1) * CHUNK])).collect();
        assert_eq!(batched.len(), one.len());
        // cblas_sgemm picks its kernel, and with it the order of the sums, by the number of rows: 1 row against 4096
        // differ in the last bits, which the recurrence then carries on
        let same = |x: f32, y: f32| x.to_bits() == y.to_bits() || (cfg!(all(feature = "accelerate", target_vendor = "apple")) && (x - y).abs() < 2e-5);
        let (lo, hi) = one.iter().fold((f32::MAX, f32::MIN), |(l, h), &p| (l.min(p), h.max(p)));
        assert!(hi > 0.9 && lo < 0.1, "the audio swings both ways: {lo}..{hi}");
        for (k, (x, y)) in batched.iter().zip(&one).enumerate() {
            assert!(same(*x, *y), "chunk {k}: {x} vs {y}");
        }
        assert!(vad.probs(&a[..CHUNK - 1]).is_empty());
        assert!(a.len() > BLOCK * CHUNK, "more than one block");
        // in stretches of any length (what is left of a chunk is the caller's to hand in again)
        let (mut st, mut parts, mut at, mut len) = (VadState::new(), Vec::new(), 0, 1);
        while at + CHUNK <= a.len() {
            let p = vad.next_probs(&mut st, &a[at..(at + len).min(a.len())]);
            at += p.len() * CHUNK;
            parts.extend(p);
            len = len * 3 + 7;
        }
        assert_eq!(parts.len(), one.len());
        for (k, (x, y)) in parts.iter().zip(&one).enumerate() {
            assert!(same(*x, *y), "in stretches, chunk {k}: {x} vs {y}");
        }
    }
}
