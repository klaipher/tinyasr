//! A host's encoder for a file's full-context passes (`tinyasr_file_set_encoder`): while a file works on a thread, its
//! encoder is that thread's current one, and `Model::encode_full` asks it first (0: tinyasr encodes itself). A live
//! session never sets one, so its passes stay tinyasr's own.
#![allow(unsafe_code)]

use alloc::vec;
use alloc::vec::Vec;
use core::cell::Cell;
use core::ffi::c_void;

/// `f(user, feats, frames, lang, out, cap)`: fbank features (frames x 80) for the pack's language `lang` -> te x D
/// encoder frames written into `out` (`cap` floats), returning te; 0 declines.
pub(crate) type HostFn = unsafe extern "C" fn(*mut c_void, *const f32, usize, u32, *mut f32, usize) -> usize;

/// A host encoder: its function and its `user` pointer (kept as an address, so a file's threads can share it).
#[derive(Clone, Copy)]
pub(crate) struct Host {
    f: HostFn,
    user: usize,
}

impl Host {
    #[cfg_attr(not(feature = "c-api"), allow(dead_code))]
    pub(crate) fn new(f: HostFn, user: *mut c_void) -> Host {
        Host { f, user: user as usize }
    }

    /// The host's encoding of `t` feature frames (`d` floats an output frame), or None when it declines or answers
    /// more frames than the features can give.
    pub(crate) fn encode(&self, feats: &[f32], t: usize, lang: usize, d: usize) -> Option<(Vec<f32>, usize)> {
        let te = max_frames(t)?;
        let mut out = vec![0.0f32; te * d];
        // SAFETY: the host's function, as `tinyasr_file_set_encoder` was given it, with `t` x 80 features and room for
        // `te` x `d` floats; the host promises it may be called on any thread (tinyasr.h).
        let got = unsafe { (self.f)(self.user as *mut c_void, feats.as_ptr(), t, lang as u32, out.as_mut_ptr(), out.len()) };
        if got == 0 || got > te {
            return None;
        }
        out.truncate(got * d);
        Some((out, got))
    }
}

/// The encoder frames `t` feature frames give (the front end's convolutions, then the output's 2x downsampling).
pub(crate) fn max_frames(t: usize) -> Option<usize> {
    if t < 16 {
        return None;
    }
    let tc = ((t - 2) - 3) / 2 + 1 - 2;
    Some(tc.div_ceil(2))
}

std::thread_local! {
    static CURRENT: Cell<Option<Host>> = const { Cell::new(None) };
}

/// Runs `f` with `h` as this thread's encoder; the previous one comes back after (also on a panic).
pub(crate) fn with<R>(h: Option<Host>, f: impl FnOnce() -> R) -> R {
    struct Restore(Option<Host>);
    impl Drop for Restore {
        fn drop(&mut self) {
            CURRENT.with(|c| c.set(self.0));
        }
    }
    let _restore = Restore(CURRENT.with(|c| c.replace(h)));
    f()
}

/// This thread's encoder, if a file set one.
pub(crate) fn current() -> Option<Host> {
    CURRENT.with(|c| c.get())
}
