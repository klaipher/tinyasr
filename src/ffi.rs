//! C ABI (include/tinyasr.h). Results are JSON text owned by the object they came from, valid until the next call
//! on it.
#![allow(unsafe_code)]

use alloc::boxed::Box;
use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;
use core::ffi::{c_char, CStr};

use crate::{Event, Files, Models, Options, Session, Transcription, Word};

pub struct CSession {
    m: &'static Models,
    s: Session<'static>,
    out: Vec<u8>,
}

pub struct CFile {
    m: &'static Models,
    f: Transcription<'static>,
    out: Vec<u8>,
}

/// Whether `p` can be the start of `n` values: not null, aligned, and no longer than an array can be. What C can get
/// wrong without the pointer being dangling, refused rather than undefined.
fn array<T>(p: *const T, n: usize) -> bool {
    !p.is_null() && p.is_aligned() && n <= isize::MAX as usize / core::mem::size_of::<T>().max(1)
}

/// The n values at p; None where `array` refuses.
/// # Safety: a non-null, aligned p points to n initialized values that nothing writes while the reference lives.
unsafe fn values<'a, T>(p: *const T, n: usize) -> Option<&'a [T]> {
    // SAFETY: not null, aligned and no longer than an array (`array`); readable by the caller's contract.
    array(p, n).then(|| unsafe { core::slice::from_raw_parts(p, n) })
}

/// `values` for memory the caller lets us write.
/// # Safety: a non-null, aligned p has room for n initialized (or `MaybeUninit`) values nothing else touches.
unsafe fn values_mut<'a, T>(p: *mut T, n: usize) -> Option<&'a mut [T]> {
    // SAFETY: not null, aligned and no longer than an array (`array`); writable by the caller's contract.
    array(p, n).then(|| unsafe { core::slice::from_raw_parts_mut(p, n) })
}

/// # Safety: p is null or points to n bytes.
unsafe fn bytes<'a>(p: *const u8, n: usize) -> Option<&'a [u8]> {
    // SAFETY: the caller's contract.
    unsafe { values(p, n) }
}

/// n samples at p; null (or n = 0): none.
/// # Safety: p is null or points to n floats.
unsafe fn samples<'a>(p: *const f32, n: usize) -> &'a [f32] {
    // SAFETY: the caller's contract.
    unsafe { values(p, n) }.unwrap_or(&[])
}

/// `s` as a NUL-terminated string in the `len` bytes at `buf`, cut to fit; nothing for a null `buf` or `len` 0.
/// # Safety: buf is null or has room for len bytes.
unsafe fn copy_text(s: &str, buf: *mut c_char, len: usize) {
    // SAFETY: null or len bytes of room by the caller's contract.
    let Some(out) = (unsafe { values_mut(buf.cast::<core::mem::MaybeUninit<u8>>(), len) }) else { return };
    if len == 0 {
        return;
    }
    let n = s.len().min(len - 1);
    for (o, &b) in out.iter_mut().zip(&s.as_bytes()[..n]) {
        o.write(b);
    }
    out[n].write(0);
}

/// A string (null or not UTF-8: empty).
/// # Safety: p is null or a NUL-terminated string.
unsafe fn text<'a>(p: *const c_char) -> &'a str {
    if p.is_null() {
        return "";
    }
    // SAFETY: not null, so NUL-terminated by the caller's contract.
    unsafe { CStr::from_ptr(p) }.to_str().unwrap_or("")
}

/// A comma-separated list of language codes ("en,ru"); null or empty: all.
/// # Safety: p is null or a NUL-terminated string.
unsafe fn langs<'a>(p: *const c_char) -> Vec<&'a str> {
    // SAFETY: the caller's contract.
    unsafe { text(p) }.split(',').map(str::trim).filter(|c| !c.is_empty()).collect()
}

/// The model's NUL-terminated copy of a language code (lives as long as the models).
fn lang_str(m: &Models, code: &str) -> *const c_char {
    m.asr.langs.iter().find(|l| l.code.eq_ignore_ascii_case(code)).map_or(core::ptr::null(), |l| l.code0.as_ptr() as *const c_char)
}

fn put(out: &mut Vec<u8>, s: &str) -> *const c_char {
    out.clear();
    out.extend_from_slice(s.as_bytes());
    out.push(0);
    out.as_ptr() as *const c_char
}

fn esc(s: &str, o: &mut String) {
    o.push('"');
    for c in s.chars() {
        match c {
            '"' => o.push_str("\\\""),
            '\\' => o.push_str("\\\\"),
            '\n' => o.push_str("\\n"),
            c if (c as u32) < 0x20 => o.push_str(&format!("\\u{:04x}", c as u32)),
            c => o.push(c),
        }
    }
    o.push('"');
}

fn words(ws: &[Word], o: &mut String) {
    o.push('[');
    for (i, w) in ws.iter().enumerate() {
        if i > 0 {
            o.push(',');
        }
        o.push_str("{\"text\":");
        esc(&w.text, o);
        o.push_str(&format!(",\"start\":{:.2},\"end\":{:.2}", w.start, w.end));
        o.push_str(if w.join { ",\"join\":true}" } else { "}" });
    }
    o.push(']');
}

/// Events as a JSON array: {"type": "commit", "words": [...]}, {"type": "partial", "open": [...], "tail": [...]},
/// {"type": "language", "lang": "en"}, {"type": "eou", "at": s, "p": P}; a word is {"text", "start", "end"} plus "join": true when it is written without a
/// space before it (Khmer syllables, Chinese characters).
pub fn events_json(ev: &[Event]) -> String {
    let mut o = String::from("[");
    for (i, e) in ev.iter().enumerate() {
        if i > 0 {
            o.push(',');
        }
        match e {
            Event::Commit(w) => {
                o.push_str("{\"type\":\"commit\",\"words\":");
                words(w, &mut o);
                o.push('}');
            }
            Event::Replace(w) => {
                o.push_str("{\"type\":\"replace\",\"words\":");
                words(w, &mut o);
                o.push('}');
            }
            Event::Partial { open, tail } => {
                o.push_str("{\"type\":\"partial\",\"open\":");
                words(open, &mut o);
                o.push_str(",\"tail\":");
                words(tail, &mut o);
                o.push('}');
            }
            Event::Language(l) => {
                o.push_str("{\"type\":\"language\",\"lang\":");
                esc(l, &mut o);
                o.push('}');
            }
            Event::Eou { at, p } => o.push_str(&format!("{{\"type\":\"eou\",\"at\":{at:.2},\"p\":{p:.3}}}")),
        }
    }
    o.push(']');
    o
}

/// Version of the library (its API and the model files it reads).
#[unsafe(no_mangle)]
pub extern "C" fn tinyasr_version() -> u32 {
    crate::version()
}

/// Integer matrix products on the CPU's matrix unit (Apple's SME2), the same results to the bit, off by default. Turns
/// it on (`on` != 0) or off, for the whole process; returns the state after, as `tinyasr_matrix_unit`.
#[cfg(target_vendor = "apple")]
#[unsafe(no_mangle)]
pub extern "C" fn tinyasr_set_matrix_unit(on: i32) -> i32 {
    crate::kernels::matrix_unit(Some(on != 0))
}

/// 0: no usable matrix unit (CPU, system or target), 1: there but off, 2: on.
#[cfg(target_vendor = "apple")]
#[unsafe(no_mangle)]
pub extern "C" fn tinyasr_matrix_unit() -> i32 {
    crate::kernels::matrix_unit(None)
}

/// Load the models from memory (copied; the caller may free them after). On failure
/// returns null and writes the reason (NUL-terminated, truncated) to `err` if not null.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tinyasr_load(
    asr: *const u8,
    asr_len: usize,
    vad: *const u8,
    vad_len: usize,
    err: *mut c_char,
    err_len: usize,
) -> *mut Models {
    let r = (|| {
        // SAFETY: the caller passes valid (pointer, length) pairs.
        let asr = unsafe { bytes(asr, asr_len) }.ok_or("no recognizer model")?;
        // SAFETY: as above.
        let vad = unsafe { bytes(vad, vad_len) }.ok_or("no VAD model")?;
        let f = Files { asr, vad };
        Models::load(f)
    })();
    match r {
        Ok(m) => Box::into_raw(Box::new(m)),
        Err(e) => {
            // SAFETY: err is null or has err_len bytes of room (tinyasr.h).
            unsafe { copy_text(e, err, err_len) };
            core::ptr::null_mut()
        }
    }
}

/// Bind an optional `tinypar` paragraph / line-break model (.tpar, uncompressed, copied).
/// Pass null (or len 0) to disable paragraphing. Returns 1 on success, 0 on failure (reason in `err`).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tinyasr_set_para(
    m: *mut Models,
    para: *const u8,
    para_len: usize,
    err: *mut c_char,
    err_len: usize,
) -> i32 {
    // SAFETY: m is null or came from tinyasr_load, and no session or file of it exists (tinyasr.h), so this is the only reference.
    let Some(m) = (unsafe { m.as_mut() }) else {
        return 0;
    };
    // SAFETY: caller passes valid (pointer, length) pair or null.
    let data = unsafe { bytes(para, para_len) }.filter(|b| !b.is_empty());
    match m.set_para(data) {
        Ok(()) => 1,
        Err(e) => {
            // SAFETY: err is null or has err_len bytes of room (tinyasr.h).
            unsafe { copy_text(e, err, err_len) };
            0
        }
    }
}

/// Free models (after every session / file using them).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tinyasr_free(m: *mut Models) {
    if !m.is_null() {
        // SAFETY: m came from tinyasr_load.
        drop(unsafe { Box::from_raw(m) });
    }
}

/// Run the bigger steps on up to `threads` threads (0, 1: only the calling one). See `Models::set_threads`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tinyasr_set_threads(m: *mut Models, threads: u32) {
    // SAFETY: m is null or came from tinyasr_load, and no session or file of it exists (tinyasr.h), so this is the only reference.
    #[cfg(feature = "std")]
    if let Some(m) = unsafe { m.as_mut() } {
        m.set_threads(threads as usize);
    }
    #[cfg(not(feature = "std"))]
    let _ = (m, threads);
}

/// A task of a parallel step: the host's parallel-for calls it with `ctx` and each index.
pub type Task = unsafe extern "C" fn(ctx: *mut core::ffi::c_void, i: usize);
/// The host's parallel-for: call `task(ctx, i)` for every i in 0..n (any threads, any order, possibly at the same time),
/// return when all have finished.
pub type ParallelFor = unsafe extern "C" fn(user: *mut core::ffi::c_void, n: usize, task: Task, ctx: *mut core::ffi::c_void);

/// The host's `user` pointer, handed back to its parallel-for from whichever thread runs a step.
#[cfg(feature = "std")]
struct User(*mut core::ffi::c_void);
// SAFETY: the host promises its parallel-for may be called from any thread (tinyasr.h).
#[cfg(feature = "std")]
unsafe impl Send for User {}
#[cfg(feature = "std")]
// SAFETY: as above, from several threads at once.
unsafe impl Sync for User {}

#[cfg(feature = "std")]
impl User {
    /// (a method: closures capture the whole wrapper, not its field)
    fn get(&self) -> *mut core::ffi::c_void {
        self.0
    }
}

/// The host's parallel-for `f`, with its `user`, as the models take one.
#[cfg(feature = "std")]
fn host_parallel_for(f: ParallelFor, user: *mut core::ffi::c_void) -> impl Fn(usize, &(dyn Fn(usize) + Sync)) + Send + Sync + 'static {
    let user = User(user);
    move |n, task: &(dyn Fn(usize) + Sync)| {
        unsafe extern "C" fn tramp(ctx: *mut core::ffi::c_void, i: usize) {
            // SAFETY: ctx is the `&task` below, alive until the host's parallel-for returns.
            let task = unsafe { &*(ctx as *const &(dyn Fn(usize) + Sync)) };
            task(i);
        }
        let ctx = &task as *const &(dyn Fn(usize) + Sync) as *mut core::ffi::c_void;
        // SAFETY: the host's function, with its pointer; it returns only when every task has run.
        unsafe { f(user.get(), n, tramp, ctx) };
    }
}

/// Run the bigger steps through the host's parallel-for (`threads`: how many it runs at once); NULL: one thread.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tinyasr_set_parallel_for(m: *mut Models, f: Option<ParallelFor>, user: *mut core::ffi::c_void, threads: u32) {
    // SAFETY: m is null or came from tinyasr_load, and no session or file of it exists (tinyasr.h), so this is the only reference.
    #[cfg(feature = "std")]
    if let Some(m) = unsafe { m.as_mut() } {
        let Some(f) = f else {
            m.set_threads(1);
            return;
        };
        m.set_parallel_for(threads as usize, host_parallel_for(f, user));
    }
    #[cfg(not(feature = "std"))]
    let _ = (m, f, user, threads);
}

/// Streaming chunk of the recognizer (ms).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tinyasr_chunk_ms(m: *const Models) -> u32 {
    // SAFETY: m is null or came from tinyasr_load.
    unsafe { m.as_ref() }.map_or(0, |m| m.chunk_ms())
}

/// How many languages the model has.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tinyasr_lang_count(m: *const Models) -> u32 {
    // SAFETY: m is null or came from tinyasr_load.
    unsafe { m.as_ref() }.map_or(0, |m| m.asr.langs.len() as u32)
}

/// The code of the model's i-th language ("en", "uz_cyrillic", ...; valid while the models are loaded), or null.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tinyasr_lang(m: *const Models, i: u32) -> *const c_char {
    // SAFETY: m is null or came from tinyasr_load.
    unsafe { m.as_ref() }.and_then(|m| m.asr.langs.get(i as usize)).map_or(core::ptr::null(), |l| l.code0.as_ptr() as *const c_char)
}

/// A live session. `langs`: the languages to recognize in, comma-separated ("en,ru"; null or "": all). One fixes the
/// language; with several the recognizer picks among them, starting from `start_lang` (may be null). `clock`: a monotonic clock in seconds, or null (re-decode time is then estimated).
/// `beam`: beam width of the full-context passes (0: the default, 4; 1: greedy). `low_cpu`: non-zero to save CPU on low/mid-range devices.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tinyasr_session_new(
    m: *const Models,
    lang_list: *const c_char,
    start_lang: *const c_char,
    clock: Option<extern "C" fn() -> f64>,
    beam: u32,
    low_cpu: i32,
) -> *mut CSession {
    // SAFETY: m is null or came from tinyasr_load and outlives the session (the caller's contract).
    let Some(m): Option<&'static Models> = (unsafe { m.as_ref() }) else {
        return core::ptr::null_mut();
    };
    let mut opt = Options::default();
    if beam > 0 {
        opt.beam = beam as usize;
    }
    opt.low_cpu = low_cpu != 0;
    // SAFETY: null or NUL-terminated strings.
    opt.start_lang = unsafe { text(start_lang) }.into();
    if let Some(c) = clock {
        opt.clock = Some(Box::new(move || c()));
    }
    // SAFETY: null or a NUL-terminated string, read during this call only.
    let lang_list = unsafe { langs(lang_list) };
    let s = Session::new(m, &lang_list, opt);
    Box::into_raw(Box::new(CSession { m, s, out: Vec::new() }))
}

/// Feed n samples (16 kHz); returns the events (JSON array).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tinyasr_session_push(s: *mut CSession, pcm: *const f32, n: usize) -> *const c_char {
    // SAFETY: s is null or came from tinyasr_session_new; pcm is null or points to n floats.
    let Some(s) = (unsafe { s.as_mut() }) else {
        return core::ptr::null();
    };
    // SAFETY: pcm is null or points to n floats, read during this call only.
    let pcm = unsafe { samples(pcm, n) };
    let e = events_json(&s.s.push(pcm));
    put(&mut s.out, &e)
}

/// End of audio: the last events (everything final).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tinyasr_session_finish(s: *mut CSession) -> *const c_char {
    // SAFETY: s is null or came from tinyasr_session_new.
    let Some(s) = (unsafe { s.as_mut() }) else {
        return core::ptr::null();
    };
    let e = events_json(&s.s.finish());
    put(&mut s.out, &e)
}

/// The session's language code (valid while the models are loaded).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tinyasr_session_lang(s: *const CSession) -> *const c_char {
    // SAFETY: s is null or came from tinyasr_session_new.
    unsafe { s.as_ref() }.map_or(core::ptr::null(), |s| lang_str(s.m, s.s.lang()))
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn tinyasr_session_free(s: *mut CSession) {
    if !s.is_null() {
        // SAFETY: s came from tinyasr_session_new.
        drop(unsafe { Box::from_raw(s) });
    }
}

/// A recorded file (n samples, 16 kHz, copied); the VAD hears it as `tinyasr_file_next` goes on. `langs` and `beam` as for
/// sessions.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tinyasr_file_new(m: *const Models, pcm: *const f32, n: usize, lang_list: *const c_char, beam: u32) -> *mut CFile {
    // SAFETY: m is null or came from tinyasr_load and outlives the file; pcm is null or points to n floats; lang is
    // null or a C string.
    let Some(m): Option<&'static Models> = (unsafe { m.as_ref() }) else {
        return core::ptr::null_mut();
    };
    // SAFETY: pcm is null or points to n floats, copied before the call returns.
    let x = unsafe { samples(pcm, n) };
    let beam = if beam > 0 { beam as usize } else { crate::DEFAULT_BEAM };
    // SAFETY: null or a NUL-terminated string, read during this call only.
    let lang_list = unsafe { langs(lang_list) };
    let f = Transcription::new(m, x, &lang_list, beam);
    Box::into_raw(Box::new(CFile { m, f, out: Vec::new() }))
}

/// A recording's speech flags, made before its pack and language are known (`tinyasr_speech_new`).
pub struct CSpeech(crate::Speech);

/// A recording's speech flags (n samples, 16 kHz, copied) from silero_vad.onnx (`vad`, its bytes; read here, not
/// kept), its steps through `f` as `tinyasr_set_parallel_for`'s (NULL: one thread). NULL if the VAD doesn't load.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tinyasr_speech_new(vad: *const u8, vad_len: usize, pcm: *const f32, n: usize, f: Option<ParallelFor>, user: *mut core::ffi::c_void, threads: u32) -> *mut CSpeech {
    // SAFETY: the caller passes a valid (pointer, length) pair for the VAD, and pcm null or pointing to n floats.
    let Some(bytes) = (unsafe { bytes(vad, vad_len) }) else {
        return core::ptr::null_mut();
    };
    let Ok(mut v) = crate::SpeechVad::load(bytes) else {
        return core::ptr::null_mut();
    };
    #[cfg(feature = "std")]
    if let Some(f) = f {
        v.set_parallel_for(threads as usize, host_parallel_for(f, user));
    }
    #[cfg(not(feature = "std"))]
    let _ = (&mut v, f, user, threads);
    // SAFETY: pcm is null or points to n floats, copied before the call returns.
    let x = unsafe { samples(pcm, n) };
    Box::into_raw(Box::new(CSpeech(v.speech(x))))
}

/// Frees speech flags no file took.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tinyasr_speech_free(s: *mut CSpeech) {
    if !s.is_null() {
        // SAFETY: s came from tinyasr_speech_new.
        drop(unsafe { Box::from_raw(s) });
    }
}

/// As `tinyasr_file_new`, from a recording's speech flags (`tinyasr_speech_new` on the same samples): the VAD doesn't
/// run again. Takes `s` (freed here; never free it after). NULL if m or s is NULL.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tinyasr_file_new_speech(m: *const Models, s: *mut CSpeech, lang_list: *const c_char, beam: u32) -> *mut CFile {
    // SAFETY: s is null or came from tinyasr_speech_new, and is the caller's to give.
    let speech = (!s.is_null()).then(|| unsafe { Box::from_raw(s) });
    // SAFETY: m is null or came from tinyasr_load and outlives the file; lang is null or a C string.
    let (Some(m), Some(speech)): (Option<&'static Models>, _) = (unsafe { m.as_ref() }, speech) else {
        return core::ptr::null_mut();
    };
    let beam = if beam > 0 { beam as usize } else { crate::DEFAULT_BEAM };
    // SAFETY: null or a NUL-terminated string, read during this call only.
    let lang_list = unsafe { langs(lang_list) };
    let f = Transcription::with_speech(m, speech.0, &lang_list, beam);
    Box::into_raw(Box::new(CFile { m, f, out: Vec::new() }))
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn tinyasr_file_lang(f: *const CFile) -> *const c_char {
    // SAFETY: f is null or came from tinyasr_file_new.
    unsafe { f.as_ref() }.map_or(core::ptr::null(), |f| lang_str(f.m, f.f.lang()))
}

/// The next piece's final words (JSON array of {"text", "start", "end"}), or null when the file is done.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tinyasr_file_next(f: *mut CFile) -> *const c_char {
    // SAFETY: f is null or came from tinyasr_file_new.
    let Some(f) = (unsafe { f.as_mut() }) else {
        return core::ptr::null();
    };
    match f.f.next() {
        Some(ws) => {
            let mut o = String::new();
            words(&ws, &mut o);
            put(&mut f.out, &o)
        }
        None => core::ptr::null(),
    }
}

/// How far the file is recognized (0..1); -1 for null.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tinyasr_file_progress(f: *const CFile) -> f32 {
    // SAFETY: f is null or came from tinyasr_file_new.
    let Some(f) = (unsafe { f.as_ref() }) else {
        return -1.0;
    };
    let f = &f.f;
    if f.duration() > 0.0 { (f.position() / f.duration()).min(1.0) } else { 1.0 }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn tinyasr_file_free(f: *mut CFile) {
    if !f.is_null() {
        // SAFETY: f came from tinyasr_file_new.
        drop(unsafe { Box::from_raw(f) });
    }
}

/// Every full-context encode of this file goes to `enc` first (null: tinyasr's own), on whichever thread runs it, until
/// the file is freed. A live session never calls it.
#[cfg(feature = "std")]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tinyasr_file_set_encoder(f: *mut CFile, enc: Option<crate::host::HostFn>, user: *mut core::ffi::c_void) {
    // SAFETY: f is null or came from tinyasr_file_new.
    let Some(f) = (unsafe { f.as_mut() }) else {
        return;
    };
    f.f.set_host(enc.map(|e| crate::host::Host::new(e, user)));
}

/// tinyasr's own full-context encoder on `frames` x 80 fbank features for the pack's language `lang`: te x D floats into
/// `out` (`cap` floats), returning te; 0 when it can't (null, too few frames, an unknown language, too little room).
#[cfg(feature = "std")]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tinyasr_encode_own(m: *const Models, feats: *const f32, frames: usize, lang: u32, out: *mut f32, cap: usize) -> usize {
    // SAFETY: m is null or came from tinyasr_load; feats is null or points to frames x 80 floats; out is null or
    // points to cap floats.
    let Some(m) = (unsafe { m.as_ref() }) else {
        return 0;
    };
    if !array(out, cap) || crate::host::max_frames(frames).is_none() || lang as usize >= m.asr.lang_count() {
        return 0;
    }
    // SAFETY: null or frames x 80 floats, read during this call only; a product that overflows is refused.
    let Some(x) = frames.checked_mul(80).and_then(|n| unsafe { values(feats, n) }) else {
        return 0;
    };
    let (enc, te) = m.with_threads(|| crate::host::with(None, || m.asr.encode_own(x, frames, lang as usize)));
    let n = te * m.asr.encoder_dim();
    if te == 0 || n > cap || n > enc.len() {
        return 0;
    }
    // SAFETY: cap >= n floats of room by the caller's contract.
    let Some(out) = (unsafe { values_mut(out, n) }) else { return 0 };
    out.copy_from_slice(&enc[..n]);
    te
}

/// Zeroes the stage timers and empties the timeline (`prof.rs`; nothing is measured without `TINYASR_PROFILE`).
#[unsafe(no_mangle)]
pub extern "C" fn tinyasr_prof_reset() {
    crate::prof::reset();
}

/// The stage timers' report since the last reset (and the timeline, with `TINYASR_TIMELINE`) into `buf`, UTF-8,
/// NUL-terminated, cut to `len` - 1 bytes; nothing for a null `buf` or `len` 0.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tinyasr_prof_report(buf: *mut c_char, len: usize) {
    if buf.is_null() || len == 0 {
        return;
    }
    // SAFETY: buf points to len bytes (tinyasr.h).
    unsafe { copy_text(&crate::prof::report(), buf, len) };
}

#[cfg(test)]
mod tests {
    use super::*;

    /// What C can pass that is not an array, and error text cut to the buffer.
    #[test]
    fn bad_arrays_are_refused_and_text_is_cut() {
        let floats = [0f32; 2];
        let p = floats.as_ptr();
        assert!(array(p, 2));
        assert!(!array(core::ptr::null::<f32>(), 0));
        assert!(!array(p.cast::<u8>().wrapping_add(1).cast::<f32>(), 1));
        assert!(!array(p, usize::MAX / 2));
        for (len, want) in [(8, &b"hello\0\x07\x07"[..]), (3, b"he\0\x07\x07\x07\x07\x07"), (0, &[7; 8])] {
            let mut buf = [7u8; 8];
            // SAFETY: buf has at least len bytes.
            unsafe { copy_text("hello", buf.as_mut_ptr().cast(), len) };
            assert_eq!(buf, want, "len {len}");
        }
    }

    /// The entry points without a model, with what C can get wrong (Miri runs this).
    #[test]
    fn the_c_interface_without_a_model() {
        let none = core::ptr::null::<u8>();
        let pcm = [0f32; 4];
        let mut error = [7 as c_char; 16];
        // SAFETY: NULL, or live values of this test with their lengths (or lengths and alignments the call must refuse before reading); handles are live or NULL.
        assert!(unsafe { tinyasr_load(none, 0, none, 0, error.as_mut_ptr(), error.len()) }.is_null());
        // SAFETY: as above.
        assert!(unsafe { tinyasr_load(b"x".as_ptr(), 1, b"x".as_ptr(), 1, core::ptr::null_mut(), 0) }.is_null());
        // SAFETY: as above.
        assert_eq!(unsafe { tinyasr_lang_count(core::ptr::null()) }, 0);
        // SAFETY: as above.
        assert_eq!(unsafe { tinyasr_chunk_ms(core::ptr::null()) }, 0);
        // SAFETY: as above.
        assert!(unsafe { tinyasr_file_new(core::ptr::null(), pcm.as_ptr(), pcm.len(), core::ptr::null(), 1) }.is_null());
        // SAFETY: as above.
        assert!(unsafe { tinyasr_speech_new(none, 0, pcm.as_ptr(), pcm.len(), None, core::ptr::null_mut(), 1) }.is_null());
        // SAFETY: as above.
        unsafe { tinyasr_session_free(core::ptr::null_mut()) };
        // SAFETY: as above.
        unsafe { tinyasr_file_free(core::ptr::null_mut()) };
        // SAFETY: as above.
        unsafe { tinyasr_speech_free(core::ptr::null_mut()) };
        // SAFETY: as above.
        unsafe { tinyasr_free(core::ptr::null_mut()) };
        let mut report = [7 as c_char; 8];
        // SAFETY: as above.
        unsafe { tinyasr_prof_report(report.as_mut_ptr(), report.len()) };
        // SAFETY: as above.
        unsafe { tinyasr_prof_report(core::ptr::null_mut(), 8) };
        
    }
}
