//! Stage timers for measuring where a pass's time goes on a phone (patch 0004, temporary): off unless the process
//! environment has `TINYASR_PROFILE` (any value), read once, at the first hook; off, a hook is one relaxed atomic load.
//! `TINYASR_TIMELINE` as well: a timeline of a file's steps (VAD, scans, decodes and their threads, the closing check,
//! words out). `tinyasr_prof_reset` / `tinyasr_prof_report` (`ffi.rs`).
//!
//! The stages nest (a file's `next()` holds its scans and decodes, a `full()` its fbank, encoder and search), add up
//! over threads (the decode thread's beside the caller's) and are process-wide: a live session's full-context passes
//! count too. Changes no result.

#![forbid(unsafe_code)]

#![cfg_attr(not(feature = "std"), allow(dead_code))]

use alloc::string::String;
use core::sync::atomic::{AtomicU8, AtomicU64, Ordering::Relaxed};

/// A stage: its line in the report and what its extra count counts ("": none).
struct Stage {
    name: &'static str,
    aux: &'static str,
}

pub(crate) const N: usize = 27;

pub(crate) const VAD: usize = 0;
pub(crate) const NEXT: usize = 1;
pub(crate) const SCAN: usize = 2;
pub(crate) const EOU_SHARED: usize = 3;
pub(crate) const EOU_FRESH: usize = 4;
pub(crate) const SEARCH_SHARED: usize = 5;
pub(crate) const FULL: usize = 6;
pub(crate) const CLOSING: usize = 7;
pub(crate) const WAIT_DECODE: usize = 8;
pub(crate) const WAIT_CLOSING: usize = 9;
pub(crate) const FINISH: usize = 10;
pub(crate) const CUTS: usize = 11;
pub(crate) const WORDS_OUT: usize = 12;
pub(crate) const FBANK: usize = 13;
pub(crate) const HOST: usize = 14;
pub(crate) const HOST_DECLINED: usize = 15;
pub(crate) const EMBED: usize = 16;
pub(crate) const STACKS: usize = 17;
pub(crate) const SEARCH: usize = 18;
pub(crate) const HEAD_ON: usize = 19;
pub(crate) const TDT_ENC: usize = 20;
pub(crate) const TDT_DEC: usize = 21;
pub(crate) const TDT_JOINT: usize = 22;
pub(crate) const TDT_OUT: usize = 23;
pub(crate) const TDT_DUR: usize = 24;
pub(crate) const TDT_CHOICE: usize = 25;
pub(crate) const TDT_FORCED: usize = 26;

const STAGES: [Stage; N] = [
    Stage { name: "file: vad (whole file)", aux: "ms of audio" },
    Stage { name: "file: next() total", aux: "" },
    Stage { name: "file: scan (with its eou checks)", aux: "" },
    Stage { name: "file: eou on shared enc", aux: "ms of audio" },
    Stage { name: "file: eou fresh encode", aux: "ms of audio" },
    Stage { name: "file: final search on shared enc", aux: "enc frames" },
    Stage { name: "file: final full()", aux: "ms of audio" },
    Stage { name: "file: closing eou", aux: "ms of audio" },
    Stage { name: "file: wait for the decode thread", aux: "" },
    Stage { name: "file: wait for the closing check", aux: "" },
    Stage { name: "file: finish (words, seam)", aux: "words kept" },
    Stage { name: "file: cuts at the cap", aux: "ms of overlap decoded again" },
    Stage { name: "file: words out (spans)", aux: "words" },
    Stage { name: "fbank", aux: "frames" },
    Stage { name: "host encoder (answered)", aux: "fbank frames" },
    Stage { name: "host encoder (declined)", aux: "fbank frames" },
    Stage { name: "embed (conv front end)", aux: "" },
    Stage { name: "encoder stacks", aux: "frames" },
    Stage { name: "beam/greedy search", aux: "enc frames" },
    Stage { name: "head_on (greedy + P)", aux: "enc frames" },
    Stage { name: "tdt: encoder projection", aux: "enc frames" },
    Stage { name: "tdt: decoder advance", aux: "hyps" },
    Stage { name: "tdt: joint rows", aux: "" },
    Stage { name: "tdt: output rows", aux: "hyps" },
    Stage { name: "tdt: duration rows", aux: "" },
    Stage { name: "tdt: softmax + choice", aux: "" },
    Stage { name: "tdt: forced advance", aux: "hyps" },
];

static NS: [AtomicU64; N] = [const { AtomicU64::new(0) }; N];
static CNT: [AtomicU64; N] = [const { AtomicU64::new(0) }; N];
static AUX: [AtomicU64; N] = [const { AtomicU64::new(0) }; N];

const UNREAD: u8 = 0;
const OFF: u8 = 1;
const ON: u8 = 2; // stages
const TIMELINE: u8 = 3; // stages and the timeline

static STATE: AtomicU8 = AtomicU8::new(UNREAD);

/// The profiler's state; the environment is read the first time only.
#[inline(always)]
fn state() -> u8 {
    let s = STATE.load(Relaxed);
    if s != UNREAD { s } else { read_env() }
}

#[cold]
#[inline(never)]
fn read_env() -> u8 {
    #[cfg(feature = "std")]
    let s = if std::env::var_os("TINYASR_PROFILE").is_none() {
        OFF
    } else if std::env::var_os("TINYASR_TIMELINE").is_some() {
        TIMELINE
    } else {
        ON
    };
    #[cfg(not(feature = "std"))]
    let s = OFF;
    match STATE.compare_exchange(UNREAD, s, Relaxed, Relaxed) {
        Ok(_) => s,
        Err(was) => was,
    }
}

/// When a timed span began (None: the profiler is off).
#[cfg(feature = "std")]
pub(crate) type Mark = Option<std::time::Instant>;
#[cfg(not(feature = "std"))]
pub(crate) type Mark = Option<()>;

#[inline(always)]
pub(crate) fn start() -> Mark {
    #[cfg(feature = "std")]
    if state() != OFF {
        return Some(std::time::Instant::now());
    }
    None
}

/// Ends a span `start` began: its time to stage `k`, one call more.
#[inline(always)]
pub(crate) fn stop(k: usize, m: Mark) {
    #[cfg(feature = "std")]
    if let Some(t) = m {
        NS[k].fetch_add(t.elapsed().as_nanos() as u64, Relaxed);
        CNT[k].fetch_add(1, Relaxed);
    }
    #[cfg(not(feature = "std"))]
    let _ = (k, m);
}

/// `f`, timed as stage `k`.
#[inline(always)]
pub(crate) fn time<R>(k: usize, f: impl FnOnce() -> R) -> R {
    let m = start();
    let r = f();
    stop(k, m);
    r
}

/// Adds `v` to stage `k`'s extra count.
#[inline(always)]
pub(crate) fn aux(k: usize, v: usize) {
    if state() != OFF {
        AUX[k].fetch_add(v as u64, Relaxed);
    }
}

/// One more of stage `k`, untimed, with `v` for its extra count.
#[inline(always)]
pub(crate) fn count(k: usize, v: usize) {
    if state() != OFF {
        CNT[k].fetch_add(1, Relaxed);
        AUX[k].fetch_add(v as u64, Relaxed);
    }
}

/// The timeline (`TINYASR_TIMELINE`): when, which thread, what.
#[cfg(feature = "std")]
static EVENTS: std::sync::Mutex<alloc::vec::Vec<(std::time::Instant, String)>> = std::sync::Mutex::new(alloc::vec::Vec::new());

/// A step of the timeline; `f` runs only when it is kept.
#[inline(always)]
pub(crate) fn event(f: impl FnOnce() -> String) {
    #[cfg(feature = "std")]
    if state() == TIMELINE {
        let t = std::time::Instant::now();
        let s = std::format!("{:?} {}", std::thread::current().id(), f());
        EVENTS.lock().unwrap_or_else(|e| e.into_inner()).push((t, s));
    }
    #[cfg(not(feature = "std"))]
    let _ = f;
}

/// Zeroes every stage and empties the timeline.
#[cfg_attr(not(feature = "c-api"), allow(dead_code))]
pub(crate) fn reset() {
    for k in 0..N {
        NS[k].store(0, Relaxed);
        CNT[k].store(0, Relaxed);
        AUX[k].store(0, Relaxed);
    }
    #[cfg(feature = "std")]
    if state() == TIMELINE {
        EVENTS.lock().unwrap_or_else(|e| e.into_inner()).clear();
    }
}

/// Every stage that ran since the last reset (total ms, calls, its extra count), then the timeline.
#[cfg_attr(not(feature = "c-api"), allow(dead_code))]
pub(crate) fn report() -> String {
    let s = state();
    if s == OFF {
        return "tinyasr profile: off (TINYASR_PROFILE not set)\n".into();
    }
    let mut o = String::from(
        "tinyasr profile (stages nest, add up over threads, process-wide; ms total, calls, extra count):\n",
    );
    for (k, st) in STAGES.iter().enumerate() {
        let c = CNT[k].load(Relaxed);
        if c == 0 {
            continue;
        }
        let ms = NS[k].load(Relaxed) as f64 / 1e6;
        o += &alloc::format!("  {:36} {:9.1} ms  x{:5}", st.name, ms, c);
        if !st.aux.is_empty() {
            o += &alloc::format!("  {} {}", AUX[k].load(Relaxed), st.aux);
        }
        o.push('\n');
    }
    #[cfg(feature = "std")]
    if s == TIMELINE {
        let ev = EVENTS.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(t0) = ev.first().map(|e| e.0) {
            o += "timeline (ms from the first step):\n";
            for (t, e) in ev.iter() {
                o += &alloc::format!("  {:9.1}  {}\n", t.duration_since(t0).as_secs_f64() * 1e3, e);
            }
        }
    }
    o
}
