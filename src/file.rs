//! A finished recording: only the full-context pass, piece by piece.
//!
//! Silero VAD marks speech over the whole file first. Then each piece runs from the end of the last one to the end of the sentence: a pause where
//! the end-of-turn head says the speaker has finished (asked at 0.24 s into each pause, as live), or 3 s of silence; at
//! most 20 s. It is decoded with the live session's pause compression and left context (a piece the head ended: from
//! the encoder output the head read, `next_here`); a piece cut at 20 s keeps
//! its words up to the last . ? ! (else up to its longest pause) and the rest is decoded again with the next piece,
//! as the live session does.
//!
//! With one language (and threads: std, not wasm), a piece that ends a sentence is decoded on a second thread while
//! the next piece is scanned, and the audio's last piece beside the one before it, its closing end-of-turn check beside
//! its own decode: the same words as one piece at a time (`TINYASR_FILE_SERIAL=1`, for tests), sooner.

use alloc::format;
use alloc::vec::Vec;

use crate::model::Token;

use crate::session::{CAP, FR, PAD, SR, close, compress, longest_pause, open_end};
use crate::text::{W, balance_quotes, cap, end_mark, heard_until, is_end, show_quotes, spans, trim_trail, units, words};
use crate::vad::CHUNK;
use crate::{Models, Word, allowed};

/// Frames of silence that end a sentence.
const LONG: usize = 75;

/// Recognition of a whole recording; an iterator over its pieces' final words, in order.
pub struct Transcription<'m> {
    m: &'m Models,
    audio: Vec<f32>, // whole frames
    vf: Vec<bool>,
    lang: usize,
    langs: Vec<usize>, // places among the model's languages; the recognizer picks among them for each piece
    beam: usize,
    open0: usize, // frame where the next piece starts
    ctx: usize,   // frames of left context for it
    ended: bool,
    last_end: f64, // end of the last word given out (s)
    #[cfg(feature = "std")]
    host: Option<crate::host::Host>, // the host's encoder for this file's full-context passes
    pending: Option<(Piece, Option<Decoded>)>, // the next piece, scanned (and, the last one, decoded) beside a decode
}

/// A piece's tokens, the language picked and the frame map.
type Decoded = (Vec<Token>, Option<usize>, Vec<i64>);

impl<'m> Transcription<'m> {
    /// `audio`: 16 kHz. `langs`: as for [`crate::Session::new`] (with several, the recognizer picks for each piece).
    /// `beam`: beam width of the decoding ([`crate::DEFAULT_BEAM`]; 1: greedy, fastest).
    pub fn new(m: &'m Models, audio: &[f32], langs: &[&str], beam: usize) -> Transcription<'m> {
        let mut a = audio.to_vec();
        a.resize(a.len().div_ceil(FR as usize) * FR as usize, 0.0);
        // speech flags per 40 ms frame, from p > vad_on until p <= vad_off (as live): every chunk's probability at
        // once, as the chunks one by one give them
        let (vad_on, vad_off) = (m.asr.vad_on, m.asr.vad_off);
        let probs = m.with_threads(|| m.vad.probs(&a));
        let mut vf = Vec::with_capacity(a.len() / FR as usize);
        let (mut on, mut done, mut k) = (false, 0, 0);
        for f in 0..a.len() / FR as usize {
            let end = (f + 1) * FR as usize;
            while done + CHUNK <= end {
                let p = probs[k];
                k += 1;
                on = p > vad_on || (on && p > vad_off);
                done += CHUNK;
            }
            vf.push(on);
        }
        let langs = allowed(m, langs);
        Transcription {
            m,
            audio: a,
            vf,
            lang: langs[0],
            langs,
            beam: beam.max(1),
            open0: 0,
            ctx: 0,
            ended: true,
            last_end: 0.0,
            #[cfg(feature = "std")]
            host: None,
            pending: None,
        }
    }

    /// Every full-context encode of this file goes to `host` first (`tinyasr_file_set_encoder`); None: tinyasr's own.
    #[cfg(feature = "std")]
    #[cfg_attr(not(feature = "c-api"), allow(dead_code))]
    pub(crate) fn set_host(&mut self, host: Option<crate::host::Host>) {
        self.host = host;
    }

    /// The language's code (with several: of the last piece).
    pub fn lang(&self) -> &str {
        self.m.code(self.lang)
    }

    /// Audio length (s).
    pub fn duration(&self) -> f32 {
        self.audio.len() as f32 / SR as f32
    }

    /// Where the next piece starts (s): progress.
    pub fn position(&self) -> f32 {
        (self.open0 as i64 * FR) as f32 / SR as f32
    }

    /// The words out, timed by [`spans`] from the last word given out.
    fn out(&mut self, ws: &[W]) -> Vec<Word> {
        let vf = &self.vf;
        let ws = units(ws.to_vec(), self.m.asr.langs[self.lang].units); // Khmer syllables, Chinese characters
        let sp = spans(&ws, self.last_end, |f| usize::try_from(f).ok().and_then(|i| vf.get(i).copied()));
        if let Some(&(_, e)) = sp.last() {
            self.last_end = e as f64;
        }
        ws.into_iter().zip(sp).map(|(w, (start, end))| Word { text: show_quotes(w.w, &self.m.asr.langs[self.lang]), start, end, join: w.join }).collect()
    }
}

impl Iterator for Transcription<'_> {
    type Item = Vec<Word>;

    fn next(&mut self) -> Option<Vec<Word>> {
        let m = self.m;
        #[cfg(feature = "std")]
        {
            let host = self.host;
            crate::host::with(host, || m.with_threads(|| self.next_here()))
        }
        #[cfg(not(feature = "std"))]
        m.with_threads(|| self.next_here())
    }
}

/// A piece the scan found, not decoded yet.
struct Piece {
    a: usize,     // first frame of the audio it is decoded from (with its left context)
    b: usize,     // the frame it ends at
    open0: usize, // where its own words start
    quiet: usize, // frames of silence at its end
    end: bool,    // a sentence end (the end-of-turn head, or 3 s of silence)
    full: bool,   // cut at CAP: where the next piece starts depends on its words
    last: bool,   // the audio ends inside it
    heard: Option<f64>,                         // where the audio the head read stops (s)
    pre: Option<(Vec<i64>, (Vec<f32>, usize))>, // the frame map and encoder output the head read
    closing: Option<Option<f32>>,               // the last piece: its closing end-of-turn P, computed beside its decode
}

/// A decoding thread runs at the caller's priority (on Apple a new thread gets the default QoS otherwise, and may run on
/// an efficiency core while the caller waits for it). Every caller of a file is user-initiated.
#[cfg(all(feature = "std", not(target_family = "wasm")))]
#[allow(unsafe_code)]
fn match_priority() {
    #[cfg(target_vendor = "apple")]
    {
        unsafe extern "C" {
            fn pthread_set_qos_class_self_np(qos: u32, relative: i32) -> i32;
        }
        // SAFETY: sets this thread's own QoS class; no memory is touched.
        unsafe {
            pthread_set_qos_class_self_np(0x19, 0); // QOS_CLASS_USER_INITIATED
        }
    }
}

impl Transcription<'_> {
    /// Pieces decode beside the scan: one language, threads (std, not wasm), not `TINYASR_FILE_SERIAL`.
    fn pipelined(&self) -> bool {
        #[cfg(all(feature = "std", not(target_family = "wasm")))]
        {
            self.langs.len() == 1 && std::env::var_os("TINYASR_FILE_SERIAL").is_none()
        }
        #[cfg(not(all(feature = "std", not(target_family = "wasm"))))]
        {
            false
        }
    }

    /// From `open0` (with `ctx` frames of left context) to the end of the next sentence; None at the end of the audio.
    fn scan_piece(&self) -> Option<Piece> {
        let n = self.vf.len();
        // one language: when the end-of-turn head ends the sentence, the piece is decoded from the encoder output the
        // head has just read: one encoder pass, not two. That audio ends 0.24 s into the pause, with no silence added
        // (the head needs it so: with 0.8 s more silence heard, its P falls from ~0.95 to ~0.4); the words come out
        // the same or better (FLEURS, LibriSpeech, Golos, VOA: WER within +-0.3 of decoding the piece again with the
        // silence added, no last words lost)
        let share = self.langs.len() == 1 && self.m.asr.has_head();
        let first = (self.open0..n).find(|&i| self.vf[i])?;
        // the piece: up to 3 s of silence, at most CAP of audio from its first speech
        let cap_end = first + (CAP / FR) as usize;
        let (mut b, mut quiet, mut eou) = (first, 0, false);
        let mut pre = None; // the frame map and encoder output the head read
        let mut heard = None; // and where its audio stops (s)
        while b < n && b < cap_end && quiet < LONG {
            quiet = if self.vf[b] { 0 } else { quiet + 1 };
            b += 1;
            // 0.24 s into a pause: has the speaker finished? (the turn so far, <= 30 s; ended at 0.48 s of silence)
            if quiet == 6 && self.m.asr.has_head() && self.vf[b..(b + 6).min(n)].iter().all(|v| !v) {
                let p = if share && self.ctx == 0 {
                    // the turn as a decoding hears it (long silences cut), up to this point of the pause
                    let (mut x, map) = compress(&self.audio[self.open0 * FR as usize..b * FR as usize], &self.vf[self.open0..b], self.open0 as i64);
                    x.truncate(map.len() * FR as usize);
                    let e = self.m.asr.encode_audio(&x, self.lang);
                    let p = e.as_ref().and_then(|(enc, te)| self.m.asr.head_on(enc, *te, self.lang).1);
                    if p.is_some_and(|p| p > 0.5) {
                        pre = e.map(|e| (map, e));
                        heard = Some((b as i64 * FR) as f64 / SR as f64);
                    }
                    p
                } else {
                    let from = self.open0.max(b.saturating_sub(750));
                    self.m.eou(&self.audio[from * FR as usize..b * FR as usize], self.lang)
                };
                if p.is_some_and(|p| p > 0.5) {
                    b = (b + 6).min(n);
                    eou = true;
                    break;
                }
            }
        }
        let end = eou || quiet >= LONG; // the sentence is over: a dot if the model wrote none
        let full = !end && b >= cap_end && b < n; // cut short: more speech may follow
        let last = !end && b >= n; // the audio ends inside the sentence
        Some(Piece { a: self.open0.saturating_sub(self.ctx), b, open0: self.open0, quiet, end, full, last, heard, pre, closing: None })
    }

    /// A piece's tokens, the language picked and the frame map. Reads only the models and the audio, so it may run on
    /// another thread.
    #[allow(clippy::too_many_arguments)]
    fn decode(m: &Models, audio: &[f32], vf: &[bool], langs: &[usize], lang: usize, beam: usize, a: usize, b: usize,
              pre: Option<(Vec<i64>, (Vec<f32>, usize))>) -> Decoded {
        match pre {
            Some((map, (enc, te))) => (m.asr.search(&enc, te, lang, beam, false), Some(lang), map),
            None => {
                let (x, map) = compress(&audio[a * FR as usize..b * FR as usize], &vf[a..b], a as i64);
                let (tk, picked) = m.full(&x, langs, beam, false);
                (tk, picked, map)
            }
        }
    }

    /// A piece decoded here, alone.
    fn decode_here(&self, pc: &mut Piece) -> Decoded {
        let pre = pc.pre.take();
        Self::decode(self.m, &self.audio, &self.vf, &self.langs, self.lang, self.beam, pc.a, pc.b, pre)
    }

    /// The closing end-of-turn P of a piece the audio ends inside (as live: the turn with at least 0.24 s of silence
    /// after it). Reads only the models and the audio, so it may run on another thread.
    fn closing_p(m: &Models, audio: &[f32], lang: usize, open0: usize, b: usize, quiet: usize) -> Option<f32> {
        let from = open0.max(b.saturating_sub(750));
        let mut turn = audio[from * FR as usize..b * FR as usize].to_vec();
        turn.resize(turn.len() + (PAD as usize - quiet.min(PAD as usize)) * FR as usize, 0.0);
        m.eou(&turn, lang)
    }

    /// The audio's last piece, decoded with its closing end-of-turn check beside it (`closing` set; one language).
    #[cfg(all(feature = "std", not(target_family = "wasm")))]
    fn decode_last(&self, pc: &mut Piece) -> Decoded {
        let pre = pc.pre.take();
        let (m, audio, vf, langs, lang, beam, host) = (self.m, &self.audio, &self.vf, &self.langs, self.lang, self.beam, self.host);
        let (a, b, open0, quiet) = (pc.a, pc.b, pc.open0, pc.quiet);
        let (d, p) = std::thread::scope(|s| {
            let h = s.spawn(move || {
                match_priority();
                crate::host::with(host, || Self::closing_p(m, audio, lang, open0, b, quiet))
            });
            let d = Self::decode(m, audio, vf, langs, lang, beam, a, b, pre);
            (d, h.join().unwrap())
        });
        pc.closing = Some(p);
        d
    }

    #[cfg(not(all(feature = "std", not(target_family = "wasm"))))]
    fn decode_last(&self, pc: &mut Piece) -> Decoded {
        self.decode_here(pc)
    }

    /// A piece that ends a sentence (where the next one starts does not depend on its words), decoded on a second
    /// thread while the next piece is scanned here; that one, if the audio ends inside it, is decoded here too.
    #[cfg(all(feature = "std", not(target_family = "wasm")))]
    fn decode_beside_next(&mut self, pc: &mut Piece) -> Decoded {
        let pre = pc.pre.take();
        // as `finish` will set them: the next piece starts at the end of this one, with no left context
        self.open0 = pc.b.max(pc.open0 + 1);
        self.ctx = 0;
        let (m, langs, lang, beam, a, b, host) = (self.m, &self.langs, self.lang, self.beam, pc.a, pc.b, self.host);
        let (audio, vf) = (&self.audio, &self.vf);
        let this = &*self;
        let (d, next) = std::thread::scope(|s| {
            let h = s.spawn(move || {
                match_priority();
                crate::host::with(host, || Self::decode(m, audio, vf, langs, lang, beam, a, b, pre))
            });
            let next = this.scan_piece().map(|mut nx| {
                if nx.last {
                    let d = this.decode_last(&mut nx);
                    (nx, Some(d))
                } else {
                    (nx, None)
                }
            });
            (h.join().unwrap(), next)
        });
        self.pending = next;
        d
    }

    #[cfg(not(all(feature = "std", not(target_family = "wasm"))))]
    fn decode_beside_next(&mut self, pc: &mut Piece) -> Decoded {
        self.decode_here(pc)
    }

    /// The piece's words, where the next piece starts and its left context.
    fn finish(&mut self, pc: &Piece, tk: Vec<Token>, picked: Option<usize>, map: Vec<i64>) -> (Vec<W>, usize, usize) {
        if let Some(l) = picked {
            self.lang = l;
        }
        let tk: Vec<Token> = tk.iter().map(|t| Token { frame: map[(t.frame as usize).min(map.len() - 1)] as u32, ..*t }).collect();
        // the left context's own words are dropped
        let o0 = (pc.open0 as i64 * FR) as f64 / SR as f64 - 0.02;
        let mut ws: Vec<W> = words(&self.m.asr.pieces, &tk, 0.0).into_iter().filter(|w| w.t >= o0).collect();
        if let (Some(t), Some(w)) = (pc.heard, ws.last_mut()) {
            heard_until(w, t);
        }
        let (keep, next, ctx) = if !pc.full || ws.len() < 2 {
            // a sentence end or the end of the audio
            if pc.end {
                if let Some(last) = ws.last_mut() {
                    if !is_end(&last.w, &self.m.asr.langs[self.lang]) {
                        last.w = format!("{}{}", trim_trail(&last.w, &self.m.asr.langs[self.lang]), end_mark(&self.m.asr.langs[self.lang]));
                    }
                }
            } else if pc.last && ws.last().is_some_and(|w| open_end(&w.w, &self.m.asr.langs[self.lang])) {
                // the audio ends inside the sentence, with no mark or a plain full stop: the end-of-turn head (as
                // live, on the turn with at least 0.24 s of silence after it) gives a full stop if the speaker had
                // finished, "..." if not
                let p = match pc.closing {
                    Some(p) => p,
                    None => Self::closing_p(self.m, &self.audio, self.lang, pc.open0, pc.b, pc.quiet),
                };
                if let (Some(p), Some(w)) = (p, ws.last_mut()) {
                    w.w = close(&w.w, p > 0.5, &self.m.asr.langs[self.lang]);
                }
            }
            (ws.len(), pc.b, 0)
        } else if let Some(j) = (0..ws.len() - 1).rev().find(|&j| is_end(&ws[j].w, &self.m.asr.langs[self.lang])) {
            (j + 1, cut(&ws, j), (SR / FR) as usize)
        } else {
            let j = longest_pause(&ws).unwrap_or(ws.len() - 2);
            (j + 1, cut(&ws, j), (4 * SR / FR) as usize)
        };
        let next = next.max(pc.open0 + 1);
        ws.truncate(keep);
        (ws, next, ctx)
    }

    fn next_here(&mut self) -> Option<Vec<Word>> {
        let pipelined = self.pipelined();
        loop {
            let (mut pc, done) = match self.pending.take() {
                Some(p) => p,
                None => (self.scan_piece()?, None),
            };
            let (tk, picked, map) = if let Some(d) = done {
                d
            } else if pipelined && pc.last {
                self.decode_last(&mut pc)
            } else if pipelined && !pc.full {
                self.decode_beside_next(&mut pc)
            } else {
                self.decode_here(&mut pc)
            };
            let (mut ws, next, ctx) = self.finish(&pc, tk, picked, map);
            self.open0 = next;
            self.ctx = ctx;
            if ws.is_empty() {
                continue;
            }
            let ended = is_end(&ws[ws.len() - 1].w, &self.m.asr.langs[self.lang]);
            if self.ended {
                ws[0].w = cap(&ws[0].w);
            }
            let out = self.out(&balance_quotes(ws));
            self.ended = ended;
            return Some(out);
        }
    }
}

/// Frame halfway between word j and j + 1.
fn cut(ws: &[W], j: usize) -> usize {
    ((ws[j].te + ws[j + 1].t) / 2.0 / 0.04 + 0.5) as usize
}
