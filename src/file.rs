//! A finished recording: only the full-context pass, piece by piece.
//!
//! Silero VAD marks speech, 8 s at a time, as far as the pieces need it (`Speech`). Each piece runs from the end of the last one to the end of the sentence: a pause where
//! the end-of-turn head says the speaker has finished (asked at 0.24 s into each pause, as live), or 3 s of silence; at
//! most 25 s. It is decoded with the live session's pause compression (a piece the head ended: from the encoder output
//! the head read, `next_here`). After a piece cut at 25 s the next one starts 6 s before the cut, whatever the words;
//! the earlier piece's words before the seam (`seam`: its last sentence end in its last 5 s but one, else its largest
//! pause in its last 2 s but one, else a second before the cut) are kept and the later one's from the seam on, and
//! the next scan asks the end-of-turn head only at pauses past the cut. The beam search adds 0.2 per written token in
//! its comparisons (a live session: 0).
//!
//! `TINYASR_FILE_LEGACY=1` (tests): a file as before, as the live session cuts: at most 20 s, no bonus, and a piece
//! cut at 20 s keeps its words up to the last . ? ! (else up to its longest pause), the rest decoded again with the
//! next piece with left context.
//!
//! With one language (and threads: std, not wasm), a piece that ends a sentence or is cut at the cap (not legacy) is
//! decoded on a second thread while the next piece is scanned, and the audio's last piece and one cut at the cap
//! beside the one before it, the last one's closing end-of-turn check beside its own decode: the same words as one
//! piece at a time (`TINYASR_FILE_SERIAL=1`, for tests), sooner.

use alloc::format;
use alloc::vec::Vec;

use crate::model::{LangInfo, Token};

use crate::session::{CAP, FR, PAD, SR, close, compress, longest_pause, open_end};
use crate::text::{W, balance_quotes, cap, end_mark, heard_until, is_end, show_quotes, spans, trim_trail, units, words};
use crate::vad::{BLOCK, CHUNK, Vad, VadState};
use crate::{Models, Word, allowed};

/// Frames of silence that end a sentence.
const LONG: usize = 75;

/// A file's pieces: at most 25 s of audio from their first speech (a live session's and legacy: `CAP`, 20 s).
const FILE_CAP: i64 = 25 * SR;

/// Frames of overlap after a piece cut at the cap: the next piece starts 6 s before the cut.
const OVERLAP: usize = (6 * SR / FR) as usize;

/// Frames of a long recording (5 min): what is best for a message's speed gives way to memory (`decode_last`).
#[cfg(all(feature = "std", not(target_family = "wasm")))]
const LONG_FILE: usize = (300 * SR / FR) as usize;

/// What the beam search adds per written token in a file's comparisons (`Model::search`).
const BONUS: f32 = 0.2;

/// `TINYASR_FILE_LEGACY=1` (tests): a file's pieces as before, 20 s, no overlap, no bonus.
fn legacy() -> bool {
    #[cfg(feature = "std")]
    {
        std::env::var_os("TINYASR_FILE_LEGACY").is_some()
    }
    #[cfg(not(feature = "std"))]
    {
        false
    }
}

/// Recognition of a whole recording; an iterator over its pieces' final words, in order.
pub struct Transcription<'m> {
    m: &'m Models,
    speech: Speech,
    lang: usize,
    langs: Vec<usize>, // places among the model's languages; the recognizer picks among them for each piece
    beam: usize,
    cap: usize,             // frames a piece may last from its first speech
    overlap: Option<usize>, // frames the next piece starts before a cut at the cap (None: legacy)
    bonus: f32,             // the search's per written token
    open0: usize, // frame where the next piece starts
    ctx: usize,   // frames of left context for it
    floor: usize,      // the last seam: no later piece gives words before it
    check_from: usize, // the scan asks the end-of-turn head only at pauses after this frame (the last cut at the cap)
    ended: bool,
    last_end: f64, // end of the last word given out (s)
    #[cfg(feature = "std")]
    host: Option<crate::host::Host>, // the host's encoder for this file's full-context passes
    pending: Option<(Piece, Option<Decoded>)>, // the next piece, scanned (and, the last one, decoded) beside a decode
    para: crate::tinypar::ParaState,
    ahead: alloc::collections::VecDeque<(Vec<Word>, usize)>, // pieces decoded ahead (4) while a paragraph model is set
    eof: bool,
}

/// A piece's tokens, the language picked and the frame map.
type Decoded = (Vec<Token>, Option<usize>, Vec<i64>);

/// The VAD hysteresis a pack without its own thresholds has (TZF7's `vad_on` / `vad_off` default), for a recording's
/// speech made before any pack is known.
pub(crate) const DEFAULT_VAD_ON: f32 = 0.5;
pub(crate) const DEFAULT_VAD_OFF: f32 = 0.35;

/// A recording's audio (whole 40 ms frames) and its speech flags per frame (Silero VAD, from p > vad_on until
/// p <= vad_off, as live): what a file starts from. [`Transcription::new`] makes it with the pack's VAD and thresholds and
/// hears the audio as the pieces need it, so a long recording's first words do not wait for all of it;
/// [`crate::SpeechVad`] makes it before the pack and the language are known (a message: beside its language ID), heard
/// to the end, with the default thresholds (0.5 / 0.35), the same flags for every pack that sets none.
pub struct Speech {
    audio: Vec<f32>,
    vf: Vec<bool>, // as far as heard
    st: VadState,  // where the VAD is: its state, the chunks heard, whether it is in speech
    chunks: usize,
    on: bool,
    vad_on: f32,
    vad_off: f32,
}

impl Speech {
    /// `audio` (16 kHz) padded to whole frames, nothing heard yet. `vad_on` / `vad_off`: the pack's thresholds
    /// (`Models::asr`; [`DEFAULT_VAD_ON`] / [`DEFAULT_VAD_OFF`] where no pack is known yet).
    pub(crate) fn of(audio: &[f32], vad_on: f32, vad_off: f32) -> Speech {
        let whole = audio.len().div_ceil(FR as usize) * FR as usize;
        let mut a = Vec::with_capacity(whole); // (resized after `to_vec`, it would grow to twice the recording)
        a.extend_from_slice(audio);
        a.resize(whole, 0.0);
        Speech { audio: a, vf: Vec::with_capacity(whole / FR as usize), st: VadState::new(), chunks: 0, on: false, vad_on, vad_off }
    }

    /// All frames.
    fn frames(&self) -> usize {
        self.audio.len() / FR as usize
    }

    /// Hears on until frame `to` (or the end), whole blocks of the VAD at a time: the flags do not depend on how far
    /// each call goes.
    pub(crate) fn hear(&mut self, vad: &Vad, to: usize) {
        let to = to.min(self.frames());
        while self.vf.len() < to {
            let t = crate::prof::start();
            let left = &self.audio[self.chunks * CHUNK..];
            let probs = vad.next_probs(&mut self.st, &left[..left.len().min(BLOCK * CHUNK)]);
            crate::prof::aux(crate::prof::VAD, probs.len() * CHUNK / 16);
            for p in probs {
                self.chunks += 1;
                // the frames that end before this chunk does
                while (self.vf.len() + 1) * (FR as usize) < self.chunks * CHUNK {
                    self.vf.push(self.on);
                }
                self.on = p > self.vad_on || (self.on && p > self.vad_off);
            }
            if self.audio.len() - self.chunks * CHUNK < CHUNK {
                self.vf.resize(self.frames(), self.on);
            }
            crate::prof::stop(crate::prof::VAD, t);
            crate::prof::event(|| format!("heard to {:.2} s", self.vf.len() as f64 * 0.04));
        }
    }

    /// Hears as far as the piece that starts at frame `from` may need: to its first speech, `cap` frames on from it, and
    /// a second more (pauses are looked into past their end).
    fn hear_piece(&mut self, vad: &Vad, from: usize, cap: usize) {
        let mut at = from;
        while at < self.frames() {
            self.hear(vad, at + 1);
            match self.vf[at..].iter().position(|v| *v) {
                Some(i) => return self.hear(vad, at + i + cap + (SR / FR) as usize),
                None => at = self.vf.len(),
            }
        }
    }

    /// The flags (tests).
    #[cfg(test)]
    pub(crate) fn flags(&self) -> &[bool] {
        &self.vf
    }
}

impl<'m> Transcription<'m> {
    /// `audio`: 16 kHz. `langs`: as for [`crate::Session::new`] (with several, the recognizer picks for each piece).
    /// `beam`: beam width of the decoding ([`crate::DEFAULT_BEAM`]; 1: greedy, fastest).
    pub fn new(m: &'m Models, audio: &[f32], langs: &[&str], beam: usize) -> Transcription<'m> {
        Transcription::with_speech(m, Speech::of(audio, m.asr.vad_on, m.asr.vad_off), langs, beam)
    }

    /// As [`Transcription::new`], from the recording's [`Speech`] made already (the VAD doesn't run again on what it has
    /// heard).
    pub fn with_speech(m: &'m Models, speech: Speech, langs: &[&str], beam: usize) -> Transcription<'m> {
        let langs = allowed(m, langs);
        let legacy = legacy();
        Transcription {
            m,
            speech,
            lang: langs[0],
            langs,
            beam: beam.max(1),
            cap: ((if legacy { CAP } else { FILE_CAP }) / FR) as usize,
            overlap: (!legacy).then_some(OVERLAP),
            bonus: if legacy { 0.0 } else { BONUS },
            open0: 0,
            ctx: 0,
            floor: 0,
            check_from: 0,
            ended: true,
            last_end: 0.0,
            #[cfg(feature = "std")]
            host: None,
            pending: None,
            para: crate::tinypar::ParaState::new(),
            ahead: alloc::collections::VecDeque::new(),
            eof: false,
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
        self.speech.audio.len() as f32 / SR as f32
    }

    /// Where the next piece starts (s): progress.
    pub fn position(&self) -> f32 {
        (self.open0 as i64 * FR) as f32 / SR as f32
    }

    /// The words out, timed by [`spans`] from the last word given out.
    fn out(&mut self, ws: &[W]) -> Vec<Word> {
        let vf = &self.speech.vf;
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
        let Some(para) = &m.para else {
            return self.piece();
        };
        // up to 4 pieces ahead (~10-16 sentences): the paragraph model reads what comes after a boundary too. A piece it
        // is not asked about (a recording's first ~300 characters) goes out at once: the same words, sooner
        while !self.eof && self.ahead.len() < 5 && self.ahead.front().is_none_or(|(w, _)| self.para.reads_lookahead(w)) {
            match self.piece() {
                Some(w) => self.ahead.push_back((w, self.lang)),
                None => self.eof = true,
            }
        }
        let (words, lang) = self.ahead.pop_front()?;
        let after: Vec<Word> = self.ahead.iter().flat_map(|(w, _)| w.iter().cloned()).collect();
        let after = crate::tinypar::ParaState::split_texts(&after);
        Some(self.para.format_piece(para, words, &after, m.code(lang)))
    }
}

impl Transcription<'_> {
    /// The next piece's words, as the recognizer gives them.
    fn piece(&mut self) -> Option<Vec<Word>> {
        let m = self.m;
        crate::prof::time(crate::prof::NEXT, || {
            #[cfg(feature = "std")]
            {
                let host = self.host;
                crate::host::with(host, || m.with_threads(|| self.next_here()))
            }
            #[cfg(not(feature = "std"))]
            m.with_threads(|| self.next_here())
        })
    }
}

/// A piece the scan found, not decoded yet.
struct Piece {
    a: usize,     // first frame of the audio it is decoded from (with its left context)
    b: usize,     // the frame it ends at
    open0: usize, // where its own words start
    quiet: usize, // frames of silence at its end
    end: bool,    // a sentence end (the end-of-turn head, or 3 s of silence)
    full: bool,   // cut at the cap: the next piece starts the overlap before its end (legacy: after its kept words)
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
        let st = crate::prof::start();
        let r = self.scan_piece_();
        crate::prof::stop(crate::prof::SCAN, st);
        r
    }

    fn scan_piece_(&self) -> Option<Piece> {
        let n = self.speech.frames();
        // one language: when the end-of-turn head ends the sentence, the piece is decoded from the encoder output the
        // head has just read: one encoder pass, not two. That audio ends 0.24 s into the pause, with no silence added
        // (the head needs it so: with 0.8 s more silence heard, its P falls from ~0.95 to ~0.4); the words come out
        // the same or better (FLEURS, LibriSpeech, Golos, VOA: WER within +-0.3 of decoding the piece again with the
        // silence added, no last words lost)
        let share = self.langs.len() == 1 && self.m.asr.has_head();
        // (heard far enough: `hear_piece`)
        let first = (self.open0..self.speech.vf.len()).find(|&i| self.speech.vf[i])?;
        crate::prof::event(|| format!("scan from {:.2} s", self.open0 as f64 * 0.04));
        // the piece: up to 3 s of silence, at most the cap of audio from its first speech
        let cap_end = first + self.cap;
        let (mut b, mut quiet, mut eou) = (first, 0, false);
        let mut pre = None; // the frame map and encoder output the head read
        let mut heard = None; // and where its audio stops (s)
        while b < n && b < cap_end && quiet < LONG {
            quiet = if self.speech.vf[b] { 0 } else { quiet + 1 };
            b += 1;
            // 0.24 s into a pause: has the speaker finished? (the turn so far, <= 30 s; ended at 0.48 s of silence;
            // after a cut at the cap only past it: a pause in the overlap was asked already, for the longer turn)
            if quiet == 6 && b > self.check_from && self.m.asr.has_head() && self.speech.vf[b..(b + 6).min(n)].iter().all(|v| !v) {
                let shared = share && self.ctx == 0;
                let p = if shared {
                    // the turn as a decoding hears it (long silences cut), up to this point of the pause
                    let (mut x, map) = compress(&self.speech.audio[self.open0 * FR as usize..b * FR as usize], &self.speech.vf[self.open0..b], self.open0 as i64);
                    x.truncate(map.len() * FR as usize);
                    let es = crate::prof::start();
                    let e = self.m.asr.encode_audio(&x, self.lang);
                    let p = e.as_ref().and_then(|(enc, te)| self.m.asr.head_on(enc, *te, self.lang).1);
                    crate::prof::stop(crate::prof::EOU_SHARED, es);
                    crate::prof::aux(crate::prof::EOU_SHARED, x.len() / 16);
                    if p.is_some_and(|p| p > 0.5) {
                        pre = e.map(|e| (map, e));
                        heard = Some((b as i64 * FR) as f64 / SR as f64);
                    }
                    p
                } else {
                    let from = self.open0.max(b.saturating_sub(750));
                    crate::prof::aux(crate::prof::EOU_FRESH, (b - from) * 40);
                    crate::prof::time(crate::prof::EOU_FRESH, || self.m.eou(&self.speech.audio[from * FR as usize..b * FR as usize], self.lang))
                };
                crate::prof::event(|| format!("eou at {:.2} s: p {:?} ({})", b as f64 * 0.04, p, if shared { "shared" } else { "fresh" }));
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
        crate::prof::event(|| format!("scan done: {:.2}-{:.2} s{}", self.open0 as f64 * 0.04, b as f64 * 0.04, if end { " end" } else if full { " FULL" } else if last { " LAST" } else { "" }));
        Some(Piece { a: self.open0.saturating_sub(self.ctx), b, open0: self.open0, quiet, end, full, last, heard, pre, closing: None })
    }

    /// A piece's tokens, the language picked and the frame map. Reads only the models and the audio, so it may run on
    /// another thread.
    #[allow(clippy::too_many_arguments)]
    fn decode(m: &Models, audio: &[f32], vf: &[bool], langs: &[usize], lang: usize, beam: usize, bonus: f32, a: usize,
              b: usize, pre: Option<(Vec<i64>, (Vec<f32>, usize))>) -> Decoded {
        crate::prof::event(|| format!("decode {:.2}-{:.2} s{}", a as f64 * 0.04, b as f64 * 0.04, if pre.is_some() { " (search only)" } else { "" }));
        let d = match pre {
            Some((map, (enc, te))) => {
                crate::prof::aux(crate::prof::SEARCH_SHARED, te);
                (crate::prof::time(crate::prof::SEARCH_SHARED, || m.asr.search(&enc, te, lang, beam, false, bonus)), Some(lang), map)
            }
            None => {
                let (x, map) = compress(&audio[a * FR as usize..b * FR as usize], &vf[a..b], a as i64);
                crate::prof::aux(crate::prof::FULL, x.len() / 16);
                let (tk, picked) = crate::prof::time(crate::prof::FULL, || m.full(&x, langs, beam, false, bonus));
                (tk, picked, map)
            }
        };
        crate::prof::event(|| format!("decode {:.2}-{:.2} s done ({} tokens)", a as f64 * 0.04, b as f64 * 0.04, d.0.len()));
        d
    }

    /// A piece's full-context encoding made here (`pre`), for its search elsewhere: with one language `decode` of it is
    /// `full`'s own encode and search, the same tokens. Too short to encode: none (its decode then runs `full`).
    #[cfg(all(feature = "std", not(target_family = "wasm")))]
    fn encode_here(&self, pc: &mut Piece) {
        // as `decode` compresses it for `full` (the padding kept: the scan's checks trim it, a decode doesn't)
        let (x, map) = compress(&self.speech.audio[pc.a * FR as usize..pc.b * FR as usize], &self.speech.vf[pc.a..pc.b], pc.a as i64);
        crate::prof::event(|| format!("encode {:.2}-{:.2} s here, its search on the decode thread", pc.a as f64 * 0.04, pc.b as f64 * 0.04));
        if let Some(e) = self.m.asr.encode_audio(&x, self.lang) {
            pc.pre = Some((map, e));
        }
    }

    /// A piece decoded here, alone.
    fn decode_here(&self, pc: &mut Piece) -> Decoded {
        let pre = pc.pre.take();
        Self::decode(self.m, &self.speech.audio, &self.speech.vf, &self.langs, self.lang, self.beam, self.bonus, pc.a, pc.b, pre)
    }

    /// The closing end-of-turn P of a piece the audio ends inside (as live: the turn with at least 0.24 s of silence
    /// after it). Reads only the models and the audio, so it may run on another thread.
    fn closing_p(m: &Models, audio: &[f32], lang: usize, open0: usize, b: usize, quiet: usize) -> Option<f32> {
        let from = open0.max(b.saturating_sub(750));
        let mut turn = audio[from * FR as usize..b * FR as usize].to_vec();
        turn.resize(turn.len() + (PAD as usize - quiet.min(PAD as usize)) * FR as usize, 0.0);
        crate::prof::event(|| "closing check".into());
        crate::prof::aux(crate::prof::CLOSING, turn.len() / 16);
        let p = crate::prof::time(crate::prof::CLOSING, || m.eou(&turn, lang));
        crate::prof::event(|| format!("closing check done (p {p:?})"));
        p
    }

    /// The audio's last piece, decoded with its closing end-of-turn check beside it (`closing` set; one language). A long
    /// recording does without the third pass at once (50 MB): `finish` makes the check if the words need it.
    #[cfg(all(feature = "std", not(target_family = "wasm")))]
    fn decode_last(&self, pc: &mut Piece) -> Decoded {
        if self.speech.frames() > LONG_FILE {
            return self.decode_here(pc);
        }
        let pre = pc.pre.take();
        let (m, audio, vf, langs, lang, beam, bonus, host) = (self.m, &self.speech.audio, &self.speech.vf, &self.langs, self.lang, self.beam, self.bonus, self.host);
        let (a, b, open0, quiet) = (pc.a, pc.b, pc.open0, pc.quiet);
        crate::prof::event(|| format!("last piece {:.2}-{:.2} s decoded here, its closing check on a thread", a as f64 * 0.04, b as f64 * 0.04));
        let (d, p) = std::thread::scope(|s| {
            let h = s.spawn(move || {
                match_priority();
                crate::host::with(host, || Self::closing_p(m, audio, lang, open0, b, quiet))
            });
            let d = Self::decode(m, audio, vf, langs, lang, beam, bonus, a, b, pre);
            let w = crate::prof::start();
            let p = h.join().unwrap();
            crate::prof::stop(crate::prof::WAIT_CLOSING, w);
            (d, p)
        });
        pc.closing = Some(p);
        d
    }

    #[cfg(not(all(feature = "std", not(target_family = "wasm"))))]
    fn decode_last(&self, pc: &mut Piece) -> Decoded {
        self.decode_here(pc)
    }

    /// A piece that ends a sentence or is cut at the cap (not legacy: where the next one starts does not depend on its
    /// words), decoded on a second thread while the next piece is scanned here; that one, if the audio ends inside it
    /// or it is cut at the cap, is decoded here too.
    #[cfg(all(feature = "std", not(target_family = "wasm")))]
    fn decode_beside_next(&mut self, pc: &mut Piece) -> Decoded {
        let pre = pc.pre.take();
        // as `finish` will set them: the next piece starts at the end of this one (cut at the cap: the overlap before
        // it, the end-of-turn head asked only past it), with no left context
        match (pc.full, self.overlap) {
            (true, Some(o)) => {
                self.open0 = pc.b.saturating_sub(o).max(pc.open0 + 1);
                self.check_from = pc.b;
            }
            _ => self.open0 = pc.b.max(pc.open0 + 1),
        }
        self.ctx = 0;
        self.speech.hear_piece(&self.m.vad, self.open0, self.cap);
        let (m, langs, lang, beam, bonus, a, b, host) = (self.m, &self.langs, self.lang, self.beam, self.bonus, pc.a, pc.b, self.host);
        let (audio, vf) = (&self.speech.audio, &self.speech.vf);
        let this = &*self;
        crate::prof::event(|| format!("piece {:.2}-{:.2} s to the decode thread, the next scanned here", a as f64 * 0.04, b as f64 * 0.04));
        let (d, next) = std::thread::scope(|s| {
            let h = s.spawn(move || {
                match_priority();
                crate::host::with(host, || Self::decode(m, audio, vf, langs, lang, beam, bonus, a, b, pre))
            });
            let next = this.scan_piece().map(|mut nx| {
                if nx.last {
                    let d = this.decode_last(&mut nx);
                    (nx, Some(d))
                } else if nx.full && this.overlap.is_some() {
                    // cut at the cap (where the piece after it starts does not depend on its words either): encoded
                    // here, the GPU's calls staying in order, and searched on the decode thread beside the scan after
                    // it, as a sentence-ended piece; not searched here, before that scan and before the words before
                    // it go out (on a phone, 2026-12-04: ~45 ms of a 95 s message's each)
                    this.encode_here(&mut nx);
                    (nx, None)
                } else {
                    (nx, None)
                }
            });
            let w = crate::prof::start();
            let d = h.join().unwrap();
            crate::prof::stop(crate::prof::WAIT_DECODE, w);
            crate::prof::event(|| "decode thread joined".into());
            (d, next)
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
        // the left context's own words are dropped, and those before the last seam
        let o0 = ((pc.open0 as i64 * FR) as f64 / SR as f64 - 0.02).max((self.floor as i64 * FR) as f64 / SR as f64);
        let mut ws: Vec<W> = words(&self.m.asr.pieces, &tk, 0.0).into_iter().filter(|w| w.t >= o0).collect();
        if let (Some(t), Some(w)) = (pc.heard, ws.last_mut()) {
            heard_until(w, t);
        }
        let (keep, next, ctx) = if let (true, Some(o)) = (pc.full, self.overlap) {
            // cut at the cap: the next piece starts o before the cut, whatever the words; this piece's words before
            // the seam are kept, the next one's from it
            let s = seam(&ws, pc.b, o, &self.m.asr.langs[self.lang]);
            let from = pc.b.saturating_sub(o).max(pc.open0 + 1);
            crate::prof::count(crate::prof::CUTS, pc.b.saturating_sub(from) * 40);
            crate::prof::event(|| format!("cut at the cap at {:.2} s: seam {:.2} s, the next piece from {:.2} s", pc.b as f64 * 0.04, s as f64 * 0.04, from as f64 * 0.04));
            let st = (s as i64 * FR) as f64 / SR as f64;
            self.floor = s;
            self.check_from = pc.b;
            (ws.iter().take_while(|w| w.t < st).count(), pc.b.saturating_sub(o), 0)
        } else if !pc.full || ws.len() < 2 {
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
                    None => Self::closing_p(self.m, &self.speech.audio, self.lang, pc.open0, pc.b, pc.quiet),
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
        let (m, pipelined) = (self.m, self.pipelined());
        loop {
            let (mut pc, done) = match self.pending.take() {
                Some(p) => p,
                None => {
                    self.speech.hear_piece(&m.vad, self.open0, self.cap);
                    (self.scan_piece()?, None)
                }
            };
            let (tk, picked, map) = if let Some(d) = done {
                d
            } else if pipelined && pc.last {
                self.decode_last(&mut pc)
            } else if pipelined && (!pc.full || self.overlap.is_some()) {
                self.decode_beside_next(&mut pc)
            } else {
                self.decode_here(&mut pc)
            };
            let fs = crate::prof::start();
            let (mut ws, next, ctx) = self.finish(&pc, tk, picked, map);
            crate::prof::stop(crate::prof::FINISH, fs);
            crate::prof::aux(crate::prof::FINISH, ws.len());
            self.open0 = next;
            self.ctx = ctx;
            if ws.is_empty() {
                continue;
            }
            let ended = is_end(&ws[ws.len() - 1].w, &self.m.asr.langs[self.lang]);
            if self.ended {
                ws[0].w = cap(&ws[0].w);
            }
            let wo = crate::prof::start();
            let out = self.out(&balance_quotes(ws));
            crate::prof::stop(crate::prof::WORDS_OUT, wo);
            crate::prof::aux(crate::prof::WORDS_OUT, out.len());
            crate::prof::event(|| format!("words out ({})", out.len()));
            self.ended = ended;
            return Some(out);
        }
    }
}

/// Frame halfway between word j and j + 1.
fn cut(ws: &[W], j: usize) -> usize {
    ((ws[j].te + ws[j + 1].t) / 2.0 / 0.04 + 0.5) as usize
}

/// Where a piece cut at the cap at frame `b` hands over to the next one, which starts `o` frames before the cut: the
/// cut after its last sentence end in [b - o + 1 s, b - 1 s], else after its largest pause between words in
/// [b - o + 4 s, b - 1 s], else b - 1 s (frames). With the 6 s overlap: its last 5 s but one, its last 2 s but one.
fn seam(ws: &[W], b: usize, o: usize, lang: &LangInfo) -> usize {
    let sec = (SR / FR) as usize;
    let lo = b.saturating_sub(o);
    let pairs = 0..ws.len().saturating_sub(1);
    let in_end = |c: usize| c >= lo + sec && c + sec <= b;
    let in_pause = |c: usize| c >= lo + 4 * sec && c + sec <= b;
    let gap = |j: usize| ws[j + 1].t - ws[j].te;
    pairs.clone().rev().find(|&j| is_end(&ws[j].w, lang) && in_end(cut(ws, j))).map(|j| cut(ws, j))
        .or_else(|| pairs.filter(|&j| in_pause(cut(ws, j))).max_by(|&x, &y| gap(x).total_cmp(&gap(y))).map(|j| cut(ws, j)))
        .unwrap_or(b.saturating_sub(sec))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::LangInfo;

    fn w(text: &str, t: f64, te: f64) -> W {
        W { w: text.into(), t, te, ..W::default() }
    }

    // a piece cut at the cap at frame 625 (25 s), 6 s of overlap: sentence ends in [500, 600], gaps in [575, 600]

    #[test]
    fn seam_takes_the_last_sentence_end_in_its_region() {
        // ends cut at 520 and 600
        let ws = [w("One.", 19.0, 20.7), w("Two", 20.9, 22.0), w("three.", 22.1, 23.9), w("Four", 24.1, 24.8)];
        assert_eq!(cut(&ws, 0), 520);
        assert_eq!(cut(&ws, 2), 600);
        assert_eq!(seam(&ws, 625, 150, &LangInfo::new("en")), 600);
    }

    #[test]
    fn seam_ignores_a_sentence_end_too_early() {
        // an end cut at 490 (before the region); a gap cut at 580
        let ws = [w("One.", 18.0, 19.5), w("two", 19.7, 23.0), w("three", 23.4, 24.6)];
        assert_eq!(cut(&ws, 0), 490);
        assert_eq!(cut(&ws, 1), 580);
        assert_eq!(seam(&ws, 625, 150, &LangInfo::new("en")), 580);
    }

    #[test]
    fn seam_takes_the_largest_gap_late_enough() {
        // gaps cut at 560 (1.0 s, too early), 580 (0.3 s) and 595 (0.5 s)
        let ws = [w("a", 20.0, 21.9), w("b", 22.9, 23.05), w("c", 23.35, 23.55), w("d", 24.05, 24.5)];
        assert_eq!((cut(&ws, 0), cut(&ws, 1), cut(&ws, 2)), (560, 580, 595));
        assert_eq!(seam(&ws, 625, 150, &LangInfo::new("en")), 595);
    }

    /// A recording's speech from the VAD alone (`SpeechVad`, before the pack and the language are known) has the pack's
    /// own flags, on one thread or several, and a file from it writes the same words.
    #[test]
    fn speech_from_the_vad_alone_is_the_packs() {
        let (Some(asr), Some(vad), Some(wav)) = (std::env::var_os("TINYASR_TEST_ASR"), std::env::var_os("TINYASR_TEST_VAD"), std::env::var_os("TINYASR_TEST_SPEECH")) else {
            panic!("TINYASR_TEST_ASR, TINYASR_TEST_VAD, TINYASR_TEST_SPEECH: the pack, silero_vad.onnx and a WAV of speech");
        };
        let (asr, vad, wav) = (std::fs::read(asr).unwrap(), std::fs::read(vad).unwrap(), std::fs::read(wav).unwrap());
        let m = Models::load(crate::Files { asr: &asr, vad: &vad }).unwrap();
        let data = wav.windows(4).position(|w| w == b"data").expect("a WAV data chunk") + 8;
        let a: Vec<f32> = wav[data..].chunks_exact(2).map(|b| i16::from_le_bytes([b[0], b[1]]) as f32 / 32768.0).collect();
        let mut own = Transcription::new(&m, &a, &["en"], 2);
        let alone = crate::SpeechVad::load(&vad).unwrap();
        let mut threaded = crate::SpeechVad::load(&vad).unwrap();
        threaded.set_parallel_for(3, |n, task: &(dyn Fn(usize) + Sync)| {
            std::thread::scope(|s| {
                for i in 0..n {
                    s.spawn(move || task(i));
                }
            })
        });
        for speech in [alone.speech(&a), threaded.speech(&a)] {
            // heard in one go, and as far as asked each time
            for to in [1, 2, 300, 301, usize::MAX] {
                own.speech.hear(&m.vad, to);
                assert_eq!(&speech.flags()[..own.speech.vf.len()], own.speech.flags());
            }
            assert_eq!(own.speech.vf.len(), own.speech.frames());
            assert!(speech.flags().iter().any(|v| *v) && speech.flags().iter().any(|v| !*v), "speech and pauses");
        }
        let words = |f: Transcription| f.flatten().map(|w| (w.text, w.start.to_bits(), w.end.to_bits())).collect::<Vec<_>>();
        let expected = words(Transcription::new(&m, &a, &["en"], 2));
        assert!(!expected.is_empty());
        assert_eq!(words(Transcription::with_speech(&m, threaded.speech(&a), &["en"], 2)), expected);
    }

    #[test]
    fn seam_without_words_is_a_second_before_the_end() {
        let en = LangInfo::new("en");
        assert_eq!(seam(&[], 625, 150, &en), 600);
        assert_eq!(seam(&[w("one", 20.0, 24.9)], 625, 150, &en), 600);
        // words, but no end and no gap in their regions
        assert_eq!(seam(&[w("one", 10.0, 12.0), w("two", 12.2, 24.9)], 625, 150, &en), 600);
    }
}
