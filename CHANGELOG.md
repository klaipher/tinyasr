# tinyasr (Nanogram fork) changelog

Branch `nanogram`, the tinyasr Nanogram builds. Consumers: iOS `third-party/tinyasr/tinyasr` (its BUILD); macOS
through the iOS core (`scripts/build-on-device-speech.sh`); Android `TMessagesProj/jni/tinyasr`
(`prebuild/build_rust_bundle.sh`). Base: dkaraush/tinyasr 5144cc9 (Telegram-Android 13.4.4's pin, library version 7;
58acbfd, Telegram-iOS 13.5's pin, library version 6, before 2026-12-07). How we differ from upstream:
[NANOGRAM-CHANGES.md](NANOGRAM-CHANGES.md).

Newest first. Fork-only commits; entries for new work go on top under `## Unreleased`, then move under their date and
head commit when the app repositories pin them. Commits that change only these two records files get no entry.

## Unreleased

- 2026-12-30: the ARM64, x86-64, ARMv7 and wasm kernels are safe `target_feature` functions over tables whose bounds are
  checked once, with array loads instead of raw pointers (1288d58, f807a13, 758129d). Same results bit for bit; speed on an
  M4 within 1% or better (`sum_diff_sq` -85%). Output buffers of the C API may be uninitialised memory (c5c8818).
- 2026-12-30: `unsafe_code` is forbidden in the pure modules; integer arithmetic is denied in the readers of model
  files, which now check or saturate. Output slices of the C API come from one checked helper, and four unchecked
  indexings in the x86 kernels are iterators. Same output.
- 2026-12-30: the paragraph model's reader (`tinypar.rs`) is under the same arithmetic lint and cuts its header with
  `split_once` instead of offsets; so are the value readers of the recognizer's file, except the one that runs once per
  weight (19% of a load). 12000 mutated files of the three formats give the same result or the same error as before, with
  overflow checks on; loading takes 0.7% more instructions.
- 2026-12-30: a model file whose tensor sizes, next to a size of 0, do not fit together is refused when it is read
  (a3c4d22; before, a build with overflow checks stopped). The header asks for models without any session or file, not only
  without a running one, in `tinyasr_set_para`, `tinyasr_set_threads` and `tinyasr_set_parallel_for` (d8939b3).
- 2026-12-30: the C API refuses a pointer that is misaligned or a length no array can have, instead of building a slice
  from it (5cf1422). Every unsafe block says why it holds, one operation a block, under denied lints (66f8a8a). Same output.
  Release overflow checks stay off: 19 to 28% more instructions with them (M4).
- 2026-12-29, r1230: the C header says how long each buffer is, which pointers may be NULL and which are not kept after the
  call (`counted_by`, nullability, `noescape`, for Clang only; nothing for other compilers). Swift 6.4 then offers bounds-checked
  `Span` calls. No code or ABI change.

- The speedups of version 10 on our version 9 (2026-12-29, r1230; owner decision: we stay on version 9, same packs, same
  C interface). One commit each, after f8b2a9b and ba9af9a of the original project (Dmytro Karaush, GPL-3.0), fitted to
  our host encoder, `SpeechVad`, two-thread file pass and live front-end cache. In all, against the version 9 before
  them (M4, one thread, paired runs, en-ru-uk): files 15 % fewer CPU cycles and 10 % less energy (53.2 -> 45.0 M cycles
  per second of audio; version 10: 45.7), live 13 % and 8 %; Zapformer packs 20 % and 19 % fewer cycles; a 20 min file
  adds 198 MB instead of 813. Word error rate on 40 clips: files 7.28 (7.20 before; 95 % interval of the difference
  -0.08 to +0.25), live 7.41 (7.49). No iPhone was measured. What was left out and why: NANOGRAM-CHANGES.md.
  - 102a126 `fbank.rs`: a frame's spectrum from a 256-point complex FFT; 1 % fewer cycles.
  - 69ed22b `vad.rs`: a recording in blocks of 8 s, not one batch as long as itself: 20 min 813 -> about 190 MB.
    `batched_probs_equal_chunked` passes with `accelerate`: it compared bits, and `cblas_sgemm` rounds by the size of
    the batch (184 000 chunks: at most 2.5e-6 apart, no speech flag differs).
  - 81861b2 `model.rs`: the decoder runs all hypotheses at once, the beam keeps only its best candidates; 1 %.
  - cc3cce2 `kernels/elementwise.rs`: swoosh, silu, sigmoid, softmax and sums of squares on 16 values at a time; a
    value's bits do not depend on its place in the row. Files 3.6 %, live 3 %.
  - ab804de `kernels.rs`, `kernels/sme.rs`: Apple CPUs multiply integer weights with sdot by default
    (`TINYASR_KERNEL=i8mm` selects smmla), two panels at a time for one or two rows, activations quantized with NEON.
    SME2 reads the same layout. Files 9 %, live 8 %; plain NEON (A12) 1 %.
  - c020820 `kernels.rs`: f32 products without Accelerate (Android) in a 5 x 16 kernel written straight to the output;
    7 % in such a build.
  - 4d84157 `gemm_view`: attention reads its matrices in place, Zapformer prepares its position basis once per stack.
    Files 1 %, live 1.4 %, Zapformer packs 3 %.
  - 6eff1d8 Loading converts one tensor's numbers at a time; 6 % less energy to load a pack.
  - afb8d3e `file.rs`: the first words of a recording do not wait for the voice detector to hear all of it: 390 ms
    instead of 560 for 20 min. The paragraph tests read `TINYASR_TEST_PARA` and no longer skip silently.
  - f190921 `file.rs`: a recording over 5 min runs at most two passes at once: 243 -> 198 MB, 2 % longer.
  - 51daf42 `kernels.rs`: the two-panel kernels refuse a bias shorter than the outputs (found in review; no pack can
    reach it, the loader checks the lengths). 439b992: the kernel tests hold on every forced path.
  Checked: `cargo test --release --lib` with all `TINYASR_TEST_*` files, 42 pass with and without `accelerate` in each
  of `TINYASR_KERNEL` unset, neon, dot, i8mm; kernel tests also with `TINYASR_SME=1`, in a debug build and on x86_64.
- int4 weights on plain NEON, the A12 (2026-12-29, r1230, e3117a7): `Lay::Col4`, eight outputs side by side, `mla` into
  int16. The same bits, 13 % fewer instructions for files on that path (an M4 forced to it).
- Integer products on Apple's matrix unit, SME2 (2026-12-29, r1230, 3fd0d20). `tinyasr_set_matrix_unit(1)`, off by
  default: `Quant` products of 2^18 multiply-adds and more run in `src/kernels/sme.rs` (SMOPA; multi-vector SDOT for 1 or
  2 rows of int8 weights) on the same weights, the same bits as the sdot kernel. M4, one thread, on
  against off (paired runs, the Mac loaded): files 28 % fewer cycles and 45 % less energy, live 26 to 34 % and 45 to
  49 %; the same text. No Mac with 8 or more performance cores and no iPhone has run it.
- Live sessions decode the open sentence less often (2026-12-29, r1230). `session.rs`: the wait between re-decodes
  grows with the sentence (a fifth of its length, 0.32 to 0.64 s; `low_cpu` 0.64 to 0.8 s), a re-decode due soon runs
  in an 80 ms gap after a word, none runs after the end-of-turn head said "finished" (the sentence end re-decodes
  anyway), and the sentence end keeps the last pass only if that heard a pause after the last word. `low_cpu` no longer
  searches greedily between sentence ends (greedy wrote phrases nobody said, and they stayed in the text) and leaves
  6x a pass's time between passes (3x before): it is meant for the plain clock, not one at twice the rate.
  `model.rs` `FrontCache`: a re-decode takes over the fbank frames and the front end's later convolution, ConvNeXt
  and output rows of the audio it shares with the last one, bit for bit the same result (integer kernels only).
  A re-decode that leaves out two or more words at the start of the open sentence no longer takes them away, however
  many new words it wrote (`keep_start`; fewer passes made that case lose "бо, будь ласка, сьогодні" for good). It finds
  the place by the word itself, so the same words timed later are not doubled ("Я не знаю. Я не придумав") and no word
  between goes. A sentence's last pass that writes nothing (the beam prefers silence on some noisy speech) is searched
  again greedily if words were said; with fewer passes before it that left the stream's half of a word ("ton" for
  "tonight"). A sentence's end no longer adds the stream's copy of the last word ("the whole way. way.", upstream too),
  and the end of the audio keeps the stream's words when both searches write nothing. With the streaming tail dropped
  the end-of-turn head's time counts 3x in `low_cpu`, like the pass's, not 6x.
  File transcription is byte for byte as before.
  The saving depends on the speed of the device, because the gap rule already limited a slow one: 46% fewer
  instructions at M4 speed, 39% at half of it, 19% at a quarter, 9% at a sixth; `low_cpu` 14%, 20% and 27% at the first
  three. Word error rate as before within noise. The numbers and their cost are in NANOGRAM-CHANGES.md, "Cheaper live
  sessions". Checked: `cargo test --release --lib` with the `TINYASR_TEST_*` files, 36 pass; with `--features
  accelerate` 35, `batched_probs_equal_chunked` fails as it did before (seventh digit).
- Upstream 70dc778 merged (2026-12-26, r1226): library version 9, the commit Telegram-Android 13.4.6 pins. New: an
  optional paragraph model (`tinyasr_set_para`, `models/tinypar.tpar.gz`; the "replace" event comes only when it is
  set), a second encoder type (Zapformer) and two model packs (pl-cs-sk, bg-sr-hr-bs-sl-mk). Conflicts in `src/file.rs`
  and `src/model.rs`: `Transcription` keeps our pieces beside the scan and reads one piece ahead for the paragraph
  model; the host encoder (0001) is used only for packs without a Zapformer. Upstream main (version 10, another
  recognition interface) is not taken: no released app uses it. Checked: `cargo test --release --lib` with
  `models/en-ru-uk.tzf`, the VAD and a WAV of speech: 26 of 26; with `--features accelerate` 25 of 26,
  `batched_probs_equal_chunked` compares bits and differs in the seventh digit, as Accelerate may.

Source: branch `nanogram` (r1215/core237), the seven tinyasr patches of Telegram for macOS 13.5.0
(`scripts/telegram-ios-macos.patch`, applied there at build time on 58acbfd) taken here as code commits on the version 7
base, so no app patches a copy of the crate. Not pinned by an app yet.

- 0001 host encoder per file (`tinyasr_file_set_encoder`, `tinyasr_encode_own`); 0002 faster whole-file passes (pieces
  beside the scan, the VAD in one batch, shared-state TDT beam search); 0003 whole-file output changes (25 s pieces,
  6 s of overlap, search bonus 0.2; `TINYASR_FILE_LEGACY=1` restores the old output); 0004 stage timers
  (`TINYASR_PROFILE`, `tinyasr_prof_*`); 0005 `SpeechVad` / `Speech` / `Transcription::with_speech` (C:
  `tinyasr_speech_new`, `tinyasr_speech_free`, `tinyasr_file_new_speech`); 0006 the end-of-turn head reuses the greedy
  search's LSTM state; 0007 a piece cut at the cap is searched beside the scan.
- Merged by hand with version 7: the VAD batch (0002, 0005) uses each pack's `vad_on` / `vad_off`
  (`Speech::of` takes them; `SpeechVad`, which runs before a pack is known, uses the defaults 0.5 / 0.35); the search
  bonus argument (0003) sits beside `low_cpu`'s greedy mid-sentence beam in `Session::redecode`; the `vad_thresholds`
  test and 0006's head test both stay. Not compiled or run here: cargo needs a host build.

## Unreleased (version 7 base)

Source: branch `nanogram` on upstream 5144cc9 (library version 7; Telegram-Android 13.4.4's pin), merged with a merge
commit (no rebase, no force), with records commits on top (the merge has git's default message, e84f890). Not pinned by
an app yet. Owner decision 2026-12-07: tinyasr moves to library version 7 on iOS, Mac and Android together. This
reverses the 2026-12-02 decision to keep version 6 (and 2026-12-03's, which took only 5144cc9 onto version 6).

- Merge of upstream 5144cc9 (`git merge`, no conflicts; our cherry-pick ce7e2e1 of the same change merged trivially).
  What version 7 brings (19 files, +596/-67: `git diff --stat 58acbfd 5144cc9`, models and wasm builds included):
  - Library version 7: `tinyasr_version()` returns 7. Reads TZF7 model files (optional per-model VAD thresholds
    `"vad_on"` / `"vad_off"`, defaults 0.5 / 0.35; `vad_off` defaults to 0.7 x `vad_on` when only `vad_on` is set;
    values outside [0, 1], NaN, or `vad_off > vad_on` are refused) and still reads TZF1 to TZF6.
  - Silero VAD v5 or v6 (`silero_vad.onnx`; v6 names its 16 kHz weights with the prefix `16k/`).
  - C API: `tinyasr_session_new(m, langs, start_lang, clock, beam, int low_cpu)` gains a last argument `low_cpu`
    (non-zero: less CPU on low and mid-range devices). Rust: `Options::low_cpu` (default false). No other declaration in
    `include/tinyasr.h` changed (checked with `git diff 95bf70a HEAD -- include/tinyasr.h`).
  - `low_cpu`: the end-of-turn head runs once per pause on a 10 s window (30 s otherwise), its time counts against the
    re-decode budget; mid-sentence live refreshes use greedy decoding (sentence end and finish use the beam); periodic
    re-decodes are spaced twice as far apart; the gap after a re-decode is 3x its time (2x otherwise).
  - Sessions drop the streaming pass for good when it cannot keep up (streaming alone over 55% of real time after 1 s of
    audio, or a re-decode over 0.45 of real time) and rely on the second pass.
  - ARMv7 NEON kernels for 32-bit Android and Linux (`src/kernels.rs`, inline asm, MR 2); `TINYASR_KERNEL` /
    `INT8_DOT` environment switches on that target. No change on Apple or x86-64.
  - Models: new `zh.tzf.gz`, `tr-az.tzf.gz`, `hi-mr-ur.tzf.gz`; `ar.tzf.gz` retrained (the Arabic model sets ultra-soft
    VAD thresholds 0.10 / 0.06); `silero_vad.onnx.gz` updated; web demo and wasm builds rebuilt.
  - Our Accelerate commit (901eb45) is untouched and still applies: the `Packed` f32 products still go to
    `cblas_sgemm` on Apple with the feature on; upstream's ARMv7 kernel is gated to ARM Android/Linux, so the two do
    not meet. Checked on the host (rustc 1.100.0): `cargo check --features c-api,std` with and without `accelerate`
    (both clean) and `cargo test --features c-api,std,accelerate --lib vad_thresholds` (1 passed). The ARMv7 path
    and the full model-based tests were not run here.
- Consumers must follow: pass the new `low_cpu` argument to `tinyasr_session_new`, and take the version 7 model files
  from the server (a version 6 library refuses TZF7 files, a version 7 library reads TZF6 files).

## 2026-12-06 - ce7e2e1

Source: branch `nanogram` @ ce7e2e1 on upstream 58acbfd (library version 6), with the records commit 95bf70a on top.
Pinned by Nanogram iOS from 2026-12-06 (ade08359a) and by the nanogram-deps manifest.

- ce7e2e1 Live dictation: words that were just finalised no longer show a second time, or leave a piece of a word
  hanging, after the second pass freezes them. Upstream fix 5144cc9 ("fix bug of streaming words hanging after second
  pass", 2026-12-03), taken with `git cherry-pick -x` onto version 6; `src/session.rs` only, changed lines identical to
  upstream's. How: the session keeps the last three frozen words (end time, normalised text); when no open words are
  left, stream words within 0.8 s of the last frozen word that repeat them are dropped, as was done before only for
  the open words. A stream word of two or more characters that is a prefix of one of those words, or starts with one,
  now also counts as a repeat (a piece like "дума" after "думаешь?"). Telegram-Android 13.4.4 (7407) ships this fix
  (its tinyasr pin is 5144cc9). The version 7 models and the language-model changes upstream made around it are not
  taken; the library version stays 6.

## 2026-12-02 - 901eb45

Source: branch `nanogram` @ 901eb45 on upstream 58acbfd, with the records commit that adds this file on top. Pinned by
Nanogram iOS from 2026-12-03 (klaipher/nanogram branch perf/speech; before, the official dkaraush/tinyasr 58acbfd) and
by the nanogram-deps manifest.

- The fork (owner decision 2026-12-02/03), for two reasons. Upstream rewrote its history on 2026-12-02 (`main` is one
  parentless commit, bcf0eb1, version 7, with 166da6b on top since), so 58acbfd, Telegram-iOS 13.5's pin, is on no
  upstream ref and is reachable only through this branch; the app stays on library version 6 (version 7 not taken).
  And our Accelerate commit below.
- Correction (2026-12-06): upstream force-pushed `main` once (2026-11-30, 8db6027 -> 890dcd1, the version 7 commit), but
  that did not drop 58acbfd: bcf0eb1 has a parent (bfa6105), and upstream `main` still reaches 58acbfd through the merge
  e034289 (2026-11-25): `git merge-base --is-ancestor 58acbfd upstream/main` succeeds (checked 2026-12-06 on a full
  clone). The fork stays for library version 6 and our own commits.
- 901eb45 f32 products on Accelerate (cargo feature `accelerate`, Apple targets only, off by default): the `Packed`
  products (attention's Q K^T and weights x V, the f32 weights, Silero VAD) go to `cblas_sgemm`, i.e. the CPU's matrix
  unit (AMX / SME), one call on the calling thread, instead of the NEON panel kernel; integer weights unchanged. M4,
  one thread, 28.7 s on en-ru-uk, beam 4: file 632 -> 527 ms (sdot path 615 -> 503 ms), 2 threads 381 -> 324 ms,
  stream 3413 -> 3158 ms; same transcripts, load time and memory unchanged. Results agree with the NEON kernel to
  float rounding. Test `kernels::tests::gemm_matches_the_reference`, run with and without the feature (14 passed,
  rustc 1.99.1).
