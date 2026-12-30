# How this tinyasr differs from upstream

Upstream: https://github.com/dkaraush/tinyasr. Base: 70dc778 (library version 9, the commit
Telegram-Android 13.4.6 pins; merged 2026-12-26). Before: 5144cc9 (library version 7, the commit Telegram-Android 13.4.4
pins; merged 2026-12-07 into the version 6 branch, owner decision 2026-12-07: tinyasr moves to version 7 on iOS, Mac and
Android together; 58acbfd, Telegram-iOS 13.5's pin, stays reachable). Ours: branch `nanogram`; against upstream 5144cc9
one code commit is left, our Accelerate commit (3 files, +108/-3, checked 2026-12-07 with `git diff 5144cc9..nanogram
--stat`, these two records files left out). The fork's `main` follows upstream's and carries none of our code. History:
[CHANGELOG.md](CHANGELOG.md). Format: `docs/fork-records.md` in klaipher/nanogram. Consumers: iOS
`third-party/tinyasr/tinyasr` (built by its `third-party/tinyasr/BUILD`); macOS through the iOS core
(`scripts/build-on-device-speech.sh`); Android `TMessagesProj/jni/tinyasr` (`prebuild/build_rust_bundle.sh`). Manifest:
`shared-libraries.json` in klaipher/nanogram-deps (`kind: fork`, branch `nanogram`).

### Kernels over checked tables (2026-12-30)
- What: the SIMD kernels are safe `target_feature` functions that load arrays from tables checked once; raw pointers are left
  only in the C interface and in `asm`. Same results bit for bit.
- Where: the kernel modules, `src/ffi.rs`.
- Upstream: yes, but a merge that changes a kernel needs the new form taken by hand; compare the output hashes.

### Sizes behind a zero, setters without sessions (2026-12-30)
- What: `Tensors::parse` checks the product of the sizes that are not 0 (test `sizes_behind_a_zero_are_checked`); the header
  and SAFETY comments of the three setters ask that no session or file of the models exists, as they take them exclusively.
- Where: `src/model.rs`, `src/ffi.rs`, `include/tinyasr.h`.
- Upstream: the first, yes.

### C API argument checks and unsafe lints (2026-12-30)
- What: misaligned pointers and impossible lengths are refused (test `bad_arrays_are_refused*`); `unsafe_op_in_unsafe_fn`,
  `clippy::undocumented_unsafe_blocks` and `clippy::multiple_unsafe_ops_per_block` at deny outside tests.
- Release overflow checks stay off: a file pass takes 19% and a live session 28% more instructions with them (M4).
- Where: `src/ffi.rs`, `src/lib.rs`, the kernel and runtime modules.
- Upstream: yes, each commit stands alone.

### The C header states buffer lengths and lifetimes (2026-12-29)

Annotations for Clang and the Swift importer (`counted_by`, `noescape`, nullability), empty for other compilers; no code or ABI change. A host in Swift gets
bounds-checked `Span` calls instead of pointer and length pairs.

### Cheaper live sessions
- What: (1) the re-decode of the open sentence is spaced by its length (a fifth of it, 0.32 to 0.64 s; `low_cpu` 0.64
  to 0.8 s), runs early in an 80 ms gap after a word, and is skipped while the end-of-turn head says "finished" and at
  a sentence end if the last one heard the pause and nothing is new; (2) `low_cpu` keeps the beam (upstream 8's version
  searched greedily between sentence ends) and leaves 6x a pass's time between passes (upstream 3x), on the plain
  clock; (3) `FrontCache` reuses the fbank frames and the front end after its second convolution for the unchanged
  start of the audio (Zipformer2 packs with integer weights on the NEON kernels; anything else computes everything);
  (4) `keep_start`: two or more words a re-decode left out at the start of the open sentence stay; where the new words
  begin among the old ones is found by the word (within 0.5 s), else by time; (5) `again`: a sentence's last pass that
  wrote nothing is searched again greedily if the stream (or, without it, the VAD) heard words the text does not have;
  (6) `stream_tail`: a sentence's end takes the stream's words without its copy of the last ones, as the screen does,
  and so does the end of the audio when nothing else wrote them.
- Why: battery. Upstream's default re-decodes about 3 times a second. 40 dictations (1260 s, ru / uk / en, clean and
  noisy) on an M4 with `accelerate`, the session's clock scaled to imitate a slower device; before -> after, per second
  of audio. Phones not measured.

  | Mode, speed | G instructions | Word error rate, % | Shown words changed per 100 | First shown, median s |
  |---|---|---|---|---|
  | normal, M4 | 3.54 -> 1.93 | 7.6 -> 7.5 | 54 -> 36 | 0.14 -> 0.25 |
  | normal, 1/2 | 3.18 -> 1.93 | 7.5 -> 7.5 | 51 -> 36 | 0.21 -> 0.32 |
  | normal, 1/4 | 2.25 -> 1.81 | 7.7 -> 7.5 | 42 -> 37 | 0.47 -> 0.46 |
  | normal, 1/6 | 1.77 -> 1.61 | 7.3 -> 7.4 | 33 -> 36 | 0.67 -> 0.62 |
  | `low_cpu`, M4 | 1.85 -> 1.60 | 7.7 -> 7.3 | 50 -> 31 | 0.29 -> 0.35 |
  | `low_cpu`, 1/2 | 1.79 -> 1.43 | 7.9 -> 7.3 | 49 -> 31 | 0.35 -> 0.46 |
  | `low_cpu`, 1/4 | 1.50 -> 1.08 | 7.9 -> 7.1 | 44 -> 23 | 0.52 -> 0.63 |

  CPU time and energy at M4 speed, normal mode, 8 of the dictations, old and new in turn: about 247 -> 137 ms, 1136 ->
  628 mJ (they move with the load of the machine, the instructions do not). The word error rates differ within noise
  except `low_cpu` at 1/4 (better).
- Cost: words show about 0.1 s later where the saving is large; at a sixth of M4 speed shown words change a little more
  often; `low_cpu` at a quarter makes a sentence final later (95th percentile 11.6 -> 17 to 19 s, by the run). A single
  word a re-decode leaves out at the start can still go, as upstream ("Do you want" -> "you want"): of 7 such places in
  the 40 dictations 4 were words that had been said, 3 were corrections. The wait counts the silence before a sentence,
  so after a pause of 3.2 s or more it starts at the longest one.
- Exactness: the first 2 convolutions are f32 products, and Accelerate rounds a row by the size of its batch, so they
  are computed whole every time and reuse starts after them, keyed by the bits of their output.
  `model::front_cache_tests` (env `TINYASR_TEST_MODEL`, optional `TINYASR_TEST_AUDIO`) compares every pass with an
  uncached one. File transcription is byte for byte the same on the 40 dictations.
- Tests of the rules: `session::tests` `redecode_waits`, `gap_after_a_redecode`, `a_sentence_end_hears_the_last_word_out`,
  `a_redecode_keeps_the_phrase_it_left_out`, `a_redecode_meets_the_kept_words_at_its_first_word`,
  `the_stream_does_not_repeat_the_last_words`; with the `TINYASR_TEST_ASR` / `_VAD` / `_SPEECH` files (skipped without)
  `a_sentence_end_does_not_double_the_last_word`, `a_blank_last_pass_is_searched_again`,
  `the_head_counts_like_the_redecode`.
- Where: `src/session.rs`, `src/model.rs`, `src/lib.rs`.
- Upstream: no (could be offered).
- Sync: conflicts in `session.rs` `frame` / `redecode` / `end_sentence` and `model.rs` `Embed`; keep ours and re-run
  the tests above.

### Integer products on the matrix unit (SME2)
- What: `src/kernels/sme.rs`, a hook in `Quant::gemm_as`, `tinyasr_set_matrix_unit` / `tinyasr_matrix_unit` (Apple
  targets only). Off until the host turns it on; needs FEAT_SME2 and a 64-byte streaming vector. Reads the `Lay::Dot4`
  weights (no second copy; int4 expanded in registers), so it stays unused with `TINYASR_KERNEL=i8mm` or `neon`. One
  thread at a time, signals blocked while in streaming mode.
- Why: CPU time and speed of dictation on M4 and later (A18 and later iPhones once tried).
- Exactness: the same activation codes, int32 sums and float steps as the sdot kernel (`kernels::tests::sme_same_bits`,
  which sends every shape to the unit).
- Where: `src/kernels/sme.rs`, `src/kernels.rs`, `src/ffi.rs`, `include/tinyasr.h`.
- Upstream: no (could be offered).
- Sync: conflicts only if `Quant`'s layout or `gemm_as` changes; `sme_same_bits` fails if the arithmetic differs.

### Version 10's speedups on version 9
- What: the original project's version 10 (f8b2a9b, ba9af9a; Dmytro Karaush, GPL-3.0) made recognition cheaper and also
  changed the interface and the packs. We stay on version 9 (owner decision 2026-12-29) and carry the speedups over, one
  commit each; the list with numbers is in [CHANGELOG.md](CHANGELOG.md). Only ours: the voice detector in blocks of 8 s,
  `Lay::Col4` for the A12, one `View` / `gemm_view` for attention instead of four `Packed` constructors, the padded tail
  in `kernels/elementwise.rs` (bits independent of the place, which `FrontCache` needs), two passes at once for
  recordings over 5 min.
- Why: CPU time, battery and memory: files 15 % and live 13 % fewer cycles, 20 min of audio 813 -> 198 MB.
- Layouts: `Lay::Dot4` (sdot) on Apple CPUs that have it, `Lay::Pair` (smmla) on Android CPUs with i8mm, `Lay::Col4` for
  int4 on plain NEON. The path is chosen at run time from the CPU's features, once; no kernel runs without its feature.
  `integer_layouts_match_the_reference` compares every layout with one plain reference to the bit,
  `gemm_matches_the_reference` every way to read an f32 matrix with an f64 product.
- Exactness: every integer kernel gives the same bits, except that `Lay::Pair` rounds the scales of 16-bit activations
  in the other order, as before; so sdot instead of i8mm on Apple CPUs, and the f32 functions, can change the words of a
  noisy clip either way. Same error rate. One noisy clip in `low_cpu` loses three words the old version had on i8mm; the
  old version loses them too on its sdot and NEON kernels.
- Left out, with the reason: waking helper threads less often (`par.rs`; two threads, cycles 0.98 to 1.006, no gain);
  the live-session fixes of 39021c5 (40 clips: error rate +0.21, 95 % interval 0.04 to 0.39; no fewer changed words);
  attention and Zapformer's down-projection in int8 (they change what is recognized and cost more cycles with
  Accelerate); one language per recognition, language detection inside this library, context hints, wasm, new packs,
  reading a pack from a file handle (the interface stays that of version 9).
- Where: `src/{fbank,file,kernels,model,pool,tinypar,vad,zapformer}.rs`, `src/kernels/{accelerate,elementwise,sme}.rs`.
- Upstream: the ideas are upstream's; the parts listed as only ours could be offered.
- Sync: a later merge of version 10 conflicts in all these files; take upstream's and re-apply the parts only ours.

### Accelerate for the f32 products (cargo feature `accelerate`)
- What: with the feature on an Apple target, the `Packed` f32 products (attention's Q K^T and weights x V, the f32
  weights, Silero VAD) go to Accelerate's `cblas_sgemm`, which Apple runs on the CPU's matrix unit (AMX from A13 / M1,
  SME on M4 / A18 class), one call on the calling thread (the matrix unit is per cluster), instead of the NEON panel
  kernel. Attention hands over the rows' strides (`gemm_view`), without copies. Integer weights (i8mm / sdot / NEON) are
  unchanged. Off by default and ignored on other targets; the consumer links Accelerate.framework.
- Why: CPU time and battery of on-device dictation and message transcription. The f32 products were 21% of a file
  pass and 10% of a stream on an M4. M4, one thread, 28.7 s of Russian on en-ru-uk, beam 4: file pass 632 -> 527 ms
  (i8mm path), 615 -> 503 ms (sdot path, as on A13 / A14 phones); 2 threads 381 -> 324 ms; stream (14.3 s in 100 ms
  pushes) 3413 -> 3158 ms. Same transcripts; load time and memory unchanged. Phones not measured.
- Where: 901eb45 (2026-12-02): `Cargo.toml` (`[features] accelerate = []`), `src/kernels.rs`,
  `src/kernels/accelerate.rs`.
- Upstream: yes (could be sent as is; off by default).
- Sync: when a released Telegram app (iOS, Mac or Android) moves its pin past the base, merge it INTO `nanogram`, never
  rebase: the branch only fast-forwards, so pinned commits stay reachable (`check_shared.py` in klaipher/nanogram-deps
  checks the app's pin is on `origin/nanogram`; `tools/dev/upstream-sync` in klaipher/nanogram reports whether
  upstream's pin is in `nanogram`). The Accelerate commit applies on version 7 unchanged. Results agree with the NEON
  kernel to float rounding; on the M4 they came out bit-identical (`quantf_matches_f32` still compares exactly), which
  is not guaranteed elsewhere. Tests: `cargo test --release --lib` with and without `--features accelerate`
  (`kernels::tests::gemm_matches_the_reference`, gemm and gemm_into against an f64 product); 14 passed at 901eb45 with
  rustc 1.99.1. In klaipher/nanogram, `third-party/tinyasr/BUILD` lists the feature in `crate_features` and links
  Accelerate.framework, and the engine's host suite (`ChatInputDictationEngineTests`) runs the real models on it: with
  the feature, a threaded stream's end-of-utterance probability differs from one thread's in the third decimal
  (`TinyLibrariesTests.testAStreamOnThreadsWritesAsOnOne` compares it to 0.01).

### The macOS 13.5.0 patch set (seven patches, taken as code commits)
- What: host encoder, faster and bit-compatible whole-file passes, whole-file output changes, stage timers, the VAD
  alone (`SpeechVad`) and the end-of-turn head's state reuse, as in Telegram for macOS 13.5.0's
  `scripts/telegram-ios-macos.patch`. The VAD batch uses the pack's `vad_on` / `vad_off` (version 7).
- Where: `src/{file,host,lib,model,prof,session,vad,ffi}.rs`, `include/tinyasr.h` (commits of branch `nanogram`).
- Upstream: yes, each is a separate commit that could be sent as is.
- Sync: no copy or patch in the app repositories: the apps pin this branch (single source).

### Lints on unsafe code and on the model readers (2026-12-30)
- What: `forbid(unsafe_code)` in pure modules; arithmetic denied in the model, ONNX and paragraph model readers; one checked helper for
  the C API's output slices.
- Where: `src/{model,onnx,tinypar,ffi,kernels}.rs` and the module headers.
- Upstream: yes, as is. Sync: keep the readers' arithmetic checked when merging.
