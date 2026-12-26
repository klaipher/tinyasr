# How this tinyasr differs from upstream

Upstream: https://github.com/dkaraush/tinyasr. Base: 70dc778 (library version 8, the commit
Telegram-Android 13.4.6 pins; merged 2026-12-26). Before: 5144cc9 (library version 7, the commit Telegram-Android 13.4.4
pins; merged 2026-12-07 into the version 6 branch, owner decision 2026-12-07: tinyasr moves to version 7 on iOS, Mac and
Android together; 58acbfd, Telegram-iOS 13.5's pin, stays reachable). Ours: branch `nanogram`; against upstream 5144cc9
one code commit is left, our Accelerate commit (3 files, +108/-3, checked 2026-12-07 with `git diff 5144cc9..nanogram
--stat`, these two records files left out). The fork's `main` follows upstream's and carries none of our code. History:
[CHANGELOG.md](CHANGELOG.md). Format: `docs/fork-records.md` in klaipher/nanogram. Consumers: iOS
`third-party/tinyasr/tinyasr` (built by its `third-party/tinyasr/BUILD`); macOS through the iOS core
(`scripts/build-on-device-speech.sh`); Android `TMessagesProj/jni/tinyasr` (`prebuild/build_rust_bundle.sh`). Manifest:
`shared-libraries.json` in klaipher/nanogram-deps (`kind: fork`, branch `nanogram`).

### Accelerate for the f32 products (cargo feature `accelerate`)
- What: with the feature on an Apple target, the `Packed` f32 products (attention's Q K^T and weights x V, the f32
  weights, Silero VAD) go to Accelerate's `cblas_sgemm`, which Apple runs on the CPU's matrix unit (AMX from A13 / M1,
  SME on M4 / A18 class), one call on the calling thread (the matrix unit is per cluster), instead of the NEON panel
  kernel. Integer weights (i8mm / sdot / NEON) are unchanged. Off by default and ignored on other targets; the
  consumer links Accelerate.framework.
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
