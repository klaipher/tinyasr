# How this tinyasr differs from upstream

Upstream: https://github.com/dkaraush/tinyasr. Base: 58acbfd ("Merge pull request #3 from biglinux/x86-avx-level",
2026-11-24, library version 6), the commit Telegram-iOS 13.5 pins. Ours: branch `nanogram`, one code commit over the
base (3 files, +108/-3, checked 2026-12-03 with `git diff 58acbfd..nanogram --stat`, these two records files left out).
The fork's `main` follows upstream's and carries none of our code. History: [CHANGELOG.md](CHANGELOG.md). Format:
`docs/fork-records.md` in klaipher/nanogram. Consumer: Nanogram iOS (`third-party/tinyasr/tinyasr`, built by its
`third-party/tinyasr/BUILD`); macOS and Android adopt it with their own upstream syncs. Manifest:
`shared-libraries.json` in klaipher/nanogram-deps (`kind: fork`, branch `nanogram`).

### Library version 6, kept after upstream's history rewrite
- What: the branch is based on 58acbfd (library version 6, the version the app reports through `tinyasr_version()`
  when it asks the server for models), not on upstream's current `main` (version 7).
- Why: on 2026-12-02 upstream rewrote its history: its `main` became one commit without a parent, bcf0eb1 (version 7:
  58acbfd's tree plus new packs, TZF7 model files and Silero VAD v6; 17 files), with 166da6b on top since. No upstream
  ref reaches 58acbfd any more, so a fresh clone of upstream gets it only while GitHub keeps the unreachable object;
  this branch keeps it, and every commit the apps pinned, reachable. The owner kept version 6 (2026-12-02/03); version
  7 is not taken.
- Where: the branch's base.
- Upstream: no (a choice of base, not a change).
- Sync: when Telegram-iOS moves its pin, merge the new upstream commit INTO `nanogram`, never rebase: the branch only
  fast-forwards, so pinned commits stay reachable (`check_shared.py` in klaipher/nanogram-deps checks the app's pin is
  on `origin/nanogram`). `tools/dev/upstream-sync` in klaipher/nanogram reports whether upstream's pin is in
  `nanogram`. The Accelerate commit also applies cleanly onto bcf0eb1.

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
- Sync: results agree with the NEON kernel to float rounding; on the M4 they came out bit-identical
  (`quantf_matches_f32` still compares exactly), which is not guaranteed elsewhere. Tests: `cargo test --release --lib`
  with and without `--features accelerate` (`kernels::tests::gemm_matches_the_reference`, gemm and gemm_into against an
  f64 product); 14 passed at 901eb45 with rustc 1.99.1. In klaipher/nanogram, `third-party/tinyasr/BUILD` lists the
  feature in `crate_features` and links Accelerate.framework, and the engine's host suite
  (`ChatInputDictationEngineTests`) runs the real models on it: with the feature, a threaded stream's end-of-utterance
  probability differs from one thread's in the third decimal (`TinyLibrariesTests.testAStreamOnThreadsWritesAsOnOne`
  compares it to 0.01).
