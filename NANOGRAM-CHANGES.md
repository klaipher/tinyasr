# How this tinyasr differs from upstream

Upstream: https://github.com/dkaraush/tinyasr. Base: 58acbfd ("Merge pull request #3 from biglinux/x86-avx-level",
2026-11-24, library version 6), the commit Telegram-iOS 13.5 pins; merged on 2026-12-07 with upstream 5144cc9 (library
version 7, Telegram-Android 13.4.4's pin). Ours: branch `nanogram`; against upstream 5144cc9 one code commit is left, our Accelerate commit (3 files, +108/-3,
checked 2026-12-07 with `git diff 5144cc9..nanogram --stat`, these two records files left out).
The fork's `main` follows upstream's and carries none of our code. History: [CHANGELOG.md](CHANGELOG.md). Format:
`docs/fork-records.md` in klaipher/nanogram. Consumer: Nanogram iOS (`third-party/tinyasr/tinyasr`, built by its
`third-party/tinyasr/BUILD`); macOS and Android adopt it with their own upstream syncs. Manifest:
`shared-libraries.json` in klaipher/nanogram-deps (`kind: fork`, branch `nanogram`).

### Library version 7 on upstream's 5144cc9
- What: the branch merges upstream 5144cc9 (library version 7: TZF7 models, Silero VAD v5/v6, `low_cpu` in
  `tinyasr_session_new`, ARMv7 kernels; details in CHANGELOG.md) into the version 6 base 58acbfd. 58acbfd stays reachable.
- Why: owner decision 2026-12-07, tinyasr moves to library version 7 on iOS, Mac and Android together (one source,
  ALWAYS TAKE UPSTREAM). This REVERSES the 2026-12-02/03 decision to keep version 6 and take upstream fixes one by one.
- Where: the merge commit on `nanogram` (2026-12-07). No conflicts.
- Upstream: no (a choice of base, not a change).
- Sync: merge the new upstream commit INTO `nanogram`, never rebase: the branch only fast-forwards, so pinned commits
  stay reachable (`check_shared.py` in klaipher/nanogram-deps checks the app's pin is on `origin/nanogram`).
  `tools/dev/upstream-sync` in klaipher/nanogram reports whether upstream's pin is in `nanogram`. The Accelerate
  commit applies on version 7 unchanged.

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

### Upstream fix: stream words after a freeze (upstream 5144cc9)
- Taken on 2026-12-03 as a cherry-pick (ce7e2e1) onto version 6, now part of upstream's own history through the
  2026-12-07 merge; no difference to upstream is left here (`git diff 5144cc9..nanogram -- src/session.rs` is empty).
