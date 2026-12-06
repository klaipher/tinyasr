# How this tinyasr differs from upstream

Upstream: https://github.com/dkaraush/tinyasr. Base: 58acbfd ("Merge pull request #3 from biglinux/x86-avx-level",
2026-11-24, library version 6), the commit Telegram-iOS 13.5 pins. Ours: branch `nanogram`, two code commits over the
base, our Accelerate commit and one upstream fix taken back (4 files, +130/-9, checked 2026-12-06 with
`git diff 58acbfd..nanogram --stat`, these two records files left out).
The fork's `main` follows upstream's and carries none of our code. History: [CHANGELOG.md](CHANGELOG.md). Format:
`docs/fork-records.md` in klaipher/nanogram. Consumer: Nanogram iOS (`third-party/tinyasr/tinyasr`, built by its
`third-party/tinyasr/BUILD`); macOS and Android adopt it with their own upstream syncs. Manifest:
`shared-libraries.json` in klaipher/nanogram-deps (`kind: fork`, branch `nanogram`).

### Library version 6 on upstream's 58acbfd
- What: the branch is based on 58acbfd (library version 6, the version the app reports through `tinyasr_version()`
  when it asks the server for models), not on upstream's current `main` (version 7 from 890dcd1, 2026-11-30; version
  9 at e4faba5, 2026-12-06).
- Why: Telegram-iOS 13.5 pins 58acbfd and the owner kept version 6 (2026-12-02/03); versions 7 and later are not
  taken. Upstream fixes that matter on version 6 are taken back one by one (entries below). 58acbfd is on upstream's
  `main` (reached through the merge e034289, 2026-11-25; `git merge-base --is-ancestor 58acbfd upstream/main`
  succeeds, checked 2026-12-06 on a full clone); this branch also keeps every commit the apps pinned reachable.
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

### Upstream fix on version 6: stream words after a freeze (upstream 5144cc9)
- What: when the second pass freezes the open words and none are left open, the live tail no longer shows the
  stream's late copy of the last frozen words, or a piece of one (e.g. "дума" after "думаешь?"). The session keeps the
  last three frozen words (end time, normalised text) in `last_frozen`; stream words within 0.8 s of the last of them
  that repeat them are dropped, as was done before only for the open words. A stream word of two or more characters
  that is a prefix of one of the last words, or starts with one, also counts as a repeat (for the open words too).
- Why: live dictation left doubled or hanging words after a sentence was finalised. Telegram-Android 13.4.4 (7407)
  ships the fix (its tinyasr pin is 5144cc9).
- Where: ce7e2e1 (`git cherry-pick -x` of upstream 5144cc9, 2026-12-03), `src/session.rs` only; the changed lines are
  identical to upstream's.
- Upstream: yes (upstream's own commit; it differs here only by sitting on version 6).
- Sync: when the base moves to an upstream commit that contains 5144cc9 the difference is gone; delete this entry. If
  that merge conflicts in `src/session.rs` (the `Session` fields, where upstream also added `skip_stream`,
  `stream_secs` and `stream_aud`), take upstream's text; `git diff <new base>..nanogram -- src/session.rs` is then
  empty. No library test covers it.
