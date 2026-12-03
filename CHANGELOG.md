# tinyasr (Nanogram fork) changelog

Branch `nanogram`, the tinyasr Nanogram builds (iOS; macOS and Android adopt it with their own upstream syncs). Base:
dkaraush/tinyasr 58acbfd (Telegram-iOS 13.5's pin, library version 6). How we differ from upstream:
[NANOGRAM-CHANGES.md](NANOGRAM-CHANGES.md).

Newest first. Fork-only commits; entries for new work go on top under `## Unreleased`, then move under their date and
head commit when the app repositories pin them. Commits that change only these two records files get no entry.

## 2026-12-02 - 901eb45

Source: branch `nanogram` @ 901eb45 on upstream 58acbfd, with the records commit that adds this file on top. Pinned by
Nanogram iOS from 2026-12-03 (klaipher/nanogram branch perf/speech; before, the official dkaraush/tinyasr 58acbfd) and
by the nanogram-deps manifest.

- The fork (owner decision 2026-12-02/03), for two reasons. Upstream rewrote its history on 2026-12-02 (`main` is one
  parentless commit, bcf0eb1, version 7, with 166da6b on top since), so 58acbfd, Telegram-iOS 13.5's pin, is on no
  upstream ref and is reachable only through this branch; the app stays on library version 6 (version 7 not taken).
  And our Accelerate commit below.
- 901eb45 f32 products on Accelerate (cargo feature `accelerate`, Apple targets only, off by default): the `Packed`
  products (attention's Q K^T and weights x V, the f32 weights, Silero VAD) go to `cblas_sgemm`, i.e. the CPU's matrix
  unit (AMX / SME), one call on the calling thread, instead of the NEON panel kernel; integer weights unchanged. M4,
  one thread, 28.7 s on en-ru-uk, beam 4: file 632 -> 527 ms (sdot path 615 -> 503 ms), 2 threads 381 -> 324 ms,
  stream 3413 -> 3158 ms; same transcripts, load time and memory unchanged. Results agree with the NEON kernel to
  float rounding. Test `kernels::tests::gemm_matches_the_reference`, run with and without the feature (14 passed,
  rustc 1.99.1).
