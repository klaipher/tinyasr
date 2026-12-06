# tinyasr (Nanogram fork) changelog

Branch `nanogram`, the tinyasr Nanogram builds (iOS; macOS and Android adopt it with their own upstream syncs). Base:
dkaraush/tinyasr 58acbfd (Telegram-iOS 13.5's pin, library version 6). How we differ from upstream:
[NANOGRAM-CHANGES.md](NANOGRAM-CHANGES.md).

Newest first. Fork-only commits; entries for new work go on top under `## Unreleased`, then move under their date and
head commit when the app repositories pin them. Commits that change only these two records files get no entry.

## Unreleased

Source: branch `nanogram` @ ce7e2e1 on upstream 58acbfd (library version 6), with the records commit on top. Not
pinned by an app yet.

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
- Correction (2026-12-06): upstream force-pushed `main` once (2026-11-30, 8db6027 -> 890dcd1, the version 7 commit),
  but that did not drop 58acbfd: bcf0eb1 has a parent (bfa6105), and upstream `main` still reaches 58acbfd through the merge e034289 (2026-11-25):
  `git merge-base --is-ancestor 58acbfd upstream/main` succeeds (checked 2026-12-06 on a full clone). The fork stays
  for library version 6 and our own commits.
- 901eb45 f32 products on Accelerate (cargo feature `accelerate`, Apple targets only, off by default): the `Packed`
  products (attention's Q K^T and weights x V, the f32 weights, Silero VAD) go to `cblas_sgemm`, i.e. the CPU's matrix
  unit (AMX / SME), one call on the calling thread, instead of the NEON panel kernel; integer weights unchanged. M4,
  one thread, 28.7 s on en-ru-uk, beam 4: file 632 -> 527 ms (sdot path 615 -> 503 ms), 2 threads 381 -> 324 ms,
  stream 3413 -> 3158 ms; same transcripts, load time and memory unchanged. Results agree with the NEON kernel to
  float rounding. Test `kernels::tests::gemm_matches_the_reference`, run with and without the feature (14 passed,
  rustc 1.99.1).
