/* tinyasr: on-device speech recognition (streaming with pause / end-of-turn detection, or a whole file).
 * Audio: mono float, 16 kHz, [-1, 1]. Not thread-safe per object; models can serve several sessions (each call runs
 * on the caller's thread, or on more: see tinyasr_set_threads).
 * Returned strings are UTF-8 JSON owned by the object, valid until its next call.
 * Model files are checked when loaded: a corrupted file, or one for another version, makes tinyasr_load return NULL
 * with the reason; it never crashes. Every function accepts NULL for its object and then does nothing: it returns
 * NULL (pointers), 0 (tinyasr_chunk_ms) or -1 (tinyasr_file_progress). So a failed load needs no special path. */
#ifndef TINYASR_H
#define TINYASR_H
#include <stddef.h>
#include <stdint.h>
/* Annotations for importers and checkers (Swift's safe interop, clang's analyses): which pointers may be NULL, which
 * arrays the call does not keep, and how many elements they hold. Clang only; gcc, MSVC, cbindgen's users and a clang
 * without an attribute get nothing, so the prototypes and the ABI are the same everywhere. */
#ifdef __clang__
#if __has_feature(nullability)
#define TINYASR_NULLABLE _Nullable
#define TINYASR_NONNULL _Nonnull
#endif
#if __has_attribute(noescape)
#define TINYASR_NOESCAPE __attribute__((__noescape__))
#endif
#if __has_feature(bounds_attributes) || __has_feature(bounds_safety_attributes)
#define TINYASR_COUNTED_BY(n) __attribute__((__counted_by__(n)))
#define TINYASR_COUNTED_BY_OR_NULL(n) __attribute__((__counted_by_or_null__(n)))
#endif
#endif
#ifndef TINYASR_NULLABLE
#define TINYASR_NULLABLE
#define TINYASR_NONNULL
#endif
#ifndef TINYASR_NOESCAPE
#define TINYASR_NOESCAPE
#endif
#ifndef TINYASR_COUNTED_BY
#define TINYASR_COUNTED_BY(n)
#define TINYASR_COUNTED_BY_OR_NULL(n)
#endif

#ifdef __cplusplus
extern "C" {
#endif
#ifdef __clang__
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wnullability-extension" /* for -pedantic builds */
#endif

typedef struct tinyasr_models tinyasr_models;
typedef struct tinyasr_session tinyasr_session;
typedef struct tinyasr_file tinyasr_file;
typedef struct tinyasr_speech tinyasr_speech;

/* Version of the library (its API and the model files it reads): 8. Adds optional paragraph / line-break formatting
 * via tinyasr_set_para (TPAR4 int4 model files). Reads Silero VAD v5 or v6 and TZF7 model files (which may set
 * per-model VAD thresholds "vad_on" / "vad_off"), TZF6 files (whose languages carry their writing rules: timed units
 * per character for Chinese, its own sentence ends 。？！), TZF5 files (which may give the first token block to the
 * first language alone, for a model without English such as fr-de), TZF4 files (TZF3 plus a per-language decoder
 * vector, so a dialect code shapes the output), TZF3 files, which name their languages, and the TZF1 / TZF2 files of
 * version 2. Language codes are matched case-insensitively. */
uint32_t tinyasr_version(void);

/* Model files from memory (copied): the recognizer (.tzf, int4, uncompressed; with its end-of-turn head, else a
 * sentence ends after 1.6 s of silence) and silero_vad.onnx (v5 or v6). NULL on failure, with the reason in err. */
tinyasr_models *TINYASR_NULLABLE tinyasr_load(const uint8_t *TINYASR_NULLABLE TINYASR_NOESCAPE TINYASR_COUNTED_BY_OR_NULL(asr_len) asr, size_t asr_len,
                               const uint8_t *TINYASR_NULLABLE TINYASR_NOESCAPE TINYASR_COUNTED_BY_OR_NULL(vad_len) vad, size_t vad_len,
                               char *TINYASR_NULLABLE TINYASR_NOESCAPE TINYASR_COUNTED_BY_OR_NULL(err_len) err, size_t err_len);
/* Optional paragraph / line-break model (.tpar, uncompressed, copied). Call after tinyasr_load while no session or
 * file of the models exists, not even an idle one; NULL disables paragraphing. When loaded, both live sessions and
 * file transcriptions insert "\n" or "\n\n" words (with join=true) at line and paragraph boundaries. Returns 1 on
 * success, 0 on failure (reason in err). */
int tinyasr_set_para(tinyasr_models *TINYASR_NULLABLE m, const uint8_t *TINYASR_NULLABLE TINYASR_NOESCAPE TINYASR_COUNTED_BY_OR_NULL(para_len) para, size_t para_len,
                     char *TINYASR_NULLABLE TINYASR_NOESCAPE TINYASR_COUNTED_BY_OR_NULL(err_len) err, size_t err_len);
void tinyasr_free(tinyasr_models *TINYASR_NULLABLE m);
uint32_t tinyasr_chunk_ms(const tinyasr_models *TINYASR_NULLABLE m); /* 0 for NULL */
/* The model's languages: codes its file names ("en", "uz_cyrillic", ...), in its order; the library knows none of its
 * own. Strings valid while the models are loaded; 0 / NULL for NULL or i out of range. */
uint32_t tinyasr_lang_count(const tinyasr_models *TINYASR_NULLABLE m);
const char *TINYASR_NULLABLE tinyasr_lang(const tinyasr_models *TINYASR_NULLABLE m, uint32_t i);

/* Threads. By default every call runs on the thread that makes it. The bigger steps of a pass (matrix products,
 * attention heads, row blocks of a layer) can be split over more threads instead, with the same results to the bit for
 * any number of threads. Two ways, set on the models while no session or file of them exists, not even an idle one
 * (simplest: right after tinyasr_load):
 *
 * tinyasr_set_threads(m, n): the library's own n - 1 extra threads (n = 0, 1: none). They start on the first parallel
 *   step, from the thread that makes that call, and inherit its CPU affinity (Linux, Android): pin that thread to the
 *   cores you want and the extra threads follow. Between steps they spin briefly, then sleep: about as long as waking
 *   takes, measured, on x86-64 and wherever all the cores they may run on share one clock (Linux, Android: e.g.
 *   pinned to a phone's big cores, below); elsewhere ~tens of us (a phone core that sleeps lets its clock drop).
 *   Live sessions run the beam search of their re-decodes on the calling thread (its steps are too small to share);
 *   tinyasr_free ends them.
 * tinyasr_set_parallel_for(m, parallel_for, user, n): your own pool runs the tasks; the library starts no thread.
 *   parallel_for(user, count, task, ctx) must call task(ctx, i) for every i in [0, count) - from any threads, in any
 *   order, possibly at the same time - and return when all have finished. It may be called from any thread, also from
 *   several at once (sessions of the same models on different threads). task must not call back into tinyasr. n: how
 *   many tasks run at once (steps too small to be worth splitting stay on the calling thread). NULL: back to one thread.
 *
 * How many: the cores of the fastest cluster. Steps wait for their slowest task, so mixing big and little cores (or two
 * clusters) is often slower than the big ones alone. Measured: Snapdragon 8 Elite, 2 threads on its 2 prime cores:
 * ~1.5x (more threads: no faster); Apple M5 Pro, 4 threads: ~2x on files, ~1.7x streaming. Builds without std: one
 * thread, both functions do nothing.
 *
 * Android: pin the thread that calls tinyasr to the big cores (cpu_capacity close to the largest), then give that many
 * threads. Call this on that thread before the first session / file call:
 *
 *     #define _GNU_SOURCE
 *     #include <sched.h>
 *     #include <stdio.h>
 *     static int pin_to_big_cores(void) {           // returns the number of big cores (0: unknown, nothing pinned)
 *         int cap[CPU_SETSIZE], n = 0, max = 0, big = 0;
 *         for (; n < CPU_SETSIZE; n++) {
 *             char path[64];
 *             snprintf(path, sizeof path, "/sys/devices/system/cpu/cpu%d/cpu_capacity", n);
 *             FILE *f = fopen(path, "r");
 *             if (f == NULL) break;
 *             if (fscanf(f, "%d", &cap[n]) != 1) cap[n] = 0;
 *             fclose(f);
 *             if (cap[n] > max) max = cap[n];
 *         }
 *         cpu_set_t set;
 *         CPU_ZERO(&set);
 *         for (int i = 0; i < n; i++) if (max > 0 && cap[i] * 10 >= max * 9) { CPU_SET(i, &set); big++; }
 *         if (big > 0) sched_setaffinity(0, sizeof set, &set);
 *         return big;
 *     }
 *     ...
 *     int big = pin_to_big_cores();               // on the thread that will call tinyasr
 *     tinyasr_set_threads(m, big > 0 ? big : 1);  // then sessions / files as usual, from this thread
 *
 * Apple (iOS, macOS): run the calls on a thread or queue of high QoS (user-initiated or user-interactive), and either
 * tinyasr_set_threads(m, P) with P = sysctlbyname("hw.perflevel0.physicalcpu") (the performance cores), or GCD, whose
 * dispatch_apply_f has exactly the task signature:
 *
 *     #include <dispatch/dispatch.h>
 *     static void gcd_parallel_for(void *user, size_t n, tinyasr_task task, void *ctx) {
 *         dispatch_apply_f(n, DISPATCH_APPLY_AUTO, ctx, task);   // returns when all n have run
 *     }
 *     ...
 *     tinyasr_set_parallel_for(m, gcd_parallel_for, NULL, P);
 *
 * With the built-in threads, one parallel step of the models runs at a time: a session on another thread that reaches
 * a step meanwhile runs that step on its own thread (correct, just not split). */
typedef void (*tinyasr_task)(void *TINYASR_NONNULL ctx, size_t i);
typedef void (*tinyasr_parallel_for)(void *TINYASR_NULLABLE user, size_t n, tinyasr_task TINYASR_NONNULL task, void *TINYASR_NONNULL ctx);
void tinyasr_set_threads(tinyasr_models *TINYASR_NULLABLE m, uint32_t threads);
void tinyasr_set_parallel_for(tinyasr_models *TINYASR_NULLABLE m, tinyasr_parallel_for TINYASR_NULLABLE parallel_for, void *TINYASR_NULLABLE user,
                              uint32_t threads);

#ifdef __APPLE__
/* Apple targets with SME2 (M4 / A18 class and later): the integer matrix products can run on the CPU's matrix unit,
 * with the same results to the bit, on the calling thread (at most one thread in the process at a time; other products
 * stay on the usual kernels and threads). Off until turned on; process-wide, at any time. Both return the state:
 * 0 no usable unit (the CPU, the system, or the target), 1 there but off, 2 on. While a product runs on the unit the
 * calling thread's signals are blocked (a handler run in streaming mode would fault). */
int tinyasr_set_matrix_unit(int on);
int tinyasr_matrix_unit(void);
#endif

/* Live audio. langs: the codes of the languages to recognize in, comma-separated ("en", "en,ru"; NULL or "": all of
 * the model's; codes the model lacks are ignored), e.g. from a language ID the host runs. One fixes the language; with several every full-context pass runs in each of them and
 * the surest wins (that many times the cost). Starts from start_lang (may be NULL: the first).
 * clock: monotonic seconds, or NULL. beam: beam width of the full-context passes (0: the default, 4; 1: greedy,
 * fastest; streaming text is always greedy). push / finish return a JSON array of events:
 *   {"type":"commit","words":[{"text":"Hello,","start":0.52,"end":0.9}, ...]}   final words, appended
 *   {"type":"replace","words":[...]}   at finish when tinypar is set: replaces all committed words of the session with full-context paragraphs
 *   {"type":"partial","open":[...],"tail":[...]}   words not final yet (replace the previous partial); in a pause the
 *                                                  end-of-turn head says the speaker goes on after, the last ends "..."
 *   {"type":"language","lang":"uk"}      several languages: the recognizer switched to this one
 *   {"type":"eou","at":3.1,"p":0.93}   the end-of-turn head at a pause (> 0.5: the sentence ends); also at finish when
 *                                      the last sentence is open: <= 0.5, its last word ends "..." (cut off mid-thought)
 */
/* NULL if m is NULL. */
tinyasr_session *TINYASR_NULLABLE tinyasr_session_new(const tinyasr_models *TINYASR_NULLABLE m, const char *TINYASR_NULLABLE TINYASR_NOESCAPE langs,
                                       const char *TINYASR_NULLABLE TINYASR_NOESCAPE start_lang, double (*TINYASR_NULLABLE clock)(void), uint32_t beam,
                                       int low_cpu);
const char *TINYASR_NULLABLE tinyasr_session_push(tinyasr_session *TINYASR_NULLABLE s, const float *TINYASR_NULLABLE TINYASR_NOESCAPE TINYASR_COUNTED_BY_OR_NULL(n) pcm, size_t n);
const char *TINYASR_NULLABLE tinyasr_session_finish(tinyasr_session *TINYASR_NULLABLE s);
const char *TINYASR_NULLABLE tinyasr_session_lang(const tinyasr_session *TINYASR_NULLABLE s); /* the current language's code (valid while the models are loaded) */
void tinyasr_session_free(tinyasr_session *TINYASR_NULLABLE s);

/* A recorded file (copied; langs and beam as for sessions): only the full-context pass, piece by piece. next returns the next piece's final
 * words as a JSON array of {"text","start","end"} (seconds), or NULL at the end. NULL if m is NULL. */
tinyasr_file *TINYASR_NULLABLE tinyasr_file_new(const tinyasr_models *TINYASR_NULLABLE m, const float *TINYASR_NULLABLE TINYASR_NOESCAPE TINYASR_COUNTED_BY_OR_NULL(n) pcm, size_t n,
                                 const char *TINYASR_NULLABLE TINYASR_NOESCAPE langs, uint32_t beam);

/* A recording's speech flags (n samples, 16 kHz, copied), made before its pack and language are known (a message: beside
 * its language ID): Silero VAD from vad (silero_vad.onnx's bytes; read here, not kept), its steps through parallel_for
 * as tinyasr_set_parallel_for's (NULL: one thread). The same flags as a pack's own VAD. NULL if the VAD doesn't load. */
tinyasr_speech *TINYASR_NULLABLE tinyasr_speech_new(const uint8_t *TINYASR_NULLABLE TINYASR_NOESCAPE TINYASR_COUNTED_BY_OR_NULL(vad_len) vad, size_t vad_len,
                                     const float *TINYASR_NULLABLE TINYASR_NOESCAPE TINYASR_COUNTED_BY_OR_NULL(n) pcm, size_t n,
                                     tinyasr_parallel_for TINYASR_NULLABLE parallel_for, void *TINYASR_NULLABLE user, uint32_t threads);
void tinyasr_speech_free(tinyasr_speech *TINYASR_NULLABLE s); /* flags no file took */
/* As tinyasr_file_new, from the recording's speech flags (the VAD doesn't run again). Takes s (never free it after).
 * NULL if m or s is NULL. */
tinyasr_file *TINYASR_NULLABLE tinyasr_file_new_speech(const tinyasr_models *TINYASR_NULLABLE m, tinyasr_speech *TINYASR_NULLABLE s, const char *TINYASR_NULLABLE TINYASR_NOESCAPE langs,
                                        uint32_t beam);
const char *TINYASR_NULLABLE tinyasr_file_lang(const tinyasr_file *TINYASR_NULLABLE f);
const char *TINYASR_NULLABLE tinyasr_file_next(tinyasr_file *TINYASR_NULLABLE f);
float tinyasr_file_progress(const tinyasr_file *TINYASR_NULLABLE f); /* 0..1; -1 for NULL */
void tinyasr_file_free(tinyasr_file *TINYASR_NULLABLE f);

/* A host's encoder for a file's full-context passes. Given fbank features (frames x 80) for the pack's language lang,
 * it writes te x D floats (D: the encoder's output width, 512 for every pack so far) into out (cap floats) and returns
 * te, or returns 0 to let tinyasr encode them itself. It may be called on any thread, one call at a time per file. */
typedef size_t (*tinyasr_host_encoder)(void *TINYASR_NULLABLE user, const float *TINYASR_NONNULL TINYASR_NOESCAPE TINYASR_COUNTED_BY(frames * 80) feats, size_t frames,
                                       uint32_t lang, float *TINYASR_NONNULL TINYASR_NOESCAPE TINYASR_COUNTED_BY(cap) out, size_t cap);
/* Every full-context encode of this file goes to enc (on whichever thread runs it) until the file is freed. Set it
 * before the first tinyasr_file_next. NULL: tinyasr's own. A live session never uses it. */
void tinyasr_file_set_encoder(tinyasr_file *TINYASR_NULLABLE f, tinyasr_host_encoder TINYASR_NULLABLE enc, void *TINYASR_NULLABLE user);
/* tinyasr's own full-context encoder on the given features, for checking a host's: te x D floats into out (cap floats),
 * returning te; 0 on NULL, fewer than 16 frames, a language the pack lacks or too little room. */
size_t tinyasr_encode_own(const tinyasr_models *TINYASR_NULLABLE m, const float *TINYASR_NULLABLE TINYASR_NOESCAPE TINYASR_COUNTED_BY_OR_NULL(frames * 80) feats, size_t frames,
                          uint32_t lang, float *TINYASR_NULLABLE TINYASR_NOESCAPE TINYASR_COUNTED_BY_OR_NULL(cap) out, size_t cap);

/* Stage timers, for measuring where a pass's time goes (temporary). Off unless the process environment has
 * TINYASR_PROFILE (any value) when tinyasr first runs (read once); with TINYASR_TIMELINE as well, also a timeline of a
 * file's steps. reset zeroes them; report writes every stage since (total ms, calls, an extra count), then the
 * timeline, into buf: UTF-8, NUL-terminated, cut to len - 1 bytes (nothing for NULL or 0). Process-wide; the stages
 * nest and add up over threads. */
void tinyasr_prof_reset(void);
void tinyasr_prof_report(char *TINYASR_NULLABLE TINYASR_NOESCAPE TINYASR_COUNTED_BY_OR_NULL(len) buf, size_t len);

#ifdef __clang__
#pragma clang diagnostic pop
#endif
#ifdef __cplusplus
}
#endif
#endif
