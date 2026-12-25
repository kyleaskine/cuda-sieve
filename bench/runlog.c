/* runlog.c -- implementation of the run log described in runlog.h. */

/* The Makefile builds the C sources as -std=c11, which is strict ISO C and
 * hides clock_gettime and localtime_r behind the feature-test macro. Declared
 * here rather than by loosening the standard for every C object. The loader
 * and time conversions themselves now live in platform.c, so this file needs
 * neither <dlfcn.h> nor <windows.h>. */
#ifndef _WIN32
#define _POSIX_C_SOURCE 200809L
#endif

#include "runlog.h"
#include "platform.h"

#include <stdio.h>
#include <stdarg.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <errno.h>

/* Build stamp. The Makefile defines this from `git describe --dirty`; the
 * fallback keeps a hand-built or exported tree compiling and says plainly that
 * the field is unknown rather than inventing a commit. */
#ifndef BENCH_GIT_DESC
#define BENCH_GIT_DESC "unknown"
#endif
/* Pricing -D's (NORM_FAST_LOG2, NORM_CANCEL_TOL=...). Empty in every shipping
 * build. Carried into the log header because otherwise a binary built with a
 * deliberately wrong norm stamps the same git description as a real one, and
 * its relations would be indistinguishable from production output. */
#ifndef BENCH_DEFS
#define BENCH_DEFS ""
#endif

/* nvmlDevice_t is an opaque pointer, so void * is the honest local spelling,
 * and NVML_SUCCESS is 0. Only the five entry points the heartbeat needs are
 * resolved, and none of them is required. */
typedef struct { unsigned int gpu, memory; } nvml_util_t;

static struct {
    FILE  *f;
    double period_ms;
    double t_next;
    double t_open;              /* monotonic, for the elapsed column       */
    int    failed;              /* a write failed; warned once, log closed  */
    int    quiet;               /* runlog_quiet: drop records (slabcal)     */
    void  *lib;                 /* libnvidia-ml handle, or NULL             */
    void  *dev;                 /* nvmlDevice_t for this process's card     */
    int  (*nvml_shutdown)(void);
    int  (*nvml_util)(void *, nvml_util_t *);
    int  (*nvml_power)(void *, unsigned int *);
} L;

int runlog_active(void) { return L.f != NULL; }

/* Drop every record and warning until turned back off.
 *
 * For slab calibration's throwaway probe bands and nothing else. Their
 * conditions are real but describe a special-q that was sieved and discarded,
 * and this file is the artifact that outlives the run -- a reader cannot tell
 * a probe's "slab skipped" from the task's. Both halves of runlog_warn go,
 * stderr included, because five probe bands' warnings at startup would bury
 * the ones that mean something. A probe that FAILS is reported by the
 * calibrator itself, by name and rung, outside this. */
void runlog_quiet(int on) { L.quiet = on ? 1 : 0; }

const char *runlog_build_desc(void) { return BENCH_GIT_DESC; }

const char *runlog_build_defs(void) { return BENCH_DEFS; }

/* ---- open / close ------------------------------------------------------ */

/* The monotonic clock, not the wall clock the timestamps use: NTP steps and DST
 * both move the wall clock, and a backwards step would stall the heartbeat for
 * the length of the step on a run that is otherwise healthy. */
static double runlog_now_ms(void)
{
    return bench_monotonic_ms();
}

int runlog_open(const char *path, double period_s)
{
    if (!path) return 0;
    /* "ab": the run log is machine-parsed (relgeom.py, the oracle sweep
     * scripts), so it stays LF-only whichever platform produced it. Every
     * record is explicitly flushed below, so nothing here depends on the
     * line buffering that MSVC would silently turn into full buffering. */
    L.f = fopen(path, "ab");
    if (!L.f) {
        fprintf(stderr, "  warning: cannot open run log %s (%s); continuing"
                " without it\n", path, strerror(errno));
        L.failed = 1;
        return -1;
    }
    /* Line buffered: a kill -9 loses at most the record being written, never a
     * block of complete ones sitting in a 4 KB buffer.
     *
     * The size is explicit because it has to be. glibc reads a 0 here as "pick
     * a default", but MSVC requires 2 <= size <= INT_MAX whenever the buffer
     * pointer is NULL, and a 0 reaches the CRT's invalid-parameter handler --
     * which does not return. It terminates the process through __fastfail,
     * reported as 0xC0000409, the SAME status Windows uses for a stack-buffer
     * overrun. So the failure presented as memory corruption in code that has
     * none: bench.exe died here, right after opening the log and before
     * writing a single record, on every Windows run that passed --log.
     *
     * MSVC also treats _IOLBF as full buffering, so the guarantee in the
     * paragraph above rests on the explicit fflush after every record in
     * runlog_vwrite and runlog_note rather than on the mode. */
    setvbuf(L.f, NULL, _IOLBF, 4096);
    L.period_ms = period_s > 0.0 ? period_s * 1000.0 : 300000.0;
    L.t_open = runlog_now_ms();
    L.t_next = L.t_open + L.period_ms;
    return 0;
}

void runlog_close(void)
{
    if (L.f) { fclose(L.f); L.f = NULL; }
    if (L.lib) {
        if (L.nvml_shutdown) L.nvml_shutdown();
        bench_dlclose(L.lib);
        L.lib = NULL;
    }
    L.dev = NULL;
    L.nvml_shutdown = NULL;
    L.nvml_util = NULL;
    L.nvml_power = NULL;
}

int runlog_due(void)
{
    const double now = runlog_now_ms();
    if (!L.f || now < L.t_next) return 0;
    /* From now, not from the previous deadline: a q that overruns the period
     * (a slow band, a suspended process) must not leave the log owing a burst
     * of back-to-back records to catch up. */
    L.t_next = now + L.period_ms;
    return 1;
}

/* ---- writing ----------------------------------------------------------- */

static void runlog_stamp(char *out, size_t n)
{
    const time_t t = time(NULL);
    struct tm tmv;
    /* POSIX strftime supplies %z; MSVC does not. Use UTC on Windows so the
     * timestamp remains unambiguous without having to synthesize an offset. */
#ifdef _WIN32
    if (bench_gmtime(&t, &tmv) ||
        !strftime(out, n, "%Y-%m-%dT%H:%M:%SZ", &tmv))
        snprintf(out, n, "%lld", (long long)t);
#else
    if (bench_localtime(&t, &tmv) ||
        !strftime(out, n, "%Y-%m-%dT%H:%M:%S%z", &tmv))
        snprintf(out, n, "%lld", (long long)t);
#endif
}

/* A failed write is reported once and then the log is closed: the usual cause
 * is a full or unwritable filesystem, which will not fix itself, and one
 * warning per record for the remaining hours of a band would bury the stderr
 * BOINC uploads. */
static void runlog_fail(const char *what)
{
    if (!L.failed) {
        L.failed = 1;
        fprintf(stderr, "  warning: run log %s failed (%s); continuing without"
                " it\n", what, strerror(errno));
    }
    if (L.f) { fclose(L.f); L.f = NULL; }
}

static void runlog_vwrite(const char *prefix, const char *fmt, va_list ap)
{
    if (L.quiet) return;
    if (!L.f) return;
    if (fprintf(L.f, "%s", prefix) < 0 ||
        vfprintf(L.f, fmt, ap) < 0 ||
        fputc('\n', L.f) == EOF) {
        runlog_fail("write");
        return;
    }
    /* Line buffering makes this normally a no-op; it is here so `tail -f` on
     * the log of a wedged run shows the last record rather than a stale
     * buffer. No fsync: the .part and its sidecar are the durable artifacts
     * (ckpt.h) and this file is a record of them, not a substitute. */
    if (fflush(L.f)) runlog_fail("flush");
}

/* Shared note writer: flattens control characters in both key and value so a
 * multi-line string can never break the `#`-comment invariant (`grep -v '^#'`
 * leaves records alone), with no fixed key-length cap. If `truncated` is set
 * (only possible on heap OOM for >4.6 KB notes), warns to stderr and appends
 * an explicit tag instead of dropping bytes silently. */
static void runlog_write_note_flat(const char *key, char *buf,
                                   int truncated, size_t full_len)
{
    const char *k = key ? key : "";
    size_t klen = strlen(k), i;
    int err = 0;
    if (!L.f) return;
    if (fputs("# ", L.f) == EOF) err = 1;
    for (i = 0; !err && i < klen; i++) {
        unsigned char c = (unsigned char)k[i];
        if (fputc((c < 0x20 || c == 0x7f) ? ' ' : (int)c, L.f) == EOF)
            err = 1;
    }
    for (i = klen; !err && i < 11; i++)
        if (fputc(' ', L.f) == EOF) err = 1;
    if (!err && fputc(' ', L.f) == EOF) err = 1;

    for (i = 0; buf[i]; i++)
        if ((unsigned char)buf[i] < 0x20 || buf[i] == 0x7f) buf[i] = ' ';
    if (truncated) {
        fprintf(stderr, "  warning: run log note '%s' truncated (%zu bytes)\n",
                k, full_len);
        if (!err && fprintf(L.f, "%s [truncated:%zu]\n", buf, full_len) < 0)
            err = 1;
    } else {
        if (!err && fprintf(L.f, "%s\n", buf) < 0)
            err = 1;
    }
    if (err || fflush(L.f))
        runlog_fail("write");
}

void runlog_note(const char *key, const char *fmt, ...)
{
    va_list ap, ap2;
    char stack_val[4600];
    /* runlog_quiet applies HERE TOO, not only to records and warnings. A
     * calibration probe band runs the whole configuration-note path
     * (bucket, q-pipeline, fill-ahead, resieve-scan, slab-fill-ahead,
     * fill-merge, fill-s0: ~8-10 notes), each describing a slab plan that
     * band alone uses. Left live they land in the run log beside the real
     * band's and nothing distinguishes them, so a reader a week later cannot
     * tell which `bucket` line belongs to the run that produced the
     * relations. calibcheck.sh asserts stdout silence only, so this escaped
     * both the gate and the first review. */
    char *buf = stack_val;
    char *heap_val = NULL;
    int need, truncated = 0;

    if (L.quiet) return;
    if (!L.f) return;
    /* Formatted first, then flattened. Stack buffer handles normal notes with
     * zero allocations; longer notes allocate exact space rather than silently
     * truncating. A formatting error skips only this note rather than closing
     * the log for the rest of the band. */
    va_start(ap, fmt);
    va_copy(ap2, ap);
    need = vsnprintf(stack_val, sizeof stack_val, fmt, ap);
    va_end(ap);
    if (need < 0) {
        va_end(ap2);
        fprintf(stderr, "  warning: run log note '%s' format failed; skipping"
                " note\n", key ? key : "");
        return;
    }
    if ((size_t)need >= sizeof stack_val) {
        heap_val = (char *)malloc((size_t)need + 1);
        if (heap_val) {
            int n2 = vsnprintf(heap_val, (size_t)need + 1, fmt, ap2);
            if (n2 < 0) {
                va_end(ap2);
                free(heap_val);
                fprintf(stderr, "  warning: run log note '%s' format failed;"
                        " skipping note\n", key ? key : "");
                return;
            }
            buf = heap_val;
        } else {
            truncated = 1;
        }
    }
    va_end(ap2);
    runlog_write_note_flat(key, buf, truncated, (size_t)need);
    free(heap_val);
}

static int argv_safe_char(unsigned char c)
{
    if ((c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') ||
        (c >= '0' && c <= '9'))
        return 1;
    return strchr("_@%+=:,./-", (int)c) != NULL;
}

static void argv_classify(const char *s, int *needs_quote, int *has_ctrl)
{
    const unsigned char *p;
    *needs_quote = 0;
    *has_ctrl = 0;
    if (!s || !*s) {
        *needs_quote = 1;
        return;
    }
    for (p = (const unsigned char *)s; *p; p++) {
        if (*p < 0x20 || *p == 0x7f) {
            *has_ctrl = 1;
            *needs_quote = 1;
        } else if (!argv_safe_char(*p)) {
            *needs_quote = 1;
        }
    }
}

static size_t argv_put_char(char *dst, size_t cap, size_t pos, char ch)
{
    if (dst && cap > 0 && pos + 1 < cap) dst[pos] = ch;
    return pos + 1;
}

static size_t argv_emit_arg(char *dst, size_t cap, size_t pos, const char *s)
{
    static const char hex[] = "0123456789abcdef";
    int needs_quote = 0, has_ctrl = 0;
    const unsigned char *p;
    if (!s) s = "";
    argv_classify(s, &needs_quote, &has_ctrl);
    if (!needs_quote) {
        for (p = (const unsigned char *)s; *p; p++)
            pos = argv_put_char(dst, cap, pos, (char)*p);
        return pos;
    }
    if (has_ctrl) {
        /* ANSI-C $'...' quoting preserves control characters losslessly as
         * printable ASCII so nothing < 0x20 or 0x7f reaches the flattener. */
        pos = argv_put_char(dst, cap, pos, '$');
        pos = argv_put_char(dst, cap, pos, '\'');
        for (p = (const unsigned char *)s; *p; p++) {
            unsigned char c = *p;
            if (c == '\\' || c == '\'') {
                pos = argv_put_char(dst, cap, pos, '\\');
                pos = argv_put_char(dst, cap, pos, (char)c);
            } else if (c == '\n') {
                pos = argv_put_char(dst, cap, pos, '\\');
                pos = argv_put_char(dst, cap, pos, 'n');
            } else if (c == '\r') {
                pos = argv_put_char(dst, cap, pos, '\\');
                pos = argv_put_char(dst, cap, pos, 'r');
            } else if (c == '\t') {
                pos = argv_put_char(dst, cap, pos, '\\');
                pos = argv_put_char(dst, cap, pos, 't');
            } else if (c < 0x20 || c == 0x7f) {
                pos = argv_put_char(dst, cap, pos, '\\');
                pos = argv_put_char(dst, cap, pos, 'x');
                pos = argv_put_char(dst, cap, pos, hex[c >> 4]);
                pos = argv_put_char(dst, cap, pos, hex[c & 0x0f]);
            } else {
                pos = argv_put_char(dst, cap, pos, (char)c);
            }
        }
        pos = argv_put_char(dst, cap, pos, '\'');
        return pos;
    }
    pos = argv_put_char(dst, cap, pos, '\'');
    for (p = (const unsigned char *)s; *p; p++) {
        if (*p == '\'') {
            pos = argv_put_char(dst, cap, pos, '\'');
            pos = argv_put_char(dst, cap, pos, '\\');
            pos = argv_put_char(dst, cap, pos, '\'');
            pos = argv_put_char(dst, cap, pos, '\'');
        } else {
            pos = argv_put_char(dst, cap, pos, (char)*p);
        }
    }
    pos = argv_put_char(dst, cap, pos, '\'');
    return pos;
}

size_t runlog_format_argv(char *dst, size_t cap, int argc, char *const *argv)
{
    size_t pos = 0;
    int i;
    if (argc < 0) argc = 0;
    for (i = 0; i < argc; i++) {
        if (i > 0) pos = argv_put_char(dst, cap, pos, ' ');
        pos = argv_emit_arg(dst, cap, pos, argv ? argv[i] : "");
    }
    if (dst && cap > 0)
        dst[pos < cap ? pos : cap - 1] = '\0';
    return pos;
}

void runlog_note_argv(const char *key, int argc, char *const *argv)
{
    char stack_val[4600];   /* quiet applies here too: see runlog_note */
    char *buf = stack_val;
    char *heap_val = NULL;
    size_t total;
    int truncated = 0;

    if (L.quiet) return;
    if (!L.f) return;
    total = runlog_format_argv(stack_val, sizeof stack_val, argc, argv);
    if (total >= sizeof stack_val) {
        heap_val = (char *)malloc(total + 1);
        if (heap_val) {
            runlog_format_argv(heap_val, total + 1, argc, argv);
            buf = heap_val;
        } else {
            truncated = 1;
        }
    }
    runlog_write_note_flat(key, buf, truncated, total);
    free(heap_val);
}

/* Timestamp, then seconds since this log was opened -- from the MONOTONIC
 * clock, so it survives what the timestamp cannot. Observed on this box
 * 2026-08-16: WSL2 resyncs its clock to the Windows host, and one band's
 * records came out with a two-second backwards step in the middle, which makes
 * a wall-clock delta between two records meaningless and can make one appear
 * to precede the record above it. The elapsed column is the one to compute
 * rates from; the timestamp is for lining a run up against a wall meter,
 * another machine, or a note in RESULTS.md. */
static void runlog_prefix(char *pre, size_t n)
{
    char ts[40];
    runlog_stamp(ts, sizeof ts);
    snprintf(pre, n, "%s +%.0fs  ", ts,
             (runlog_now_ms() - L.t_open) / 1000.0);
}

void runlog_record(const char *fmt, ...)
{
    va_list ap;
    char pre[64];
    if (!L.f) return;
    runlog_prefix(pre, sizeof pre);
    va_start(ap, fmt);
    runlog_vwrite(pre, fmt, ap);
    va_end(ap);
}

void runlog_warn(const char *fmt, ...)
{
    va_list ap;
    if (L.quiet) return;
    va_start(ap, fmt);
    vfprintf(stderr, fmt, ap);
    va_end(ap);
    fputc('\n', stderr);
    if (L.f) {
        char pre[80], stamp[64];
        /* Leading newlines are terminal spacing -- they exist to break away
         * from the \r progress line -- and in a log they would split the
         * record from its own timestamp. They belong to stderr only. */
        while (*fmt == '\n' || *fmt == ' ') fmt++;
        runlog_prefix(stamp, sizeof stamp);
        snprintf(pre, sizeof pre, "%sWARNING  ", stamp);
        va_start(ap, fmt);
        runlog_vwrite(pre, fmt, ap);
        va_end(ap);
    }
}

/* ---- NVML, resolved at run time ---------------------------------------- */

/* Candidate NVML library names, tried in order.
 *
 * POSIX: the versioned soname, not "libnvidia-ml.so" -- the unversioned link
 * is part of the toolkit's development package, which a volunteer host or a
 * container carrying only the driver need not have.
 *
 * Windows: nvml.dll is normally in the system directory, but some driver
 * packages install it only under the NVSMI directory, which is not on the
 * default search path. Without the second candidate those hosts silently log
 * gpu=n/a board=n/a. */
static const char *const nvml_names[] = {
#ifdef _WIN32
    "nvml.dll",
    "C:\\Program Files\\NVIDIA Corporation\\NVSMI\\nvml.dll",
#else
    "libnvidia-ml.so.1",
#endif
    NULL
};

/* ONE implementation for both platforms. dlopen/dlsym/dlclose differ only in
 * spelling, and that spelling now lives in the platform layer -- this was two
 * near-identical 33-line copies that had to be kept in step by hand, and every
 * new NVML entry point had to be added to both. */
int runlog_gpu_bind(const char *pci_bus_id)
{
    int (*nvml_init)(void) = NULL;
    int (*nvml_byid)(const char *, void **) = NULL;
    void *lib = NULL;
    int inited = 0, i;

    if (L.lib || !pci_bus_id) return -1;
    for (i = 0; nvml_names[i] && !lib; i++)
        lib = bench_dlopen(nvml_names[i]);
    if (!lib) return -1;

    bench_dlsym(lib, "nvmlInit_v2", &nvml_init);
    bench_dlsym(lib, "nvmlDeviceGetHandleByPciBusId_v2", &nvml_byid);
    bench_dlsym(lib, "nvmlShutdown", &L.nvml_shutdown);
    bench_dlsym(lib, "nvmlDeviceGetUtilizationRates", &L.nvml_util);
    bench_dlsym(lib, "nvmlDeviceGetPowerUsage", &L.nvml_power);

    /* `inited` tracks whether nvmlInit_v2 actually RAN, which is not the same
     * as whether it resolved. The previous condition was "if (nvml_init &&
     * L.nvml_shutdown)", so a library where nvmlDeviceGetHandleByPciBusId_v2
     * failed to resolve short-circuited before nvml_init() was ever called and
     * then called nvmlShutdown against a library that was never initialised. */
    if (!nvml_init || !nvml_byid) goto fail;
    if (nvml_init() != 0) goto fail;
    inited = 1;
    if (nvml_byid(pci_bus_id, &L.dev) != 0 || !L.dev) goto fail;

    L.lib = lib;
    return 0;

fail:
    if (inited && L.nvml_shutdown) L.nvml_shutdown();
    bench_dlclose(lib);
    L.dev = NULL;
    L.nvml_shutdown = NULL;
    L.nvml_util = NULL;
    L.nvml_power = NULL;
    return -1;
}

int runlog_gpu_util(unsigned int *pct)
{
    nvml_util_t u;
    if (!L.dev || !L.nvml_util) return -1;
    if (L.nvml_util(L.dev, &u) != 0) return -1;
    *pct = u.gpu;
    return 0;
}

int runlog_gpu_watts(double *w)
{
    unsigned int mw = 0;
    if (!L.dev || !L.nvml_power) return -1;
    if (L.nvml_power(L.dev, &mw) != 0) return -1;
    *w = mw / 1000.0;
    return 0;
}
