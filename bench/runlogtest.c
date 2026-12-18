/* runlogtest.c -- CPU-only regression tests for runlog_note, runlog_note_argv,
 * and runlog_format_argv. */
#ifndef _WIN32
#define _POSIX_C_SOURCE 200809L
#endif

#include "runlog.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

static int fail_count = 0;

static char *read_all(const char *path, size_t *len_out)
{
    FILE *f = fopen(path, "rb");
    long sz;
    char *buf;
    if (!f) return NULL;
    if (fseek(f, 0, SEEK_END) != 0 || (sz = ftell(f)) < 0 || fseek(f, 0, SEEK_SET) != 0) {
        fclose(f);
        return NULL;
    }
    buf = (char *)malloc((size_t)sz + 1);
    if (!buf) { fclose(f); return NULL; }
    if (sz > 0 && fread(buf, 1, (size_t)sz, f) != (size_t)sz) {
        free(buf);
        fclose(f);
        return NULL;
    }
    buf[sz] = '\0';
    fclose(f);
    if (len_out) *len_out = (size_t)sz;
    return buf;
}

static size_t count_lines(const char *s)
{
    size_t n = 0;
    for (; *s; s++) if (*s == '\n') n++;
    return n;
}

static void check(int cond, const char *msg)
{
    if (!cond) {
        fprintf(stderr, "FAIL: %s\n", msg);
        fail_count++;
    }
}

int main(void)
{
    char root[] = "/tmp/cuda-sieve-runlogtest.XXXXXX";
    char path[256];

    if (!mkdtemp(root)) {
        perror("mkdtemp");
        return 1;
    }
    if (snprintf(path, sizeof path, "%s/test.log", root) >= (int)sizeof path) {
        fprintf(stderr, "FAIL: temp path overflow\n");
        rmdir(root);
        return 1;
    }

    /* 1. Short note + control-character flattening + sanitized/long key. */
    check(runlog_open(path, 60.0) == 0, "open log 1");
    runlog_note("short", "alpha\nbeta\rgamma\tdelta\x7f" "omega");
    runlog_note("bad\nkey\tlong_0123456789012345678901234567890123456789", "ok");
    runlog_close();
    {
        size_t len = 0;
        char *got = read_all(path, &len);
        check(got != NULL, "read log 1");
        if (got) {
            const char *expect =
                "# short       alpha beta gamma delta omega\n"
                "# bad key long_0123456789012345678901234567890123456789 ok\n";
            check(count_lines(got) == 2, "short + sanitized-key notes are 2 lines");
            check(strcmp(got, expect) == 0, "short note and sanitized long key match");
            if (strcmp(got, expect) != 0)
                fprintf(stderr, "  got:\n%s  expect:\n%s", got, expect);
            free(got);
        }
    }
    remove(path);

    /* 2. Long note (>10 KB, well past 4600-byte stack fast path) — zero truncation. */
    {
        const size_t n = 10000;
        char *big = (char *)malloc(n + 1);
        check(big != NULL, "alloc big note");
        if (big) {
            size_t i, len = 0;
            char *got;
            for (i = 0; i < n; i++) big[i] = (char)('a' + (i % 26));
            big[0] = 'S';
            big[n - 1] = 'E';
            big[n] = '\0';
            check(runlog_open(path, 60.0) == 0, "open log 2");
            runlog_note("long", "%s", big);
            runlog_close();
            got = read_all(path, &len);
            check(got != NULL, "read log 2");
            if (got) {
                const size_t pre_len = strlen("# long        ");
                check(count_lines(got) == 1, "long note is 1 line");
                check(len == pre_len + n + 1, "long note exact byte length (no truncation)");
                check(strncmp(got, "# long        S", pre_len + 1) == 0, "long note prefix");
                check(len >= 2 && got[len - 2] == 'E' && got[len - 1] == '\n', "long note tail");
                check(strstr(got, "[truncated:") == NULL, "long note not truncated");
                free(got);
            }
            free(big);
        }
    }
    remove(path);

    /* 3. Normal unquoted argv stays clean and readable. */
    {
        char *argv[] = {
            "./bench", "--poly", "../oracle/c183.poly",
            "--qrange", "1000:2000", "--lambda0=1.95"
        };
        char *got;
        check(runlog_open(path, 60.0) == 0, "open log 3");
        runlog_note_argv("argv", 6, argv);
        runlog_close();
        got = read_all(path, NULL);
        check(got != NULL, "read log 3");
        if (got) {
            check(strcmp(got,
                "# argv        ./bench --poly ../oracle/c183.poly --qrange 1000:2000 --lambda0=1.95\n") == 0,
                "plain argv unquoted");
            free(got);
        }
    }
    remove(path);

    /* 4. Quoting & lossless control-char escaping: spaces, empty, quotes, metachars,
     *    tabs/newlines/ctrl bytes ($'...'), and NULL. */
    {
        char *argv[] = {
            "./bench",
            "--poly",
            "/tmp/my dir/c152 poly.poly",
            "",
            "it's 'quoted'",
            "a\"b$c;d\\e",
            "line1\nline2\tend\r\x01\x7f'\\",
            NULL
        };
        char *got;
        check(runlog_open(path, 60.0) == 0, "open log 4");
        runlog_note_argv("argv", 8, argv);
        runlog_close();
        got = read_all(path, NULL);
        check(got != NULL, "read log 4");
        if (got) {
            const char *expect =
                "# argv        ./bench --poly '/tmp/my dir/c152 poly.poly' '' "
                "'it'\\''s '\\''quoted'\\''' 'a\"b$c;d\\e' "
                "$'line1\\nline2\\tend\\r\\x01\\x7f\\'\\\\' ''\n";
            check(count_lines(got) == 1, "quoted argv is 1 line");
            check(strcmp(got, expect) == 0, "quoted argv lossless escaping");
            if (strcmp(got, expect) != 0)
                fprintf(stderr, "  got:    %s  expect: %s", got, expect);
            free(got);
        }
    }
    remove(path);

    /* 5. Empty argc == 0 produces clean line. */
    {
        char *got;
        check(runlog_open(path, 60.0) == 0, "open log 5");
        runlog_note_argv("argv", 0, NULL);
        runlog_close();
        got = read_all(path, NULL);
        check(got != NULL, "read log 5");
        if (got) {
            check(strcmp(got, "# argv        \n") == 0, "argc=0 clean");
            free(got);
        }
    }
    remove(path);

    /* 6. Long argv (>8 KB across 200 args, well past old 4 KB cmd[]) — zero truncation. */
    {
        const int nargs = 200;
        char **argv = (char **)calloc((size_t)nargs, sizeof(char *));
        int i, alloc_ok = (argv != NULL);
        check(alloc_ok, "alloc long argv");
        if (alloc_ok) {
            for (i = 0; i < nargs; i++) {
                argv[i] = (char *)malloc(64);
                if (!argv[i]) { alloc_ok = 0; break; }
                snprintf(argv[i], 64, "/path with space/arg_%03d_payload_0123456789", i);
            }
            check(alloc_ok, "alloc long argv elements");
        }
        if (alloc_ok) {
            size_t len = 0;
            char *got;
            check(runlog_open(path, 60.0) == 0, "open log 6");
            runlog_note_argv("argv", nargs, argv);
            runlog_close();
            got = read_all(path, &len);
            check(got != NULL, "read log 6");
            if (got) {
                check(count_lines(got) == 1, "long argv is 1 line");
                check(len > 8000, "long argv > 8 KB");
                check(strstr(got, "'/path with space/arg_000_payload_0123456789'") != NULL,
                      "long argv has first arg");
                check(strstr(got, "'/path with space/arg_199_payload_0123456789'\n") != NULL,
                      "long argv has last arg intact");
                check(strstr(got, "[truncated:") == NULL, "long argv not truncated");
                free(got);
            }
        }
        if (argv) {
            for (i = 0; i < nargs; i++) free(argv[i]);
            free(argv);
        }
    }
    remove(path);

    /* 7. Direct bounds/truncation tests of runlog_format_argv across every cap
     *    (0, 1, mid-escape, exact-1, exact, and +1) with canary bytes. */
    {
        char *argv[] = {"a b", "it's", "x\ty"};
        const char *full = "'a b' 'it'\\''s' $'x\\ty'";
        const size_t full_len = strlen(full);
        size_t cap;

        check(runlog_format_argv(NULL, 0, 3, argv) == full_len, "format_argv size query");
        for (cap = 1; cap <= full_len + 2; cap++) {
            char buf[64];
            size_t ret;
            memset(buf, 0x5a, sizeof buf);
            ret = runlog_format_argv(buf, cap, 3, argv);
            check(ret == full_len, "format_argv returns full length on every cap");
            check(buf[cap] == 0x5a, "format_argv does not write past cap");
            if (cap <= full_len) {
                check(strlen(buf) == cap - 1, "format_argv clamps to cap - 1");
                check(strncmp(buf, full, cap - 1) == 0, "format_argv prefix matches");
            } else {
                check(strcmp(buf, full) == 0, "format_argv exact match when cap > full_len");
            }
        }
    }

    rmdir(root);

    if (fail_count) {
        fprintf(stderr, "runlogtest: %d FAILED\n", fail_count);
        return 1;
    }
    printf("runlogtest: all 7 suites PASS\n");
    return 0;
}
