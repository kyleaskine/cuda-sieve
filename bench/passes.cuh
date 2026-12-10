/* passes.cuh -- --q-shape-passes: every special-q sieved at the rectangle its
 * lattice wants, in one invocation. Included by bench_main.cu only.
 *
 * WHAT. A (q, rho) whose reduced q-lattice is stretched (|long|/|short| well
 * above the rectangle's own I/2J) maps the fixed I x J rectangle onto a
 * stretched (a, b) region of large norms and yields 0.3-0.9x its neighbours.
 * Given a rectangle 4^K times wider at the same area (logI + K, J >> K) it
 * yields like the balanced ones (findings/policy2.md section 2). The pipeline
 * fixes logI at setup (factor-base split, slab plan, norm setup, small-sieve
 * tiers), so a pass is a whole band: --q-shape-pass K/N sieves only the pairs
 * of shape class K at logI + K. This driver runs those bands one after the
 * other in this process -- re-entering bench_main_impl with a rewritten argv
 * -- and merges their relations into the one --relations file.
 *
 * ORDER. The range is cut into chunks and every chunk is sieved by all its
 * passes before the next is planned. Under --target-rels that keeps the q
 * reached minimal (pass-major over an open range would run class 0 upward
 * alone first, to higher q, lower yield and more duplicates) and the target
 * can only stop the run inside the last chunk. A band with a fixed end
 * (--qrange MIN:MAX or --nq) and no target is one chunk: every pair is
 * sieved either way, and one chunk pays the per-pass setup once.
 *
 * FILES. Pass K of chunk C runs as an ordinary band with --relations
 * NAME.cC.pK, so its own staging, checkpoint, lock and resume are the
 * pipeline's, unchanged. When it commits, the driver appends it to NAME.part,
 * fsyncs, records the new length in NAME.part.passes (written atomically) and
 * only then removes NAME.cC.pK. The sidecar also records which (chunk, pass)
 * has been started, so a rerun of the same command after a crash or a clean
 * stop truncates NAME.part to the recorded length, adopts a pass file that
 * committed before the sidecar caught up, lets a started pass resume from its
 * own checkpoint, and deletes the files of a pass the sidecar never started
 * (left by a lost sidecar or --restart). A NAME.part with a single-run
 * checkpoint (NAME.part.ckpt) is refused rather than mixed in, and a single
 * run refuses this driver's NAME.part, which has no .ckpt. The last step
 * marks the sidecar done, renames NAME.part to NAME, and removes the sidecar.
 */

/* What a run without --q-shape-passes gets: 1 = auto, 0 = off. */
#ifndef Q_SHAPE_PASSES_DEFAULT_AUTO
#define Q_SHAPE_PASSES_DEFAULT_AUTO 1
#endif

#define PASSES_VERSION 1
#define PASSES_MAX 4
/* Chunks under --target-rels. A chunk spans at most PASSES_SPAN of its first
 * q (pass 0 runs that far ahead of the others, which is what the target can
 * cut short), unless the passes' setup would then exceed 1/PASSES_SETUP_X of
 * the chunk's time; at least PASSES_MIN_PAIRS pairs. The first chunk, which
 * measures the time per pair and the setup, spans half of PASSES_SPAN. */
#define PASSES_SPAN 0.10
#define PASSES_SETUP_X 50.0
#define PASSES_MIN_PAIRS 500ull

typedef struct {
    int pipeline, qlist, pass_given, candidates, restart, skip_on, skip_set;
    const char *mode;              /* --q-shape-passes value, NULL = auto  */
    double chunk_s;                /* --q-shape-chunk S, 0 = auto          */
    unsigned long long chunk_pairs;/* --q-shape-chunk Np: fixed, 0 = timed */
    const char *relations, *poly;  /* as typed (logical under BOINC)       */
    int logI, J_set, maxbits_set, sq_side;
    uint32_t J;
    int qrange;
    uint64_t qmin, qmax, target;
    uint32_t nq;
} passes_args_t;

typedef struct {
    char key[3072];
    unsigned chunk;
    uint64_t lo, hi;               /* current chunk; hi 0 = not yet planned */
    uint32_t pass, started;        /* next pass of the chunk; begun?        */
    unsigned long long cnt[PASSES_MAX];
    unsigned long long bytes, rels, pairs, chunk_pairs, next_pairs;
    double ms, chunk_wall_ms, chunk_band_ms;
    int done;
} passes_state_t;

static int passes_flag_is(const char *a, const char *f) { return !strcmp(a, f); }

/* Scans the few flags the driver needs, last one wins like the parser. The
 * full parse and every validation stay bench_main_impl's: a sub-run gets the
 * same argv, so a bad flag fails there exactly as without the driver. */
static int passes_scan(int argc, char **argv, passes_args_t *A)
{
    memset(A, 0, sizeof *A);
    A->logI = 15; A->sq_side = 1; A->skip_on = 1;
    for (int i = 1; i < argc; i++) {
        const char *a = argv[i];
        const char *v = i + 1 < argc ? argv[i + 1] : NULL;
        if (passes_flag_is(a, "--pipeline")) A->pipeline = 1;
        else if (passes_flag_is(a, "--qlist")) A->qlist = 1;
        else if (passes_flag_is(a, "--q-shape-pass")) A->pass_given = 1;
        else if (passes_flag_is(a, "--candidates")) A->candidates = 1;
        else if (passes_flag_is(a, "--restart")) A->restart = 1;
        else if (passes_flag_is(a, "--no-q-shape-skip")) { A->skip_on = 0; A->skip_set = 1; }
        else if (!v) continue;
        else if (passes_flag_is(a, "--q-shape-skip")) {
            A->skip_on = strtod(v, NULL) > 0.0; A->skip_set = 1; i++;
        }
        else if (passes_flag_is(a, "--q-shape-passes")) { A->mode = v; i++; }
        else if (passes_flag_is(a, "--q-shape-chunk")) {
            char *end = NULL;
            const double x = strtod(v, &end);
            if (!end || (*end && strcmp(end, "p")) || !(x > 0.0) || x > 1e9) {
                fprintf(stderr, "--q-shape-chunk wants S (seconds, > 0) or Np"
                        " (pairs)\n");
                return -1;
            }
            if (*end) { A->chunk_pairs = (unsigned long long)x; A->chunk_s = 0.0; }
            else { A->chunk_s = x; A->chunk_pairs = 0; }
            i++;
        }
        else if (passes_flag_is(a, "--relations")) { A->relations = v; i++; }
        else if (passes_flag_is(a, "--poly")) { A->poly = v; i++; }
        else if (passes_flag_is(a, "--logI")) { A->logI = atoi(v); i++; }
        else if (passes_flag_is(a, "--J")) { A->J = (uint32_t)strtoul(v, 0, 10); A->J_set = 1; i++; }
        else if (passes_flag_is(a, "--maxbits")) { A->maxbits_set = 1; i++; }
        else if (passes_flag_is(a, "--sq-side")) { A->sq_side = atoi(v); i++; }
        else if (passes_flag_is(a, "--qrange")) {
            if (bench_parse_qrange(v, &A->qmin, &A->qmax)) return 0; /* parser reports */
            A->qrange = 1; i++;
        }
        else if (passes_flag_is(a, "--nq")) { A->nq = (uint32_t)strtoul(v, 0, 10); i++; }
        else if (passes_flag_is(a, "--target-rels")) { A->target = strtoull(v, 0, 10); i++; }
    }
    if (!A->J_set && A->logI >= 2 && A->logI <= 20) A->J = 1u << (A->logI - 1);
    return 0;
}

/* auto: N = 3 up to logI 14 (passes at I+1, I+2 <= I16), 2 at logI 15 (the
 * second pass at I16, 4 slabs), off above: I17's 16 slabs cost more per pair
 * than a wider rectangle recovers (findings/passes.md). */
static uint32_t passes_auto_n(int logI)
{
    if (logI <= 14) return 3;
    if (logI == 15) return 2;
    return 0;
}

/* Resolves the mode. 0 = run the ordinary single band; 1 = drive; -1 =
 * refuse. *n, *b get the pass count and first class boundary. */
static int passes_decide(const passes_args_t *A, uint32_t *n, double *b)
{
    const int expl = A->mode && strcmp(A->mode, "auto");
    *n = 0; *b = 1.0;
    if (!A->mode && !Q_SHAPE_PASSES_DEFAULT_AUTO) return 0;
    if (A->mode && (!strcmp(A->mode, "off") || !strcmp(A->mode, "0") ||
                    !strcmp(A->mode, "1")))
        return 0;
    if (expl) {
        unsigned nn = 0; int used = 0; double bb = 1.0;
        if (sscanf(A->mode, "%u%n", &nn, &used) != 1 ||
            (A->mode[used] && (A->mode[used] != '@' ||
                               sscanf(A->mode + used + 1, "%lf", &bb) != 1)) ||
            nn < 2 || nn > PASSES_MAX || !(bb >= 0.0 && bb <= 8.0)) {
            fprintf(stderr, "--q-shape-passes wants auto, off, or N[@B] with"
                    " 2 <= N <= %d, 0 <= B <= 8\n", PASSES_MAX);
            return -1;
        }
        *n = nn; *b = bb;
    } else {
        *n = passes_auto_n(A->logI);
    }
    /* Where the driver does not apply. Explicitly asked for, that is an
     * error; by default the run is the ordinary one. */
    {
        const char *why = NULL;
        if (!A->pipeline) why = "--pipeline";
        else if (A->pass_given) why = "no --q-shape-pass (it is one pass of this)";
        else if (A->qlist) why = "--qrange, not --qlist";
        else if (!A->qrange) why = "--qrange";
        else if (!A->relations) why = "--relations";
        else if (A->candidates) why = "no --candidates";
        else if (!A->qmax && !A->nq && !A->target) why = "an end: MAX, --nq or --target-rels";
        else if (A->skip_set && A->skip_on) why = "no --q-shape-skip (passes sieve every pair)";
        else if (!*n) why = "logI <= 15 for auto";
        else if (A->logI >= 2 && A->logI <= 20 && A->J > (1u << (A->logI - 1))) why = "J <= I/2 (the base rectangle no taller than wide)";
        else if (A->logI < 2 || A->logI + (int)*n - 1 > 20 ||
                 (A->J >> (*n - 1)) < 2) why = "room for logI + N - 1 <= 20 and J >> (N - 1) >= 2";
        if (why) {
            if (expl) {
                fprintf(stderr, "--q-shape-passes %s needs %s\n", A->mode, why);
                return -1;
            }
            return 0;
        }
    }
    /* A BOINC project validates results against each other, and a pass run
     * returns a different (larger) relation set than a single one: the
     * project opts in on the work unit's command line. */
    if (!expl && bench_boinc_is_managed()) return 0;
    return 1;
}

static void passes_key(char *out, size_t n, const passes_args_t *A,
                       uint32_t np, double b, double skew, const char *poly)
{
    snprintf(out, n, "n=%u b=%.17g logI=%d J=%u side=%d qmin=%llu qmax=%llu"
             " nq=%u skew=%.17g poly=%s", np, b, A->logI, A->J, A->sq_side,
             (unsigned long long)A->qmin, (unsigned long long)A->qmax, A->nq,
             skew, poly);
    for (char *p = out; *p; p++) if (*p == '\n' || *p == '\r') *p = '?';
}

static int passes_state_write(const char *path, const passes_state_t *S)
{
    char tmp[CKPT_PATH_MAX];
    FILE *f;
    if (ckpt_path_fmt(path, tmp, sizeof tmp, ".tmp")) return -1;
    if (!(f = fopen(tmp, "wb"))) { perror(tmp); return -1; }
    fprintf(f, "# cuda-sieve --q-shape-passes state. Rerun the same command to"
               " resume; --restart to start over.\n");
    fprintf(f, "version = %d\n", PASSES_VERSION);
    fprintf(f, "key = %s\n", S->key);
    fprintf(f, "chunk = %u\nlo = %llu\nhi = %llu\npass = %u\nstarted = %u\n",
            S->chunk, (unsigned long long)S->lo, (unsigned long long)S->hi,
            S->pass, S->started);
    fprintf(f, "cnt = %llu %llu %llu %llu\n", S->cnt[0], S->cnt[1], S->cnt[2],
            S->cnt[3]);
    fprintf(f, "bytes = %llu\nrels = %llu\npairs = %llu\nchunk_pairs = %llu\n"
               "next_pairs = %llu\n", S->bytes, S->rels, S->pairs,
            S->chunk_pairs, S->next_pairs);
    fprintf(f, "ms = %.17g\nchunk_wall_ms = %.17g\nchunk_band_ms = %.17g\n",
            S->ms, S->chunk_wall_ms, S->chunk_band_ms);
    fprintf(f, "done = %d\n", S->done);
    if (fflush(f) || bench_sync_stream(f) || fclose(f)) {
        perror(tmp); remove(tmp); return -1;
    }
    if (bench_atomic_replace(tmp, path)) { perror(path); remove(tmp); return -1; }
    return 0;
}

/* 0 loaded, -1 absent, -2 malformed. */
static int passes_state_read(const char *path, passes_state_t *S)
{
    char line[4096];
    int got = 0, version = 0;
    FILE *f = fopen(path, "rb");
    if (!f) return errno == ENOENT ? -1 : -2;
    memset(S, 0, sizeof *S);
    while (fgets(line, sizeof line, f)) {
        unsigned long long u;
        double d;
        line[strcspn(line, "\r\n")] = 0;
        if (line[0] == '#' || !line[0]) continue;
        if (!strncmp(line, "key = ", 6)) {
            snprintf(S->key, sizeof S->key, "%s", line + 6); got |= 1; continue;
        }
        if (sscanf(line, "cnt = %llu %llu %llu %llu", &S->cnt[0], &S->cnt[1],
                   &S->cnt[2], &S->cnt[3]) == 4) { got |= 2; continue; }
#define PS_U(name, field, bit) \
        if (sscanf(line, name " = %llu", &u) == 1) { field = u; got |= bit; continue; }
#define PS_D(name, field, bit) \
        if (sscanf(line, name " = %lf", &d) == 1) { field = d; got |= bit; continue; }
        if (sscanf(line, "version = %d", &version) == 1) { got |= 4; continue; }
        PS_U("chunk", S->chunk, 8)
        PS_U("lo", S->lo, 16)
        PS_U("hi", S->hi, 32)
        PS_U("pass", S->pass, 64)
        PS_U("started", S->started, 128)
        PS_U("bytes", S->bytes, 256)
        PS_U("rels", S->rels, 512)
        PS_U("pairs", S->pairs, 1024)
        PS_U("chunk_pairs", S->chunk_pairs, 2048)
        PS_U("next_pairs", S->next_pairs, 4096)
        PS_D("ms", S->ms, 8192)
        PS_D("chunk_wall_ms", S->chunk_wall_ms, 16384)
        PS_D("chunk_band_ms", S->chunk_band_ms, 32768)
        PS_U("done", S->done, 65536)
#undef PS_U
#undef PS_D
    }
    fclose(f);
    if (got != 131071 || version != PASSES_VERSION || S->pass > PASSES_MAX)
        return -2;
    return 0;
}

/* Appends src to dst (NULL: only counts) and counts its relation lines
 * (comment lines excluded) and bytes. */
static int passes_count_append(const char *src, FILE *dst,
                               unsigned long long *bytes,
                               unsigned long long *rels)
{
    static char buf[1 << 20];
    FILE *f = fopen(src, "rb");
    size_t k;
    int bol = 1, comment = 0;
    if (!f) { perror(src); return -1; }
    *bytes = 0; *rels = 0;
    while ((k = fread(buf, 1, sizeof buf, f)) > 0) {
        for (size_t i = 0; i < k; i++) {
            if (bol) { comment = buf[i] == '#'; bol = 0; }
            if (buf[i] == '\n') { if (!comment) ++*rels; bol = 1; }
        }
        if (dst && fwrite(buf, 1, k, dst) != k) { perror("append relations"); fclose(f); return -1; }
        *bytes += k;
    }
    if (ferror(f)) { perror(src); fclose(f); return -1; }
    fclose(f);
    if (!bol) {                      /* a committed band always ends in \n */
        fprintf(stderr, "%s: does not end in a newline\n", src);
        return -1;
    }
    return 0;
}

static void passes_remove_sub(const char *sub)
{
    static const char *sfx[] = { "", ".part", ".part.ckpt", ".part.ckpt.tmp",
                                 ".part.recover", ".part.recover.tmp", NULL };
    char p[CKPT_PATH_MAX];
    for (int i = 0; sfx[i]; i++)
        if (!ckpt_path_fmt(sub, p, sizeof p, sfx[i])) remove(p);
}

/* Plans the chunk starting at S->lo: up to `want` pairs (all of them when
 * want is 0) not past qend (0 = open), never splitting the roots of one q.
 * Fills S->hi and S->cnt; S->hi stays 0 if the range holds no pair. */
static int passes_plan(passes_state_t *S, const poly_t *P, int side,
                       uint64_t qend, unsigned long long want, uint64_t qspan,
                       int need0, uint32_t n, double b, double c0)
{
    qsel_t s;
    unsigned long long got = 0;
    uint64_t last = 0;
    int r;
    sqgen_t *G = sqgen_create(P, side, S->lo, qend, 0);
    if (!G) return -1;
    sqgen_set_shape_skip(G, P->skew, 0.0, c0);
    memset(S->cnt, 0, sizeof S->cnt);
    S->hi = 0;
    while ((r = sqgen_next(G, &s)) == 1) {
        /* need0: not before a class-0 pair is in (see passes_drive) */
        if (!need0 || S->cnt[0]) {
            if (want && got >= want && s.q != last) break;
            /* qspan: stop past it once the minimum is in */
            if (qspan && s.q > qspan && got >= PASSES_MIN_PAIRS && s.q != last) break;
        }
        S->cnt[sqgen_shape_class(sqgen_pair_excess(G, s.q, s.rho), n, b)]++;
        got++;
        last = s.q;
    }
    sqgen_free(G);
    if (r < 0) return -1;
    S->hi = last;
    S->chunk_pairs = got;
    return 0;
}

static int bench_main_impl(int argc, char **argv, enum bench_outcome *outcome);

/* Nothing committed and nothing resumable: chunk 0, pass 0, no relations,
 * and pass 0's band holds no checkpoint. */
static int passes_state_empty(const char *rel, const passes_state_t *S)
{
    char sub[CKPT_PATH_MAX], ck[CKPT_PATH_MAX];
    if (S->chunk || S->pass || S->bytes || S->rels) return 0;
    snprintf(sub, sizeof sub, "%s.c0.p0", rel);
    if (ckpt_ckpt_path(sub, ck, sizeof ck)) return 0;
    return !bench_path_exists(ck) && !bench_path_exists(sub);
}

static void passes_discard(const char *rel, const char *part,
                           const char *side_path, const passes_state_t *S)
{
    char sub[CKPT_PATH_MAX];
    (void)S;
    snprintf(sub, sizeof sub, "%s.c0.p0", rel);
    passes_remove_sub(sub);
    remove(part);
    remove(side_path);
}

static int passes_drive(int argc, char **argv, const passes_args_t *A,
                        uint32_t n, double b, enum bench_outcome *outcome)
{
    const char *rel = NULL, *polypath = NULL;
    char part[CKPT_PATH_MAX], side_path[CKPT_PATH_MAX], lock[CKPT_PATH_MAX];
    char sub[CKPT_PATH_MAX];
    poly_t P;
    passes_state_t S, W;
    FILE *out = NULL;
    uint64_t qend;
    const double c0 = log2((double)(1u << A->logI) / (2.0 * (double)A->J));
    const double t_start = bench_monotonic_ms();
    int rc = 0, r;
    char key[3072];

    if (bench_boinc_resolve_path("--relations", A->relations, &rel) ||
        bench_boinc_resolve_path("--poly", A->poly ? A->poly : "", &polypath))
        return 1;
    if (ckpt_path_usable(rel, "--relations")) return 1;
    /* The longest derived name: NAME.cCHUNK.pK plus the pipeline's suffixes. */
    if (strlen(rel) + 24 + CKPT_SUFFIX_MAX >= CKPT_PATH_MAX) {
        fprintf(stderr, "--relations: path too long for --q-shape-passes\n");
        return 1;
    }
    if (ckpt_part_path(rel, part, sizeof part) ||
        ckpt_path_fmt(rel, side_path, sizeof side_path, ".part.passes"))
        return 1;
    if (poly_load(polypath, &P) != 0) return 1;
    passes_key(key, sizeof key, A, n, b, P.skew, polypath);

    /* Pass 0 is the run at the base geometry, and the only one that
     * validates it (a J or region the base logI refuses is fine at logI + K).
     * The first chunk therefore always holds a class-0 pair; a band with an
     * end and none at all (a q or two) is left to the single run. */
    /* With an end and no target the band is one chunk: planned once, here. */
    memset(&W, 0, sizeof W);
    if (!A->target) {
        W.lo = A->qmin < 2 ? 2 : A->qmin;
        if (passes_plan(&W, &P, A->sq_side, A->qmax, A->nq, 0, 0, n, b, c0)) return 1;
        printf("band of %llu pairs planned in %.0f ms\n", W.chunk_pairs,
               bench_monotonic_ms() - t_start);
    }
    if (!A->target && !A->restart) {
        if (!W.cnt[0]) {
            char sp[CKPT_PATH_MAX];
            if (ckpt_path_fmt(rel, sp, sizeof sp, ".part.passes") == 0 &&
                !bench_path_exists(sp))
                return -1;                       /* not ours: single run */
        }
    }
    if (ckpt_lock(rel, lock, sizeof lock)) return 1;

    printf("=== --q-shape-passes: %u passes (logI %d..%d, J %u..%u), first class"
           " boundary %.2f, base log2(I/2J) = %.2f ===\n", n, A->logI,
           A->logI + (int)n - 1, A->J, A->J >> (n - 1), b, c0);

    r = passes_state_read(side_path, &S);
    if (r == -2) {
        fprintf(stderr, "%s: malformed or unreadable; rerun with --restart to"
                " start the band over\n", side_path);
        rc = 1; goto out;
    }
    if (A->restart) {
        if (r == 0 && !S.done)
            for (uint32_t k = 0; k < n; k++) {
                snprintf(sub, sizeof sub, "%s.c%u.p%u", rel, S.chunk, k);
                passes_remove_sub(sub);
            }
        remove(part);
        remove(side_path);
        r = -1;
    }
    /* State with nothing in it -- the first pass never checkpointed (it was
     * refused, or killed during setup) -- is discarded like an empty .part
     * with no checkpoint, so a different command can start here. */
    if (r == 0 && !S.done && passes_state_empty(rel, &S)) {
        passes_discard(rel, part, side_path, &S);
        r = -1;
    }
    if (r == 0) {
        if (strcmp(S.key, key)) {
            fprintf(stderr, "%s belongs to a different band or pass setup:\n"
                    "  it has: %s\n  this is: %s\n  rerun with --restart to"
                    " start over\n", side_path, S.key, key);
            rc = 1; goto out;
        }
        if (S.done) {
            if (bench_path_exists(part) && bench_atomic_replace(part, rel)) {
                perror(rel); rc = 1; goto out;
            }
            remove(side_path);
            printf("band already complete: %s\n", rel);
            goto out;
        }
        printf("resuming: chunk %u [%llu, %llu], pass %u%s, %llu relations"
               " in %llu bytes\n", S.chunk, (unsigned long long)S.lo,
               (unsigned long long)S.hi, S.pass, S.started ? " (started)" : "",
               S.rels, S.bytes);
        if (!(out = fopen(part, "r+b"))) { perror(part); rc = 1; goto out; }
        if (bench_truncate(out, S.bytes) || bench_seek(out, S.bytes)) {
            perror(part); rc = 1; goto out;
        }
    } else {
        char ck[CKPT_PATH_MAX];
        bench_stat_t st;
        if (ckpt_ckpt_path(rel, ck, sizeof ck)) { rc = 1; goto out; }
        if (bench_path_exists(ck)) {
            fprintf(stderr, "%s is the checkpoint of a single run (no"
                    " --q-shape-passes); resume it with --q-shape-passes off,"
                    " or --restart\n", ck);
            rc = 1; goto out;
        }
        if (bench_stat_path(part, &st) == 0 && st.st_size > 0) {
            fprintf(stderr, "%s exists with no checkpoint; move it away or"
                    " --restart\n", part);
            rc = 1; goto out;
        }
        memset(&S, 0, sizeof S);
        snprintf(S.key, sizeof S.key, "%s", key);
        S.lo = A->qmin < 2 ? 2 : A->qmin;
        if (!(out = fopen(part, "wb"))) { perror(part); rc = 1; goto out; }
        if (passes_state_write(side_path, &S)) { rc = 1; goto out; }
    }

    /* The band's end: MAX, or the q holding the --nq'th pair of all passes. */
    /* A q's roots are never split, so an --nq band may hold a pair or two
     * more than --nq; the single run would stop mid-q. */
    qend = A->qmax;
    if (A->nq && !A->target) qend = W.hi ? W.hi : W.lo;
    if (A->nq && A->target) {
        passes_state_t T;
        memset(&T, 0, sizeof T);
        T.lo = A->qmin < 2 ? 2 : A->qmin;
        if (passes_plan(&T, &P, A->sq_side, A->qmax, A->nq, 0, 0, n, b, c0)) { rc = 1; goto out; }
        qend = T.hi ? T.hi : T.lo;
    }

    pipe_driver_begin();
    for (;;) {
        const int chunked = A->target != 0;
        if (A->target && S.rels >= A->target) break;
        if (!S.hi) {                              /* plan the chunk */
            unsigned long long want = 0;
            uint64_t qspan = 0;
            if (chunked) {
                if (A->chunk_pairs) want = A->chunk_pairs;
                else if (S.next_pairs) want = S.next_pairs;
                else qspan = S.lo + (uint64_t)((double)S.lo * PASSES_SPAN / 2.0);
            }
            if (qend && S.lo > qend) break;
            const double tp = bench_monotonic_ms();
            if (!chunked && W.lo == S.lo) {      /* planned above */
                S.hi = W.hi; S.chunk_pairs = W.chunk_pairs;
                memcpy(S.cnt, W.cnt, sizeof S.cnt);
            } else if (passes_plan(&S, &P, A->sq_side, qend, want, qspan, S.chunk == 0, n, b, c0)) { rc = 1; break; }
            if (!S.hi) break;                     /* no pair left */
            S.pass = 0; S.started = 0;
            S.chunk_wall_ms = bench_monotonic_ms() - tp;
            S.chunk_band_ms = 0.0;
            printf("\n=== chunk %u: q in [%llu, %llu], %llu pairs by class:",
                   S.chunk, (unsigned long long)S.lo, (unsigned long long)S.hi,
                   S.chunk_pairs);
            for (uint32_t k = 0; k < n; k++) printf(" %llu", S.cnt[k]);
            printf(" (planned in %.0f ms) ===\n", S.chunk_wall_ms);
            if (passes_state_write(side_path, &S)) { rc = 1; break; }
        }
        while (S.pass < n) {
            const uint32_t k = S.pass;
            unsigned long long add_b = 0, add_r = 0;
            double band_ms = 0.0, t0;
            uint32_t band_nq = 0;
            if (!S.cnt[k]) { S.pass++; S.started = 0; continue; }
            snprintf(sub, sizeof sub, "%s.c%u.p%u", rel, S.chunk, k);
            if (!S.started) {
                passes_remove_sub(sub);          /* never ours to resume */
                S.started = 1;
                if (passes_state_write(side_path, &S)) { rc = 1; goto stop; }
            }
            if (!bench_path_exists(sub)) {
                /* The sub-run's argv: the user's, less what the driver
                 * decides, plus this pass's geometry, class and q-range. */
                char a_logI[16], a_J[16], a_mb[16], a_pass[64], a_q[64], a_t[32];
                char **av = (char **)calloc((size_t)argc + 20, sizeof *av);
                int ac = 0;
                if (!av) { rc = 1; goto stop; }
                for (int i = 0; i < argc; i++) {
                    const char *a = argv[i];
                    if (i && (!strcmp(a, "--q-shape-passes") ||
                              !strcmp(a, "--q-shape-chunk") ||
                              !strcmp(a, "--relations") || !strcmp(a, "--qrange") ||
                              !strcmp(a, "--nq") || !strcmp(a, "--target-rels") ||
                              !strcmp(a, "--logI") || !strcmp(a, "--J") ||
                              !strcmp(a, "--q-shape-skip"))) {
                        i++; continue;
                    }
                    if (i && (!strcmp(a, "--restart") ||
                              !strcmp(a, "--no-q-shape-skip"))) continue;
                    av[ac++] = argv[i];
                }
                snprintf(a_logI, sizeof a_logI, "%d", A->logI + (int)k);
                snprintf(a_J, sizeof a_J, "%u", A->J >> k);
                snprintf(a_mb, sizeof a_mb, "%d", A->logI);
                snprintf(a_pass, sizeof a_pass, "%u/%u@%.17g", k, n, b);
                snprintf(a_q, sizeof a_q, "%llu:%llu", (unsigned long long)S.lo,
                         (unsigned long long)S.hi);
                av[ac++] = (char *)"--logI"; av[ac++] = a_logI;
                av[ac++] = (char *)"--J"; av[ac++] = a_J;
                /* The factor base must not change with the pass: its prime
                 * powers stop at 2^maxbits, which defaults to logI. */
                if (!A->maxbits_set) { av[ac++] = (char *)"--maxbits"; av[ac++] = a_mb; }
                av[ac++] = (char *)"--q-shape-pass"; av[ac++] = a_pass;
                av[ac++] = (char *)"--qrange"; av[ac++] = a_q;
                av[ac++] = (char *)"--relations"; av[ac++] = sub;
                if (A->target) {
                    snprintf(a_t, sizeof a_t, "%llu", A->target - S.rels);
                    av[ac++] = (char *)"--target-rels"; av[ac++] = a_t;
                }
                av[ac] = NULL;
                printf("\n=== chunk %u pass %u of %u: logI %s, J %s, %llu pairs ===\n",
                       S.chunk, k, n, a_logI, a_J, S.cnt[k]);
                fflush(stdout);
                {   /* this pass's share of the task, for BOINC */
                    double off, sc;
                    if (A->target) {
                        off = (double)S.rels / (double)A->target;
                        sc = (double)(A->target - S.rels) / (double)A->target;
                    } else {
                        const double tot = (double)S.chunk_pairs;
                        double before = 0.0;
                        for (uint32_t j = 0; j < k; j++) before += (double)S.cnt[j];
                        off = before / tot; sc = (double)S.cnt[k] / tot;
                    }
                    bench_boinc_fraction_map(off, sc);
                }
                t0 = bench_monotonic_ms();
                {
                    enum bench_outcome o = BENCH_OUTCOME_OK;
                    const int src = bench_main_impl(ac, av, &o);
                    ckpt_unlock_held();
                    free(av);
                    fflush(stdout);
                    if (src != 0 || o != BENCH_OUTCOME_OK) {
                        *outcome = o;
                        rc = src;
                        if (src != 0 && passes_state_empty(rel, &S)) {
                            /* refused before anything was sieved: leave
                             * nothing behind, as a single run would not */
                            if (out) { fclose(out); out = NULL; }
                            passes_discard(rel, part, side_path, &S);
                        }
                        if (src == 0 && o == BENCH_OUTCOME_STOPPED)
                            printf("\n--q-shape-passes: stopped in chunk %u"
                                   " pass %u; rerun the same command to"
                                   " resume\n", S.chunk, k);
                        goto stop;
                    }
                }
                pipe_last_band(&band_ms, &band_nq);
                {
                    const double w = bench_monotonic_ms() - t0;
                    S.chunk_wall_ms += w;
                    printf("--q-shape-passes: chunk %u pass %u: %.2f s, of which"
                           " %.2f s outside the band (setup, validation,"
                           " teardown)\n", S.chunk, k, w / 1000.0,
                           (w - band_ms) / 1000.0);
                }
                S.chunk_band_ms += band_ms;
                S.ms += band_ms;
                if (!bench_path_exists(sub)) {
                    fprintf(stderr, "--q-shape-passes: pass %u finished without"
                            " writing %s\n", k, sub);
                    rc = 1; goto stop;
                }
            }
            /* Adopt the committed pass: append, make it durable, record it,
             * and only then drop its file. Into an empty NAME.part the pass
             * file is renamed instead of copied (copying ~1 GB of c110
             * relations cost 4% of the run): a crash between the rename and
             * the record leaves the pass started and its file gone, so it is
             * sieved again -- work lost, never relations. */
            if (S.bytes == 0) {
                if (fclose(out)) { out = NULL; perror(part); rc = 1; goto stop; }
                out = NULL;
                if (bench_atomic_replace(sub, part) || bench_sync_parent(part)) {
                    perror(part); rc = 1; goto stop;
                }
                if (!(out = fopen(part, "r+b"))) { perror(part); rc = 1; goto stop; }
                if (passes_count_append(part, NULL, &add_b, &add_r)) {
                    rc = 1; goto stop;
                }
                if (bench_seek(out, add_b)) { perror(part); rc = 1; goto stop; }
            } else if (passes_count_append(sub, out, &add_b, &add_r) ||
                       fflush(out) || bench_sync_stream(out)) {
                perror(part); rc = 1; goto stop;
            }
            S.bytes += add_b; S.rels += add_r; S.pairs += S.cnt[k];
            S.pass = k + 1; S.started = 0;
            if (passes_state_write(side_path, &S)) { rc = 1; goto stop; }
            passes_remove_sub(sub);
            printf("--q-shape-passes: chunk %u pass %u: %llu relations; %llu"
                   " in all\n", S.chunk, k, add_r, S.rels);
            if (A->target && S.rels >= A->target) break;
            if (pipe_stop_pending()) {
                *outcome = BENCH_OUTCOME_STOPPED;
                printf("\n--q-shape-passes: stopped after chunk %u pass %u;"
                       " rerun the same command to resume\n", S.chunk, k);
                goto stop;
            }
        }
        if (A->target && S.rels >= A->target) break;
        if (!chunked) break;
        {   /* size the next chunk from this one */
            const double cp = (double)(S.chunk_pairs ? S.chunk_pairs : 1);
            const double per = S.chunk_wall_ms / cp;
            const double setup_ms = S.chunk_wall_ms - S.chunk_band_ms;
            /* pairs per unit q here, times the span the next chunk may take */
            const double dens = cp / (double)(S.hi - S.lo + 1);
            double np = dens * (double)(S.hi + 1) * PASSES_SPAN;
            if (A->chunk_s > 0.0) {
                np = per > 0.0 ? A->chunk_s * 1000.0 / per : np;
            } else if (per > 0.0 && setup_ms > 0.0 &&
                       np * per < PASSES_SETUP_X * setup_ms) {
                np = PASSES_SETUP_X * setup_ms / per;
            }
            if (np < (double)PASSES_MIN_PAIRS) np = (double)PASSES_MIN_PAIRS;
            if (np > 4.0 * cp) np = 4.0 * cp;
            S.next_pairs = (unsigned long long)np;
        }
        S.lo = S.hi + 1; S.hi = 0; S.chunk++;
        S.pass = 0; S.started = 0;
        if (passes_state_write(side_path, &S)) { rc = 1; goto stop; }
    }
    if (rc) goto stop;
    if (A->target && S.rels < A->target)
        fprintf(stderr, "\n  WARNING: --qrange exhausted at q = %llu with %llu"
                " relations; --target-rels %llu was NOT reached\n",
                (unsigned long long)(S.hi ? S.hi : S.lo - 1), S.rels,
                (unsigned long long)A->target);

    /* Commit: mark done, then the rename that says the band is complete. */
    if (fflush(out) || bench_sync_stream(out) || fclose(out)) {
        out = NULL; perror(part); rc = 1; goto stop;
    }
    out = NULL;
    S.done = 1;
    if (passes_state_write(side_path, &S) || bench_atomic_replace(part, rel)) {
        perror(rel); rc = 1; goto stop;
    }
    bench_sync_parent(rel);
    remove(side_path);
    bench_boinc_fraction_map(0.0, 1.0);
    /* Summary in the band summary's own words, last, so a script reading the
     * final "band of" / "wall clock per q" lines reads the whole run. ms is
     * this session's and earlier sessions' complete band time. */
    printf("\n=== --q-shape-passes: %u passes over q in [%llu, %llu] ===\n", n,
           (unsigned long long)(A->qmin),
           (unsigned long long)(S.hi ? S.hi : S.lo - 1));
    printf("\n\n  --- band of %llu special-q (all passes) ---\n", S.pairs);
    printf("  %-34s %8llu\n", "total relations", S.rels);
    if (S.pairs)
        printf("  %-34s %8.2f ms\n", "wall clock per q, COMPLETE",
               S.ms / (double)S.pairs);
    printf("  %-34s %8.2f s (this session, setup of every pass included)\n",
           "driver wall clock", (bench_monotonic_ms() - t_start) / 1000.0);
    printf("relations: %s\n", rel);

stop:
    pipe_driver_end();
out:
    if (out) fclose(out);
    ckpt_unlock(lock);
    return rc;
}

/* main()'s entry: 0 when the driver does not apply (run the single band),
 * 1 when it ran (its status in *rc). */
static int bench_passes_main(int argc, char **argv, enum bench_outcome *outcome,
                             int *rc)
{
    passes_args_t A;
    uint32_t n;
    double b;
    int d;
    if (passes_scan(argc, argv, &A)) { *rc = 1; return 1; }
    d = passes_decide(&A, &n, &b);
    if (d < 0) { *rc = 2; return 1; }
    if (!d) return 0;
    *rc = passes_drive(argc, argv, &A, n, b, outcome);
    if (*rc == -1) {
        if (A.mode && strcmp(A.mode, "auto"))
            printf("--q-shape-passes: no pair of the band is of class 0; running"
                   " it as a single band\n");
        *rc = 0;
        return 0;
    }
    return 1;
}
