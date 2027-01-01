/* Phase 6: does the symmetry of an algebraic polynomial survive into the
 * q-lattice the siever actually walks?
 *
 * THE CLAIM THE WHOLE OPTIMISATION RESTS ON is that a symmetric f lets one
 * algebraic sieve serve a whole orbit of special-q.  It has two halves and
 * only the first is a theorem:
 *
 *   1. The ROOT SET is closed under the symmetry.  f even => f(-r) = f(r), so
 *      -rho is a root whenever rho is; f reciprocal => r^d f(1/r) is f read
 *      backwards, so 1/rho is a root.  Nothing to test.
 *
 *   2. The REDUCED BASES correspond, cell for cell, over the region the
 *      siever walks.  qlat_build is a Gauss reduction, which is canonical only
 *      up to signs and a swap, and the siever walks j >= 1 -- half a plane.
 *      A basis that comes back as the NEGATED mirror maps j >= 1 onto j <= -1
 *      and the correspondence is useless.  That is what this measures.
 *
 * Reads "q rho" pairs on stdin (oracle/sym/symroots.py produces them) and
 * reports, for each symmetry the polynomial has, how the basis of the image
 * (q,rho') relates to the mirror of the basis of (q,rho).
 *
 *   make symcheck      (or: cc -O2 -I. -o symcheck symcheck.c poly.c sym.c -lm)
 */
#include "bench.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <inttypes.h>

/* a == b as INTEGERS, on the verbatim decimal text poly_load stores.
 * parse_exact_integer copies the token as written, so "+16380", "16380" and
 * "0016380" are the same number and three different strings, and "-0" is
 * zero.  Never strcmp these. */
static int exact_decimal_equal(const char *a, const char *b)
{
    int sa = 1, sb = 1;
    if (*a == '+' || *a == '-') sa = (*a++ == '-') ? -1 : 1;
    if (*b == '+' || *b == '-') sb = (*b++ == '-') ? -1 : 1;
    while (*a == '0') a++;
    while (*b == '0') b++;
    if (!*a && !*b) return 1;          /* both zero, either sign */
    return sa == sb && !strcmp(a, b);
}

static int dec_is_zero(const char *s)
{
    if (*s == '+' || *s == '-') s++;
    while (*s == '0') s++;
    return *s == '\0';
}

/* Every odd-index coefficient is zero.  Then F(-a,b) = F(a,b) exactly. */
static int poly_is_even(const poly_t *P)
{
    for (int k = 1; k <= P->deg; k += 2)
        if (!dec_is_zero(P->cs[k])) return 0;
    return 1;
}

/* c_k == c_{d-k} for every k.  Then F(b,a) = F(a,b) exactly.  Applicable only
 * at skew 1, because (a,b) -> (b,a) maps the sieve region onto itself only
 * when the two axes are scaled alike.  The ANTI-reciprocal case c_k == -c_{d-k}
 * is deliberately not accepted: it forces f(1) = 0, so (x-1) | f and the
 * polynomial is reducible. */
static int poly_is_reciprocal(const poly_t *P)
{
    for (int k = 0; k <= P->deg; k++)
        if (!exact_decimal_equal(P->cs[k], P->cs[P->deg - k])) return 0;
    return 1;
}

static uint64_t minv(uint64_t a, uint64_t m)
{
    int64_t t = 0, nt = 1; uint64_t r = m, nr = a % m;
    while (nr) { uint64_t qq = r / nr, tmp;
        int64_t t2 = t - (int64_t)qq * nt; t = nt; nt = t2;
        tmp = r - qq * nr; r = nr; nr = tmp; }
    if (r > 1) return 0;
    return (uint64_t)(t < 0 ? t + (int64_t)m : t);
}

/* THE CELL MAP.  The siever walks i in [-I/2, I/2), j in [1, J) and takes
 * (a,b) = i*u + j*v.  A relation is a CLASS {(a,b), (-a,-b)}: the two differ
 * only by the sign convention b > 0, and F(-a,-b) = (-1)^deg F(a,b) has the
 * same prime factorisation.  So a basis that comes back NEGATED is not a
 * failure -- it names the same relations.
 *
 * Gauss reduction is canonical up to signs, so the image basis is one of
 * four: (+-M(u), +-M(v)).  Each gives
 *
 *      M(P(i,j))  =  eps * Q(sigma*i, j)        eps, sigma in {+1,-1}
 *
 * with the SAME j in every case, because negating v is absorbed by negating
 * the whole point.  Written out: v negated gives Q(i,j) = M(P(i,-j)) and
 * P(i,-j) = -P(-i,j), so the j-flip turns into a sign and an i-flip.
 *
 * THE j ROW INDEX IS THEREFORE NEVER PERMUTED, and i at worst reflects.  That
 * is what makes a shared survivor bitmap possible at all.  This verifies it on
 * actual cells rather than deducing it, and reports the (eps,sigma) mix. */
static void mirror(int64_t *a, int64_t *b, int recip)
{
    if (recip) { int64_t t = *a; *a = *b; *b = t; }   /* (a,b) -> (b,a)  */
    else       { *a = -*a; }                          /* (a,b) -> (-a,b) */
}

/* Find the (eps,sigma) that works at one probe cell, then verify it on a grid.
 * Returns 0 and sets eps/sig on success, -1 if NO (eps,sigma) describes the
 * pair -- which is the result that would kill the optimisation. */
static int cell_map(const qlat_t *L, const qlat_t *M_, int recip,
                    int logI, int J, int *eps, int *sig)
{
    const int64_t I2 = (int64_t)1 << (logI - 1);
    for (int e = 1; e >= -1; e -= 2)
        for (int s = 1; s >= -1; s -= 2) {
            int ok = 1;
            for (int t = 0; t < 64 && ok; t++) {
                /* a deterministic spread of cells, corners included */
                const int64_t i = (t < 4) ? (int64_t[]){-I2, -I2 + 1, 0, I2 - 1}[t]
                                          : ((int64_t)((t * 2654435761u) % (2 * I2)) - I2);
                const int64_t j = (t < 4) ? (int64_t[]){1, 1, J - 1, J - 1}[t]
                                          : (int64_t)(1 + (t * 40503u) % (J - 1));
                int64_t pa = i * L->a0 + j * L->b0, pb = i * L->a1 + j * L->b1;
                int64_t qa = s * i * M_->a0 + j * M_->b0;
                int64_t qb = s * i * M_->a1 + j * M_->b1;
                mirror(&pa, &pb, recip);
                if (pa != e * qa || pb != e * qb) ok = 0;
            }
            if (ok) { *eps = e; *sig = s; return 0; }
        }
    return -1;
}


/* ---- the resume contract -------------------------------------------- */

static int qsel_same(const qsel_t *a, const qsel_t *b)
{
    return a->q == b->q && a->rho == b->rho &&
           a->sym_map == b->sym_map && a->sym_leader_rho == b->sym_leader_rho;
}

/* --sym's RESUME CONTRACT, which is a property of the q SOURCE and so needs
 * no GPU and no band.
 *
 * A checkpoint names the (q, rho) the band would have sieved next, and
 * bench_main resumes by creating a fresh generator at that q and winding it
 * forward until it produces that pair (pipe_inst_run_one does the same per
 * instance).  That is sound only if the band emits the stream its source
 * produces.  It did not: the orbit grouping lived in the sieve loop, so the
 * band emitted orbit order while the wind walked plain root order.  The two
 * differ inside every multi-root q, so a resumed band silently skipped the
 * selections the grouping had moved later and re-sieved the ones it had
 * moved earlier -- exit 0, no warning, lost or doubled relations.
 *
 * So: take the stream, and for EVERY selection in it, wind a fresh source to
 * that selection exactly as bench_main does and assert the suffix that
 * follows is the band's own suffix, field for field.
 *
 * THE CONTROL IS THE OLD ARRANGEMENT: an ungrouped wind against a grouped
 * stream.  It must fail, or this proves nothing.  It is also the only part
 * of the gate that can tell a correct grouping from no grouping at all. */
static int resume_mode(const poly_t *P, int side, uint64_t qmin, uint32_t n,
                       int control)
{
    const unsigned have = poly_symmetry(P);
    qsel_t *A = (qsel_t *)malloc((size_t)n * sizeof *A);
    sqgen_t *G;
    uint32_t got = 0, k, moved = 0, qcmp = 0, qmismatch = 0;
    long nbad = 0;

    if (!A) return 2;
    G = sqgen_create(P, side, qmin, 0, n);
    if (!G) { free(A); return 2; }
    if (sqgen_set_symmetry(G, have)) { sqgen_free(G); free(A); return 2; }
    while (got < n && sqgen_next(G, &A[got]) == 1) got++;
    sqgen_free(G);

    /* How many positions the grouping actually MOVES.  A run where it moves
     * nothing exercises nothing, and would pass with the grouping deleted. */
    G = sqgen_create(P, side, qmin, 0, got);
    if (G) {
        qsel_t u;
        for (k = 0; k < got && sqgen_next(G, &u) == 1; k++)
            if (u.rho != A[k].rho) moved++;
        sqgen_free(G);
    }

    /* THE TWO SOURCES MUST AGREE.  A --qlist is grouped by sym_group_qlist
     * and a --qrange by the generator, and a band resumed from either reads
     * its position in whichever produced it -- so if the two orders differed,
     * the same checkpoint would mean two things.  Compare them directly, over
     * every COMPLETE q (the array's last q is cut by `n` and its grouping is
     * legitimately a grouping of the part, not of the whole). */
    if (got) {
        qsel_t *L = (qsel_t *)malloc((size_t)got * sizeof *L);
        uint32_t tail = got;
        G = sqgen_create(P, side, qmin, 0, got);
        if (L && G) {
            for (k = 0; k < got && sqgen_next(G, &L[k]) == 1; k++) { }
            while (tail && L[tail - 1].q == L[got - 1].q) tail--;
            if (sym_group_qlist(have, L, got)) qmismatch = got;
            else for (k = 0; k < tail; k++)
                if (!qsel_same(&L[k], &A[k])) qmismatch++;
        } else qmismatch = got;
        if (G) sqgen_free(G);
        free(L);
        qcmp = tail;
    }

    for (k = 0; k < got; k++) {
        /* bench_main starts the generator at the checkpoint's q, not at the
         * band's qmin, and bounds the wind to one q's worth of roots. */
        sqgen_t *R = sqgen_create(P, side, A[k].q, 0, 0);
        qsel_t s;
        int guard = 0, r;
        uint32_t j;
        if (!R) { free(A); return 2; }
        if (sqgen_set_symmetry(R, control ? 0u : have)) {
            sqgen_free(R); free(A); return 2;
        }
        r = sqgen_next(R, &s);
        while (r == 1 && (s.q != A[k].q || s.rho != A[k].rho) &&
               ++guard <= BENCH_NCOEFF)
            r = sqgen_next(R, &s);
        if (r != 1 || s.q != A[k].q || s.rho != A[k].rho) {
            nbad++; sqgen_free(R); continue;      /* never reaches its own q */
        }
        for (j = k; j < got; j++) {
            if (j > k && sqgen_next(R, &s) != 1) { nbad++; break; }
            if (!qsel_same(&s, &A[j])) { nbad++; break; }
        }
        sqgen_free(R);
    }
    printf("  %s: %u selections from q=%llu, %u moved by the grouping\n",
           control ? "resume CONTROL (ungrouped wind)" : "resume",
           got, (unsigned long long)qmin, moved);
    printf("  %ld resume points land on a different stream   <-- must be %s\n",
           nbad, control ? "nonzero" : "0");
    printf("  %u of %u --qlist entries group differently from the generator"
           "   <-- must be 0\n", qmismatch, qcmp);
    free(A);
    return 0;
}


/* ONE resume point, priced.  Given the (q, rho) a checkpoint actually names,
 * say what the pre-fix wind would have done with it -- which is what makes
 * an end-to-end stop/resume arm non-vacuous.  A stop that happens to land on
 * a selection both orders agree about proves nothing, and nothing in the
 * band's own output says which kind of stop it was.
 *
 *   the band has sieved   G[0 .. g-1]            (grouped order, g = its index)
 *   a raw wind discards   R[0 .. r-1]            (root order,    r = its index)
 *
 * so it never sieves whatever is in R[0..r-1] but not in G[0..g-1], and it
 * re-sieves whatever is in G[0..g-1] but not in R[0..r-1].  Both counted. */
/* What a resume at (q, rho) costs if the band EMITTED orbit order and the
 * wind walks plain root order.  Both orders agree on which q comes first, so
 * the whole disagreement lives inside the one q that holds the resume point:
 * a raw wind discards that q's roots before position r, and the band has
 * already sieved those before position g. */
static int resume_cost(const poly_t *P, int side, uint64_t q, uint64_t rho,
                       uint32_t *pg, uint32_t *png, uint32_t *pr, uint32_t *pnr,
                       uint32_t *plost, uint32_t *pdup)
{
    const unsigned have = poly_symmetry(P);
    uint64_t Gr[SYM_MAX_ROOTS], Rr[SYM_MAX_ROOTS];
    uint32_t ng = 0, nr = 0, g = SYM_MAX_ROOTS, r = SYM_MAX_ROOTS, k, j;
    uint32_t lost = 0, dup = 0;
    sqgen_t *S;
    qsel_t t;

    S = sqgen_create(P, side, q, q, 0);
    if (!S) return 2;
    if (sqgen_set_symmetry(S, have)) { sqgen_free(S); return 2; }
    while (ng < SYM_MAX_ROOTS && sqgen_next(S, &t) == 1) Gr[ng++] = t.rho;
    sqgen_free(S);
    S = sqgen_create(P, side, q, q, 0);
    if (!S) return 2;
    while (nr < SYM_MAX_ROOTS && sqgen_next(S, &t) == 1) Rr[nr++] = t.rho;
    sqgen_free(S);

    for (k = 0; k < ng; k++) if (Gr[k] == rho) { g = k; break; }
    for (k = 0; k < nr; k++) if (Rr[k] == rho) { r = k; break; }
    if (g == SYM_MAX_ROOTS || r == SYM_MAX_ROOTS) return 1;

    for (k = 0; k < r; k++) {                 /* discarded by a raw wind */
        int sieved = 0;
        for (j = 0; j < g; j++) if (Gr[j] == Rr[k]) { sieved = 1; break; }
        if (!sieved) lost++;
    }
    for (k = 0; k < g; k++) {                 /* already sieved by the band */
        int kept = 0;
        for (j = 0; j < r; j++) if (Rr[j] == Gr[k]) { kept = 1; break; }
        if (!kept) dup++;
    }
    *pg = g; *png = ng; *pr = r; *pnr = nr; *plost = lost; *pdup = dup;
    return 0;
}

static int resume_at_mode(const poly_t *P, int side, uint64_t q, uint64_t rho)
{
    uint32_t g, ng, r, nr, lost, dup;
    const int rc = resume_cost(P, side, q, rho, &g, &ng, &r, &nr, &lost, &dup);

    if (rc == 1) {
        printf("  resume point q=%llu rho=%llu is not a root of this q\n",
               (unsigned long long)q, (unsigned long long)rho);
        return 1;
    }
    if (rc) return rc;
    printf("  resume point q=%llu rho=%llu: grouped position %u of %u,"
           " root-order position %u of %u\n",
           (unsigned long long)q, (unsigned long long)rho, g, ng, r, nr);
    printf("  a root-order wind would lose %u and duplicate %u"
           "   <-- must not be 0 and 0, or the stop tests nothing\n", lost, dup);
    return 0;
}

/* --stop-file is polled only where (qi & 63) == 0 (pipeline.cuh), so a band
 * cannot be stopped just anywhere: the candidate stop points are a fixed,
 * sparse set of selection indices, and whether ANY of them can tell orbit
 * order from root order is a property of the job's per-q root counts rather
 * than of when the file is touched.  On a job whose every q carries one full
 * orbit -- sym4er, sym4r, sym8er -- every multiple of 64 is a q boundary and
 * therefore always an orbit LEADER, the one place the two orders agree, so
 * an end-to-end stop-and-resume arm there can never test anything. */
#define STOP_POLL_STRIDE 64u

static int poll_mode(const poly_t *P, int side, uint64_t qmin, uint32_t n)
{
    const unsigned have = poly_symmetry(P);
    qsel_t *A = (qsel_t *)malloc((size_t)n * sizeof *A);
    sqgen_t *G;
    uint32_t got = 0, i, pts = 0, good = 0;

    if (!A) return 2;
    G = sqgen_create(P, side, qmin, 0, n);
    if (!G) { free(A); return 2; }
    if (sqgen_set_symmetry(G, have)) { sqgen_free(G); free(A); return 2; }
    while (got < n && sqgen_next(G, &A[got]) == 1) got++;
    sqgen_free(G);

    for (i = 0; i < got; i += STOP_POLL_STRIDE) {
        uint32_t g, ng, r, nr, lost, dup;
        const int rc = resume_cost(P, side, A[i].q, A[i].rho,
                                   &g, &ng, &r, &nr, &lost, &dup);
        if (rc) { free(A); return rc ? 2 : 0; }
        pts++;
        if (lost || dup) good++;
        printf("    poll %5u  q=%-10llu rho=%-11llu %s\n", i,
               (unsigned long long)A[i].q, (unsigned long long)A[i].rho,
               (lost || dup) ? "DISCRIMINATES" : "orbit leader");
    }
    printf("  %u of %u stop points distinguish orbit order from root order\n",
           good, pts);
    free(A);
    return good ? 0 : 1;
}

int main(int argc, char **argv)
{
    poly_t P;
    char line[256];
    /* [symmetry][eps+1][sig+1] */
    long cnt[2][3][3];
    long bad[2] = {0,0}, npair = 0, nfix[2] = {0,0}, ndegen = 0;
    int ev, rc_, use[2];
    const int logI = argc > 2 ? atoi(argv[2]) : 13;
    const int J    = argc > 3 ? atoi(argv[3]) : 8192;
    /* CONTROL.  Pair each (q,rho) with (q,rho+1) instead of with its
     * symmetric image.  The lattice identity L(q,-rho) = mirror L(q,rho)
     * is pure algebra and holds for ANY rho, so what the main run actually
     * measures is that GAUSS REDUCTION COMMUTES WITH THE MIRROR -- not a
     * property of f.  Pairing with a lattice that is not the mirror is what
     * shows the test can tell the difference; it must fail on every pair. */
    const int control = argc > 4 && !strcmp(argv[4], "control");
    /* "pairs": one line per orbit pair, q rho rho' kind eps sigma, so a
     * measurement taken elsewhere can be joined to the cell map. */
    const int pairs = argc > 4 && !strcmp(argv[4], "pairs");
    /* "ij": read "q rho a b" and print the cell (i,j) that (a,b) came from,
     * so a relation that disagrees between a job and its mirror can be
     * located in the region the siever walked.  The whole point is the one
     * column i = -I/2, which has no partner under i -> -i. */
    const int ijmode = argc > 4 && !strcmp(argv[4], "ij");
    /* "map": the PRODUCT path, checked against this file's own.  sym.c hands
     * a follower the leader's basis MAPPED rather than the reduction of its
     * own root, so that the follower's cell (i,j) is the leader's cell (i,j)
     * and the algebraic sieve can be reused verbatim.  That is only sound if
     * the mapped basis is (a) a basis of the image lattice and (b) as REDUCED
     * as the one qlat_build would have produced -- i.e. equal to it up to the
     * (eps,sigma) the cell map above measures.  Both are asserted here, on
     * the same oracle roots, so sym.c is gated by the file that established
     * the claim rather than by its own arithmetic. */
    const int mapmode = argc > 4 && !strcmp(argv[4], "map");
    const int mapctl  = mapmode && argc > 5 && !strcmp(argv[5], "control");

    if (argc < 2) { fprintf(stderr, "usage: %s <job> [logI] [J] < qrho\n", argv[0]); return 2; }
    if (poly_load(argv[1], &P)) return 1;
    /* "resume" reinterprets the two numeric arguments as qmin and a count:
     * it reads no (q,rho) and walks the generator itself. */
    /* "resumeat" reinterprets them as the checkpoint's q and rho. */
    /* "pollpoints" reinterprets them as qmin and a count, and reports which
     * --stop-file stop points could test the resume contract at all. */
    if (argc > 4 && !strcmp(argv[4], "pollpoints"))
        return poll_mode(&P, 1, (uint64_t)strtoull(argv[2], NULL, 10),
                         (uint32_t)strtoul(argv[3], NULL, 10));
    if (argc > 4 && !strcmp(argv[4], "resumeat"))
        return resume_at_mode(&P, 1, (uint64_t)strtoull(argv[2], NULL, 10),
                              (uint64_t)strtoull(argv[3], NULL, 10));
    if (argc > 4 && !strcmp(argv[4], "resume"))
        return resume_mode(&P, 1, (uint64_t)strtoull(argv[2], NULL, 10),
                           (uint32_t)strtoul(argv[3], NULL, 10),
                           argc > 5 && !strcmp(argv[5], "control"));
    memset(cnt, 0, sizeof cnt);

    if (ijmode) {
        const int64_t I2 = (int64_t)1 << (logI - 1);
        long cand = 0, solved = 0, edge = 0, interior = 0;
        while (fgets(line, sizeof line, stdin)) {
            unsigned long long q, rho; long long a, b;
            qlat_t L; int64_t det;
            if (sscanf(line, "%llu %llu %lld %lld", &q, &rho, &a, &b) != 4) continue;
            qlat_build(&L, q, rho, P.skew);
            det = L.a0 * L.b1 - L.a1 * L.b0;
            if (!det) continue;
            cand++;
            /* Each line is one CANDIDATE root of this relation's q; a
             * symmetric f has several and only one can hold the cell.  And
             * (a,b) and (-a,-b) are the same relation -- the emitter
             * normalises b > 0 -- so both signs are tried. */
            for (int f = 1; f >= -1; f -= 2) {
                int64_t A = f * (int64_t)a, B = f * (int64_t)b;
                int64_t ni = A * L.b1 - B * L.b0, nj = B * L.a0 - A * L.a1;
                int64_t ia, ja;
                if (ni % det || nj % det) continue;
                ia = ni / det; ja = nj / det;
                if (ja < 1 || ja >= J || ia < -I2 || ia >= I2) continue;
                printf("%lld,%lld %llu %llu %lld %lld%s\n", a, b, q, rho,
                       (long long)ia, (long long)ja, ia == -I2 ? " EDGE" : "");
                solved++;
                if (ia == -I2) edge++; else interior++;
                break;
            }
        }
        fprintf(stderr, "  %ld candidates -> %ld cells: %ld on the edge column "
                        "i = -%lld, %ld interior\n",
                cand, solved, edge, (long long)I2, interior);
        return solved ? 0 : 1;
    }

    if (mapmode) {
        const unsigned have = poly_symmetry(&P);
        const unsigned maps[3] = { SYM_EVEN, SYM_RECIP, SYM_EVEN | SYM_RECIP };
        long nmap = 0, nbad = 0, nnot = 0, nunred = 0, norb = 0, norbbad = 0;
        long mc[2][3][3];
        uint64_t rq[SYM_MAX_ROOTS]; unsigned long long curq = 0; uint32_t nr = 0;
        memset(mc, 0, sizeof mc);
        /* sym.c and this file must agree about what the polynomial is. */
        if (!!(have & SYM_EVEN) != poly_is_even(&P) ||
            (!!(have & SYM_RECIP) != poly_is_reciprocal(&P) &&
             !(P.skew < 0.9999 || P.skew > 1.0001))) {
            printf("FAIL  poly_symmetry disagrees with symcheck's own test\n");
            return 1;
        }
        printf("  poly_symmetry: %s (skew %g)\n", sym_name(have), P.skew);
        for (;;) {
            unsigned long long q, rho;
            const int got = fgets(line, sizeof line, stdin) &&
                            sscanf(line, "%llu %llu", &q, &rho) == 2;
            /* one q's roots arrive together; group them when the q changes */
            if ((!got || q != curq) && nr) {
                symq_t ord[SYM_MAX_ROOTS];
                const uint32_t no = sym_order_roots(have, curq, rq, nr, ord);
                norb++;
                if (no != nr) norbbad++;
                for (uint32_t t = 0; t < no; t++) {
                    uint32_t seen = 0;
                    for (uint32_t u = 0; u < nr; u++) seen += (rq[u] == ord[t].rho);
                    if (seen != 1) { norbbad++; break; }
                    if (ord[t].map &&
                        sym_image_root(ord[t].map, curq, ord[t].leader_rho) != ord[t].rho)
                        { norbbad++; break; }
                }
                nr = 0;
            }
            if (!got) break;
            curq = q;
            if (nr < SYM_MAX_ROOTS) rq[nr++] = rho;
            for (int m = 0; m < 3; m++) {
                qlat_t L, M, Qc;
                uint64_t img;
                int e, sg, fit = 0;
                if ((maps[m] & have) != maps[m]) continue;
                img = sym_image_root(maps[m], q, rho);
                if (img == SYM_NO_ROOT) continue;
                /* CONTROL: ask for the basis of the root NEXT to the image.
                 * The mapped basis is a basis of the image lattice and of no
                 * other, so sym_map_qlat must refuse every one of these --
                 * which is what says its check is a check and not a comment. */
                if (mapctl) img = (img + 1) % q;
                qlat_build(&L, q, rho, P.skew);
                if (qlat_degenerate(&L, P.skew, logI)) continue;
                nmap++;
                if (sym_map_qlat(&L, maps[m], img, &M)) { nbad++; continue; }
                /* (a) it is a basis of the image lattice: sym_map_qlat
                 * checked that itself, so re-derive it here independently
                 * of its own test -- every lattice point must satisfy
                 * a == img*b (mod q), and the determinant must be q. */
                if (((__int128)M.a0 * M.b1 - (__int128)M.a1 * M.b0 != (__int128)q &&
                     (__int128)M.a0 * M.b1 - (__int128)M.a1 * M.b0 != -(__int128)q) ||
                    ((__int128)M.a0 - (__int128)img * M.a1) % (__int128)q ||
                    ((__int128)M.b0 - (__int128)img * M.b1) % (__int128)q) {
                    nnot++; continue;
                }
                /* (b) it is REDUCED: equal to qlat_build's own answer for the
                 * image root, up to the (eps,sigma) the cell map allows. */
                qlat_build(&Qc, q, img, P.skew);
                for (e = 1; e >= -1 && !fit; e -= 2)
                    for (sg = 1; sg >= -1 && !fit; sg -= 2)
                        if (M.a0 == e*sg*Qc.a0 && M.a1 == e*sg*Qc.a1 &&
                            M.b0 == e*Qc.b0 && M.b1 == e*Qc.b1) {
                            mc[m == 2 ? 1 : m][e+1][sg+1]++;
                            fit = 1;
                        }
                if (!fit) nunred++;
            }
        }
        printf("  %ld mapped bases over %ld q-root groups\n", nmap, norb);
        printf("  %-6ld not a basis of the image lattice\n", nnot);
        printf("  %-6ld refused by sym_map_qlat\n", nbad);
        printf("  %-6ld not equal to qlat_build's own reduction (unreduced)\n", nunred);
        printf("  %-6ld orbit groupings wrong\n", norbbad);
        for (int m = 0; m < 2; m++)
            for (int ee = 1; ee >= -1; ee -= 2)
                for (int ss = 1; ss >= -1; ss -= 2)
                    if (mc[m][ee+1][ss+1])
                        printf("    %-6s eps %+d sigma %+d : %ld\n",
                               m ? "recip" : "even", ee, ss, mc[m][ee+1][ss+1]);
        if (!nmap) { printf("FAIL  no mapped bases tested\n"); return 1; }
        if (mapctl) {
            if (nbad == nmap) {
                printf("PASS  control: all %ld refused by sym_map_qlat\n", nbad);
                return 0;
            }
            printf("FAIL  control: %ld of %ld accepted a wrong image root\n",
                   nmap - nbad, nmap);
            return 1;
        }
        if (nbad || nnot || nunred || norbbad) { printf("FAIL\n"); return 1; }
        printf("PASS  every mapped basis is a reduced basis of the image lattice\n");
        return 0;
    }

    ev  = poly_is_even(&P);
    rc_ = poly_is_reciprocal(&P);
    if (pairs) { /* machine-readable only */ } else
    printf("%s   logI %d, J %d%s\n", argv[1], logI, J,
           control ? "   [CONTROL: paired with (q,rho+1), must fail]" : "");
    if (!pairs) printf("  degree %d, skew %.6f, even %s, reciprocal %s",
           P.deg, P.skew, ev ? "YES" : "no", rc_ ? "YES" : "no");
    if (!pairs && rc_ && P.skew != 1.0) printf("   [reciprocal but skew != 1: NOT applicable]");
    if (!pairs) printf("\n  orbit size: %d\n", (ev ? 2 : 1) * ((rc_ && P.skew == 1.0) ? 2 : 1));
    use[0] = ev;
    use[1] = rc_ && P.skew == 1.0;
    if (!use[0] && !use[1]) { if (!pairs) printf("  no symmetry to test\n"); return 0; }

    while (fgets(line, sizeof line, stdin)) {
        unsigned long long q, rho;
        qlat_t L, M_;
        if (sscanf(line, "%llu %llu", &q, &rho) != 2) continue;
        qlat_build(&L, q, rho, P.skew);
        npair++;
        if (qlat_degenerate(&L, P.skew, logI)) ndegen++;
        for (int s = 0; s < 2; s++) {
            uint64_t r2;
            int e, g;
            if (!use[s]) continue;
            r2 = s ? minv(rho, q) : (q - rho) % q;
            if (control) r2 = (rho + 1) % q;
            if (!r2 || r2 == rho) { nfix[s]++; continue; }
            qlat_build(&M_, q, r2, P.skew);
            if (cell_map(&L, &M_, s, logI, J, &e, &g)) {
                bad[s]++;
                if (pairs) printf("%llu %llu %llu %c 0 0\n",
                                  q, rho, (unsigned long long)r2, s ? 'r' : 'e');
            } else {
                cnt[s][e + 1][g + 1]++;
                if (pairs) printf("%llu %llu %llu %c %d %d\n",
                                  q, rho, (unsigned long long)r2,
                                  s ? 'r' : 'e', e, g);
            }
        }
    }
    if (pairs) return 0;
    printf("  %ld (q,rho) pairs   (%ld degenerate at this logI)\n", npair, ndegen);
    for (int s = 0; s < 2; s++) {
        long tot = bad[s];
        if (!use[s]) continue;
        for (int e = 0; e < 3; e++) for (int g = 0; g < 3; g++) tot += cnt[s][e][g];
        printf("  %s   %ld tested, %ld self-paired\n",
               s ? "rho -> 1/rho   [(a,b) -> (b,a)]"
                 : "rho -> -rho    [(a,b) -> (-a,b)]", tot, nfix[s]);
        for (int e = 2; e >= 0; e -= 2)
            for (int g = 2; g >= 0; g -= 2)
                if (cnt[s][e][g])
                    printf("      M(P(i,j)) = %sQ(%si, j)   %7ld  %5.1f%%\n",
                           e == 2 ? " " : "-", g == 2 ? " " : "-",
                           cnt[s][e][g], 100.0 * cnt[s][e][g] / (tot ? tot : 1));
        printf("      j row index permuted: never\n");
        printf("      NO (eps,sigma) describes the pair: %ld   <-- must be 0\n", bad[s]);
    }
    return 0;
}
