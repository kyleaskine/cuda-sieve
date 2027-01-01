/* Symmetric algebraic polynomials: one algebraic sieve for a whole orbit of
 * special-q.
 *
 * WHAT THIS IS FOR.  If F is even (F(-a,b) = F(a,b)) or reciprocal
 * (F(b,a) = F(a,b)) then the map it names carries the q-lattice of one root
 * of f mod q onto the q-lattice of another root of the SAME q.  The algebraic
 * norms over the two lattices are then equal up to sign, so one algebraic
 * sieve serves both -- which is worth roughly a quarter of the wall clock at
 * orbit size 2 and a third at size 4 (PHASE6_REPORT.md section 1).
 *
 * THE ONE IDEA THAT MAKES IT CHEAP.  The obvious reading of the correspondence
 * is "sieve the leader, then REFLECT its survivor bitmap for the follower",
 * because qlat_build's reduced basis for the image root comes back as the
 * mirror of the leader's -- i -> -i, j untouched (symcheck.c proves this on
 * cells).  A reflection costs a kernel, and it loses the i = -I/2 column,
 * which has no partner in a half-open range.
 *
 * This file does not reflect.  It hands the FOLLOWER a different basis: not
 * the one qlat_build would reduce for the image root, but the leader's basis
 * with the symmetry applied to it, M o P.  That is a basis of the same image
 * lattice -- the symmetry is linear and maps one q-lattice onto the other --
 * and in it the follower's cell (i,j) IS the leader's cell (i,j).  Identical
 * algebraic norms, cell for cell, in the same coordinates.  So the follower
 * reuses the leader's survivor bitmap, transformed lattice and walk cursors
 * VERBATIM: no reflection kernel, and no edge column to lose.  The cost is
 * that the follower samples a window one column different from the one
 * qlat_build would have given it, which is an equally valid window of the
 * same lattice.
 *
 * M o P is as reduced as qlat_build's own answer: both maps are isometries of
 * the skewed norm Gauss reduction minimises under -- negating a is one
 * outright, and swapping a and b is one at skew 1, which is why the
 * reciprocal case is refused at any other skew.
 *
 * WHAT IS NOT SHARED.  The rational side.  G is linear and no symmetry of F
 * touches it, so side 0 is sieved per special-q as usual; the gain is bounded
 * by the algebraic side's share of the sieve, measured at 59-63%.
 */
#include "bench.h"
#include "platform.h"   /* bench_mul_u64_wide, bench_div_u128_u64 */
#include <stdio.h>
#include <string.h>

/* ---- detection, on the exact integer coefficients ------------------- */

/* a == b as INTEGERS, on the verbatim decimal text poly_load stores.
 * parse_exact_integer copies the token as written, so "+16380", "16380" and
 * "0016380" are the same number and three different strings, and "-0" is
 * zero.  Never strcmp these.  (Kept in step with symcheck.c, which is the
 * gate this file's claims are checked by.) */
static int dec_equal(const char *a, const char *b)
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

unsigned poly_symmetry(const poly_t *P)
{
    unsigned have = 0;
    int k;
    if (!P || P->deg < 2) return 0;
    /* Both symmetries force EVEN degree: an even F of odd degree has every
     * coefficient zero, and a reciprocal F of odd degree has (a+b) | F.  A
     * degree-5 job is never symmetric, whatever its coefficients say. */
    if (P->deg & 1) return 0;
    for (k = 1; k <= P->deg; k += 2)
        if (!dec_is_zero(P->cs[k])) break;
    if (k > P->deg) have |= SYM_EVEN;
    /* (a,b) -> (b,a) maps the sieve rectangle onto itself only when the two
     * axes are scaled alike, and it is an isometry of the reduction's skewed
     * norm only at skew 1.  Away from 1 the mapped basis is not reduced and
     * the norms it samples are the wrong size, so the symmetry is real and
     * unusable.  The ANTI-reciprocal case c_k == -c_{d-k} is not accepted
     * either: it forces f(1) = 0, so (x-1) | f and f is reducible. */
    if (P->skew > 0.9999 && P->skew < 1.0001) {
        for (k = 0; k <= P->deg; k++)
            if (!dec_equal(P->cs[k], P->cs[P->deg - k])) break;
        if (k > P->deg) have |= SYM_RECIP;
    }
    return have;
}

const char *sym_name(unsigned flags)
{
    switch (flags & (SYM_EVEN | SYM_RECIP)) {
    case SYM_EVEN:               return "even";
    case SYM_RECIP:              return "reciprocal";
    case SYM_EVEN | SYM_RECIP:   return "even and reciprocal";
    default:                     return "none";
    }
}

/* ---- the group action on roots -------------------------------------- */

/* The two maps commute as permutations of the roots (-1/x either way), so the
 * group is Klein four and a subset of {SYM_EVEN, SYM_RECIP} names an element.
 * SYM_RECIP is applied FIRST, which is the order sym_map_qlat uses. */
static uint64_t minv64(uint64_t a, uint64_t m)
{
    int64_t t = 0, nt = 1;
    uint64_t r = m, nr = a % m;
    while (nr) {
        uint64_t qq = r / nr, tmp;
        int64_t t2 = t - (int64_t)qq * nt;
        t = nt; nt = t2;
        tmp = r - qq * nr; r = nr; nr = tmp;
    }
    if (r > 1) return 0;                     /* not invertible */
    return (uint64_t)(t < 0 ? t + (int64_t)m : t);
}

uint64_t sym_image_root(unsigned map, uint64_t q, uint64_t rho)
{
    uint64_t r = rho % q;
    if (map & SYM_RECIP) {
        if (!r) return SYM_NO_ROOT;          /* 0 has no inverse: x -> 1/x
                                              * sends it to the projective
                                              * root, which is not in the
                                              * affine list sqgen emits */
        r = minv64(r, q);
        if (!r) return SYM_NO_ROOT;
    }
    if (map & SYM_EVEN) r = r ? q - r : 0;
    return r;
}

uint32_t sym_order_roots(unsigned have, uint64_t q, const uint64_t *roots,
                         uint32_t n, symq_t *out)
{
    uint32_t nout = 0, i;
    unsigned char done[SYM_MAX_ROOTS];
    const unsigned maps[4] = { 0u, SYM_EVEN, SYM_RECIP, SYM_EVEN | SYM_RECIP };

    if (n > SYM_MAX_ROOTS) n = SYM_MAX_ROOTS;
    memset(done, 0, sizeof done);
    for (i = 0; i < n; i++) {
        uint32_t m;
        if (done[i]) continue;
        /* i leads its orbit: it is the first of the orbit in the order the
         * generator emitted the roots, which keeps the emission order stable
         * and independent of the symmetry that happens to be present. */
        out[nout].q = q; out[nout].rho = roots[i];
        out[nout].map = 0; out[nout].leader_rho = roots[i];
        done[i] = 1; nout++;
        if (!have) continue;
        for (m = 1; m < 4; m++) {
            uint64_t img;
            uint32_t k;
            if ((maps[m] & have) != maps[m]) continue;   /* not a symmetry we have */
            img = sym_image_root(maps[m], q, roots[i]);
            if (img == SYM_NO_ROOT) continue;
            for (k = 0; k < n; k++) {
                if (done[k] || roots[k] % q != img) continue;
                out[nout].q = q; out[nout].rho = roots[k];
                out[nout].map = maps[m];
                out[nout].leader_rho = roots[i];
                done[k] = 1; nout++;
                break;
            }
        }
    }
    return nout;
}

/* The same grouping, in place, over a --qlist.  A list is raw order on disk
 * and the band must emit it in orbit order, so the reordering happens here,
 * at load time, BEFORE the resume scan that drops the already-sieved prefix
 * -- that scan drops entries by position, and a position is only meaningful
 * once the list is in the order the band will consume it.
 *
 * A run is grouped within itself, so the SET of selections is untouched:
 * safe on a list --nq has already truncated mid-q, and safe on a list that
 * repeats a q non-consecutively (each contiguous run is its own group, as
 * the generator's per-q grouping is).
 *
 * qsel_t carries nothing but these four fields, so writing all four is a
 * complete overwrite; add a field to it and this has to be revisited. */
int sym_group_qlist(unsigned have, qsel_t *list, uint32_t n)
{
    uint32_t i = 0;
    if (!have || !list) return 0;
    while (i < n) {
        uint64_t roots[SYM_MAX_ROOTS];
        symq_t out[SYM_MAX_ROOTS];
        uint32_t nr = 0, k;
        while (i + nr < n && nr < SYM_MAX_ROOTS &&
               list[i + nr].q == list[i].q) {
            roots[nr] = list[i + nr].rho;
            nr++;
        }
        const uint32_t ng = sym_order_roots(have, list[i].q, roots, nr, out);
        if (ng != nr) {
            fprintf(stderr, "  internal error: q=%llu grouped %u of its %u"
                    " roots\n", (unsigned long long)list[i].q, ng, nr);
            return -1;
        }
        for (k = 0; k < nr; k++) {
            list[i + k].q               = out[k].q;
            list[i + k].rho             = out[k].rho;
            list[i + k].sym_map         = out[k].map;
            list[i + k].sym_leader_rho  = out[k].leader_rho;
        }
        i += nr;
    }
    return 0;
}

/* ---- the group action on a reduced basis ----------------------------- */

/* Exact 128-bit arithmetic without __int128, which MSVC does not have: this
 * file is compiled by cl.exe in build_windows.bat. platform.h supplies the
 * unsigned 64x64->128 product and 128/64 division on both compilers (the
 * __int128 spelling on GCC/Clang, _umul128/_udiv128 on MSVC x64). A value is
 * held as two's complement in (hi, lo), and hi is unsigned so that no step
 * relies on signed overflow. */
typedef struct { uint64_t lo, hi; } sym_s128_t;

/* a*b as a signed 128-bit value. The unsigned product of the two's-complement
 * bit patterns is right in the low word; the high word is corrected by
 * subtracting b when a < 0 and a when b < 0 (both mod 2^64). */
static sym_s128_t sym_smul64(int64_t a, int64_t b)
{
    const bench_u128_t p = bench_mul_u64_wide((uint64_t)a, (uint64_t)b);
    sym_s128_t r;
    r.lo = p.lo;
    r.hi = p.hi;
    if (a < 0) r.hi -= (uint64_t)b;
    if (b < 0) r.hi -= (uint64_t)a;
    return r;
}

static sym_s128_t sym_s128_sub(sym_s128_t x, sym_s128_t y)
{
    sym_s128_t r;
    r.lo = x.lo - y.lo;
    r.hi = x.hi - y.hi - (x.lo < y.lo);
    return r;
}

/* v mod m in [0, m), for m > 0. */
static uint64_t sym_mod_s64(int64_t v, uint64_t m)
{
    if (v >= 0) return (uint64_t)v % m;
    /* -(v+1) is representable for every int64 v, INT64_MIN included. */
    {
        const uint64_t mag = (uint64_t)(-(v + 1)) + 1u;   /* |v| */
        const uint64_t r = mag % m;
        return r ? m - r : 0;
    }
}

/* a*b mod m for a, b in [0, m). */
static uint64_t sym_mulmod64(uint64_t a, uint64_t b, uint64_t m)
{
    const bench_u128_t p = bench_mul_u64_wide(a, b);
    uint64_t rem;
    (void)bench_div_u128_u64(p.hi % m, p.lo, m, &rem);   /* hi < m: no overflow */
    return rem;
}

/* SYM_RECIP first, then SYM_EVEN -- the order sym_image_root composes in.
 * The two orders differ by an overall sign, which names the same relations
 * ((a,b) and (-a,-b) are one relation), so either is a correct basis; they
 * are kept consistent so that a given (q,rho,map) always sieves the same
 * window. */
int sym_map_qlat(const qlat_t *L, unsigned map, uint64_t rho_image, qlat_t *out)
{
    qlat_t M = *L;
    sym_s128_t det;

    if (map & SYM_RECIP) {                   /* (a,b) -> (b,a) */
        int64_t t;
        t = M.a0; M.a0 = M.a1; M.a1 = t;
        t = M.b0; M.b0 = M.b1; M.b1 = t;
    }
    if (map & SYM_EVEN) {                    /* (a,b) -> (-a,b) */
        M.a0 = -M.a0;
        M.b0 = -M.b0;
    }
    M.rho = rho_image;
    M.q = L->q;

    /* Refuse anything that is not a basis of the image lattice.  Cheap, and
     * it is the whole safety argument: the sieve is about to treat the
     * leader's algebraic sieve as this q's, so if the basis is wrong every
     * relation from it is wrong.  The two vectors of the q-lattice of
     * rho_image are exactly those with a = rho_image * b (mod q). */
    if (L->q == 0 || L->q > (uint64_t)INT64_MAX) return -1;
    det = sym_s128_sub(sym_smul64(M.a0, M.b1), sym_smul64(M.a1, M.b0));
    {
        /* det == q, or det == -q (two's complement: hi all ones, lo = -q). */
        const int is_q  = det.hi == 0 && det.lo == L->q;
        const int is_mq = det.hi == ~(uint64_t)0 && det.lo == (uint64_t)0 - L->q;
        if (!is_q && !is_mq) return -1;
    }
    {
        /* a == rho_image * b (mod q) for both vectors, exactly: every term is
         * reduced into [0, q) first and the product taken mod q in 128 bits,
         * so no bound on |a|, |b| or q is assumed. */
        const uint64_t qq = L->q;
        const uint64_t r  = rho_image % qq;
        if (sym_mod_s64(M.a0, qq) != sym_mulmod64(r, sym_mod_s64(M.a1, qq), qq) ||
            sym_mod_s64(M.b0, qq) != sym_mulmod64(r, sym_mod_s64(M.b1, qq), qq))
            return -1;
    }
    *out = M;
    return 0;
}
