/* Shared declarations for the standalone GPU bucket-fill benchmark. */
#ifndef CUDA_SIEVE_BENCH_H
#define CUDA_SIEVE_BENCH_H

#include <stdint.h>
#include <stddef.h>
#include <math.h>
#include "slab.h"
/* BN_DEC_MAX sizes poly_t's exact-decimal buffers to the build's bignum
 * width, so a `make BN_LIMBS=N` rebuild lifts the job-file parser cap with
 * it instead of leaving two independent constants to drift apart. */
#include "bigint.cuh"

#ifdef __cplusplus
extern "C" {
#endif

/* ---- factor base ------------------------------------------------------ */

/* GNFS normally uses degree 5 or 6, but octic SNFS polynomials are valid and
 * occur in the local job corpus.  Keep one named bound across parsing, norm
 * setup and exact trial division so c8 cannot overrun a degree-7 array. */
#define BENCH_MAX_DEGREE 8
#define BENCH_NCOEFF (BENCH_MAX_DEGREE + 1)

/* Odd-only Eratosthenes sieve shared by both native factor-base builders.
 * The returned ascending array belongs to the caller. */
uint32_t *prime_list_build(uint32_t lim, size_t *count);

/* GGNFS .afb.0 layout, decoded in oracle/ggnfs_afb_format.txt:
 *   word 0        : uint32 n
 *   words 1..n    : uint32 primes[n]     (non-decreasing)
 *   words n+1..2n : uint32 roots[n]
 *   words 2n+1..  : 6 trailer words
 * Projective roots are encoded as root == p (only 4 such entries on the
 * C183 job, all with p < 12, so all below bkthresh). */
typedef struct {
    uint32_t  n;
    uint32_t *primes;   /* the walk modulus: p, or p^k for a prime power */
    uint32_t *roots;    /* root mod that modulus; >= modulus means projective */
    uint8_t  *logp;     /* las's log increment for this ideal, at a given scale */
    uint8_t  *ispow;    /* 1 if the modulus is p^k with k >= 2; may be NULL */
    int       maxbits;  /* source power bound; 0 if the input did not say */
    /* Set only by fb_validate(). The CUDA entry points reject a factor base
     * without this cookie, so a future loader cannot accidentally bypass the
     * prime-power precondition of pl_transform_enc(). Subsets produced by
     * fb_split_small()/fb_restrict() retain it. */
    uint32_t  validation_cookie;
} fb_t;

/* Is entry i a proper prime power? Uses the flag the loader already set --
 * every loader knows this for free, since it parses or generates the ladder.
 * Re-deriving it with primality tests cost 6.7 s per run over 11.5M ideals,
 * against a 55 ms sieve chain, until 2026-08-02. */
#define FB_ISPOW(fb, i)  ((fb)->ispow ? (fb)->ispow[i] : fb_is_proper_power((fb)->primes[i]))

int  fb_load(const char *path, fb_t *fb);          /* 0 on success */
/* fbgen/CADO-compatible text format: carries prime powers and the exact
 * per-ideal log increment, neither of which GGNFS's .afb.0 has. */
int  fb_load_cado(const char *path, double scale, fb_t *fb);
/* Fill logp with floor(log2(p)*scale + 0.5) for factor bases that did not come
 * with one (i.e. .afb.0). No-op if logp is already set. Returns 0 on success;
 * invalid/nonfinite scales, an unrepresentable 8-bit log, and allocation
 * failures return -1 without exposing a partially filled array. */
int fb_fill_logp(fb_t *fb, double scale);

/* Checked form of las's marginal factor-base log:
 *
 *   round(nexp   * log2(p) * scale)
 * - round(oldexp * log2(p) * scale)
 *
 * The output record is only eight bits. Keep the floating-point operations in
 * double until the complete range check has succeeded; converting NaN, an
 * infinity, or an out-of-range value to an integer is undefined or
 * implementation-dependent. Header-inline because rational factor-base
 * generation calls it once per ideal and should not pay a non-inline function
 * call on top of log2(). */
static inline int fb_log_delta_checked(uint32_t p, int nexp, int oldexp,
                                       double scale, uint8_t *out)
{
    double x, a, b, d;
    if (!out || p < 2 || nexp < 1 || oldexp < 0 || oldexp >= nexp ||
        !isfinite(scale) || scale <= 0.0)
        return -1;

    x = log2((double)p) * scale;
    /* For x >= 256, even one exponent step has an integer rounded delta of at
     * least 256. Reject before forming large nearly equal rounded values, which
     * would otherwise lose the low bits and could make an absurd scale appear
     * to have a small delta through cancellation. */
    if (!isfinite(x) || x < 0.0 || x >= 256.0) return -1;
    a = floor((double)nexp   * x + 0.5);
    b = floor((double)oldexp * x + 0.5);
    d = a - b;
    if (!isfinite(d) || d < 0.0 || d > 255.0) return -1;
    *out = (uint8_t)d;
    return 0;
}

/* The root transform is only valid for prime-power moduli; these keep that
 * assumption honest. fb_check_prime_powers returns the first bad index, or -1. */
int     fb_is_prime_power(uint32_t q);
int     fb_is_proper_power(uint32_t q);   /* p^k, k >= 2 */
int32_t fb_check_prime_powers(const fb_t *fb);

/* Validation policy for the modulus stream.
 *
 * EXTERNAL_PRIMES is the strict policy for GGNFS .afb.0: every modulus must
 * be prime, because that format has no prime-power metadata.
 * EXTERNAL_PRIME_POWERS accepts primes and proper powers, but verifies every
 * distinct modulus and checks ispow against the result. This is the policy for
 * text factor bases.
 * GENERATED_PRIME_POWERS is only for in-process builders whose q=p entries
 * already have an independent primality proof (prime_list_build() for the CPU
 * builder; deterministic Miller-Rabin at the GPU emission boundary). It still
 * checks structure, roots, ordering, flags, and every proper-power entry without
 * re-sieving the full generated prime range a second time. Never use it for file
 * input.
 *
 * There is deliberately no "the loader already classified these" policy for
 * file input. One existed briefly for the CADO loader; it cost a Miller-Rabin
 * per line to save a single sieve, and left the file with no witness but the
 * parser that read it. For a text factor base that parser's reading IS the
 * thing under test, so EXTERNAL_PRIME_POWERS is the only correct choice. */
typedef enum {
    FB_VALIDATE_EXTERNAL_PRIMES = 0,
    FB_VALIDATE_EXTERNAL_PRIME_POWERS = 1,
    FB_VALIDATE_GENERATED_PRIME_POWERS = 2
} fb_validate_policy_t;

/* Validate all invariants needed before a factor base reaches the lattice
 * transform. On success, records a validation cookie in fb and returns 0. On
 * failure, clears the cookie and returns -1. `source == NULL` suppresses the
 * diagnostic, which is useful for negative regression tests. */
int fb_validate(fb_t *fb, fb_validate_policy_t policy, const char *source);
int fb_is_transform_validated(const fb_t *fb);
void fb_free(fb_t *fb);

/* Deterministic primality over the WHOLE 32-bit range -- not probabilistic and
 * not a bound to check before calling. {2, 7, 61} is a verified witness set for
 * every n < 4,759,123,141, which covers uint32 with room to spare.
 *
 * Header-inline because two callers that share nothing else both need it: the
 * relation gate has to reject a composite masquerading as a prime factor, and
 * the --qlist parser has to reject a composite special-q. Both were previously
 * satisfied by weaker checks that a composite passes -- exact division and a
 * root test respectively -- so neither could see the failure that matters. */
static inline int bench_is_prime32(uint32_t n)
{
    static const uint32_t witness[3] = { 2, 7, 61 };
    uint32_t d = n - 1;
    int s = 0, i;
    if (n < 2) return 0;
    if (!(n & 1)) return n == 2;
    if (n % 3 == 0) return n == 3;
    while (!(d & 1)) { d >>= 1; s++; }
    for (i = 0; i < 3; i++) {
        uint64_t a = witness[i] % n, x = 1, p = a;
        uint32_t e = d;
        int r, composite;
        if (!a) continue;                 /* n divides the witness: n <= 61 */
        while (e) { if (e & 1) x = x * p % n; p = p * p % n; e >>= 1; }
        if (x == 1 || x == (uint64_t)n - 1) continue;
        composite = 1;
        for (r = 1; r < s; r++) {
            x = x * x % n;
            if (x == (uint64_t)n - 1) { composite = 0; break; }
        }
        if (composite) return 0;
    }
    return 1;
}

/* CADO's byte scale and survivor allowance, derived rather than hardcoded.
 * `maxlog2` is log2 of the largest norm over the sieve rectangle -- what
 * norm_setup already computes as (log2M - bias). See las-norms.cpp:237.
 *   scale = (255 - 1)/maxlog2, quantised to a multiple of 1/40
 *   lambda = given, or CADO's automatic 0.3 + mfb/lpb
 *   r     = min(maxlog2 - 1/scale, lambda*lpb)      <- our "allowance"
 *   bound = (uint32_t)(r*scale + 1)
 *
 * Quantising the scale is what makes it stable across a band, which matters
 * because the factor-base logs are baked at load time and CANNOT track a scale
 * that moves. We derive the scale ONCE, from the first special-q of the band,
 * and reuse it for every q after -- an assumption, not a checked invariant.
 * Nothing re-derives it per q. See prototype.md. */
/* 1 = norm_setup prints its per-q diagnostic; the band loop clears it after
 * the first special-q. */
extern int norm_verbose;

double las_scale(double maxlog2);
/* CADO's rule. Used only when --lambda0/--lambda1 asks for it explicitly. */
double las_allowance(double maxlog2, double scale, double lambda,
                     unsigned lpb, unsigned mfb);
/* OUR rule, and the default: mfb plus the slack our own approximation needs.
 * Neither GGNFS's lambda nor CADO's transfers to this tool's survivor gate --
 * see the comment on the definition for the measurements. */
double sieve_allowance(double maxlog2, double scale, unsigned mfb);

/* Strict decimal parser shared by the production CLI and CPU tests. It
 * accepts the complete strtod grammar, but rejects empty strings, trailing
 * characters, under/overflow, NaN and infinities. The output is unchanged on
 * failure. */
int bench_parse_finite_double(const char *text, double *out);

/* Strict unsigned decimal parser shared by command-line options and tests.
 * Only ASCII digits are accepted: signs, whitespace, prefixes and trailing
 * characters are rejected. The output is unchanged on failure. */
int bench_parse_u64_decimal(const char *text, uint64_t *out);

/* Strict parser for --qrange. Accepts MIN:MAX and the open-ended MIN: form,
 * consumes the complete token, rejects signs/overflow/junk, and requires
 * MIN <= MAX when MAX is present. Outputs are unchanged on failure. */
int bench_parse_qrange(const char *text, uint64_t *qmin, uint64_t *qmax);

/* Build the exact integer survivor bound used by the kernels:
 *
 *     bound = trunc(scale * allowance + 1)
 *
 * Both operands must be finite, scale must be positive and representable by
 * norm_t's float field, allowance must be nonnegative, and the truncated value
 * must not exceed CINIT. On failure, *bound_out is zeroed. `source == NULL`
 * suppresses diagnostics for negative tests. */
int sieve_bound_checked(double scale, double allowance, uint32_t CINIT,
                        uint32_t *bound_out, const char *source);
/* Restrict to bkthresh <= p < fb_bound, compacting in place. GGNFS truncates
 * the algebraic FB at the special-q; pass fb_bound = q to match it. Returns 0,
 * or -1 if the caller bypassed factor-base validation. */
int  fb_restrict(fb_t *fb, uint32_t bkthresh, uint32_t fb_bound);
/* Copy out the entries with p < bkthresh (line-sieved, not bucketed).
 * Call BEFORE fb_restrict, which compacts fb in place. */
int  fb_split_small(const fb_t *fb, uint32_t bkthresh, fb_t *small);

/* Largest PRIME that actually reaches the direct-test table. Proper prime
 * powers live in the small FB too, but td_fill_small deliberately skips them.
 * Shared by the production pipeline and the CPU bkthresh integration gate. */
uint32_t fb_max_td_prime(const fb_t *fb);

/* ---- q-lattice -------------------------------------------------------- */

/* Reduced basis of the q-lattice: a0*b1 - a1*b0 = +/- q.
 * rho is carried alongside because the lattice's IDENTITY is the pair
 * (q,rho), not q: a q has up to deg roots and they reduce to different
 * bases with different norm sizes. Anything reporting on a lattice needs
 * both to be reproducible. qlat_build is the only constructor. */
typedef struct { int64_t a0, a1, b0, b1; uint64_t q, rho; } qlat_t;

/* Gauss-reduce the lattice generated by (q,0) and (rho,1). */
void qlat_build(qlat_t *L, uint64_t q, uint64_t rho, double skew);

/* True when the q-lattice is degenerate for this I (poly.c): the shorter basis
 * vector in the skewed norm satisfies I*|u|^2 <= q, so q divides F(a,b) for a
 * small (a,b) and the band is empty by geometry, not by sieving. Used by row
 * 81's symcheck to skip such q when checking mapped bases. */
int qlat_degenerate(const qlat_t *L, double skew, int logI);

/* ---- polynomial and norm initialisation ------------------------------- */

typedef struct {
    int    deg;
    double c[BENCH_NCOEFF];   /* algebraic coefficients, as doubles           */
    double skew, y0, y1;      /* doubles are fine for norms (a logarithm)...  */
    /* ...but roots need Y0,Y1 exactly. See rfb.c. ...and so does TRIAL
     * DIVISION, which factors the exact integer F(a,b), not its log. c0 is
     * 147 bits on this job, so the double is only good to 53 of them. See
     * bigint.cuh.
     *
     * The buffers are BN_DEC_MAX, not a literal: 80 was sized for 256-bit
     * Y0s (78 digits) and the large-base SNFS forms -- 15^97's Y0 alone is
     * 361 bits, 110 digits -- hit the loader cap long before the norms
     * they produce reached the bignum width. Tying the cap to BN_DEC_MAX
     * keeps it one lift ahead of what bn_from_dec/big_parse can consume
     * (the parsers themselves refuse overflow gracefully). fbtest's
     * over-long-coefficient case derives the same limit from the struct. */
    char   y0s[BN_DEC_MAX], y1s[BN_DEC_MAX];
    char   cs[BENCH_NCOEFF][BN_DEC_MAX];
    char   ns[1024];          /* optional exact decimal N (empty if omitted)  */
    char   skews[64];         /* verbatim skew token for emitting .job/.fb    */

    /* Sieve parameters carried by a GGNFS .job file. Zero means ABSENT, which
     * is the normal case for a CADO .poly -- the caller then falls back to a
     * derived value or refuses. These were being parsed by the human and typed
     * back in on the command line, eight flags transcribed from a file already
     * open in this process.
     *
     * lambda is the one parameter that does NOT transfer between conventions:
     * GGNFS's is a multiple of log2(lim), CADO's a multiple of lpb. These
     * fields hold the GGNFS reading, because that is what a .job file means by
     * them; job_allowance_bits() below does the conversion. Getting it
     * backwards TIGHTENS the bound and silently costs relations. */
    uint32_t rlim, alim;        /* factor-base bounds,  side 0 / side 1       */
    uint32_t lpbr, lpba;        /* large-prime bounds,  bits                  */
    uint32_t mfbr, mfba;        /* max cofactor bits                          */
    double   rlambda, alambda;  /* GGNFS units: multiples of log2(lim)        */
    int      has_lss;           /* 1 if lss: appeared in the job file         */
    int      lss;               /* GGNFS convention: 0=algebraic, 1=rational  */
    int      type_hint;         /* 0=absent/other, 1=snfs, -1=gnfs            */
} poly_t;

/* Exact per-prime entries from the native fbgen p-adic/Hensel implementation.
 * `base_p` is the prime whose branch is being expanded; q may be base_p or a
 * proper power.  These are exposed so the GPU builder can use its fast root
 * finder for the ordinary population while delegating the tiny power/ramified
 * population to the same code that writes the reference text factor base. */
typedef struct {
    uint32_t q, r;
    int n1, n0;
} fbgen_exact_entry_t;

int fbgen_exact_prime_entries(const poly_t *P, uint32_t base_p, int maxbits,
                              fbgen_exact_entry_t **out, size_t *nout);

/* Complete in-process algebraic factor-base builder.  Ordinary prime roots
 * are generated on the selected CUDA device; proper powers and exceptional
 * ramified/projective branches are filled by fbgen_exact_prime_entries().
 * The result is globally ordered, has exact marginal log bytes, and is marked
 * with the GENERATED validation policy before return. */
int afb_build_gpu(const poly_t *P, uint32_t lim, int maxbits, double scale,
                  int device, uint32_t segment_odds, int verbose, fb_t *fb);

/* GGNFS lambda -> bits of tolerated cofactor. `lambda * log2(lim)`, which is
 * what the GGNFS test-sieve's own "Suggested rlambda: mfbr / log2(rlim)"
 * confirms. Returns 0 when either input is absent. */
double job_allowance_bits(double lambda, uint32_t lim);

/* 1 if f has a root mod 2 (affine or projective), so 2 can divide the
 * algebraic norm and a factor base without p = 2 is truncated. 0 if it cannot,
 * in which case the absence of p = 2 is correct and not a missing --cadofb. */
int poly_has_root_mod2(const poly_t *P);

/* Build the rational factor base: G(x) = Y1*x + Y0 has one root per prime,
 * r = -Y0/Y1 mod p, with p | Y1 encoded as r == p. Nothing on disk holds this
 * -- GGNFS and CADO both regenerate it every run. */
int rfb_build(const poly_t *P, uint32_t lim, int maxbits, double scale, fb_t *fb);

int poly_load(const char *path, poly_t *P);

/* ---- symmetric algebraic polynomials (sym.c, row 81) ------------------ */

/* F(-a,b) = F(a,b) (EVEN) and F(b,a) = F(a,b) (RECIPROCAL, skew 1 only).
 * Each carries the q-lattice of one root of f mod q onto that of another root
 * of the SAME q, which lets one algebraic sieve serve a whole orbit. The two
 * commute, so orbits are those of a Klein four-group: size 1, 2 or 4. A
 * FOLLOWER is given the leader's reduced basis MAPPED rather than its own
 * qlat_build reduction, so follower cell (i,j) carries the same algebraic norm
 * as leader cell (i,j). See sym.c. */
#define SYM_EVEN        1u
#define SYM_RECIP       2u
/* An orbit has at most 4 members, but a q has up to deg roots and they are
 * grouped a whole q at a time. */
#define SYM_MAX_ROOTS   16
#define SYM_NO_ROOT     (~(uint64_t)0)

/* Which symmetries the ALGEBRAIC polynomial has, by exact integer test on the
 * decimal coefficients poly_load stored. Never reads P->c (the doubles). */
unsigned poly_symmetry(const poly_t *P);
const char *sym_name(unsigned flags);

/* The root map: SYM_RECIP (rho -> 1/rho) first, then SYM_EVEN (rho -> -rho),
 * the order sym_map_qlat composes its basis maps in. SYM_NO_ROOT when the
 * image is not an affine root (only rho = 0 under SYM_RECIP). */
uint64_t sym_image_root(unsigned map, uint64_t q, uint64_t rho);

/* The leader's reduced basis, mapped: a basis of rho_image's q-lattice in
 * which cell (i,j) carries the same algebraic norm as the leader's (i,j).
 * Returns -1 if the result is not a basis of that lattice, which is CHECKED
 * rather than trusted. */
int sym_map_qlat(const qlat_t *L, unsigned map, uint64_t rho_image, qlat_t *out);

/* One special-q of an orbit, as sym_order_roots groups them. map is 0 for the
 * member actually sieved and the symmetry carrying its basis to this one
 * otherwise; leader_rho names that member. */
typedef struct {
    uint64_t q, rho;
    uint64_t leader_rho;
    unsigned map;
} symq_t;

/* Group one q's roots into orbits, leaders first, each leader immediately
 * followed by its orbit. Returns the number written, which is n. */
uint32_t sym_order_roots(unsigned have, uint64_t q, const uint64_t *roots,
                         uint32_t n, symq_t *out);
/* 0: the file's two polynomials share a root mod n:, or it carries no n: to
 * check. -1: they do NOT -- a wrong n:, or polynomials from different jobs.
 * -2: n: is 10 or less, so there is nothing to reduce against. -3: Y0, Y1 or a
 * coefficient did not parse. -4: n: is wider than the check carries. -5: the
 * degree is outside [1, BENCH_NCOEFF). ONLY -1 means the file is wrong, and it
 * is the only code poly_load refuses on: -2 and -4 are "unable to check" and
 * are treated like a malformed n:. Exposed for the gates. */
int poly_check_n(const poly_t *P);

/* Everything the apply kernel needs to compute log2|F(a,b)| in fp32.
 * See poly.c for why the homogeneous normalisation is mandatory. */
typedef struct {
    float d[BENCH_NCOEFF];       /* c_k A^k B^(deg-k) / M, all O(1)          */
    float ua, ub, va, vb;        /* u = ua*i + ub*j ; v = va*i + vb*j        */
    float log2M;                 /* log2 of the normalisation constant       */
    float bias;                  /* log2(q) on the sq side only, else 0      */
    float scale;                 /* las's per-side byte scale; 1.0 = bits    */
    int   deg;
    /* fp64 fallback state. The fp32 Horner has ample dynamic range (that is
     * what the normalisation buys) but NOT ample precision near a root line of
     * F, where the terms are O(1) and cancel to something tiny. Measured on
     * this job: 144 positions in a 63,497-position band along the three real
     * root lines round to the wrong sieve-log value, error -3.31 to +2.57
     * units, BOTH SIGNS -- so both false survivors and lost relations. Cells
     * that cancel are recomputed from these. */
    double dd[BENCH_NCOEFF];     /* the same normalised coefficients, fp64    */
    double A, B;                 /* u = a/A, v = b/B                          */
    int64_t a0, a1, b0, b1;      /* so (a,b) can be formed exactly in int64   */
} norm_t;

/* Recompute a cell in fp64 when the fp32 Horner cancels below this fraction of
 * the sum of |terms|. 2^-11 leaves ~13 good fp32 bits, i.e. a relative error
 * around 1e-4 -- far tighter than the ~0.3 needed to round the sieve log
 * correctly, and it fires on well under 1 cell in 1000.
 *
 * Overridable at compile time (-DNORM_CANCEL_TOL=0.0f / =1.0f) only to PRICE
 * the hybrid: 0 disables the fp64 path, 1 forces every cell through it, and the
 * two together bracket what the guard costs. Neither is a correct setting --
 * 0 reinstates the fp32 error documented above. */
#ifndef NORM_CANCEL_TOL
#define NORM_CANCEL_TOL 4.9e-4f
#endif

double norm_acc_fp64(const norm_t *N, int32_t i, uint32_t j);

/* Conservative log2 bound for the exact homogeneous norm: every one of the
 * deg+1 terms is at most 2^log2M over the rectangle. Trial division constructs
 * the full norm before removing the special-q, so N->bias is not subtracted. */
double norm_exact_bound_bits(const norm_t *N);
int norm_fits_exact(const norm_t *N, unsigned bits);

void  norm_setup(norm_t *N, const poly_t *P, const qlat_t *L,
                 int logI, uint32_t J, double scale, int is_sqside);
float norm_target_host(const norm_t *N, int32_t i, uint32_t j);

/* ---- CPU reference ---------------------------------------------------- */

/* Brute-force check that the Franke-Kleinjung walk enumerates exactly the
 * lattice points {x in [0,I*J) : i == r*j mod p}, for small p. Returns the
 * number of primes checked; aborts on mismatch. */
int  verify_walk(int logI, uint32_t J, int nprimes);
int  verify_walk_slabs(int logI, uint32_t J, uint32_t slab_J, int nprimes);
int  verify_walk_slab_cases(void);
int  verify_rows_to_hit(void);

/* Count updates the walk produces for the given FB, single-threaded.
 * This is the ground truth the GPU fill must reproduce exactly. */
uint64_t verify_count_updates(const fb_t *fb, const qlat_t *L,
                              int logI, uint32_t J,
                              int log_region, uint32_t *per_region);

/* ---- how a run ENDED, which is not the same as its exit status --------- *
 *
 * Three of these leave a usable .part behind and only one is an error, but a
 * job queue has to tell them apart. A finished band is a result; a drained and
 * checkpointed stop is work the SAME host should be handed back; a band whose
 * norms are wider than this build carries is a permanent mismatch that no
 * amount of reissuing the same app version fixes.
 *
 * This program used to report all four as boinc_finish(0), because rc == 0 was
 * the only thing main() knew -- so a work unit that stopped after 100 skipped
 * special-q was credited as a completed band. The --stop-file startup refusal
 * in bench_main.cu already rejected the one case of this it could see locally
 * ("telling a job queue the work succeeded while making no progress,
 * forever"); this is that rule applied to the two paths that escaped it. */
enum bench_outcome {
    BENCH_OUTCOME_OK = 0,       /* band finished; output committed          */
    BENCH_OUTCOME_FAILED,       /* error, usage rejection, or unresumable   */
    BENCH_OUTCOME_STOPPED,      /* signal stop: drained AND checkpointed    */
    BENCH_OUTCOME_UNSUPPORTED,  /* norm wider than this BN_LIMBS carries    */
    BENCH_OUTCOME_DEGRADED      /* ran, but skipped so much it is not work  */
};

/* Process exit status for BENCH_OUTCOME_UNSUPPORTED. Distinct from 1 and 2,
 * which the argument checks use, so an unattended wrapper can tell "this build
 * cannot sieve this job -- get a wider one" from "you typed the wrong flag". */
#define BENCH_EXIT_UNSUPPORTED 3

/* Process exit status when the watchdog gives up on a stalled run and kills
 * it. Distinct from 1 so a work client can tell "this host wedged, reissue
 * elsewhere" from "the band failed"; distinct from 3 so it is not mistaken for
 * a permanent build/job mismatch that reissuing cannot fix.
 *
 * A run that exits this way left its LAST CHECKPOINT INTACT -- the exit is a
 * bare _exit() from the watchdog thread, which cannot corrupt a file it never
 * writes, and resume truncates the .part back to the last whole-q boundary in
 * the normal way. Losing the q in flight is the price of not holding a lease
 * on a card that has stopped answering. */
#define BENCH_EXIT_STALLED 4

/* Process exit status when the band RAN but skipped so many slabs, or lost so
 * many whole special-q, that its yield can no longer be trusted to mean
 * anything. Distinct from 1 (the band failed) because the output that IS here
 * is valid and kept; distinct from 3 because rebuilding wider will not fix it;
 * distinct from 4 because the card was fine.
 *
 * This exists because the per-slab soft-skip is a yield/robustness trade, and
 * one direction of that trade is silent by construction: skipping is designed
 * NOT to fail the task, so a job whose bucket array is too small, or whose
 * mfb/PIPE_K let the large-prime list run past its per-survivor cap, returns
 * a fraction of the relations it should and still exits 0. (Norm overflow is
 * NOT in that set: prepare_q proves the width up front, so a norm too wide
 * for BN_LIMBS skips the whole q and ends at exit 3, and an overflow reaching
 * trial division is a broken invariant and fatal.) On a volunteer's box that is the
 * right call for a one-record shortfall. As a *measurement* it is a trap -- a
 * rate computed from a degraded band looks like a slow card rather than a
 * misconfigured job -- and past some threshold it is not the right call for a
 * work unit either. See PIPE_SLAB_SKIP_MAX / PIPE_LOST_MAX in pipeline.cuh.
 *
 * Like the norm-width cap, reaching this DRAINS AND CHECKPOINTS first: the
 * relations already earned are still written and still valid. Only the exit
 * status says the band is not worth crediting as a whole. */
#define BENCH_EXIT_DEGRADED 5

/* ---- optional BOINC integration -------------------------------------- */

/* These wrappers are no-ops in the normal build.  When HAVE_BOINC is set,
 * bench_boinc_init() configures the BOINC runtime for a GPU application,
 * filename arguments are resolved from BOINC logical names, progress is
 * reported monotonically, and bench_boinc_finish() terminates through the
 * BOINC API. */
int  bench_boinc_init(void);
/* True only when a HAVE_BOINC build is running under a BOINC core client;
 * false for ordinary builds and for a BOINC build launched standalone. */
int  bench_boinc_is_managed(void);
/* The CUDA device the client assigned to this task, from init_data.xml, or -1
 * when there is no BOINC assignment (including every non-BOINC build). */
int  bench_boinc_gpu_device(void);
int  bench_boinc_resolve_path(const char *option, const char *logical_name,
                              const char **resolved_name);
void bench_boinc_fraction_done(double fraction_done);
/* Suspend progress reporting (slab calibration's probe bands): a 1-q probe
 * reporting 1/1 would pin the work unit's bar through the monotonic clamp. */
void bench_boinc_progress_suspend(int on);
/* `status` is the process exit status; `outcome` is what the run actually did,
 * and it is the one that decides how BOINC is told. They are separate because
 * a clean stop exits 0 for the shell -- unattended scripts have always read it
 * that way -- while BOINC must NOT be told the work unit finished. */
int  bench_boinc_finish(enum bench_outcome outcome, int status);

/* ---- cofactor WIDTH, in 32-bit limbs ------------------------------------ *
 *
 * The splitter is templated on the limb count and every job so far has run at
 * 3 limbs on both sides: 96 bits covers an SNFS `mfbr 88` and a C194's
 * `mfba 95` with a bit to spare. A C208 does not fit -- its algebraic mfb runs
 * past 96 -- so the width has to become a per-side choice rather than a
 * constant, and the interesting configuration is 4 limbs on the hard side and
 * 3 on the easy one ("4/3").
 *
 * CF_LMAX is the widest the BUILD contains. It is a compile-time knob and not
 * merely a maximum because instantiating the splitter twice doubles the ptxas
 * work on k_cofac and every ECM variant of it, and because "one narrow
 * executable, one wide executable" is one of the deployment options on the
 * table. `make CF_LMAX=3` reproduces the pre-2026-08-18 binary exactly;
 * the default carries both widths so a single binary can pick per job.
 *
 * The width actually used per side is chosen at run time from mfb (see
 * cf_limbs_for_mfb) and can be forced upward with --cof-limbs0/--cof-limbs,
 * which is what makes a 3-vs-4 comparison on the SAME job possible.
 */
#ifndef CF_LMAX
#define CF_LMAX 4
#endif
#if CF_LMAX != 3 && CF_LMAX != 4
#error "CF_LMAX must be 3 (96-bit cofactors) or 4 (up to 127-bit)"
#endif
#define CF_LMIN 3

/* The widest residual, in bits, that an L-limb width's ARITHMETIC accepts --
 * not always the 32*L bits it stores. mz_mul<4>'s even/odd product needs the
 * modulus below R/2 = 2^127 (cofac.cuh, "THE BOUND"); mz_mul<3> keeps a carry
 * word and takes the full 96. Every fit test and mfb bound goes through this,
 * so the two can never disagree. A macro as well as a function because the
 * device-side fit tests need it as a constant and this header is also C. */
#define CF_WIDTH_BITS(L) ((L) == 4 ? 127u : 32u * (uint32_t)(L))
static inline uint32_t cf_width_bits(int L)
{
    return CF_WIDTH_BITS(L);
}

/* Narrowest width that can hold an mfb-bit residual, or 0 if this build has
 * none. Not `(mfb + 31) / 32` clamped up: below 96 bits there is no narrower
 * instantiation to fall to, so the answer is CF_LMIN and the caller does not
 * get to think it has a 1- or 2-limb path. */
static inline int cf_limbs_for_mfb(uint32_t mfb)
{
    if (mfb <= cf_width_bits(CF_LMIN)) return CF_LMIN;
    if (mfb <= cf_width_bits(CF_LMAX)) return CF_LMAX;
    return 0;
}


/* ---- cofactorisation METHOD, per side ----------------------------------- *
 *
 * AUTO is ECM on every side since 2026-10-21 (RESULTS finding 125). Finding 70
 * had rho winning 2LP by ~1.1x and ECM winning 3LP by 2-4x, so AUTO used to
 * pick per side by large-prime count. Two things moved since: the PTX carry
 * chains in cofac.cuh sped ECM up ~2.7x and rho ~1.8x, and finding 70 had
 * priced 2LP only at lpb 29/30. Swept over lpb 29-35 at the effort below, ECM
 * beats rho at 2LP too, by 1.2x at lpb 29 rising to 3.3x at 35, at the same
 * relations.
 *
 * The per-side machinery stays: --cof-rho still forces rho, the run still
 * prints what each side resolved to, and the ECM parameters below still
 * depend on each side's shape.
 */
#define COF_METHOD_AUTO (-1)   /* ECM on every side (finding 125)  */
#define COF_METHOD_RHO    0    /* --cof-rho:  force rho, both sides */
#define COF_METHOD_ECM    1    /* --cof-ecm:  force ECM, both sides */

/* Large primes this side asks for: ceil(mfb / lpb). */
static inline unsigned cof_parts(unsigned mfb, unsigned lpb)
{
    return lpb ? (mfb + lpb - 1u) / lpb : 0u;
}

/* ECM effort for one side, from the 2026-10-21 sweep (finding 125): 8 curves
 * per round over 4 rounds, B2 = 30*B1, and B1 on a sqrt(2) ladder that climbs
 * one step every two bits of lpb, with a 3LP side one step above a 2LP side of
 * the same lpb (a 3LP side as cof_is_3lp below decides):
 *
 *   lpb    29   30-31  32-33  34-35  36-37  38-39  40-41  42+
 *   2LP   100    140    200    280    400    560    800  1120
 *   3LP   140    200    280    400    560    800   1120  1120
 *
 * Measured on c135, c183 and the NFS@Home I16 at every lpb 29-36: within
 * 0.067% of saturated yield, at 0.66-0.92x the ECM time of the rule it
 * replaced (12 curves; B1 200 to lpb 33, 300 at 34-35, 500 at 36). One ladder
 * step lower, or 6 curves instead of 8, costs 4-16x as many relations. lpb 37
 * shares 36's row as 31, 33 and 35 share theirs (all measured); 38 and up
 * continue the ladder unmeasured -- too high a B1 only costs time. The rounds
 * are the pipeline's default 4; standalone --cofac defaults to 6 and so does a
 * little more. */
#define COF_AUTO_CURVES 8u

/* The abort rule's default (cf_sched_t's abort_after, finding 126): every
 * unresolved record on a 3LP ECM side gets this many rounds, and after that
 * only records that have split once are run again. 2 rather than 3: in
 * finding 126 it was the most relations per second on every job with a 3LP
 * side, for 0.09-0.24% of relations against 3's 0.01-0.04%. */
#define COF_AUTO_ABORT 2

/* Can this side's cofactor need TWO splits -- is it a 3LP side? Both:
 * mfb above 2*lpb (cof_parts >= 3), so a relation can carry three large
 * primes; and mfb above 3*log2(lim), so three primes above the factor-base
 * bound fit at all. ceil(mfb/lpb) alone calls lpb 31 / mfb 64 3LP, but with
 * every prime above lim ~2^27 its cofactors are at most two primes: a 2LP side
 * in all but name, where the abort rule would drop unsplit records that go on
 * to split ~60% of the time. */
static inline int cof_is_3lp(unsigned mfb, unsigned lpb, uint64_t lim)
{
    return cof_parts(mfb, lpb) >= 3u && lim > 1u &&
           3.0 * log2((double)lim) < (double)mfb;
}

static inline uint32_t cof_auto_b1(int three_lp, unsigned lpb)
{
    static const uint32_t ladder[] = { 100u, 140u, 200u, 280u, 400u, 560u, 800u, 1120u };
    unsigned k = lpb <= 29u ? 0u : (lpb - 28u) / 2u;   /* 29:0 30-31:1 ... 36-37:4 */
    if (three_lp) k++;
    if (k > 7u) k = 7u;
    return ladder[k];
}

/* ---- GPU entry points ------------------------------------------------- */

/* Optional telemetry returned by run_pipeline() for in-process calibration
 * probes (--auto). NULL during normal runs, so non-auto behaviour is untouched. */
typedef struct {
    uint64_t nq_done;
    uint64_t nrel;
    uint64_t nslab_skipped;
    uint64_t nq_lost;
    double   complete_wall_ms;  /* acc_wall + cofac_tail (excludes startup) */
    double   acc_wall_ms;       /* wall inside q loop (incl. in-loop flushes) */
    double   cofac_inloop_ms;   /* wall spent in full in-loop cofactor flushes */
    double   cofac_tail_ms;     /* wall spent in final partial flush        */
    double   cofac_dev_ms;      /* device ms (rat + alg + readback)         */
    uint64_t cofac_nseen;       /* total records enqueued across band       */
    uint32_t cofac_tail_n;      /* records drained in the final partial flush */
    double   vram_used_gb;      /* steady-state device memory in use        */
    double   vram_total_gb;
    double   vram_free_gb;
    int      oom;               /* 1 if aborted due to VRAM admission/alloc */
    int      stopped;
    int      degraded;
    int      capped;
} pipe_stats_t;

typedef struct {
    int      logI;          /* 15 for I15e */
    uint32_t J;             /* 16384 for I15e */
    uint32_t slab_j;        /* 0 = auto; otherwise force rows/slab (pipeline) */
    /* --no-slab-calib clears this. Startup slab calibration (slabcal.cuh)
     * times probe bands on the run's own first special-q and forces the plan
     * the card measures fastest. ON by default: the built-in auto target was
     * measured on two large-L2 cards and resolves to one slab everywhere,
     * which Greg's 12-card sweep found costs 3-61% on eight of twelve. */
    int      slab_calib;
    /* Set ONLY by slabcal_probe, on its private copy of the cfg. Marks a
     * throwaway probe band: no summary, no `band end` record. Never set from
     * the command line -- a real band with this on would silently stop
     * reporting. */
    int      calib_pass;
    int      log_region;    /* bucket region = 2^log_region positions */
    int      record_bytes;  /* 2, 4 or 8 */
    int      fill_mode;     /* see FILL_* below */
    int      threads;       /* threads per block */
    int      blocks;        /* 0 = auto (6 per SM) */
    /* Fill gets its OWN grid AND its own block width, because its optimum is
     * nothing like the rest of the pipeline's. Measured on 5070, 4090 and 5090:
     * fill wants MANY NARROW blocks -- 1152 x 32 -- while transform, intersect,
     * TD, resieve and the cofactor kernels are tuned at 256. Sharing --threads
     * meant the fill optimum was unreachable without wrecking five other
     * stages, so it stayed at the 144 x 256 that finding 51 found by sweeping
     * blocks alone at a fixed 256 threads.
     *
     * Both are ABSOLUTE, not per-SM: the 1152-block knee is the same on a
     * 48-SM 5070 and a 170-SM 5090, so SM count is the wrong axis. Past the
     * knee it is flat (<=1.7% to 9216 blocks on two of three cards), so
     * overshooting is cheap and undershooting is not. See RESULTS.md
     * finding 52. */
    int      fill_blocks;   /* 0 = auto (fill_blocks_auto()) */
    /* This card's automatic grid for k_fill_atomic (tuned_card_defaults,
     * --pipeline only; 0 = FILL_BLOCKS_DEFAULT). Kept apart from fill_blocks
     * so 0 there still means "auto" at every launch site: k_fill_l1 has its
     * own default and must not inherit this one. */
    int      fill_blocks_card;
    int      fill_threads;  /* 0 = auto (FILL_THREADS_DEFAULT) */
    /* Item 1's decisive test, benchmark-only: run N independent fill
     * workspaces concurrently on N streams and compare against the same N
     * fills issued back-to-back on one stream, and against a single kernel
     * given N times the blocks. 0/1 = today's single-workspace behaviour.
     * Costs a full bucket array per workspace, so N is memory-bound. */
    int      fill_streams;  /* 0/1 = off; 2..FILL_STREAMS_MAX = concurrency test */
    /* Item 1 in the PIPELINE: sieve the two sides of a slab concurrently on
     * two streams instead of back to back. Where --fill-streams measures the
     * saturation question on N synthetic lockstep workspaces, this is the
     * production form of it -- and the concurrency unit is the SIDE, so it is
     * N=2 and cannot reach the N=4 a 170-SM card wanted (finding 84).
     *
     * It costs a SECOND BUCKET ARRAY: the sides share one today precisely
     * because they run sequentially, so overlapping them is exactly what that
     * sharing forbids. Off by default, and refused with a message rather than
     * silently when the second array does not fit. */
    int      fill_concurrent; /* 0 = sides run back to back (default) */
    /* --fill-rows N: bucketed moduli q < N*I are filled row by row in bands
     * (k_fill_rows) instead of one thread walking all xmax/q of their hits,
     * which is what sets k_fill_atomic's tail (finding 105 follow-up).
     * Output-identical by construction. 0 = off; default 4 at logI <= 15, and
     * at logI 16 the card's call (FILL_ROWS_I16_MIN_SMS: bench_main resolves
     * -1 to FILL_ROWS_CARD, and that to 4 or 0 once the device is known).
     * --fill-row-bands sets the bands per slab;
     * 0 = one per FILL_ROW_RUN rows. */
    int      fill_rows;
    int      fill_row_bands;
    /* --fill-merge (finding 150): on a one-slab plan the row tier and the walk
     * run as ONE launch, k_fill_merged, their blocks interleaved. The walk is
     * bound by L2 requests and the row tier by issue, so they share a card
     * that two launches in turn do not (finding 148). The fill's row tier
     * then reaches q < fill_merge_cut * I; --resieve-rows keeps --fill-rows'
     * cut. Output-identical. Resolved in bench_main: on wherever the row tier
     * is, except under --fill-concurrent; several slabs per q turn it off. */
    int      fill_merge;
    int      fill_merge_cut;    /* 0 = FILL_MERGE_CUT_DEFAULT */
    /* --fill-skip57 (finding 148): fill also drops positions where 5 or 7
     * divides both i and j, which k_intersect_compact's gcd test rejects
     * anyway: ~5.5% of the records and gate probes. Needs --sieve-skip 2.
     * Output-identical. -1 = on for several slabs per q, where fill sits on
     * the sieve chain; on one-slab plans it cost up to 1% of wall. */
    int      fill_skip57;
    /* --resieve-rows: k_resieve_scatter's walk of the same --fill-rows tier
     * goes to k_resieve_rows, banded by row. Same (survivor, prime) pairs. */
    int      resieve_rows;
    /* --fill-gate: side 0's fill stores a record only where side 1 has a
     * survivor within 2^fill_gate_shift positions (CADO's GLAS_FILL_GATE).
     * Output-identical by construction, except that a slab which overflowed
     * ungated may now fit. Serial sides only: default on, off under
     * --fill-concurrent, where an explicit --fill-gate is refused. */
    int      fill_gate;
    int      fill_gate_shift;
    int      fill_gate_shift_default;  /* 1 = card L2 default (2 on >= 48 MB L2) */
    /* --fill-gate-coarse D (PR #13 a63ed082): a second, coarser gate at
     * 2^(fill_gate_shift + D) positions per bit -- the OR of 2^D gate bits --
     * folded per slab and probed BEFORE the gate itself, so only positions
     * under a coarse survivor touch the (L2-missing) fine gate. Exactly the
     * fine gate's records are stored, so output is unchanged. 0 = off.
     * Resolved from the slab plan in fillrules.cuh, not from cfg.slab_j. */
    int      fill_gate_coarse;
    int      fill_gate_coarse_auto;  /* 1 = derived, so re-derivable per plan */
    /* --fill-passes P (PR #13 a63ed082): the slabbed side-0 fill runs in P
     * region bands, one launch each, so only one band's open 128 B append
     * lines are live in L2; the walk resumes from the previous band's
     * position. Same records. 1 = one pass. Resolved per slab plan. */
    int      fill_passes;
    int      fill_passes_auto;       /* 1 = derived, so re-derivable per plan */
    /* The two device facts the fill rules need, carried on cfg so that
     * run_pipeline and slabcal_probe can re-derive them per slab plan without
     * querying the device again (bench_main fills both from cudaDeviceProp
     * and tuned_card_defaults). 0 L2 = no card queried, rules off. */
    size_t   l2_bytes;
    int      fill_gate_shift_card;   /* card default, -1 = none for this card */
    /* --fill-s0-dyn / --no-fill-s0-dyn: on slabbed gated runs, use the
     * dedicated confined 1-wave dynamic side-0 fill kernel (k_fill_s0_dyn) on
     * its own grid instead of k_fill_atomic. -1 until the card and saved
     * tuning are known: then off on sm_86 at logI 16 when k_fill_atomic runs
     * the card's 589824 x 32 grid (tuned_card_defaults; finding 186), on
     * elsewhere. */
    int      fill_s0_dyn;
    int      fill_s0_dyn_default;  /* 1 = fill_s0_dyn came from the card default */
    /* --fill-u2 / --no-fill-u2: on slabbed runs, let free VRAM upgrade side
     * 0's record index to interleaved uint2 {rec, fbi} records (one 8-byte
     * store per hit; the apply then reads records at an 8-byte stride),
     * under k_fill_s0_dyn or k_fill_atomic. Default on; --no-fill-u2 keeps
     * separate record and index arrays (finding 179 sections 7 and 8). */
    int      fill_u2;
    /* --resieve-scan (finding 118): side 0's resieve takes its (survivor,
     * prime) pairs from its own gated bucket records instead of walking its
     * factor base. Side 0's fill also stores each record's factor-base index,
     * and after the intersection a scan copies out the records that landed on
     * two-sided survivors. Output-identical by construction: under the gate
     * those records ARE the walk's pairs. A slab whose index or pair list ran
     * out of room is resieved by the walk instead. Needs the gate: default on
     * with it, off without, and refused explicitly without it.
     * --resieve-scan-cap is the most index slots a region has (0 = all of
     * the bucket region's, finding 132) and --resieve-scan-pairs the pair
     * list's first capacity (0 = PIPE_RS_PAIRS_INIT); both exist to drive the
     * fallback and the growth in tests. */
    int      resieve_scan;
    uint32_t resieve_scan_cap, resieve_scan_pairs;
    /* --norm-gate (findings 140-141): side 0's apply computes the log norm only
     * where side 1 has a survivor; elsewhere the cell starts at 0, as a
     * both-even one does, and the intersection discards it. Reads the gate's
     * bitmap, so it needs the gate: default on with it, off without, and
     * refused explicitly without it. Output-identical by construction. */
    int      norm_gate;
    /* --sparse-apply (row 53, finding 164): side 0's apply runs a row-wide
     * sparse kernel over side 1's survivors (compacted norms, register
     * tiny-prime checks, s_gate-filtered small-sieve/bucket adds, and
     * out-of-line dense fallback for rows exceeding MAX_NS). Needs --norm-gate
     * and a supported launch shape (logI in 12..17, region in 6..logI, 512
     * apply threads): default on for sm_86 (Ampere), sm_89 (Ada), sm_90
     * (Hopper) and sm_120 (Blackwell, tuned_card_defaults), off elsewhere
     * until timed on Turing/A100; refused explicitly without --norm-gate or on an
     * unsupported shape. Output-identical by
     * construction. sparse_apply_default says the value came from the card
     * default, not a flag. sparse_apply_rows: 0 = auto per slab from side 1's
     * per-row survivor mean (<= SPARSE_APPLY_AUTO_2ROW -> 2-row) and side 0's
     * observed 1-row overflow fraction (> SPARSE_APPLY_AUTO_OVF -> dense,
     * re-probing every SPARSE_APPLY_AUTO_REPROBE dense runs or on a
     * >= 20% side-1 density drop), 1 = force 1-row, 2 = force 2-row (1-row on
     * odd-row slabs). */
#define SPARSE_APPLY_LOGI_MIN       12
#define SPARSE_APPLY_LOGI_MAX       17
/* Above this, k_apply_sparse splits each row into 1 << (logI - this) CHUNKS
 * (finding 196), because its columns, its s_sum aliasing and its tiny-prime
 * divide are all 16-bit: a chunk is at most 65536 positions. 2-row blocks stop
 * here for TWO reasons, and the second is the binding one: an UNCHUNKED NROWS 2
 * at logI 17 would need 56544 B of static shared memory, which ptxas caps at
 * 49152 -- but a CHUNKED NROWS 2 fits in 31968 B and is still wrong, because
 * chunking splits a row within the block and Phase 0's (w >= wpr) would then
 * pick the same row's other chunk instead of the next row. k_apply_sparse
 * carries a static_assert for that; do not relax it on the smem figure alone. */
#define SPARSE_APPLY_LOGI_FULLROW   16
#define SPARSE_APPLY_LOG_NHALF(logI) \
    ((logI) > SPARSE_APPLY_LOGI_FULLROW ? (logI) - SPARSE_APPLY_LOGI_FULLROW : 0)
#define SPARSE_APPLY_REGION_MIN      6   /* matches apply_scan_stores<16> */
#define SPARSE_APPLY_AUTO_2ROW    750.0
#define SPARSE_APPLY_AUTO_OVF      0.99
#define SPARSE_APPLY_AUTO_REPROBE   32u
#define SPARSE_APPLY_AUTO_DROP     0.80
#define SPARSE_APPLY_HIST_SLABS     64u
    /* --sym / --no-sym (row 81): share ONE algebraic sieve across an orbit of
     * special-q when the algebraic polynomial is symmetric. sym is what was
     * asked for; sym_have is what poly_symmetry found, which bench_main fills
     * and the pipeline reports. See sym.c.
     *
     * RELATION-CHANGING: it changes which (a,b) the band samples -- a follower
     * is given the leader's basis MAPPED, so its i window differs from the one
     * qlat_build would have reduced for it, by one column -- so a run with it
     * ON is NOT byte-identical to one with it off. On a non-symmetric
     * polynomial sym_have is 0, nothing is shared, and the two are one run. */
    int      sym;
    unsigned sym_have;
    /* --sym-no-reuse: THE CONTROL FOR --sym. The band still detects the
     * symmetry, still groups each q's roots into orbits, and still hands every
     * follower the leader's MAPPED basis -- it simply never reads the leader's
     * sieve back, so every q is sieved in full. That makes it the one
     * configuration differing from --sym in the FOLLOWER PATH AND NOTHING
     * ELSE, so the two must emit byte-identical relations. */
    int      sym_reuse;
    int      sparse_apply;
    int      sparse_apply_default;
    int      sparse_apply_rows;
    /* --row-cap (default; --no-row-cap): each bucket region holds its row
     * class's share of the capacity, by the positions --sieve-skip keeps in
     * its row (slab.h, bklay_t; finding 132). Output-identical. */
    int      row_cap;
    /* --q-pipeline: the next unit of sieving is issued on its own stream
     * after this one's intersection -- the next slab of a slabbed q, or the
     * next q -- so it runs under this one's trial division, cofactorisation
     * and host work. Needs a second copy of the per-entry transform output
     * (plat, rowrt) and, slabbed, a third walk-cursor buffer; run_pipeline_impl
     * stays single-queued, and says so, when that does not fit in free VRAM.
     * Output-identical by construction. Default on (bench_main resolves -1);
     * off under --fill-concurrent and --qspan. */
    int      q_pipeline;
    /* --q-prep: where --q-pipeline prepares the next special-q -- before this
     * q's last join (JOIN), during its trial division (TD), or TD only when
     * the sieve has already finished by then and there is no wait to hide
     * the work in (AUTO). Output-identical; finding 121. */
    int      q_prep;        /* PIPE_QPREP_* */
    /* --fill-ahead: under --q-pipeline, one slab per q, the next q's
     * transforms and side-1 fill run as soon as it is prepared, on their own
     * stream into a second bucket array, under this q's sieve and TD.
     * Output-identical; finding 123. Default on wherever --q-pipeline is
     * (bench_main resolves -1). */
    int      fill_ahead;
    /* --slab-fill-ahead: under --q-pipeline on a plan of several slabs per
     * q, each slab's side-1 fill after the q's first runs beside the previous
     * slab's side-1 apply, on a stream of the device's greatest priority,
     * into a second bucket array and a fourth side-1 walk-cursor buffer
     * (STATUS row 50, findings 158-160). Output-identical. -1 = this card's
     * default, resolved by bench_main once the device is known: on only on
     * the architecture where it won, sm_120 (the RTX 5070 -7.2% at I16,
     * finding 160; the 5060 -4.44%, STATUS row 44; tuned_card_defaults),
     * under --q-pipeline and with no row tier, whose kernels it does not
     * confine; off elsewhere.
     * slab_fill_default says the value came from that default, not a flag.
     * slab_fill_blocks is its grid, 0 = SLAB_FILL_BLOCKS_DEFAULT scaled by
     * the SM count: confined, because the full fill grid takes every block
     * slot the apply frees and the apply stops (findings 148, 158). */
    int      slab_fill_ahead;
    int      slab_fill_default;
    int      slab_fill_blocks;
    /* Saved tuning (tuned.h): slab_fill_saved says slab_fill_ahead and its
     * grid came from the file, so run_pipeline_impl's on/off line can say
     * so; tuned_nslab is the applied entry's slabs per q (0 = no entry
     * applied), for run_pipeline's check against the real plan. */
    int      slab_fill_saved;
    int      tuned_nslab;
    /* --td-ahead: under --q-pipeline, TD's record pass and k_cof_enqueue are
     * queued ahead of its counter readback, on a count the device gates as
     * the host would. Output-identical; finding 135. Default on wherever
     * --q-pipeline is (bench_main resolves -1); --no-td-ahead falls back to
     * the host's count without giving up the rest of the pipeline. */
    int      td_ahead;
    /* --qspan: bracket each special-q's GPU work with two events and report
     * the span, splitting `unaccounted` into host-with-no-GPU-work versus
     * idle-between-stages. Diagnostic; STATUS item 19 step 2. */
    int      qspan;         /* 0 = off */
    int      reps;          /* timing repetitions */
    int      verify;        /* run CPU cross-check */
    /* ---- Path 2 ---- */
    int      stage;         /* STAGE_* below */
    int      cell_bits;     /* 16 = safe (doc default), 8 = unsafe, for cost   */
    int      norm_mode;     /* NORM_* below (-1 until resolved in bench_main)  */
    int      norm_mode_default; /* 1 = resolved by default (interp under --pipeline when shape fits, else horner) */
    int      apply_atomic;  /* 1 = smem atomicAdd, 0 = racy plain += (probe)   */
    int      apply_threads; /* 0 = auto (APPLY_THREADS_DEFAULT), max APPLY_THREADS_MAX */
    /* A/B switch for the candidate recording pass: 1 restores the old
     * thread-per-candidate k_td launch. Kept because the acceptance test for
     * the warp kernel is byte-identical relations against this path, and that
     * comparison is worth being able to make in one binary. */
    int      td_record_scalar;
    int      small_sieve;   /* 1 = line-sieve p < bkthresh into the region      */
    int      tiny_fold;     /* 1 = moduli 2^k <= 32 folded into apply's init     */
    int      tiny_table;    /* 1 = moduli 3, 5, 7, 9 from per-region tables      */
    uint32_t ss_block_cut;  /* small-sieve tier cuts (ss_block_cut()); 0 = the  */
    uint32_t ss_warp_cut;   /* defaults                                         */
    uint32_t ss_warp_cut_card; /* this card's default warp cut (tuned_card_defaults,
                                * --pipeline only); 0 = SS_WARP_CUT_DEFAULT  */
    int      side;          /* 1 = algebraic (special-q side), 0 = rational     */
    double   allowance;     /* bits of cofactor tolerated (lambda*lpb)         */
    double   scale;         /* las byte scale for this side; 1.0 = raw bits    */
    const char *dump;       /* write the region in las byte convention here     */
    int32_t  probe_i;            /* gate 5: read back this cell after apply  */
    uint32_t probe_j;            /* 0xFFFFFFFF = no probe                    */
    const char *cadofb;     /* fbgen/CADO text factor base (has powers)        */
    const char *survbits;   /* write a 1-bit-per-position survivor bitmap here  */
    int      not_both_even; /* apply las's not_both_even filter (see k_apply)   */
    /* Stop spending sieve work on positions gcd(i,j) != 1 already rules out
     * (k_intersect_compact drops them whatever else happens). 0 = off,
     * 1 = both-even positions get no fill record, no norm and no small-prime
     * hits, 2 (the default) = also no fill record where 3 | i and 3 | j.
     * Output-identical by construction as long as no bucket overflows -- a
     * slab that overflows (and is skipped) at level 0 can fit at level 2,
     * since level 2 writes a third fewer records. Pipeline only; passed to
     * k_apply as its own argument, which ORs it into not_both_even.
     * RESULTS finding 100. */
    int      sieve_skip;
    const char *other_bits; /* the OTHER side's bitmap; enables device intersect */
    const char *emit;       /* write the compacted survivor list here           */
    int      td;            /* run exact norms + trial division on survivors    */
    int      ab_resieve;    /* re-run the settled layout A/B resieve experiment  */
    int      resieve_sweep; /* sweep resieve unroll depth and summary granularity */
    /* ---- both-sides pipeline: side 1 uses scale/allowance/lpb/mfb/lim ---- */
    int      pipeline;      /* run both sides in one process                    */
    /* Which side carries the special-q. 1 (algebraic) for a GNFS job, which is
     * every job this was built against; 0 (rational) for an SNFS job whose
     * rational side is the hard one -- there the algebraic coefficients are
     * tiny and the rational norms carry the difficulty, so the q belongs on
     * the rational side and mfbr is the one asking for 3LP.
     *
     * This is NOT the same thing as `side` above, which selects which single
     * side the benchmark harness measures. The pipeline runs both. */
    int      sq_side;       /* side carrying the special-q  [1 = algebraic]     */
    int      verbose_q;     /* print a line per special-q rather than a summary */
    const char *qlist;      /* file of `q rho` pairs; one special-q per line     */
    uint64_t qmin, qmax;    /* --qrange: generated prime band; qmax=0 is open   */
    int      cofactor;      /* split the cofactors inline, cross-q queue        */
    int      cof_rounds;    /* rho requeue rounds                               */
    uint32_t cof_budget;    /* rho iterations in the first round                */
    int      cof_budget_set;/* --cof-budget was given (it applies to rho only)  */
    /* Records per cofactor launch. 0 = AUTO: size it from the device and the
     * measured stage time, never below one record per thread. A positive value
     * pins it and disables the steering; any value at or above the batch is one
     * launch, which measures the same as not chunking at all.
     *
     * Splits a round across several launches so no single one runs long enough
     * for the host's GPU watchdog to kill it (cudaErrorLaunchTimeout on
     * Windows, "unspecified launch failure" on AMD) on a slow device. Every
     * record's split is independent and untouched, so this cannot change any
     * result -- see cf_sched_t's `chunk` in cofac.cuh for why no other axis has
     * that property, and cof_chunk_floor for the measurements behind the
     * floor. */
    uint32_t cof_chunk;
    uint64_t target_rels;   /* stop the band once this many relations exist     */
    /* TRI-STATE, not a boolean: COF_METHOD_AUTO (-1) is the default and
     * resolves to ECM on both sides (it was per side by LP count until
     * finding 125), so `if (cfg->cof_ecm)` happens to agree with it today --
     * do not rely on that. Read cof_meth0/cof_meth1 instead; this field is
     * only the user's override. */
    int      cof_ecm;       /* COF_METHOD_AUTO / _RHO / _ECM                    */
    /* ECM plan PER SIDE, [0] = side 0 (rational), [1] = side 1 (finding 126:
     * a 2LP side next to a 3LP one needs about half the 3LP side's B1). */
    uint32_t ecm_b1[2];     /* ECM stage-1 bound                                */
    uint32_t ecm_b2[2];     /* ECM stage-2 bound (0 disables stage 2)            */
    uint32_t ecm_curves;    /* ECM curves attempted per round, both sides       */
    /* The abort rule (cf_sched_t's abort_after): after this many rounds a 3LP
     * ECM side reruns only records that have split once. 0 = off. cof_abort
     * is the setting, cof_abort_side[] what each side resolved to (0 on a 2LP
     * or rho side, where it does not apply). */
    int      cof_abort, cof_abort_set, cof_abort_side[2];
    /* --cof-async: flush the cofactor queue from a host thread while the q
     * loop sieves on. Identical output -- flushes stay serialised. _set
     * distinguishes the default from an explicit flag, because the second
     * set of queue buffers can fail to allocate and the two want opposite
     * answers: a default degrades to the inline flush, an explicitly
     * requested flag refuses rather than quietly running serial. */
    int      cof_async, cof_async_set;
    uint32_t nq_max;        /* stop after this many q (0 = all)                 */
    int      td_verify;     /* run the factors x cofactor == norm reconstruction */
    double   scale0, allowance0;
    uint32_t lim0, lpb0, mfb0;
    /* Cofactor width per side, in 32-bit limbs; 0 = derive from mfb. Forcing
     * it upward is how a 3-limb and a 4-limb run are compared on the SAME job
     * -- otherwise the only jobs that exercise 4 limbs are the ones no 3-limb
     * run can be measured against. See CF_LMAX above. */
    int      cof_limbs0, cof_limbs;
    /* Mixed-width 3/4-limb ECM per side (row 69): enabled automatically when
     * width 4 is derived from mfb > 96 and the side runs ECM; disabled when
     * --cof-limbs0/--cof-limbs explicitly forces uniform 4-limb width. */
    int      cof_mixed[2];
    /* Resolved cofactorisation method per side, 0 = rho, 1 = ECM. Filled in by
     * resolve_and_check_cofactor_config from cof_ecm above; see COF_METHOD_AUTO. */
    int      cof_meth0, cof_meth1;
    /* "The user asked for this", as distinct from "it is still zero". Needed
     * because 0 is already MEANINGFUL for these: --ecm-b2 0 is the documented
     * way to DISABLE stage 2, and --ecm-curves 0 must stay an error. Deriving
     * a default from "is it zero" silently overrode both. */
    int      ecm_b1_set[2], ecm_b2_set[2], ecm_curves_set;
    const char *relations;  /* complete relations, needing no cofactorisation   */
    const char *candidates; /* the cofactorisation batch                        */
    uint32_t lim;           /* factor-base bound for this side (rlim / alim)    */
    uint32_t lpb;           /* large-prime bound, in bits                       */
    uint32_t mfb;           /* max cofactor bits carried into cofactorisation   */
    const char *cofgate;    /* CADO cofactor file to gate trial division against */
    const char *emit_cof;   /* write (a, b, cofactor) for every survivor here    */
    /* ---- checkpoint / resume / clean stop; see ckpt.h and STATUS.md 12a ---- */
    /* The factor-base convention, carried here purely so the resume
     * fingerprint can see it: dropping --maxbits under-divides every norm for
     * the rest of a run, which startup refuses outright but a resume could
     * not otherwise detect. */
    int      fb_maxbits;
    int      resume;        /* continue an existing NAME.part from its sidecar  */
    int      restart;       /* --restart: discard that .part instead of resuming */
    const char *stopfile;   /* --stop-file: stop cleanly once this path exists  */
    /* ---- run log; see runlog.h and STATUS.md 12b ---- */
    const char *logpath;    /* --log: timestamped run record, appended         */
    double   log_every_s;   /* --log-every: seconds between records [300]      */
    /* Loaded from the sidecar when resume is set. The scale/allowance the band
     * was originally derived with travel in cfg.scale/scale0/allowance*, which
     * bench_main.cu overwrites from the checkpoint before deriving its own --
     * re-deriving them from a later q would move the survivor gate mid-run. */
    uint64_t resume_q, resume_rho;
    unsigned long long resume_rel_bytes, resume_cand_bytes;
    unsigned long long resume_nrel, resume_nq;
    /* The band's ORIGINAL --qrange lower bound, before resume overwrote
     * cfg.qmin with the checkpoint's next_q. Kept because the progress
     * estimator needs the whole band's span to report a resumed run's
     * position in it, and nothing else did. 0 = this band never resumed, so
     * cfg.qmin is already the original. */
    uint64_t resume_qmin;
    /* Optional output telemetry for in-process calibration probes (--auto). */
    pipe_stats_t *probe_stats;
} bench_cfg_t;

/* The small sieve's tier cuts on the modulus m (bench_kernels.cu, "Three
 * tiers"; RESULTS finding 145): the whole block walks m < the block cut, a
 * warp per entry m < the warp cut, a thread per entry the rest. Set by
 * --ss-block-cut / --ss-warp-cut. They change which tier walks an entry and
 * no output, so they are not in the resume fingerprint. The device code never
 * sees a cut, only the tier counts ss_tiers derives from it, so the limits
 * are the packing's: the block tier packs c0 and the step (< 2m) in 8 bits,
 * the warp tier in 16, and --tiny-fold's moduli (<= SS_FOLD_MAX, 32) and
 * --tiny-table's (<= 9) must sit in the block tier. The defaults were measured
 * on an RTX 5070, which is why they are flags; Ada's pipeline runs take a warp
 * cut of 1024 instead (ss_warp_cut_card, tuned_card_defaults in tuned.h). */
#define SS_BLOCK_CUT_DEFAULT  36u
#define SS_WARP_CUT_DEFAULT  256u
#define SS_BLOCK_CUT_MIN      33u
#define SS_BLOCK_CUT_MAX     128u
#define SS_WARP_CUT_MAX    32768u
static inline uint32_t ss_block_cut(const bench_cfg_t *cfg)
{
    return cfg->ss_block_cut ? cfg->ss_block_cut : SS_BLOCK_CUT_DEFAULT;
}
static inline uint32_t ss_warp_cut(const bench_cfg_t *cfg)
{
    return cfg->ss_warp_cut ? cfg->ss_warp_cut
         : cfg->ss_warp_cut_card ? cfg->ss_warp_cut_card : SS_WARP_CUT_DEFAULT;
}

#define FILL_ATOMIC   0     /* (a) direct global atomicAdd per record   */
#define FILL_TWOLEVEL 1     /* (c) smem-staged, flush full cache lines  */

/* Fill's grid -- both numbers ABSOLUTE, NOT scaled by SM count.
 *
 * 1152 x 32 is the knee on all three cards swept (5070, 4090, 5090), which is
 * the useful part: one geometry, not a per-card constant. Past 1152 blocks it
 * is FLAT -- 9216 blocks buys a further 1.7% on the 4090, 0.04% on the 5090
 * and 3.8% on the 5070 (whose own run-to-run spread is ~3%). Below it the cost
 * is steep: 288 blocks is 15-38% worse. Overshooting is nearly free,
 * undershooting is not, so this sits at the knee rather than below it.
 *
 * NOTE THE SIGN AGAINST FINDING 51, which recorded the 4090 DEGRADING 38% from
 * 144 to 768 blocks and called it an Ada-specific penalty. Both are real and
 * they are not in conflict: that sweep held threads at 256, this one at 32. At
 * 256 the 4090 gets worse with more blocks; at 32 it gets better. The
 * architecture-specific block response in finding 51 -- Ada degrading,
 * Blackwell flat -- was itself an artifact of the fixed 256, and dissolves at
 * 32 where all three cards behave alike.
 *
 * Against the previous 144 x 256 default: 7.5% (5070), 8.8% (4090), 16.7%
 * (5090) off fill.
 *
 * WHY 32 THREADS, AND WHY A SEPARATE FLAG. Sweeping blocks at a fixed 256
 * threads -- which is all finding 51 did -- found a 144-block minimum and read
 * it as a hard saturation point. That was an artifact of never varying the
 * block WIDTH. Width is NOT a free parameter: at a constant 576 blocks the
 * 5090 measures 2.716 / 2.711 / 3.147 / 4.289 ms at 64 / 128 / 256 / 512
 * threads, so 256 is 16% off the optimum and 512 is 58% off. Between 64 and
 * 128 it flattens (2.716 vs 2.711), which is the only band measured in which
 * thread count is uncritical. NOTE 64, not 32: 576 x 32 was never run, so
 * flatness is established down to 64 and ASSUMED below it. The 1152-block row
 * shows the two axes interact strongly, so do not extrapolate -- if you need
 * 32-thread behaviour at some other block count, measure it.
 *
 * At the SHIPPED 1152 blocks the gap is wider still: the 5090 measures 2.633 ms
 * at 32 threads against 3.239 at 256, a 23% penalty. The width cost grows with
 * block count rather than washing out, and 1152 x 256 (3.239) is even worse
 * than 576 x 256 (3.147) -- at 256 threads more blocks still hurts, which is
 * the finding-51 behaviour, while at 32 threads more blocks helps.
 *
 * That 23% is what --fill-threads buys, and it is why raising
 * FILL_BLOCKS_DEFAULT alone would not do: --threads also drives transform,
 * intersect, TD, resieve and the cofactor kernels, all tuned at 256, so fill's
 * optimum is unreachable without moving theirs. Measured, not inferred -- the
 * 1152 x 256 cell was run specifically to test whether the flag earns its
 * keep.
 *
 * It is a work-granularity result -- fine chunks balance the tail -- and it
 * does NOT support the L2 mechanisms: capacity was already dead (finding 51),
 * write-combining decay was that finding's surviving candidate, and one
 * geometry fitting cards with 48, 72 and 96 MB of L2 argues against both.
 *
 * The paragraphs above were measured at logI 14, J 8192, 8192 buckets, 77.4M
 * records, on k_fill_atomic, and warned that "the optimum plausibly moves with
 * bucket and record count, which is not yet measured". It does, and it has now
 * been measured: see the next block.
 *
 * RETUNED 2026-08-25 (finding 76), 1152 -> 4608, on the PRODUCTION shape --
 * c194 I16/J32768, 32768 buckets, 4 slabs, RTX 5070 idle, n=4 paired:
 *
 *   blocks   1152     2304     4608     9216    18432
 *   fill    108.34   101.84    99.01    99.85   101.87  ms/q
 *            (+-1.02)                                    -8.6% at the minimum
 *
 * A bracketed interior minimum; sieve -3.9% and wall -5.7%, with the 4608 and
 * 1152 wall arms NOT overlapping (400.67 worst against 402.91 best). Relations
 * byte-identical at every point.
 *
 * THE THREAD AXIS DID NOT MOVE -- 32 is still right, and for a reason worth
 * keeping. Occupancy is NOT the lever here. k_fill_atomic is L2-bound (ncu:
 * L2 68.7%, DRAM 24.7%, SM 9.4%, IPC 0.22 of 4, 101 warp-cycles per issued
 * instruction), and its 32-thread blocks cap theoretical occupancy at 50% via
 * Block Limit SM = 24 -- one warp per block, 24 blocks per SM. Raising block
 * width to reach 100% occupancy makes it SLOWER: at a fixed 73728 threads,
 * 32/64/128/256 threads measure 101.84 / 106.70 / 105.67 / 107.30 ms. More
 * resident warps put more concurrent traffic on the constrained resource. The
 * 50% ceiling is benign; do not "fix" it.
 *
 * CONFIRMED IN-BAND 2026-09-02 (finding 85). The retune above swept --nq 10;
 * the same sweep at --nq 200, arms interleaved, n=3, gives the SAME RANKING:
 *
 *   blocks   2304     4608     9216    18432
 *   fill    102.34    99.87   102.20   103.49  ms/q, in-band
 *
 * NOTE the 1152 arm was NOT re-run in-band -- its 8.6% deficit above stands on
 * the --nq 10 sweep alone. Only the RANKING reproduces. Against the in-band
 * table here the 4608-vs-9216 gap is 2.28%; against September's own --nq 10
 * sweep (103.233 / 100.535 / 102.277 / 103.653, in RESULTS finding 85, not
 * repeated here) it is 1.70% where August measured 0.84% at an identical
 * protocol -- so the margin doubled run-to-run while the ordering held.
 * Rankings are robust; margins are not, which is why STATUS item 2 will not
 * let a tuner act on one.
 *
 * Arms non-overlapping (4608's worst rep 100.104 against 9216's best 102.032).
 * --nq 10 is a real band -- ten distinct q, each freshly transformed and
 * filled once -- so this default was never measured in the repeat-fill regime
 * that broke the deleted autotuner.
 *
 * KNOWN LIMIT OF THIS RETUNE. 1152 was validated on three cards (5070, 4090,
 * 5090); 4608 is measured on a 5070 only, and only on c194. The c147 shapes
 * are nearly flat across an 8x block range but do not agree on direction:
 * unslabbed prefers MORE blocks (-2.9% at 9216, still improving), slabbed
 * prefers 1152 (+0.8% at 4608, small but ~2.7 sigma). c183/I15e, unslabbed,
 * prefers 9216 by 2.4% in-band and puts 4608 at the BOTTOM of four arms
 * (finding 85: last outright at --nq 10; in-band tied with 18432 for last,
 * 26.438 against 26.443, inside a 1.46-3.35% spread) -- consistent in
 * direction with c147-unslabbed. No mechanism explains why two
 * geometries over the same factor base disagree, so no formula is offered.
 * This is a better default for the I16 production class, not a universal
 * optimum -- which is the argument for the startup autotuner in STATUS item 2,
 * not against it. Do NOT swap in 9216: it wins c183/I15e and loses c194/I16 by
 * 2.3%, which just moves the loss onto the production class.
 *
 * Applies to k_fill_atomic, the shipping path, and to nothing else by default.
 * k_fill_l1 takes an explicit --fill-blocks but defaults to FILL_L1_BLOCKS
 * (never swept, different write pattern). k_fill_segmented is a different
 * algorithm in the experimental section and stays on the per-SM grid; pushing
 * an unmeasured constant onto it would be inventing a number. k_fill_l2 is
 * data-driven (one block per super-bucket) and has no grid to tune. */
#define FILL_BLOCKS_DEFAULT     4608
#define FILL_THREADS_DEFAULT    32
#define FILL_GATE_SHIFT_DEFAULT 3
/* Dedicated gated slabbed side-0 fill kernel (k_fill_s0_dyn): 128-thread
 * blocks, 8 blocks/SM on >= 1536-thread SMs (4 on Turing) so 512 threads/SM +
 * 24K regs + 100 KB SMEM remain free for concurrent TD (k_resieve_scatter_coarse
 * et al.), UNROLL=4 predicated __ldcg gate loads, Granlund-Montgomery 3/5/7
 * skip, and dynamic warp work-stealing in FILL_S0_CHUNK-warp chunks. */
#define FILL_S0_THREADS      128
#define FILL_S0_CHUNK        4u
/* k_fill_atomic's grid: --fill-blocks, else this card's default (sm_86 and
 * sm_89 at logI 16 under --pipeline take 589824: tuned_card_defaults in
 * tuned.h, STATUS row 44), else FILL_BLOCKS_DEFAULT. */
static inline int fill_blocks_auto(const bench_cfg_t *cfg)
{
    return cfg->fill_blocks ? cfg->fill_blocks
         : cfg->fill_blocks_card ? cfg->fill_blocks_card : FILL_BLOCKS_DEFAULT;
}
/* --slab-fill-ahead's grid, x FILL_THREADS_DEFAULT (the ahead fill launches
 * that many threads whatever --fill-threads says: no other shape was timed,
 * and wider blocks would undo the confinement). The fill is released at
 * one slab's side-1 apply and needed at the next one's, about a slab later;
 * from 384 blocks up it finishes with time to spare, and the wall follows the
 * apply's total, which grows with the fill's share of each SM (65 ms/q at 384,
 * 67 at 512, 70 at 768, 78 at 1536). At 256 the fill runs out the slab. So the
 * rule is the narrowest grid whose fill still finishes inside a slab: 512 on
 * the 5070's 48 SMs, 1.2-1.9 ms/q ahead of the probe's 768 in every round,
 * 640 level (finding 160, the I16 NFS@Home job). That is a count of slots per
 * SM, so the default is SLAB_FILL_BLOCKS_DEFAULT per SLAB_FILL_DEFAULT_SMS
 * SMs, scaled by the card's count (at 1536 the option lost to off). Since
 * 2026-11-24 the pair is the RTX 5060's best, 384 on its 30 SMs (12.8 per SM;
 * 256 lost most of the gain, 512 a third of it), which gives 614 on the 5070's
 * 48: level with 512 there on the NFS@Home job at J 16384, as 640 was at
 * J 32768 (work/sfagrid-20261124/, STATUS row 44). On the 5080's 84 SMs the
 * rule's 1075 was best or level: 768 and 1024 within 0.2%, 512 1.9% slower
 * (2026-11-26, work/tune5080-20261126/). On by default on every sm_120 card
 * (tuned_card_defaults); bench/tune.sh times the grid on others. */
#define SLAB_FILL_BLOCKS_DEFAULT 384
#define SLAB_FILL_DEFAULT_SMS    30
/* --fill-merge: the row tier's cut, and threads per block. 8 beat 4 and 16 on
 * C135, C143, C148 and C183; 64 and 128 threads were level and 32 lost, the
 * row tier needing warps the walk does not (findings 148, 150; sm_120 only).
 * --fill-threads overrides the block. The walk keeps its threads,
 * --fill-blocks x --fill-threads (auto 32), either way: the merged grid has
 * fewer, wider blocks of them, so --fill-merge on and off compare one launch
 * against two and nothing else. */
#define FILL_MERGE_CUT_DEFAULT 8
#define FILL_MERGE_THREADS     128
/* --fill-rows auto bands: rows per band. ~ the visits of an average
 * k_fill_atomic thread, so a row-tier warp is no longer than the rest. */
#define FILL_ROW_RUN         256
/* Row-tier root sentinel (k_transform's rt_out): g > 1, so no plat_t walk;
 * k_fill_rows and k_resieve_rows skip the entry exactly as the FK kernels do. */
#define ROWRT_NONE           0xFFFFFFFFu
/* --resieve-rows is on by default at logI <= this (finding 107). */
#define RESIEVE_ROWS_LOGI_MAX   13
/* --fill-rows at logI 16 is the CARD's call and not logI's, so bench_main
 * parks cfg.fill_rows at FILL_ROWS_CARD through the argument defaults and
 * settles it at the device query, where the card is first known.
 *
 * The tail the row tier removes is one thread's walk of xmax/I dependent
 * steps -- the same time on any card -- while the bulk of the fill finishes
 * sooner the more SMs there are. So the tier pays at logI 16 on a wide card
 * and not on a narrow one: -15% fill, -8.7% band on a 128-SM RTX 4090
 * (2,1147+, 420 q, byte-identical; 2 / 4 / 8 / 16 rows measured 142.2 / 139.5
 * / 140.5 / 143.2 ms/q), and -16.4% wall / -29.1% fill on a 132-SM H200.
 *
 * 100, RAISED FROM 64 ON 2026-12-22, and still a guess. 64 was interpolated
 * between those wide cards and finding 107's 48-SM anchor, "neutral to +1-3%
 * fill" at c194 I16. THAT ANCHOR NO LONGER REPRODUCES. Replayed on a 48-SM
 * RTX 5070 against current HEAD, same job, bench's own geometry, three
 * interleaved rounds:
 *
 *                     wall ms/q    fill ms/q
 *   c194 logI 15        -5.24%      -19.20%     <- finding 107 said -5.5%
 *   c194 logI 16       +17.30%     +165.77%     <- finding 107 said +1-3%
 *
 * The logI 15 arm reproduces finding 107 almost exactly, so the replay is
 * sound and it is the I16 datapoint specifically that has moved -- two months
 * of fill work (findings 129, 131, 145, 171) made the walk the tier replaces
 * much cheaper, so the tier now loses to it by far more on a narrow card.
 * nfs +19.5%, snfs301 +23.2% and AS276 +18.3% wall agree. --fill-merge is not
 * the cause: with it off the cost is the same (+19.37% vs +19.23% on nfs).
 *
 * So the measured interval is not [-1%, -9%] across 48..128 SMs but
 * [+17%, -9%], and a linear reading of it crosses zero near 100 rather than
 * 64 -- hence this value. The mechanism is not linear in SMs and 100 is no
 * better measured than 64 was; what has changed is the direction of the
 * error. The cost of setting this too LOW is now known to be about a fifth
 * of throughput (a 4080 at 76 SMs or a 5080 at 84 would have been switched
 * on by 64), while setting it too HIGH only forfeits a gain. Until a card
 * between 84 and 128 SMs is timed, prefer the side that cannot lose.
 *
 * tune.sh's R0/R4 arms measure this on whatever card it runs on; a 5080 (84
 * SMs) is the next datapoint. The wide-card anchors above are from 2026-12-01
 * and have NOT been replayed against current HEAD, so they may have moved
 * too -- in which case this threshold moves again.
 *
 * An SM count rather than a tuned_card_defaults row, which is where this
 * build's other card-dependent defaults live: the two measured cards differ
 * in architecture AND in width, and the mechanism above is the width one.
 * Keying it on compute capability would record the measurement as a fact
 * about sm_89 against sm_120, which it is not.
 *
 * Overridable, like the tree's other measured-not-derived constants: a
 * threshold whose own comment calls it a guess has to be movable from a -D
 * for the sweep that moves it, and a bare #define would silently WIN against
 * that -D rather than being overridden by it. */
#ifndef FILL_ROWS_I16_MIN_SMS
#define FILL_ROWS_I16_MIN_SMS   100
#endif
#define FILL_ROWS_CARD          (-2)
#define BENCH_STR_(x) #x
#define BENCH_STR(x)  BENCH_STR_(x)
/* Concurrency test only (item 1). Each workspace is a full bucket array, so
 * the practical ceiling is memory, not this constant -- 2 and 4 fit a 12 GB
 * card at the I15e/I16 geometries, 8 does not. */
#define FILL_STREAMS_MAX     8
/* A startup fill-block autotuner was built and REMOVED on 2026-09-01. The fill
 * grid stays a constant per run: FILL_BLOCKS_DEFAULT, or whatever
 * --fill-blocks says, fixed for the whole band. What was learned -- why a
 * repeated-fill ladder cannot predict band performance, the calibrated
 * stability and margin guards it needed, and the in-band design that would
 * work -- is in STATUS.md item 2. Read that before rebuilding it: the failure
 * was in the measurement regime, not in the code.
 *
 * Diagnosis pinned 2026-09-02 (finding 85): it is the REPEAT-FILL structure,
 * not the sample count. On the same job and geometry the ladder got wrong, a
 * 10-q band picks the in-band winner, and 15 of 16 interleaved reps rank the
 * axis correctly on their own. Interleave the candidates and 10 q each is
 * enough. */
/* k_apply's block size. APPLY_THREADS_MAX is NOT a taste limit: it is the first
 * argument of k_apply's __launch_bounds__, which is a hard ceiling -- a launch
 * with more threads per block fails outright. Keep these three in step with the
 * annotation in bench_kernels.cu; the validator in bench_main.cu enforces the
 * max at parse time so the failure is a message rather than a launch error. */
#define APPLY_THREADS_DEFAULT 512
#define APPLY_THREADS_MAX     512

/* k_cofac's block-size ceiling. Same rule as APPLY_THREADS_MAX: it is the first
 * argument of k_cofac's and k_cofac_ecm's __launch_bounds__(256, 2) in
 * cofac.cuh (and sizes both kernels' shared stage-2 table), and a launch
 * with more threads per block fails outright (measured: --threads 512 died with
 * "invalid argument" at the first cofactor flush). Unlike apply there is no
 * separate flag -- k_cofac launches at --threads -- so cf_run_rounds and
 * cof_chunk_floor CLAMP to this rather than refusing a wider --threads, which
 * every other kernel may still use. Keep in step with the annotation
 * (finding 97). */
#define COFAC_THREADS_MAX     256

/* k_td_record_warp's block size. Must be a multiple of 32 -- the kernel maps
 * one warp to one candidate -- and is a compile-time constant because the grid
 * is derived from it and from `nacc` at each launch, so there is nothing for a
 * user flag to choose that the candidate count does not already fix.
 *
 * 256 is a MEASURED interior minimum, not a guess: 128 / 256 / 512 threads
 * measure 1.220 / 1.047 / 1.240 ms on c194 at the 4-slab operating point
 * (RESULTS finding 77). Both neighbours lose by ~17%. Below 256 the 16 KB
 * TD_TILE staging is shared across too few candidates.
 *
 * The occupancy half of that explanation is ARCH-LOCAL and does not generalise
 * across the fat binary. Measured with -Xptxas -v: **sm_120 68 registers /
 * 32 B stack, sm_86 60 registers / 64 B stack** (k_td<1,1,1> is 62 regs /
 * 256 B there). At 68 x 512 = 34,816 only one block fits sm_120's register
 * file; at 60 x 512 = 30,720 two blocks fit sm_86's 65,536. So "512 loses
 * because occupancy drops to one block" holds on this card and NOT on the
 * sm_80/86/89/90 gencode targets, where 512 may well be fine. The 256 default
 * is kept because it was measured, not because the mechanism is universal --
 * re-measure before assuming it transfers (STATUS item 2). */
#ifndef TD_RECORD_THREADS
#define TD_RECORD_THREADS 256
#endif

/* k_fill_l1's grid, frozen at what it has always run. See the launch site. */
#define FILL_L1_BLOCKS 144

/* A practical ceiling for user-selected grids. The device kernels use 64-bit
 * grid indices and strides, so this is no longer an arithmetic requirement;
 * it rejects accidental billion-block launches and keeps every accepted value
 * comfortably inside the launch range of the supported devices. */
#define BENCH_BLOCKS_MAX (1 << 20)

/* Keep the widening operation available to CPU-only correctness gates too.
 * Casting either operand after the multiplication would be too late: the
 * 32-bit product may already have wrapped to zero. */
#if defined(__CUDACC__)
static __host__ __device__ __forceinline__ uint64_t
bench_grid_product_u64(uint32_t a, uint32_t b)
#else
static inline uint64_t bench_grid_product_u64(uint32_t a, uint32_t b)
#endif
{
    return (uint64_t)a * (uint64_t)b;
}

#if defined(__CUDACC__)
/* CUDA's grid dimensions are 32-bit, but their product need not fit in 32
 * bits. Keep the cast BEFORE multiplication in one shared helper so a future
 * grid-stride kernel cannot reintroduce a zero or wrapped stride. */
static __device__ __forceinline__ uint64_t bench_grid_thread_x(void)
{
    return bench_grid_product_u64(blockIdx.x, blockDim.x) + threadIdx.x;
}

static __device__ __forceinline__ uint64_t bench_grid_stride_x(void)
{
    return bench_grid_product_u64(gridDim.x, blockDim.x);
}
#endif

#define STAGE_FILL    0
#define STAGE_BOTH    1
#define STAGE_APPLY   2     /* fill still runs; only apply is reported */

#define PIPE_QPREP_JOIN 0   /* --q-prep: see bench_cfg_t.q_prep */
#define PIPE_QPREP_AUTO 1
#define PIPE_QPREP_TD   2

#define NORM_CONST    0     /* flat initial value -- isolates apply cost */
#define NORM_HORNER   1     /* real per-position log2|F(a,b)| in fp32    */
#define NORM_INTERP   2     /* guarded 128-cell quadratic (side 1, approx; row 57) */

/* Guard thresholds for --norm interp (row 57, finding 167): fall back to exact
 * Horner on any 128-cell span with a sign change, cancellation flag, curvature
 * |a| > NORM_INTERP_CURV_TOL, slope |b| > NORM_INTERP_SLOPE_TOL, or midpoint
 * too close to [0, CINIT]. Measured over 17.7B cells (nfs, snfs301, de222):
 * 99.976-99.987% exact, max|d| = 1, 0 cells with |d| >= 2, 0/136,276 relation
 * diffs. */
#define NORM_INTERP_CURV_TOL   0.25f
#define NORM_INTERP_SLOPE_TOL  4.0f

/* Whether a 16-bit k_apply launch shape fits NORM_INTERP's 128-cell warp
 * layout (one row per region, each warp covering a whole multiple of 64 words
 * = 128 cells up to 15 spans = 31 knots fitting in one 32-lane warp). Shared
 * by bench_main (refusal), pipeline.cuh, and bench_kernels.cu so none can
 * disagree. */
#ifdef __CUDACC__
static __host__ __device__ __forceinline__
#else
static inline
#endif
int norm_interp_shape_ok(int logI, int log_region, uint32_t nth)
{
    if (log_region < 7 || log_region > logI) return 0;
    if (nth < 32u || (nth & 31u) != 0u) return 0;
    const uint32_t nword = 1u << (log_region - 1);
    const uint32_t nwarps = nth >> 5;
    const uint32_t w_per_warp = nword / nwarps;
    return nwarps * w_per_warp == nword &&
           (w_per_warp & 63u) == 0u &&
           w_per_warp >= 64u && w_per_warp <= 960u;
}

/* Runs transform -> plattice -> fill -> apply and prints a timing breakdown.
 * Returns 0 on success. */
/* One special-q of the band: the prime and a root of f mod it. las prints the
 * pair; the oracle captures carry it in their `# q = (q, rho, side)` headers. */
/* sym_map is 0 for the member that is actually sieved and the symmetry
 * carrying its basis to this one otherwise; sym_leader_rho names that member,
 * so a follower's basis can be rebuilt from nothing but this struct. Both are
 * 0 / SYM_NO_ROOT on a non-symmetric poly and on every leader (sym.c). */
typedef struct {
    uint64_t q, rho;
    uint64_t sym_leader_rho;
    unsigned sym_map;
} qsel_t;

/* Group an explicit --qlist into orbits IN PLACE, at the SOURCE. Grouping in a
 * layer above the source desynchronises a checkpoint resume from the band it
 * is meant to reproduce: the band emits orbit order while a resume wind walks
 * plain root order, which silently drops and duplicates selections inside every
 * multi-root q (Greg's 42d7a52 found this the hard way). */
int sym_group_qlist(unsigned have, qsel_t *list, uint32_t n);

/* Validate and canonicalise one special-q selection before it is allowed to
 * build a q-lattice. Success reduces rho modulo q. The root is checked against
 * f on side 1 and against G = Y1*x + Y0 on side 0, using the exact decimal
 * coefficients rather than their double approximations. */
typedef enum {
    QSEL_VALID = 0,
    QSEL_ERR_Q_RANGE,
    QSEL_ERR_Q_COMPOSITE,
    QSEL_ERR_SIDE,
    QSEL_ERR_POLY,
    QSEL_ERR_NOT_ROOT
} qsel_validate_result_t;

qsel_validate_result_t qsel_validate(qsel_t *sel, const poly_t *P, int side);

/* Streaming special-q generator.  The factor base and special-q stream are
 * deliberately independent: lim bounds the ideals used to sieve and trial
 * divide, while this enumerates prime q and computes roots of the selected
 * side's polynomial on demand.  qmax == 0 means the uint32 representation
 * limit; nqmax == 0 means no count limit. */
typedef struct sqgen sqgen_t;
sqgen_t *sqgen_create(const poly_t *P, int side, uint64_t qmin, uint64_t qmax,
                      uint32_t nqmax);
/* 1 writes the next (q,rho), 0 means exhausted, -1 means failure. */
int sqgen_next(sqgen_t *G, qsel_t *out);

/* Put the generator itself in orbit order, so the band and every checkpoint
 * resume walk the SAME stream. REFUSES once the generator has emitted anything:
 * a generator carrying two orders in its own history is the identical defect
 * one layer down from the one that made grouping-above-the-source unsound. */
int sqgen_set_symmetry(sqgen_t *G, unsigned have);
void sqgen_free(sqgen_t *G);

/* Both sides in one process, over a band of special-q: sieve, intersect,
 * trial-divide and classify each side against the shared two-sided bitmap,
 * then join. This is the path that becomes the siever; run_bench stays the
 * measurement harness. */
/* run_pipeline's return values, which map onto `enum bench_outcome` above.
 * NOT to be confused with PIPE_Q_SKIP in pipeline.cuh: that is one special-q's
 * third outcome, these describe the whole band. Negative still means failure,
 * so every `< 0` test in the pipeline stays correct. */
enum {
    PIPE_RC_OK          =  0,  /* band finished; output committed          */
    PIPE_RC_FAIL        = -1,  /* error, or a stop with nothing resumable  */
    PIPE_RC_STOPPED     =  2,  /* signal/stop file: drained + checkpointed */
    /* NOT an independent 3: bench_main.cu maps this straight onto the exit
     * status, and two constants that must stay equal will not. */
    PIPE_RC_UNSUPPORTED = BENCH_EXIT_UNSUPPORTED,
    /* Same reasoning, same rule: not an independent 5. */
    PIPE_RC_DEGRADED    = BENCH_EXIT_DEGRADED
};

int run_pipeline(const fb_t *fb1, const fb_t *fbs1,
                 const fb_t *fb0, const fb_t *fbs0,
                 const qsel_t *qlist, uint32_t nq, sqgen_t *qgen,
                 const poly_t *P, const bench_cfg_t *cfg);

/* Cofactorise a batch written by --candidates and emit the relations it
 * yields. A separate entry point on purpose: the emitted corpus is a far
 * better test of the splitter than one special-q would be. */
/* Verify an emitted relation file against the polynomial: every recorded factor
 * divides its norm exactly, both norms rebuild to 1, every prime within its lpb.
 * Gates what the cofactoriser EMITTED, which the pre-split gate cannot see. */
int check_relations(const char *path, const poly_t *poly, uint32_t lpb0,
                    uint32_t lpb1);

/* The same gate over the first and last `n` relations only, for resume: a
 * multi-gigabyte .part cannot be rescanned at every restart. Proves the
 * polynomial and nothing else -- the checkpoint fingerprint covers the sieve
 * parameters, which a valid-looking line cannot. Returns bad lines, or -1. */
/* `limit` bounds the sample to the checkpointed prefix, since a torn final line
 * past it is normal after a crash and is about to be truncated away; 0 checks
 * nothing, as none of the file is kept. */
int check_relations_sample(const char *path, const poly_t *poly, uint32_t lpb0,
                           uint32_t lpb1, uint32_t n, unsigned long long limit,
                           uint32_t *checked);

int run_cofac(const char *path, const char *out, uint32_t lim0, uint32_t lpb0,
              uint32_t lim1, uint32_t lpb1, int rounds, uint32_t budget,
              int blocks, int threads, int meth0, int meth1,
              const uint32_t ecm_b1[2], const uint32_t ecm_b2[2],
              uint32_t ecm_curves, const int abort_after[2], int limbs0,
              int limbs1, const int mixed[2], uint32_t chunk);

int run_bench(const fb_t *fb, const fb_t *small, const qlat_t *L,
              const poly_t *P, const bench_cfg_t *cfg);

/* Replay one region's bucket records on the CPU into a 16-bit cell array.
 * This is the ground truth for the apply kernel, including the norm init and
 * the threshold test. Returns the number of survivors found. */
uint32_t verify_apply_region(const uint32_t *records, uint32_t nrec,
                             const norm_t *N, int logI, int log_region,
                             uint32_t region, int norm_mode,
                             uint32_t Cinit, uint32_t tconst,
                             const uint32_t *sp, const uint32_t *srt,
                             const uint32_t *sg, const uint16_t *slp,
                             uint32_t nsmall, uint16_t *cells_out);

/* Gate the root transform against its definition (a == r*b mod p), which the
 * walk check and the GPU/CPU cross-check both structurally cannot see. */
int verify_transform(const qlat_t *L, int ncheck);

/* The same set-equality gate driven by a real factor base: checks every entry
 * with q <= maxq against the definition. Returns entries checked, or -1. */
int verify_fb_transform(const fb_t *fb, const qlat_t *L, uint32_t maxq);
/* pl_transform_fast == pl_transform_enc exactly; returns comparisons or -1 */
int verify_transform_fast(const fb_t *fb, const qlat_t *L, uint64_t *nfast);

/* Does factor-base entry (q, r_enc) hit position (i,j)? Straight from the
 * definition -- no lattice algebra. Ground truth for the gates and for
 * `fbtest --trace`. */
int hits_def_pub(uint32_t q, uint32_t r_enc, const qlat_t *L,
                 int32_t i, int32_t j);

/* Row 75: per-slab-index auto selector for --sparse-apply (auto mode).
 * Tracks side 1's per-row survivor mean (for the 2-row check and density-drop
 * re-probe) and side 0's observed 1-row overflow fraction (for the 1-row vs
 * dense decision). Independent per slab so an overflowing early slab (small j)
 * switches to dense without forcing later slabs off 1-row sparse. */
typedef struct {
    double   s1_mean[SPARSE_APPLY_HIST_SLABS];
    double   dense_s1_mean[SPARSE_APPLY_HIST_SLABS];
    uint32_t dense_age[SPARSE_APPLY_HIST_SLABS];
    uint8_t  prefer_dense[SPARSE_APPLY_HIST_SLABS];
} sp_auto_hist_t;

static inline void sp_auto_hist_init(sp_auto_hist_t *h)
{
    uint32_t i;
    for (i = 0; i < SPARSE_APPLY_HIST_SLABS; i++) {
        h->s1_mean[i] = -1.0;
        h->dense_s1_mean[i] = 0.0;
        h->dense_age[i] = 0u;
        h->prefer_dense[i] = 0u;
    }
}

static inline void sp_auto_hist_record_s1(sp_auto_hist_t *h, uint32_t sl,
                                          uint32_t nsurv, uint32_t rows)
{
    uint32_t idx;
    if (!rows) return;
    idx = sl < SPARSE_APPLY_HIST_SLABS ? sl : SPARSE_APPLY_HIST_SLABS - 1u;
    h->s1_mean[idx] = (double)nsurv / (double)rows;
}

/* nblocks is the number of sparse BLOCKS launched, which above logI 16 is
 * rows << SPARSE_APPLY_LOG_NHALF -- ovf_blocks counts overflowing CHUNKS, so a
 * row-count denominator would inflate the fraction by that factor and flip the
 * auto rule to dense at a true fraction of ~0.5 against its 0.99 threshold.
 * That loses the gain silently: relations stay correct, the run just slows. */
static inline void sp_auto_hist_record_s0(sp_auto_hist_t *h, uint32_t sl,
                                          int mode, uint32_t ovf_blocks,
                                          uint32_t nblocks)
{
    uint32_t idx;
    if (!nblocks || mode < 0) return;
    idx = sl < SPARSE_APPLY_HIST_SLABS ? sl : SPARSE_APPLY_HIST_SLABS - 1u;
    if (mode == 1) {
        const double ovf_frac = (double)ovf_blocks / (double)nblocks;
        if (ovf_frac > SPARSE_APPLY_AUTO_OVF) {
            h->prefer_dense[idx] = 1u;
            h->dense_s1_mean[idx] = h->s1_mean[idx] > 0.0 ? h->s1_mean[idx] : 0.0;
            h->dense_age[idx] = 0u;
        } else {
            h->prefer_dense[idx] = 0u;
            h->dense_s1_mean[idx] = 0.0;
            h->dense_age[idx] = 0u;
        }
    } else if (mode == 0) {
        if (h->prefer_dense[idx]) h->dense_age[idx]++;
    } else if (mode == 2) {
        h->prefer_dense[idx] = 0u;
        h->dense_s1_mean[idx] = 0.0;
        h->dense_age[idx] = 0u;
    }
}

static inline int sp_auto_hist_choose(const sp_auto_hist_t *h, uint32_t sl,
                                      uint32_t rows)
{
    const uint32_t idx = sl < SPARSE_APPLY_HIST_SLABS
        ? sl : SPARSE_APPLY_HIST_SLABS - 1u;
    /* First pass over slab sl > 0 under --q-pipeline: inherit slab sl - 1
     * (smaller j, >= density) conservatively for the 2-row check only. Do not
     * inherit prefer_dense so each slab probes 1-row on its own overflow. */
    double s1m = h->s1_mean[idx];
    if (s1m < 0.0 && idx > 0u) s1m = h->s1_mean[idx - 1u];
    if (s1m < 0.0) return 1; /* cold start: 1-row, safe everywhere */
    if (s1m <= SPARSE_APPLY_AUTO_2ROW && (rows & 1u) == 0u) return 2;
    if (h->prefer_dense[idx]) {
        if (h->dense_age[idx] >= SPARSE_APPLY_AUTO_REPROBE)
            return 1; /* periodic re-probe */
        if (h->s1_mean[idx] >= 0.0 && h->dense_s1_mean[idx] > 0.0 &&
            h->s1_mean[idx] <= h->dense_s1_mean[idx] * SPARSE_APPLY_AUTO_DROP)
            return 1; /* density dropped >= 20% since switching to dense */
        return 0;
    }
    return 1;
}

#ifdef __cplusplus
}
#endif
#endif
