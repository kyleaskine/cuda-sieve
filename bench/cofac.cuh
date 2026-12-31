/* Cofactorisation: split the residual norms into large primes, on device.
 *
 * This is the stage that stands between a survivor list and a relation count.
 * At the parity q trial division alone yields 7 relations of las's 37; the
 * other 30 are inside the cofactors, and over a 67-q band the split is 556 of
 * 3,162 -- 83% of the yield is here.
 *
 * WHAT THE WORK ACTUALLY IS, measured from 1,958,036 emitted candidates rather
 * than assumed from the mfb settings (see prototype.md):
 *
 *   rational  (lpb 31, mfb 60): 1,007,630 splits, ALL 53-60 bits, ALL 2LP.
 *                               Both factors in (2^26, 2^31].
 *   algebraic (lpb 32, mfb 92): 1,949,125 splits, bimodal --
 *                               2.6% at 55-64 bits (2LP),
 *                               97.4% at 81-92 bits (3LP, ~30-bit factors).
 *                               Nothing at 65-80 bits: that is COF_REJECT_GAP.
 *
 * So this is not a general-purpose cofactorizer. It is a few narrow shapes,
 * and both the arithmetic WIDTH and the METHOD are sized to them PER SIDE,
 * chosen on the host from that side's mfb and lpb (2026-08-18/19):
 *
 *     width   3 limbs (96 bits) up to mfb 96, 4 to mfb 127 above  -- CF_LMAX
 *     method  rho at 2LP, ECM at 3LP                           -- cof_meth[]
 *
 * Both rules are in bench.h, both are printed by every run, and both exist
 * because a real job is one shape on one side and another on the other: AS276
 * is 2LP/3-limb rational and 3LP/4-limb algebraic. A per-JOB choice of either
 * is wrong on one side of nearly every job.
 *
 * The rational side was 2 limbs while the special-q always sat on the
 * algebraic side. An SNFS job whose hard side is the rational one (mfbr 88)
 * needs the width there instead. Measured cost of widening it, c183 band of 66
 * special-q, identical parameters, output byte-identical (same md5):
 *
 *     rational queue    2.15 -> 3.94 ms/q   (+83%)
 *     wall clock        172.65 -> 173.75    (+0.64%)
 *
 * So the stage itself nearly doubles and it still does not matter, because the
 * rational queue is ~1% of a special-q. That is the trade being made -- not
 * "the cost is nil", but "the cost is 0.6% of wall to stop assuming which side
 * is hard". A per-side dispatch would buy that 0.6% back at the price of a
 * second instantiation to keep in step, which is what task #15 removed.
 * (Per-side dispatch did return on 2026-08-18, but to WIDEN the hard side
 * rather than narrow the easy one -- the argument above only ever said that
 * narrowing side 0 was not worth it.)
 *
 * WHY POLLARD-BRENT RHO AND NOT ECM. **PARTLY SUPERSEDED 2026-08-19 -- see
 * RESULTS finding 70. With BOTH methods swept from below to saturated yield,
 * tuned ECM is ~2x cheaper than rho on the c183 and ~2.7x on AS276, and the
 * discriminant is the large-prime count: at 2LP rho still wins narrowly, at
 * 3LP ECM wins 2-4x. Output is byte-identical either way. The
 * reasoning below is still a correct account of rho's SHAPE -- its cost really
 * is data-dependent and ECM's really is not -- but the conclusion drawn from
 * it was wrong, because the comparison that supported it ran ECM at B1=1000
 * (~4x above optimal for this job's ~30-bit factors) and rho at a budget below
 * full yield. Both errors favoured rho. The bounded-budget/requeue structure
 * described below is method-agnostic and is what ECM uses too.**
 *
 * The original argument, kept because the requeue design rests on it: ECM's appeal on a GPU is that its cost is
 * data-independent, which rho's emphatically is not -- rho's iteration count is
 * geometric, and a warp runs at its slowest lane. The answer here is not to
 * abandon rho but to BOUND it: every lane gets the same iteration budget per
 * launch, and whatever has not split is requeued for another launch with a
 * different polynomial constant. Divergence inside a launch is then bounded by
 * the budget rather than by the tail of a geometric distribution, and the tail
 * becomes a scheduling question -- which is what the "reseed, requeue,
 * escalate" note in prototype.md was about. A fixed cap that DROPS work would
 * be wrong: rho is Monte Carlo, so a cofactor that resists one constant is not
 * a cofactor that cannot be split.
 *
 * PRIMALITY IS MOSTLY FREE HERE, and that is worth stating because it removes
 * most of the sprp2 calls a general cofactorizer would make. Trial division
 * already removed every factor below `lim`, so any part below lim^2 is prime
 * BY SIZE -- no test. On this job lim^2 is 2^54 on the algebraic side, so the
 * only parts that need a real primality test are those of 55 bits or more,
 * i.e. the middle of a 3LP split.
 */
#ifndef CUDA_SIEVE_COFAC_CUH
#define CUDA_SIEVE_COFAC_CUH

#include "watchdog.h"
#include <stdint.h>
#include <errno.h>          /* strtoull ERANGE in the relation gate */
#include <new>              /* the relation writer: std::nothrow */
#include <thread>
#include <mutex>
#include <condition_variable>
#ifndef _WIN32
#include <signal.h>         /* the writer starts with every signal blocked */
#include <pthread.h>
#endif
/* Directly, not by luck of translation-unit ordering: this header calls
 * bench_mul_u64_wide, bench_u128_take32, bench_seek_end and friends, and it
 * compiled only because bench_kernels.cu happens to include platform.h first.
 * Any new .cu that includes this one would fail on MSVC without it. */
#include "platform.h"

#define CF_OK         0   /* fully split, every prime within lpb */
#define CF_DEAD       1   /* a prime factor exceeds 2^lpb: never a relation */
#define CF_INCOMPLETE 2   /* out of rho budget: requeue, do not drop */
#define CF_OVERFLOW   3   /* more parts than the caller made room for */

#define CF_MAXFAC 4       /* ceil(mfb/lpb) is at most 3 on EITHER side -- 3LP
                           * is 88/31 on the rational side of an SNFS job and
                           * 92/32 on the algebraic side of a GNFS one -- so 4
                           * leaves one slot of headroom and an unexpected
                           * shape is reported (CF_OVERFLOW) rather than
                           * silently truncated. The split's stack (mz_split,
                           * k_cofac_ecm) peaks at 3 for a 3-way split, which
                           * their `sp + 2 > CF_MAXFAC` guard admits exactly. Raising this to allow 4LP
                           * means revisiting that guard, not just this line.
                           *
                           * NOTE this is a count of PARTS, not of limbs, and
                           * it is unchanged by the 4-limb work below: a 4-limb
                           * cofactor is still split into at most 3 large
                           * primes (128/34 = 3.8, and no job asks for 4LP).
                           * The two knobs are independent -- CF_LMAX widens
                           * the residual, CF_MAXFAC counts what comes out. */

/* The cofactor WIDTH machinery -- CF_LMAX, CF_LMIN and cf_limbs_for_mfb --
 * lives in bench.h, because bench_main.cu has to refuse an out-of-range mfb
 * and resolve --cof-limbs without pulling in a header full of device code.
 * Everything that USES the width is here; only the three names are there. */

/* The L-limb Montgomery arithmetic -- mz<L>, the generic templates, and the
 * PTX products and add/sub for L = 3 and 4 -- lives in cofac_arith.cuh, so
 * that mulcheck.cu can test exactly the code k_cofac runs without the rest of
 * this header. */
#include "cofac_arith.cuh"

/* Binary GCD. Both arguments are destroyed. n is odd, which removes half the
 * usual bookkeeping: the common power of two is always 1. */
template <int L> CF_FN void mz_gcd(mz<L> *g, mz<L> a, mz<L> b)
{
    if (mz_is_zero<L>(&a)) { *g = b; return; }
    while ((a.v[0] & 1u) == 0u) mz_rshift1<L>(&a);
    for (;;) {
        while ((b.v[0] & 1u) == 0u) mz_rshift1<L>(&b);
        if (mz_cmp<L>(&a, &b) > 0) { mz<L> t = a; a = b; b = t; }
        mz_sub_fast<L>(&b, &a);                  /* b >= a, so no borrow */
        if (mz_is_zero<L>(&b)) { *g = a; return; }
    }
}

/* Montgomery modular division: res = (num / den) * R mod n given Montgomery
 * inputs num_mont = num*R and den_mont = den*R mod n, for odd n.
 *
 * Reducing den_mont by 1*R^{-1} gives plain u = den mod n, and running the
 * binary extended GCD with x1 = num_mont, x2 = 0 maintains
 *     u * num_mont == x1 * den (mod n)   and   v * num_mont == x2 * den (mod n).
 * When u == v == 1, x1 == num_mont * den^{-1} == (num / den) * R mod n directly,
 * with no post-multiply or power-of-2 correction.
 *
 * Returns 0 on success (*res set), 1 on a nontrivial factor (*g_out set), or
 * -1 on a degenerate gcd == n. Flat loop (no nested while) keeps warp
 * divergence low; CF_NOINLINE keeps one copy per L out of k_cofac's register
 * and icache budget. */
template <int L>
CF_NOINLINE int mz_div_mod_mont(mz<L> *res, mz<L> *g_out,
                                const mz<L> *num_mont, const mz<L> *den_mont,
                                const mz<L> *n, uint32_t n0inv)
{
    mz<L> plain1, u, v, x1, x2;
    #pragma unroll
    for (int i = 0; i < L; i++) { plain1.v[i] = 0; x2.v[i] = 0; }
    plain1.v[0] = 1u;
    mz_mul<L>(&u, den_mont, &plain1, n, n0inv);
    if (mz_is_zero<L>(&u)) { *g_out = *n; return -1; }
    v = *n;
    x1 = *num_mont;
    for (;;) {
        if ((u.v[0] & 1u) == 0u) {
            mz_rshift1<L>(&u);
            mz_half_mod<L>(&x1, n);
        } else if ((v.v[0] & 1u) == 0u) {
            mz_rshift1<L>(&v);
            mz_half_mod<L>(&x2, n);
        } else {
            const int cmp = mz_cmp<L>(&u, &v);
            if (cmp == 0) {
                if (mz_is_one<L>(&u)) { *res = x1; return 0; }
                *g_out = u;
                return (mz_cmp<L>(&u, n) == 0) ? -1 : 1;
            }
            if (cmp > 0) {
                mz_sub_fast<L>(&u, &v);
                mz_rshift1<L>(&u);
                mz_sub_mod<L>(&x1, &x2, n);
                mz_half_mod<L>(&x1, n);
            } else {
                mz_sub_fast<L>(&v, &u);
                mz_rshift1<L>(&v);
                mz_sub_mod<L>(&x2, &x1, n);
                mz_half_mod<L>(&x2, n);
            }
        }
    }
}

/* q = n / d, EXACT. Hensel: d is odd, so d has an inverse mod 2^(32L), and for
 * an exact quotient the low 32L bits of n * d^-1 are the whole answer. This is
 * the only division in the stage, and it is a few multiplies. */
template <int L> CF_FN void mz_divexact(mz<L> *q, const mz<L> *n, const mz<L> *d)
{
    mz<L> inv, t;
    uint32_t i0 = d->v[0];
    uint32_t x = i0;
    for (int k = 0; k < 5; k++) x *= 2u - i0 * x;   /* d^-1 mod 2^32 */
    #pragma unroll
    for (int i = 0; i < L; i++) inv.v[i] = 0;
    inv.v[0] = x;
    /* lift to 2^(32L): inv <- inv * (2 - d*inv), low L limbs only */
    for (int step = 1; step < L; step <<= 1) {
        mz<L> p;
        #pragma unroll
        for (int i = 0; i < L; i++) p.v[i] = 0;
        #pragma unroll
        for (int i = 0; i < L; i++) {           /* p = d*inv mod 2^(32L) */
            uint64_t C = 0;
            #pragma unroll
            for (int j = 0; i + j < L; j++) {
                uint64_t s = (uint64_t)d->v[j] * inv.v[i] + p.v[i + j] + C;
                p.v[i + j] = (uint32_t)s;
                C = s >> 32;
            }
        }
        {   /* p = 2 - p, mod 2^(32L) */
            uint64_t borrow = 0;
            mz<L> two;
            #pragma unroll
            for (int i = 0; i < L; i++) two.v[i] = 0;
            two.v[0] = 2u;
            #pragma unroll
            for (int i = 0; i < L; i++) {
                uint64_t s = (uint64_t)two.v[i] - p.v[i] - borrow;
                p.v[i] = (uint32_t)s;
                borrow = (s >> 32) & 1u;
            }
        }
        #pragma unroll
        for (int i = 0; i < L; i++) t.v[i] = 0;
        #pragma unroll
        for (int i = 0; i < L; i++) {           /* t = inv*p mod 2^(32L) */
            uint64_t C = 0;
            #pragma unroll
            for (int j = 0; i + j < L; j++) {
                uint64_t s = (uint64_t)inv.v[j] * p.v[i] + t.v[i + j] + C;
                t.v[i + j] = (uint32_t)s;
                C = s >> 32;
            }
        }
        inv = t;
    }
    #pragma unroll
    for (int i = 0; i < L; i++) q->v[i] = 0;
    #pragma unroll
    for (int i = 0; i < L; i++) {               /* q = n*inv mod 2^(32L) */
        uint64_t C = 0;
        #pragma unroll
        for (int j = 0; i + j < L; j++) {
            uint64_t s = (uint64_t)n->v[j] * inv.v[i] + q->v[i + j] + C;
            q->v[i + j] = (uint32_t)s;
            C = s >> 32;
        }
    }
}

/* Strong probable prime test, base 2, entirely in the Montgomery domain.
 * Same argument as prp.cuh: a composite called prime loses a relation at a rate
 * around 2^-40, it never emits one with a composite ideal. */
template <int L> CF_FN int mz_sprp2(const mz<L> *n)
{
    mz<L> one, nm1, x, d;
    uint32_t n0inv = mz_n0inv(n->v[0]);
    const int nbits = mz_bits<L>(n);
    int r = 0, dbits;

    const int topw = (nbits - 1) >> 5;
    const uint32_t topb = 1u << ((nbits - 1) & 31);
    #pragma unroll
    for (int i = 0; i < L; i++) one.v[i] = (i == topw) ? topb : 0u;
    for (int i = nbits - 1; i < 32 * L; i++) mz_dbl_mod<L>(&one, n); /* R mod n */

    nm1 = *n; { mz<L> t = one; mz_sub_fast<L>(&nm1, &t); }

    d = *n; d.v[0] -= 1u;
    while ((d.v[0] & 1u) == 0u) { mz_rshift1<L>(&d); r++; }
    dbits = mz_bits<L>(&d);

    x = one; mz_dbl_mod<L>(&x, n);
    for (int i = dbits - 2; i >= 0; i--) {
        mz<L> t;
        mz_mul<L>(&t, &x, &x, n, n0inv); x = t;
        if ((d.v[i >> 5] >> (i & 31)) & 1u) mz_dbl_mod<L>(&x, n);
    }
    if (mz_cmp<L>(&x, &one) == 0 || mz_cmp<L>(&x, &nm1) == 0) return 1;
    for (int i = 1; i < r; i++) {
        mz<L> t;
        mz_mul<L>(&t, &x, &x, n, n0inv); x = t;
        if (mz_cmp<L>(&x, &nm1) == 0) return 1;
    }
    return 0;
}

/* ---- Pollard-Brent rho, with a hard iteration budget ------------------- *
 *
 * The whole loop runs in the Montgomery domain and never leaves it. f(y) =
 * y^2 + c maps Montgomery representatives to Montgomery representatives, and
 * the accumulated product carries a power of R that gcd cannot see: gcd(qR^k,
 * n) = gcd(q, n) because n is odd and R is a power of two. So there is no
 * conversion in or out anywhere in the hot loop.
 *
 * `budget` bounds the iteration count so a warp's cost is bounded by the
 * budget rather than by its unluckiest lane. Returning 0 means "not yet",
 * never "cannot".
 */
#define CF_BATCH 128       /* modmuls between gcds; the gcd is ~L*192 ops, so
                            * batching it under the modmuls keeps it off the
                            * critical path without delaying detection much */

/* `acc` accumulates iterations actually consumed, for the instrumentation that
 * asks where rho's time goes (dead records vs splitting ones). The re-walk in
 * the `found` tail is not counted: it is at most CF_BATCH steps against a
 * budget of tens of thousands. */
template <int L>
CF_FN int mz_rho(mz<L> *fac, const mz<L> *n, uint32_t c0, uint32_t budget,
                 uint64_t *acc)
{
    const uint32_t n0inv = mz_n0inv(n->v[0]);
    mz<L> one, y, x, ys, q, g, c;
    uint32_t steps = 0, r = 1;

    #pragma unroll
    for (int i = 0; i < L; i++) one.v[i] = 0;
    one.v[0] = 1;
    for (int i = 0; i < 32 * L; i++) mz_dbl_mod<L>(&one, n);   /* R mod n */

    c = one;
    for (uint32_t k = 1; k < c0; k++) mz_add_mod<L>(&c, &one, n);  /* c0 * R */
    y = one; mz_add_mod<L>(&y, &one, n);                            /* 2 * R */
    q = one;
    x = y; ys = y;

    for (;;) {
        uint32_t k = 0;
        x = y;
        for (uint32_t i = 0; i < r; i++) {
            mz<L> t;
            mz_mul<L>(&t, &y, &y, n, n0inv);
            mz_add_mod<L>(&t, &c, n);
            y = t;
        }
        steps += r;
        while (k < r) {
            uint32_t lim = r - k; if (lim > CF_BATCH) lim = CF_BATCH;
            ys = y;
            for (uint32_t i = 0; i < lim; i++) {
                mz<L> t, d;
                mz_mul<L>(&t, &y, &y, n, n0inv);
                mz_add_mod<L>(&t, &c, n);
                y = t;
                d = x; mz_sub_mod<L>(&d, &y, n);
                if (mz_is_zero<L>(&d)) { d = one; }   /* cycle closed on x */
                mz_mul<L>(&t, &q, &d, n, n0inv);
                q = t;
            }
            k += lim; steps += lim;
            mz_gcd<L>(&g, q, *n);
            if (!mz_is_one<L>(&g)) goto found;
            if (steps >= budget) { *acc += steps; return 0; }
        }
        r <<= 1;
        if (steps >= budget) { *acc += steps; return 0; }
    }

found:
    if (mz_cmp<L>(&g, n) == 0) {
        /* the batch swallowed the factor: re-walk it one step at a time */
        y = ys;
        for (uint32_t i = 0; i < CF_BATCH; i++) {
            mz<L> t, d;
            mz_mul<L>(&t, &y, &y, n, n0inv);
            mz_add_mod<L>(&t, &c, n);
            y = t;
            d = x; mz_sub_mod<L>(&d, &y, n);
            if (mz_is_zero<L>(&d)) { *acc += steps; return 0; }  /* degenerate */
            mz_gcd<L>(&g, d, *n);
            if (!mz_is_one<L>(&g)) break;
        }
        if (mz_is_one<L>(&g) || mz_cmp<L>(&g, n) == 0) { *acc += steps; return 0; }
    }
    *fac = g;
    *acc += steps;
    return 1;
}

/* ---- ECM, stages 1 and 2 ------------------------------------------------ *
 *
 * Montgomery curves By^2 = x^3 + Ax^2 + x in XZ coordinates, which is the form
 * whose differential addition needs no y and no inversion.
 *
 * Three algorithmic improvements (row 58, finding 168):
 *   (a) Affine curve constant a24 = (v-u)^3*(3u+v) / (16 u^3 v) mod n, computed
 *       once per curve by flat-loop binary extended GCD (mz_div_mod_mont, ~179
 *       mz_mul equivalents at L=4). Cuts x_dbl from 6 to 5 mz_muls (~600 muls
 *       saved per curve at B1=400); a non-invertible denominator immediately
 *       yields a factor of n.
 *   (b) Host-precomputed PRAC Lucas chains for stage 1 (warp-uniform because B1
 *       is per side), run by an inlined fused-op interpreter without PRAC_R1
 *       (only 3 live points A, B, C). Cuts stage-1 muls at B1=400 from 6,286
 *       (affine ladder) to 5,514 (-12.3%) while keeping 128 regs / 2 blk/SM.
 *   (c) Stage 2 at D = 60 with 8 unsigned baby residues {1,7,11,13,17,19,23,29}
 *       stored in bank-conflict-free striped shared memory (24 KB at L=3,
 *       32 KB at L=4; 2 blocks/SM on sm_80..120), built in a 15-op differential
 *       chain + peeled shared denominator, with x_mul_pair computing both
 *       [vmin](60Q) and [vmin+1](60Q) in one ladder. Halves giant steps while
 *       preserving uint8_t masks. Stage 2 reaches no prime below D/2 = 30;
 *       cf_ecm_s2_lo folds those into stage 1, so B1 may be anything from 2
 *       up and the domain restriction is on the CONTINUATION, not on B1.
 */

#define CF_ECM_D       60u
#define CF_ECM_NBABY    8u
#define CF_ECM_MAX_B1   1000000u
#define CF_ECM_MAX_B2  10000000u

/* One definition supplies both the host mask-bit mapping and the device baby
 * scalar. A duplicated host/device table can compile and test cleanly while
 * silently assigning different meanings to the same mask bit. */
CF_HD uint8_t cf_ecm_baby(uint32_t k)
{
    switch (k) {
    case 0: return 1u;
    case 1: return 7u;
    case 2: return 11u;
    case 3: return 13u;
    case 4: return 17u;
    case 5: return 19u;
    case 6: return 23u;
    default: return 29u;
    }
}

/* Shared composite sieve for both ECM plans. Bounds live here as well as in
 * the CLI: these helpers are also called by tests and must be safe on their
 * own. */
static uint8_t *cf_ecm_sieve(uint32_t limit)
{
    uint8_t *composite;
    if (limit < 2 || limit > CF_ECM_MAX_B2) return NULL;
    composite = (uint8_t *)calloc((size_t)limit + 1, 1);
    if (!composite) return NULL;
    for (uint32_t p = 2; (uint64_t)p * p <= limit; p++)
        if (!composite[p])
            for (uint64_t q = (uint64_t)p * p; q <= limit; q += p)
                composite[q] = 1;
    return composite;
}

/* PRAC Lucas-chain opcodes for stage 1 (no PRAC_R1: only 3 live points A,B,C,
 * avoiding local-memory register spills while giving up only ~15 muls out of
 * 5,500 at B1=400). */
enum cf_prac_op_t : uint8_t {
    CF_PRAC_DBL_A = 0,  /* A <- 2A */
    CF_PRAC_INIT  = 1,  /* B <- 2A; C <- A */
    CF_PRAC_FIN   = 2,  /* A <- A + B (diff C) */
    CF_PRAC_SWAP  = 3,  /* swap(A, B) */
    CF_PRAC_R2    = 4,  /* B <- A + B (diff C); A <- 2A */
    CF_PRAC_R4    = 5,  /* C <- A + C (diff B); A <- 2A */
    CF_PRAC_R5    = 6,  /* T <- A + B (diff C); C <- B; B <- T */
    CF_PRAC_R6    = 7   /* C <- B + C (diff A); B <- 2B */
};

static uint32_t cf_gcd_u32(uint32_t a, uint32_t b)
{
    while (b) { uint32_t t = a % b; a = b; b = t; }
    return a;
}

/* Exact integer verification of a PRAC opcode sequence: confirms that starting
 * from A = 1 every differential addition has valid difference |P-Q| or P+Q and
 * the chain ends at A == k. */
static int cf_prac_verify(uint32_t k, const uint8_t *ops, uint32_t nops)
{
    int64_t A = 1, B = 0, C = 0;
    for (uint32_t i = 0; i < nops; i++) {
        auto sim_add = [](int64_t P, int64_t Q, int64_t D, int *ok) -> int64_t {
            if (P <= 0 || Q <= 0 || D <= 0) { *ok = 0; return 0; }
            const int64_t diff = P > Q ? P - Q : Q - P;
            if (D == diff)  return P + Q;
            if (D == P + Q) return diff;
            *ok = 0;
            return 0;
        };
        int ok = 1;
        int64_t T;
        switch (ops[i]) {
        case CF_PRAC_DBL_A: A = 2 * A; break;
        case CF_PRAC_INIT:  B = 2 * A; C = A; break;
        case CF_PRAC_FIN:   A = sim_add(A, B, C, &ok); break;
        case CF_PRAC_SWAP:  T = A; A = B; B = T; break;
        case CF_PRAC_R2:    B = sim_add(A, B, C, &ok); A = 2 * A; break;
        case CF_PRAC_R4:    C = sim_add(A, C, B, &ok); A = 2 * A; break;
        case CF_PRAC_R5:    T = sim_add(A, B, C, &ok); C = B; B = T; break;
        case CF_PRAC_R6:    C = sim_add(B, C, A, &ok); B = 2 * B; break;
        default:            return 0;
        }
        if (!ok || A <= 0) return 0;
    }
    return A == (int64_t)k;
}

/* Build a minimum-mul PRAC Lucas chain (affine cost: x_add=6, x_dbl=5) for an
 * odd multiplier k >= 3. Writes ops into best_ops (capacity >= 512) and returns
 * the op count (0 on failure), with mul cost in *cost_out. */
static uint32_t cf_prac_build_odd(uint32_t k, uint8_t best_ops[512], int *cost_out)
{
    static const double ratios[7] = {
        1.6180339887498948, 1.7236067977499790, 1.6183471196562281,
        1.6179144065288178, 1.6129032258064515, 1.5, 1.3819660112501051
    };
    uint32_t best_len = 0;
    int best_cost = 0x3fffffff;

    if (k == 3u) {
        best_ops[0] = CF_PRAC_INIT;
        best_ops[1] = CF_PRAC_FIN;
        *cost_out = 5 + 6;
        return 2u;
    }

    auto try_r = [&](uint32_t r, int max_lim) {
        for (int r5_lim = 2; r5_lim <= max_lim; r5_lim++) {
            uint8_t cur[512];
            uint32_t len = 0;
            int cost = 5;                       /* CF_PRAC_INIT */
            uint32_t d = k - r, e = r;
            cur[len++] = CF_PRAC_INIT;
            d -= e;
            while (d != e && len < 508u) {
                if (d < e) {
                    uint32_t tmp = d; d = e; e = tmp;
                    cur[len++] = CF_PRAC_SWAP;
                }
                if (d <= 4u * e && (d - e) % 6u == 0u) {
                    d = (d - e) >> 1;
                    cur[len++] = CF_PRAC_R2; cost += 11;
                } else if ((d & 1u) == 0u) {
                    d >>= 1;
                    cur[len++] = CF_PRAC_R4; cost += 11;
                } else if ((e & 1u) != 0u) {
                    d = (d - e) >> 1;
                    cur[len++] = CF_PRAC_R2; cost += 11;
                } else if (d <= (uint32_t)r5_lim * e) {
                    d -= e;
                    cur[len++] = CF_PRAC_R5; cost += 6;
                } else {
                    e >>= 1;
                    cur[len++] = CF_PRAC_R6; cost += 11;
                }
                if (cost >= best_cost) break;
            }
            if (d == 1u && e == 1u && cost + 6 < best_cost) {
                cur[len++] = CF_PRAC_FIN;
                cost += 6;
                best_cost = cost;
                best_len = len;
                memcpy(best_ops, cur, len);
            }
        }
    };

    if (k <= 500u) {
        for (uint32_t r = 1u; r * 2u < k; r++)
            if (cf_gcd_u32(k, r) == 1u) try_r(r, 4);
    } else {
        const int dspan = (k <= 4000u) ? 3 : 1;
        const int mlim  = (k <= 4000u) ? 4 : 3;
        for (int ri = 0; ri < 7; ri++) {
            const uint32_t r0 = (uint32_t)((double)k / (1.0 + ratios[ri]) + 0.5);
            for (int dl = -dspan; dl <= dspan; dl++) {
                const int64_t rr = (int64_t)r0 + dl;
                if (rr >= 1 && (uint64_t)rr * 2u < k &&
                    cf_gcd_u32(k, (uint32_t)rr) == 1u)
                    try_r((uint32_t)rr, mlim);
            }
        }
        /* Guaranteed fallback if golden-ratio neighbourhood missed (e.g. small
         * prime factor crowding). */
        if (!best_len) {
            for (uint32_t r = 1u; r * 2u < k && !best_len; r++)
                if (cf_gcd_u32(k, r) == 1u) try_r(r, 4);
        }
    }
    if (!best_len || !cf_prac_verify(k, best_ops, best_len)) return 0u;
    *cost_out = best_cost;
    return best_len;
}

/* Stage 2's first giant step is v >= 1 and every prime is written q = vD +/- u
 * with 0 < u < D/2, so stage 2 can only reach primes above D/2. A B1 below
 * that would leave (B1, D/2] covered by NEITHER stage. cf_ecm_s2_lo is where
 * stage 2 actually starts; the primes between B1 and it are folded into
 * stage 1 instead, one power each, so every prime up to B2 is still covered
 * exactly once.
 *
 * Ported from origin/main 924e62b, whose version sits on the D=210 prime-power
 * stage 1. Here stage 1 is Kyle's PRAC opcode stream, so the fold lands in
 * cf_ecm_prac_plan's loop rather than in an exponent array. Without this the
 * build simply REFUSES a B1 below D/2 -- cf_ecm_dev_init prints "empty ECM
 * stage-2 plan" and fails -- which is loud but is a capability origin/main
 * has and this tree did not. */
static uint32_t cf_ecm_s2_lo(uint32_t b1)
{
    return b1 > CF_ECM_D / 2u ? b1 : CF_ECM_D / 2u;
}

/* Host stage-1 PRAC schedule for lcm(1..B1) -- times the primes in (B1, D/2]
 * when stage 2 is on and B1 < D/2, see cf_ecm_s2_lo: emits the flat opcode
 * stream into *ops_out (caller frees) and stores the prime-power count in
 * *npp_out. b2 == 0 means stage 1 alone, and then nothing is folded.
 * Returns the opcode count (0 on invalid B1 or allocation failure). */
static uint32_t cf_ecm_prac_plan(uint32_t b1, uint32_t b2, uint8_t **ops_out,
                                 uint32_t *npp_out)
{
    uint8_t *sieve, *ops = NULL;
    uint32_t nops = 0, cap = 0, npp = 0;
    *ops_out = NULL;
    if (npp_out) *npp_out = 0;
    uint32_t top = b1;
    if (b1 < 2u || b1 > CF_ECM_MAX_B1) return 0u;
    /* the fold: stage 2 starts at cf_ecm_s2_lo(b1), so stage 1 has to carry
     * everything below it that B1 does not already cover. */
    if (b2 > b1 && b1 < CF_ECM_D / 2u)
        top = b2 < CF_ECM_D / 2u ? b2 : CF_ECM_D / 2u;
    sieve = cf_ecm_sieve(top);
    if (!sieve) return 0u;

    auto append = [&](const uint8_t *src, uint32_t cnt) -> int {
        if (nops + cnt > cap) {
            uint32_t ncap = cap ? cap * 2u : 1024u;
            while (ncap < nops + cnt) ncap *= 2u;
            uint8_t *grown = (uint8_t *)realloc(ops, ncap);
            if (!grown) return -1;
            ops = grown;
            cap = ncap;
        }
        memcpy(ops + nops, src, cnt);
        nops += cnt;
        return 0;
    };

    for (uint32_t p = 2u; p <= top; p++) {
        if (sieve[p]) continue;
        npp++;
        uint32_t e = 0;
        uint64_t pe = 1;
        while (pe * p <= b1) { pe *= p; e++; }
        /* A folded prime is above B1, so the loop above never ran and e is 0.
         * It is contributed once, like any prime whose square exceeds B1. */
        if (!e) e = 1u;
        if (p == 2u) {
            uint8_t dbls[32];
            for (uint32_t i = 0; i < e; i++) dbls[i] = CF_PRAC_DBL_A;
            if (append(dbls, e)) goto fail;
        } else if (e == 1u) {
            uint8_t cp[512];
            int cost_p = 0;
            const uint32_t lp = cf_prac_build_odd(p, cp, &cost_p);
            if (!lp || append(cp, lp)) goto fail;
        } else {
            uint8_t cp[512], cpe[512];
            int cost_p = 0, cost_pe = 0;
            const uint32_t lp  = cf_prac_build_odd(p, cp, &cost_p);
            const uint32_t lpe = cf_prac_build_odd((uint32_t)pe, cpe, &cost_pe);
            if (!lp || !lpe) goto fail;
            if ((int64_t)e * cost_p <= (int64_t)cost_pe) {
                for (uint32_t i = 0; i < e; i++)
                    if (append(cp, lp)) goto fail;
            } else {
                if (append(cpe, lpe)) goto fail;
            }
        }
    }
    free(sieve);
    *ops_out = ops;
    if (npp_out) *npp_out = npp;
    return nops;
fail:
    free(ops);
    free(sieve);
    return 0u;
}

/* Build the stage-2 prime-pair schedule for D = 60. For every prime q in
 * (lo, B2], where lo = cf_ecm_s2_lo(B1) >= D/2 = 30, write q = vD +/- u with
 * 0 < u < D/2. THE LOWER BOUND IS lo, NOT B1 -- that is what makes the
 * residue mapping total, and it holds however small B1 is. Since q > 30,
 * q >= 31 is coprime to 60, v >= 1, and u is one of the 8 residues
 * {1,7,11,13,17,19,23,29} (one uint8_t mask bit each): a q whose u matched
 * none of them would be dropped from the schedule in silence, so the bound
 * is load-bearing rather than decorative. One x-coordinate comparison covers
 * both signs. Empty giant steps remain in the schedule so the device
 * advances with one differential addition. */
/* Returns 0 on success -- with *nv_out possibly 0, meaning every prime in
 * (B1, B2] was folded into stage 1 and there is no stage 2 to run, which the
 * launch already handles by dispatching k_cofac<L,1,0> on s2nv -- or -1 on
 * bad bounds or an allocation failure. The count is an out-param because 0
 * stopped being a failure when B1 below D/2 became legal (924e62b). */
static int cf_ecm_stage2_plan(uint32_t b1, uint32_t b2, uint32_t *vmin_out,
                              uint8_t **mask_out, uint32_t *nv_out)
{
    uint8_t *composite = NULL, *mask = NULL;
    uint32_t qlo, qhi, vmin, vmax, nv;
    /* Stage 2 starts here, not at B1: see cf_ecm_s2_lo. The B1 < D/2 case
     * used to be refused outright; the primes it cannot reach are now in
     * stage 1's schedule instead. */
    const uint32_t lo = cf_ecm_s2_lo(b1);
    *vmin_out = 0; *mask_out = NULL; *nv_out = 0;
    if (b2 <= b1 || b1 > CF_ECM_MAX_B1 || b2 > CF_ECM_MAX_B2) return -1;
    if (b2 <= lo) return 0;   /* every prime in (B1, B2] folded into stage 1 */
    composite = cf_ecm_sieve(b2);
    if (!composite) return -1;
    for (qlo = lo + 1; qlo <= b2 && composite[qlo]; qlo++) {}
    if (qlo > b2) { free(composite); return 0; }
    for (qhi = b2; qhi > qlo && composite[qhi]; qhi--) {}
    vmin = (qlo + CF_ECM_D / 2) / CF_ECM_D;
    vmax = (qhi + CF_ECM_D / 2) / CF_ECM_D;
    nv = vmax - vmin + 1;
    mask = (uint8_t *)calloc(nv, 1);
    if (!mask) { free(composite); return -1; }
    for (uint32_t q = qlo; q <= qhi; q++) if (!composite[q]) {
        const uint32_t v = (q + CF_ECM_D / 2) / CF_ECM_D;
        const uint32_t vd = v * CF_ECM_D;
        const uint32_t u = q > vd ? q - vd : vd - q;
        for (uint32_t k = 0; k < CF_ECM_NBABY; k++)
            if (u == cf_ecm_baby(k)) {
                mask[v - vmin] |= (uint8_t)(1u << k); break;
            }
    }
    free(composite);
    *vmin_out = vmin; *mask_out = mask; *nv_out = nv;
    return 0;
}

template <int L> struct mpt { mz<L> X, Z; };

/* r = k * one, for a small k, by double-and-add on the Montgomery form of 1. */
template <int L>
CF_FN void mz_small(mz<L> *r, uint32_t k, const mz<L> *one, const mz<L> *n)
{
    int b = 31;
    #pragma unroll
    for (int i = 0; i < L; i++) r->v[i] = 0;
    if (!k) return;
    while (b > 0 && !((k >> b) & 1u)) b--;
    *r = *one;
    for (b--; b >= 0; b--) {
        mz_dbl_mod<L>(r, n);
        if ((k >> b) & 1u) mz_add_mod<L>(r, one, n);
    }
}

/* 2P with affine a24 = (A+2)/4 mod n (5 mz_muls). r must not alias p. */
template <int L>
CF_FN void x_dbl(mpt<L> *r, const mpt<L> *p, const mz<L> *a24,
                 const mz<L> *n, uint32_t n0inv)
{
    mz<L> t1, t2, s1, s2, d, w, z;
    t1 = p->X; mz_add_mod<L>(&t1, &p->Z, n);
    t2 = p->X; mz_sub_mod<L>(&t2, &p->Z, n);
    mz_mul<L>(&s1, &t1, &t1, n, n0inv);            /* (X+Z)^2 */
    mz_mul<L>(&s2, &t2, &t2, n, n0inv);            /* (X-Z)^2 */
    d = s1; mz_sub_mod<L>(&d, &s2, n);             /* 4XZ     */
    mz_mul<L>(&r->X, &s1, &s2, n, n0inv);          /* (X+Z)^2*(X-Z)^2 */
    mz_mul<L>(&w, a24, &d, n, n0inv);              /* a24*4XZ */
    z = s2; mz_add_mod<L>(&z, &w, n);
    mz_mul<L>(&r->Z, &d, &z, n, n0inv);
}

/* P+Q given the difference D = P-Q. r must not alias p, q or dif. */
template <int L>
CF_FN void x_add(mpt<L> *r, const mpt<L> *p, const mpt<L> *q, const mpt<L> *dif,
                 const mz<L> *n, uint32_t n0inv)
{
    mz<L> a, b, c, e, t1, t2, s, t;
    a = p->X; mz_add_mod<L>(&a, &p->Z, n);
    b = p->X; mz_sub_mod<L>(&b, &p->Z, n);
    c = q->X; mz_add_mod<L>(&c, &q->Z, n);
    e = q->X; mz_sub_mod<L>(&e, &q->Z, n);
    mz_mul<L>(&t1, &b, &c, n, n0inv);              /* (XP-ZP)(XQ+ZQ) */
    mz_mul<L>(&t2, &a, &e, n, n0inv);              /* (XP+ZP)(XQ-ZQ) */
    s = t1; mz_add_mod<L>(&s, &t2, n);
    t = t1; mz_sub_mod<L>(&t, &t2, n);
    mz_mul<L>(&a, &s, &s, n, n0inv);
    mz_mul<L>(&b, &t, &t, n, n0inv);
    mz_mul<L>(&r->X, &dif->Z, &a, n, n0inv);
    mz_mul<L>(&r->Z, &dif->X, &b, n, n0inv);
}

/* Compute both [k]P and [k+1]P in one Montgomery ladder (k >= 1). Used to seed
 * stage 2's starting giant steps [vmin](60Q) and [vmin+1](60Q) in one call. */
template <int L>
CF_NOINLINE void x_mul_pair(mpt<L> *r0_out, mpt<L> *r1_out, const mpt<L> *p,
                            uint32_t k, const mz<L> *a24,
                            const mz<L> *n, uint32_t n0inv, uint64_t *work)
{
    mpt<L> r0 = *p, r1, t;
    int b = 31;
    if (k == 1u) {
        *r0_out = *p;
        x_dbl<L>(r1_out, p, a24, n, n0inv);
        (*work)++;
        return;
    }
    while (b > 0 && !((k >> b) & 1u)) b--;
    x_dbl<L>(&r1, p, a24, n, n0inv);
    for (b--; b >= 0; b--) {
        if ((k >> b) & 1u) {
            x_add<L>(&t, &r1, &r0, p, n, n0inv); r0 = t;
            x_dbl<L>(&t, &r1, a24, n, n0inv);    r1 = t;
        } else {
            x_add<L>(&t, &r1, &r0, p, n, n0inv); r1 = t;
            x_dbl<L>(&t, &r0, a24, n, n0inv);    r0 = t;
        }
        (*work)++;
    }
    *r0_out = r0;
    *r1_out = r1;
}

/* Execute the host-precomputed PRAC stage-1 Lucas chain. Inlined (CF_FN) so
 * A, B, C stay in registers rather than spilling behind an ABI boundary. */
template <int L>
CF_FN void x_prac_run(mpt<L> *P, const uint8_t *__restrict ops, uint32_t nops,
                      const mz<L> *a24, const mz<L> *n, uint32_t n0inv,
                      uint64_t *work)
{
    mpt<L> A = *P, B, C, T;
    for (uint32_t i = 0; i < nops; i++) {
        switch (ops[i]) {
        case CF_PRAC_DBL_A:
            x_dbl<L>(&T, &A, a24, n, n0inv); A = T;
            break;
        case CF_PRAC_INIT:
            x_dbl<L>(&B, &A, a24, n, n0inv); C = A;
            break;
        case CF_PRAC_FIN:
            x_add<L>(&T, &A, &B, &C, n, n0inv); A = T;
            break;
        case CF_PRAC_SWAP:
            T = A; A = B; B = T;
            break;
        case CF_PRAC_R2:
            x_add<L>(&T, &A, &B, &C, n, n0inv); B = T;
            x_dbl<L>(&T, &A, a24, n, n0inv);    A = T;
            break;
        case CF_PRAC_R4:
            x_add<L>(&T, &A, &C, &B, n, n0inv); C = T;
            x_dbl<L>(&T, &A, a24, n, n0inv);    A = T;
            break;
        case CF_PRAC_R5:
            x_add<L>(&T, &A, &B, &C, n, n0inv); C = B; B = T;
            break;
        default: /* CF_PRAC_R6 */
            x_add<L>(&T, &B, &C, &A, n, n0inv); C = T;
            x_dbl<L>(&T, &B, a24, n, n0inv);    B = T;
            break;
        }
        (*work)++;
    }
    *P = A;
}

/* One pass over the D = 60 baby-step/giant-step continuation.
 *
 * The 8 baby steps {1,7,11,13,17,19,23,29}Q and the giant step 60Q are built
 * once in a 15-op differential chain, then put on a shared denominator
 * bz = prod_j Z_j with rescaled x-coordinates bx[k] = X_k * prod_{j!=k} Z_j
 * stored in bank-conflict-free striped shared memory (24 KB at L=3, 32 KB at
 * L=4 per 256-thread block) so they do not bloat the thread's local stack.
 * Every active giant step hoists G->X * bz once and evaluates selected pairs
 * with one multiply each. If the batched product's gcd equals n, replay the
 * giant-step walk (reusing the already-computed baby table in s_bx) and gcd
 * each selected difference individually. */
template <int L>
CF_NOINLINE int mz_ecm_stage2_pass(mz<L> *fac, const mpt<L> *Q,
                                   const mz<L> *a24, const mz<L> *one,
                                   const mz<L> *n, uint32_t n0inv,
                                   const uint8_t *__restrict masks,
                                   uint32_t vmin, uint32_t nv,
                                   uint64_t *work,
                                   uint32_t *s_bx, uint32_t tid)
{
#if defined(__CUDACC__)
    auto load_bx = [&](int k) -> mz<L> {
        mz<L> r;
        #pragma unroll
        for (int l = 0; l < L; l++)
            r.v[l] = s_bx[(k * L + l) * COFAC_THREADS_MAX + tid];
        return r;
    };
    auto save_bx = [&](int k, const mz<L> &v) {
        #pragma unroll
        for (int l = 0; l < L; l++)
            s_bx[(k * L + l) * COFAC_THREADS_MAX + tid] = v.v[l];
    };
#else
    mz<L> bx_loc[CF_ECM_NBABY];
    (void)s_bx; (void)tid;
    auto load_bx = [&](int k) -> mz<L> { return bx_loc[k]; };
    auto save_bx = [&](int k, const mz<L> &v) { bx_loc[k] = v; };
#endif

    mz<L> bz, prod, g;
    mpt<L> step, prev, cur, next;

    /* Build {1,7,11,13,17,19,23,29}Q and 60Q once (invariant across replay),
     * then rescale bx[0..7] onto the shared denominator bz = prod Z_k. */
    {
        mz<L> bzs[CF_ECM_NBABY], acc, t;
        mpt<L> q2, q3, q5, q6, q7, q11, q13, q17, q19, q23, q29, q10, q20, q30;
        save_bx(0, Q->X); bzs[0] = Q->Z;
        x_dbl<L>(&q2, Q, a24, n, n0inv);
        x_add<L>(&q3, &q2, Q, Q, n, n0inv);
        x_add<L>(&q5, &q3, &q2, Q, n, n0inv);
        x_dbl<L>(&q6, &q3, a24, n, n0inv);
        x_add<L>(&q7,  &q6,  Q,   &q5,  n, n0inv); save_bx(1, q7.X);  bzs[1] = q7.Z;
        x_add<L>(&q11, &q6,  &q5, Q,    n, n0inv); save_bx(2, q11.X); bzs[2] = q11.Z;
        x_add<L>(&q13, &q7,  &q6, Q,    n, n0inv); save_bx(3, q13.X); bzs[3] = q13.Z;
        x_add<L>(&q17, &q11, &q6, &q5,  n, n0inv); save_bx(4, q17.X); bzs[4] = q17.Z;
        x_add<L>(&q19, &q13, &q6, &q7,  n, n0inv); save_bx(5, q19.X); bzs[5] = q19.Z;
        x_add<L>(&q23, &q17, &q6, &q11, n, n0inv); save_bx(6, q23.X); bzs[6] = q23.Z;
        x_add<L>(&q29, &q23, &q6, &q17, n, n0inv); save_bx(7, q29.X); bzs[7] = q29.Z;
        x_dbl<L>(&q10, &q5,  a24, n, n0inv);
        x_dbl<L>(&q20, &q10, a24, n, n0inv);
        x_add<L>(&q30, &q20, &q10, &q10, n, n0inv);
        x_dbl<L>(&step, &q30, a24, n, n0inv);
        (*work) += 15u;

        /* Peeled forward/backward prefix products (4*NBABY - 5 = 27 muls). */
        acc = bzs[0];
        for (int k = 1; k < (int)CF_ECM_NBABY; k++) {
            mz<L> bk = load_bx(k);
            mz_mul<L>(&t, &bk, &acc, n, n0inv); save_bx(k, t);
            mz_mul<L>(&t, &acc, &bzs[k], n, n0inv); acc = t;
        }
        bz = acc;
        acc = bzs[CF_ECM_NBABY - 1];
        for (int k = (int)CF_ECM_NBABY - 2; k >= 0; k--) {
            mz<L> bk = load_bx(k);
            mz_mul<L>(&t, &bk, &acc, n, n0inv); save_bx(k, t);
            if (k > 0) { mz_mul<L>(&t, &acc, &bzs[k], n, n0inv); acc = t; }
        }
    }

    for (int replay = 0; replay < 2; replay++) {
        prod = *one;
        x_mul_pair<L>(&prev, &cur, &step, vmin, a24, n, n0inv, work);

        for (uint32_t vi = 0; vi < nv; vi++) {
            const mpt<L> *G = vi ? &cur : &prev;
            const uint32_t mask = masks[vi];
            if (mask) {
                /* One denominator for every baby step, so this term is the
                 * same for all k -- hoisted out of the loop below, and not
                 * computed at all on a giant step that selects nothing. */
                mz<L> gx;
                mz_mul<L>(&gx, &G->X, &bz, n, n0inv);
                #pragma unroll
                for (uint32_t k = 0; k < CF_ECM_NBABY; k++)
                    if (mask & (1u << k)) {
                        mz<L> bk = load_bx((int)k), b, d;
                        mz_mul<L>(&b, &bk, &G->Z, n, n0inv);
                        d = gx; mz_sub_mod<L>(&d, &b, n);
                        (*work)++;              /* one selected stage-2 pair */
                        if (replay) {
                            mz_gcd<L>(&g, d, *n);
                            if (!mz_is_one<L>(&g) && mz_cmp<L>(&g, n) != 0) {
                                *fac = g; return 1;
                            }
                        } else {
                            mz_mul<L>(&b, &prod, &d, n, n0inv); prod = b;
                        }
                    }
            }
            if (vi + 1 < nv && vi) {
                x_add<L>(&next, &cur, &step, &prev, n, n0inv);
                (*work)++;                      /* one stage-2 giant step */
                prev = cur; cur = next;
            }
        }
        if (replay) return 0;
        mz_gcd<L>(&g, prod, *n);
        if (mz_is_one<L>(&g)) return 0;
        if (mz_cmp<L>(&g, n) != 0) { *fac = g; return 1; }
    }
    return 0;
}

/* One curve of ECM (stage 1 via PRAC + optional D = 60 stage 2).
 * Returns 1 and a nontrivial factor when Suyama inversion, stage 1, or stage 2
 * splits n. */
template <int L, int STAGE2>
CF_FN int mz_ecm(mz<L> *fac, const mz<L> *n, uint32_t sigma,
                 const uint8_t *__restrict prac, uint32_t nprac,
                 const uint8_t *__restrict s2mask, uint32_t s2vmin,
                 uint32_t s2nv, uint64_t *work,
                 uint32_t *s_bx, uint32_t tid)
{
    const uint32_t n0inv = mz_n0inv(n->v[0]);
    mz<L> one, sig, u, v, t, w, an, ad, a24, g;
    mpt<L> P;

    #pragma unroll
    for (int i = 0; i < L; i++) one.v[i] = 0;
    one.v[0] = 1;
    for (int i = 0; i < 32 * L; i++) mz_dbl_mod<L>(&one, n);      /* R mod n */

    mz_small<L>(&sig, sigma, &one, n);
    mz_mul<L>(&u, &sig, &sig, n, n0inv);                          /* sigma^2 */
    mz_small<L>(&t, 5, &one, n);
    mz_sub_mod<L>(&u, &t, n);                                     /* u = s^2-5 */
    v = sig; mz_dbl_mod<L>(&v, n); mz_dbl_mod<L>(&v, n);          /* v = 4s   */
    if (mz_is_zero<L>(&u) || mz_is_zero<L>(&v)) return 0;

    mz_mul<L>(&t, &u, &u, n, n0inv);
    mz_mul<L>(&P.X, &t, &u, n, n0inv);                            /* x0 = u^3 */
    mz_mul<L>(&t, &v, &v, n, n0inv);
    mz_mul<L>(&P.Z, &t, &v, n, n0inv);                            /* z0 = v^3 */

    t = v; mz_sub_mod<L>(&t, &u, n);                              /* v-u      */
    mz_mul<L>(&w, &t, &t, n, n0inv);
    mz_mul<L>(&an, &w, &t, n, n0inv);                             /* (v-u)^3  */
    mz_small<L>(&t, 3, &one, n);
    mz_mul<L>(&w, &t, &u, n, n0inv);
    mz_add_mod<L>(&w, &v, n);                                     /* 3u+v     */
    mz_mul<L>(&t, &an, &w, n, n0inv); an = t;                     /* numerator*/

    mz_small<L>(&t, 16, &one, n);
    mz_mul<L>(&w, &t, &P.X, n, n0inv);                            /* 16*u^3   */
    mz_mul<L>(&ad, &w, &v, n, n0inv);                             /* *v       */
    if (mz_is_zero<L>(&ad)) return 0;

    {
        const int rc = mz_div_mod_mont<L>(&a24, &g, &an, &ad, n, n0inv);
        if (rc == 1) { *fac = g; return 1; }
        if (rc < 0) return 0;
    }

    x_prac_run<L>(&P, prac, nprac, &a24, n, n0inv, work);

    mz_gcd<L>(&g, P.Z, *n);
    if (mz_is_one<L>(&g)) {
        if constexpr (STAGE2) {
            if (mz_ecm_stage2_pass<L>(fac, &P, &a24, &one, n, n0inv,
                                      s2mask, s2vmin, s2nv, work,
                                      s_bx, tid)) return 1;
        }
        return 0;
    }
    if (mz_cmp<L>(&g, n) == 0) return 0;
    *fac = g;
    return 1;
}

/* ---- full split of one cofactor ---------------------------------------- *
 *
 * `lim2` is lim^2 for the side. Anything below it is PRIME by construction --
 * trial division removed every factor below lim, so a composite needs two of
 * them -- which is why this makes far fewer primality calls than a general
 * cofactorizer would. On this job that threshold is 2^54 on the algebraic side,
 * so only the middle part of a 3LP split is ever tested.
 *
 * "By construction" holds only if trial division saw EVERY factor-base prime
 * dividing the norm. Row j = 0 broke that (finding 156): bucketed primes with
 * a projective transformed root were never offered there, and the product of
 * two of them went out as one large prime. k_intersect_compact now drops row
 * 0. Any future path that skips a prime's hits must either drop the point or
 * make this rule test primality; `--check-relations` catches the symptom.
 */
/* Pollard-Brent rho only: `budget` is an iteration count, bounded per launch,
 * and an exhausted budget is never turned into a proof, so the requeue
 * structure around it is unchanged.
 *
 * On CF_INCOMPLETE, *nout is the number of splits this call made before the
 * budget ran out (0: it found nothing). The round driver's abort rule reads
 * it; see cf_sched_t's abort_after.
 *
 * ECM SPLITS IN k_cofac_ecm (finding 174). This function had an ECM path too
 * (METHOD 1: `budget` curves per composite, sigma `c0*1000 + cv + 6`), run by
 * k_cofac one record per thread until k_cofac_ecm replaced it. Nothing
 * launched it after that, so it was removed rather than kept as a copy that
 * no build would compile; k_cofac_ecm states the sequence it keeps. The
 * template keeps METHOD and STAGE2 so k_cofac's signature is unchanged, and
 * the static_assert stops anyone instantiating the missing path. */
template <int L, int METHOD, int STAGE2>
CF_FN int mz_split(const mz<L> *n0, const mz<L> *lim2, uint32_t lpb,
                   uint32_t c0, uint32_t budget, uint64_t *out, int *nout,
                   uint64_t *acc, const uint8_t *__restrict prac, uint32_t nprac,
                   const uint8_t *__restrict s2mask, uint32_t s2vmin,
                   uint32_t s2nv, uint32_t *s_bx, uint32_t tid)
{
    static_assert(METHOD == 0 && STAGE2 == 0,
                  "mz_split is rho only: ECM runs in k_cofac_ecm (finding 174)");
    mz<L> st[CF_MAXFAC];
    int sp = 0, nf = 0;
    st[sp++] = *n0;
    while (sp) {
        mz<L> m = st[--sp], g, h;
        if (mz_is_one<L>(&m)) continue;
        if (mz_cmp<L>(&m, lim2) < 0) {              /* prime by size */
            if ((uint32_t)mz_bits<L>(&m) > lpb) return CF_DEAD;
            if (nf >= CF_MAXFAC) return CF_OVERFLOW;
            /* Two limbs. The bound just checked is lpb, not 32, so at
             * lpb > 32 this factor legitimately needs 64 bits; m.v[0] alone
             * used to emit its low half. L is 2 or 3 at every instantiation,
             * but the guard costs nothing and makes the assumption explicit. */
            if constexpr (L >= 2) out[nf++] = ((uint64_t)m.v[1] << 32) | m.v[0];
            else                  out[nf++] = (uint64_t)m.v[0];
            continue;
        }
        if (mz_sprp2<L>(&m)) return CF_DEAD;        /* prime, and >= lim2 > 2^lpb */
        if (!mz_rho<L>(&g, &m, c0, budget, acc)) { *nout = nf + sp; return CF_INCOMPLETE; }
        mz_divexact<L>(&h, &m, &g);
        if (sp + 2 > CF_MAXFAC) return CF_OVERFLOW;
        st[sp++] = g; st[sp++] = h;
    }
    *nout = nf;
    return CF_OK;
}

#if defined(__CUDACC__)

/* ---- the kernel -------------------------------------------------------- *
 *
 * Rho only since finding 174: every ECM launch runs k_cofac_ecm, below, which
 * keeps the compacted list, the record slices and the launch bounds described
 * here but packs records onto lanes differently. The register history below is
 * k_cofac's ECM instantiations, measured before that.
 *
 * One thread per job, and a job that runs out of budget keeps its slot: the
 * host relaunches with a different rho constant and a larger budget, and a
 * thread whose status is already resolved falls straight through. Compacting
 * between rounds would save the fall-through, but the rounds after the first
 * hold a few percent of the jobs, so the scan is cheap and the compaction is
 * not yet worth its own code. That is a measurement to revisit, not a
 * principle.
 */
/* The launch always runs over a COMPACTED index list rather than every slot.
 * It matters more than a fall-through normally would: a lane that is already
 * resolved costs nothing itself, but its warp still runs for as long as its
 * slowest LIVE lane, so a warp holding one live lane and 31 dead ones pays a
 * full rho budget for one job. Packing the live lanes together is what turns
 * that back into 32 jobs per budget -- measured at 1.32x on the stage.
 *
 * `njp` is read on the device so the grid never has to be sized from a
 * host-visible count, which keeps the round loop free of synchronisation.
 *
 * __launch_bounds__(256, 2): at 256 threads per block (the --threads default),
 * 256 x 128 x 2 = 65,536 is exactly two blocks per SM -- so 128 registers is a
 * CLIFF, and one register over it halves the kernel's warps. Where the count
 * lands depends on the toolkit AND the target, not on this source alone:
 * k_cofac<3,ECM,s2> is 130 registers on CUDA 13.4, 150 on 13.2 and 168 on 12.8
 * for sm_120, and 118 on 12.1 for sm_86. ECM stage 2's shared denominator
 * (4ae5308) took it from 126 to 130 on 13.4, which cost the 5070 half its
 * occupancy (ncu 33% -> 17%) and turned a real arithmetic win into a net loss.
 * The bound makes ptxas meet the budget on whichever toolkit builds the release.
 * Measured, relations md5-identical everywhere (finding 97): cofactor device
 * time -10.3% on a 5070, -5.2% on a 5090, and -1.0% (wall flat) on a 3060 that
 * had no cliff to recover.
 *
 * The 256 is a HARD CEILING, not a hint: a launch with more threads per block
 * fails outright ("invalid argument" at the first flush, measured at 512). The
 * launch width comes from --threads, which may legitimately be wider for the
 * other kernels, so cf_run_rounds clamps it to COFAC_THREADS_MAX (bench.h) and
 * cof_chunk_floor does the same. Keep all three in step.
 *
 * The bound costs spill on sm_120: 8 B on k_cofac<3,ECM,s2> and 88 B stores /
 * 144 B loads on k_cofac<4,ECM,s2> under 13.4 (36/40 B and 16/16 B under 12.8).
 * The second block more than pays for both. Other targets in the fat build do
 * not spill. Re-check `-Xptxas -v` if this kernel grows, and do not remove the
 * bound to cure a spill. */
template <int L, int METHOD, int STAGE2>
__global__ __launch_bounds__(256, 2)
void k_cofac(const mz<L> *__restrict n, mz<L> lim2, uint32_t lpb,
                        uint32_t c0, uint32_t budget,
                        const uint32_t *__restrict sel,
                        const uint32_t *__restrict njp,
                        uint8_t *__restrict status,
                        uint64_t *__restrict fac, uint8_t *__restrict nfac,
                        unsigned long long *__restrict iters,
                        const uint8_t *__restrict prac, uint32_t nprac,
                        const uint8_t *__restrict s2mask, uint32_t s2vmin,
                        uint32_t s2nv, uint32_t ibeg, uint32_t iend,
                        uint8_t *__restrict part)
{
    /* Striped bank-conflict-free shared memory for D=60 stage-2 baby table
     * (24 KB at L=3, 32 KB at L=4; 4 B dummy for rho or stage-1-only). */
    __shared__ uint32_t s_bx_arr[(METHOD == 1 && STAGE2 == 1)
                                 ? (CF_ECM_NBABY * L * COFAC_THREADS_MAX) : 1];
    uint32_t *const s_bx = (METHOD == 1 && STAGE2 == 1) ? s_bx_arr : NULL;
    const uint32_t tid = threadIdx.x;
    /* [ibeg, iend) is this launch's slice of the compacted list; cf_sched_t's
     * `chunk` comment says why the caller may split a round this way. The
     * count is still read on the device, so the host never has to know it and
     * the round loop stays free of synchronisation: a slice that starts past
     * the live count simply runs an empty loop, which is what the later rounds
     * (a few percent of the jobs) mostly do. */
    const uint32_t cnt = *njp;
    const uint32_t hi = (iend < cnt) ? iend : cnt;
    const uint64_t stride = bench_grid_stride_x();
    for (uint64_t ii = ibeg + bench_grid_thread_x(); ii < hi; ii += stride) {
        const uint32_t i = (uint32_t)ii;
        const uint32_t t = sel[i];
        uint64_t o[CF_MAXFAC];
        uint64_t acc = 0;
        int k = 0, st;
        mz<L> v;
        if (status[t] != CF_INCOMPLETE) continue;
        v = n[t];
        st = mz_split<L, METHOD, STAGE2>(&v, &lim2, lpb, c0, budget, o, &k,
                                         &acc, prac, nprac, s2mask, s2vmin,
                                         s2nv, s_bx, tid);
        if (iters) iters[t] += (unsigned long long)acc;   /* summed over rounds */
        /* Sticky: a record that has split once is a record worth more rounds.
         * NULL when the side has no abort rule, so nothing is stored. */
        if (part && st == CF_INCOMPLETE && k) part[t] = 1;
        status[t] = (uint8_t)st;
        if (st == CF_OK) {
            nfac[t] = (uint8_t)k;
            for (int i = 0; i < k; i++) fac[(size_t)t * CF_MAXFAC + i] = o[i];
        }
    }
}

/* ---- the ECM kernel: one curve per pass, warp-converged, with refill ---- *
 *
 * Every ECM launch runs this (findings 173-174); rho runs k_cofac. Per record
 * it runs the split that k_cofac's ECM path (mz_split's METHOD 1, removed)
 * ran in one thread, and the relations are byte-identical to it: a stack of
 * composites seeded with the cofactor; pop; 1 is skipped; below lim^2 it is a
 * prime by size, DEAD above 2^lpb, else a factor (OVERFLOW past CF_MAXFAC);
 * an SPRP is DEAD; otherwise up to `budget` curves, sigma `c0*1000 + cv + 6`
 * with cv from 0 for each composite, a split pushes g then h (OVERFLOW past
 * CF_MAXFAC); `budget` curves without one is CF_INCOMPLETE with nf + sp
 * splits. Results are stored by record index, so they cannot depend on which
 * lane runs which record. This kernel is now the only statement of that
 * sequence: changing it changes the relations.
 *
 * WHY NOT ONE SPLIT PER THREAD. Records need very different numbers of
 * curves and passes, so under k_cofac the lanes of a warp drifted apart: some
 * finished, some at another pass of the split's `while (sp)`, some a curve
 * ahead. A curve
 * is ~10k instructions of straight-line arithmetic, and lanes at different
 * points of it run one after another. ncu on the production k_cofac<4> (AS276,
 * a three-wave round-1 launch) had 95% of its warp instructions in the curve
 * arithmetic at a uniform 10 of 32 lanes (finding 172).
 *
 * WHAT THIS DOES. Each lane keeps one record's split state (the stack, `m`,
 * the factors found, `cv`, `acc`) in a small state machine: 0 no record, 1
 * bookkeeping, 2 at a curve. The warp loops:
 *
 *   bookkeep: every lane in mode 1 runs the split's steps up to its next
 *     curve (pop, prime by size, SPRP), or finishes its record
 *   refill:   lanes with no record take the next ones from `next`, a
 *     per-launch atomic counter, a warp at a time; then bookkeep again
 *   curve:    every lane at a curve runs ONE curve; the rest wait
 *
 * Every loop test is a full-warp vote (`__ballot_sync` / `__any_sync` over
 * the warp's lanes), so each curve starts with the warp converged by
 * construction. Refill keeps a warp's lanes busy until the launch runs out of
 * records, instead of each lane waiting for its warp's slowest record. Measured
 * on the RTX 5070, relations byte-identical in every run: the algebraic ECM
 * queue 53-63% shorter on the 4-limb 3LP sides and 35% on a 3-limb one, a 2LP
 * rational kernel 44.1 -> 31.0 ms (12.7 -> 16.6 lanes), and the wall -7.7%
 * AS276, -7.5% SNFS-301, -4.9% de222b73, -1.8% nfs.
 *
 * ORDER MATTERS INSIDE THE PASS. The bookkeeping runs before the refill vote,
 * not after it: a lane whose curve has just split its composite comes back in
 * mode 1 and must be bookkept even when no lane wants a record. The lab's
 * first version had them the other way round and lost 9-74% of the relations.
 *
 * GROUPS FOR THE LATE ROUNDS (finding 175). A round whose live records
 * cannot fill the card is latency-bound: in the late rounds a few dozen
 * records each run their round's `budget` curves one after another on one
 * lane while the card idles (AS276's 4-limb rounds 2-3, 78 and 21 records:
 * 15 ms each). So each record gets G lanes, G in {1, 2, 4, 8}: the largest
 * with live * G <= `rlanes` (the lanes the card holds resident, from the
 * host's occupancy query, capped by the grid) and G <= budget. All G lanes
 * hold the record's state and do its bookkeeping in step; lane gj of the
 * group runs curve cv + gj; the group commits the LOWEST curve that split,
 * which is the curve one lane alone would have stopped at, broadcasting its
 * factor, and counts work (`acc`, hence `iters`) only up to that curve. So
 * relations and iters are exactly G = 1's (finding 175 checks both, at
 * budgets 8, 6 and 3). The live count is read on the device, so the choice
 * needs no host sync; G = 1 is the kernel described above. Measured: the
 * late rounds 2-7x shorter, the ECM queues 14-33% shorter on saved batches.
 *
 * `next` must be zero at every launch (cf_run_rounds clears it): it counts
 * records (groups) handed out from `ibeg`, and lanes stop at `min(iend, *njp)`. The
 * launch width does not have to be a multiple of 32 (--threads is refused
 * otherwise, but this kernel does not rely on it): the votes run over the
 * warp's actual lanes. Same __launch_bounds__ and 128-register cliff as
 * k_cofac (finding 97). In the fat build under CUDA 13.5, with the groups
 * (finding 175), the stage-2 instances are 128 registers on every target,
 * with stack at L=4 / L=3 of 464 / 304 B on sm_120, 416 / 288 on sm_90, 384 /
 * 272 on sm_80 and 368 / 272 on sm_75, sm_86 and sm_89 (k_cofac's old ECM
 * instances: 432 / 368 on sm_120, 400 / 288-304 elsewhere). Spill grows with
 * the stack; re-check `-Xptxas -v` and time it if this kernel grows. */
template <int L, int STAGE2>
__global__ __launch_bounds__(256, 2)
void k_cofac_ecm(const mz<L> *__restrict n, mz<L> lim2, uint32_t lpb,
                 uint32_t c0, uint32_t budget,
                 const uint32_t *__restrict sel,
                 const uint32_t *__restrict njp,
                 uint32_t *__restrict next,
                 uint8_t *__restrict status,
                 uint64_t *__restrict fac, uint8_t *__restrict nfac,
                 unsigned long long *__restrict iters,
                 const uint8_t *__restrict prac, uint32_t nprac,
                 const uint8_t *__restrict s2mask, uint32_t s2vmin,
                 uint32_t s2nv, uint32_t ibeg, uint32_t iend,
                 uint8_t *__restrict part, uint32_t rlanes)
{
    /* k_cofac's stage-2 baby table, striped by tid in the same way. */
    __shared__ uint32_t s_bx_arr[STAGE2 ? (CF_ECM_NBABY * L * COFAC_THREADS_MAX) : 1];
    uint32_t *const s_bx = STAGE2 ? s_bx_arr : NULL;
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    /* This warp's lanes: all 32 unless the block is not a whole number of
     * warps. No lane leaves the loop below before the others, so the mask
     * stays exact for every vote. */
    const uint32_t nl = blockDim.x - (tid & ~31u);
    const unsigned wm = (nl >= 32u) ? 0xffffffffu : ((1u << nl) - 1u);
    const uint32_t cnt = *njp;
    const uint32_t hi = (iend < cnt) ? iend : cnt;
    /* G lanes per record (see GROUPS above). The same on every thread, so
     * uniform. Groups need whole warps: a partial-warp block keeps G = 1. */
    const uint32_t live = (hi > ibeg) ? hi - ibeg : 0u;
    uint32_t G = 1;
    if (!(blockDim.x & 31u))
        while (G < 8u && 2u * G <= budget && (uint64_t)live * (2u * G) <= rlanes)
            G <<= 1;
    const uint32_t gj = lane & (G - 1u);             /* my curve within the group */
    const uint32_t gbase = lane & ~(G - 1u);         /* the group's first lane */
    const unsigned gm = ((1u << G) - 1u) << gbase;   /* the group's lanes */

    /* One record's split state, kept across the warp's passes. */
    mz<L> st[CF_MAXFAC], m;
    uint64_t o[CF_MAXFAC];
    uint64_t acc = 0;
    uint32_t t = 0, cv = 0;
    int sp = 0, nf = 0;
    int mode = 0;          /* 0 no record, 1 bookkeeping, 2 at a curve */
    int exhausted = 0;     /* the counter has passed `hi` for this lane */

    /* k_cofac's epilogue, for a record that has resolved this round. Every
     * lane of a group holds the same state; its first lane writes. */
    auto finish = [&](int stt, int k) {
        if (gj == 0) {
            if (iters) iters[t] += (unsigned long long)acc;   /* summed over rounds */
            if (part && stt == CF_INCOMPLETE && k) part[t] = 1;
            status[t] = (uint8_t)stt;
            if (stt == CF_OK) {
                nfac[t] = (uint8_t)k;
                for (int i = 0; i < k; i++) fac[(size_t)t * CF_MAXFAC + i] = o[i];
            }
        }
        mode = 0;
    };

    for (;;) {
        /* Bookkeep and refill until every lane is at a curve or out of
         * records. A record that resolves in bookkeeping frees its lane for
         * the next refill in the same pass. */
        for (;;) {
            /* the split's loop up to its next curve */
            while (mode == 1) {
                if (!sp) { finish(CF_OK, nf); break; }
                m = st[--sp];
                if (mz_is_one<L>(&m)) continue;
                if (mz_cmp<L>(&m, &lim2) < 0) {              /* prime by size */
                    if ((uint32_t)mz_bits<L>(&m) > lpb) { finish(CF_DEAD, 0); break; }
                    if (nf >= CF_MAXFAC) { finish(CF_OVERFLOW, 0); break; }
                    if constexpr (L >= 2) o[nf++] = ((uint64_t)m.v[1] << 32) | m.v[0];
                    else                  o[nf++] = (uint64_t)m.v[0];
                    continue;
                }
                if (mz_sprp2<L>(&m)) { finish(CF_DEAD, 0); break; }
                cv = 0; mode = 2;
                if (cv == budget) finish(CF_INCOMPLETE, nf + sp);  /* budget 0 */
            }
            const unsigned need = __ballot_sync(wm, mode == 0 && !exhausted);
            if (!need) break;
            const int leader = __ffs(need) - 1;
            uint32_t base = 0;
            if ((int)lane == leader) base = atomicAdd(next, (uint32_t)__popc(need) / G);
            base = __shfl_sync(wm, base, leader);
            if ((need >> lane) & 1u) {         /* a group's lanes agree: whole groups */
                const uint64_t ii = (uint64_t)ibeg + base
                                  + (uint32_t)__popc(need & ((1u << gbase) - 1u)) / G;
                if (ii >= hi) exhausted = 1;
                else {
                    t = sel[(uint32_t)ii];
                    if (status[t] == CF_INCOMPLETE) {   /* else: refill again */
                        st[0] = n[t]; sp = 1; nf = 0; acc = 0; mode = 1;
                    }
                }
            }
        }
        /* Here every lane is at a curve (mode 2) or out of records (mode 0). */
        if (!__any_sync(wm, mode == 2)) break;
        if (mode == 2) {           /* one curve per lane: the group's cv + gj */
            mz<L> g, h;
            const uint32_t mycv = cv + gj;
            uint64_t a = 0;          /* this curve's work (mz_ecm only adds) */
            int found = 0;
            if (mycv < budget)
                found = mz_ecm<L, STAGE2>(&g, &m, c0 * 1000u + mycv + 6u, prac,
                                          nprac, s2mask, s2vmin, s2nv, &a, s_bx, tid);
            /* Commit the lowest curve that split and count work up to it. */
            const unsigned fm = (__ballot_sync(gm, found) >> gbase) & ((1u << G) - 1u);
            const uint32_t jw = fm ? (uint32_t)(__ffs(fm) - 1) : G - 1u;
            uint64_t v = (gj <= jw) ? a : 0;
            for (uint32_t off = G >> 1; off; off >>= 1) v += __shfl_xor_sync(gm, v, off, G);
            acc += v;
            if (fm) {
                #pragma unroll
                for (int i = 0; i < L; i++) g.v[i] = __shfl_sync(gm, g.v[i], jw, G);
                mz_divexact<L>(&h, &m, &g);
                if (sp + 2 > CF_MAXFAC) finish(CF_OVERFLOW, 0);
                else { st[sp++] = g; st[sp++] = h; mode = 1; }
            } else if ((cv += G) >= budget) {
                finish(CF_INCOMPLETE, nf + sp);
            }
        }
    }
}

/* Flag the jobs a round still has to run, and pack their indices. Rebuilt
 * before every round, so round r+1 sees only what round r left unresolved --
 * which on the algebraic side is where the requeue cost actually lives. */
__global__ void k_cof_selflags(uint32_t n, const uint8_t *__restrict st,
                               uint32_t *__restrict flag,
                               const uint8_t *__restrict part, int only_part)
{
    const uint64_t stride = bench_grid_stride_x();
    for (uint64_t tt = bench_grid_thread_x(); tt < n; tt += stride) {
        const uint32_t t = (uint32_t)tt;
        flag[t] = (st[t] == CF_INCOMPLETE && (!only_part || part[t])) ? 1u : 0u;
    }
}

__global__ void k_cof_selscatter(uint32_t n, const uint32_t *__restrict flag,
                                 const uint32_t *__restrict off,
                                 uint32_t *__restrict sel, uint32_t *__restrict nsel)
{
    const uint64_t stride = bench_grid_stride_x();
    for (uint64_t tt = bench_grid_thread_x(); tt < n; tt += stride) {
        const uint32_t t = (uint32_t)tt;
        if (flag[t]) sel[off[t]] = t;
        if (t == n - 1) *nsel = off[t] + flag[t];
    }
}

/* ---- the one batch executor -------------------------------------------- *
 *
 * There used to be two of these: `cf_run_side` for the standalone `--cofac`
 * batch and the loop inside `cofq_flush` for the inline cross-q queue. They
 * diverged in exactly the way duplicated schedulers do -- the standalone one
 * grew ECM support and never got per-round compaction, the inline one grew
 * compaction and never received the ECM configuration, so `--cof-ecm` silently
 * ran rho on the production path for as long as both existed. Neither defect
 * was visible from inside its own path.
 *
 * So the schedule lives in one place now, parameterised by the two things that
 * actually differ between callers: which method, and how much of it.
 */
/* One side's ECM plan on the device: stage 1's PRAC Lucas-chain opcodes up to
 * B1 and the D=60 stage-2 mask for (B1, B2]. One per side since finding 126 --
 * a 2LP side next to a 3LP one needs about half the 3LP side's B1 -- and shared
 * by the inline queue and the standalone --cofac path, which used to build one
 * plan each, inline. */
typedef struct {
    uint32_t  b1, b2;
    uint8_t  *d_prac;
    uint32_t  nprac, ns;
    uint8_t  *d_s2mask;
    uint32_t  s2vmin, s2nv;
} cf_ecm_dev_t;

typedef struct {
    int      method;        /* 0 = Pollard-Brent rho, 1 = ECM                */
    int      rounds;
    uint32_t budget;        /* rho iterations in round 0; doubles each round */
    uint32_t curves;        /* ECM curves attempted per round                */
    /* This side's plan, by pointer so that no caller copies its fields: four
     * hand copies of them is how one side would end up with the other's. */
    const cf_ecm_dev_t *ecm;
    /* THE ABORT RULE (finding 126): from round `abort_after` on (0-based, so
     * the first abort_after rounds run every unresolved record), only records
     * that have split at least once in some earlier round are run again. 0 =
     * never. Set only on a 3LP ECM side: there a record that has found nothing
     * in a round goes on to split ~0.1% of the time and one that has found a
     * factor 22-44%, while a 2LP side's unsplit records split ~60% of the time
     * and must keep every round. Records dropped by it stay CF_INCOMPLETE and
     * are counted as stuck, which is what they are. */
    int      abort_after;
    /* Records per launch. ALWAYS A CONCRETE COUNT, never a sentinel: a value
     * at or above the batch means one launch (the original behaviour,
     * bit-for-bit), and callers with nothing to say pass UINT32_MAX rather
     * than 0. cfg.cof_chunk's 0 means AUTO and is resolved by cofq_flush
     * before it ever reaches this struct, so the two zeros are not the same
     * zero and this one has no special meaning at all.
     *
     * WHY THIS EXISTS: a round's launch duration is set by its parameters, not
     * by any clock -- rho's round r runs `budget << r` iterations and ECM runs
     * `curves` curves, both over every selected record. A slow device takes
     * proportionally longer for the identical launch and eventually crosses the
     * host's GPU watchdog, which kills it: cudaErrorLaunchTimeout ("the launch
     * timed out and was terminated") on Windows/NVIDIA, the vaguer
     * "unspecified launch failure" on AMD. Both were seen in the field on
     * slower volunteer hardware, reported at cofq_flush's sync because that is
     * where an async launch failure first surfaces, not where it happened.
     *
     * WHY THE RECORD AXIS AND NOT THE WORK AXIS: every record's split (rho's
     * mz_split call, or its lane in k_cofac_ecm) is independent and is left
     * completely untouched by this, so splitting the compacted list cannot
     * change a single result -- the golden test's exact relation counts hold
     * by construction. Chunking the OTHER axes cannot say that: sigma is
     * `c0*1000 + cv + 6` and the split restarts its factor stack from the
     * original cofactor at every launch, so a curve sub-range makes a
     * later chunk restart the top composite with sigmas that cannot split it,
     * and capping rho's budget moves the rho constant. Both change which
     * sequences run.
     *
     * WHY IT IS FREE WHERE IT IS NEEDED: the grid is multiProcessorCount*6
     * blocks. On a small device (6 CUs -> 9,216 threads) a 131,072-record batch
     * is ~14 records per thread, so quartering it still leaves every thread
     * loaded. On a large one (128 SMs -> 196,608 threads) the grid already
     * exceeds the batch, and chunking would only idle threads -- which is why
     * the default is one launch and a caller opts in. */
    uint32_t chunk;
} cf_sched_t;

/* Scratch for the per-round compaction. The caller owns it because the inline
 * queue already has these buffers allocated once per band and should not
 * reallocate them per flush. */
typedef struct {
    uint32_t *d_flag, *d_off, *d_bsum, *d_sel, *d_nsel;
    uint8_t  *d_part;   /* per record: has split at least once (abort rule) */
    /* k_cofac_ecm's record counter, cleared before every ECM launch. Both
     * callers point it at the second word of d_nsel's allocation (two words:
     * the round's live count, then this), so it needs no buffer of its own. */
    uint32_t *d_next;
} cf_work_t;

/* Run one side of one batch to exhaustion of its round budget. Records that
 * remain CF_INCOMPLETE are requeued into the next round with a different rho
 * constant (or a fresh band of ECM sigmas) and, for rho, twice the budget --
 * so an exhausted budget is never turned into a proof of anything. */
/* A LAUNCH-DURATION SAFETY VALVE (2026-09-17).
 *
 * COF_CHUNK_TARGET_MS is compared against `stage` -- a whole side's device
 * time summed over every round and slice -- which is tens of times the target
 * at ANY chunk size, so the descent test is always true and the chunk simply
 * parks at cof_chunk_floor(). That was believed harmless because the floor is
 * one record per thread, i.e. a full grid.
 *
 * It is not harmless on a slow GPU. A field 980 Ti (22 SMs) parked at exactly
 * 22*6*256 = 33,792 records and the launch exceeded Windows' 2 s TDR:
 *
 *   cofactor chunk: 33792 records/launch, 4 launches per round
 *   CUDA cudaDeviceSynchronize(): the launch timed out and was terminated
 *
 * The controller was already trying to save itself; its own floor stopped it.
 * A TDR reset then destroys the context -- every later call reports the same
 * error -- so there is no recovering in process, and prevention has to be
 * complete.
 *
 * So the floor stops being an absolute clamp and becomes a preference: it
 * still holds when nothing is wrong, and an over-bound LAUNCH may descend past
 * it to COF_CHUNK_HARD_FLOOR. Descent is driven by a measured launch, never by
 * `stage`, because an always-true test cannot tell a slow device from a fast
 * one.
 *
 * THIS IS ONE-WAY, AND DELIBERATELY SO. A host whose launches are already
 * under the bound never steers and behaves exactly as before -- the growth
 * path is untouched. The authoritative build does not get a new opinion about
 * healthy hardware out of a bug fix for sick hardware.
 *
 * 1000 ms is chosen against the 2 s Windows TDR default with 2x margin, not
 * measured: nobody has established where any particular driver gives up.
 * Metal's own bound is a different number for a different watchdog. */
#ifndef COF_LAUNCH_TARGET_MS
#define COF_LAUNCH_TARGET_MS  1000.0f
#endif
#ifndef COF_CHUNK_HARD_FLOOR
#define COF_CHUNK_HARD_FLOOR  1024u
#endif

/* One launch, bracketed, so the valve above has something real to read. An
 * event record forces ordering, so this measures the FIRST slice of the first
 * round and nothing else; the rest of the flush is untouched. thread_local
 * alongside g_cof_stream so concurrent threads cannot alias pk0/pk1 frames. */
typedef struct { cudaEvent_t a, b; int armed, fired; uint32_t slice; int width; } cof_peak_t;
static thread_local cof_peak_t *g_cof_peak;

/* The stream the cross-q queue's flush runs on. 0 is the legacy default
 * stream and the original, fully synchronous behaviour. --cof-async sets it
 * to a non-blocking stream so a flush, driven from its own host thread,
 * overlaps the sieving of the next special-q. Everything a flush launches,
 * records, copies or waits on goes through it; see cof_sync and cof_d2h,
 * which fall back to the legacy forms when it is 0 so that the inline path
 * is bit-for-bit what it was.
 *
 * thread_local, because the flush thread is handed the value explicitly:
 * a new thread starts with 0, which would put its kernels on the default
 * stream while the host waited on the other one. */
static thread_local cudaStream_t g_cof_stream = 0;

/* This thread's stream, never the device: under --q-pipeline the next
 * special-q is sieving on another stream that a device-wide sync would wait
 * out (finding 108). With nothing else in flight the two are the same wait. */
static cudaError_t cof_sync(void)
{
    return cudaStreamSynchronize(g_cof_stream ? g_cof_stream : 0);
}

static cudaError_t cof_d2h(void *dst, const void *src, size_t n)
{
    if (!g_cof_stream) return cudaMemcpy(dst, src, n, cudaMemcpyDeviceToHost);
    cudaError_t e = cudaMemcpyAsync(dst, src, n, cudaMemcpyDeviceToHost,
                                    g_cof_stream);
    return e != cudaSuccess ? e : cudaStreamSynchronize(g_cof_stream);
}

template <int L>
static void cf_run_rounds_stream(const mz<L> *d_n, mz<L> lim2, uint32_t lpb, uint32_t n,
                                 uint8_t *d_status, uint64_t *d_fac, uint8_t *d_nfac,
                                 const cf_sched_t *S, const cf_work_t *W,
                                 unsigned long long *d_iters, int blocks, int threads,
                                 cudaStream_t stream, cof_peak_t *peak,
                                 uint32_t max_live = 0u)
{
    const uint32_t nb = (n + TD_SCAN_BLK - 1) / TD_SCAN_BLK;
    const uint32_t live_bound = (max_live && max_live < n) ? max_live : n;
    if (!n) return;
    /* Zeroed per side per batch, on the stream every launch here uses. NULL
     * -- nothing written -- unless the rule can actually fire. */
    uint8_t *part = (S->abort_after && S->abort_after < S->rounds) ? W->d_part : NULL;
    if (part) cudaMemsetAsync(part, 0, n, stream);
    /* Clamped, not passed through: k_cofac's __launch_bounds__ makes
     * COFAC_THREADS_MAX a hard ceiling, and --threads may be wider for the
     * other kernels. The stride loop covers [ibeg, iend) at any width. */
    const int kth = (threads < COFAC_THREADS_MAX) ? threads : COFAC_THREADS_MAX;
    /* The lanes the ECM kernel can run at once: resident blocks per SM from
     * the occupancy query, times the SMs, capped by the grid. k_cofac_ecm
     * gives each record G lanes while live * G fits in them (finding 175). */
    uint32_t rlanes = 0;
    if (S->method) {
        int dev = 0, nsm = 0, nbk = 0;
        cudaError_t qe = cudaGetDevice(&dev);
        if (qe == cudaSuccess)
            qe = cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, dev);
        if (qe == cudaSuccess)
            qe = S->ecm->s2nv
               ? cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nbk, k_cofac_ecm<L, 1>, kth, 0)
               : cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nbk, k_cofac_ecm<L, 0>, kth, 0);
        if (qe != cudaSuccess) {
            /* G = 1 then, which is correct, just slower in the late rounds.
             * Clear the error: the caller's cudaGetLastError() after this
             * function would otherwise report it as a failed launch. */
            (void)cudaGetLastError();
            nsm = nbk = 0;
        }
        long long res = (long long)nsm * nbk;
        if (res > blocks) res = blocks;
        if (res > 0) rlanes = (uint32_t)(res * kth);
    }
    for (int r = 0; r < S->rounds; r++) {
        /* Ordered prefix scan, not an atomic append: the job order is then a
         * function of the status array alone and the output stays reproducible
         * byte for byte. Three small kernels over the batch -- microseconds
         * against a stage that runs for tens of milliseconds. */
        k_cof_selflags<<<blocks, threads, 0, stream>>>(n, d_status, W->d_flag, part,
                                                       part && r >= S->abort_after);
        k_scan_pass1<<<nb, TD_SCAN_BLK, 0, stream>>>(W->d_flag, n, W->d_off, W->d_bsum);
        k_scan_pass2<<<1, TD_SCAN2_THREADS, 0, stream>>>(W->d_bsum, nb);
        k_scan_pass3<<<nb, TD_SCAN_BLK, 0, stream>>>(W->d_off, n, W->d_bsum);
        k_cof_selscatter<<<blocks, threads, 0, stream>>>(n, W->d_flag, W->d_off,
                                                         W->d_sel, W->d_nsel);
        /* One launch per record slice. chunk 0 (or any value covering the
         * batch) gives exactly one launch over [0, live_bound) -- the original
         * single launch, same grid, same arguments -- so the default path is
         * unchanged. Slices are cut against live_bound rather than the device
         * live count because the count lives on the device; see k_cofac. */
        uint32_t step = (S->chunk < live_bound) ? S->chunk : live_bound;
        if (!step) step = live_bound;   /* b += 0 would never terminate */
        for (uint32_t b = 0; b < live_bound; b += step) {
            const uint32_t e = (live_bound - b > step) ? b + step : live_bound;
            /* The flush's worst-case launch; see the safety valve above. */
            const int _peak = (r == 0 && b == 0 && peak && peak->armed);
            /* k_cofac_ecm hands out [b, e) from this counter, so every launch
             * starts it from zero. Same stream as the launch. */
            if (S->method) cudaMemsetAsync(W->d_next, 0, sizeof(uint32_t), stream);
            if (_peak) cudaEventRecord(peak->a, stream);
            if (S->method) {
                if (S->ecm->s2nv)
                    k_cofac_ecm<L, 1><<<blocks, kth, 0, stream>>>(
                        d_n, lim2, lpb, (uint32_t)(r + 1), S->curves,
                        W->d_sel, W->d_nsel, W->d_next, d_status, d_fac, d_nfac,
                        d_iters, S->ecm->d_prac, S->ecm->nprac, S->ecm->d_s2mask,
                        S->ecm->s2vmin, S->ecm->s2nv, b, e, part, rlanes);
                else
                    k_cofac_ecm<L, 0><<<blocks, kth, 0, stream>>>(
                        d_n, lim2, lpb, (uint32_t)(r + 1), S->curves,
                        W->d_sel, W->d_nsel, W->d_next, d_status, d_fac, d_nfac,
                        d_iters, S->ecm->d_prac, S->ecm->nprac, NULL, 0, 0,
                        b, e, part, rlanes);
            } else {
                k_cofac<L, 0, 0><<<blocks, kth, 0, stream>>>(
                    d_n, lim2, lpb, (uint32_t)(r + 1), S->budget << r,
                    W->d_sel, W->d_nsel, d_status, d_fac, d_nfac, d_iters,
                    NULL, 0, NULL, 0, 0, b, e, part);
            }
            if (_peak) {
                cudaEventRecord(peak->b, stream);
                peak->armed = 0; peak->fired = 1;
                peak->slice = e; peak->width = L;
            }
        }
    }
}

template <int L>
static void cf_run_rounds(const mz<L> *d_n, mz<L> lim2, uint32_t lpb, uint32_t n,
                          uint8_t *d_status, uint64_t *d_fac, uint8_t *d_nfac,
                          const cf_sched_t *S, const cf_work_t *W,
                          unsigned long long *d_iters, int blocks, int threads)
{
    cf_run_rounds_stream<L>(d_n, lim2, lpb, n, d_status, d_fac, d_nfac,
                            S, W, d_iters, blocks, threads, g_cof_stream, g_cof_peak);
}

/* lim^2 at a given width, or -1 if it does not fit.
 *
 * ONE copy, called by both the inline queue and the standalone --cofac path.
 * It was written out twice, and the comment below argued that keeping it next
 * to the instantiation is what stops it drifting from the splitter -- an
 * argument that only holds while there is one such place. lim2 is the
 * "prime by size" threshold and a wrong one accepts composites as prime, so
 * the two paths disagreeing about it is exactly the failure to design out. */
template <int L> static int cf_lim2(mz<L> *out, uint64_t lim)
{
    bench_u128_t v = bench_mul_u64_wide(lim, lim);

    for (int i = 0; i < L; i++)
        out->v[i] = bench_u128_take32(&v);

    if (bench_u128_nonzero(v)) {
        fprintf(stderr, "  cofac: lim^2 does not fit %d limbs\n", L);
        return -1;
    }
    return 0;
}

/* Runtime-width entry to the above.
 *
 * The queue stores its cofactors as RAW LIMBS, because the stride is a
 * per-side run-time choice and `mz<3>` and `mz<4>` are different types with
 * different strides; this is the one place that turns raw limbs back into a
 * typed `mz<L>*`, so the reinterpret_cast lives here and nowhere else. lim^2
 * is computed at the same width for the same reason -- a 3-limb lim2 handed to
 * a 4-limb splitter reads one limb of garbage as the top of the "prime by
 * size" threshold, and a wrong threshold accepts composites as primes.
 *
 * Returns -1 for a width this build does not contain, which is a configuration
 * error the caller must report rather than silently narrow: narrowing is
 * exactly the truncation the width machinery exists to prevent. */
static int cf_run_rounds_dyn(int L, const uint32_t *d_n, uint64_t lim,
                             uint32_t lpb, uint32_t n, uint8_t *d_status,
                             uint64_t *d_fac, uint8_t *d_nfac,
                             const cf_sched_t *S, const cf_work_t *W,
                             unsigned long long *d_iters,
                             int blocks, int threads)
{
#define CF_RR(LL) do {                                                        \
        mz<LL> l2;                                                            \
        if (cf_lim2<LL>(&l2, lim)) return -1;                                 \
        cf_run_rounds<LL>((const mz<LL> *)d_n, l2, lpb, n, d_status, d_fac,   \
                          d_nfac, S, W, d_iters, blocks, threads);            \
        return 0;                                                             \
    } while (0)
    switch (L) {
    case 3: CF_RR(3);
#if CF_LMAX >= 4
    case 4: CF_RR(4);
#endif
    default: break;
    }
#undef CF_RR
    fprintf(stderr, "  cofac: this build has no %d-limb splitter"
            " (CF_LMAX = %d)\n", L, CF_LMAX);
    return -1;
}

#if CF_LMAX >= 4
/* ---- mixed-width 3/4-limb co-resident ECM (row 69) ---------------------- *
 *
 * A 4-limb algebraic side (mfba > 96, e.g. snfs301 mfba=98 or AS276 mfba=101)
 * carries 54-79% of its surviving cofactors below 2^96. mz_mul<3> accepts any
 * odd n < 2^96 (v[3] == 0) with zero local-memory spills vs L=4's spills (~1.43x
 * faster per work unit), and gives bit-identical split factors and work counts.
 *
 * Running L=3 and L=4 sequentially on one stream regresses (+3% to +13%): it
 * drops sub-batches into k_cofac_ecm's 0.5*rlanes < live < rlanes dead zone
 * (G = 1 on an underfilled wave) and doubles late-round tails. Running both
 * concurrently on two non-blocking streams with SM-matched block budgets lets
 * a zero-spill L=3 block (24 KB SMEM) share every SM with an L=4 block (32 KB
 * SMEM), hitting -23% to -27% algebraic ECM on snfs301 and -5% to -12% on AS276
 * with 0 diffs across status, abort flags, factors, iters and relation bytes.
 * When co-residency is unavailable (blocks < 2*nsm or occupancy < 2 blk/SM),
 * we skip partitioning altogether and run uniform 4-limb ECM.
 */
static constexpr uint8_t CF_MASKED_L3 = 0xFEu;

enum {
    CF_MIX_NONE = 0,
    CF_MIX_CORES = 1,     /* 2-stream co-resident L=3 + L=4 */
    CF_MIX_SINGLE3 = 2,   /* single-width 3-limb (all live cofactors <= 96 bits) */
    CF_MIX_SINGLE4 = 3,   /* single-width 4-limb (all live cofactors > 96 bits) */
    CF_MIX_UNIFORM4 = 4   /* uniform 4-limb fallback (co-residency unavailable) */
};

static void cf_mix_report_once(uint8_t *seen_mask, const char *who, int mode)
{
    if (!seen_mask || mode <= CF_MIX_NONE || mode > CF_MIX_UNIFORM4) return;
    const uint8_t bit = (uint8_t)(1u << mode);
    if (*seen_mask & bit) return;
    *seen_mask |= bit;
    static const char *const nm[5] = {
        "none",
        "2-stream co-resident (3+4 limbs)",
        "single-width 3-limb (all live <=96 bits)",
        "single-width 4-limb (all live >96 bits)",
        "uniform 4-limb fallback (co-residency unavailable)"
    };
    printf("  cofactor mixed-width: %s schedule: %s\n", who, nm[mode]);
}

__global__ void k_cof_part_flags3(uint32_t n, const uint8_t *__restrict st,
                                  const mz<4> *__restrict c4,
                                  uint32_t *__restrict flag3,
                                  uint32_t *__restrict d_n4)
{
    uint32_t loc4 = 0;
    const uint64_t stride = bench_grid_stride_x();
    for (uint64_t tt = bench_grid_thread_x(); tt < n; tt += stride) {
        const uint32_t t = (uint32_t)tt;
        const int live = (st[t] == CF_INCOMPLETE);
        const int fit3 = live && (c4[t].v[3] == 0u);
        flag3[t] = fit3 ? 1u : 0u;
        if (live && !fit3) loc4++;
    }
    if (d_n4 && loc4) atomicAdd(d_n4, loc4);
}

__global__ void k_cof_part_pack3(uint32_t n, uint8_t *__restrict st,
                                 const mz<4> *__restrict c4,
                                 const uint32_t *__restrict flag3,
                                 const uint32_t *__restrict off3,
                                 mz<3> *__restrict c3, uint32_t *__restrict map3,
                                 uint8_t *__restrict st3, uint8_t *__restrict nsp3,
                                 uint32_t *__restrict d_n3)
{
    const uint64_t stride = bench_grid_stride_x();
    for (uint64_t tt = bench_grid_thread_x(); tt < n; tt += stride) {
        const uint32_t t = (uint32_t)tt;
        if (flag3[t]) {
            const uint32_t p = off3[t];
            mz<3> v;
            v.v[0] = c4[t].v[0];
            v.v[1] = c4[t].v[1];
            v.v[2] = c4[t].v[2];
            c3[p] = v;
            map3[p] = t;
            st3[p] = CF_INCOMPLETE;
            nsp3[p] = 0u;
            st[t] = CF_MASKED_L3;
        }
        if (t == n - 1u) *d_n3 = off3[t] + flag3[t];
    }
}

__global__ void k_cof_part_unpack3(uint32_t n3, const uint32_t *__restrict map3,
                                   const uint8_t *__restrict st3,
                                   const uint64_t *__restrict sp3,
                                   const uint8_t *__restrict nsp3,
                                   const uint8_t *__restrict part3,
                                   const unsigned long long *__restrict iters3,
                                   uint8_t *__restrict st,
                                   uint64_t *__restrict sp,
                                   uint8_t *__restrict nsp,
                                   uint8_t *__restrict part,
                                   unsigned long long *__restrict iters)
{
    const uint64_t stride = bench_grid_stride_x();
    for (uint64_t pp = bench_grid_thread_x(); pp < n3; pp += stride) {
        const uint32_t p = (uint32_t)pp;
        const uint32_t t = map3[p];
        const uint8_t s = st3[p];
        st[t] = s;
        if (part && part3) part[t] = part3[p];
        if (iters && iters3) iters[t] = iters3[p];
        if (s == CF_OK) {
            const uint8_t k = nsp3[p];
            nsp[t] = k;
            for (uint32_t i = 0; i < k; i++)
                sp[(size_t)t * CF_MAXFAC + i] = sp3[(size_t)p * CF_MAXFAC + i];
        }
    }
}

typedef struct {
    int ready;
    uint32_t cap;
    int nsm;
    mz<3> *d_c3;
    uint32_t *d_map3;
    uint8_t *d_st3, *d_nsp3;
    uint64_t *d_sp3;
    cf_work_t W3;
    uint32_t *d_counts, *h_counts;   /* [0]=n3, [1]=n4 */
    unsigned long long *d_iters3;    /* optional: standalone --cofac only */
    cudaStream_t s3, s4;
    cudaEvent_t ev_fork, ev_j3, ev_j4;
} cf_mix_t;

static void cf_mix_free(cf_mix_t *M)
{
    if (!M) return;
    cudaFree(M->d_c3); cudaFree(M->d_map3);
    cudaFree(M->d_st3); cudaFree(M->d_nsp3); cudaFree(M->d_sp3);
    cudaFree(M->W3.d_flag); cudaFree(M->W3.d_off); cudaFree(M->W3.d_bsum);
    cudaFree(M->W3.d_sel); cudaFree(M->W3.d_nsel); cudaFree(M->W3.d_part);
    cudaFree(M->d_counts);
    if (M->h_counts) cudaFreeHost(M->h_counts);
    cudaFree(M->d_iters3);
    if (M->s3) cudaStreamDestroy(M->s3);
    if (M->s4) cudaStreamDestroy(M->s4);
    if (M->ev_fork) cudaEventDestroy(M->ev_fork);
    if (M->ev_j3) cudaEventDestroy(M->ev_j3);
    if (M->ev_j4) cudaEventDestroy(M->ev_j4);
    memset(M, 0, sizeof(*M));
}

static int cf_mix_init(cf_mix_t *M, uint32_t cap, int need_iters)
{
    const uint32_t nb = (cap + TD_SCAN_BLK - 1u) / TD_SCAN_BLK;
    int dev = 0;
    memset(M, 0, sizeof(*M));
    if (!cap) return 0;
    M->cap = cap;
#define CF_MIX_CK(x) do {                                                     \
        cudaError_t _e = (x);                                                 \
        if (_e != cudaSuccess) {                                              \
            (void)cudaGetLastError();                                         \
            fprintf(stderr, "  cofac: mixed-width scratch alloc failed (%s);" \
                    " falling back to uniform 4-limb\n",                      \
                    cudaGetErrorString(_e));                                  \
            cf_mix_free(M);                                                   \
            (void)cudaGetLastError();                                         \
            return -1;                                                        \
        }                                                                     \
    } while (0)
    CF_MIX_CK(cudaGetDevice(&dev));
    CF_MIX_CK(cudaDeviceGetAttribute(&M->nsm, cudaDevAttrMultiProcessorCount, dev));
    CF_MIX_CK(cudaMalloc(&M->d_c3, (size_t)cap * sizeof(mz<3>)));
    CF_MIX_CK(cudaMalloc(&M->d_map3, (size_t)cap * 4));
    CF_MIX_CK(cudaMalloc(&M->d_st3, cap));
    CF_MIX_CK(cudaMalloc(&M->d_nsp3, cap));
    CF_MIX_CK(cudaMalloc(&M->d_sp3, (size_t)cap * CF_MAXFAC * 8));
    CF_MIX_CK(cudaMalloc(&M->W3.d_flag, (size_t)cap * 4));
    CF_MIX_CK(cudaMalloc(&M->W3.d_off, (size_t)cap * 4));
    CF_MIX_CK(cudaMalloc(&M->W3.d_bsum, (size_t)nb * 4));
    CF_MIX_CK(cudaMalloc(&M->W3.d_sel, (size_t)cap * 4));
    CF_MIX_CK(cudaMalloc(&M->W3.d_nsel, 8));
    CF_MIX_CK(cudaMalloc(&M->W3.d_part, cap));
    M->W3.d_next = M->W3.d_nsel + 1;
    CF_MIX_CK(cudaMalloc(&M->d_counts, 8));
    CF_MIX_CK(cudaHostAlloc((void **)&M->h_counts, 8, cudaHostAllocDefault));
    if (need_iters) CF_MIX_CK(cudaMalloc(&M->d_iters3, (size_t)cap * 8));
    CF_MIX_CK(cudaStreamCreateWithFlags(&M->s3, cudaStreamNonBlocking));
    CF_MIX_CK(cudaStreamCreateWithFlags(&M->s4, cudaStreamNonBlocking));
    CF_MIX_CK(cudaEventCreateWithFlags(&M->ev_fork, cudaEventDisableTiming));
    CF_MIX_CK(cudaEventCreateWithFlags(&M->ev_j3, cudaEventDisableTiming));
    CF_MIX_CK(cudaEventCreateWithFlags(&M->ev_j4, cudaEventDisableTiming));
#undef CF_MIX_CK
    M->ready = 1;
    return 0;
}

static int cf_run_rounds_mixed(const mz<4> *d_n, uint64_t lim, uint32_t lpb, uint32_t n,
                               uint8_t *d_status, uint64_t *d_fac, uint8_t *d_nfac,
                               const cf_sched_t *S, const cf_work_t *W,
                               cf_mix_t *M, unsigned long long *d_iters,
                               int blocks, int threads,
                               cof_peak_t *pk4, cof_peak_t *pk3,
                               int *mode_out = NULL)
{
    /* Every parent-stream operation below runs on g_cof_stream, not the
     * default stream. Under --cof-async this function is reached from
     * cofq_flush on the flush thread, and a flush must not launch on the
     * stream the q loop is sieving on, nor sync it out from under it.
     * g_cof_stream is thread_local and 0 off the flush thread, so inline
     * callers are unchanged. M->s3 and M->s4 stay as this function's own
     * child streams, forked from and joined back to g_cof_stream. */
    if (mode_out) *mode_out = CF_MIX_NONE;
    if (!n) return 0;
    mz<4> lim2_4;
    if (cf_lim2<4>(&lim2_4, lim)) return -1;

    const int kth = (threads < COFAC_THREADS_MAX) ? threads : COFAC_THREADS_MAX;
    /* Decide co-residency BEFORE partitioning: running L=3 then L=4
     * sequentially on one stream regresses (+3% to +13% on AS276), so when
     * co-residency is unavailable (e.g. blocks < 2*nsm or occupancy < 2 blk/SM)
     * run uniform 4-limb ECM over the whole batch without scanning/packing. */
    int nbk3 = 0, nbk4 = 0;
    {
        cudaError_t q3 = S->ecm->s2nv
            ? cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nbk3, k_cofac_ecm<3, 1>, kth, 0)
            : cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nbk3, k_cofac_ecm<3, 0>, kth, 0);
        cudaError_t q4 = S->ecm->s2nv
            ? cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nbk4, k_cofac_ecm<4, 1>, kth, 0)
            : cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nbk4, k_cofac_ecm<4, 0>, kth, 0);
        if (q3 != cudaSuccess || q4 != cudaSuccess) { (void)cudaGetLastError(); nbk3 = nbk4 = 0; }
    }
    const int can_cores = (M->nsm > 0 && nbk3 >= 2 && nbk4 >= 2 && blocks >= M->nsm * 2);
    if (!can_cores) {
        if (mode_out) *mode_out = CF_MIX_UNIFORM4;
        cf_run_rounds_stream<4>(d_n, lim2_4, lpb, n, d_status, d_fac, d_nfac,
                                S, W, d_iters, blocks, threads, g_cof_stream, pk4);
        return CUDA_CHECKED(cudaGetLastError()) ? -1 : 0;
    }

    mz<3> lim2_3;
    if (cf_lim2<3>(&lim2_3, lim)) return -1;

    const uint32_t nb4 = (n + 1023u) >> 10;
    const int use_part = (S->abort_after && S->abort_after < S->rounds && W->d_part);

    if (CUDA_CHECKED(cudaMemsetAsync(M->d_counts, 0, 8, g_cof_stream))) return -1;
    k_cof_part_flags3<<<blocks, threads, 0, g_cof_stream>>>(n, d_status, d_n, M->W3.d_flag,
                                                            M->d_counts + 1);
    k_scan_pass1_v4<<<nb4, TD_SCAN_BLK, 0, g_cof_stream>>>(M->W3.d_flag, n, M->W3.d_off, M->W3.d_bsum);
    k_scan_pass2<<<1, TD_SCAN2_THREADS, 0, g_cof_stream>>>(M->W3.d_bsum, nb4);
    k_scan_pass3_v4<<<nb4, TD_SCAN_BLK, 0, g_cof_stream>>>(M->W3.d_off, n, M->W3.d_bsum);
    k_cof_part_pack3<<<blocks, threads, 0, g_cof_stream>>>(n, d_status, d_n, M->W3.d_flag,
                                                           M->W3.d_off, M->d_c3, M->d_map3,
                                                           M->d_st3, M->d_nsp3, M->d_counts);
    if (CUDA_CHECKED(cudaMemcpyAsync(M->h_counts, M->d_counts, 8,
                                     cudaMemcpyDeviceToHost, g_cof_stream)) ||
        CUDA_CHECKED(cudaStreamSynchronize(g_cof_stream)))
        return -1;

    const uint32_t hn3 = M->h_counts[0];
    const uint32_t hn4 = M->h_counts[1];
    unsigned long long *it3 = (d_iters && M->d_iters3) ? M->d_iters3 : NULL;

    if (!hn3 && !hn4) {
        if (use_part && CUDA_CHECKED(cudaMemsetAsync(W->d_part, 0, n, g_cof_stream))) return -1;
        return 0;
    }
    if (hn3 && !hn4) {
        if (mode_out) *mode_out = CF_MIX_SINGLE3;
        if (use_part && CUDA_CHECKED(cudaMemsetAsync(W->d_part, 0, n, g_cof_stream))) return -1;
        if (it3 && CUDA_CHECKED(cudaMemsetAsync(it3, 0, (size_t)hn3 * 8, g_cof_stream))) return -1;
        cf_run_rounds_stream<3>(M->d_c3, lim2_3, lpb, hn3, M->d_st3, M->d_sp3, M->d_nsp3,
                                S, &M->W3, it3, blocks, threads, g_cof_stream, pk3);
        k_cof_part_unpack3<<<blocks, threads, 0, g_cof_stream>>>(
            hn3, M->d_map3, M->d_st3, M->d_sp3, M->d_nsp3,
            use_part ? M->W3.d_part : NULL, it3,
            d_status, d_fac, d_nfac, use_part ? W->d_part : NULL, d_iters);
        return CUDA_CHECKED(cudaGetLastError()) ? -1 : 0;
    }
    if (!hn3 && hn4) {
        if (mode_out) *mode_out = CF_MIX_SINGLE4;
        cf_run_rounds_stream<4>(d_n, lim2_4, lpb, n, d_status, d_fac, d_nfac,
                                S, W, d_iters, blocks, threads, g_cof_stream, pk4, hn4);
        return CUDA_CHECKED(cudaGetLastError()) ? -1 : 0;
    }

    /* Both widths live and co-residency confirmed above: 2-stream co-resident. */
    if (mode_out) *mode_out = CF_MIX_CORES;
    {
        const int b1 = M->nsm;
        const int b2 = M->nsm * 2;
        int b3 = b1, b4 = b1, s4_first = 0;
        if ((uint64_t)hn3 * 100ull > (uint64_t)hn4 * 200ull) {
            /* L=3 dominates (e.g. snfs301 ~79% L=3): 1 blk/SM L=4 first, 2 blk/SM L=3 second */
            b3 = b2; b4 = b1; s4_first = 1;
        } else if ((uint64_t)hn4 * 145ull > (uint64_t)hn3 * 250ull) {
            /* L=4 dominates: 1 blk/SM L=3 first, 2 blk/SM L=4 second */
            b3 = b1; b4 = b2; s4_first = 0;
        } else {
            /* Balanced ~40-65% L=3 (e.g. AS276): 1 blk/SM each avoids 2x L=4 spill contention */
            b3 = b1; b4 = b1; s4_first = 0;
        }
        if (CUDA_CHECKED(cudaEventRecord(M->ev_fork, g_cof_stream)) ||
            CUDA_CHECKED(cudaStreamWaitEvent(M->s3, M->ev_fork, 0)) ||
            CUDA_CHECKED(cudaStreamWaitEvent(M->s4, M->ev_fork, 0)))
            return -1;
        if (it3 && CUDA_CHECKED(cudaMemsetAsync(it3, 0, (size_t)hn3 * 8, M->s3))) return -1;
        if (s4_first) {
            cf_run_rounds_stream<4>(d_n, lim2_4, lpb, n, d_status, d_fac, d_nfac,
                                    S, W, d_iters, b4, threads, M->s4, pk4, hn4);
            cf_run_rounds_stream<3>(M->d_c3, lim2_3, lpb, hn3, M->d_st3, M->d_sp3, M->d_nsp3,
                                    S, &M->W3, it3, b3, threads, M->s3, pk3);
        } else {
            cf_run_rounds_stream<3>(M->d_c3, lim2_3, lpb, hn3, M->d_st3, M->d_sp3, M->d_nsp3,
                                    S, &M->W3, it3, b3, threads, M->s3, pk3);
            cf_run_rounds_stream<4>(d_n, lim2_4, lpb, n, d_status, d_fac, d_nfac,
                                    S, W, d_iters, b4, threads, M->s4, pk4, hn4);
        }
        if (CUDA_CHECKED(cudaEventRecord(M->ev_j3, M->s3)) ||
            CUDA_CHECKED(cudaEventRecord(M->ev_j4, M->s4)) ||
            CUDA_CHECKED(cudaStreamWaitEvent(g_cof_stream, M->ev_j3, 0)) ||
            CUDA_CHECKED(cudaStreamWaitEvent(g_cof_stream, M->ev_j4, 0)))
            return -1;
    }

    k_cof_part_unpack3<<<blocks, threads, 0, g_cof_stream>>>(
        hn3, M->d_map3, M->d_st3, M->d_sp3, M->d_nsp3,
        use_part ? M->W3.d_part : NULL, it3,
        d_status, d_fac, d_nfac, use_part ? W->d_part : NULL, d_iters);
    return CUDA_CHECKED(cudaGetLastError()) ? -1 : 0;
}
#endif /* CF_LMAX >= 4 */

/* ---- the cross-q device queue ------------------------------------------ *
 *
 * A special-q produces about 1,956 joint candidates. That is nothing for this
 * GPU -- 73,728 threads at the pipeline's launch geometry -- so cofactorising
 * per special-q would run the rho kernel at 3% occupancy and pay the requeue
 * rounds on an almost empty grid. The queue exists to fix that: candidates
 * accumulate across special-q and are flushed as one batch of ~131,072, which
 * is ~67 q worth and fills the machine.
 *
 * It is also what removes the file round trip. `--candidates` writes 295 MB
 * over a 1,000-q band and the host emission of it costs ~3 ms/q; with the queue
 * resident, only the ~2% of records that become relations are ever read back.
 */

/* Overridable only for tests (DEFS, a pricing build): a smaller queue fills
 * mid-band, so qhgate.sh reaches the slabs whose k_cof_enqueue waits for the
 * host's count because the queue lacks room for their bound. */
#ifndef CQ_FLUSH
#define CQ_FLUSH  131072u        /* candidates per flush, ~67 special-q */
#endif

/* ---- auto chunk sizing -------------------------------------------------- *
 *
 * Per-launch budget. Windows' display watchdog (TDR) kills a kernel at ~2 s by
 * default and AMD's behaves comparably, so this leaves ~8x margin. The budget
 * is compared against a whole SIDE's device time, which is the sum over its
 * rounds and slices and therefore an upper bound on any single launch in it --
 * deliberately conservative, and free to be, because over-chunking costs
 * nothing on the devices that ever reach this path (see the floor below).
 */
#define COF_CHUNK_TARGET_MS   250.0f

/* B2 above which cf_ecm_dev_init warns that record chunking can no longer
 * bound a launch. A record's stage-2 work is its giant steps, ~(B2-B1)/D,
 * times the baby residues scanned at each -- and the product is ~B2 * NBABY/D,
 * which barely moves with D, while the giant-step COUNT moves with it
 * directly. So B2 is the measure that means the same thing at every D.
 *
 * Ported from origin/main 4505bb4, which was Phase 3's "re-examine at D = 60"
 * action. At D = 60 this is the SAME LINE as the 10,000 giant steps it
 * replaces (10,000 x 60 = 600,000), so nothing changes here today; what
 * changes is that moving D no longer silently moves the threshold, which is
 * exactly what happened upstream when D went 30 -> 210 and the warning began
 * firing 7x later than meant.
 *
 * 40x the derived default's B2 of ~15,000 and ~16x below the 10^7 of the one
 * configuration known to trip a watchdog; see the warning site for why this
 * is a judgement rather than a measurement.
 *
 * Compared against the SPAN stage 2 walks, b2 - cf_ecm_s2_lo(b1), and not
 * against b2: stage 2 starts at max(b1, D/2), so for the small B1 of every
 * derived configuration the two are the same to within 30, while a
 * deliberately high-B1 pair is no longer warned about work it does not do. */
#define COF_S2_B2_WATCHDOG_WARN  600000u

/* The floor is `blocks * threads`: one record per thread, and never less.
 *
 * MEASURED on an RTX 3090 (82 SMs -> 492 blocks x 256 = 125,952 threads),
 * oracle/c183, 300 q, --ecm-b1 5000 --ecm-curves 32, n=3, algebraic queue:
 *
 *      chunk   131072   65536   32768   16384
 *      ms       27.97   33.86   41.93   69.73
 *      vs off   +0.5%  +21.7%  +50.7% +150.7%
 *
 * A slice at or above the thread count costs nothing (131072 and 262144 both
 * land inside the +-1.5% spread of the unchunked arm itself). Below it the
 * cost is occupancy, not launch overhead: 1 -> 8 launches is ~35 us of launch
 * latency against a measured +42 ms, three orders of magnitude apart, so what
 * is being paid for is threads with no record to work on.
 *
 * That is also why this floor makes chunking free exactly where it is needed.
 * A 780M has 6 CUs -> 36 blocks x 256 = 9,216 threads, so slices of 9,216 are
 * still one record per thread -- fully loaded -- while cutting a 131,072-record
 * launch by 14x. The small devices that trip the watchdog subdivide for free;
 * the large ones (a 4090's 196,608 threads exceed CQ_FLUSH outright) get one
 * slice and the original code path. */
static uint32_t cof_chunk_floor(int blocks, int threads)
{
    /* The width k_cofac actually launches at (cf_run_rounds clamps it to
     * COFAC_THREADS_MAX), or the floor would promise one record per thread on
     * threads that never run. */
    if (threads > COFAC_THREADS_MAX) threads = COFAC_THREADS_MAX;
    const uint64_t f = (uint64_t)(blocks > 0 ? blocks : 1)
                     * (uint64_t)(threads > 0 ? threads : 1);
    return f > 0xffffffffull ? 0xffffffffu : (uint32_t)f;
}

/* Report the slice in effect, on first choice and on every later change.
 *
 * STDERR, unlike the j-slabbing line's stdout, and for the reason bench_main
 * already gives for the grid line: a BOINC client discards stdout with the
 * slot directory, so anything a volunteer's failure report needs to carry has
 * to be on stderr, which is uploaded. This exists to answer "what did it pick
 * on the host that died?", which is unanswerable from source alone.
 *
 * Only on change, never per flush: a long band flushes hundreds of times and
 * the value converges within a few of them. Unbounded per-event logging has
 * already produced hundreds of duplicate lines once in this project. */
static void cof_report_chunk(uint32_t chunk, uint32_t n, int pinned)
{
    const uint32_t step = (chunk && chunk < n) ? chunk : n;
    const uint32_t nl = step ? (n + step - 1) / step : 1u;
    fprintf(stderr, "  cofactor chunk: %u records/launch, %u launch%s per"
            " round over %u records (%s)\n", step, nl, nl == 1 ? "" : "es", n,
            pinned ? "pinned by --cof-chunk" : "auto");
}

static void cf_ecm_dev_free(cf_ecm_dev_t *E)
{
    if (E->d_prac) cudaFree(E->d_prac);
    if (E->d_s2mask) cudaFree(E->d_s2mask);
    memset(E, 0, sizeof(*E));
}

/* Build the plan for (b1, b2) and report it on stdout as side `side`. b2 = 0
 * leaves stage 2 off. Returns -1 on an empty plan or a device failure, with
 * nothing left allocated. */
static int cf_ecm_dev_init(cf_ecm_dev_t *E, uint32_t b1, uint32_t b2,
                           uint32_t curves, int side)
{
    uint8_t *h_prac = NULL;
    uint8_t *h_s2mask = NULL;
    memset(E, 0, sizeof(*E));
    E->b1 = b1; E->b2 = b2;
    E->nprac = cf_ecm_prac_plan(b1, b2, &h_prac, &E->ns);
    if (!E->nprac) {
        fprintf(stderr, "  cofac: empty ECM plan for B1=%u\n", b1);
        return -1;
    }
    if (CUDA_CHECKED(cudaMalloc(&E->d_prac, (size_t)E->nprac)) ||
        CUDA_CHECKED(cudaMemcpy(E->d_prac, h_prac, (size_t)E->nprac,
                                cudaMemcpyHostToDevice)))
        goto fail;
    free(h_prac); h_prac = NULL;
    if (b2) {
        if (cf_ecm_stage2_plan(b1, b2, &E->s2vmin, &h_s2mask, &E->s2nv)) {
            fprintf(stderr, "  cofac: cannot build the ECM stage-2 plan for"
                    " B1=%u B2=%u\n", b1, b2);
            goto fail;
        }
        /* s2nv == 0 is legal now: B1 below D/2 with B2 no higher than D/2
         * puts every stage-2 prime into stage 1, and the launch dispatches
         * k_cofac<L,1,0>. Nothing to upload in that case. */
        if (E->s2nv &&
            (CUDA_CHECKED(cudaMalloc(&E->d_s2mask, E->s2nv)) ||
             CUDA_CHECKED(cudaMemcpy(E->d_s2mask, h_s2mask, E->s2nv,
                                     cudaMemcpyHostToDevice))))
            goto fail;
        free(h_s2mask); h_s2mask = NULL;
    }
    printf("  cofactor queue: side %d ECM B1 = %u, %u prime powers (%u PRAC ops),"
           " B2 = %u (%u giant steps), %u curves per round\n", side, b1, E->ns,
           E->nprac, b2, E->s2nv, curves);
    /* The one thing --cof-chunk cannot bound.
     *
     * Chunking splits the RECORD list, so the smallest launch it can make
     * is one record per thread. A launch therefore never gets shorter than
     * ONE record's own splitting work, and stage 2 is where that can grow
     * without limit: the giant-step count is B2/60, so a large B2 buys a
     * per-record cost no slice size can divide.
     *
     * The auto-derived configuration is nowhere near this -- cof_auto_b1
     * returns 100..1120, so B2 is 3,000..33,600 and s2nv is ~50..560
     * giant steps -- which is why the default path needs no warning. The
     * one configuration observed to actually trip a device watchdog is
     * --ecm-b1 400000 (B2 clamped to 10^7, ~160,000 giant steps at D=60),
     * which reproducibly kills the stage-2 kernel on gfx1103 and is why
     * cofcheck.sh skips that case on HIP.
     *
     * THE THRESHOLD IS A JUDGEMENT, NOT A MEASUREMENT. The real boundary
     * is per-device and nobody has measured it; this sits well above the
     * derived default and well below the one value known to fail, and it
     * warns rather than refuses because a fast card runs these settings
     * perfectly well. Do not restate it as a supported limit. */
    /* The SPAN stage 2 actually walks, not B2 itself: it starts at
     * cf_ecm_s2_lo(b1), so a high-B1 pair does far less stage-2 work than its
     * B2 suggests. --ecm-b1 500000 --ecm-b2 700000 is ~3,300 giant steps, a
     * third of the 10,000 this threshold stands for, and warning there names
     * a figure that contradicts the warning's own reason to exist. Still
     * D-independent, which is the point of keying on a B2 scale rather than
     * on the giant-step count (see COF_S2_B2_WATCHDOG_WARN): the span is a
     * B2-scale quantity too. The subtraction is guarded because both are
     * unsigned and a plan with no stage 2 at all has b2 <= lo. */
    {
        const uint32_t s2_lo = cf_ecm_s2_lo(b1);
        const uint32_t s2_span = b2 > s2_lo ? b2 - s2_lo : 0u;
    if (s2_span > COF_S2_B2_WATCHDOG_WARN)
        fprintf(stderr, "  cofactor queue: WARNING: side %d: %u giant steps/curve"
                " x %u curves is far above the derived default (~50-560"
                " steps at B1 100-1120). --cof-chunk bounds a launch by"
                " RECORDS and cannot go below one record, so this much"
                " stage-2 work per record can still exceed a slow device's"
                " GPU watchdog and be killed mid-launch"
                " (cudaErrorLaunchTimeout, or \"unspecified launch"
                " failure\" on AMD). Lower --ecm-b2 if tasks fail that"
                " way.\n", side, E->s2nv, curves);
    }
    return 0;
fail:
    free(h_prac); free(h_s2mask);
    cf_ecm_dev_free(E);
    return -1;
}

typedef struct {
    uint32_t cap, n, rcap;
    /* The two cofactors, narrowed from the 256-bit norm residual to L0/L1
     * limbs. RAW LIMBS, not mz<L>*: the width is a per-side run-time choice
     * (see cf_limbs_for_mfb) and mz<3> and mz<4> are distinct types with
     * distinct strides, so the array cannot carry one of them in its type.
     * cf_run_rounds_dyn is the only place that casts, and k_cof_enqueue<L0,L1>
     * is the only writer.
     *
     * History worth keeping, because both defects were silent truncations of
     * exactly this array. Side 0 used to be mz<2>, which assumed the rational
     * cofactor always fit in 64 bits -- true while the special-q sat on the
     * algebraic side and the rational mfb was ~60, false for an SNFS job whose
     * hard side is the rational one (mfbr 88), and it truncated lim0^2 for any
     * rlim above 2^32. Then both sides were pinned at mz<3>, which is 96 bits
     * and covers a C194's mfba 95 but not a C208's algebraic side.
     *
     * The uniform-width argument that justified pinning both at 3 still holds
     * for the CHEAP direction -- the rational queue was 0.04 ms of a 24.49 ms
     * special-q on the c151, so narrowing side 0 buys nothing -- but it never
     * justified refusing to WIDEN side 1. Hence per-side widths, defaulting to
     * the narrowest that mfb needs. */
    uint32_t *d_c0;   uint32_t *d_c1;
    int      L0, L1;                      /* limbs per side, 3 or 4        */
    uint8_t  *d_st0,  *d_st1;             /* CF_* per side                */
    /* 64-BIT, NOT 32. These two and d_sp0/d_sp1 below hold *resulting primes*,
     * which are bounded by lpb rather than by lim -- so at lpb 33 (a C194 asks
     * for lpba 33) a uint32 stores the low 32 bits of a 33-bit prime and the
     * relation stops reconstructing its own norm. The trial-division lists
     * d_f0/d_f1 stay 32-bit on purpose: those are FACTOR-BASE primes, bounded
     * by lim, and lim is well under 2^32 even for a C208. */
    uint64_t *d_sm0,  *d_sm1;             /* residual when no split needed */
    int64_t  *d_a,    *d_b;
    uint32_t *d_f0,   *d_f1;              /* cap * TD_FMAX, FB primes < lim */
    uint8_t  *d_fn0,  *d_fn1;
    uint64_t *d_sp0,  *d_sp1;             /* cap * CF_MAXFAC split primes */
    uint8_t  *d_nsp0, *d_nsp1;
    uint32_t *d_flag, *d_off, *d_bsum, *d_idx, *d_nrel;
    uint8_t  *d_part[2];                  /* cf_work_t's, per side, cap    */
    uint32_t *d_sel, *d_nsel;             /* compacted job list per round  */
    /* Records whose residual did not fit L0/L1 limbs. Unreachable while
     * resolve_and_check_cofactor_config holds -- cof_classify has already rejected
     * anything above mfb, and mfb is refused above CF_WIDTH_BITS(L) -- so this is an
     * assertion on that chain, in the same spirit as the rcap check in
     * cofq_flush. It is one predicated OR per record and it converts the one
     * failure mode this whole width machinery exists to prevent, a silently
     * truncated cofactor, from a wrong relation into a loud stop. */
    uint32_t *d_ovf;
    /* Records per cofactor launch that auto mode settled on, carried across
     * flushes so the search is done once per band and not once per flush.
     * 0 means "not chosen yet"; cofq_init memsets the struct, so the first
     * flush picks the opening value. Ignored entirely when the operator gave
     * an explicit --cof-chunk. */
    uint32_t chunk_cur;
    /* An upper bound the LAUNCH VALVE has established, or 0 if it never fired.
     *
     * The valve may descend below cof_chunk_floor(), but the steering below it
     * clamps UP to that same floor on every flush -- and its test against
     * `stage` is always true -- so without this the valve's choice survived
     * exactly one flush and the chunk oscillated back onto the size that was
     * killing the device. Measured on a TITAN RTX: 110592 -> 75466 -> 110592
     * -> 75735 -> 110592, i.e. every second flush ran at the value the valve
     * had just rejected.
     *
     * A device whose launches are inside the bound never sets it, so nothing
     * here changes for healthy hardware.
     *
     * STRICTLY MONOTONE DOWNWARD, and permanent once set. Neither park raises
     * it -- both keep the reduction already achieved -- and nothing clears it.
     *
     * THAT PERMANENCE IS A DELIBERATE, ASYMMETRIC TRADE -- and the cost of it
     * is MUCH HIGHER THAN AN EARLIER VERSION OF THIS COMMENT CLAIMED. It said
     * "well under 1% of wall", reasoning that throughput is proportional to
     * the chunk. It is not. The expensive step on that curve is a WAVE
     * boundary: going from one k_cofac launch per round to two. cof_chunk_floor
     * below is one record per thread, so a ceiling that lands just under n
     * turns a single full-width launch into two, and the table above measures
     * that step at 27.97 -> 33.86 ms, +21% of the algebraic queue stage. Two
     * independent audits put the real range at 12-64% of the cofactor stage,
     * i.e. up to several percent of wall, not a fraction of one.
     *
     * AND THERE IS A CARD CLASS WHERE THE BASELINE COST WAS EXACTLY ZERO.
     * Where cof_chunk_floor() exceeds n -- any card with 86 or more SMs, so a
     * 4090, A100, H100, L40S, 5090 -- the baseline's descent landed above n,
     * left step = min(chunk, n) untouched, and cost nothing at all; the next
     * flush restored it. Scaling from eff (see the descent below) is what
     * makes the valve work there on a REAL overrun, and the same change is
     * what makes a SPURIOUS firing cost something where it used to cost
     * nothing. That is a regression against the baseline for that class, in
     * that case, and it is recorded here rather than buried.
     *
     * It is still the right trade, for one reason: every alternative is a
     * RELEASE path, and releasing restores the oscillation this whole
     * mechanism exists to remove -- which on the 980 Ti costs the WHOLE task,
     * not a percentage of it. A bounded throughput loss against a total loss
     * is not close, even at 64%. A release rule keyed on the descent landing
     * far below its own 0.8x aim would discriminate, but it is a fourth
     * threshold in a mechanism where the previous three were each wrong once,
     * and nobody has measured how often a healthy card actually sees a
     * >1000 ms transient. It wants field data first.
     *
     * It does not ratchet, at least: each descent shrinks the chunk, so the
     * next spurious firing needs a LARGER relative inflation than the last
     * (1.43x, then 1.97x, then 2.7x from a typical start). Self-limiting
     * rather than cumulative. */
    uint32_t chunk_ceiling;
    /* The valve's no-progress guard. chunk/launch as they were at the last
     * descent, and a latch once descending has been shown not to pay.
     *
     * The descent is proportional on the assumption that the launch is linear
     * in the chunk. Below a few thousand records it is not -- measured on a
     * 10-core M3 (plan 9z-h): the response flattens and then reverses, 1996
     * records giving 94.0 ms against 1792 giving 139.9. Without a guard the
     * valve rides all the way down to COF_CHUNK_HARD_FLOOR, paying a large
     * throughput cost in a regime where shrinking the chunk no longer shortens
     * the launch at all. Measured at an artificially low 200 ms bound on a
     * TITAN RTX: 110592 -> 14871 -> 7481 -> 4137 -> 2659, still descending.
     *
     * THE SLICE, NOT THE CHUNK. cf_run_rounds launches min(chunk, n) records,
     * and cof_chunk_floor() can exceed n outright -- a 4090's 196,608 against
     * CQ_FLUSH's 131,072, which cofac.cuh's own floor comment already notes.
     * Comparing chunk_cur across two flushes then compares two numbers that
     * produced the IDENTICAL launch, reads the equality as "descending does
     * not pay", and parks the valve one step before it would first have had
     * any effect. Recording the effective slice makes the guard compare what
     * actually ran.
     *
     * AND IT PARKS ONLY ON PROOF, not on a ratio. An earlier version gave up
     * when a descent bought under 10%, which is only sound if the response is
     * proportional; 8h documents that it is not -- there is a serial ECM-chain
     * term. With a 950 ms serial floor a 125,952 -> 80,609 descent moves
     * 1250 -> 1142 ms, under 10%, while 20,990 records would have met the
     * 1000 ms bound outright. Two measurements at different slice sizes give
     * that affine response directly, so the test is now whether the implied
     * serial floor is ITSELF over the bound -- which is the actual question. */
    uint32_t eff_prev_valve;
    float    ms_prev_valve;
    int      width_prev_valve;            /* (side << 4) | limbs of prev peak */
    int      valve_parked;
    cf_ecm_dev_t ecm[2];                  /* per side; empty on a rho side */
    uint32_t ecm_curves;
    int      abort_after[2];              /* cf_sched_t's, per side        */
    /* Method PER SIDE, 0 = Pollard-Brent rho, 1 = ECM. Per side because the
     * two sides of a real job are usually different shapes -- AS276 is
     * mfbr 64 / lpbr 33 (2LP) and mfba 101 / lpba 35 (3LP) -- and the winner
     * used to differ between them: rho by ~1.1x at 2LP, ECM by 2-4x at 3LP
     * (RESULTS finding 70). Since the PTX arithmetic ECM wins both (finding
     * 125) and the default is ECM on both sides, but --cof-rho and A/B runs
     * still need the two to be independent. */
    int meth[2];
    int mixed[2];                         /* 1 = mixed 3/4-limb ECM (row 69) */
#if CF_LMAX >= 4
    cf_mix_t mix;
    uint8_t  mix_seen[2];                 /* bitmask of reported schedules */
#endif
    double ms_rat, ms_alg, ms_host;
    unsigned long long nseen, nrel;
    /* Per side, per CF_* status, accumulated over flushes. `ndead`/`nstuck`
     * used to be two scalars here that NOTHING ever wrote -- which is the
     * whole reason a 13.7% yield loss on AS276 (finding 69) and a 0.33% one on
     * the c183 (finding 70) were invisible for as long as they were: an
     * exhausted rho budget leaves CF_INCOMPLETE, the record is silently not a
     * relation, and no counter moved. A stuck count is the ONLY signal that
     * distinguishes "this job has no more relations" from "the splitter gave
     * up early", and those look identical in every other number the run
     * prints. */
    unsigned long long nst[2][4];
    /* Of nst[sd][CF_INCOMPLETE], the records the abort rule stopped running
     * because they had found nothing -- by design, not for want of budget.
     * Kept apart so the stuck-rate warning reads only the second kind. */
    unsigned long long nabandon[2];
    unsigned long long *d_nst;            /* 10 counters, device side      */
} cofq_t;

/* Append one special-q's joint candidates. Everything the relation will need
 * is copied in, because the per-q arrays are overwritten by the next q. */
/* Templated on BOTH sides' widths because one launch writes both arrays and
 * they are independent choices. Four instantiations at CF_LMAX=4, none of them
 * expensive -- this kernel is a copy, not arithmetic. */
template <int L0, int L1>
__global__ void k_cof_enqueue(const bn_t *__restrict cof0, const uint8_t *__restrict bits0,
                              const bn_t *__restrict cof1, const uint8_t *__restrict bits1,
                              const int64_t *__restrict a, const int64_t *__restrict b,
                              const uint32_t *__restrict f0, const uint32_t *__restrict fn0,
                              const uint32_t *__restrict f1, const uint32_t *__restrict fn1,
                              uint32_t n, uint32_t base, uint32_t lpb0, uint32_t lpb1,
                              cofq_t Q, const uint32_t *__restrict dn)
{
    const uint64_t stride = bench_grid_stride_x();
    /* dn: TD's device count (k_scatter_sel's spec), when this was queued
     * before the host read it; n is then the bound the caller checked
     * against the queue's room */
    if (dn) n = min(n, *dn);
    for (uint64_t tt = bench_grid_thread_x(); tt < n; tt += stride) {
        const uint32_t t = (uint32_t)tt;
        const uint32_t d = base + t;
        Q.d_a[d] = a[t]; Q.d_b[d] = b[t];
        Q.d_nsp0[d] = 0; Q.d_nsp1[d] = 0;
        {
            uint32_t c = fn0[t]; if (c > TD_FMAX) c = TD_FMAX;
            Q.d_fn0[d] = (uint8_t)c;
            for (uint32_t z = 0; z < c; z++)
                Q.d_f0[(size_t)d * TD_FMAX + z] = f0[(size_t)t * TD_FMAX + z];
            c = fn1[t]; if (c > TD_FMAX) c = TD_FMAX;
            Q.d_fn1[d] = (uint8_t)c;
            for (uint32_t z = 0; z < c; z++)
                Q.d_f1[(size_t)d * TD_FMAX + z] = f1[(size_t)t * TD_FMAX + z];
        }
        /* A side within lpb needs no splitting, but its residual is still a
         * prime of the relation whenever it is not 1. */
        {
            /* bn_fits_u64, not a hand-rolled two-limb pack: this branch is
             * taken when the residual is already within lpb, and at lpb > 32
             * that residual is a prime needing 64 bits. The helper also
             * REJECTS a value with limbs above the low two set, so a future
             * change to lpb or the bits accounting cannot silently reinstate
             * the truncation this whole path exists to remove. A 0 here is a
             * residual that did not fit, which cannot happen while
             * bits <= lpb <= 64 and is emitted as "no residual" if it ever
             * does -- visible as a failed reconstruction, not a wrong one. */
            uint64_t sm = 0;
            bn_t v = cof0[t];
            if ((uint32_t)bits0[t] > lpb0) {
                uint32_t hi = 0;
                #pragma unroll
                for (int i = 0; i < L0; i++) Q.d_c0[(size_t)d * L0 + i] = v.v[i];
                #pragma unroll
                for (int i = L0; i < BN_LIMBS; i++) hi |= v.v[i];
                /* and the bits above what the width's arithmetic takes
                 * (mz_mul<4>: n < 2^127) */
                hi |= cf_top_over<L0>(v.v[L0 - 1]);
                Q.d_sm0[d] = 0;
                if (hi) { Q.d_st0[d] = CF_OVERFLOW; atomicAdd(Q.d_ovf, 1u); }
                else      Q.d_st0[d] = CF_INCOMPLETE;
            } else {
                Q.d_sm0[d] = (bits0[t] > 1 && bn_fits_u64(&v, &sm)) ? sm : 0ull;
                Q.d_st0[d] = CF_OK;
            }
            v = cof1[t];
            if ((uint32_t)bits1[t] > lpb1) {
                uint32_t hi = 0;
                #pragma unroll
                for (int i = 0; i < L1; i++) Q.d_c1[(size_t)d * L1 + i] = v.v[i];
                #pragma unroll
                for (int i = L1; i < BN_LIMBS; i++) hi |= v.v[i];
                /* and the bits above what the width's arithmetic takes
                 * (mz_mul<4>: n < 2^127) */
                hi |= cf_top_over<L1>(v.v[L1 - 1]);
                Q.d_sm1[d] = 0;
                if (hi) { Q.d_st1[d] = CF_OVERFLOW; atomicAdd(Q.d_ovf, 1u); }
                else      Q.d_st1[d] = CF_INCOMPLETE;
            } else {
                Q.d_sm1[d] = (bits1[t] > 1 && bn_fits_u64(&v, &sm)) ? sm : 0ull;
                Q.d_st1[d] = CF_OK;
            }
        }
    }
}

/* One switch over the (L0, L1) pairs so the pipeline's call site keeps a plain
 * function call and does not have to know the widths are template arguments.
 * The pairs this build does not contain are compiled out, which is what makes
 * `make CF_LMAX=3` a genuinely narrower binary rather than a wider one
 * with a disabled branch. */
static int cof_enqueue(int blocks, int threads,
                       const bn_t *cof0, const uint8_t *bits0,
                       const bn_t *cof1, const uint8_t *bits1,
                       const int64_t *a, const int64_t *b,
                       const uint32_t *f0, const uint32_t *fn0,
                       const uint32_t *f1, const uint32_t *fn1,
                       uint32_t n, uint32_t base, uint32_t lpb0, uint32_t lpb1,
                       const cofq_t *Q, const uint32_t *dn = NULL)
{
#define CF_ENQ(A, B) do {                                                     \
        k_cof_enqueue<A, B><<<blocks, threads>>>(cof0, bits0, cof1, bits1,    \
                                                 a, b, f0, fn0, f1, fn1,      \
                                                 n, base, lpb0, lpb1, *Q, dn);\
        /* checked here, or the caller's next CUDA call -- the record pass's  \
         * owed wait, or TD's under --q-pipeline -- would report this launch \
         * as its own */                                                      \
        return CUDA_CHECKED(cudaGetLastError()) ? -1 : 0;                     \
    } while (0)
    switch (Q->L0 * 8 + Q->L1) {
    case 3 * 8 + 3: CF_ENQ(3, 3);
#if CF_LMAX >= 4
    case 3 * 8 + 4: CF_ENQ(3, 4);
    case 4 * 8 + 3: CF_ENQ(4, 3);
    case 4 * 8 + 4: CF_ENQ(4, 4);
#endif
    default: break;
    }
#undef CF_ENQ
    fprintf(stderr, "  cofac queue: this build has no %d/%d-limb enqueue"
            " (CF_LMAX = %d)\n", Q->L0, Q->L1, CF_LMAX);
    return -1;
}

/* The class-aware gate, on device. A record whose rational side did not split
 * has its algebraic status forced away from CF_INCOMPLETE, so k_cofac falls
 * straight through it instead of spending a full rho budget on a record that
 * can never be a relation. */
__global__ void k_cof_gate(uint32_t n, uint8_t *__restrict st0, uint8_t *__restrict st1)
{
    const uint64_t stride = bench_grid_stride_x();
    for (uint64_t tt = bench_grid_thread_x(); tt < n; tt += stride) {
        const uint32_t t = (uint32_t)tt;
        if (st0[t] != CF_OK && st1[t] == CF_INCOMPLETE) st1[t] = CF_DEAD;
    }
}
/* Per-flush status histogram, both sides at once.
 *
 * Shared-memory bins first, one global atomic per bin per block: 131,072
 * records against 8 addresses would otherwise serialise on those 8 lines, and
 * this is pure instrumentation -- it must not show up in the stage it measures.
 *
 * Side 1 is counted AFTER k_cof_gate, so its CF_DEAD includes records the gate
 * killed because side 0 failed, not only primes above lpb. CF_INCOMPLETE is
 * unaffected: the gate only ever writes DEAD, so a stuck count is exactly the
 * budget signal it looks like. */
__global__ void k_cof_status_hist(uint32_t n, const uint8_t *__restrict st0,
                                  const uint8_t *__restrict st1,
                                  unsigned long long *__restrict out)
{
    /* Relies on blockDim.x >= 8 for both the zeroing and the flush below.
     * Guaranteed: --threads is refused outside [32, 1024] and must be a
     * multiple of 32. Stated because nothing else in this file needs a block
     * floor, so a future launch geometry could break it silently -- bins 4..7
     * are side 1, and they would read uninitialised shared memory and never
     * be flushed, i.e. the instrumentation would lie rather than fail. */
    __shared__ unsigned int bin[8];
    if (threadIdx.x < 8) bin[threadIdx.x] = 0u;
    __syncthreads();
    {
        const uint64_t stride = bench_grid_stride_x();
        for (uint64_t tt = bench_grid_thread_x(); tt < n; tt += stride) {
            const uint32_t t = (uint32_t)tt;
            uint32_t a = st0[t], b = st1[t];
            atomicAdd(&bin[(a < 4u ? a : 3u)], 1u);
            atomicAdd(&bin[4u + (b < 4u ? b : 3u)], 1u);
        }
    }
    __syncthreads();
    if (threadIdx.x < 8 && bin[threadIdx.x])
        atomicAdd(&out[threadIdx.x], (unsigned long long)bin[threadIdx.x]);
}

/* Records the abort rule left unresolved: still CF_INCOMPLETE, and never
 * split once (so never selected after round abort_after). One counter. */
__global__ void k_cof_abandon_count(uint32_t n, const uint8_t *__restrict st,
                                    const uint8_t *__restrict part,
                                    unsigned long long *__restrict out)
{
    unsigned int c = 0;
    const uint64_t stride = bench_grid_stride_x();
    for (uint64_t tt = bench_grid_thread_x(); tt < n; tt += stride) {
        const uint32_t t = (uint32_t)tt;
        c += (st[t] == CF_INCOMPLETE && !part[t]) ? 1u : 0u;
    }
    if (c) atomicAdd(out, (unsigned long long)c);
}

__global__ void k_rel_flags(uint32_t n, const uint8_t *__restrict st0,
                            const uint8_t *__restrict st1, uint32_t *__restrict flag)
{
    const uint64_t stride = bench_grid_stride_x();
    for (uint64_t tt = bench_grid_thread_x(); tt < n; tt += stride) {
        const uint32_t t = (uint32_t)tt;
        flag[t] = (st0[t] == CF_OK && st1[t] == CF_OK) ? 1u : 0u;
    }
}

/* Gather the relations into the front of the queue's own arrays. Only these
 * rows are read back -- about 2% of the batch. */
__global__ void k_rel_gather(uint32_t n, const uint32_t *__restrict flag,
                             const uint32_t *__restrict off, uint32_t cap,
                             uint32_t *__restrict idx, uint32_t *__restrict nrel)
{
    const uint64_t stride = bench_grid_stride_x();
    for (uint64_t tt = bench_grid_thread_x(); tt < n; tt += stride) {
        const uint32_t t = (uint32_t)tt;
        if (flag[t] && off[t] < cap) idx[off[t]] = t;
        if (t == n - 1) *nrel = off[t] + flag[t];
    }
}

__global__ void k_rel_pack(uint32_t nr, const uint32_t *__restrict idx, cofq_t Q,
                           int64_t *__restrict oa, int64_t *__restrict ob,
                           uint32_t *__restrict of0, uint8_t *__restrict ofn0,
                           uint32_t *__restrict of1, uint8_t *__restrict ofn1,
                           uint64_t *__restrict osp0, uint8_t *__restrict onsp0,
                           uint64_t *__restrict osp1, uint8_t *__restrict onsp1)
{
    const uint64_t stride = bench_grid_stride_x();
    for (uint64_t tt = bench_grid_thread_x(); tt < nr; tt += stride) {
        const uint32_t t = (uint32_t)tt;
        const uint32_t r = idx[t];
        oa[t] = Q.d_a[r]; ob[t] = Q.d_b[r];
        ofn0[t] = Q.d_fn0[r]; ofn1[t] = Q.d_fn1[r];
        for (uint32_t z = 0; z < Q.d_fn0[r]; z++)
            of0[(size_t)t * TD_FMAX + z] = Q.d_f0[(size_t)r * TD_FMAX + z];
        for (uint32_t z = 0; z < Q.d_fn1[r]; z++)
            of1[(size_t)t * TD_FMAX + z] = Q.d_f1[(size_t)r * TD_FMAX + z];
        /* the split primes, plus the residual of a side that needed no split */
        {
            uint32_t k = Q.d_nsp0[r];
            for (uint32_t z = 0; z < k; z++)
                osp0[(size_t)t * CF_MAXFAC + z] = Q.d_sp0[(size_t)r * CF_MAXFAC + z];
            if (!k && Q.d_sm0[r]) { osp0[(size_t)t * CF_MAXFAC] = Q.d_sm0[r]; k = 1; }
            onsp0[t] = (uint8_t)k;
            k = Q.d_nsp1[r];
            for (uint32_t z = 0; z < k; z++)
                osp1[(size_t)t * CF_MAXFAC + z] = Q.d_sp1[(size_t)r * CF_MAXFAC + z];
            if (!k && Q.d_sm1[r]) { osp1[(size_t)t * CF_MAXFAC] = Q.d_sm1[r]; k = 1; }
            onsp1[t] = (uint8_t)k;
        }
    }
}

/* ---- the queue, host side ---------------------------------------------- */


typedef struct {
    int64_t  *a, *b;
    uint32_t *f0, *f1;
    uint64_t *sp0, *sp1;              /* split primes: bounded by lpb, not lim */
    uint8_t  *fn0, *fn1, *nsp0, *nsp1;
    int64_t  *d_a, *d_b;
    uint32_t *d_f0, *d_f1;
    uint64_t *d_sp0, *d_sp1;
    uint8_t  *d_fn0, *d_fn1, *d_nsp0, *d_nsp1;
    struct cofq_writer *w;            /* the relation writer; NULL until used */
    int w_failed;                     /* it could not be started: write inline */
    double ms_fmt, ms_wait;           /* its formatting; the band's waits on it */
} cofq_out_t;

/* Before the relation file is closed; with the writer, below. */
static void cofq_writer_stop(cofq_out_t *O);

static void cofq_free(cofq_t *Q, cofq_out_t *O)
{
    if (O) cofq_writer_stop(O);   /* it reads O's host arrays, freed below */
    cudaFree(Q->d_c0); cudaFree(Q->d_c1); cudaFree(Q->d_st0); cudaFree(Q->d_st1);
    cudaFree(Q->d_sm0); cudaFree(Q->d_sm1); cudaFree(Q->d_a); cudaFree(Q->d_b);
    cudaFree(Q->d_f0); cudaFree(Q->d_f1); cudaFree(Q->d_fn0); cudaFree(Q->d_fn1);
    cudaFree(Q->d_sp0); cudaFree(Q->d_sp1); cudaFree(Q->d_nsp0); cudaFree(Q->d_nsp1);
    cudaFree(Q->d_flag); cudaFree(Q->d_off); cudaFree(Q->d_bsum);
    cudaFree(Q->d_idx); cudaFree(Q->d_nrel);
    cudaFree(Q->d_sel); cudaFree(Q->d_nsel); cudaFree(Q->d_ovf); cudaFree(Q->d_nst);
    cudaFree(Q->d_part[0]); cudaFree(Q->d_part[1]);
    cf_ecm_dev_free(&Q->ecm[0]);
    cf_ecm_dev_free(&Q->ecm[1]);
#if CF_LMAX >= 4
    cf_mix_free(&Q->mix);
#endif
    if (O) {
        cudaFree(O->d_a); cudaFree(O->d_b); cudaFree(O->d_f0); cudaFree(O->d_f1);
        cudaFree(O->d_fn0); cudaFree(O->d_fn1); cudaFree(O->d_sp0); cudaFree(O->d_sp1);
        cudaFree(O->d_nsp0); cudaFree(O->d_nsp1);
        if (O->a) cudaFreeHost(O->a);
        if (O->b) cudaFreeHost(O->b);
        if (O->f0) cudaFreeHost(O->f0);
        if (O->f1) cudaFreeHost(O->f1);
        if (O->fn0) cudaFreeHost(O->fn0);
        if (O->fn1) cudaFreeHost(O->fn1);
        if (O->sp0) cudaFreeHost(O->sp0);
        if (O->sp1) cudaFreeHost(O->sp1);
        if (O->nsp0) cudaFreeHost(O->nsp0);
        if (O->nsp1) cudaFreeHost(O->nsp1);
        memset(O, 0, sizeof(*O));
    }
    memset(Q, 0, sizeof(*Q));
}

/* Exact device-byte footprint of cofq_init_spare(), derived from the same
 * terms as its allocations so the admission check and allocator cannot drift. */
static size_t cofq_spare_bytes(const cofq_t *Q)
{
    const size_t cap = (size_t)Q->cap;
    const size_t rcap = (size_t)Q->rcap;
    const size_t nb = (cap + TD_SCAN_BLK - 1u) / TD_SCAN_BLK;
    return cap * ((size_t)(Q->L0 + Q->L1) * 4u
                  + 2u * (size_t)TD_FMAX * 4u
                  + 2u * (size_t)CF_MAXFAC * 8u
                  + 52u)
         + rcap * 4u + nb * 4u + 16u;
}

/* Allocate ONLY the per-batch device buffers for --cof-async's spare set.
 * Flushes are strictly serialised, so Q's single cofq_out_t (readback + writer),
 * ECM device plans, mixed-width scratch/streams and cumulative d_nst are never
 * shared concurrently and stay on Q. This halves the VRAM cost (~88 MB instead
 * of ~181-194 MB), avoids 86.5 MB of unused pinned host RAM, and prints nothing.
 * Checks cudaError_t directly (never CUDA_CHECKED) so an OOM degrade neither
 * prints a CUDA error line nor latches g_last_cuda_err for the rest of the band. */
static int cofq_init_spare(cofq_t *S, const cofq_t *Q)
{
    const uint32_t cap = Q->cap;
    const uint32_t nb = (cap + TD_SCAN_BLK - 1) / TD_SCAN_BLK;
    int rc = -1;

#define COF_SPARE_CK(x) do { if ((x) != cudaSuccess) goto done; } while (0)
    memset(S, 0, sizeof(*S));
    S->cap = cap; S->rcap = Q->rcap;
    S->L0 = Q->L0; S->L1 = Q->L1;
    COF_SPARE_CK(cudaMalloc(&S->d_c0, (size_t)cap * S->L0 * 4));
    COF_SPARE_CK(cudaMalloc(&S->d_c1, (size_t)cap * S->L1 * 4));
    COF_SPARE_CK(cudaMalloc(&S->d_st0, cap));
    COF_SPARE_CK(cudaMalloc(&S->d_st1, cap));
    COF_SPARE_CK(cudaMalloc(&S->d_sm0, (size_t)cap * 8));
    COF_SPARE_CK(cudaMalloc(&S->d_sm1, (size_t)cap * 8));
    COF_SPARE_CK(cudaMalloc(&S->d_a, (size_t)cap * 8));
    COF_SPARE_CK(cudaMalloc(&S->d_b, (size_t)cap * 8));
    COF_SPARE_CK(cudaMalloc(&S->d_f0, (size_t)cap * TD_FMAX * 4));
    COF_SPARE_CK(cudaMalloc(&S->d_f1, (size_t)cap * TD_FMAX * 4));
    COF_SPARE_CK(cudaMalloc(&S->d_fn0, cap));
    COF_SPARE_CK(cudaMalloc(&S->d_fn1, cap));
    COF_SPARE_CK(cudaMalloc(&S->d_sp0, (size_t)cap * CF_MAXFAC * 8));
    COF_SPARE_CK(cudaMalloc(&S->d_sp1, (size_t)cap * CF_MAXFAC * 8));
    COF_SPARE_CK(cudaMalloc(&S->d_nsp0, cap));
    COF_SPARE_CK(cudaMalloc(&S->d_nsp1, cap));
    COF_SPARE_CK(cudaMalloc(&S->d_flag, (size_t)cap * 4));
    COF_SPARE_CK(cudaMalloc(&S->d_part[0], cap));
    COF_SPARE_CK(cudaMalloc(&S->d_part[1], cap));
    COF_SPARE_CK(cudaMalloc(&S->d_off, (size_t)cap * 4));
    COF_SPARE_CK(cudaMalloc(&S->d_bsum, (size_t)nb * 4));
    COF_SPARE_CK(cudaMalloc(&S->d_idx, (size_t)S->rcap * 4));
    COF_SPARE_CK(cudaMalloc(&S->d_nrel, 4));
    COF_SPARE_CK(cudaMalloc(&S->d_sel, (size_t)cap * 4));
    COF_SPARE_CK(cudaMalloc(&S->d_nsel, 8));
    COF_SPARE_CK(cudaMalloc(&S->d_ovf, 4));
    COF_SPARE_CK(cudaMemset(S->d_ovf, 0, 4));
    rc = 0;

done:
    if (rc) {
        (void)cudaGetLastError();
        cofq_free(S, NULL);
        (void)cudaGetLastError();
    }
#undef COF_SPARE_CK
    return rc;
}

/* The method and ECM plan come from the caller's configuration, per side:
 * b1[s]/b2[s] and abort_after[s] are side s's. They used to be left at the
 * memset's zero, which silently pinned the inline path to rho no matter what
 * the CLI asked for -- the two schedulers had diverged so that only the
 * standalone one could run ECM at all. */
static int cofq_init(cofq_t *Q, cofq_out_t *O, uint32_t cap,
                     int meth0, int meth1, const uint32_t b1[2],
                     const uint32_t b2[2], uint32_t ecm_curves,
                     const int abort_after[2], int limbs0, int limbs1,
                     const int mixed[2])
{
    const uint32_t nb = (cap + TD_SCAN_BLK - 1) / TD_SCAN_BLK;
    int rc = -1;

#define COF_INIT_CK(x) do { if (CUDA_CHECKED(x)) goto done; } while (0)
    memset(Q, 0, sizeof(*Q)); memset(O, 0, sizeof(*O));
    Q->cap = cap;
    Q->meth[0] = meth0; Q->meth[1] = meth1; Q->ecm_curves = ecm_curves;
    Q->abort_after[0] = abort_after[0];   /* resolved upstream: 0 where it */
    Q->abort_after[1] = abort_after[1];   /* does not apply                */
    Q->L0 = limbs0; Q->L1 = limbs1;
    Q->mixed[0] = mixed ? mixed[0] : 0;
    Q->mixed[1] = mixed ? mixed[1] : 0;
    /* Refused here rather than clamped: every caller derives these from mfb,
     * so a width outside the build is a configuration the run cannot honour,
     * and honouring it approximately means truncating a cofactor. */
    if (Q->L0 < CF_LMIN || Q->L0 > CF_LMAX || Q->L1 < CF_LMIN || Q->L1 > CF_LMAX) {
        fprintf(stderr, "  cofac queue: cofactor width %d/%d limbs is outside"
                " this build's %d..%d\n", Q->L0, Q->L1, CF_LMIN, CF_LMAX);
        goto done;
    }
    /* The build range is on the line too, not just the choice. A run log that
     * says "3 limbs" is ambiguous between "this job needs 3" and "this binary
     * only has 3", and those are different facts when the question is whether
     * a wider job could have run at all. It is also what lets cofcheck.sh
     * discover which cases this build can even attempt. */
    printf("  cofactor width: side 0 %d limbs (%u bits), side 1 %d limbs"
           " (%u bits); this build carries %d..%d, up to %u bits\n",
           Q->L0, CF_WIDTH_BITS(Q->L0), Q->L1, CF_WIDTH_BITS(Q->L1),
           CF_LMIN, CF_LMAX, CF_WIDTH_BITS(CF_LMAX));
    /* A plan per ECM side (finding 126). Two identical plans when both sides
     * ask for the same B1 cost a few KB, not worth a sharing scheme. */
    if (meth0 && cf_ecm_dev_init(&Q->ecm[0], b1[0], b2[0], ecm_curves, 0)) goto done;
    if (meth1 && cf_ecm_dev_init(&Q->ecm[1], b1[1], b2[1], ecm_curves, 1)) goto done;
    for (int sd = 0; sd < 2; sd++)
        if (Q->abort_after[sd])
            printf("  cofactor abort: side %d reruns only records that have split"
                   " once after round %d\n", sd, Q->abort_after[sd]);
    {
        static const char *nm[2] = { "rho", "ECM" };
        printf("  cofactor method: side 0 %s, side 1 %s\n",
               nm[Q->meth[0] ? 1 : 0], nm[Q->meth[1] ? 1 : 0]);
    }
    /* Every enqueued record can become a relation, so the readback slots have
     * to allow for that. This was cap/4, sized from c183's ~2% relation rate --
     * which is a property of THAT job, not of the queue. The c123 turns 56% of
     * its enqueued records into relations and overflowed it at the second
     * flush; the run failed loudly and correctly, but it should not have been
     * possible to hit at all. cap costs ~74 MB device and the same pinned,
     * against a 12 GB card, and removes the failure mode instead of retuning
     * the threshold for one more job. */
    Q->rcap = cap;
    COF_INIT_CK(cudaMalloc(&Q->d_c0, (size_t)cap * Q->L0 * 4));
    COF_INIT_CK(cudaMalloc(&Q->d_c1, (size_t)cap * Q->L1 * 4));
    COF_INIT_CK(cudaMalloc(&Q->d_st0, cap));
    COF_INIT_CK(cudaMalloc(&Q->d_st1, cap));
    COF_INIT_CK(cudaMalloc(&Q->d_sm0, (size_t)cap * 8));
    COF_INIT_CK(cudaMalloc(&Q->d_sm1, (size_t)cap * 8));
    COF_INIT_CK(cudaMalloc(&Q->d_a, (size_t)cap * 8));
    COF_INIT_CK(cudaMalloc(&Q->d_b, (size_t)cap * 8));
    COF_INIT_CK(cudaMalloc(&Q->d_f0, (size_t)cap * TD_FMAX * 4));
    COF_INIT_CK(cudaMalloc(&Q->d_f1, (size_t)cap * TD_FMAX * 4));
    COF_INIT_CK(cudaMalloc(&Q->d_fn0, cap));
    COF_INIT_CK(cudaMalloc(&Q->d_fn1, cap));
    COF_INIT_CK(cudaMalloc(&Q->d_sp0, (size_t)cap * CF_MAXFAC * 8));
    COF_INIT_CK(cudaMalloc(&Q->d_sp1, (size_t)cap * CF_MAXFAC * 8));
    COF_INIT_CK(cudaMalloc(&Q->d_nsp0, cap));
    COF_INIT_CK(cudaMalloc(&Q->d_nsp1, cap));
    COF_INIT_CK(cudaMalloc(&Q->d_flag, (size_t)cap * 4));
    COF_INIT_CK(cudaMalloc(&Q->d_part[0], cap));
    COF_INIT_CK(cudaMalloc(&Q->d_part[1], cap));
    COF_INIT_CK(cudaMalloc(&Q->d_off, (size_t)cap * 4));
    COF_INIT_CK(cudaMalloc(&Q->d_bsum, (size_t)nb * 4));
    COF_INIT_CK(cudaMalloc(&Q->d_idx, (size_t)Q->rcap * 4));
    COF_INIT_CK(cudaMalloc(&Q->d_nrel, 4));
    COF_INIT_CK(cudaMalloc(&Q->d_sel, (size_t)cap * 4));
    COF_INIT_CK(cudaMalloc(&Q->d_nsel, 8));   /* + cf_work_t's d_next */
    COF_INIT_CK(cudaMalloc(&Q->d_ovf, 4));
    COF_INIT_CK(cudaMemset(Q->d_ovf, 0, 4));
    COF_INIT_CK(cudaMalloc(&Q->d_nst, 10 * sizeof(unsigned long long)));
    COF_INIT_CK(cudaMemset(Q->d_nst, 0, 10 * sizeof(unsigned long long)));
    COF_INIT_CK(cudaMalloc(&O->d_a, (size_t)Q->rcap * 8));
    COF_INIT_CK(cudaMalloc(&O->d_b, (size_t)Q->rcap * 8));
    COF_INIT_CK(cudaMalloc(&O->d_f0, (size_t)Q->rcap * TD_FMAX * 4));
    COF_INIT_CK(cudaMalloc(&O->d_f1, (size_t)Q->rcap * TD_FMAX * 4));
    COF_INIT_CK(cudaMalloc(&O->d_fn0, Q->rcap));
    COF_INIT_CK(cudaMalloc(&O->d_fn1, Q->rcap));
    COF_INIT_CK(cudaMalloc(&O->d_sp0, (size_t)Q->rcap * CF_MAXFAC * 8));
    COF_INIT_CK(cudaMalloc(&O->d_sp1, (size_t)Q->rcap * CF_MAXFAC * 8));
    COF_INIT_CK(cudaMalloc(&O->d_nsp0, Q->rcap));
    COF_INIT_CK(cudaMalloc(&O->d_nsp1, Q->rcap));
    COF_INIT_CK(cudaHostAlloc((void **)&O->a, (size_t)Q->rcap * 8,
                              cudaHostAllocDefault));
    COF_INIT_CK(cudaHostAlloc((void **)&O->b, (size_t)Q->rcap * 8,
                              cudaHostAllocDefault));
    COF_INIT_CK(cudaHostAlloc((void **)&O->f0,
                              (size_t)Q->rcap * TD_FMAX * 4,
                              cudaHostAllocDefault));
    COF_INIT_CK(cudaHostAlloc((void **)&O->f1,
                              (size_t)Q->rcap * TD_FMAX * 4,
                              cudaHostAllocDefault));
    COF_INIT_CK(cudaHostAlloc((void **)&O->fn0, Q->rcap,
                              cudaHostAllocDefault));
    COF_INIT_CK(cudaHostAlloc((void **)&O->fn1, Q->rcap,
                              cudaHostAllocDefault));
    /* x8, matching d_sp0/d_sp1 and the readback: split primes are 64-bit (see
     * cofq_t). Sizing these two at 4 while the copy asked for 8 is not a
     * silent overrun -- cudaMemcpy rejects it outright with "invalid argument"
     * on a pinned buffer that short -- but it is exactly the pair of numbers a
     * width change can leave disagreeing, so they are commented together. */
    COF_INIT_CK(cudaHostAlloc((void **)&O->sp0,
                              (size_t)Q->rcap * CF_MAXFAC * 8,
                              cudaHostAllocDefault));
    COF_INIT_CK(cudaHostAlloc((void **)&O->sp1,
                              (size_t)Q->rcap * CF_MAXFAC * 8,
                              cudaHostAllocDefault));
    COF_INIT_CK(cudaHostAlloc((void **)&O->nsp0, Q->rcap,
                              cudaHostAllocDefault));
    COF_INIT_CK(cudaHostAlloc((void **)&O->nsp1, Q->rcap,
                              cudaHostAllocDefault));
#if CF_LMAX >= 4
    /* Optional mixed-width scratch: allocate AFTER all mandatory queue buffers
     * so tight VRAM never blocks pipeline startup; on OOM cf_mix_init clears
     * the error, logs the fallback, and leaves Q->mix.ready = 0. */
    if ((Q->L0 == 4 && Q->mixed[0] && Q->meth[0]) ||
        (Q->L1 == 4 && Q->mixed[1] && Q->meth[1])) {
        if (cf_mix_init(&Q->mix, cap, 0) == 0) {
            for (int sd = 0; sd < 2; sd++)
                if ((sd ? Q->L1 : Q->L0) == 4 && Q->mixed[sd] && Q->meth[sd])
                    printf("  cofactor mixed-width: side %d splits <=96-bit"
                           " cofactors on 3 limbs when co-residency is"
                           " available\n", sd);
        }
    }
#endif
    rc = 0;

done:
    if (rc) cofq_free(Q, O);
#undef COF_INIT_CK
    return rc;
}

/* The relation format for one side: ascending hex, comma separated.
 *
 * The list is 64-bit even though the trial-division half is not -- a relation's
 * primes are bounded by lpb, and mixing widths in one sorted array is how a
 * 33-bit split prime would get truncated on its way to the file.
 *
 * cf_fmt_sorted is shared by both emitters (the inline queue through
 * cq_fmt_side, a --candidates file through cf_emit_side). They differ only in
 * how the trial-division half arrives (an array, a hex string), and keeping
 * the sort and the format in one place is what stops the two output paths
 * drifting: the 64-bit widening had to touch the array type, the sort and the
 * format, and would have had to do it twice.
 *
 * Formatted by hand into a buffer rather than one fprintf per factor: the
 * inline queue's flush wrote ~2 us of fprintf and qsort per relation, the
 * card idle throughout (176 ms a flush at c135, ~5% of the wall). The bytes
 * are printf's: %llx (lowercase, no leading zeros) and %lld. The sort is an
 * insertion sort: at most TD_FMAX + CF_MAXFAC + 2 values. */
#define CF_FMT_MAX(n) ((size_t)(n) * 17u)    /* n hex values and separators */
static inline char *cf_put_hex(char *p, uint64_t v)
{
    char t[16];
    int n = 0;
    do { t[n++] = "0123456789abcdef"[v & 15u]; v >>= 4; } while (v);
    while (n) *p++ = t[--n];
    return p;
}
static inline char *cf_put_dec(char *p, int64_t x)
{
    uint64_t v = x < 0 ? 0u - (uint64_t)x : (uint64_t)x;
    char t[20];
    int n = 0;
    if (x < 0) *p++ = '-';
    do { t[n++] = (char)('0' + v % 10u); v /= 10u; } while (v);
    while (n) *p++ = t[--n];
    return p;
}
static char *cf_fmt_sorted(char *p, uint64_t *v, int n)
{
    for (int i = 1; i < n; i++) {
        const uint64_t x = v[i];
        int j = i;
        for (; j > 0 && v[j - 1] > x; j--) v[j] = v[j - 1];
        v[j] = x;
    }
    for (int i = 0; i < n; i++) {
        if (i) *p++ = ',';
        p = cf_put_hex(p, v[i]);
    }
    return p;
}
static char *cq_fmt_side(char *p, const uint32_t *f, int nf,
                         const uint64_t *sp, int nsp)
{
    uint64_t v[TD_FMAX + CF_MAXFAC];
    int n = 0;
    for (int i = 0; i < nf && n < TD_FMAX + CF_MAXFAC; i++) v[n++] = f[i];
    for (int i = 0; i < nsp && n < TD_FMAX + CF_MAXFAC; i++) v[n++] = sp[i];
    return cf_fmt_sorted(p, v, n);
}

/* ---- the relation writer ----------------------------------------------- *
 *
 * A flush's relations used to be formatted and written on the band loop's own
 * thread, with the card idle until the last line was out: 49 ms a flush at
 * c135 (~83k relations at 0.59 us each, after finding 137's hand formatting),
 * ~1.9% of its wall and ~1% of C148's (finding 140). The writer thread does it
 * instead, and the loop goes straight back to launching the next q.
 *
 * ONE BATCH IN FLIGHT, IN O's PINNED HOST ARRAYS. Everything else that touches
 * them or the relation file waits for the writer first: the next flush before
 * its readback overwrites them, every checkpoint before its fflush, fsync and
 * tell (pipe_try_checkpoint: the offset it records must cover every relation
 * its count does), the final flush inside its timer, and the band's end
 * before the file is closed (cofq_writer_stop, from pipe_finalize_outputs,
 * which closes it). The lines go out in queue order, the inline writer's
 * bytes exactly, so the relation file is byte-identical to it. A thread that
 * cannot be started leaves the flush writing inline, as before. */
struct cofq_writer {
    std::thread th;
    std::mutex m;
    std::condition_variable cv;
    cofq_out_t *O = NULL;
    FILE *fo = NULL;
    uint32_t nr = 0;                  /* the batch in flight; 0 when idle */
    bool quit = false;
};

/* One batch of relations, in the queue's order. */
static void cofq_write_lines(const cofq_out_t *O, uint32_t nr, FILE *fo)
{
    /* a line is at most two 20-character integers, two sides of
     * TD_FMAX + CF_MAXFAC factors and four separators */
    enum { CQ_LINE_MAX = 2 * 20 + 2 * (int)CF_FMT_MAX(TD_FMAX + CF_MAXFAC) + 4,
           CQ_OUTBUF = 1 << 16 };
    char ob[CQ_OUTBUF];
    char *p = ob;
    for (uint32_t k = 0; k < nr; k++) {
        if ((size_t)(ob + CQ_OUTBUF - p) < (size_t)CQ_LINE_MAX) {
            fwrite(ob, 1, (size_t)(p - ob), fo);
            p = ob;
        }
        int64_t a = O->a[k], b = O->b[k];
        if (b < 0) { a = -a; b = -b; }
        p = cf_put_dec(p, a); *p++ = ',';
        p = cf_put_dec(p, b); *p++ = ':';
        p = cq_fmt_side(p, O->f0 + (size_t)k * TD_FMAX, O->fn0[k],
                        O->sp0 + (size_t)k * CF_MAXFAC, O->nsp0[k]);
        *p++ = ':';
        p = cq_fmt_side(p, O->f1 + (size_t)k * TD_FMAX, O->fn1[k],
                        O->sp1 + (size_t)k * CF_MAXFAC, O->nsp1[k]);
        *p++ = '\n';
    }
    fwrite(ob, 1, (size_t)(p - ob), fo);
}

/* A batch is taken whole and quit is honoured only when idle, so a stop
 * writes what was posted before it. ms_fmt is written here under the lock
 * and read by the band only after a wait or the join. */
static void cofq_writer_main(cofq_writer *w)
{
    std::unique_lock<std::mutex> lk(w->m);
    for (;;) {
        w->cv.wait(lk, [w] { return w->nr || w->quit; });
        if (!w->nr) return;
        const uint32_t nr = w->nr;
        lk.unlock();
        const double t0 = host_ms();
        cofq_write_lines(w->O, nr, w->fo);
        const double dt = host_ms() - t0;
        lk.lock();
        w->O->ms_fmt += dt;
        w->nr = 0;
        w->cv.notify_all();
    }
}

/* Until the batch in flight is written. A no-op without a writer. The wait
 * is its own watchdog phase, so a write hung on the disk reports as that and
 * not as the caller's phase; the caller's is put back after it. */
static void cofq_writer_wait(cofq_out_t *O)
{
    cofq_writer *const w = O ? O->w : NULL;
    if (!w) return;
    std::unique_lock<std::mutex> lk(w->m);
    if (!w->nr) return;
    const char *const ph = wd_phase_now();
    wd_phase("cofq.writer_wait");
    const double t0 = host_ms();
    w->cv.wait(lk, [w] { return !w->nr; });
    O->ms_wait += host_ms() - t0;
    if (ph) wd_phase(ph);
}

/* Hand the writer a batch already read back into O. The caller has waited,
 * so the writer is idle. -1 when no writer thread could be started: the
 * caller then writes the batch itself, as it does for the rest of the band.
 * -2 when the writer was NOT idle: the readback has overwritten the batch it
 * is writing, so the caller fails the flush, and the band is not committed.
 *
 * The thread starts with every signal blocked, so asynchronous ones stay
 * with the band's thread: BOINC's runtime suspends and quits from its
 * SIGALRM handler, which must run there, and a process-directed signal goes
 * to any thread not blocking it. */
static int cofq_writer_post(cofq_out_t *O, uint32_t nr, FILE *fo)
{
    if (!O->w) {
        if (O->w_failed) return -1;
        cofq_writer *w = new (std::nothrow) cofq_writer;
        if (w) {
#ifndef _WIN32
            sigset_t all, old;
            sigfillset(&all);
            pthread_sigmask(SIG_BLOCK, &all, &old);
#endif
            try { w->th = std::thread(cofq_writer_main, w); }
            catch (...) { delete w; w = NULL; }
#ifndef _WIN32
            pthread_sigmask(SIG_SETMASK, &old, NULL);
#endif
        }
        if (!w) {
            O->w_failed = 1;
            fprintf(stderr, "  warning: no relation writer thread; the"
                    " cofactor flush writes its relations inline\n");
            return -1;
        }
        O->w = w;
    }
    {
        std::lock_guard<std::mutex> lk(O->w->m);
        if (O->w->nr) return -2;
        O->w->O = O; O->w->fo = fo; O->w->nr = nr;
    }
    O->w->cv.notify_all();
    return 0;
}

/* Write what is in flight, then end the thread. Before the relation file is
 * closed, on every path. */
static void cofq_writer_stop(cofq_out_t *O)
{
    cofq_writer *const w = O ? O->w : NULL;
    if (!w) return;
    cofq_writer_wait(O);
    {
        std::lock_guard<std::mutex> lk(w->m);
        w->quit = true;
    }
    w->cv.notify_all();
    w->th.join();
    delete w;
    O->w = NULL;
}

/* TEST-ONLY (0 everywhere else): each flush prints one stderr line hashing
 * what k_cof_enqueue put in the queue, so a gate can compare TD's record pass
 * and enqueue queued ahead of the counter readback (finding 135) against the
 * host-counted path. With speculation on, no candidate file is written, so
 * relations were the only check of that path, and they cannot see a lost or
 * stale candidate that splits into no relation. Hashed per slot: a, b, the
 * status, the in-lpb residual or the limbs to split, and the factor lists
 * sorted (cf_fmt_sorted sorts them at output, so their order is not part of
 * the result). Set through DEFS, so a build that sets it is marked a pricing
 * build. */
#ifndef COFQ_TEST_HASH
#define COFQ_TEST_HASH 0
#endif

#if COFQ_TEST_HASH
static int cofq_test_hash(const cofq_t *Q, uint32_t n)
{
    int64_t *a = (int64_t *)malloc((size_t)n * 8), *b = (int64_t *)malloc((size_t)n * 8);
    uint8_t *st[2] = {(uint8_t *)malloc(n), (uint8_t *)malloc(n)};
    uint8_t *fn[2] = {(uint8_t *)malloc(n), (uint8_t *)malloc(n)};
    uint64_t *sm[2] = {(uint64_t *)malloc((size_t)n * 8), (uint64_t *)malloc((size_t)n * 8)};
    uint32_t *f[2] = {(uint32_t *)malloc((size_t)n * TD_FMAX * 4),
                      (uint32_t *)malloc((size_t)n * TD_FMAX * 4)};
    uint32_t *c[2] = {(uint32_t *)malloc((size_t)n * Q->L0 * 4),
                      (uint32_t *)malloc((size_t)n * Q->L1 * 4)};
    const int L[2] = {Q->L0, Q->L1};
    uint64_t h = 1469598103934665603ull;
    int rc = -1;
    auto mix = [&](const void *p, size_t len) {
        for (size_t i = 0; i < len; i++) { h ^= ((const uint8_t *)p)[i]; h *= 1099511628211ull; }
    };
    if (!a || !b || !st[0] || !st[1] || !fn[0] || !fn[1] || !sm[0] || !sm[1] ||
        !f[0] || !f[1] || !c[0] || !c[1]) { fprintf(stderr, "  tb_qh: out of memory\n"); goto out; }
    if (CUDA_CHECKED(cof_sync()) ||
        CUDA_CHECKED(cof_d2h(a, Q->d_a, (size_t)n * 8)) ||
        CUDA_CHECKED(cof_d2h(b, Q->d_b, (size_t)n * 8)) ||
        CUDA_CHECKED(cof_d2h(st[0], Q->d_st0, n)) ||
        CUDA_CHECKED(cof_d2h(st[1], Q->d_st1, n)) ||
        CUDA_CHECKED(cof_d2h(fn[0], Q->d_fn0, n)) ||
        CUDA_CHECKED(cof_d2h(fn[1], Q->d_fn1, n)) ||
        CUDA_CHECKED(cof_d2h(sm[0], Q->d_sm0, (size_t)n * 8)) ||
        CUDA_CHECKED(cof_d2h(sm[1], Q->d_sm1, (size_t)n * 8)) ||
        CUDA_CHECKED(cof_d2h(f[0], Q->d_f0, (size_t)n * TD_FMAX * 4)) ||
        CUDA_CHECKED(cof_d2h(f[1], Q->d_f1, (size_t)n * TD_FMAX * 4)) ||
        CUDA_CHECKED(cof_d2h(c[0], Q->d_c0, (size_t)n * Q->L0 * 4)) ||
        CUDA_CHECKED(cof_d2h(c[1], Q->d_c1, (size_t)n * Q->L1 * 4)))
        goto out;
    for (uint32_t d = 0; d < n; d++) {
        mix(&a[d], 8); mix(&b[d], 8);
        for (int s = 0; s < 2; s++) {
            uint32_t v[TD_FMAX];
            const int k = fn[s][d] < TD_FMAX ? fn[s][d] : TD_FMAX;
            for (int i = 0; i < k; i++) {        /* insertion sort, k <= TD_FMAX */
                uint32_t x = f[s][(size_t)d * TD_FMAX + i];
                int j = i;
                for (; j > 0 && v[j - 1] > x; j--) v[j] = v[j - 1];
                v[j] = x;
            }
            mix(&st[s][d], 1); mix(&fn[s][d], 1); mix(v, (size_t)k * 4);
            if (st[s][d] == CF_OK) mix(&sm[s][d], 8);
            else mix(&c[s][(size_t)d * L[s]], (size_t)L[s] * 4);
        }
    }
    fprintf(stderr, "  tb_qh: flush n=%u hash=%016llx\n", n, (unsigned long long)h);
    rc = 0;
out:
    free(a); free(b);
    for (int s = 0; s < 2; s++) { free(st[s]); free(fn[s]); free(sm[s]); free(f[s]); free(c[s]); }
    return rc;
}
#endif

/* Split everything queued, then write only the relations. */
static int cofq_flush(cofq_t *Q, cofq_out_t *O, uint64_t lim0, uint32_t lpb0,
                      uint64_t lim1, uint32_t lpb1, int rounds, uint32_t budget,
                      uint32_t chunk, int blocks, int threads, FILE *fo)
{
    const uint32_t n = Q->n;
    const uint32_t nb = (n + TD_SCAN_BLK - 1) / TD_SCAN_BLK;
    uint32_t nr = 0, novf = 0;
    cudaEvent_t e0 = NULL, e1 = NULL, e2 = NULL;
    cof_peak_t pk0 = {NULL, NULL, 0, 0, 0u, 0}, pk1 = {NULL, NULL, 0, 0, 0u, 0};
    cof_peak_t pk0_3 = {NULL, NULL, 0, 0, 0u, 0}, pk1_3 = {NULL, NULL, 0, 0, 0u, 0};
#if CF_LMAX >= 4
    int mix_mode0 = CF_MIX_NONE, mix_mode1 = CF_MIX_NONE;
#endif
    int valve_acted = 0;   /* declared here: COF_FLUSH_CK hides a goto done */
    float t0 = 0, t1 = 0;
    double h0;
    int rc = -1;
    if (!n) return 0;
#if COFQ_TEST_HASH
    if (cofq_test_hash(Q, n)) return -1;
#endif
#define COF_FLUSH_CK(x) do { if (CUDA_CHECKED(x)) goto done; } while (0)
    /* lim^2 is computed inside cf_run_rounds_dyn now, at the side's own width.
     * It used to be built here at a fixed 3 limbs, which was already the fix
     * for a 2-limb version that truncated lim0^2 for any rlim above 2^32 --
     * the same bug one width up. Keeping it next to the instantiation is what
     * stops it drifting from the splitter again: lim2 is the "prime by size"
     * threshold, and a wrong one accepts composites as prime, which surfaces
     * only as relations that fail to reconstruct. */

    /* Compact before every round. The scan is three small kernels over 131,072
     * slots -- microseconds against a stage that runs for tens of milliseconds --
     * and it is the ordered prefix scan, not an atomic append, so the job order
     * is a function of the status array alone and the output stays reproducible
     * byte for byte. */
    cf_work_t W;
    cf_sched_t S, S1;
    W.d_flag = Q->d_flag; W.d_off = Q->d_off; W.d_bsum = Q->d_bsum;
    W.d_sel = Q->d_sel;   W.d_nsel = Q->d_nsel;   W.d_part = Q->d_part[0];
    W.d_next = Q->d_nsel + 1;
    S.method = Q->meth[0]; S.rounds = rounds; S.budget = budget;
    S.curves = Q->ecm_curves; S.ecm = &Q->ecm[0];
    S.abort_after = Q->abort_after[0];
    /* chunk 0 is AUTO, not off: a volunteer cannot be asked to pick a number
     * for hardware nobody has measured, and picking none is what the field
     * failures were. An explicit value is honoured as given and never steered,
     * which is what the A/B above needs to hold one arm still. "Off" is
     * expressible as any value >= the batch -- one slice, measured
     * indistinguishable from the unchunked path. */
    {
        /* Q->chunk_cur always holds the slice currently in effect, for both
         * modes, so one place reports it and one place compares against it.
         *
         * The auto opening value is the floor and is NOT clamped to this
         * flush's n: a band whose first flush is a small partial one would
         * otherwise store that small n and then need several flushes of
         * doubling to climb back, running the full batches in between at a
         * slice far below the thread count -- the +150% regime. A stored value
         * above n is harmless, since cf_run_rounds treats any chunk >= n as
         * the single-slice case. */
        const uint32_t floor_ch = cof_chunk_floor(blocks, threads);
        const uint32_t want = chunk ? chunk
                            : (Q->chunk_cur ? Q->chunk_cur : floor_ch);
        if (Q->chunk_cur != want) {
            Q->chunk_cur = want;
            cof_report_chunk(Q->chunk_cur, n, chunk != 0);
        }
        S.chunk = Q->chunk_cur;
    }
    /* Side 1 differs in method, ECM plan and abort rule. */
    S1 = S; S1.method = Q->meth[1];
    S1.ecm = &Q->ecm[1]; S1.abort_after = Q->abort_after[1];

    COF_FLUSH_CK(cudaEventCreate(&e0));
    COF_FLUSH_CK(cudaEventCreate(&e1));
    COF_FLUSH_CK(cudaEventCreate(&e2));
    COF_FLUSH_CK(cudaEventCreate(&pk0.a)); COF_FLUSH_CK(cudaEventCreate(&pk0.b));
    COF_FLUSH_CK(cudaEventCreate(&pk1.a)); COF_FLUSH_CK(cudaEventCreate(&pk1.b));
    COF_FLUSH_CK(cudaEventCreate(&pk0_3.a)); COF_FLUSH_CK(cudaEventCreate(&pk0_3.b));
    COF_FLUSH_CK(cudaEventCreate(&pk1_3.a)); COF_FLUSH_CK(cudaEventCreate(&pk1_3.b));
    COF_FLUSH_CK(cudaEventRecord(e0, g_cof_stream));
    pk0.armed = 1; pk0_3.armed = 1; g_cof_peak = &pk0;
#if CF_LMAX >= 4
    if (Q->L0 == 4 && Q->mixed[0] && Q->mix.ready && S.method) {
        g_cof_peak = NULL;
        if (cf_run_rounds_mixed((const mz<4> *)Q->d_c0, lim0, lpb0, n, Q->d_st0,
                                Q->d_sp0, Q->d_nsp0, &S, &W, &Q->mix, NULL,
                                blocks, threads, &pk0, &pk0_3, &mix_mode0))
            goto done;
    } else
#endif
    if (cf_run_rounds_dyn(Q->L0, Q->d_c0, lim0, lpb0, n, Q->d_st0,
                          Q->d_sp0, Q->d_nsp0, &S, &W, NULL, blocks, threads))
        goto done;
    /* The class-aware gate: a record whose rational side did not split is dead
     * whatever the algebraic side does, so its side-1 job is never started. */
    g_cof_peak = NULL;
    k_cof_gate<<<blocks, threads, 0, g_cof_stream>>>(n, Q->d_st0, Q->d_st1);
    COF_FLUSH_CK(cudaEventRecord(e1, g_cof_stream));
    pk1.armed = 1; pk1_3.armed = 1; g_cof_peak = &pk1;
    W.d_part = Q->d_part[1];      /* side 0's flags stay for the count below */
#if CF_LMAX >= 4
    if (Q->L1 == 4 && Q->mixed[1] && Q->mix.ready && S1.method) {
        g_cof_peak = NULL;
        if (cf_run_rounds_mixed((const mz<4> *)Q->d_c1, lim1, lpb1, n, Q->d_st1,
                                Q->d_sp1, Q->d_nsp1, &S1, &W, &Q->mix, NULL,
                                blocks, threads, &pk1, &pk1_3, &mix_mode1))
            goto done;
    } else
#endif
    if (cf_run_rounds_dyn(Q->L1, Q->d_c1, lim1, lpb1, n, Q->d_st1,
                          Q->d_sp1, Q->d_nsp1, &S1, &W, NULL, blocks, threads))
        goto done;
    g_cof_peak = NULL;
    COF_FLUSH_CK(cudaEventRecord(e2, g_cof_stream));

    /* Instrumentation, not accounting: recorded after e2 so it cannot land in
     * the per-side timings this same flush reports. */
    k_cof_status_hist<<<blocks, threads, 0, g_cof_stream>>>(n, Q->d_st0, Q->d_st1, Q->d_nst);
    if (S.abort_after && S.abort_after < rounds)
        k_cof_abandon_count<<<blocks, threads, 0, g_cof_stream>>>(n, Q->d_st0, Q->d_part[0], Q->d_nst + 8);
    if (S1.abort_after && S1.abort_after < rounds)
        k_cof_abandon_count<<<blocks, threads, 0, g_cof_stream>>>(n, Q->d_st1, Q->d_part[1], Q->d_nst + 9);

    k_rel_flags<<<blocks, threads, 0, g_cof_stream>>>(n, Q->d_st0, Q->d_st1, Q->d_flag);
    k_scan_pass1<<<nb, TD_SCAN_BLK, 0, g_cof_stream>>>(Q->d_flag, n, Q->d_off, Q->d_bsum);
    k_scan_pass2<<<1, TD_SCAN2_THREADS, 0, g_cof_stream>>>(Q->d_bsum, nb);
    k_scan_pass3<<<nb, TD_SCAN_BLK, 0, g_cof_stream>>>(Q->d_off, n, Q->d_bsum);
    k_rel_gather<<<blocks, threads, 0, g_cof_stream>>>(n, Q->d_flag, Q->d_off, Q->rcap,
                                      Q->d_idx, Q->d_nrel);
    /* This thread's flush stream, never the device: every launch above is on
     * it, and under --q-pipeline / --cof-async the next special-q is sieving
     * on another stream that a device-wide sync would wait out (finding 108). */
    COF_FLUSH_CK(cof_sync()); COF_FLUSH_CK(cudaGetLastError());
    COF_FLUSH_CK(cudaEventElapsedTime(&t0, e0, e1));
    COF_FLUSH_CK(cudaEventElapsedTime(&t1, e1, e2));
    Q->ms_rat += t0; Q->ms_alg += t1;
#if CF_LMAX >= 4
    cf_mix_report_once(&Q->mix_seen[0], "side 0", mix_mode0);
    cf_mix_report_once(&Q->mix_seen[1], "side 1", mix_mode1);
#endif

    /* Fold mixed-width partner launch peaks into pk0/pk1 ahead of the safety
     * valve block so gen_chunksim.py's verbatim valve extraction stays intact. */
    if (!chunk && !Q->valve_parked) {
        if (pk0_3.fired) {
            float a = 0.0f, b = 0.0f;
            if (pk0.fired) COF_FLUSH_CK(cudaEventElapsedTime(&a, pk0.a, pk0.b));
            COF_FLUSH_CK(cudaEventElapsedTime(&b, pk0_3.a, pk0_3.b));
            if (!pk0.fired || b > a) { cof_peak_t t = pk0; pk0 = pk0_3; pk0_3 = t; }
        }
        if (pk1_3.fired) {
            float a = 0.0f, b = 0.0f;
            if (pk1.fired) COF_FLUSH_CK(cudaEventElapsedTime(&a, pk1.a, pk1.b));
            COF_FLUSH_CK(cudaEventElapsedTime(&b, pk1_3.a, pk1_3.b));
            if (!pk1.fired || b > a) { cof_peak_t t = pk1; pk1 = pk1_3; pk1_3 = t; }
        }
    }

    /* ---- the safety valve: an over-bound LAUNCH may descend past the floor -
     *
     * Ahead of the ordinary steering below, and independent of it: this is the
     * only path that may go below cof_chunk_floor(), and it fires only on a
     * measured launch that actually exceeded the bound. On hardware that never
     * does, nothing here executes and the behaviour is bit-for-bit what it was.
     */
    if (!chunk && !Q->valve_parked) {
        float pm0 = 0.0f, pm1 = 0.0f;
        if (pk0.fired) COF_FLUSH_CK(cudaEventElapsedTime(&pm0, pk0.a, pk0.b));
        if (pk1.fired) COF_FLUSH_CK(cudaEventElapsedTime(&pm1, pk1.a, pk1.b));
        const int use0 = pk0.fired && (!pk1.fired || pm0 > pm1);
        const float launch_ms = use0 ? pm0 : pm1;
        const uint32_t peak_slice = use0 ? pk0.slice : pk1.slice;
        const int peak_w = use0 ? pk0.width : pk1.width;
        const int peak_width = peak_w ? ((use0 ? 0 : 16) | peak_w) : 0;
        if (launch_ms > COF_LAUNCH_TARGET_MS) {
            /* The slice this launch actually ran; see both uses below. Under
             * mixed-width ECM each stream slices against hn3 or hn4 rather
             * than n, so peak_slice carries the true slice that produced
             * launch_ms. */
            uint32_t eff = Q->chunk_cur < n ? Q->chunk_cur : n;
            if (peak_slice && peak_slice < eff) eff = peak_slice;
            /* Proportional, at 0.8x the bound: from a large overshoot this
             * lands in one flush where halving needs several, and every flush
             * spent descending is a flush run at a size already known to be
             * dangerous.
             *
             * SCALED FROM THE SLICE THAT RAN, NOT FROM chunk_cur. cf_run_rounds
             * launches min(chunk, n) records, so launch_ms is the cost of `eff`
             * records and `eff` is what the ratio applies to. Scaling chunk_cur
             * instead divides the wrong quantity whenever the two differ --
             * which is not exotic: cof_chunk_floor() exceeds CQ_FLUSH on any
             * card with 86 or more SMs (a 4090's 196,608 against 131,072), so
             * the opening chunk is ALWAYS larger than n there. A 1100 ms
             * launch then descended 196,608 -> 142,987, still above n, leaving
             * the slice and the launch completely unchanged; from `eff` it
             * descends 131,072 -> 95,325 and bites on the first firing. */
            const double want = (double)eff
                              * ((double)COF_LAUNCH_TARGET_MS * 0.8)
                              / (double)launch_ms;
            uint32_t next = want < (double)COF_CHUNK_HARD_FLOOR
                          ? COF_CHUNK_HARD_FLOOR : (uint32_t)want;
            if (next >= Q->chunk_cur) next = Q->chunk_cur / 2;   /* always move */
            if (next < COF_CHUNK_HARD_FLOOR) next = COF_CHUNK_HARD_FLOOR;
            /* THE VALVE NEVER RAISES. The clamp above is what makes this
             * necessary: where cof_chunk_floor() is itself below
             * COF_CHUNK_HARD_FLOOR -- `--blocks 1 --threads 256` gives 256 --
             * the chunk opens at 256, the clamp lifts `next` to 1024, and the
             * valve would enlarge the launch it is trying to shorten, print it
             * as a descent, and then oscillate against the steering's floor.
             * Clamped here rather than by reordering the two lines above,
             * because HARD_FLOOR must still stop a descent going below it. */
            if (next > Q->chunk_cur) next = Q->chunk_cur;
            /* IS THE BOUND REACHABLE AT ALL? See eff_prev_valve. Two
             * measurements at genuinely different SLICE sizes give the affine
             * response 8h documents: a serial ECM-chain floor plus a
             * per-record term. Extrapolate the serial floor; if that alone is
             * over the bound, no chunk size can meet it and subdividing
             * further only multiplies per-launch overhead.
             *
             * PARKS IN PLACE. It never restores a larger chunk -- the reduction
             * already achieved is the safest launch this device has been shown
             * to run, and giving it back trades a launch that survives the
             * watchdog for one that may not. That also makes a park triggered
             * by a noisy measurement conservative rather than dangerous. */
            int unreachable = 0;
            if (Q->eff_prev_valve > eff && Q->ms_prev_valve > 0.0f &&
                (!Q->width_prev_valve || !peak_width ||
                 Q->width_prev_valve == peak_width)) {
                if (launch_ms >= Q->ms_prev_valve) {
                    unreachable = 1;      /* smaller slice, no faster at all */
                } else {
                    const double slope = (double)(Q->ms_prev_valve - launch_ms)
                                       / (double)(Q->eff_prev_valve - eff);
                    const double serial = (double)launch_ms
                                        - slope * (double)eff;
                    if (serial >= (double)COF_LAUNCH_TARGET_MS) unreachable = 1;
                }
            }
            if (unreachable) {
                fprintf(stderr,
                        "  cofactor: %u -> %u records/launch moved"
                        " %.0f -> %.0f ms, so the launch is not chunk-bound"
                        " and no slice can meet the %.0f ms bound; parking"
                        " here at %u records/launch\n",
                        Q->eff_prev_valve, eff,
                        (double)Q->ms_prev_valve, (double)launch_ms,
                        (double)COF_LAUNCH_TARGET_MS, Q->chunk_cur);
                Q->valve_parked = 1;
                valve_acted = 1;
            } else if (next != Q->chunk_cur) {
                fprintf(stderr,
                        "  cofactor: kernel launch %.0f ms is over this build's"
                        " %.0f ms bound; %u -> %u records/launch\n",
                        (double)launch_ms, (double)COF_LAUNCH_TARGET_MS,
                        Q->chunk_cur, next);
                /* Recorded BEFORE the assignment, for the guard above, and
                 * as the SLICE that ran rather than the chunk that named it. */
                Q->eff_prev_valve = eff;
                Q->ms_prev_valve = launch_ms;
                Q->width_prev_valve = peak_width;
                Q->chunk_cur = next;
                S.chunk = Q->chunk_cur;
                /* Sticky, so the steering's floor cannot pull it back up. */
                Q->chunk_ceiling = next;
                valve_acted = 1;
            } else {
                /* ALREADY AT COF_CHUNK_HARD_FLOOR AND STILL OVER THE BOUND.
                 * next == chunk_cur, so there is nothing left to subdivide --
                 * and because the branch above is what advances the guard's
                 * reference, without this the valve would re-measure the same
                 * floor every flush, print nothing and never conclude
                 * anything.
                 *
                 * PARKS HERE, NOT AT THE SIZE IT CAME FROM, and that is the
                 * difference from the no-progress branch above. The descent
                 * did shorten the launch -- measured on an RTX 3090 at a
                 * 200 ms bound, 6865 ms at the floor against 25449 ms at one
                 * grid -- it simply cannot reach the bound. Handing the
                 * throughput back would be trading a launch that survives the
                 * WATCHDOG for one that does not: the bound carries 2x margin
                 * on the TDR it is derived from, so over the bound is not over
                 * the watchdog, and over the bound by 2.4x is. Restoring is
                 * only safe when the shorter launch bought nothing, which is
                 * exactly the branch above. */
                fprintf(stderr,
                        "  cofactor: %u records/launch is the floor and the"
                        " launch is still %.0f ms, so no chunk size can meet"
                        " the %.0f ms bound; parking here rather than giving"
                        " the reduction back\n",
                        Q->chunk_cur, (double)launch_ms,
                        (double)COF_LAUNCH_TARGET_MS);
                Q->valve_parked = 1;
                valve_acted = 1;
            }
        } else if (Q->eff_prev_valve) {
            /* UNDER THE BOUND, SO THE HISTORY IS SPENT. The guard above
             * compares this launch against the one that provoked the last
             * descent, and the valve only speaks when it is over the bound --
             * so without this the reference could be fifty flushes old. A
             * machine that merely got slower later would then satisfy
             * `within 10% of the old measurement at a smaller chunk`, be read
             * as "descending does not help", and have the LARGER chunk
             * restored: a longer launch, concluded from two measurements taken
             * under different conditions. Resetting here means the guard only
             * ever compares consecutive over-bound flushes. */
            Q->eff_prev_valve = 0;
            Q->ms_prev_valve = 0.0f;
            Q->width_prev_valve = 0;
        }
    }

    /* Steer the NEXT flush. Only in auto mode, and only ever between flushes,
     * so the slice is fixed for the whole of the one just measured.
     *
     * Halving on an overrun and doubling on a large margin (rather than
     * scaling by the ratio) keeps this from chasing a single noisy flush; a
     * band runs many of them. The floor is the real protection -- a device slow
     * enough to stay over budget simply parks there, which is the free point
     * for it, and a device fast enough grows to one slice and stops. */
    if (!chunk && !valve_acted) {
        uint32_t floor_ch = cof_chunk_floor(blocks, threads);
        const uint32_t was = Q->chunk_cur;
#ifndef COF_CHUNK_NO_CEILING
        /* A measured over-bound launch has already proved that a full grid of
         * records does not fit this device's watchdog, so the floor -- which
         * is one record per thread and nothing more -- stops being a lower
         * limit. Without this the clamp below restores the rejected size on
         * the very next flush. COF_CHUNK_NO_CEILING is chunkcheck.sh's
         * control build; it must fail the gate. */
        if (Q->chunk_ceiling && floor_ch > Q->chunk_ceiling)
            floor_ch = Q->chunk_ceiling;
#endif
        const float stage = t0 + t1;
        if (stage > COF_CHUNK_TARGET_MS) {
            const uint32_t half = Q->chunk_cur / 2;
            Q->chunk_cur = (half > floor_ch) ? half : floor_ch;
        } else if (stage < COF_CHUNK_TARGET_MS / 4.0f && Q->chunk_cur < Q->cap) {
            /* Capped at the QUEUE CAPACITY, not at this flush's n. Several of
             * pipeline.cuh's cofq_flush call sites are checkpoint- or
             * stop-driven, so a band's first flush can be far smaller than a
             * full one; capping at that n would store the small value and then
             * need one flush per doubling to climb back, running the full
             * flushes in between at a slice far below the grid width -- the
             * +50.7% (32768) to +150.7% (16384) regime measured on the 3090.
             * That is the same trap the opening value above is unclamped to
             * avoid. cap is the real ceiling: n <= Q->cap always, and a stored
             * value above n costs nothing because cf_run_rounds treats any
             * chunk >= n as the single-slice case. */
            Q->chunk_cur = (Q->chunk_cur > Q->cap / 2) ? Q->cap
                                                       : Q->chunk_cur * 2;
            /* REACHABLE, BUT ONLY ON A SMALL FLUSH -- an earlier version of
             * this comment claimed outright that it cannot run here. `stage`
             * is t0+t1 over a whole side, which for a full CQ_FLUSH is tens of
             * times the 62.5 ms threshold, but pipeline.cuh's checkpoint- and
             * stop-driven call sites flush a few thousand records, where t0+t1
             * genuinely falls under it. So growth does run occasionally, and
             * being unclamped it is the one path that can lift chunk_cur back
             * over a ceiling set from an inflated measurement -- an accidental
             * relief valve, not a designed one, and it cannot be relied on.
             *
             * NOT clamped by chunk_ceiling, and that is deliberate.
             *
             * The ceiling exists to stop the FLOOR restoring a size a measured
             * launch has rejected; capping growth with it as well is a
             * different thing, and on a port whose steering is a real
             * measurement it is harmful. The interactivity watchdog is
             * contention-dependent (9z-p), so one busy moment sets a ceiling
             * from an inflated launch -- an M1 at 36864 records measuring
             * 1200 ms sets 24576 -- and the process could then never climb
             * back once the machine went idle, though every later measurement
             * said it should. A measurement-driven controller does not need
             * protecting from growth: if it grows too far, the next launch is
             * over the bound and it descends again, which is the loop working.
             *
             * This branch is in any case unreachable here, where `stage` is a
             * whole side's sum and never falls below a quarter of the target.
             * It was clamped for the Metal port's benefit, where it IS live --
             * which is exactly where the cap does the damage. */
        }
        if (Q->chunk_cur != was) cof_report_chunk(Q->chunk_cur, n, 0);
    }

    COF_FLUSH_CK(cof_d2h(&nr, Q->d_nrel, 4));
    /* The width invariant, asserted rather than trusted: cof_classify rejects
     * a residual above mfb and resolve_and_check_cofactor_config refuses an mfb above
     * CF_WIDTH_BITS(L), so a record that did not fit its side's limbs means one of those
     * two is wrong. Stop -- the alternative is a relation built from a
     * truncated cofactor, which reconstructs to the wrong norm and is far
     * harder to trace back here. */
    COF_FLUSH_CK(cof_d2h(&novf, Q->d_ovf, 4));
    if (novf) {
        fprintf(stderr, "  cofac queue: %u residual(s) exceeded the %d/%d-limb"
                " cofactor width; mfb and the width are out of step\n",
                novf, Q->L0, Q->L1);
        goto done;
    }
    /* Unreachable while rcap == cap, which it now is: every relation comes from
     * a distinct queued record, so nr <= n <= cap. It was reachable under the
     * old rcap = cap/4, which assumed relations were at most a quarter of
     * candidates -- true at the c183's 2%, false at the c123's 56%, and it
     * failed a whole band. Kept as an assertion on that invariant rather than
     * deleted, because it is one comparison per flush and the sizing is the
     * kind of thing a later change quietly revisits. */
    if (nr > Q->rcap) {
        fprintf(stderr, "  cofac queue: %u relations in a flush of %u exceeds"
                " the %u readback slots (rcap invariant broken)\n",
                nr, n, Q->rcap);
        goto done;
    }
    Q->nseen += n; Q->nrel += nr;
    {   /* cumulative on the device, so this is a snapshot of the total rather
         * than a per-flush delta -- assign, do not add. */
        unsigned long long h[10];
        if (!CUDA_CHECKED(cof_d2h(h, Q->d_nst, sizeof h)))
            for (int sd = 0; sd < 2; sd++) {
                for (int k = 0; k < 4; k++) Q->nst[sd][k] = h[sd * 4 + k];
                Q->nabandon[sd] = h[8 + sd];
            }
    }
    if (!nr) { Q->n = 0; rc = 0; goto done; }

    k_rel_pack<<<blocks, threads, 0, g_cof_stream>>>(nr, Q->d_idx, *Q, O->d_a, O->d_b,
                                    O->d_f0, O->d_fn0, O->d_f1, O->d_fn1,
                                    O->d_sp0, O->d_nsp0, O->d_sp1, O->d_nsp1);
    COF_FLUSH_CK(cof_sync()); COF_FLUSH_CK(cudaGetLastError());
    cofq_writer_wait(O);   /* the last batch is still in the arrays below */
    h0 = host_ms();
    COF_FLUSH_CK(cof_d2h(O->a, O->d_a, (size_t)nr * 8));
    COF_FLUSH_CK(cof_d2h(O->b, O->d_b, (size_t)nr * 8));
    COF_FLUSH_CK(cof_d2h(O->f0, O->d_f0, (size_t)nr * TD_FMAX * 4));
    COF_FLUSH_CK(cof_d2h(O->f1, O->d_f1, (size_t)nr * TD_FMAX * 4));
    COF_FLUSH_CK(cof_d2h(O->fn0, O->d_fn0, nr));
    COF_FLUSH_CK(cof_d2h(O->fn1, O->d_fn1, nr));
    COF_FLUSH_CK(cof_d2h(O->sp0, O->d_sp0, (size_t)nr * CF_MAXFAC * 8));
    COF_FLUSH_CK(cof_d2h(O->sp1, O->d_sp1, (size_t)nr * CF_MAXFAC * 8));
    COF_FLUSH_CK(cof_d2h(O->nsp0, O->d_nsp0, nr));
    COF_FLUSH_CK(cof_d2h(O->nsp1, O->d_nsp1, nr));
    /* On the writer thread; here only when it could not be started. */
    if (fo) {
        const int wp = cofq_writer_post(O, nr, fo);
        if (wp == -2) {
            fprintf(stderr, "  internal error: a relation batch was read back"
                    " while the writer was still writing the last one\n");
            goto done;
        }
        if (wp) cofq_write_lines(O, nr, fo);
    }
    Q->ms_host += host_ms() - h0;
    Q->n = 0;
    rc = 0;

done:
    if (pk0.a) cudaEventDestroy(pk0.a);
    if (pk0.b) cudaEventDestroy(pk0.b);
    if (pk1.a) cudaEventDestroy(pk1.a);
    if (pk1.b) cudaEventDestroy(pk1.b);
    if (pk0_3.a) cudaEventDestroy(pk0_3.a);
    if (pk0_3.b) cudaEventDestroy(pk0_3.b);
    if (pk1_3.a) cudaEventDestroy(pk1_3.a);
    if (pk1_3.b) cudaEventDestroy(pk1_3.b);
    g_cof_peak = NULL;
    if (e0 && CUDA_CHECKED(cudaEventDestroy(e0)) && rc == 0) rc = -1;
    if (e1 && CUDA_CHECKED(cudaEventDestroy(e1)) && rc == 0) rc = -1;
    if (e2 && CUDA_CHECKED(cudaEventDestroy(e2)) && rc == 0) rc = -1;
#undef COF_FLUSH_CK
    return rc;
}

/* ---- host driver: cofactorise an emitted candidate batch ---------------- *
 *
 * Reads the file `--candidates` writes -- `res0,res1:a,b:f0:f1`, res negative
 * when that side still needs splitting -- and emits the relations that come out
 * of it. Deliberately a separate entry point from the pipeline for now: the
 * corpus is 1,958,036 real candidates from a 1,000-q band, which is a far
 * better test of the splitter than one q's worth would be, and it keeps the
 * algorithm measurable before it is wired into the band loop.
 */

/* OR of every limb from HI upward -- "is there anything above the low HI
 * limbs". Written as a loop over L rather than as a named limb so that raising
 * CF_LMAX cannot leave a limb unexamined by a fit test; the two places that
 * asked `v[2]` directly were both correct only at exactly 3 limbs. */
template <int L, int HI> CF_HD uint32_t cf_hi_limbs(const mz<L> *x)
{
    uint32_t o = 0;
    for (int i = HI; i < L; i++) o |= x->v[i];   /* L - HI is 1 or 2 */
    return o;
}

/* Nonzero if x does not fit width W's arithmetic: anything in the limbs
 * above W, and where CF_WIDTH_BITS(W) stops short of 32*W bits (W = 4, whose
 * product needs n < 2^127), the bits above that too. */
template <int L, int W> CF_HD uint32_t cf_over_width(const mz<L> *x)
{
    return cf_hi_limbs<L, W>(x) | cf_top_over<W>(x->v[W - 1]);
}

/* Decimal to L limbs. Returns 0 if it does not fit. */
template <int L>
static int cf_from_dec(mz<L> *r, const char *s, int *needs_split)
{
    *needs_split = 0;
    if (*s == '-') { *needs_split = 1; s++; }
    for (int i = 0; i < L; i++) r->v[i] = 0;
    for (; *s >= '0' && *s <= '9'; s++) {
        uint64_t c = (uint64_t)(*s - '0');
        for (int i = 0; i < L; i++) {
            uint64_t t = (uint64_t)r->v[i] * 10u + c;
            r->v[i] = (uint32_t)t;
            c = t >> 32;
        }
        if (c) return 0;
    }
    return 1;
}

typedef struct {
    uint32_t nrec, njob[2], nsplit[2], ndead[2], nstuck[2], nrel;
    double ms[2];
} cof_stat_t;

/* One side's queue: launch, then relaunch whatever is still CF_INCOMPLETE with
 * a different rho constant and a bigger budget. The escalation is the point --
 * a cofactor that resists c=1 is not a cofactor that cannot be split, so the
 * only correct way to stop is to run out of ROUNDS, and even then the record is
 * reported as stuck rather than counted as dead. */
template <int L>
static int cf_run_side(mz<L> *h_n, uint32_t nj, uint64_t lim, uint32_t lpb,
                       uint8_t *h_status, uint64_t *h_fac, uint8_t *h_nfac,
                       int blocks, int threads, int verbose, double *ms_out,
                       const cf_sched_t *S, const char *side_name, int mixed = 0)
{
    mz<L> *d_n = NULL; uint8_t *d_status = NULL, *d_nfac = NULL;
    uint64_t *d_fac = NULL;
    unsigned long long *d_iters = NULL, *h_iters = NULL;
    cf_work_t W;
    const uint32_t nb = (nj + TD_SCAN_BLK - 1) / TD_SCAN_BLK;
    mz<L> lim2;
    cudaEvent_t e0, e1;
    float ms = 0;
#if CF_LMAX >= 4
    cf_mix_t mix;
    memset(&mix, 0, sizeof(mix));
#endif
    (void)mixed;
    if (!nj) { *ms_out = 0; return 0; }
    memset(&W, 0, sizeof(W));

    if (cf_lim2<L>(&lim2, lim)) return -1;
    CK(cudaMalloc(&d_n, (size_t)nj * sizeof(mz<L>)));
    CK(cudaMalloc(&d_status, nj));
    CK(cudaMalloc(&d_nfac, nj));
    CK(cudaMalloc(&d_fac, (size_t)nj * CF_MAXFAC * 8));
    CK(cudaMalloc(&d_iters, (size_t)nj * 8));
    /* The standalone path used to run every slot every round, because the
     * compaction lived only in the inline queue. Same executor now, so it gets
     * the same scheduling -- and the same output, which the golden test pins. */
    CK(cudaMalloc(&W.d_flag, (size_t)nj * 4));
    CK(cudaMalloc(&W.d_off,  (size_t)nj * 4));
    CK(cudaMalloc(&W.d_bsum, (size_t)nb * 4));
    CK(cudaMalloc(&W.d_sel,  (size_t)nj * 4));
    CK(cudaMalloc(&W.d_nsel, 8));   /* + W.d_next, below */
    CK(cudaMalloc(&W.d_part, nj));
    W.d_next = W.d_nsel + 1;
    CK(cudaMemcpy(d_n, h_n, (size_t)nj * sizeof(mz<L>), cudaMemcpyHostToDevice));
    CK(cudaMemset(d_status, CF_INCOMPLETE, nj));
    CK(cudaMemset(d_nfac, 0, nj));
    CK(cudaMemset(d_iters, 0, (size_t)nj * 8));
#if CF_LMAX >= 4
    int mix_mode = CF_MIX_NONE;
    if constexpr (L == 4) {
        if (mixed && S->method) {
            /* Optional acceleration: on OOM cf_mix_init clears the CUDA error,
             * logs the fallback, and leaves mix.ready = 0 for uniform 4-limb. */
            (void)cf_mix_init(&mix, nj, 1);
        }
    }
#endif
    cudaEventCreate(&e0); cudaEventCreate(&e1);

    cudaEventRecord(e0);
    int run_rc = 0;
#if CF_LMAX >= 4
    if constexpr (L == 4) {
        if (mix.ready)
            run_rc = cf_run_rounds_mixed(d_n, lim, lpb, nj, d_status, d_fac, d_nfac,
                                         S, &W, &mix, d_iters, blocks, threads,
                                         NULL, NULL, &mix_mode);
        else
            cf_run_rounds<L>(d_n, lim2, lpb, nj, d_status, d_fac, d_nfac,
                             S, &W, d_iters, blocks, threads);
    } else
#endif
    {
        cf_run_rounds<L>(d_n, lim2, lpb, nj, d_status, d_fac, d_nfac,
                         S, &W, d_iters, blocks, threads);
    }
    /* Release before returning. run_cofac calls this twice -- once per side,
     * possibly at different widths -- on the same device, so a bare `return -1`
     * here left the second call short by everything the first had allocated: on
     * the 1.96M-record corpus, hundreds of MB, and the second side then fails
     * for a reason that has nothing to do with itself. */
    if (run_rc || cudaGetLastError() != cudaSuccess) {
        fprintf(stderr, "  cofac: launch failed\n");
#if CF_LMAX >= 4
        cf_mix_free(&mix);
#endif
        cudaFree(d_n); cudaFree(d_status); cudaFree(d_nfac); cudaFree(d_fac);
        cudaFree(d_iters);
        cudaFree(W.d_flag); cudaFree(W.d_off); cudaFree(W.d_bsum);
        cudaFree(W.d_sel); cudaFree(W.d_nsel); cudaFree(W.d_part);
        cudaEventDestroy(e0); cudaEventDestroy(e1);
        return -1;
    }
    cudaEventRecord(e1);
    CK(cudaEventSynchronize(e1));
#if CF_LMAX >= 4
    cf_mix_free(&mix);
#endif
    cudaEventElapsedTime(&ms, e0, e1);
    *ms_out = ms;
#if CF_LMAX >= 4
    if (verbose && mix_mode != CF_MIX_NONE) {
        uint8_t seen = 0;
        cf_mix_report_once(&seen, side_name ? side_name : "cofactor", mix_mode);
    }
#endif
    /* Named by SIDE, not keyed on L. Keyed on L it said "side 3-limb queue"
     * twice as soon as both sides became 3 limbs -- the same information loss
     * the summary block below was fixed for, and it would come straight back
     * now that 4/4 is a legal shape. run_cofac calls rational first. */
    if (verbose) printf("  %s queue: %u jobs, %d rounds, %.1f ms\n",
                        side_name ? side_name : "cofactor", nj, S->rounds, ms);

    CK(cudaMemcpy(h_status, d_status, nj, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(h_nfac, d_nfac, nj, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(h_fac, d_fac, (size_t)nj * CF_MAXFAC * 8, cudaMemcpyDeviceToHost));
    /* The abort rule's share of the stuck count, as the inline queue reports
     * it: unresolved, and never split once. */
    if (verbose && S->abort_after && S->abort_after < S->rounds) {
        uint8_t *h_part = (uint8_t *)malloc(nj);
        if (h_part) {
            uint32_t nab = 0;
            CK(cudaMemcpy(h_part, W.d_part, nj, cudaMemcpyDeviceToHost));
            for (uint32_t k = 0; k < nj; k++)
                nab += (h_status[k] == CF_INCOMPLETE && !h_part[k]);
            printf("  %s: %u records abandoned by the abort rule after round %d\n",
                   side_name ? side_name : "cofactor", nab, S->abort_after);
            free(h_part);
        }
    }

    /* Where does the bounded splitting work actually go? Rho reports loop
     * iterations. ECM reports ladder bits plus every stage-2 giant step and
     * selected pair, including a swallowed-factor replay; gcd work is excluded.
     * The units are meaningful within a method, while device-event time compares
     * methods. Keeping stage 1's original counter matters: observability must
     * not itself increase that kernel's register footprint. */
    h_iters = (unsigned long long *)malloc((size_t)nj * 8);
    if (h_iters) {
        unsigned long long it[6] = {0,0,0,0,0,0}, tot = 0;
        uint32_t cnt[6] = {0,0,0,0,0,0};
        CK(cudaMemcpy(h_iters, d_iters, (size_t)nj * 8, cudaMemcpyDeviceToHost));
        for (uint32_t k = 0; k < nj; k++) {
            int s = h_status[k]; if (s < 0 || s > 5) s = 5;
            it[s] += h_iters[k]; cnt[s]++; tot += h_iters[k];
        }
        if (verbose && tot) {
            static const char *nm[6] = {"split ok", "dead", "stuck", "overflow", "?", "?"};
            printf("  %d-limb %s, by outcome (total %.3g):\n", L,
                   S->method ? "ECM work units (ladder bits + stage-2 walk)"
                             : "rho iterations",
                   (double)tot);
            for (int s = 0; s < 4; s++)
                if (cnt[s]) printf("    %-9s %8u jobs  %6.2f%% of work   %9.0f mean\n",
                                   nm[s], cnt[s], 100.0 * (double)it[s] / (double)tot,
                                   (double)it[s] / cnt[s]);
        }
        free(h_iters);
    }

    cudaFree(d_n); cudaFree(d_status); cudaFree(d_nfac); cudaFree(d_fac);
    cudaFree(d_iters);
    cudaFree(W.d_flag); cudaFree(W.d_off); cudaFree(W.d_bsum);
    cudaFree(W.d_sel); cudaFree(W.d_nsel); cudaFree(W.d_part);
    cudaEventDestroy(e0); cudaEventDestroy(e1);
    return 0;
}


/* Run one side at a runtime width, narrowing from the parse's CF_LMAX-wide
 * array. The parse cannot know how wide a decimal cofactor is until it has
 * read it, so it always runs at the widest width this build has and the
 * narrowing happens here -- one pass over a host array on a diagnostic path,
 * against duplicating the whole parser per width.
 *
 * The high-limb check is not decoration. Narrowing is precisely the silent
 * truncation the width machinery exists to remove, so a value that does not
 * fit the requested width fails the batch instead of being cut down to it. */
template <int L>
static int cf_run_side_at(const mz<CF_LMAX> *h_n, uint32_t nj, uint64_t lim,
                          uint32_t lpb, uint8_t *h_status, uint64_t *h_fac,
                          uint8_t *h_nfac, int blocks, int threads, int verbose,
                          double *ms_out, const cf_sched_t *S,
                          const char *side_name, int mixed = 0)
{
    mz<L> *nn = (mz<L> *)malloc((size_t)(nj ? nj : 1) * sizeof(mz<L>));
    int r;
    if (!nn) {
        fprintf(stderr, "  cofac: out of memory narrowing to %d limbs\n", L);
        return -1;
    }
    for (uint32_t k = 0; k < nj; k++) {
        /* cf_over_width, not a hand-rolled loop: the helper exists precisely
         * so that a fit test is written once as a loop over the width, and a
         * second copy here would be the one place a new limb went unexamined
         * if CF_LMAX ever moves again. It also holds L = 4 to 127 bits. */
        if (cf_over_width<CF_LMAX, L>(&h_n[k])) {
            fprintf(stderr, "  cofac: %s record %u does not fit %d limbs"
                    " (%u bits)\n", side_name ? side_name : "cofactor", k, L,
                    CF_WIDTH_BITS(L));
            free(nn); return -1;
        }
        for (int i = 0; i < L; i++) nn[k].v[i] = h_n[k].v[i];
    }
    r = cf_run_side<L>(nn, nj, lim, lpb, h_status, h_fac, h_nfac,
                       blocks, threads, verbose, ms_out, S, side_name, mixed);
    free(nn);
    return r;
}

static int cf_run_side_dyn(int L, const mz<CF_LMAX> *h_n, uint32_t nj,
                           uint64_t lim, uint32_t lpb, uint8_t *h_status,
                           uint64_t *h_fac, uint8_t *h_nfac, int blocks,
                           int threads, int verbose, double *ms_out,
                           const cf_sched_t *S, const char *side_name,
                           int mixed = 0)
{
    switch (L) {
    case 3: return cf_run_side_at<3>(h_n, nj, lim, lpb, h_status, h_fac,
                                     h_nfac, blocks, threads, verbose, ms_out,
                                     S, side_name, 0);
#if CF_LMAX >= 4
    case 4: return cf_run_side_at<4>(h_n, nj, lim, lpb, h_status, h_fac,
                                     h_nfac, blocks, threads, verbose, ms_out,
                                     S, side_name, mixed);
#endif
    default: break;
    }
    fprintf(stderr, "  cofac: this build has no %d-limb splitter"
            " (CF_LMAX = %d)\n", L, CF_LMAX);
    return -1;
}

/* ---- post-cofactor reconstruction gate --------------------------------- *
 *
 * The existing gate (pipe_td_verify) checks trial division's factors against
 * the norm BEFORE splitting, so it says nothing about the primes the
 * cofactoriser emits. This one runs over the emitted relation file, which both
 * the inline queue and the standalone splitter write in the same format, so one
 * implementation gates both paths.
 *
 * For each relation it recomputes F(a,b) and G(a,b) exactly from the
 * polynomial, divides out every recorded factor, and requires the remainder to
 * be exactly 1 with every prime within its side's lpb. That is the property a
 * relation actually has to have, and nothing upstream establishes it: a
 * truncated 33-bit factor, a dropped power of two, or a split that emitted a
 * composite all reconstruct wrongly here and nowhere else.
 */
static int cf_norm_exact(bn_t *out, const tdpoly_t *P, int64_t a, int64_t b)
{
    bns_t acc; bns_zero(&acc);
    const uint64_t ua = (uint64_t)(a < 0 ? -a : a), ub = (uint64_t)(b < 0 ? -b : b);
    const int sa = a < 0 ? -1 : 1, sb = b < 0 ? -1 : 1;
    int ovf = 0;
    for (int k = 0; k <= P->deg; k++) {
        bn_t term = P->c[k];
        int s = P->sign[k];
        if (bn_is_zero(&term)) continue;
        for (int e = 0; e < k; e++) { if (bn_mul_u64(&term, ua)) ovf = 1; s *= sa; }
        for (int e = 0; e < P->deg - k; e++) { if (bn_mul_u64(&term, ub)) ovf = 1; s *= sb; }
        if (bns_addmag(&acc, &term, s)) ovf = 1;
    }
    *out = acc.m;
    return ovf;
}

/* ---- 64-bit helpers for the gate --------------------------------------- *
 *
 * HOST ONLY, and deliberately so: `__uint128_t` is a compiler extension, and
 * these run once per emitted factor in a verification pass, never in a kernel.
 * They exist because raising lpb past 32 moved the gate's own arithmetic out
 * of range -- a 33-bit prime cannot be primality-tested by bench_is_prime32
 * nor divided out by bn_divmod_u32_pre, so without these the gate would have
 * had to skip exactly the factors the widening introduces. */

/* x /= d, returning the remainder. Steps in 64-BIT limbs, not 32: with a
 * divisor above 2^32 a 32-bit-limb long division produces quotient digits that
 * do not fit the limb they are stored in. */
static uint64_t cf_bn_divmod_u64(bn_t *x, uint64_t d)
{
    uint64_t rem = 0;
    for (int i = BN_LIMBS - 2; i >= 0; i -= 2) {
        const uint64_t lo = ((uint64_t)x->v[i + 1] << 32) | x->v[i];
        const uint64_t q = bench_div_u128_u64(rem, lo, d, &rem);
        x->v[i] = (uint32_t)q;
        x->v[i + 1] = (uint32_t)(q >> 32);
    }
    return rem;
}

/* REQUIRES a < m and b < m. That was a free-standing nicety while this was
 * __int128 arithmetic, which just computes the remainder whatever the inputs.
 * It is load-bearing now: bench_div_u128_u64 is _udiv128 on MSVC x64, and
 * _udiv128 raises a hardware divide-overflow (#DE) when the quotient does not
 * fit 64 bits. a, b < m keeps a*b < m^2 and so the quotient below m, which is
 * the only thing standing between this and a Windows-only crash in the
 * primality test. cf_is_prime64 reduces its witnesses (W[i] % n) for exactly
 * this reason; a future caller that does not must reduce first. */
static uint64_t cf_mulmod64(uint64_t a, uint64_t b, uint64_t m)
{
    const bench_u128_t v = bench_mul_u64_wide(a, b);
    uint64_t rem = 0;
    (void)bench_div_u128_u64(v.hi, v.lo, m, &rem);
    return rem;
}

/* Miller-Rabin over the seven bases that are DETERMINISTIC for every n < 2^64
 * (Jaeschke / Sinclair). Not probabilistic: the gate's whole purpose is to
 * catch a composite emitted as a prime, so a test that can be fooled by one
 * would be no test at all. */
static int cf_is_prime64(uint64_t n)
{
    static const uint64_t W[7] = { 2, 325, 9375, 28178, 450775, 9780504,
                                   1795265022 };
    uint64_t d = n - 1;
    int s = 0;
    if (n < 2) return 0;
    if (!(n & 1)) return n == 2;
    while (!(d & 1)) { d >>= 1; s++; }
    for (int i = 0; i < 7; i++) {
        uint64_t a = W[i] % n, x = 1, p = a;
        uint64_t e = d;
        int r, composite = 1;
        if (!a) continue;                 /* n divides the witness */
        while (e) {
            if (e & 1) x = cf_mulmod64(x, p, n);
            p = cf_mulmod64(p, p, n);
            e >>= 1;
        }
        if (x == 1 || x == n - 1) continue;
        for (r = 1; r < s; r++) {
            x = cf_mulmod64(x, x, n);
            if (x == n - 1) { composite = 0; break; }
        }
        if (composite) return 0;
    }
    return 1;
}

/* Returns 0 if every relation reconstructs, else the number that did not. */
/* One line, verified in place (the parse writes NULs over the separators).
 * Returns 1 if it rebuilds both norms exactly, 0 if it does not, and -1 for a
 * comment or blank that is not a relation at all.
 *
 * Split out of cf_check_relations so resume can spot-check a handful of lines
 * from the head and tail of a multi-gigabyte .part instead of rescanning it. */
static int cf_check_one(char *line, tdpoly_t *tp, uint32_t lpb0, uint32_t lpb1,
                        uint32_t *nprime, uint32_t *ncomp, uint32_t *nonprim)
{
    int64_t a, b;
    char *p = line, *e;
    if (*p == '#' || *p == '\n' || !*p) return -1;
    a = strtoll(p, &e, 10); if (*e != ',') return 0;
    b = strtoll(e + 1, &e, 10); if (*e != ':') return 0;
    {
            bn_t N[2];
            char *fld[2];
            int side, bad = 0;
            /* fields: "a,b" ":" side-0 primes ":" side-1 primes */
            fld[0] = e + 1;
            fld[1] = strchr(fld[0], ':');
            if (!fld[1]) return 0;
            *fld[1]++ = 0;
            { char *nlp = strchr(fld[1], '\n'); if (nlp) *nlp = 0; }
            if (cf_norm_exact(&N[1], &tp[1], a, b) ||
                cf_norm_exact(&N[0], &tp[0], a, b)) return 0;
            /* PRIMITIVITY. Both norms can rebuild to exactly 1 and the
             * relation still be worthless: if gcd(a,b) = g > 1 then (a,b) is
             * g times a smaller pair and carries no new information, and
             * msieve refuses it outright ("error -6", relation.c). This gate
             * checked every factor and both norms but not this, which is why a
             * whole band of non-primitive relations shipped before anyone
             * noticed downstream. See the primitivity note on
             * k_intersect_compact for how they arise. */
            {
                int64_t u = a < 0 ? -a : a, v = b < 0 ? -b : b;
                while (v) { int64_t t = u % v; u = v; v = t; }
                /* Return 2, NOT 0. A non-primitive relation reconstructs
                 * perfectly -- both norms rebuild, every factor prime and in
                 * range -- so folding it into the "does not reconstruct" count
                 * makes the RESUME spot-check refuse a sound .part with a
                 * false diagnosis, sending the operator after file corruption
                 * or a wrong polynomial. The two callers want opposite things:
                 * the --check-relations GATE must fail on it, while resume must
                 * not, because a .part written by a pre-finding-68 binary
                 * legitimately holds ~0.1% of them on a small-q job and that is
                 * no reason to strand a multi-day band. Resume tests `if (r)`
                 * and so accepts 2; the gate tests `r == 1`. */
                if (u != 1) { (*nonprim)++; return 2; }
            }
            for (side = 0; side < 2 && !bad; side++) {
                const uint32_t lpb = side ? lpb1 : lpb0;
                char *q = fld[side];
                /* The largest prime this side may carry. Computed rather than
                 * written as `1ull << lpb` because lpb may now be 64, where
                 * that shift is undefined. */
                const uint64_t maxp = lpb >= 64 ? 0xFFFFFFFFFFFFFFFFull
                                                : ((1ull << lpb) - 1u);
                while (*q) {
                    unsigned long long v;
                    errno = 0;
                    v = strtoull(q, &e, 16);
                    if (e == q) { bad = 1; break; }
                    /* ERANGE, not just the lpb bound. Dropping the old
                     * `v > 0xffffffff` test also dropped the only rejection of
                     * strtoull's saturation, and at lpb 64 the bound below
                     * cannot catch it: a field wider than 64 bits returns
                     * ULLONG_MAX, which is <= maxp. It would then be reported
                     * as a composite factor rather than as a malformed line. */
                    if (errno == ERANGE) { (*nprime)++; bad = 1; break; }
                    /* 64-bit throughout. This used to also reject anything
                     * above 2^32 outright, which was correct while the
                     * cofactoriser could not represent such a factor and is
                     * now exactly wrong: at lpb 33 those are the factors the
                     * widening exists to emit. The lpb bound is the real one.  */
                    if (!v || v > maxp) {
                        (*nprime)++; bad = 1; break;
                    }
                    /* THE GATE'S BLIND SPOT UNTIL NOW. Exact division cannot
                     * see a composite: replace a relation's `p,q` with the
                     * single value p*q and the norm still divides down to 1,
                     * so every other check here passes. That is precisely the
                     * shape an incompletely split cofactor has -- the most
                     * likely real defect in the ECM/rho path, and the one
                     * failure this gate exists to catch. */
                    if (!(v <= 0xffffffffull ? bench_is_prime32((uint32_t)v)
                                             : cf_is_prime64(v))) {
                        (*ncomp)++; bad = 1; break;
                    }
                    {   /* exact division: a factor that does not divide is a
                         * reconstruction failure, not a rounding question.
                         * The 32-bit Barrett path stays for the common case --
                         * every trial-division factor is an FB prime below
                         * lim -- and only a large prime pays for 128-bit. */
                        bn_t t = N[side];
                        int top = bn_top(&t);
                        if (top < 0) { bad = 1; break; }
                        if (v <= 0xffffffffull) {
                            if (bn_divmod_u32_pre(&t, (uint32_t)v,
                                                  bn_recip_u32((uint32_t)v), top)) {
                                bad = 1; break;
                            }
                        } else if (cf_bn_divmod_u64(&t, v)) {
                            bad = 1; break;
                        }
                        N[side] = t;
                    }
                    q = e;
                    if (*q == ',') q++; else break;
                }
            }
        return (!bad && bn_is_one(&N[0]) && bn_is_one(&N[1])) ? 1 : 0;
    }
}

static int cf_check_relations(const char *path, const poly_t *poly,
                              uint32_t lpb0, uint32_t lpb1)
{
    tdpoly_t tp[2];
    FILE *f = fopen(path, "rb");
    char *line = NULL;
    size_t cap = 0;
    uint32_t nok = 0, nbad = 0, nprime = 0, ncomp = 0, nonprim = 0;
    if (!f) { perror(path); return -1; }
    if (td_build_poly(&tp[1], poly, 1) || td_build_poly(&tp[0], poly, 0)) {
        fprintf(stderr, "check-relations: polynomial does not fit\n");
        fclose(f); return -1;
    }
    while (bench_getline(&line, &cap, f) > 0) {
        /* A full gate over a multi-gigabyte .part runs for minutes. Without a
         * heartbeat the watchdog reports it as a stall, which trains the
         * operator to ignore the one message that matters. */
        wd_phase("resume.check_relations");
        const int r = cf_check_one(line, tp, lpb0, lpb1, &nprime, &ncomp, &nonprim);
        /* r == 1 only: r == 2 is "reconstructs but is not primitive", which
         * this gate must fail. */
        if (r == 1) nok++; else if (r >= 0) nbad++;
    }
    free(line); fclose(f);
    printf("  relation reconstruction gate: %u of %u rebuild both norms exactly",
           nok, nok + nbad);
    if (nprime) printf(", %u carried a factor outside [2, 2^lpb)", nprime);
    if (ncomp)  printf(", %u carried a COMPOSITE factor", ncomp);
    /* Named separately from the composite count. A non-primitive relation is
     * perfectly factored -- both norms rebuild -- so reporting it as a
     * composite factor sends the reader after the cofactoriser instead of
     * after the survivor filter. */
    if (nonprim) printf(", %u NON-PRIMITIVE (gcd(a,b) != 1; msieve error -6)",
                        nonprim);
    printf("  %s\n", nbad ? "<-- FAIL" : "PASS");
    return (int)nbad;
}

extern "C" int check_relations(const char *path, const poly_t *poly,
                               uint32_t lpb0, uint32_t lpb1)
{
    return cf_check_relations(path, poly, lpb0, lpb1);
}

/* Spot-check a relation file without reading all of it: the first `n` relation
 * lines and the last `n` that fall inside the final 64 KiB. Resume uses this to
 * refuse a .part that does not belong to the job being run.
 *
 * It proves the POLYNOMIAL, and nothing else. logI, J, lambda, mfb, lpb,
 * sq-side and the factor-base convention can all differ while every line still
 * reconstructs exactly -- that is what the checkpoint fingerprint is for.
 * Returns the number of bad lines, or -1 if the file could not be read. */
extern "C" int check_relations_sample(const char *path, const poly_t *poly,
                                      uint32_t lpb0, uint32_t lpb1,
                                      uint32_t n, unsigned long long limit,
                                      uint32_t *checked)
{
    enum { TAILWIN = 65536 };
    tdpoly_t tp[2];
    FILE *f = fopen(path, "rb");
    char *line = NULL, **keep = NULL;
    size_t cap = 0;
    uint32_t nok = 0, nbad = 0, nprime = 0, ncomp = 0, nonprim = 0, seen = 0, nkeep = 0;
    int64_t size, end, head_end = 0;
    if (checked) *checked = 0;
    if (!f) { perror(path); return -1; }
    if (td_build_poly(&tp[1], poly, 1) || td_build_poly(&tp[0], poly, 0)) {
        fprintf(stderr, "resume: polynomial does not fit\n");
        fclose(f); return -1;
    }
    /* 64-bit throughout: `long` is 32 bits on Windows, and this gate exists
     * for multi-gigabyte .part files. A 32-bit ftell there returns -1 and the
     * <= 0 test below would send us straight to done:, reporting "spot-checked
     * 0 relations" as a PASS and admitting a .part from any other job. */
    if (bench_seek_end(f) != 0 || (size = bench_tell(f)) <= 0) goto done;
    /* `limit` is the checkpointed prefix, and everything past it is about to be
     * truncated away. Stopping here is not an optimisation: a kill -9 leaves a
     * torn final line beyond the checkpoint, and sampling it would report a
     * corrupt file and refuse a resume that is in fact perfectly sound. That
     * holds at 0 too -- nothing is kept, so nothing is checked. Reading 0 as
     * "the whole file" refused every crash before a band's first in-loop
     * checkpoint (finding 138). */
    end = (int64_t)limit < size ? (int64_t)limit : size;
    rewind(f);
    while (seen < n && bench_getline(&line, &cap, f) > 0) {
        int r;
        if (bench_tell(f) > end) break; /* the line crosses the prefix end */
        r = cf_check_one(line, tp, lpb0, lpb1, &nprime, &ncomp, &nonprim);
        if (r < 0) continue;
        seen++;
        if (r) nok++; else nbad++;
        head_end = bench_tell(f);
    }
    /* The tail matters more than the head: a truncated or mis-joined write
     * lands there, and the head of a resumed file was already checked by
     * whatever session wrote it. */
    {
        /* Never re-read what the head pass already covered. On a prefix under
         * 64 KiB the window would otherwise start at 0, so the same lines get
         * checked twice and `seen`, `nok` and `nbad` all double -- a 6-relation
         * file reporting "spot-checked 12 relations", and one bad line
         * reported as two. */
        int64_t off = end > TAILWIN ? end - TAILWIN : 0;
        if (off < head_end) off = head_end;
        if (off < end && bench_seek(f, (uint64_t)off) == 0) {
            /* Only resync to a line boundary when the window was cut mid-file;
             * head_end is already one. */
            if (off && off != head_end) {
                if (bench_getline(&line, &cap, f) <= 0) goto done;
            }
            keep = (char **)calloc(n, sizeof *keep);
            if (!keep) goto done;
            while (bench_getline(&line, &cap, f) > 0) {
                if (bench_tell(f) > end) break;
                if (line[0] == '#' || line[0] == '\n') continue;
                free(keep[nkeep % n]);
                keep[nkeep % n] = bench_strdup(line);
                nkeep++;
            }
            {   /* replay in file order; the ring holds the last min(n, nkeep) */
                const uint32_t have = nkeep < n ? nkeep : n;
                const uint32_t first = nkeep < n ? 0 : nkeep % n;
                for (uint32_t i = 0; i < have; i++) {
                    char *s = keep[(first + i) % n];
                    int r;
                    if (!s) continue;
                    r = cf_check_one(s, tp, lpb0, lpb1, &nprime, &ncomp, &nonprim);
                    if (r < 0) continue;
                    seen++;
                    if (r) nok++; else nbad++;
                }
            }
            for (uint32_t i = 0; i < n; i++) free(keep[i]);
            free(keep);
        }
    }
done:
    free(line); fclose(f);
    if (checked) *checked = seen;
    printf("  resume: spot-checked %u relations from %s -- %u rebuild both"
           " norms exactly", seen, path, nok);
    if (nprime) printf(", %u out of lpb range", nprime);
    if (ncomp)  printf(", %u composite", ncomp);
    /* Reported, not fatal: see cf_check_one. A pre-finding-68 .part carries
     * these legitimately, and refusing the resume over them would strand the
     * band for a population msieve merely skips. */
    if (nonprim)
        printf(", %u NON-PRIMITIVE (harmless here; msieve skips them, and a"
               " rebuilt binary no longer emits them)", nonprim);
    printf("  %s\n", nbad ? "<-- FAIL" : "PASS");
    return (int)nbad;
}

typedef struct { char *ab, *f0, *f1; } cf_rest_t;

/* Fill `f` with a side's trial-division list plus its split primes, in the
 * relation format's terms. Returns the count, or -1 if they do not all fit.
 *
 * THE TWO BOUNDS ARE DIFFERENT ON PURPOSE. The parse stops at TD_FMAX, which
 * is what trial division can emit; the append then runs to TD_FMAX+CF_MAXFAC,
 * the space reserved for split primes. Bounding BOTH loops at the combined
 * size -- which is what this did -- let a long trial-division list eat the
 * reservation, after which every split prime was dropped and the relation was
 * written anyway, with a factor product that is not the norm. It then failed
 * reconstruction somewhere else entirely, with nothing pointing back here.
 *
 * This path parses an externally supplied --candidates file, so a malformed or
 * truncated record is a real input, not a can't-happen. The inline queue
 * refuses the same condition outright (pipeline.cuh, `c0 > TD_FMAX`). */
static int cf_fill_side(uint64_t *f, const char *tdfac, const uint64_t *extra,
                        int nextra)
{
    int n = 0;
    const char *p = tdfac;
    while (*p) {
        char *end;
        unsigned long long v;
        if (n >= TD_FMAX) return -1;      /* more TD factors than TD can make */
        v = strtoull(p, &end, 16);
        if (end == p) break;
        f[n++] = (uint64_t)v;
        p = end; if (*p == ',') p++;
    }
    if (nextra < 0 || n + nextra > TD_FMAX + CF_MAXFAC) return -1;
    for (int i = 0; i < nextra; i++) f[n++] = extra[i];
    return n;
}

/* Both sides must be built BEFORE either is written: the relation is one line,
 * so discovering the overflow half way through would leave a truncated line in
 * the output, which is worse than the bug it guards.
 *
 * Fills both sides into caller-owned buffers and hands back the counts, rather
 * than filling them to answer "does it fit" and throwing them away -- the
 * emit then re-parsed the same hex lists, four cf_fill_side calls per relation
 * instead of two. */
typedef struct {
    uint64_t f0[TD_FMAX + CF_MAXFAC + 2];
    uint64_t f1[TD_FMAX + CF_MAXFAC + 2];
    int n0, n1;
} cf_rec_t;

static int cf_rec_build(cf_rec_t *r, const char *f0, const uint64_t *e0, int n0,
                        const char *f1, const uint64_t *e1, int n1)
{
    r->n0 = cf_fill_side(r->f0, f0, e0, n0);
    r->n1 = cf_fill_side(r->f1, f1, e1, n1);
    return r->n0 >= 0 && r->n1 >= 0;
}

/* One side of a relation cf_rec_build accepted. It takes the record, not a
 * bare array, so the count is bounded by the array it indexes, and the buffer
 * is sized from that array: there is no clamp, because a clamp here writes a
 * relation short of a factor, which fails reconstruction far downstream. */
static void cf_emit_side(FILE *o, cf_rec_t *r, int side)
{
    char buf[CF_FMT_MAX(sizeof r->f0 / sizeof r->f0[0])];
    uint64_t *v = side ? r->f1 : r->f0;
    const int n = side ? r->n1 : r->n0;
    fwrite(buf, 1, (size_t)(cf_fmt_sorted(buf, v, n) - buf), o);
}

/* Cofactorise a `--candidates` batch and write the relations it yields.
 *
 * CLASS-AWARE DISPATCH: the rational side runs FIRST and alone. It is one
 * 60-bit semiprime split against the algebraic side's 92-bit 3LP one, and 51%
 * of the corpus needs both. A record whose rational side has a prime factor
 * above 2^lpb is dead whatever the algebraic side does, so its algebraic job is
 * never enqueued at all. */
extern "C" int run_cofac(const char *path, const char *out, uint32_t lim0,
                         uint32_t lpb0, uint32_t lim1, uint32_t lpb1,
                         int rounds, uint32_t budget, int blocks, int threads,
                         int meth0, int meth1, const uint32_t ecm_b1[2],
                         const uint32_t ecm_b2[2], uint32_t ecm_curves,
                         const int abort_after[2], int limbs0, int limbs1,
                         const int mixed[2], uint32_t chunk)
{
    FILE *f = fopen(path, "rb");
    cf_ecm_dev_t ecm[2];
    cf_sched_t sched;
    char *buf = NULL;
    size_t sz = 0;
    uint32_t nrec = 0, n0 = 0, n1 = 0;
    cf_rest_t *rest = NULL;
    /* Parsed at the build's widest width; cf_run_side_dyn narrows to the
     * width each side actually runs at. */
    mz<CF_LMAX> *j0 = NULL; mz<CF_LMAX> *j1 = NULL;
    uint32_t *i0 = NULL, *i1 = NULL;
    uint64_t *fac0 = NULL, *fac1 = NULL;   /* resulting primes: lpb-bounded */
    uint8_t *st0 = NULL, *st1 = NULL, *nf0 = NULL, *nf1 = NULL;
    uint8_t *side0ok = NULL;
    uint64_t *small0 = NULL, *small1 = NULL;
    double ms0 = 0, ms1 = 0, thost;
    uint32_t nrel = 0, nrel2 = 0, dead0 = 0, dead1 = 0, stuck0 = 0, stuck1 = 0, novf = 0;
    /* Distinct from novf, which counts records whose SPLITTER produced more
     * than CF_MAXFAC factors. This counts records whose trial-division list
     * plus split primes will not fit the emit buffer -- a property of the
     * input file, not of the split. */
    uint32_t nover = 0;
    cf_rec_t rb;
    uint8_t *alg_job = NULL;
    FILE *fo = NULL;
    char tmp[2048];

    if (!f) { perror(path); return -1; }
    /* 64-bit sizing, then an explicit range check before the cast to size_t.
     * A 32-bit ftell on Windows wraps for anything past 2 GB, and a wrapped
     * positive value would be read back as a complete file -- fread returns
     * exactly the short count asked for, so the truncation passes the check
     * below and the batch silently splits a prefix of its input. */
    {
        int64_t fsz;
        if (bench_seek_end(f) || (fsz = bench_tell(f)) < 0 || bench_seek(f, 0)) {
            perror(path); fclose(f); return -1;
        }
        if ((uint64_t)fsz > (uint64_t)(SIZE_MAX - 1)) {
            fprintf(stderr, "cofac: %s is too large to read into memory\n", path);
            fclose(f); return -1;
        }
        sz = (size_t)fsz;
    }
    buf = (char *)malloc(sz + 1);
    if (!buf || fread(buf, 1, sz, f) != sz) { fprintf(stderr, "cofac: read failed\n"); fclose(f); free(buf); return -1; }
    buf[sz] = 0; fclose(f);
    for (size_t k = 0; k < sz; k++) if (buf[k] == '\n') nrec++;
    /* A final record with no trailing newline is still a record. Counting only
     * newlines silently dropped it, which is the kind of off-by-one that shows
     * up as one missing relation and gets blamed on the splitter. */
    if (sz && buf[sz - 1] != '\n') nrec++;
    printf("\n=== cofactorisation: %u candidate records from %s ===\n", nrec, path);
    if (!nrec) { free(buf); return -1; }

    rest = (cf_rest_t *)malloc((size_t)nrec * sizeof(cf_rest_t));
    j0 = (mz<CF_LMAX> *)malloc((size_t)nrec * sizeof(mz<CF_LMAX>));
    j1 = (mz<CF_LMAX> *)malloc((size_t)nrec * sizeof(mz<CF_LMAX>));
    i0 = (uint32_t *)malloc((size_t)nrec * 4);
    i1 = (uint32_t *)malloc((size_t)nrec * 4);
    small0 = (uint64_t *)malloc((size_t)nrec * 8);
    small1 = (uint64_t *)malloc((size_t)nrec * 8);
    side0ok = (uint8_t *)malloc(nrec);
    alg_job = (uint8_t *)calloc(nrec, 1);
    if (!rest || !j0 || !j1 || !i0 || !i1 || !small0 || !small1 || !side0ok || !alg_job) {
        fprintf(stderr, "cofac: out of memory\n"); return -1;
    }

    thost = host_ms();
    {   /* parse; keep the trial-division part of each line in place */
        char *p = buf;
        for (uint32_t r = 0; r < nrec; r++) {
            char *nl = strchr(p, '\n');
            if (!nl) {                       /* unterminated final line */
                if (!*p) { nrec = r; break; }
                nl = p + strlen(p);
            }
            *nl = 0;
            {
                char *c1 = strchr(p, ',');
                char *c2 = c1 ? strchr(c1 + 1, ':') : NULL;
                char *c3 = c2 ? strchr(c2 + 1, ':') : NULL;
                char *c4 = c3 ? strchr(c3 + 1, ':') : NULL;
                mz<CF_LMAX> v0, v1; int ns0 = 0, ns1 = 0;
                if (!c1 || !c2 || !c3 || !c4) { fprintf(stderr, "cofac: line %u malformed\n", r); return -1; }
                *c1 = 0; *c2 = 0; *c3 = 0; *c4 = 0;
                if (!cf_from_dec<CF_LMAX>(&v0, p, &ns0) ||
                    !cf_from_dec<CF_LMAX>(&v1, c1 + 1, &ns1)) {
                    fprintf(stderr, "cofac: line %u cofactor does not fit\n", r); return -1;
                }
                rest[r].ab = c2 + 1; rest[r].f0 = c3 + 1; rest[r].f1 = c4 + 1;
                side0ok[r] = 1;
                /* A side that does NOT need splitting still carries a residual
                 * prime, and it is part of the relation. Dropping it emits a
                 * factorisation whose product is not the norm. */
                /* Two limbs: an unsplit residual within lpb is a prime of
                 * the relation, and at lpb > 32 it does not fit in one. Every
                 * limb above the low two is checked rather than assumed zero
                 * -- they are zero only because the residual is within
                 * lpb <= 64, which is an invariant of the caller and not of
                 * this line. cf_hi_limbs walks all of them, so widening
                 * CF_LMAX cannot leave a limb unexamined here. */
                small0[r] = (ns0 || cf_hi_limbs<CF_LMAX, 2>(&v0)
                             || (v0.v[0] <= 1u && !v0.v[1]))
                    ? 0ull : (((uint64_t)v0.v[1] << 32) | v0.v[0]);
                small1[r] = (ns1 || cf_hi_limbs<CF_LMAX, 2>(&v1)
                             || (v1.v[0] <= 1u && !v1.v[1]))
                    ? 0ull : (((uint64_t)v1.v[1] << 32) | v1.v[0]);
                if (ns0) { j0[n0] = v0; i0[n0] = r; n0++; }
                if (ns1) { j1[n1] = v1; i1[n1] = r; n1++; alg_job[r] = 1; }
            }
            p = nl + 1;
        }
    }
    printf("  rational jobs %u (%.1f%%), algebraic jobs %u (%.1f%%)\n",
           n0, 100.0 * n0 / nrec, n1, 100.0 * n1 / nrec);
    thost = host_ms() - thost;

    st0 = (uint8_t *)malloc(n0 ? n0 : 1); nf0 = (uint8_t *)calloc(n0 ? n0 : 1, 1);
    fac0 = (uint64_t *)malloc((size_t)(n0 ? n0 : 1) * CF_MAXFAC * 8);
    memset(ecm, 0, sizeof(ecm));
    if ((meth0 && cf_ecm_dev_init(&ecm[0], ecm_b1[0], ecm_b2[0], ecm_curves, 0)) ||
        (meth1 && cf_ecm_dev_init(&ecm[1], ecm_b1[1], ecm_b2[1], ecm_curves, 1))) {
        cf_ecm_dev_free(&ecm[0]); cf_ecm_dev_free(&ecm[1]);
        free(buf); free(rest); free(j0); free(j1); free(i0); free(i1);
        free(small0); free(small1); free(side0ok); free(alg_job);
        free(st0); free(nf0); free(fac0);
        return -1;
    }
    if (meth0 || meth1)
        printf("  ECM: %d rounds; abort after round %d (side 0) / %d (side 1),"
               " 0 = never\n", rounds, abort_after[0], abort_after[1]);
    sched.method = meth0; sched.rounds = rounds; sched.budget = budget;
    sched.curves = ecm_curves; sched.ecm = &ecm[0];
    sched.abort_after = abort_after[0];
    /* cf_sched_t's chunk is a concrete count with no sentinel, so cfg's 0
     * becomes UINT32_MAX -- "larger than any batch", i.e. one launch per
     * round, which is what this path has always done.
     *
     * An EXPLICIT --cof-chunk is honoured here. It used to be dropped while
     * `--help` advertised the flag unconditionally, which is the one thing a
     * flag must never do. What is NOT offered here is the AUTO sizing: that
     * steers on per-flush device time BETWEEN flushes, and this path has no
     * flush loop to steer across. A host-driven batch tool is admittedly not
     * where a volunteer's watchdog bites -- but a batch run on a Windows box
     * with a display attached faces the same TDR, so the escape hatch is
     * worth honouring rather than ignoring. */
    sched.chunk = chunk ? chunk : 0xffffffffu;
    if (cf_run_side_dyn(limbs0, j0, n0, lim0, lpb0, st0, fac0, nf0,
                        blocks, threads, 1, &ms0, &sched, "rational",
                        mixed ? mixed[0] : 0)) return -1;
    for (uint32_t k = 0; k < n0; k++) {
        if (st0[k] == CF_OK) continue;
        side0ok[i0[k]] = 0;
        if (st0[k] == CF_DEAD) dead0++; else if (st0[k] == CF_INCOMPLETE) stuck0++;
        else novf++;
    }
    printf("  rational: %u split, %u dead (a prime > 2^%u), %u still stuck\n",
           n0 - dead0 - stuck0 - novf, dead0, lpb0, stuck0);

    /* class-aware: only records whose rational side survived are enqueued */
    {
        uint32_t keep = 0;
        for (uint32_t k = 0; k < n1; k++)
            if (side0ok[i1[k]]) { j1[keep] = j1[k]; i1[keep] = i1[k]; keep++; }
        printf("  algebraic queue after the rational gate: %u of %u (%.1f%% suppressed)\n",
               keep, n1, n1 ? 100.0 * (n1 - keep) / n1 : 0.0);
        n1 = keep;
    }
    st1 = (uint8_t *)malloc(n1 ? n1 : 1); nf1 = (uint8_t *)calloc(n1 ? n1 : 1, 1);
    fac1 = (uint64_t *)malloc((size_t)(n1 ? n1 : 1) * CF_MAXFAC * 8);
    sched.method = meth1;                 /* per side; see cofq_t.meth */
    sched.ecm = &ecm[1]; sched.abort_after = abort_after[1];
    if (cf_run_side_dyn(limbs1, j1, n1, lim1, lpb1, st1, fac1, nf1,
                        blocks, threads, 1, &ms1, &sched, "algebraic",
                        mixed ? mixed[1] : 0)) return -1;
    for (uint32_t k = 0; k < n1; k++) {
        if (st1[k] == CF_DEAD) dead1++;
        else if (st1[k] == CF_INCOMPLETE) stuck1++;
        else if (st1[k] != CF_OK) novf++;
    }
    printf("  algebraic: %u split, %u dead (a prime > 2^%u), %u still stuck\n",
           n1 - dead1 - stuck1, dead1, lpb1, stuck1);

    if (out) {
        snprintf(tmp, sizeof tmp, "%s.part", out);
        fo = fopen(tmp, "wb");   /* wire format: see run_pipeline */
        if (!fo) { perror(tmp); return -1; }
        setvbuf(fo, NULL, _IOFBF, 1 << 22);
    }
    {
        uint64_t *ex0 = (uint64_t *)calloc(nrec, CF_MAXFAC * 8);
        uint8_t  *ne0 = (uint8_t *)calloc(nrec, 1);
        uint8_t  *done1 = (uint8_t *)calloc(nrec, 1);
        for (uint32_t r = 0; r < nrec; r++)
            if (small0[r]) { ex0[(size_t)r * CF_MAXFAC] = small0[r]; ne0[r] = 1; }
        for (uint32_t k = 0; k < n0; k++)
            if (st0[k] == CF_OK) {
                ne0[i0[k]] = nf0[k];
                for (int z = 0; z < nf0[k]; z++)
                    ex0[(size_t)i0[k] * CF_MAXFAC + z] = fac0[(size_t)k * CF_MAXFAC + z];
            }
        for (uint32_t k = 0; k < n1; k++) {
            uint32_t r = i1[k];
            if (st1[k] != CF_OK || !side0ok[r]) continue;
            done1[r] = 1;
            if (!cf_rec_build(&rb, rest[r].f0, ex0 + (size_t)r * CF_MAXFAC, ne0[r],
                              rest[r].f1, fac1 + (size_t)k * CF_MAXFAC, nf1[k])) {
                nover++;
                continue;          /* not counted in nrel: it is not one */
            }
            nrel++;
            if (fo) {
                fprintf(fo, "%s:", rest[r].ab);
                cf_emit_side(fo, &rb, 0);
                fputc(':', fo);
                cf_emit_side(fo, &rb, 1);
                fputc('\n', fo);
            }
        }
        /* The records whose algebraic side needed no splitting: they are
         * relations as soon as the rational side splits, and they have no
         * algebraic job to come back from. `small1` is 0 both when the side
         * was queued AND when its cofactor was already 1, so the queued case
         * has to be excluded by `done1`/membership, not by `small1` -- testing
         * `small1` alone silently dropped every record whose algebraic
         * cofactor trial division had already reduced to 1. */
        for (uint32_t r = 0; r < nrec; r++) {
            uint64_t one1 = small1[r];
            if (done1[r] || alg_job[r] || !side0ok[r]) continue;
            if (!cf_rec_build(&rb, rest[r].f0, ex0 + (size_t)r * CF_MAXFAC, ne0[r],
                              rest[r].f1, &one1, one1 ? 1 : 0)) {
                nover++;
                continue;
            }
            nrel2++;
            if (fo) {
                fprintf(fo, "%s:", rest[r].ab);
                cf_emit_side(fo, &rb, 0);
                fputc(':', fo);
                cf_emit_side(fo, &rb, 1);
                fputc('\n', fo);
            }
        }
        free(ex0); free(ne0); free(done1);
        printf("  relations: %u from the algebraic queue + %u whose algebraic"
               " side needed none\n", nrel, nrel2);
        /* Loud, because the alternative this replaces was a wrong relation
         * written silently. A nonzero count means the --candidates file holds
         * records with more trial-division factors than TD_FMAX. */
        if (nover)
            fprintf(stderr, "  warning: %u record(s) had more factors than"
                    " TD_FMAX+CF_MAXFAC and were SKIPPED rather than emitted"
                    " with factors dropped\n", nover);
        nrel += nrel2;
    }
    if (fo) {
        int bad = ferror(fo);
        if (fclose(fo) || bad) { fprintf(stderr, "cofac: write failed\n"); remove(tmp); return -1; }
        if (bench_atomic_replace(tmp, out)) { perror("rename"); remove(tmp); return -1; }
    }
    if (novf) fprintf(stderr, "  ** %u records produced more than %d factors\n", novf, CF_MAXFAC);

    printf("\n  --- cofactorisation ---\n");
    printf("  %-34s %8u\n", "candidate records", nrec);
    printf("  %-34s %8.1f ms\n", "rational queue", ms0);
    printf("  %-34s %8.1f ms\n", "algebraic queue", ms1);
    printf("  %-34s %8.1f ms\n", "host parse", thost);
    printf("  %-34s %8u   (%.2f%% of candidates)\n", "RELATIONS", nrel,
           100.0 * nrel / nrec);
    printf("  %-34s %8u\n", "still stuck (requeue, not dead)", stuck0 + stuck1);

    free(buf); free(rest); free(j0); free(j1); free(i0); free(i1);
    free(small0); free(small1); free(side0ok); free(alg_job);
    free(st0); free(st1); free(nf0); free(nf1); free(fac0); free(fac1);
    cf_ecm_dev_free(&ecm[0]); cf_ecm_dev_free(&ecm[1]);
    /* Same discipline as novf: a batch that silently dropped records is not a
     * clean batch, and the caller must not read it as one. */
    return (novf || nover) ? -1 : 0;
}

#endif  /* __CUDACC__ */
#endif  /* CUDA_SIEVE_COFAC_CUH */
