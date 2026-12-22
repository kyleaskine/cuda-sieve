/* Rational-side factor base, built from scratch.
 *
 * There is no rational .fb on disk to load: GGNFS computes it on the fly and
 * CADO rebuilds it every run ("Creating side-0 rational factor base"). It is
 * cheap to make and needs no library -- the rational polynomial is
 * G(x) = Y1*x + Y0, so every prime p has exactly one root,
 *
 *     r = -Y0 * Y1^-1  (mod p),
 *
 * and p | Y1 is the projective case (encoded r == p, matching the .afb.0
 * convention). Y0 and Y1 are 118 and 76 bits, so they are kept as decimal
 * strings in poly_t and reduced mod p by limb-wise Horner in base 2^32 --
 * doubles would lose the low bits and give wrong roots, even though doubles
 * are perfectly adequate for the *norm* (which only needs a logarithm).
 */
#include "bench.h"
#include "plattice.cuh"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

/* 20 limbs = 640 bits, matching fbgen.c's BIG_LIMBS, because the two parse the
 * SAME Y0/Y1 out of the same job file and disagreeing on the cap means one of
 * them refuses a job the other accepts. The old 8 (256 bits) was already short
 * of what poly_t carries: the large-base SNFS forms go well past 256 bits --
 * 15^97's Y0 alone is 361 bits. The 640 is headroom, not a reachable limit:
 * poly_t's y0s/y1s are BN_DEC_MAX (122) bytes, so parse_exact_integer refuses
 * anything over 121 digits -- about 401 bits -- long before rfb_build sees it.
 * Nothing is paid for the headroom: bigint_t is a host stack struct (88 bytes
 * now, 48 more than before), big_mod iterates the ACTUAL limb count B->n
 * rather than MAXLIMB, and a 256-bit Y0 still parses to n == 8. */
#define MAXLIMB 20

typedef struct { uint32_t l[MAXLIMB]; int n, neg; } bigint_t;

/* decimal string -> base-2^32 limbs, little-endian */
static int big_parse(const char *s, bigint_t *B)
{
    memset(B, 0, sizeof(*B));
    B->n = 1;
    while (*s == ' ' || *s == '\t') s++;
    if (*s == '-') { B->neg = 1; s++; } else if (*s == '+') s++;
    for (; *s >= '0' && *s <= '9'; s++) {
        uint64_t carry = (uint64_t)(*s - '0');
        int i;
        for (i = 0; i < B->n; i++) {
            uint64_t v = (uint64_t)B->l[i] * 10u + carry;
            B->l[i] = (uint32_t)v;
            carry = v >> 32;
        }
        if (carry) {
            if (B->n >= MAXLIMB) return -1;
            B->l[B->n++] = (uint32_t)carry;
        }
    }
    return 0;
}

/* |B| mod p, then signed */
static uint32_t big_mod(const bigint_t *B, uint32_t p)
{
    uint64_t r = 0;
    int i;
    for (i = B->n - 1; i >= 0; i--)
        r = ((r << 32) | (uint64_t)B->l[i]) % (uint64_t)p;
    if (B->neg && r) r = (uint64_t)p - r;
    return (uint32_t)r;
}

int rfb_build(const poly_t *P, uint32_t lim, int maxbits, double scale, fb_t *fb)
{
    bigint_t Y0, Y1;
    uint32_t *plist;
    size_t nprime;
    size_t i;
    uint32_t k = 0, cap;
    uint32_t nproj = 0, npow = 0, nprojpow = 0;
    uint32_t powmax;

    if (!P || !fb) return -1;
    memset(fb, 0, sizeof(*fb));
    if (!isfinite(scale) || scale <= 0.0) {
        fprintf(stderr, "rfb_build: scale %.17g must be finite and positive\n",
                scale);
        return -1;
    }
    if (maxbits < 1 || maxbits > 31) {
        fprintf(stderr, "rfb_build: maxbits must be in [1,31]\n");
        return -1;
    }
    powmax = 1u << maxbits;
    fb->maxbits = maxbits;
    if (big_parse(P->y0s, &Y0) || big_parse(P->y1s, &Y1)) {
        fprintf(stderr, "rfb_build: Y0/Y1 too large for %d limbs\n", MAXLIMB);
        return -1;
    }
    if (lim < 8) return -1;

    plist = prime_list_build(lim, &nprime);
    if (!plist) return -1;

    /* One entry per prime plus ample room for every ladder through 2^31. */
    cap = (uint32_t)nprime + 65536;
    fb->primes = (uint32_t *)malloc((size_t)cap * 4);
    fb->roots  = (uint32_t *)malloc((size_t)cap * 4);
    fb->logp   = (uint8_t  *)malloc((size_t)cap);
    fb->ispow  = (uint8_t  *)malloc((size_t)cap);
    if (!fb->primes || !fb->roots || !fb->logp || !fb->ispow) { free(plist); return -1; }

    /* p = 2 first, then the odd primes in order -- fb_split_small and
     * fb_restrict both assume non-decreasing p. pl_invmod_any dispatches on
     * the parity of the modulus, so 2 needs no separate code path. */
    for (i = 0; i < nprime && k < cap; i++) {
        uint32_t p, y0, y1, qk;
        int e, proj;
        p = plist[i];
        y1 = big_mod(&Y1, p);
        y0 = big_mod(&Y0, p);
        /* G(x) = Y1*x + Y0, so the root is the point (Y0 : -Y1) of P^1. Exactly
         * one of Y0, Y1 is a unit mod p because gcd(Y0,Y1) = 1, and which one
         * decides the encoding: p | Y1 normalises to (1 : -Y1/Y0), the
         * PROJECTIVE form with reciprocal rr = -Y1/Y0; otherwise it normalises
         * to (-Y0/Y1 : 1), the affine root. This is the same decision at every
         * rung of the ladder, so both ladders are the same loop. */
        proj = (y1 == 0);
        fb->primes[k] = p;
        fb->ispow[k]  = 0;                 /* e == 1 */
        if (fb_log_delta_checked(p, 1, 0, scale, &fb->logp[k])) {
            fprintf(stderr,
                    "rfb_build: p=%u has no finite 8-bit log at scale %.17g\n",
                    p, scale);
            free(plist); fb_free(fb); return -1;
        }
        if (proj) {
            /* rr == 0 mod p: the classical "b == 0 (mod p)" case */
            fb->roots[k] = p;
            nproj++;
        } else {
            fb->roots[k] = (uint32_t)(((uint64_t)(p - y0 % p) % p
                                       * pl_invmod_any(y1, p)) % (uint64_t)p);
        }
        k++;
        /* Prime powers, exactly as fbgen/makefb emit them: modulus p^e, root lifted
         * mod p^e (for a linear polynomial no Hensel step is needed -- one
         * inverse mod p^e is enough), and the log increment is the MARGINAL
         * fb_log(p^e) - fb_log(p^(e-1)), not log(p^e).
         *
         * The projective ladder is NOT empty, which is what the old "p | Y1: no
         * lift" break got wrong. v_p(Y1) = 1 for every factor of this Y1, and
         * the lift of a projective root is a point of P^1(Z/p^e) whose
         * reciprocal is divisible by p but not by p^e -- nonzero, and encoded
         * p^e + rr. Skipping them cost the ideals 59^2, 101^2 and 127^2, which
         * is exactly the -3 in side 0's small-part count against las. */
        for (e = 2, qk = p; e <= 31 && k < cap; e++) {
            uint64_t nq = (uint64_t)qk * p;
            uint32_t yy1, yy0, num, den;
            if (nq > powmax) break;
            qk = (uint32_t)nq;
            yy1 = big_mod(&Y1, qk);
            yy0 = big_mod(&Y0, qk);
            num = proj ? yy1 : yy0;            /* numerator of -num/den       */
            den = proj ? yy0 : yy1;            /* the unit; must stay a unit  */
            if (den % p == 0) break;           /* gcd(Y0,Y1) > 1: not our case */
            fb->primes[k] = qk;
            fb->roots[k]  = (uint32_t)(((uint64_t)(qk - num % qk) % qk
                                        * pl_invmod_any(den, qk)) % (uint64_t)qk)
                            + (proj ? qk : 0u);
            if (fb_log_delta_checked(p, e, e - 1, scale, &fb->logp[k])) {
                fprintf(stderr,
                        "rfb_build: p=%u exponents %d,%d have no finite"
                        " 8-bit log at scale %.17g\n",
                        p, e, e - 1, scale);
                free(plist); fb_free(fb); return -1;
            }
            fb->ispow[k]  = 1;             /* e >= 2 by construction */
            k++; npow++; if (proj) nprojpow++;
        }
    }
    free(plist);
    fb->n = k;
    /* powers were emitted next to their base prime, so q is not yet ascending */
    {
        uint32_t a;
        for (a = 1; a < fb->n; a++) {
            uint32_t q = fb->primes[a], r = fb->roots[a];
            uint8_t l = fb->logp[a], w = fb->ispow[a];
            int32_t m = (int32_t)a - 1;
            if (fb->primes[m] <= q) continue;
            while (m >= 0 && fb->primes[m] > q) {
                fb->primes[m+1] = fb->primes[m]; fb->roots[m+1] = fb->roots[m];
                fb->logp[m+1] = fb->logp[m]; fb->ispow[m+1] = fb->ispow[m]; m--;
            }
            fb->primes[m+1] = q; fb->roots[m+1] = r;
            fb->logp[m+1] = l; fb->ispow[m+1] = w;
        }
    }
    /* Prime entries came from prime_list_build(), so use the generated policy
     * to avoid constructing the same sieve twice. The validator still checks
     * every structural invariant and independently verifies all power rungs. */
    if (fb_validate(fb, FB_VALIDATE_GENERATED_PRIME_POWERS,
                    "rfb_build") != 0) {
        fb_free(fb);
        return -1;
    }
    printf("rational factor base: %u ideals up to %u (%u prime-power of which"
           " %u projective, %u projective primes) at scale %.3f\n",
           k, lim, npow, nprojpow, nproj, scale);
    return 0;
}
