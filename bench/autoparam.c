/* autoparam.c -- analytical parameter selection, window integration, exact-norm
 * check, resume sidecar, and resolved .job / msieve.fb writers for --auto mode.
 *
 * Calibrated directly against the project's empirical findings:
 *   - Finding 64: VRAM scaling with local slab area and factor-base bounds
 *   - Finding 65: wide rectangles (J = I/2) dominate squares in yield and VRAM
 *   - Finding 98: balance lpba/lpbr from post-q norms, prefer lower rung when
 *                 the q-window fits (qmax <= 6*qmin), cap 3LP mfb at 96 when
 *                 q-headroom permits to stay 3-limb (mz<3>)
 *   - Finding 99: unified Murphy-E difficulty across GNFS and SNFS; required
 *                 unique relations scale as R ~ 1.67x per lockstep lpb step;
 *                 unique fraction drops with lpb and q-span
 *   - C152 / SNFS-196 studies: factor-base lims balanced for total time + matrix
 */
#include "autoparam.h"
#include "slab.h"
#include <ctype.h>
#include <errno.h>
#include <float.h>
#include <limits.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

const char *auto_src_name(auto_src_t src)
{
    switch (src) {
    case AUTO_SRC_AUTO:       return "auto";
    case AUTO_SRC_JOB:        return "job";
    case AUTO_SRC_CLI:        return "cli";
    case AUTO_SRC_CALIBRATED: return "calibrated";
    }
    return "auto";
}

/* ---- Dickman rho(u) in log-space --------------------------------------- */

/* Strictly-positive integral equation:
 *     u * rho(u) = integral_{u-1}^{u} rho(t) dt
 * Solved on a grid of step h = 1/M up to UMAX = 60 using implicit trapezoid
 * in log-space (log-sum-exp anchored at the left endpoint, which is always the
 * maximum on [u-1, u]). Never underflows or oscillates; matches tabulated
 * rho(u) to ~1e-4 across the full range of NFS smoothness parameters. */
#define DICKMAN_M     100
#define DICKMAN_UMAX  60
#define DICKMAN_N     (DICKMAN_UMAX * DICKMAN_M)

static double g_log_rho[DICKMAN_N + 1];
static int    g_log_rho_ready = 0;

static void dickman_init(void)
{
    const double h = 1.0 / (double)DICKMAN_M;
    int i;
    if (g_log_rho_ready) return;
    for (i = 0; i <= DICKMAN_N; i++) {
        const double u = (double)i * h;
        if (u <= 1.0) {
            g_log_rho[i] = 0.0;
        } else if (u <= 2.0) {
            const double v = 1.0 - log(u);
            g_log_rho[i] = v > 0.0 ? log(v) : -1e9;
        } else {
            const double m = g_log_rho[i - DICKMAN_M];
            double s = 0.5;
            int k;
            for (k = i - DICKMAN_M + 1; k < i; k++)
                s += exp(g_log_rho[k] - m);
            g_log_rho[i] = m + log((h * s) / (u - 0.5 * h));
        }
    }
    g_log_rho_ready = 1;
}

double autoparam_dickman_log_rho(double u)
{
    dickman_init();
    if (!isfinite(u) || u <= 1.0) return 0.0;
    if (u >= (double)DICKMAN_UMAX) {
        /* Smooth de Bruijn continuation beyond u = 60. */
        const double u0 = (double)DICKMAN_UMAX;
        const double l0 = g_log_rho[DICKMAN_N];
        const double f  = (u * log(u) - u) - (u0 * log(u0) - u0);
        return l0 - f;
    }
    {
        const double idx = u * (double)DICKMAN_M;
        const int j = (int)idx;
        const double f = idx - (double)j;
        if (j >= DICKMAN_N) return g_log_rho[DICKMAN_N];
        return g_log_rho[j] * (1.0 - f) + g_log_rho[j + 1] * f;
    }
}

/* ---- exact portable modular arithmetic for alpha(f) -------------------- */

/* Portable (a * b) % m for 0 <= a, b < m <= 2^54 (fast 128-bit when available,
 * MSVC-safe fallback otherwise). */
static uint64_t mulmod64(uint64_t a, uint64_t b, uint64_t m)
{
#ifdef __SIZEOF_INT128__
    return (uint64_t)(((__uint128_t)(a % m) * (__uint128_t)(b % m)) % m);
#else
    uint64_t res = 0;
    a %= m;
    b %= m;
    while (b) {
        if (b & 1u) {
            res += a;
            if (res >= m) res -= m;
        }
        a <<= 1;
        if (a >= m) a -= m;
        b >>= 1;
    }
    return res;
#endif
}

static uint64_t dec_str_mod64(const char *s, uint64_t m)
{
    uint64_t r = 0;
    int neg = 0;
    if (!s || !*s || !m) return 0;
    while (*s == ' ' || *s == '\t') s++;
    if (*s == '-' || *s == '+') { neg = (*s == '-'); s++; }
    while (*s >= '0' && *s <= '9') {
        r = (r * 10u + (uint64_t)(*s - '0')) % m;
        s++;
    }
    if (neg && r) r = m - r;
    return r;
}

static uint64_t eval_poly_mod64_pre(const uint64_t *cmod, int deg,
                                    uint64_t x, uint64_t m)
{
    uint64_t acc = 0;
    int k;
    for (k = deg; k >= 0; k--)
        acc = (mulmod64(acc, x, m) + cmod[k]) % m;
    return acc;
}

static uint32_t eval_poly_mod32(const uint32_t *cm, int deg, uint32_t x,
                                uint32_t p)
{
    uint64_t acc = 0;
    int k;
    for (k = deg; k >= 0; k--)
        acc = (acc * x + cm[k]) % p;
    return (uint32_t)acc;
}

static uint32_t eval_deriv_mod32(const uint32_t *cm, int deg, uint32_t x,
                                 uint32_t p)
{
    uint64_t acc = 0;
    int k;
    for (k = deg; k >= 1; k--)
        acc = (acc * x + (uint64_t)k * cm[k]) % p;
    return (uint32_t)acc;
}

typedef struct {
    uint64_t cmod[8][BENCH_NCOEFF];
    uint64_t pk1[8];
    int deg;
    int max_depth;
    uint32_t p;
} ram_ctx_t;

static void ram_ctx_init(ram_ctx_t *ctx, const char cs[BENCH_NCOEFF][BN_DEC_MAX],
                         int deg, int reversed, uint32_t p)
{
    uint64_t pk = (uint64_t)p;
    int d, k;
    ctx->deg = deg;
    ctx->p = p;
    ctx->max_depth = 1;
    for (d = 1; d < 8; d++) {
        if (pk > (1ULL << 48) / (uint64_t)p) break;
        pk *= (uint64_t)p;
        ctx->pk1[d] = pk;
        for (k = 0; k <= deg; k++)
            ctx->cmod[d][k] = dec_str_mod64(reversed ? cs[deg - k] : cs[k], pk);
        ctx->max_depth = d + 1;
    }
}

/* Recursive average p-adic valuation inside a ramified root branch f(r) == 0
 * mod pk, f'(r) == 0 mod p. Mirrors Kleinjung/msieve average_valuation_affine.
 * Because p | f'(r) and pk = p^depth >= p, Taylor's theorem gives
 * f(r + t*pk) == f(r) (mod pk*p) for all t in 0..p-1, so each node evaluates
 * f(r) mod pk*p once (with precomputed coefficients) instead of p times, and
 * *budget caps total evaluations per prime so pathological inputs like x^6
 * finish in milliseconds. */
static double ramified_branch_val(const ram_ctx_t *ctx, uint64_t r,
                                  uint64_t pk, int depth, int *budget)
{
    const uint32_t p = ctx->p;
    uint64_t pk1;
    uint32_t t;
    double val;

    if (depth >= ctx->max_depth || *budget <= 0)
        return 1.0 / (double)(p - 1u);
    pk1 = ctx->pk1[depth];
    (*budget)--;
    if (eval_poly_mod64_pre(ctx->cmod[depth], ctx->deg, r, pk1) != 0)
        return 0.0;

    if (depth + 1 >= ctx->max_depth || *budget <= 0)
        return 1.0 + 1.0 / (double)(p - 1u);

    val = 1.0;
    for (t = 0; t < p; t++) {
        if (*budget <= 0) {
            val += ((double)(p - t) / (double)p) * (1.0 / (double)(p - 1u));
            break;
        }
        val += (1.0 / (double)p) *
               ramified_branch_val(ctx, r + pk * (uint64_t)t, pk1,
                                   depth + 1, budget);
    }
    return val;
}

static double expected_val_p(const poly_t *P, uint32_t p, int *full_split)
{
    uint32_t cm[BENCH_NCOEFF], rcm[BENCH_NCOEFF];
    ram_ctx_t aff_ctx, inf_ctx;
    int have_aff_ctx = 0;
    int k, n_simple_affine = 0;
    int budget = 4096;
    double tot = 0.0;
    uint32_t r;

    for (k = 0; k <= P->deg; k++) {
        cm[k] = (uint32_t)dec_str_mod64(P->cs[k], p);
        rcm[P->deg - k] = cm[k];
    }

    for (r = 0; r < p; r++) {
        if (eval_poly_mod32(cm, P->deg, r, p) == 0) {
            if (eval_deriv_mod32(cm, P->deg, r, p) != 0) {
                tot += (double)p / (double)(p - 1u);
                n_simple_affine++;
            } else {
                if (!have_aff_ctx) {
                    ram_ctx_init(&aff_ctx, P->cs, P->deg, 0, p);
                    have_aff_ctx = 1;
                }
                tot += 1.0 + ramified_branch_val(&aff_ctx, (uint64_t)r,
                                                 (uint64_t)p, 1, &budget);
            }
        }
    }

    /* Projective root at infinity: p | c_deg. */
    if (cm[P->deg] == 0) {
        if (eval_deriv_mod32(rcm, P->deg, 0, p) != 0) {
            tot += (double)p / (double)(p - 1u);
        } else {
            ram_ctx_init(&inf_ctx, P->cs, P->deg, 1, p);
            tot += 1.0 + ramified_branch_val(&inf_ctx, 0, (uint64_t)p, 1,
                                             &budget);
        }
    } else if (n_simple_affine == P->deg) {
        *full_split = 1;
    }

    return tot / (double)(p + 1u);
}

/* Overflow-safe log|F(x, y)| where x, y are unit-radius skewed ellipse coords. */
static double eval_log_abs_homog(const double *c, int deg, double x, double y)
{
    double lt[BENCH_NCOEFF];
    int sg[BENCH_NCOEFF];
    double lmax = -1e300;
    const double ax = fabs(x), ay = fabs(y);
    const double lx = ax > 0.0 ? log(ax) : -1e300;
    const double ly = ay > 0.0 ? log(ay) : -1e300;
    double sum = 0.0;
    int k;

    for (k = 0; k <= deg; k++) {
        sg[k] = 0;
        lt[k] = -1e300;
        if (c[k] == 0.0) continue;
        if (k > 0 && ax == 0.0) continue;
        if (k < deg && ay == 0.0) continue;
        lt[k] = log(fabs(c[k])) + (k > 0 ? (double)k * lx : 0.0)
                                + (k < deg ? (double)(deg - k) * ly : 0.0);
        sg[k] = (c[k] < 0.0 ? -1 : 1) *
                ((x < 0.0 && (k & 1)) ? -1 : 1) *
                ((y < 0.0 && ((deg - k) & 1)) ? -1 : 1);
        if (lt[k] > lmax) lmax = lt[k];
    }
    if (lmax <= -1e299) return -1e300;
    for (k = 0; k <= deg; k++) {
        if (!sg[k]) continue;
        sum += (double)sg[k] * exp(lt[k] - lmax);
    }
    if (fabs(sum) < 1e-300) return lmax - 700.0;
    return lmax + log(fabs(sum));
}

int autoparam_analyze_poly(const poly_t *P, auto_poly_analysis_t *out)
{
    size_t nprimes = 0, pi;
    uint32_t *primes = NULL;
    double alpha = 0.0;
    size_t n_full_split = 0;
    double max_c_bits = 0.0;
    int k;

    if (!P || !out || P->deg < 1 || P->deg > BENCH_MAX_DEGREE ||
        !isfinite(P->skew) || P->skew <= 0.0)
        return -1;
    memset(out, 0, sizeof(*out));
    out->deg = P->deg;
    out->n_digits = P->ns[0] ? (int)strlen(P->ns) : 0;

    for (k = 0; k <= P->deg; k++) {
        if (P->c[k] != 0.0) {
            const double b = log2(fabs(P->c[k]));
            if (b > max_c_bits) max_c_bits = b;
        }
    }
    out->max_coeff_bits = max_c_bits;

    /* Exact alpha(f) over primes <= 2000 (303 primes including p=2, < 2 ms). */
    primes = prime_list_build(2000u, &nprimes);
    if (!primes) return -1;
    for (pi = 0; pi < nprimes; pi++) {
        const uint32_t p = primes[pi];
        int fs = 0;
        const double ev = expected_val_p(P, p, &fs);
        alpha += (1.0 / (double)(p - 1u) - ev) * log((double)p);
        if (fs) n_full_split++;
    }
    free(primes);
    out->alpha = alpha;
    out->free_rel_density = nprimes ? (double)n_full_split / (double)nprimes : 0.0;

    /* SNFS vs GNFS classification (secondary hint; difficulty itself uses E). */
    if (P->type_hint > 0)      out->is_snfs = 1;
    else if (P->type_hint < 0) out->is_snfs = 0;
    else {
        /* GNFS polynomials (even at C80) have large coefficients (> 45 bits)
         * and large skew; SNFS polynomials have tiny algebraic coefficients. */
        const double rat_bits_c =
            fmax(P->y0 != 0.0 ? log2(fabs(P->y0)) : 0.0,
                 P->y1 != 0.0 ? log2(fabs(P->y1)) : 0.0);
        out->is_snfs = (max_c_bits <= 36.0 && (rat_bits_c >= 40.0 || P->deg >= 6 || P->skew < 100.0)) ? 1 : 0;
    }

    /* Homogeneous norm profile and fixed-box Murphy-E (Bf=1e7, Bg=5e6, A=1e16).
     * Computed in log-space so even extreme polynomials never underflow. */
    {
        const int K = 100;
        const double pi_val = 3.14159265358979323846;
        const double sq = sqrt(P->skew);
        const double lnR = log(1e8); /* sqrt(area = 1e16) */
        const double lnBf = log(1e7);
        const double lnBg = log(5e6);
        const double inv_ln2 = 1.0 / log(2.0);
        const double rat_c[2] = { P->y0, P->y1 };
        double log_e[100];
        double le_max = -1e300;
        double alg_sum = 0.0, rat_sum = 0.0;
        int cnt = 0;

        for (k = 0; k < K; k++) {
            const double th = ((double)k + 0.5) * pi_val / (double)K;
            const double x = sq * cos(th);
            const double y = sin(th) / sq;
            const double lf1 = eval_log_abs_homog(P->c, P->deg, x, y);
            const double lg1 = eval_log_abs_homog(rat_c, 1, x, y);
            const double lf = lf1 + (double)P->deg * lnR;
            const double lg = lg1 + lnR;
            const double uf = (fmax(lf, 0.0) + alpha) / lnBf;
            const double ug = (fmax(lg, 0.0) + 0.5772156649) / lnBg;
            const double lek = autoparam_dickman_log_rho(uf) +
                               autoparam_dickman_log_rho(ug);
            log_e[k] = lek;
            if (lek > le_max) le_max = lek;
            if (lf1 > -1e200 && lg1 > -1e200) {
                alg_sum += lf1 * inv_ln2;
                rat_sum += lg1 * inv_ln2;
                cnt++;
            }
        }
        out->alg_norm_r1 = cnt ? alg_sum / (double)cnt : 0.0;
        out->rat_norm_r1 = cnt ? rat_sum / (double)cnt : 0.0;

        {
            double s = 0.0;
            for (k = 0; k < K; k++) s += exp(log_e[k] - le_max);
            const double ln_e = le_max + log(s / (double)K);
            out->log10_e_ref = ln_e / log(10.0);
            out->murphy_e_ref = (ln_e > -700.0) ? exp(ln_e) : 0.0;
        }
    }

    /* Unified GNFS-equivalent difficulty D_eff from -log10(E_ref).
     * Calibrated against 34 real GNFS (C134..C208) and SNFS (SNFS-196, L2049,
     * SNFS-301, 2,1147+) jobs in this repo, with a mild curvature term checked
     * across C80..C240 and strictly monotonic slope above C240. */
    {
        const double x = -out->log10_e_ref;
        double d;
        if (x <= 18.0) {
            const double dx = x - 11.5;
            d = -34.75 + 16.56 * x - 0.12 * dx * dx;
        } else {
            const double dx0 = 18.0 - 11.5;
            const double d18 = -34.75 + 16.56 * 18.0 - 0.12 * dx0 * dx0;
            const double slope18 = 16.56 - 0.24 * dx0; /* 15.00 */
            d = d18 + slope18 * (x - 18.0);
        }
        if (d < 40.0) d = 40.0;
        out->d_eff = d;
    }
    return 0;
}

/* ---- rounding & sizing helpers ----------------------------------------- */

static uint32_t round_clean_u32(double v, uint32_t lo, uint32_t hi)
{
    double step;
    double r;
    if (!isfinite(v) || v <= (double)lo) return lo;
    if (v >= (double)hi) return hi;
    if      (v <   2e6) step =   100000.0;
    else if (v <  10e6) step =   500000.0;
    else if (v <  30e6) step =  1000000.0;
    else if (v < 100e6) step =  2000000.0;
    else if (v < 250e6) step =  5000000.0;
    else                step = 10000000.0;
    r = floor(v / step + 0.5) * step;
    if (r < (double)lo) r = (double)lo;
    if (r > (double)hi) r = (double)hi;
    return (uint32_t)r;
}

static uint64_t round_clean_u64(double v, uint64_t lo, uint64_t hi)
{
    double step;
    double r;
    if (!isfinite(v) || v <= (double)lo) return lo;
    if (v >= (double)hi) return hi;
    if      (v <   2e6) step =   100000.0;
    else if (v <  15e6) step =   500000.0;
    else if (v < 100e6) step =  1000000.0;
    else if (v < 500e6) step =  5000000.0;
    else                step = 10000000.0;
    r = floor(v / step + 0.5) * step;
    if (r < (double)lo) r = (double)lo;
    if (r > (double)hi) r = (double)hi;
    return (uint64_t)r;
}

static uint32_t min_lim_for_lpb(uint32_t lpb)
{
    /* Hard bench invariant: lim^2 > 2^lpb. Keep >= 2*sqrt(2^lpb) as a safe
     * floor for auto-selected lims (at lpb=30 this is 65536; at 36, 524288). */
    double fl;
    if (lpb >= 62u) return 0xFFFFFFFFu;
    fl = ceil(pow(2.0, 0.5 * (double)lpb) * 2.0) + 1.0;
    if (fl < 100000.0) fl = 100000.0;
    if (fl > 4000000000.0) fl = 4000000000.0;
    return (uint32_t)fl;
}

static double pi_est(double x)
{
    return x > 10.0 ? x / (log(x) - 1.0) : 1.0;
}

/* Map 1-bit area ladder A = log2(I*J) to wide-rectangle geometry (logI, J,
 * log_region): odd A = 2k+1 -> 2:1 (I=2^(k+1), J=2^k), even A = 2k -> 4:1
 * (I=2^(k+1), J=2^(k-1)), matching cuda-sieve's production ladder
 * (I15/J14=2^29, I16/J14=2^30, I16/J15=2^31, I17/J15=2^32, ...). */
void autoparam_area_to_ij(int area_bits, int *logI_out, uint32_t *J_out,
                          int *region_out)
{
    int logI, logJ;
    if (area_bits < 21) area_bits = 21;
    if (area_bits > 36) area_bits = 36;
    if (area_bits & 1) {
        logI = (area_bits + 1) / 2;
        logJ = (area_bits - 1) / 2;
    } else {
        logI = area_bits / 2 + 1;
        logJ = area_bits / 2 - 1;
    }
    if (logI > 20) {
        logI = 20;
        logJ = area_bits - logI;
        if (logJ > 19) logJ = 19;
    }
    if (logI_out)   *logI_out   = logI;
    if (J_out)      *J_out      = 1u << logJ;
    if (region_out) *region_out = logI < 14 ? logI : 14;
}

int autoparam_ij_to_area(int logI, uint32_t J)
{
    if (J < 1u) J = 1u;
    return (int)llround((double)logI + log2((double)J));
}

double autoparam_max_span(int is_snfs)
{
    /* Empirically optimal duplicate-balanced qmax/qmin span (remdups4 data):
     * ~5.8x for GNFS (where Low uniq/s == High uniq/s near 5.2-5.6x),
     * ~7.0x for SNFS (where Low uniq/s == High uniq/s near 6.5-7.0x). */
    return is_snfs ? 7.0 : 5.8;
}

/* Finding 64 VRAM model (RUNBOOK "Will it fit? VRAM sizing") including
 * automatic j-slabbing and row-cap bucket sizing. */
double autoparam_estimate_vram_gb(int logI, uint32_t J, int log_region,
                                  uint32_t rlim, uint32_t alim, int slabbed)
{
    const double I = (double)(1u << logI);
    const double whole_area = I * (double)J;
    slab_plan_t sp;
    double local_area = whole_area;
    double max_lim = (double)(rlim > alim ? rlim : alim);
    double bk = I;
    double sum_inv_p, bkt_bytes, fb_bytes, bm_bytes, fixed_bytes;
    int is_slab = slabbed;

    if (slab_make_plan(logI, log_region, J, 0u, 0u, &sp) == 0) {
        local_area = I * (double)sp.jmax;
        is_slab = sp.enabled;
    }
    if (max_lim < bk * 2.0) max_lim = bk * 2.0;
    sum_inv_p = log(log(max_lim) / log(bk > 3.0 ? bk : 3.0));
    if (sum_inv_p < 0.05) sum_inv_p = 0.05;

    /* Under --sieve-skip 2 + --row-cap, bucket array holds ~(2/3) of uniform
     * records, 4 B each, plus ~1.12x safety headroom. Add resieve-scan index
     * (~1x bucket array) as an upper-bound budget. */
    bkt_bytes = local_area * sum_inv_p * (2.0 / 3.0) * 1.15 * 4.0;
    /* Factor bases + plattice (x2 for q-pipeline) + slab continuation. */
    fb_bytes = (pi_est((double)rlim) + pi_est((double)alim)) *
               (is_slab ? 50.0 : 34.0);
    bm_bytes = 3.0 * local_area / 8.0;
    /* Fixed CUDA context + TD + cofactor queue + per-q buffers. */
    fixed_bytes = (logI <= 13) ? 0.95e9 : (logI == 14 ? 1.20e9 : 1.50e9);

    return (bkt_bytes * 1.6 + fb_bytes + bm_bytes + fixed_bytes) / 1073741824.0;
}

/* Required unique & raw relations calibrated against 203 completed NFS@Home
 * jobs (14e/15e/15e_small/16e/cuda), the C152 and SNFS-196 studies, and end-to-
 * end cuda-sieve + msieve factorizations (C116..C151).
 *
 * Computes the unique-relation requirement first (independent of qmax/qmin
 * span) and divides by the measured cuda-sieve unique fraction ufrac(span) so
 * wider q-spans honestly pay their duplicate tax and GPU calibration compares
 * candidate sieve areas on equal unique relations. */
void autoparam_estimate_targets(uint32_t lpbr, uint32_t lpba,
                                uint32_t mfbr, uint32_t mfba,
                                uint32_t rlim, uint32_t alim,
                                double d_eff, double free_rel_density,
                                double span,
                                uint64_t *raw_out, double *uniq_out,
                                double *ufrac_out)
{
    const uint32_t lp_lo = lpbr < lpba ? lpbr : lpba;
    const uint32_t lp_hi = lpbr > lpba ? lpbr : lpba;
    const int r_is_3lp = (mfbr > 2u * lpbr + 4u) ? 1 : 0;
    const int a_is_3lp = (mfba > 2u * lpba + 4u) ? 1 : 0;
    const int n3lp = r_is_3lp + a_is_3lp;
    const int r_is_1lp = (mfbr <= lpbr + 4u) ? 1 : 0;
    const int a_is_1lp = (mfba <= lpba + 4u) ? 1 : 0;
    const double limsum = fmax((double)rlim + (double)alim, 10e6);
    double ln_uniq, mfb_fac = 1.0, free_fac = 1.0, uniq, ufrac, raw;

    if (span < 1.5) span = 1.5;

    /* Base: 260.0M unique at 31/32 (1x3LP), D_eff=180, limsum=200M (~5% above
     * bare filtering threshold so msieve target density stays cleanly >100).
     * Single-side lpb steps: x1.28 (lp_lo) / x1.39 (lp_hi), x1.77 lockstep;
     * 2LP->3LP on one side: x1.225; difficulty: +2.4% per +10 D_eff;
     * factor base: +6% per doubling. */
    ln_uniq = log(260.0e6)
            + 0.245  * ((double)lp_lo - 31.0)
            + 0.328  * ((double)lp_hi - 32.0)
            + 0.2028 * ((double)n3lp - 1.0)
            + 0.00237 * (d_eff - 180.0)
            + 0.0821 * log(limsum / 200e6);

    if (r_is_1lp && a_is_1lp)      mfb_fac *= 0.35;
    else if (r_is_1lp || a_is_1lp) mfb_fac *= 0.65;
    else {
        /* Modest adjustment for unusually tight/loose mfb relative to standard
         * 2*lpb-2 (2LP) / 3*lpb-4 (3LP). */
        double loose = 0.0;
        if (r_is_3lp) loose += (double)mfbr - (double)(3u * lpbr - 4u);
        else          loose += 0.5 * ((double)mfbr - (double)(2u * lpbr - 2u));
        if (a_is_3lp) loose += (double)mfba - (double)(3u * lpba - 4u);
        else          loose += 0.5 * ((double)mfba - (double)(2u * lpba - 2u));
        mfb_fac = 1.0 + 0.012 * loose;
        if (mfb_fac < 0.90) mfb_fac = 0.90;
        if (mfb_fac > 1.08) mfb_fac = 1.08;
    }

    /* Modest credit (capped at 8%) when the polynomial is Galois/abelian and
     * supplies millions of free relations (e.g. SNFS-196's 1/6 split density). */
    if (free_rel_density > 0.08) {
        free_fac = 1.0 - 0.45 * (free_rel_density - 0.08);
        if (free_fac < 0.92) free_fac = 0.92;
    }

    /* Poisson/Mertens unique-fraction model fitted to cuda-sieve runs across
     * 1.86x..3.63x spans (~13% dup at 1.9x, ~18% at 2.5x, ~23% at 3.3x,
     * ~30% at 5.5x). */
    ufrac = 1.0 / (1.0 + 0.245 * log(span));
    if (ufrac < 0.55) ufrac = 0.55;
    if (ufrac > 0.90) ufrac = 0.90;

    uniq = exp(ln_uniq) * mfb_fac * free_fac;
    raw = uniq / ufrac;
    if (raw < 100000.0) {
        raw = 100000.0;
        uniq = raw * ufrac;
    }

    if (uniq_out)  *uniq_out  = uniq;
    if (ufrac_out) *ufrac_out = ufrac;
    if (raw_out)   *raw_out   = round_clean_u64(raw, 100000ULL, 100000000000ULL);
}

/* ---- analytical selection ---------------------------------------------- */

static int default_area_bits_for_deff(double d)
{
    /* 1-bit cuda-sieve area ladder calibrated to NFS@Home cuda queue:
     *   2^25 (I13/J12) <= 146, 2^27 (I14/J13) <= 166, 2^28 (I15/J13) <= 176,
     *   2^29 (I15/J14) <= 197.5 (C179..C197 & L2049),
     *   2^30 (I16/J14) <= 207   (C198..C206 & snfs301),
     *   2^31 (I16/J15) <= 213   (C207..C209 & AS276),
     *   2^32 (I17/J15) <= 223   (C210+ & large octics). */
    if (d < 112.0) return 23;
    if (d < 126.0) return 24;
    if (d < 146.0) return 25;
    if (d < 166.0) return 27;
    if (d < 176.0) return 28;
    if (d < 197.5) return 29;
    if (d < 207.0) return 30;
    if (d < 213.0) return 31;
    if (d < 223.0) return 32;
    if (d < 234.0) return 33;
    return 34;
}

static uint32_t default_lpb_sum_odd(double d)
{
    /* Odd lpb_lo + lpb_hi for +/-1 split cases (even SNFS & standard GNFS):
     *   <125: 53 (26/27), <135: 55 (27/28), <146: 57 (28/29 -> c135, snfs196),
     *   <160: 59 (29/30 -> c147, c152), <170: 61 (30/31 -> 2LP <166, 3LP >=166),
     *   <185: 63 (31/32 -> c183), <197.5: 65 (32/33 -> c194),
     *   <211: 67 (33/34 -> snfs301, AS276), <223: 69 (34/35), <235: 71 (35/36). */
    if (d <  95.0) return 49u;
    if (d < 110.0) return 51u;
    if (d < 125.0) return 53u;
    if (d < 135.0) return 55u;
    if (d < 146.0) return 57u;
    if (d < 160.0) return 59u;
    if (d < 170.0) return 61u;
    if (d < 185.0) return 63u;
    if (d < 197.5) return 65u;
    if (d < 211.0) return 67u;
    if (d < 223.0) return 69u;
    if (d < 235.0) return 71u;
    {
        unsigned s = 73u + 2u * (unsigned)((d - 235.0) / 12.0);
        return s > 79u ? 79u : s;
    }
}

static uint32_t default_lpb_sum_even(double d)
{
    /* Even lpb_lo + lpb_hi for equal-lpb (slight SNFS) and +2 split (extreme
     * quartics/octics): 58 (29/29) <= 153, 60 (30/30) <= 165, 62 <= 178,
     * 64 (32/32) <= 190, 66 (33/33 or 32/34) <= 203, 68 (34/34 or 33/35) <= 216. */
    if (d < 102.0) return 50u;
    if (d < 118.0) return 52u;
    if (d < 130.0) return 54u;
    if (d < 142.0) return 56u;
    if (d < 153.0) return 58u;
    if (d < 165.0) return 60u;
    if (d < 178.0) return 62u;
    if (d < 190.0) return 64u;
    if (d < 203.0) return 66u;
    if (d < 216.0) return 68u;
    if (d < 229.0) return 70u;
    {
        unsigned s = 72u + 2u * (unsigned)((d - 229.0) / 12.0);
        return s > 80u ? 80u : s;
    }
}

static double default_limsum_for_deff(double d)
{
    /* Total factor-base budget (rlim + alim) staying close to (and slightly
     * conservative vs) NFS@Home + C152/SNFS-196 matrix-balanced sweet spots:
     *   D135 ~45M, D143 ~60M (snfs196 30/30M), D152 ~90M (c152 36/54M),
     *   D168 ~150M, D182 ~225M (c183 90/135M), D194 ~380M (c194 150/230M),
     *   D205 ~480M (AS276 190/290M), D225 ~680M. */
    static const double ds[] = { 100.0, 125.0, 138.0, 145.0, 152.0, 166.0, 182.0, 194.0, 205.0, 220.0, 240.0 };
    static const double ls[] = {   8e6,  25e6,  45e6,  60e6,  90e6, 145e6, 225e6, 380e6, 480e6, 620e6, 800e6 };
    const int n = (int)(sizeof(ds) / sizeof(ds[0]));
    int i;
    if (d <= ds[0]) return ls[0];
    if (d >= ds[n - 1]) return ls[n - 1];
    for (i = 0; i < n - 1; i++) {
        if (d <= ds[i + 1]) {
            const double t = (d - ds[i]) / (ds[i + 1] - ds[i]);
            return exp(log(ls[i]) + t * (log(ls[i + 1]) - log(ls[i])));
        }
    }
    return ls[n - 1];
}

static uint64_t default_qmin_for_plan(double d, uint32_t lim_sq, double skew)
{
    /* Analytical starting qmin anchored to NFS@Home cuda-sieve bands:
     *   C135 ~4.5M, C152 ~8M, C183 ~42M, C194 ~85M, C208 ~110M,
     * keeping qmin >= 0.25*skew when skew is large to avoid low-q yield loss. */
    double q = 8.0e6 * exp(0.052 * (d - 150.0));
    double lo_lim = (double)lim_sq * 0.10;
    double hi_lim = (double)lim_sq * 0.85;
    if (q < lo_lim) q = lo_lim;
    if (q > hi_lim && hi_lim >= 500000.0) q = hi_lim;
    if (skew > 2.0e6 && q < 0.25 * skew)
        q = 0.25 * skew;
    return round_clean_u64(q, 500000ULL, 1000000000ULL);
}

static uint32_t pick_mfb_2lp(uint32_t lpb, int is_heavier_2lp, uint32_t mfb_cap)
{
    /* Match production mfb habits: 2*lpb - 2 on standard/lighter 2LP sides
     * (28->54, 29->56, 30->58, 31->60, 32->62, 33->64), and 2*lpb - 1 on the
     * heavier side of a 2LP/2LP job (e.g. 29/30 -> 56/59, 28/29 -> 55/57). */
    uint32_t m = is_heavier_2lp ? (2u * lpb - 1u) : (2u * lpb - 2u);
    if (m < lpb) m = lpb;
    if (m > 2u * lpb) m = 2u * lpb;
    if (m > mfb_cap) m = mfb_cap;
    return m;
}

static uint32_t pick_mfb_3lp(uint32_t lpb, uint32_t mfb_cap)
{
    /* 3*lpb - 4 (31->89, 32->92, 33->95, 34->98, 35->101), capped at 96 on
     * lpb == 34 to stay 3-limb (mz<3>, matching every 33/34 cuda job on
     * NFS@Home: 64/96) while allowing 101 at lpb >= 35 (extreme octics) if
     * the build carries 4-limb cofactors. */
    uint32_t m = (lpb >= 4u) ? (3u * lpb - 4u) : (3u * lpb);
    if (lpb == 34u && m > 96u)
        m = 96u;
    if (m > 3u * lpb) m = 3u * lpb;
    if (m > mfb_cap)  m = mfb_cap;
    if (m < lpb)      m = lpb;
    return m;
}

int autoparam_select(const poly_t *P, const auto_pins_t *pins,
                     const auto_gpu_info_t *gpu, auto_plan_t *plan)
{
    const uint32_t mfb_cap = (pins && pins->cf_lmax <= 3) ? 96u : 127u;
    const int use_job = !(pins && pins->reselect);
    double d_eff, d_sel;
    double est_R, log2_R, log2_q;
    double alg_eff, rat_eff, rem_alg, rem_rat;
    double dnorm, lim_frac_sq = 0.50;
    double vram_budget_gb = 0.0;
    int area_bits, side_3lp = -1;

    if (!P || !pins || !plan) return -1;
    memset(plan, 0, sizeof(*plan));
    if (autoparam_analyze_poly(P, &plan->poly) != 0) return -1;
    d_eff = plan->poly.d_eff;

    /* 1. Initial geometry on the 1-bit wide-rectangle area ladder. */
    area_bits = default_area_bits_for_deff(d_eff);
    {
        int def_logI = 15, def_reg = 14;
        uint32_t def_J = 16384u;
        autoparam_area_to_ij(area_bits, &def_logI, &def_J, &def_reg);
        if (pins->logI_set) {
            plan->logI = pins->logI;
            plan->src_logI = AUTO_SRC_CLI;
        } else {
            plan->logI = def_logI;
            plan->src_logI = AUTO_SRC_AUTO;
        }
        if (pins->J_set) {
            plan->J = pins->J;
            plan->src_J = AUTO_SRC_CLI;
        } else if (pins->logI_set) {
            plan->J = 1u << (plan->logI - 1);
            plan->src_J = AUTO_SRC_AUTO;
        } else {
            plan->J = def_J;
            plan->src_J = AUTO_SRC_AUTO;
        }
        if (pins->region_set) {
            plan->log_region = pins->log_region;
            plan->src_region = AUTO_SRC_CLI;
        } else {
            plan->log_region = plan->logI < 14 ? plan->logI : 14;
            plan->src_region = AUTO_SRC_AUTO;
        }
    }

    /* 2. Evaluate effective norms at this geometry's representative scale to
     * pick special-q side and side balance. */
    {
        const double q_ref = pins->qrange_set && pins->qmin > 1
            ? (double)pins->qmin
            : fmax(8.0e6 * exp(0.052 * (d_eff - 150.0)),
                   P->skew > 2.0e6 ? 0.25 * P->skew : 5.0e5);
        const double area = (double)(1u << plan->logI) * (double)plan->J;
        est_R = sqrt(fmax(area * fmax(q_ref, 1e5) * 0.5, 1e8));
        log2_R = log2(est_R);
        log2_q = log2(fmax(q_ref, 1e5));
        alg_eff = plan->poly.alg_norm_r1 + (double)P->deg * log2_R
                  + plan->poly.alpha / log(2.0);
        rat_eff = plan->poly.rat_norm_r1 + log2_R + 0.5772156649 / log(2.0);
        plan->alg_eff_bits = alg_eff;
        plan->rat_eff_bits = rat_eff;
    }

    /* 3. Special-q side: CLI > job lss: (when !reselect) > larger norm side. */
    if (pins->sq_side_set) {
        plan->sq_side = pins->sq_side;
        plan->src_sq_side = AUTO_SRC_CLI;
    } else if (use_job && P->has_lss) {
        /* GGNFS lss: 0 = algebraic (bench side 1), 1 = rational (bench side 0). */
        plan->sq_side = (P->lss == 0) ? 1 : 0;
        plan->src_sq_side = AUTO_SRC_JOB;
    } else {
        plan->sq_side = (alg_eff >= rat_eff) ? 1 : 0;
        plan->src_sq_side = AUTO_SRC_AUTO;
    }

    rem_alg = alg_eff - (plan->sq_side == 1 ? log2_q : 0.0);
    rem_rat = rat_eff - (plan->sq_side == 0 ? log2_q : 0.0);
    plan->rem_alg_bits = rem_alg;
    plan->rem_rat_bits = rem_rat;

    /* 4. Norm-driven 4-case lpb / 3LP / lim-ratio rule:
     *   - Even (|dNorm| < 15 bits): sieve heavy side; OTHER side gets +1 lpb
     *     and 3LP (in 3LP zone, D_eff >= 166); equal lims (50/50).
     *   - Slightly one-sided (15 <= |dNorm| < 36 bits): sieve heavy side;
     *     EQUAL lpb on both sides; OTHER side gets 3LP (in 3LP zone); 50/50.
     *   - Dramatically one-sided (36 <= |dNorm| < 82 bits, GNFS etc.): sieve
     *     heavy side; SIEVE side gets +1 lpb, 3LP, and extra lim (40/60).
     *   - Extreme (|dNorm| >= 82 bits, quartics/octics): sieve heavy side;
     *     SIEVE side gets +2 lpb, 3LP, and 33/67 lim.
     *
     * Note on fixed-box Murphy-E asymmetry: msieve's reference box uses
     * Bg=5e6 = Bf/2, which penalizes strongly rational-heavy SNFS (deg-4
     * quartics like 9m5_695M) by ~10-12 D_eff digits relative to algebraic-
     * heavy polys of the same actual sieving difficulty. Correct d_sel for
     * that box asymmetry before choosing lpb, limsum, and area. */
    {
        const int sq = plan->sq_side;
        const int other = 1 - sq;
        const double pre_sq = sq ? alg_eff : rat_eff;
        const double pre_ot = sq ? rat_eff : alg_eff;
        uint32_t s_odd, s_even;
        int in_3lp;
        uint32_t lpb_side[2];

        d_sel = d_eff;
        dnorm = pre_sq - pre_ot; /* positive when sq_side is the heavier pre-q side */
        if (sq == 0 && dnorm >= 50.0) {
            double shift = 0.14 * (dnorm - 40.0);
            if (shift > 13.0) shift = 13.0;
            d_sel = d_eff - shift;
            if (!pins->logI_set && !pins->J_set) {
                int new_area = default_area_bits_for_deff(d_sel);
                int def_reg = plan->log_region;
                autoparam_area_to_ij(new_area, &plan->logI, &plan->J, &def_reg);
                if (!pins->region_set) plan->log_region = def_reg;
            }
        }
        in_3lp = (d_sel >= 166.0);
        s_odd  = default_lpb_sum_odd(d_sel);
        s_even = default_lpb_sum_even(d_sel);

        if (dnorm < 15.0) {
            /* Fairly even norms (or user forced sq onto the lighter side):
             * other side is heavier after /q -> +1 lpb and 3LP on other. */
            lpb_side[other] = (s_odd + 1u) / 2u;
            lpb_side[sq]    = (s_odd - 1u) / 2u;
            side_3lp = in_3lp ? other : -1;
            lim_frac_sq = (dnorm < -25.0) ? 0.40 : 0.50;
        } else if (dnorm < 36.0) {
            /* Slightly one-sided SNFS: equal lpb, 3LP on other side (since
             * dividing by ~25-bit q roughly evens the norms). */
            lpb_side[sq]    = s_even / 2u;
            lpb_side[other] = s_even / 2u;
            side_3lp = in_3lp ? other : -1;
            lim_frac_sq = 0.50;
        } else if (dnorm < 82.0) {
            /* Dramatically one-sided (GNFS, skewed SNFS): sieve side stays
             * heavier after /q -> +1 lpb, 3LP, and 60% of lim on sq side. */
            lpb_side[sq]    = (s_odd + 1u) / 2u;
            lpb_side[other] = (s_odd - 1u) / 2u;
            side_3lp = in_3lp ? sq : -1;
            lim_frac_sq = 0.60;
        } else {
            /* Extreme one-sided (quartics/octics): +2 lpb, 3LP, 67% lim on sq.
             * When the light side's norm is tiny (<132 bits, e.g. deg-4 SNFS),
             * it never needs lpb_other > 32 (matching 34/32 on 9m5_695M). */
            lpb_side[other] = s_even / 2u - 1u;
            if (pre_ot < 132.0 && lpb_side[other] > 32u)
                lpb_side[other] = 32u;
            lpb_side[sq] = lpb_side[other] + 2u;
            side_3lp = in_3lp ? sq : -1;
            lim_frac_sq = 0.67;
        }

        if (pins->lpb0_set) {
            plan->lpbr = pins->lpb0;
            plan->src_lpbr = AUTO_SRC_CLI;
        } else if (use_job && P->lpbr) {
            plan->lpbr = P->lpbr;
            plan->src_lpbr = AUTO_SRC_JOB;
        } else {
            plan->lpbr = lpb_side[0];
            plan->src_lpbr = AUTO_SRC_AUTO;
        }

        if (pins->lpb_set) {
            plan->lpba = pins->lpb;
            plan->src_lpba = AUTO_SRC_CLI;
        } else if (use_job && P->lpba) {
            plan->lpba = P->lpba;
            plan->src_lpba = AUTO_SRC_JOB;
        } else {
            plan->lpba = lpb_side[1];
            plan->src_lpba = AUTO_SRC_AUTO;
        }
    }

    /* 5. Max cofactor bits (mfbr, mfba). */
    {
        const int want_3lp_rat = (side_3lp == 0 && plan->lpbr >= 30u);
        const int want_3lp_alg = (side_3lp == 1 && plan->lpba >= 30u);
        const int heavy_2lp_rat = (!want_3lp_rat && !want_3lp_alg && rem_rat > rem_alg);
        const int heavy_2lp_alg = (!want_3lp_rat && !want_3lp_alg && rem_alg >= rem_rat);

        if (pins->mfb0_set) {
            plan->mfbr = pins->mfb0;
            plan->src_mfbr = AUTO_SRC_CLI;
        } else if (use_job && P->mfbr) {
            plan->mfbr = P->mfbr;
            plan->src_mfbr = AUTO_SRC_JOB;
        } else {
            plan->mfbr = want_3lp_rat
                ? pick_mfb_3lp(plan->lpbr, mfb_cap)
                : pick_mfb_2lp(plan->lpbr, heavy_2lp_rat, mfb_cap);
            plan->src_mfbr = AUTO_SRC_AUTO;
        }

        if (pins->mfb_set) {
            plan->mfba = pins->mfb;
            plan->src_mfba = AUTO_SRC_CLI;
        } else if (use_job && P->mfba) {
            plan->mfba = P->mfba;
            plan->src_mfba = AUTO_SRC_JOB;
        } else {
            plan->mfba = want_3lp_alg
                ? pick_mfb_3lp(plan->lpba, mfb_cap)
                : pick_mfb_2lp(plan->lpba, heavy_2lp_alg, mfb_cap);
            plan->src_mfba = AUTO_SRC_AUTO;
        }
    }

    /* 6. Factor-base bounds (rlim, alim). */
    {
        const double limsum = default_limsum_for_deff(d_sel);
        const double frac_alg = plan->sq_side ? lim_frac_sq : (1.0 - lim_frac_sq);
        const double frac_rat = 1.0 - frac_alg;
        const double raw_rlim = limsum * frac_rat;
        const double raw_alim = limsum * frac_alg;
        const uint32_t fl_r = min_lim_for_lpb(plan->lpbr);
        const uint32_t fl_a = min_lim_for_lpb(plan->lpba);

        if (pins->rlim_set) {
            plan->rlim = pins->rlim;
            plan->src_rlim = AUTO_SRC_CLI;
        } else if (use_job && P->rlim) {
            plan->rlim = P->rlim;
            plan->src_rlim = AUTO_SRC_JOB;
        } else {
            plan->rlim = round_clean_u32(raw_rlim, fl_r, 800000000u);
            plan->src_rlim = AUTO_SRC_AUTO;
        }

        if (pins->alim_set) {
            plan->alim = pins->alim;
            plan->src_alim = AUTO_SRC_CLI;
        } else if (use_job && P->alim) {
            plan->alim = P->alim;
            plan->src_alim = AUTO_SRC_JOB;
        } else {
            plan->alim = round_clean_u32(raw_alim, fl_a, 800000000u);
            plan->src_alim = AUTO_SRC_AUTO;
        }
    }

    /* 7. VRAM budget guard (when GPU info is known). */
    if (gpu && gpu->available && gpu->total_vram_gb > 0.5) {
#ifdef _WIN32
        /* On Windows WDDM, desktop VRAM is evictable (RUNBOOK). */
        vram_budget_gb = fmax(gpu->free_vram_gb, 0.82 * gpu->total_vram_gb);
#else
        vram_budget_gb = gpu->free_vram_gb > 0.5
            ? 0.92 * gpu->free_vram_gb
            : 0.85 * gpu->total_vram_gb;
#endif
    }
    plan->est_vram_gb = autoparam_estimate_vram_gb(plan->logI, plan->J,
                                                   plan->log_region,
                                                   plan->rlim, plan->alim, 0);
    if (vram_budget_gb > 0.5 && plan->est_vram_gb > vram_budget_gb) {
        /* First trim auto-selected lims if they are driving VRAM, then step
         * down 1 bit of sieve area at a time. */
        int shrunk = 0;
        int cur_area = autoparam_ij_to_area(plan->logI, plan->J);
        while (plan->est_vram_gb > vram_budget_gb) {
            const uint32_t fl_r = min_lim_for_lpb(plan->lpbr);
            const uint32_t fl_a = min_lim_for_lpb(plan->lpba);
            int moved = 0;
            if (plan->src_alim == AUTO_SRC_AUTO && plan->alim > fl_a * 2u) {
                plan->alim = round_clean_u32((double)plan->alim * 0.75, fl_a, plan->alim);
                moved = 1;
            }
            if (plan->src_rlim == AUTO_SRC_AUTO && plan->rlim > fl_r * 2u) {
                plan->rlim = round_clean_u32((double)plan->rlim * 0.75, fl_r, plan->rlim);
                moved = 1;
            }
            if (!moved && plan->src_logI == AUTO_SRC_AUTO &&
                plan->src_J == AUTO_SRC_AUTO && cur_area > 21) {
                int reg = plan->log_region;
                cur_area--;
                autoparam_area_to_ij(cur_area, &plan->logI, &plan->J, &reg);
                if (plan->src_region == AUTO_SRC_AUTO) plan->log_region = reg;
                moved = 1;
            }
            if (!moved) break;
            shrunk = 1;
            plan->est_vram_gb = autoparam_estimate_vram_gb(
                plan->logI, plan->J, plan->log_region,
                plan->rlim, plan->alim, 0);
        }
        if (shrunk) {
            snprintf(plan->note, sizeof(plan->note),
                     "scaled auto lims/geometry to fit %.1f GB GPU VRAM budget",
                     vram_budget_gb);
        }
    }

    /* 8. Special-q starting point and target relations. */
    {
        const uint32_t lim_sq = plan->sq_side ? plan->alim : plan->rlim;
        const double def_span = plan->poly.is_snfs ? 6.0 : 5.0;
        if (pins->qrange_set) {
            plan->qmin = pins->qmin;
            plan->qmax = pins->qmax;
            plan->src_qmin = AUTO_SRC_CLI;
        } else {
            plan->qmin = default_qmin_for_plan(d_sel, lim_sq, P->skew);
            plan->qmax = 0;
            plan->src_qmin = AUTO_SRC_AUTO;
        }

        if (pins->target_rels_set) {
            plan->target_rels = pins->target_rels;
            plan->src_target_rels = AUTO_SRC_CLI;
            autoparam_estimate_targets(plan->lpbr, plan->lpba,
                                       plan->mfbr, plan->mfba,
                                       plan->rlim, plan->alim,
                                       d_eff, plan->poly.free_rel_density,
                                       def_span, NULL, &plan->est_unique_rels,
                                       &plan->est_uniq_frac);
            plan->est_unique_rels = (double)plan->target_rels * plan->est_uniq_frac;
        } else if (pins->qmax || pins->nq_set || pins->qlist_set) {
            /* Caller supplied an explicit finite band or q-count stop. */
            plan->target_rels = 0;
            plan->src_target_rels = AUTO_SRC_CLI;
        } else {
            autoparam_estimate_targets(plan->lpbr, plan->lpba,
                                       plan->mfbr, plan->mfba,
                                       plan->rlim, plan->alim,
                                       d_eff, plan->poly.free_rel_density,
                                       def_span, &plan->target_rels,
                                       &plan->est_unique_rels,
                                       &plan->est_uniq_frac);
            plan->src_target_rels = AUTO_SRC_AUTO;
        }
        plan->proj_span = def_span;
        plan->proj_qmax = plan->qmax ? plan->qmax
                                     : (uint64_t)fmin((double)plan->qmin * def_span,
                                                      (double)(UINT32_MAX - 1024u));
    }

    return 0;
}

/* ---- measured curve integration & window solver ------------------------ */

static void interp_probe_curve(const auto_probe_point_t *pts, int npts,
                               double q, double *rel_out, double *ms_out)
{
    double lq;
    int i;
    if (npts <= 1) {
        *rel_out = pts[0].rel_per_pair > 0.01 ? pts[0].rel_per_pair : 0.01;
        *ms_out  = pts[0].ms_per_pair  > 0.01 ? pts[0].ms_per_pair  : 0.01;
        return;
    }
    lq = log(q);
    for (i = 0; i < npts - 1; i++) {
        const double l0 = log((double)pts[i].q);
        const double l1 = log((double)pts[i + 1].q);
        if (lq <= l1 || i == npts - 2) {
            const double t = (l1 > l0) ? (lq - l0) / (l1 - l0) : 0.0;
            /* Log-linear interpolation for rel/pair (power-law decay in q,
             * stays strictly positive on extrapolation) and linear in ln(q)
             * for ms/pair (clamped positive). */
            const double r0 = pts[i].rel_per_pair     > 1e-4 ? pts[i].rel_per_pair     : 1e-4;
            const double r1 = pts[i + 1].rel_per_pair > 1e-4 ? pts[i + 1].rel_per_pair : 1e-4;
            double rl = exp(log(r0) + t * (log(r1) - log(r0)));
            double ms = pts[i].ms_per_pair +
                        t * (pts[i + 1].ms_per_pair - pts[i].ms_per_pair);
            if (rl < 0.05) rl = 0.05;
            if (ms < 0.05) ms = 0.05;
            *rel_out = rl;
            *ms_out  = ms;
            return;
        }
    }
    *rel_out = pts[npts - 1].rel_per_pair > 0.05 ? pts[npts - 1].rel_per_pair : 0.05;
    *ms_out  = pts[npts - 1].ms_per_pair  > 0.05 ? pts[npts - 1].ms_per_pair  : 0.05;
}

static void integrate_window(const auto_probe_point_t *pts, int npts,
                             double q0, double q1,
                             double *rels_out, double *secs_out)
{
    double rel = 0.0, ms = 0.0;
    double q = (isfinite(q0) && q0 >= 2.0) ? q0 : 2.0;
    if (!isfinite(q1) || q1 <= q) {
        *rels_out = 0.0;
        *secs_out = 0.0;
        return;
    }
    while (q < q1) {
        double s = q * 0.01;
        double qm, rl, w, npairs;
        if (s < 1.0) s = 1.0;
        if (q + s > q1) s = q1 - q;
        qm = q + 0.5 * s;
        interp_probe_curve(pts, npts, qm, &rl, &w);
        npairs = s / log(qm > 3.0 ? qm : 3.0);
        rel += rl * npairs;
        ms  += w * npairs;
        q   += s;
    }
    *rels_out = rel;
    *secs_out = ms / 1000.0;
}

/* Solve qmax in [qmin, qmax_cap] where integrated relations reach target_rels
 * (accounting for target_rels(span) when target is not pinned). */
static int solve_qmax_for_qmin(const auto_probe_point_t *pts, int npts,
                               double qmin, double qmax_cap,
                               uint32_t lpbr, uint32_t lpba,
                               uint32_t mfbr, uint32_t mfba,
                               uint32_t rlim, uint32_t alim,
                               double d_eff, double free_rel_density,
                               int target_pinned, uint64_t pinned_target,
                               double *qmax_out, double *secs_out,
                               double *rels_out, uint64_t *target_out,
                               double *uniq_out, double *ufrac_out)
{
    double span_guess = 5.0;
    uint64_t tgt = pinned_target;
    double uniq = 0.0, ufrac = 0.80;
    double qmax = qmax_cap, secs = 0.0, rels = 0.0;
    int iter;

    for (iter = 0; iter < 4; iter++) {
        double lo, hi, r_cap, s_cap;
        int b;
        if (target_pinned) {
            tgt = pinned_target;
            autoparam_estimate_targets(lpbr, lpba, mfbr, mfba, rlim, alim,
                                       d_eff, free_rel_density, span_guess,
                                       NULL, &uniq, &ufrac);
            uniq = (double)tgt * ufrac;
        } else {
            autoparam_estimate_targets(lpbr, lpba, mfbr, mfba, rlim, alim,
                                       d_eff, free_rel_density, span_guess,
                                       &tgt, &uniq, &ufrac);
        }
        integrate_window(pts, npts, qmin, qmax_cap, &r_cap, &s_cap);
        if (r_cap < (double)tgt) {
            *qmax_out   = qmax_cap;
            *secs_out   = s_cap;
            *rels_out   = r_cap;
            *target_out = tgt;
            *uniq_out   = uniq;
            *ufrac_out  = ufrac;
            return 0;
        }
        lo = qmin;
        hi = qmax_cap;
        for (b = 0; b < 40; b++) {
            const double mid = 0.5 * (lo + hi);
            double rm, sm;
            integrate_window(pts, npts, qmin, mid, &rm, &sm);
            if (rm < (double)tgt) lo = mid;
            else                  hi = mid;
        }
        qmax = hi;
        integrate_window(pts, npts, qmin, qmax, &rels, &secs);
        span_guess = qmax / qmin;
        if (target_pinned) break;
    }

    *qmax_out   = qmax;
    *secs_out   = secs;
    *rels_out   = rels;
    *target_out = tgt;
    *uniq_out   = uniq;
    *ufrac_out  = ufrac;
    return 1;
}

static int cmp_probe_pt(const void *a, const void *b)
{
    const auto_probe_point_t *pa = (const auto_probe_point_t *)a;
    const auto_probe_point_t *pb = (const auto_probe_point_t *)b;
    return (pa->q > pb->q) - (pa->q < pb->q);
}

int autoparam_fit_window(const auto_probe_point_t *pts_in, int npts,
                         int qmin_pinned, uint64_t pinned_qmin,
                         uint64_t q_floor,
                         uint32_t lpbr, uint32_t lpba,
                         uint32_t mfbr, uint32_t mfba,
                         uint32_t rlim, uint32_t alim,
                         double d_eff, double free_rel_density,
                         int target_pinned, uint64_t pinned_target,
                         double max_span, auto_window_fit_t *out)
{
    auto_probe_point_t pts[16];
    const double q_u32_cap = (double)(UINT32_MAX - 1024u);
    double q_lo_meas, q_hi_meas, extrap_cap;

    if (!pts_in || npts < 1 || npts > 16 || !out) return -1;
    memset(out, 0, sizeof(*out));
    memcpy(pts, pts_in, (size_t)npts * sizeof(pts[0]));
    qsort(pts, (size_t)npts, sizeof(pts[0]), cmp_probe_pt);

    q_lo_meas = (double)pts[0].q;
    q_hi_meas = (double)pts[npts - 1].q;
    /* Match integrate.py's discipline: allow modest extrapolation up to 2.5x
     * past the deepest measured band, never beyond uint32 range. */
    extrap_cap = fmin(q_hi_meas * 2.5, q_u32_cap);
    if (max_span < 1.5) max_span = 5.8;

    if (qmin_pinned) {
        const uint64_t qmin_safe = pinned_qmin >= 2ULL ? pinned_qmin : 2ULL;
        const double q0 = (double)qmin_safe;
        const double qmax_cap = fmin(q0 * max_span, extrap_cap);
        double qmax = q0, secs = 0.0, rels = 0.0, uniq = 0.0, ufrac = 0.8;
        uint64_t tgt = pinned_target;
        int ok = 0;

        if (qmax_cap > q0) {
            ok = solve_qmax_for_qmin(pts, npts, q0, qmax_cap,
                                     lpbr, lpba, mfbr, mfba, rlim, alim,
                                     d_eff, free_rel_density,
                                     target_pinned, pinned_target,
                                     &qmax, &secs, &rels, &tgt, &uniq, &ufrac);
        }
        /* Even if it exceeds max_span, also project unrestricted qmax up to
         * extrap_cap so the report can tell the user the true span. */
        if (!ok && extrap_cap > q0) {
            solve_qmax_for_qmin(pts, npts, q0, extrap_cap,
                                lpbr, lpba, mfbr, mfba, rlim, alim,
                                d_eff, free_rel_density,
                                target_pinned, pinned_target,
                                &qmax, &secs, &rels, &tgt, &uniq, &ufrac);
        }
        out->feasible        = ok;
        out->pinned          = 0;
        out->qmin            = qmin_safe;
        out->qmax            = (uint64_t)qmax;
        out->span            = q0 > 0.0 ? qmax / q0 : 0.0;
        out->est_seconds     = secs;
        out->est_rels        = rels;
        out->target_rels     = tgt;
        out->est_unique_rels = uniq;
        out->est_uniq_frac   = ufrac;
        return 0;
    }

    /* Unpinned qmin: scan for the cheapest window satisfying qmax <= max_span*qmin
     * inside [scan_lo, scan_hi]. Keep scan_lo >= 0.70*q_lo_meas and
     * scan_hi <= 0.65*q_hi_meas so qmin stays anchored inside the measured
     * probe interval (preventing upward-extrapolation gaming of target(span)). */
    {
        double scan_lo = fmax((double)q_floor, q_lo_meas * 0.70);
        double scan_hi = fmin(extrap_cap / 1.15, q_hi_meas * 0.65);
        double qmin, last_qmin = scan_lo;
        int found = 0;
        auto_window_fit_t best;
        memset(&best, 0, sizeof(best));

        if (scan_lo < 100000.0) scan_lo = 100000.0;
        if (scan_hi < scan_lo)  scan_hi = scan_lo;

        for (qmin = scan_lo; qmin <= scan_hi; qmin *= 1.04) {
            const double qmax_cap = fmin(qmin * max_span, extrap_cap);
            double qmax = 0.0, secs = 0.0, rels = 0.0, uniq = 0.0, ufrac = 0.8;
            uint64_t tgt = 0;
            if (qmax_cap <= qmin) break;
            last_qmin = qmin;
            if (solve_qmax_for_qmin(pts, npts, qmin, qmax_cap,
                                    lpbr, lpba, mfbr, mfba, rlim, alim,
                                    d_eff, free_rel_density,
                                    target_pinned, pinned_target,
                                    &qmax, &secs, &rels, &tgt, &uniq, &ufrac)) {
                /* Compare on time per unique relation (not raw) so shrinking
                 * span doesn't unfairly look cheaper merely by lowering raw. */
                const double metric = (uniq > 1.0) ? (secs / uniq) : secs;
                const double best_m = (best.est_unique_rels > 1.0)
                                    ? (best.est_seconds / best.est_unique_rels)
                                    : best.est_seconds;
                if (!found || metric < best_m) {
                    found = 1;
                    best.feasible        = 1;
                    best.qmin            = (uint64_t)qmin;
                    best.qmax            = (uint64_t)qmax;
                    best.span            = qmax / qmin;
                    best.est_seconds     = secs;
                    best.est_rels        = rels;
                    best.target_rels     = tgt;
                    best.est_unique_rels = uniq;
                    best.est_uniq_frac   = ufrac;
                }
            }
        }

        if (!found) {
            /* Report best-effort coverage from scan_lo..extrap_cap so caller
             * sees how close to target this geometry came. */
            double qmax = extrap_cap, secs = 0.0, rels = 0.0, uniq = 0.0, ufrac = 0.8;
            uint64_t tgt = 0;
            solve_qmax_for_qmin(pts, npts, scan_lo, extrap_cap,
                                lpbr, lpba, mfbr, mfba, rlim, alim,
                                d_eff, free_rel_density,
                                target_pinned, pinned_target,
                                &qmax, &secs, &rels, &tgt, &uniq, &ufrac);
            out->feasible        = 0;
            out->pinned          = 2;
            out->qmin            = (uint64_t)scan_lo;
            out->qmax            = (uint64_t)qmax;
            out->span            = scan_lo > 0.0 ? qmax / scan_lo : 0.0;
            out->est_seconds     = secs;
            out->est_rels        = rels;
            out->target_rels     = tgt;
            out->est_unique_rels = uniq;
            out->est_uniq_frac   = ufrac;
            return 0;
        }

        /* Round chosen qmin cleanly and re-evaluate exact qmax/secs. Avoid
         * clamping to an unrounded scan_lo so outputs stay clean (e.g. 3.9M,
         * 6.9M instead of 3849999 / 6872250). */
        {
            const uint64_t qlim_lo = q_floor > 100000ULL ? q_floor : 100000ULL;
            const uint64_t qlim_hi = (uint64_t)extrap_cap;
            uint64_t tries[2];
            int ti;
            tries[0] = round_clean_u64((double)best.qmin, qlim_lo, qlim_hi);
            tries[1] = round_clean_u64((double)best.qmin * 1.04, qlim_lo, qlim_hi);
            for (ti = 0; ti < 2; ti++) {
                const uint64_t qclean = tries[ti];
                const double qmax_cap = fmin((double)qclean * max_span, extrap_cap);
                double qmax = 0.0, secs = 0.0, rels = 0.0, uniq = 0.0, ufrac = 0.8;
                uint64_t tgt = 0;
                if (ti == 1 && qclean == tries[0]) continue;
                if ((double)qclean < scan_lo * 0.94) continue;
                if (qmax_cap > (double)qclean &&
                    solve_qmax_for_qmin(pts, npts, (double)qclean, qmax_cap,
                                        lpbr, lpba, mfbr, mfba, rlim, alim,
                                        d_eff, free_rel_density,
                                        target_pinned, pinned_target,
                                        &qmax, &secs, &rels, &tgt, &uniq, &ufrac)) {
                    best.qmin            = qclean;
                    best.qmax            = (uint64_t)qmax;
                    best.span            = qmax / (double)qclean;
                    best.est_seconds     = secs;
                    best.est_rels        = rels;
                    best.target_rels     = tgt;
                    best.est_unique_rels = uniq;
                    best.est_uniq_frac   = ufrac;
                    break;
                }
            }
        }
        if ((double)best.qmin >= last_qmin / 1.06) best.pinned = 2;
        else if ((double)best.qmin <= scan_lo * 1.06) best.pinned = 1;
        else best.pinned = 0;

        *out = best;
        return 0;
    }
}

/* ---- fast in-process exact-norm width check (mirrors normscan.c) ------- */

static int cmp_dbl_asc(const void *a, const void *b)
{
    const double x = *(const double *)a;
    const double y = *(const double *)b;
    return (x > y) - (x < y);
}

static double prime_count_approx(double x)
{
    return x < 3.0 ? 0.0 : x / (log(x) - 1.0);
}

int autoparam_normscan(const poly_t *P, int sq_side, int logI, uint32_t J,
                       uint64_t qmin, uint64_t qmax, int limit_bits,
                       long samples, auto_normscan_t *out)
{
    const int windows = 20;
    const int saved_verbose = norm_verbose;
    poly_t P0;
    double *v = NULL;
    long n = 0;
    double nprime_tried = 0.0, nroot = 0.0;
    int w;

    if (!P || !out || qmin < 2 || qmax <= qmin || samples < 200)
        return -1;
    memset(out, 0, sizeof(*out));
    out->limit_bits = limit_bits;

    P0 = *P;
    P0.deg = 1;
    P0.c[0] = P0.y0;
    P0.c[1] = P0.y1;
    for (w = 2; w < BENCH_NCOEFF; w++) P0.c[w] = 0.0;

    v = (double *)malloc((size_t)samples * sizeof(*v));
    if (!v) return -1;

    norm_verbose = 0;
    for (w = 0; w < windows && n < samples; w++) {
        const long target = samples * (w + 1) / windows;
        const uint64_t q0 = qmin + (uint64_t)((double)(qmax - qmin) *
                                              ((double)w / (double)windows));
        sqgen_t *G = sqgen_create(P, sq_side, q0, qmax, 0u);
        uint64_t lastq = q0;
        qsel_t s;
        if (!G) continue;
        while (n < target) {
            const int r = sqgen_next(G, &s);
            qlat_t L;
            norm_t N1, N0;
            double b1, b0;
            if (r <= 0) break;
            lastq = s.q;
            qlat_build(&L, s.q, s.rho, P->skew);
            norm_setup(&N1, P,   &L, logI, J, 1.0, sq_side == 1);
            norm_setup(&N0, &P0, &L, logI, J, 1.0, sq_side == 0);
            b1 = norm_exact_bound_bits(&N1);
            b0 = norm_exact_bound_bits(&N0);
            v[n++] = (b1 > b0) ? b1 : b0;
            nroot += 1.0;
        }
        nprime_tried += prime_count_approx((double)lastq) -
                        prime_count_approx((double)q0);
        sqgen_free(G);
    }
    norm_verbose = saved_verbose;

    if (n < 20) {
        free(v);
        return -1;
    }

    qsort(v, (size_t)n, sizeof(*v), cmp_dbl_asc);
    {
        const double rpp = nprime_tried > 0.0 ? nroot / nprime_tried : 1.0;
        const double N = fmax((prime_count_approx((double)qmax) -
                               prime_count_approx((double)qmin)) * rpp,
                              (double)n);
        const long idx99 = (long)((double)n * 0.99);
        const long m = n - idx99;
        double u = v[idx99], beta = 0.0, proj = v[n - 1], need_margin;
        long k;

        if (m >= 8) {
            for (k = idx99; k < n; k++) beta += v[k] - u;
            beta /= (double)m;
            if (beta > 0.0) {
                proj = u + beta * log(N * (double)m / (double)n);
                if (proj < v[n - 1]) proj = v[n - 1];
            }
        }
        need_margin = 4.0 * beta;
        if (need_margin < 4.0) need_margin = 4.0;

        out->surveyed        = 1;
        out->samples         = n;
        out->sample_max_bits = v[n - 1];
        out->proj_max_bits   = proj;
        out->tail_beta       = beta;
        out->margin_bits     = (double)limit_bits - proj;
        if (proj >= (double)limit_bits)
            out->verdict = 2;
        else if (out->margin_bits < need_margin)
            out->verdict = 3;
        else
            out->verdict = 0;
    }

    free(v);
    return 0;
}

/* ---- path, decimal, resolved .job & msieve.fb writers ------------------ */

int autoparam_derive_stem(const char *path, char *out, size_t cap)
{
    const char *slash, *bslash, *base, *dot;
    size_t len;
    if (!path || !*path || !out || cap < 2) return -1;
    slash  = strrchr(path, '/');
    bslash = strrchr(path, '\\');
    base = path;
    if (slash && slash + 1 > base)   base = slash + 1;
    if (bslash && bslash + 1 > base) base = bslash + 1;
    dot = strrchr(base, '.');
    /* Do not strip a leading dot on hidden filenames like ".job". */
    if (dot && dot > base)
        len = (size_t)(dot - path);
    else
        len = strlen(path);
    if (len == 0 || len >= cap) return -1;
    memcpy(out, path, len);
    out[len] = '\0';
    return 0;
}

/* Exact decimal 2^exp for 0 <= exp <= 64 (avoids uint64 overflow at exp=64). */
void autoparam_format_pow2_decimal(unsigned exp, char *out, size_t cap)
{
    char digits[32];
    size_t len = 1, i;
    unsigned step;
    if (!out || cap < 2) return;
    if (exp > 64u) exp = 64u;
    digits[0] = 1;
    for (step = 0; step < exp; step++) {
        int carry = 0;
        for (i = 0; i < len; i++) {
            const int v = digits[i] * 2 + carry;
            digits[i] = (char)(v % 10);
            carry = v / 10;
        }
        if (carry && len < sizeof(digits))
            digits[len++] = (char)carry;
    }
    if (len + 1u > cap) {
        out[0] = '\0';
        return;
    }
    for (i = 0; i < len; i++)
        out[i] = (char)('0' + digits[len - 1u - i]);
    out[len] = '\0';
}

static const char *poly_skew_str(const poly_t *P, char buf[64])
{
    if (P->skews[0]) return P->skews;
    snprintf(buf, 64, "%.15g", P->skew);
    return buf;
}

static int atomic_write_file(const char *path, const char *content)
{
    char tmp[BENCH_PATH_MAX];
    FILE *f;
    if (!path || !content) return -1;
    if (snprintf(tmp, sizeof(tmp), "%s.tmp", path) >= (int)sizeof(tmp))
        return -1;
    f = fopen(tmp, "wb");
    if (!f) { perror(tmp); return -1; }
    if (fputs(content, f) == EOF || fflush(f) || bench_sync_stream(f) || fclose(f)) {
        perror(tmp);
        remove(tmp);
        return -1;
    }
    if (bench_atomic_replace(tmp, path)) {
        perror(path);
        remove(tmp);
        return -1;
    }
    return 0;
}

/* Keep every comment line well under poly_load's 4095-byte line cap while
 * keeping normal (< 3800-byte) source/command lines intact on a single line. */
static void write_wrapped_comment(FILE *f, const char *prefix, const char *s)
{
    const size_t max_chunk = 3800u;
    const size_t len = strlen(s);
    size_t off = 0;
    while (off < len) {
        size_t chunk = len - off;
        if (chunk > max_chunk) chunk = max_chunk;
        fprintf(f, "%s%.*s\n", off == 0 ? prefix : "#   ", (int)chunk, s + off);
        off += chunk;
    }
}

int autoparam_write_resolved_job(const char *path, const poly_t *P,
                                 const auto_plan_t *plan,
                                 const char *src_poly_path,
                                 const char *repro_cmd)
{
    char tmp[BENCH_PATH_MAX];
    char skewbuf[64];
    FILE *f;
    int i, werr;
    if (!path || !P || !plan) return -1;
    if (snprintf(tmp, sizeof(tmp), "%s.tmp", path) >= (int)sizeof(tmp))
        return -1;
    f = fopen(tmp, "wb");
    if (!f) { perror(tmp); return -1; }

    /* Stream directly to the temp file rather than a fixed-size stack buffer
     * so long paths + 4 KB repro commands + 1023-digit n: never overflow. */
    fprintf(f, "# Resolved job generated by cuda-sieve --auto\n");
    if (src_poly_path && *src_poly_path)
        write_wrapped_comment(f, "# source: ", src_poly_path);
    fprintf(f, "# analysis: %s, deg %d, alpha %.3f, Murphy-E %.3e (D_eff %.1f)\n",
            plan->poly.is_snfs ? "SNFS" : "GNFS", P->deg,
            plan->poly.alpha, plan->poly.murphy_e_ref, plan->poly.d_eff);
    fprintf(f, "# geometry: logI %d, J %u, region %d, qmin %llu, target-rels %llu\n",
            plan->logI, plan->J, plan->log_region,
            (unsigned long long)plan->qmin,
            (unsigned long long)plan->target_rels);
    if (repro_cmd && *repro_cmd)
        write_wrapped_comment(f, "# command: ", repro_cmd);
    if (P->ns[0])
        fprintf(f, "n: %s\n", P->ns);
    /* Only emit type: when the input file stated it explicitly; never promote
     * the coefficient-size heuristic in plan->poly.is_snfs into an input hint
     * (the # analysis: comment above already documents the classification). */
    if (P->type_hint > 0)
        fprintf(f, "type: snfs\n");
    else if (P->type_hint < 0)
        fprintf(f, "type: gnfs\n");
    fprintf(f, "skew: %s\n", poly_skew_str(P, skewbuf));
    fprintf(f, "Y0: %s\n", P->y0s);
    fprintf(f, "Y1: %s\n", P->y1s);
    for (i = 0; i <= P->deg; i++)
        fprintf(f, "c%d: %s\n", i, P->cs[i][0] ? P->cs[i] : "0");
    fprintf(f, "rlim: %u\n", plan->rlim);
    fprintf(f, "alim: %u\n", plan->alim);
    fprintf(f, "lpbr: %u\n", plan->lpbr);
    fprintf(f, "lpba: %u\n", plan->lpba);
    fprintf(f, "mfbr: %u\n", plan->mfbr);
    fprintf(f, "mfba: %u\n", plan->mfba);
    /* GGNFS lss convention: 0 = algebraic (sq_side 1), 1 = rational (sq_side 0). */
    fprintf(f, "lss: %d\n", plan->sq_side ? 0 : 1);

    werr = ferror(f) || fflush(f) || bench_sync_stream(f);
    if (fclose(f) || werr) {
        perror(tmp);
        remove(tmp);
        return -1;
    }
    if (bench_atomic_replace(tmp, path)) {
        perror(path);
        remove(tmp);
        return -1;
    }
    return 0;
}

/* msieve's square-root phase (-nc3) stops with "cannot handle negative
 * leading algebraic polynomial coefficient" (gnfs/sqrt/sqrt.c) AND EXITS 0,
 * so the only sign of it is that no dependency ever yields a factor: a job
 * can sieve to completion, filter, solve the matrix and then end with
 * "sieve more" for a reason more relations cannot fix. CADO hands back a
 * negative leading coefficient often enough to matter.
 *
 * -F has the same roots modulo every prime, the same number field and the
 * same smooth values -- only the sign of F(a, b) changes -- so when A_d < 0
 * every A0..Ad is written with the opposite sign and R0/R1 are left alone.
 * The .job file, the relations, filtering and the dependencies are all
 * unaffected and stay valid for either sign.
 *
 * Negation is done on the decimal STRING, not a parsed integer: these
 * coefficients run past 64 bits (c0 is 147 bits on the reference job). out
 * must hold BN_DEC_MAX bytes. Returns the written string, or NULL if it
 * would not fit. */
static const char *neg_dec(const char *src, char *out, size_t cap)
{
    const char *d;
    const char *z;
    size_t n;
    int neg;

    if (!src) src = "";
    /* A LEADING '+' IS LEGAL IN A JOB FILE and reaches us verbatim:
     * parse_exact_integer accepts one and copies the whole token, sign and
     * all, into poly_t::cs. Prepending '-' to "+10" would write "A0 -+10",
     * which msieve cannot read -- and the writer would still return 0, so the
     * broken .fb would go out silently. Strip the sign, then re-apply it. */
    neg = (src[0] == '-');
    d = src + ((neg || src[0] == '+') ? 1 : 0);

    /* Zero negates to zero in every spelling ("0", "-0", "+000", ""). */
    for (z = d; *z == '0'; z++)
        ;
    if (!*z) {
        if (cap < 2) return NULL;
        out[0] = '0'; out[1] = '\0';
        return out;
    }

    n = strlen(d);
    if (neg) {                           /* -k -> k */
        if (n + 1 > cap) return NULL;
        memcpy(out, d, n + 1);
        return out;
    }
    if (n + 2 > cap) return NULL;        /* k -> -k, and +k -> -k */
    out[0] = '-';
    memcpy(out + 1, d, n + 1);
    return out;
}

int autoparam_write_msieve_fb(const char *path, const poly_t *P,
                              const auto_plan_t *plan)
{
    char buf[8192];
    /* BN_DEC_MAX + 1, not BN_DEC_MAX: cs[i] holds up to BN_DEC_MAX - 1
     * characters, and negating a positive one of that length needs a '-'
     * in front of it plus the NUL. One byte short here made neg_dec
     * return NULL and the whole msieve.fb write fail with only a warning. */
    char skewbuf[64], srlp[32], salp[32], negbuf[BN_DEC_MAX + 1];
    size_t k = 0;
    int i, w, negate;
    if (!path || !P || !plan || !P->ns[0]) return -1;
    if (P->deg < 0 || P->deg >= BENCH_NCOEFF) return -1;

    /* Leading coefficient negative -> write -F (see neg_dec above). */
    negate = (P->cs[P->deg][0] == '-');

    autoparam_format_pow2_decimal(plan->lpbr, srlp, sizeof(srlp));
    autoparam_format_pow2_decimal(plan->lpba, salp, sizeof(salp));

#define CAT(...) do {                                                          \
        w = snprintf(buf + k, sizeof(buf) - k, __VA_ARGS__);                   \
        if (w < 0 || (size_t)w >= sizeof(buf) - k) return -1;                  \
        k += (size_t)w;                                                        \
    } while (0)

    CAT("N %s\n", P->ns);
    CAT("SKEW %s\n", poly_skew_str(P, skewbuf));
    CAT("R0 %s\n", P->y0s);
    CAT("R1 %s\n", P->y1s);
    for (i = 0; i <= P->deg; i++) {
        const char *cs = P->cs[i][0] ? P->cs[i] : "0";
        if (negate) {
            cs = neg_dec(cs, negbuf, sizeof(negbuf));
            if (!cs) return -1;
        }
        CAT("A%d %s\n", i, cs);
    }
    CAT("FRMAX %u\n", plan->rlim);
    CAT("FAMAX %u\n", plan->alim);
    CAT("SRLPMAX %s\n", srlp);
    CAT("SALPMAX %s\n", salp);
#undef CAT

    return atomic_write_file(path, buf);
}

/* ---- resume sidecar (<relations>.part.auto) ---------------------------- */

static void fnv1a_feed(uint64_t *h, const char *s)
{
    for (; *s; s++) {
        *h ^= (unsigned char)*s;
        *h *= 1099511628211ULL;
    }
}

void autoparam_plan_fingerprints(const poly_t *P, const auto_pins_t *pins,
                                 char poly_fp[17], char cli_fp[17])
{
    char buf[2048];
    uint64_t hp = 1469598103934665603ULL;
    uint64_t hc = 1469598103934665603ULL;
    size_t k = 0;
    int z, w;

    buf[0] = '\0';
    w = snprintf(buf + k, sizeof(buf) - k, "deg=%d skew=%.17g Y0=%s Y1=%s",
                 P->deg, P->skew, P->y0s, P->y1s);
    if (w > 0 && (size_t)w < sizeof(buf) - k) k += (size_t)w;
    for (z = 0; z <= P->deg && z < BENCH_NCOEFF; z++) {
        w = snprintf(buf + k, sizeof(buf) - k, " c%d=%s", z, P->cs[z]);
        if (w > 0 && (size_t)w < sizeof(buf) - k) k += (size_t)w;
    }
    w = snprintf(buf + k, sizeof(buf) - k,
                 " rlim=%u alim=%u lpbr=%u lpba=%u mfbr=%u mfba=%u"
                 " lss=%d/%d type=%d",
                 P->rlim, P->alim, P->lpbr, P->lpba, P->mfbr, P->mfba,
                 P->has_lss, P->lss, P->type_hint);
    if (w > 0 && (size_t)w < sizeof(buf) - k) k += (size_t)w;
    fnv1a_feed(&hp, buf);
    snprintf(poly_fp, 17, "%016llx", (unsigned long long)hp);

    snprintf(buf, sizeof(buf),
             "res=%d cf=%d sq=%d/%d rl=%d/%u al=%d/%u l0=%d/%u l1=%d/%u"
             " m0=%d/%u m1=%d/%u I=%d/%d J=%d/%u reg=%d/%d"
             " qr=%d/%llu:%llu tr=%d/%llu nq=%d/%u ql=%d",
             pins->reselect, pins->cf_lmax,
             pins->sq_side_set, pins->sq_side,
             pins->rlim_set, pins->rlim,
             pins->alim_set, pins->alim,
             pins->lpb0_set, pins->lpb0,
             pins->lpb_set, pins->lpb,
             pins->mfb0_set, pins->mfb0,
             pins->mfb_set, pins->mfb,
             pins->logI_set, pins->logI,
             pins->J_set, pins->J,
             pins->region_set, pins->log_region,
             pins->qrange_set, (unsigned long long)pins->qmin,
             (unsigned long long)pins->qmax,
             pins->target_rels_set, (unsigned long long)pins->target_rels,
             pins->nq_set, pins->nq_max,
             pins->qlist_set);
    fnv1a_feed(&hc, buf);
    snprintf(cli_fp, 17, "%016llx", (unsigned long long)hc);
}

int autoparam_sidecar_path(const char *relations, char *out, size_t cap)
{
    int w;
    if (!relations || !out || cap < 16) return -1;
    w = snprintf(out, cap, "%s.part.auto", relations);
    if (w < 0 || (size_t)w >= cap) {
        out[0] = '\0';
        return -1;
    }
    return 0;
}

int autoparam_sidecar_write(const char *relations, const poly_t *P,
                            const auto_pins_t *pins, const auto_plan_t *plan)
{
    char path[BENCH_PATH_MAX];
    char poly_fp[17], cli_fp[17];
    char buf[1024];

    if (autoparam_sidecar_path(relations, path, sizeof(path))) return -1;
    autoparam_plan_fingerprints(P, pins, poly_fp, cli_fp);
    snprintf(buf, sizeof(buf),
             "# cuda-sieve --auto resume plan. Deleted on band completion.\n"
             "version = 1\n"
             "poly_fp = %s\n"
             "cli_fp = %s\n"
             "sq_side = %d\n"
             "rlim = %u\n"
             "alim = %u\n"
             "lpbr = %u\n"
             "lpba = %u\n"
             "mfbr = %u\n"
             "mfba = %u\n"
             "logI = %d\n"
             "J = %u\n"
             "log_region = %d\n"
             "qmin = %llu\n"
             "qmax = %llu\n"
             "target_rels = %llu\n",
             poly_fp, cli_fp,
             plan->sq_side, plan->rlim, plan->alim,
             plan->lpbr, plan->lpba, plan->mfbr, plan->mfba,
             plan->logI, plan->J, plan->log_region,
             (unsigned long long)plan->qmin,
             (unsigned long long)plan->qmax,
             (unsigned long long)plan->target_rels);
    return atomic_write_file(path, buf);
}

static int parse_sc_u64(const char *s, uint64_t *out)
{
    char *end = NULL;
    unsigned long long v;
    if (!s || !*s || s[0] == '-' || s[0] == '+') return -1;
    errno = 0;
    v = strtoull(s, &end, 10);
    if (errno || !end || *end != '\0') return -1;
    *out = (uint64_t)v;
    return 0;
}

static int parse_sc_u32(const char *s, uint32_t *out)
{
    uint64_t v = 0;
    if (parse_sc_u64(s, &v) || v > UINT32_MAX) return -1;
    *out = (uint32_t)v;
    return 0;
}

static int parse_sc_int(const char *s, int lo, int hi, int *out)
{
    char *end = NULL;
    long v;
    if (!s || !*s) return -1;
    errno = 0;
    v = strtol(s, &end, 10);
    if (errno || !end || *end != '\0' || v < (long)lo || v > (long)hi) return -1;
    *out = (int)v;
    return 0;
}

int autoparam_sidecar_read(const char *relations, const poly_t *P,
                           const auto_pins_t *pins, auto_plan_t *plan,
                           int *matched)
{
    char path[BENCH_PATH_MAX], line[512];
    char want_poly_fp[17], want_cli_fp[17];
    char got_poly_fp[17] = "", got_cli_fp[17] = "";
    FILE *f;
    int version = 0, bad = 0;
    unsigned got = 0;

    if (!relations || !P || !pins || !plan || !matched) return -2;
    *matched = 0;
    if (autoparam_sidecar_path(relations, path, sizeof(path))) return -2;
    f = fopen(path, "rb");
    if (!f) return (errno == ENOENT) ? -1 : -2;

    memset(plan, 0, sizeof(*plan));
    while (fgets(line, sizeof(line), f)) {
        char key[64], val[256];
        if (line[0] == '#' || line[0] == '\n' || line[0] == '\r') continue;
        if (sscanf(line, "%63s = %255s", key, val) != 2) continue;
        if      (!strcmp(key, "version"))     { if (parse_sc_int(val, 1, 1, &version)) { bad = 1; break; } got |= 1u; }
        else if (!strcmp(key, "poly_fp"))     { if (strlen(val) != 16) { bad = 1; break; } memcpy(got_poly_fp, val, 17); got |= 2u; }
        else if (!strcmp(key, "cli_fp"))      { if (strlen(val) != 16) { bad = 1; break; } memcpy(got_cli_fp, val, 17); got |= 4u; }
        else if (!strcmp(key, "sq_side"))     { if (parse_sc_int(val, 0, 1, &plan->sq_side)) { bad = 1; break; } got |= 8u; }
        else if (!strcmp(key, "rlim"))        { if (parse_sc_u32(val, &plan->rlim)) { bad = 1; break; } got |= 16u; }
        else if (!strcmp(key, "alim"))        { if (parse_sc_u32(val, &plan->alim)) { bad = 1; break; } got |= 32u; }
        else if (!strcmp(key, "lpbr"))        { if (parse_sc_u32(val, &plan->lpbr)) { bad = 1; break; } got |= 64u; }
        else if (!strcmp(key, "lpba"))        { if (parse_sc_u32(val, &plan->lpba)) { bad = 1; break; } got |= 128u; }
        else if (!strcmp(key, "mfbr"))        { if (parse_sc_u32(val, &plan->mfbr)) { bad = 1; break; } got |= 256u; }
        else if (!strcmp(key, "mfba"))        { if (parse_sc_u32(val, &plan->mfba)) { bad = 1; break; } got |= 512u; }
        else if (!strcmp(key, "logI"))        { if (parse_sc_int(val, 2, 20, &plan->logI)) { bad = 1; break; } got |= 1024u; }
        else if (!strcmp(key, "J"))           { if (parse_sc_u32(val, &plan->J)) { bad = 1; break; } got |= 2048u; }
        else if (!strcmp(key, "log_region"))  { if (parse_sc_int(val, 1, 30, &plan->log_region)) { bad = 1; break; } got |= 4096u; }
        else if (!strcmp(key, "qmin"))        { if (parse_sc_u64(val, &plan->qmin)) { bad = 1; break; } got |= 8192u; }
        else if (!strcmp(key, "qmax"))        { if (parse_sc_u64(val, &plan->qmax)) { bad = 1; break; } got |= 16384u; }
        else if (!strcmp(key, "target_rels")) { if (parse_sc_u64(val, &plan->target_rels)) { bad = 1; break; } got |= 32768u; }
    }
    fclose(f);

    if (bad || version != 1 || got != 65535u) return -2;
    if (plan->sq_side != 0 && plan->sq_side != 1) return -2;
    if (plan->rlim == 0u || plan->alim == 0u) return -2;
    if (plan->lpbr < 1u || plan->lpbr > 64u || plan->lpba < 1u || plan->lpba > 64u) return -2;
    if (plan->mfbr < 1u || plan->mfbr > 127u || plan->mfba < 1u || plan->mfba > 127u) return -2;
    if (plan->logI < 2 || plan->logI > 20) return -2;
    if (plan->J == 0u || plan->J > (1u << 30) || !slab_rows_shape_ok(plan->logI, plan->J)) return -2;
    if (!slab_region_ok(plan->log_region) || plan->log_region > 16 || plan->log_region > plan->logI) return -2;
    if ((((uint64_t)1 << plan->logI) * (uint64_t)plan->J) % ((uint64_t)1 << plan->log_region) != 0) return -2;
    if (plan->qmin && plan->qmax && plan->qmax < plan->qmin) return -2;

    autoparam_plan_fingerprints(P, pins, want_poly_fp, want_cli_fp);
    *matched = (strcmp(got_poly_fp, want_poly_fp) == 0 &&
                strcmp(got_cli_fp, want_cli_fp) == 0);
    return 0;
}

void autoparam_sidecar_remove(const char *relations)
{
    char path[BENCH_PATH_MAX], tmp[BENCH_PATH_MAX];
    if (!relations) return;
    if (!autoparam_sidecar_path(relations, path, sizeof(path))) {
        remove(path);
        if (snprintf(tmp, sizeof(tmp), "%s.tmp", path) < (int)sizeof(tmp))
            remove(tmp);
    }
}

/* ---- reporting & reproducible command formatting ----------------------- */

static void cat_quoted(char *out, size_t cap, size_t *k, const char *s)
{
    int need_quote = 0;
    size_t need = 0;
    const char *p;
    if (!s || *k >= cap) return;
    for (p = s; *p; p++) {
        if (*p == ' ' || *p == '\t' || *p == '\'' || *p == '"' ||
            *p == '$' || *p == '\\' || *p == '(' || *p == ')') {
            need_quote = 1;
        }
        need += (*p == '\'') ? 4u : 1u;
    }
    if (!need_quote) {
        if (*k + need >= cap) {
            *k = cap;
            return;
        }
        memcpy(out + *k, s, need);
        *k += need;
        out[*k] = '\0';
        return;
    }
    /* Reserve room for BOTH opening and closing single quotes plus NUL before
     * emitting anything so a truncated command never ends mid-quote. */
    if (*k + need + 2u >= cap) {
        *k = cap;
        return;
    }
    out[(*k)++] = '\'';
    for (p = s; *p; p++) {
        if (*p == '\'') {
            memcpy(out + *k, "'\\''", 4u);
            *k += 4u;
        } else {
            out[(*k)++] = *p;
        }
    }
    out[(*k)++] = '\'';
    out[*k] = '\0';
}

void autoparam_format_repro_cmd(const char *argv0, const char *polypath,
                                const auto_plan_t *plan,
                                const char *relations, const char *logpath,
                                const char *fb1, int device,
                                const auto_repro_extras_t *extras,
                                char *out, size_t cap)
{
    static const char trunc_tag[] = " # [truncated]";
    const size_t tlen = sizeof(trunc_tag) - 1u;
    const size_t body_cap = (cap > tlen + 1u) ? (cap - tlen) : cap;
    size_t k = 0;
    int w;
    if (!out || !cap || !plan) return;
    out[0] = '\0';

#define APPEND_FMT(...) do {                                                   \
        if (k < body_cap) {                                                    \
            w = snprintf(out + k, body_cap - k, __VA_ARGS__);                  \
            if (w > 0) k = ((size_t)w >= body_cap - k) ? body_cap : k + (size_t)w; \
        }                                                                      \
    } while (0)

    cat_quoted(out, body_cap, &k, (argv0 && *argv0) ? argv0 : "./bench");
    APPEND_FMT(" --pipeline --cofactor --poly ");
    cat_quoted(out, body_cap, &k, polypath ? polypath : "input.job");
    if (fb1 && *fb1) {
        APPEND_FMT(" --fb1 ");
        cat_quoted(out, body_cap, &k, fb1);
    }
    if (device >= 0) APPEND_FMT(" --device %d", device);
    APPEND_FMT(" --sq-side %d --rlim %u --alim %u --lpb0 %u --lpb %u"
               " --mfb0 %u --mfb %u --logI %d --J %u --region %d",
               plan->sq_side, plan->rlim, plan->alim,
               plan->lpbr, plan->lpba, plan->mfbr, plan->mfba,
               plan->logI, plan->J, plan->log_region);
    if (extras && extras->qlist && *extras->qlist) {
        APPEND_FMT(" --qlist ");
        cat_quoted(out, body_cap, &k, extras->qlist);
    } else if (plan->qmin) {
        if (plan->qmax)
            APPEND_FMT(" --qrange %llu:%llu",
                       (unsigned long long)plan->qmin,
                       (unsigned long long)plan->qmax);
        else
            APPEND_FMT(" --qrange %llu:", (unsigned long long)plan->qmin);
    }
    if (extras && extras->nq_max)
        APPEND_FMT(" --nq %u", extras->nq_max);
    if (plan->target_rels)
        APPEND_FMT(" --target-rels %llu", (unsigned long long)plan->target_rels);
    if (extras) {
        if (extras->maxbits_set)  APPEND_FMT(" --maxbits %d", extras->maxbits);
        if (extras->bkthresh_set) APPEND_FMT(" --bkthresh %u", extras->bkthresh);
        if (extras->fbbound_set)  APPEND_FMT(" --fbbound %u", extras->fbbound);
        if (extras->slab_j)       APPEND_FMT(" --slab-j %u", extras->slab_j);
        if (extras->tuned_path && *extras->tuned_path) {
            APPEND_FMT(" --tuned ");
            cat_quoted(out, body_cap, &k, extras->tuned_path);
        }
        if (extras->no_tuned)     APPEND_FMT(" --no-tuned");
        if (extras->cof_ecm == COF_METHOD_RHO)      APPEND_FMT(" --cof-rho");
        else if (extras->cof_ecm == COF_METHOD_ECM) APPEND_FMT(" --cof-ecm");
        if (extras->cof_rounds_set) APPEND_FMT(" --cof-rounds %d", extras->cof_rounds);
        if (extras->cof_budget_set) APPEND_FMT(" --cof-budget %u", extras->cof_budget);
        if (extras->cof_chunk)      APPEND_FMT(" --cof-chunk %u", extras->cof_chunk);
        if (extras->cof_limbs0)     APPEND_FMT(" --cof-limbs0 %d", extras->cof_limbs0);
        if (extras->cof_limbs)      APPEND_FMT(" --cof-limbs %d", extras->cof_limbs);
        if (extras->ecm_b1_set[0] && extras->ecm_b1_set[1] &&
            extras->ecm_b1[0] == extras->ecm_b1[1]) {
            APPEND_FMT(" --ecm-b1 %u", extras->ecm_b1[0]);
        } else {
            if (extras->ecm_b1_set[0]) APPEND_FMT(" --ecm-b1-0 %u", extras->ecm_b1[0]);
            if (extras->ecm_b1_set[1]) APPEND_FMT(" --ecm-b1-1 %u", extras->ecm_b1[1]);
        }
        if (extras->ecm_b2_set[0] && extras->ecm_b2_set[1] &&
            extras->ecm_b2[0] == extras->ecm_b2[1]) {
            APPEND_FMT(" --ecm-b2 %u", extras->ecm_b2[0]);
        } else {
            if (extras->ecm_b2_set[0]) APPEND_FMT(" --ecm-b2-0 %u", extras->ecm_b2[0]);
            if (extras->ecm_b2_set[1]) APPEND_FMT(" --ecm-b2-1 %u", extras->ecm_b2[1]);
        }
        if (extras->ecm_curves_set) APPEND_FMT(" --ecm-curves %u", extras->ecm_curves);
        if (extras->cof_abort_set)  APPEND_FMT(" --cof-abort %d", extras->cof_abort);
        if (extras->scale_set)      APPEND_FMT(" --scale %.6g", extras->scale);
        if (extras->scale0_set)     APPEND_FMT(" --scale0 %.6g", extras->scale0);
        if (extras->allowance_set)  APPEND_FMT(" --allowance %.6g", extras->allowance);
        if (extras->allowance0_set) APPEND_FMT(" --allowance0 %.6g", extras->allowance0);
        if (extras->lambda0_set)    APPEND_FMT(" --lambda0 %.6g", extras->lambda0);
        if (extras->lambda1_set)    APPEND_FMT(" --lambda1 %.6g", extras->lambda1);
        if (extras->sieve_skip_set) APPEND_FMT(" --sieve-skip %d", extras->sieve_skip);
        if (extras->no_smallsieve)  APPEND_FMT(" --no-smallsieve");
        if (extras->no_td_verify)   APPEND_FMT(" --no-td-verify");
        if (extras->stopfile && *extras->stopfile) {
            APPEND_FMT(" --stop-file ");
            cat_quoted(out, body_cap, &k, extras->stopfile);
        }
    }
    if (relations && *relations) {
        APPEND_FMT(" --relations ");
        cat_quoted(out, body_cap, &k, relations);
    }
    if (logpath && *logpath) {
        APPEND_FMT(" --log ");
        cat_quoted(out, body_cap, &k, logpath);
    }
    if (k >= body_cap && cap > tlen + 1u) {
        const size_t pos = strlen(out);
        if (pos + tlen < cap)
            memcpy(out + pos, trunc_tag, tlen + 1u);
    }
#undef APPEND_FMT
}

static void format_duration(double secs, char *buf, size_t cap)
{
    if (!isfinite(secs) || secs <= 0.0) {
        snprintf(buf, cap, "n/a");
    } else if (secs < 120.0) {
        snprintf(buf, cap, "%.1f s", secs);
    } else if (secs < 7200.0) {
        snprintf(buf, cap, "%.1f min", secs / 60.0);
    } else if (secs < 172800.0) {
        snprintf(buf, cap, "%.1f hr", secs / 3600.0);
    } else {
        snprintf(buf, cap, "%.2f GPU-days", secs / 86400.0);
    }
}

void autoparam_print_plan(const auto_plan_t *plan, const auto_gpu_info_t *gpu,
                          const char *polypath, const char *relations,
                          const char *logpath, const char *resolved_job,
                          const char *msieve_fb, const char *repro_cmd)
{
    char dur[64];
    (void)polypath;
    printf("\n=== auto parameter selection ===\n");
    printf("  poly analysis: %s", plan->poly.is_snfs ? "SNFS" : "GNFS");
    if (plan->poly.n_digits > 0)
        printf(" (C%d)", plan->poly.n_digits);
    printf(", deg %d, alpha=%.2f, Murphy-E=%.3e (D_eff=%.1f",
           plan->poly.deg, plan->poly.alpha, plan->poly.murphy_e_ref,
           plan->poly.d_eff);
    if (plan->poly.free_rel_density > 0.08)
        printf(", high free-rel split %.1f%%", 100.0 * plan->poly.free_rel_density);
    printf(")\n");

    printf("  norm balance:  alg=%.1f bits, rat=%.1f bits (after /q on side %d: alg=%.1f, rat=%.1f)\n",
           plan->alg_eff_bits, plan->rat_eff_bits, plan->sq_side,
           plan->rem_alg_bits, plan->rem_rat_bits);

    if (plan->normscan.surveyed) {
        const char *ver = plan->normscan.verdict == 0 ? "OK"
                        : plan->normscan.verdict == 3 ? "WARNING: thin margin"
                                                      : "WARNING: projected overflow";
        printf("  exact-norm:    projected max %.1f bits vs %d-bit build (%s, margin %.1f bits, %ld samples)\n",
               plan->normscan.proj_max_bits, plan->normscan.limit_bits,
               ver, plan->normscan.margin_bits, plan->normscan.samples);
    }

    printf("  selected parameters:\n");
    printf("    sq-side:     %d (%s)   [%s]\n",
           plan->sq_side, plan->sq_side ? "algebraic" : "rational",
           auto_src_name(plan->src_sq_side));
    printf("    rlim / alim: %u / %u   [%s / %s]\n",
           plan->rlim, plan->alim,
           auto_src_name(plan->src_rlim), auto_src_name(plan->src_alim));
    printf("    lpbr / lpba: %u / %u   [%s / %s]\n",
           plan->lpbr, plan->lpba,
           auto_src_name(plan->src_lpbr), auto_src_name(plan->src_lpba));
    printf("    mfbr / mfba: %u / %u   [%s / %s]\n",
           plan->mfbr, plan->mfba,
           auto_src_name(plan->src_mfbr), auto_src_name(plan->src_mfba));
    {
        auto_src_t gsrc = plan->src_logI;
        if (plan->src_J == AUTO_SRC_CALIBRATED || plan->src_region == AUTO_SRC_CALIBRATED)
            gsrc = AUTO_SRC_CALIBRATED;
        else if (gsrc == AUTO_SRC_AUTO && (plan->src_J == AUTO_SRC_CLI || plan->src_region == AUTO_SRC_CLI))
            gsrc = AUTO_SRC_CLI;
        printf("    geometry:    logI=%d, J=%u (area 2^%.2f), region=%d   [%s]\n",
               plan->logI, plan->J,
               log2((double)(1u << plan->logI) * (double)plan->J),
               plan->log_region, auto_src_name(gsrc));
    }
    if (plan->qmin) {
        if (plan->qmax) {
            printf("    band:        qrange %llu:%llu (span %.2fx)   [%s]\n",
                   (unsigned long long)plan->qmin,
                   (unsigned long long)plan->qmax,
                   (double)plan->qmax / (double)plan->qmin,
                   auto_src_name(plan->src_qmin));
        } else {
            printf("    band:        qmin=%llu (proj qmax ~%.1fM, span %.2fx)   [%s]\n",
                   (unsigned long long)plan->qmin,
                   (double)plan->proj_qmax / 1e6,
                   plan->proj_span,
                   auto_src_name(plan->src_qmin));
        }
    }
    if (plan->target_rels) {
        printf("    target-rels: %llu (~%.1fM unique @ ~%.0f%% uniq)   [%s]\n",
               (unsigned long long)plan->target_rels,
               plan->est_unique_rels / 1e6,
               100.0 * plan->est_uniq_frac,
               auto_src_name(plan->src_target_rels));
    }
    if (plan->calibrated && plan->proj_seconds > 0.0) {
        format_duration(plan->proj_seconds, dur, sizeof(dur));
        printf("    projected:   ~%s on %s (%s VRAM %.2f GB; calibrated in %.1f s)\n",
               dur,
               (gpu && gpu->name[0]) ? gpu->name : "GPU",
               plan->vram_measured ? "measured" : "est.",
               plan->est_vram_gb, plan->cal_wall_s);
    } else if (plan->calibrated) {
        printf("    vram (%s):  %.2f GB on %s (calibrated in %.1f s; no target-rels to project)\n",
               plan->vram_measured ? "meas." : "est.",
               plan->est_vram_gb,
               (gpu && gpu->name[0]) ? gpu->name : "GPU",
               plan->cal_wall_s);
    } else if (plan->cal_attempted) {
        printf("    vram est.:   ~%.2f GB (calibration did not complete in %.1f s)\n",
               plan->est_vram_gb, plan->cal_wall_s);
    } else {
        printf("    vram est.:   ~%.2f GB%s\n",
               plan->est_vram_gb,
               (gpu && gpu->available) ? " (uncalibrated --no-probe)" : " (CPU-only dry run)");
    }
    if (plan->note[0])
        printf("    note:        %s\n", plan->note);

    if ((relations && *relations) || (logpath && *logpath) ||
        (resolved_job && *resolved_job) || (msieve_fb && *msieve_fb)) {
        printf("  outputs:\n");
        if (relations && *relations)
            printf("    relations:   %s\n", relations);
        if (logpath && *logpath)
            printf("    runlog:      %s\n", logpath);
        if (resolved_job && *resolved_job)
            printf("    resolved:    %s\n", resolved_job);
        if (msieve_fb && *msieve_fb)
            printf("    msieve fb:   %s\n", msieve_fb);
    }
    if (repro_cmd && *repro_cmd) {
        printf("  reproducible command:\n    %s\n", repro_cmd);
    }
    printf("\n");
}
