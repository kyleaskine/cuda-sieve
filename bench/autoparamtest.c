/* autoparamtest.c -- CPU-only unit tests for autoparam.{h,c}. */
#define _XOPEN_SOURCE 700

#include "autoparam.h"
#include "platform.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

static int nfail = 0;

static void check(int cond, const char *msg)
{
    if (!cond) {
        fprintf(stderr, "FAIL: %s\n", msg);
        nfail++;
    }
}

static int write_text(const char *path, const char *text)
{
    FILE *f = fopen(path, "wb");
    if (!f) return -1;
    if (fputs(text, f) == EOF || fclose(f)) return -1;
    return 0;
}

static void test_dickman(void)
{
    const double r1  = exp(autoparam_dickman_log_rho(1.0));
    const double r2  = exp(autoparam_dickman_log_rho(2.0));
    const double r3  = exp(autoparam_dickman_log_rho(3.0));
    const double r5  = exp(autoparam_dickman_log_rho(5.0));
    const double r10 = exp(autoparam_dickman_log_rho(10.0));
    const double l50 = autoparam_dickman_log_rho(50.0);
    const double l80 = autoparam_dickman_log_rho(80.0);

    check(fabs(r1 - 1.0) < 1e-12, "rho(1) == 1");
    check(fabs(r2 - 0.3068528) < 1e-5, "rho(2) ~= 0.30685");
    check(fabs(r3 - 0.0486084) < 5e-5, "rho(3) ~= 0.04861");
    check(fabs(r5 - 3.547247e-4) / 3.547247e-4 < 5e-3, "rho(5) ~= 3.547e-4");
    check(fabs(r10 - 2.77017e-11) / 2.77017e-11 < 1e-2, "rho(10) ~= 2.77e-11");
    check(isfinite(l50) && l50 < -150.0, "log_rho(50) finite and negative");
    check(isfinite(l80) && l80 < l50, "log_rho(80) strictly below log_rho(50)");
}

static void test_oracle_analysis(void)
{
    static const struct {
        const char *path;
        double want_alpha;
        double want_e;
        double min_d, max_d;
    } cases[] = {
        { "../oracle/c147.job",  -7.728, 1.109e-11, 143.0, 151.0 },
        { "../oracle/c183.poly", -8.659, 7.803e-14, 178.0, 187.0 },
        { "../oracle/c194.job",  -6.528, 1.590e-14, 190.0, 198.0 },
        { "../oracle/AS276.job", -7.883, 1.568e-15, 205.0, 215.0 }
    };
    size_t i;
    for (i = 0; i < sizeof(cases) / sizeof(cases[0]); i++) {
        poly_t P;
        auto_poly_analysis_t a;
        char msg[256];
        if (poly_load(cases[i].path, &P) != 0) {
            snprintf(msg, sizeof(msg), "poly_load(%s)", cases[i].path);
            check(0, msg);
            continue;
        }
        check(autoparam_analyze_poly(&P, &a) == 0, "autoparam_analyze_poly");
        snprintf(msg, sizeof(msg), "%s alpha=%.3f vs %.3f",
                 cases[i].path, a.alpha, cases[i].want_alpha);
        check(fabs(a.alpha - cases[i].want_alpha) < 0.02, msg);
        snprintf(msg, sizeof(msg), "%s E=%.3e vs %.3e",
                 cases[i].path, a.murphy_e_ref, cases[i].want_e);
        check(fabs(a.murphy_e_ref - cases[i].want_e) / cases[i].want_e < 0.05, msg);
        snprintf(msg, sizeof(msg), "%s D_eff=%.1f in [%.0f,%.0f]",
                 cases[i].path, a.d_eff, cases[i].min_d, cases[i].max_d);
        check(a.d_eff >= cases[i].min_d && a.d_eff <= cases[i].max_d, msg);
        check(a.is_snfs == 0, "GNFS oracle classified as GNFS");
    }
}

static void test_snfs_and_precedence(const char *dir)
{
    char p_snfs301[512], p_snfs196[512];
    poly_t P;
    auto_pins_t pins;
    auto_gpu_info_t gpu;
    auto_plan_t plan;

    memset(&gpu, 0, sizeof(gpu));
    gpu.available = 1;
    snprintf(gpu.name, sizeof(gpu.name), "TestGPU");
    gpu.total_vram_gb = 12.0;
    gpu.free_vram_gb = 11.0;

    /* SNFS-301 (rational-heavy, bare poly without bounds): must detect SNFS,
     * pick sq_side=0 (rational), D_eff ~203, lpba > lpbr, 3LP on alg side,
     * capped at 96 on 34-bit lpb. */
    snprintf(p_snfs301, sizeof(p_snfs301), "%s/snfs301.poly", dir);
    check(write_text(p_snfs301,
        /* The REAL SNFS-301 modulus (10^300 + 18*10^150 - 10), not a
         * shortened stand-in: poly_load now checks F(-Y0, Y1) == 0 mod n
         * and the old value did not satisfy it with c6/c3/c0 and Y0. */
        "n: 1000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000017999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999999990\n"
        "skew: 1.4678\n"
        "c6: 1\nc3: 18\nc0: -10\n"
        "Y1: 1\nY0: -100000000000000000000000000000000000000000000000000\n") == 0,
        "write snfs301.poly");
    check(poly_load(p_snfs301, &P) == 0, "load snfs301.poly");
    memset(&pins, 0, sizeof(pins));
    pins.cf_lmax = 4;
    check(autoparam_select(&P, &pins, &gpu, &plan) == 0, "select snfs301");
    check(plan.poly.is_snfs == 1, "snfs301 detected as SNFS");
    check(plan.sq_side == 0, "snfs301 picks rational special-q side (0)");
    check(plan.poly.d_eff >= 198.0 && plan.poly.d_eff <= 210.0, "snfs301 D_eff ~203");
    check(plan.lpba >= 33 && plan.lpba <= 34 && plan.lpbr == plan.lpba,
          "snfs301 slightly one-sided -> equal LPB (33/33)");
    check(plan.mfba > 2 * plan.lpba && plan.mfba <= 96,
          "snfs301 puts 3LP on other side (<=96 bits, 3-limb)");
    check(plan.mfbr <= 2 * plan.lpbr, "snfs301 rational side is 2LP");
    check((uint64_t)plan.rlim * plan.rlim > (1ULL << plan.lpbr), "rlim^2 > 2^lpbr");
    check((uint64_t)plan.alim * plan.alim > (1ULL << plan.lpba), "alim^2 > 2^lpba");
    check(plan.target_rels > 750000000ULL && plan.target_rels < 1500000000ULL,
          "snfs301 target_rels in realistic ~900M range");

    /* SNFS-196 (algebraic-sq abelian SNFS, 185 digits, ~C144 difficulty). */
    snprintf(p_snfs196, sizeof(p_snfs196), "%s/snfs196.poly", dir);
    check(write_text(p_snfs196,
        "n: 23411391441897749953213219000127211405088853486006356535034338287457448243119158140326249486513372514309613152730113581132006281202700284632675711639316394539009550151705518173358050707\n"
        "type: snfs\n"
        "skew: 1.35439\n"
        "c6: 1\nc5: 1\nc4: -5\nc3: -4\nc2: 6\nc1: 3\nc0: -1\n"
        "Y1: -21011750211566701\n"
        "Y0: 441493646953273304233968972023402\n") == 0,
        "write snfs196.poly");
    check(poly_load(p_snfs196, &P) == 0, "load snfs196.poly");
    check(P.type_hint == 1, "type: snfs parsed");
    check(autoparam_select(&P, &pins, &gpu, &plan) == 0, "select snfs196");
    check(plan.poly.is_snfs == 1, "snfs196 is SNFS");
    check(plan.poly.d_eff >= 140.0 && plan.poly.d_eff <= 148.0, "snfs196 D_eff ~144");
    check(plan.poly.free_rel_density > 0.12, "snfs196 detects high abelian free-rel split");
    check(plan.sq_side == 1, "snfs196 picks algebraic special-q side (1)");
    check(plan.lpbr == plan.lpba + 1, "snfs196 puts higher lpb on rational side after /q");
    check(plan.logI == 13 && plan.log_region == 13, "snfs196 logI=13 and region<=logI");

    /* Precedence test on oracle/c194.job (has rlim/alim/lpb/mfb/lss). */
    check(poly_load("../oracle/c194.job", &P) == 0, "load c194.job");
    check(P.has_lss == 1 && P.lss == 0, "c194.job lss: 0 parsed");
    memset(&pins, 0, sizeof(pins));
    pins.cf_lmax = 4;
    check(autoparam_select(&P, &pins, &gpu, &plan) == 0, "select c194 default");
    check(plan.rlim == 160000000u && plan.src_rlim == AUTO_SRC_JOB, "respects job rlim");
    check(plan.alim == 240000000u && plan.src_alim == AUTO_SRC_JOB, "respects job alim");
    check(plan.lpbr == 32u && plan.lpba == 33u && plan.src_lpba == AUTO_SRC_JOB, "respects job lpb");
    check(plan.mfbr == 63u && plan.mfba == 95u && plan.src_mfba == AUTO_SRC_JOB, "respects job mfb");
    check(plan.sq_side == 1 && plan.src_sq_side == AUTO_SRC_JOB, "respects job lss");
    check(plan.src_logI == AUTO_SRC_AUTO && plan.src_qmin == AUTO_SRC_AUTO &&
          plan.src_target_rels == AUTO_SRC_AUTO, "derives missing geometry/qmin/target");

    /* --reselect ignores job-file bounds while respecting CLI pins. */
    pins.reselect = 1;
    pins.lpb_set = 1;
    pins.lpb = 34u;
    pins.cf_lmax = 3; /* narrow build must cap auto mfba at 96 */
    check(autoparam_select(&P, &pins, &gpu, &plan) == 0, "select c194 reselect");
    check(plan.src_rlim == AUTO_SRC_AUTO && plan.src_alim == AUTO_SRC_AUTO,
          "reselect ignores job lims");
    check(plan.lpba == 34u && plan.src_lpba == AUTO_SRC_CLI, "CLI lpb wins over reselect");
    check(plan.mfba <= 96u && plan.src_mfba == AUTO_SRC_AUTO, "CF_LMAX=3 caps auto mfba<=96");

    /* 1-bit wide-rectangle area ladder (I15/J14=2^29, I16/J14=2^30, I16/J15=2^31). */
    {
        int li = 0, reg = 0;
        uint32_t J = 0;
        autoparam_area_to_ij(29, &li, &J, &reg);
        check(li == 15 && J == 16384u && reg == 14 && autoparam_ij_to_area(li, J) == 29,
              "area 29 -> I15/J14");
        autoparam_area_to_ij(30, &li, &J, &reg);
        check(li == 16 && J == 16384u && reg == 14 && autoparam_ij_to_area(li, J) == 30,
              "area 30 -> I16/J14");
        autoparam_area_to_ij(31, &li, &J, &reg);
        check(li == 16 && J == 32768u && reg == 14 && autoparam_ij_to_area(li, J) == 31,
              "area 31 -> I16/J15");
        autoparam_area_to_ij(32, &li, &J, &reg);
        check(li == 17 && J == 32768u && reg == 14 && autoparam_ij_to_area(li, J) == 32,
              "area 32 -> I17/J15");
    }

    /* Empirical relation targets match NFS@Home benchmarks (C183 ~335M, C194 ~670M). */
    {
        uint64_t r183 = 0, r194 = 0, r208 = 0;
        autoparam_estimate_targets(31, 32, 60, 92, 90000000u, 135000000u,
                                   181.9, 0.01, 4.5, &r183, NULL, NULL);
        autoparam_estimate_targets(32, 33, 62, 95, 160000000u, 240000000u,
                                   193.2, 0.01, 5.5, &r194, NULL, NULL);
        autoparam_estimate_targets(33, 34, 64, 96, 200000000u, 300000000u,
                                   209.2, 0.01, 5.8, &r208, NULL, NULL);
        check(r183 >= 300000000ULL && r183 <= 380000000ULL, "c183 31/32 target ~360M");
        check(r194 >= 610000000ULL && r194 <= 750000000ULL, "c194 32/33 target ~715M");
        check(r208 >= 1150000000ULL && r208 <= 1450000000ULL, "AS276 33/34 target ~1.35B");

        /* Equal-unique span scaling: wider span raises raw target by 1/ufrac(span)
         * while keeping the underlying unique-relation need invariant. */
        {
            uint64_t r_nar = 0, r_wid = 0;
            double u_nar = 0.0, u_wid = 0.0, f_nar = 0.0, f_wid = 0.0;
            autoparam_estimate_targets(29, 30, 56, 59, 29000000u, 44000000u,
                                       148.5, 0.01, 2.5, &r_nar, &u_nar, &f_nar);
            autoparam_estimate_targets(29, 30, 56, 59, 29000000u, 44000000u,
                                       148.5, 0.01, 3.5, &r_wid, &u_wid, &f_wid);
            check(fabs(u_nar - u_wid) < 1.0, "unique target invariant to q-span");
            check(f_nar > 0.80 && f_nar < 0.84 && f_wid > 0.74 && f_wid < 0.79,
                  "ufrac matches measured cuda-sieve duplicate curve");
            check(r_wid > r_nar, "wider q-span increases raw target for equal uniques");
        }
    }

    /* Small GPU VRAM budget shrinks auto lims/geometry cleanly. */
    memset(&pins, 0, sizeof(pins));
    pins.reselect = 1;
    pins.cf_lmax = 4;
    gpu.total_vram_gb = 3.5;
    gpu.free_vram_gb = 3.0;
    check(autoparam_select(&P, &pins, &gpu, &plan) == 0, "select c194 small VRAM");
    check(plan.est_vram_gb <= 3.0 || plan.note[0] != '\0', "small VRAM triggers clamping");
}

static void test_window_and_normscan(void)
{
    auto_probe_point_t pts[3] = {
        { 10000000ULL, 40, 6000, 150.0, 12.0 },
        { 25000000ULL, 40, 4400, 110.0, 12.5 },
        { 55000000ULL, 40, 3200,  80.0, 13.0 }
    };
    auto_window_fit_t fit;
    poly_t P;
    auto_normscan_t ns;

    check(autoparam_fit_window(pts, 3, 0, 0, 5000000ULL,
                               29, 30, 56, 59, 36000000u, 54000000u,
                               150.0, 0.01,
                               1, 75000000ULL, 5.8, &fit) == 0,
          "fit_window succeeds");
    check(fit.feasible == 1, "fit_window feasible for 75M target");
    check(fit.qmax > fit.qmin && fit.span <= 5.81, "fit_window honors 5.8x span cap");
    check(fit.est_seconds > 100.0 && fit.est_seconds < 100000.0,
          "fit_window plausible duration");

    /* Huge impossible target must report infeasible rather than lying. */
    check(autoparam_fit_window(pts, 3, 0, 0, 5000000ULL,
                               29, 30, 56, 59, 36000000u, 54000000u,
                               150.0, 0.01,
                               1, 50000000000ULL, 5.8, &fit) == 0,
          "fit_window infeasible call ok");
    check(fit.feasible == 0, "fit_window marks impossible target infeasible");

    /* CR3 #1: pinned_qmin == 0 must not infinite-loop in integrate_window. */
    {
        const double t0 = bench_monotonic_ms();
        check(autoparam_fit_window(pts, 3, 1, 0ULL, 5000000ULL,
                                   29, 30, 56, 59, 36000000u, 54000000u,
                                   150.0, 0.01,
                                   1, 75000000ULL, 5.8, &fit) == 0,
              "fit_window pinned_qmin=0 returns cleanly");
        check(fit.qmin >= 2ULL && (bench_monotonic_ms() - t0) < 5000.0,
              "fit_window pinned_qmin=0 floors qmin >= 2 without hanging");
    }

    /* In-process normscan on c147.job: OK at 384 bits, overflow at 128 bits. */
    check(poly_load("../oracle/c147.job", &P) == 0, "load c147 for normscan");
    check(autoparam_normscan(&P, 1, 14, 8192, 10000000ULL, 40000000ULL,
                             384, 500L, &ns) == 0, "normscan 384");
    check(ns.surveyed == 1 && ns.verdict == 0 && ns.proj_max_bits > 150.0 &&
          ns.proj_max_bits < 300.0, "c147 passes 384-bit normscan");
    check(autoparam_normscan(&P, 1, 14, 8192, 10000000ULL, 40000000ULL,
                             128, 500L, &ns) == 0, "normscan 128");
    check(ns.surveyed == 1 && ns.verdict == 2, "c147 overflows 128-bit limit");
}

static void test_helpers_and_roundtrips(const char *dir)
{
    char stem[256], powbuf[32];
    char job_path[512], fb_path[512], rel_path[512];
    poly_t P, P2;
    auto_pins_t pins, pins2;
    auto_gpu_info_t gpu;
    auto_plan_t plan, loaded;
    int matched = 0;

    check(autoparam_derive_stem("a/b.v2/job.poly", stem, sizeof(stem)) == 0 &&
          strcmp(stem, "a/b.v2/job") == 0, "derive_stem keeps dir dots");
    check(autoparam_derive_stem("a\\b.v2\\job.job", stem, sizeof(stem)) == 0 &&
          strcmp(stem, "a\\b.v2\\job") == 0, "derive_stem handles backslash");
    check(autoparam_derive_stem("dir/noext", stem, sizeof(stem)) == 0 &&
          strcmp(stem, "dir/noext") == 0, "derive_stem handles no extension");
    check(autoparam_derive_stem(".hidden", stem, sizeof(stem)) == 0 &&
          strcmp(stem, ".hidden") == 0, "derive_stem keeps leading dot");

    autoparam_format_pow2_decimal(0u, powbuf, sizeof(powbuf));
    check(strcmp(powbuf, "1") == 0, "2^0 == 1");
    autoparam_format_pow2_decimal(30u, powbuf, sizeof(powbuf));
    check(strcmp(powbuf, "1073741824") == 0, "2^30 exact");
    autoparam_format_pow2_decimal(64u, powbuf, sizeof(powbuf));
    check(strcmp(powbuf, "18446744073709551616") == 0, "2^64 exact decimal");

    check(poly_load("../oracle/c147.job", &P) == 0, "load c147 for writers");
    memset(&pins, 0, sizeof(pins));
    pins.cf_lmax = 4;
    memset(&gpu, 0, sizeof(gpu));
    check(autoparam_select(&P, &pins, &gpu, &plan) == 0, "select c147");

    snprintf(job_path, sizeof(job_path), "%s/resolved.auto.job", dir);
    snprintf(fb_path, sizeof(fb_path), "%s/resolved.msieve.fb", dir);
    snprintf(rel_path, sizeof(rel_path), "%s/out.dat", dir);

    check(autoparam_write_resolved_job(job_path, &P, &plan, "../oracle/c147.job",
                                       "./bench --pipeline ...") == 0,
          "write resolved .auto.job");
    check(poly_load(job_path, &P2) == 0, "round-trip reload .auto.job via poly_load");
    check(strcmp(P2.ns, P.ns) == 0 && P2.rlim == plan.rlim && P2.alim == plan.alim &&
          P2.lpbr == plan.lpbr && P2.lpba == plan.lpba &&
          P2.mfbr == plan.mfbr && P2.mfba == plan.mfba &&
          P2.has_lss == 1 && P2.lss == (plan.sq_side ? 0 : 1),
          "reloaded .auto.job matches plan exactly");

    check(autoparam_write_msieve_fb(fb_path, &P, &plan) == 0, "write .msieve.fb");
    {
        FILE *f = fopen(fb_path, "rb");
        char buf[4096];
        size_t n = f ? fread(buf, 1, sizeof(buf) - 1, f) : 0;
        buf[n] = '\0';
        if (f) fclose(f);
        check(strstr(buf, "N 610894373089") != NULL &&
              strstr(buf, "SRLPMAX 536870912\n") != NULL &&
              strstr(buf, "SALPMAX 1073741824\n") != NULL &&
              strstr(buf, "FRMAX 16700000\n") != NULL &&
              strstr(buf, "FAMAX 33500000\n") != NULL,
              "msieve.fb contains exact N, FRMAX, FAMAX, SRLPMAX, SALPMAX");
    }

    /* A negative leading algebraic coefficient is written as -F: msieve's
     * -nc3 refuses the negative sign and exits 0, so the job would sieve to
     * completion and then find no factor. Every A line flips, R0/R1 do not,
     * an absent coefficient stays "0", and coefficients past 64 bits survive
     * because the negation is done on the decimal string. */
    {
        poly_t PN = P;
        FILE *f;
        char buf[4096], a_lead[32];
        size_t n;
        int i, flipped = 1;
        char orig[BENCH_NCOEFF][BN_DEC_MAX];

        for (i = 0; i <= PN.deg; i++)
            snprintf(orig[i], sizeof(orig[i]), "%s",
                     PN.cs[i][0] ? PN.cs[i] : "0");

        /* Flip the sign of every coefficient, so the leading one is negative
         * (c147's is positive) and the writer must flip them all back. */
        for (i = 0; i <= PN.deg; i++) {
            size_t len = strlen(orig[i]);
            if (orig[i][0] == '-') {
                memmove(PN.cs[i], orig[i] + 1, len);      /* includes the NUL */
            } else if (strcmp(orig[i], "0") != 0 &&
                       len + 2 <= sizeof(PN.cs[i])) {
                memmove(PN.cs[i] + 1, orig[i], len + 1);
                PN.cs[i][0] = '-';
            }
        }
        check(PN.cs[PN.deg][0] == '-', "test poly has a negative leading coeff");
        check(autoparam_write_msieve_fb(fb_path, &PN, &plan) == 0,
              "write .msieve.fb with a negative leading coefficient");
        f = fopen(fb_path, "rb");
        /* Without this, an fopen failure leaves buf empty and the
         * "leading A coefficient written positive" strstr below passes
         * vacuously against a file that was never read. */
        check(f != NULL, "reopen the negated .msieve.fb");
        n = f ? fread(buf, 1, sizeof(buf) - 1, f) : 0;
        buf[n] = '\0';
        if (f) fclose(f);
        for (i = 0; i <= PN.deg; i++) {
            char want[BN_DEC_MAX + 32];
            int wn = snprintf(want, sizeof(want), "A%d %s\n", i, orig[i]);
            if (wn < 0 || (size_t)wn >= sizeof(want) || !strstr(buf, want))
                flipped = 0;
        }
        check(flipped, "every A line is negated back to the original signs");
        snprintf(a_lead, sizeof(a_lead), "A%d -", PN.deg);
        check(strstr(buf, a_lead) == NULL,
              "leading A coefficient written positive");
        check(strstr(buf, "A2 0\n") != NULL || PN.deg < 2 || orig[2][0] != '0',
              "an absent coefficient stays 0 under negation");
        {
            char r0[BN_DEC_MAX + 32], r1[BN_DEC_MAX + 32];
            snprintf(r0, sizeof(r0), "R0 %s\n", P.y0s);
            snprintf(r1, sizeof(r1), "R1 %s\n", P.y1s);
            check(strstr(buf, r0) != NULL && strstr(buf, r1) != NULL,
                  "R0/R1 are untouched by the negation");
        }

        /* A LEADING '+' REACHES THE WRITER VERBATIM. poly.c's
         * parse_exact_integer accepts one (`if (s[i] == '+' || s[i] == '-')
         * i++;`) and copies the whole token, sign and all, into cs[], so a job
         * may legitimately carry "c0: +10". Negating that by prepending a '-'
         * emitted "A0 -+10", which msieve cannot read -- and the write still
         * returned 0, so the broken .fb went out with no warning at all. */
        {
            poly_t PX = P;
            FILE *g;
            char pbuf[8192];
            size_t pn;
            snprintf(PX.cs[PX.deg], sizeof(PX.cs[PX.deg]), "-1");
            snprintf(PX.cs[0], sizeof(PX.cs[0]), "+10");
            check(autoparam_write_msieve_fb(fb_path, &PX, &plan) == 0,
                  "msieve.fb is written for a '+'-signed coefficient");
            g = fopen(fb_path, "rb");
            check(g != NULL, "reopen the '+'-signed .msieve.fb");
            pn = g ? fread(pbuf, 1, sizeof(pbuf) - 1, g) : 0;
            pbuf[pn] = '\0';
            if (g) fclose(g);
            check(strstr(pbuf, "-+") == NULL,
                  "no '-+' is ever emitted into msieve.fb");
            check(strstr(pbuf, "A0 -10\n") != NULL,
                  "a '+'-signed coefficient negates to a plain '-'");
            {
                char lead[32];
                snprintf(lead, sizeof(lead), "A%d 1\n", PX.deg);
                check(strstr(pbuf, lead) != NULL,
                      "the negative leading coefficient still flips positive");
            }
        }

        /* THE LONGEST COEFFICIENT cs[] CAN HOLD, negated. cs[i] carries up to
         * BN_DEC_MAX - 1 characters, and putting a '-' in front of a positive
         * one of that length needs BN_DEC_MAX + 1 bytes. A negbuf one byte
         * short made neg_dec return NULL, which fails the WHOLE msieve.fb
         * write -- --auto then sieved to completion and left no .fb behind,
         * with a single stderr warning as the only trace. */
        {
            poly_t PY = P;
            char longc[BN_DEC_MAX], wantln[BN_DEC_MAX + 8];
            FILE *g;
            char pbuf[8192];
            size_t pn;
            memset(longc, '7', sizeof(longc) - 1);
            longc[0] = '1';
            longc[sizeof(longc) - 1] = '\0';     /* BN_DEC_MAX - 1 digits */
            snprintf(PY.cs[PY.deg], sizeof(PY.cs[PY.deg]), "-1");
            snprintf(PY.cs[0], sizeof(PY.cs[0]), "%s", longc);
            check(PY.deg > 0 && strlen(PY.cs[0]) == BN_DEC_MAX - 1,
                  "the fixture really is a maximal-length coefficient");
            check(autoparam_write_msieve_fb(fb_path, &PY, &plan) == 0,
                  "msieve.fb is still written for a maximal-length coefficient");
            g = fopen(fb_path, "rb");
            check(g != NULL, "reopen the maximal-length .msieve.fb");
            pn = g ? fread(pbuf, 1, sizeof(pbuf) - 1, g) : 0;
            pbuf[pn] = '\0';
            if (g) fclose(g);
            snprintf(wantln, sizeof(wantln), "A0 -%s\n", longc);
            check(strstr(pbuf, wantln) != NULL,
                  "a maximal-length coefficient is negated in full");
        }
    }

    /* Sidecar write, read+match, mismatch on pin change, remove. */
    check(autoparam_sidecar_write(rel_path, &P, &pins, &plan) == 0, "sidecar write");
    check(autoparam_sidecar_read(rel_path, &P, &pins, &loaded, &matched) == 0 &&
          matched == 1 && loaded.logI == plan.logI && loaded.qmin == plan.qmin &&
          loaded.target_rels == plan.target_rels && loaded.alim == plan.alim,
          "sidecar read matches and restores fields");
    pins2 = pins;
    pins2.logI_set = 1; pins2.logI = 15;
    check(autoparam_sidecar_read(rel_path, &P, &pins2, &loaded, &matched) == 0 &&
          matched == 0, "sidecar detects changed CLI override");
    /* CR3 #3: sidecar fingerprint tracks CF_LMAX. */
    pins2 = pins;
    pins2.cf_lmax = 3;
    check(autoparam_sidecar_read(rel_path, &P, &pins2, &loaded, &matched) == 0 &&
          matched == 0, "sidecar detects changed cf_lmax");
    autoparam_sidecar_remove(rel_path);
    check(autoparam_sidecar_read(rel_path, &P, &pins, &loaded, &matched) == -1,
          "sidecar removed cleanly");

    /* CR #12: sidecar validation rejects out-of-range sq_side, logI, J, region. */
    {
        char sc_path[512];
        static const char *const bad_overrides[] = {
            "sq_side = 9\n",
            "sq_side = -1\n",
            "logI = 99\n",
            "J = 0\n",
            "log_region = 99\n",
            "log_region = 18\n",
            "lpba = 0\n",
            "mfba = 200\n",
            "rlim = 0\n",
            "sq_side = abc\n"
        };
        size_t bi;
        check(autoparam_sidecar_path(rel_path, sc_path, sizeof(sc_path)) == 0,
              "sidecar path ok");
        for (bi = 0; bi < sizeof(bad_overrides) / sizeof(bad_overrides[0]); bi++) {
            FILE *sf;
            check(autoparam_sidecar_write(rel_path, &P, &pins, &plan) == 0,
                  "write valid sidecar before corrupting");
            sf = fopen(sc_path, "ab");
            check(sf != NULL, "open sidecar for corruption");
            if (sf) {
                fputs(bad_overrides[bi], sf);
                fclose(sf);
            }
            check(autoparam_sidecar_read(rel_path, &P, &pins, &loaded, &matched) == -2,
                  "sidecar rejects malformed/out-of-range field");
        }
        autoparam_sidecar_remove(rel_path);
    }

    /* CR #13: resolved .auto.job does NOT promote heuristic is_snfs into type:. */
    {
        char snfs_nohint[512], out_nohint[512], out_hint[512];
        poly_t Ps, Ps_out;
        auto_plan_t sp;
        FILE *f;
        snprintf(snfs_nohint, sizeof(snfs_nohint), "%s/snfs_nohint.poly", dir);
        snprintf(out_nohint, sizeof(out_nohint), "%s/snfs_nohint.auto.job", dir);
        snprintf(out_hint, sizeof(out_hint), "%s/snfs_hint.auto.job", dir);
        f = fopen(snfs_nohint, "wb");
        check(f != NULL, "create heuristic SNFS poly without type:");
        if (f) {
            fputs("skew: 1.0\nY0: -10000000000000000000000000000000\nY1: 1\n"
                  "c0: -1\nc1: 0\nc2: 0\nc3: 0\nc4: 0\nc5: 1\n", f);
            fclose(f);
        }
        check(poly_load(snfs_nohint, &Ps) == 0 && Ps.type_hint == 0,
              "load heuristic SNFS without type_hint");
        check(autoparam_select(&Ps, &pins, &gpu, &sp) == 0 && sp.poly.is_snfs == 1,
              "heuristic classifies as SNFS");
        check(autoparam_write_resolved_job(out_nohint, &Ps, &sp, snfs_nohint, NULL) == 0,
              "write resolved job without type_hint");
        check(poly_load(out_nohint, &Ps_out) == 0 && Ps_out.type_hint == 0,
              "round-trip resolved job keeps type_hint == 0 (no promoted type:)");

        Ps.type_hint = 1;
        check(autoparam_write_resolved_job(out_hint, &Ps, &sp, snfs_nohint, NULL) == 0,
              "write resolved job with explicit type_hint");
        check(poly_load(out_hint, &Ps_out) == 0 && Ps_out.type_hint == 1,
              "round-trip resolved job preserves explicit type: snfs");
    }

    /* CR #14: autoparam_format_repro_cmd forwards explicit run-affecting flags. */
    {
        auto_repro_extras_t ex;
        char cmd[2048];
        memset(&ex, 0, sizeof(ex));
        ex.maxbits_set = 1; ex.maxbits = 12;
        ex.bkthresh_set = 1; ex.bkthresh = 65536u;
        ex.fbbound_set = 1; ex.fbbound = 20000000u;
        ex.slab_j = 4096u;
        ex.nq_max = 50u;
        ex.no_tuned = 1;
        ex.cof_ecm = COF_METHOD_RHO;
        ex.ecm_b1_set[1] = 1; ex.ecm_b1[1] = 280u;
        autoparam_format_repro_cmd("./bench", "../oracle/c147.job", &plan,
                                   rel_path, NULL, NULL, 0, &ex,
                                   cmd, sizeof(cmd));
        check(strstr(cmd, "--maxbits 12") != NULL &&
              strstr(cmd, "--bkthresh 65536") != NULL &&
              strstr(cmd, "--fbbound 20000000") != NULL &&
              strstr(cmd, "--slab-j 4096") != NULL &&
              strstr(cmd, "--nq 50") != NULL &&
              strstr(cmd, "--no-tuned") != NULL &&
              strstr(cmd, "--cof-rho") != NULL &&
              strstr(cmd, "--ecm-b1-1 280") != NULL &&
              strstr(cmd, "--device 0") != NULL,
              "repro cmd includes all explicitly forwarded flags");
    }

    /* CR3 #2: degenerate poly f(x)=x^6 must not stall autoparam_analyze_poly. */
    {
        char degen_path[512];
        poly_t Pd;
        auto_poly_analysis_t ad;
        double t0;
        snprintf(degen_path, sizeof(degen_path), "%s/degen_x6.poly", dir);
        check(write_text(degen_path,
            "skew: 1.0\n"
            "c6: 1\nc5: 0\nc4: 0\nc3: 0\nc2: 0\nc1: 0\nc0: 0\n"
            "Y1: 1\nY0: -1000000000000\n") == 0,
            "write degen_x6.poly");
        check(poly_load(degen_path, &Pd) == 0, "load degen_x6.poly");
        t0 = bench_monotonic_ms();
        check(autoparam_analyze_poly(&Pd, &ad) == 0, "analyze degen_x6");
        check((bench_monotonic_ms() - t0) < 2000.0 &&
              isfinite(ad.alpha) && isfinite(ad.d_eff),
              "degen_x6 finishes fast with finite alpha and d_eff");
    }

    /* CR3 #4: autoparam_write_resolved_job handles >8192-byte payloads cleanly. */
    {
        char big_job[512];
        char big_src[2000];
        char big_cmd[7000];
        poly_t Pbig;
        FILE *f;
        long sz = 0;
        snprintf(big_job, sizeof(big_job), "%s/big.auto.job", dir);
        memset(big_src, 'a', sizeof(big_src) - 1);
        big_src[sizeof(big_src) - 1] = '\0';
        memset(big_cmd, 'x', sizeof(big_cmd) - 1);
        big_cmd[sizeof(big_cmd) - 1] = '\0';
        check(autoparam_write_resolved_job(big_job, &P, &plan, big_src, big_cmd) == 0,
              "write >8KB resolved job succeeds");
        f = fopen(big_job, "rb");
        if (f) {
            fseek(f, 0, SEEK_END);
            sz = ftell(f);
            fclose(f);
        }
        check(sz > 9000L, "resolved job file > 9000 bytes written completely");
        check(poly_load(big_job, &Pbig) == 0 && Pbig.alim == plan.alim &&
              Pbig.rlim == plan.rlim, "reloaded >8KB resolved job valid");
    }

    /* CR3 #5: cat_quoted / repro cmd never leaves an unbalanced single quote. */
    {
        static const size_t caps[] = { 32, 48, 60, 72, 84, 96, 120, 160 };
        size_t ci;
        for (ci = 0; ci < sizeof(caps) / sizeof(caps[0]); ci++) {
            char small[256];
            size_t j, sq = 0;
            autoparam_format_repro_cmd("dir one/bench bin",
                                       "path with spaces/my job file.poly",
                                       &plan,
                                       "out dir/rels with spaces.dat",
                                       "log dir/my run.log",
                                       NULL, 0, NULL,
                                       small, caps[ci]);
            for (j = 0; small[j]; j++)
                if (small[j] == '\'') sq++;
            check((sq % 2u) == 0u,
                  "truncated repro cmd has balanced single quotes");
            check(strstr(small, "# [truncated]") != NULL,
                  "truncated repro cmd includes truncation marker");
        }
    }
}

int main(void)
{
    char dir[] = "/tmp/cuda-sieve-autoparamtest.XXXXXX";
    if (!mkdtemp(dir)) { perror("mkdtemp"); return 1; }

    test_dickman();
    test_oracle_analysis();
    test_snfs_and_precedence(dir);
    test_window_and_normscan();
    test_helpers_and_roundtrips(dir);

    /* Best-effort cleanup of temp directory. */
    {
        char cmd[600];
        int ignore;
        snprintf(cmd, sizeof(cmd), "rm -rf '%s'", dir);
        ignore = system(cmd);
        (void)ignore;
    }

    if (nfail) {
        fprintf(stderr, "autoparamtest: %d check(s) FAILED\n", nfail);
        return 1;
    }
    printf("autoparamtest: ALL PASSED\n");
    return 0;
}
