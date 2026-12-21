/* autoparam.h -- automatic parameter selection, calibration window solver,
 * exact-norm check, resume sidecar, and resolved .job / msieve.fb writers.
 *
 * Pure ISO C11 (no CUDA headers) so it builds cleanly on Linux/GCC and
 * Windows/MSVC and can be unit-tested without a GPU.
 */
#ifndef BENCH_AUTOPARAM_H
#define BENCH_AUTOPARAM_H

#include "bench.h"
#include "platform.h"
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef enum {
    AUTO_SRC_AUTO = 0,       /* derived analytically from polynomial         */
    AUTO_SRC_JOB,            /* kept from the input .job file                */
    AUTO_SRC_CLI,            /* explicitly pinned on the command line        */
    AUTO_SRC_CALIBRATED      /* refined by live GPU calibration probes       */
} auto_src_t;

const char *auto_src_name(auto_src_t src);

/* Caller-supplied pins and build capabilities fed into autoparam_select(). */
typedef struct {
    int      reselect;       /* --reselect: ignore job-file bounds/lss       */
    int      cf_lmax;        /* build cofactor limb cap (3 -> mfb<=96, 4->127) */

    int      sq_side_set;    int      sq_side;
    int      rlim_set;       uint32_t rlim;
    int      alim_set;       uint32_t alim;
    int      lpb0_set;       uint32_t lpb0;
    int      lpb_set;        uint32_t lpb;
    int      mfb0_set;       uint32_t mfb0;
    int      mfb_set;        uint32_t mfb;
    int      logI_set;       int      logI;
    int      J_set;          uint32_t J;
    int      region_set;     int      log_region;
    int      qrange_set;     uint64_t qmin, qmax;
    int      target_rels_set;uint64_t target_rels;
    int      nq_set;         uint32_t nq_max;
    int      qlist_set;
} auto_pins_t;

/* GPU capacity summary (available == 0 for CPU-only --plan-only --no-probe). */
typedef struct {
    int    available;
    char   name[128];
    double total_vram_gb;
    double free_vram_gb;
} auto_gpu_info_t;

/* Intrinsic polynomial analysis: unified across GNFS and SNFS via Murphy-E. */
typedef struct {
    int    deg;              /* algebraic polynomial degree                  */
    int    is_snfs;          /* 1 = SNFS, 0 = GNFS                           */
    int    n_digits;         /* decimal digits of n: (0 if absent)           */
    double alpha;            /* Kleinjung/Murphy root property (p <= 2000)   */
    double free_rel_density; /* fraction of primes p<=2000 splitting fully   */
    double murphy_e_ref;     /* fixed-box Murphy-E (Bf=1e7, Bg=5e6, A=1e16)  */
    double log10_e_ref;      /* log10(E_ref), finite even for huge polys     */
    double d_eff;            /* GNFS-equivalent difficulty in digits         */
    double alg_norm_r1;      /* mean log2|F(sqrt(s) cos t, sin t / sqrt(s))| */
    double rat_norm_r1;      /* mean log2|G(sqrt(s) cos t, sin t / sqrt(s))| */
    double max_coeff_bits;   /* log2(max |c_k|)                              */
} auto_poly_analysis_t;

/* Fast in-process exact-norm width check (same Gumbel-tail math as normscan). */
typedef struct {
    int    surveyed;         /* 1 if enough samples were drawn               */
    int    verdict;          /* 0 = ok, 2 = will overflow, 3 = thin margin   */
    long   samples;
    double sample_max_bits;
    double proj_max_bits;
    double tail_beta;
    double margin_bits;
    int    limit_bits;
} auto_normscan_t;

/* One measured calibration point from a short GPU probe. */
typedef struct {
    uint64_t q;
    uint64_t nq_done;
    uint64_t nrel;
    double   rel_per_pair;
    double   ms_per_pair;
} auto_probe_point_t;

/* Result of integrating a measured yield/time curve over q-windows. */
typedef struct {
    int      feasible;       /* 1 if a window inside max_span reaches target */
    int      pinned;         /* 0 = interior, 1 = lo edge, 2 = hi edge       */
    uint64_t qmin;
    uint64_t qmax;
    double   span;           /* qmax / qmin                                  */
    double   est_seconds;    /* GPU wall seconds across [qmin, qmax]         */
    double   est_rels;       /* projected raw relations across [qmin, qmax]  */
    uint64_t target_rels;    /* raw target consistent with span              */
    double   est_unique_rels;
    double   est_uniq_frac;
} auto_window_fit_t;

/* Complete resolved sieve plan produced by autoparam_select() and optionally
 * refined by live GPU calibration. */
typedef struct {
    auto_poly_analysis_t poly;

    int      sq_side;
    uint32_t rlim, alim;
    uint32_t lpbr, lpba;
    uint32_t mfbr, mfba;
    int      logI;
    uint32_t J;
    int      log_region;
    uint64_t qmin, qmax;
    uint64_t target_rels;

    auto_src_t src_sq_side;
    auto_src_t src_rlim, src_alim;
    auto_src_t src_lpbr, src_lpba;
    auto_src_t src_mfbr, src_mfba;
    auto_src_t src_logI, src_J, src_region;
    auto_src_t src_qmin, src_target_rels;

    double   alg_eff_bits;   /* effective algebraic norm bits before /q      */
    double   rat_eff_bits;   /* effective rational norm bits before /q       */
    double   rem_alg_bits;   /* effective algebraic norm bits after /q       */
    double   rem_rat_bits;   /* effective rational norm bits after /q        */
    double   est_vram_gb;    /* analytical estimate or measured steady VRAM  */
    int      vram_measured;  /* 1 if est_vram_gb came from GPU probe         */
    double   est_unique_rels;
    double   est_uniq_frac;

    int      calibrated;     /* 1 if live GPU calibration produced a plan    */
    int      cal_attempted;  /* 1 if live GPU calibration ran (even if failed) */
    double   cal_wall_s;     /* total seconds spent calibrating              */
    uint64_t proj_qmax;      /* projected finishing q                        */
    double   proj_span;      /* projected qmax / qmin                        */
    double   proj_seconds;   /* projected GPU run time (0 if uncalibrated)   */

    auto_normscan_t normscan;
    char     note[256];
} auto_plan_t;

/* Exact natural log of Dickman's rho(u) via strictly positive integral table
 * + de Bruijn asymptotic continuation. Lazily initializes a static table on
 * first call (host-only, single-threaded). */
double autoparam_dickman_log_rho(double u);

/* Intrinsic polynomial analysis: alpha, fixed-box Murphy-E, D_eff, norms. */
int autoparam_analyze_poly(const poly_t *P, auto_poly_analysis_t *out);

/* Map 1-bit area ladder A = log2(I*J) to wide-rectangle geometry (logI, J,
 * log_region): odd A = 2k+1 -> 2:1 (I=2^(k+1), J=2^k), even A = 2k -> 4:1
 * (I=2^(k+1), J=2^(k-1)), matching cuda-sieve's production ladder
 * (I15/J14=2^29, I16/J14=2^30, I16/J15=2^31, I17/J15=2^32, ...). */
void autoparam_area_to_ij(int area_bits, int *logI_out, uint32_t *J_out,
                          int *region_out);
int  autoparam_ij_to_area(int logI, uint32_t J);

/* Analytical VRAM estimate in GB (Finding 64 model + slabbing). */
double autoparam_estimate_vram_gb(int logI, uint32_t J, int log_region,
                                  uint32_t rlim, uint32_t alim, int slabbed);

/* Required raw & unique relations estimate (calibrated against 203 completed
 * NFS@Home jobs + C152/SNFS-196 studies). */
void autoparam_estimate_targets(uint32_t lpbr, uint32_t lpba,
                                uint32_t mfbr, uint32_t mfba,
                                uint32_t rlim, uint32_t alim,
                                double d_eff, double free_rel_density,
                                double span,
                                uint64_t *raw_out, double *uniq_out,
                                double *ufrac_out);

/* Recommended duplicate-balanced max qmax/qmin span (remdups4 data):
 * ~5.8x for GNFS, ~7.0x for SNFS. */
double autoparam_max_span(int is_snfs);

/* Pure analytical selection respecting pins and job-file values. */
int autoparam_select(const poly_t *P, const auto_pins_t *pins,
                     const auto_gpu_info_t *gpu, auto_plan_t *plan);

/* Fit cheapest q-window (or evaluate pinned qmin) from measured probe points. */
int autoparam_fit_window(const auto_probe_point_t *pts, int npts,
                         int qmin_pinned, uint64_t pinned_qmin,
                         uint64_t q_floor,
                         uint32_t lpbr, uint32_t lpba,
                         uint32_t mfbr, uint32_t mfba,
                         uint32_t rlim, uint32_t alim,
                         double d_eff, double free_rel_density,
                         int target_pinned, uint64_t pinned_target,
                         double max_span, auto_window_fit_t *out);

/* Fast in-process exact-norm width check (CPU only, ~10-20 ms for 2000 q). */
int autoparam_normscan(const poly_t *P, int sq_side, int logI, uint32_t J,
                       uint64_t qmin, uint64_t qmax, int limit_bits,
                       long samples, auto_normscan_t *out);

/* Path & output helpers. */
int  autoparam_derive_stem(const char *path, char *out, size_t cap);
void autoparam_format_pow2_decimal(unsigned exp, char *out, size_t cap);

int  autoparam_write_resolved_job(const char *path, const poly_t *P,
                                  const auto_plan_t *plan,
                                  const char *src_poly_path,
                                  const char *repro_cmd);
int  autoparam_write_msieve_fb(const char *path, const poly_t *P,
                               const auto_plan_t *plan);

/* Durable sidecar (<relations>.part.auto) for deterministic --auto resume. */
void autoparam_plan_fingerprints(const poly_t *P, const auto_pins_t *pins,
                                 char poly_fp[17], char cli_fp[17]);
int  autoparam_sidecar_path(const char *relations, char *out, size_t cap);
int  autoparam_sidecar_write(const char *relations, const poly_t *P,
                             const auto_pins_t *pins, const auto_plan_t *plan);
/* Returns 0 on load (sets *matched=1 if fingerprints match, 0 if mismatch),
 * -1 if absent, -2 if malformed/unreadable. */
int  autoparam_sidecar_read(const char *relations, const poly_t *P,
                            const auto_pins_t *pins, auto_plan_t *plan,
                            int *matched);
void autoparam_sidecar_remove(const char *relations);

/* Optional explicitly-set run-affecting CLI flags forwarded into
 * autoparam_format_repro_cmd() so the printed command matches the run. */
typedef struct {
    const char *qlist;
    uint32_t    nq_max;
    int         maxbits_set;     int      maxbits;
    int         bkthresh_set;    uint32_t bkthresh;
    int         fbbound_set;     uint32_t fbbound;
    uint32_t    slab_j;
    const char *tuned_path;
    int         no_tuned;
    int         cof_ecm;         /* COF_METHOD_AUTO / RHO / ECM */
    int         cof_rounds_set;  int      cof_rounds;
    int         cof_budget_set;  uint32_t cof_budget;
    uint32_t    cof_chunk;
    int         cof_limbs0;
    int         cof_limbs;
    int         ecm_b1_set[2];   uint32_t ecm_b1[2];
    int         ecm_b2_set[2];   uint32_t ecm_b2[2];
    int         ecm_curves_set;  uint32_t ecm_curves;
    int         cof_abort_set;   int      cof_abort;
    int         scale_set;       double   scale;
    int         scale0_set;      double   scale0;
    int         allowance_set;   double   allowance;
    int         allowance0_set;  double   allowance0;
    int         lambda0_set;     double   lambda0;
    int         lambda1_set;     double   lambda1;
    int         sieve_skip_set;  int      sieve_skip;
    int         no_smallsieve;
    int         no_td_verify;
    const char *stopfile;
} auto_repro_extras_t;

void autoparam_format_repro_cmd(const char *argv0, const char *polypath,
                                const auto_plan_t *plan,
                                const char *relations, const char *logpath,
                                const char *fb1, int device,
                                const auto_repro_extras_t *extras,
                                char *out, size_t cap);
void autoparam_print_plan(const auto_plan_t *plan, const auto_gpu_info_t *gpu,
                          const char *polypath, const char *relations,
                          const char *logpath, const char *resolved_job,
                          const char *msieve_fb, const char *repro_cmd);

#ifdef __cplusplus
}
#endif
#endif
