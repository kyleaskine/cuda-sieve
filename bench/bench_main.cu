/* CLI for the standalone bucket-fill benchmark. */
#include "bench.h"
#include "platform.h"
#include "ckpt.h"
#include "runlog.h"
#include "watchdog.h"
#include "tuned.h"
#include "autoparam.h"
#include "fillrules.cuh"   /* the L2 fill rules, shared with slabcal and run_pipeline */
/* for BN_LIMBS: single canonical definition shared with kernels & normscan */
#include "bigint.cuh"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <sys/stat.h>
#include <errno.h>
#include <limits.h>
#include <ctype.h>
#include <fcntl.h>
#ifdef _WIN32
#include <io.h>
#else
#include <unistd.h>
#endif

static int parse_u64_arg(const char *flag, const char *arg, uint64_t *out)
{
    if (bench_parse_u64_decimal(arg, out)) {
        fprintf(stderr, "%s: not an unsigned 64-bit decimal integer: %s\n",
                flag, arg ? arg : "(null)");
        return -1;
    }
    return 0;
}

static int parse_u32_range_arg(const char *flag, const char *arg,
                               uint32_t lo, uint32_t hi, uint32_t *out)
{
    uint64_t v;

    if (parse_u64_arg(flag, arg, &v)) return -1;
    if (v < lo || v > hi) {
        fprintf(stderr, "%s: must be in [%u,%u], got %llu\n",
                flag, lo, hi, (unsigned long long)v);
        return -1;
    }
    *out = (uint32_t)v;
    return 0;
}

static int parse_int_range_arg(const char *flag, const char *arg,
                               int lo, int hi, int *out)
{
    char *end = NULL;
    long v;

    if (!arg || !*arg) {
        fprintf(stderr, "%s: not an integer: %s\n",
                flag, arg ? arg : "(null)");
        return -1;
    }
    errno = 0;
    v = strtol(arg, &end, 10);
    if (errno == ERANGE || end == arg || *end) {
        fprintf(stderr, "%s: not an integer: %s\n", flag, arg);
        return -1;
    }
    if (v < lo || v > hi) {
        fprintf(stderr, "%s: must be in [%d,%d], got %ld\n",
                flag, lo, hi, v);
        return -1;
    }
    *out = (int)v;
    return 0;
}

static int parse_finite_double_arg(const char *flag, const char *arg,
                                   double *out)
{
    if (bench_parse_finite_double(arg, out)) {
        fprintf(stderr, "%s: not a finite decimal number: %s\n",
                flag, arg ? arg : "(null)");
        return -1;
    }
    return 0;
}

static int parse_positive_double_arg(const char *flag, const char *arg,
                                     double *out)
{
    double v;
    if (parse_finite_double_arg(flag, arg, &v)) return -1;
    if (v <= 0.0) {
        fprintf(stderr, "%s: must be positive, got %.17g\n", flag, v);
        return -1;
    }
    *out = v;
    return 0;
}

static int parse_nonnegative_double_arg(const char *flag, const char *arg,
                                        double *out)
{
    double v;
    if (parse_finite_double_arg(flag, arg, &v)) return -1;
    if (v < 0.0) {
        fprintf(stderr, "%s: must be nonnegative, got %.17g\n", flag, v);
        return -1;
    }
    *out = v;
    return 0;
}

static void usage(void)
{
    printf(
"usage: bench [options]\n"
"\n"
"RUNNING A JOB\n"
"  Fire-and-forget automatic mode derives any missing bounds, special-q side,\n"
"  geometry, starting q, target relation count, and default output paths from\n"
"  a .job or .poly file, calibrates briefly on the GPU, and sieves to target:\n"
"\n"
"    bench --auto JOB.job\n"
"\n"
"  --auto [PATH]    automatic parameter selection + --pipeline --cofactor.\n"
"                   Respects explicit CLI flags and job-file fields by default\n"
"                   (CLI > job file > auto-derived); saves a resume sidecar\n"
"                   and emits a resolved .auto.job + .msieve.fb for handoff\n"
"  --plan-only      (--dry-run) print selected parameters, projections, and\n"
"                   reproducible command, then exit without sieving\n"
"  --no-probe       (--no-calibrate) skip live GPU calibration; use pure\n"
"                   analytical selection (lets --plan-only run without a GPU)\n"
"  --reselect       ignore rlim/alim/lpb/mfb/lss in the .job file and pick\n"
"                   fresh cuda-sieve bounds from the polynomial\n"
"  --write-job PATH write the resolved .job file to PATH (works with --plan-only)\n"
"  --probe-seconds S  time budget for live GPU calibration in seconds [25]\n"
"\n"
"  A manual run supplies the job, sieve geometry/band, and output. Everything\n"
"  else has a right answer derived from the polynomial or .job file and is printed:\n"
"\n"
"    bench --pipeline --cofactor --poly JOB.job \\\n"
"          --logI 14 --qrange 15000000: --target-rels 65000000 \\\n"
"          --relations msieve.dat\n"
"\n"
"  --pipeline       BOTH SIDES in one process: sieve, intersect, TD, classify,\n"
"                   join, and emit relations + cofactorisation candidates.\n"
"                   Runs one fixed configuration; the harness options below\n"
"                   are refused rather than silently ignored\n"
"  --poly PATH      polynomial. A GGNFS .job works directly, and its rlim,\n"
"                   alim, lpbr/lpba, mfbr/mfba and lambdas are USED -- they do\n"
"                   not need repeating below. A CADO .poly carries none of\n"
"                   those, so state them or let them derive\n"
"  --fb1 PATH       native fbgen factor base. Optional: if omitted in pipeline\n"
"                   mode, the complete algebraic FB is generated on the assigned\n"
"                   GPU (including exact CPU Hensel/prime-power branches). To\n"
"                   cache that startup once, use fbgen_gpu --out FILE and pass\n"
"                   the resulting FILE here on later runs\n"
"  --cadofb PATH    legacy alias for --fb1 (CADO files remain compatible)\n"
"  --fb PATH        legacy GGNFS .afb.0 input; sieve/debug only, not relations\n"
"  --logI N         log2 of sieve width I      [15]   (gnfs-lasieve4I14e -> 14)\n"
"  --J N            sieve height J             [2^(logI-1), CADO's convention]\n"
"  --slab-j N       pipeline: force at most N j rows per slab; 0/omitted =\n"
"                   automatic. Auto targets 32768 bucket regions/slab, so BOTH\n"
"                   the cap and the split trigger move with --region: at the\n"
"                   default --region 14 the cap is 2^29 positions and the\n"
"                   trigger 2^30, at --region 12 they are 2^27 and 2^28. An\n"
"                   area below TWICE the target is not split for performance\n"
"                   alone (deliberate hysteresis)\n"
"  --no-slab-calib  pipeline: skip the startup slab measurement and use the\n"
"                   built-in auto target above. Calibration is ON by default:\n"
"                   it times the run's own first special-q at each rung of\n"
"                   the slab ladder and keeps the fastest, because one\n"
"                   constant cannot serve every card. Over twelve GPUs the\n"
"                   built-in target was right on four and cost the other\n"
"                   eight 3%% to 61%% of wall (GTX 1080 Ti 60.7%%, TITAN Xp\n"
"                   46.9%%, Tesla T4 44.6%%), while pinning 4 slabs instead\n"
"                   costs an A100 40%% and a 4090 52%%. Relations are\n"
"                   identical at every rung; this is a speed knob only.\n"
"                   Costs a few special-q at startup. --slab-j forces a plan\n"
"                   and declines calibration outright\n"
"  --qspan          pipeline: report each q's GPU-timeline span, which\n"
"                   splits `unaccounted` into host-with-no-GPU-work-in-\n"
"                   flight and idle between stages (STATUS item 19)\n"
"  --relations F    write complete relations here (GGNFS/msieve format)\n"
"  --cofactor       split the cofactors INLINE, in a cross-q device queue;\n"
"                   --relations then holds every relation, not just TD's\n"
"\n"
"BAND SELECTION\n"
"  --qrange MIN:MAX generate every prime special-q and every affine root of\n"
"                   the selected side's polynomial in that inclusive range.\n"
"                   MIN: generates upward until --target-rels or --nq stops it\n"
"  --sq-side S      which side carries the special-q: 1 = algebraic (GNFS,\n"
"                   the default), 0 = rational. An SNFS job whose algebraic\n"
"                   coefficients are tiny puts the difficulty on the rational\n"
"                   side, and the q and the 3LP mfb go there with it\n"
"  --qlist FILE     band of special-q: `q rho` per line (# comments ok);\n"
"                   q must be prime, rho is reduced mod q, bad lines are fatal\n"
"  --q N / --rho N  a single special-q          [120000011]  (las -v prints rho)\n"
"  --nq N           stop after N special-q from the list or generated range\n"
"  --target-rels N  stop once N relations have been collected. Checked at\n"
"                   flush boundaries, so it overshoots by under a flush.\n"
"                   Pair with --qrange MIN: to sieve upward until satisfied.\n"
"                   Counts relations already on disk when resuming\n"
"\n"
"STOPPING AND RESUMING  (--relations runs only)\n"
"  Relations stage to NAME.part and are renamed to NAME when the band finishes.\n"
"  At most every 30 s, at a point where the file holds a whole number of\n"
"  special-q (under --cofactor, a flush landing on one), the .part is fsynced\n"
"  and NAME.part.ckpt records the next (q, rho), the byte offset and the\n"
"  derived scale. A crash loses the sieving since then: up to ~30 s at c135,\n"
"  a minute or more where a q has several slabs. Rerunning the SAME command\n"
"  resumes there: the .part is truncated to that offset, discarding any torn\n"
"  final line, and sieving continues. An empty .part with no checkpoint is\n"
"  discarded automatically. Under a BOINC client, unusable staging/checkpoint\n"
"  artifacts are discarded and recomputed, up to three times per workunit;\n"
"  standalone runs still refuse nonempty or mismatched/corrupt artifacts.\n"
"  SIGINT or SIGTERM stops cleanly at the next special-q, draining the queue\n"
"  first, so a planned stop loses no work; a second signal exits at once and\n"
"  falls back to the previous checkpoint. A BOINC client quits a GPU task\n"
"  whenever it suspends it, and this build does not intercept that quit, so\n"
"  under BOINC every suspend falls back to the previous checkpoint too.\n"
"  --restart        discard an existing .part and its checkpoint, start over\n"
"  --stop-file P    stop cleanly once path P exists (for unattended runs)\n"
"  --watchdog S     report to stderr when the sieve makes no progress for S\n"
"                   seconds, with the phase, the (q,rho), the slab and the\n"
"                   GPU's utilisation and watts -- the last of which says\n"
"                   whether a kernel is not terminating or the host is stuck.\n"
"                   Off by default: the give-up threshold below has only\n"
"                   been measured on one card and one job, so it is opt-in.\n"
"                   0 disables it.                                    [0]\n"
"  --watchdog-kill S  after S seconds of no progress inside the band, exit 4\n"
"                   rather than stay frozen: a wedged card must not hold the\n"
"                   card, the lease and the output file indefinitely. The\n"
"                   last checkpoint stays valid, so a resume loses at most\n"
"                   the special-q in flight. 0 = report only.       [600]\n"
"  --watchdog-log P  also append those reports to P, for a run whose stderr\n"
"                   is collected somewhere inconvenient\n"
"  --log PATH       append a run log: a header naming the commit, argv, job\n"
"                   fingerprint, card, geometry and FB convention, then a\n"
"                   timestamped record carrying progress alongside\n"
"                   GPU-accounted/wall, GPU utilisation, board watts and host\n"
"                   load -- the four numbers that say whether the progress\n"
"                   ones can be compared to anything (finding 53)\n"
"  --log-every S    seconds between run-log records         [300]\n"
"\n"
"PARAMETERS  (precedence: this flag > .job file > derived from the poly)\n"
"  The byte scale and survivor allowance are ALWAYS derived, as las does, from\n"
"  the largest norm over the sieve rectangle. Stating one overrides it.\n"
"  --rlim N / --alim N  factor base bounds, side 0 / side 1\n"
"  --lpb N / --lpb0 N   large-prime bound in bits  [32 side 1, 31 side 0]\n"
"  --mfb N / --mfb0 N   max cofactor bits          [92 side 1, 60 side 0]\n"
"  --cof-ecm / --cof-rho   force one method on BOTH sides. The default is ECM\n"
"                   on both: since the PTX arithmetic it beats rho 1.2-3.3x at\n"
"                   2LP as well as 2-4x at 3LP (finding 125).\n"
"  --ecm-b1 N / --ecm-b2 N / --ecm-curves N   [derived per side from its own\n"
"                   lpb: B1 100 at lpb <=29, 140 at 30-31, 200 at 32-33, 280\n"
"                   at 34-35, 400 at 36-37, up a sqrt(2) step per 2 bits\n"
"                   beyond (unmeasured) to 1120, one step more for a 3LP side;\n"
"                   B2 = 30*B1; 8 curves]. --ecm-b1/-b2 set both sides,\n"
"                   --ecm-b1-0 / --ecm-b1-1 (and -b2-) one; later flags win\n"
"  --cof-abort N    on a 3LP ECM side, after N rounds rerun only the records\n"
"                   that have split once; 0 = off [2] (finding 126). Refused\n"
"                   where no side is 3LP ECM, as it would do nothing\n"
"  --cof-limbs N / --cof-limbs0 N   cofactor width in 32-bit limbs\n"
"                   [narrowest that mfb needs: 3 up to 96 bits, 4 to 127].\n"
"                   Force it UP to time the same job at both widths; forcing\n"
"                   it below what mfb needs is refused.\n"
"  --allowance B / --allowance0 B   survivor cofactor BITS, overriding the\n"
"                   derived default. The default is mfb + the slack our own\n"
"                   byte-quantised survivor test needs (~1.5 bits), NOT the\n"
"                   .job file's lambda -- that is calibrated to GGNFS's gate\n"
"                   and does not transfer. It is reported, not applied\n"
"  --lambda0/1 L    opt back into CADO's rule: lambda in CADO units, i.e.\n"
"                   multiples of lpb [0 = CADO's automatic 0.3 + mfb/lpb].\n"
"                   Looser than the derived default on every job measured\n"
"  --scale S / --scale0 S   las byte scale per side\n"
"  --fbbound N      truncate FB at this p      [alim]  (GGNFS truncates at q)\n"
"  --bkthresh N     bucket-sieve p >= this     [1<<logI], within [1<<logI, 2^30]\n"
"  --region N       log2 bucket region size    [14]  (16384 16-bit cells, 32 KB)\n"
"  --maxbits N      prime powers below 2^N      [logI]; used by generated FBs,\n"
"                   and should match the maxbits recorded by a cached --fb1 file\n"
"\n"
"COFACTORISATION\n"
"  --cof-rounds N   requeue rounds: ECM runs --ecm-curves fresh curves per\n"
"                   round (on a 3LP side only the first --cof-abort rounds\n"
"                   rerun every record); rho doubles its budget each round\n"
"                   [6 for --cofac; 4 for --pipeline --cofactor]\n"
"  --cof-budget N   rho iterations in the first round (rho sides only)\n"
"                   [4096 for --cofac; 65536 for --pipeline --cofactor]\n"
"  --cof-chunk N    cofactor records per launch; 0 = auto [0], sized from the\n"
"                   device and the measured stage time, never below one record\n"
"                   per thread. Splits a round across several launches so a\n"
"                   slow device cannot exceed its GPU watchdog mid-kernel. A\n"
"                   positive value pins it; any value >= the batch is one\n"
"                   launch. Results are identical whatever it is set to.\n"
"                   Auto-steering is --pipeline only; under --cofac a value\n"
"                   pins the slice and 0 means one launch per round\n"
"  --cof-async / --no-cof-async  --pipeline --cofactor only; run the queue\n"
"                   flush on a host thread so the next special-q sieves\n"
"                   beside it, at the cost of a second set of queue device\n"
"                   buffers (~0.09 GB). Flushes stay serialised, so the\n"
"                   relation file is byte for byte what the inline flush\n"
"                   writes. Falls back to the inline flush when that second\n"
"                   set does not fit; an explicit --cof-async refuses\n"
"                   instead                                             [on]\n"
"  --cof-ecm / --cof-rho / --ecm-* / --cof-abort   as under PARAMETERS above;\n"
"                   the same derivation applies to --cofac\n"
"  --candidates F   write the cofactorisation batch here\n"
"  --cofac FILE     cofactorise a batch written by --candidates and emit the\n"
"                   relations to --relations; needs no sieving\n"
"\n"
"CHECKING\n"
"  --verify-only    the Franke-Kleinjung walk gate only, then exit. Needs no\n"
"                   GPU, no factor base and no polynomial, which is what lets\n"
"                   `make check` run it on a card-less or busy box\n"
"  --check-relations F  verify an emitted relation file: every factor divides,\n"
"                   both norms rebuild to 1, every prime within its lpb\n"
"  --cofgate FILE   gate the cofactors against CADO's own (a b cof0 cof1);\n"
"                   under --pipeline this runs in the first-q validation\n"
"  --no-td-verify   skip dense TD reconstruction (first q in pipeline; TD\n"
"                   harness otherwise). Saves peak memory; incompatible with --cofgate\n"
"  --verbose-q      print a line per special-q instead of a band summary\n"
"  --td-record-scalar\n"
"                   pipeline: record candidate factorisations with one\n"
"                   THREAD per candidate instead of one WARP. The\n"
"                   pre-2026-08-26 path, kept for A/B only -- it is ~5x\n"
"                   slower per launch and emits identical relations\n"
"\n"
"RUNTIME\n"
#ifdef HAVE_BOINC
"  --device N       select CUDA device N, used only when the BOINC client did\n"
"                   not assign one; its assignment wins  [CUDA's default]\n"
#else
"  --device N       select CUDA device N  [CUDA's default device]\n"
#endif
"  --threads N      threads per block, multiple of 32  [256]\n"
"  --blocks N       0 = auto (6 per SM)        [0]\n"
"  --fill-blocks N  fill only; 0 = auto (4608, absolute -- NOT per SM; under\n"
"                   --pipeline at logI " BENCH_STR(TUNED_CARD_FILL_LOGI) " on sm_86 and sm_89, " BENCH_STR(TUNED_CARD_FILL_BLOCKS) ") [0]\n"
"  --fill-streams N fill only; N independent workspaces on N streams, timed\n"
"                   against the same N issued serially and against 1 kernel\n"
"                   at N x the blocks. 0/1 = off [0]. Costs a bucket array\n"
"                   per workspace (item 1)\n"
"  --fill-concurrent  --pipeline only; sieve the two sides of a slab on two\n"
"                   streams instead of back to back. Costs a second bucket\n"
"                   array and is refused if it does not fit [off]\n"
"  --fill-rows N    --pipeline only; fill bucketed q < N*I row by row in\n"
"                   bands rather than one thread per q. 0 = off\n"
"                   [4 at logI <= 15; at logI 16 the card decides, 4 from\n"
"                   " BENCH_STR(FILL_ROWS_I16_MIN_SMS) " SMs and 0 below;\n"
"                   0 above logI 16]\n"
"  --fill-row-bands N  row bands per slab for --fill-rows; 0 = auto  [0]\n"
"  --fill-merge / --no-fill-merge  one slab per q: the row tier and the walk\n"
"                   in one launch, blocks interleaved, for less wall. Takes\n"
"                   --fill-threads as its block; the walk keeps its\n"
"                   --fill-blocks x --fill-threads threads. Output-identical\n"
"                   [on with the row tier, off under --fill-concurrent]\n"
"  --fill-merge-cut N  --fill-merge's row tier, q < N*I, for fill alone;\n"
"                   resieve stays at --fill-rows. 0 = auto          [" BENCH_STR(FILL_MERGE_CUT_DEFAULT) "]\n"
"  --fill-skip57 / --no-fill-skip57  fill also drops positions where 5 or 7\n"
"                   divides both i and j. Needs --sieve-skip 2. Output-identical\n"
"                   [on with several slabs per q, else off]\n"
"  --resieve-rows / --no-resieve-rows  resieve the --fill-rows tier row by\n"
"                   row too         [on at logI <= " BENCH_STR(RESIEVE_ROWS_LOGI_MAX) ", else off]\n"
"  --sym / --no-sym  --pipeline only; when the ALGEBRAIC polynomial is even\n"
"                   (odd coefficients zero) or reciprocal (c_k == c_{d-k}, at\n"
"                   skew 1), one algebraic sieve serves a whole orbit of\n"
"                   special-q: the symmetry carries the q-lattice of one root\n"
"                   of f mod q onto that of another root of the same q, and\n"
"                   only the rational side is then sieved per q.  A follower\n"
"                   is sieved on the leader's basis MAPPED, so its i window\n"
"                   differs by one column from the basis it would have been\n"
"                   given: a --sym band is NOT byte-identical to a --no-sym\n"
"                   one.  Turns --fill-ahead and --slab-fill-ahead off.\n"
"                   Nothing is shared on a polynomial with no symmetry, where\n"
"                   the two are the same run.                          [on]\n"
"  --sym-no-reuse   --sym's CONTROL: group the orbits and map every\n"
"                   follower's basis exactly as --sym does, but never read a\n"
"                   leader's sieve back, so every special-q is sieved in\n"
"                   full.  Differs from --sym in the follower path and in\n"
"                   nothing else, so the relations must be byte-identical --\n"
"                   which is what makes a follower that CANNOT share (a\n"
"                   resume landing mid-orbit, a leader passed over on norm\n"
"                   width, a leader whose slab overflowed) safe.  Keeps none\n"
"                   of --sym's saving; a diagnostic, not a tuning knob.\n"
"  --fill-gate / --no-fill-gate  --pipeline only; side 0's fill stores\n"
"                   records only under side 1's survivors\n"
"                   [on, off under --fill-concurrent, which refuses it]\n"
"  --fill-gate-shift N  positions per gate bit = 2^N, 0..5\n"
"                   [2 at logI <= 16 on >= 48 MB L2 when gate <= L2/3, else 3]\n"
"  --fill-gate-coarse D  probe a coarse gate of 2^(shift+D) positions per bit\n"
"                   before the gate, so only positions under a coarse\n"
"                   survivor read the fine gate. Same records. 0 = off, 0..5\n"
"                   [auto: the least D that fits the coarse gate in L2/4,\n"
"                   when the slab's own gate is over L2/2; else off]\n"
"  --fill-passes P  slabbed fills (k_fill_atomic) in P region bands, one\n"
"                   launch each, so one band's append frontier stays in L2.\n"
"                   Same records. 0 = auto: a band's 128 B/region frontier\n"
"                   at most L2/2 (2 on a 4 MB-L2 card at 32,768 regions) [0]\n"
"  --fill-s0-dyn / --no-fill-s0-dyn  --pipeline only; on slabbed gated runs,\n"
"                   run side 0's fill in k_fill_s0_dyn on its own confined\n"
"                   1-wave grid (ignoring --fill-blocks/--fill-threads) so\n"
"                   stream-0 TD co-resides inside it [on, but off on sm_86\n"
"                   at logI 16 when k_fill_atomic runs the card's 589824 x 32\n"
"                   grid, which wins there; --no-fill-s0-dyn restores\n"
"                   k_fill_atomic]\n"
"  --fill-u2 / --no-fill-u2  --pipeline only; on slabbed runs, store side 0's\n"
"                   records and resieve index interleaved (uint2, 2x the index\n"
"                   VRAM) when free VRAM allows, under k_fill_s0_dyn or k_fill_atomic\n"
"                   [on; --no-fill-u2 keeps them in separate arrays]\n"
"  --norm interp|horner  side 1's apply log-norm method\n"
"                   [interp on sm_86/89/90/120 when shape fits, else horner]\n"
"                   interp uses guarded 128-cell quadratic interpolation with\n"
"                   exact Horner fallback on steep/sign-change spans\n"
"                   (approximate; needs --region in 7..logI and 64..960\n"
"                   words/warp in multiples of 64); horner evaluates\n"
"                   log2|F(a,b)| at every position (exact)\n"
"  --norm-gate / --no-norm-gate  --pipeline only; side 0's apply computes\n"
"                   the log norm only where side 1 has a survivor\n"
"                   [on with the gate, else off; refused without it]\n"
"  --sparse-apply / --no-sparse-apply  --pipeline only; side 0's apply runs\n"
"                   a row-wide sparse kernel over side 1's survivors. Needs\n"
"                   --norm-gate, logI in 12..17, --region in 6..logI and\n"
"                   --apply-threads 512. Output-identical  [on with\n"
"                   --norm-gate on sm_86 (Ampere), sm_89 (Ada), sm_90 (Hopper)\n"
"                   and sm_120 (Blackwell), where it was timed; off elsewhere\n"
"                   until timed]\n"
"  --sparse-apply-rows N  rows per sparse block: 0=auto, 1, 2         [0]\n"
"  --resieve-scan / --no-resieve-scan  --pipeline only; side 0's resieve\n"
"                   reads its pairs from its own gated fill records instead\n"
"                   of walking its factor base. Interleaves {rec, fbi} when\n"
"                   free VRAM fits (2x bucket array, reserving ahead fill),\n"
"                   else separate 1x index; off when it does not fit, and\n"
"                   any slab that outgrows it is walked [on with gate]\n"
"  --resieve-scan-cap N  index slots a region at most; 0 = all of the\n"
"                   region's (a test knob for the fallback)            [0]\n"
"  --resieve-scan-pairs N  first capacity of the scan's pair list; 0 =\n"
"                   auto (a test knob for its growth)                  [0]\n"
"  --q-pipeline / --no-q-pipeline  --pipeline only; sieve the next slab or\n"
"                   special-q while this one is trial-divided. Falls back to\n"
"                   one at a time when its extra VRAM does not fit\n"
"                   [on, off under --fill-concurrent/--qspan]\n"
"  --q-prep join|auto|td  where --q-pipeline prepares the next special-q:\n"
"                   before this one's last join, during its trial division,\n"
"                   or (auto) during TD only when the sieve has already\n"
"                   finished by the join. Output-identical          [auto]\n"
"  --fill-ahead / --no-fill-ahead  --q-pipeline, one slab per q: run the\n"
"                   next special-q's transforms and side-1 fill as soon as\n"
"                   it is prepared, under this one's sieve and TD. Costs a\n"
"                   second bucket array; off when it does not fit or the\n"
"                   plan has several slabs per q   [on with --q-pipeline]\n"
"  --slab-fill-ahead / --no-slab-fill-ahead  --q-pipeline, several slabs\n"
"                   per q: each later slab's side-1 fill beside the previous\n"
"                   slab's side-1 apply, and the next q's side-1 transform\n"
"                   and first fill beside this q's last slab's apply, at\n"
"                   the greatest stream priority.\n"
"                   Costs a second bucket array and a fourth side-1 cursor\n"
"                   buffer; off when they do not fit or the plan has one\n"
"                   slab per q. Output-identical.  [on with --q-pipeline\n"
"                   and no row tier on sm_120 (Blackwell), where it was\n"
"                   timed; off elsewhere: bench/tune.sh times it]\n"
"  --slab-fill-blocks N  --slab-fill-ahead's fill grid, in blocks of " BENCH_STR(FILL_THREADS_DEFAULT) "\n"
"                   threads   [" BENCH_STR(SLAB_FILL_BLOCKS_DEFAULT) " per " BENCH_STR(SLAB_FILL_DEFAULT_SMS) " SMs, scaled by the card's SMs]\n"
"  --td-ahead / --no-td-ahead  --q-pipeline: queue trial division's record\n"
"                   pass and cofactor enqueue before the host reads its\n"
"                   counts, on a count the card gates as the host would.\n"
"                   Output-identical; needs --cofactor without --candidates\n"
"                                                  [on with --q-pipeline]\n"
"  --fill-threads N fill only; 0 = auto (32, or " BENCH_STR(FILL_MERGE_THREADS) " for --fill-merge's\n"
"                   blocks), else a multiple of 32 in\n"
"                   [32,1024]. Independent of --threads: fill wants many\n"
"                   narrow blocks, the other kernels do not.            [0]\n"
"  --tuned PATH     saved tuning: bench/tune.sh writes the speed knobs that\n"
"                   won on this card at this logI, and --pipeline runs apply\n"
"                   them, all or none: none beside a speed knob given on the\n"
"                   command line. Every one is output-identical, and the\n"
"                   banner's tuned: line says what was applied and from where.\n"
"                   [$XDG_CONFIG_HOME/cuda-sieve/tuned.txt, else\n"
"                   ~/.config/cuda-sieve/tuned.txt; %%APPDATA%%\\cuda-sieve\\tuned.txt\n"
"                   on Windows; a BOINC build reads only --tuned]\n"
"  --no-tuned       apply none of it; the tuned: line still says what would\n"
"                   apply (tune.sh times its arms this way)\n"
"  --blocking-sync  yield the CPU while waiting on the GPU instead of spinning.\n"
"                   CUDA busy-waits by default, so a host thread that is 90%%\n"
"                   idle still pegs a core; this frees it, at the cost of a\n"
"                   wakeup latency per synchronisation\n"
"\n"
"BENCHMARK HARNESS  (single-side measurement; REFUSED under --pipeline)\n"
"  These reproduce the numbers in RESULTS.md. They select configurations that\n"
"  were measured and rejected, so they are not knobs to tune a real run with.\n"
"  --fb PATH        GGNFS .afb.0 factor base   [../oracle/input.job.afb.0]\n"
"  --side S         1 = algebraic (special-q side), 0 = rational  [1]\n"
"  --record-bytes N 2 | 4 | 8                  [4]\n"
"  --mode M         atomic | twolevel          [atomic]  (twolevel lost by 2.7x)\n"
"  --stage S        fill | both | apply        [both]\n"
"  --cells N        16 | 8 bits per sieve cell [16]  (8 is unsafe; cost only)\n"
"  --norm M         horner | interp | const    [horner; interp under --pipeline]\n"
"  --apply-mode M   atomic | plain             [atomic]  (plain is racy)\n"
"  --apply-threads N  threads per apply block  [512] (max 512)\n"
"  --reps N         timing repetitions         [3]\n"
"  --verify         run the CPU cross-check (slow)\n"
"  --no-smallsieve  skip the p < bkthresh line sieve\n"
"  --no-tiny-fold   walk the small sieve's power-of-two moduli <= 32 like the\n"
"                   rest instead of adding them as apply's init writes\n"
"  --no-tiny-table  walk the small sieve's moduli 3, 5, 7 and 9 instead of\n"
"                   adding them at apply's init from per-region tables\n"
"  --ss-block-cut N small-sieve moduli m < N are walked by the whole block\n"
"                   [36], 33..128; changes no output, only the speed\n"
"  --ss-warp-cut N  the rest below N by one warp each, above them by one\n"
"                   thread each [256; " BENCH_STR(TUNED_CARD_SS_WARP_CUT_SM89) " under --pipeline on sm_89],\n"
"                   above the block cut, <= 32768\n"
"  --not-both-even  apply las's filter: i,j both even can never survive\n"
"  --sieve-skip N   pipeline: skip sieve work gcd(i,j) rules out [2]\n"
"                   0 = off, 1 = both-even positions, 2 = also 3|i and 3|j\n"
"                   (fill only); relations are identical at every level\n"
"  --no-row-cap     pipeline: every bucket region gets the same capacity,\n"
"                   instead of its row's share of the positions --sieve-skip\n"
"                   keeps (the default's array is 2/3 of this one under\n"
"                   --sieve-skip 2, 3/4 under 1; output identical)\n"
"  --survbits FILE  write a survivor bitmap (1 bit/position, x order)\n"
"  --other-bits F   the other side's bitmap -> device intersect+gcd+compact\n"
"  --emit FILE      write the compacted survivor list (x, a, b) here\n"
"  --emit-cof FILE  write (a, b, cofactor, bits) for every survivor here\n"
"  --td             exact norms + trial division on the survivors\n"
"  --ab-resieve     re-run the settled layout A/B resieve experiment (slow)\n"
"  --resieve-sweep  sweep the resieve unroll depth and summary granularity\n"
"  --dump PATH      write the sieve region in las byte convention\n"
"  --probe i,j      read back that cell after apply (gate 5)\n");
}

static int validate_qsel_or_report(qsel_t *sel, const poly_t *P, int side,
                                   const char *source, unsigned long line)
{
    const qsel_validate_result_t vr = qsel_validate(sel, P, side);
    if (vr == QSEL_VALID) return 0;

    if (line) fprintf(stderr, "%s:%lu: ", source, line);
    else      fprintf(stderr, "%s: ", source);
    switch (vr) {
    case QSEL_ERR_Q_RANGE:
        fprintf(stderr, "q = %llu is not in [2, 2^32)\n",
                (unsigned long long)sel->q);
        break;
    case QSEL_ERR_Q_COMPOSITE:
        fprintf(stderr, "q = %llu is composite\n",
                (unsigned long long)sel->q);
        break;
    case QSEL_ERR_SIDE:
        fprintf(stderr, "special-q side %d is not 0 or 1\n", side);
        break;
    case QSEL_ERR_POLY:
        fprintf(stderr, "cannot evaluate the exact %s polynomial modulo q\n",
                side ? "algebraic" : "rational");
        break;
    case QSEL_ERR_NOT_ROOT:
        fprintf(stderr, "rho = %llu is not a root of %s modulo q = %llu\n",
                (unsigned long long)sel->rho, side ? "f" : "G",
                (unsigned long long)sel->q);
        break;
    default:
        fprintf(stderr, "invalid special-q selection\n");
        break;
    }
    return -1;
}

/* Cofactoriser bounds. The representation is FIXED-WIDTH on purpose -- a
 * resulting prime is one uint64 and a cofactor is an mz<L> for one of the two
 * or three L this build carries -- so a bound outside that design does not
 * degrade, it silently truncates, and a relation that has lost the top of a
 * factor stops reconstructing its own norm. Refuse.
 *
 * The widths moved twice. 2026-08-17: split factors and unsplit prime residuals
 * were a single uint32, which capped lpb at 32. They are 64-bit now, which is
 * why the bound below is 64 and why an NFS@Home C194 (lpba 33, mfba 95) runs.
 * 2026-08-18: the COFACTOR width became a per-side run-time choice between 3
 * and 4 limbs, so mfb is bounded by cf_width_bits(CF_LMAX) rather than by a
 * constant, and this function is where the choice is resolved as well as
 * checked. 2026-11-09 (finding 153): that bound is 127, not 128, at 4 limbs --
 * the even/odd mz_mul<4> needs its modulus below 2^127.
 *
 * This MUST run after the .job file has been read. It used to sit inline in
 * main() ahead of poly_load, so it only ever saw command-line values -- and
 * since --lpb/--mfb are already range-checked by the parser, the interesting
 * cases (mfba 120 from a job file, or a 4LP mfb/lpb ratio) were exactly the
 * ones it could not see. The RUNBOOK's own SNFS recipe takes mfbr and lpbr
 * from the file. */
/* Why an mfb has no cofactor width, with the remedy that applies. Three
 * cases since finding 153: the build's widest width STORES the residual but
 * its product does not take it (mfb 128 at 4 limbs: lower mfb); a 3-limb
 * build that a 4-limb one would serve (rebuild); and past every width. */
static void cf_refuse_mfb(const char *side, uint32_t mfb)
{
    const uint32_t wb = cf_width_bits(CF_LMAX);
    if (mfb <= 32u * CF_LMAX)
        fprintf(stderr, "%s mfb %u: the %d-limb cofactor product needs residuals"
                " below 2^%u, so mfb is at most %u\n", side, mfb, CF_LMAX, wb, wb);
    else if (CF_LMAX < 4 && mfb <= cf_width_bits(4))
        fprintf(stderr, "%s mfb %u: the widest cofactor this build has is %d"
                " limbs (%u bits), so a residual above that loses its high limbs"
                " -- rebuild with CF_LMAX=4 (up to %u bits)\n",
                side, mfb, CF_LMAX, wb, cf_width_bits(4));
    else
        fprintf(stderr, "%s mfb %u: no cofactor width takes more than %u bits"
                " (4 limbs, whose product needs residuals below 2^%u)\n",
                side, mfb, cf_width_bits(4), cf_width_bits(4));
}

/* NAMED FOR WHAT IT DOES: it RESOLVES as well as checks. It fills in
 * cof_limbs0/cof_limbs, cof_meth0/cof_meth1 and the ECM parameters, and both
 * cofq_init() and run_cofac() read those, so this must run before either. A
 * reordering does not misbehave silently -- an unresolved width is 0 and
 * cofq_init refuses it by name -- but the old `check_` prefix suggested the
 * call was merely diagnostic and droppable, which it is not. */
static int resolve_and_check_cofactor_config(bench_cfg_t *cfg, uint32_t alim,
                                             uint32_t rlim, int cof_rounds,
                                             uint32_t cof_budget)
{
    const uint32_t lpb1 = cfg->lpb ? cfg->lpb : 32;
    const uint32_t mfb1 = cfg->mfb ? cfg->mfb : 92;
    int bad = 0;
    /* 64, not 32: split factors and unsplit prime residuals are stored in
     * uint64 throughout the queue, the emitter and the reconstruction gate, so
     * the representation ends at 64 and not before. Everything between 32 and
     * 64 that would nonetheless be wrong is refused by a check with an actual
     * reason -- the parts test below, and lim^2 > 2^lpb further down, which
     * binds around lpb 55 for an alim of 240M. A C194 asks for lpba 33. */
    if (lpb1 > 64 || cfg->lpb0 > 64) {
        fprintf(stderr, "lpb %u / side-0 %u: a resulting prime is stored in one"
                " 64-bit word, so lpb > 64 truncates it\n", lpb1, cfg->lpb0);
        bad = 1;
    }
    /* THE COFACTOR WIDTH. Each side runs at the narrowest instantiation that
     * holds its mfb -- 3 limbs (96 bits) up to a C194's mfba 95, 4 limbs (to
     * 127 bits) for a C208 -- unless --cof-limbs/--cof-limbs0 forces it wider. Forcing
     * is only ever upward: a width below what mfb needs is the silent
     * truncation this check exists to refuse, so it is refused whether it
     * comes from a job file or from the command line.
     *
     * Resolved HERE rather than at the queue, because this is the one function
     * that has seen the .job file's mfb as well as the command line, and
     * because the width has to be refusable rather than clamped. */
    {
        const int forced0 = (cfg->cof_limbs0 != 0);
        const int forced1 = (cfg->cof_limbs  != 0);
        const int w1 = cf_limbs_for_mfb(mfb1);
        const int w0 = cf_limbs_for_mfb(cfg->mfb0);
        if (!w1) { cf_refuse_mfb("side-1", mfb1); bad = 1; }
        if (!w0) { cf_refuse_mfb("side-0", cfg->mfb0); bad = 1; }
        if (cfg->cof_limbs && cfg->cof_limbs < w1) {
            fprintf(stderr, "--cof-limbs %d is narrower than side-1 mfb %u"
                    " needs (%d limbs)\n", cfg->cof_limbs, mfb1, w1);
            bad = 1;
        }
        if (cfg->cof_limbs0 && cfg->cof_limbs0 < w0) {
            fprintf(stderr, "--cof-limbs0 %d is narrower than side-0 mfb %u"
                    " needs (%d limbs)\n", cfg->cof_limbs0, cfg->mfb0, w0);
            bad = 1;
        }
        if (!cfg->cof_limbs)  cfg->cof_limbs  = w1;
        if (!cfg->cof_limbs0) cfg->cof_limbs0 = w0;
        /* Mixed-width 3/4-limb ECM (row 69): active on auto-derived 4-limb ECM
         * sides so <=96-bit cofactors run on the zero-spill 3-limb kernel.
         * Explicit --cof-limbs0/--cof-limbs keeps uniform width so 3-vs-4-limb
         * parity tests and pure-4-limb A/B controls remain exact. */
        const int m0 = (cfg->cof_ecm == COF_METHOD_AUTO) ? COF_METHOD_ECM : cfg->cof_ecm;
        const int m1 = (cfg->cof_ecm == COF_METHOD_AUTO) ? COF_METHOD_ECM : cfg->cof_ecm;
        cfg->cof_mixed[0] = (CF_LMAX >= 4 && cfg->cof_limbs0 == 4 && !forced0 && m0 == COF_METHOD_ECM);
        cfg->cof_mixed[1] = (CF_LMAX >= 4 && cfg->cof_limbs  == 4 && !forced1 && m1 == COF_METHOD_ECM);
    }
    /* THE METHOD, per side. Same shape as the width resolution above and for
     * the same reason: this is the one function that has seen both the .job
     * file and the command line. AUTO is ECM on every side since 2026-10-21
     * (finding 125; it was rho at 2LP from 2026-08-19); --cof-rho forces rho
     * on both sides, which is what an A/B measurement needs and what
     * reproduces the pre-2026-08-19 default. */
    {
        cfg->cof_meth1 = (cfg->cof_ecm == COF_METHOD_AUTO) ? COF_METHOD_ECM : cfg->cof_ecm;
        cfg->cof_meth0 = (cfg->cof_ecm == COF_METHOD_AUTO) ? COF_METHOD_ECM : cfg->cof_ecm;
        /* An ECM plan PER SIDE (finding 126), each from that side's own lpb
         * and large-prime count. Until then one plan served both sides and
         * followed whichever asked the most, so a 2LP side next to a 3LP one
         * ran about twice the B1 it needed: 0.46% of wall on I16, 0.8% on
         * c183. A rho side's plan is derived too, and goes unused. */
        int s;
        for (s = 0; s < 2; s++) {
            const unsigned l = s ? lpb1 : cfg->lpb0;
            const unsigned m = s ? mfb1 : cfg->mfb0;
            const uint64_t lm = s ? (cfg->lim ? cfg->lim : alim)
                                  : (cfg->lim0 ? cfg->lim0 : rlim);
            const int three = cof_is_3lp(m, l, lm);
            const int ecm = (s ? cfg->cof_meth1 : cfg->cof_meth0) == COF_METHOD_ECM;
            if (!cfg->ecm_b1_set[s]) cfg->ecm_b1[s] = cof_auto_b1(three, l);
            /* Keyed on _set, not on the value: --ecm-b2 0 means "no stage 2"
             * and must not be filled in merely because it is zero.
             *
             * 30*B1, CLAMPED INTO THE VALIDATOR'S OWN RANGE. A derived value
             * must never be able to fail the check that follows it: 30*B1
             * above 10^7 exceeds the B2 ceiling -- so an unclamped rule
             * turned every `--ecm-b1` above 333,333 into a hard refusal
             * citing an --ecm-b2 the user never passed. Clamp, do not
             * refuse: the user asked for a B1, not a B2.
             *
             * B1 BELOW D/2 USED TO DERIVE B2 = 0 HERE, silently turning
             * stage 2 off, because the D=60 continuation cannot reach a
             * prime below D/2 = 30. cf_ecm_s2_lo now folds those primes
             * into stage 1 instead, so a small B1 is no longer a special
             * case and derives 30*B1 like every other value. The low end of
             * --ecm-b1's documented range was the other two thirds that
             * clamping was meant to recover. */
            if (!cfg->ecm_b2_set[s]) {
                const uint32_t b1 = cfg->ecm_b1[s];
                if (b1 > 10000000u / 30u) cfg->ecm_b2[s] = 10000000u;
                else                      cfg->ecm_b2[s] = 30u * b1;
            }
            /* The abort rule only where a record that has found nothing is a
             * lost cause: a 3LP ECM side. A 2LP side's unsplit records go on
             * to split ~60% of the time and keep every round. */
            cfg->cof_abort_side[s] = (ecm && three)
                ? (cfg->cof_abort_set ? cfg->cof_abort : COF_AUTO_ABORT) : 0;
        }
        /* --ecm-curves 0 must stay a refusal, so it is keyed on _set too. */
        if (!cfg->ecm_curves_set) cfg->ecm_curves = COF_AUTO_CURVES;
    }
    /* ceil(mfb/lpb) parts must fit in CF_MAXFAC. 3LP is what an SNFS job with
     * mfbr 88 / lpbr 31 asks for and is supported; 4LP is not, and it would
     * present as CF_OVERFLOW on the records that need it -- a partial yield
     * loss, not a failure -- so it is refused up front. */
    {
        const uint32_t p1 = cof_parts(mfb1, lpb1);
        const uint32_t p0 = cof_parts(cfg->mfb0, cfg->lpb0);
        if (p1 > 3 || p0 > 3) {
            fprintf(stderr, "mfb/lpb asks for %u parts on side 1 and %u on"
                    " side 0; the splitter handles at most 3\n", p1, p0);
            bad = 1;
        }
    }
    /* "prime by size" in mz_split rests on lim^2 > 2^lpb: below that a
     * composite could sit under lim^2 and be emitted as a prime. */
    {
        const uint64_t l1 = cfg->lim ? cfg->lim : alim;
        const uint64_t l0 = cfg->lim0 ? cfg->lim0 : rlim;
        if ((double)l1 * l1 <= ldexp(1.0, (int)lpb1)) {
            fprintf(stderr, "alim^2 (%.3g) <= 2^lpb: the prime-by-size test in"
                    " mz_split is unsound\n", (double)l1 * l1);
            bad = 1;
        }
        if ((double)l0 * l0 <= ldexp(1.0, (int)cfg->lpb0)) {
            fprintf(stderr, "rlim^2 (%.3g) <= 2^lpb0: the prime-by-size test in"
                    " mz_split is unsound\n", (double)l0 * l0);
            bad = 1;
        }
    }
    /* budget << r must not shift past the width, and a non-positive round
     * count would run no splitting at all yet still exit successfully. */
    if (cof_rounds < 1 || cof_rounds > 24) {
        fprintf(stderr, "--cof-rounds %d: must be 1..24 (budget << r overflows"
                " beyond that, and < 1 splits nothing)\n", cof_rounds);
        bad = 1;
    }
    if (cfg->cof_rounds < 1 || cfg->cof_rounds > 24) {
        fprintf(stderr, "pipeline cof-rounds %d: must be 1..24\n", cfg->cof_rounds);
        bad = 1;
    }
    /* A pinned slice below one full block is never what anyone means: the
     * grid is blocks x threads, so a chunk under `threads` leaves all but one
     * block with nothing to do AND multiplies the launch count by the same
     * factor it shrinks the slice. --cof-chunk 1 is 131072 launches per round
     * per side, hundreds of times a band -- an effective hang with no
     * diagnostic, which is exactly the failure this file's other validators
     * exist to turn into a message. 0 stays AUTO and is not a small value. */
    if (cfg->cof_chunk && cfg->cof_chunk < (uint32_t)cfg->threads) {
        fprintf(stderr, "--cof-chunk %u: must be 0 (auto) or at least"
                " --threads (%d); a slice below one block idles the grid and"
                " multiplies the launch count\n",
                cfg->cof_chunk, cfg->threads);
        bad = 1;
    }
    /* Validate each method's knobs whenever ANY side uses it. Keyed on the
     * pair and not on a single flag: AUTO was rho on one side and ECM on the
     * other until finding 125, and an either/or here skipped the rho budget
     * checks on exactly the jobs that ran rho. AUTO is ECM on both now, so
     * the rho checks fire under --cof-rho. */
    if (cfg->cof_meth0 == COF_METHOD_RHO || cfg->cof_meth1 == COF_METHOD_RHO) {
        if (!cof_budget || (uint64_t)cof_budget << (cof_rounds - 1) > 0xFFFFFFFFull) {
            fprintf(stderr, "--cof-budget %u with %d rounds overflows uint32"
                    " (or is zero)\n", cof_budget, cof_rounds);
            bad = 1;
        }
        if (!cfg->cof_budget ||
            (uint64_t)cfg->cof_budget << (cfg->cof_rounds - 1) > 0xFFFFFFFFull) {
            fprintf(stderr, "pipeline cof-budget %u with %d rounds overflows"
                    " uint32 (or is zero)\n", cfg->cof_budget, cfg->cof_rounds);
            bad = 1;
        }
    }
    if (cfg->cof_meth0 == COF_METHOD_ECM || cfg->cof_meth1 == COF_METHOD_ECM) {
        if (!cfg->ecm_curves) {
            fprintf(stderr, "--ecm-curves 0 attempts no curves\n"); bad = 1;
        }
        for (int s = 0; s < 2; s++) {
            const uint32_t b1 = cfg->ecm_b1[s], b2 = cfg->ecm_b2[s];
            if ((s ? cfg->cof_meth1 : cfg->cof_meth0) != COF_METHOD_ECM) continue;
            if (b1 < 2 || b1 > 1000000u) {
                fprintf(stderr, "--ecm-b1 %u (side %d): must be 2..1000000\n", b1, s);
                bad = 1;
            }
            /* No lower bound on B1 here: cf_ecm_s2_lo folds the primes
             * stage 2 cannot reach into stage 1, so B1 below D/2 = 30 is a
             * supported configuration rather than a refusal. A B2 at or
             * below D/2 folds ENTIRELY and reports 0 giant steps, which is
             * legal too -- it is stage-1-only ECM by arithmetic rather than
             * by a flag. */
            if (b2 && (b2 <= b1 || b2 > 10000000u)) {
                fprintf(stderr, "--ecm-b2 %u (side %d): want 0 (disabled), or"
                        " B1 < B2 <= 10000000\n", b2, s);
                bad = 1;
            }
        }
    } else if (cfg->ecm_b2_set[0] || cfg->ecm_b2_set[1]) {
        /* Keyed on _set ALONE. Gating this on --cof-rho as well meant a
         * 2LP/2LP job that resolved to rho automatically accepted --ecm-b2 and
         * silently ignored it, which is the failure the diagnostic exists to
         * prevent. _set is already 1 only when the user typed the flag, so a
         * derived value can never reach here. */
        fprintf(stderr, "--ecm-b2 has no effect: both sides run rho"
                " (--cof-rho)\n");
        bad = 1;
    }
    if (cfg->cof_abort < 0 || cfg->cof_abort > 24) {
        fprintf(stderr, "--cof-abort %d: must be 0 (off) .. 24\n", cfg->cof_abort);
        bad = 1;
    } else if (cfg->cof_abort_set && cfg->cof_abort &&
               !cfg->cof_abort_side[0] && !cfg->cof_abort_side[1]) {
        /* Same reasoning as --ecm-b2 under rho above: an A/B arm passing it
         * here would measure nothing. 0 (off) is true of such a job anyway
         * and stays accepted, so one script can pass it to every job. */
        fprintf(stderr, "--cof-abort %d has no effect: no side is a 3LP ECM"
                " side (ceil(mfb/lpb) >= 3 and mfb > 3*log2(lim))\n",
                cfg->cof_abort);
        bad = 1;
    }
    /* Warned, not refused: scripts across the tree pass --cof-budget with
     * ECM, and every 3LP-only job ignored it before AUTO went all-ECM. */
    if (cfg->cof_budget_set && cfg->cof_meth0 != COF_METHOD_RHO &&
        cfg->cof_meth1 != COF_METHOD_RHO)
        fprintf(stderr, "note: --cof-budget has no effect: no side runs rho"
                " (only --cof-rho does)\n");
    return bad;
}

/* The walk gate, hoisted so it can run with NO inputs at all: no GPU, no
 * factor base, no polynomial. `make check` wires it in as a CPU gate
 * (`walkcheck`), and a CPU gate that needs a card and a 60 MB untracked oracle
 * file is not one. --verify still runs it and then falls through to the
 * apply-parity benchmark, which is finding 32's gate and does want both. */
static int verify_walk_cases(void)
{
    static const struct { int logI; uint32_t J; const char *shape; }
    walk_cases[] = {
        { 8,   64, "4:1" }, { 8,  128, "2:1" }, { 8,  256, "1:1" },
        { 8,  512, "1:2" }, { 9,  256, "2:1" }, { 9,  512, "1:1" },
        { 10, 512, "2:1" }, { 10,1024, "1:1" },
        /* THE SIZES ACTUALLY SHIPPED. Everything above is a toy: logI 10 is
         * 16x narrower than the I15 the c183 and c194 bands run at, and a walk
         * defect that only appears once I exceeds a 16-bit intermediate would
         * have passed every case in this table. Free -- the whole gate is
         * 0.03 s of CPU -- so the only reason it was not here is that nobody
         * added it (STATUS item 3, finding 92).
         *
         * THE CEILING IS I*J <= 2^31. check_one() holds xmax = I*J in a
         * uint32_t, and the option checker already refuses I*J past 31 bits
         * outside --pipeline (see the "must fit in 31 bits" error below), so
         * { 16, 32768 } sits exactly on the limit and { 16, 65536 } would
         * wrap xmax to 0 and pass vacuously. Do not add a case past it
         * without widening that variable first. */
        { 14,16384, "1:1" }, { 15,16384, "2:1" },
        { 15,32768, "1:1" }, { 16,32768, "2:1" },
    };
    const unsigned nwalk = sizeof walk_cases / sizeof walk_cases[0];
    printf("[verify] Franke-Kleinjung walk vs brute force, %u cases"
           " over 4:1 to 1:2...\n", nwalk);
    for (unsigned w = 0; w < nwalk; w++) {
        /* nc is the number of primes CHECKED. verify_walk's loop can fall
         * short of the quota without erroring (`checked < nprimes && p <
         * 40*I`), and testing only nc < 0 would let a case that checked
         * nothing pass vacuously. */
        const int nc = verify_walk(walk_cases[w].logI, walk_cases[w].J, 24);
        if (nc < 0) {
            printf("[verify] FAILED at logI=%d J=%u (%s): walk verifier"
                   " rejected the case\n",
                   walk_cases[w].logI, walk_cases[w].J, walk_cases[w].shape);
            return 1;
        }
        if (nc != 24) {
            printf("[verify] FAILED at logI=%d J=%u (%s): %d of 24 primes\n",
                   walk_cases[w].logI, walk_cases[w].J, walk_cases[w].shape, nc);
            return 1;
        }
    }
    printf("[verify] OK: %u cases x 24 primes x 5 roots enumerated"
           " identically, 4:1 through 1:2\n", nwalk);

    /* Shared with slabtest: one table, one 64-bit oracle, and large-prime
     * cases that exercise increments beyond 2^32 and native I17+ geometry. */
    {
        const int nslab = verify_walk_slab_cases();
        if (nslab < 0) {
            printf("[verify] SLAB FAILED\n");
            return 1;
        }
        printf("[verify] OK: %d forced/native slab walk cases, including"
               " partial tails and I17+\n", nslab);
    }
    {
        const int nrow = verify_rows_to_hit();
        if (nrow < 0) {
            printf("[verify] ROW-TIER HANDOFF FAILED\n");
            return 1;
        }
        printf("[verify] OK: %d row-tier handoff cases (pl_rows_to_hit"
               " against stepping)\n", nrow);
    }
    return 0;
}

#define BOINC_RESUME_RETRIES 3u

typedef struct {
    const char *part, *ckpt;
    char ckpt_tmp[CKPT_PATH_MAX];
    char candidates_part[CKPT_PATH_MAX];
    char retry[CKPT_PATH_MAX], retry_tmp[CKPT_PATH_MAX];
    int checkpoint_candidate_required, checkpoint_candidate_known;
} resume_recovery_t;

static int resume_recovery_init(resume_recovery_t *r,
                                const bench_cfg_t *cfg,
                                const char *part, const char *ckpt)
{
    memset(r, 0, sizeof *r);
    r->part = part;
    r->ckpt = ckpt;
    if (ckpt_path_fmt(cfg->relations, r->ckpt_tmp, sizeof r->ckpt_tmp,
                      ".part.ckpt.tmp") ||
        ckpt_recovery_path(cfg->relations, r->retry, sizeof r->retry) ||
        ckpt_recovery_tmp_path(cfg->relations, r->retry_tmp,
                               sizeof r->retry_tmp) ||
        (cfg->candidates &&
         ckpt_part_path(cfg->candidates, r->candidates_part,
                        sizeof r->candidates_part)))
        return -1;
    return 0;
}

/* Read a persistent BOINC recovery counter. The temporary is read too: if the
 * process died between fsync and rename, forgetting that attempt would restore
 * the unbounded restart loop this counter exists to prevent. */
/* 1 = valid, 0 = absent, -1 = I/O error, -2 = malformed. The caller treats a
 * malformed durable counter as fatal, but a malformed temporary as evidence
 * that the process died while recording one additional attempt. */
static int recovery_count_read_one(const char *path, unsigned *count)
{
    /* Binary both ends: the format is "%u\n" and the parse below insists on
     * that exact '\n'. A text-mode write on Windows puts "\r\n" on disk, and
     * the same file read anywhere without translation then scans as three
     * fields with newline == '\r' -- reported malformed, which for the
     * durable counter is fatal. */
    FILE *f = fopen(path, "rb");
    unsigned n;
    char newline, extra;
    int fields, close_bad;

    if (!f) {
        if (errno == ENOENT) return 0;
        perror(path);
        return -1;
    }
    fields = fscanf(f, "%u%c%c", &n, &newline, &extra);
    close_bad = fclose(f);
    if (close_bad) {
        perror(path);
        return -1;
    }
    if (fields != 2 || newline != '\n' || n == 0) {
        return -2;
    }
    *count = n;
    return 1;
}

static int recovery_count_write(const resume_recovery_t *r, unsigned count)
{
    FILE *f = fopen(r->retry_tmp, "wb");
    int bad = 0, saved_errno = 0;
    if (!f) { perror(r->retry_tmp); return -1; }
    if (fprintf(f, "%u\n", count) < 0) { bad = 1; saved_errno = errno; }
    if (!bad && fflush(f)) { bad = 1; saved_errno = errno; }
    if (!bad && bench_sync_stream(f)) { bad = 1; saved_errno = errno; }
    if (fclose(f) && !bad) { bad = 1; saved_errno = errno; }
    if (bad) {
        errno = saved_errno;
        perror(r->retry_tmp);
        remove(r->retry_tmp);
        return -1;
    }
    if (bench_atomic_replace(r->retry_tmp, r->retry)) {
        perror(r->retry);
        remove(r->retry_tmp);
        return -1;
    }
    if (bench_sync_parent(r->retry)) {
        perror("recovery checkpoint directory");
        return -1;
    }
    return 0;
}

static const char *last_path_separator(const char *path)
{
    const char *slash = strrchr(path, '/');
#ifdef _WIN32
    const char *backslash = strrchr(path, '\\');
    if (!slash || (backslash && backslash > slash)) slash = backslash;
#endif
    return slash;
}

/* Compare two directory prefixes.
 *
 * On Windows both separators are legal within one path, and the two operands
 * reach the caller from different sources -- r->part is built from the
 * operator's --relations argument, ck->cand_part is read back out of the
 * checkpoint -- so "C:\\work\\out" and "C:/work/out" are one directory spelled
 * two ways. last_path_separator already accepts either; _strnicmp over the
 * raw bytes did not, which turned a difference in spelling into a refused
 * resume.
 *
 * This stays a textual test: it does not resolve "..", symlinks, junctions or
 * 8.3 short names, so it can still call two spellings of one directory
 * different. That is the safe direction -- it withholds a delete rather than
 * authorising one -- and the identity check in the caller, not this function,
 * is what actually establishes the file. */
static int path_prefix_equal(const char *a, const char *b, size_t n)
{
#ifdef _WIN32
    for (size_t i = 0; i < n; i++) {
        unsigned char ca = (unsigned char)a[i], cb = (unsigned char)b[i];
        if (ca == '/') ca = '\\';
        if (cb == '/') cb = '\\';
        if (tolower(ca) != tolower(cb)) return 0;
    }
    return 1;
#else
    return !memcmp(a, b, n);
#endif
}

static int same_parent_directory(const char *a, const char *b)
{
    const char *as = last_path_separator(a), *bs = last_path_separator(b);
    const size_t an = as ? (size_t)(as - a) : 0;
    const size_t bn = bs ? (size_t)(bs - b) : 0;
    if (!!as != !!bs || an != bn) return 0;
    return an == 0 || path_prefix_equal(a, b, an);
}

/* A checkpoint pathname is data, not authority to unlink.  It is usable only
 * when it remains in the relations directory and still names the exact open
 * candidate staging inode recorded at the checkpoint.  Missing is safe: there
 * is then no candidate artifact left to discard. */
static int resume_recovery_add_checkpoint_candidate(resume_recovery_t *r,
                                                     const ckpt_t *ck)
{
    bench_stat_t st;
    bench_file_id_t id;
    const bench_file_id_t want = { (uint64_t)ck->cand_dev,
                                   (uint64_t)ck->cand_ino };
    const size_t len = strlen(ck->cand_part);
    if (!len) return 0;             /* legacy checkpoint: identity unavailable */
    if (!same_parent_directory(r->part, ck->cand_part) ||
        !strcmp(r->part, ck->cand_part) || len < 5 ||
        strcmp(ck->cand_part + len - 5, ".part")) {
        fprintf(stderr,
                "BOINC: checkpoint candidate staging path is not a safe peer"
                " of %s\n", r->part);
        return -1;
    }
    if (bench_stat_path(ck->cand_part, &st)) {
        if (errno == ENOENT) return 1;
        perror(ck->cand_part);
        return -1;
    }
    /* Identity comes from bench_file_id_path, not from the stat above. The
     * stat still answers "regular file, and at least as long as the bytes the
     * checkpoint claims"; it cannot answer "the same file", because st_ino is
     * always 0 on Windows and every peer .part on the drive would compare
     * equal. bench_file_id_equal is false for an unavailable (0/0) identity on
     * either side, so "cannot tell" refuses rather than deletes. */
    if (bench_file_id_path(ck->cand_part, &id)) {
        if (errno == ENOENT) return 1;
        perror(ck->cand_part);
        return -1;
    }
    if (!bench_is_regular_mode((unsigned short)st.st_mode) ||
        !bench_file_id_equal(&id, &want) ||
        (unsigned long long)st.st_size < ck->cand_bytes) {
        fprintf(stderr,
                "BOINC: checkpoint candidate staging identity no longer"
                " matches %s; refusing to delete it\n", ck->cand_part);
        return -1;
    }
    memcpy(r->candidates_part, ck->cand_part, len + 1);
    return 1;
}

/* BOINC volunteers cannot reasonably repair a task's private output files.
 * If a relaunch finds staging state that cannot be resumed safely, recomputing
 * that workunit is preferable to a permanent compute error -- but only a
 * bounded number of times. A deterministic defect must eventually surface to
 * the project rather than consuming the host forever. The counter survives
 * recovery and is cleared only when the whole band commits successfully.
 *
 * Returns 0 outside BOINC, 1 after discarding, and -1 on an error or when the
 * retry limit has been reached. */
static int boinc_discard_bad_resume(const resume_recovery_t *r,
                                    const char *why)
{
    const char *paths[4] = {
        r->part, r->ckpt, r->ckpt_tmp, r->candidates_part
    };
    unsigned attempts = 0, durable = 0, inflight = 0;
    int durable_status, inflight_status;

    if (!bench_boinc_is_managed()) return 0;
    if (r->checkpoint_candidate_required &&
        !r->checkpoint_candidate_known) {
        fprintf(stderr,
                "BOINC: this checkpoint refers to candidate output but does"
                " not carry a verified staging-file identity; refusing to"
                " discard only part of the saved output\n");
        return -1;
    }
    durable_status = recovery_count_read_one(r->retry, &durable);
    if (durable_status == -2) {
        fprintf(stderr, "BOINC: malformed resume-recovery counter %s\n",
                r->retry);
        return -1;
    }
    if (durable_status < 0) return -1;

    inflight_status = recovery_count_read_one(r->retry_tmp, &inflight);
    if (inflight_status == -1) return -1;
    attempts = durable;
    if (inflight_status == -2) {
        /* retry_tmp is scratch written before its atomic rename. Empty or
         * partial content means that one recovery attempt was in flight when
         * the process died; count it, then overwrite the scratch on the next
         * recovery instead of making that torn file a permanent failure. */
        attempts = durable == UINT_MAX ? durable : durable + 1;
        fprintf(stderr,
                "BOINC: torn resume-recovery temporary %s; counting it as "
                "attempt %u\n", r->retry_tmp, attempts);
    } else if (inflight_status > 0 && inflight > attempts) {
        attempts = inflight;
    }
    if (attempts >= BOINC_RESUME_RETRIES) {
        fprintf(stderr,
                "BOINC: saved progress still cannot be resumed (%s); refusing "
                "after %u automatic recovery attempts\n",
                why, attempts);
        return -1;
    }
    if (recovery_count_write(r, attempts + 1)) return -1;

    fprintf(stderr,
            "BOINC: saved progress cannot be resumed (%s); automatic recovery "
            "%u/%u: discarding staging files and restarting this workunit\n",
            why, attempts + 1, BOINC_RESUME_RETRIES);
    for (unsigned i = 0; i < 4; i++) {
        if (!paths[i][0]) continue;
        if (remove(paths[i]) && errno != ENOENT) {
            perror(paths[i]);
            return -1;
        }
    }
    return 1;
}

static_assert(TUNED_BLOCKS_MAX == BENCH_BLOCKS_MAX, "tuned.h mirrors bench.h");
static_assert(TUNED_SS_BLOCK_MIN == SS_BLOCK_CUT_MIN, "tuned.h mirrors bench.h");
static_assert(TUNED_SS_BLOCK_MAX == SS_BLOCK_CUT_MAX, "tuned.h mirrors bench.h");
static_assert(TUNED_SS_WARP_MAX == SS_WARP_CUT_MAX, "tuned.h mirrors bench.h");
static_assert(TUNED_CARD_SS_WARP_CUT_SM89 > SS_BLOCK_CUT_MAX &&
              TUNED_CARD_SS_WARP_CUT_SM89 <= SS_WARP_CUT_MAX,
              "the sm_89 warp cut is above every block cut and within bounds");
static_assert(TUNED_CARD_FILL_BLOCKS <= BENCH_BLOCKS_MAX, "the card fill grid is within bounds");

/* What a saved entry can break that the judge (tuned_judge) is meant to have
 * ruled out. NULL when the configuration is sound. Run after the merge as an
 * assertion: a hit is a bug in tuned.c, and the run falls back to the
 * defaults rather than refusing, since a saved value never refuses a run. */
static const char *tuned_invalid(const bench_cfg_t *c, const cudaDeviceProp *prop)
{
    if (c->fill_blocks > prop->maxGridSize[0])
        return "the fill grid is above this card's grid limit";
    if (c->small_sieve && ss_warp_cut(c) <= ss_block_cut(c))
        return "the warp cut is not above the block cut";
    if (c->pipeline && c->fill_merge_cut && !c->fill_merge)
        return "--fill-merge-cut without the merge";
    if (c->pipeline && c->slab_fill_ahead > 0 && !c->q_pipeline)
        return "the slab fill ahead without --q-pipeline";
    if (c->slab_fill_blocks && c->slab_fill_ahead == 0)
        return "a slab fill-ahead grid with the slab fill ahead off";
    return NULL;
}

/* Saved tuning (tuned.h), at the device query: the first point that knows
 * both the card and the resolved configuration, and before the
 * --slab-fill-ahead default, which a saved entry overrides. Judges the entry
 * for this card and logI, applies what fits unless --no-tuned, and prints
 *   tuned: ...       what happened, in words (also into the run log)
 *   tuned: note: ... skipped knobs and drift, when there are any
 *   tuned-run: ...   the same for tune.sh, '|'-separated:
 *     card|cc|SMs|logI|J|region|side|alim|rlim|policy|maxgrid|maxblocks|
 *     status|would|overrides|path
 * so that tune.sh takes its key, its incumbent and its path from bench's own
 * rules instead of re-implementing them. *applied gets the TUNED_F_* of what
 * was applied, for the banner's [tuned] tags. */
static void tuned_step(bench_cfg_t *cfg, const cudaDeviceProp *prop,
                       int argc, char **argv, const char *path_arg,
                       int no_tuned, uint32_t alim, uint32_t rlim,
                       unsigned *applied, char *line, size_t nline)
{
    static const char *const STATUS[] = { "nofile", "badfile", "none", "declined", "apply" };
    char path[1024] = "", over[512], key[320], notes[1024];
    tuned_run_t run;
    tuned_verdict_t v;
    const bench_cfg_t pre = *cfg;
    *applied = 0;
    memset(&run, 0, sizeof run);
    memset(&v, 0, sizeof v);
    run.card = prop->name;
    run.cc_major = prop->major; run.cc_minor = prop->minor;
    run.sms = prop->multiProcessorCount; run.logI = cfg->logI;
    run.J = cfg->J; run.region = cfg->log_region; run.side = cfg->sq_side;
    run.alim = alim; run.rlim = rlim;
    run.pipeline = cfg->pipeline; run.q_pipeline = cfg->q_pipeline;
    run.small_sieve = cfg->small_sieve; run.fill_gate = cfg->fill_gate;
    run.fill_merge = cfg->fill_merge;
    run.ss_block_cut = (int)ss_block_cut(cfg);
    run.ss_warp_cut = (int)ss_warp_cut(cfg);
    run.max_grid = prop->maxGridSize[0];
    run.explicit_mask = tuned_explicit_mask(argc, argv);
    tuned_overrides(argc, argv, over, sizeof over);
    snprintf(key, sizeof key, "%s (sm_%d%d, %d SMs) at logI %d", prop->name,
             prop->major, prop->minor, prop->multiProcessorCount, cfg->logI);

    if (path_arg) snprintf(path, sizeof path, "%s", path_arg);
#ifndef HAVE_BOINC
    else if (tuned_default_path(path, sizeof path)) path[0] = 0;
#endif
    if (path[0]) tuned_lookup(path, &run, stderr, &v);
    else v.status = TUNED_NOFILE;

    notes[0] = 0;
    switch (v.status) {
    case TUNED_NOFILE:
        if (path[0])
            snprintf(line, nline, "tuned: none for %s (no file %s; bench/tune.sh"
                     " writes it)", key, path);
        else
#ifdef HAVE_BOINC
            snprintf(line, nline, "tuned: none (a BOINC build reads saved tuning"
                     " only from --tuned PATH)");
#else
            snprintf(line, nline, "tuned: none (neither XDG_CONFIG_HOME nor HOME"
                     " is set; --tuned PATH names a file)");
#endif
        break;
    case TUNED_BADFILE:
        snprintf(line, nline, "tuned: ignoring %s: %s", path, v.why);
        fprintf(stderr, "bench: warning: saved tuning %s ignored: %s\n", path, v.why);
        break;
    case TUNED_NONE:
        snprintf(line, nline, "tuned: none for %s in %s", key, path);
        break;
    case TUNED_DECLINED:
        snprintf(line, nline, "tuned: not using %s line %u for %s: %s", path,
                 v.e.line, key, v.why);
        break;
    default:
        if (!v.e.flags[0])
            snprintf(line, nline, "tuned: the defaults for %s: %s line %u found"
                     " nothing faster [%s]", key, path, v.e.line, v.e.note);
        else if (!v.applied[0])
            snprintf(line, nline, "tuned: nothing of %s line %u (%s) fits this"
                     " run [%s]", path, v.e.line, v.e.flags, v.e.note);
        else
            snprintf(line, nline, "tuned: %s %s for %s from %s line %u [%s]",
                     no_tuned ? "would apply (but --no-tuned)" : "applied",
                     v.applied, key, path, v.e.line, v.e.note);
        snprintf(notes, sizeof notes, "%s", v.notes);
        if (over[0]) {
            size_t k = strlen(notes);
            snprintf(notes + k, sizeof notes - k, "%sthis run also sets %s, which"
                     " saved entries are not tuned with", k ? "; " : "", over);
        }
        break;
    }
    /* Apply, and check what that leaves, before saying anything, so the
     * banner, the tuned-run line and the run log all describe the
     * configuration that runs. */
    if (v.status == TUNED_APPLY && !no_tuned && v.applied[0]) {
        const tuned_knobs_t *a = &v.apply;
        const char *bad;
        if (a->fill_blocks) { cfg->fill_blocks = a->fill_blocks; *applied |= TUNED_F_FILL_BLOCKS; }
        if (a->ss_block_cut) { cfg->ss_block_cut = (uint32_t)a->ss_block_cut; *applied |= TUNED_F_SS; }
        if (a->ss_warp_cut) { cfg->ss_warp_cut = (uint32_t)a->ss_warp_cut; *applied |= TUNED_F_SS; }
        if (a->fill_gate_shift >= 0) { cfg->fill_gate_shift = a->fill_gate_shift; *applied |= TUNED_F_GATE_SHIFT; }
        if (a->no_fill_merge) { cfg->fill_merge = 0; *applied |= TUNED_F_MERGE; }
        /* NOT when --sym suppressed it. --sym forbids --slab-fill-ahead (it
         * issues a side-1 sieve for a q the slab loop has not reached) and
         * pins it to 0 ABOVE this call, so without this guard a saved entry
         * carrying slab_fill_ahead=1 turns it straight back on and the band
         * dies with "internal error: --sym with --fill-ahead, ... still on"
         * before sieving a single q. tuned_invalid() has no sym rule, so it
         * does not catch this either. */
        if (a->slab_fill_ahead >= 0 && !(cfg->sym && cfg->sym_have)) {
            cfg->slab_fill_ahead = a->slab_fill_ahead;
            cfg->slab_fill_blocks = a->slab_fill_blocks;
            cfg->slab_fill_saved = 1;
            *applied |= TUNED_F_SFA;
        }
        cfg->tuned_nslab = v.e.nslab;
        if ((bad = tuned_invalid(cfg, prop)) != NULL) {
            fprintf(stderr, "bench: internal error: saved tuning %s left %s;"
                    " running on the defaults instead\n", v.applied, bad);
            *cfg = pre;
            *applied = 0;
            snprintf(line, nline, "tuned: not using %s line %u for %s: applying"
                     " %s left %s, an internal error; running on the defaults",
                     path, v.e.line, key, v.applied, bad);
            v.status = TUNED_DECLINED;
        }
    }
    printf("%s\n", line);
    if (notes[0]) printf("tuned: note: %s\n", notes);
    printf("tuned-run: %s|%d.%d|%d|%d|%u|%d|%d|%u|%u|%d|%d|%d|%s|%s|%s|%s\n",
           prop->name, prop->major, prop->minor, prop->multiProcessorCount,
           cfg->logI, cfg->J, cfg->log_region, cfg->sq_side, alim, rlim,
           TUNED_POLICY, prop->maxGridSize[0], prop->maxBlocksPerMultiProcessor,
           STATUS[v.status], v.status == TUNED_APPLY ? v.applied : "", over,
           path);
    if (notes[0]) {
        size_t k = strlen(line);
        snprintf(line + k, nline - k, "; note: %s", notes);
    }
}

/* Select and initialise the CUDA device (honouring BOINC assignment over
 * --device). Factored out so --auto calibration and normal startup share one
 * exact path without double-initialising the CUDA context. */
static int select_and_init_cuda_device(int *cuda_device_io, int blocking_sync,
                                       int *ndev_out)
{
    int cuda_device = *cuda_device_io;
    int ndev = 0;
    {
        const int boinc_device = bench_boinc_gpu_device();
        if (boinc_device >= 0) {
            if (cuda_device >= 0 && cuda_device != boinc_device)
                fprintf(stderr,
                        "BOINC: ignoring --device %d; the client assigned this"
                        " task CUDA device %d\n", cuda_device, boinc_device);
            cuda_device = boinc_device;
            fprintf(stderr, "BOINC: client assigned CUDA device %d\n",
                    cuda_device);
        }
#ifdef HAVE_BOINC
        else if (cuda_device < 0) {
            fprintf(stderr,
                    "BOINC: no usable GPU assignment in init_data.xml; using"
                    " CUDA's default device\n");
        }
#endif
    }
    *cuda_device_io = cuda_device;
    {
        const int selected_device = cuda_device >= 0 ? cuda_device : 0;
        cudaError_t err;

        err = cudaGetDeviceCount(&ndev);
        if (err != cudaSuccess) {
            fprintf(stderr, "bench: cannot enumerate CUDA devices: %s\n",
                    cudaGetErrorString(err));
            return 1;
        }
        if (ndev < 1) {
            fprintf(stderr, "bench: this process sees no CUDA device\n");
            return 1;
        }
        if (selected_device >= ndev) {
            fprintf(stderr,
                    "bench: CUDA device %d requested, but this process sees"
                    " only %d device%s (valid ordinals 0..%d).%s\n",
                    selected_device, ndev, ndev == 1 ? "" : "s", ndev - 1,
                    getenv("CUDA_VISIBLE_DEVICES")
                        ? " CUDA_VISIBLE_DEVICES is set, which renumbers"
                          " devices from 0."
                        : "");
            return 1;
        }

        if (blocking_sync) {
#if CUDART_VERSION >= 12000
            err = cudaInitDevice(selected_device,
                                 cudaDeviceScheduleBlockingSync,
                                 cudaInitDeviceFlagsAreValid);
            if (err != cudaSuccess) {
                fprintf(stderr,
                        "bench: cannot initialise CUDA device %d with blocking"
                        " synchronization: %s\n",
                        selected_device, cudaGetErrorString(err));
                return 1;
            }
#else
            if (selected_device == 0) {
                err = cudaSetDeviceFlags(cudaDeviceScheduleBlockingSync);
                if (err != cudaSuccess) {
                    fprintf(stderr,
                            "bench: cannot configure CUDA device 0 for blocking"
                            " synchronization: %s\n",
                            cudaGetErrorString(err));
                    return 1;
                }
            }
#endif
        }

        if (cuda_device >= 0 || blocking_sync) {
            err = cudaSetDevice(selected_device);
            if (err != cudaSuccess) {
                fprintf(stderr, "bench: cannot select CUDA device %d: %s\n",
                        selected_device, cudaGetErrorString(err));
                return 1;
            }
        }

#if CUDART_VERSION < 12000
        if (blocking_sync && selected_device != 0) {
            err = cudaSetDeviceFlags(cudaDeviceScheduleBlockingSync);
            if (err != cudaSuccess) {
                fprintf(stderr,
                        "bench: cannot configure CUDA device %d for blocking"
                        " synchronization: %s\n",
                        selected_device, cudaGetErrorString(err));
                return 1;
            }
        }
#endif
        if (blocking_sync) {
            unsigned int flags = 0;
            err = cudaGetDeviceFlags(&flags);
            if (err != cudaSuccess) {
                fprintf(stderr,
                        "bench: cannot verify CUDA scheduling flags for device"
                        " %d: %s\n",
                        selected_device, cudaGetErrorString(err));
                return 1;
            }
            if ((flags & cudaDeviceScheduleMask) !=
                cudaDeviceScheduleBlockingSync) {
                fprintf(stderr,
                        "bench: CUDA device %d did not retain blocking"
                        " synchronization flags (effective flags 0x%x)\n",
                        selected_device, flags);
                return 1;
            }
        }
    }
    *ndev_out = ndev;
    return 0;
}

static int auto_silence_stderr(void)
{
    fflush(stderr);
#ifdef _WIN32
    int saved = _dup(_fileno(stderr));
    int nul;
    if (saved < 0) return -1;
    nul = _open("NUL", _O_WRONLY);
    if (nul < 0) { _close(saved); return -1; }
    if (_dup2(nul, _fileno(stderr)) < 0) { _close(nul); _close(saved); return -1; }
    _close(nul);
    return saved;
#else
    int saved = dup(STDERR_FILENO);
    int nul;
    if (saved < 0) return -1;
    nul = open("/dev/null", O_WRONLY);
    if (nul < 0) { close(saved); return -1; }
    if (dup2(nul, STDERR_FILENO) < 0) { close(nul); close(saved); return -1; }
    close(nul);
    return saved;
#endif
}

static void auto_restore_stderr(int saved)
{
    if (saved < 0) return;
    fflush(stderr);
#ifdef _WIN32
    (void)_dup2(saved, _fileno(stderr));
    _close(saved);
#else
    (void)dup2(saved, STDERR_FILENO);
    close(saved);
#endif
}

/* Options that belong to the single-side/benchmark harness only, never to
 * --pipeline or --auto. Shared so both modes reject the exact same set up front
 * (and --auto rejects them BEFORE spending GPU calibration time). */
static int reject_harness_only_flags(int argc, char **argv,
                                     const bench_cfg_t *cfg,
                                     const char *mode_name)
{
    static const char *const harness_only[] = {
        "--fill-streams",
        "--record-bytes", "--mode", "--cells", "--apply-mode",
        "--stage", "--reps", "--verify", "--verify-only", "--side", "--dump", "--probe",
        "--survbits", "--other-bits", "--emit", "--emit-cof", "--td",
        "--ab-resieve", "--resieve-sweep", NULL
    };
    int nbad = 0;
    for (int i = 1; i < argc; i++)
        for (int k = 0; harness_only[k]; k++)
            if (!strcmp(argv[i], harness_only[k])) {
                fprintf(stderr, "bench %s: %s applies to the"
                        " benchmark harness, not the pipeline\n",
                        mode_name, argv[i]);
                nbad++;
            }
    if (nbad) {
        fprintf(stderr, "  drop %s to use them, or drop them.\n", mode_name);
        return 2;
    }
    if (cfg->norm_mode == NORM_CONST) {
        fprintf(stderr, "bench %s: --norm const applies to the"
                " benchmark harness, not the pipeline (use horner or interp)\n",
                mode_name);
        return 2;
    }
    return 0;
}

/* Estimate steady-state band wall time for short calibration probes.
 * Production drains the cofactor queue in full 131,072-record flushes; a 10-80 q
 * probe often finishes below one flush so an underfilled final flush's launch
 * latency and host sync overhead would otherwise inflate ms/q. */
static double probe_steady_wall_ms(const pipe_stats_t *st)
{
    const double flush_n = 131072.0;
    const double gpu_sat_n = 32768.0;
    if (!st) return 0.0;
    if (st->acc_wall_ms > 0.0) {
        double tail_est;
        if (st->cofac_tail_n == 0u || st->cofac_tail_ms <= 0.0) {
            tail_est = 0.0;
        } else if (st->cofac_inloop_ms > 0.0 && st->cofac_nseen > st->cofac_tail_n) {
            /* Observed >= 1 full steady-state in-loop flush: price the partial
             * tail at that exact measured ms/record. */
            const double rate = st->cofac_inloop_ms /
                                (double)(st->cofac_nseen - st->cofac_tail_n);
            tail_est = rate * (double)st->cofac_tail_n;
        } else {
            /* Sub-flush probe (<1 full flush): amortize GPU underfill below
             * saturation and host sync/writer overhead against a full flush. */
            const double frac_flush = fmin(1.0, (double)st->cofac_tail_n / flush_n);
            const double frac_gpu   = fmin(1.0, (double)st->cofac_tail_n / gpu_sat_n);
            const double dev_ms     = fmin(st->cofac_dev_ms, st->cofac_tail_ms);
            const double host_ovh   = st->cofac_tail_ms - dev_ms;
            tail_est = dev_ms * frac_gpu + host_ovh * frac_flush;
        }
        return st->acc_wall_ms + tail_est;
    }
    return st->complete_wall_ms;
}

/* Validate a resolved --auto plan's geometry against all hard pipeline
 * invariants (logI/J alignment, bkthresh floor/ceiling, region <= min(16, logI),
 * and explicit --slab-j shape). Called both before and after calibration. */
static int validate_auto_plan_geometry(const auto_plan_t *plan,
                                       int bkthresh_set, uint32_t bkthresh,
                                       uint32_t slab_j)
{
    if (plan->logI < 2 || plan->logI > 20) {
        fprintf(stderr, "bench --auto: logI=%d out of range [2, 20]\n", plan->logI);
        return 1;
    }
    if (!plan->J || !slab_rows_shape_ok(plan->logI, plan->J)) {
        fprintf(stderr,
                "bench --auto: geometry logI=%d J=%u is not aligned to the"
                " %u-position TD rank group\n",
                plan->logI, plan->J, (unsigned)SLAB_TD_GROUP_POS);
        return 1;
    }
    if (bkthresh_set) {
        if (bkthresh < (1u << plan->logI)) {
            fprintf(stderr, "--bkthresh %u is below I = 2^%d: the lattice walk"
                            " needs p >= I and would miss hits\n",
                    bkthresh, plan->logI);
            return 1;
        }
        if (plan->J > bkthresh) {
            fprintf(stderr, "--J %u is above --bkthresh %u\n", plan->J, bkthresh);
            return 1;
        }
    }
    if (!slab_region_ok(plan->log_region) || plan->log_region > 16 ||
        plan->log_region > plan->logI) {
        fprintf(stderr, "bench --auto: --region %d is invalid for logI=%d"
                        " (must be in [1, min(16, logI)])\n",
                plan->log_region, plan->logI);
        return 1;
    }
    if ((((uint64_t)1 << plan->logI) * (uint64_t)plan->J) %
        ((uint64_t)1 << plan->log_region) != 0) {
        fprintf(stderr, "bench --auto: I*J must divide evenly into 2^%d regions\n",
                plan->log_region);
        return 1;
    }
    if (slab_j) {
        const uint32_t eff_sj = slab_j < plan->J ? slab_j : plan->J;
        const uint32_t ajmax = slab_area_jmax(plan->logI);
        if (!eff_sj || eff_sj > ajmax || !slab_rows_shape_ok(plan->logI, eff_sj)) {
            fprintf(stderr,
                    "--slab-j %u is not a valid local slab shape for logI=%d\n",
                    slab_j, plan->logI);
            return 1;
        }
    }
    return 0;
}

/* Reusable factor-base cache across calibration probes whose FB parameters
 * (genlim, rlim, maxbits, bkthresh, p_fbbound, scales) are identical. */
typedef struct {
    int      valid;
    uint32_t genlim, rlim, bkthresh, p_fbbound;
    int      maxbits;
    double   scale, scale0;
    fb_t     fb1, fbs1, fb0, fbs0;
} auto_fb_cache_t;

static void auto_fb_cache_free(auto_fb_cache_t *c)
{
    if (!c) return;
    fb_free(&c->fb1); fb_free(&c->fbs1);
    fb_free(&c->fb0); fb_free(&c->fbs0);
    memset(c, 0, sizeof(*c));
}

/* Measure real GPU yield (rel/pair), steady-state wall time (ms/pair), and
 * steady-state VRAM for one candidate plan across up to 3 q points. Uses the
 * exact production defaults (fill, apply, cofactor, card tuning, maxbits,
 * bkthresh, fbbound, --fb1) so measured timings and VRAM match the run. */
static int auto_probe_candidate(const poly_t *POLY, const cudaDeviceProp *prop,
                                int argc, char **argv,
                                const char *tuned_path_arg, int no_tuned,
                                const bench_cfg_t *base_cfg,
                                int maxbits_set, int maxbits_arg,
                                int bkthresh_set, uint32_t bkthresh_arg,
                                int fbbound_set, uint32_t fbbound_arg,
                                int cof_rounds, uint32_t cof_budget,
                                int fill_gate_shift_set,
                                int sparse_apply_rows_set,
                                int scale_set, int scale0_set,
                                int allowance_set, int allowance0_set,
                                int lambda0_set, double lambda0,
                                int lambda1_set, double lambda1,
                                auto_fb_cache_t *fb_cache,
                                const auto_plan_t *cand,
                                const uint64_t *q_pts, int npts,
                                double deadline_ms,
                                auto_probe_point_t *pts_out, int *npts_out,
                                double *vram_used_out, double *fb_ms_out,
                                int *oom_out, int *degraded_out,
                                int *fb_fail_out, int *stopped_out)
{
    bench_cfg_t pcfg = *base_cfg;
    /* --sym OFF for every --auto probe, stated rather than inherited. A probe
     * builds its own generator and does NOT call sqgen_set_symmetry, so it
     * emits plain root order; under --sym a follower could then be sieved
     * before the leader whose snapshot it reads. Today sym_have is still 0
     * here because poly_symmetry runs later in bench_main_impl than the
     * calibration does -- safe by ORDERING ACCIDENT, and poly_symmetry is a
     * pure polynomial property that a future tidy-up would naturally hoist.
     * A probe measures time, so losing the orbit sharing costs it nothing. */
    pcfg.sym = 0;
    pcfg.sym_have = 0u;
    const uint32_t bkthresh = bkthresh_set ? bkthresh_arg : (1u << cand->logI);
    const int maxbits = maxbits_set ? maxbits_arg : cand->logI;
    const uint32_t p_fbbound = fbbound_set ? fbbound_arg : cand->alim;
    const uint32_t genlim = p_fbbound < cand->alim ? p_fbbound : cand->alim;
    int saved_nv = norm_verbose;
    int ok_pts = 0;
    double max_vram = 0.0;
    double est_ms_per_q = 0.0;
    int rc = -1;

    *npts_out = 0;
    *vram_used_out = 0.0;
    if (fb_ms_out) *fb_ms_out = 0.0;
    *oom_out = 0;
    if (degraded_out) *degraded_out = 0;
    if (fb_fail_out) *fb_fail_out = 0;
    *stopped_out = 0;

    if (!fb_cache || bkthresh < (1u << cand->logI) || cand->J > bkthresh ||
        !slab_region_ok(cand->log_region) || cand->log_region > 16 ||
        cand->log_region > cand->logI ||
        !slab_rows_shape_ok(cand->logI, cand->J) ||
        ((((uint64_t)1 << cand->logI) * (uint64_t)cand->J) %
         ((uint64_t)1 << cand->log_region)) != 0)
        return -1;
    if (base_cfg->slab_j) {
        const uint32_t eff_sj = base_cfg->slab_j < cand->J ? base_cfg->slab_j : cand->J;
        const uint32_t ajmax = slab_area_jmax(cand->logI);
        if (!eff_sj || eff_sj > ajmax || !slab_rows_shape_ok(cand->logI, eff_sj))
            return -1;
    }

    pcfg.pipeline = 1;
    pcfg.cofactor = 1;
    pcfg.td_verify = 0;
    pcfg.relations = NULL;
    pcfg.candidates = NULL;
    pcfg.logpath = NULL;
    pcfg.stopfile = NULL;
    pcfg.qlist = NULL;
    pcfg.resume = 0;
    pcfg.restart = 0;
    pcfg.target_rels = 0;
    pcfg.nq_max = 0;
    pcfg.verbose_q = 0;
    pcfg.sq_side = cand->sq_side;
    pcfg.logI = cand->logI;
    pcfg.J = cand->J;
    pcfg.log_region = cand->log_region;
    pcfg.fb_maxbits = maxbits;
    pcfg.lim0 = cand->rlim;
    pcfg.lim  = p_fbbound;
    pcfg.lpb0 = cand->lpbr;
    pcfg.lpb  = cand->lpba;
    pcfg.mfb0 = cand->mfbr;
    pcfg.mfb  = cand->mfba;

    /* Clear derived cofactor fields so each candidate picks its own ECM plan. */
    if (!pcfg.ecm_b1_set[0]) pcfg.ecm_b1[0] = 0;
    if (!pcfg.ecm_b1_set[1]) pcfg.ecm_b1[1] = 0;
    if (!pcfg.ecm_b2_set[0]) pcfg.ecm_b2[0] = 0;
    if (!pcfg.ecm_b2_set[1]) pcfg.ecm_b2[1] = 0;
    if (!pcfg.ecm_curves_set) pcfg.ecm_curves = 0;
    if (!pcfg.cof_abort_set) pcfg.cof_abort = 0;
    if (!base_cfg->cof_limbs0) pcfg.cof_limbs0 = 0;
    if (!base_cfg->cof_limbs)  pcfg.cof_limbs  = 0;

    /* Resolve geometry-dependent pipeline defaults identically to main(). */
    /* logI 16 is the card's call (FILL_ROWS_I16_MIN_SMS; bench.h). This path
     * is NOT the argument block: prop is already in hand, so it resolves here
     * and no FILL_ROWS_CARD sentinel ever exists in pcfg -- the readers just
     * below, and slab_fill_ahead further down, see a settled value. Keeping
     * the old logI-only rule here would have --auto calibrate its logI 16
     * candidates against a row tier the real run switches ON, which is the
     * one thing a calibration must not do. */
    if (pcfg.fill_rows < 0)
        pcfg.fill_rows = pcfg.logI <= 15 ? 4
                       : (pcfg.logI == 16 &&
                          prop->multiProcessorCount >= FILL_ROWS_I16_MIN_SMS)
                         ? 4 : 0;
    if (pcfg.resieve_rows < 0) pcfg.resieve_rows = (pcfg.fill_rows && pcfg.logI <= RESIEVE_ROWS_LOGI_MAX) ? 1 : 0;
    if (pcfg.fill_merge < 0)   pcfg.fill_merge   = (pcfg.fill_rows && !pcfg.fill_concurrent) ? 1 : 0;
    if (pcfg.fill_gate < 0)    pcfg.fill_gate    = (!pcfg.fill_concurrent) ? 1 : 0;
    if (pcfg.resieve_scan < 0) pcfg.resieve_scan = pcfg.fill_gate ? 1 : 0;
    if (pcfg.norm_gate < 0)    pcfg.norm_gate    = pcfg.fill_gate ? 1 : 0;
    if (pcfg.q_pipeline < 0)   pcfg.q_pipeline   = (!pcfg.fill_concurrent && !pcfg.qspan) ? 1 : 0;
    if (pcfg.fill_ahead < 0)   pcfg.fill_ahead   = pcfg.q_pipeline;
    if (pcfg.td_ahead < 0)     pcfg.td_ahead     = pcfg.q_pipeline;

    if (resolve_and_check_cofactor_config(&pcfg, cand->alim, cand->rlim,
                                          cof_rounds, cof_budget))
        return -1;

    {
        tuned_card_defaults_t card_def;
        unsigned tuned_applied = 0;
        char tuned_line[1024] = "";
        int saved_fd;
        tuned_card_defaults(prop->major, prop->minor, pcfg.logI,
                            (int)prop->l2CacheSize, &card_def);
        pcfg.ss_warp_cut_card = (uint32_t)card_def.ss_warp_cut;
        pcfg.fill_blocks_card = card_def.fill_blocks;
        saved_fd = bench_stdout_silence();
        tuned_step(&pcfg, prop, argc, argv, tuned_path_arg, no_tuned,
                   cand->alim, cand->rlim, &tuned_applied,
                   tuned_line, sizeof(tuned_line));
        bench_stdout_restore(saved_fd);

        /* The same L2 fill rules as the real run, through the same helper.
         *
         * An --auto probe that resolved these differently from the band it is
         * predicting would be measuring a configuration nothing will run --
         * the identical mismatch the three-pass design exists to prevent, one
         * level up. In particular l2_bytes MUST be set here: run_pipeline
         * re-derives the rules from the probe's own plan and reads it from
         * cfg, so leaving it 0 would silently probe with both rules off while
         * the real run has them on. */
        pcfg.l2_bytes = (size_t)(prop->l2CacheSize > 0 ? prop->l2CacheSize : 0);
        pcfg.fill_gate_shift_card =
            (!fill_gate_shift_set && !(tuned_applied & TUNED_F_GATE_SHIFT))
            ? card_def.fill_gate_shift : -1;
        {
            slab_plan_t fplan;
            const int have = slab_make_plan(pcfg.logI, pcfg.log_region, pcfg.J, 0u,
                                            pcfg.slab_j, &fplan) == 0;
            fill_rules_t in, out;
            in.gate_coarse = pcfg.fill_gate_coarse;
            in.passes      = pcfg.fill_passes;
            in.gate_shift  = pcfg.fill_gate_shift;
            in.gate_shift_from_card = pcfg.fill_gate_shift_default;
            pcfg.fill_gate_coarse_auto = (pcfg.fill_gate_coarse < 0);
            pcfg.fill_passes_auto      = (pcfg.fill_passes <= 0);
            fill_rules_for_plan(pcfg.logI, pcfg.log_region,
                                have ? (fplan.enabled ? fplan.jmax : (uint32_t)pcfg.J)
                                     : (uint32_t)pcfg.J,
                                pcfg.l2_bytes, have && fplan.enabled, pcfg.pipeline,
                                pcfg.fill_gate, pcfg.fill_gate_coarse_auto,
                                pcfg.fill_passes_auto, pcfg.fill_gate_shift_card,
                                FILL_GATE_SHIFT_DEFAULT, &in, &out);
            pcfg.fill_gate_coarse = out.gate_coarse;
            pcfg.fill_passes      = out.passes;
            pcfg.fill_gate_shift  = out.gate_shift;
            pcfg.fill_gate_shift_default = out.gate_shift_from_card;
        }
        if (pcfg.fill_s0_dyn < 0) {
            const int s0_grid_timed =
                fill_blocks_auto(&pcfg) == TUNED_CARD_FILL_BLOCKS &&
                (pcfg.fill_threads ? pcfg.fill_threads : FILL_THREADS_DEFAULT) ==
                    FILL_THREADS_DEFAULT;
            pcfg.fill_s0_dyn = (card_def.fill_s0_atomic && s0_grid_timed) ? 0 : 1;
        }
        if (pcfg.slab_fill_ahead < 0)
            pcfg.slab_fill_ahead = pcfg.q_pipeline && !pcfg.fill_rows &&
                                   card_def.slab_fill_ahead;
        {
            const int athr = pcfg.apply_threads ? pcfg.apply_threads : 512;
            const int sp_ok = (pcfg.logI >= SPARSE_APPLY_LOGI_MIN &&
                               pcfg.logI <= SPARSE_APPLY_LOGI_MAX &&
                               pcfg.log_region >= SPARSE_APPLY_REGION_MIN &&
                               pcfg.log_region <= pcfg.logI && athr == 512);
            if (pcfg.sparse_apply < 0)
                pcfg.sparse_apply = (pcfg.norm_gate && sp_ok && card_def.sparse_apply) ? 1 : 0;
            (void)sparse_apply_rows_set;
            if (pcfg.norm_mode < 0)
                pcfg.norm_mode = (card_def.norm_interp &&
                                  norm_interp_shape_ok(pcfg.logI, pcfg.log_region,
                                                       (uint32_t)athr))
                                     ? NORM_INTERP : NORM_HORNER;
        }
        if (pcfg.blocks == 0) {
            const uint64_t ab = (uint64_t)prop->multiProcessorCount * 6u;
            if (!ab || ab > BENCH_BLOCKS_MAX ||
                ab > (uint64_t)prop->maxGridSize[0])
                return -1;
            pcfg.blocks = (int)ab;
        } else if (pcfg.blocks > prop->maxGridSize[0]) {
            return -1;
        }
        if (fill_blocks_auto(&pcfg) > prop->maxGridSize[0])
            return -1;
    }

    /* Derive scale & allowance from the first real (q, rho) at q_pts[0]. */
    {
        sqgen_t *g0 = sqgen_create(POLY, pcfg.sq_side, q_pts[0], 0, 1);
        qsel_t first_q;
        qlat_t L0;
        norm_t N1, N0;
        poly_t P0 = *POLY;
        double m1, m0;
        if (!g0 || sqgen_next(g0, &first_q) <= 0 ||
            validate_qsel_or_report(&first_q, POLY, pcfg.sq_side,
                                    "bench --auto: probe special-q", 0)) {
            if (g0) sqgen_free(g0);
            return -1;
        }
        sqgen_free(g0);
        P0.deg = 1; P0.c[0] = P0.y0; P0.c[1] = P0.y1;
        for (int z = 2; z < BENCH_NCOEFF; z++) P0.c[z] = 0.0;
        norm_verbose = 0;
        qlat_build(&L0, first_q.q, first_q.rho, POLY->skew);
        norm_setup(&N1, POLY, &L0, pcfg.logI, pcfg.J, 1.0, pcfg.sq_side == 1);
        norm_setup(&N0, &P0,  &L0, pcfg.logI, pcfg.J, 1.0, pcfg.sq_side == 0);
        norm_verbose = saved_nv;
        m1 = (double)(N1.log2M - N1.bias);
        m0 = (double)(N0.log2M - N0.bias);
        if (!isfinite(m1) || !isfinite(m0) || m1 <= 0.0 || m0 <= 0.0) return -1;
        if (!scale_set)  pcfg.scale  = las_scale(m1);
        if (!scale0_set) pcfg.scale0 = las_scale(m0);
        if (pcfg.scale <= 0.0 || pcfg.scale0 <= 0.0) return -1;
        if (!allowance_set)
            pcfg.allowance = lambda1_set
                ? las_allowance(m1, pcfg.scale, lambda1, pcfg.lpb, pcfg.mfb)
                : sieve_allowance(m1, pcfg.scale, pcfg.mfb);
        if (!allowance0_set)
            pcfg.allowance0 = lambda0_set
                ? las_allowance(m0, pcfg.scale0, lambda0, pcfg.lpb0, pcfg.mfb0)
                : sieve_allowance(m0, pcfg.scale0, pcfg.mfb0);
    }

    /* Build (or reuse cached) factor bases for all probe points of this
     * candidate, mirroring production's --fb1, --fbbound, --maxbits, and
     * --bkthresh handling. */
    {
        const int cache_hit = fb_cache->valid &&
                              fb_cache->genlim == genlim &&
                              fb_cache->rlim == cand->rlim &&
                              fb_cache->maxbits == maxbits &&
                              fb_cache->bkthresh == bkthresh &&
                              fb_cache->p_fbbound == p_fbbound &&
                              fabs(fb_cache->scale - pcfg.scale) <= 1e-12 &&
                              fabs(fb_cache->scale0 - pcfg.scale0) <= 1e-12;
        if (!cache_hit) {
            const double fb_t0 = bench_monotonic_ms();
            int saved_fd = bench_stdout_silence();
            int fb_rc;
            wd_phase("auto.probe_fb");
            auto_fb_cache_free(fb_cache);
            if (base_cfg->cadofb) {
                fb_rc = fb_load_cado(base_cfg->cadofb, pcfg.scale, &fb_cache->fb1);
            } else {
                fb_rc = afb_build_gpu(POLY, genlim, maxbits, pcfg.scale,
                                      -1, 0, 0, &fb_cache->fb1);
            }
            if (fb_rc == 0) fb_rc = fb_split_small(&fb_cache->fb1, bkthresh, &fb_cache->fbs1);
            if (fb_rc == 0) fb_rc = fb_restrict(&fb_cache->fb1, bkthresh, p_fbbound);
            if (fb_rc == 0) fb_rc = rfb_build(POLY, cand->rlim, maxbits, pcfg.scale0, &fb_cache->fb0);
            if (fb_rc == 0) fb_rc = fb_fill_logp(&fb_cache->fb0, pcfg.scale0);
            if (fb_rc == 0) fb_rc = fb_split_small(&fb_cache->fb0, bkthresh, &fb_cache->fbs0);
            if (fb_rc == 0) fb_rc = fb_restrict(&fb_cache->fb0, bkthresh, cand->rlim);
            bench_stdout_restore(saved_fd);
            if (fb_ms_out) *fb_ms_out = bench_monotonic_ms() - fb_t0;
            if (fb_rc != 0) {
                auto_fb_cache_free(fb_cache);
                if (fb_fail_out) *fb_fail_out = 1;
                rc = -4;
                goto cleanup;
            }
            fb_cache->valid     = 1;
            fb_cache->genlim    = genlim;
            fb_cache->rlim      = cand->rlim;
            fb_cache->maxbits   = maxbits;
            fb_cache->bkthresh  = bkthresh;
            fb_cache->p_fbbound = p_fbbound;
            fb_cache->scale     = pcfg.scale;
            fb_cache->scale0    = pcfg.scale0;
        }
    }

    for (int k = 0; k < npts; k++) {
        uint32_t nq_want;
        sqgen_t *qgen;
        qsel_t ql0;
        pipe_stats_t st = {0};
        int saved_fd, prc;
        const double rem_ms = deadline_ms - bench_monotonic_ms();

        /* Enforce --probe-seconds strictly even before the first point if the
         * factor-base build already consumed the budget. */
        if (rem_ms <= 0.0)
            break;

        if (est_ms_per_q > 0.0) {
            const double slice_ms = fmin(1800.0, fmax(120.0, rem_ms / (double)(npts - k)));
            const int ab = autoparam_ij_to_area(cand->logI, cand->J);
            long nmin = (ab <= 29) ? 16 : (ab <= 31 ? 12 : 10);
            const long n_slice = (long)(slice_ms / est_ms_per_q);
            const long n_hard = (long)(rem_ms / est_ms_per_q);
            long n = n_slice;
            if (n_hard < 1) break;
            if (n_slice < nmin) nmin = (n_slice < 2) ? 2 : n_slice;
            if (n < nmin) n = nmin;
            if (n > 64) n = 64;
            if (n > n_hard) n = n_hard;
            nq_want = (uint32_t)n;
        } else {
            const int ab = autoparam_ij_to_area(cand->logI, cand->J);
            nq_want = (ab >= 32) ? 6u : (ab >= 30 ? 10u : 16u);
            if (rem_ms < 2500.0 && nq_want > 4u) nq_want = 4u;
            if (rem_ms < 800.0  && nq_want > 2u) nq_want = 2u;
        }

        qgen = sqgen_create(POLY, pcfg.sq_side, q_pts[k], 0, nq_want);
        if (!qgen) break;
        if (sqgen_next(qgen, &ql0) <= 0 ||
            validate_qsel_or_report(&ql0, POLY, pcfg.sq_side,
                                    "bench --auto: probe special-q", 0)) {
            sqgen_free(qgen);
            continue;
        }
        pcfg.qmin = ql0.q;
        pcfg.qmax = 0;
        pcfg.nq_max = nq_want;
        pcfg.probe_stats = &st;
        norm_verbose = 0;
        wd_phase("auto.probe");
        saved_fd = bench_stdout_silence();
        {
            int saved_err = auto_silence_stderr();
            prc = run_pipeline(&fb_cache->fb1, &fb_cache->fbs1,
                               &fb_cache->fb0, &fb_cache->fbs0,
                               &ql0, 1u, qgen, POLY, &pcfg);
            auto_restore_stderr(saved_err);
        }
        bench_stdout_restore(saved_fd);
        norm_verbose = saved_nv;
        sqgen_free(qgen);

        if (st.stopped) {
            *stopped_out = 1;
            rc = 2;
            goto cleanup;
        }
        if (st.oom) {
            *oom_out = 1;
            rc = -2;
            goto cleanup;
        }
        if (st.degraded || st.nslab_skipped > 0 || st.nq_lost > 0) {
            if (degraded_out) *degraded_out = 1;
            rc = -3;
            goto cleanup;
        }
        if (st.capped || prc != PIPE_RC_OK || st.nq_done == 0 ||
            st.complete_wall_ms <= 0.0) {
            break;
        }

        {
            double steady_ms = probe_steady_wall_ms(&st);
            double mpq = steady_ms / (double)st.nq_done;
            if (st.vram_used_gb > max_vram) max_vram = st.vram_used_gb;
            est_ms_per_q = mpq;

            /* If the first fast pilot took < 250 ms (e.g. C135 at ~2.5 ms/q),
             * immediately take a slightly wider sample at q_pts[0] to cut
             * Poisson variance while staying strictly within the remaining budget. */
            if (k == 0 && st.complete_wall_ms < 250.0) {
                const double rem2 = deadline_ms - bench_monotonic_ms();
                if (rem2 > 1200.0) {
                    const double budget2 = fmin(900.0, rem2 * 0.4);
                    long n2 = (long)(budget2 / fmax(mpq, 0.2));
                    if (n2 > 80) n2 = 80;
                    if (n2 > (long)nq_want + 10) {
                        sqgen_t *g2 = sqgen_create(POLY, pcfg.sq_side, q_pts[0], 0, (uint32_t)n2);
                        qsel_t ql2;
                        pipe_stats_t st2 = {0};
                        if (g2 && sqgen_next(g2, &ql2) > 0 &&
                            !validate_qsel_or_report(&ql2, POLY, pcfg.sq_side,
                                                     "bench --auto: probe special-q", 0)) {
                            pcfg.qmin = ql2.q;
                            pcfg.nq_max = (uint32_t)n2;
                            pcfg.probe_stats = &st2;
                            norm_verbose = 0;
                            saved_fd = bench_stdout_silence();
                            {
                                int saved_err = auto_silence_stderr();
                                prc = run_pipeline(&fb_cache->fb1, &fb_cache->fbs1,
                                                   &fb_cache->fb0, &fb_cache->fbs0,
                                                   &ql2, 1u, g2, POLY, &pcfg);
                                auto_restore_stderr(saved_err);
                            }
                            bench_stdout_restore(saved_fd);
                            norm_verbose = saved_nv;
                            if (st2.stopped) { sqgen_free(g2); *stopped_out = 1; rc = 2; goto cleanup; }
                            if (st2.oom)     { sqgen_free(g2); *oom_out = 1;     rc = -2; goto cleanup; }
                            if (st2.degraded || st2.nslab_skipped > 0 || st2.nq_lost > 0) {
                                sqgen_free(g2);
                                if (degraded_out) *degraded_out = 1;
                                rc = -3;
                                goto cleanup;
                            }
                            if (!st2.capped && prc == PIPE_RC_OK &&
                                st2.nq_done > 0 && st2.complete_wall_ms > 0.0) {
                                st = st2;
                                steady_ms = probe_steady_wall_ms(&st);
                                mpq = steady_ms / (double)st.nq_done;
                                if (st.vram_used_gb > max_vram) max_vram = st.vram_used_gb;
                                est_ms_per_q = mpq;
                            }
                        }
                        if (g2) sqgen_free(g2);
                    }
                }
            }

            pts_out[ok_pts].q            = q_pts[k];
            pts_out[ok_pts].nq_done      = st.nq_done;
            pts_out[ok_pts].nrel         = st.nrel;
            pts_out[ok_pts].rel_per_pair = (double)st.nrel / (double)st.nq_done;
            pts_out[ok_pts].ms_per_pair  = mpq;
            ok_pts++;
        }
    }

    *npts_out = ok_pts;
    *vram_used_out = max_vram;
    rc = (ok_pts > 0) ? 0 : -1;

cleanup:
    norm_verbose = saved_nv;
    return rc;
}

static uint64_t auto_q_floor(const poly_t *POLY, const auto_plan_t *cand)
{
    const uint32_t lim_sq = cand->sq_side ? cand->alim : cand->rlim;
    double qf = (double)lim_sq * 0.08;
    if (POLY && POLY->skew > 2.0e6 && 0.25 * POLY->skew > qf)
        qf = 0.25 * POLY->skew;
    if (qf < 500000.0) qf = 500000.0;
    return (uint64_t)qf;
}

static void build_probe_qpts(const poly_t *POLY, const auto_plan_t *cand,
                             const auto_pins_t *pins,
                             uint64_t q_pts[3], int *npts)
{
    const uint64_t qcap = 0xFFFFFF00ULL - 1000000ULL;
    const uint64_t qfl = auto_q_floor(POLY, cand);
    const double hi_mult = cand->poly.is_snfs ? 6.5 : 5.5;
    uint64_t q0 = cand->qmin ? cand->qmin : 5000000ULL;
    if (!pins->qrange_set && q0 < qfl) q0 = qfl;
    if (q0 > qcap / 2ULL) q0 = qcap / 2ULL;

    if (pins->qrange_set && pins->qmax > pins->qmin) {
        const uint64_t qlo = pins->qmin >= 2ULL ? pins->qmin : 2ULL;
        if (pins->qmax <= qlo) {
            q_pts[0] = qlo;
            *npts = 1;
            return;
        }
        const double r = (double)pins->qmax / (double)qlo;
        q_pts[0] = qlo;
        if (r > 1.3) {
            q_pts[1] = (uint64_t)((double)qlo * sqrt(r));
            q_pts[2] = (uint64_t)((double)qlo + 0.88 * (double)(pins->qmax - qlo));
            *npts = 3;
        } else {
            *npts = 1;
        }
        return;
    }

    q_pts[0] = q0;
    q_pts[1] = (uint64_t)fmin((double)q0 * 2.5, (double)qcap);
    q_pts[2] = (uint64_t)fmin((double)q0 * hi_mult, (double)qcap);
    if (q_pts[1] <= q_pts[0] + 10000ULL) {
        *npts = 1;
    } else if (q_pts[2] <= q_pts[1] + 10000ULL) {
        *npts = 2;
    } else {
        *npts = 3;
    }
}

static void print_probe_row(const auto_plan_t *cand,
                            const auto_probe_point_t *pts, int npts,
                            const auto_window_fit_t *fit, double max_span,
                            double vram_gb, int has_target)
{
    printf("    logI=%d J=%u (2^%d, lpb %u/%u mfb %u/%u): ",
           cand->logI, cand->J, autoparam_ij_to_area(cand->logI, cand->J),
           cand->lpbr, cand->lpba, cand->mfbr, cand->mfba);
    for (int k = 0; k < npts; k++) {
        printf("%s%.1f@%.1fM", k ? ", " : "",
               pts[k].rel_per_pair, (double)pts[k].q / 1e6);
    }
    printf(" rel/q");
    if (has_target && fit) {
        if (fit->feasible) {
            double s = fit->est_seconds;
            if (s < 120.0)
                printf(" | q %.1f-%.1fM (%.1fx) | ~%.0fs",
                       (double)fit->qmin / 1e6, (double)fit->qmax / 1e6,
                       fit->span, s);
            else if (s < 7200.0)
                printf(" | q %.1f-%.1fM (%.1fx) | ~%.1fm",
                       (double)fit->qmin / 1e6, (double)fit->qmax / 1e6,
                       fit->span, s / 60.0);
            else if (s < 172800.0)
                printf(" | q %.1f-%.1fM (%.1fx) | ~%.1fh",
                       (double)fit->qmin / 1e6, (double)fit->qmax / 1e6,
                       fit->span, s / 3600.0);
            else
                printf(" | q %.1f-%.1fM (%.1fx) | ~%.2fd",
                       (double)fit->qmin / 1e6, (double)fit->qmax / 1e6,
                       fit->span, s / 86400.0);
        } else {
            printf(" | >%.1fx span (%.0f%% of target in %.1f-%.1fM)",
                   max_span,
                   fit->target_rels ? 100.0 * fit->est_rels / (double)fit->target_rels : 0.0,
                   (double)fit->qmin / 1e6, (double)fit->qmax / 1e6);
        }
    }
    if (vram_gb > 0.0) printf(" | VRAM %.2f GB", vram_gb);
    printf("\n");
    fflush(stdout);
}

/* Live GPU calibration loop: probes the analytical candidate (with OOM
 * backoff) and, within probe_budget_s, tests the most promising 1-bit area
 * neighbor (smaller area when span has headroom, uncapped mfb or +1 area bit
 * when span-starved). Returns 0 on success, 2 on Ctrl-C stop, -1 on failure. */
static int auto_calibrate_gpu(const poly_t *POLY, const auto_pins_t *pins,
                              const cudaDeviceProp *prop,
                              const auto_gpu_info_t *gpu,
                              int argc, char **argv,
                              const char *tuned_path_arg, int no_tuned,
                              const bench_cfg_t *base_cfg,
                              int maxbits_set, int maxbits_arg,
                              int bkthresh_set, uint32_t bkthresh_arg,
                              int fbbound_set, uint32_t fbbound_arg,
                              int cof_rounds, uint32_t cof_budget,
                              int fill_gate_shift_set,
                              int sparse_apply_rows_set,
                              int scale_set, int scale0_set,
                              int allowance_set, int allowance0_set,
                              int lambda0_set, double lambda0,
                              int lambda1_set, double lambda1,
                              double probe_budget_s,
                              auto_plan_t *plan)
{
    const double t0 = bench_monotonic_ms();
    const double deadline = t0 + probe_budget_s * 1000.0;
    const int has_target = (plan->target_rels > 0);
    const double max_span = autoparam_max_span(plan->poly.is_snfs);
    auto_plan_t best_plan = *plan;
    auto_window_fit_t best_fit;
    auto_fb_cache_t fb_cache;
    double best_vram = 0.0;
    double last_fb_ms = 0.0;
    int have_best = 0;
    int oom_reduced = 0;
    int degraded_reduced = 0;
    int last_fb_failed = 0;
    auto_plan_t last_oom_cand = *plan;
    int cal_rc = 0;

    memset(&best_fit, 0, sizeof(best_fit));
    memset(&fb_cache, 0, sizeof(fb_cache));
    plan->cal_attempted = 1;
    wd_phase("auto.calibrate");
    printf("\n=== auto GPU calibration (budget %.0fs on %s) ===\n",
           probe_budget_s, gpu->name);
    fflush(stdout);

    /* Probe 1: analytical candidate (with automatic OOM / degraded / FB-OOM backoff if unpinned). */
    {
        auto_plan_t cand = *plan;
        for (int attempt = 0; attempt < 5; attempt++) {
            uint64_t q_pts[3];
            auto_probe_point_t pts[3];
            int npts = 0, got_pts = 0, oom = 0, degraded = 0, fb_fail = 0, stopped = 0;
            double vram = 0.0, fb_ms = 0.0;
            int pr;

            if (attempt > 0 && bench_monotonic_ms() + last_fb_ms + 1000.0 >= deadline)
                break;

            build_probe_qpts(POLY, &cand, pins, q_pts, &npts);
            pr = auto_probe_candidate(POLY, prop, argc, argv, tuned_path_arg,
                                      no_tuned, base_cfg,
                                      maxbits_set, maxbits_arg,
                                      bkthresh_set, bkthresh_arg,
                                      fbbound_set, fbbound_arg,
                                      cof_rounds, cof_budget,
                                      fill_gate_shift_set, sparse_apply_rows_set,
                                      scale_set, scale0_set,
                                      allowance_set, allowance0_set,
                                      lambda0_set, lambda0, lambda1_set, lambda1,
                                      &fb_cache, &cand, q_pts, npts, deadline,
                                      pts, &got_pts, &vram, &fb_ms,
                                      &oom, &degraded, &fb_fail, &stopped);
            if (fb_ms > last_fb_ms) last_fb_ms = fb_ms;
            if (stopped) { cal_rc = 2; goto done; }
            if (fb_fail) {
                last_fb_failed = 1;
                if (base_cfg->cadofb) {
                    printf("    failed to load --fb1 during calibration probe\n");
                    fflush(stdout);
                    break;
                }
                if (cand.src_alim == AUTO_SRC_AUTO && cand.alim > 40000000u) {
                    printf("    logI=%d J=%u rlim=%u alim=%u: factor-base build failed"
                           " (likely out of memory); stepping lims down\n",
                           cand.logI, cand.J, cand.rlim, cand.alim);
                    fflush(stdout);
                    cand.alim = (uint32_t)(cand.alim * 3ull / 4ull);
                    if (cand.src_rlim == AUTO_SRC_AUTO && cand.rlim > 30000000u)
                        cand.rlim = (uint32_t)(cand.rlim * 3ull / 4ull);
                    oom_reduced = 1;
                    last_oom_cand = cand;
                    continue;
                }
                printf("    logI=%d J=%u rlim=%u alim=%u: factor-base build failed\n",
                       cand.logI, cand.J, cand.rlim, cand.alim);
                fflush(stdout);
                break;
            }
            if (oom || degraded) {
                const int can_area = (!pins->logI_set && !pins->J_set &&
                                      autoparam_ij_to_area(cand.logI, cand.J) > 21);
                const int can_lim  = (oom && cand.src_alim == AUTO_SRC_AUTO &&
                                      cand.alim > 40000000u);
                int stepped = 0;

                if (oom)
                    printf("    logI=%d J=%u rlim=%u alim=%u: out of VRAM; stepping down\n",
                           cand.logI, cand.J, cand.rlim, cand.alim);
                else
                    printf("    logI=%d J=%u: degraded/skipped slabs during probe; stepping area down\n",
                           cand.logI, cand.J);
                fflush(stdout);

                /* Prefer stepping slab area down on even attempts (biggest VRAM
                 * win per step and relieves bucket pressure), interleaving lim
                 * trims on odd OOM attempts so neither knob starves the other. */
                if (can_area && (!can_lim || (attempt % 2) == 0)) {
                    const int ab = autoparam_ij_to_area(cand.logI, cand.J);
                    int reg = cand.log_region;
                    autoparam_area_to_ij(ab - 1, &cand.logI, &cand.J, &reg);
                    if (!pins->region_set) cand.log_region = reg;
                    else if (cand.log_region > cand.logI) cand.log_region = cand.logI;
                    stepped = 1;
                } else if (can_lim) {
                    cand.alim = (uint32_t)(cand.alim * 3ull / 4ull);
                    if (cand.src_rlim == AUTO_SRC_AUTO && cand.rlim > 30000000u)
                        cand.rlim = (uint32_t)(cand.rlim * 3ull / 4ull);
                    stepped = 1;
                } else if (can_area) {
                    const int ab = autoparam_ij_to_area(cand.logI, cand.J);
                    int reg = cand.log_region;
                    autoparam_area_to_ij(ab - 1, &cand.logI, &cand.J, &reg);
                    if (!pins->region_set) cand.log_region = reg;
                    else if (cand.log_region > cand.logI) cand.log_region = cand.logI;
                    stepped = 1;
                }
                if (stepped) {
                    if (oom) oom_reduced = 1;
                    else     degraded_reduced = 1;
                    last_oom_cand = cand;
                    continue;
                }
                break;
            }
            if (pr == 0 && got_pts > 0) {
                auto_window_fit_t fit;
                memset(&fit, 0, sizeof(fit));
                if (has_target) {
                    const uint64_t q_floor = auto_q_floor(POLY, &cand);
                    autoparam_fit_window(pts, got_pts,
                                         pins->qrange_set, pins->qmin, q_floor,
                                         cand.lpbr, cand.lpba, cand.mfbr, cand.mfba,
                                         cand.rlim, cand.alim,
                                         cand.poly.d_eff, cand.poly.free_rel_density,
                                         pins->target_rels_set, pins->target_rels,
                                         max_span, &fit);
                }
                print_probe_row(&cand, pts, got_pts, has_target ? &fit : NULL,
                                max_span, vram, has_target);
                if (cand.logI != plan->logI) cand.src_logI = AUTO_SRC_CALIBRATED;
                if (cand.J != plan->J)       cand.src_J    = AUTO_SRC_CALIBRATED;
                if (cand.log_region != plan->log_region)
                    cand.src_region = AUTO_SRC_CALIBRATED;
                if (cand.alim != plan->alim) cand.src_alim = AUTO_SRC_CALIBRATED;
                if (cand.rlim != plan->rlim) cand.src_rlim = AUTO_SRC_CALIBRATED;
                best_plan = cand;
                best_fit = fit;
                best_vram = vram;
                have_best = 1;
            }
            break;
        }
    }

    if (!have_best) {
        if (oom_reduced || degraded_reduced) {
            if (last_oom_cand.logI != plan->logI) last_oom_cand.src_logI = AUTO_SRC_CALIBRATED;
            if (last_oom_cand.J != plan->J)       last_oom_cand.src_J    = AUTO_SRC_CALIBRATED;
            if (last_oom_cand.log_region != plan->log_region)
                last_oom_cand.src_region = AUTO_SRC_CALIBRATED;
            if (last_oom_cand.alim != plan->alim) last_oom_cand.src_alim = AUTO_SRC_CALIBRATED;
            if (last_oom_cand.rlim != plan->rlim) last_oom_cand.src_rlim = AUTO_SRC_CALIBRATED;
            *plan = last_oom_cand;
            plan->cal_attempted = 1;
            plan->est_vram_gb = autoparam_estimate_vram_gb(
                plan->logI, plan->J, plan->log_region, plan->rlim, plan->alim, 0);
            snprintf(plan->note, sizeof(plan->note),
                     "calibration probes hit %s; kept stepped-down geometry logI=%d J=%u rlim=%u alim=%u",
                     oom_reduced ? "VRAM/FB memory limit" : "slab degradation",
                     plan->logI, plan->J, plan->rlim, plan->alim);
            printf("    calibration probes hit %s; keeping stepped-down plan"
                   " (logI=%d J=%u rlim=%u alim=%u)\n",
                   oom_reduced ? "VRAM/FB memory limit" : "slab degradation",
                   plan->logI, plan->J, plan->rlim, plan->alim);
        } else if (last_fb_failed) {
            printf("    factor-base build failed during calibration; keeping analytical plan\n");
        } else if (bench_monotonic_ms() >= deadline) {
            printf("    calibration probe could not complete within budget; keeping analytical plan\n");
        } else {
            printf("    calibration probe failed; keeping analytical plan\n");
        }
        plan->cal_wall_s = (bench_monotonic_ms() - t0) / 1000.0;
        goto done;
    }

    /* Probe 2 (optional refinement within remaining time budget). */
    if (has_target && bench_monotonic_ms() + 2000.0 < deadline) {
        auto_plan_t alt = best_plan;
        const int best_area = autoparam_ij_to_area(best_plan.logI, best_plan.J);
        int alt_area = best_area;
        int have_alt = 0;
        int alt_changes_fb = 0;

        if (!best_fit.feasible) {
            /* Window-starved (>max_span): try uncapping 3LP mfb=96 first
             * (reuses cached factor bases at 0 ms rebuild cost), else step up
             * +1 bit on the wide-rectangle area ladder. */
            const int alg_capped = (alt.src_mfba == AUTO_SRC_AUTO &&
                                    alt.lpba >= 34u && alt.mfba == 96u &&
                                    pins->cf_lmax >= 4);
            const int rat_capped = (alt.src_mfbr == AUTO_SRC_AUTO &&
                                    alt.lpbr >= 34u && alt.mfbr == 96u &&
                                    pins->cf_lmax >= 4);
            if (alg_capped) {
                uint32_t m = 3u * alt.lpba - 4u;
                if (m > 127u) m = 127u;
                alt.mfba = m;
                alt.src_mfba = AUTO_SRC_CALIBRATED;
                have_alt = 1;
            } else if (rat_capped) {
                uint32_t m = 3u * alt.lpbr - 4u;
                if (m > 127u) m = 127u;
                alt.mfbr = m;
                alt.src_mfbr = AUTO_SRC_CALIBRATED;
                have_alt = 1;
            } else if (!pins->logI_set && !pins->J_set && best_area < 34) {
                int nI = alt.logI, reg = alt.log_region;
                uint32_t nJ = alt.J;
                alt_area = best_area + 1;
                autoparam_area_to_ij(alt_area, &nI, &nJ, &reg);
                if (pins->region_set) reg = alt.log_region;
                if (reg <= nI &&
                    (!bkthresh_set || (bkthresh_arg >= (1u << nI) && nJ <= bkthresh_arg)) &&
                    (!base_cfg->slab_j ||
                     ((base_cfg->slab_j < nJ ? base_cfg->slab_j : nJ) <= slab_area_jmax(nI) &&
                      slab_rows_shape_ok(nI, base_cfg->slab_j < nJ ? base_cfg->slab_j : nJ)))) {
                    alt.logI = nI;
                    alt.J = nJ;
                    alt.log_region = reg;
                    if (!pins->qrange_set && best_fit.qmin)
                        alt.qmin = (uint64_t)((double)best_fit.qmin * 0.58);
                    have_alt = 1;
                    alt_changes_fb = 1;
                }
            }
        } else if (!pins->logI_set && !pins->J_set &&
                   (bench_monotonic_ms() - t0) < 0.65 * probe_budget_s * 1000.0) {
            /* Feasible: check -1 area bit whenever span has headroom (cuda-sieve
             * likes smaller areas with wider ranges), or +1 area bit when span
             * is right against the ceiling. */
            if (best_fit.span < max_span * 0.80 && best_area > 21) {
                int nI = alt.logI, reg = alt.log_region;
                uint32_t nJ = alt.J;
                alt_area = best_area - 1;
                autoparam_area_to_ij(alt_area, &nI, &nJ, &reg);
                if (pins->region_set) reg = alt.log_region;
                if (reg <= nI &&
                    (!base_cfg->slab_j ||
                     ((base_cfg->slab_j < nJ ? base_cfg->slab_j : nJ) <= slab_area_jmax(nI) &&
                      slab_rows_shape_ok(nI, base_cfg->slab_j < nJ ? base_cfg->slab_j : nJ)))) {
                    alt.logI = nI;
                    alt.J = nJ;
                    alt.log_region = reg;
                    if (!pins->qrange_set && best_fit.qmin)
                        alt.qmin = (uint64_t)((double)best_fit.qmin * 1.65);
                    have_alt = 1;
                    alt_changes_fb = 1;
                }
            } else if (best_fit.span >= max_span * 0.92 && best_area < 34) {
                int nI = alt.logI, nreg = alt.log_region;
                uint32_t nJ = alt.J;
                autoparam_area_to_ij(best_area + 1, &nI, &nJ, &nreg);
                if (pins->region_set) nreg = alt.log_region;
                const double est_v = autoparam_estimate_vram_gb(
                    nI, nJ, nreg, alt.rlim, alt.alim, 0);
                if (nreg <= nI && est_v < 0.90 * gpu->total_vram_gb &&
                    (!bkthresh_set || (bkthresh_arg >= (1u << nI) && nJ <= bkthresh_arg)) &&
                    (!base_cfg->slab_j ||
                     ((base_cfg->slab_j < nJ ? base_cfg->slab_j : nJ) <= slab_area_jmax(nI) &&
                      slab_rows_shape_ok(nI, base_cfg->slab_j < nJ ? base_cfg->slab_j : nJ)))) {
                    alt_area = best_area + 1;
                    alt.logI = nI;
                    alt.J = nJ;
                    alt.log_region = nreg;
                    if (!pins->qrange_set && best_fit.qmin)
                        alt.qmin = (uint64_t)((double)best_fit.qmin * 0.58);
                    have_alt = 1;
                    alt_changes_fb = 1;
                }
            }
        }

        if (have_alt &&
            (!alt_changes_fb || bench_monotonic_ms() + last_fb_ms + 2000.0 < deadline)) {
            uint64_t q_pts[3];
            auto_probe_point_t pts[3];
            int npts = 0, got_pts = 0, oom = 0, degraded = 0, fb_fail = 0, stopped = 0;
            double vram = 0.0;
            int pr;

            build_probe_qpts(POLY, &alt, pins, q_pts, &npts);
            pr = auto_probe_candidate(POLY, prop, argc, argv, tuned_path_arg,
                                      no_tuned, base_cfg,
                                      maxbits_set, maxbits_arg,
                                      bkthresh_set, bkthresh_arg,
                                      fbbound_set, fbbound_arg,
                                      cof_rounds, cof_budget,
                                      fill_gate_shift_set, sparse_apply_rows_set,
                                      scale_set, scale0_set,
                                      allowance_set, allowance0_set,
                                      lambda0_set, lambda0, lambda1_set, lambda1,
                                      &fb_cache, &alt, q_pts, npts, deadline,
                                      pts, &got_pts, &vram, NULL,
                                      &oom, &degraded, &fb_fail, &stopped);
            if (stopped) { cal_rc = 2; goto done; }
            if (oom || fb_fail) {
                printf("    logI=%d J=%u: does not fit GPU VRAM / FB build failed (skipping)\n",
                       alt.logI, alt.J);
            } else if (degraded) {
                printf("    logI=%d J=%u: degraded/skipped slabs (skipping)\n",
                       alt.logI, alt.J);
            } else if (pr == 0 && got_pts > 0) {
                auto_window_fit_t fit;
                const uint64_t q_floor = auto_q_floor(POLY, &alt);
                autoparam_fit_window(pts, got_pts,
                                     pins->qrange_set, pins->qmin, q_floor,
                                     alt.lpbr, alt.lpba, alt.mfbr, alt.mfba,
                                     alt.rlim, alt.alim,
                                     alt.poly.d_eff, alt.poly.free_rel_density,
                                     pins->target_rels_set, pins->target_rels,
                                     max_span, &fit);
                print_probe_row(&alt, pts, got_pts, &fit, max_span, vram, 1);

                /* Prefer smaller areas when wall time is close (cuda-sieve
                 * favours smaller areas + wider q ranges): require >5% faster
                 * wall to step UP in area, >1% faster to step DOWN. */
                {
                    const double req_ratio = (alt_area > best_area) ? 0.95 : 0.99;
                    int take = 0;
                    if (fit.feasible && !best_fit.feasible) take = 1;
                    else if (fit.feasible && best_fit.feasible &&
                             fit.est_seconds < best_fit.est_seconds * req_ratio) take = 1;
                    else if (!fit.feasible && !best_fit.feasible &&
                             fit.est_rels > best_fit.est_rels * 1.15) take = 1;
                    if (take) {
                        if (alt.logI != best_plan.logI) alt.src_logI = AUTO_SRC_CALIBRATED;
                        if (alt.J != best_plan.J)       alt.src_J    = AUTO_SRC_CALIBRATED;
                        if (alt.log_region != best_plan.log_region)
                            alt.src_region = AUTO_SRC_CALIBRATED;
                        best_plan = alt;
                        best_fit = fit;
                        best_vram = vram;
                    }
                }
            }
        }
    }

    /* Commit winning calibrated plan. */
    *plan = best_plan;
    plan->calibrated = 1;
    plan->cal_attempted = 1;
    plan->cal_wall_s = (bench_monotonic_ms() - t0) / 1000.0;
    if (best_vram > 0.0) {
        plan->est_vram_gb = best_vram;
        plan->vram_measured = 1;
    }
    if (has_target) {
        if (!pins->qrange_set && best_fit.qmin) {
            plan->qmin = best_fit.qmin;
            plan->src_qmin = AUTO_SRC_CALIBRATED;
        }
        if (!pins->target_rels_set && best_fit.target_rels) {
            plan->target_rels = best_fit.target_rels;
            plan->src_target_rels = AUTO_SRC_CALIBRATED;
        }
        plan->est_unique_rels = best_fit.est_unique_rels;
        plan->est_uniq_frac   = best_fit.est_uniq_frac;
        plan->proj_qmax       = best_fit.qmax;
        plan->proj_span       = best_fit.span;
        plan->proj_seconds    = best_fit.est_seconds;
        if (!best_fit.feasible) {
            snprintf(plan->note, sizeof(plan->note),
                     "target may require >%.1fx q-span at logI=%d J=%u (consider larger area or higher lpb)",
                     max_span, plan->logI, plan->J);
        }
    }
done:
    auto_fb_cache_free(&fb_cache);
    return cal_rc;
}

/* The row tier's dependents: --fill-merge's default, and the sub-options that
 * are refused rather than ignored when the tier is off -- a sub-option without
 * its option is a run quoted as something it was not.
 *
 * ONE definition and two call sites, because --fill-rows' default at logI 16
 * is the CARD's (FILL_ROWS_I16_MIN_SMS) and does not settle with the rest of
 * the argument defaults: it settles at the device query, some six hundred
 * lines later. Two copies of these five tests would be two copies that drift.
 * Returns nonzero when the caller should return 1. */
static int fill_rows_dependents(bench_cfg_t *cfg, int fill_row_bands_set)
{
    /* --fill-merge (finding 150): wherever the row tier is, but for
     * --fill-concurrent, whose sides have streams of their own. Several slabs
     * per q turn it off in run_pipeline_impl, which says so. */
    if (cfg->fill_merge < 0)
        cfg->fill_merge = (cfg->pipeline && cfg->fill_rows &&
                           !cfg->fill_concurrent) ? 1 : 0;
    /* Under --pipeline only: without it these all resolve off, and the
     * pipeline_only check names the real cause. */
    if (!cfg->pipeline) return 0;
    if (!cfg->fill_rows) {
        if (fill_row_bands_set) {
            fprintf(stderr, "--fill-row-bands needs the row tier; it is off"
                    " (--fill-rows 0, logI > 16, or logI 16 on a card with"
                    " fewer than %d SMs)\n", FILL_ROWS_I16_MIN_SMS);
            return 1;
        }
        if (cfg->resieve_rows) {
            fprintf(stderr, "--resieve-rows uses the --fill-rows tier; give both\n");
            return 1;
        }
        if (cfg->fill_merge) {
            fprintf(stderr, "--fill-merge needs the row tier; it is off"
                    " (--fill-rows 0, logI > 16, or logI 16 on a card with"
                    " fewer than %d SMs)\n", FILL_ROWS_I16_MIN_SMS);
            return 1;
        }
    }
    if (cfg->fill_merge && cfg->fill_concurrent) {
        fprintf(stderr, "--fill-merge and --fill-concurrent exclude each other\n");
        return 1;
    }
    if (cfg->fill_merge_cut && !cfg->fill_merge) {
        fprintf(stderr, "--fill-merge-cut needs --fill-merge; it is off\n");
        return 1;
    }
    return 0;
}

/* `outcome` is an OUT-PARAMETER and not the return value, because the return
 * value is the process exit status and 1 and 2 are already spoken for there by
 * the argument checks. main() supplies the default -- OK on a zero status,
 * FAILED otherwise -- so only the pipeline branch, the one caller that can
 * tell a checkpointed stop from a finished band, writes to it. */
static int bench_main_impl(int argc, char **argv, enum bench_outcome *outcome)
{
    /* Identity of the card this process actually selected, captured where the
     * device is queried and read much later by the run-log header. Captured
     * rather than re-queried: between those two points lie the BOINC
     * assignment, --device and the ordinal bounds check, and a second
     * cudaGetDevice() would record whatever the current device had become
     * instead of what the run was configured with. */
    char dev_name[256] = "";
    char dev_pci[32] = "";          /* NVML's domain:bus:device.function */
    int  dev_ordinal = -1, dev_count = 0;
    /* Bound ONCE, from one place, before any second thread exists. The
     * watchdog wants NVML whether or not --log does, so the bind cannot live
     * inside the --log block; and it must not be retried afterwards, because
     * by then the watchdog thread is reading what a retry would rewrite. The
     * run-log header reports this flag instead of calling bind itself. */
    int  nvml_bound = 0, nvml_attempted = 0, wd_started = 0;
    /* DEFAULT OFF, and the reasoning is about other people's hosts rather than
     * this one. The give-up threshold below is a claim about how long a phase
     * can legitimately take, and that claim has been measured on exactly one
     * card, on one job, at one geometry. On an older or slower host, or a job
     * whose per-q work is much larger, a phase that is merely slow would be
     * killed by a default nobody chose -- the watchdog causing the failure it
     * exists to report, on a machine whose owner never asked for it.
     *
     * Off, the whole mechanism is two predictable branches per slab (see the
     * `armed` guards in watchdog.c) and no thread at all, so nothing in the
     * band pays for its existence. Turn it on with --watchdog when a host is
     * suspected of freezing; that is the case it was built for and the case
     * where its thresholds have been checked. */
    double watchdog_s = 0.0;
    /* The give-up threshold, five times the report one. A frozen process is
     * the worst outcome available -- it holds the card, the lease and the
     * output file indefinitely -- and the slowest legitimate band phase
     * measured is under two seconds, so 600 s is not a close call in either
     * direction. It applies only inside the band loop; see wd_arm_kill. */
    double watchdog_kill_s = 600.0;
    const char *watchdog_log = NULL;
    const char *fbpath = "../oracle/input.job.afb.0";
    int fbpath_set = 0;
    const char *polypath = "../oracle/c183.poly";
    int polypath_set = 0;
    /* --auto mode state */
    int auto_mode = 0, auto_plan_only = 0, auto_no_probe = 0, auto_reselect = 0;
    int auto_probe_s_set = 0;
    double auto_probe_s = 25.0;
    const char *auto_write_job = NULL;
    const char *bare_arg = NULL;
    char auto_rel_buf[BENCH_PATH_MAX] = "";
    char auto_log_buf[BENCH_PATH_MAX] = "";
    char auto_job_buf[BENCH_PATH_MAX] = "";
    char auto_fb_buf[BENCH_PATH_MAX] = "";
    char auto_repro_cmd[4096] = "";
    auto_pins_t auto_saved_pins;
    auto_plan_t auto_saved_plan;
    int auto_write_sidecar_after_lock = 0;
    int auto_write_artifacts_after_lock = 0;
    int poly_loaded = 0;
    int cuda_inited = 0, ndev = 0;
    /* Zero-initialised so a field whose explicit default below is ever
     * forgotten reads 0 rather than stack garbage -- --fill-concurrent was
     * exactly that omission. The explicit defaults still stand: this is a
     * floor, not the configuration of record. */
    bench_cfg_t cfg = {0};
    uint64_t q = 120000011ull;          /* prime, mid-range of [50M,190M] */
    uint32_t bkthresh = 0, fbbound = 0;
    int fbbound_set = 0, scale_set = 0;
    uint64_t rho = 0;   /* rho_set distinguishes an explicit zero from omission */
    uint32_t rlim = 67100000;   /* side-0 factor base bound (input.job rlim) */
    uint32_t alim = 134200000;  /* side-1 factor base bound (input.job alim) */
    fb_t fb, fbs; qlat_t L; poly_t POLY;

    /* Defaults are the CONFIGURATION OF RECORD -- single-level atomic fill,
     * 4 B records, 2^14 regions -- not the design the doc started from. Two-
     * level lost by 2.7x (RESULTS.md finding 1) and 2^15 regions lost to 2^14
     * (finding 8); leaving those as defaults meant the commands in RESULTS
     * reproduced a path nobody would ship. */
    cfg.logI = 15; cfg.J = 16384; cfg.slab_j = 0; cfg.log_region = 14;
    cfg.slab_calib = 1;   /* --no-slab-calib turns it off; see slabcal.cuh */
    /* Not inherited from the zero-init: the rule below says every field gets
     * its default here, and a nonzero byte in this slot makes the REAL band
     * suppress its own summary and its "band end" record (bench.h). */
    cfg.calib_pass = 0;
    cfg.record_bytes = 4; cfg.fill_mode = FILL_ATOMIC; cfg.fill_streams = 0;
    /* Every field gets its default HERE; the zero-init above is only a floor.
     * This one was omitted when the flag landed, and before the zero-init that
     * left --fill-concurrent reading indeterminate stack memory: a nonzero byte
     * in that slot silently allocates a second bucket array and sieves
     * concurrently on a run that never asked for it, which is precisely the
     * "quoted as something it was not" defect the refusal path exists to
     * prevent. Non-deterministic across builds, so it passes locally and fires
     * on a rented card. */
    cfg.fill_concurrent = 0;
    /* -1 = resolved below once logI and --fill-concurrent are known */
    cfg.fill_rows = -1; cfg.fill_row_bands = 0; cfg.resieve_rows = -1;
    cfg.fill_merge = -1; cfg.fill_merge_cut = 0; cfg.fill_skip57 = -1;
    cfg.fill_gate = -1; cfg.fill_gate_shift = FILL_GATE_SHIFT_DEFAULT;
    cfg.fill_gate_shift_default = 0; cfg.fill_s0_dyn = -1; cfg.fill_s0_dyn_default = 0;
    cfg.fill_gate_coarse = -1; cfg.fill_gate_coarse_auto = 0;
    cfg.fill_passes = 0;       cfg.fill_passes_auto = 0;
    cfg.l2_bytes = 0;          cfg.fill_gate_shift_card = -1;
    cfg.fill_u2 = 1;
    cfg.resieve_scan = -1; cfg.resieve_scan_cap = 0; cfg.resieve_scan_pairs = 0;
    cfg.norm_gate = -1;
    cfg.sparse_apply = -1; cfg.sparse_apply_default = 0; cfg.sparse_apply_rows = 0;
    cfg.row_cap = 1;
    cfg.q_pipeline = -1;   /* resolved with the fill defaults below */
    cfg.sym = 1;           /* used where the polynomial has a symmetry */
    cfg.sym_reuse = 1;     /* --sym-no-reuse is --sym's control, not a knob */
    cfg.sym_have = 0;      /* what poly_symmetry finds, filled after poly_load */
    cfg.cof_async = 1;
    cfg.fill_ahead = -1;   /* resolved with --q-pipeline */
    cfg.slab_fill_ahead = -1;   /* this card's default, resolved at the device query */
    cfg.slab_fill_default = 0; cfg.slab_fill_blocks = 0;
    cfg.slab_fill_saved = 0; cfg.tuned_nslab = 0;
    cfg.td_ahead = -1;     /* resolved with --q-pipeline */
    cfg.q_prep = PIPE_QPREP_AUTO;
    cfg.qspan = 0;
    cfg.threads = 256; cfg.blocks = 0; cfg.fill_blocks = 0; cfg.fill_threads = 0;
    /* this card's defaults (tuned_card_defaults), resolved at the device
     * query under --pipeline only; 0 = bench.h's */
    cfg.fill_blocks_card = 0; cfg.ss_warp_cut_card = 0;

    cfg.reps = 3; cfg.verify = 0;
    cfg.stage = STAGE_BOTH; cfg.cell_bits = 16;
    cfg.norm_mode = -1; cfg.norm_mode_default = 0;
    cfg.apply_atomic = 1; cfg.apply_threads = 0; cfg.allowance = 3.5 * 32.0;
    cfg.td_record_scalar = 0;
    cfg.small_sieve = 1; cfg.tiny_fold = 1; cfg.tiny_table = 1; cfg.side = 1;
    cfg.scale = 1.0; cfg.dump = NULL; cfg.cadofb = NULL;
    cfg.probe_i = 0; cfg.probe_j = 0xFFFFFFFFu;
    cfg.survbits = NULL; cfg.not_both_even = 0; cfg.sieve_skip = 2;
    cfg.other_bits = NULL; cfg.emit = NULL;
    cfg.td = 0; cfg.cofgate = NULL; cfg.emit_cof = NULL;
    cfg.lim = 0; cfg.lpb = 0; cfg.mfb = 0;   /* 0 == take the side's default */
    cfg.ab_resieve = 0; cfg.resieve_sweep = 0;
    /* Pipeline defaults are the WORKING configuration established 2026-08-04:
     * survivor bound 128 on side 1 and 132 on side 0 (128 on both loses one of
     * las's 37 relations at the parity q), and the full algebraic factor base
     * to alim, since truncating at the special-q costs relations outright. */
    cfg.pipeline = 0; cfg.sq_side = 1;
    cfg.scale0 = 1.925; cfg.allowance0 = 68.1;
    cfg.lim0 = 0; cfg.lpb0 = 31; cfg.mfb0 = 60;
    cfg.cof_limbs0 = 0; cfg.cof_limbs = 0;   /* 0 = derive from mfb */
    cfg.relations = NULL; cfg.candidates = NULL;
    cfg.qlist = NULL; cfg.nq_max = 0; cfg.verbose_q = 0; cfg.td_verify = 1;
    cfg.qmin = 0; cfg.qmax = 0; cfg.target_rels = 0;
    /* 4 rounds, not 2. ECM escalates by CURVES-per-round, and on 2026-08-19
     * (12 curves) 2 rounds reached only 4,050 of AS276's 4,089 relations, 4
     * all. Since finding 126 a 3LP side reruns every record only for the first
     * --cof-abort rounds (2), and rounds 3-4 there carry only records that have
     * split once; a 2LP side runs all 4 for every unresolved record.
     *
     * IT IS NOT FREE FOR A RHO SIDE (--cof-rho; AUTO runs no rho since finding
     * 125), and an earlier version of this comment
     * wrongly said it was. rho escalates by DOUBLING (`budget << r`), so a
     * lane that stays stuck costs 65536+131072 = 196,608 iterations at 2
     * rounds and 983,040 at 4 -- 5x. Only already-resolved records fall
     * through for free. The net is still positive on every job measured
     * (c183 17.21 -> 14.30 ms/q, C194 15.48 -> 13.95) because the ECM side
     * saves more than the rho side loses, but the two escalations are
     * genuinely different knobs sharing one number, and raising --cof-rounds
     * to tune ECM multiplies a rho side's budget exponentially. If that ever
     * bites, the fix is a separate curve-escalation count, not a bigger
     * shared one. */
    cfg.cofactor = 0; cfg.cof_rounds = 4; cfg.cof_budget = 65536; cfg.cof_budget_set = 0;
    cfg.cof_chunk = 0;
    cfg.cof_ecm = COF_METHOD_AUTO;  /* ECM on both sides; --cof-rho/--cof-ecm force */
    cfg.ecm_b1[0] = cfg.ecm_b1[1] = 0; cfg.ecm_b2[0] = cfg.ecm_b2[1] = 0;
    cfg.ecm_curves = 0;                                    /* 0 = derive */
    cfg.cof_abort = 0; cfg.cof_abort_set = 0;
    cfg.cof_meth0 = cfg.cof_meth1 = COF_METHOD_RHO;
    cfg.ecm_b1_set[0] = cfg.ecm_b1_set[1] = 0;
    cfg.ecm_b2_set[0] = cfg.ecm_b2_set[1] = 0;
    cfg.ecm_curves_set = 0;
    cfg.fb_maxbits = 0;
    cfg.resume = 0; cfg.restart = 0; cfg.stopfile = NULL;
    /* 300 s is ~864 records over a three-day band, which is why runlog.h needs
     * no rotation. STATUS.md item 12b. */
    cfg.logpath = NULL; cfg.log_every_s = 300.0;
    cfg.resume_q = 0; cfg.resume_rho = 0;
    cfg.resume_rel_bytes = 0; cfg.resume_cand_bytes = 0;
    cfg.resume_nrel = 0; cfg.resume_nq = 0;
    int maxbits = 0, maxbits_set = 0;
    int sieve_skip_set = 0, tiny_fold_set = 0, tiny_table_set = 0, row_cap_set = 0;
    int fill_row_bands_set = 0, fill_gate_shift_set = 0, resieve_scan_knob = 0;
    int sparse_apply_rows_set = 0;
    int q_prep_set = 0;
    int allowance_set = 0, allowance0_set = 0, scale0_set = 0;
    const char *cofac_in = NULL;
    const char *check_rel = NULL;
    int blocking_sync = 0;
    /* Saved tuning (tuned.h): --tuned PATH names the file, --no-tuned judges
     * the entry and prints what would apply without applying it. */
    const char *tuned_path_arg = NULL;
    int no_tuned = 0;
    char tuned_line[1024] = "";
    unsigned tuned_applied = 0;
    int cuda_device = -1;       /* -1 = ask BOINC, else CUDA's default */
    /* Which values the COMMAND LINE supplied. Precedence is
     *      explicit flag  >  job file  >  derived  >  refuse
     * and these are what distinguishes the first level from the rest. A
     * default that merely looks like the job file's value is not the same
     * thing: the whole point is that a run says where each number came from. */
    int rlim_set = 0, alim_set = 0, lpb_set = 0, mfb_set = 0;
    int lpb0_set = 0, mfb0_set = 0, J_set = 0;
    int logI_set = 0, region_set = 0, sq_side_set = 0;
    int target_rels_set = 0, nq_set = 0;
    int bkthresh_set = 0, cof_rounds_set = 0;
    int sym_set = 0;   /* --sym asked for, vs on by default: decides whether
                        * a clash with --fill-concurrent refuses or yields */
    double lambda0 = 0.0, lambda1 = 0.0;   /* 0 = CADO's automatic 0.3+mfb/lpb */
    int lambda0_set = 0, lambda1_set = 0;  /* asked for CADO's rule at all?    */
    int cof_rounds = 6;
    uint32_t cof_budget = 4096;
    int qrange_set = 0, rho_set = 0;

    for (int i = 1; i < argc; i++) {
        int parsed = 1;
        if (!strcmp(argv[i], "--fb") && i + 1 < argc) {
            if (bench_boinc_resolve_path("--fb", argv[++i], &fbpath)) return 1;
            fbpath_set = 1;
        }
        else if (!strcmp(argv[i], "--logI") && i + 1 < argc) { cfg.logI = atoi(argv[++i]); logI_set = 1; }
        else if (!strcmp(argv[i], "--J") && i + 1 < argc) { cfg.J = (uint32_t)strtoul(argv[++i], 0, 10); J_set = 1; }
        else if (!strcmp(argv[i], "--slab-j") && i + 1 < argc) {
            if (parse_u32_range_arg("--slab-j", argv[++i], 0u, UINT32_MAX,
                                    &cfg.slab_j)) return 1;
        }
        else if (!strcmp(argv[i], "--region") && i + 1 < argc) { cfg.log_region = atoi(argv[++i]); region_set = 1; }
        else if (!strcmp(argv[i], "--bkthresh") && i + 1 < argc) {
            /* Floor (>= I) is checked once logI is final, below. The ceiling
             * keeps every line-sieved modulus under 2^30, where sieve_small's
             * even-row step 2m cannot wrap. */
            if (parse_u32_range_arg("--bkthresh", argv[++i], 1u, 1u << 30,
                                    &bkthresh))
                return 1;
            bkthresh_set = 1;
        }
        else if (!strcmp(argv[i], "--fbbound") && i + 1 < argc) { fbbound = (uint32_t)strtoul(argv[++i], 0, 10); fbbound_set = 1; }
        else if (!strcmp(argv[i], "--q") && i + 1 < argc) {
            if (parse_u64_arg("--q", argv[++i], &q)) return 1;
        }
        else if (!strcmp(argv[i], "--rho") && i + 1 < argc) {
            if (parse_u64_arg("--rho", argv[++i], &rho)) return 1;
            rho_set = 1;
        }
        else if (!strcmp(argv[i], "--record-bytes") && i + 1 < argc) cfg.record_bytes = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--mode") && i + 1 < argc) {
            const char *m = argv[++i];
            if (!strcmp(m, "atomic")) cfg.fill_mode = FILL_ATOMIC;
            else if (!strcmp(m, "twolevel")) cfg.fill_mode = FILL_TWOLEVEL;
            else {
                fprintf(stderr, "--mode: want atomic or twolevel, got %s\n", m);
                return 1;
            }
        }
        else if (!strcmp(argv[i], "--device") && i + 1 < argc) {
            if (parse_int_range_arg("--device", argv[++i], 0, INT_MAX,
                                    &cuda_device)) return 1;
        }
        else if (!strcmp(argv[i], "--threads") && i + 1 < argc) cfg.threads = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--blocks") && i + 1 < argc) {
            if (parse_int_range_arg("--blocks", argv[++i], 0,
                                    BENCH_BLOCKS_MAX, &cfg.blocks)) return 1;
        }
        /* Strict integer parsing for all three grid controls -- not a style
         * preference. They treat 0 as "auto", and atoi maps any malformed
         * argument to 0, so
         * `--fill-threads 64x` would run at the default, print no [--flag] tag,
         * and be indistinguishable from an unswept run. A sweep over a typo'd
         * list then reports N identical timings, which reads as flatness --
         * precisely the shape of the conclusion these flags exist to test. */
        else if (!strcmp(argv[i], "--fill-blocks") && i + 1 < argc) {
            if (parse_int_range_arg("--fill-blocks", argv[++i], 0,
                                    BENCH_BLOCKS_MAX,
                                    &cfg.fill_blocks)) return 1;
        }
        else if (!strcmp(argv[i], "--fill-threads") && i + 1 < argc) {
            if (parse_int_range_arg("--fill-threads", argv[++i], 0,
                                    1024, &cfg.fill_threads)) return 1;
        }
        else if (!strcmp(argv[i], "--qspan")) { cfg.qspan = 1; }
        else if (!strcmp(argv[i], "--fill-concurrent")) { cfg.fill_concurrent = 1; }
        else if (!strcmp(argv[i], "--fill-rows") && i + 1 < argc) {
            if (parse_int_range_arg("--fill-rows", argv[++i], 0, 256,
                                    &cfg.fill_rows)) return 1;
        }
        else if (!strcmp(argv[i], "--fill-row-bands") && i + 1 < argc) {
            if (parse_int_range_arg("--fill-row-bands", argv[++i], 0, 65536,
                                    &cfg.fill_row_bands)) return 1;
            fill_row_bands_set = 1;
        }
        else if (!strcmp(argv[i], "--fill-merge")) { cfg.fill_merge = 1; }
        else if (!strcmp(argv[i], "--no-slab-calib")) { cfg.slab_calib = 0; }
        else if (!strcmp(argv[i], "--no-fill-merge")) { cfg.fill_merge = 0; }
        else if (!strcmp(argv[i], "--fill-merge-cut") && i + 1 < argc) {
            if (parse_int_range_arg("--fill-merge-cut", argv[++i], 0, 256,
                                    &cfg.fill_merge_cut)) return 1;
        }
        else if (!strcmp(argv[i], "--fill-skip57")) { cfg.fill_skip57 = 1; }
        else if (!strcmp(argv[i], "--no-fill-skip57")) { cfg.fill_skip57 = 0; }
        else if (!strcmp(argv[i], "--sym")) { cfg.sym = 1; sym_set = 1; }
        else if (!strcmp(argv[i], "--no-sym")) { cfg.sym = 0; }
        else if (!strcmp(argv[i], "--sym-no-reuse")) { cfg.sym_reuse = 0; }
        else if (!strcmp(argv[i], "--fill-gate")) { cfg.fill_gate = 1; }
        else if (!strcmp(argv[i], "--no-fill-gate")) { cfg.fill_gate = 0; }
        else if (!strcmp(argv[i], "--resieve-rows")) { cfg.resieve_rows = 1; }
        else if (!strcmp(argv[i], "--no-resieve-rows")) { cfg.resieve_rows = 0; }
        else if (!strcmp(argv[i], "--cof-async")) { cfg.cof_async = 1; cfg.cof_async_set = 1; }
        else if (!strcmp(argv[i], "--no-cof-async")) { cfg.cof_async = 0; cfg.cof_async_set = 1; }
        else if (!strcmp(argv[i], "--q-pipeline")) { cfg.q_pipeline = 1; }
        else if (!strcmp(argv[i], "--no-q-pipeline")) { cfg.q_pipeline = 0; }
        else if (!strcmp(argv[i], "--q-prep") && i + 1 < argc) {
            const char *v = argv[++i];
            if (!strcmp(v, "join")) cfg.q_prep = PIPE_QPREP_JOIN;
            else if (!strcmp(v, "auto")) cfg.q_prep = PIPE_QPREP_AUTO;
            else if (!strcmp(v, "td")) cfg.q_prep = PIPE_QPREP_TD;
            else {
                fprintf(stderr, "--q-prep %s: expected join, auto or td\n", v);
                return 1;
            }
            q_prep_set = 1;
        }
        else if (!strcmp(argv[i], "--fill-ahead")) { cfg.fill_ahead = 1; }
        else if (!strcmp(argv[i], "--no-fill-ahead")) { cfg.fill_ahead = 0; }
        else if (!strcmp(argv[i], "--slab-fill-ahead")) { cfg.slab_fill_ahead = 1; }
        else if (!strcmp(argv[i], "--no-slab-fill-ahead")) { cfg.slab_fill_ahead = 0; }
        else if (!strcmp(argv[i], "--slab-fill-blocks") && i + 1 < argc) {
            if (parse_int_range_arg("--slab-fill-blocks", argv[++i], 1,
                                    BENCH_BLOCKS_MAX,
                                    &cfg.slab_fill_blocks)) return 1;
        }
        else parsed = 0;

        /* CHAIN BREAK 1 of 3.  MSVC counts an else-if chain toward its C1061
         * block-nesting limit, and it counts more than one block per link: a
         * chain of 89 links was refused outright -- "blocks nested too
         * deeply", a FATAL error, not a warning -- at about link 80, while
         * GCC, clang and nvcc on Linux take the whole chain without comment.
         * This chain had reached 81 links, past the length that failed, so
         * it is split here at the --slab-fill-blocks / --td-ahead group
         * boundary.  Each chain ends in `else parsed = 0` so that the arm
         * which matched leaves the iteration at the `continue` below it.
         *
         * WHEN A CHAIN PASSES ABOUT 60 LINKS, BREAK IT AGAIN rather than
         * letting it grow: the Windows build is the only thing that enforces
         * this, and it is the build least often run.  Current lengths are in
         * the comment on the last break. */
        if (parsed) continue;
        parsed = 1;

        if (!strcmp(argv[i], "--td-ahead")) { cfg.td_ahead = 1; }
        else if (!strcmp(argv[i], "--no-td-ahead")) { cfg.td_ahead = 0; }
        else if (!strcmp(argv[i], "--fill-gate-shift") && i + 1 < argc) {
            if (parse_int_range_arg("--fill-gate-shift", argv[++i], 0, 5,
                                    &cfg.fill_gate_shift)) return 1;
            fill_gate_shift_set = 1;
        }
        else if (!strcmp(argv[i], "--fill-gate-coarse") && i + 1 < argc) {
            if (parse_int_range_arg("--fill-gate-coarse", argv[++i], 0, 5,
                                    &cfg.fill_gate_coarse)) return 1;
        }
        else if (!strcmp(argv[i], "--fill-passes") && i + 1 < argc) {
            if (parse_int_range_arg("--fill-passes", argv[++i], 0, 16,
                                    &cfg.fill_passes)) return 1;
        }
        else if (!strcmp(argv[i], "--fill-s0-dyn")) { cfg.fill_s0_dyn = 1; }
        else if (!strcmp(argv[i], "--no-fill-s0-dyn")) { cfg.fill_s0_dyn = 0; }
        else if (!strcmp(argv[i], "--fill-u2")) { cfg.fill_u2 = 1; }
        else if (!strcmp(argv[i], "--no-fill-u2")) { cfg.fill_u2 = 0; }
        else if (!strcmp(argv[i], "--resieve-scan")) { cfg.resieve_scan = 1; }
        else if (!strcmp(argv[i], "--no-resieve-scan")) { cfg.resieve_scan = 0; }
        else if (!strcmp(argv[i], "--norm-gate")) { cfg.norm_gate = 1; }
        else if (!strcmp(argv[i], "--no-norm-gate")) { cfg.norm_gate = 0; }
        else if (!strcmp(argv[i], "--sparse-apply")) { cfg.sparse_apply = 1; }
        else if (!strcmp(argv[i], "--no-sparse-apply")) { cfg.sparse_apply = 0; }
        else if (!strcmp(argv[i], "--sparse-apply-rows") && i + 1 < argc) {
            if (parse_int_range_arg("--sparse-apply-rows", argv[++i], 0, 2,
                                    &cfg.sparse_apply_rows)) return 1;
            sparse_apply_rows_set = 1;
        }
        else if (!strcmp(argv[i], "--resieve-scan-cap") && i + 1 < argc) {
            if (parse_u32_range_arg("--resieve-scan-cap", argv[++i], 0u,
                                    UINT32_MAX, &cfg.resieve_scan_cap)) return 1;
            resieve_scan_knob = 1;
        }
        else if (!strcmp(argv[i], "--resieve-scan-pairs") && i + 1 < argc) {
            if (parse_u32_range_arg("--resieve-scan-pairs", argv[++i], 0u,
                                    UINT32_MAX, &cfg.resieve_scan_pairs)) return 1;
            resieve_scan_knob = 1;
        }
        else if (!strcmp(argv[i], "--fill-streams") && i + 1 < argc) {
            if (parse_int_range_arg("--fill-streams", argv[++i], 0,
                                    FILL_STREAMS_MAX, &cfg.fill_streams)) return 1;
        }
        else if (!strcmp(argv[i], "--reps") && i + 1 < argc) cfg.reps = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--verify")) cfg.verify = 1;
        /* The CPU half of --verify, and then exit. --verify itself falls
         * through to run_bench() on purpose -- that is the apply-parity gate
         * finding 32 added -- but the walk/transform gates are pure host
         * enumeration, and `make check` wires them in as a CPU gate that must
         * still work on a box with no card, a busy card, or no 60 MB oracle
         * factor base to load. */
        else if (!strcmp(argv[i], "--verify-only")) return verify_walk_cases();
        else if (!strcmp(argv[i], "--poly") && i + 1 < argc) {
            if (bench_boinc_resolve_path("--poly", argv[++i], &polypath)) return 1;
            polypath_set = 1;
        }
        else if (!strcmp(argv[i], "--stage") && i + 1 < argc) {
            const char *s = argv[++i];
            if (!strcmp(s, "fill")) cfg.stage = STAGE_FILL;
            else if (!strcmp(s, "apply")) cfg.stage = STAGE_APPLY;
            else if (!strcmp(s, "both")) cfg.stage = STAGE_BOTH;
            else {
                fprintf(stderr, "--stage: want fill, apply, or both, got %s\n", s);
                return 1;
            }
        }
        else if (!strcmp(argv[i], "--cells") && i + 1 < argc) cfg.cell_bits = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--norm") && i + 1 < argc) {
            const char *m = argv[++i];
            if (!strcmp(m, "const")) cfg.norm_mode = NORM_CONST;
            else if (!strcmp(m, "horner")) cfg.norm_mode = NORM_HORNER;
            else if (!strcmp(m, "interp")) cfg.norm_mode = NORM_INTERP;
            else {
                fprintf(stderr, "--norm: want horner, interp or const, got %s\n", m);
                return 1;
            }
        }
        else if (!strcmp(argv[i], "--apply-mode") && i + 1 < argc) {
            const char *m = argv[++i];
            if (!strcmp(m, "atomic")) cfg.apply_atomic = 1;
            else if (!strcmp(m, "plain")) cfg.apply_atomic = 0;
            else {
                fprintf(stderr, "--apply-mode: want atomic or plain, got %s\n", m);
                return 1;
            }
        }
        else if (!strcmp(argv[i], "--apply-threads") && i + 1 < argc) {
            if (parse_int_range_arg("--apply-threads", argv[++i], 0,
                                    APPLY_THREADS_MAX, &cfg.apply_threads))
                return 1;
        }
        else if (!strcmp(argv[i], "--td-record-scalar")) {
            cfg.td_record_scalar = 1;
        }
        else if (!strcmp(argv[i], "--allowance") && i + 1 < argc) {
            if (parse_nonnegative_double_arg("--allowance", argv[++i],
                                             &cfg.allowance)) return 1;
            allowance_set = 1;
        }
        else if (!strcmp(argv[i], "--no-smallsieve")) cfg.small_sieve = 0;
        else if (!strcmp(argv[i], "--no-tiny-fold")) { cfg.tiny_fold = 0; tiny_fold_set = 1; }
        else if (!strcmp(argv[i], "--no-tiny-table")) { cfg.tiny_table = 0; tiny_table_set = 1; }
        else if (!strcmp(argv[i], "--ss-block-cut") && i + 1 < argc) {
            int v;
            if (parse_int_range_arg("--ss-block-cut", argv[++i], SS_BLOCK_CUT_MIN,
                                    SS_BLOCK_CUT_MAX, &v)) return 1;
            cfg.ss_block_cut = (uint32_t)v;
        }
        else if (!strcmp(argv[i], "--ss-warp-cut") && i + 1 < argc) {
            int v;
            if (parse_int_range_arg("--ss-warp-cut", argv[++i], SS_BLOCK_CUT_MIN + 1,
                                    SS_WARP_CUT_MAX, &v)) return 1;
            cfg.ss_warp_cut = (uint32_t)v;
        }
        else if (!strcmp(argv[i], "--side") && i + 1 < argc) {
            if (parse_int_range_arg("--side", argv[++i], 0, 1, &cfg.side))
                return 1;
        }
        else if (!strcmp(argv[i], "--rlim") && i + 1 < argc) { rlim = (uint32_t)strtoul(argv[++i], 0, 10); rlim_set = 1; }
        else if (!strcmp(argv[i], "--scale") && i + 1 < argc) {
            if (parse_positive_double_arg("--scale", argv[++i], &cfg.scale))
                return 1;
            scale_set = 1;
        }
        else if (!strcmp(argv[i], "--dump") && i + 1 < argc) {
            if (bench_boinc_resolve_path("--dump", argv[++i], &cfg.dump)) return 1;
        }
        else if ((!strcmp(argv[i], "--fb1") || !strcmp(argv[i], "--cadofb")) && i + 1 < argc) {
            const char *option = argv[i];
            if (bench_boinc_resolve_path(option, argv[++i], &cfg.cadofb))
                return 1;
        }
        else if (!strcmp(argv[i], "--survbits") && i + 1 < argc) {
            if (bench_boinc_resolve_path("--survbits", argv[++i], &cfg.survbits)) return 1;
        }
        else if (!strcmp(argv[i], "--other-bits") && i + 1 < argc) {
            if (bench_boinc_resolve_path("--other-bits", argv[++i], &cfg.other_bits)) return 1;
        }
        else if (!strcmp(argv[i], "--emit") && i + 1 < argc) {
            if (bench_boinc_resolve_path("--emit", argv[++i], &cfg.emit)) return 1;
        }
        else if (!strcmp(argv[i], "--td")) cfg.td = 1;
        else if (!strcmp(argv[i], "--ab-resieve")) cfg.ab_resieve = 1;
        else if (!strcmp(argv[i], "--resieve-sweep")) cfg.resieve_sweep = 1;
        else if (!strcmp(argv[i], "--pipeline")) cfg.pipeline = 1;
        else parsed = 0;

        /* CHAIN BREAK 2 of 3; the first break above says why, and what to do
         * when a chain grows. */
        if (parsed) continue;
        parsed = 1;

        if (!strcmp(argv[i], "--no-td-verify")) cfg.td_verify = 0;
        /* strtol, not atoi: atoi("rational") is 0, which is a LEGAL value here,
         * so a typo would silently configure the wrong side instead of being
         * rejected. Every other numeric flag in this parser avoids atoi for
         * the same reason. */
        else if (!strcmp(argv[i], "--sq-side") && i + 1 < argc) {
            char *end = NULL;
            long v = strtol(argv[++i], &end, 10);
            if (!end || *end || (v != 0 && v != 1)) {
                fprintf(stderr, "--sq-side %s: want 1 (algebraic) or 0"
                        " (rational)\n", argv[i]);
                return 1;
            }
            cfg.sq_side = (int)v;
            sq_side_set = 1;
        }
        else if (!strcmp(argv[i], "--cofac") && i + 1 < argc) {
            if (bench_boinc_resolve_path("--cofac", argv[++i], &cofac_in)) return 1;
        }
        else if (!strcmp(argv[i], "--cofactor")) cfg.cofactor = 1;
        else if (!strcmp(argv[i], "--cof-rounds") && i + 1 < argc) { cof_rounds = atoi(argv[++i]); cfg.cof_rounds = cof_rounds; cof_rounds_set = 1; }
        else if (!strcmp(argv[i], "--cof-budget") && i + 1 < argc) { cof_budget = (uint32_t)strtoul(argv[++i], 0, 10); cfg.cof_budget = cof_budget; cfg.cof_budget_set = 1; }
        else if (!strcmp(argv[i], "--cof-chunk") && i + 1 < argc) {
            /* Through the shared parser, not a bare strtoul: strtoul maps
             * "abc" and "-1" to 0 and 4294967295 silently, and 0 is AUTO --
             * so a typo became a mode rather than a message. */
            int v;
            if (parse_int_range_arg("--cof-chunk", argv[++i], 0, INT_MAX, &v))
                return 1;
            cfg.cof_chunk = (uint32_t)v;
        }
        else if (!strcmp(argv[i], "--cof-ecm")) cfg.cof_ecm = COF_METHOD_ECM;
        else if (!strcmp(argv[i], "--cof-rho")) cfg.cof_ecm = COF_METHOD_RHO;
        /* Deriving is now unconditional, so this is accepted and ignored
         * rather than rejected: it appears in RUNBOOK.md and in scripts, and
         * breaking those to make a point about a flag that now describes the
         * default helps nobody. The note fires so nobody keeps typing it. */
        else if (!strcmp(argv[i], "--auto-params"))
            fprintf(stderr, "note: --auto-params is the default now and is"
                            " ignored; drop it\n");
        else if (!strcmp(argv[i], "--blocking-sync")) blocking_sync = 1;
        /* NOT through bench_boinc_resolve_path: the file is the host's, like
         * --stop-file, not a workunit file with a logical name. */
        else if (!strcmp(argv[i], "--tuned") && i + 1 < argc) tuned_path_arg = argv[++i];
        else if (!strcmp(argv[i], "--no-tuned")) no_tuned = 1;
        else if (!strcmp(argv[i], "--lpb0") && i + 1 < argc) { long v = strtol(argv[++i], 0, 10); if (v < 1 || v > 64) { fprintf(stderr, "--lpb0 %ld out of range 1..64\n", v); return 1; } cfg.lpb0 = (uint32_t)v; lpb0_set = 1; }
        else if (!strcmp(argv[i], "--mfb0") && i + 1 < argc) { long v = strtol(argv[++i], 0, 10); if (v < 1 || v > (long)cf_width_bits(CF_LMAX)) { fprintf(stderr, "--mfb0 %ld out of range 1..%u\n", v, cf_width_bits(CF_LMAX)); return 1; } cfg.mfb0 = (uint32_t)v; mfb0_set = 1; }
        /* Cofactor width in 32-bit limbs, per side. Only useful FORCED UPWARD
         * -- the default already picks the narrowest width mfb needs -- and
         * that is the point: it is what lets the same job be timed at 3 limbs
         * and at 4, which is the only way to price the width separately from
         * the job that motivated it. Narrower than mfb needs is refused in
         * resolve_and_check_cofactor_config, where the .job file's mfb is finally known. */
        else if (!strcmp(argv[i], "--cof-limbs0") && i + 1 < argc) { long v = strtol(argv[++i], 0, 10); if (v < CF_LMIN || v > CF_LMAX) { fprintf(stderr, "--cof-limbs0 %ld out of range %d..%d for this build\n", v, CF_LMIN, CF_LMAX); return 1; } cfg.cof_limbs0 = (int)v; }
        else if (!strcmp(argv[i], "--cof-limbs") && i + 1 < argc) { long v = strtol(argv[++i], 0, 10); if (v < CF_LMIN || v > CF_LMAX) { fprintf(stderr, "--cof-limbs %ld out of range %d..%d for this build\n", v, CF_LMIN, CF_LMAX); return 1; } cfg.cof_limbs = (int)v; }
        /* Range-checked like --lpb0/--mfb0 above, and for the same reason. An
         * unchecked --lambda1 0.01 gives allowance 0.32, bound 1, and a band
         * that runs for hours and emits nothing with no diagnostic.
         *
         * Exactly 0 stays legal: it is the documented sentinel for "use CADO's
         * automatic", and scripts pass it to mean the default. The window
         * refused is (0, 0.5), which no real lambda occupies -- CADO's
         * automatic lands near 2-3 -- and anything above 8. This is a guard
         * against a typo, not a tuning opinion, so the ends are loose. */
        /* `_set` is tracked separately from the value because 0 is a MEANINGFUL
         * value here -- the documented sentinel for "use CADO's automatic" --
         * so `var > 0.0` cannot stand in for "the user asked for CADO's rule".
         * Testing the value instead routed --lambda1 0 to the derived default,
         * silently giving mfb+1.5 where the script asked for 0.3+mfb/lpb. */
        #define LAMBDA_ARG(flag, var, seen)                                    \
            else if (!strcmp(argv[i], flag) && i + 1 < argc) {                 \
                if (parse_finite_double_arg(flag, argv[++i], &var)) return 1;   \
                seen = 1;                                                       \
                if (var < 0.0 || (var > 0.0 && var < 0.5) || var > 8.0) {      \
                    fprintf(stderr, "%s %g: want 0 (CADO's automatic) or"      \
                            " 0.5..8\n", flag, var);                           \
                    return 1;                                                  \
                }                                                              \
            }
        LAMBDA_ARG("--lambda0", lambda0, lambda0_set)
        LAMBDA_ARG("--lambda1", lambda1, lambda1_set)
        #undef LAMBDA_ARG
        else if (!strcmp(argv[i], "--check-relations") && i + 1 < argc) {
            if (bench_boinc_resolve_path("--check-relations", argv[++i], &check_rel)) return 1;
        }
        else if (!strcmp(argv[i], "--ecm-b1") && i + 1 < argc) { cfg.ecm_b1[0] = cfg.ecm_b1[1] = (uint32_t)strtoul(argv[++i], 0, 10); cfg.ecm_b1_set[0] = cfg.ecm_b1_set[1] = 1; }
        else if (!strcmp(argv[i], "--ecm-b2") && i + 1 < argc) { cfg.ecm_b2[0] = cfg.ecm_b2[1] = (uint32_t)strtoul(argv[++i], 0, 10); cfg.ecm_b2_set[0] = cfg.ecm_b2_set[1] = 1; }
        else if ((!strcmp(argv[i], "--ecm-b1-0") || !strcmp(argv[i], "--ecm-b1-1")) && i + 1 < argc) { const int sd = argv[i][9] - '0'; cfg.ecm_b1[sd] = (uint32_t)strtoul(argv[++i], 0, 10); cfg.ecm_b1_set[sd] = 1; }
        else if ((!strcmp(argv[i], "--ecm-b2-0") || !strcmp(argv[i], "--ecm-b2-1")) && i + 1 < argc) { const int sd = argv[i][9] - '0'; cfg.ecm_b2[sd] = (uint32_t)strtoul(argv[++i], 0, 10); cfg.ecm_b2_set[sd] = 1; }
        else if (!strcmp(argv[i], "--cof-abort") && i + 1 < argc) { cfg.cof_abort = atoi(argv[++i]); cfg.cof_abort_set = 1; }
        else if (!strcmp(argv[i], "--ecm-curves") && i + 1 < argc) { cfg.ecm_curves = (uint32_t)strtoul(argv[++i], 0, 10); cfg.ecm_curves_set = 1; }
        else if (!strcmp(argv[i], "--qlist") && i + 1 < argc) {
            if (bench_boinc_resolve_path("--qlist", argv[++i], &cfg.qlist)) return 1;
        }
        else if (!strcmp(argv[i], "--qrange") && i + 1 < argc) {
            const char *a = argv[++i];
            uint64_t lo, hi;
            if (bench_parse_qrange(a, &lo, &hi)) {
                fprintf(stderr, "bench: --qrange wants MIN:MAX, or MIN: to"
                        " generate upward until --target-rels/--nq\n"); return 2;
            }
            cfg.qmin = lo; cfg.qmax = hi;   /* 0 = stream until target/nq */
            qrange_set = 1;
        }
        else if (!strcmp(argv[i], "--nq") && i + 1 < argc) {
            if (parse_u32_range_arg("--nq", argv[++i], 1u, UINT32_MAX,
                                    &cfg.nq_max))
                return 1;
            nq_set = 1;
        }
        else if (!strcmp(argv[i], "--target-rels") && i + 1 < argc) {
            if (parse_u64_arg("--target-rels", argv[++i], &cfg.target_rels))
                return 1;
            if (!cfg.target_rels) {
                fprintf(stderr, "--target-rels: must be greater than zero\n");
                return 1;
            }
            target_rels_set = 1;
        }
        else if (!strcmp(argv[i], "--verbose-q")) cfg.verbose_q = 1;
        else if (!strcmp(argv[i], "--alim") && i + 1 < argc) { alim = (uint32_t)strtoul(argv[++i], 0, 10); alim_set = 1; }
        else if (!strcmp(argv[i], "--scale0") && i + 1 < argc) {
            if (parse_positive_double_arg("--scale0", argv[++i], &cfg.scale0))
                return 1;
            scale0_set = 1;
        }
        else if (!strcmp(argv[i], "--allowance0") && i + 1 < argc) {
            if (parse_nonnegative_double_arg("--allowance0", argv[++i],
                                             &cfg.allowance0)) return 1;
            allowance0_set = 1;
        }
        else if (!strcmp(argv[i], "--relations") && i + 1 < argc) {
            /* A relation file carries no build stamp and is byte-for-byte the
             * same shape as production output, so a pricing binary's relations
             * become indistinguishable from real ones the moment they leave
             * this process. The run log and the stderr banner are both
             * transient; refusing at the artifact is the only durable answer.
             * Pricing builds exist to time the norm, not to emit relations --
             * see the #warning on NORM_FAST_LOG2. */
            if (*runlog_build_defs()) {
                fprintf(stderr,
                    "--relations refused: this binary was built with %s, which"
                    " alters the norm.\n"
                    "  Its relations are not production output and nothing in"
                    " the file would say so.\n"
                    "  Rebuild without DEFS to emit relations.\n",
                    runlog_build_defs());
                return 1;
            }
            if (bench_boinc_resolve_path("--relations", argv[++i], &cfg.relations)) return 1;
        }
        else if (!strcmp(argv[i], "--candidates") && i + 1 < argc) {
            if (bench_boinc_resolve_path("--candidates", argv[++i], &cfg.candidates)) return 1;
        }
        else if (!strcmp(argv[i], "--restart")) cfg.restart = 1;
        /* Deliberately NOT run through bench_boinc_resolve_path: that maps the
         * logical names of BOINC's own input/output files, and the stop file is
         * neither. It is an operator-side probe for unattended queues, named in
         * whatever filesystem the queue runs in. Under BOINC it is moot anyway,
         * since direct_process_action leaves suspend and quit to the runtime. */
        else if (!strcmp(argv[i], "--stop-file") && i + 1 < argc) cfg.stopfile = argv[++i];
        /* Validated like --log-every below, not atof()'d. A safety feature that
         * disarms itself on a typo is worse than one that is simply absent:
         * `--watchdog 60s` gives atof 0, which reads as "off", and the operator
         * who deliberately turned it on for a host suspected of freezing gets
         * no watchdog and no message saying so. */
        else if (!strcmp(argv[i], "--watchdog") && i + 1 < argc) {
            char *end = NULL;
            const double v = strtod(argv[++i], &end);
            if (!end || *end || !(v == 0.0 || (v >= 1.0 && v <= 86400.0))) {
                fprintf(stderr, "--watchdog %s: want 0 (off) or seconds in"
                        " [1, 86400]\n", argv[i]);
                return 1;
            }
            watchdog_s = v;
        }
        else if (!strcmp(argv[i], "--watchdog-kill") && i + 1 < argc) {
            char *end = NULL;
            const double v = strtod(argv[++i], &end);
            if (!end || *end || !(v == 0.0 || (v >= 1.0 && v <= 86400.0))) {
                fprintf(stderr, "--watchdog-kill %s: want 0 (report only) or"
                        " seconds in [1, 86400]\n", argv[i]);
                return 1;
            }
            watchdog_kill_s = v;
        }
        /* Resolved, for the reason the --log case below states: this flag
         * exists for runs whose stderr goes somewhere inconvenient, which is
         * exactly the BOINC case where a literal path lands outside the slot. */
        else if (!strcmp(argv[i], "--watchdog-log") && i + 1 < argc) {
            if (bench_boinc_resolve_path("--watchdog-log", argv[++i],
                                         &watchdog_log)) return 1;
        }
        /* Resolved like every other named output: under BOINC the log is a
         * workunit output file with a logical name, and writing it to the
         * literal string would put it outside the slot directory. */
        else if (!strcmp(argv[i], "--log") && i + 1 < argc) {
            if (bench_boinc_resolve_path("--log", argv[++i], &cfg.logpath)) return 1;
        }
        else if (!strcmp(argv[i], "--log-every") && i + 1 < argc) {
            char *end = NULL;
            const double v = strtod(argv[++i], &end);
            /* A zero or negative period would write a record per special-q on
             * a job whose q take milliseconds -- millions of lines over a
             * multi-day band, which is the one failure mode "no rotation"
             * cannot absorb. */
            if (!end || *end || !(v >= 1.0) || v > 86400.0) {
                fprintf(stderr, "--log-every %s: want seconds in [1, 86400]\n",
                        argv[i]);
                return 1;
            }
            cfg.log_every_s = v;
        }
        else if (!strcmp(argv[i], "--lpb") && i + 1 < argc) { long v = strtol(argv[++i], 0, 10); if (v < 1 || v > 64) { fprintf(stderr, "--lpb %ld out of range 1..64\n", v); return 1; } cfg.lpb = (uint32_t)v; lpb_set = 1; }
        else if (!strcmp(argv[i], "--mfb") && i + 1 < argc) { long v = strtol(argv[++i], 0, 10); if (v < 1 || v > (long)cf_width_bits(CF_LMAX)) { fprintf(stderr, "--mfb %ld out of range 1..%u\n", v, cf_width_bits(CF_LMAX)); return 1; } cfg.mfb = (uint32_t)v; mfb_set = 1; }
        else if (!strcmp(argv[i], "--cofgate") && i + 1 < argc) {
            if (bench_boinc_resolve_path("--cofgate", argv[++i], &cfg.cofgate)) return 1;
        }
        else if (!strcmp(argv[i], "--emit-cof") && i + 1 < argc) {
            if (bench_boinc_resolve_path("--emit-cof", argv[++i], &cfg.emit_cof)) return 1;
        }
        else if (!strcmp(argv[i], "--not-both-even")) cfg.not_both_even = 1;
        else if (!strcmp(argv[i], "--no-row-cap")) { cfg.row_cap = 0; row_cap_set = 1; }
        else if (!strcmp(argv[i], "--sieve-skip") && i + 1 < argc) {
            if (parse_int_range_arg("--sieve-skip", argv[++i], 0, 2,
                                    &cfg.sieve_skip))
                return 1;
            sieve_skip_set = 1;
        }
        else if (!strcmp(argv[i], "--maxbits") && i + 1 < argc) {
            maxbits = atoi(argv[++i]); maxbits_set = 1;
        }
        else if (!strcmp(argv[i], "--probe") && i + 1 < argc) {
            int pi; unsigned pj;
            if (sscanf(argv[++i], "%d,%u", &pi, &pj) != 2) {
                fprintf(stderr, "--probe wants i,j\n"); return 1;
            }
            cfg.probe_i = pi; cfg.probe_j = pj;
        }
        else parsed = 0;

        /* CHAIN BREAK 3 of 3.  Chain lengths, in links, after this break:
         * 37, 44, 49, 6, covering 143 distinct option names -- more names than
         * arms, since some arms accept two spellings.  Recount the names with
         *   grep -o '"--[a-z0-9-]*"' over this loop | sort -u | wc -l
         * rather than trusting a figure here.  The first break above says why,
         * and when to break again. */
        if (parsed) continue;

        /* Fourth independent chain, for the --auto options. */
        if (!strcmp(argv[i], "--auto")) {
            auto_mode = 1;
            if (i + 1 < argc && argv[i + 1][0] != '-' && !polypath_set) {
                if (bench_boinc_resolve_path("--auto", argv[++i], &polypath)) return 1;
                polypath_set = 1;
            }
        }
        else if (!strcmp(argv[i], "--plan-only") || !strcmp(argv[i], "--dry-run"))
            auto_plan_only = 1;
        else if (!strcmp(argv[i], "--no-probe") || !strcmp(argv[i], "--no-calibrate"))
            auto_no_probe = 1;
        else if (!strcmp(argv[i], "--reselect"))
            auto_reselect = 1;
        else if (!strcmp(argv[i], "--write-job") && i + 1 < argc) {
            if (bench_boinc_resolve_path("--write-job", argv[++i], &auto_write_job))
                return 1;
        }
        else if (!strcmp(argv[i], "--probe-seconds") && i + 1 < argc) {
            if (parse_positive_double_arg("--probe-seconds", argv[++i], &auto_probe_s))
                return 1;
            if (auto_probe_s < 2.0 || auto_probe_s > 600.0) {
                fprintf(stderr, "--probe-seconds must be in [2, 600]\n");
                return 1;
            }
            auto_probe_s_set = 1;
        }
        else if (argv[i][0] != '-' && !bare_arg) {
            bare_arg = argv[i];
        }
        else { usage(); return 1; }
    }
    if (bare_arg) {
        if (auto_mode && !polypath_set) {
            if (bench_boinc_resolve_path("--auto", bare_arg, &polypath)) return 1;
            polypath_set = 1;
        } else {
            fprintf(stderr, "bench: unexpected argument '%s'\n", bare_arg);
            usage();
            return 1;
        }
    }
    if (!auto_mode && (auto_plan_only || auto_no_probe || auto_reselect ||
                       auto_write_job || auto_probe_s_set)) {
        fprintf(stderr, "bench: --plan-only, --no-probe, --reselect,"
                        " --write-job and --probe-seconds require --auto\n");
        return 2;
    }

    /* ---- automatic parameter selection & calibration (--auto) ---------- */
    if (auto_mode) {
        auto_pins_t pins;
        auto_gpu_info_t gpu_info;
        auto_plan_t plan;
        char stem[BENCH_PATH_MAX] = "";
        int resumed_plan = 0;

        if (!polypath_set) {
            fprintf(stderr, "bench --auto: specify a .job or .poly file"
                            " (e.g. bench --auto JOB.job)\n");
            return 2;
        }
        if (cofac_in || check_rel || fbpath_set) {
            fprintf(stderr, "bench --auto: cannot be combined with --cofac,"
                            " --check-relations, or legacy --fb\n");
            return 2;
        }
        /* Reject harness-only flags and cheap argument range/compatibility
         * errors BEFORE initialising CUDA or spending calibration budget. */
        {
            const int hrc = reject_harness_only_flags(argc, argv, &cfg, "--auto");
            if (hrc) return hrc;
        }
        if (logI_set && (cfg.logI < 2 || cfg.logI > 20)) {
            fprintf(stderr, "bench --auto: --logI must be in [2, 20]\n");
            return 1;
        }
        if (J_set && cfg.J == 0) {
            fprintf(stderr, "bench --auto: --J must be > 0\n");
            return 1;
        }
        if (J_set && logI_set && !slab_rows_shape_ok(cfg.logI, cfg.J)) {
            fprintf(stderr,
                    "bench --auto: geometry logI=%d J=%u is not aligned to the"
                    " %u-position TD rank group\n",
                    cfg.logI, cfg.J, (unsigned)SLAB_TD_GROUP_POS);
            return 1;
        }
        if (region_set && (!slab_region_ok(cfg.log_region) || cfg.log_region > 16)) {
            fprintf(stderr, "bench --auto: --region must be in [1, 16]\n");
            return 1;
        }
        if (region_set && logI_set && cfg.log_region > cfg.logI) {
            fprintf(stderr, "bench --auto: --region %d > --logI %d\n",
                    cfg.log_region, cfg.logI);
            return 1;
        }
        if (maxbits_set && (maxbits < 1 || maxbits > 31)) {
            fprintf(stderr, "--maxbits must be in [1,31]\n");
            return 1;
        }
        if (bkthresh_set && logI_set && bkthresh < (1u << cfg.logI)) {
            fprintf(stderr, "--bkthresh %u is below I = 2^%d: the lattice walk"
                            " needs p >= I and would miss hits\n",
                    bkthresh, cfg.logI);
            return 1;
        }
        if (bkthresh_set && J_set && cfg.J > bkthresh) {
            fprintf(stderr, "--J %u is above --bkthresh %u\n", cfg.J, bkthresh);
            return 1;
        }
        if (cfg.cofgate && !cfg.td_verify) {
            fprintf(stderr, "--cofgate requires TD verification; remove"
                            " --no-td-verify\n");
            return 1;
        }
        if (row_cap_set && cfg.sieve_skip == 0) {
            fprintf(stderr, "--no-row-cap changes nothing under --sieve-skip 0\n");
            return 1;
        }
        if (tiny_fold_set && !cfg.small_sieve) {
            fprintf(stderr, "--no-tiny-fold changes nothing under --no-smallsieve\n");
            return 1;
        }
        if (tiny_table_set && !cfg.small_sieve) {
            fprintf(stderr, "--no-tiny-table changes nothing under --no-smallsieve\n");
            return 1;
        }
        if ((cfg.ss_block_cut || cfg.ss_warp_cut) && !cfg.small_sieve) {
            fprintf(stderr, "--ss-block-cut and --ss-warp-cut change nothing under"
                    " --no-smallsieve\n");
            return 1;
        }
        if (ss_warp_cut(&cfg) <= ss_block_cut(&cfg)) {
            fprintf(stderr, "the warp cut (%u) must be above the block cut (%u)\n",
                    ss_warp_cut(&cfg), ss_block_cut(&cfg));
            return 1;
        }
        if (cfg.threads < 32 || cfg.threads > 1024 || (cfg.threads & 31)) {
            fprintf(stderr, "--threads must be a multiple of 32 in [32,1024] (got %d)\n",
                    cfg.threads);
            return 1;
        }
        if (cfg.fill_concurrent && cfg.fill_gate > 0) {
            fprintf(stderr, "--fill-gate needs side 1's survivors before side 0's"
                    " fill; --fill-concurrent overlaps them. Pick one.\n");
            return 1;
        }
        if (cfg.fill_concurrent && cfg.fill_merge > 0) {
            fprintf(stderr, "--fill-merge and --fill-concurrent exclude each other\n");
            return 1;
        }
        if (cfg.q_pipeline > 0 && (cfg.fill_concurrent || cfg.qspan)) {
            fprintf(stderr, "--q-pipeline overlaps slabs and special-q on its own"
                    " stream; it is not combined with %s\n",
                    cfg.fill_concurrent ? "--fill-concurrent" : "--qspan");
            return 1;
        }
        if (cfg.fill_skip57 > 0 && cfg.sieve_skip != 2) {
            fprintf(stderr, "--fill-skip57 needs --sieve-skip 2\n");
            return 1;
        }
        if (cfg.resieve_rows > 0 && cfg.fill_rows == 0) {
            fprintf(stderr, "--resieve-rows uses the --fill-rows tier; give both\n");
            return 1;
        }
        if (fill_row_bands_set && cfg.fill_rows == 0) {
            fprintf(stderr, "--fill-row-bands needs the row tier\n");
            return 1;
        }
        if (cfg.fill_merge_cut && cfg.fill_merge == 0) {
            fprintf(stderr, "--fill-merge-cut needs --fill-merge\n");
            return 1;
        }
        if (cfg.sparse_apply > 0 && (cfg.norm_gate == 0 || cfg.fill_gate == 0 || cfg.fill_concurrent)) {
            fprintf(stderr, "--sparse-apply needs --norm-gate\n");
            return 1;
        }
        if (sparse_apply_rows_set && cfg.sparse_apply == 0) {
            fprintf(stderr, "--sparse-apply-rows needs --sparse-apply\n");
            return 1;
        }
        if (cfg.slab_fill_blocks && cfg.slab_fill_ahead == 0) {
            fprintf(stderr, "--slab-fill-blocks sets --slab-fill-ahead's grid;"
                    " add --slab-fill-ahead\n");
            return 1;
        }
        if ((cfg.fill_ahead > 0 || cfg.slab_fill_ahead > 0 || cfg.td_ahead > 0 || q_prep_set) &&
            (cfg.q_pipeline == 0 || cfg.fill_concurrent || cfg.qspan)) {
            fprintf(stderr, "--fill-ahead/--slab-fill-ahead/--td-ahead/--q-prep"
                    " require --q-pipeline\n");
            return 1;
        }
        if ((cfg.resieve_scan > 0 || cfg.norm_gate > 0 || fill_gate_shift_set || resieve_scan_knob) &&
            (cfg.fill_gate == 0 || cfg.fill_concurrent)) {
            fprintf(stderr, "--resieve-scan/--norm-gate/--fill-gate-shift require --fill-gate\n");
            return 1;
        }
        if (resieve_scan_knob && cfg.resieve_scan == 0) {
            fprintf(stderr, "--resieve-scan-cap/--resieve-scan-pairs require --resieve-scan\n");
            return 1;
        }
        if (cfg.qlist && qrange_set) {
            fprintf(stderr, "bench --auto: pass --qlist or --qrange, not both\n");
            return 2;
        }
        if (qrange_set && cfg.qmin < 2) {
            fprintf(stderr, "bench --auto: --qrange start must be >= 2\n");
            return 1;
        }

        cfg.pipeline = 1;
        cfg.cofactor = 1;

        if (poly_load(polypath, &POLY) != 0) return 1;
        poly_loaded = 1;

        /* Derive default output paths next to the input job (or --relations). */
        if (!cfg.relations) {
            if (autoparam_derive_stem(polypath, stem, sizeof(stem)) ||
                snprintf(auto_rel_buf, sizeof(auto_rel_buf), "%s.dat", stem) >=
                    (int)sizeof(auto_rel_buf)) {
                fprintf(stderr, "bench --auto: cannot derive default --relations path from %s\n",
                        polypath);
                return 1;
            }
            cfg.relations = auto_rel_buf;
        } else {
            if (autoparam_derive_stem(cfg.relations, stem, sizeof(stem)))
                snprintf(stem, sizeof(stem), "%s", cfg.relations);
        }
        if (!cfg.logpath) {
            if (snprintf(auto_log_buf, sizeof(auto_log_buf), "%s.runlog", stem) >=
                (int)sizeof(auto_log_buf)) {
                fprintf(stderr, "bench --auto: cannot derive default --log path\n");
                return 1;
            }
            cfg.logpath = auto_log_buf;
        }
        if (ckpt_path_usable(cfg.relations, "--relations")) return 1;

        memset(&pins, 0, sizeof(pins));
        pins.reselect        = auto_reselect;
        pins.cf_lmax         = CF_LMAX;
        pins.sq_side_set     = sq_side_set;     pins.sq_side     = cfg.sq_side;
        pins.rlim_set        = rlim_set;        pins.rlim        = rlim;
        pins.alim_set        = alim_set;        pins.alim        = alim;
        pins.lpb0_set        = lpb0_set;        pins.lpb0        = cfg.lpb0;
        pins.lpb_set         = lpb_set;         pins.lpb         = cfg.lpb;
        pins.mfb0_set        = mfb0_set;        pins.mfb0        = cfg.mfb0;
        pins.mfb_set         = mfb_set;         pins.mfb         = cfg.mfb;
        pins.logI_set        = logI_set;        pins.logI        = cfg.logI;
        pins.J_set           = J_set;           pins.J           = cfg.J;
        pins.region_set      = region_set;      pins.log_region  = cfg.log_region;
        pins.qrange_set      = qrange_set;      pins.qmin        = cfg.qmin;
                                                pins.qmax        = cfg.qmax;
        pins.target_rels_set = target_rels_set; pins.target_rels = cfg.target_rels;
        pins.nq_set          = nq_set;          pins.nq_max      = cfg.nq_max;
        pins.qlist_set       = (cfg.qlist != NULL);

        /* Protect completed output and check for a resumable --auto plan. */
        if (!auto_plan_only && !cfg.restart) {
            char part[CKPT_PATH_MAX];
            int part_exists = 0;
            if (ckpt_part_path(cfg.relations, part, sizeof(part))) return 1;
            part_exists = bench_path_exists(part);
            if (!part_exists && bench_path_exists(cfg.relations)) {
                fprintf(stderr,
                        "bench --auto: %s already exists (completed run?).\n"
                        "  Remove it, pass --relations OTHER, or pass --restart.\n",
                        cfg.relations);
                return 1;
            }
            if (part_exists) {
                int matched = 0;
                const int sr = autoparam_sidecar_read(cfg.relations, &POLY,
                                                      &pins, &plan, &matched);
                if (sr == 0 && matched) {
                    resumed_plan = 1;
                    printf("auto: resuming saved plan from %s.part.auto"
                           " (skipping calibration)\n", cfg.relations);
                } else if (sr == 0 && !matched) {
                    fprintf(stderr,
                            "bench --auto: %s.part.auto belongs to a different"
                            " polynomial or CLI overrides.\n"
                            "  Re-run with the original flags, or pass --restart"
                            " to discard the partial run.\n", cfg.relations);
                    return 1;
                } else if (sr == -2) {
                    fprintf(stderr,
                            "bench --auto: %s.part.auto is malformed or unreadable."
                            " Pass --restart to discard.\n", cfg.relations);
                    return 1;
                }
            }
        }

        if (!resumed_plan) {
            cudaDeviceProp prop;
            memset(&prop, 0, sizeof(prop));
            memset(&gpu_info, 0, sizeof(gpu_info));

            if (!(auto_plan_only && auto_no_probe)) {
                int dev = 0;
                size_t free_b = 0, total_b = 0;
                if (select_and_init_cuda_device(&cuda_device, blocking_sync, &ndev))
                    return 1;
                cuda_inited = 1;
                if (cudaGetDevice(&dev) != cudaSuccess ||
                    cudaGetDeviceProperties(&prop, dev) != cudaSuccess) {
                    fprintf(stderr, "bench --auto: cannot query CUDA device\n");
                    return 1;
                }
                gpu_info.available = 1;
                snprintf(gpu_info.name, sizeof(gpu_info.name), "%s", prop.name);
                snprintf(dev_pci, sizeof dev_pci, "%08x:%02x:%02x.0",
                         prop.pciDomainID, prop.pciBusID, prop.pciDeviceID);
                if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess) {
                    gpu_info.free_vram_gb  = (double)free_b  / 1073741824.0;
                    gpu_info.total_vram_gb = (double)total_b / 1073741824.0;
                } else {
                    gpu_info.total_vram_gb = (double)prop.totalGlobalMem / 1073741824.0;
                    gpu_info.free_vram_gb  = gpu_info.total_vram_gb * 0.85;
                }
                /* Arm NVML + watchdog BEFORE GPU calibration so a hung driver
                 * during --auto probes / FB generation is detected and reported
                 * identically to the production band. */
                if (!nvml_attempted && (watchdog_s > 0 || cfg.logpath)) {
                    nvml_bound = runlog_gpu_bind(dev_pci) == 0;
                    nvml_attempted = 1;
                }
                if (!wd_started && watchdog_s > 0 &&
                    wd_start(watchdog_s, watchdog_kill_s, watchdog_log) == 0) {
                    atexit(wd_stop);
                    wd_started = 1;
                    wd_phase("auto.setup");
                }
            }

            if (autoparam_select(&POLY, &pins, &gpu_info, &plan) != 0) {
                fprintf(stderr, "bench --auto: failed to analyse polynomial %s\n",
                        polypath);
                return 1;
            }

            /* Respect an explicit --bkthresh before calibration: step down an
             * unpinned area to fit, or refuse immediately if pinned wider. */
            if (bkthresh_set && !pins.logI_set && !pins.J_set) {
                int ab = autoparam_ij_to_area(plan.logI, plan.J);
                int moved_bk = 0;
                while (ab > 21 && ((1u << plan.logI) > bkthresh || plan.J > bkthresh)) {
                    int reg = plan.log_region;
                    ab--;
                    autoparam_area_to_ij(ab, &plan.logI, &plan.J, &reg);
                    if (!pins.region_set) plan.log_region = reg;
                    moved_bk = 1;
                }
                if (moved_bk) {
                    plan.est_vram_gb = autoparam_estimate_vram_gb(
                        plan.logI, plan.J, plan.log_region,
                        plan.rlim, plan.alim, 0);
                }
            }
            if (validate_auto_plan_geometry(&plan, bkthresh_set, bkthresh,
                                            cfg.slab_j))
                return 1;

            if (!auto_no_probe && gpu_info.available) {
                const int cr = auto_calibrate_gpu(
                    &POLY, &pins, &prop, &gpu_info, argc, argv,
                    tuned_path_arg, no_tuned, &cfg,
                    maxbits_set, maxbits, bkthresh_set, bkthresh,
                    fbbound_set, fbbound,
                    cof_rounds, cof_budget,
                    fill_gate_shift_set, sparse_apply_rows_set,
                    scale_set, scale0_set, allowance_set, allowance0_set,
                    lambda0_set, lambda0, lambda1_set, lambda1,
                    auto_probe_s, &plan);
                if (cr == 2) {
                    fprintf(stderr, "bench --auto: calibration interrupted\n");
                    *outcome = BENCH_OUTCOME_STOPPED;
                    return 0;
                }
                if (validate_auto_plan_geometry(&plan, bkthresh_set, bkthresh,
                                                cfg.slab_j))
                    return 1;
            }

            /* Fast CPU exact-norm check over the projected band (~10 ms). If it
             * predicts overflow of BN_LIMBS*32 and area is unpinned, try
             * stepping area down (up to 3 bits) before warning/refusing. */
            {
                uint64_t nq0 = plan.qmin ? plan.qmin : 1000000ULL;
                uint64_t nq1 = plan.proj_qmax > nq0 ? plan.proj_qmax
                                                    : (nq0 < 0x7FFFFFFFULL ? nq0 * 4ULL : 0xFFFFFF00ULL);
                if (nq1 > 0xFFFFFF00ULL) nq1 = 0xFFFFFF00ULL;
                if (nq1 > nq0) {
                    (void)autoparam_normscan(&POLY, plan.sq_side, plan.logI,
                                             plan.J, nq0, nq1,
                                             BN_LIMBS * 32, 2000L,
                                             &plan.normscan);
                    if (plan.normscan.surveyed && plan.normscan.verdict == 2 &&
                        !pins.logI_set && !pins.J_set) {
                        int step = 0;
                        int cur_ab = autoparam_ij_to_area(plan.logI, plan.J);
                        while (step < 3 && cur_ab > 21 && plan.normscan.verdict == 2) {
                            int nI = plan.logI, nreg = plan.log_region;
                            uint32_t nJ = plan.J;
                            auto_normscan_t ns2;
                            cur_ab--;
                            step++;
                            autoparam_area_to_ij(cur_ab, &nI, &nJ, &nreg);
                            if (pins.region_set) nreg = plan.log_region;
                            if (nreg > nI) break;
                            memset(&ns2, 0, sizeof(ns2));
                            if (autoparam_normscan(&POLY, plan.sq_side, nI, nJ,
                                                   nq0, nq1, BN_LIMBS * 32,
                                                   2000L, &ns2) == 0) {
                                plan.logI = nI;
                                plan.J = nJ;
                                plan.log_region = nreg;
                                plan.src_logI = AUTO_SRC_CALIBRATED;
                                plan.src_J = AUTO_SRC_CALIBRATED;
                                if (!pins.region_set) plan.src_region = AUTO_SRC_CALIBRATED;
                                plan.normscan = ns2;
                                plan.est_vram_gb = autoparam_estimate_vram_gb(
                                    plan.logI, plan.J, plan.log_region,
                                    plan.rlim, plan.alim, 0);
                                plan.vram_measured = 0;
                                snprintf(plan.note, sizeof(plan.note),
                                         "stepped area down to logI=%d J=%u to stay within %d-bit exact-norm width",
                                         plan.logI, plan.J, BN_LIMBS * 32);
                            } else {
                                break;
                            }
                        }
                        if (validate_auto_plan_geometry(&plan, bkthresh_set,
                                                        bkthresh, cfg.slab_j))
                            return 1;
                    }
                    if (plan.normscan.surveyed && plan.normscan.verdict == 2) {
                        const int need_limbs = bn_limbs_for_bits(plan.normscan.proj_max_bits);
                        if (need_limbs)
                            snprintf(plan.note, sizeof(plan.note),
                                     "exact norms projected at %.1f bits > %d-bit build; rebuild with `make BN_LIMBS=%d`",
                                     plan.normscan.proj_max_bits, BN_LIMBS * 32, need_limbs);
                        else
                            snprintf(plan.note, sizeof(plan.note),
                                     "exact norms projected at %.1f bits > %d-bit build; no supported BN_LIMBS is wide enough",
                                     plan.normscan.proj_max_bits, BN_LIMBS * 32);
                    }
                }
            }
        } else {
            /* Resumed sidecar plan: populate polynomial analysis metadata for
             * .auto.job headers and re-validate geometry against current flags. */
            (void)autoparam_analyze_poly(&POLY, &plan.poly);
            if (validate_auto_plan_geometry(&plan, bkthresh_set, bkthresh,
                                            cfg.slab_j))
                return 1;
        }

        if (cfg.qlist) {
            plan.qmin = 0;
            plan.qmax = 0;
        }
        {
            auto_repro_extras_t repro_ex;
            memset(&repro_ex, 0, sizeof(repro_ex));
            repro_ex.qlist          = cfg.qlist;
            repro_ex.nq_max         = cfg.nq_max;
            repro_ex.maxbits_set    = maxbits_set;    repro_ex.maxbits    = maxbits;
            repro_ex.bkthresh_set   = bkthresh_set;   repro_ex.bkthresh   = bkthresh;
            repro_ex.fbbound_set    = fbbound_set;    repro_ex.fbbound    = fbbound;
            repro_ex.slab_j         = cfg.slab_j;
            repro_ex.tuned_path     = tuned_path_arg;
            repro_ex.no_tuned       = no_tuned;
            repro_ex.cof_ecm        = cfg.cof_ecm;
            repro_ex.cof_rounds_set = cof_rounds_set; repro_ex.cof_rounds = cof_rounds;
            repro_ex.cof_budget_set = cfg.cof_budget_set; repro_ex.cof_budget = cfg.cof_budget;
            repro_ex.cof_chunk      = cfg.cof_chunk;
            repro_ex.cof_limbs0     = cfg.cof_limbs0;
            repro_ex.cof_limbs      = cfg.cof_limbs;
            repro_ex.ecm_b1_set[0]  = cfg.ecm_b1_set[0]; repro_ex.ecm_b1[0] = cfg.ecm_b1[0];
            repro_ex.ecm_b1_set[1]  = cfg.ecm_b1_set[1]; repro_ex.ecm_b1[1] = cfg.ecm_b1[1];
            repro_ex.ecm_b2_set[0]  = cfg.ecm_b2_set[0]; repro_ex.ecm_b2[0] = cfg.ecm_b2[0];
            repro_ex.ecm_b2_set[1]  = cfg.ecm_b2_set[1]; repro_ex.ecm_b2[1] = cfg.ecm_b2[1];
            repro_ex.ecm_curves_set = cfg.ecm_curves_set; repro_ex.ecm_curves = cfg.ecm_curves;
            repro_ex.cof_abort_set  = cfg.cof_abort_set;  repro_ex.cof_abort  = cfg.cof_abort;
            repro_ex.scale_set      = scale_set;      repro_ex.scale      = cfg.scale;
            repro_ex.scale0_set     = scale0_set;     repro_ex.scale0     = cfg.scale0;
            repro_ex.allowance_set  = allowance_set;  repro_ex.allowance  = cfg.allowance;
            repro_ex.allowance0_set = allowance0_set; repro_ex.allowance0 = cfg.allowance0;
            repro_ex.lambda0_set    = lambda0_set;    repro_ex.lambda0    = lambda0;
            repro_ex.lambda1_set    = lambda1_set;    repro_ex.lambda1    = lambda1;
            repro_ex.sieve_skip_set = sieve_skip_set; repro_ex.sieve_skip = cfg.sieve_skip;
            repro_ex.no_smallsieve  = !cfg.small_sieve;
            repro_ex.no_td_verify   = !cfg.td_verify;
            repro_ex.stopfile       = cfg.stopfile;
            autoparam_format_repro_cmd(argv[0], polypath, &plan,
                                       cfg.relations, cfg.logpath,
                                       cfg.cadofb, cuda_device, &repro_ex,
                                       auto_repro_cmd, sizeof(auto_repro_cmd));
        }

        /* Resolve .job / .msieve.fb output paths for BOTH fresh and resumed
         * runs. In --plan-only mode write explicit --write-job right away; for
         * a real run defer all file writes until after ckpt_lock() and resume
         * validation so lock contention or a refused resume leaves artifacts
         * untouched. */
        if (auto_write_job) {
            if (snprintf(auto_job_buf, sizeof(auto_job_buf), "%s",
                         auto_write_job) >= (int)sizeof(auto_job_buf)) {
                fprintf(stderr, "bench --auto: --write-job path too long: %s\n",
                        auto_write_job);
                return 1;
            }
            if (auto_plan_only &&
                autoparam_write_resolved_job(auto_job_buf, &POLY, &plan,
                                             polypath, auto_repro_cmd) != 0)
                return 1;
        } else if (!auto_plan_only) {
            if (snprintf(auto_job_buf, sizeof(auto_job_buf), "%s.auto.job",
                         stem) >= (int)sizeof(auto_job_buf))
                auto_job_buf[0] = '\0';
        }
        if (!auto_plan_only && POLY.ns[0]) {
            if (snprintf(auto_fb_buf, sizeof(auto_fb_buf), "%s.msieve.fb",
                         stem) >= (int)sizeof(auto_fb_buf))
                auto_fb_buf[0] = '\0';
        }

        if (!resumed_plan) {
            autoparam_print_plan(&plan, &gpu_info, polypath,
                                 auto_plan_only ? NULL : cfg.relations,
                                 auto_plan_only ? NULL : cfg.logpath,
                                 auto_job_buf[0] ? auto_job_buf : NULL,
                                 auto_fb_buf[0] ? auto_fb_buf : NULL,
                                 auto_repro_cmd);

            if (auto_plan_only) return 0;

            if (plan.normscan.surveyed && plan.normscan.verdict == 2) {
                const int need_limbs = bn_limbs_for_bits(plan.normscan.proj_max_bits);
                fprintf(stderr,
                        "bench --auto: refusing to start band -- exact norms projected"
                        " at %.1f bits vs %d-bit build (BN_LIMBS=%d).\n",
                        plan.normscan.proj_max_bits, BN_LIMBS * 32, BN_LIMBS);
                if (need_limbs)
                    fprintf(stderr,
                            "  Rebuild with `make BN_LIMBS=%d`, or run the explicit"
                            " --pipeline command above to override.\n", need_limbs);
                else
                    fprintf(stderr,
                            "  No supported BN_LIMBS is wide enough for this geometry;"
                            " lower --logI/--J or run explicit --pipeline flags to override.\n");
                return 1;
            }
        }

        /* Deferred until after ckpt_lock() below so a --restart invocation
         * cannot overwrite or unlink a live siever's artifacts. */
        auto_saved_pins = pins;
        auto_saved_plan = plan;
        auto_write_sidecar_after_lock = !resumed_plan;
        auto_write_artifacts_after_lock = 1;

        /* Apply resolved plan into the standard bench_main variables so the
         * rest of startup, resume, factor-base build, runlog, and run_pipeline
         * execute identically to an explicit CLI invocation. */
        cfg.sq_side     = plan.sq_side;
        rlim            = plan.rlim;      rlim_set = 1;
        alim            = plan.alim;      alim_set = 1;
        cfg.lpb0        = plan.lpbr;      lpb0_set = 1;
        cfg.lpb         = plan.lpba;      lpb_set  = 1;
        cfg.mfb0        = plan.mfbr;      mfb0_set = 1;
        cfg.mfb         = plan.mfba;      mfb_set  = 1;
        cfg.logI        = plan.logI;      logI_set = 1;
        cfg.J           = plan.J;         J_set    = 1;
        cfg.log_region  = plan.log_region; region_set = 1;
        if (!cfg.qlist) {
            cfg.qmin = plan.qmin;
            cfg.qmax = plan.qmax;
            qrange_set = 1;
        }
        if (plan.target_rels) cfg.target_rels = plan.target_rels;
    }
    if (cfg.cell_bits != 8 && cfg.cell_bits != 16) { usage(); return 1; }
    /* logI bounds FIRST: every default below shifts by it (bkthresh, the area
     * check, the probe range), and an out-of-range shift is undefined. */
    if (cfg.logI < 2 || cfg.logI > 20) { usage(); return 1; }
    /* Resolve J before any area/probe validation.  Keeping the old default
     * assignment after polynomial loading meant --logI 17 was validated with
     * logI 17 but the stale I15 J=16384, then silently changed to 65536 later. */
    if (!J_set) cfg.J = 1u << (cfg.logI - 1);
    if (cfg.cofgate && !cfg.td_verify) {
        fprintf(stderr, "--cofgate requires TD verification; remove"
                        " --no-td-verify\n");
        return 1;
    }
    if (!maxbits_set) maxbits = cfg.logI;
    cfg.fb_maxbits = maxbits;      /* the resume fingerprint reads it from cfg */
    if (maxbits < 1 || maxbits > 31) {
        fprintf(stderr, "--maxbits must be in [1,31]\n");
        return 1;
    }
    /* las's survivor bound is scale*lambda*lpb per side; ours is the same
     * quantity in unscaled bits (16-bit cells need no scale). */
    if (!allowance_set && cfg.side == 0) cfg.allowance = 2.35 * 31.0;
    /* run_bench has no skip path: it would time level 0 while the command line
     * said otherwise. */
    if (sieve_skip_set && !cfg.pipeline) {
        fprintf(stderr, "--sieve-skip applies to --pipeline only\n");
        return 1;
    }
    /* Without the skip every row keeps all of its positions, so the layout
     * is uniform either way (bklay_make). */
    if (row_cap_set && cfg.sieve_skip == 0) {
        fprintf(stderr, "--no-row-cap changes nothing under --sieve-skip 0\n");
        return 1;
    }
    /* Without the small sieve there is nothing to fold, and a run logged
     * with the flag would claim a configuration it did not have. */
    if (tiny_fold_set && !cfg.small_sieve) {
        fprintf(stderr, "--no-tiny-fold changes nothing under --no-smallsieve\n");
        return 1;
    }
    if (tiny_table_set && !cfg.small_sieve) {
        fprintf(stderr, "--no-tiny-table changes nothing under --no-smallsieve\n");
        return 1;
    }
    if ((cfg.ss_block_cut || cfg.ss_warp_cut) && !cfg.small_sieve) {
        fprintf(stderr, "--ss-block-cut and --ss-warp-cut change nothing under"
                " --no-smallsieve\n");
        return 1;
    }
    /* Checked on the resolved pair: --ss-warp-cut 35 passes its own range
     * check but sits below the default block cut. */
    if (ss_warp_cut(&cfg) <= ss_block_cut(&cfg)) {
        fprintf(stderr, "the warp cut (%u) must be above the block cut (%u)\n",
                ss_warp_cut(&cfg), ss_block_cut(&cfg));
        return 1;
    }
    /* Defaults of record (RESULTS finding 107), resolved only under --pipeline
     * because nothing else reads them. All three are output-identical, so
     * they are policy, not part of the resume fingerprint:
     *   - the row tier wherever k_fill_atomic's longest walk (xmax/I hits) is
     *     many times its average thread's: ~29x at logI 13, ~17x at 14, ~8x
     *     at 15, ~4x at 16, where the row kernel no longer pays (c194 +1-3%
     *     fill);
     *   - its resieve only where that tail is long enough to pay;
     *   - the gate whenever the sides run back to back. --fill-concurrent
     *     overlaps them, so there the default is off and an explicit
     *     --fill-gate is refused below. */
    /* logI 16 is the card's call and parks at FILL_ROWS_CARD; see bench.h and
     * the device query below. Everything here that reads cfg.fill_rows must
     * therefore test it as > 0 or defer, because the sentinel is truthy. */
    if (cfg.fill_rows < 0)
        cfg.fill_rows = !cfg.pipeline ? 0
                      : cfg.logI <= 15 ? 4
                      : cfg.logI == 16 ? FILL_ROWS_CARD : 0;
    if (cfg.resieve_rows < 0)
        cfg.resieve_rows = (cfg.fill_rows > 0 &&
                            cfg.logI <= RESIEVE_ROWS_LOGI_MAX) ? 1 : 0;
    if (cfg.fill_gate < 0)
        cfg.fill_gate = (cfg.pipeline && !cfg.fill_concurrent) ? 1 : 0;
    /* --resieve-scan: wherever the gate is, since only gated side-0 records
     * are sparse enough to scan (finding 118). */
    if (cfg.resieve_scan < 0)
        cfg.resieve_scan = (cfg.pipeline && cfg.fill_gate) ? 1 : 0;
    /* --norm-gate: likewise, since it reads the gate's bitmap (finding 140) */
    if (cfg.norm_gate < 0)
        cfg.norm_gate = (cfg.pipeline && cfg.fill_gate) ? 1 : 0;
    /* --sparse-apply: default (-1) needs the card (tuned_card_defaults) and
     * resolves at the device query below, beside --slab-fill-ahead. */
    /* --q-pipeline (findings 108-109): on wherever it can run. Its VRAM check
     * happens in run_pipeline_impl and falls back to one q at a time;
     * --fill-concurrent and --qspan exclude it, so there the default is off
     * and an explicit --q-pipeline is refused below. */
    if (cfg.q_pipeline < 0)
        cfg.q_pipeline = (cfg.pipeline && !cfg.fill_concurrent && !cfg.qspan)
                         ? 1 : 0;
    /* --fill-ahead (finding 123): wherever --q-pipeline is. run_pipeline_impl
     * turns it off, and says why, on a plan of several slabs per q or when
     * its VRAM does not fit; an explicit --fill-ahead without the pipeline
     * is refused below. */
    if (cfg.fill_ahead < 0)
        cfg.fill_ahead = cfg.q_pipeline;
    /* --td-ahead (finding 135): likewise wherever --q-pipeline is; it also
     * needs inline cofactorisation with no candidate file, and turns itself
     * off without them (pipe_td_perq) */
    if (cfg.td_ahead < 0)
        cfg.td_ahead = cfg.q_pipeline;
    /* Refused rather than ignored: a sub-option without its option, or a gate
     * whose side 0 would be issued before side 1's bitmap exists, is a run
     * quoted as something it was not. Under --pipeline only: without it these
     * all resolve off, and the pipeline_only check below names the real cause. */
    /* The row tier's own five go through fill_rows_dependents, and at logI 16
     * they wait for the card: --fill-merge's default and every one of the five
     * answers turns on whether the tier is on, which FILL_ROWS_CARD says is
     * not yet known. */
    if (cfg.fill_rows != FILL_ROWS_CARD &&
        fill_rows_dependents(&cfg, fill_row_bands_set)) return 1;
    if (cfg.pipeline && cfg.fill_skip57 > 0 && cfg.sieve_skip != 2) {
        fprintf(stderr, "--fill-skip57 needs --sieve-skip 2\n");
        return 1;
    }
    if (cfg.pipeline && cfg.resieve_scan && !cfg.fill_gate) {
        fprintf(stderr, "--resieve-scan reads side 0's gated fill records; it"
                " needs the gate, which is off (--no-fill-gate, or"
                " --fill-concurrent)\n");
        return 1;
    }
    if (cfg.pipeline && cfg.norm_gate && !cfg.fill_gate) {
        fprintf(stderr, "--norm-gate reads side 1's survivors through the fill"
                " gate, which is off (--no-fill-gate, or --fill-concurrent)\n");
        return 1;
    }
    /* an explicit request only: the default (-1) resolves at the device query
     * below, where tuned_card_defaults says whether this architecture enables
     * --sparse-apply by default. */
    if (cfg.pipeline && cfg.sparse_apply > 0 && !cfg.norm_gate) {
        fprintf(stderr, "--sparse-apply needs --norm-gate, which is off"
                " (--no-norm-gate, --no-fill-gate, or --fill-concurrent)\n");
        return 1;
    }
    if (cfg.pipeline && sparse_apply_rows_set && cfg.sparse_apply == 0) {
        fprintf(stderr, "--sparse-apply-rows needs --sparse-apply, which is off\n");
        return 1;
    }
    if (cfg.pipeline && resieve_scan_knob && !cfg.resieve_scan) {
        fprintf(stderr, "--resieve-scan-cap and --resieve-scan-pairs need the"
                " scan; it is off (--no-resieve-scan, or no fill gate)\n");
        return 1;
    }
    if (cfg.pipeline && fill_gate_shift_set && !cfg.fill_gate) {
        fprintf(stderr, "--fill-gate-shift needs the gate; it is off"
                " (--no-fill-gate, or --fill-concurrent)\n");
        return 1;
    }
    /* Same trap, same refusal: the coarse gate is a fold OF the fine gate and
     * is only ever probed under cfg->fill_gate, so with the gate off it is a
     * silent no-op. Timing it that way yields a clean 0% and no diagnostic. */
    if (cfg.pipeline && cfg.fill_gate_coarse >= 0 && !cfg.fill_gate) {
        fprintf(stderr, "--fill-gate-coarse folds the fill gate, which is off"
                " (--no-fill-gate, or --fill-concurrent)\n");
        return 1;
    }
    if (cfg.pipeline && cfg.fill_ahead && !cfg.q_pipeline) {
        fprintf(stderr, "--fill-ahead fills the next special-q under this one;"
                " the pipeline is off (--no-q-pipeline, --fill-concurrent or"
                " --qspan)\n");
        return 1;
    }
    /* an explicit request only: the default (-1) resolves off without the
     * pipeline, at the device query below */
    if (cfg.pipeline && cfg.slab_fill_ahead > 0 && !cfg.q_pipeline) {
        fprintf(stderr, "--slab-fill-ahead fills the next slab under this one;"
                " the pipeline is off (--no-q-pipeline, --fill-concurrent or"
                " --qspan)\n");
        return 1;
    }
    if (cfg.pipeline && cfg.slab_fill_blocks && !cfg.slab_fill_ahead) {
        fprintf(stderr, "--slab-fill-blocks sets --slab-fill-ahead's grid;"
                " add --slab-fill-ahead\n");
        return 1;
    }
    if (cfg.pipeline && cfg.cof_async_set && cfg.cof_async && !cfg.cofactor) {
        fprintf(stderr, "--cof-async overlaps the cofactor queue flush;"
                " add --cofactor\n");
        return 1;
    }
    if (cfg.pipeline && cfg.td_ahead && !cfg.q_pipeline) {
        fprintf(stderr, "--td-ahead queues trial division's record pass under"
                " --q-pipeline; the pipeline is off (--no-q-pipeline,"
                " --fill-concurrent or --qspan)\n");
        return 1;
    }
    if (cfg.pipeline && q_prep_set && !cfg.q_pipeline) {
        fprintf(stderr, "--q-prep places --q-pipeline's next special-q; the"
                " pipeline is off (--no-q-pipeline, --fill-concurrent or"
                " --qspan)\n");
        return 1;
    }
    if (cfg.pipeline && cfg.q_pipeline && (cfg.fill_concurrent || cfg.qspan)) {
        fprintf(stderr, "--q-pipeline overlaps slabs and special-q on its own"
                " stream; it is not combined with %s\n",
                cfg.fill_concurrent ? "--fill-concurrent" : "--qspan");
        return 1;
    }
    if (cfg.pipeline && cfg.fill_gate && cfg.fill_concurrent) {
        fprintf(stderr, "--fill-gate needs side 1's survivors before side 0's"
                " fill; --fill-concurrent overlaps them. Pick one.\n");
        return 1;
    }
    if (!bkthresh) bkthresh = 1u << cfg.logI;
    /* The bucket walk is Franke-Kleinjung, whose basis (plattice.cuh) exists
     * only for p >= I: then a row holds at most one hit and each walk step
     * moves to the next row. Below I a row holds ~I/p hits and the walk visits
     * one of them, so the relations are lost SILENTLY -- measured 2026-09-23 on
     * the c183 band, 9,053 relations at the default against 7,456 at
     * --bkthresh 16384 and 5,079 at 8192, every run exiting 0. */
    if (bkthresh < (1u << cfg.logI)) {
        fprintf(stderr, "--bkthresh %u is below I = 2^%d: the lattice walk"
                        " needs p >= I and would miss hits\n",
                bkthresh, cfg.logI);
        return 1;
    }
    /* And J <= bkthresh for anything that writes relations or candidates
     * (finding 156). A bucketed prime whose transformed root is projective
     * (row divisor g = p) hits only rows j = 0 (mod p) and gets no walk
     * (k_transform). With p >= bkthresh >= J that is row 0 alone, which
     * k_intersect_compact drops. With J > bkthresh it is also rows p, 2p, ...:
     * trial division there never sees p, and mz_split's "below lim^2 is
     * prime" rule can write two such primes as one large prime, which CADO's
     * dup2 aborts on. A sieve-only run may go on: its survivor counts just
     * miss those positions, as the single-side harness reports (finding 1). */
    if (cfg.J > bkthresh && (cfg.relations || cfg.candidates || cfg.cofactor)) {
        fprintf(stderr, "--J %u is above the bucket threshold %u (I = 2^%d"
                        " unless --bkthresh): rows j >= %u can miss trial"
                        " division by bucketed primes, so a relation-producing"
                        " run needs J <= %u\n",
                cfg.J, bkthresh, cfg.logI, bkthresh, bkthresh);
        return 1;
    }
    if (!fbbound && cfg.side == 1 && !cfg.pipeline)
        fbbound = (q > 0xFFFFFFFFull) ? 0xFFFFFFFFu : (uint32_t)q;

    /* Shift in the destination width, not the source width. These are all
     * provably in range -- logI is bounded to [2,20] and log_region to [1,30]
     * above, so a 32-bit shift could not overflow -- but MSVC's C4334 fires on
     * the pattern rather than on the proof, and a Windows build that always
     * emits three warnings is a Windows build whose warnings get ignored.
     * `(uint64_t)1 << n` says what was meant and costs nothing. */
    /* Bound log_region before ANY 1u << log_region: the shift is undefined for
     * >= 32 and UBSan flags --region 32 on the old ordering. */
    if (!slab_region_ok(cfg.log_region)) {
        fprintf(stderr, "--region must be in [1,30] (got %d)\n", cfg.log_region);
        return 1;
    }
    if (cfg.pipeline) {
        const uint32_t effective_slab_j =
            cfg.slab_j && cfg.slab_j < cfg.J ? cfg.slab_j : cfg.J;
        const uint32_t area_jmax = slab_area_jmax(cfg.logI);
        if (!slab_rows_shape_ok(cfg.logI, cfg.J)) {
            fprintf(stderr,
                    "pipeline geometry logI=%d J=%u is not aligned to the"
                    " %u-position TD rank group\n",
                    cfg.logI, cfg.J, (unsigned)SLAB_TD_GROUP_POS);
            return 1;
        }
        if (cfg.slab_j &&
            (!effective_slab_j || effective_slab_j > area_jmax ||
             !slab_rows_shape_ok(cfg.logI, effective_slab_j))) {
            fprintf(stderr,
                    "--slab-j %u is not a valid local slab shape for logI=%d:"
                    " effective rows=%u, max rows by 2^31 area=%u, TD rank"
                    " groups are %u positions\n",
                    cfg.slab_j, cfg.logI, effective_slab_j, area_jmax,
                    (unsigned)SLAB_TD_GROUP_POS);
            return 1;
        }
    }
    /* An out-of-range probe silently ALIASES another cell -- --probe 16384,0
     * lands on the real (-16384,1) -- so it would certify a coordinate nobody
     * asked about. */
    if (cfg.probe_j != 0xFFFFFFFFu) {
        const int32_t half = 1 << (cfg.logI - 1);
        if (cfg.probe_i < -half || cfg.probe_i >= half || cfg.probe_j >= cfg.J) {
            fprintf(stderr, "--probe i,j out of range: i must be in [%d,%d) and"
                    " j in [0,%u)\n", -half, half, cfg.J);
            return 1;
        }
    }
    if (!cfg.pipeline && ((uint64_t)1 << cfg.logI) * cfg.J > 0x80000000ull) {
        fprintf(stderr, "I*J must fit in 31 bits outside --pipeline; the pipeline"
                " uses j-slabs for larger rectangles\n");
        return 1;
    }
    /* Two limits that used to be silent. A 2 B or 4 B record carries the
     * in-region offset in 16 bits, so a region above 2^16 wraps and every
     * record past the wrap lands on the wrong cell; and the fused small sieve
     * derives j from a single shift, which assumes a region lies inside one
     * j-row. Both produced plausible-looking output rather than an error. */
    if (cfg.record_bytes != 2 && cfg.record_bytes != 4 && cfg.record_bytes != 8) {
        fprintf(stderr, "--record-bytes must be 2, 4 or 8 (got %d): any other"
                " value falls through to the 8-byte kernel while allocating the"
                " requested size, which writes out of bounds\n", cfg.record_bytes);
        return 1;
    }
    if (cfg.fill_mode == FILL_TWOLEVEL && cfg.record_bytes != 4) {
        fprintf(stderr, "--mode twolevel only has a 4-byte level-2 kernel;"
                " --record-bytes %d would launch the wrong specialisation\n",
                cfg.record_bytes);
        return 1;
    }
    if (cfg.J == 0 || cfg.reps < 1 || cfg.threads < 32 || cfg.threads > 1024) {
        fprintf(stderr, "--J must be > 0, --reps >= 1, --threads in [32,1024]\n");
        return 1;
    }
    /* Same rule --apply-threads has enforced all along, and for the same class
     * of reason -- it was simply never applied to the block width every OTHER
     * kernel launches with. k_intersect_compact runs a warp-wide inclusive scan
     * under a hardcoded 0xffffffff mask and broadcasts the atomic base from
     * lane 31 (bench_kernels.cu:899-910). A partial final warp has no lane 31,
     * so the base every thread in it reads is undefined.
     *
     * --threads 33 was accepted and ran to completion, reporting "intersect
     * counted 262538 survivors, rank scan 270888". The independent second count
     * turned that into a band FAILED rather than bad relations, which is the
     * gate working -- but it costs a whole band to say what one modulo says
     * here. */
    if (cfg.threads & 31) {
        fprintf(stderr, "--threads must be a multiple of 32 (got %d): the"
                " intersection kernel scans under a full warp mask and reads"
                " its atomic base from lane 31, which a partial warp does not"
                " have\n", cfg.threads);
        return 1;
    }
    /* The multiple of 32 is safety, not tidiness: --fill-merge runs the row
     * tier in these blocks, and its full-mask ballot needs whole warps. The
     * range matters too: 0 means "auto" so it can never be passed through, and
     * above 1024 every launch fails at runtime with a message that does not
     * mention this flag. */
    if (cfg.fill_threads != 0 &&
        (cfg.fill_threads < 32 || cfg.fill_threads > 1024
         || (cfg.fill_threads & 31))) {
        fprintf(stderr, "--fill-threads must be 0 (auto) or a multiple of 32 in"
                " [32,1024], got %d\n", cfg.fill_threads);
        return 1;
    }
    /* The grid-width query used to sit HERE. It now runs after the
     * --check-relations return further down, so that gate works on a box with
     * no GPU -- see the comment there. */
    /* The small sieve's warp tier strides by nwarps = threads >> 5. Below 32
     * that is ZERO -- an infinite loop on the device. A non-multiple of 32
     * leaves a partial warp whose lanes re-run warp-tier entries, double-adding
     * their logs. Neither is diagnosable from the output. */
    if (cfg.apply_threads != 0 &&
        (cfg.apply_threads < 32 || cfg.apply_threads > APPLY_THREADS_MAX
         || (cfg.apply_threads & 31))) {
        fprintf(stderr, "--apply-threads must be 0 (auto) or a multiple of 32 in"
                " [32,%d] (got %d): the small sieve strides by threads/32, so"
                " under 32 hangs and a partial warp double-counts, and"
                " k_apply's __launch_bounds__ makes %d a hard launch ceiling\n",
                APPLY_THREADS_MAX, cfg.apply_threads, APPLY_THREADS_MAX);
        return 1;
    }
    if (((uint64_t)1 << cfg.logI) * cfg.J % ((uint64_t)1 << cfg.log_region)) {
        fprintf(stderr, "I*J must divide evenly into 2^%d regions\n", cfg.log_region);
        return 1;
    }
    if (cfg.log_region > 16 && cfg.record_bytes < 8) {
        fprintf(stderr, "--region %d needs --record-bytes 8: a %d B record has"
                " only a 16-bit offset field\n", cfg.log_region, cfg.record_bytes);
        return 1;
    }
    if (cfg.log_region > cfg.logI && (cfg.small_sieve || cfg.pipeline)) {
        fprintf(stderr, "--region %d > --logI %d: %s assumes a region lies"
                " within one j-row.\n  Use a region <= 2^%d%s.\n",
                cfg.log_region, cfg.logI,
                cfg.pipeline ? "the slabbed pipeline" : "the fused small sieve",
                cfg.logI, cfg.pipeline ? "" : ", or --no-smallsieve");
        return 1;
    }
    {
        const uint32_t athr = (uint32_t)(cfg.apply_threads ? cfg.apply_threads : 512);
        /* --norm default (finding 167): exact Horner in the standalone harness
         * (for --verify); under --pipeline it needs the card
         * (tuned_card_defaults) and resolves at the device query below, beside
         * --sparse-apply. An explicit --norm interp is validated here so
         * unsupported shapes fail before touching the GPU. */
        if (!cfg.pipeline && cfg.norm_mode < 0) {
            cfg.norm_mode = NORM_HORNER;
        }
        if (cfg.norm_mode == NORM_INTERP) {
            if (!norm_interp_shape_ok(cfg.logI, cfg.log_region, athr)) {
                fprintf(stderr, "--norm interp needs --region in [7, logI] with"
                        " 64..960 words/warp in multiples of 64 (got logI=%d,"
                        " --region %d, --apply-threads %u)\n",
                        cfg.logI, cfg.log_region, athr);
                return 1;
            }
            if (!cfg.pipeline && (cfg.cell_bits != 16 || !cfg.apply_atomic)) {
                fprintf(stderr, "--norm interp needs 16-bit cells and"
                        " --apply-mode atomic\n");
                return 1;
            }
            if (!cfg.pipeline && cfg.verify) {
                fprintf(stderr, "--verify checks exact Horner cells and does not"
                        " apply to --norm interp\n");
                return 1;
            }
        }
    }
    /* Scale is free with 16-bit cells (see k_apply), but not unbounded: the
     * norm must fit under CINIT and each ideal's log must fit in the uint8
     * that fb_t carries. Refuse rather than saturate. */
    {
        const double cinit = (cfg.cell_bits == 16) ? 4096.0 : 255.0;
        /* c183's norm sizes, and only a sanity bound on a user-supplied
         * --scale in the single-side harness modes. The pipeline rechecks both
         * sides against their REAL derived maxnorm and lim after the scale is
         * derived; this one runs too early to see either. */
        const double maxnorm = (cfg.side == 1) ? 196.61 : 131.86;
        const double maxlogp = 27.0;           /* log2(alim) */
        const double scaled_norm = cfg.scale * maxnorm;
        const double scaled_logp = cfg.scale * maxlogp;
        uint32_t bound_unused;
        if (!isfinite(cfg.scale) || cfg.scale <= 0.0) {
            fprintf(stderr, "--scale %.17g must be finite and positive\n",
                    cfg.scale);
            return 1;
        }
        if (!isfinite(scaled_norm) || scaled_norm > cinit) {
            fprintf(stderr, "--scale %.3f x log2(maxnorm) %.1f exceeds CINIT %.0f\n",
                    cfg.scale, maxnorm, cinit);
            return 1;
        }
        if (!isfinite(scaled_logp) || scaled_logp > 255.0) {
            fprintf(stderr, "--scale %.3f x log2(p) %.0f exceeds the 8-bit"
                    " per-ideal log\n", cfg.scale, maxlogp);
            return 1;
        }
        /* In the one-side harness these are already the final parameters. The
         * pipeline derives both sides later from the first q, so checking its
         * placeholder defaults here could reject a valid final combination. */
        if (!cfg.pipeline &&
            sieve_bound_checked(cfg.scale, cfg.allowance, (uint32_t)cinit,
                                &bound_unused,
                                "single-side survivor parameters"))
            return 1;
    }


    printf("=== cuda-sieve bucket-fill benchmark ===\n");

    if (!poly_loaded && poly_load(polypath, &POLY) != 0) return 1;
    printf("polynomial %s: algebraic degree %d, skew %.4g\n",
           polypath, POLY.deg, POLY.skew);
    /* --sym: a symmetry of the ALGEBRAIC polynomial carries the q-lattice of
     * one root of f mod q onto that of another root of the same q, so one
     * algebraic sieve can serve a whole orbit of special-q.  Reported even
     * when it will not be used: that a job HAS the property is worth knowing,
     * and it is the only place the reader can see that --no-sym is doing
     * something.  Tested on the exact integer coefficients (sym.c). */
    cfg.sym_have = poly_symmetry(&POLY);
    if (cfg.sym_have)
        printf("  the algebraic polynomial is %s%s\n", sym_name(cfg.sym_have),
               cfg.sym ? "" : " -- not used (--no-sym)");
    if (cfg.sym && cfg.sym_have && cfg.pipeline && cfg.sq_side == 1) {
        /* THE OVERLAP OPTIONS COME OFF, and this is the one place it is
         * decided.  Each of them issues side 1 for a DIFFERENT special-q than
         * the slab loop is working on -- --fill-ahead a whole q early,
         * --slab-fill-ahead a slab early into the other workspace,
         * --fill-concurrent before side 1 is joined at all -- and a
         * follower's side 1 must not be issued at all.  --q-pipeline stays:
         * it issues both sides of the NEXT q at a point where that q's own
         * mode is already known, which is the one the sharing can answer for.
         *
         * `sq_side == 1` because the sharing itself is gated on it
         * (pipeline.cuh): the symmetry is the ALGEBRAIC polynomial's, and a
         * side-0 special-q gets one root per q from a degree-1 polynomial, so
         * every orbit is a singleton and there is no follower to protect.
         * Without that test a symmetric poly sieved with --sq-side 0 paid
         * --fill-ahead's ~3.6% and was refused --fill-concurrent outright,
         * for a feature that cannot engage.  sq_side is parsed well above
         * here, so this reads the user's value and not the default.
         *
         * Said out loud, with what it costs, rather than resolved silently:
         * --fill-ahead was measured at ~3.6% of a c135 band, against the
         * ~24% at orbit size 2 that sharing is for. */
        if (cfg.fill_concurrent && sym_set) {
            fprintf(stderr, "--fill-concurrent cannot run with --sym: it"
                    " issues side 0 before side 1's bitmap exists, and --sym's"
                    " followers have no side 1 of their own.\n"
                    "Drop one of the two (--no-sym keeps --fill-concurrent).\n");
            return 1;
        }
        if (cfg.fill_concurrent) {
            /* --sym is ON BY DEFAULT, so refusing here would turn an existing
             * --fill-concurrent command line into a hard failure the moment
             * the algebraic polynomial happens to be even or reciprocal --
             * blaming the user for a default they did not choose. What they
             * asked for wins; what they did not stands down, and says so. */
            printf("  --sym: off, because --fill-concurrent was asked for and"
                   " issues side 0 before side 1's bitmap exists; pass --sym"
                   " to refuse the combination instead\n");
            cfg.sym = 0;
        }
        /* Only if --sym is STILL on: the --fill-concurrent case above can
         * have stood it down, and suppressing the overlap options for a
         * feature that is now off would silently cost the run --fill-ahead's
         * ~3.6% for nothing.
         *
         * Printed unconditionally, not only when one of them was asked
         * for.  --slab-fill-ahead is still -1 here -- its default is the
         * card's and is resolved at the device query, which is BELOW this
         * point -- so a test of what was asked for cannot see the default it
         * is about to suppress.  Pinning it to 0 is what suppresses it: the
         * resolution only fills in a negative -- EXCEPT tuned_step, which
         * overwrites a saved value outright, so it carries its own sym guard. */
        if (cfg.sym) {
            printf("  --sym: --fill-ahead and --slab-fill-ahead off, because they"
                   " issue a side-1 sieve for a q the slab loop has not reached;"
                   " --q-pipeline is unaffected\n");
            cfg.fill_ahead = 0;
            cfg.slab_fill_ahead = 0;
        }
    }

    /* ---- sieve parameters: explicit flag > job file > derived > refuse ----
     *
     * A GGNFS .job file already carries rlim, alim, lpbr/lpba, mfbr/mfba and
     * the two lambdas. They used to be retyped onto the command line -- eight
     * flags transcribing a file this process has open -- which is both tedious
     * and a place for the two to silently disagree.
     *
     * Whatever is taken from the file is PRINTED, because a parameter that
     * appears from nowhere is worse than one that has to be typed. */
    {
        int used = 0;
        #define JOB_TAKE(cond, dst, src, name)                                 \
            do { if ((cond) && (src)) {                                        \
                     (dst) = (src);                                            \
                     printf("%s%s %u", used++ ? ", " : "  job file: ",         \
                            name, (unsigned)(src));                            \
                 } } while (0)
        JOB_TAKE(!rlim_set, rlim,     POLY.rlim, "rlim");
        JOB_TAKE(!alim_set, alim,     POLY.alim, "alim");
        JOB_TAKE(!lpb0_set, cfg.lpb0, POLY.lpbr, "lpbr");
        JOB_TAKE(!lpb_set,  cfg.lpb,  POLY.lpba, "lpba");
        JOB_TAKE(!mfb0_set, cfg.mfb0, POLY.mfbr, "mfbr");
        JOB_TAKE(!mfb_set,  cfg.mfb,  POLY.mfba, "mfba");
        #undef JOB_TAKE
        if (used) printf("\n");

        /* The .job file's lambdas are REPORTED, not applied.
         *
         * They are calibrated to GGNFS's survivor gate, and that calibration
         * does not transfer: on the SNFS job, same q range, gnfs-lasieve4I14e
         * loses 17.3% of its yield going from 91.8 to 87.5 bits where we lose
         * 0.07% going to 88.0. Importing the number inherits another tool's
         * tuning and, here, 13% of the trial-division input for one relation
         * in ten thousand. CADO's automatic is no better a source -- on this
         * job it is looser still (97.3 bits).
         *
         * So the default comes from sieve_allowance(), derived from our own
         * quantisation. The file's value is printed anyway, because it is
         * useful to see what the job's author intended and how far it sits
         * from what we chose. --allowance / --allowance0 override; so do
         * --lambda0 / --lambda1 if CADO's rule is wanted. */
        if (POLY.alambda > 0.0 && alim)
            printf("  job file: alambda %.3g -> %.2f bits (side 1), reported"
                   " only; the allowance is derived below\n",
                   POLY.alambda, job_allowance_bits(POLY.alambda, alim));
        if (POLY.rlambda > 0.0 && rlim)
            printf("  job file: rlambda %.3g -> %.2f bits (side 0), reported"
                   " only; the allowance is derived below\n",
                   POLY.rlambda, job_allowance_bits(POLY.rlambda, rlim));
    }

    /* HERE, not before poly_load: lpb/mfb/lim may all have come from the .job
     * file just read, and validating only the command line was validating the
     * half that the argument parser had already range-checked. */
    if (resolve_and_check_cofactor_config(&cfg, alim, rlim, cof_rounds,
                                          cof_budget)) return 1;

    /* --check-relations is pure host code -- it re-derives both norms from the
     * polynomial and divides. It cannot run before this point because lpb0/lpb
     * may have just come from the .job file, and it must run before the device
     * query below, because a fatal "cannot query the CUDA device" on a machine
     * with no GPU is exactly what stops an emitted relation file from being
     * verified on the box that has the file rather than the card. */
    if (check_rel)
        return check_relations(check_rel, &POLY, cfg.lpb0,
                              cfg.lpb ? cfg.lpb : 32) ? 1 : 0;

    /* The production pipeline validates q, primality and the exact root below.
     * The single-side harness intentionally permits a synthetic/composite q for
     * microbenchmarks, but q must still fit the transform representation and an
     * explicit rho must be canonical before qlat_build narrows it to int64_t. */
    if (!cfg.pipeline) {
        if (q < 2 || (q >> 32)) {
            fprintf(stderr, "bench: --q must be in [2, 2^32), got %llu\n",
                    (unsigned long long)q);
            return 1;
        }
        if (rho_set) rho %= q;
    }

    /* Which GPU. A BOINC client assigns one per task and reports it in
     * init_data.xml. Reading the command line alone left every task on a
     * multi-GPU host running on device 0 (reported by Greg Childers,
     * NFS@Home); see bench_boinc_gpu_device() for why "--device N" from the
     * client cannot be relied on.
     *
     * The ASSIGNMENT WINS over --device, which is the opposite of this file's
     * usual "explicit flag beats everything" rule, because here the flag is
     * not per-task: a --device in an app version's <cmdline> or a workunit
     * template is shared by every task on every host, so honouring it would
     * silently reinstate the all-tasks-on-one-card bug for the whole project.
     * The client is the only party that knows what else is running on the
     * host, and a volunteer excludes a card through cc_config <exclude_gpu>,
     * which the client already applies before computing this number. --device
     * therefore selects the card only when there is no assignment: standalone
     * runs, non-BOINC builds, and app versions the client treats as CPU-only.
     *
     * Whether an assignment arrived at all is the first thing to check when a
     * host reports every task on one card, so it goes to stderr, which BOINC
     * uploads with the result -- stdout is discarded with the slot. */
    if (!cuda_inited) {
        if (select_and_init_cuda_device(&cuda_device, blocking_sync, &ndev))
            return 1;
        cuda_inited = 1;
    }

    /* Grid width is 6 resident blocks per SM, so it MUST come from the device.
     * It was hardcoded 48*6 = 288 -- 48 being this box's 5070. On an 82-SM
     * 3090 that is 3.5 blocks/SM, i.e. 58% of the occupancy every tuning
     * decision in RESULTS.md assumed, which reads as the bigger card being
     * slower. Resolve it once here; run_pipeline() and bench_kernels.cu both
     * treat a nonzero cfg.blocks as final, so this reaches every launch.
     *
     * Queried and printed UNCONDITIONALLY, on stdout with every other startup
     * line. Printing only in the default case hid the number from exactly the
     * --blocks A/B that wants it, stderr dropped it from any run redirected
     * with `> log`, and a failed query used to leave cfg.blocks at 0 so the
     * three `48 * 6` fallbacks silently reinstated the 5070's SM count with no
     * diagnostic. There is no useful run on a device we cannot query, so a
     * failure here is fatal rather than a default.
     *
     * The current device is the one selected by --device or by the BOINC
     * assignment, or CUDA's default when there is neither. The line below
     * prints the actual selection. */
    {
        cudaDeviceProp prop;
        int dev = 0;
        int auto_blocks, effective_fill_blocks;
        if (cudaGetDevice(&dev) != cudaSuccess ||
            cudaGetDeviceProperties(&prop, dev) != cudaSuccess) {
            fprintf(stderr, "bench: cannot query the CUDA device -- refusing to"
                    " fall back to a hardcoded grid width\n");
            return 1;
        }
        snprintf(dev_name, sizeof dev_name, "%s", prop.name);
        /* NVML's own spelling of a bus ID: eight-digit domain, then bus and
         * device in two hex digits each. Function is always 0 for a GPU. */
        snprintf(dev_pci, sizeof dev_pci, "%08x:%02x:%02x.0",
                 prop.pciDomainID, prop.pciBusID, prop.pciDeviceID);
        dev_ordinal = dev;
        dev_count = ndev;

        /* Built-in defaults by card (tuned_card_defaults, tuned.h; STATUS row
         * 44): the pipeline only, like saved tuning, so harness numbers stay
         * reproducible. Resolved BEFORE saved tuning so its checks see the
         * warp cut this run would use. A flag or an applied entry still wins:
         * they set cfg.ss_warp_cut / cfg.fill_blocks, which ss_warp_cut() and
         * fill_blocks_auto() read first. */
        tuned_card_defaults_t card_def;
        tuned_card_defaults(prop.major, prop.minor, cfg.logI,
                            (int)prop.l2CacheSize, &card_def);
        if (cfg.pipeline) {
            cfg.ss_warp_cut_card = (uint32_t)card_def.ss_warp_cut;
            cfg.fill_blocks_card = card_def.fill_blocks;
        }

        /* --fill-rows at logI 16: the one row-tier default that is the
         * card's rather than logI's (FILL_ROWS_I16_MIN_SMS; bench.h carries
         * the measurement, and why it is an SM count and not a
         * tuned_card_defaults row). Settled HERE, where the card is first
         * known and BEFORE saved tuning, so tuned_step's claim to see a
         * resolved configuration stays true and everything below it reads one
         * answer. Its dependents -- --fill-merge's default and the five
         * refusals -- could not be answered in the argument block, and follow
         * it now. */
        if (cfg.fill_rows == FILL_ROWS_CARD) {
            cfg.fill_rows = prop.multiProcessorCount >= FILL_ROWS_I16_MIN_SMS
                          ? 4 : 0;
            printf("--fill-rows %d at logI 16 (%d SMs; on from %d)\n",
                   cfg.fill_rows, prop.multiProcessorCount,
                   FILL_ROWS_I16_MIN_SMS);
            if (fill_rows_dependents(&cfg, fill_row_bands_set)) return 1;
        }

        /* Saved tuning: the pipeline only. The harness reproduces RESULTS
         * numbers and must not pick up a machine's tuning. */
        if (cfg.pipeline)
            tuned_step(&cfg, &prop, argc, argv, tuned_path_arg, no_tuned,
                       alim, rlim, &tuned_applied, tuned_line, sizeof tuned_line);

        /* ---- the L2-keyed fill rules, FIRST PASS ------------------------
         *
         * --fill-gate-shift's card default (2 at logI <= 16 on >= 48 MB L2
         * when the slab's shift-2 gate fits inside L2/3), plus PR #13's
         * --fill-gate-coarse and --fill-passes. All three are functions of
         * the slab plan, so they are derived by the shared helper in
         * fillrules.cuh rather than written out here.
         *
         * THIS PASS USES THE PRE-CALIBRATION PLAN and so is not the last
         * word: run_pipeline re-derives all three from the plan slabcal
         * actually chose, and slabcal_probe derives them per candidate rung.
         * This pass is what every path that never calibrates runs with
         * (--slab-j, --no-slab-calib, a saved entry) and what the banner
         * prints, so it still has to be right.
         *
         * The device facts both later passes need go on cfg here, so they do
         * not have to query the device again. */
        cfg.l2_bytes = (size_t)(prop.l2CacheSize > 0 ? prop.l2CacheSize : 0);
        cfg.fill_gate_shift_card =
            (!fill_gate_shift_set && !(tuned_applied & TUNED_F_GATE_SHIFT))
            ? card_def.fill_gate_shift : -1;
        {
            slab_plan_t fplan;
            const int have = slab_make_plan(cfg.logI, cfg.log_region, cfg.J, 0u,
                                            cfg.slab_j, &fplan) == 0;
            fill_rules_t in, out;
            in.gate_coarse = cfg.fill_gate_coarse;
            in.passes      = cfg.fill_passes;
            in.gate_shift  = cfg.fill_gate_shift;
            in.gate_shift_from_card = cfg.fill_gate_shift_default;
            /* A value the user named stays; only auto is derived, and the
             * *_auto marks are what the later passes test. */
            cfg.fill_gate_coarse_auto = (cfg.fill_gate_coarse < 0);
            cfg.fill_passes_auto      = (cfg.fill_passes <= 0);
            fill_rules_for_plan(cfg.logI, cfg.log_region,
                                have ? (fplan.enabled ? fplan.jmax : (uint32_t)cfg.J)
                                     : (uint32_t)cfg.J,
                                cfg.l2_bytes, have && fplan.enabled, cfg.pipeline,
                                cfg.fill_gate, cfg.fill_gate_coarse_auto,
                                cfg.fill_passes_auto, cfg.fill_gate_shift_card,
                                FILL_GATE_SHIFT_DEFAULT, &in, &out);
            cfg.fill_gate_coarse = out.gate_coarse;
            cfg.fill_passes      = out.passes;
            cfg.fill_gate_shift = out.gate_shift;
            cfg.fill_gate_shift_default = out.gate_shift_from_card;
        }

        /* --fill-s0-dyn's default, which needs the card and the fill grid
         * (finding 186): off on sm_86 at logI 16 when k_fill_atomic runs the
         * timed 589824 x 32 grid, where side 0's fill there with uint2
         * records beat k_fill_s0_dyn on all three jobs (RTX 3060: -8.13%
         * de222b73, -4.16% c194, -3.86% AS276, 4 of 4 rounds); on elsewhere
         * (the 5070 lost 2.15% with k_fill_atomic; Ada untimed with uint2).
         * Read after saved tuning: an entry's or a flag's other --fill-blocks
         * or --fill-threads keeps side 0 on k_fill_s0_dyn, as it was when
         * such an entry was timed (row 64 onward), and does not move side 0
         * onto an untimed grid. A --fill-s0-dyn flag still wins. tune.sh
         * cannot time this choice (--fill-s0-dyn is not a tuned family). */
        if (cfg.fill_s0_dyn < 0) {
            const int s0_grid_timed =
                fill_blocks_auto(&cfg) == TUNED_CARD_FILL_BLOCKS &&
                (cfg.fill_threads ? cfg.fill_threads : FILL_THREADS_DEFAULT) ==
                    FILL_THREADS_DEFAULT;
            cfg.fill_s0_dyn_default = 1;
            cfg.fill_s0_dyn = (cfg.pipeline && card_def.fill_s0_atomic &&
                               s0_grid_timed) ? 0 : 1;
        }

        /* --slab-fill-ahead's default, which needs the card: on only on the
         * architecture where it won, sm_120 (tuned_card_defaults: the RTX
         * 5070 -7.2% on the I16 NFS@Home job, finding 160; the 5060 -4.44%,
         * STATUS row 44), under --q-pipeline, and with no row tier
         * (--fill-rows; at I16 that is the card's call and 0 only below
         * FILL_ROWS_I16_MIN_SMS SMs), whose kernels the ahead fill does not
         * confine. Its grid is a count of slots per SM (SLAB_FILL_BLOCKS_DEFAULT
         * per SLAB_FILL_DEFAULT_SMS, scaled), and at three times the right
         * grid it lost to off. Ada and the 3060 lost with it beside their best
         * fill grid, so other cards keep it off until timed there (bench/tune.sh
         * does that). Then the grid's refusal, which the default could not
         * answer before. */
        if (cfg.slab_fill_ahead < 0) {
            cfg.slab_fill_default = 1;
            cfg.slab_fill_ahead = cfg.pipeline && cfg.q_pipeline && !cfg.fill_rows &&
                card_def.slab_fill_ahead;
        }
        if (cfg.pipeline && cfg.slab_fill_blocks && !cfg.slab_fill_ahead) {
            /* Name --sym when IT is what turned it off: it suppresses
             * slab_fill_ahead above, so the old text told a user who DID pass
             * --slab-fill-ahead to add the flag already on their command
             * line, and slab_fill_default is 0 there so it could not even
             * say "by default on this card". */
            if (cfg.sym && cfg.sym_have)
                fprintf(stderr, "--slab-fill-blocks sets --slab-fill-ahead's"
                        " grid, and --sym turned it off (it issues a side-1"
                        " sieve for a q the slab loop has not reached); drop"
                        " --slab-fill-blocks, or add --no-sym to keep it\n");
            else
                fprintf(stderr, "--slab-fill-blocks sets --slab-fill-ahead's grid, and"
                        " it is off%s; add --slab-fill-ahead\n",
                        cfg.slab_fill_default ? " by default on this card" : "");
            return 1;
        }

        /* --sparse-apply's default (findings 164, 187): on only on the
         * architectures where it was timed, sm_86, sm_89, sm_90 and sm_120
         * (tuned_card_defaults), wherever --norm-gate is on and the launch
         * shape fits (logI in 12..17, region in 6..logI, 512 apply threads);
         * off elsewhere until timed on Turing/A100. An explicit --sparse-apply on an unsupported
         * shape is refused rather than silently running dense while the banner
         * and run log say sparse-apply=1. */
        {
            const int athr = cfg.apply_threads ? cfg.apply_threads : 512;
            const int sp_shape_ok = (cfg.logI >= SPARSE_APPLY_LOGI_MIN &&
                                     cfg.logI <= SPARSE_APPLY_LOGI_MAX &&
                                     cfg.log_region >= SPARSE_APPLY_REGION_MIN &&
                                     /* region fits the CHUNK above logI 16 */
                                     cfg.log_region <= cfg.logI
                                         - SPARSE_APPLY_LOG_NHALF(cfg.logI) &&
                                     athr == 512);
            /* Above logI 16 k_apply_sparse is 1-row only (chunking splits a row
             * within the block). Refuse an explicit 2-row there instead of
             * downgrading it to 1-row behind a banner that says "2 rows/block",
             * which is the same silent-mismatch this block exists to prevent. */
            if (cfg.pipeline && cfg.sparse_apply_rows == 2 &&
                cfg.logI > SPARSE_APPLY_LOGI_FULLROW) {
                fprintf(stderr, "--sparse-apply-rows 2 needs logI <= %d"
                        " (got logI=%d); above that each row is split into"
                        " %d chunks and only 1-row blocks exist\n",
                        SPARSE_APPLY_LOGI_FULLROW, cfg.logI,
                        1 << SPARSE_APPLY_LOG_NHALF(cfg.logI));
                return 1;
            }
            if (cfg.sparse_apply < 0) {
                cfg.sparse_apply_default = 1;
                cfg.sparse_apply = (cfg.pipeline && cfg.norm_gate && sp_shape_ok &&
                                    card_def.sparse_apply) ? 1 : 0;
            }
            if (cfg.pipeline && cfg.sparse_apply && !sp_shape_ok) {
                fprintf(stderr, "--sparse-apply needs logI in [%d, %d],"
                        " --region in [%d, %d], and --apply-threads 512"
                        " (got logI=%d, --region %d, --apply-threads %d)\n",
                        SPARSE_APPLY_LOGI_MIN, SPARSE_APPLY_LOGI_MAX,
                        SPARSE_APPLY_REGION_MIN,
                        cfg.logI - SPARSE_APPLY_LOG_NHALF(cfg.logI),
                        cfg.logI, cfg.log_region, athr);
                return 1;
            }
            if (cfg.pipeline && sparse_apply_rows_set && !cfg.sparse_apply) {
                if (!cfg.norm_gate)
                    fprintf(stderr, "--sparse-apply-rows needs --sparse-apply,"
                            " which is off (--norm-gate is off)\n");
                else if (!sp_shape_ok)
                    fprintf(stderr, "--sparse-apply-rows needs --sparse-apply,"
                            " which is off (needs logI in [%d, %d], --region"
                            " in [%d, logI], and --apply-threads 512)\n",
                            SPARSE_APPLY_LOGI_MIN, SPARSE_APPLY_LOGI_MAX,
                            SPARSE_APPLY_REGION_MIN);
                else
                    fprintf(stderr, "--sparse-apply-rows needs --sparse-apply,"
                            " which is off%s\n",
                            cfg.sparse_apply_default
                                ? " by default on this card; add --sparse-apply"
                                : "");
                return 1;
            }
        }

        /* --norm default under --pipeline (findings 167, 187): guarded
         * 128-cell quadratic log-norm interpolation on the timed architectures
         * (sm_86, sm_89, sm_90, sm_120 via tuned_card_defaults) whenever the
         * launch shape fits; exact Horner elsewhere until timed on Turing/A100. */
        if (cfg.norm_mode < 0) {
            const uint32_t athr = (uint32_t)(cfg.apply_threads ? cfg.apply_threads : 512);
            cfg.norm_mode_default = 1;
            cfg.norm_mode = (cfg.pipeline && card_def.norm_interp &&
                             norm_interp_shape_ok(cfg.logI, cfg.log_region, athr))
                                ? NORM_INTERP : NORM_HORNER;
        }

        /* Armed HERE, not later: everything above this point is argument
         * checking that cannot stall for two minutes, and everything below it
         * -- factor-base generation, the GPU root finder, resume, and the band
         * itself -- can. NVML is bound first so the very first report already
         * carries the one number that says which half of the machine is
         * stuck. */
        /* THE ONLY runlog_gpu_bind CALL. It used to be attempted here and
         * again at the run-log header, which put an unsynchronised second bind
         * -- one that assigns L.nvml_util/L.dev and then NULLs them and
         * dlcloses the library on failure -- alongside a watchdog thread
         * already reading and CALLING those pointers. The header below now
         * reports `nvml_bound` rather than re-binding, so the bind stays
         * single-threaded as it has always assumed it is. */
        if (!nvml_attempted && (watchdog_s > 0 || cfg.logpath)) {
            nvml_bound = runlog_gpu_bind(dev_pci) == 0;
            nvml_attempted = 1;
        }
        if (!wd_started && watchdog_s > 0 &&
            wd_start(watchdog_s, watchdog_kill_s, watchdog_log) == 0) {
            /* On EVERY exit, not just the one at the end of the band. There
             * are some seventy error returns below this point, plus
             * `return run_cofac(...)`, and each of them reaches main() and
             * exit() -- which tears down stdio and runs atexit handlers while
             * a live watchdog thread may be mid-report. */
            atexit(wd_stop);
            wd_started = 1;
        }
        if (wd_started) wd_phase("setup");
#ifdef HAVE_BOINC
        /* The one line that answers "did this task actually run on the card the
         * client gave it?". The grid: line below carries the same ordinal, but
         * on stdout, which the client discards with the slot directory. */
        fprintf(stderr, "BOINC: running on CUDA device %d of %d: %s\n",
                dev, ndev, prop.name);
#endif
        {
            const uint64_t ab = (uint64_t)prop.multiProcessorCount * 6u;
            if (!ab || ab > BENCH_BLOCKS_MAX ||
                ab > (uint64_t)prop.maxGridSize[0]) {
                fprintf(stderr, "bench: automatic grid %llu is outside the"
                        " supported/device range (max %d, policy max %d)\n",
                        (unsigned long long)ab, prop.maxGridSize[0],
                        BENCH_BLOCKS_MAX);
                return 1;
            }
            auto_blocks = (int)ab;
        }
        if (cfg.blocks && cfg.blocks > prop.maxGridSize[0]) {
            fprintf(stderr, "--blocks %d exceeds this device's grid-x limit %d\n",
                    cfg.blocks, prop.maxGridSize[0]);
            return 1;
        }
        effective_fill_blocks = fill_blocks_auto(&cfg);
        if (effective_fill_blocks > prop.maxGridSize[0]) {
            fprintf(stderr, "fill grid %d exceeds this device's grid-x limit %d\n",
                    effective_fill_blocks, prop.maxGridSize[0]);
            return 1;
        }
        /* L2 size rides on the card name, on BOTH branches. The fill geometry
         * is an absolute block count that is the same on every card measured,
         * which is itself the interesting thing -- L2 capacity does not explain
         * it (finding 51 already killed capacity, and the 1152 x 32 this
         * paragraph was written for fit cards with 48, 72 and 96 MB alike).
         * The count is now 4608 (finding 76, retuned on the c194 production
         * shape) and that value is measured on a 5070 ONLY, so the
         * same-on-every-card claim above stands for 1152 and is UNTESTED for
         * 4608 -- which is a further reason to print it. It is printed so a sweep log carries the
         * number instead of someone reconstructing it later from a card name.
         * Printing it only in the default branch would hide it from exactly the
         * --blocks A/B that wants it -- the defect the paragraph above this
         * block records having already fixed once. */
        if (cfg.blocks == 0) {
            cfg.blocks = auto_blocks;
            printf("grid: %d SMs x 6 = %d blocks (dev %d: %s, %d MB L2)\n",
                   prop.multiProcessorCount, cfg.blocks, dev, prop.name,
                   prop.l2CacheSize >> 20);
        } else {
            printf("grid: %d blocks on %d SMs (dev %d: %s, %d MB L2)  [--blocks;"
                   " auto would be %d]\n", cfg.blocks, prop.multiProcessorCount,
                   dev, prop.name, prop.l2CacheSize >> 20,
                   auto_blocks);
        }
        /* Reported, NOT resolved. cfg.fill_blocks/fill_threads stay 0 for
         * "auto" all the way to the launch sites, because k_fill_atomic and
         * k_fill_l1 have different defaults (the 1152 x 32 sweep was run on the
         * former only) and collapsing 0 here would erase the distinction they
         * need. Every ?: at a launch site is therefore live, not a dead
         * fallback -- and there is exactly one place per kernel that knows its
         * own default. */
        printf("grid: %d x %d for fill (absolute, not per SM)%s%s%s\n",
               fill_blocks_auto(&cfg),
               cfg.fill_threads ? cfg.fill_threads : FILL_THREADS_DEFAULT,
               !cfg.fill_blocks ? (cfg.fill_blocks_card ? "  [this card's default]" : "") :
               (tuned_applied & TUNED_F_FILL_BLOCKS) ? "  [tuned]" : "  [--fill-blocks]",
               cfg.fill_threads ? "  [--fill-threads]" : "",
               cfg.fill_merge ? "; on a one-slab plan, as --fill-merge reports" : "");
        if (cfg.small_sieve)
            printf("small sieve tiers: block m < %u, warp m < %u%s%s\n",
                   ss_block_cut(&cfg), ss_warp_cut(&cfg),
                   !cfg.ss_block_cut ? "" : (tuned_applied & TUNED_F_SS) ? "  [tuned]" : "  [--ss-block-cut]",
                   !cfg.ss_warp_cut  ? (cfg.ss_warp_cut_card ? "  [this card's default]" : "")
                                     : (tuned_applied & TUNED_F_SS) ? "  [tuned]" : "  [--ss-warp-cut]");
        /* A knob the banner does not name is a knob a log cannot prove was
         * live -- the --fill-blocks lesson (bench_kernels.cu, twolevel note).
         * --fill-streams reaches k_fill_atomic only, so say so HERE rather
         * than letting --mode twolevel swallow it silently. */
        /* NOT under --pipeline: the harness_only check below refuses the flag
         * there, and printing the banner first put the very line that check
         * exists to prevent into the log ahead of the refusal. */
        if (cfg.fill_streams > 1 && !cfg.pipeline)
            printf("fill concurrency: %d workspaces on %d streams"
                   "  [--fill-streams]%s\n", cfg.fill_streams, cfg.fill_streams,
                   cfg.fill_mode == FILL_ATOMIC
                       ? "" : "  ** IGNORED: --mode atomic only **");
    }

    /* ---- both sides in one process ---- */
    if (cofac_in) {
        if (cfg.cof_async_set) {
            fprintf(stderr, "bench: %s applies to --pipeline only\n",
                    cfg.cof_async ? "--cof-async" : "--no-cof-async");
            return 2;
        }
        if (!cfg.lpb)  cfg.lpb  = 32;
        if (!cfg.lim)  cfg.lim  = alim;
        if (!cfg.lim0) cfg.lim0 = rlim;
        return run_cofac(cofac_in, cfg.relations, cfg.lim0, cfg.lpb0,
                         cfg.lim, cfg.lpb, cof_rounds, cof_budget,
                         cfg.blocks ? cfg.blocks : 48 * 6, cfg.threads,
                         cfg.cof_meth0, cfg.cof_meth1, cfg.ecm_b1,
                         cfg.ecm_b2, cfg.ecm_curves, cfg.cof_abort_side,
                         cfg.cof_limbs0, cfg.cof_limbs, cfg.cof_mixed,
                         cfg.cof_chunk) ? 1 : 0;
    }

    /* Only the pipeline reads these, so outside it they were silent no-ops --
     * the very thing the harness_only block below calls an error in the other
     * direction. A run quoted as relation-targeted or lambda-tuned when it was
     * neither is the same defect either way. */
    if (!cfg.pipeline) {
        static const char *pipeline_only[] = {
            "--target-rels", "--lambda0", "--lambda1", "--sq-side",
            "--restart", "--stop-file", "--log", "--log-every",
            /* The kill is armed by run_pipeline_impl and nowhere else, so
             * outside --pipeline it is a silent no-op: the operator would be
             * told a give-up threshold was configured while the process could
             * still freeze forever. --watchdog itself is NOT here; its
             * reporting works in any mode. */
            "--watchdog-kill",
            "--slab-j", "--no-slab-calib", "--qspan", "--fill-concurrent",
            "--fill-rows", "--fill-row-bands", "--fill-gate", "--resieve-rows",
            "--fill-merge", "--no-fill-merge", "--fill-merge-cut",
            "--fill-skip57", "--no-fill-skip57",
            "--no-fill-gate", "--no-resieve-rows", "--q-pipeline",
            "--cof-async", "--no-cof-async",
            "--no-q-pipeline", "--q-prep", "--fill-ahead", "--no-fill-ahead",
            "--slab-fill-ahead", "--no-slab-fill-ahead", "--slab-fill-blocks",
            "--td-ahead", "--no-td-ahead",
            "--fill-gate-shift", "--fill-gate-coarse", "--fill-passes",
            "--fill-s0-dyn", "--no-fill-s0-dyn",
            "--fill-u2", "--no-fill-u2",
            "--resieve-scan", "--no-resieve-scan",
            "--resieve-scan-cap", "--resieve-scan-pairs", "--no-row-cap",
            "--norm-gate", "--no-norm-gate",
            "--sparse-apply", "--no-sparse-apply", "--sparse-apply-rows",
            "--tuned", "--no-tuned", NULL
        };
        int nbad = 0;
        for (int i = 1; i < argc; i++)
            for (int k = 0; pipeline_only[k]; k++)
                if (!strcmp(argv[i], pipeline_only[k])) {
                    fprintf(stderr, "bench: %s applies to --pipeline only\n",
                            argv[i]);
                    nbad++;
                }
        if (nbad) { fprintf(stderr, "  add --pipeline, or drop them.\n"); return 2; }
    }

    if (cfg.pipeline) {
        fb_t fb1, fbs1, fb0, fbs0;
        qsel_t *ql = NULL;
        sqgen_t *qgen = NULL;
        uint32_t nq = 0, capq = 0;
        int prc;
        int fb1_generated = 0;
        /* Options that belong to the measurement harness only. Shared with
         * --auto above so both paths refuse the exact same set. */
        {
            const int hrc = reject_harness_only_flags(argc, argv, &cfg, "--pipeline");
            if (hrc) return hrc;
        }
        /* The pipeline uses the FULL factor base up to each side's lim; the
         * special-q stream is separate and may continue beyond that lim.
         *
         * This comment used to say that truncating at the special-q "costs
         * relations outright -- 30 of 1,851 cofactors at the parity q differ
         * by exactly one prime in (q, alim]". That measurement was right and
         * the conclusion was wrong: those 30 are not lost, they are found
         * again when the special-q reaches that larger prime. Counting what a
         * single q loses, without asking whether a later q recovers it, is the
         * error -- and GGNFS's FB_bound truncation is deliberate duplicate
         * avoidance, not a limitation of its design.
         *
         * Measured on the SNFS job: 1.82 sq-side primes in range per relation
         * and 72% re-found when that prime is later sieved as q, giving 1.34
         * finds per unique relation -- ~25% of raw output is duplicates, and
         * we pay full trial division and cofactorisation on every one.
         * Calibrated against msieve's dedup of the c151: 10,594,292 duplicates
         * in 67,165,877 relations, 15.8%, which back-solves to the same 0.73
         * re-find probability. See task #26. */
        if (cfg.qlist && qrange_set) {
            fprintf(stderr, "bench --pipeline: --qlist and --qrange both give"
                    " the band; pass one\n");
            return 2;
        }
        if (!cfg.qlist && !qrange_set && !rho_set) {
            fprintf(stderr, "bench --pipeline: needs a real root of %s mod q."
                    " Pass --rho, --qlist, or --qrange for a band.\n"
                    "  A synthetic root is fine for a sieve microbenchmark but"
                    " not for a path that emits relations.\n",
                    cfg.sq_side ? "f" : "G");
            return 2;
        }
        if (!fbbound_set) fbbound = alim;
        if (!cfg.lim)  cfg.lim  = fbbound;
        if (!cfg.lim0) cfg.lim0 = rlim;
        if (!cfg.lpb)  cfg.lpb  = 32;
        if (!cfg.mfb)  cfg.mfb  = 92;

        /* BEFORE the existence check, which ACTS on the file: a --stop-file
         * with no --relations is a misconfiguration, and under a client the
         * check below would defer on it forever instead of saying so once. */
        if (cfg.stopfile && !cfg.relations) {
            fprintf(stderr, "bench: --stop-file needs --relations: there is no"
                    " checkpoint to stop against.\n");
            return 2;
        }
        /* A stop file that is still present would be honoured at the very
         * first q, so the run would drain nothing, rewrite the same
         * checkpoint and exit 0 -- telling a job queue the work succeeded
         * while making no progress, forever. Refuse to start instead, rather
         * than deleting a path the operator created.
         *
         * UNDER A CLIENT IT DEFERS INSTEAD OF FAILING, and --stop-file is
         * emphatically NOT refused there. An earlier version of this change
         * refused the combination outright on the theory that a client cannot
         * create the file, so the path was not a client path. That was wrong
         * twice over: the file is created by an OPERATOR to stop a task that
         * happens to be running under a client, and on Windows it is the only
         * mechanism that works at all -- the client stops tasks with
         * TerminateProcess, which runs no handler and cannot checkpoint on the
         * way out (pipeline.cuh's stop-hook note, and README's "use
         * --stop-file for a clean stop there"). Refusing it removed the only
         * clean stop a Windows volunteer task had.
         *
         * So the file means "do not run now", and a temporary exit is exactly
         * that: the client backs off and asks again, the .part and sidecar are
         * untouched, and removing the file resumes the work. A hard error here
         * would burn the work unit for an operator's pause. */
        if (cfg.stopfile && bench_path_exists(cfg.stopfile)) {
            if (bench_boinc_is_managed()) {
                fprintf(stderr, "bench: --stop-file %s exists; deferring to the"
                        " client rather than starting the band. Remove it to"
                        " resume.\n", cfg.stopfile);
                *outcome = BENCH_OUTCOME_STOPPED;
                return 0;
            }
            fprintf(stderr, "bench: --stop-file %s already exists; remove it"
                    " before starting.\n", cfg.stopfile);
            return 1;
        }

        wd_phase("setup.resume");
        /* ---- resume, before anything reads qmin (STATUS.md item 12a) ----
         *
         * Everything the fingerprint covers is settled by this point, which is
         * why the check lives here: it has to run before sqgen_create fixes the
         * band start and before the scale derivation below, whose result the
         * checkpoint overrides.
         *
         * THE LOCK COMES FIRST, ahead of --restart's unlink and ahead of the
         * factor-base parse. Taking it later meant --restart could delete a
         * running siever's .part and only then discover the lock -- reporting
         * the conflict after doing the damage, with the victim still writing
         * to an unlinked inode and its final rename doomed to ENOENT. */
        /* Length is checked here for the same reason the lock is taken here:
         * before --restart's unlink and before anything is opened. Discovering
         * an unusable --candidates path after remove(part) has already run
         * would report the problem having done the damage, which is precisely
         * what the lock ordering above exists to prevent. Once both pass, no
         * name derived anywhere in this program can truncate. */
        if ((cfg.relations && ckpt_path_usable(cfg.relations, "--relations")) ||
            (cfg.candidates && ckpt_path_usable(cfg.candidates, "--candidates")))
            return 1;
        if (cfg.relations) {
            if (ckpt_lock(cfg.relations, ckpt_lock_held,
                          sizeof ckpt_lock_held)) {
                ckpt_lock_held[0] = 0;
                return 1;
            }
            atexit(ckpt_unlock_held);
        }
        if (cfg.relations) {
            char part[CKPT_PATH_MAX], cpath[CKPT_PATH_MAX];
            char fp[17];
            bench_stat_t st;
            ckpt_t ck;
            if (ckpt_part_path(cfg.relations, part, sizeof part) ||
                ckpt_ckpt_path(cfg.relations, cpath, sizeof cpath))
                return 1;
            ckpt_fingerprint(&POLY, &cfg, fp);
            resume_recovery_t recovery;
            int part_exists;

            if (resume_recovery_init(&recovery, &cfg, part, cpath)) return 1;
            if (bench_stat_path(part, &st) == 0)
                part_exists = 1;
            else if (errno == ENOENT)
                part_exists = 0;
            else {
                perror(part);
                return 1;
            }

#define BOINC_RECOVER_OR_RETURN(why) do {                              \
                const int br_ = boinc_discard_bad_resume(&recovery, why); \
                if (br_ < 0) return 1;                                 \
                if (br_ > 0) goto resume_artifacts_ready;              \
            } while (0)

            /* A hard kill can land after fopen(NAME.part, "wb") creates the
             * staging file but before the first cofactor flush writes a
             * checkpoint. There is no resume ambiguity when that file is
             * empty: it contains no relation and restarting from the band's
             * beginning cannot duplicate or lose work. Heal that state here
             * so an unattended BOINC relaunch does not fail forever.
             *
             * A nonempty candidates .part is different: it may contain useful
             * uncheckpointed output even while the relations file is empty.
             * Preserve the old refusal in that case rather than silently
             * overwriting it. An absent or empty candidates file is safe to
             * restart alongside the empty relations file. */
            if (!cfg.restart && part_exists && st.st_size == 0) {
                bench_stat_t sidecar_st;
                int sidecar_missing = 0;
                int candidates_empty = 1, candidates_present = 0;
                char candidates_part[CKPT_PATH_MAX] = "";

                if (bench_stat_path(cpath, &sidecar_st)) {
                    if (errno == ENOENT)
                        sidecar_missing = 1;
                    else {
                        perror(cpath);
                        return 1;
                    }
                }
                if (sidecar_missing && cfg.candidates) {
                    bench_stat_t candidates_st;
                    if (ckpt_part_path(cfg.candidates, candidates_part,
                                       sizeof candidates_part))
                        return 1;
                    if (bench_stat_path(candidates_part, &candidates_st) == 0) {
                        candidates_present = 1;
                        candidates_empty = candidates_st.st_size == 0;
                    } else if (errno != ENOENT) {
                        perror(candidates_part);
                        return 1;
                    }
                }
                if (sidecar_missing && candidates_empty) {
                    printf("resume: discarding empty uncheckpointed %s; "
                           "starting the band from the beginning\n", part);
                    if (remove(part)) {
                        perror(part);
                        return 1;
                    }
                    if (candidates_present && remove(candidates_part)) {
                        perror(candidates_part);
                        return 1;
                    }
                    part_exists = 0;
                }
            }
            if (cfg.restart) {
                const char *restart_paths[6] = {
                    part, cpath, recovery.ckpt_tmp,
                    recovery.candidates_part, recovery.retry,
                    recovery.retry_tmp
                };
                if (part_exists)
                    printf("resume: --restart, discarding %s (%lld bytes)\n",
                           part, (long long)st.st_size);
                for (unsigned ri = 0; ri < 6; ri++) {
                    if (!restart_paths[ri][0]) continue;
                    if (remove(restart_paths[ri]) && errno != ENOENT) {
                        perror(restart_paths[ri]);
                        return 1;
                    }
                }
                autoparam_sidecar_remove(cfg.relations);
                part_exists = 0;
            } else if (part_exists) {
                const int r = ckpt_read(cfg.relations, &ck);
                /* Every branch here refuses rather than guesses. An existing
                 * .part is either resumable work or somebody else's data; the
                 * one thing this must never do is silently truncate it. */
                if (r == -1) {
                    BOINC_RECOVER_OR_RETURN("the .part has no checkpoint");
                    fprintf(stderr,
                        "bench: %s exists but %s does not.\n"
                        "  That file cannot be resumed automatically -- the"
                        " special-q that produced a relation\n"
                        "  cannot be recovered from the relation itself under"
                        " the full factor base (a line\n"
                        "  carries ~1.8 in-band primes and none of them is"
                        " marked). Move it aside, or pass\n"
                        "  --restart to discard it.\n", part, cpath);
                    return 1;
                }
                if (r == -2) {              /* ckpt_read explained why */
                    BOINC_RECOVER_OR_RETURN("the checkpoint is malformed");
                    return 1;
                }
                if (r == -3) return 1;       /* unreadable: ckpt_read explained */
                if (!cfg.candidates && ck.cand_bytes &&
                    bench_boinc_is_managed()) {
                    const int cr =
                        resume_recovery_add_checkpoint_candidate(&recovery,
                                                                 &ck);
                    if (cr < 0) return 1;
                    recovery.checkpoint_candidate_required = 1;
                    recovery.checkpoint_candidate_known = cr > 0;
                }
                if (!ckpt_fingerprint_matches(&POLY, &cfg, ck.fp)) {
                    BOINC_RECOVER_OR_RETURN(
                        "the checkpoint belongs to a different job");
                    fprintf(stderr,
                        "bench: %s belongs to a different job.\n"
                        "  checkpoint fingerprint %s, this run %s.\n"
                        "  Appending would produce a file whose lines all"
                        " verify and whose yield means\n"
                        "  nothing. Check the polynomial, lim/lpb/mfb, logI/J"
                        " and --sq-side, and the cofactor\n"
                        "  method, ECM plan, --cof-abort and --cof-rounds"
                        " (a different binary's defaults\n"
                        "  change those too), or --restart.\n",
                        cpath, ck.fp, fp);
                    return 1;
                }
                if (ck.rel_bytes > (unsigned long long)st.st_size) {
                    BOINC_RECOVER_OR_RETURN(
                        "the relation file is shorter than its checkpoint");
                    fprintf(stderr,
                        "bench: %s is %lld bytes but %s claims %llu.\n"
                        "  The relation file has been truncated or replaced"
                        " since the checkpoint.\n",
                        part, (long long)st.st_size, cpath, ck.rel_bytes);
                    return 1;
                }
                /* The candidates .part is truncated to a recorded offset just
                 * like the relations one, so it needs the same guard. Two ways
                 * it goes wrong unguarded: a short file is EXTENDED by
                 * ftruncate and the gap is a run of NULs no parser survives;
                 * and because --candidates is not part of the fingerprint, a
                 * resume that omitted it records cand_bytes = 0, so the next
                 * resume that supplies it again truncates the whole file away. */
                {
                    bench_stat_t cst;
                    int cpart_exists = 0;
                    const char *cpart = recovery.candidates_part;
                    if (cfg.candidates) {
                        if (bench_stat_path(cpart, &cst) == 0)
                            cpart_exists = 1;
                        else if (errno != ENOENT) {
                            perror(cpart);
                            return 1;
                        }
                    }
                    if (cfg.candidates && !ck.cand_bytes &&
                        cpart_exists && cst.st_size > 0) {
                        BOINC_RECOVER_OR_RETURN(
                            "candidate output is not represented by the checkpoint");
                        fprintf(stderr,
                            "bench: %s holds %lld bytes but the checkpoint"
                            " records none.\n"
                            "  It was written by a session run without"
                            " --candidates. Resuming would\n"
                            "  discard it; drop --candidates, or move the file"
                            " aside.\n", cpart, (long long)cst.st_size);
                        return 1;
                    }
                    if (cfg.candidates && ck.cand_bytes &&
                        (!cpart_exists || (unsigned long long)cst.st_size
                                          < ck.cand_bytes)) {
                        BOINC_RECOVER_OR_RETURN(
                            "candidate output is shorter than its checkpoint");
                        fprintf(stderr,
                            "bench: %s is missing or shorter than the %llu"
                            " bytes the checkpoint records.\n", cpart,
                            ck.cand_bytes);
                        return 1;
                    }
                    if (!cfg.candidates && ck.cand_bytes) {
                        BOINC_RECOVER_OR_RETURN(
                            "the checkpoint requires candidate output not supplied by this launch");
                        fprintf(stderr,
                            "bench: the checkpoint records %llu bytes of"
                            " candidates but --candidates was not given.\n"
                            "  Resuming would strand them. Pass the same"
                            " --candidates path, or --restart.\n",
                            ck.cand_bytes);
                        return 1;
                    }
                }
                {   /* Cheap, host-only, and it catches the case the
                     * fingerprint cannot: a .part that was hand-edited, or
                     * concatenated from another job, under a checkpoint that
                     * still matches. Proves the polynomial only.
                     *
                     * Skipped when the checkpoint records no relations
                     * (rel_bytes 0, the band's seed among others): resume
                     * truncates the whole .part, so nothing in it is kept.
                     * Sampling it read the torn final line of a kill -9 and
                     * refused a sound resume of any crash before the first
                     * in-loop checkpoint, 30 s into the band (finding 138). */
                    uint32_t nchecked = 0;
                    int bad = 0;
                    if (!ck.rel_bytes)
                        printf("  resume: the checkpoint records no relations;"
                               " none of %s is kept\n", part);
                    else
                        bad = check_relations_sample(part, &POLY, cfg.lpb0,
                                                     cfg.lpb, 8, ck.rel_bytes,
                                                     &nchecked);
                    if (bad < 0) return 1;
                    if (bad > 0) {
                        BOINC_RECOVER_OR_RETURN(
                            "sampled relations do not reconstruct");
                        fprintf(stderr,
                            "bench: %d of %u sampled relations in %s do not"
                            " reconstruct.\n"
                            "  Refusing to append to it.\n", bad, nchecked,
                            part);
                        return 1;
                    }
                }
                /* The single-q fallback builds ql[0] from --q/--rho and never
                 * consults the checkpoint, so resuming into it would truncate
                 * the .part, sieve one unrelated q, decide the band finished
                 * normally, rename over the final name and delete the sidecar
                 * -- presenting a multi-day partial band as complete. The band
                 * source is not in the fingerprint, so only this check stops
                 * it. */
                if (!cfg.qlist && !qrange_set) {
                    fprintf(stderr,
                        "bench: %s is a resumable band, but neither --qlist nor"
                        " --qrange was given.\n"
                        "  The single-q path cannot continue it. Supply the"
                        " original band, or --restart.\n", part);
                    return 1;
                }
                cfg.resume = 1;
                cfg.resume_q = ck.next_q;
                cfg.resume_rho = ck.next_rho;
                cfg.resume_rel_bytes = ck.rel_bytes;
                cfg.resume_cand_bytes = ck.cand_bytes;
                cfg.resume_nrel = ck.nrel;
                cfg.resume_nq = ck.nqdone;
                /* The gate must not move mid-run. scale/allowance are derived
                 * once from the band's FIRST q and held band-wide; re-deriving
                 * them here from the resume q would sieve the rest of the job
                 * against a different survivor bound than the part already on
                 * disk. Carried in the checkpoint, restored here, and marked
                 * as explicit so the derivation below leaves them alone. */
                cfg.scale = ck.scale;   scale_set = 1;
                cfg.scale0 = ck.scale0; scale0_set = 1;
                cfg.allowance = ck.allowance;   allowance_set = 1;
                cfg.allowance0 = ck.allowance0; allowance0_set = 1;
                if (qrange_set && cfg.qmin > ck.next_q) {
                    fprintf(stderr,
                        "bench: --qrange starts at %llu but the checkpoint"
                        " resumes at %llu.\n"
                        "  The gap would never be sieved.\n",
                        (unsigned long long)cfg.qmin,
                        (unsigned long long)ck.next_q);
                    return 1;
                }
                if (qrange_set) {
                    /* Before the overwrite, not after: this is the only
                     * record of where the band began, and the progress
                     * estimator needs it or a resumed run's bar restarts at 0
                     * and climbs through the REMAINING span. */
                    cfg.resume_qmin = cfg.qmin;
                    cfg.qmin = ck.next_q;
                }
                /* --nq counts this session's q, so a resumed run must not be
                 * handed the whole original budget again. */
                if (cfg.nq_max) {
                    cfg.nq_max = ck.nqdone >= cfg.nq_max
                        ? 0 : (uint32_t)(cfg.nq_max - ck.nqdone);
                    if (!cfg.nq_max) {
                        printf("resume: --nq already satisfied by %llu"
                               " completed q; nothing to do\n", ck.nqdone);
                        return 0;
                    }
                }
                /* Here and not at the fingerprint test: every refusal and
                 * early exit is above (two reviews, 2026-12-01), so this
                 * prints only on a resume that goes on to write. */
                if (strcmp(ck.fp, fp) != 0) {
                    printf("  resume: accepting legacy norm=interp checkpoint"
                           " fingerprint %s (will upgrade to %s)\n",
                           ck.fp, fp);
                }
                printf("resume: %s at q=%llu rho=%llu -- %llu relations,"
                       " %llu q done, %llu bytes kept\n",
                       part, (unsigned long long)ck.next_q,
                       (unsigned long long)ck.next_rho,
                       ck.nrel, ck.nqdone, ck.rel_bytes);
                printf("        scale %.4f/%.4f allowance %.2f/%.2f restored"
                       " from the checkpoint\n",
                       cfg.scale, cfg.scale0, cfg.allowance, cfg.allowance0);
            } else {
                bench_stat_t checkpoint_st;
                if (bench_stat_path(cpath, &checkpoint_st) == 0) {
                    BOINC_RECOVER_OR_RETURN(
                        "a checkpoint exists without its relation file");
                    fprintf(stderr,
                        "bench: %s exists but %s does not. Remove the checkpoint"
                        " to start fresh.\n", cpath, part);
                    return 1;
                }
                if (errno != ENOENT) {
                    perror(cpath);
                    return 1;
                }
            }
        }
resume_artifacts_ready:
#undef BOINC_RECOVER_OR_RETURN

        if (auto_write_sidecar_after_lock && cfg.relations) {
            if (autoparam_sidecar_write(cfg.relations, &POLY, &auto_saved_pins,
                                        &auto_saved_plan) != 0) {
                fprintf(stderr, "bench --auto: failed to write resume plan sidecar\n");
                return 1;
            }
        }
        if (auto_write_artifacts_after_lock) {
            if (auto_job_buf[0]) {
                if (autoparam_write_resolved_job(auto_job_buf, &POLY,
                                                 &auto_saved_plan, polypath,
                                                 auto_repro_cmd) != 0) {
                    if (auto_write_job) return 1;
                    fprintf(stderr, "bench --auto: warning: failed to write %s\n",
                            auto_job_buf);
                }
            }
            if (auto_fb_buf[0]) {
                if (autoparam_write_msieve_fb(auto_fb_buf, &POLY,
                                              &auto_saved_plan) != 0) {
                    fprintf(stderr, "bench --auto: warning: failed to write %s\n",
                            auto_fb_buf);
                }
                /* Say it, because the .fb's A lines then disagree with the
                 * .job's cN lines on sign and that looks like a bug. msieve's
                 * -nc3 refuses a negative leading algebraic coefficient and
                 * exits 0, so the .fb carries -F; see neg_dec() in
                 * autoparam.c. Both describe the same number field. */
                else if (POLY.deg >= 0 && POLY.deg < BENCH_NCOEFF &&
                         POLY.cs[POLY.deg][0] == '-')
                    printf("bench --auto: %s: leading algebraic coefficient is "
                           "negative, so A0..A%d are written negated (msieve "
                           "-nc3 refuses the negative sign; same number field, "
                           "relations unaffected)\n", auto_fb_buf, POLY.deg);
            }
        }

        /* --qlist is read HERE, before the factor base, for two reasons. It
         * needs nothing from the base, so a missing or malformed list should
         * fail before a 29 MB parse rather than after it. And the scale
         * derivation below reads ql[0] to build its lattice: this block used
         * to sit ~90 lines further down, past that point, so --qlist left nq
         * at 0 and the derivation silently fell back to the hardcoded default
         * q -- a c183-sized lattice for whatever job was actually running,
         * with the wrong scale applied to the entire band. --qrange was
         * unaffected only because it happens to populate ql[] earlier. */
        if (cfg.qlist) {
            FILE *f = fopen(cfg.qlist, "r");
            char line[256];
            if (!f) { perror(cfg.qlist); return 1; }
            unsigned long lno = 0;
            while (fgets(line, sizeof line, f)) {
                unsigned long long qq, rr;
                const char *s = line;
                lno++;
                while (*s == ' ' || *s == '\t') s++;
                if (*s == '#' || *s == '\n' || *s == '\r' || !*s) continue;
                /* Was `continue`. A typo'd or wrongly-columned q-list then ran
                 * as a SHORTER band with no diagnostic at all -- the count
                 * printed below was the only hint, and only if you knew what it
                 * should have been. */
                if (sscanf(s, "%llu %llu", &qq, &rr) != 2) {
                    fprintf(stderr, "%s:%lu: expected `q rho`, got: %s",
                            cfg.qlist, lno, line);
                    fclose(f); free(ql); return 1;
                }
                /* One validator serves q-lists, generated ranges and the
                 * single-q path. Besides primality it checks the exact root and
                 * reduces rho before qlat_build can narrow it to int64_t. */
                /* zero-initialised: --sym's grouping fields are the
                 * pipeline's to fill, and sym_map == 0 is "sieve this q in
                 * full", which is what every selection starts as. */
                qsel_t ent = {};
                ent.q = qq; ent.rho = rr;
                if (validate_qsel_or_report(&ent, &POLY, cfg.sq_side,
                                            cfg.qlist, lno)) {
                    fclose(f); free(ql); return 1;
                }
                if (nq == capq) {
                    capq = capq ? capq * 2 : 256;
                    ql = (qsel_t *)realloc(ql, (size_t)capq * sizeof(qsel_t));
                    if (!ql) { fclose(f); return 1; }
                }
                /* ent, not (qq, rr): validate_qsel_or_report has reduced rho
                 * mod q in place, and that canonical form is what the lattice
                 * build and the checkpoint sidecar must both see. */
                ql[nq++] = ent;
                /* When resuming, --nq is a budget for THIS session and the
                 * resume point may be past this many entries, so the list
                 * cannot be truncated until after the skip below. */
                if (!cfg.resume && cfg.nq_max && nq >= cfg.nq_max) break;
            }
            fclose(f);
            if (!nq) { fprintf(stderr, "%s: no `q rho` pairs\n", cfg.qlist); return 1; }
            printf("band: %u special-q from %s\n", nq, cfg.qlist);
            /* --sym: into orbit order HERE, before the resume scan below.
             * That scan drops the already-sieved prefix BY POSITION, so the
             * list has to be in the order the band consumes it first -- with
             * the grouping done later, inside the sieve loop, the prefix it
             * dropped was the wrong set and a resumed band silently skipped
             * or repeated special-q. */
            /* sq_side == 1 to MATCH THE PIPELINE'S OWN GATE. Grouping sets
             * sel->sym_map, and build_lat maps the leader's basis on nothing
             * but a non-zero sym_map -- no side test there -- so without this
             * a side-0 run groups by the ALGEBRAIC symmetry and either fails
             * the band outright (the congruence check rejects the mapped
             * basis) or quietly sieves an (a,b) window --no-sym would not
             * have, all while the banner reports --sym off for side 0. */
            if (cfg.sym && cfg.sym_have && cfg.sq_side == 1 &&
                sym_group_qlist(cfg.sym_have, ql, nq)) {
                free(ql); return 1;
            }
            /* A list is resumed by POSITION, not by q: the checkpoint names the
             * exact (q, rho) pair that was next, and the list may legitimately
             * repeat a q with different roots. An entry that is not in this
             * list means the list changed under the checkpoint, which is the
             * same class of error as a fingerprint mismatch. */
            if (cfg.resume) {
                uint32_t at = 0;
                while (at < nq && !(ql[at].q == cfg.resume_q &&
                                    ql[at].rho == cfg.resume_rho)) at++;
                if (at == nq) {
                    fprintf(stderr,
                        "bench: the checkpoint resumes at q=%llu rho=%llu,"
                        " which is not in %s.\n",
                        (unsigned long long)cfg.resume_q,
                        (unsigned long long)cfg.resume_rho, cfg.qlist);
                    free(ql); return 1;
                }
                printf("resume: skipping the first %u entries of %s\n",
                       at, cfg.qlist);
                memmove(ql, ql + at, (size_t)(nq - at) * sizeof(qsel_t));
                nq -= at;
                if (cfg.nq_max && nq > cfg.nq_max) nq = cfg.nq_max;
                if (!nq) {
                    printf("resume: %s is exhausted; nothing to do\n",
                           cfg.qlist);
                    free(ql); return 0;
                }
            }
        }

        /* --qrange is a stream of prime ideals, independent of the factor
         * base.  lim bounds the small ideals used by sieve/TD; it is not an
         * upper bound on q.  Cache only the first generated pair because norm
         * and byte-scale setup needs its lattice before run_pipeline starts;
         * the rest are pulled on demand so MIN: can run until the relation
         * target without allocating a list through 2^32. */
        if (qrange_set) {
            int qr;
            if (!cfg.qmax && !cfg.target_rels && !cfg.nq_max) {
                fprintf(stderr, "bench: open --qrange MIN: needs --target-rels"
                                " or --nq as a stopping condition\n");
                return 2;
            }
            /* sqgen counts every pair it EMITS against its nqmax, and the
             * resume wind-forward below discards up to deg-1 of them to reach
             * the exact root. Charging those to the budget makes the generator
             * stop early and report "q range exhausted" on a range that is
             * nowhere near it, so when resuming the count limit is enforced by
             * run_pipeline's own nqdone check instead. */
            qgen = sqgen_create(&POLY, cfg.sq_side, cfg.qmin, cfg.qmax,
                                cfg.resume ? 0 : cfg.nq_max);
            if (!qgen) return 1;
            /* --sym: BEFORE the first pull and before the resume wind below,
             * so that the stream this winds through is the stream the band
             * emits.  Set on the generator rather than applied downstream
             * for exactly that reason. */
            /* Same side gate as the --qlist path above, same reason. */
            if (sqgen_set_symmetry(qgen,
                    (cfg.sym && cfg.sq_side == 1) ? cfg.sym_have : 0u)) {
                sqgen_free(qgen); return 1;
            }
            ql = (qsel_t *)malloc(sizeof(*ql));
            if (!ql) { sqgen_free(qgen); return 1; }
            qr = sqgen_next(qgen, ql);
            if (qr < 0) {
                fprintf(stderr, "bench: special-q generator failed before its"
                                " first result\n");
                free(ql); sqgen_free(qgen); return 1;
            }
            if (qr == 0) {
                if (cfg.qmax)
                    fprintf(stderr, "bench: no affine special-q roots in"
                            " [%llu, %llu]\n",
                            (unsigned long long)cfg.qmin,
                            (unsigned long long)cfg.qmax);
                else
                    fprintf(stderr, "bench: no affine special-q roots from"
                            " %llu through the 32-bit q range\n",
                            (unsigned long long)cfg.qmin);
                free(ql); sqgen_free(qgen); return 1;
            }
            if (validate_qsel_or_report(ql, &POLY, cfg.sq_side,
                                        "bench: generated special-q", 0)) {
                free(ql); sqgen_free(qgen); return 1;
            }
            nq = 1;
            /* cfg.qmin is already the checkpoint's q, but a prime carries one
             * (q, rho) entry per affine root and the stop may have landed on
             * the second or third of them. Wind forward to the exact pair --
             * restarting at the first root of that q would re-sieve roots
             * whose relations are already in the file. */
            if (cfg.resume) {
                int guard = 0;
                while ((ql->q != cfg.resume_q || ql->rho != cfg.resume_rho) &&
                       ++guard <= BENCH_NCOEFF) {
                    qr = sqgen_next(qgen, ql);
                    if (qr <= 0) break;
                }
                if (ql->q != cfg.resume_q || ql->rho != cfg.resume_rho) {
                    fprintf(stderr,
                        "bench: the generator does not produce q=%llu rho=%llu"
                        " at the checkpoint.\n"
                        "  --sq-side or the polynomial has changed since it was"
                        " written.\n",
                        (unsigned long long)cfg.resume_q,
                        (unsigned long long)cfg.resume_rho);
                    free(ql); sqgen_free(qgen); return 1;
                }
            }
            if (cfg.qmax)
                printf("band: generated prime special-q roots on side %d in"
                       " [%llu, %llu]\n", cfg.sq_side,
                       (unsigned long long)cfg.qmin,
                       (unsigned long long)cfg.qmax);
            else
                printf("band: generating prime special-q roots on side %d from"
                       " %llu upward\n", cfg.sq_side,
                       (unsigned long long)cfg.qmin);
        }

        /* Construct and validate the single-q selection BEFORE scale/norm
         * derivation. The old path waited until after both factor bases were
         * loaded, so q=0 reached qlat_build and the synthetic-rho expression,
         * a composite q could become a relation factor, and rho>=2^63 was
         * narrowed before it was canonicalised. */
        if (!cfg.qlist && !qrange_set) {
            ql = (qsel_t *)malloc(sizeof(*ql));
            if (!ql) return 1;
            *ql = (qsel_t){};
            ql[0].q = q;
            ql[0].rho = rho;
            if (validate_qsel_or_report(ql, &POLY, cfg.sq_side,
                                        "bench: --q/--rho", 0)) {
                free(ql);
                return 1;
            }
            nq = 1;
            printf("band: one validated special-q on side %d\n", cfg.sq_side);
        }

        /* Derive the byte scale and survivor allowance from the polynomial,
         * as las does. This is UNCONDITIONAL. It used to sit behind
         * --auto-params, whose "off" state was not a mode but a frozen copy of
         * the c183's derived constants -- correct for exactly one polynomial
         * and quietly wrong for every other. An explicit --scale/--allowance
         * still overrides, which is the override that was actually wanted.
         *
         * The scale depends on the largest norm over the sieve rectangle,
         * which needs a q-lattice. The q list or streaming generator has
         * already supplied its first pair above. Derive the real scale first,
         * then load the factor base once with that scale. */
        {
            qlat_t L0; norm_t N1, N0;
            double m1, m0;
            uint32_t bound1 = 0, bound0 = 0;
            const uint64_t q0 = ql[0].q;
            const uint64_t rh0 = ql[0].rho;
            poly_t P0 = POLY;      /* side 0's norm is G = Y1*x + Y0, degree 1 */
            P0.deg = 1; P0.c[0] = P0.y0; P0.c[1] = P0.y1;
            for (int z = 2; z < BENCH_NCOEFF; z++) P0.c[z] = 0.0;
            qlat_build(&L0, q0, rh0, POLY.skew);
            /* Only the sq side's norm carries a factor of q to divide out.
             * Passing is_sqside=1 for side 1 unconditionally made side 0's
             * maxnorm ~log2(q) too large and side 1's too small whenever the q
             * lives on the rational side -- a ~25-bit error in both scales, in
             * opposite directions. */
            norm_setup(&N1, &POLY, &L0, cfg.logI, cfg.J, 1.0, cfg.sq_side == 1);
            norm_setup(&N0, &P0,   &L0, cfg.logI, cfg.J, 1.0, cfg.sq_side == 0);
            m1 = (double)(N1.log2M - N1.bias);
            m0 = (double)(N0.log2M - N0.bias);
            if (!isfinite(m1) || !isfinite(m0)) {
                fprintf(stderr, "derived scale: nonfinite maxnorm"
                        " (side1 %.17g, side0 %.17g)\n", m1, m0);
                return 1;
            }
            /* An explicit --scale / --allowance is a deliberate override: it
             * is how a swept operating point, or a bound the job file does not
             * express, gets stated. */
            if (!scale_set)  cfg.scale  = las_scale(m1);
            if (!scale0_set) cfg.scale0 = las_scale(m0);
            if (!isfinite(cfg.scale) || cfg.scale <= 0.0 ||
                !isfinite(cfg.scale0) || cfg.scale0 <= 0.0) {
                fprintf(stderr, "derived scale: degenerate maxnorm"
                        " (side1 %.2f, side0 %.2f)\n", m1, m0);
                return 1;
            }
            /* The startup guards on --scale ran long before this point and
             * against the c183's norm sizes, so a DERIVED scale never met
             * them. Factor-base logs are uint8 values and are now rejected if
             * they do not fit; recheck here, on both sides, against the real
             * bounds so failure precedes the expensive factor-base load. */
            {
                const double cinit = (cfg.cell_bits == 16) ? 4096.0 : 255.0;
                const struct { double sc, mx; uint32_t lim; const char *nm; } chk[2] = {
                    { cfg.scale,  m1, fbbound, "side 1" },
                    { cfg.scale0, m0, rlim,    "side 0" }
                };
                for (int z = 0; z < 2; z++) {
                    const double lg = chk[z].lim > 1
                        ? log((double)chk[z].lim) / log(2.0) : 0.0;
                    const double sn = chk[z].sc * chk[z].mx;
                    const double sp = chk[z].sc * lg;
                    if (!isfinite(sn) || sn > cinit) {
                        fprintf(stderr, "%s: scale %.3f x log2(maxnorm) %.1f"
                                " exceeds CINIT %.0f\n",
                                chk[z].nm, chk[z].sc, chk[z].mx, cinit);
                        return 1;
                    }
                    if (!isfinite(sp) || sp > 255.0) {
                        fprintf(stderr, "%s: scale %.3f x log2(lim) %.1f exceeds"
                                " the 8-bit per-ideal log\n",
                                chk[z].nm, chk[z].sc, lg);
                        return 1;
                    }
                }
            }
            /* Default: our own rule, mfb + the slack our approximation needs.
             * --lambda0/--lambda1 opt back into CADO's rule for anyone who
             * wants it; an explicit --allowance overrides both. */
            if (!allowance_set)
                cfg.allowance  = lambda1_set
                    ? las_allowance(m1, cfg.scale, lambda1,
                                    cfg.lpb ? cfg.lpb : 32,
                                    cfg.mfb ? cfg.mfb : 92)
                    : sieve_allowance(m1, cfg.scale, cfg.mfb ? cfg.mfb : 92);
            if (!allowance0_set)
                cfg.allowance0 = lambda0_set
                    ? las_allowance(m0, cfg.scale0, lambda0, cfg.lpb0, cfg.mfb0)
                    : sieve_allowance(m0, cfg.scale0, cfg.mfb0);
            if (sieve_bound_checked(cfg.scale, cfg.allowance, 4096u, &bound1,
                                    "side 1 survivor parameters") ||
                sieve_bound_checked(cfg.scale0, cfg.allowance0, 4096u, &bound0,
                                    "side 0 survivor parameters"))
                return 1;
            /* uint32_t, matching pipe_side_init. The (unsigned char) this used
             * to print through wrapped any bound above 255 -- legal against a
             * 16-bit cell with CINIT 4096 -- so the banner disagreed with the
             * bound the sieve actually ran. */
            printf("params from q=%llu: side 1 log2(maxnorm)=%.2f scale=%.3f"
                   " allowance=%.2f bound=%u\n", (unsigned long long)q0, m1,
                   cfg.scale, cfg.allowance, bound1);
            printf("                    side 0 log2(maxnorm)=%.2f scale=%.3f"
                   " allowance=%.2f bound=%u\n", m0, cfg.scale0, cfg.allowance0,
                   bound0);
            /* An allowance far above mfb admits survivors that classify will
             * then reject: the sieve keeps a position whose cofactor is bigger
             * than the cofactoriser is willing to touch, and the whole resieve
             * and trial division for it is thrown away.
             *
             * SOME slack is right -- the survivor test is a byte-quantised log
             * approximation, so a bound at exactly mfb loses relations to
             * rounding. One byte unit is 1/scale bits, and ~1 bit of slack is
             * what that buys. Beyond that it is pure waste. Measured on the
             * SNFS job (rlambda 3.4 -> 91.80 against mfbr 88):
             *
             *     91.80  120,317 survivors/q   10,313 relations
             *     89.00   99,808 survivors/q   10,312   (-0.01%)
             *     88.00   90,782 survivors/q   10,306   (-0.07%)
             *     85.00   74,849 survivors/q    9,668   (-6.25%)
             *
             * so 17% of the trial-division input was buying one relation in
             * ten thousand. Warned rather than clamped: it is the job file's
             * stated parameter and silently overriding it would make a run
             * something other than what was asked for. */
            {
                const double sl1 = cfg.allowance  - (double)(cfg.mfb ? cfg.mfb : 92);
                const double sl0 = cfg.allowance0 - (double)cfg.mfb0;
                /* Compared against what the derivation WOULD have produced,
                 * not against a fixed number of bits over mfb. A fixed 2.0
                 * threshold fired on the derived default itself whenever
                 * scale < 1 -- which happens for any maxnorm above 254 bits,
                 * since slack is 2/scale -- telling the operator to "drop the
                 * override" and use the very value already in force.
                 *
                 * Per side, too: one overridden side used to print and
                 * "correct" both, naming a side-0 override that was never
                 * passed. */
                const double d1 = sieve_allowance(m1, cfg.scale,
                                                  cfg.mfb ? cfg.mfb : 92);
                const double d0 = sieve_allowance(m0, cfg.scale0, cfg.mfb0);
                if (cfg.allowance > d1 + 0.01)
                    fprintf(stderr,
                        "note: side 1 allowance %.2f is %.2f bits looser than"
                        " the derived %.2f; the surplus\n"
                        "      admits survivors the cofactoriser then rejects"
                        " (mfb %u).\n",
                        cfg.allowance, cfg.allowance - d1, d1,
                        cfg.mfb ? cfg.mfb : 92);
                if (cfg.allowance0 > d0 + 0.01)
                    fprintf(stderr,
                        "note: side 0 allowance %.2f is %.2f bits looser than"
                        " the derived %.2f; the surplus\n"
                        "      admits survivors the cofactoriser then rejects"
                        " (mfb %u).\n",
                        cfg.allowance0, cfg.allowance0 - d0, d0, cfg.mfb0);
                (void)sl1; (void)sl0;
            }
            /* Setup's own label. Without one the phase read whatever the last
             * resume gate had set, so a stall in the GPU root finder was
             * reported under the name of a scan that finished minutes before
             * -- sending the operator to the wrong code. */
            wd_phase("setup.factor_base");
            if (cfg.cadofb) {
                if (fb_load_cado(cfg.cadofb, cfg.scale, &fb1) != 0) return 1;
            } else if (fbpath_set) {
                /* Explicit --fb retains the legacy GGNFS .afb.0 path for
                 * sieve-only/debug use.  It remains unsuitable for relation
                 * production because it carries no prime-power metadata. */
                if (fb_load(fbpath, &fb1) != 0) return 1;
                if (fb_fill_logp(&fb1, cfg.scale) != 0) return 1;
            } else {
                /* Production default: regenerate the complete algebraic FB on
                 * the assigned GPU.  --fbbound is a truncation knob, not an
                 * extension beyond the job's alim, matching the file-backed
                 * path and the reporting below. */
                const uint32_t genlim = fbbound < alim ? fbbound : alim;
                fprintf(stderr,
                        "bench: no --fb1 supplied; generating algebraic factor base on GPU through %u\n",
                        genlim);
                if (afb_build_gpu(&POLY, genlim, maxbits, cfg.scale, -1, 0, 1,
                                  &fb1) != 0)
                    return 1;
                fb1_generated = 1;
            }
        }
        if (cfg.cadofb && fb1.maxbits > 0 && fb1.maxbits != maxbits)
            fprintf(stderr,
                    "note: algebraic factor base says maxbits=%d, while --maxbits=%d;\n"
                    "      the file controls algebraic powers and the flag controls rational powers.\n"
                    "      maxbits=1 is supported but prime-only and normally lower-yielding;\n"
                    "      regenerate the file or pass its bound explicitly with --maxbits.\n",
                    fb1.maxbits, maxbits);
        if (fb_split_small(&fb1, bkthresh, &fbs1) != 0) return 1;
        /* The GGNFS .afb.0 format carries neither p = 2 nor any prime power, so
         * the default factor base silently under-divides every algebraic norm by
         * its full power of 2 and loses ~2/3 of the relations -- with no error
         * anywhere, because the norms still reconstruct exactly and the leftover
         * 2^k merely makes the cofactor even. Montgomery arithmetic then needs an
         * odd modulus, so those records burn the whole rho budget and report
         * "stuck". Cost me a day; check the invariant instead. */
        {
            uint32_t i, n2 = 0;
            for (i = 0; i < fbs1.n; i++) if (fbs1.primes[i] == 2) n2++;
            /* Absent p = 2 is only a defect if f actually HAS a root mod 2.
             * When it does not -- true of the SNFS polynomial x^5+x^4-4x^3-
             * 3x^2+3x+1, whose f(0), f(1) and leading coefficient are all odd
             * -- the algebraic norm is always odd, fbgen is right to emit no
             * entry, and refusing the run rejects a perfectly good job. This
             * guard used to test only for the entry's presence and did exactly
             * that on the first SNFS job it saw. */
            /* Historically this p=2 check exposed incomplete legacy .afb.0
             * input.  Relation-producing runs now either load a complete
             * --fb1 file or generate the complete algebraic FB in-process; an
             * explicitly requested legacy --fb is rejected directly below. */
            if (fbpath_set && !cfg.cadofb &&
                (cfg.relations || cfg.candidates || cfg.cofactor)) {
                fprintf(stderr,
                    "ERROR: relation-producing runs cannot use legacy --fb .afb.0 input.\n"
                    "         It carries neither p = 2 metadata nor prime powers.\n"
                    "         Omit --fb to generate the complete algebraic factor base on GPU,\n"
                    "         or pass --fb1 <fbgen output>.\n");
                return 1;
            }
            if (!n2 && !poly_has_root_mod2(&POLY)) {
                printf("note: f has no root mod 2, so the algebraic norm is"
                       " always odd and the factor base correctly has no"
                       " p = 2 entry\n");
            } else if (!n2) {
                const int producing = cfg.relations || cfg.candidates || cfg.cofactor;
                fprintf(stderr,
                        "%s: the algebraic factor base has no entry for p = 2"
                        " (%u small entries, first p = %u).\n"
                        "         Algebraic norms keep their power of 2, so the"
                        " cofactors are EVEN --\n"
                        "         and mz_n0inv requires an odd modulus, so they"
                        " cannot be split at all.\n"
                        "         Pass --fb1 <fbgen output>.\n",
                        producing ? "ERROR" : "WARNING",
                        fbs1.n, fbs1.n ? fbs1.primes[0] : 0);
                /* A sieve-only run may reasonably continue: it never reaches the
                 * cofactoriser, and the survivor counts are still meaningful. A
                 * relation-producing one may not -- it would exit 0 having
                 * quietly lost two thirds of the yield, which is exactly how
                 * this was mistaken for a regression once already. */
                if (producing) return 1;
            }
        }
        if (fb_restrict(&fb1, bkthresh, fbbound) != 0) return 1;

        if (rfb_build(&POLY, rlim, maxbits, cfg.scale0, &fb0) != 0) return 1;
        if (fb_fill_logp(&fb0, cfg.scale0) != 0) return 1;
        if (fb_split_small(&fb0, bkthresh, &fbs0) != 0) return 1;
        if (fb_restrict(&fb0, bkthresh, rlim) != 0) return 1;

        printf("\nside 1 (algebraic): bucketed %u <= p < %u : %u entries,"
               " line-sieved %u\n", bkthresh, fbbound, fb1.n, fbs1.n);
        printf("side 0 (rational) : bucketed %u <= p < %u : %u entries,"
               " line-sieved %u\n", bkthresh, rlim, fb0.n, fbs0.n);

        /* ---- run log (STATUS.md item 12b) ----
         *
         * Opened HERE, after every refusal above has had its chance: a log
         * whose header describes a run that then declined to start is worse
         * than no log, because the header is the part a reader trusts. By this
         * point the band, the resume state, the derived gate and both factor
         * bases are settled, so every field below is the value the run will
         * actually use rather than the value it was asked for. */
        if (cfg.logpath) {
            char job[2048];
            int drv = 0, rt = 0;
            const int drv_ok = cudaDriverGetVersion(&drv) == cudaSuccess;
            const int rt_ok = cudaRuntimeGetVersion(&rt) == cudaSuccess;
            char ver[64];
            runlog_open(cfg.logpath, cfg.log_every_s);
            /* Reported rather than dropped. Two of the four numbers this log
             * exists to carry come from NVML, and without this line three days
             * of `gpu=n/a board=n/a` give no way to tell a missing driver
             * library from a PCI lookup that found the wrong card. */
            if (nvml_bound)
                runlog_note("telemetry", "NVML bound to %s", dev_pci);
            else
                runlog_note("telemetry", "NVML unavailable; the gpu= and"
                            " board= columns will read n/a");
            ckpt_job_text(&POLY, &cfg, job, sizeof job);
            runlog_note("commit", "%s", runlog_build_desc());
            if (*runlog_build_defs())
                runlog_note("BUILD-DEFS", "%s  <- pricing build, NOT production"
                            " output", runlog_build_defs());
            /* The full command line, shell-quoted for spaces/special characters
             * and dynamically sized so long paths are never silently clipped. */
            runlog_note_argv("argv", argc, argv);
            runlog_note("job", "%s", job);
            {
                char fp[17];
                ckpt_fingerprint(&POLY, &cfg, fp);
                runlog_note("fingerprint", "%s", fp);
            }
            /* A failed version query would otherwise read as "driver 0.0",
             * which is indistinguishable from a real answer in the one field
             * that ties a log to an environment. */
            if (drv_ok && rt_ok)
                snprintf(ver, sizeof ver, "driver %d.%d, runtime %d.%d",
                         drv / 1000, (drv % 1000) / 10,
                         rt / 1000, (rt % 1000) / 10);
            else
                snprintf(ver, sizeof ver, "driver/runtime version unavailable");
            runlog_note("device", "CUDA %d of %d: %s [%s], %s",
                        dev_ordinal, dev_count, dev_name, dev_pci, ver);
            /* Geometry in one field, in the units the CPU comparison uses.
             * logI 15 is gnfs-lasieve4I15e and logI 14 is I14e, and grading a
             * band against the wrong one of those is worth 4x (finding 55), so
             * the number belongs in the run's own record and not only in the
             * source defaults. */
            runlog_note("geometry", "logI=%d J=%u (I%de, area %.4g) region=2^%d"
                        " maxbits=%d blocks=%d threads=%d fill=%dx%d%s",
                        cfg.logI, cfg.J, cfg.logI,
                        (double)(1u << cfg.logI) * cfg.J, cfg.log_region,
                        maxbits, cfg.blocks, cfg.threads,
                        fill_blocks_auto(&cfg),
                        cfg.fill_threads ? cfg.fill_threads
                                         : FILL_THREADS_DEFAULT,
                        cfg.fill_merge ? " (or merged: # fill-merge)" : "");
            /* The small-sieve cuts and where each came from. A card's own
             * warp cut (Ada's 1024) is in no flag and no saved entry, so
             * without this the log could not show which one ran. */
            if (cfg.small_sieve)
                runlog_note("small-sieve", "block m < %u (%s), warp m < %u (%s)",
                            ss_block_cut(&cfg),
                            !cfg.ss_block_cut ? "bench.h"
                            : (tuned_applied & TUNED_F_SS) ? "tuned" : "--ss-block-cut",
                            ss_warp_cut(&cfg),
                            cfg.ss_warp_cut ? ((tuned_applied & TUNED_F_SS) ? "tuned" : "--ss-warp-cut")
                            : cfg.ss_warp_cut_card ? "this card's default" : "bench.h");
            else
                runlog_note("small-sieve", "off");
            /* what saved tuning did, since the geometry above includes it */
            if (tuned_line[0]) runlog_note("tuned", "%s", tuned_line);
            /* The factor-base convention, spelled out rather than implied. The
             * pipeline runs the FULL base while GGNFS truncates at q, and the
             * ratio between the two is 2.54x at q=50M and 1.03x at 130M on the
             * c183 -- finding 55, and the reason a band's ms/q cannot be read
             * without this line. */
            runlog_note("fb", "side1 %u entries p in [%u, %u)%s; side0 %u"
                        " entries p in [%u, %u)", fb1.n, bkthresh, fbbound,
                        fbbound >= alim ? " = full base to alim"
                                        : " (truncated below alim)",
                        fb0.n, bkthresh, rlim);
            runlog_note("fb-source", "side1 %s",
                        fb1_generated ? "generated in-process on GPU with exact CPU Hensel branches" :
                        (cfg.cadofb ? "fbgen/CADO text file" : "legacy GGNFS .afb.0"));
            runlog_note("gate", "sq-side %d  scale %.4f/%.4f  allowance"
                        " %.2f/%.2f  lpb %u/%u  mfb %u/%u", cfg.sq_side,
                        cfg.scale, cfg.scale0, cfg.allowance, cfg.allowance0,
                        cfg.lpb, cfg.lpb0, cfg.mfb, cfg.mfb0);
            /* Always: these are defaults now, and a log must show which ones
             * a run actually had. */
            /* The q-pipeline's state is NOT here: what a run gets depends on
             * free VRAM after setup, so run_pipeline_impl writes its own
             * `q-pipeline` line with what was granted. */
            runlog_note("fill", "rows<%d*I bands=%d resieve-rows=%d"
                        " gate=%d shift=%d resieve-scan=%d norm-gate=%d"
                        " sparse-apply=%d sparse-rows=%d norm=%s",
                        cfg.fill_rows, cfg.fill_row_bands, cfg.resieve_rows,
                        cfg.fill_gate, cfg.fill_gate ? cfg.fill_gate_shift : 0,
                        cfg.resieve_scan, cfg.norm_gate,
                        cfg.sparse_apply,
                        cfg.sparse_apply ? cfg.sparse_apply_rows : 0,
                        cfg.norm_mode == NORM_INTERP ? "interp" : "horner");
            if (cfg.resume)
                runlog_note("resume", "at q=%llu rho=%llu after %llu q,"
                            " %llu relations",
                            (unsigned long long)cfg.resume_q,
                            (unsigned long long)cfg.resume_rho,
                            cfg.resume_nq, cfg.resume_nrel);
            {   /* The band as resolved, not the name of the mechanism that
                 * supplied it: "qrange" alone is the one header field that
                 * would tell a reader nothing about which special-q the run
                 * covered. On a resume cfg.qmin is already the checkpoint's q,
                 * which is the number that matters -- the argv note carries
                 * what was typed. Pass cfg.qlist directly through runlog_note
                 * so long BOINC-resolved paths are never truncated by a fixed
                 * stack buffer. */
                if (cfg.qlist)
                    runlog_note("band", "qlist %s  target-rels %llu  nq %u  relations %s",
                                cfg.qlist, (unsigned long long)cfg.target_rels,
                                cfg.nq_max,
                                cfg.relations ? cfg.relations : "(none)");
                else if (cfg.qmax)
                    runlog_note("band", "qrange %llu:%llu  target-rels %llu  nq %u  relations %s",
                                (unsigned long long)cfg.qmin,
                                (unsigned long long)cfg.qmax,
                                (unsigned long long)cfg.target_rels,
                                cfg.nq_max,
                                cfg.relations ? cfg.relations : "(none)");
                else
                    runlog_note("band", "qrange %llu: (open)  target-rels %llu  nq %u  relations %s",
                                (unsigned long long)cfg.qmin,
                                (unsigned long long)cfg.target_rels,
                                cfg.nq_max,
                                cfg.relations ? cfg.relations : "(none)");
            }
            /* Timestamped, unlike the notes above: it is the record every
             * later one is an elapsed time from, and it is what distinguishes
             * the sessions of a resumed job in an appended file. */
            runlog_record("band start%s", cfg.resume ? " (resumed)" : "");
        }

        {
            /* ql is already built and validated: the single-q path now runs
             * before scale derivation rather than here, so that q=0, a
             * composite q and an unreduced rho are all rejected before
             * qlat_build sees them.
             *
             * The .part lock was taken before the resume check, far above --
             * see the comment there. It is released by atexit. */
            prc = run_pipeline(&fb1, &fbs1, &fb0, &fbs0, ql, nq, qgen,
                               &POLY, &cfg);
            free(ql);
            sqgen_free(qgen);
        }
        /* Before runlog_close(), which unloads NVML out from under a report. */
        wd_stop();
        runlog_close();
        fb_free(&fb1); fb_free(&fbs1); fb_free(&fb0); fb_free(&fbs0);
        /* The band's outcome, separated from its exit status:
         *
         *   STOPPED exits 0. Unattended scripts have always read a clean stop
         *   as success and there is no reason to break them -- the stop did
         *   what it was asked to do. BOINC is the only consumer that needs the
         *   distinction, and it gets it from `outcome`.
         *
         *   UNSUPPORTED exits nonzero. This is the deliberate behaviour change:
         *   a band that ended because the build cannot sieve the job is not a
         *   success, locally or under a client, and skipcheck.sh case C is
         *   updated to match. */
        switch (prc) {
        case PIPE_RC_STOPPED:
            *outcome = BENCH_OUTCOME_STOPPED;
            prc = 0;
            break;
        case PIPE_RC_UNSUPPORTED:
            *outcome = BENCH_OUTCOME_UNSUPPORTED;
            prc = BENCH_EXIT_UNSUPPORTED;
            break;
        case PIPE_RC_DEGRADED:
            /* Same shape as UNSUPPORTED and for the same reason: the band
             * drained and checkpointed, so the relations are kept, but it is
             * not a success. The separate code is what lets a wrapper tell
             * "rebuild wider" from "fix the job's bucket/mfb/PIPE_K sizing". */
            *outcome = BENCH_OUTCOME_DEGRADED;
            prc = BENCH_EXIT_DEGRADED;
            break;
        default:                    /* 0 = finished, negative = failed */
            if (prc == PIPE_RC_OK && auto_mode && cfg.relations)
                autoparam_sidecar_remove(cfg.relations);
            break;
        }
        return prc;
    }


    /* The special-q lives on side 1, so only side 1's factor base is truncated
     * at q (the GGNFS convention). Side 0 runs to rlim regardless. */
    if (cfg.side == 1) {
        if (cfg.cadofb) {
            if (fb_load_cado(cfg.cadofb, cfg.scale, &fb) != 0) return 1;
            if (fb.maxbits > 0 && fb.maxbits != maxbits)
                fprintf(stderr,
                        "note: factor base maxbits=%d differs from --maxbits=%d;"
                        " maxbits=1 is valid but normally lower-yielding\n",
                        fb.maxbits, maxbits);
        } else {
            if (fb_load(fbpath, &fb) != 0) return 1;
            printf("\nfactor base %s: %u (p,r) pairs\n", fbpath, fb.n);
        }
    } else {
        if (rfb_build(&POLY, rlim, maxbits, cfg.scale, &fb) != 0) return 1;
        if (!fbbound) fbbound = rlim;
        /* side 0 is G(x) = Y1*x + Y0: degree 1, and its norms are what the
         * apply kernel must initialise cells with */
        POLY.deg = 1; POLY.c[0] = POLY.y0; POLY.c[1] = POLY.y1;
        for (int z = 2; z < BENCH_NCOEFF; z++) POLY.c[z] = 0.0;
        printf("\nside 0 (rational): degree 1, G(x) = Y1*x + Y0\n");
    }
    if (fb_fill_logp(&fb, cfg.scale) != 0) return 1;
    if (fb_split_small(&fb, bkthresh, &fbs) != 0) return 1;
    if (fb_restrict(&fb, bkthresh, fbbound) != 0) return 1;
    printf("  bucketed  %u <= p < %u : %u entries\n", bkthresh, fbbound, fb.n);

    /* Cofactor-classification parameters, from oracle/input.job. `lim` is the
     * factor-base bound actually sieved, which is what CADO's gap test uses --
     * so truncating the factor base tightens the classification too. */
    /* --td runs inside the two-sided intersection, so without the other
     * side's bitmap it would silently do nothing at all. */
    if (cfg.td && !cfg.other_bits) {
        fprintf(stderr, "bench: --td needs --other-bits FILE (the other side's"
                        " survivor bitmap); trial division runs on the\n"
                        "       two-sided survivor list, which does not exist"
                        " without it.\n");
        return 2;
    }
    if (!cfg.lim) cfg.lim = fbbound;
    if (!cfg.lpb) cfg.lpb = (cfg.side == 1) ? 32u : 31u;
    if (!cfg.mfb) cfg.mfb = (cfg.side == 1) ? 92u : 60u;
    printf("  line-sieved       p < %u (plus every p^k, k>=2) : %u entries\n",
           bkthresh, fbs.n);
    if (!fb.n) { fprintf(stderr, "empty factor base after restriction\n"); return 1; }

    qlat_build(&L, q, rho_set ? rho
                              : (uint64_t)(0x9E3779B97F4A7C15ull % q),
               POLY.skew);
    printf("q-lattice q=%llu basis (a0,a1,b0,b1) = (%lld,%lld,%lld,%lld), det=%lld\n",
           (unsigned long long)q, (long long)L.a0, (long long)L.a1,
           (long long)L.b0, (long long)L.b1, (long long)(L.a0 * L.b1 - L.a1 * L.b0));
    if (!rho_set)
        printf("  NOTE: rho is synthetic (no root of f mod q computed here). The basis is\n"
               "  a genuine reduced q-lattice basis of the right shape, and transformed\n"
               "  roots are uniform mod p either way, so fill volume and distribution are\n"
               "  representative. Pass --rho to match a real las special-q.\n");
    else
        printf("  rho = %llu (real root of f mod q); compare against the a0/b0/a1/b1\n"
               "  that las -v prints, remembering las groups by coordinate and qlat_t\n"
               "  by vector: las (a0,b0,a1,b1) == qlat_t (a0,a1,b0,b1).\n",
               (unsigned long long)rho);

    printf("\nsieve area I=2^%d x J=%u = %.3e positions; region 2^%d; %u regions\n",
           cfg.logI, cfg.J, (double)(1u << cfg.logI) * cfg.J, cfg.log_region,
           ((1u << cfg.logI) * cfg.J) >> cfg.log_region);
    printf("mode=%s record=%dB threads=%d reps=%d\n\n",
           cfg.fill_mode == FILL_ATOMIC ? "atomic" : "twolevel",
           cfg.record_bytes, cfg.threads, cfg.reps);

    if (cfg.verify) {
        int nc;
        /* SEVERAL ASPECT RATIOS, not just J = I/2. This gate ran only at
         * (8, 128) -- 2:1 -- for the project's whole life, and every geometry
         * ever deployed is also 2:1, so "the walk enumerates the rectangle"
         * was established for one shape and assumed for the rest. That gap
         * surfaced when 2^15 x 2^15 measured 14% short of GGNFS (finding 58)
         * and the walk was the first suspect; finding 63 is where it was
         * eliminated, and these cases are what establish that rather than
         * leave it inferred. */
        if (verify_walk_cases()) return 1;
        printf("[verify] root transform vs its definition, by set equality...\n");
        if (verify_transform(&L, 200) != 0) { printf("[verify] FAILED\n"); return 1; }
        printf("[verify] OK: q <= 200, every root in [0,2q) -- primes, prime\n"
               "         powers, even moduli, affine and projective\n");
        printf("[verify] the same, over the loaded factor base itself...\n");
        nc = verify_fb_transform(&fbs, &L, bkthresh);
        if (nc < 0) { printf("[verify] FAILED\n"); return 1; }
        printf("[verify] OK: %d small-part entries agree with the definition\n", nc);
    }

    int rc = run_bench(&fb, &fbs, &L, &POLY, &cfg);
    fb_free(&fb);
    return rc;
}

int main(int argc, char **argv)
{
    int rc;
    /* Defaulted here, narrowed only by the pipeline: every other path in this
     * program either finished its work or failed, and has nothing else to say
     * to a job queue. */
    enum bench_outcome outcome = BENCH_OUTCOME_OK;
    rc = bench_boinc_init();
    if (rc) return bench_boinc_finish(BENCH_OUTCOME_FAILED, rc);
    /* A pricing build alters the norm, so its relations are not production
     * output. The run log records that (BUILD-DEFS), but ONLY when --log was
     * passed and only for --pipeline, so a pricing binary run without it left
     * no marker anywhere. Say so unconditionally on stderr.
     *
     * AFTER bench_boinc_init(), not before: boinc_init_options() reopens
     * stderr onto the slot's stderr.txt, which is the file that actually gets
     * uploaded. Printing first sends the banner to the client's inherited
     * stderr instead, so the volunteer's result would carry no marker at all --
     * exactly the case this exists to cover. Empty, and therefore silent, in
     * every shipping build. */
    if (*runlog_build_defs())
        fprintf(stderr, "*** PRICING BUILD: %s -- relations from this binary"
                " are NOT production output ***\n", runlog_build_defs());
    rc = bench_main_impl(argc, argv, &outcome);
    if (rc != 0 && outcome == BENCH_OUTCOME_OK) outcome = BENCH_OUTCOME_FAILED;
    /* BEFORE bench_boinc_finish, because that one does not come back:
     * boinc_finish() ends in _exit()/TerminateProcess(), which skips atexit,
     * so the registration in ckpt.h never fires under a BOINC client and the
     * lock of every completed workunit was left behind. Released here whatever
     * the outcome -- the .part is what a resume needs, never the lock. */
    ckpt_unlock_held();
    return bench_boinc_finish(outcome, rc);
}
