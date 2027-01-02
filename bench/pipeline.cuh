/* ======================= the production pipeline ========================= *
 *
 * Both sides in one process. `bench`'s run_bench remains the measurement
 * harness -- every gate closed so far lives there and every command in
 * RESULTS.md still reproduces -- and this is the path that becomes the siever.
 *
 * The difference that matters is capability, not speed. The two survivor
 * bitmaps stay device-resident, so the intersection, the rank scan and the
 * (x,a,b) emission happen ONCE instead of once per side, and the two sides'
 * cofactors are joined in memory. Nothing here produces a candidate the
 * two-process path could not; what it can do is produce a *stream* of them
 * across many special-q, which is what the cofactor queue needs and what a
 * file round trip between two single-side processes cannot supply.
 *
 * Included at the end of bench_kernels.cu so it can use the static helpers
 * already defined there (run_td_stage, td_build_*).
 */
#ifndef CUDA_SIEVE_PIPELINE_CUH
#define CUDA_SIEVE_PIPELINE_CUH

#include "td.cuh"      /* ss_magic_build, SS_KSHIFT */
#include <thread>       /* --cof-async's persistent flush worker */
#include <mutex>
#include <condition_variable>
#include <atomic>
#include <new>          /* std::nothrow */
#include <utility>      /* std::swap, for cofq_swap_buffers */
#include "ckpt.h"
#include "runlog.h"
#include "watchdog.h"
#include "fillrules.cuh"  /* the L2 fill rules, derived per slab plan */
#include <signal.h>
#ifndef _WIN32
#include <pthread.h>    /* the flush thread starts with every signal blocked */
#endif
#include <type_traits>  /* std::remove_pointer, for the h_rb layout check */

/* The pipeline's apply cell width. One constant for the k_apply instances it
 * launches, their shared-memory size and the survbits-clear guard
 * (apply_scan_stores), so the three cannot disagree. */
#define PIPE_CELLBITS 16

/* ---- clean stop -------------------------------------------------------- *
 *
 * A band runs for days and gets interrupted. Without a handler the process
 * dies inside a q with the stdio buffer unwritten and the last line possibly
 * torn, so the first signal only sets a flag: the band loop notices it at the
 * top of the next q -- after the next (q, rho) has been pulled but before any
 * work is done for it -- drains the cofactor queue, fsyncs, and records that
 * pair as the resume point. A planned stop then loses nothing at all.
 *
 * The second signal is the escape hatch for a drain that is itself stuck. It
 * skips the checkpoint, which is safe: the previous one is still a valid, just
 * older, resume point. _exit is used because it is async-signal-safe and
 * flushing stdio from a handler is not. */
static volatile sig_atomic_t g_pipe_stop = 0;

/* Called from signal context on POSIX and from the console-control thread on
 * Windows, so it touches nothing but the flag. The ++ is not atomic against
 * the sieve thread on Windows, which makes the second-request escape hatch
 * best-effort there rather than exact -- a lost increment costs one extra
 * request, never a missed stop. */
static void pipe_request_stop(void)
{
    if (++g_pipe_stop >= 2) bench_fast_exit(130);
}

/* The widest BN_LIMBS any skipped (q,rho) asked for this session; -1 once some
 * skip needed more than the 16 limbs the build supports, 0 when nothing was
 * skipped. It exists so the PIPE_SKIP_MAX stop can put ONE number on stderr --
 * stderr.txt is what a BOINC project gets back from a failed result, and
 * "rebuild at N limbs" is the whole content of that failure. Leaving it to be
 * reconstructed from a hundred per-skip warnings is not a dispatch rule.
 *
 * A file static because the skip is raised three call levels down inside
 * pipe_side_prepare_q, whose return value is already a three-way code; the
 * alternative was an out-parameter threaded through the per-q path for a value
 * only the cap ever reads. Reset at the top of every band. */
static int g_pipe_need_limbs = 0;

/* The band's wall clock per q -- the summary's "wall clock per q", acc_wall
 * over nqdone -- or -1 where the band retired no q. Published for
 * slabcal.cuh, whose probe bands print no summary.
 *
 * WALL, not the sieve stage, and the difference decides answers. The slab
 * plan's cost does not stop at the sieve: trial division, resieve and
 * classify run once per slab, so more slabs cost more there, and the sieve
 * figure also credits a multi-slab probe with slab-under-TD overlap that a
 * one-slab probe cannot earn. Ranked on the sieve alone, rungs near a tie
 * lean toward more slabs. The usual objection to wall -- it carries the
 * cofactoriser, the noisiest stage in a band -- does not apply to a probe,
 * which runs with the cofactoriser off.
 *
 * Plain `static`, not thread_local: this tree has no --instances, so one
 * band runs at a time and calibration finishes before anything else starts.
 * If --instances is ever ported (row 84) this must become thread_local with
 * g_pipe_need_limbs. */
static double g_pipe_band_wall_ms = -1.0;

/* Record a resume point.
 *
 * THE PRECONDITION IS THE WHOLE DESIGN: the caller must guarantee that the
 * relation file holds a whole number of special-q. Under --cofactor that is
 * true only at a whole-q boundary with no unflushed candidates belonging to
 * completed work. The pipeline deliberately records such a point before q0,
 * after a flush performed before any slab of the current q has been emitted,
 * and after an explicit clean-stop drain. A flush after an earlier slab of the
 * current q may leave a partial q in the file and is NOT checkpointable; resume
 * truncates that tail to the previous whole-q checkpoint and replays the q.
 * Without --cofactor the host join loop writes each q as it finishes, so any q
 * boundary will do. */
static int pipe_checkpoint(const poly_t *P, const bench_cfg_t *cfg, ckpt_t *ck,
                           FILE *fr, FILE *fc, const qsel_t *next,
                           unsigned long long nrel, unsigned long long nqdone)
{
    static std::atomic<int> warned_no_id(0);
    int64_t ro, co = 0;
    bench_file_id_t cid;
    if (!fr || !cfg->relations) return 0;
    /* fsync before the sidecar, never after: the checkpoint asserts these
     * bytes are on the platter, and a sidecar naming bytes that are still in
     * the page cache is worse than no sidecar at all. */
    if (fflush(fr) || bench_sync_stream(fr)) { perror("relations"); return -1; }
    if (fc && (fflush(fc) || bench_sync_stream(fc))) {
        perror("candidates"); return -1;
    }
    if ((ro = bench_tell(fr)) < 0) { perror("relations"); return -1; }
    if (fc && (co = bench_tell(fc)) < 0) { perror("candidates"); return -1; }
    if (fc) {
        /* Identity from the open handle, not from a stat buffer: st_ino is a
         * hardcoded 0 under MSVC, so the (dev, ino) this used to record would
         * later match any peer .part on the same drive -- and the recorded
         * identity is what stands between a checkpoint pathname and an
         * unlink. On POSIX these are still st_dev/st_ino, so an existing
         * Linux checkpoint compares equal exactly as before. */
        if (bench_file_id_stream(fc, &cid)) { perror("candidates"); return -1; }
        if (ckpt_part_path(cfg->candidates, ck->cand_part,
                           sizeof ck->cand_part))
            return -1;
        /* A filesystem that will not supply an identity leaves this 0/0, which
         * the reader treats as "unknown" and refuses to delete on. Recording
         * it is still right: the alternative is failing the checkpoint over a
         * field that only ever gates a discard. */
        if (!bench_file_id_valid(&cid) &&
            !warned_no_id.exchange(1, std::memory_order_relaxed)) {
            fprintf(stderr, "  warning: %s is on a filesystem that supplies no"
                    " file identity; automatic recovery will not be able to"
                    " discard it\n", ck->cand_part);
        }
        ck->cand_dev = (unsigned long long)cid.volume;
        ck->cand_ino = (unsigned long long)cid.index;
    } else {
        ck->cand_part[0] = '\0';
        ck->cand_dev = ck->cand_ino = 0;
    }
    ck->next_q   = next->q;
    ck->next_rho = next->rho;
    ck->rel_bytes  = (unsigned long long)ro;
    ck->cand_bytes = (unsigned long long)co;
    ck->nrel   = nrel;
    ck->nqdone = nqdone;
    return ckpt_write(cfg->relations, P, cfg, ck);
}

/* The least time between periodic checkpoints, on both paths: without
 * --cofactor at a q boundary, under it at a flush that lands on one. Each pays
 * an fsync of the relation file, and a c135 flushes about every 3 s -- one
 * fsync per flush was ~1% of its wall (finding 138) to bound a crash's loss at
 * 3 s of sieving where 30 s is plenty. The stops still checkpoint
 * unconditionally; this only spaces out the ones a running band takes.
 *
 * Under BOINC a suspend is a crash: the client quits a GPU task whenever it
 * suspends it, and the runtime exits without letting this checkpoint. So a
 * volunteer's suspend costs up to this much sieving too (at I16, where only a
 * slab-0 flush may checkpoint, about a minute). Kyle's call, finding 138.
 * Not a -D knob: a -D goes through DEFS, which marks a pricing build, and a
 * pricing build refuses --relations, so no checkpoint could see it. */
#define PIPE_CKPT_MS 30000.0

/* A missed checkpoint costs one more PIPE_CKPT_MS of re-sieving on the next
 * resume. Aborting the band costs everything produced since the last
 * successful one, so a full disk, a read-only remount or an fsync EIO warns
 * and the sieve keeps going. Only the FIRST failure is reported: a persistent
 * one would otherwise print on every flush for days. */
static void pipe_try_checkpoint(const poly_t *P, const bench_cfg_t *cfg,
                                ckpt_t *ck, cofq_out_t *O, FILE *fr, FILE *fc,
                                const qsel_t *next, unsigned long long nrel,
                                unsigned long long nqdone,
                                int *written, int *warned)
{
    /* fsync of the relation file lives under here, which is the one host
     * phase that can legitimately block for seconds on a busy disk -- name it
     * so a stall report can say so. */
    wd_phase("q.checkpoint");
    /* nrel counts the relation writer's batch in flight: its lines must be in
     * the file before the fflush, fsync and tell (cofac.cuh, the writer) */
    cofq_writer_wait(O);
    if (pipe_checkpoint(P, cfg, ck, fr, fc, next, nrel, nqdone) == 0) {
        *written = 1;
        return;
    }
    if (!(*warned)++)
        fprintf(stderr,
                "\n  WARNING: cannot write the resume checkpoint for %s.\n"
                "  Sieving continues, but a crash will resume from an older"
                " point, or leave an\n"
                "  unresumable .part if none has been written yet.\n",
                cfg->relations);
}

template <bool COMPACT>
struct pside_t {
    typedef typename pl_traits<COMPACT>::entry_t plat_type;
    typedef typename pl_traits<COMPACT>::walk_t  walk_type;
    uint32_t  *primes, *roots;
    plat_type *plat;
    /* Present only in the slabbed specialization. fill advances walk_cur into
     * walk_next; resieve replays walk_cur. Then, single-queued, the host swaps
     * the two pointers after the slab; under --q-pipeline the three buffers
     * (with walk_spare) turn at the issue point instead (pside_rotate_walk). */
    walk_type *walk_cur, *walk_next;
    /* One-slab --fill-passes (--fill-merge): the walk's position between
     * bands, for the entries past the row tier. NULL unless used -- a slabbed
     * plan bands through walk_cur/walk_next instead and needs no third
     * buffer. */
    walk_type *walk_pass;
    /* Set once this side has actually banded, so the proof of banding comes
     * from the launch path instead of the banner. See the report below. */
    uint8_t pass_said;
    /* --fill-rows: the first nrow bucketed entries (q < fill_rows * I) are
     * filled by k_fill_rows from their transformed roots, written here by
     * k_transform; k_fill_atomic walks the rest. nrow == 0 is the old fill.
     * --fill-merge takes the fill's own tier further, to nrow_fill entries,
     * whose roots rowrt holds; --resieve-rows stays at nrow. */
    uint32_t *rowrt;
    uint32_t  nrow, nrow_fill;
    /* --q-pipeline: the next q's transform output, written while this q's
     * trial division still reads plat/rowrt. pside_swap_alt trades the two
     * sets at the point the next q is issued. NULL when single-queued.
     *
     * walk_spare is the third walk-cursor buffer a slabbed plan needs once
     * the next slab is sieved under this slab's trial division: this slab's
     * TD reads the cursor it started from (walk_cur), the next slab's fill
     * reads this slab's output (walk_next) and writes its own, so three are
     * live. pside_rotate_walk turns them at every issue point. NULL unless
     * the pipeline was granted on a slabbed plan. */
    plat_type *plat_alt;
    uint32_t  *rowrt_alt;
    walk_type *walk_spare;
    /* --slab-fill-ahead, side 1 only: the fourth walk-cursor buffer. The
     * next slab's fill runs ahead, beside this slab's apply, so four are
     * live: the previous slab's start (its TD), this slab's start (its TD,
     * next), this slab's output (the ahead fill's input) and the ahead
     * fill's output, which is walk_x. pside_rotate_walk turns four when it
     * is set. NULL otherwise. */
    walk_type *walk_x;
    uint32_t *survbits;
    uint8_t  *logp;             /* each entry's log, which fill writes into its bucket records */
    uint32_t *sp, *srt, *sg;
    uint32_t *smag;             /* ss_first reciprocals; see ss_magic_build */
    uint16_t *slp;
    uint4    *spk;              /* row 79: ss_pack of the above -- what apply reads */
    uint32_t  nsmall, nblk, nwrp, nsplit, nfold, ntab, nfb;
    int       ss_phase;         /* row 74: Q32 fixed-point thread tier packed in sp/srt/smag */
    unsigned long long phase_q; /* row 74: q prepared with Q32 thread tier */
    unsigned long long tab_q, prep_q;   /* --tiny-table: q it was used for, of q prepared */
    unsigned long long sp_slabs[3];     /* --sparse-apply: joined slabs [0]=dense, [1]=1-row, [2]=2-row */
    unsigned long long sp_ovf_blocks;   /* --sparse-apply: joined blocks that overflowed to dense */
    int       last_sp_mode;             /* --sparse-apply: mode of in-flight side-0 slab, or -1 */
    int       joined_sp_mode;           /* --sparse-apply: mode of most recently joined side-0 slab, or -1 */
    uint32_t  joined_sp_ovf;            /* --sparse-apply: overflow blocks of that joined slab */
    size_t    apply_smem;
    norm_t    N;
    uint32_t  CINIT, BOUND, tconst, nsurv;
    /* persistent across special-q: one contiguous pinned buffer and one
     * contiguous device buffer pack sp/srt/sg/smag/slp (256-B aligned) so each
     * side uploads in a single cudaMemcpyAsync. */
    uint8_t  *hss_buf, *dss_buf;
    size_t    ss_bytes;
    uint32_t *hsp, *hsrt, *hsg; uint16_t *hslp;
    uint32_t *hsmag;
    uint4    *hspk;             /* row 79: packed last, from the five above */
    /* 2-slot (q, rho)-keyed raw transform cache so td_fill_small reuses
     * pipe_side_prepare_q's transforms across single-queued, --q-pipeline,
     * across-q --slab-fill-ahead, and 2-ahead --fill-ahead (where q+2's sieve
     * is prepared before q+1's TD tables). */
    uint32_t *xf_m[2], *xf_rt[2], *xf_g[2];
    uint64_t  xf_q[2], xf_rho[2];
    int       xf_valid[2], xf_next;
    /* Band-persistent sort scratch (5 * fbs->n words) and band-invariant
     * small-sieve reciprocals (for g == 1, single-step & two-step) and odd
     * Montgomery qinv table. */
    uint32_t *sort_scratch;
    uint32_t *pre_smag[2];
    uint32_t *pre_phase_u;
    uint32_t *pre_qinv;
    uint32_t *d_nsurv, *d_nproj;
    uint32_t *d_novf, *d_ovf_rows;      /* --sparse-apply overflow row queue */
    unsigned long long *d_nlost;
    /* PINNED readback slot, filled by async copies queued right behind each
     * slab's k_apply. The join reads it after ev[5] instead of making two
     * synchronous cudaMemcpy round trips per side, which cost 35-70 us each
     * under WSL2 and sat on the critical path between q (finding 113). */
    struct { uint32_t nsurv, overflow, sp_ovf; } *h_rb;
    /* ev[0..3] are the transform/fill/apply boundaries. ev[4] is the
     * transform END, kept separate because pipe_side_sieve_issue re-records
     * ev[1] once per slab and would clobber it. ev[5] follows the h_rb
     * copies, after ev[3], so the apply timing does not include them; it is
     * only waited on, never timed, so it is created without timing. */
    cudaEvent_t ev[6];
    /* Follows a q's table uploads on the stream they ran on. ev[4] used to
     * imply it, when the transform ran behind them on the same stream; under
     * --fill-ahead it runs on its own, and the drains that guard the pinned
     * staging wait on this as well. */
    cudaEvent_t ev_up;
    /* --fill-ahead (two q ahead): three transform sets, each with its own
     * transform events, so the q prepared two ahead writes neither the set
     * the q in TD reads nor the one the next q's sieve reads, and does not
     * overwrite their transform timing. [0] and [1] are plat/plat_alt (and
     * rowrt/rowrt_alt, ev[0]/ev[4]) as allocated; pside_use_set points the
     * side at one. Empty unless granted; pside_release_sets undoes it. */
    plat_type  *xplat[3];
    uint32_t   *xrowrt[3];
    cudaEvent_t xev0[3], xev4[3];
};

template <bool COMPACT>
static void pside_use_set(pside_t<COMPACT> *S, int t)
{
    S->plat = S->xplat[t];
    S->rowrt = S->xrowrt[t];
    S->ev[0] = S->xev0[t];
    S->ev[4] = S->xev4[t];
}

/* Back to the two-set layout pside_free expects, and the third set freed. */
template <bool COMPACT>
static void pside_release_sets(pside_t<COMPACT> *S)
{
    if (!S->xplat[0]) return;
    S->plat = S->xplat[0];   S->plat_alt = S->xplat[1];
    S->rowrt = S->xrowrt[0]; S->rowrt_alt = S->xrowrt[1];
    S->ev[0] = S->xev0[0];   S->ev[4] = S->xev4[0];
    cudaFree(S->xplat[2]); cudaFree(S->xrowrt[2]);
    for (int t = 1; t < 3; t++) {
        if (S->xev0[t]) cudaEventDestroy(S->xev0[t]);
        if (S->xev4[t]) cudaEventDestroy(S->xev4[t]);
    }
    memset(S->xplat, 0, sizeof S->xplat);
    memset(S->xrowrt, 0, sizeof S->xrowrt);
    memset(S->xev0, 0, sizeof S->xev0);
    memset(S->xev4, 0, sizeof S->xev4);
}

template <bool COMPACT>
static void pside_free(pside_t<COMPACT> *S)
{
    cudaFree(S->primes); cudaFree(S->roots); cudaFree(S->plat);
    cudaFree(S->walk_cur); cudaFree(S->walk_next); cudaFree(S->walk_pass);
    cudaFree(S->rowrt);
    cudaFree(S->plat_alt); cudaFree(S->rowrt_alt); cudaFree(S->walk_spare);
    cudaFree(S->walk_x);
    cudaFree(S->survbits); cudaFree(S->logp);
    cudaFree(S->dss_buf);       /* sp, srt, sg, smag, slp point into it */
    cudaFree(S->d_nsurv);
    cudaFree(S->d_nproj); cudaFree(S->d_nlost);
    cudaFree(S->d_novf); cudaFree(S->d_ovf_rows);
    if (S->hss_buf) cudaFreeHost(S->hss_buf);
    for (int sl = 0; sl < 2; sl++) {
        free(S->xf_m[sl]); free(S->xf_rt[sl]); free(S->xf_g[sl]);
    }
    free(S->sort_scratch);
    free(S->pre_smag[0]); free(S->pre_smag[1]);
    free(S->pre_phase_u);
    free(S->pre_qinv);
    if (S->h_rb) cudaFreeHost(S->h_rb);
    for (int k = 0; k < 6; k++) if (S->ev[k]) cudaEventDestroy(S->ev[k]);
    if (S->ev_up) cudaEventDestroy(S->ev_up);
    memset(S, 0, sizeof(*S));
}

/* --q-pipeline: point the side at its other transform-output set. The caller
 * keeps a copy of the pside_t from before the swap for the trial division of
 * the q it has not finished; everything else in the struct is shared. */
template <bool COMPACT>
static void pside_swap_alt(pside_t<COMPACT> *S)
{
    std::swap(S->plat, S->plat_alt);
    std::swap(S->rowrt, S->rowrt_alt);
}

/* --q-pipeline on a slabbed plan, at an issue point: the next slab (or the
 * next q's first) starts from this slab's output cursor and writes into the
 * spare, while the cursor this slab started from stays with its trial
 * division. The caller takes TD's view of the side BEFORE turning them. The
 * single-queued advance is the two-buffer swap in run_pipeline_impl.
 *
 * Under --slab-fill-ahead (walk_x set) the next slab's fill has already run,
 * from walk_next into walk_x, so four turn: (cur, next, x, spare) becomes
 * (next, x, spare, cur). The new walk_cur is the next slab's start, walk_next
 * its output (complete or being written by its ahead fill), walk_x the buffer
 * the slab after it fills into (the previous slab's start, whose TD reader is
 * ordered before reuse by the etd waits on st_sv and st_sfa), and walk_spare
 * this slab's start, for its TD. At the
 * q boundary the same turn leaves walk_cur, which the next q's k_transform
 * writes, on this slab's output, which nothing reads once the q is over --
 * except side 1 when the next q's slab 0 was already transformed and filled
 * across the boundary (slab_fill_ahead_next_q, STATUS row 50): that q's
 * transform wrote walk_x, so pside_rotate_walk_sfa_q below turns them. */
template <bool COMPACT>
static void pside_rotate_walk(pside_t<COMPACT> *S)
{
    typename pl_traits<COMPACT>::walk_t *const started = S->walk_cur;
    S->walk_cur = S->walk_next;
    if (S->walk_x) {
        S->walk_next = S->walk_x;
        S->walk_x = S->walk_spare;
    } else {
        S->walk_next = S->walk_spare;
    }
    S->walk_spare = started;
}

/* --slab-fill-ahead across a q boundary (STATUS row 50): the next q's
 * side-1 k_transform wrote into walk_x and its slab-0 ahead fill read
 * walk_x and wrote into walk_next (this q's dead last-slab output).
 * Moving into the next q keeps this q's last-slab start (walk_cur) in
 * walk_spare for its TD, promotes walk_x to walk_cur (next q slab 0's
 * start, for its TD), keeps walk_next as next q slab 0's output, and
 * recycles the old walk_spare (previous slab's TD, ordered ahead of reuse by
 * st_sv's etd wait) into walk_x for next q slab 1's ahead fill. */
template <bool COMPACT>
static void pside_rotate_walk_sfa_q(pside_t<COMPACT> *S)
{
    typename pl_traits<COMPACT>::walk_t *const started = S->walk_cur;
    S->walk_cur   = S->walk_x;
    S->walk_x     = S->walk_spare;
    S->walk_spare = started;
}

/* The walk and line-sieve preconditions, checked where the factor bases are
 * CONSUMED rather than only where --bkthresh is parsed, so a caller that
 * builds its own split cannot bypass them (finding 100):
 *   - every BUCKETED modulus must be >= I: the Franke-Kleinjung walk
 *     (plattice.cuh) visits one hit per row, and below I a row holds several,
 *     so the rest are lost silently;
 *   - every LINE-SIEVED modulus must be < 2^30, so sieve_small's even-row
 *     step 2m under --sieve-skip cannot wrap a uint32. */
static int pipe_fb_bounds_ok(const fb_t *fb, uint32_t lo, uint32_t hi,
                             const char *what)
{
    if (!fb) return 1;
    for (uint32_t i = 0; i < fb->n; i++)
        if (fb->primes[i] < lo || fb->primes[i] >= hi) {
            fprintf(stderr, "run_pipeline: %s modulus %u is outside [%u, %u)\n",
                    what, fb->primes[i], lo, hi);
            return 0;
        }
    return 1;
}

/* Records the fill will produce, for sizing the bucket array. */
static uint64_t pipe_est_records(const fb_t *fb, uint32_t xmax)
{
    double acc = 0;
    for (uint32_t i = 0; i < fb->n; i++) acc += (double)xmax / fb->primes[i];
    return (uint64_t)(acc * 1.15) + 4096;
}

/* One progress estimator shared by the terminal reporter and BOINC.  Its
 * priority matches the user-visible progress line: a relation target is the
 * goal when present; otherwise use a bounded q count/range.  Open-ended work
 * is required by bench_main to have either --target-rels or --nq, so every
 * production band has a denominator.
 *
 * IT REPORTS ON THE OPERATOR'S WHOLE BAND, NOT ON THIS SESSION. That is what
 * `base_nq` is for, and why `relations` must be a cross-session total: on a
 * resume this used to restart the bar at 0 and climb again. Everything else
 * here already knew about resume -- the --target-rels stop test adds
 * base_rel, the checkpoint writer and the console counts add base_nq -- and
 * this one function was handed neither.
 *
 * The denominators are the half that is easy to miss, because bench_main has
 * ALREADY shrunk them by the time they arrive: --nq is reduced by the
 * completed count ("--nq counts this session's q") and qmin is moved to the
 * checkpoint's next_q, which is why the band's original lower bound has to be
 * kept aside in cfg->resume_qmin. Measured before the fix, one run-log record
 * read `nq=141 ... pct=18.06` -- 141 of 200 special-q done, bar at 18%. */
static double pipe_progress_fraction(const bench_cfg_t *cfg, int streaming,
                                     uint32_t nq, uint32_t nqdone,
                                     uint64_t current_q,
                                     unsigned long long relations,
                                     unsigned long long base_nq)
{
    double fraction = 0.0;
    /* The band's original lower bound; 0 means this band never resumed, so
     * cfg->qmin is already it. */
    const uint64_t q0 = cfg->resume_qmin ? cfg->resume_qmin : cfg->qmin;
    const double done_q = (double)base_nq + (double)nqdone;

    if (cfg->target_rels) {
        fraction = (double)relations / (double)cfg->target_rels;
    } else if (streaming && cfg->nq_max) {
        fraction = done_q / ((double)base_nq + (double)cfg->nq_max);
    } else if (streaming && cfg->qmax && cfg->qmax >= q0 &&
               current_q >= q0) {
        const double span = (double)(cfg->qmax - q0) + 1.0;
        fraction = ((double)(current_q - q0) + 1.0) / span;
    } else if (nq || base_nq) {
        fraction = done_q / ((double)base_nq + (double)nq);
    }

    if (!isfinite(fraction) || fraction < 0.0) return 0.0;
    return fraction > 1.0 ? 1.0 : fraction;
}

/* --fill-merge's row cut, never below --fill-rows' */
static inline int pipe_fill_merge_cut(const bench_cfg_t *cfg)
{
    const int cut = cfg->fill_merge_cut ? cfg->fill_merge_cut : FILL_MERGE_CUT_DEFAULT;
    return cut > cfg->fill_rows ? cut : cfg->fill_rows;
}

/* Whether a side's fill is one launch, k_fill_merged: it takes both tiers */
template <bool SLABBED>
static inline bool pipe_fill_one_launch(const bench_cfg_t *cfg, uint32_t nrow, uint32_t n)
{
    return !SLABBED && cfg->fill_merge && nrow && n > nrow;
}

/* k_fill_merged's grid: rblocks of row work and fwalk of walk, bt threads each.
 * fthreads is the walk's width without the merge, so the walk has as many
 * threads either way (bench.h). */
typedef struct { uint32_t bt, rblocks, fwalk; } fill_merge_grid_t;
static inline fill_merge_grid_t pipe_fill_merge_grid(const bench_cfg_t *cfg, uint32_t nrow,
                                                     uint32_t nband, int fblocks, int fthreads)
{
    fill_merge_grid_t g;
    g.bt = cfg->fill_threads ? (uint32_t)cfg->fill_threads : FILL_MERGE_THREADS;
    const uint32_t wblk = g.bt >> 5;
    g.rblocks = (((nrow + 31u) >> 5) * nband + wblk - 1u) / wblk;
    g.fwalk = (uint32_t)(((uint64_t)fblocks * fthreads + g.bt - 1u) / g.bt);
    return g;
}

/* --fill-skip57, resolved: by default it follows the plan, since fill is on the
 * sieve chain at several slabs per q and beside it on a one-slab plan. */
template <bool SLABBED>
static inline int pipe_fill_skip57(const bench_cfg_t *cfg)
{
    return cfg->sieve_skip == 2 && (cfg->fill_skip57 < 0 ? SLABBED : cfg->fill_skip57);
}

/* Everything that does NOT depend on the special-q: the factor base upload
 * (primes, roots, each entry's log), and the pinned staging. Hoisted out of the per-q path so a
 * band of q measures sieving rather than allocation churn. */
template <bool SLABBED, bool COMPACT>
static int pipe_side_init(const fb_t *fb, const fb_t *fbs,
                          const bench_cfg_t *cfg, uint32_t bound,
                          uint32_t xmax_alloc, size_t optin_smem_limit,
                          pside_t<COMPACT> *S, int side)
{
    const uint32_t nbitword = xmax_alloc >> 5;
    int rc = -1;

#define SIDE_INIT_CK(x) do { if (CUDA_CHECKED(x)) goto done; } while (0)
    memset(S, 0, sizeof(*S));
    S->CINIT = 4096u;
    S->BOUND = bound;
    S->nfb = fb->n;
    /* Do not rely on every present and future loader remembering the lattice
     * transform's prime-power precondition. Loaders/builders earn this cookie
     * through fb_validate(); subsets preserve it. Refuse before the first
     * host transform or device upload if that proof is absent. */
    if (!fb_is_transform_validated(fb) ||
        (fbs && fbs->n && !fb_is_transform_validated(fbs))) {
        fprintf(stderr,
                "pipe_side_init: refusing an unvalidated factor base;"
                " call fb_validate() before splitting or uploading it\n");
        goto done;
    }
    SIDE_INIT_CK(cudaMalloc(&S->primes, (size_t)fb->n * 4));
    SIDE_INIT_CK(cudaMalloc(&S->roots,  (size_t)fb->n * 4));
    SIDE_INIT_CK(cudaMalloc(&S->plat,   (size_t)fb->n * sizeof(typename pl_traits<COMPACT>::entry_t)));
    if constexpr (SLABBED) {
        SIDE_INIT_CK(cudaMalloc(&S->walk_cur,  (size_t)fb->n * sizeof(typename pl_traits<COMPACT>::walk_t)));
        SIDE_INIT_CK(cudaMalloc(&S->walk_next, (size_t)fb->n * sizeof(typename pl_traits<COMPACT>::walk_t)));
    } else if (cfg->fill_passes > 1 && cfg->fill_merge &&
               !(side == 0 && cfg->fill_gate)) {
        /* One-slab --fill-passes: k_fill_merged's walk has no slab
         * continuation to borrow, so it gets its own. cfg->fill_passes is
         * already resolved against the FINAL plan here (run_pipeline applies
         * the rules before dispatching), so this allocation and the launch
         * loop cannot disagree about whether banding happens.
         *
         * The side test is not cosmetic. The launch loop bands the UNGATED
         * side only (`!gate_bits`), and side 0 is the gated one exactly when
         * cfg->fill_gate is set -- so on the default gated configuration this
         * buffer was a full fb->n * sizeof(walk_t) that the `!gate_bits` guard
         * guarantees is never read. On a job near the 9 GB queue ceiling that
         * is dead VRAM whose OOM points at nothing the user set. */
        SIDE_INIT_CK(cudaMalloc(&S->walk_pass, (size_t)fb->n * sizeof(typename pl_traits<COMPACT>::walk_t)));
    }
    SIDE_INIT_CK(cudaMalloc(&S->survbits, (size_t)nbitword * 4));
    if (cfg->fill_rows) {
        /* The row tier is a PREFIX of the bucketed entries, which is what lets
         * k_fill_atomic take the rest by pointer offset. Ascending order is
         * fb_validate's (fb_load.c), and the check above refuses a base that
         * has not passed it. */
        const uint64_t rb = (uint64_t)cfg->fill_rows << cfg->logI;
        while (S->nrow < fb->n && fb->primes[S->nrow] < rb) S->nrow++;
        S->nrow_fill = S->nrow;
        if constexpr (!SLABBED) if (cfg->fill_merge) {
            const int cut = pipe_fill_merge_cut(cfg);
            const uint64_t rf = (uint64_t)cut << cfg->logI;
            while (S->nrow_fill < fb->n && fb->primes[S->nrow_fill] < rf) S->nrow_fill++;
        }
        if (S->nrow_fill) SIDE_INIT_CK(cudaMalloc(&S->rowrt, (size_t)S->nrow_fill * 4));
    }
    SIDE_INIT_CK(cudaMemcpy(S->primes, fb->primes, (size_t)fb->n * 4,
                            cudaMemcpyHostToDevice));
    SIDE_INIT_CK(cudaMemcpy(S->roots, fb->roots, (size_t)fb->n * 4,
                            cudaMemcpyHostToDevice));

    /* Each bucket record carries its prime's log in the high 16 bits (finding
     * 130): fill reads it from here, one byte per entry, and k_apply adds
     * `r >> 16`. So apply's shared memory (k_apply_smem) is the cells and,
     * under --tiny-table, its 208 B of tables, whatever the factor base. */
    if (!fb->logp || !fb->n) {
        fprintf(stderr, "  pipeline: %s\n", fb->n ? "factor base has no log table"
                : "no bucket-sieved primes (the factor base ends below --bkthresh)");
        goto done;
    }
    {
        /* --tiny-table's two tables sit past the cells; sized whenever the
         * option is on, since which q have tabled entries is not known yet. */
        const size_t smem = k_apply_smem(cfg->log_region, PIPE_CELLBITS,
                                         cfg->tiny_table && cfg->small_sieve &&
                                         fbs && fbs->n);
        if (smem > optin_smem_limit) {
            fprintf(stderr, "  apply needs %zu B of shared memory; selected device"
                    " supports at most %zu B opt-in per block\n",
                    smem, optin_smem_limit);
            goto done;
        }
        /* cudaFuncSetAttribute is a property of the kernel specialization, not
         * of this side.  Remember the requirement here; run_pipeline configures
         * k_apply once, after both sides are initialized, to the larger value. */
        S->apply_smem = smem;
    }
    SIDE_INIT_CK(cudaMalloc(&S->logp, (size_t)fb->n));
    SIDE_INIT_CK(cudaMemcpy(S->logp, fb->logp, (size_t)fb->n,
                            cudaMemcpyHostToDevice));

    /* PINNED staging for the per-q small-sieve tables, allocated ONCE. The
     * 2026-08-04 review measured pageable staging here at 6.2 ms per side for
     * 54 KB; cudaHostAlloc per special-q would be worse than either. All five
     * arrays are packed 256-B aligned into one pinned and one device buffer so
     * pipe_side_prepare_q uploads them in a single cudaMemcpyAsync. */
    S->ss_phase = 0;
    if (cfg->small_sieve && fbs && fbs->n) {
        const size_t n = (size_t)fbs->n;
        auto align256 = [](size_t x) -> size_t { return (x + 255u) & ~(size_t)255u; };
        /* spk first: a 16-byte load must be 16-byte aligned, and align256 on
         * the leading offset gives that for every entry without depending on
         * what precedes it. */
        const size_t off_spk  = 0u;
        const size_t off_sp   = off_spk  + align256(n * 16u);
        const size_t off_srt  = off_sp   + align256(n * 4u);
        const size_t off_sg   = off_srt  + align256(n * 4u);
        const size_t off_smag = off_sg   + align256(n * 4u);
        const size_t off_slp  = off_smag + align256(n * 4u);
        S->ss_bytes = off_slp + align256(n * 2u);
        SIDE_INIT_CK(cudaHostAlloc((void **)&S->hss_buf, S->ss_bytes,
                                   cudaHostAllocDefault));
        memset(S->hss_buf, 0, S->ss_bytes);
        SIDE_INIT_CK(cudaMalloc(&S->dss_buf, S->ss_bytes));
        S->hsp   = (uint32_t *)(S->hss_buf + off_sp);
        S->hsrt  = (uint32_t *)(S->hss_buf + off_srt);
        S->hsg   = (uint32_t *)(S->hss_buf + off_sg);
        S->hsmag = (uint32_t *)(S->hss_buf + off_smag);
        S->hslp  = (uint16_t *)(S->hss_buf + off_slp);
        S->hspk  = (uint4 *)(S->hss_buf + off_spk);
        S->sp    = (uint32_t *)(S->dss_buf + off_sp);
        S->srt   = (uint32_t *)(S->dss_buf + off_srt);
        S->sg    = (uint32_t *)(S->dss_buf + off_sg);
        S->smag  = (uint32_t *)(S->dss_buf + off_smag);
        S->slp   = (uint16_t *)(S->dss_buf + off_slp);
        S->spk   = (uint4 *)(S->dss_buf + off_spk);
        /* REFUSE rather than fall back. apply reads spk unconditionally, so a
         * table left unpacked is read as zeros -- every entry m = 0, sieving
         * nothing, with no error anywhere. ss_pack's g clamp is exact only
         * while J fits (td.cuh), and J is bounded far below that, so this
         * cannot fire; it is here because the failure it prevents is silent. */
        if (!ss_pack_ok(cfg->J)) {
            fprintf(stderr, "small sieve: J %u exceeds the packed table's %u\n",
                    cfg->J, SS_PK_GMAX);
            rc = -1;
            goto done;   /* not `return`: the allocations above are live */
        }
        for (int sl = 0; sl < 2; sl++) {
            S->xf_m[sl]  = (uint32_t *)malloc(n * 4u);
            S->xf_rt[sl] = (uint32_t *)malloc(n * 4u);
            S->xf_g[sl]  = (uint32_t *)malloc(n * 4u);
            if (!S->xf_m[sl] || !S->xf_rt[sl] || !S->xf_g[sl]) {
                fprintf(stderr, "  pipeline: out of memory for small-sieve transform cache\n");
                goto done;
            }
        }
        S->sort_scratch = (uint32_t *)malloc(n * 5u * 4u);
        S->pre_smag[0]  = (uint32_t *)malloc(n * 4u);
        S->pre_smag[1]  = (uint32_t *)malloc(n * 4u);
        S->pre_phase_u  = (uint32_t *)malloc(n * 4u);
        S->pre_qinv     = (uint32_t *)malloc(n * 4u);
        if (!S->sort_scratch || !S->pre_smag[0] || !S->pre_smag[1] ||
            !S->pre_phase_u || !S->pre_qinv) {
            fprintf(stderr, "  pipeline: out of memory for small-sieve prep tables\n");
            goto done;
        }
        for (uint32_t i = 0; i < fbs->n; i++) {
            const uint32_t p = fbs->primes[i];
            ss_magic_build(p, cfg->J, cfg->logI, 0, &S->pre_smag[0][i]);
            ss_magic_build(p, cfg->J, cfg->logI, 1, &S->pre_smag[1][i]);
            S->pre_phase_u[i] = ss_phase_unit(p);
            S->pre_qinv[i] = pl_qinv32(p);
        }
    }
    SIDE_INIT_CK(cudaMalloc(&S->d_nsurv, 4));
    SIDE_INIT_CK(cudaMalloc(&S->d_nproj, 4));
    SIDE_INIT_CK(cudaMalloc(&S->d_nlost, 8));
    S->last_sp_mode = -1;
    S->joined_sp_mode = -1;
    S->joined_sp_ovf = 0u;
    if (cfg->sparse_apply) {
        const uint32_t max_rows = (xmax_alloc >> cfg->logI) ? (xmax_alloc >> cfg->logI) : 1u;
        SIDE_INIT_CK(cudaMalloc(&S->d_novf, 4));
        /* One entry per CHUNK, not per row: at logI 17 a row is two. */
        SIDE_INIT_CK(cudaMalloc(&S->d_ovf_rows,
                     ((size_t)max_rows << SPARSE_APPLY_LOG_NHALF(cfg->logI)) * 4));
    }
    for (int k = 0; k < 5; k++) SIDE_INIT_CK(cudaEventCreate(&S->ev[k]));
    SIDE_INIT_CK(cudaEventCreateWithFlags(&S->ev[5], cudaEventDisableTiming));
    SIDE_INIT_CK(cudaEventCreateWithFlags(&S->ev_up, cudaEventDisableTiming));
    SIDE_INIT_CK(cudaHostAlloc((void **)&S->h_rb, sizeof(*S->h_rb),
                               cudaHostAllocDefault));
    rc = 0;

done:
#undef SIDE_INIT_CK
    return rc;
}

/* pipe_side_prepare_q's third return value: this special-q cannot be sieved at
 * this build's BN_LIMBS, but the band continues. Negative values stay reserved
 * for real failures, so `< 0` remains "the band is over". An enum, not a
 * #define, so it does not leak an unscoped macro out of this header. */
enum { PIPE_Q_SKIP = 1 };

/* Rate-limit budgets for the per-slab soft-skip warnings; see the note at the
 * bucket-overflow site for why these are not static locals. Like the other
 * file statics here they are never reset, so a second band in one process
 * inherits the first band's spend and sees only the end-of-band totals. */
static int g_warned_bucket_ovf = 0;
static int g_warned_td_trunc   = 0;

/* Skips that end the run. Past this the build is simply too narrow for the job
 * and the band would emit systematically deficient output; ./normscan says so
 * up front and names the width to rebuild with.
 *
 * An ABSOLUTE count, and deliberately so: a build that normscan has cleared for
 * the band should skip ZERO q, because the projection sits well under the limit.
 * Any skip at all means the width was chosen without the survey or the band
 * moved; a hundred means it was chosen wrongly. Note the two ways this net has
 * holes -- nqskip is not checkpointed, so a resumed band starts counting again,
 * and a work unit of a few hundred q can never reach the cap. Both are
 * acceptable only because normscan is supposed to make the whole situation
 * unreachable; neither should be relied on as the primary defence.
 *
 * REACHING IT IS NOT A CLEAN STOP. The band still drains and checkpoints --
 * throwing away the queued relations would be strictly worse -- but it returns
 * PIPE_RC_UNSUPPORTED, exits nonzero, and reports BENCH_OUTCOME_UNSUPPORTED to
 * BOINC. It used to exit 0, which credited a work unit for a band that emitted
 * a hundred skips and, per finding 93 case D, would emit nothing again on every
 * resume of the same binary. The stop is deliberate; the SUCCESS was not. */
#ifndef PIPE_SKIP_MAX
#define PIPE_SKIP_MAX 100
#endif

/* The same net, for the per-slab SOFT skips (bucket overflow and a truncated
 * factor list; norm overflow is fatal, see pipe_td_perq). Those exist so a
 * one-record shortfall costs a slab's
 * yield instead of a volunteer's whole task, which is right -- but the trade
 * is silent in one direction, and without a ceiling it stays silent all the
 * way down to "emitted almost nothing, exited 0". A job with an undersized
 * bucket array can skip every slab of every q and still report success; a
 * rate computed from that band looks like a slow card rather than a
 * misconfigured job.
 *
 * TWO counters, because either can be pathological while the other looks
 * clean:
 *
 *   PIPE_LOST_MAX       whole special-q that produced nothing because every
 *                       slab of them was skipped. The sharp signal, and
 *                       deliberately the same 100 as PIPE_SKIP_MAX: past a
 *                       hundred, the condition is systemic, not transient.
 *   PIPE_SLAB_SKIP_MAX  slabs LOST, which is not the same as incidents: a
 *                       bucket overflow abandons the rest of its q (see the
 *                       skip site), so one incident on slab 0 of a 4-slab
 *                       plan counts 4, not 1. Counting lost slabs is the
 *                       point -- it is the yield -- but it means the ceiling
 *                       trips after correspondingly fewer incidents. Catches
 *                       the case PIPE_LOST_MAX cannot see: one slab of four
 *                       failing on EVERY q is a permanent yield loss with
 *                       nq_lost stuck at zero.
 *
 * Absolute counts, not rates, matching PIPE_SKIP_MAX's idiom: a healthy band
 * needs a thousand separate incidents to trip this, and a broken one trips it
 * within the first few hundred q. They inherit PIPE_SKIP_MAX's two holes too
 * -- neither is checkpointed, so a resumed band starts counting again, and a
 * short work unit may finish before reaching either. Like that cap, this is a
 * backstop against silent waste, not the primary defence; sizing the bucket
 * array and mfb correctly is. */
#ifndef PIPE_LOST_MAX
#define PIPE_LOST_MAX 100
#endif
#ifndef PIPE_SLAB_SKIP_MAX
#define PIPE_SLAB_SKIP_MAX 1000
#endif

/* One side's k_transform for the q whose lattice is L, on `st`, between the
 * timing events e0 and e1: the two counters it adds to (it writes them
 * unconditionally; NULL is an illegal access), the launch, and a check for
 * launch-configuration failures. It writes plat, rowrt and the first slab's
 * walk as given: the side's own for a q prepared in order
 * (pipe_side_prepare_q), or plat_alt, rowrt_alt and walk_x when side 1's
 * next q runs ahead across the q boundary (slab_fill_ahead_next_q, STATUS
 * row 50). The one copy of the launch for both, so a change reaches both. */
template <bool SLABBED, bool COMPACT>
static int pipe_side_transform(pside_t<COMPACT> *S, const fb_t *fb, const qlat_t *L,
                               const bench_cfg_t *cfg, int blocks,
                               typename pl_traits<COMPACT>::entry_t *plat, uint32_t *rowrt,
                               typename pl_traits<COMPACT>::walk_t *walk,
                               cudaEvent_t e0, cudaEvent_t e1, cudaStream_t st)
{
    if (CUDA_CHECKED(cudaMemsetAsync(S->d_nproj, 0, 4, st)) ||
        CUDA_CHECKED(cudaMemsetAsync(S->d_nlost, 0, 8, st)) ||
        CUDA_CHECKED(cudaEventRecord(e0, st)))
        return -1;
    k_transform<SLABBED, COMPACT><<<blocks, cfg->threads, 0, st>>>(S->primes, S->roots, plat, fb->n,
        cfg->logI, cfg->J, L->a0, L->a1, L->b0, L->b1,
        S->d_nproj, S->d_nlost, walk, rowrt, S->nrow_fill);
    if (CUDA_CHECKED(cudaEventRecord(e1, st)) ||
        CUDA_CHECKED(cudaGetLastError()))
        return -1;
    return 0;
}

/* Look up raw unsorted transforms cached by pipe_side_prepare_q for (q, rho). */
template <bool COMPACT>
static int pside_xf_find(const pside_t<COMPACT> *S, const qlat_t *L,
                         const uint32_t **m_out, const uint32_t **rt_out,
                         const uint32_t **g_out)
{
    if (!S) return 0;
    for (int sl = 0; sl < 2; sl++) {
        if (S->xf_valid[sl] && S->xf_q[sl] == L->q && S->xf_rho[sl] == L->rho) {
            *m_out = S->xf_m[sl];
            *rt_out = S->xf_rt[sl];
            *g_out = S->xf_g[sl];
            return 1;
        }
    }
    return 0;
}

/* Linear-time stable ordering matching std::stable_sort(idx, ss_order_before)
 * bit-for-bit. Because fbs->primes is already sorted and >99% of entries have
 * g == 1 (m == p), splitting group 2 into its monotonic backbone `bs` and the
 * ~30-50 out-of-order entries `bo` reduces sorting to O(k) + one merge. */
static void ss_stable_order(const uint32_t *m, uint32_t k, int fold, int tab,
                            uint32_t *scratch, uint32_t *out_idx)
{
    uint32_t *b0 = scratch;
    uint32_t *b1 = scratch + k;
    uint32_t *bs = scratch + 2u * k;
    uint32_t *bo = scratch + 3u * k;
    uint32_t n0 = 0, n1 = 0, ns = 0, no = 0;
    uint32_t max_m = 0;
    for (uint32_t i = 0; i < k; i++) {
        const uint32_t v = m[i];
        const int grp = ss_group(v, fold, tab);
        if (grp == 0) {
            b0[n0++] = i;
        } else if (grp == 1) {
            b1[n1++] = i;
        } else {
            if (v >= max_m) {
                bs[ns++] = i;
                max_m = v;
            } else {
                bo[no++] = i;
            }
        }
    }
    auto sort_by_m = [&](uint32_t *arr, uint32_t cnt) {
        if (cnt <= 1u) return;
        if (cnt <= 64u) {
            for (uint32_t a = 1u; a < cnt; a++) {
                const uint32_t key = arr[a];
                const uint32_t mv = m[key];
                uint32_t b = a;
                while (b > 0u && m[arr[b - 1u]] > mv) {
                    arr[b] = arr[b - 1u];
                    b--;
                }
                arr[b] = key;
            }
        } else {
            std::stable_sort(arr, arr + cnt,
                             [m](uint32_t x, uint32_t y) { return m[x] < m[y]; });
        }
    };
    sort_by_m(b0, n0);
    sort_by_m(b1, n1);
    uint32_t pos = 0;
    for (uint32_t i = 0; i < n0; i++) out_idx[pos++] = b0[i];
    for (uint32_t i = 0; i < n1; i++) out_idx[pos++] = b1[i];
    if (!no) {
        for (uint32_t i = 0; i < ns; i++) out_idx[pos++] = bs[i];
    } else {
        sort_by_m(bo, no);
        uint32_t a = 0, b = 0;
        while (a < ns && b < no) {
            const uint32_t ia = bs[a], ib = bo[b];
            const uint32_t ma = m[ia], mb = m[ib];
            if (ma < mb || (ma == mb && ia < ib)) out_idx[pos++] = bs[a++];
            else                                  out_idx[pos++] = bo[b++];
        }
        while (a < ns) out_idx[pos++] = bs[a++];
        while (b < no) out_idx[pos++] = bo[b++];
    }
}

/* Per-special-q work that is independent of the slab: transform the small
 * line-sieve tables, set up the norm over the FULL J range, and transform the
 * bucketed factor base once.  In SLABBED mode k_transform also seeds the first
 * slab's continuation walk. */
template <bool SLABBED, bool COMPACT>
static int pipe_side_prepare_q(const fb_t *fb, const fb_t *fbs,
                               const qlat_t *L, const poly_t *POLY,
                               const bench_cfg_t *cfg, int side, double scale,
                               int blocks, pside_t<COMPACT> *S, double *t_host,
                               cudaStream_t st = 0, int quiet_skip = 0,
                               cudaStream_t stx = 0, int skip_transform = 0)
{
    /* --fill-ahead: the transform runs on its own stream (stx), so the next
     * q's fill can start under this q's apply; the uploads stay on `st`,
     * behind the apply that reads the tables they overwrite. */
    const cudaStream_t sx = stx ? stx : st;
    double h0 = host_ms();
    int rc = -1;
    /* PIPE_Q_SKIP is a THIRD outcome, distinct from both success and failure:
     * this one special-q cannot be sieved at this build's width, but the band
     * can continue past it. See the norm-width check below. */

#define PERQ_CK(x) do { if (CUDA_CHECKED(x)) goto done; } while (0)
    S->ss_phase = 0;
    if (cfg->small_sieve && fbs && fbs->n) {
        uint32_t *hsp = S->hsp, *hsrt = S->hsrt, *hsg = S->hsg;
        uint16_t *hslp = S->hslp;
        const uint32_t k = fbs->n;
        /* Write raw unsorted transforms into the 2-slot cache so TD's
         * small-prime table prep reuses them, then scatter into pinned staging
         * in ss_order_before order using band-persistent scratch. */
        const int sl = S->xf_next;
        S->xf_next ^= 1;
        S->xf_valid[sl] = 0;
        uint32_t *xm = S->xf_m[sl];
        uint32_t *xrt = S->xf_rt[sl];
        uint32_t *xg = S->xf_g[sl];
        pl_transform_batch8(fbs->primes, fbs->roots, S->pre_qinv, k,
                            L->a0, L->a1, L->b0, L->b1, xm, xrt, xg);
        S->xf_q[sl] = L->q;
        S->xf_rho[sl] = L->rho;
        S->xf_valid[sl] = 1;
        S->nsmall = k;
        uint32_t *ord_idx = S->sort_scratch + 4u * k;
        ss_stable_order(xm, k, cfg->tiny_fold, cfg->tiny_table,
                        S->sort_scratch, ord_idx);
        const uint8_t *fblogp = fbs->logp;
        for (uint32_t i = 0; i < k; i++) {
            const uint32_t z = ord_idx[i];
            hsp[i]  = xm[z];
            hsrt[i] = xrt[z];
            hsg[i]  = xg[z];
            hslp[i] = fblogp[z];
        }
        /* Reciprocals AFTER the sort, same as the standalone path: the sort
         * key is the modulus, so building them earlier would only mean
         * permuting them too. And after the tiers: the thread tier's
         * two-step range starts at nsplit, and each magic is proved for the
         * form its index gets (ss_bound_ok in td.cuh). The sort put the
         * entries k_apply adds at init first (--tiny-fold's, then
         * --tiny-table's): ss_order_before. Whenever g == 1, m == p so the
         * band-invariant reciprocal from pre_smag[0/1] matches identically. */
        S->nfold = ss_fold_count(hsp, k, cfg->tiny_fold);
        S->ntab = ss_tab_count(hsp, hsg, k, S->nfold, cfg->tiny_table,
                               cfg->sieve_skip);
        S->tab_q += S->ntab > 0;
        S->prep_q++;
        ss_tiers(hsp, k, cfg, &S->nblk, &S->nwrp);
        S->nsplit = ss_two_step_from(hsp, k, S->nwrp, cfg->J, cfg->logI);
        {
            const uint32_t nw = S->nwrp;
            const uint32_t ns = S->nsplit;
            const uint32_t *pm0 = S->pre_smag[0];
            const uint32_t *pm1 = S->pre_smag[1];
            uint32_t *hsm = S->hsmag;
            /* Row 74: Q32 fixed-point thread tier for dense side 1 when every
             * entry in [nwrp, k) satisfies 2 <= m <= 65536, 1 <= g <= 256,
             * lp <= 255 and geometry satisfies logI <= 16, J <= 32768. Falls
             * back per-q to magic-multiply whenever any entry exceeds range. */
            int use_phase = (side == 1 && cfg->logI <= 16 && cfg->J <= 32768u && nw < k);
            if (use_phase) {
                const char *ev = getenv("PIPE_TEST_NO_PHASE");
                if (ev && atoi(ev) != 0) use_phase = 0;
            }
            if (use_phase) {
                for (uint32_t i = nw; i < k; i++) {
                    const uint32_t m = hsp[i], g = hsg[i];
                    if (m < 2u || m > 65536u || g < 1u || g > 256u ||
                        hslp[i] > 255u || hsrt[i] >= m) {
                        use_phase = 0;
                        break;
                    }
                }
            }
            if (use_phase) {
                S->ss_phase = 1;
                S->phase_q++;
                for (uint32_t i = 0; i < nw; i++) {
                    if (hsg[i] == 1u) hsm[i] = pm0[ord_idx[i]];
                    else ss_magic_build(hsp[i], cfg->J / hsg[i], cfg->logI, 0, &hsm[i]);
                }
                const uint32_t *pu = S->pre_phase_u;
                for (uint32_t i = nw; i < k; i++) {
                    const uint32_t m = hsp[i], g = hsg[i], rt = hsrt[i];
                    hsp[i]  = (m - 1u) | ((g - 1u) << 16) | ((uint32_t)hslp[i] << 24);
                    hsrt[i] = ss_phase_root(m, rt);
                    hsm[i]  = (g == 1u) ? pu[ord_idx[i]] : ss_phase_unit(m);
                }
            } else {
                for (uint32_t i = 0; i < ns; i++) {
                    if (hsg[i] == 1u) hsm[i] = pm0[ord_idx[i]];
                    else ss_magic_build(hsp[i], cfg->J / hsg[i], cfg->logI, 0, &hsm[i]);
                }
                for (uint32_t i = ns; i < k; i++) {
                    if (hsg[i] == 1u) hsm[i] = pm1[ord_idx[i]];
                    else ss_magic_build(hsp[i], cfg->J / hsg[i], cfg->logI, 1, &hsm[i]);
                }
            }

            /* ROW 79: pack LAST, reading back whatever the branches above
             * left, so the packed table cannot drift from the unpacked one.
             * Both meanings are produced here, keyed on exactly the condition
             * that produced them -- a phase entry is one the branch above
             * rewrote, i.e. ss_phase and i >= nw. */
            {
                uint4 *const hspk = S->hspk;
                const uint32_t phase_from = S->ss_phase ? nw : k;
                for (uint32_t i = 0; i < k; i++)
                    hspk[i] = (i >= phase_from)
                        ? ss_pack_phase(hsp[i], hsrt[i], hsm[i])
                        : ss_pack(hsp[i], hsrt[i], hsm[i], hsg[i], hslp[i]);
            }
        }
        /* ASYNC on purpose. A synchronous cudaMemcpy on the legacy default
         * stream cannot begin until prior stream work drains, so once the
         * transform sync was removed from the end of this function these
         * copies became the new serialisation point: side 0's uploads blocked
         * on side 1's still-running transform, and the wait was charged to
         * `host per-q` (measured: 1.179 -> 3.220 ms/q). Async keeps the host
         * running ahead and issuing the next launch.
         *
         * `st` is the legacy stream unless --q-pipeline was granted, when it
         * is the sieve stream; either way this copy precedes this q's
         * transform, fill and apply on it.
         *
         * Safe because hss_buf (holding hsp/hsrt/hsg/hsmag/hslp) is PINNED
         * (cudaHostAlloc, see pipe_side_init) and is only rewritten by the
         * NEXT q's call, which must not start before this copy has run. FOUR
         * paths provide that drain and ALL FOUR are load-bearing:
         *
         *   normal            single-queued, the slab loop's join, which waits
         *                     on ev[5] -- later in stream order. Under
         *                     --q-pipeline the next call is made DURING this
         *                     q's last slab, before its join (finding 114),
         *                     and prepare_next_q first reads this q's
         *                     transform time, which waits on ev[4] -- recorded
         *                     after this copy;
         *   prepared, not issued
         *                     a next q prepared that way and then not issued
         *                     (stop, a soft skip of this q, its own skip) is
         *                     prepared again at the loop top: the end-of-q
         *                     drain after the slab loop waits on its ev[4];
         *   PIPE_Q_SKIP       never reaches the slab loop, so it carries its
         *                     own cudaStreamSynchronize for exactly this
         *                     reason (see the skip site below);
         *   every slab soft-skipped
         *                     reaches the slab loop but may never sync side 0
         *                     (a side-1 skip short-circuits side 0), and is
         *                     covered by the post-loop cudaEventSynchronize
         *                     on ev[4] -- which is recorded AFTER this copy
         *                     and so subsumes it. NOT under --fill-ahead:
         *                     ev[4] is then recorded on stx and does not
         *                     follow it. There (one slab per q) side 1's
         *                     join covers it -- its ev[5] follows both
         *                     sides' copies on `st`, and a q that soft-skips
         *                     still reaches it -- and both ahead preparations
         *                     wait on ev_up, recorded after this copy,
         *                     before they rewrite the staging
         *                     (pipe_read_transform, prepare_after_next).
         *
         * Across-q --slab-fill-ahead (STATUS row 50) breaks ev[4] for both
         * sides: side 1 returns at skip_transform below, before any ev[4]
         * (its transform already ran on st_sfa, timed by sfa_tr0/sfa_tr1),
         * and side 0's ev[4] is recorded on st_sfa. Neither follows this
         * copy, so there ev_up, recorded right after it, is the drain:
         * pipe_read_transform waits on both sides' ev_up even when it skips
         * side 1's ev[4] (t1 == NULL), and the end-of-q block waits on them
         * for a next q prepared and not issued. Those two ev_up waits are
         * load-bearing for this case; keep them if either path is reshaped.
         *
         * A new early return added between here and that ev[4] synchronise
         * needs the same treatment, or this must go back to synchronous. */
        PERQ_CK(cudaMemcpyAsync(S->dss_buf, S->hss_buf, S->ss_bytes,
                                cudaMemcpyHostToDevice, st));
    }

    /* Side 0's norms are G(x) = Y1*x + Y0, a degree-1 form. run_bench gets
     * that by mutating POLY in the caller; the pipeline must not, because
     * run_td_stage still needs the degree-5 coefficients for side 1. Make the
     * variant here and leave POLY alone. */
    {
        poly_t P = *POLY;
        if (side == 0) {
            P.deg = 1;
            P.c[0] = P.y0;
            P.c[1] = P.y1;
            for (int z = 2; z < BENCH_NCOEFF; z++) P.c[z] = 0.0;
        }
        norm_setup(&S->N, &P, L, cfg->logI, cfg->J, scale,
                   side == cfg->sq_side);
        {
            const double bits = norm_exact_bound_bits(&S->N);
            if (!norm_fits_exact(&S->N, BN_LIMBS * 32)) {
                /* SKIP THIS q, DO NOT KILL THE BAND.
                 *
                 * Aborting here was strictly the worst option available. It is
                 * not even a clean stop: the checkpoint records the failing
                 * (q,rho), so "rerun to resume" returns to this exact q and the
                 * band can never advance -- and under BOINC the work unit fails,
                 * is reissued, and fails identically on the next client. Against
                 * that, one special-q out of the tens of millions in a band is a
                 * rounding error in yield.
                 *
                 * WHAT THIS COSTS, because it is not free. "A wider build is
                 * byte-identical to a narrower one on any job the narrower one
                 * could run" was true before this change, and it is the property
                 * that qualified BN_LIMBS 12 -- the 8- and 12-limb relation files
                 * were diffed. Skipping weakens it to "byte-identical on any job
                 * normscan clears at the narrower width", which is still
                 * checkable, but only because normscan now exists to certify that
                 * condition up front. Do not weaken it further.
                 *
                 * Loud, counted, and fatal in bulk: every skip prints, the total
                 * lands in the band summary, and PIPE_SKIP_MAX of them ends the
                 * run. A hundred skips is not a tail any more, it is the wrong
                 * build for the job, and quietly emitting a whole band of
                 * deficient output would be worse than stopping. */
                const int need = bn_limbs_for_bits(bits);
                /* --q-pipeline's speculative call stays silent and leaves the
                 * band's limb advice alone: that q may never be counted (a
                 * stop or the target can come first), so the loop top
                 * prepares it again, loudly, if and when it is consumed. */
                if (quiet_skip) {
                    PERQ_CK(cudaStreamSynchronize(st));
                    if (sx != st) PERQ_CK(cudaStreamSynchronize(sx));
                    rc = PIPE_Q_SKIP;
                    goto done;
                }
                /* NAMES rho, NOT JUST q. A q carries up to deg roots and it is
                 * the (q,rho) LATTICE that overflows, not the q: on the 2,1139+
                 * octic, (600002827, 369315816) needs 260.75 bits while
                 * (600002827, 272545945) needs 238.20 and sieves normally.
                 * Printing q alone leaves no way to reproduce or exclude the
                 * pair -- and the log position cannot supply it either, because
                 * this goes to stderr unbuffered while the per-q sieve lines go
                 * to stdout block-buffered, so in a redirected run this line
                 * surfaces above its own iteration's header. */
                runlog_warn("  ** SKIPPED q=%llu rho=%llu: exact side-%d"
                            " degree-%d norm may require %.2f bits; the"
                            " trial-division type holds %d",
                            (unsigned long long)L->q,
                            (unsigned long long)L->rho, side, P.deg, bits,
                            BN_LIMBS * 32);
                if (need)
                    runlog_warn("     rebuild with `make BN_LIMBS=%d` to sieve it"
                                " (run ./normscan over the band first)", need);
                else
                    runlog_warn("     no supported BN_LIMBS is wide enough"
                                " (the maximum is 16, i.e. 512 bits)");
                /* MAX over the band, and -1 wins outright: a single (q,rho)
                 * that no supported width covers makes "rebuild at N" wrong
                 * advice however many others would have fitted at N. */
                if (!need) g_pipe_need_limbs = -1;
                else if (g_pipe_need_limbs >= 0 && need > g_pipe_need_limbs)
                    g_pipe_need_limbs = need;
                /* DRAIN BEFORE SKIPPING. This path does NOT reach the slab
                 * loop -- run_pipeline_impl `continue`s on PIPE_Q_SKIP -- so
                 * nothing downstream will synchronise. Two things are left in
                 * flight without this: the four cudaMemcpyAsync uploads above,
                 * whose pinned source buffers the NEXT q rewrites, and (when
                 * side 0 raises the skip) side 1's k_transform, whose
                 * execution errors would otherwise be reported against the
                 * next q's first CUDA call. Skips are rare and capped at
                 * PIPE_SKIP_MAX, so the cost here is irrelevant. */
                PERQ_CK(cudaStreamSynchronize(st));
                if (sx != st) PERQ_CK(cudaStreamSynchronize(sx));
                rc = PIPE_Q_SKIP;
                goto done;
            }
        }
    }
    /* CINIT and BOUND were checked once, before any allocation, and are
     * invariant across the special-q band. Keeping them in the persistent
     * side context avoids reparsing or floating-point conversion per q. */
    {
        const float t = norm_target_host(&S->N, 0, cfg->J / 2);
        const int ti = (int)(t + 0.5f);
        S->tconst = (ti < 1) ? 1u :
                    ((uint32_t)ti > 255u ? 255u : (uint32_t)ti);
    }

    *t_host = host_ms() - h0;
    PERQ_CK(cudaEventRecord(S->ev_up, st));
    if (skip_transform) {
        rc = 0;
        goto done;
    }
    /* st is 0 (the legacy default stream) unless --q-pipeline was granted,
     * so the single-queued path issues exactly what it always did. */
    if (pipe_side_transform<SLABBED>(S, fb, L, cfg, blocks, S->plat, S->rowrt,
                                     S->walk_cur, S->ev[0], S->ev[4], sx))
        goto done;
    /* NO SYNCHRONIZE HERE. This function used to block on the transform purely
     * to read t_transform, and nothing after that read touches device data --
     * it is cudaGetLastError, an elapsed-time read and five host free()s. The
     * block cost a measured 0.800 ms/q of GPU idle at the
     * k_transform -> k_fill_atomic boundary plus 0.487 at
     * k_transform -> k_transform (RESULTS finding 88's gap ranking), because
     * the card drained while the host prepared the other side and the TD
     * tables. The elapsed time is now read later -- after the slab loop, or
     * under --q-pipeline when the next q is prepared -- by
     * pipe_read_transform, which waits on ev[4] itself.
     *
     * pipe_side_transform's cudaGetLastError still catches launch-
     * configuration failures, which is what it was for. An error raised
     * DURING execution now surfaces at the next sync, inside
     * pipe_side_sieve_join -- normal async CUDA practice. */
    /* The transform time is NOT produced here any more. ev[0] and ev[4] are
     * left for run_pipeline_impl to subtract after the slab loop, which is
     * the only place they are known to be complete. */
    rc = 0;

done:
#undef PERQ_CK
    return rc;
}

/* The per-side bucket workspace. The two sides share ONE allocation today
 * precisely because they run back to back; `--fill-concurrent` gives each its
 * own so the two fills can overlap, and that second array is the entire cost
 * of the option. See run_pipeline_impl's admission check.
 *
 * `stream` is 0 -- the legacy default stream -- in serial mode, which is what
 * keeps that path identical to the pre-split code: every launch below stays on
 * the stream it was always on, in the order it was always in. */
typedef struct {
    uint8_t     *bucket;
    uint32_t    *cursor;
    uint32_t    *overflow;
    bklay_t      lay;           /* each region's slots (--row-cap, slab.h) */
    cudaStream_t stream;        /* 0 = legacy default stream */
    /* --resieve-scan, side 0 only: each record's factor-base index, in the
     * bucket's layout, and the count of records that found no slot
     * (fill_store_index). icap is a region's index slots, UINT32_MAX for all
     * of them; a test's --resieve-scan-cap gives fewer. NULL everywhere else. */
    uint32_t    *index, *index_ovf;
    uint32_t     icap;
    /* Dedicated slabbed gated side-0 fill (k_fill_s0_dyn): 1-wave confined
     * dynamic grid, its own 4-byte work counter (never shared with TD's
     * d_rs_next because fill_s0 and TD run concurrently on different streams),
     * and u2 = 1 when index holds interleaved uint2 {rec, fbi} records (bucket
     * is then unused on side 0). */
    int          u2;
    uint32_t     s0_grid;
    uint32_t    *s0_next;
} pbkt_t;

/* Area-dependent work for one side and one slab, ISSUED but not awaited.
 * SLABBED=false compiles to the pre-slab fill and apply kernels; no walk-state
 * read/write or global-j adjustment survives.
 *
 * Split into issue/join so the caller picks the order:
 *
 *   serial      issue(1) join(1) issue(0) join(0)    -- unchanged behaviour
 *   concurrent  issue(1) issue(0) join(1) join(0)
 *
 * NOTHING MAY TOUCH THE LEGACY DEFAULT STREAM BETWEEN THE TWO ISSUES in the
 * concurrent order. The side streams are created BLOCKING, so a default-stream
 * operation slipped in between would implicitly synchronise with side 1 and
 * quietly serialise the one thing the option exists to do -- while still
 * emitting correct relations, so no output gate would catch it. That is also
 * why the memsets below became cudaMemsetAsync ON THE SIDE'S STREAM: the
 * synchronous form runs on the default stream and would do exactly that. */
/* Row bands per slab for the row tier (k_fill_rows, k_resieve_rows):
 * --fill-row-bands, else one band per FILL_ROW_RUN rows; never more bands
 * than rows, so no band is empty. */
static uint32_t pipe_row_bands(const bench_cfg_t *cfg, uint32_t rows)
{
    uint32_t nb = cfg->fill_row_bands ? (uint32_t)cfg->fill_row_bands
                                      : (rows + FILL_ROW_RUN - 1) / FILL_ROW_RUN;
    if (nb > rows) nb = rows;
    return nb ? nb : 1;
}

/* --fill-ahead: one side's slab issued in two parts, on two streams. FILL
 * waits on `after` (the workspace's previous reader), fills, and brackets
 * itself with t0/t1 instead of ev[1]/ev[2] -- the side's own events belong to
 * the q still being joined. APPLY waits on `after` (that fill's t1) and
 * records ev[1] and ev[2] together, so the join reads a zero fill and the
 * caller adds t0..t1. */
enum { PIPE_PART_FILL = 1, PIPE_PART_APPLY = 2 };
typedef struct {
    int part;
    cudaEvent_t after, t0, t1;
} pipe_part_t;

/* The pipeline's k_apply instances, by --norm-gate (NGATE, side 0's launches),
 * the two-step tail (SSTAIL, ss_needs_tail), and --norm interp (side 1's
 * guarded 128-cell quadratic log-norm interpolation, NGATE always false). The
 * launch, the shared-memory opt-in and the occupancy banner all pick from here,
 * so an instance cannot launch without its MaxDynamicSharedMemorySize or escape
 * the banner's check. */
template <bool SLABBED>
static auto pipe_apply_kern(int ngate, int tail, int interp = 0, int phase = 0)
{
    if (interp) {
        if (phase)
            return k_apply<PIPE_CELLBITS, 1, NORM_INTERP, SLABBED, false, false, true>;
        return tail ? k_apply<PIPE_CELLBITS, 1, NORM_INTERP, SLABBED, true, false, false>
                    : k_apply<PIPE_CELLBITS, 1, NORM_INTERP, SLABBED, false, false, false>;
    }
    if (!ngate && phase)
        return k_apply<PIPE_CELLBITS, 1, NORM_HORNER, SLABBED, false, false, true>;
    return ngate
        ? (tail ? k_apply<PIPE_CELLBITS, 1, NORM_HORNER, SLABBED, true, true, false>
                : k_apply<PIPE_CELLBITS, 1, NORM_HORNER, SLABBED, false, true, false>)
        : (tail ? k_apply<PIPE_CELLBITS, 1, NORM_HORNER, SLABBED, true, false, false>
                : k_apply<PIPE_CELLBITS, 1, NORM_HORNER, SLABBED, false, false, false>);
}

/* k_apply_ovf_dense's grid. MEASURED -- see the sweep recorded at the launch
 * site before changing it; a resident wave is NOT better. */
#define PIPE_OVF_GRID_MAX 1024

/* PIPE_TEST_OVF_GRID re-sweeps that bound on a new card without a rebuild; it
 * is how the numbers at the launch site were taken. Only a positive value
 * overrides, so an exported-but-empty variable cannot quietly re-tune the
 * grid. Resolved ONCE: this is read per sparse side-0 slab apply, and an
 * environ walk there would sit in the very issue path whose cost the launch
 * site measures in tens of microseconds. */
static uint32_t pipe_test_ovf_grid(void)
{
    static uint32_t cached = 0u;
    if (!cached) {
        cached = PIPE_OVF_GRID_MAX;
        const char *ev = getenv("PIPE_TEST_OVF_GRID");
        if (ev) { const long v = atol(ev); if (v > 0) cached = (uint32_t)v; }
    }
    return cached;
}

/* PIPE_TEST_NO_RSCAN_SKIP: pass NULL for the record scans' d_sum, so a gate can
 * run the empty-region early-out against the full scan it replaces on one
 * binary and compare the relations. Any non-empty value disables the skip.
 * Resolved once; the environment cannot change mid-run. */
static int pipe_test_no_rscan_skip(void)
{
    static int cached = -1;
    if (cached < 0) {
        /* atol, and v > 0, for the reason the two hooks above give: a
         * leftover or typo'd PIPE_TEST_NO_RSCAN_SKIP=0 reads as "skip not
         * disabled" and must not disable it. Output is identical either
         * way, so no gate or relation check would ever catch it -- only
         * the 3.1% would go missing. */
        const char *ev = getenv("PIPE_TEST_NO_RSCAN_SKIP");
        cached = (ev && atol(ev) > 0) ? 1 : 0;
    }
    return cached;
}

/* PIPE_TEST_RK_NB_MAX: force row 76's rank-scan-ahead bound back to a smaller
 * value so a gate can run the preranked path against the path it replaces on
 * one binary. Unset (the only setting a run ever uses) means d_bsum's real
 * capacity.
 *
 * ONLY A POSITIVE VALUE OVERRIDES. atol("") and atol("anything") are both 0,
 * so accepting 0 would let a variable that is exported-but-empty or typo'd --
 * left over from a gate script or a wrapper -- set the cap to 0, switch row 76
 * and skip_sync off, and silently give back the 4% on 1-slab plans at
 * xmax >= 2^29 with nothing printed. Resolved once; the environment cannot
 * change mid-run. */
static uint32_t pipe_test_rk_nb_max(uint32_t cap)
{
    static uint32_t forced = 0u;
    static int looked = 0;
    if (!looked) {
        looked = 1;
        const char *ev = getenv("PIPE_TEST_RK_NB_MAX");
        if (ev) { const long v = atol(ev); if (v > 0) forced = (uint32_t)v; }
    }
    return (forced > 0u && forced < cap) ? forced : cap;
}

/* Row 53 sparse side-0 apply kernels and their dense overflow fallback.
 * All instances share the same helper-dispatch pattern as pipe_apply_kern so
 * MaxDynamicSharedMemorySize registration stays in sync with launches. */
template <bool SLABBED>
static auto pipe_apply_ovf_kern(int tail)
{
    return tail ? k_apply_ovf_dense<SLABBED, true>
                : k_apply_ovf_dense<SLABBED, false>;
}

template <bool SLABBED>
static auto pipe_apply_sparse_kern(int nrows, int tail, int log_nhalf = 0)
{
    /* Only LOG_NHALF 0 and 1 are INSTANTIATED. Raising SPARSE_APPLY_LOGI_MAX
     * past 17 makes SPARSE_APPLY_LOG_NHALF return 2+, which would fall through
     * to the UNCHUNKED instance below and run wpr = 8192 against s_gate's fixed
     * 2048 words -- out-of-bounds shared-memory writes and wrong relations with
     * no compile or runtime error. Fail the build instead. */
    static_assert(SPARSE_APPLY_LOGI_MAX - SPARSE_APPLY_LOGI_FULLROW <= 1,
                  "add chunk cases to pipe_apply_sparse_kern before raising "
                  "SPARSE_APPLY_LOGI_MAX");
    if (log_nhalf == 1)   /* logI 17: 1-row only, half-row chunks */
        return tail ? k_apply_sparse<1, 9728, SLABBED, true, 1>
                    : k_apply_sparse<1, 9728, SLABBED, false, 1>;
    return (nrows == 2)
        ? (tail ? k_apply_sparse<2, 3328, SLABBED, true>
                : k_apply_sparse<2, 3328, SLABBED, false>)
        : (tail ? k_apply_sparse<1, 9728, SLABBED, true>
                : k_apply_sparse<1, 9728, SLABBED, false>);
}

/* --sym: where this slab's algebraic sieve is kept for the rest of the orbit.
 * surv is the slab's slice of the whole-grid survivor bitmap; walk is its
 * side-1 walk cursors, which the FOLLOWER's trial division needs because the
 * resieve replays them and only a fill advances them.  Both are taken on the
 * sieve stream, inside the window that produced them, so no host wait and no
 * later launch can come between. */
template <bool COMPACT>
struct sym_snap_t {
    uint32_t *surv;
    /* UPSTREAM HAD uint64_t HERE, and we briefly had the templated walk_t.
     * Both are wrong, for opposite reasons. A fixed uint64_t* advances 8 bytes
     * per entry where a COMPACT consumer reads 4, handing a follower cursors
     * from the wrong half of the buffer. The templated width is correct but
     * wasteful: at !COMPACT it doubles the largest --sym allocation to store
     * values that cannot exceed 2^31 (plattice.cuh's encoding contract), which
     * is what switched --slab-fill-ahead off at 16 slabs. So the SNAPSHOT is
     * always 32-bit, narrowed by k_sym_walk_pack, and its reader is
     * instantiated on that width -- see k_sym_walk_pack's comment for why that
     * is exact. The cursors the FILL advances (pside_t::walk_*) stay walk_t. */
    uint32_t *walk;
};

template <bool SLABBED, bool COMPACT>
static int pipe_side_sieve_issue(const fb_t *fb, const bench_cfg_t *cfg,
                                 int side, uint32_t xmax, uint32_t j_base,
                                 const pbkt_t *bk, int fblocks, int fthreads,
                                 pside_t<COMPACT> *S, const uint32_t *gate_bits = NULL,
                                 uint32_t *gate_fold = NULL,
                                 const pipe_part_t *part = NULL,
                                 int sp_auto_mode = 1,
                                 uint32_t *gate_coarse = NULL,
                                 const sym_snap_t<COMPACT> *snap = NULL)
{
    const int log_region = cfg->log_region;
    const uint32_t nregion = xmax >> log_region;
    const uint32_t nbitword = xmax >> 5;
    const int athr = cfg->apply_threads ? cfg->apply_threads : 512;
    const cudaStream_t st = bk->stream;
    const int do_fill = !part || part->part == PIPE_PART_FILL;
    const int do_apply = !part || part->part == PIPE_PART_APPLY;
    /* the layout at this slab, whose rows are pos_row's: global under
     * SLABBED only */
    const bklay_t lay = bklay_at(bk->lay, SLABBED ? j_base : 0u);
    /* Single decision shared by fill and apply so the bucket layout can never
     * disagree between them: interleaved uint2 (use_u2) is legal only on a
     * slabbed side-0 fill with an unbounded index and no row tier, where the
     * walk runs in k_fill_s0_dyn or k_fill_atomic (both have a uint2 form;
     * k_fill_atomic's since finding 179 section 8). */
    const int use_s0_dyn = SLABBED && side == 0 && gate_bits != NULL &&
                           bk->s0_grid != 0 && bk->s0_next != NULL &&
                           (!bk->index || bk->icap == UINT32_MAX);
    const int use_u2 = (side == 0 && bk->u2 != 0);
    int rc = -1;

    if (use_u2 && (!SLABBED || !bk->index || bk->icap != UINT32_MAX ||
                   S->nrow_fill != 0 || !do_fill)) {
        fprintf(stderr, "  internal error: side-0 u2 layout requires a slabbed"
                " fill with unbounded index and no row tier\n");
        return -1;
    }

#define SLAB_CK(x) do { if (CUDA_CHECKED(x)) goto done; } while (0)
    if (part && part->after) SLAB_CK(cudaStreamWaitEvent(st, part->after, 0));
    if (!do_fill) {
        SLAB_CK(cudaEventRecord(S->ev[1], st));
        SLAB_CK(cudaEventRecord(S->ev[2], st));
        goto apply;
    }
    /* Preserve the pre-slab timing boundary: fill includes clearing the bucket
     * cursors/overflow counter, just as pipe_side_perq did. */
    wd_phase(side ? "slab.fill.side1" : "slab.fill.side0");
    /* k_fill_atomic reads S->plat and S->walk_cur, which k_transform wrote on
     * the stream pipe_side_prepare_q was given: the LEGACY DEFAULT STREAM,
     * except under --q-pipeline, where it is this same sieve stream. With the
     * concurrent arm's blocking side streams that ordering is implicit and
     * free -- and it is also ambient: compiling with `--default-stream
     * per-thread`, or ever creating those with cudaStreamNonBlocking, removes
     * it silently and lets fill race the transform for uninitialised
     * plattices. The failure would be wrong log sums in the CONCURRENT arm
     * only, which the serial-vs-concurrent identity gate is the one test that
     * could catch and the serial gates could not. Wait on the transform's own
     * end event instead, so the dependency is stated rather than inherited.
     * Costs nothing on stream 0, or on the stream the transform ran on. */
    if (st) SLAB_CK(cudaStreamWaitEvent(st, S->ev[4], 0));
    SLAB_CK(cudaEventRecord(part ? part->t0 : S->ev[1], st));
    SLAB_CK(cudaMemsetAsync(bk->cursor, 0, (size_t)nregion * 4, st));
    SLAB_CK(cudaMemsetAsync(bk->overflow, 0, 4, st));
    if (bk->index) SLAB_CK(cudaMemsetAsync(bk->index_ovf, 0, 4, st));
    {
        /* --fill-gate: gate_bits is the OTHER side's survivor bitmap for this
         * slab, already complete (the serial arm joins it first). The fold
         * runs inside the fill window so the gate's cost is billed to fill. */
        const uint32_t *gate = gate_bits;
        const int gshift = gate_bits ? cfg->fill_gate_shift : 0;
        if (gate_bits && gshift) {
            /* rounded up: a bitmap tail shorter than 2^gshift words still
             * gets a gate word, which k_gate_fold fills from what exists */
            const uint32_t nbw = xmax >> 5;
            const uint32_t ngword = (nbw + (1u << gshift) - 1) >> gshift;
            k_gate_fold<<<(ngword + 255) / 256, 256, 0, st>>>(gate_bits, gate_fold,
                                                             gshift, ngword, nbw);
            gate = gate_fold;
        }
        /* --fill-gate-coarse (PR #13 a63ed082): the gate folded once more,
         * 2^D gate bits to a coarse bit, probed first by fill_gate_drops.
         * Folded from `gate`, which is already gate_fold when gshift > 0, so
         * one expression covers both. The fold is inside the fill window, so
         * its cost is billed to fill like the fine fold's. */
        const uint32_t *cgate = NULL;
        int cshift = 0;
        if (gate_bits && gate_coarse && cfg->fill_gate_coarse > 0) {
            const int d = cfg->fill_gate_coarse;
            const uint32_t nbw = xmax >> 5;
            const uint32_t nfw = (nbw + (1u << gshift) - 1) >> gshift;
            const uint32_t ncw = (nfw + (1u << d) - 1) >> d;
            k_gate_fold<<<(ncw + 255) / 256, 256, 0, st>>>(gate, gate_coarse, d, ncw, nfw);
            cgate = gate_coarse;
            cshift = gshift + d;
        }
        const uint32_t nrow = S->nrow_fill;
        const int skip57 = pipe_fill_skip57<SLABBED>(cfg);
        const uint32_t rows = xmax >> cfg->logI;
        const uint32_t nband = pipe_row_bands(cfg, rows);
        if (pipe_fill_one_launch<SLABBED>(cfg, nrow, fb->n)) {
            const fill_merge_grid_t g = pipe_fill_merge_grid(cfg, nrow, nband, fblocks, fthreads);
            auto *const merged = bk->index ? k_fill_merged<true, COMPACT> : k_fill_merged<false, COMPACT>;
            /* --fill-passes on a one-slab plan: row bands, one launch each, so
             * only a band's append frontier is open in L2. Banding here is for
             * the UNGATED side only, and it needs walk_pass, which
             * pipe_side_init allocates iff this same rule asked for it.
             *
             * The reason is provenance, NOT that a gated fill's frontier is
             * small: the slabbed path below deliberately bands the GATED
             * side-0 fill, and that is where the -20.4% was measured, so any
             * claim here that gated frontiers do not matter would contradict
             * it. Upstream's one-slab path excluded gated sides and we have
             * not measured it either way, so the exclusion stands as
             * inherited, not as justified. Worth revisiting on a small-L2
             * card; if it pays, this is a one-condition change. */
            const uint32_t np = (!gate_bits && S->walk_pass && cfg->fill_passes > 1 &&
                                 rows >= (uint32_t)cfg->fill_passes)
                                ? (uint32_t)cfg->fill_passes : 1u;
            if (np > 1 && !S->pass_said) {
                S->pass_said = 1;
                printf("  --fill-passes: side %d one-slab merged fill in %u row"
                       " bands\n", side, np);
                fflush(stdout);
            }
            for (uint32_t p = 0; p < np; p++) {
                const uint32_t r0 = (uint32_t)((uint64_t)rows * p / np);
                const uint32_t r1 = (uint32_t)((uint64_t)rows * (p + 1) / np);
                merged<<<g.rblocks + g.fwalk, g.bt, 0, st>>>(
                    S->primes, S->rowrt, S->logp, S->plat, nrow, fb->n - nrow, nband, r1 - r0,
                    /* likewise: the last band ends at xmax exactly */
                    (p + 1 < np) ? (uint32_t)((uint64_t)r1 << cfg->logI) : xmax,
                    cfg->logI, log_region, bk->cursor, bk->bucket, lay, bk->overflow,
                    cfg->sieve_skip, gate, gshift, bk->index, bk->icap, bk->index_ovf,
                    g.rblocks, g.fwalk, skip57, cgate, cshift,
                    r0, p ? S->walk_pass : NULL, p + 1 < np ? S->walk_pass : NULL);
            }
        } else {
            if (nrow) {
                const uint64_t nthr = (uint64_t)((nrow + 31u) >> 5) * nband * 32u;
                auto *const rows_kern = bk->index ? k_fill_rows<SLABBED, true>
                                                  : k_fill_rows<SLABBED, false>;
                rows_kern<<<(unsigned)((nthr + 255) / 256), 256, 0, st>>>(
                    S->primes, S->rowrt, S->logp, nrow, nband, rows, cfg->logI,
                    log_region, bk->cursor, bk->bucket, lay, bk->overflow,
                    cfg->sieve_skip, j_base, gate, gshift,
                    bk->index, bk->icap, bk->index_ovf, skip57, cgate, cshift);
                /* Only k_resieve_scatter reads the row tier's walk state, and only
                 * when --resieve-rows is off; nothing else needs it. */
                if constexpr (SLABBED) {
                    if (!cfg->resieve_rows)
                        k_rows_walk_next<COMPACT><<<(nrow + 255) / 256, 256, 0, st>>>(
                            S->primes, S->rowrt, nrow, j_base + rows, cfg->logI,
                            S->walk_cur, S->walk_next);
                }
            }
            /* The rest by pointer offset: k_fill_atomic indexes every per-entry
             * array by the same k. On slabbed gated side-0 fills with --fill-s0-dyn
             * and unbounded index, run k_fill_s0_dyn (1-wave confined dynamic grid
             * that leaves 512 threads + 24K regs + 100 KB SMEM/SM for concurrent
             * stream-0 TD, with optional interleaved uint2 output). */
            if (fb->n > nrow) {
                if constexpr (SLABBED) {
                    if (use_s0_dyn) {
                        SLAB_CK(cudaMemsetAsync(bk->s0_next, 0, 4, st));
                        if (use_u2) {
                            k_fill_s0_dyn<true, true, COMPACT><<<bk->s0_grid, FILL_S0_THREADS, 0, st>>>(
                                S->plat + nrow, S->logp + nrow, fb->n - nrow, xmax, cfg->logI,
                                log_region, bk->cursor, bk->bucket, (uint2 *)bk->index, lay,
                                bk->overflow, S->walk_cur + nrow, S->walk_next + nrow,
                                cfg->sieve_skip, j_base, gate, gshift, NULL, nrow,
                                skip57, bk->s0_next, cgate, cshift);
                        } else {
                            auto *const s0_kern = bk->index ? k_fill_s0_dyn<true, false, COMPACT>
                                                            : k_fill_s0_dyn<false, false, COMPACT>;
                            s0_kern<<<bk->s0_grid, FILL_S0_THREADS, 0, st>>>(
                                S->plat + nrow, S->logp + nrow, fb->n - nrow, xmax, cfg->logI,
                                log_region, bk->cursor, bk->bucket, NULL, lay,
                                bk->overflow, S->walk_cur + nrow, S->walk_next + nrow,
                                cfg->sieve_skip, j_base, gate, gshift, bk->index, nrow,
                                skip57, bk->s0_next, cgate, cshift);
                        }
                    } else if (use_u2) {
                        /* --no-fill-s0-dyn with --fill-u2: the card's grid
                         * and one 8-byte store per hit (finding 179 section 8).
                         * THIS is the branch an sm_86 card takes at logI 16 --
                         * row 71 (88467db) turns fill_s0_dyn off there -- so
                         * --fill-passes has to band it, not only the plain
                         * k_fill_atomic below. Banding just the other branch
                         * would measure ~0% on the one card the rule exists
                         * for and read as "row 83 already took it". */
                        /* --fill-passes P (PR #13 a63ed082): the slab's
                         * regions in P consecutive bands, one launch each, so
                         * only a band's append frontier is open in L2 at a
                         * time. Pass p resumes the walk where p-1 left it --
                         * in walk_next, ABSOLUTE, which is why walk_cur and
                         * walk_next alias here and why fill_walk_thread may
                         * not mark them __restrict. The last band subtracts
                         * xmax and so stores exactly the continuation a single
                         * pass would. */
                        const uint32_t np = (cfg->fill_passes > 1 &&
                                             nregion >= (uint32_t)cfg->fill_passes)
                                            ? (uint32_t)cfg->fill_passes : 1u;
                        if (np > 1 && !S->pass_said) {
                            S->pass_said = 1;
                            printf("  --fill-passes: side %d fill in %u region"
                                   " bands per slab\n", side, np);
                            fflush(stdout);
                        }
                        for (uint32_t p = 0; p < np; p++) {
                            /* The last band ends at xmax EXACTLY. xmax need
                             * not be a whole number of regions (this file
                             * tests that invariant twice), and a last band
                             * stopping at the region boundary below xmax
                             * would drop every record above it. */
                            const uint32_t xend = (p + 1 == np) ? xmax
                                : (uint32_t)(((uint64_t)nregion * (p + 1) / np) << log_region);
                            k_fill_atomic<4, true, true, true, COMPACT><<<fblocks, fthreads, 0, st>>>(
                                S->plat + nrow, S->logp + nrow, fb->n - nrow, xend, cfg->logI,
                                log_region, bk->cursor, bk->bucket, lay, bk->overflow,
                                (p ? S->walk_next : S->walk_cur) + nrow, S->walk_next + nrow,
                                cfg->sieve_skip, j_base, gate, gshift,
                                NULL, bk->icap, nrow, bk->index_ovf, skip57,
                                (uint2 *)bk->index, cgate, cshift,
                                p + 1 == np ? xmax : 0u);
                        }
                    } else {
                        auto *const fill_kern = bk->index ? k_fill_atomic<4, true, true, false, COMPACT>
                                                          : k_fill_atomic<4, true, false, false, COMPACT>;
                        /* --fill-passes P (PR #13 a63ed082): the slab's
                         * regions in P consecutive bands, one launch each, so
                         * only a band's append frontier is open in L2 at a
                         * time. Pass p resumes the walk where p-1 left it --
                         * in walk_next, ABSOLUTE, which is why walk_cur and
                         * walk_next alias here and why fill_walk_thread may
                         * not mark them __restrict. The last band subtracts
                         * xmax and so stores exactly the continuation a single
                         * pass would. */
                        const uint32_t np = (cfg->fill_passes > 1 &&
                                             nregion >= (uint32_t)cfg->fill_passes)
                                            ? (uint32_t)cfg->fill_passes : 1u;
                        if (np > 1 && !S->pass_said) {
                            S->pass_said = 1;
                            printf("  --fill-passes: side %d fill in %u region"
                                   " bands per slab\n", side, np);
                            fflush(stdout);
                        }
                        for (uint32_t p = 0; p < np; p++) {
                            /* The last band ends at xmax EXACTLY. xmax need
                             * not be a whole number of regions (this file
                             * tests that invariant twice), and a last band
                             * stopping at the region boundary below xmax
                             * would drop every record above it. */
                            const uint32_t xend = (p + 1 == np) ? xmax
                                : (uint32_t)(((uint64_t)nregion * (p + 1) / np) << log_region);
                            fill_kern<<<fblocks, fthreads, 0, st>>>(
                                S->plat + nrow, S->logp + nrow, fb->n - nrow, xend, cfg->logI,
                                log_region, bk->cursor, bk->bucket, lay, bk->overflow,
                                (p ? S->walk_next : S->walk_cur) + nrow, S->walk_next + nrow,
                                cfg->sieve_skip, j_base, gate, gshift,
                                bk->index, bk->icap, nrow, bk->index_ovf, skip57, nullptr,
                                cgate, cshift, p + 1 == np ? xmax : 0u);
                        }
                    }
                } else {
                    auto *const fill_kern = bk->index ? k_fill_atomic<4, false, true, false, COMPACT>
                                                      : k_fill_atomic<4, false, false, false, COMPACT>;
                    fill_kern<<<fblocks, fthreads, 0, st>>>(
                        S->plat + nrow, S->logp + nrow, fb->n - nrow, xmax, cfg->logI,
                        log_region, bk->cursor, bk->bucket, lay, bk->overflow,
                        NULL, NULL,
                        cfg->sieve_skip, j_base, gate, gshift,
                        bk->index, bk->icap, nrow, bk->index_ovf, skip57, nullptr,
                        /* An unslabbed k_fill_atomic has no walk continuation
                         * to resume from, so it is never banded; UINT32_MAX is
                         * the "one pass over the whole range" sentinel. */
                        cgate, cshift, UINT32_MAX);
                }
            }
        }
    }
    /* --sym: the cursors this slab STARTED from, which is what the follower's
     * resieve replays.  The fill reads walk_cur and writes walk_next, so the
     * copy races nothing -- two readers -- and it has to be queued here
     * rather than after the join, because pside_rotate_walk turns the buffers
     * at the next issue point and the q-pipeline's issue point is inside this
     * slab. */
    if (SLABBED && snap && snap->walk) {
        /* The snapshot is 4 B/entry whatever walk_t is, so at COMPACT this is
         * still a straight copy and at !COMPACT it has to narrow. Do NOT
         * "simplify" the memcpy arm into the kernel: it is the common case on
         * every job at or below 2^31 and a memcpy is cheaper than a launch. */
        /* if constexpr, NOT a runtime if on a compile-time constant: at
         * !COMPACT the memcpy arm is a 4 B-stride read of an 8 B-stride
         * buffer -- every slab's slice overrunning into the next, the last
         * walking off the end -- and only constant folding keeps it
         * unreachable. Discarding the arm makes that unreachable BY
         * CONSTRUCTION rather than by luck, so editing the condition (say to
         * add a pack opt-out) cannot resurrect it. */
        if constexpr (sizeof(typename pl_traits<COMPACT>::walk_t) ==
                      sizeof(uint32_t))
            SLAB_CK(cudaMemcpyAsync(snap->walk, S->walk_cur,
                                    (size_t)fb->n * sizeof(*snap->walk),
                                    cudaMemcpyDeviceToDevice, st));
        else if (fb->n) {
            /* fb->n == 0 has to be skipped, not clamped: (0 + 255) / 256 is 0
             * and the clamp only caps the top end, so the launch would fail
             * with an invalid configuration where the 0-byte cudaMemcpyAsync
             * it replaces is a harmless no-op.
             *
             * The grid is the CALLER'S, not a wave of its own. When this runs
             * from slab_fill_ahead the stream is st_sfa at the greatest
             * priority and the fill beside it is deliberately confined to
             * sfa_blocks ("wider ones would undo the confinement"); a
             * 65535 x 256 pack would take the whole card for the duration of
             * ~21M entries of traffic and undo precisely that. k_sym_walk_pack
             * is a grid-stride loop, so it is correct at any grid and simply
             * inherits whatever confinement the caller is under. */
            k_sym_walk_pack<COMPACT><<<fblocks, fthreads, 0, st>>>(
                snap->walk, S->walk_cur, fb->n);
            SLAB_CK(cudaGetLastError());
        }
    }
    if (!do_apply) {
        SLAB_CK(cudaEventRecord(part->t1, st));
        rc = 0;
        goto done;
    }
    SLAB_CK(cudaEventRecord(S->ev[2], st));
apply:
    SLAB_CK(cudaMemsetAsync(S->d_nsurv, 0, 4, st));
    /* Only when k_apply's scan will not overwrite every word itself. Its store
     * path writes each word of the regions it covers, and the regions cover
     * the slab whenever xmax is a whole number of them (always under
     * --pipeline, where the region lies in one row). The condition is
     * apply_scan_stores, the kernel's own, so it cannot rot out of sync with
     * the kernel -- which was the reason this clear used to stay
     * unconditional. 512 MiB of writes per q at I16/J32768 (4 slabs x 2
     * sides). */
    if (!apply_scan_stores<PIPE_CELLBITS>(cfg->logI, log_region, (uint32_t)athr)
        || ((uint64_t)nregion << log_region) != xmax)
        SLAB_CK(cudaMemsetAsync(S->survbits, 0, (size_t)nbitword * 4, st));
    wd_phase(side ? "slab.apply.side1" : "slab.apply.side0");
    {   /* The instance with the two-step tail only when this q has one: at
         * logI <= 15 it never does, and that instance's thread tier is the
         * one-step loop alone (sieve_small, SSTAIL; finding 111). The choice
         * is ss_needs_tail, never a geometry test: the one-step instance on a
         * table with a tail would give silently wrong residues, and traps.
         * Its own scope, so the SLAB_CK gotos above do not jump past it.
         * --norm-gate: side 0's instance reads the unfolded bitmap, one bit
         * a position, complete by the same stream order as the fill's gate;
         * every other launch is the ungated instance (NGATE, finding 141).
         * Both choices go through pipe_apply_kern. */
        const uint32_t *const ngate = cfg->norm_gate ? gate_bits : NULL;
        const int tail = ss_needs_tail(S->nsplit, S->nsmall);
        const uint32_t rows = xmax >> cfg->logI;
        const int can_sparse = (side == 0 && ngate != NULL && cfg->sparse_apply &&
                                S->d_novf && S->d_ovf_rows &&
                                PIPE_CELLBITS == 16 && athr == 512 &&
                                cfg->logI >= SPARSE_APPLY_LOGI_MIN &&
                                cfg->logI <= SPARSE_APPLY_LOGI_MAX &&
                                log_region >= SPARSE_APPLY_REGION_MIN &&
                                /* A chunk is logI - LOG_NHALF wide, so a region
                                 * must fit the CHUNK: at logI 17 --region 17
                                 * would shift rpr by -1 in both Phase 3 and
                                 * k_apply_ovf_dense, making it 0, adding no
                                 * bucket logs at all and losing nearly every
                                 * survivor silently. Today only k_apply_smem's
                                 * size blocks that shape, which is not a stated
                                 * invariant -- this is. */
                                log_region <= cfg->logI
                                    - SPARSE_APPLY_LOG_NHALF(cfg->logI) &&
                                ((uint64_t)nregion << log_region) == xmax &&
                                apply_scan_stores<PIPE_CELLBITS>(cfg->logI, log_region,
                                                                 (uint32_t)athr));
        int sp_mode = 0; /* 0 = dense k_apply, 1 = 1-row sparse, 2 = 2-row sparse */
        if (can_sparse) {
            if (cfg->sparse_apply_rows == 1) {
                sp_mode = 1;
            } else if (cfg->sparse_apply_rows == 2) {
                /* Above logI 16 only 1-row exists (see bench.h). bench_main
                 * REFUSES that combination up front rather than letting it land
                 * here, so this stays a plain even/odd choice and the banner
                 * cannot claim 2 rows while 1 runs. */
                sp_mode = ((rows & 1u) == 0u) ? 2 : 1;
            } else {
                /* Auto per-slab selection from sp_auto_hist_choose (row 75):
                 * 2-row when s1_mean <= 750 and rows is even; otherwise 1-row
                 * unless this slab's 1-row overflow fraction exceeded
                 * SPARSE_APPLY_AUTO_OVF (dense, with periodic / density-drop
                 * re-probing). Guard odd rows defensively for 2-row. */
                sp_mode = (sp_auto_mode == 2 && (rows & 1u) != 0u) ? 1 : sp_auto_mode;
            }
            /* No 2-row above logI 16: that instance needs 56544 B of static
             * shared memory against ptxas's 49152 cap, so it does not exist.
             * Chunked rows hold ~2x the survivors of a logI-16 row anyway, so
             * the auto rule's s1_mean <= 750 would rarely pick it here. */
            if (sp_mode == 2 && cfg->logI > SPARSE_APPLY_LOGI_FULLROW) sp_mode = 1;
        }
        S->last_sp_mode = (side == 0 && cfg->sparse_apply) ? sp_mode : -1;
        const uint32_t *const app_bkt = use_u2
            ? (const uint32_t *)bk->index : (const uint32_t *)bk->bucket;
        const int rec_shift = use_u2 ? 1 : 0;
        if (S->ss_phase && (side != 1 || ngate != NULL || sp_mode != 0)) {
            fprintf(stderr, "  internal error: Q32 phase small-sieve table reached"
                    " non-dense side-1 launch (side=%d ngate=%d sp_mode=%d)\n",
                    side, ngate != NULL, sp_mode);
            rc = -1;
            goto done;
        }
        if (sp_mode) {
            const uint32_t nrows = (uint32_t)sp_mode;
            SLAB_CK(cudaMemsetAsync(S->d_novf, 0, 4, st));
            const int sp_lnh = SPARSE_APPLY_LOG_NHALF(cfg->logI);
            auto *const sp_kern = pipe_apply_sparse_kern<SLABBED>(sp_mode, tail,
                                                                  sp_lnh);
            sp_kern<<<(rows / nrows) << sp_lnh, 512, 0, st>>>(
                app_bkt, bk->cursor, lay, cfg->logI, log_region,
                S->N, S->CINIT, S->CINIT - S->BOUND,
                S->d_nsurv,
                S->sp, S->srt, S->sg, S->slp, S->smag, S->spk,
                S->nsmall, S->nblk, S->nwrp, S->nsplit,
                S->survbits, cfg->not_both_even, cfg->sieve_skip,
                j_base, ngate, S->d_novf, S->d_ovf_rows, rec_shift);
            /* 1024, MEASURED, not a guess -- do not "fix" this to one
             * resident wave. It is a grid-stride loop, so the grid is a pure
             * scheduling choice, and a wave (144 on a 48-SM RTX 5070) is
             * already full occupancy; but the regions cost wildly different
             * amounts, so what matters is having spare blocks for the
             * distributor to rebalance with, not just filling the machine
             * once. Swept on 2026-12-30 with PIPE_TEST_OVF_GRID, 5 reps,
             * quiet card, vs 1024: snfs301 (37.6% of rows overflow, the only
             * job where this kernel does real work) 144 = +3.75%, 2048
             * = -0.29%, 4096 = -0.33%, 8192 = -0.26%; AS1560 (empty exit,
             * like every GNFS job) 144 = +0.32%, 2048 = +0.64%, 4096
             * = +1.29%. So 1024 is at the optimum of both curves: fewer
             * blocks cost snfs301 badly, more cost the empty case. The
             * ~35 us/q of placing 1024 blocks that immediately exit is real
             * but is the smaller effect, and shrinking the grid does NOT
             * shorten the wait BEFORE the kernel starts -- the distributor
             * places by per-block footprint (512 threads, 33 KB SMEM), so
             * block 0 waits the same either way. Removing that wait needs the
             * launch skipped, not resized. */
            const uint32_t ovf_cap = pipe_test_ovf_grid();
            const uint32_t ovf_grid = (nregion < ovf_cap) ? nregion : ovf_cap;
            auto *const ovf_kern = pipe_apply_ovf_kern<SLABBED>(tail);
            ovf_kern<<<ovf_grid, 512, S->apply_smem, st>>>(
                S->d_novf, S->d_ovf_rows, nrows,
                app_bkt, bk->cursor, lay, cfg->logI, log_region,
                S->N, S->CINIT, S->CINIT - S->BOUND, S->tconst,
                S->d_nsurv,
                S->sp, S->srt, S->sg, S->slp, S->smag, S->spk,
                S->nsmall, S->nblk, S->nwrp, S->nsplit, S->nfold, S->ntab,
                S->survbits, cfg->not_both_even, cfg->sieve_skip,
                j_base, ngate, rec_shift, sp_lnh);
        } else {
            const int use_interp = (side == 1 && ngate == NULL &&
                                    cfg->norm_mode == NORM_INTERP &&
                                    norm_interp_shape_ok(cfg->logI, log_region,
                                                         (uint32_t)athr));
            auto *const apply_kern = pipe_apply_kern<SLABBED>(ngate != NULL, tail,
                                                              use_interp,
                                                              S->ss_phase);
            apply_kern<<<nregion, athr, S->apply_smem, st>>>(
                app_bkt, bk->cursor, lay, cfg->logI, log_region,
                S->N, S->CINIT, S->CINIT - S->BOUND,
                S->tconst, NULL, S->d_nsurv, NULL, 0xFFFFFFFFu,
                S->sp, S->srt, S->sg, S->slp, S->smag, S->spk,
                S->nsmall, S->nblk, S->nwrp, S->nsplit, S->nfold, S->ntab,
                0xFFFFFFFFu, NULL, S->survbits, cfg->not_both_even, cfg->sieve_skip,
                j_base, ngate, rec_shift);
        }
    }
    SLAB_CK(cudaEventRecord(S->ev[3], st));
    /* --sym: the survivor bitmap this slab just produced, kept for the rest
     * of the orbit.  Behind the apply on its own stream, so it sees the
     * finished bitmap and precedes anything that would overwrite it -- the
     * next q's apply under --q-pipeline, or the next slab's. */
    if (snap && snap->surv)
        SLAB_CK(cudaMemcpyAsync(snap->surv, S->survbits, (size_t)nbitword * 4,
                                cudaMemcpyDeviceToDevice, st));
    /* The join's counts, queued behind apply on the same stream: the
     * join then waits once (ev[5]) and reads host memory. */
    SLAB_CK(cudaMemcpyAsync(&S->h_rb->nsurv, S->d_nsurv, 4,
                            cudaMemcpyDeviceToHost, st));
    SLAB_CK(cudaMemcpyAsync(&S->h_rb->overflow, bk->overflow, 4,
                            cudaMemcpyDeviceToHost, st));
    if (S->last_sp_mode > 0)
        SLAB_CK(cudaMemcpyAsync(&S->h_rb->sp_ovf, S->d_novf, 4,
                                cudaMemcpyDeviceToHost, st));
    SLAB_CK(cudaEventRecord(S->ev[5], st));
    rc = 0;
done:
#undef SLAB_CK
    return rc;
}

/* Await a slab issued above and classify it. Returns 0 = usable, 1 = SOFT
 * (skip this slab, the band lives), -1 = a real device/API failure.
 *
 * The two counts arrive in S->h_rb by async copies queued behind apply on
 * this side's stream, so one wait on ev[5] (after ev[3], so ev[1..3] are
 * complete for the timings) delivers them. They used to be two synchronous
 * cudaMemcpy calls after the ev[3] wait: four round trips per q at 35-70 us
 * each under WSL2, on the critical path (finding 113). That also removes a
 * whole-device barrier: a synchronous copy on the legacy stream waited for
 * every blocking stream, so join(1) used to wait for side 0 as well. Now each
 * join waits for its own side only; the callers join both sides before using
 * either, which is all they relied on. */
/* TEST-ONLY (0 everywhere else): every Nth side-1 join of the process
 * reports a one-record bucket overflow, so the slab-skip path runs on a real
 * job at slabs of its choosing. No natural lever reaches it (degradecheck.sh
 * says why). The count is in join order, which every arm of one binary shares,
 * so arms of a test build compare against each other: under --slab-fill-ahead
 * the skipped slab's apply has the next slab's fill beside it, still in
 * flight. Set through DEFS, so a build that sets it is marked a pricing build
 * and can be compared on --candidates only. */
#ifndef PIPE_TEST_OVF_EVERY
#define PIPE_TEST_OVF_EVERY 0
#endif
#if PIPE_TEST_OVF_EVERY
static unsigned long long g_test_ovf_joins = 0;
#endif

template <bool COMPACT>
static int pipe_side_sieve_join(int side, pside_t<COMPACT> *S,
                                float *t_fill, float *t_apply,
                                int concurrent_join)
{
    int rc = -1;
#define SLAB_CK(x) do { if (CUDA_CHECKED(x)) goto done; } while (0)
    /* Under --fill-concurrent all four fill/apply phases above are async
     * ISSUES that flash past in microseconds, and the run then parks here for
     * the duration of BOTH sides' work -- so naming this side would tell an
     * operator (and --watchdog-kill) that side 1 is stuck when it may well be
     * side 0's k_apply. Name what is actually being awaited. */
    wd_phase(concurrent_join ? "slab.sync.both"
                             : (side ? "slab.sync.side1" : "slab.sync.side0"));
    SLAB_CK(cudaEventSynchronize(S->ev[5]));
    SLAB_CK(cudaGetLastError());
    *t_fill  = time_kernel(S->ev[1], S->ev[2]);
    *t_apply = time_kernel(S->ev[2], S->ev[3]);
    S->nsurv = S->h_rb->nsurv;
    {
#if PIPE_TEST_OVF_EVERY
        const uint32_t hov = S->h_rb->overflow ? S->h_rb->overflow
            : (side == 1 && ++g_test_ovf_joins % (PIPE_TEST_OVF_EVERY) == 0) ? 1u : 0u;
#else
        const uint32_t hov = S->h_rb->overflow;
#endif
        if (hov) {
            /* SOFT failure: rc = 1, not -1. Dropped bucket records can only
             * LOWER a position's log sum, so an overflow costs survivors it
             * never invents -- and every relation that does come out is still
             * verified downstream. The caller therefore skips this slab and
             * keeps the band alive, rather than failing a whole BOINC task
             * over a shortfall that was 1 record in the field report that
             * prompted this. Hard SLAB_CK failures above still return -1.
             *
             * Rate-limited: under BOINC stderr is uploaded, and a band that
             * overflows on many q would otherwise ship thousands of identical
             * lines. The end-of-band summary carries the true total. */
            /* The budget is ONE PER PROCESS, which is why the counter is at
             * file scope (line ~352) and not a static local here. It was
             * originally file scope because this code lived in a template and
             * a static local in a template is per-instantiation -- 8 per
             * SLABBED specialisation, 16 in a binary carrying both. That
             * reason is gone now that the overflow branch sits in a
             * non-template function; the budget being process-wide is not.
             * Do not "simplify" it back to a static local. */
            if (g_warned_bucket_ovf < 8)
                runlog_warn("  side %d: bucket array OVERFLOWED by %u records"
                            " -- slab skipped%s", side, hov,
                            ++g_warned_bucket_ovf == 8
                                ? " (further overflows summarised"
                                  " at end of band)" : "");
            else
                g_warned_bucket_ovf++;
            S->last_sp_mode = -1;
            S->joined_sp_mode = -1;
            S->joined_sp_ovf = 0u;
            rc = 1;
            goto done;
        }
    }
    S->joined_sp_mode = (side == 0) ? S->last_sp_mode : -1;
    S->joined_sp_ovf  = (side == 0 && S->last_sp_mode > 0) ? S->h_rb->sp_ovf : 0u;
    if (side == 0 && S->last_sp_mode >= 0) {
        S->sp_slabs[S->last_sp_mode]++;
        if (S->last_sp_mode > 0) S->sp_ovf_blocks += S->h_rb->sp_ovf;
        S->last_sp_mode = -1;
    }
    rc = 0;

done:
#undef SLAB_CK
    return rc;
}

/* ======================= the production TD path ========================== *
 *
 * run_td_stage is the MEASUREMENT harness. Calling it per special-q, per side,
 * is what made the pipeline's post-sieve cost 222 ms/q: it runs the rank scan,
 * the emission, the resieve and the classification three times each for a
 * best-of-three, plus two diagnostic variants of k_td that exist only to
 * separate the congruence test from the divisions it triggers, plus a dense
 * recording pass over every survivor -- and it rebuilds the rank scan and the
 * emission for the SECOND side even though both are functions of the shared
 * two-sided bitmap alone.
 *
 * This is the same arithmetic with the harness taken out. Four things change:
 *
 *   1. Rank scan, emission and the resieve summary run ONCE per q, not once
 *      per side. They read the two-sided bitmap; neither side owns them.
 *   2. Every buffer is allocated once for the whole band, not once per q.
 *      Only a survivor count larger than anything seen so far reallocates.
 *   3. The two sides' acceptances are intersected ON DEVICE, and the recording
 *      pass runs over that compacted list. Recording is the only pass that
 *      writes 64 words per thread; over ~240,000 survivors that is a 61 MB
 *      matrix per side, and over the ~1,900 joint candidates it is 486 KB.
 *   4. The reconstruction gate is an explicitly separate phase on the first q,
 *      excluded from the band timing rather than hidden inside it.
 *
 * What does NOT change is the arithmetic: same kernels, same production
 * settings (resieve unroll 4, 1 summary bit per 64 positions). The output of
 * this path is diffed byte-for-byte against the harness path, which is the
 * only reason a restructure this large is safe to make.
 */

/* Large primes kept per survivor, as run_td_stage. Overrun is DETECTED, not
 * silently dropped: k_resieve_scatter counts the records it could not place
 * into d_ovf, and k_td/k_td_leader raise TDF_LIST_TRUNCATED when they read a
 * count past K -- at CONSUMPTION, not at scatter -- after which the slab is
 * skipped. So a value that is too small costs yield and never emits a partial
 * record. Passed to every kernel as a runtime `uint32_t K`, and no fixed-size
 * array is sized by it, but it is NOT free above: see the Makefile's PIPE_K
 * for why the accepted range stops at 32 rather than at TD_FMAX's 64.
 *
 * OVERRIDABLE FROM THE BUILD, via its own Makefile variable rather than DEFS,
 * for the reason spelled out for CF_LMAX there: a non-empty DEFS marks a
 * pricing build and bench refuses to emit relations from one.
 * degradecheck.sh needs both -- a small PIPE_K so every slab truncates,
 * and --relations to assert the degraded stop still keeps its .part. */
#ifndef PIPE_K
#define PIPE_K 16
#endif

/* Bucket capacity as a percentage of the estimate's: test builds only (see
 * its use in run_pipeline_impl). */
#ifndef PIPE_CAP_PCT
#define PIPE_CAP_PCT 100
#endif

/* TEST-ONLY (0 everywhere else): every growth of the --resieve-scan pair
 * list fails, to drive the branch that turns the scan off mid-band. No real
 * job reaches it: the list starts at PIPE_RS_PAIRS_INIT, ~5x the largest
 * slab measured. Set through DEFS, so a build that sets it is marked a
 * pricing build. */
#ifndef PIPE_RS_TEST_GROW_FAIL
#define PIPE_RS_TEST_GROW_FAIL 0
#endif

/* Test builds only: the candidate list's first allocation holds this many
 * instead of 8,192 plus slack (13,312), so the first slab with more takes
 * the grow-and-scatter-again branch in pipe_td_perq -- under --q-pipeline,
 * with the record pass queued ahead (finding 135), the branch that drains
 * and joins it first, which then says so on stderr (qhcheck.sh). No real
 * job reaches that branch: 13,312 candidates in one slab. Set through DEFS,
 * so a build that sets it is marked a pricing build. */
#ifndef PIPE_TD_TEST_CCAP
#define PIPE_TD_TEST_CCAP 0
#endif

/* TD's per-slab counters, as ONE device allocation (pipe_td_t.d_ctr) so
 * the host reads them with one copy. Order is the copy's layout; the
 * 64-bit word is 8-byte aligned in both the device block and the pinned
 * mirror (pipe_td_t.h_rb). */
typedef struct {
    uint32_t flags, nacc;
    unsigned long long ovf;
    /* the record pass's count when it is queued ahead of this block's copy
     * (k_scatter_sel's spec, finding 135); the host reads it only to check
     * it against its own decision */
    uint32_t spec;
} td_ctr_t;

/* k_resieve_scatter's coarse filter (td.cuh), measured 2026-10-16 with
 * relations byte-identical throughout and re-swept 2026-12-27 (row 70) after
 * rows 63 (dynamic warp work-stealing + lazy primes[k]), 68 (fused d_sum and
 * 2 blk/SM --q-pipeline cap) and 73 (compact 8-byte walks). At 2^28 positions
 * per slab (c183 I15 J8192, c183 --slab-j 8192, nfs --slab-j 4096) the coarse
 * kernel now beats plain k_resieve_scatter both pipelined (-4.0% to -8.8%,
 * 4/4) and single-queued (-3.6%, resieve -15.1%); below 2^28 (2^25..2^27)
 * single-queued still loses (+1.8% to +8.0%), so PIPE_RS_COARSE_MIN sits at
 * 2^28. Shared memory: at most PIPE_RS_COARSE words (32 KB; 16 KB at 2^28),
 * one bit per summary word (2048 positions) up to 2^29-position slabs and
 * coarser beyond. 512 threads keep 48 warps per SM at three such blocks; 256
 * left 24 and gave back two thirds of the gain. */
/* --resieve-scan: the pair list's first capacity (it grows on demand) and
 * k_record_scan's block. Measured pairs per slab: ~75K at NFS@Home I16,
 * ~210K at c183 I15 (finding 118). */
#define PIPE_RS_PAIRS_INIT  (1u << 20)
#define PIPE_SCAN_THREADS   256
#define PIPE_RS_COARSE      8192u
#define PIPE_RS_COARSE_MIN  (1u << 28)
#define PIPE_RS_THREADS     512
#define PIPE_RS_CHUNK       4u
static_assert(PIPE_RS_THREADS == 512, "k_resieve_scatter_coarse launch_bounds");

/* Words of the coarse filter for nsw summary words at 2^cshift summary words
 * per bit. The one definition behind the filter's sizing, its build
 * (k_build_summary_g with wper = 2^cshift computes the same count) and the
 * resieve's shared-memory size and copy length. */
static inline uint32_t pipe_rs_ncoarse(uint32_t nsw, int cshift)
{
    return (((nsw + (1u << cshift) - 1u) >> cshift) + 31u) / 32u;
}

typedef struct {
    double rank, emit, summary, resieve, td, classify, compact, record;
    double readback, join, hostq, cofac;
} pipe_tm_t;

typedef struct {
    uint32_t nbitword, ngroup, nb, nsumword;
    uint32_t scap, ccap;          /* survivors, joint candidates */
    /* shared by both sides: functions of the two-sided bitmap alone */
    uint32_t *d_cnt, *d_gbase, *d_bsum, *d_sum;
    /* k_resieve_scatter's shared-memory filter (k_build_summary_g over the
     * summary): one bit per 2^rs_cshift summary words, rs_cshift the least
     * that fits PIPE_RS_COARSE words; rs_blocks[SLABBED] is the resident grid
     * at PIPE_RS_THREADS with that much shared memory, 0 when that instance
     * cannot be resident at all (the plain resieve then runs). NULL when no
     * slab reaches PIPE_RS_COARSE_MIN. */
    uint32_t *d_coarse, *d_rs_next;
    int rs_cshift, rs_blocks[2], rs_nsm;
    uint32_t *d_x;  int64_t *d_a, *d_b;
    uint32_t *d_flags;  unsigned long long *d_ovf;
    /* d_flags, d_nacc and d_ovf are views into ONE device block, d_ctr, so
     * the host reads all three with one copy. */
    td_ctr_t *d_ctr;
    /* PINNED readback slot for the per-slab counts the host needs: the
     * survivor total's two parts (phase 1), the counter block (after
     * k_scatter_sel) and the intersection's count. Filled by async copies
     * behind the kernels and read after one wait each, instead of
     * synchronous cudaMemcpy round trips (35-70 us each under WSL2,
     * finding 113). */
    struct {
        uint32_t base, cnt;     /* last group's scan base and count */
        td_ctr_t ctr;           /* flags, accepted count, overflow word */
        uint32_t isect;         /* the intersection's survivor count */
        uint32_t isect_row0;    /* and its dropped row-0 points; d_n[1],
                                 * copied with isect, so keep it next */
        uint32_t rscan[3];      /* --resieve-scan: {pairs, regions skipped
                                 * empty (finding 195), index overflow}.
                                 * ORDERED so the two the scan owns are
                                 * ADJACENT: it clears [0..1] in one memset on
                                 * srs, and [2] -- the FILL's, cleared by
                                 * cudaMemsetAsync(bk->index_ovf, ...) in
                                 * pipe_side_sieve_issue, on the SIEVE stream
                                 * -- is out of that range by construction.
                                 * Keep it last; a clear that reaches it wipes
                                 * a live index-overflow count. */
    } *h_rb;
    /* joint acceptance */
    uint32_t *d_aflag, *d_aoff, *d_absum, *d_sel, *d_nacc, *d_spec;
    /* Row 60: small-prime hit-index buffer (shared across side 1 & side 0);
     * grown on its own tighter slack (smcap = n + n/8 + 1024) rather than
     * scap's 1.5x to keep peak VRAM growth modest (~49 B/slot). */
    uint16_t *d_smhit;
    uint8_t  *d_smcnt;
    uint32_t  smcap;
    /* per side */
    uint32_t  *d_plist[2], *d_pcnt[2];
    bn_t      *d_cof[2];
    uint8_t   *d_cofbits[2], *d_status[2];
    tdpoly_t  *d_poly[2];
    uint32_t  *d_stats;          /* {already-relations, candidates, overflows} */
    /* Both sides' small-prime direct-test tables (tdsmall_t + uint4) are packed
     * 256-B aligned into one contiguous pinned/device buffer per set so each q
     * uploads in a single cudaMemcpyAsync. d_sm[s], h_sm[s], d_sm_fast[s],
     * h_sm_fast[s] (and *_next) are sub-pointers into these allocations. */
    uint8_t   *d_sm_all, *h_sm_all;
    uint8_t   *d_sm_next_all, *h_sm_next_all;
    size_t     sm_all_bytes;
    td_pre_t  *pre_td[2];
    tdsmall_t *d_sm[2], *h_sm[2];
    uint4     *d_sm_fast[2], *h_sm_fast[2];
    uint32_t   nsm[2], nfast[2], nsmcap[2];
    /* --q-pipeline: the next q's small-prime tables, built when that q is
     * prepared (pipe_td_prepare_next) instead of at its loop top, where the
     * card waits on the build (~120 us of C143's q boundary, finding 120).
     * Swapped in by pipe_td_take_next. ev_sm follows their upload on the
     * sieve stream; the next build into the same pinned staging waits on
     * it. sm_next_* name the (q, rho) they were built for. */
    tdsmall_t *d_sm_next[2], *h_sm_next[2];
    uint4     *d_sm_fast_next[2], *h_sm_fast_next[2];
    uint32_t   nsm_next[2], nfast_next[2];
    cudaEvent_t ev_sm;
    int        sm_next_ok;
    uint64_t   sm_next_q, sm_next_rho;
    tdpoly_t   hpoly[2];
    /* compacted candidate records, device then pinned host */
    int64_t  *d_ca, *d_cb, *h_ca, *h_cb;
    bn_t     *d_ccof[2], *h_ccof[2];
    uint8_t  *d_cbits[2], *h_cbits[2];
    uint32_t *d_cfac[2], *h_cfac[2], *d_cfn[2], *h_cfn[2];
    cudaEvent_t ev[16];
    /* The record pass's wait (ev[13]) is owed: pipe_td_perq returned without
     * it so the caller could queue k_cof_enqueue first. pipe_td_record_join
     * pays it. Under --q-pipeline it stays owed into the next slab (finding
     * 135); otherwise only the error exits that end the band leave it owed.
     * rec_swapped: and the tables that pass reads were swapped out to
     * d_sm_next since (pipe_td_take_next), where the next q's are uploaded
     * (pipe_td_prepare_next). */
    int rec_pending, rec_swapped;
    /* Intra-q deferred E[14] join (--q-pipeline --td-ahead --cofactor on
     * slabs 0..nslab-2): pipe_td_perq returns once the speculative record pass
     * and k_cof_enqueue are queued, leaving the E[14] counter-block sync owed
     * until the next slab's TD (or end of the slab loop). Lets the host move
     * immediately to the next slab's sieve join and intersection while this
     * slab's phase 2 runs. e14_n and e14_j_base preserve the slab's inputs in
     * case the rare nacc > ccap growth path must re-scatter and re-record. */
    int      e14_pending;
    uint32_t e14_n, e14_j_base;
} pipe_td_t;
/* The intersection's readback copies d_n's two words into isect and isect_row0
 * with one 8-byte copy, so they must stay adjacent. */
typedef std::remove_pointer<decltype(pipe_td_t::h_rb)>::type pipe_rb_t;
static_assert(offsetof(pipe_rb_t, isect_row0) == offsetof(pipe_rb_t, isect) + 4,
              "one 8-byte copy fills h_rb->isect and h_rb->isect_row0");

static void pipe_td_free(pipe_td_t *C)
{
    cudaFree(C->d_cnt); cudaFree(C->d_gbase); cudaFree(C->d_bsum);
    cudaFree(C->d_sum); cudaFree(C->d_x); cudaFree(C->d_a); cudaFree(C->d_b);
    cudaFree(C->d_coarse); cudaFree(C->d_rs_next);
    cudaFree(C->d_ctr);     /* d_flags, d_nacc, d_ovf point into it */
    cudaFree(C->d_aflag); cudaFree(C->d_aoff); cudaFree(C->d_absum);
    cudaFree(C->d_smhit); cudaFree(C->d_smcnt);
    cudaFree(C->d_sel);
    cudaFree(C->d_ca); cudaFree(C->d_cb);
    if (C->h_ca) cudaFreeHost(C->h_ca);
    if (C->h_cb) cudaFreeHost(C->h_cb);
    if (C->h_rb) cudaFreeHost(C->h_rb);
    cudaFree(C->d_stats);
    cudaFree(C->d_sm_all); cudaFree(C->d_sm_next_all);
    if (C->h_sm_all) cudaFreeHost(C->h_sm_all);
    if (C->h_sm_next_all) cudaFreeHost(C->h_sm_next_all);
    for (int s = 0; s < 2; s++) {
        free(C->pre_td[s]);
        cudaFree(C->d_plist[s]); cudaFree(C->d_pcnt[s]);
        cudaFree(C->d_cof[s]); cudaFree(C->d_cofbits[s]); cudaFree(C->d_status[s]);
        cudaFree(C->d_poly[s]);
        cudaFree(C->d_ccof[s]); cudaFree(C->d_cbits[s]);
        cudaFree(C->d_cfac[s]); cudaFree(C->d_cfn[s]);
        if (C->h_ccof[s]) cudaFreeHost(C->h_ccof[s]);
        if (C->h_cbits[s]) cudaFreeHost(C->h_cbits[s]);
        if (C->h_cfac[s]) cudaFreeHost(C->h_cfac[s]);
        if (C->h_cfn[s])  cudaFreeHost(C->h_cfn[s]);
    }
    for (int k = 0; k < 16; k++) if (C->ev[k]) cudaEventDestroy(C->ev[k]);
    if (C->ev_sm) cudaEventDestroy(C->ev_sm);
    memset(C, 0, sizeof(*C));
}

/* Survivor-sized buffers. Grown, never shrunk: a band's first q pays for its
 * own count plus half, and in practice nothing after it reallocates. */
static int pipe_td_grow(pipe_td_t *C, uint32_t n)
{
    if (n > C->smcap) {
        const uint32_t smcap = n + n / 8u + 1024u;
        cudaFree(C->d_smhit); cudaFree(C->d_smcnt);
        C->d_smhit = NULL; C->d_smcnt = NULL;
        CK(cudaMalloc(&C->d_smhit, (size_t)smcap * TD_SMHIT_K * sizeof(uint16_t)));
        CK(cudaMalloc(&C->d_smcnt, (size_t)smcap));
        C->smcap = smcap;
    }
    if (n <= C->scap) return 0;
    const uint32_t cap = n + n / 2 + 1024;
    const uint32_t nab = (cap + TD_SCAN_BLK - 1) / TD_SCAN_BLK;
    cudaFree(C->d_x); cudaFree(C->d_a); cudaFree(C->d_b);
    cudaFree(C->d_aflag); cudaFree(C->d_aoff); cudaFree(C->d_absum);
    C->d_x = NULL; C->d_a = NULL; C->d_b = NULL;
    C->d_aflag = C->d_aoff = C->d_absum = NULL;
    CK(cudaMalloc(&C->d_x, (size_t)cap * 4));
    CK(cudaMalloc(&C->d_a, (size_t)cap * 8));
    CK(cudaMalloc(&C->d_b, (size_t)cap * 8));
    CK(cudaMalloc(&C->d_aflag, (size_t)cap * 4));
    CK(cudaMalloc(&C->d_aoff, (size_t)cap * 4));
    CK(cudaMalloc(&C->d_absum, (size_t)nab * 4));
    for (int s = 0; s < 2; s++) {
        cudaFree(C->d_plist[s]); cudaFree(C->d_pcnt[s]); cudaFree(C->d_cof[s]);
        cudaFree(C->d_cofbits[s]); cudaFree(C->d_status[s]);
        C->d_plist[s] = C->d_pcnt[s] = NULL; C->d_cof[s] = NULL;
        C->d_cofbits[s] = C->d_status[s] = NULL;
        CK(cudaMalloc(&C->d_plist[s], (size_t)cap * PIPE_K * 4));
        CK(cudaMalloc(&C->d_pcnt[s], (size_t)cap * 4));
        CK(cudaMalloc(&C->d_cof[s], (size_t)cap * sizeof(bn_t)));
        CK(cudaMalloc(&C->d_cofbits[s], (size_t)cap));
        CK(cudaMalloc(&C->d_status[s], (size_t)cap));
    }
    C->scap = cap;
    return 0;
}

/* Candidate-sized buffers, device and pinned host. */
static int pipe_td_grow_cand(pipe_td_t *C, uint32_t n)
{
    uint32_t cap;
    if (n <= C->ccap) return 0;
    cap = PIPE_TD_TEST_CCAP && !C->ccap ? (uint32_t)PIPE_TD_TEST_CCAP
                                        : n + n / 2 + 1024;
    cudaFree(C->d_sel); cudaFree(C->d_ca); cudaFree(C->d_cb);
    C->d_sel = NULL; C->d_ca = C->d_cb = NULL;
    if (C->h_ca) cudaFreeHost(C->h_ca);
    if (C->h_cb) cudaFreeHost(C->h_cb);
    C->h_ca = C->h_cb = NULL;
    CK(cudaMalloc(&C->d_sel, (size_t)cap * 4));
    CK(cudaMalloc(&C->d_ca, (size_t)cap * 8));
    CK(cudaMalloc(&C->d_cb, (size_t)cap * 8));
    CK(cudaHostAlloc((void **)&C->h_ca, (size_t)cap * 8, cudaHostAllocDefault));
    CK(cudaHostAlloc((void **)&C->h_cb, (size_t)cap * 8, cudaHostAllocDefault));
    for (int s = 0; s < 2; s++) {
        cudaFree(C->d_ccof[s]); cudaFree(C->d_cbits[s]);
        cudaFree(C->d_cfac[s]); cudaFree(C->d_cfn[s]);
        C->d_ccof[s] = NULL; C->d_cbits[s] = NULL;
        C->d_cfac[s] = C->d_cfn[s] = NULL;
        if (C->h_ccof[s])  cudaFreeHost(C->h_ccof[s]);
        if (C->h_cbits[s]) cudaFreeHost(C->h_cbits[s]);
        if (C->h_cfac[s])  cudaFreeHost(C->h_cfac[s]);
        if (C->h_cfn[s])   cudaFreeHost(C->h_cfn[s]);
        C->h_ccof[s] = NULL; C->h_cbits[s] = NULL;
        C->h_cfac[s] = C->h_cfn[s] = NULL;
        CK(cudaMalloc(&C->d_ccof[s], (size_t)cap * sizeof(bn_t)));
        CK(cudaMalloc(&C->d_cbits[s], (size_t)cap));
        CK(cudaMalloc(&C->d_cfac[s], (size_t)cap * TD_FMAX * 4));
        CK(cudaMalloc(&C->d_cfn[s], (size_t)cap * 4));
        CK(cudaHostAlloc((void **)&C->h_ccof[s], (size_t)cap * sizeof(bn_t),
                         cudaHostAllocDefault));
        CK(cudaHostAlloc((void **)&C->h_cbits[s], (size_t)cap, cudaHostAllocDefault));
        CK(cudaHostAlloc((void **)&C->h_cfac[s], (size_t)cap * TD_FMAX * 4,
                         cudaHostAllocDefault));
        CK(cudaHostAlloc((void **)&C->h_cfn[s], (size_t)cap * 4, cudaHostAllocDefault));
    }
    C->ccap = cap;
    return 0;
}

/* q-independent setup: the exact polynomials, the rank tables sized by the
 * bitmap, and the pinned staging for the per-q small-prime table. */
static int pipe_td_init(pipe_td_t *C, const fb_t *fbs1, const fb_t *fbs0,
                        const poly_t *POLY, uint32_t nbitword, int logI)
{
    const fb_t *fbs[2];
    memset(C, 0, sizeof(*C));
    fbs[0] = fbs0; fbs[1] = fbs1;
    if (nbitword % TD_GROUP_W) {
        fprintf(stderr, "  pipeline: %u bitmap words is not a multiple of %d\n",
                nbitword, TD_GROUP_W);
        return -1;
    }
    C->nbitword = nbitword;
    C->ngroup = nbitword / TD_GROUP_W;
    C->nb = (C->ngroup + TD_SCAN_BLK - 1) / TD_SCAN_BLK;
    C->nsumword = ((nbitword / 2) + 31) / 32;
    for (int k = 0; k < 16; k++) CK(cudaEventCreate(&C->ev[k]));
    CK(cudaEventCreateWithFlags(&C->ev_sm, cudaEventDisableTiming));
    CK(cudaHostAlloc((void **)&C->h_rb, sizeof(*C->h_rb), cudaHostAllocDefault));
    CK(cudaMalloc(&C->d_cnt, (size_t)C->ngroup * 4));
    CK(cudaMalloc(&C->d_gbase, (size_t)C->ngroup * 4));
    CK(cudaMalloc(&C->d_bsum, (size_t)C->nb * 4));
    CK(cudaMalloc(&C->d_sum, (size_t)C->nsumword * 4));
    if ((uint64_t)nbitword * 32u >= PIPE_RS_COARSE_MIN) {
        int dev = 0, nsm = 0, nbk = 0;
        while (pipe_rs_ncoarse(C->nsumword, C->rs_cshift) > PIPE_RS_COARSE)
            C->rs_cshift++;
        const size_t coarse_smem = (size_t)pipe_rs_ncoarse(C->nsumword, C->rs_cshift) * 4;
        CK(cudaMalloc(&C->d_coarse, (size_t)PIPE_RS_COARSE * 4));
        CK(cudaMalloc(&C->d_rs_next, 4));
        CK(cudaGetDevice(&dev));
        CK(cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, dev));
        C->rs_nsm = nsm;
        /* TWO parameters are pinned here, not one: <4, false> fixes
         * SLABBED (queried both ways below) but also COMPACT, which defaults
         * to false -- so these measure the WIDE kernel, and the COMPACT=true
         * instantiation that every job at or below 2^31 launches has never
         * been occupancy-queried either. --sym's follower adds a third
         * variant, WALKP=uint32_t at !COMPACT.
         *
         * What rides on it is PERFORMANCE, not correctness: the kernel takes
         * work from the d_rs_next chunk queue (atomicAdd), so an over- or
         * under-sized grid still resieves every chunk exactly once -- it just
         * does it with the wrong number of resident blocks. All three variants
         * compile to 40 registers / 0 spills under __launch_bounds__(512, 3),
         * checked with -Xptxas -v on sm_120 AND sm_75 (the extremes of the
         * shipped fat binary), so today the one measurement fits all of them.
         *
         * sm_75 NOTE: 512 x 3 = 1536 threads/SM exceeds Turing's 1024, so
         * ptxas drops the minimum-blocks half of the bound there -- "Value of
         * threads per SM ... is out of range. .minnctapersm will be ignored",
         * one warning per kernel that carries it, and the fat build is the
         * only place you see them. It costs nothing measured: registers still
         * land on exactly 40 with 0 spills, and the grid comes from a RUNTIME
         * occupancy query against the real device either way. Do not "fix" the
         * warning by lowering the bound to fit Turing -- that would constrain
         * every later arch to Turing's occupancy to silence a diagnostic that
         * changes no generated code. If a future change makes any of them diverge in
         * registers, this resident-wave grid is MIS-SIZED for that one and the
         * occupancy wants querying per instantiation. */
        CK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nbk,
               k_resieve_scatter_coarse<4, false>, PIPE_RS_THREADS, coarse_smem));
        C->rs_blocks[0] = nbk > 0 ? nsm * nbk : 0;
        CK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nbk,
               k_resieve_scatter_coarse<4, true>, PIPE_RS_THREADS, coarse_smem));
        C->rs_blocks[1] = nbk > 0 ? nsm * nbk : 0;
    }
    CK(cudaMalloc(&C->d_ctr, sizeof(td_ctr_t)));
    C->d_flags = &C->d_ctr->flags;
    C->d_nacc  = &C->d_ctr->nacc;
    C->d_ovf   = &C->d_ctr->ovf;
    C->d_spec  = &C->d_ctr->spec;
    CK(cudaMalloc(&C->d_stats, 12));
    CK(cudaMemset(C->d_stats, 0, 12));      /* accumulates over the whole band */
    auto align256 = [](size_t x) -> size_t { return (x + 255u) & ~(size_t)255u; };
    size_t off_sm[2] = {0, 0}, off_fast[2] = {0, 0}, tot = 0;
    for (int s = 0; s < 2; s++) {
        if (td_build_poly(&C->hpoly[s], POLY, s)) {
            fprintf(stderr, "  pipeline: could not parse side %d coefficients\n", s);
            return -1;
        }
        CK(cudaMalloc(&C->d_poly[s], sizeof(tdpoly_t)));
        CK(cudaMemcpy(C->d_poly[s], &C->hpoly[s], sizeof(tdpoly_t),
                      cudaMemcpyHostToDevice));
        C->nsmcap[s] = (fbs[s] && fbs[s]->n) ? fbs[s]->n : 0;
        if (C->nsmcap[s]) {
            off_sm[s] = tot;
            tot += align256((size_t)C->nsmcap[s] * sizeof(tdsmall_t));
            off_fast[s] = tot;
            tot += align256((size_t)C->nsmcap[s] * sizeof(uint4));
            C->pre_td[s] = td_pre_build(fbs[s], logI);
            if (!C->pre_td[s]) {
                fprintf(stderr, "  pipeline: out of memory for TD precompute side %d\n", s);
                return -1;
            }
        }
    }
    C->sm_all_bytes = tot;
    if (tot) {
        /* two sets: the next q's are built while this q's are in use */
        CK(cudaHostAlloc((void **)&C->h_sm_all, tot, cudaHostAllocDefault));
        memset(C->h_sm_all, 0, tot);
        CK(cudaMalloc(&C->d_sm_all, tot));
        CK(cudaHostAlloc((void **)&C->h_sm_next_all, tot, cudaHostAllocDefault));
        memset(C->h_sm_next_all, 0, tot);
        CK(cudaMalloc(&C->d_sm_next_all, tot));
        for (int s = 0; s < 2; s++) {
            if (!C->nsmcap[s]) continue;
            C->h_sm[s]           = (tdsmall_t *)(C->h_sm_all + off_sm[s]);
            C->d_sm[s]           = (tdsmall_t *)(C->d_sm_all + off_sm[s]);
            C->h_sm_fast[s]      = (uint4 *)(C->h_sm_all + off_fast[s]);
            C->d_sm_fast[s]      = (uint4 *)(C->d_sm_all + off_fast[s]);
            C->h_sm_next[s]      = (tdsmall_t *)(C->h_sm_next_all + off_sm[s]);
            C->d_sm_next[s]      = (tdsmall_t *)(C->d_sm_next_all + off_sm[s]);
            C->h_sm_fast_next[s] = (uint4 *)(C->h_sm_next_all + off_fast[s]);
            C->d_sm_fast_next[s] = (uint4 *)(C->d_sm_next_all + off_fast[s]);
        }
    }
    return pipe_td_grow_cand(C, 8192);
}

/* Per-q, per-side host work: fill the small-prime direct-test table into the
 * pinned buffer, reusing pipe_side_prepare_q's raw transforms when cached for
 * this (q, rho). Upload is performed once for both sides in pipe_td_prepare_q. */
template <bool COMPACT = false>
static int pipe_td_small(pipe_td_t *C, int side, const fb_t *fbs,
                         const qlat_t *L, int logI, const pside_t<COMPACT> *S = NULL)
{
    if (!C->nsmcap[side]) { C->nsm[side] = 0; C->nfast[side] = 0; return 0; }
    const uint32_t *xm = NULL, *xrt = NULL, *xg = NULL;
    pside_xf_find(S, L, &xm, &xrt, &xg);
    C->nsm[side] = td_fill_small(fbs, L, logI, C->h_sm[side],
                                 C->h_sm_fast[side], &C->nfast[side],
                                 xm, xrt, xg, C->pre_td[side]);
    if (!C->nsm[side]) return -1;
    return 0;
}

/* Build the two direct-test tables once per special-q and upload both in one
 * contiguous async copy. In slabbed mode their congruence constants are then
 * translated between slabs by pipe_td_advance_small(), keeping the
 * billions-of-tests inner loop unchanged. */
template <bool COMPACT = false>
static int pipe_td_prepare_q(pipe_td_t *C, const fb_t *fbs1,
                             const fb_t *fbs0, const qlat_t *L,
                             const bench_cfg_t *cfg, pipe_tm_t *tm,
                             const pside_t<COMPACT> *S1 = NULL, const pside_t<COMPACT> *S0 = NULL)
{
    const double h0 = host_ms();
    if (pipe_td_small(C, 1, fbs1, L, cfg->logI, S1) ||
        pipe_td_small(C, 0, fbs0, L, cfg->logI, S0)) return -1;
    /* Async for the same reason as the upload in pipe_side_prepare_q, and safe
     * on the same grounds: h_sm_all is pinned and the stream drains every q. */
    if (C->sm_all_bytes)
        CK(cudaMemcpyAsync(C->d_sm_all, C->h_sm_all, C->sm_all_bytes,
                           cudaMemcpyHostToDevice, 0));
    tm->hostq += host_ms() - h0;
    return 0;
}

/* --q-pipeline: the same two tables for the q being prepared ahead, into the
 * spare set, uploaded on `st`: the sieve stream, ahead of that q's sieve,
 * whose join (waiting on its sieve's events, later on `st`) comes before its
 * TD reads them; or, when --fill-ahead builds them a q later (next_tables),
 * the legacy stream, ahead of that q's TD kernels on it. The pinned staging
 * is rewritten only once the previous upload from it has run (ev_sm). */
template <bool COMPACT = false>
static int pipe_td_prepare_next(pipe_td_t *C, const fb_t *fbs1,
                                const fb_t *fbs0, const qlat_t *L,
                                const bench_cfg_t *cfg, pipe_tm_t *tm,
                                cudaStream_t st,
                                const pside_t<COMPACT> *S1 = NULL, const pside_t<COMPACT> *S0 = NULL)
{
    const fb_t *fbs[2] = {fbs0, fbs1};
    const pside_t<COMPACT> *Ss[2] = {S0, S1};
    const double h0 = host_ms();
    C->sm_next_ok = 0;
    CK(cudaEventSynchronize(C->ev_sm));
    /* The spare set was the current q's predecessor's, which an owed record
     * pass may still be reading (rec_swapped). On the legacy stream the
     * uploads queue behind it; on the sieve stream they wait for it. */
    if (C->rec_pending && C->rec_swapped && st)
        CK(cudaStreamWaitEvent(st, C->ev[13], 0));
    for (int s = 1; s >= 0; s--) {
        C->nsm_next[s] = 0;
        C->nfast_next[s] = 0;
        if (!C->nsmcap[s]) continue;
        const uint32_t *xm = NULL, *xrt = NULL, *xg = NULL;
        pside_xf_find(Ss[s], L, &xm, &xrt, &xg);
        C->nsm_next[s] = td_fill_small(fbs[s], L, cfg->logI, C->h_sm_next[s],
                                       C->h_sm_fast_next[s], &C->nfast_next[s],
                                       xm, xrt, xg, C->pre_td[s]);
        if (!C->nsm_next[s]) return -1;
    }
    if (C->sm_all_bytes)
        CK(cudaMemcpyAsync(C->d_sm_next_all, C->h_sm_next_all, C->sm_all_bytes,
                           cudaMemcpyHostToDevice, st));
    CK(cudaEventRecord(C->ev_sm, st));
    C->sm_next_ok = 1;
    C->sm_next_q = L->q;
    C->sm_next_rho = L->rho;
    tm->hostq += host_ms() - h0;
    return 0;
}

/* At a q's loop top: 1 if its tables were built ahead and are now the
 * current set, 0 if the caller must build them (pipe_td_prepare_q). Only a
 * q that was ISSUED ahead may take them: its sieve was queued on the sieve
 * stream behind their upload, so its join orders them before its TD. A q
 * prepared and not issued is sieved afresh and builds its own. */
static int pipe_td_take_next(pipe_td_t *C, const qlat_t *L, int issued)
{
    const int take = issued && C->sm_next_ok && C->sm_next_q == L->q &&
                     C->sm_next_rho == L->rho;
    C->sm_next_ok = 0;
    if (!take) return 0;
    C->rec_swapped = C->rec_pending;
    std::swap(C->d_sm_all, C->d_sm_next_all);
    std::swap(C->h_sm_all, C->h_sm_next_all);
    for (int s = 0; s < 2; s++) {
        std::swap(C->d_sm[s], C->d_sm_next[s]);
        std::swap(C->h_sm[s], C->h_sm_next[s]);
        std::swap(C->nsm[s], C->nsm_next[s]);
        std::swap(C->d_sm_fast[s], C->d_sm_fast_next[s]);
        std::swap(C->h_sm_fast[s], C->h_sm_fast_next[s]);
        std::swap(C->nfast[s], C->nfast_next[s]);
    }
    return 1;
}

static int pipe_td_advance_small(pipe_td_t *C, uint32_t delta_j,
                                 int blocks, int threads)
{
    if (!delta_j) return 0;
    for (int s = 0; s < 2; s++) {
        if (!C->nsm[s]) continue;
        k_tdsmall_advance<<<blocks, threads>>>(C->d_sm[s], C->d_sm_fast[s],
                                               C->nsm[s], C->nfast[s], delta_j);
        CK(cudaGetLastError());
    }
    return 0;
}

/* ---- the first-q validation phase -------------------------------------- *
 *
 * Reconstruction: the recorded factors times the residual cofactor must
 * rebuild the exact norm. This runs the DENSE recording pass and checks every
 * candidate on the side, which is what run_td_stage did -- deliberately, so
 * the check keeps its old strength rather than narrowing to the joint set the
 * production path records. It reads back 61 MB per side and rebuilds a 224-bit
 * norm per candidate on the host, so it is a separate phase whose cost is
 * reported on its own and excluded from the band average. */
template <bool SLABBED>
static int pipe_td_verify(pipe_td_t *C, int side, uint32_t n, int logI,
                          uint32_t sq, const bench_cfg_t *cfg,
                          int blocks, int threads, uint32_t j_base,
                          uint32_t *gate_found)
{
    uint32_t *d_fac = NULL, *d_faccnt = NULL;
    uint32_t *hfac = NULL, *hfn = NULL;
    uint8_t *hstat = NULL, *hbits_prod = NULL, *hbits_ref = NULL;
    bn_t *hcof_prod = NULL, *hcof_ref = NULL;
    int64_t *ha = NULL, *hb = NULL;
    uint32_t checked = 0, bad = 0, prod_mismatch = 0, overflowed = 0, maxfac = 0;
    const tdpoly_t *P = &C->hpoly[side];
    int rc = 0;

#define VERIFY_CK(x) do { if (CUDA_CHECKED(x)) { rc = -1; goto out; } } while (0)
    /* Snapshot the production TD output (k_td_scan_* + k_td_norm_and_div)
     * BEFORE k_td<1,1,0> overwrites C->d_cof / C->d_cofbits, so this gate
     * cross-checks every survivor against the independent scalar reference
     * and reconstructs norms from the production cofactors. */
    hcof_prod = (bn_t *)malloc((size_t)n * sizeof(bn_t));
    hbits_prod = (uint8_t *)malloc((size_t)n);
    if (!hcof_prod || !hbits_prod) { rc = -1; goto out; }
    VERIFY_CK(cudaMemcpy(hcof_prod, C->d_cof[side], (size_t)n * sizeof(bn_t),
                         cudaMemcpyDeviceToHost));
    VERIFY_CK(cudaMemcpy(hbits_prod, C->d_cofbits[side], (size_t)n,
                         cudaMemcpyDeviceToHost));

    VERIFY_CK(cudaMalloc(&d_fac, (size_t)n * TD_FMAX * 4));
    VERIFY_CK(cudaMalloc(&d_faccnt, (size_t)n * 4));
    k_td<1, 1, 0, SLABBED><<<blocks, threads>>>(C->d_a, C->d_b, C->d_x, NULL, n, logI,
                                       C->d_poly[side], sq,
                                       C->d_plist[side], C->d_pcnt[side], PIPE_K,
                                       C->d_sm[side], C->nsm[side],
                                       C->d_cof[side], C->d_cofbits[side],
                                       C->d_flags, NULL, d_fac, d_faccnt, TD_FMAX,
                                       j_base);
    if (CUDA_CHECKED(cudaDeviceSynchronize()) ||
        CUDA_CHECKED(cudaGetLastError())) {
        fprintf(stderr, "  verify: recording pass failed\n");
        rc = -1;
        goto out;
    }
    hfac = (uint32_t *)malloc((size_t)n * TD_FMAX * 4);
    hfn = (uint32_t *)malloc((size_t)n * 4);
    hstat = (uint8_t *)malloc((size_t)n);
    hcof_ref = (bn_t *)malloc((size_t)n * sizeof(bn_t));
    hbits_ref = (uint8_t *)malloc((size_t)n);
    ha = (int64_t *)malloc((size_t)n * 8);
    hb = (int64_t *)malloc((size_t)n * 8);
    if (!hfac || !hfn || !hstat || !hcof_ref || !hbits_ref || !ha || !hb) { rc = -1; goto out; }
    VERIFY_CK(cudaMemcpy(hfac, d_fac, (size_t)n * TD_FMAX * 4,
                         cudaMemcpyDeviceToHost));
    VERIFY_CK(cudaMemcpy(hfn, d_faccnt, (size_t)n * 4,
                         cudaMemcpyDeviceToHost));
    VERIFY_CK(cudaMemcpy(hstat, C->d_status[side], (size_t)n,
                         cudaMemcpyDeviceToHost));
    VERIFY_CK(cudaMemcpy(hcof_ref, C->d_cof[side], (size_t)n * sizeof(bn_t),
                         cudaMemcpyDeviceToHost));
    VERIFY_CK(cudaMemcpy(hbits_ref, C->d_cofbits[side], (size_t)n,
                         cudaMemcpyDeviceToHost));
    VERIFY_CK(cudaMemcpy(ha, C->d_a, (size_t)n * 8,
                         cudaMemcpyDeviceToHost));
    VERIFY_CK(cudaMemcpy(hb, C->d_b, (size_t)n * 8,
                         cudaMemcpyDeviceToHost));

    for (uint32_t k = 0; k < n; k++) {
        bns_t acc; bn_t t;
        int64_t a, b; uint64_t ua, ub; int sa, sb;
        if (bn_cmp(&hcof_prod[k], &hcof_ref[k]) != 0 ||
            hbits_prod[k] != hbits_ref[k]) prod_mismatch++;
        if (hstat[k] != COF_ACCEPT && hstat[k] != COF_SPLIT) continue;
        if (hfn[k] > maxfac) maxfac = hfn[k];
        if (hfn[k] > TD_FMAX) { overflowed++; continue; }
        checked++;
        a = ha[k]; b = hb[k];
        ua = (uint64_t)(a < 0 ? -a : a); ub = (uint64_t)(b < 0 ? -b : b);
        sa = (a < 0) ? -1 : 1; sb = (b < 0) ? -1 : 1;
        bns_zero(&acc);
        for (int d = 0; d <= P->deg; d++) {
            int sgn = P->sign[d];
            t = P->c[d];
            if (bn_is_zero(&t)) continue;
            for (int e = 0; e < d; e++) { bn_mul_u64(&t, ua); sgn *= sa; }
            for (int e = 0; e < P->deg - d; e++) { bn_mul_u64(&t, ub); sgn *= sb; }
            bns_addmag(&acc, &t, sgn);
        }
        t = hcof_prod[k];
        for (uint32_t z = 0; z < hfn[k]; z++)
            bn_mul_u64(&t, (uint64_t)hfac[(size_t)k * TD_FMAX + z]);
        if (bn_cmp(&t, &acc.m) != 0) bad++;
    }
    printf("    side %d: factors x cofactor == norm  %u of %u  %s"
           "   (most factors %u of %d)\n",
           side, checked - bad, checked, (bad || prod_mismatch) ? "FAIL" : "PASS",
           maxfac, TD_FMAX);
    if (prod_mismatch) {
        fprintf(stderr, "    side %d: production TD vs reference k_td mismatch"
                " on %u of %u survivors\n", side, prod_mismatch, n);
        rc = -1;
    }
    if (bad) rc = -1;
    if (overflowed) {
        fprintf(stderr, "    side %d: %u candidates had more than %d factors;"
                " raise TD_FMAX\n", side, overflowed, TD_FMAX);
        rc = -1;
    }
    if (cfg->cofgate &&
        td_gate_cofactors_part(cfg->cofgate, n, ha, hb, hcof_prod, side,
                               gate_found) != 0) rc = -1;

out:
    free(hfac); free(hfn); free(hstat);
    free(hcof_prod); free(hbits_prod); free(hcof_ref); free(hbits_ref);
    free(ha); free(hb);
    cudaFree(d_fac); cudaFree(d_faccnt);
#undef VERIFY_CK
    return rc;
}

/* ---- one special-q of trial division, both sides ----------------------- */

/* What trial division reads of a side, and nothing else. Under --q-pipeline
 * the next q's sieve is already rewriting the rest of pside_t -- its norm, its
 * small-sieve tables and staging, its events -- while this q is trial-divided,
 * and only plat and rowrt are doubled to allow it (finding 108). A TD change
 * that needs another per-q field has to add it here, and with it decide
 * whether the pipeline must double that field too. primes and nfb are fixed
 * for the band; walk_cur, read only under slabbing, is the cursor this slab
 * started from, which pside_rotate_walk keeps out of the next slab's way. */
template <bool COMPACT>
struct ptd_side_t {
    const typename pl_traits<COMPACT>::entry_t *plat;
    const uint32_t                             *primes, *rowrt;
    const typename pl_traits<COMPACT>::walk_t  *walk_cur;
    /* --sym: a FOLLOWER's side 1 replays the leader's packed snapshot instead
     * of walk_cur. Kept as a SEPARATE field rather than overwriting walk_cur,
     * which is a different width -- the resieve is instantiated on whichever
     * of the two is set. NULL on every other q and on side 0. */
    const uint32_t                             *walk_sym;
    uint32_t                                    nfb, nrow;
};

template <bool COMPACT>
static inline ptd_side_t<COMPACT> pipe_td_side(const pside_t<COMPACT> *S)
{
    ptd_side_t<COMPACT> v;
    v.plat = S->plat; v.primes = S->primes; v.rowrt = S->rowrt;
    v.walk_cur = S->walk_cur; v.nfb = S->nfb; v.nrow = S->nrow;
    v.walk_sym = NULL;
    return v;
}

/* --resieve-scan: side 0's (position, prime) pairs for one slab, copied out
 * of its bucket records by k_record_scan before the next fill reused them. */
typedef struct {
    const uint32_t *x, *p;
    uint32_t n;
} pipe_rpairs_t;

/* The record pass's wait, when pipe_td_perq left it owed. Under inline
 * cofactorisation nothing on the host reads the candidates, so the caller
 * queues k_cof_enqueue behind the record pass first and waits here after:
 * the card goes straight from one to the other instead of idling through the
 * host's wake-up and two launches (0.7% of C143's wall idle, finding 120).
 * Under --q-pipeline the caller does not wait at all: the next slab's
 * pipe_td_perq pays it first (finding 135).
 * The wait and tm->record are charged where they were, to trial division. */
static int pipe_td_record_join(pipe_td_t *C, pipe_tm_t *tm)
{
    if (!C->rec_pending) return 0;
    C->rec_pending = C->rec_swapped = 0;
    CK(cudaEventSynchronize(C->ev[13])); CK(cudaGetLastError());
    tm->record += time_kernel(C->ev[12], C->ev[13]);
    return 0;
}

/* Phase 2 event elapsed times, shared by pipe_td_perq and pipe_td_e14_join
 * so the two cannot drift. */
static inline void pipe_td_record_phase2_times(const pipe_td_t *C, pipe_tm_t *tm)
{
    const cudaEvent_t *E = C->ev;
    tm->emit     += time_kernel(E[2], E[3]);
    tm->summary  += time_kernel(E[3], E[4]);
    /* E[4]->E[5]: side-0 resieve/pair_scatter; E[5]->E[6]: side-1 resieve
     * (both run before two_free/etd so the next slab's intersect/sieve can
     * overlap both sides' TD/classify). E[6]->E[7]/E[7]->E[8]: side-1 TD +
     * classify; E[8]->E[9]/E[9]->E[10]: side-0 TD + classify. */
    tm->resieve  += time_kernel(E[4], E[5]) + time_kernel(E[5], E[6]);
    tm->td       += time_kernel(E[6], E[7]) + time_kernel(E[8], E[9]);
    tm->classify += time_kernel(E[7], E[8]) + time_kernel(E[9], E[10]);
    tm->compact  += time_kernel(E[10], E[11]);
    tm->rank     += time_kernel(E[0], E[1]);
}

/* Verify that k_scatter_sel's device-gated speculative count matches the
 * host's decision (0 when refused or overflowed, nacc otherwise). */
static inline int pipe_td_spec_disagrees(const pipe_td_t *C, uint32_t want)
{
    if (C->h_rb->ctr.spec == want) return 0;
    fprintf(stderr, "  pipeline: TD's device count %u, the host's %u:"
            " k_scatter_sel's TDF_REFUSE and pipe_td_perq's refusals"
            " have drifted apart\n", C->h_rb->ctr.spec, want);
    return 1;
}

/* Phase 3: record the joint candidates only (ncand candidates, or with dn the
 * device's count of at most ncand). One copy shared by pipe_td_perq and
 * pipe_td_e14_join's rare ccap-growth path. */
template <bool SLABBED>
static int pipe_td_queue_record(pipe_td_t *C, const qlat_t *L,
                                const bench_cfg_t *cfg, uint32_t ncand,
                                const uint32_t *dn, uint32_t j_base,
                                int blocks, int threads, int accumulate_stats)
{
    static_assert(TD_RECORD_THREADS >= 32 && TD_RECORD_THREADS <= 1024 &&
                  (TD_RECORD_THREADS % 32) == 0,
                  "TD_RECORD_THREADS must be a whole number of warps: "
                  "k_td_record_warp maps one warp to one candidate and its "
                  "__ballot_sync assumes a full, converged warp.");
    cudaEvent_t *E = C->ev;
    CK(cudaEventRecord(E[12]));
    k_gather_ab<<<blocks, threads>>>(C->d_a, C->d_b, C->d_sel, ncand,
                                     C->d_ca, C->d_cb, dn);
    /* One warp per candidate, and a grid sized to the candidate count --
     * which is what makes the grid sizing worth doing here and not in
     * `k_td`. There the per-thread cost is the whole `nsm` march and more
     * threads cannot shorten it; here more warps do, right up to one warp
     * per candidate. Beyond that point extra blocks only re-stage the
     * same shared tile out of L2, so the grid is capped at the candidates
     * present -- or with dn at the bound, whose blocks past the count
     * leave before staging anything. On C183 the bound is ~7x the
     * candidates (1,664 blocks for ~240 live). Capping the grid at the
     * resident grid (96 blocks, three passes of the tile loop each) made
     * each record kernel slower (199 -> 216 us) and the run no faster
     * (finding 136). */
    const int rthreads = TD_RECORD_THREADS;
    const int rblocks  = (int)((ncand + (uint32_t)(rthreads / 32) - 1u) /
                               (uint32_t)(rthreads / 32));
    for (int si = 0; si < 2; si++) {
        const int side = si ? 0 : 1;
        if (cfg->td_record_scalar)          /* never with dn (spec) */
            k_td<1, 1, 1, SLABBED><<<blocks, threads>>>(
                C->d_a, C->d_b, C->d_x, C->d_sel, ncand, cfg->logI, C->d_poly[side],
                side == cfg->sq_side ? (uint32_t)L->q : 0u,
                C->d_plist[side], C->d_pcnt[side], PIPE_K,
                C->d_sm[side], C->nsm[side],
                C->d_ccof[side], C->d_cbits[side], C->d_flags, NULL,
                C->d_cfac[side], C->d_cfn[side], TD_FMAX, j_base);
        else
            k_td_record_warp<SLABBED><<<rblocks, rthreads>>>(
                C->d_a, C->d_b, C->d_x, C->d_sel, ncand, cfg->logI, C->d_poly[side],
                side == cfg->sq_side ? (uint32_t)L->q : 0u,
                C->d_plist[side], C->d_pcnt[side], PIPE_K,
                C->d_sm[side], C->nsm[side],
                C->d_sm_fast[side], C->nfast[side],
                C->d_ccof[side], C->d_cbits[side], C->d_flags,
                C->d_cfac[side], C->d_cfn[side], TD_FMAX, j_base, dn);
    }
    CK(cudaEventRecord(E[13]));

    /* Counts the host loop used to produce, computed where the data
     * already is. They ACCUMULATE across the band and are read at flush
     * points, because a blocking 12-byte readback per q costs about as
     * much as the ~618 bytes per candidate this change removes -- a
     * device round trip per q is the thing the rest of this pipeline is
     * built to avoid. Queued behind the record pass, before any wait for
     * it. */
    if (accumulate_stats) {
        k_cand_stats<<<blocks, threads>>>(ncand, C->d_cbits[0], C->d_cbits[1],
                                          C->d_cfn[0], C->d_cfn[1],
                                          cfg->lpb0, cfg->lpb, TD_FMAX,
                                          C->d_stats, dn);
        CK(cudaGetLastError());
    }
    return 0;
}

/* Pay an intra-q deferred E[14] join (left owed by pipe_td_perq on slabs
 * 0..nslab-2 under --q-pipeline --td-ahead --cofactor). Must be called before
 * pipe_td_advance_small advances d_sm and before the next pipe_td_perq
 * overwrites E[0..14] or h_rb->ctr. Returns 0 on success (*nacc_out set,
 * *grew_out == 1 if ccap grew and the caller must enqueue *nacc_out into Q),
 * 1 on TDF_LIST_TRUNCATED soft-skip, -1 on fatal error. */
template <bool SLABBED>
static int pipe_td_e14_join(pipe_td_t *C, const qlat_t *L,
                            const bench_cfg_t *cfg, int blocks, int threads,
                            int accumulate_stats, pipe_tm_t *tm,
                            uint32_t *nacc_out, int *grew_out)
{
    *nacc_out = 0;
    *grew_out = 0;
    if (!C->e14_pending) return 0;
    C->e14_pending = 0;
    CK(cudaEventSynchronize(C->ev[14])); CK(cudaGetLastError());
    pipe_td_record_phase2_times(C, tm);

    const uint32_t hflags = C->h_rb->ctr.flags;
    const unsigned long long hovf = C->h_rb->ctr.ovf;
    if (hflags & TDF_NORM_OVERFLOW) {
        runlog_warn("  ** NORM OVERFLOW: a norm exceeded %d bits during trial"
                    " division, but pipe_side_prepare_q proved this q's bound"
                    " fits. That is a BROKEN INVARIANT, not a job that needs"
                    " tuning: the norm width bound is wrong, or this q reached"
                    " k_td without being screened. Run ./normscan over the"
                    " band and report the (q,rho).", BN_LIMBS * 32);
        return -1;
    }
    if (hflags & TDF_LIST_TRUNCATED) {
        if (g_warned_td_trunc++ < 4)
            runlog_warn("  ** %llu large-prime records past the %u/survivor"
                        " cap -- slab skipped", hovf, PIPE_K);
        return pipe_td_spec_disagrees(C, 0) ? -1 : 1;
    }
    const uint32_t nacc = C->h_rb->ctr.nacc;
    if (nacc > C->ccap) {
        /* Rare growth path: the speculative pass saw spec == 0 and recorded
         * nothing; d_sm is still at e14_j_base because advance_slab deferred
         * pipe_td_advance_small while e14_pending was set. Drain the no-op
         * pass, grow cand buffers, re-scatter and re-record cleanly. */
        if (pipe_td_spec_disagrees(C, 0)) return -1;
        CK(cudaStreamSynchronize(0));
        if (pipe_td_record_join(C, tm)) return -1;
#if PIPE_TD_TEST_CCAP
        fprintf(stderr, "  tb_cc: speculative record pass drained (deferred E14),"
                " list grows past %u\n", C->ccap);
#endif
        if (pipe_td_grow_cand(C, nacc)) return -1;
        k_scatter_sel<<<blocks, threads>>>(C->d_aflag, C->d_aoff, C->e14_n,
                                           C->d_sel, C->ccap, C->d_nacc);
        CK(cudaStreamSynchronize(0)); CK(cudaGetLastError());
        if (pipe_td_queue_record<SLABBED>(C, L, cfg, nacc, NULL, C->e14_j_base,
                                          blocks, threads, accumulate_stats))
            return -1;
        C->rec_pending = 1;
        *nacc_out = nacc;
        *grew_out = 1;
        return 0;
    }
    if (pipe_td_spec_disagrees(C, nacc)) return -1;
    *nacc_out = nacc;
    return 0;
}

/* rp: side 0's pairs from k_record_scan, or NULL to walk side 0's factor base
 * as side 1's always is. two_free, if not NULL, is recorded on the legacy
 * stream behind every reader of d_two, C->d_cnt, C->d_sum, C->d_gbase and rp
 * (after both resieves, and after phase 1's d_cnt readback on empty slabs),
 * because under fuse_prep the next slab's k_intersect_bitmap overwrites d_two,
 * C->d_cnt and C->d_sum, under preranked (row 76) st_rs also overwrites
 * C->d_gbase and C->d_bsum behind eb, and the next record scan overwrites rp
 * (--q-pipeline). busy_wait:
 * host work for the caller, run once phase 2 is queued and before waiting for
 * it, the longest stretch of TD the card has to itself; nonzero fails the slab.
 *
 * spec (--q-pipeline, --td-ahead): queue the record pass before the host
 * reads the counter block, on the device's count, and offer the caller the
 * same for k_cof_enqueue: spec_enqueue(d_count, bound) returns 1 if it
 * queued it, 0 if not, -1 on failure; *spec_out reports which, and is 0
 * whenever the count it was given turned out void (a slab refused, or
 * candidates that outgrew the list).
 *
 * defer_e14: when set and spec_enqueue queued k_cof_enqueue, return right
 * after busy_wait without synchronising E[14] (leaving C->e14_pending = 1 for
 * pipe_td_e14_join). Keeps the host from stalling behind this slab's phase 2
 * when the next slab's sieve is ready to join and intersect on st_sv. */
template <bool SLABBED, bool COMPACT, class Wait, class Spec>
static int pipe_td_perq(pipe_td_t *C, const qlat_t *L, const bench_cfg_t *cfg,
                        const ptd_side_t<COMPACT> *S1, const ptd_side_t<COMPACT> *S0,
                        const uint32_t *d_two, cudaEvent_t two_free, uint32_t xmax,
                        uint32_t j_base, int blocks, int threads, int verify,
                        uint32_t *n_out, uint32_t *nacc_out, pipe_tm_t *tm,
                        double *t_verify, int want_host, int accumulate_stats,
                        uint32_t gate_found[2], const pipe_rpairs_t *rp,
                        Wait &&busy_wait, int spec, Spec &&spec_enqueue,
                        int *spec_out, int defer_e14 = 0, int prep_fused = 0,
                        int preranked = 0)
{
    const ptd_side_t<COMPACT> *S[2];
    const uint32_t lpb[2] = {cfg->lpb0, cfg->lpb};
    const uint32_t mfb[2] = {cfg->mfb0, cfg->mfb};
    const uint32_t lim[2] = {cfg->lim0, cfg->lim};
    cudaEvent_t *E = C->ev;
    uint32_t n = 0, nacc = 0, nab, hflags = 0;
    unsigned long long hovf = 0;
    const uint32_t nbitword = xmax >> 5;
    const uint32_t ngroup = nbitword / TD_GROUP_W;
    const uint32_t nb4 = (ngroup + 1023u) >> 10;

    S[0] = S0; S[1] = S1;
    *spec_out = 0;
    /* not when the host reads the records (want_host), checks them first
     * (verify) or records with the scalar kernel */
    spec = spec && !want_host && !verify && !cfg->td_record_scalar;
    /* The previous slab's record wait, if its caller left it owed: always
     * under --q-pipeline, where the host went on to this slab's intersection
     * instead. Paid before ev[12]/ev[13] are recorded again, or that slab's
     * tm->record would be lost. Its k_cof_enqueue, which reads the candidate
     * arrays, is drained by phase 1's wait below -- or, under skip_sync
     * (row 70, 1-slab --fill-ahead), by the E[14] sync at phase 2's end --
     * always ahead of pipe_td_grow_cand, the one call here that frees them. */
    if (pipe_td_record_join(C, tm)) return -1;

    if (!ngroup || nbitword % TD_GROUP_W) {
        fprintf(stderr,
                "  pipeline: slab area %u has %u bitmap words; trial division"
                " requires a nonzero multiple of %u\n",
                xmax, nbitword, (unsigned)TD_GROUP_W);
        return -1;
    }

    /* ---- phase 1: rank over the two-sided bitmap (shared) ----
     * Under preranked (row 76, 1-slab --fill-ahead), k_scan_pass1..3_v4,
     * E[0..1] and the base/cnt copies already ran on st_rs behind eb and were
     * joined at eisect. On the inline cofactor path (skip_sync below, row 70),
     * the legacy-stream sync is skipped because phase 2 queues strictly behind
     * any prior q's k_cof_enqueue on stream 0, pipe_td_grow drains if it must
     * reallocate, and E[14] drains ahead of pipe_td_grow_cand. */
    if (!preranked) {
        CK(cudaEventRecord(E[0]));
        if (!prep_fused)
            k_group_counts<<<blocks, threads>>>(d_two, ngroup, C->d_cnt);
        k_scan_pass1_v4<<<nb4, TD_SCAN_BLK>>>(C->d_cnt, ngroup, C->d_gbase, C->d_bsum);
        k_scan_pass2<<<1, TD_SCAN2_THREADS>>>(C->d_bsum, nb4);
        k_scan_pass3_v4<<<nb4, TD_SCAN_BLK>>>(C->d_gbase, ngroup, C->d_bsum);
        CK(cudaEventRecord(E[1]));
        /* The survivor total, base + count of the last group (two arrays, so two
         * copies), queued after E[1] so the rank-scan timing excludes them, and
         * one wait on the legacy stream, which is where they and every TD
         * kernel run -- not two synchronous round trips. */
        CK(cudaMemcpyAsync(&C->h_rb->base, C->d_gbase + ngroup - 1, 4,
                           cudaMemcpyDeviceToHost, 0));
        CK(cudaMemcpyAsync(&C->h_rb->cnt, C->d_cnt + ngroup - 1, 4,
                           cudaMemcpyDeviceToHost, 0));
    }
    /* behind phase 1's last reader of d_two/d_cnt (including the cnt readback
     * above); recorded again behind phase 2's resieves if there are survivors */
    if (two_free) CK(cudaEventRecord(two_free));
    /* Under preranked (row 76, 1-slab --fill-ahead), h_rb->{base,cnt} were
     * copied on st_rs and already joined at eisect, and phase 2 queues on the
     * legacy stream strictly behind any prior q's k_cand_stats / k_cof_enqueue.
     * Skipping the unconditional stream sync here avoids a 2-3 ms host freeze
     * when a prior q's k_cof_enqueue is starved behind st_sv's early k_apply;
     * drain only if pipe_td_grow must reallocate device buffers (row 70). */
    const int skip_sync = preranked && !verify && !want_host;
    if (!skip_sync) CK(cudaStreamSynchronize(0));
    CK(cudaGetLastError());
    n = C->h_rb->base + C->h_rb->cnt;
    *n_out = n; *nacc_out = 0;
    /* A slab can legitimately contain no survivors, especially a short tail.
     * Preserve the original q-level invariant after all slabs have run rather
     * than turning an empty individual slab into a failed q. */
    if (!n) return 0;
    if (skip_sync && (n > C->smcap || n > C->scap))
        CK(cudaStreamSynchronize(0));
    if (pipe_td_grow(C, n)) return -1;

    /* ---- phase 2: emit, summary, then both sides ---- */
    CK(cudaMemsetAsync(C->d_flags, 0, 4, 0));
    CK(cudaMemsetAsync(C->d_ovf, 0, 8, 0));
    CK(cudaEventRecord(E[2]));
    if (prep_fused) {
        const uint32_t nsw_e = (nbitword + 63u) >> 6;
        uint32_t eb = (nsw_e + (uint32_t)threads - 1u) / (uint32_t)threads;
        if (eb > (uint32_t)blocks) eb = (uint32_t)blocks;
        if (!eb) eb = 1u;
        k_emit_ranked_sum<SLABBED><<<eb, threads>>>(
            d_two, C->d_sum, C->d_gbase, nbitword, cfg->logI,
            L->a0, L->a1, L->b0, L->b1,
            C->d_x, C->d_a, C->d_b, n, j_base);
    } else {
        k_emit_ranked<SLABBED><<<blocks, threads>>>(d_two, C->d_gbase, nbitword, cfg->logI,
                                           L->a0, L->a1, L->b0, L->b1,
                                           C->d_x, C->d_a, C->d_b, n, j_base);
    }
    CK(cudaEventRecord(E[3]));
    /* 1 summary bit per 2 bitmap words == per 64 positions; already written by
     * k_intersect_bitmap when prep_fused is set. */
    if (!prep_fused)
        k_build_summary_g<<<blocks, threads>>>(d_two, nbitword, 2u, C->d_sum);
    /* the resieve's shared-memory filter, for slabs large enough to gain,
     * when its instance can be resident, and only if a side's FK walk will
     * read it (under --resieve-rows the row tier may cover a whole side;
     * side 0 is not walked at all when rp brings its pairs) */
    const uint32_t nsw = (nbitword + 63u) / 64u;
    const uint32_t ncw = pipe_rs_ncoarse(nsw, C->rs_cshift);
    const uint32_t nr1 = cfg->resieve_rows ? S[1]->nrow : 0;
    const uint32_t nr0 = cfg->resieve_rows ? S[0]->nrow : 0;
    const int coarse = C->d_coarse && xmax >= PIPE_RS_COARSE_MIN
                    && C->rs_blocks[SLABBED ? 1 : 0] > 0
                    && (S[1]->nfb > nr1 || (!rp && S[0]->nfb > nr0));
    if (coarse)   /* the same OR-reduction as the summary, one level up */
        k_build_summary_g<<<(ncw + 255u) / 256u, 256>>>(C->d_sum, nsw,
                                                         1u << C->rs_cshift,
                                                         C->d_coarse);
    CK(cudaEventRecord(E[4]));

    /* Run side-0 resieve (15-40 us k_pair_scatter under --resieve-scan) before
     * side-1 k_resieve_scatter_coarse, then record two_free (etd) immediately
     * before either side's TD/classify (row 68). That prevents k_apply_sparse
     * on st_sv from locking k_pair_scatter out for 1-2 ms and lets the next
     * slab's intersection + sieve overlap both sides' TD/classify cleanly. */
    auto run_resieve_side = [&](int side) -> int {
        CK(cudaMemsetAsync(C->d_pcnt[side], 0, (size_t)n * 4));
        /* --resieve-rows: the --fill-rows tier, banded by row; the FK walk
         * takes the rest by pointer offset, as in the fill. */
        const uint32_t nr = cfg->resieve_rows ? S[side]->nrow : 0;
        /* --resieve-scan: side 0's pairs were already found in its own
         * records (k_record_scan), so only their append is left. */
        const int walk = !(side == 0 && rp);
        if (!walk)
            k_pair_scatter<<<blocks, threads>>>(rp->x, rp->p, rp->n, d_two,
                                                C->d_gbase, C->d_plist[0],
                                                C->d_pcnt[0], PIPE_K, C->d_ovf);
        if (walk && nr) {
            const uint32_t rows = xmax >> cfg->logI;
            const uint32_t nband = pipe_row_bands(cfg, rows);
            const uint64_t nthr = (uint64_t)nr * nband;
            k_resieve_rows<4, SLABBED><<<(unsigned)((nthr + 255) / 256), 256>>>(
                S[side]->primes, S[side]->rowrt, NULL, nr, nband, rows, cfg->logI,
                C->d_sum, d_two, C->d_gbase, C->d_plist[side], C->d_pcnt[side],
                PIPE_K, C->d_ovf, 6, j_base);
        }
        /* --sym: a follower replays the PACKED snapshot (4 B) and everything
         * else replays walk_cur (walk_t). Same kernel, instantiated on the
         * width it is actually handed -- see k_sym_walk_pack. walk_sym is set
         * only under SLABBED, only on side 1, and only for a follower, so the
         * non-sym arms below are bit-for-bit the launches that shipped. */
        const uint32_t *const wsym = SLABBED ? S[side]->walk_sym : NULL;
        if (walk && S[side]->nfb > nr && coarse) {
            CK(cudaMemsetAsync(C->d_rs_next, 0, 4));
            if (wsym)
                k_resieve_scatter_coarse<4, SLABBED, COMPACT, uint32_t>
                    <<<C->rs_blocks[SLABBED ? 1 : 0],
                       PIPE_RS_THREADS, (size_t)ncw * 4>>>(
                    S[side]->plat + nr, S[side]->primes + nr, NULL,
                    S[side]->nfb - nr, xmax, cfg->logI,
                    C->d_sum, d_two, C->d_gbase, C->d_plist[side], C->d_pcnt[side],
                    PIPE_K, C->d_ovf, 6,
                    wsym + nr,
                    C->d_coarse, ncw, C->rs_cshift, C->d_rs_next, PIPE_RS_CHUNK);
            else
                k_resieve_scatter_coarse<4, SLABBED, COMPACT><<<C->rs_blocks[SLABBED ? 1 : 0],
                                                       PIPE_RS_THREADS, (size_t)ncw * 4>>>(
                    S[side]->plat + nr, S[side]->primes + nr, NULL,
                    S[side]->nfb - nr, xmax, cfg->logI,
                    C->d_sum, d_two, C->d_gbase, C->d_plist[side], C->d_pcnt[side],
                    PIPE_K, C->d_ovf, 6,
                    SLABBED ? S[side]->walk_cur + nr : NULL,
                    C->d_coarse, ncw, C->rs_cshift, C->d_rs_next, PIPE_RS_CHUNK);
        } else if (walk && S[side]->nfb > nr) {
            if (wsym)
                k_resieve_scatter<4, SLABBED, COMPACT, uint32_t><<<blocks, threads>>>(
                    S[side]->plat + nr, S[side]->primes + nr, NULL,
                    S[side]->nfb - nr, xmax, cfg->logI,
                    C->d_sum, d_two, C->d_gbase, C->d_plist[side], C->d_pcnt[side],
                    PIPE_K, C->d_ovf, 6,
                    wsym + nr);
            else
                k_resieve_scatter<4, SLABBED, COMPACT><<<blocks, threads>>>(
                    S[side]->plat + nr, S[side]->primes + nr, NULL,
                    S[side]->nfb - nr, xmax, cfg->logI,
                    C->d_sum, d_two, C->d_gbase, C->d_plist[side], C->d_pcnt[side],
                    PIPE_K, C->d_ovf, 6,
                    SLABBED ? S[side]->walk_cur + nr : NULL);
        }
        return 0;
    };
    auto run_td_side = [&](int side) -> int {
        if (C->nsm[side] <= 65535u && C->nfast[side] > 0u) {
            const uint64_t wave_thr = (uint64_t)blocks * (uint64_t)threads;
            const uint32_t nfast = C->nfast[side];
            const uint32_t nslow = C->nsm[side] - nfast;
            const tdsmall_t *sm_slow = C->d_sm[side] + nfast;
            if ((uint64_t)n * 20u >= wave_thr * 23u) {
                /* >= 1.15 waves: 2 survivors/thread amortises LDS.128 & rt*j */
                const uint32_t b2 = (n + 511u) >> 9;
                k_td_scan_2x<SLABBED><<<b2, 256>>>(
                    C->d_x, n, cfg->logI, C->d_sm_fast[side], nfast,
                    sm_slow, nslow, C->d_smhit, C->d_smcnt, j_base);
            } else if ((uint64_t)n * 5u >= wave_thr * 2u) {
                /* 0.40 .. 1.15 waves: 1 survivor/thread avoids 2x wave quant */
                const uint32_t b1 = (n + 255u) >> 8;
                k_td_scan_1x<SLABBED><<<b1, 256>>>(
                    C->d_x, n, cfg->logI, C->d_sm_fast[side], nfast,
                    sm_slow, nslow, C->d_smhit, C->d_smcnt, j_base);
            } else {
                /* < 0.40 waves: 8 lanes per pair of survivors (4 lanes/surv,
                 * register-buffered, shares LDS.128 & rt*j on same_j) */
                const uint64_t pairs = ((uint64_t)n + 1u) >> 1;
                const uint32_t bg = (uint32_t)((pairs * 8u + 255u) >> 8);
                k_td_scan_subwarp_2x<8, SLABBED><<<bg, 256>>>(
                    C->d_x, n, cfg->logI, C->d_sm_fast[side], nfast,
                    sm_slow, nslow, C->d_smhit, C->d_smcnt, j_base);
            }
            const uint32_t bdiv = (n + 255u) >> 8;
            k_td_norm_and_div<SLABBED><<<bdiv, 256>>>(
                C->d_a, C->d_b, C->d_x, n, cfg->logI, C->d_poly[side],
                side == cfg->sq_side ? (uint32_t)L->q : 0u,
                C->d_plist[side], C->d_pcnt[side], PIPE_K,
                C->d_sm[side], C->d_sm_fast[side], nfast, C->nsm[side],
                C->d_smhit, C->d_smcnt,
                C->d_cof[side], C->d_cofbits[side], C->d_flags, j_base);
        } else {
            k_td<1, 0, 0, SLABBED><<<blocks, threads>>>(
                C->d_a, C->d_b, C->d_x, NULL, n, cfg->logI, C->d_poly[side],
                side == cfg->sq_side ? (uint32_t)L->q : 0u,
                C->d_plist[side], C->d_pcnt[side], PIPE_K,
                C->d_sm[side], C->nsm[side],
                C->d_cof[side], C->d_cofbits[side], C->d_flags, NULL, NULL, NULL, 0,
                j_base);
        }
        return 0;
    };
    if (run_resieve_side(0)) return -1;
    CK(cudaEventRecord(E[5]));
    if (run_resieve_side(1)) return -1;
    CK(cudaEventRecord(E[6]));
    /* Both resieves are the last readers of d_two, d_sum, d_gbase and rp:
     * k_td, k_classify, the compaction and the record pass read only TD's own
     * per-survivor buffers. */
    if (two_free) CK(cudaEventRecord(two_free));
    if (run_td_side(1)) return -1;
    CK(cudaEventRecord(E[7]));
    k_classify<<<blocks, threads>>>(C->d_cof[1], C->d_cofbits[1],
                                    C->d_b, n, lpb[1], mfb[1],
                                    (double)lim[1], C->d_status[1]);
    CK(cudaEventRecord(E[8]));
    if (run_td_side(0)) return -1;
    CK(cudaEventRecord(E[9]));
    k_classify<<<blocks, threads>>>(C->d_cof[0], C->d_cofbits[0],
                                    C->d_b, n, lpb[0], mfb[0],
                                    (double)lim[0], C->d_status[0]);
    CK(cudaEventRecord(E[10]));

    /* ---- phase 3 helper: delegates to pipe_td_queue_record ---- */
    auto queue_record = [&](uint32_t ncand, const uint32_t *dn) -> int {
        return pipe_td_queue_record<SLABBED>(C, L, cfg, ncand, dn, j_base,
                                             blocks, threads, accumulate_stats);
    };

    /* ---- joint acceptance, compacted on device ---- */
    nab = (n + 1023u) >> 10;
    k_accept_flags<<<blocks, threads>>>(C->d_status[0], C->d_status[1], n, C->d_aflag);
    k_scan_pass1_v4<<<nab, TD_SCAN_BLK>>>(C->d_aflag, n, C->d_aoff, C->d_absum);
    k_scan_pass2<<<1, TD_SCAN2_THREADS>>>(C->d_absum, nab);
    k_scan_pass3_v4<<<nab, TD_SCAN_BLK>>>(C->d_aoff, n, C->d_absum);
    k_scatter_sel<<<blocks, threads>>>(C->d_aflag, C->d_aoff, n, C->d_sel,
                                       C->ccap, C->d_nacc,
                                       C->d_flags, spec ? C->d_spec : NULL);
    CK(cudaEventRecord(E[11]));
    /* flags, the accepted count and the overflow word: the one counter
     * block, one async copy queued after E[11] (so the compact timing
     * excludes it) and one wait on the legacy stream -- not three
     * synchronous round trips. The count is read before the flags are
     * judged; harmless, and a slab the flags reject never uses it. */
    CK(cudaMemcpyAsync(&C->h_rb->ctr, C->d_ctr, sizeof(td_ctr_t),
                       cudaMemcpyDeviceToHost, 0));
    /* spec: the record pass -- and the caller's k_cof_enqueue, if the queue
     * has room for every candidate the slab could have -- go behind the copy
     * now, on the device's count (k_scatter_sel's spec), and the host waits
     * for the copy alone (E[14]). The card runs them through the host's
     * wake-up and checks below instead of idling there and through the
     * launches after (k_scatter_sel -> k_gather_ab, 1.0-1.2% of c135's and
     * C143's wall, finding 135). That count is the host's decision below,
     * made on device: 0 for a slab the flags skip or fail, or whose
     * candidates outgrew sel, so nothing is recorded, counted or enqueued
     * that the host would not have. The record pass's wait is left owed. */
    const uint32_t nspec = n < C->ccap ? n : C->ccap;
    if (spec) {
        CK(cudaEventRecord(E[14]));
        if (queue_record(nspec, C->d_spec)) return -1;
        C->rec_pending = 1;
        const int r = spec_enqueue((const uint32_t *)C->d_spec, nspec);
        if (r < 0) return -1;
        *spec_out = r;
    }
    if (busy_wait()) return -1;
    if (defer_e14 && spec && *spec_out == 1 && !verify && !want_host &&
        !cfg->cofgate) {
        C->e14_pending = 1;
        C->e14_n = n;
        C->e14_j_base = j_base;
        *nacc_out = 0;
        return 0;
    }
    CK(spec ? cudaEventSynchronize(E[14]) : cudaStreamSynchronize(0));
    CK(cudaGetLastError());
    pipe_td_record_phase2_times(C, tm);

    hflags = C->h_rb->ctr.flags;
    hovf = C->h_rb->ctr.ovf;
    /* spec: what went ahead used k_scatter_sel's count, the decisions below
     * made on device (TDF_REFUSE, sel's capacity). Each way out checks that
     * count against the host's own decision: were a flag refused on one side
     * and not the other, the queue would take a slab the host skipped, or
     * count slots nothing wrote. Never seen; fatal if it is. */
    auto spec_disagrees = [&](uint32_t want) -> int {
        return spec ? pipe_td_spec_disagrees(C, want) : 0;
    };
    /* The TRUNCATED LIST is SOFT (return 1): it says this slab's trial
     * division is untrustworthy, not that the device or the run is broken.
     * Norm overflow, immediately below, is NOT -- see its own note. It is
     * tested here, before the caller emits anything, so skipping the slab
     * means no incomplete or wrong record ever reaches the relation file --
     * the cost is the slab's yield. Under BOINC that is the difference
     * between a task that returns slightly less and a task that returns
     * nothing at all. Rate-limited for the same reason as the bucket
     * overflow: stderr is uploaded.
     *
     * A truncated list usually means a MISCONFIGURED job (PIPE_K too small)
     * rather than a transient, so a run that trips it on every slab now
     * yields almost nothing instead of erroring. The end-of-band counters are
     * what make that visible; do not remove them. */

    /* NORM OVERFLOW IS FATAL, DELIBERATELY, AND WAS BRIEFLY NOT.
     *
     * It is not a condition a well-formed run can reach, so softening it did
     * not buy robustness -- it converted a broken invariant into a silent
     * yield loss. pipe_side_prepare_q already refuses any (q,rho) whose norm
     * bound does not fit: norm_fits_exact tests
     * norm_exact_bound_bits == log2M + log2(deg+1), evaluated per side per q
     * over the FULL J, and PIPE_Q_SKIP passes the q over before it is ever
     * sieved. So by the time k_td runs, the exact norm of every cell in this
     * q has been PROVEN to fit.
     *
     * That proof reaches the intermediates too, which is what actually
     * matters here, because the flag is raised by bn_mul_u64/bns_addmag
     * mid-Horner rather than by the finished norm. Each term is built as c_k,
     * then multiplied by |a| k times and by |b| (deg-k) times, so with
     * |b| >= 1 every partial product divides the finished term and is <= it;
     * and every magnitude partial sum is a sum of at most deg+1 terms each
     * <= M, hence <= (deg+1)*M, which is the bound itself.
     *
     * THE ONE GAP, stated because it is real: |b| == 0 breaks that chain,
     * since the multiply by zero comes last and the intermediate |c_k|*|a|^k
     * is formed first. It is a single known lattice point, (i,j) == (0,1)
     * with a == q (see k_classify's COF_DEGENERATE comment), so at most one
     * survivor per q; its intermediates are smaller than the |c_deg|*q^deg
     * term the bound already covers by a factor of q per degree; and
     * k_classify discards it on B[t] == 0 without reading the norm. Closing
     * the gap formally would mean skipping the norm block for b == 0, which
     * is not worth leaving `cof` undefined for a downstream reader.
     *
     * So if this fires, the bound is wrong -- and a wrong norm bound is
     * exactly what BN_LIMBS and normscan exist to catch. Skipping the slab
     * would hide it. */
    if (hflags & TDF_NORM_OVERFLOW) {
        runlog_warn("  ** NORM OVERFLOW: a norm exceeded %d bits during trial"
                    " division, but pipe_side_prepare_q proved this q's bound"
                    " fits. That is a BROKEN INVARIANT, not a job that needs"
                    " tuning: the norm width bound is wrong, or this q reached"
                    " k_td without being screened. Run ./normscan over the"
                    " band and report the (q,rho).", BN_LIMBS * 32);
        *spec_out = 0;
        return -1;
    }
    if (hflags & TDF_LIST_TRUNCATED) {
        if (g_warned_td_trunc++ < 4)      /* file scope: see bucket overflow */
            runlog_warn("  ** %llu large-prime records past the %u/survivor"
                        " cap -- slab skipped", hovf, PIPE_K);
        /* the pass ahead, if any, recorded and enqueued nothing; it stays
         * owed like any other */
        *spec_out = 0;
        return spec_disagrees(0) ? -1 : 1;
    }
    nacc = C->h_rb->ctr.nacc;
    if (nacc > C->ccap) {           /* the scatter clamped; redo it once, larger */
        /* spec: what went ahead recorded and enqueued nothing (its count was
         * 0) but still holds sel and the candidate arrays; it finishes before
         * they are freed, and the record pass is queued again below */
        if (spec) {
            if (spec_disagrees(0)) return -1;
            CK(cudaStreamSynchronize(0));
            if (pipe_td_record_join(C, tm)) return -1;
            spec = 0; *spec_out = 0;
#if PIPE_TD_TEST_CCAP
            fprintf(stderr, "  tb_cc: speculative record pass drained, list"
                    " grows past %u\n", C->ccap);
#endif
        }
        if (pipe_td_grow_cand(C, nacc)) return -1;
        k_scatter_sel<<<blocks, threads>>>(C->d_aflag, C->d_aoff, n, C->d_sel,
                                           C->ccap, C->d_nacc);
        /* legacy stream: under --q-pipeline the next q sieves on another */
        CK(cudaStreamSynchronize(0)); CK(cudaGetLastError());
    }
    *nacc_out = nacc;

    /* ---- the first q's reconstruction gate, on its own clock ---- */
    if (verify) {
        double v0 = host_ms();
        printf("\n  --- first-q validation (excluded from the band timing) ---\n");
        /* The special-q goes to whichever side carries it, matching the k_td
         * calls that produced d_cof[]. Hardcoding side 1 here survived
         * --sq-side 0 in practice -- td_divide_out is a no-op when q does not
         * divide, and the gate still passed 15,174 of 15,174 -- but the verify
         * pass and the pass it is checking must be given the same q on the
         * same side, or the agreement is luck rather than evidence. */
        if (pipe_td_verify<SLABBED>(C, 1, n, cfg->logI,
                           cfg->sq_side == 1 ? (uint32_t)L->q : 0u,
                           cfg, blocks, threads, j_base,
                           gate_found ? &gate_found[1] : NULL) ||
            pipe_td_verify<SLABBED>(C, 0, n, cfg->logI,
                           cfg->sq_side == 0 ? (uint32_t)L->q : 0u,
                           cfg, blocks, threads, j_base,
                           gate_found ? &gate_found[0] : NULL)) return -1;
        {
            const double vms = host_ms() - v0;
            *t_verify += vms;
            printf("  --- validation took %.1f ms ---\n\n", vms);
        }
    }

    /* ---- phase 3: record the joint candidates only ---- */
    if (spec)                           /* queued above, its wait owed */
        return spec_disagrees(nacc) ? -1 : 0;
    if (!nacc) return 0;
    if (queue_record(nacc, NULL)) return -1;

    /* `want_host` is false under inline cofactorisation with no candidate file:
     * the queue takes everything it needs straight from device memory, so the
     * ~618 bytes per candidate this used to move existed only to be counted
     * (k_cand_stats counts them in place). Nothing here needs the record pass
     * finished either, so its wait is left owed: the caller queues
     * k_cof_enqueue behind it and then pays it (pipe_td_record_join). */
    if (!want_host) { C->rec_pending = 1; return 0; }
    CK(cudaEventSynchronize(E[13])); CK(cudaGetLastError());
    tm->record += time_kernel(E[12], E[13]);

    const double rb0 = host_ms();
    CK(cudaMemcpy(C->h_ca, C->d_ca, (size_t)nacc * 8, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(C->h_cb, C->d_cb, (size_t)nacc * 8, cudaMemcpyDeviceToHost));
    for (int s = 0; s < 2; s++) {
        CK(cudaMemcpy(C->h_ccof[s], C->d_ccof[s], (size_t)nacc * sizeof(bn_t),
                      cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(C->h_cbits[s], C->d_cbits[s], (size_t)nacc,
                      cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(C->h_cfn[s], C->d_cfn[s], (size_t)nacc * 4,
                      cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(C->h_cfac[s], C->d_cfac[s], (size_t)nacc * TD_FMAX * 4,
                      cudaMemcpyDeviceToHost));
    }
    tm->readback += host_ms() - rb0;
    return 0;
}

/* ---- --cof-async: the cofactor queue flushed off the q loop -------------- *
 *
 * Under --cof-async the queue's per-batch device buffers are double-buffered:
 * when the filling set is full it is handed, whole, to a host thread that runs
 * the unchanged cofq_flush on g_cof_stream, and the q loop carries on into the
 * spare set. Flushes stay strictly serialised -- the next one waits for this
 * one -- so relation order, and so the output file, is byte-for-byte what the
 * inline path writes.
 *
 * Only the per-batch DEVICE BUFFERS move between Q and A.spare. The readback/
 * writer buffers (QO), ECM device plans, mixed-width scratch/streams, status
 * histogram d_nst, and every host statistic and steering field belong to the
 * canonical queue Q: the flush works on a shallow copy (F) and cofa_wait
 * copies the updated scalar state back, which is race-free because flushes
 * are strictly serialised. */
static void cofq_swap_buffers(cofq_t *a, cofq_t *b)
{
#define CQ_SW(f) std::swap(a->f, b->f)
    CQ_SW(n);
    CQ_SW(d_c0); CQ_SW(d_c1); CQ_SW(d_st0); CQ_SW(d_st1);
    CQ_SW(d_sm0); CQ_SW(d_sm1); CQ_SW(d_a); CQ_SW(d_b);
    CQ_SW(d_f0); CQ_SW(d_f1); CQ_SW(d_fn0); CQ_SW(d_fn1);
    CQ_SW(d_sp0); CQ_SW(d_sp1); CQ_SW(d_nsp0); CQ_SW(d_nsp1);
    CQ_SW(d_flag); CQ_SW(d_off); CQ_SW(d_bsum); CQ_SW(d_idx); CQ_SW(d_nrel);
    CQ_SW(d_sel); CQ_SW(d_nsel); CQ_SW(d_ovf);
    CQ_SW(d_part[0]); CQ_SW(d_part[1]);
#undef CQ_SW
}

struct cofasync_worker {
    std::thread th;
    std::mutex mu;
    std::condition_variable cv;
    bool has_work = false;
    bool quit = false;
    bool init_done = false;
    int  init_ok = 0;
    cofq_out_t *O = NULL;
    const bench_cfg_t *cfg = NULL;
    int blocks = 0;
    FILE *fr = NULL;
};

typedef struct {
    /* Held here, not in cofac.cuh's thread_local g_cof_stream: the band
     * thread's g_cof_stream must stay 0 so band-thread drains (clean stop,
     * degrade/cap stop, final partial flush) run on stream 0 exactly like
     * --no-cof-async. Only the flush worker adopts A->stream. */
    cudaStream_t stream;
    cofq_t      spare;      /* second per-batch device buffer set (cofq_init_spare) */
    cofq_t      F;          /* shallow snapshot of Q handed to the in-flight flush  */
    cofasync_worker *w;     /* persistent flush worker; started once at band setup  */
    std::atomic<int> *fin;  /* set by the flush worker as its last act per flush    */
    int         busy, rc;
    uint32_t    inflight_n; /* band-thread mirror of A->F.n while busy (for progress) */
    double      ms_wait;    /* host time the q loop spent waiting on a flush        */
    double      t_start, t_last, ms_flush, ms_interval;
    int         nflush;
    /* Checkpoint written by the flush worker once its relations are posted and
     * waited out by pipe_try_checkpoint, keeping fsync off the q loop. Every
     * other checkpoint runs on the q loop only after cofa_wait, so ck and its
     * flags are never touched concurrently. */
    const poly_t *ck_P;
    ckpt_t      *ck;
    cofq_out_t  *ck_O;
    FILE        *ck_fc;
    unsigned long long ck_base_rel;
    int         *ck_written, *ck_warned;
    int         ck_pending;
    qsel_t      ck_next;
    unsigned long long ck_nq;
} cofasync_t;

static int cofa_init_worker(cofasync_t *A)
{
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) {
        (void)cudaGetLastError();
        return -1;
    }
    cofasync_worker *w = new (std::nothrow) cofasync_worker;
    if (!w) return -1;
    const cudaStream_t cs = A->stream;
    int started = 0;
    /* Block every signal across creation, matching cofq_writer_post: BOINC's
     * runtime signals and SIGINT/SIGTERM must stay on the band's thread.
     * Catch std::thread failure so the signal mask is ALWAYS restored. */
#ifndef _WIN32
    sigset_t _all, _old;
    sigfillset(&_all);
    pthread_sigmask(SIG_BLOCK, &_all, &_old);
#endif
    try {
        w->th = std::thread([A, w, cs, dev]() {
            g_cof_stream = cs;
            wd_mute_thread(1);  /* redirect phase to watchdog's aux slot */
            const int ok = (cudaSetDevice(dev) == cudaSuccess) ? 1 : 0;
            if (!ok) {
                (void)cudaGetLastError();
                fprintf(stderr, "  cofactor flush thread: cannot select the"
                        " assigned device %d\n", dev);
            }
            {
                std::lock_guard<std::mutex> lk(w->mu);
                w->init_ok = ok;
                w->init_done = true;
            }
            w->cv.notify_all();
            if (!ok) return;

            std::unique_lock<std::mutex> lk(w->mu);
            for (;;) {
                w->cv.wait(lk, [w] { return w->has_work || w->quit; });
                if (!w->has_work) return;
                cofq_out_t *const O = w->O;
                const bench_cfg_t *const cfg = w->cfg;
                const int blocks = w->blocks;
                FILE *const fr = w->fr;
                lk.unlock();

                wd_aux_phase("cof.flush");
                A->rc = cofq_flush(&A->F, O, cfg->lim0, cfg->lpb0,
                                   cfg->lim, cfg->lpb, cfg->cof_rounds,
                                   cfg->cof_budget, cfg->cof_chunk,
                                   blocks, cfg->threads, fr);
                if (A->rc == 0 && A->ck_pending) {
                    /* pipe_try_checkpoint waits for the relation writer itself
                     * so the sidecar offset covers every relation A->F.nrel
                     * counts; its wd_phase("q.checkpoint") lands in aux_phase. */
                    pipe_try_checkpoint(A->ck_P, cfg, A->ck, A->ck_O, fr,
                                        A->ck_fc, &A->ck_next,
                                        A->ck_base_rel + A->F.nrel, A->ck_nq,
                                        A->ck_written, A->ck_warned);
                    A->ck_pending = 0;
                }
                wd_aux_phase(NULL);
                A->ms_flush += host_ms() - A->t_start;

                lk.lock();
                w->has_work = false;
                A->fin->store(1, std::memory_order_release);
                w->cv.notify_all();
            }
        });
        started = 1;
    } catch (...) {
        started = 0;
    }
#ifndef _WIN32
    pthread_sigmask(SIG_SETMASK, &_old, NULL);
#endif
    if (!started) {
        delete w;
        return -1;
    }
    {
        std::unique_lock<std::mutex> lk(w->mu);
        w->cv.wait(lk, [w] { return w->init_done; });
    }
    if (!w->init_ok) {
        if (w->th.joinable()) w->th.join();
        delete w;
        return -1;
    }
    A->w = w;
    return 0;
}

static void cofa_stop(cofasync_t *A)
{
    cofasync_worker *w = A->w;
    if (!w) return;
    {
        std::unique_lock<std::mutex> lk(w->mu);
        w->cv.wait(lk, [w] { return !w->has_work; });
        w->quit = true;
    }
    w->cv.notify_all();
    if (w->th.joinable()) w->th.join();
    delete w;
    A->w = NULL;
    A->busy = 0;
}

static int cofa_wait(cofasync_t *A, cofq_t *Q)
{
    if (!A->busy) return 0;
    const double t0 = host_ms();
    {
        std::unique_lock<std::mutex> lk(A->w->mu);
        A->w->cv.wait(lk, [A] { return !A->w->has_work; });
    }
    A->busy = 0;
    A->inflight_n = 0;
    A->ms_wait += host_ms() - t0;
    Q->ms_rat = A->F.ms_rat; Q->ms_alg = A->F.ms_alg; Q->ms_host = A->F.ms_host;
    Q->nseen = A->F.nseen; Q->nrel = A->F.nrel;
    memcpy(Q->nst, A->F.nst, sizeof Q->nst);
    memcpy(Q->nabandon, A->F.nabandon, sizeof Q->nabandon);
    Q->chunk_cur = A->F.chunk_cur; Q->chunk_ceiling = A->F.chunk_ceiling;
    Q->eff_prev_valve = A->F.eff_prev_valve;
    Q->ms_prev_valve = A->F.ms_prev_valve;
    Q->width_prev_valve = A->F.width_prev_valve;
    Q->valve_parked = A->F.valve_parked;
#if CF_LMAX >= 4
    memcpy(Q->mix_seen, A->F.mix_seen, sizeof Q->mix_seen);
#endif
    A->spare.n = 0;
    return A->rc;
}

static void cofa_start(cofasync_t *A, cofq_t *Q, cofq_out_t *O,
                       const bench_cfg_t *cfg, int blocks, FILE *fr)
{
    A->F = *Q;                        /* full buffers, stats, steering   */
    A->inflight_n = Q->n;
    cofq_swap_buffers(Q, &A->spare);  /* Q now fills the spare set, n=0  */
    A->busy = 1;
    A->rc = 0;
    A->fin->store(0, std::memory_order_relaxed);
    A->t_start = host_ms();
    if (A->nflush) A->ms_interval += A->t_start - A->t_last;
    A->t_last = A->t_start;
    A->nflush++;
    {
        std::lock_guard<std::mutex> lk(A->w->mu);
        A->w->O = O;
        A->w->cfg = cfg;
        A->w->blocks = blocks;
        A->w->fr = fr;
        A->w->has_work = true;
    }
    A->w->cv.notify_one();
}

/* Memory reports are telemetry, not part of the scientific result. A failed
 * query must never discard a completed band or bypass the final cofactor queue
 * flush. Admission-control queries remain fatal at their call site. */
static int pipe_mem_info_optional(const char *where,
                                  size_t *free_bytes, size_t *total_bytes)
{
    const cudaError_t err = cudaMemGetInfo(free_bytes, total_bytes);
    if (err == cudaSuccess) return 0;
    fprintf(stderr, "warning: CUDA memory diagnostic '%s' unavailable: %s\n",
            where, cudaGetErrorString(err));
    return -1;
}

/* Close the two staged outputs exactly once. `commit` is true only after the
 * whole band and final cofactor flush succeed. Any close or rename failure
 * converts the operation to discard mode and removes whatever temporary files
 * remain. */
/* QO:           the relation writer, stopped (its last batch written) before
 *               the relation file is closed; NULL without one.
 * commit:       claim the final names. A clean stop is NOT a completed band,
 *               so the caller passes 0 and the .part keeps its staging name.
 * keep_partial: a checkpoint sidecar was actually written, so what is on disk
 *               is resumable work rather than debris. Only ever consulted on
 *               the discard path. */
static int pipe_finalize_outputs(cofq_out_t *QO, FILE **frp, FILE **fcp,
                                 const bench_cfg_t *cfg,
                                 const char *rtmp, const char *ctmp,
                                 int commit, int keep_partial)
{
    int bad = 0;

    cofq_writer_stop(QO);
    if (frp && *frp) {
        const int io_bad = ferror(*frp);
        if (fclose(*frp) || io_bad) bad = 1;
        *frp = NULL;
    }
    if (fcp && *fcp) {
        const int io_bad = ferror(*fcp);
        if (fclose(*fcp) || io_bad) bad = 1;
        *fcp = NULL;
    }

    if (commit && !bad) {
        int relations_claimed = 0;
        if (cfg->relations) {
            if (bench_atomic_replace(rtmp, cfg->relations)) { perror("rename relations"); bad = 1; }
            else relations_claimed = 1;
        }
        if (!bad && cfg->candidates && bench_atomic_replace(ctmp, cfg->candidates)) {
            perror("rename candidates");
            bad = 1;
            /* Put the relations file back under its staging name. Claiming one
             * output and then reporting the band as failed leaves a finished
             * result on disk that the exit status says was discarded, and the
             * discard below cannot reach it -- rtmp no longer exists. Under
             * BOINC that is a compute error raised for a workunit whose result
             * file is present and complete. */
            if (relations_claimed && bench_atomic_replace(cfg->relations, rtmp))
                perror("rename relations back to staging");
        }
    }
    if (!commit || bad) {
        /* A .part is resumable work only if a sidecar was actually written --
         * NOT merely because a relation file was opened. A fresh --cofactor
         * run seeds an initial whole-q checkpoint before q0, specifically so a
         * later mid-q slab flush may leave an uncheckpointed tail without
         * making the .part disposable. Resume truncates that tail to the safe
         * sidecar prefix. If even the initial checkpoint could not be written,
         * keeping the .part would strand every rerun on the startup refusal. */
        if (!keep_partial) {
            if (rtmp && rtmp[0]) remove(rtmp);
            if (ctmp && ctmp[0]) remove(ctmp);
        }
    }
    return bad ? -1 : 0;
}

/* ---- the whole per-q pipeline ------------------------------------------ */

/* The overlap credit --fill-concurrent earns, clamped once and read through
 * here by BOTH consumers. A negative band total would mean the pair took longer
 * than the sum of its parts, which is launch noise and is not credited. The
 * running `acc/wall=` runlog record and the band summary's
 * `GPU-accounted / wall` are the running and final forms of one ratio (see the
 * note at the runlog site); spelling the clamp out at each of them let the two
 * drift the moment the policy changed. */
static inline double pipe_ovl_credit(double acc_ovl)
{
    return acc_ovl > 0 ? acc_ovl : 0;
}

/* Both sides' transform time for the q whose events these are. The explicit
 * ev[4] synchronises are load-bearing (see the read after the slab loop):
 * time_kernel discards cudaEventElapsedTime's status, so a not-ready event
 * would read 0 ms and latch cudaErrorNotReady for the next unrelated check. */
template <bool COMPACT>
static int pipe_read_transform(const pside_t<COMPACT> *S1, const pside_t<COMPACT> *S0,
                               float *t1, float *t0)
{
    /* ev_up too: the caller is about to rewrite the pinned staging those
     * uploads read, and under --fill-ahead (or across-q --slab-fill-ahead)
     * ev[4] no longer follows them. When t1 is NULL, side 1's transform ran
     * on st_sfa and was already timed via sfa_tr0/sfa_tr1. */
    if ((t1 && CUDA_CHECKED(cudaEventSynchronize(S1->ev[4]))) ||
        CUDA_CHECKED(cudaEventSynchronize(S0->ev[4])) ||
        CUDA_CHECKED(cudaEventSynchronize(S1->ev_up)) ||
        CUDA_CHECKED(cudaEventSynchronize(S0->ev_up)))
        return -1;
    if (t1) *t1 = time_kernel(S1->ev[0], S1->ev[4]);
    *t0 = time_kernel(S0->ev[0], S0->ev[4]);
    return 0;
}

/* Whether the work before an event has finished, without waiting. Not ready
 * is an answer, not a fault: it is cleared from the runtime's last-error slot
 * in case it was latched there, so the next checked cudaGetLastError cannot
 * report it. Any real error reads as not done and is left for the next
 * checked call to report -- including one already latched before the query
 * (a launch just issued that failed, which nothing has checked yet): then
 * the query is not made, since clearing its not-ready would wipe that error
 * too. */
static int pipe_event_done(cudaEvent_t e)
{
    if (cudaPeekAtLastError() != cudaSuccess) return 0;
    const cudaError_t r = cudaEventQuery(e);
    if (r == cudaErrorNotReady) (void)cudaGetLastError();
    return r == cudaSuccess;
}

/* ---------------------------------------------------------------------------
 * The band summary's inputs, lifted out of run_pipeline_impl so the 503-line
 * report can live in its own function (work/refactor/PLAN.md step 1).
 *
 * WHY THIS IS THE SAFE ONE TO MOVE FIRST: the region reads 63 enclosing locals
 * and assigns NONE of them. Its only outputs are cfg->probe_stats->*, stdout
 * and the runlog, and it contains no goto/return/break/continue, so nothing in
 * the hot path can change shape. Verified by cutting it into a parameterless
 * probe function and letting nvcc enumerate the undefined identifiers -- with
 * -Xcudafe --error_limit=9999, because nvcc stops at 100 errors and the first
 * attempt silently returned a 60-name PREFIX of the real 63.
 *
 * The acc_/n_ prefixes already grouped themselves; these two structs just make
 * that explicit. Types are each copied from the declaration, never inferred
 * from a neighbour -- cofac_tail sits beside base_nq/base_rel but is a DOUBLE
 * (ms), and storing it as an integer would have silently truncated the
 * fraction out of "wall clock per q, COMPLETE".                             */
typedef struct {            /* per-band wall accumulators, ms unless noted */
    double             ap, fi, host, hspan, isect, ovl, prep, prologue, qspan, rscan, sfa, slab, tail, td, tdprep, tr, wall;
    unsigned long long cand, rel, surv;  /* counts, not ms */
} pipe_acc_t;

typedef struct {            /* per-band event counts */
    unsigned long long ahead_q, ahead_slab, ahead_td, fill_ahead, preranked, rs_grow, rs_idx, rs_region, rs_scan, rs_skip, slab_fill_ahead, sym_leader, sym_missed, sym_shared, two_ahead;
} pipe_count_t;

typedef struct {
    pipe_acc_t         acc;
    pipe_count_t       n;
    /* grants and outcome, as RESOLVED */
    int                capped, ckpt_written, cof_async, degraded, fa, qpipe, rc, rs_granted, rs_on, sfa, stopped, sym_on;
    uint32_t           nqdone, cofac_tail_n;
    unsigned long long nqskip, nq_lost, nslab_skipped, base_nq, base_rel;
    double             t_verify, cofac_tail;   /* both ms */
    /* Scalars copied out of the two pside_t<COMPACT> side structs. They are
     * copied rather than pointed at FOR A REASON: run_pipeline_impl is
     * instantiated 4x over <SLABBED, COMPACT>, and a report taking
     * pside_t<COMPACT> * would be instantiated with it. Copying seven integers
     * keeps this one plain function compiled once, and makes it provable from
     * the signature that reporting cannot depend on the sieve's
     * specialisation. */
    struct { unsigned long long prep_q, tab_q, sp_ovf_blocks, sp_slabs[3]; } s0;
    struct { unsigned long long prep_q, tab_q, phase_q; } s1;
} pipe_report_t;

/* The band summary. Body moved VERBATIM from run_pipeline_impl; the alias
 * prelude below binds the original local names so the move introduces no
 * textual change to 503 lines of reporting. Deliberate: a first extraction
 * should be provably faithful, not simultaneously tidied. */
static void pipe_band_report(const pipe_report_t *R,
                             const bench_cfg_t *cfg,
                             const cofasync_t *A_, const cofq_t *Q_,
                             const cofq_out_t *QO_, const ckpt_t *ck_,
                             const pipe_tm_t *tm_)
{
    /* `tm` LAST and by pointer for a reason worth recording: the enumeration
     * probe missed it. A local named `tm` shadows `struct tm` from <time.h>,
     * so with the local gone `tm.rank` parsed as a TYPE and nvcc said "type
     * name is not allowed" instead of "identifier is undefined" -- which the
     * grep harvesting the input set did not match. A name that collides with a
     * global type fails differently; harvest error TEXT, not one phrasing. */
    const pipe_tm_t   &tm = *tm_;
    const cofasync_t  &A  = *A_;
    const cofq_t      &Q  = *Q_;
    const cofq_out_t  &QO = *QO_;
    const ckpt_t      &ck = *ck_;
    const double acc_ap = R->acc.ap;
    const double acc_fi = R->acc.fi;
    const double acc_host = R->acc.host;
    const double acc_hspan = R->acc.hspan;
    const double acc_isect = R->acc.isect;
    const double acc_ovl = R->acc.ovl;
    const double acc_prep = R->acc.prep;
    const double acc_prologue = R->acc.prologue;
    const double acc_qspan = R->acc.qspan;
    const double acc_rscan = R->acc.rscan;
    const double acc_sfa = R->acc.sfa;
    const double acc_slab = R->acc.slab;
    const double acc_tail = R->acc.tail;
    const double acc_td = R->acc.td;
    const double acc_tdprep = R->acc.tdprep;
    const double acc_tr = R->acc.tr;
    const double acc_wall = R->acc.wall;
    const unsigned long long acc_cand = R->acc.cand;
    const unsigned long long acc_rel = R->acc.rel;
    const unsigned long long acc_surv = R->acc.surv;
    const unsigned long long n_ahead_q = R->n.ahead_q;
    const unsigned long long n_ahead_slab = R->n.ahead_slab;
    const unsigned long long n_ahead_td = R->n.ahead_td;
    const unsigned long long n_fill_ahead = R->n.fill_ahead;
    const unsigned long long n_preranked = R->n.preranked;
    const unsigned long long n_rs_grow = R->n.rs_grow;
    const unsigned long long n_rs_idx = R->n.rs_idx;
    const unsigned long long n_rs_region = R->n.rs_region;
    const unsigned long long n_rs_scan = R->n.rs_scan;
    const unsigned long long n_rs_skip = R->n.rs_skip;
    const unsigned long long n_slab_fill_ahead = R->n.slab_fill_ahead;
    const unsigned long long n_sym_leader = R->n.sym_leader;
    const unsigned long long n_sym_missed = R->n.sym_missed;
    const unsigned long long n_sym_shared = R->n.sym_shared;
    const unsigned long long n_two_ahead = R->n.two_ahead;
    const int capped = R->capped;
    const int ckpt_written = R->ckpt_written;
    const int cof_async = R->cof_async;
    const int degraded = R->degraded;
    const int fa = R->fa;
    const int qpipe = R->qpipe;
    const int rc = R->rc;
    const int rs_granted = R->rs_granted;
    const int rs_on = R->rs_on;
    const int sfa = R->sfa;
    const int stopped = R->stopped;
    const int sym_on = R->sym_on;
    const uint32_t nqdone = R->nqdone, cofac_tail_n = R->cofac_tail_n;
    const unsigned long long nqskip = R->nqskip, nq_lost = R->nq_lost,
                             nslab_skipped = R->nslab_skipped,
                             base_nq = R->base_nq, base_rel = R->base_rel;
    const double t_verify = R->t_verify, cofac_tail = R->cofac_tail;
    const auto &S0 = R->s0;
    const auto &S1 = R->s1;

    /* THIS CHAIN TESTS cfg->relations, NOT fr, AND MUST. The invariant used to
     * sit at the call site in run_pipeline_impl, where it no longer has a chain
     * beneath it; it belongs here, with the code it governs.
     *
     * pipe_finalize_outputs -- which runs in run_pipeline_impl BEFORE this
     * function is called -- closes fr and sets it to NULL, so every `fr` would
     * be null here by construction no matter what the run was asked to do.
     * Written as `!fr`, which is what it said, the "no relation file requested"
     * arms matched ALWAYS, printing "nothing to resume" after a run that had
     * just written a perfectly good .part, and shadowing the `ckpt_written`
     * arms behind them into dead code: the whole "FIX THE JOB BEFORE RESUMING"
     * warning could never print. degradecheck.sh case A is what caught it.
     *
     * cfg->relations is the honest predicate: it is const config, it survives
     * finalize, and fr is opened if and only if it is set (a failed open
     * goto done's with rc = -1 rather than continuing with fr null). The
     * in-loop `if (fr)` guards in run_pipeline_impl are a different question
     * and stay as they are -- fr is live there. */
    if (cfg->calib_pass) { /* nothing: a probe reports through slabcal_why */ }
    else if (stopped && ckpt_written && capped)
        /* runlog_warn, NOT printf: this is the operator-facing half of an
         * exit-3 result, and under BOINC stdout is not uploaded -- stderr.txt
         * is all a project gets back. The width already went to stderr at the
         * cap; the resume point and the "do not just rerun it" warning were
         * going to stdout, where a project triaging the failure cannot see
         * them.
         *
         * Same checkpoint, opposite advice. "Rerun the same command" is what
         * the ordinary stop wants and it is exactly wrong here: finding 93's
         * case D measured a resumed capped band advancing ~PIPE_SKIP_MAX q and
         * emitting nothing, because nqskip is not checkpointed. The resume
         * point is still printed -- it is real, and a WIDER build should start
         * from it. The phrase "resume at q=" is load-bearing for skipcheck.sh,
         * which reads the point back out of this line. */
        runlog_warn("\n  stopped after %u q this session (%llu total, %llu"
                    " relations); checkpoint written, resume at q=%llu."
                    " REBUILD BEFORE RESUMING: this binary hits the same cap"
                    " about %d skips into any rerun and emits nothing.",
                    nqdone, base_nq + nqdone, ck.nrel,
                    (unsigned long long)ck.next_q, PIPE_SKIP_MAX);
    else if (capped && !cfg->relations)
        /* The counterpart of `degraded && !cfg->relations` below, and it
         * exists for the same reason: without it this falls through to the
         * "NO checkpoint
         * could be written" error, which tells the operator to move a .part
         * aside or pass --restart over a file that was never requested. The
         * remedy differs from the degraded one -- the job is fine, the BUILD
         * is too narrow -- and the width to rebuild at already went to stderr
         * at the cap itself. */
        runlog_warn("\n  stopped after %u q with no relation file requested;"
                    " nothing to resume. The timings from this band are NOT"
                    " usable -- it skipped its way to the norm-width cap."
                    " Rebuild wider (see above) before reading any number"
                    " from it.", nqdone);
    else if (degraded && !cfg->relations)
        /* No --relations at all: nothing was written and nothing was meant to
         * be, so this is not the "cannot resume" error below. Said plainly
         * because this is the benchmarking path, where the number the operator
         * came for is the one the skipping just invalidated. */
        runlog_warn("\n  stopped after %u q with no relation file requested;"
                    " nothing to resume. The timings from this band are NOT"
                    " usable -- it skipped its way to the ceiling.", nqdone);
    else if (degraded && ckpt_written)
        /* Same checkpoint, same "opposite advice" trap as the cap above. Both
         * ceilings reset on resume, so "rerun the same command" would sieve
         * another PIPE_LOST_MAX q (or PIPE_SLAB_SKIP_MAX slabs) into the same
         * wall and stop again, forever. The resume point is still real and a
         * rerun with the job FIXED should start from it. */
        runlog_warn("\n  stopped after %u q this session (%llu total, %llu"
                    " relations); checkpoint written, resume at q=%llu. FIX"
                    " THE JOB BEFORE RESUMING: both ceilings reset on resume,"
                    " so an unchanged rerun stops again about %d lost q or %d"
                    " skipped slabs later.",
                    nqdone, base_nq + nqdone, ck.nrel,
                    (unsigned long long)ck.next_q,
                    PIPE_LOST_MAX, PIPE_SLAB_SKIP_MAX);
    else if (stopped && ckpt_written)
        printf("\n  stopped after %u q this session (%llu total, %llu"
               " relations). Rerun the same command to resume at q=%llu.\n",
               nqdone, base_nq + nqdone, ck.nrel,
               (unsigned long long)ck.next_q);
    else if (stopped)
        /* Now an ERROR, not a zero exit. A stop with no resume point is not
         * resumable work, and reporting it as a clean stop is what would turn
         * a BOINC temporary exit into a restart loop over a band that always
         * begins again from nothing. See the PIPE_RC_ mapping at the end. */
        /* DO NOT name rtmp as something to move aside: it is already gone.
         * This branch is reached only when ckpt_written == 0, which is
         * exactly the keep_partial = 0 that made pipe_finalize_outputs
         * remove(rtmp) in run_pipeline_impl -- a .part with no sidecar is not
         * resumable work
         * and keeping it would strand every rerun on the startup refusal. So
         * the old advice pointed at a path that no longer exists, which is
         * the same defect the two branches above were just fixed for. The
         * session simply produced nothing; say that. */
        fprintf(stderr,
                "\n  stopped after %u q, but NO checkpoint could be written,"
                " so this session\n  produced nothing resumable and its"
                " staged output was discarded. Fix what\n  prevented the"
                " checkpoint (the warning above names it) and rerun.\n",
                nqdone);

    /* OUTSIDE the `if (nqdone)` below, because the case that most needs saying
     * is a band where skips left nqdone == 0: guarded, the one run that
     * produced nothing but skips would have reported nothing at all. A band
     * runs for days and scrolls, so this has to survive in the summary and not
     * only in the per-q warnings. Silent is the one thing this must not be. */
    /* runlog_warn for the same reason the capped stop uses it: a band that
     * skipped 99 q never reaches the cap, exits 0, and reports a completed work
     * unit -- so this line is the ONLY signal that its output is deficient, and
     * on stdout a project never sees it. It also names the width now; that
     * number was computed at every skip and thrown away here. */
    if (nqskip && g_pipe_need_limbs > 0)
        runlog_warn("\n  ** %llu special-q SKIPPED: exact norm wider than the"
                    " %d bits this build carries. Run ./normscan over the band"
                    " and rebuild with `make BN_LIMBS=%d`. **",
                    nqskip, BN_LIMBS * 32, g_pipe_need_limbs);
    else if (nqskip)
        runlog_warn("\n  ** %llu special-q SKIPPED: exact norm wider than the"
                    " %d bits this build carries, and no supported BN_LIMBS is"
                    " wide enough for every one of them. Run ./normscan over the"
                    " band. **", nqskip, BN_LIMBS * 32);
    /* Published for slabcal.cuh: the summary's own "wall clock per q". */
    if (nqdone) g_pipe_band_wall_ms = acc_wall / nqdone;
    /* A calibration probe prints no summary and writes no `band end` record.
     * Its numbers describe a q that was sieved and thrown away, and in a log
     * or on a console nothing would distinguish them from the real band's.
     * slabcal.cuh reports the probes itself, labelled, one line per rung. */
    if (nqdone && !cfg->calib_pass) {
        const double N = nqdone;
        const double dev = (tm.rank + tm.emit + tm.summary + tm.resieve + tm.td
                            + tm.classify + tm.compact + tm.record) / N;
        /* Clamped once, in pipe_ovl_credit -- per-slab clamping biased the
         * estimator (see the accumulate site in run_pipeline_impl). */
        const double ovl_pr = pipe_ovl_credit(acc_ovl);
        const double acc_sieve = acc_tr + acc_fi + acc_ap - ovl_pr;
        printf("\n\n  --- band of %u special-q ---\n", nqdone);
        if (t_verify > 0)
            printf("  (first-q reconstruction gate: %.1f ms, excluded below)\n",
                   t_verify);
        printf("  %-34s %8.2f ms\n", "wall clock per q", acc_wall / N);
        if (cfg->qspan) {
            printf("  %-34s %8.2f ms   <- --qspan\n",
                   "  GPU span of one q", acc_qspan / N);
            printf("  %-34s %8.2f ms\n",
                   "    host clock, same bracket", acc_hspan / N);
            printf("  %-34s %8.2f ms\n",
                   "    of which: prologue (pre-GPU)",
                   acc_prologue / N);
            printf("  %-34s %8.2f ms\n", "    region: prepare_q, both sides",
                   acc_prep / N);
            printf("  %-34s %8.2f ms\n", "    region: td_prepare_q",
                   acc_tdprep / N);
            printf("  %-34s %8.2f ms\n", "    region: slab loop, all stages",
                   acc_slab / N);
            printf("  %-34s %8.2f ms\n", "    region: tail to accumulation",
                   acc_tail / N);
            printf("  %-34s %8.2f ms\n",
                   "    host, nothing in flight",
                   acc_wall / N - acc_qspan / N);
        }
        printf("  %-34s %8.2f ms\n", "  sieve, both sides", acc_sieve / N);
        printf("  %-34s %8.3f ms\n", "    transform + plattice", acc_tr / N);
        printf("  %-34s %8.3f ms\n", "    fill", acc_fi / N);
        printf("  %-34s %8.3f ms\n", "    apply", acc_ap / N);
        if (ovl_pr > 0)
            printf("  %-34s %8.3f ms   <- --fill-concurrent\n",
                   "    less: sides overlapped", -ovl_pr / N);
        printf("  %-34s %8.3f ms\n", "  intersect + gcd", acc_isect / N);
        if (rs_granted)
            printf("  %-34s %8.3f ms\n", "  side-0 record scan", acc_rscan / N);
        if (sfa)
            printf("  %-34s %8.3f ms   <- beside side-1 apply, not in the sieve\n",
                   "  side-1 fill ahead", acc_sfa / N);
        printf("  %-34s %8.3f ms\n", "  host per-q (sieve tables, staging)",
               acc_host / N);
        printf("  %-34s %8.2f ms   <- of which, on the device:\n",
               "  TD + classify, wall", acc_td / N);
        printf("      %-30s %8.3f ms\n", "rank scan (shared)", tm.rank / N);
        printf("      %-30s %8.3f ms\n", "emit (x,a,b), rank order (shared)",
               tm.emit / N);
        printf("      %-30s %8.3f ms\n", "survivor filter (shared)", tm.summary / N);
        printf("      %-30s %8.3f ms\n", "resieve + scatter, both sides",
               tm.resieve / N);
        printf("      %-30s %8.3f ms\n", "norms + trial division, both sides",
               tm.td / N);
        printf("      %-30s %8.3f ms\n", "classify, both sides", tm.classify / N);
        printf("      %-30s %8.3f ms\n", "joint accept + compact", tm.compact / N);
        printf("      %-30s %8.3f ms\n", "record candidate factorisations",
               tm.record / N);
        printf("      %-30s %8.3f ms\n", "= device total", dev);
        printf("      %-30s %8.3f ms\n", "host: small-prime tables", tm.hostq / N);
        printf("      %-30s %8.3f ms\n", "host: readback of candidates",
               tm.readback / N);
        printf("      %-30s %8.3f ms\n", "host: unaccounted",
               acc_td / N - dev - tm.hostq / N - tm.readback / N);
        printf("  %-34s %8.2f ms\n", "  join and emit", tm.join / N);
        if (cfg->cofactor)
            printf("  %-34s %8.2f ms\n", "  cofactorisation, in-loop flushes",
                   tm.cofac / N);
        /* Under --q-pipeline the stages above overlap the other q, so the
         * residual is not a time anything spent (it goes negative). */
        if (qpipe)
            printf("  %-34s %8s\n", "  unaccounted", "n/a");
        else
            printf("  %-34s %8.2f ms\n", "  unaccounted",
                   (acc_wall - acc_sieve - acc_isect - acc_rscan - acc_host - acc_td - tm.join
                    - tm.cofac) / N);
        /* The one number that makes host starvation visible. Every stage above
         * is either a cudaEvent (blind to what the CPU is doing) or a host
         * clock, so a contended box prints PERFECT kernel times next to a bad
         * wall clock and nothing says why. Finding 53: saturating this box's 16
         * cores left fill and apply flat within 1% while wall went 24.30 ->
         * 31.27 ms/q. No idle/loaded pair is quoted here on purpose: the first
         * one measured (0.824 / 0.661) used an earlier expression that kept the
         * cofactor queue in the denominator only, and no pair has yet been
         * taken with THIS one on a box confirmed idle. Finding 53 is canonical
         * and says so; a number duplicated into a comment is a number that
         * drifts, which is how the 0.824 and a hand-derived 0.85 ended up in
         * the docs and this file describing the same measurement.
         *
         * THE COFACTOR QUEUE IS OUT OF BOTH SIDES. dev covers only the
         * event-timed TD/classify kernels; the queue's flush is measured with a
         * host clock (tm.cofac) and mixes device and host, so it can go in
         * neither term. Leaving it in the denominator alone made the ratio move
         * with SURVIVOR DENSITY -- a band with more candidates flushes more and
         * reads as a contended host on a perfectly idle box, which is the exact
         * misdiagnosis this line exists to prevent.
         *
         * Even so the numerator is a LOWER BOUND on device time: k_cof_enqueue,
         * k_cand_stats and the flush's own kernels are real GPU work that no
         * event times, so the ratio understates utilisation by a small fixed
         * amount. That is tolerable for the comparison it is for and fatal for
         * the one it is not -- hence:
         *
         * Deliberately NO threshold and no warning text. The healthy value is a
         * function of the card and the job -- a faster GPU spends relatively
         * more of its wall on the same host work, so it sits LOWER when
         * perfectly healthy -- and a hardcoded "good" constant here would be
         * the same mistake as the 144-block default: one box's number promoted
         * to a universal one. Compare it against your own idle baseline on the
         * same card, job AND band length; that comparison is valid, an absolute
         * reading is not.
         *
         * Band length matters because acc_wall excludes the final cofactor
         * flush (see the comment on cofac_tail in run_pipeline_impl). On a band
         * shorter than
         * one flush that tail IS the whole cofactorisation, so a short smoke
         * run and a production band are not comparable to each other. */
        const double gpu_acc = (acc_sieve + acc_isect + acc_rscan + dev * N) /
                               (acc_wall - tm.cofac);
        char gpu_acc_s[32];
        if (qpipe) snprintf(gpu_acc_s, sizeof gpu_acc_s, "n/a");
        else snprintf(gpu_acc_s, sizeof gpu_acc_s, "%.3f", gpu_acc);
        printf("  %-34s %8s\n", "GPU-accounted / wall (excl cofac)", gpu_acc_s);
        /* --sym: how much of the band actually shared an algebraic sieve.
         * The leader count and the shared count together say what the orbit
         * sizes were; the missed count is followers that had to be sieved in
         * full after all (a resume landing mid-orbit, a leader passed over or
         * abandoned), and a band with many of those is not getting the
         * saving it looks like it should. */
        if (sym_on)
            printf("  %-34s %llu shared, %llu leader(s), %llu not shared\n",
                   "algebraic sieve (--sym)",
                   n_sym_shared, n_sym_leader, n_sym_missed);
        /* What --q-pipeline actually overlapped, as against what it was
         * granted: fillcheck.sh reads this line to tell a band that issued
         * slabs ahead from one that only ever issued whole q. */
        if (qpipe) {
            printf("  %-34s %llu slab(s), %llu q\n", "issued ahead (--q-pipeline)",
                   n_ahead_slab, n_ahead_q);
            /* its own line: fillcheck.sh reads the one above to its end */
            printf("  %-34s %llu of those q (--q-prep %s)\n",
                   "prepared during trial division", n_ahead_td,
                   cfg->q_prep == PIPE_QPREP_TD ? "td"
                   : cfg->q_prep == PIPE_QPREP_JOIN ? "join" : "auto");
            if (fa) {
                printf("  %-34s %llu of those q\n", "side-1 fill ahead (--fill-ahead)",
                       n_fill_ahead);
                printf("  %-34s %llu q\n", "prepared two ahead (--fill-ahead)",
                       n_two_ahead);
                if (n_preranked)
                    printf("  %-34s %llu q\n", "rank scan ahead (--fill-ahead)",
                           n_preranked);
            }
            if (sfa)
                printf("  %-34s %llu slab(s)\n", "side-1 fill ahead (--slab-fill-ahead)",
                       n_slab_fill_ahead);
        }
        if (rs_granted)
            printf("  %-34s %llu slab(s); walked: %llu index full, %llu pair"
                   " list grown%s\n", "side 0 from its records", n_rs_scan,
                   n_rs_idx, n_rs_grow, rs_on ? "" : ", then off");
        /* Printed whenever the scan was granted, never suppressed: "fired
         * on 0 regions", "could not engage here" and "never ran" must read
         * differently, or a regression against an earlier run looks like
         * noise instead of a configuration that turned the skip off. */
        if (rs_granted) {
            if (n_rs_region)
                printf("  %-34s %llu of %llu regions (%.1f%%) had no two-sided"
                       " survivor\n", "  record scan: empty-region skip",
                       n_rs_skip, n_rs_region,
                       100.0 * (double)n_rs_skip / (double)n_rs_region);
            else
                printf("  %-34s off: %s\n", "  record scan: empty-region skip",
                       !n_rs_scan              ? "the scan never ran"
                       : cfg->log_region < 11  ? "--region < 11, a region is"
                                                 " under one summary word"
                       : pipe_test_no_rscan_skip() ? "PIPE_TEST_NO_RSCAN_SKIP"
                                               : "prep not fused, so d_sum is"
                                                 " not this slab's");
        }
        /* Where --tiny-table was used: ss_tab_count keeps it off where the
         * tabled moduli carry too few hits (rational sides, x^7 + 2), so
         * the banner's "on" does not say it engaged. Counted over the q
         * prepared, which under --fill-ahead can run ahead of those sieved. */
        if (cfg->small_sieve && cfg->tiny_table)
            printf("  %-34s side 1 in %llu of %llu q, side 0 in %llu of %llu q\n",
                   "--tiny-table used", S1.tab_q, S1.prep_q, S0.tab_q, S0.prep_q);
        if (cfg->small_sieve && S1.prep_q)
            printf("  %-34s %llu of %llu prepared q on side 1\n",
                   "Q32 thread tier used", S1.phase_q, S1.prep_q);
        if (cfg->sparse_apply)
            printf("  %-34s 2-row %llu, 1-row %llu, dense %llu slab(s)"
                   " (dense fallback: %llu block(s))\n",
                   "--sparse-apply used", S0.sp_slabs[2], S0.sp_slabs[1],
                   S0.sp_slabs[0], S0.sp_ovf_blocks);
        printf("  %-34s %8.1f\n", "two-sided primitive survivors/q",
               (double)acc_surv / N);
        printf("  %-34s %8.2f\n", "cofactorisation candidates/q",
               (double)acc_cand / N);
        printf("  %-34s %8.3f\n", "COMPLETE RELATIONS/q", (double)acc_rel / N);
        printf("  %-34s %8llu\n", "total relations", (unsigned long long)acc_rel);
        printf("  %-34s %8llu\n", "total candidates", (unsigned long long)acc_cand);
        /* The band summary in one record, so the log ends with the numbers a
         * reader would otherwise have to reconstruct from the last heartbeat
         * and the console output the session no longer has. Timing terms are
         * the summary's own, so the two cannot disagree.
         *
         * `nq` and `rel` MEAN HERE WHAT THEY MEAN IN A HEARTBEAT: totals
         * across sessions, and `rel` counted the way the heartbeat counts it
         * -- Q.nrel under --cofactor, which is what reached the file, not
         * acc_rel, which is only the subset trial division completed without
         * splitting (111 against 374 on a 3-q c147 smoke run). The
         * session-only aggregates get their own names rather than reusing
         * those two keys for a second quantity: a log where one key means two
         * things is worse than one field short, because nothing in the file
         * says which reading applies to which line. */
        runlog_record("band end  nq=%llu  rel=%llu  nq_session=%u"
                      "  rel_session=%llu  cand_session=%llu  wall=%.2fms/q"
                      "  sieve=%.2fms/q  td=%.2fms/q  acc/wall=%s"
                      "  rel/q=%.3f%s",
                      base_nq + nqdone,
                      base_rel + (cfg->cofactor ? Q.nrel
                                                : (unsigned long long)acc_rel),
                      nqdone,
                      cfg->cofactor ? Q.nrel : (unsigned long long)acc_rel,
                      (unsigned long long)acc_cand,
                      acc_wall / N, acc_sieve / N, acc_td / N, gpu_acc_s,
                      /* rel_session per q, not the summary's COMPLETE
                       * RELATIONS/q, which counts only what trial division
                       * finished -- next to rel_session on the same line the
                       * two would read as a contradiction. */
                      (double)(cfg->cofactor ? Q.nrel
                                             : (unsigned long long)acc_rel) / N,
                      /* `degraded` BEFORE `stopped`, because the ceiling
                       * sets both. Ordered the other way -- which is how this
                       * read until degradecheck went looking -- an exit-5
                       * band recorded "[stopped cleanly]" in the one artifact
                       * that outlives the run, asserting the opposite of its
                       * own exit status to whoever reads the log later. */
                      capped   ? "  [stopped: build too narrow]"
                      : degraded ? "  [DEGRADED: yield not creditable]"
                      : stopped ? "  [stopped cleanly]"
                      : (rc ? "  [FAILED]" : ""));
        if (cfg->cofactor) {
            printf("\n  --- cofactorisation, cross-q queue ---\n");
            printf("  %-34s %8.2f ms\n", "rational queue", Q.ms_rat / N);
            printf("  %-34s %8.2f ms\n", "algebraic queue", Q.ms_alg / N);
            /* The emit is the writer thread's, beside the card, unless it
             * could not be started (then it is inside the readback line).
             * The sum is the band thread's cost, as it was with the emit
             * inline: the writer's own time is not in it, the band's waits
             * for the writer are. lpbsweep/sweep.sh and bands.sh read it. */
            printf("  %-34s %8.3f ms\n", "readback of relations", Q.ms_host / N);
            printf("  %-34s %8.3f ms\n", "waits for the writer", QO.ms_wait / N);
            printf("  %-34s %8.2f ms\n", "  = device time per q",
                   (Q.ms_rat + Q.ms_alg + Q.ms_host + QO.ms_wait) / N);
            printf("  %-34s %8.3f ms\n", "emit, on the writer thread", QO.ms_fmt / N);
            printf("  %-34s %8.2f ms\n", "wall: in-loop flushes", tm.cofac / N);
            printf("  %-34s %8.2f ms\n", "wall: final flush after the band",
                   cofac_tail / N);
            if (cof_async && A.nflush)
                printf("  %-34s %8.1f ms of %8.1f every %8.1f (%d)\n",
                       "async flush: waited / took / every",
                       A.ms_wait / A.nflush, A.ms_flush / A.nflush,
                       A.nflush > 1 ? A.ms_interval / (A.nflush - 1) : 0.0,
                       A.nflush);
            /* Everything joint-accepted is enqueued, INCLUDING the records
             * trial division already completed -- the queue is the single
             * emitter, so they have to travel with the rest. They cost nothing
             * to split (their status is already CF_OK, and compaction drops
             * them before the first round), but they are counted here, so this
             * is a record count and not a splitting-work count. Labelling it
             * "cofactorised" made it look like a 7-record discrepancy against
             * the candidate total at the parity q. */
            printf("  %-34s %8llu  (of which %llu needed no splitting)\n",
                   "records enqueued", (unsigned long long)Q.nseen,
                   (unsigned long long)acc_rel);
            /* Per-side outcome, and in particular the STUCK count.
             *
             * This exists because its absence hid two real yield losses: 13.7%
             * on AS276 and 0.33% on the c183 (RESULTS findings 69 and 70). A
             * record whose splitter ran out of budget is left CF_INCOMPLETE,
             * quietly fails to become a relation, and is indistinguishable in
             * every other printed number from a job that simply had no more
             * relations to give. Only a corpus comparison found it. Now the
             * run says so itself. */
            {
                /* Budget-exhausted only: records the abort rule stopped
                 * running (finding 126) are left unresolved by design and are
                 * reported apart, below. Counting them here made a healthy
                 * --cof-abort 2 band read 25-41% "stuck" and trip the warning. */
                const unsigned long long st0 = Q.nst[0][CF_INCOMPLETE] - Q.nabandon[0];
                const unsigned long long st1 = Q.nst[1][CF_INCOMPLETE] - Q.nabandon[1];
                const unsigned long long stuck = st0 + st1;
                for (int sd = 0; sd < 2; sd++) {
                    char lbl[40];
                    snprintf(lbl, sizeof lbl, "  side %d: split / dead / stuck", sd);
                    printf("  %-34s %8llu / %llu / %llu\n", lbl,
                           Q.nst[sd][CF_OK], Q.nst[sd][CF_DEAD],
                           Q.nst[sd][CF_INCOMPLETE]);
                    /* Two producers, so the label names neither: mz_split
                     * sets CF_OVERFLOW when a split yields more than
                     * CF_MAXFAC parts, and k_cof_enqueue sets it when a
                     * residual is wider than the side's limbs. Saying
                     * "CF_MAXFAC" would point an operator at the splitter's
                     * stack guard when the actual cause was mfb vs CF_LMAX. */
                    if (Q.nst[sd][CF_OVERFLOW])
                        printf("  %-34s %8llu\n",
                               "    OVERFLOW (parts, or cofactor width)",
                               Q.nst[sd][CF_OVERFLOW]);
                    if (Q.nabandon[sd])
                        printf("  %-34s %8llu (found nothing in %d rounds)\n",
                               "    of stuck, left by the abort rule",
                               Q.nabandon[sd], Q.abort_after[sd]);
                }
                /* Warned, not merely printed, because the band otherwise
                 * exits 0 looking healthy.
                 *
                 * "Unresolved", NOT "lost". A stuck record's status is
                 * UNKNOWN, and the two populations behind it are very
                 * different: it may be a cofactor that would have split into a
                 * relation, or a composite whose factors ALL exceed lpb --
                 * which can never be a relation, but which the splitter can
                 * only prove dead by factoring it anyway. At a tight mfb/lpb
                 * ratio the second population dominates, so a large stuck
                 * count is not by itself a large yield loss. Measuring which
                 * is which costs a run at a bigger budget, which is exactly
                 * what this line is telling the operator to do. */
                /* A RATE, not any nonzero count. A correctly tuned 3LP band
                 * still leaves plenty of records unresolved -- AS276 at its
                 * saturated-yield configuration sits at 20.9% -- because most
                 * of them are composites whose factors all exceed lpb, which
                 * can only be proven dead by factoring them. Warning on
                 * `stuck > 0` would therefore fire on nearly every healthy
                 * production band, and under BOINC stderr is uploaded per work
                 * unit. The counts above are always printed; this fires only
                 * when the rate is high enough to be worth a look.
                 *
                 * A third is a heuristic with two data points behind it, not a
                 * derived bound: AS276 sits at 20.9% when correctly tuned and
                 * 55% when its budget was five times too small. Nothing inside
                 * a single run distinguishes the two, which is why the message
                 * names the actual test rather than asserting a fault. */
                /* With the abort rule on, an under-effort ECM plan shows up
                 * as abandoned records rather than as these, so this can only
                 * catch a side running without it; the abandoned count is
                 * printed above either way. */
                if (Q.nseen && stuck * 3ull > Q.nseen)
                    runlog_warn("  %llu of %llu records (%.1f%%) left unresolved by"
                                " the splitting budget. That is high; a healthy 3LP"
                                " band runs ~20%%. These are cofactors of UNKNOWN"
                                " status, so some may have been relations -- re-run"
                                " a short band with more ECM effort (--ecm-curves,"
                                " --ecm-b1) or more --cof-rounds (--cof-budget under"
                                " --cof-rho) and see whether the yield moves.",
                                stuck, Q.nseen,
                                100.0 * (double)stuck / (double)Q.nseen);
            }
            /* Q.nrel is EVERY relation: the queue is the single emitter, so
             * it already holds the ones trial division completed. */
            printf("  %-34s %8.2f\n", "ALL RELATIONS/q", (double)Q.nrel / N);
            printf("  %-34s %8.2f\n", "  of which, from cofactorisation",
                   (double)(Q.nrel - acc_rel) / N);
            printf("  %-34s %8llu\n", "total relations",
                   (unsigned long long)Q.nrel);
            /* acc_wall ALREADY contains the queue: the flush happens inside
             * the q loop. Adding the device times to it would double count,
             * which the first version of this line did -- it reported 132.31
             * ms/q against a 112 ms/q process wall clock. */
            printf("  %-34s %8.2f ms\n", "wall clock per q, COMPLETE",
                   (acc_wall + cofac_tail) / N);
        }
    }
    if (cfg->probe_stats) {
        cfg->probe_stats->nq_done          = (uint64_t)nqdone;
        cfg->probe_stats->nrel             = cfg->cofactor ? (uint64_t)Q.nrel
                                                           : (uint64_t)acc_rel;
        cfg->probe_stats->nslab_skipped    = (uint64_t)nslab_skipped;
        cfg->probe_stats->nq_lost          = (uint64_t)nq_lost;
        cfg->probe_stats->complete_wall_ms = acc_wall + (cfg->cofactor ? cofac_tail : 0.0);
        cfg->probe_stats->acc_wall_ms      = acc_wall;
        cfg->probe_stats->cofac_inloop_ms  = cfg->cofactor ? tm.cofac : 0.0;
        cfg->probe_stats->cofac_tail_ms    = cfg->cofactor ? cofac_tail : 0.0;
        cfg->probe_stats->cofac_dev_ms     = cfg->cofactor
                                             ? (Q.ms_rat + Q.ms_alg + Q.ms_host) : 0.0;
        cfg->probe_stats->cofac_nseen      = cfg->cofactor ? (uint64_t)Q.nseen : 0ULL;
        cfg->probe_stats->cofac_tail_n     = cfg->cofactor ? cofac_tail_n : 0u;
        cfg->probe_stats->stopped          = stopped;
        cfg->probe_stats->degraded         = degraded;
        cfg->probe_stats->capped           = capped;
    }
}

template <bool SLABBED, bool COMPACT>
static int run_pipeline_impl(const fb_t *fb1, const fb_t *fbs1,
                             const fb_t *fb0, const fb_t *fbs0,
                             const qsel_t *qlist, uint32_t nq, sqgen_t *qgen,
                             const poly_t *POLY, const bench_cfg_t *cfg,
                             const slab_plan_t *slab_plan)
{
    typedef pside_t<COMPACT>                     side_t;
    typedef ptd_side_t<COMPACT>                  td_side_t;
    typedef typename pl_traits<COMPACT>::entry_t plat_entry_t;
    typedef typename pl_traits<COMPACT>::walk_t  walk_cur_t;
    const uint32_t I = 1u << cfg->logI;
    const uint32_t xmax_alloc = I * slab_plan->jmax;
    const uint32_t nregion_alloc = xmax_alloc >> cfg->log_region;
    const uint32_t nbitword_alloc = xmax_alloc >> 5;
    const int blocks = cfg->blocks ? cfg->blocks : 48 * 6;
    /* Fill's grid is absolute, not per-SM -- see FILL_BLOCKS_DEFAULT. */
    const int fblocks = fill_blocks_auto(cfg);
    const int fthreads = cfg->fill_threads ? cfg->fill_threads : FILL_THREADS_DEFAULT;

    side_t S1, S0;
    pipe_td_t C;
    pipe_tm_t tm;
    cofq_t Q; cofq_out_t QO;
    /* --cof-async as RESOLVED, not as asked: the spare buffer set may not
     * fit, and everything below must then take the inline path. */
    int cof_async = 0;
    /* Ahead of every goto, because cofasync_t's `fin` cannot hold a
     * std::atomic by value through the memset below. */
    std::atomic<int> cofa_fin(0);
    cofasync_t A;
    uint8_t *d_bucket = NULL;
    double vram_prev = 0;
    size_t need = 0;
    uint32_t *d_cursor = NULL, *d_overflow = NULL, *d_two = NULL;
    /* --fill-gate with --fill-gate-shift > 0: side 1's folded bitmap */
    uint32_t *d_gate = NULL;
    /* --fill-gate-coarse > 0: that bitmap folded once more (PR #13 a63ed082) */
    uint32_t *d_gate_c = NULL;
    /* --resieve-scan as GRANTED (finding 118): side 0's record index, the
     * scan's pair list and its two counters {pairs, index overflow}. rs_on
     * can turn off mid-band (a pair list that could not grow); rs_granted
     * says whether the band ever had it, for the summary. */
    int rs_on = 0, rs_granted = 0, rs_u2 = 0, s0_dyn = 0;
    uint32_t *d_ridx = NULL, *rp_x = NULL, *rp_p = NULL, *d_rsc = NULL;
    uint32_t *d_s0_next = NULL;
    uint32_t s0_grid = 0;
    uint32_t rs_icap = 0, rs_pcap = 0;
    cudaEvent_t escan = NULL, escan0 = NULL;   /* the scan alone, bracketed */
    double acc_rscan = 0;
    unsigned long long n_rs_scan = 0, n_rs_idx = 0, n_rs_grow = 0;
    /* finding 195: regions the record scans skipped as having no
     * two-sided survivor, and the regions they were handed, so the
     * report can state a SHARE -- an early-out that never fires must
     * print 0%, not vanish. */
    unsigned long long n_rs_skip = 0, n_rs_region = 0;
    /* --q-pipeline as GRANTED, not as requested: the stream the next q is
     * sieved on. Both sides share the bucket array's overflow counter, as in
     * the serial arm: side 1's count is copied to the host in stream order,
     * behind its apply, before side 0's issue clears the counter (finding
     * 114 retired the separate side-0 counter this needed when the join
     * read the counter after both sides had run). */
    cudaStream_t st_sv = 0;
    int qpipe = 0;
    /* Slabs and q actually issued ahead, for the band summary; of the q, how
     * many were prepared during trial division (--q-prep). */
    unsigned long long n_ahead_slab = 0, n_ahead_q = 0, n_ahead_td = 0;
    /* Second bucket workspace, allocated only under --fill-concurrent. The
     * two sides share one today because they run back to back; overlapping
     * them is exactly what that sharing forbids. */
    uint8_t  *d_bucket_c = NULL;
    uint32_t *d_cursor_c = NULL, *d_overflow_c = NULL;
    cudaStream_t st_side[2] = { 0, 0 };
    int concurrent = 0;         /* the option as GRANTED, not as requested */
    pbkt_t bk1, bk0;
    /* --fill-ahead (finding 123), one slab per q under --q-pipeline: the q
     * after next is prepared during this q's TD, and its transforms and
     * side-1 fill run at once on st_fa, beside the next q's sieve (issued
     * just before) and this q's TD. Prepared only one ahead, the fill met
     * this q's TD rather than an apply (finding 123's first form, ~1%).
     *
     * Workspaces: each q owns one of two bucket workspaces (ws) for both
     * sides, alternating at the loop top (cur_ws). The q after next takes
     * this q's, once its records are scanned: a fill into a workspace waits
     * on ws_free, recorded on the legacy stream at that point. fa_t0/fa_t1
     * bracket each workspace's ahead fill (the side's own ev[1]/ev[2] belong
     * to the q still being joined); the issue's side-1 apply waits on fa_t1.
     *
     * Transform sets: three per side (pside_t xplat/xrowrt/xev*), since this
     * q's TD, the next q's side-0 fill and the q after next's transforms are
     * live at once. Each prepare takes the next set in turn (next_set), which
     * is distinct from the two before it; q_tset is the q being processed.
     *
     * Slots: the spec_* variables are the next q (slot A), spec2 the q after
     * next. The loop top consumes slot A and promotes spec2 into it.
     * spec_fa / spec2.fa are the workspace each was filled ahead into (-1 if
     * none), q_fa the same for the q being processed. A q's TD tables are
     * still built one ahead (pipe_td_prepare_next for slot A, during this
     * q's TD): the spare table set is free only once this q has taken its
     * own. */
    int fa = 0;                 /* granted */
    cudaStream_t st_fa = 0;
    /* the record scan's stream when the early side-1 apply is queued ahead
     * of it on st_sv: the device's greatest priority, so the scan's blocks
     * go ahead of the apply's undispatched ones instead of into its tail */
    cudaStream_t st_rs = 0;
    /* --slab-fill-ahead (STATUS row 50), plans of several slabs per q: each
     * slab's side-1 fill after the q's first runs on st_sfa, at the device's
     * greatest priority, beside the previous slab's side-1 apply. The two
     * workspaces are ws[] and the fill's events fa_t0/fa_t1, which
     * --fill-ahead owns on one-slab plans and never has on these (both are
     * never granted together). Slabs alternate between the workspaces in
     * issue order: sv_ws is the slab last issued on st_sv; sfa_next the
     * workspace the next slab's fill ran ahead into, while that slab is not
     * yet issued (-1: none in flight); sv_sfa the same for the slab last
     * issued, read at its join (-1: it filled on st_sv). A fill in flight
     * carries the q and slab it was made for: sv_qseq counts side-1 issues
     * of slab 0, so a fill left over from an abandoned q, or consumed by the
     * wrong slab, is an internal error instead of the wrong buckets applied. */
    int sfa = 0;                /* granted */
    cudaStream_t st_sfa = 0;
    int sv_ws = 1, sfa_next = -1, sv_sfa = -1;
    unsigned long long sv_qseq = 0, sfa_qseq = 0;
    uint32_t sfa_slab = 0;
    int sfa_blocks = 0;         /* its grid, x FILL_THREADS_DEFAULT; resolved once */
    unsigned long long n_slab_fill_ahead = 0;
    uint8_t  *d_bucket_fa = NULL;
    uint32_t *d_cursor_fa = NULL, *d_overflow_fa = NULL;
    pbkt_t ws[2];
    cudaEvent_t fa_t0[2] = { NULL, NULL }, fa_t1[2] = { NULL, NULL };
    cudaEvent_t sfa_tr0 = NULL, sfa_tr1 = NULL;
    cudaEvent_t ws_free[2] = { NULL, NULL };
    int cur_ws = 1, spec_fa = -1, spec_tset = 0, last_set = 0;
    qlat_t spec_L;
    struct {
        int have, qr, ready, fa, tset;
        qsel_t raw;
        qlat_t L;
        double th1, th0;
        unsigned long long wq, wrho;
    } spec2;
    memset(&spec_L, 0, sizeof spec_L);
    memset(&spec2, 0, sizeof spec2);
    unsigned long long n_fill_ahead = 0, n_two_ahead = 0, n_preranked = 0;
    uint32_t *d_n = NULL;
    unsigned long long *d_pre = NULL;
    uint64_t est1, est0, est;
    uint32_t cap, nqdone = 0, bound1 = 0, bound0 = 0;
    bklay_t lay = bklay_uniform(0u);
    /* Slabs abandoned to a soft failure (bucket overflow, or trial division
     * this slab cannot be trusted). Counted rather than fatal: see
     * pipe_side_sieve_join. Reported at end of band so the rate-limited
     * per-slab warnings do not have to carry the total. */
    unsigned long long nslab_skipped = 0;
    /* Of nslab_skipped, those dropped for untrustworthy trial division
     * rather than a bucket overflow. */
    unsigned long long ntd_skipped = 0;
#if COFQ_TEST_HASH
    /* slabs with candidates whose k_cof_enqueue went in TD (spec) or not */
    unsigned long long tb_qh_spec = 0, tb_qh_host = 0;
#endif
    /* q abandoned because every slab of it was skipped. */
    unsigned long long nq_lost = 0;
    /* q that sieved clean yet found no two-sided survivor -- a degenerate
     * special-q root, not a fault; skipped and counted, never fatal. */
    unsigned long long nq_barren = 0;
    unsigned long long nqskip = 0;   /* special-q passed over on norm width */
    /* --sym: ONE algebraic sieve for a whole orbit of special-q.
     *
     * The leader is sieved normally and its side-1 result is kept here; every
     * follower of its orbit is given the leader's basis MAPPED by the
     * symmetry (sym_map_qlat), which makes the follower's cell (i,j) carry
     * the same algebraic norm as the leader's cell (i,j).  So the follower
     * skips side 1 entirely -- transform, fill and apply -- and reads this.
     *
     * Three things are kept, and each is needed by a different consumer:
     *   sym_surv   the whole-grid survivor bitmap, by slab.  --fill-gate and
     *              --norm-gate read it to gate side 0, and the intersection
     *              reads it to find two-sided survivors.
     *   sym_walk   side 1's walk cursors at the start of each slab.  Only a
     *              fill advances them and the follower runs none, so without
     *              these the resieve would replay from the wrong row.
     *   sym_nsurv  the per-slab survivor count the join would have read back.
     * S1.plat and S1.rowrt are NOT copied: the follower skips side 1's
     * preparation, so they are still the leader's, which is what the
     * resieve must walk with these cursors (the follower's own transform
     * would index the same hits by a PERMUTED factor-base entry, and the
     * cursors would no longer match it). */
    uint32_t *sym_surv = NULL;
    /* Side 1's walk cursors, PACKED to 4 B/entry whatever walk_t is (see
     * k_sym_walk_pack). Read back through ptd_side_t::walk_sym, never
     * walk_cur. */
    uint32_t *sym_walk = NULL;
    uint32_t *sym_soff = NULL;          /* host: each slab's word offset */
    uint32_t *sym_nsurv = NULL;         /* host: each slab's survivor count */
    int       sym_on = 0;               /* the snapshot exists and may be used */
    /* ONE SET IS ENOUGH, and the reason is worth stating because the rest of
     * the pipeline double-buffers (pside_swap_alt) against exactly this.
     * --q-pipeline issues the NEXT q's slab 0 from inside this q's last slab,
     * so a new leader's snapshot copy really can be in flight beside a
     * follower's trial division.  It cannot collide: that copy writes SLAB
     * 0's slice, the follower is on slab nslab-1 and reads that slice, and
     * the two are the same slice only when nslab == 1 -- where sym_walk is
     * not allocated at all and the bitmap write is ordered behind the
     * follower's intersection (issue_behind_isect waits on eisect, and the
     * deferred issue_ahead runs after the intersection has been waited for).
     * A second set would cost another whole-grid bitmap to buy nothing. */
    uint64_t  sym_q = 0, sym_rho = 0;   /* whose sieve is in it */
    /* The snapshot is usable once every slab of the leader has been ISSUED
     * with its copies queued behind the apply, and no slab of it was
     * abandoned.  ISSUED, not joined: --q-pipeline prepares the next q during
     * the leader's LAST slab, before that slab's join, and the preparation
     * has to make the same decision the issue will.  It is safe because the
     * only thing that can intervene is a soft skip, which breaks out of the
     * slab loop BEFORE the issue point -- so a q whose leader broke is never
     * issued as a sharer, and its loop top sees sym_broken and sieves it in
     * full. */
    uint32_t  sym_slabs_issued = 0;
    int       sym_broken = 0;
    double    sym_th1 = 0;              /* the leader's side-1 threshold */
    unsigned long long n_sym_shared = 0, n_sym_leader = 0, n_sym_missed = 0;
    size_t optin_smem_limit = 0;
    double acc_isect = 0, acc_host = 0, acc_wall = 0;
    /* The three sieve stages, broken out because the band total alone cannot be
     * compared against the standalone bench (no --pipeline), which reports the
     * same three. When the two disagreed on the A100 only the split showed that
     * the whole discrepancy was transform. "sieve, both sides" is their sum --
     * derived, not accumulated separately, so the printed total and its three
     * children cannot drift apart. */
    double acc_tr = 0, acc_fi = 0, acc_ap = 0;
    /* --slab-fill-ahead's fills, which run beside the previous slab's side-1
     * apply: their own line, outside "sieve, both sides", which would
     * otherwise count the overlapped time in full (141 ms/q of sieve inside a
     * 116 ms wall at I16). Banked per q from a per-q local (tsfa), so a q
     * rolled back never reaches it. */
    double acc_sfa = 0;
    /* --fill-concurrent only: fill and apply are still measured PER SIDE, and
     * under concurrency those two spans OVERLAP, so their sum exceeds the wall
     * time the pair actually took. Left uncorrected the band report showed
     * `sieve, both sides` at 95 ms inside a 79 ms q and `unaccounted` at
     * -41 ms. Accumulate what the overlap was worth and subtract it from the
     * stage total, so the printed sieve figure stays a wall quantity and the
     * per-side children still add up visibly to it plus this. Zero when the
     * flag is off, so the serial report is unchanged to the last digit. */
    double acc_ovl = 0;
    /* --qspan (item 19 step 2): the GPU-timeline span of one special-q, from
     * before its first GPU operation to after its last. `unaccounted` is
     * wall minus the bracketed stages and has twice been mis-read as "GPU
     * idle"; this splits it for real. wall - qspan is host time with no GPU
     * work in flight; qspan - (sum of stage device times) is idle BETWEEN
     * those stages. Off by default: two cudaEventRecords per q behind a
     * branch, so the cost when off is nothing and the shipping binary can
     * produce the number without a rebuild. */
    double acc_qspan = 0, acc_hspan = 0;   /* host clock over the SAME bracket */
    /* Host time from the top of the per-q body to the first call that issues
     * GPU work, i.e. the prologue item 4.1 proposes to hide in the previous
     * q's shadow: q selection, root validation, checkpointing and the
     * q-lattice build. Everything after this point already has its own
     * counter (`host per-q`, `host: small-prime tables`). */
    double acc_prologue = 0;
    /* Wall time of each region of the per-q body, to attribute the ~2 ms that
     * is neither the prologue nor any existing host counter. Compare each
     * against the device work it contains: sieve+TD+cofactor for the slab
     * loop, nothing for prep/tdprep/tail. */
    double acc_prep = 0, acc_tdprep = 0, acc_slab = 0, acc_tail = 0;
    cudaEvent_t qspan0 = NULL, qspan1 = NULL;
    double acc_td = 0, t_verify = 0, cofac_tail = 0;
    uint32_t cofac_tail_n = 0;
    unsigned long long acc_surv = 0, acc_cand = 0, acc_rel = 0;
    FILE *fr = NULL, *fc = NULL;
    char rtmp[CKPT_PATH_MAX] = "", ctmp[CKPT_PATH_MAX] = "";
    int rc = 0, source_exhausted = 0, count_limit_reached = 0;
    int outputs_finalized = 0, vram_reporting = 1;
    int target_reached = 0;
    qsel_t last_q = {0};
    /* Initialised: the done: block destroys whatever is non-NULL, and a CUDA
     * failure can jump there from any stage before these are created. */
    cudaEvent_t ea = NULL, eb = NULL;
    /* --q-pipeline: the host's wait on this slab's intersection, record scan
     * and their copies, recorded on st_sv after them and before the next
     * sieve (the issue point); and etd, behind every reader of d_two, C.d_cnt,
     * C.d_sum, C.d_gbase and the pair list (rp) on the legacy stream --
     * recorded after both resieves, and after phase 1's d_cnt readback on
     * empty slabs -- which the next k_intersect_bitmap / st_rs early rank
     * (row 76) / record scan waits on before overwriting them (pipe_td_perq
     * records it) */
    cudaEvent_t eisect = NULL, etd = NULL;
    /* Resume state. base_rel/base_nq are what earlier sessions already put on
     * disk: they are added to the goal tests and the progress line, and kept
     * OUT of the band summary, whose per-q figures describe this session. */
    ckpt_t ck;
    const unsigned long long base_rel = cfg->resume ? cfg->resume_nrel : 0;
    const unsigned long long base_nq  = cfg->resume ? cfg->resume_nq  : 0;
    /* ckpt_armed: a relation file is open, so checkpointing and the signal
     * handlers are active. ckpt_written: a sidecar has actually been written,
     * which is the ONLY thing that makes the .part resumable. Conflating the
     * two keeps a .part that no rerun can consume and that the startup check
     * then refuses, wedging an unattended queue. */
    /* stopped: a clean stop of either kind, which is what suppresses the
     * commit. capped: that stop was PIPE_SKIP_MAX, which is a different thing
     * to tell a job queue -- rerunning the same binary cannot help. */
    int stopped = 0, capped = 0, ckpt_armed = 0, ckpt_written = 0, ckpt_warned = 0;
    int degraded = 0;               /* PIPE_LOST_MAX/PIPE_SLAB_SKIP_MAX tripped */
    int stop_hooked = 0;

    /* A file static, so a second band in one process would inherit the first
     * one's answer. Nothing does that today; the reset costs nothing and the
     * bug it prevents is a wrong width in a failure report. */
    g_pipe_need_limbs = 0;
    g_pipe_band_wall_ms = -1.0;

    /* This must precede pipe_est_records(): that helper divides by every
     * modulus, so a zero modulus in an unvalidated object is already too late
     * even though the first device upload happens in pipe_side_init(). */
    if (!fb_is_transform_validated(fb1) ||
        !fb_is_transform_validated(fb0) ||
        (fbs1 && fbs1->n && !fb_is_transform_validated(fbs1)) ||
        (fbs0 && fbs0->n && !fb_is_transform_validated(fbs0))) {
        fprintf(stderr,
                "run_pipeline: refusing an unvalidated factor base;"
                " call fb_validate() before splitting or estimating it\n");
        return -1;
    }
    /* Check both thresholds before pipe_est_records(), CUDA event creation,
     * or the multi-gigabyte bucket allocation. This is also the consumer-side
     * gate for callers that bypass bench_main's CLI validation. */
    if (sieve_bound_checked(cfg->scale, cfg->allowance, 4096u, &bound1,
                            "run_pipeline side 1 survivor parameters") ||
        sieve_bound_checked(cfg->scale0, cfg->allowance0, 4096u, &bound0,
                            "run_pipeline side 0 survivor parameters"))
        return -1;
    if (!pipe_fb_bounds_ok(fb1, I, UINT32_MAX, "side 1 bucketed") ||
        !pipe_fb_bounds_ok(fb0, I, UINT32_MAX, "side 0 bucketed") ||
        !pipe_fb_bounds_ok(fbs1, 1u, 1u << 30, "side 1 line-sieved") ||
        !pipe_fb_bounds_ok(fbs0, 1u, 1u << 30, "side 0 line-sieved"))
        return -1;

    memset(&S1, 0, sizeof S1); memset(&S0, 0, sizeof S0);
    memset(&C, 0, sizeof C); memset(&tm, 0, sizeof tm);
    memset(&Q, 0, sizeof Q); memset(&QO, 0, sizeof QO);
    memset(&A, 0, sizeof A);
    A.fin = &cofa_fin;
    cof_async = cfg->cofactor && cfg->cof_async;
    g_last_cuda_err.store(cudaSuccess, std::memory_order_relaxed);
    if (cfg->probe_stats) memset(cfg->probe_stats, 0, sizeof(*cfg->probe_stats));
#define PIPE_CK(x) do {                                                        \
        cudaError_t pipe_err_ = (x);                                           \
        if (pipe_err_ != cudaSuccess) {                                        \
            if (cfg->probe_stats && pipe_err_ == cudaErrorMemoryAllocation)    \
                cfg->probe_stats->oom = 1;                                     \
            (void)cuda_check_impl(pipe_err_, #x, __FILE__, __LINE__);          \
            rc = -1; goto done;                                                \
        }                                                                      \
    } while (0)
/* Headroom left for the per-q buffers that grow on demand after all
 * one-time setup -- measured at 0.12 GB at 15e (finding 94), plus ~6-18 MB
 * for Row 60's d_smhit/d_smcnt hit buffer (49 B/slot at n + n/8 + 1024).
 * ONE constant: both bucket arrays are checked against it, and a margin that
 * applied to only one of them would reinstate the bug the second check exists
 * to fix. */
#define PIPE_VRAM_MARGIN (512u * 1024u * 1024u)
    /* --qspan's events are created HERE, not with their accumulators above,
     * because both validation gates return -1 without passing through `done:`
     * and would leak them. The comment at those gates states the rule: nothing
     * creates CUDA state before they run. Creating them after PIPE_CK exists
     * also means a failure unwinds through `done:` like every other resource,
     * and cudaEventCreate is no longer the first CUDA call in the process --
     * so a refused factor base prints its refusal without paying for context
     * initialisation first. */
    if (cfg->qspan) {
        PIPE_CK(cudaEventCreate(&qspan0));
        PIPE_CK(cudaEventCreate(&qspan1));
    }
    PIPE_CK(cudaEventCreate(&ea));
    PIPE_CK(cudaEventCreate(&eb));
    PIPE_CK(cudaEventCreateWithFlags(&eisect, cudaEventDisableTiming));
    PIPE_CK(cudaEventCreateWithFlags(&etd, cudaEventDisableTiming));

    if (qgen)
        printf("\n=== pipeline: both sides in one process, streaming special-q ===\n");
    else
        printf("\n=== pipeline: both sides in one process, %u special-q ===\n", nq);

    est1 = pipe_est_records(fb1, xmax_alloc);
    est0 = pipe_est_records(fb0, xmax_alloc);
    est = est1 > est0 ? est1 : est0;
    cap = (uint32_t)(est / nregion_alloc) + BKLAY_MARGIN;
    /* TEST-ONLY (PIPE_CAP_PCT, 100 everywhere else): cut the bucket capacity
     * so that some slabs overflow. No real job reaches the bucket-overflow
     * soft skip (degradecheck.sh), and finding 114's review needed it driven
     * with the next q already prepared. Set through DEFS, so a build that
     * changes it is marked a pricing build. Region loads are tight, so the
     * band where SOME slabs overflow is narrow: such a build also reads a
     * finer setting, in parts per thousand, from BENCH_TEST_CAP_PERMILLE. */
    if (PIPE_CAP_PCT != 100) {
        unsigned long pm = (unsigned long)PIPE_CAP_PCT * 10;
        const char *e = getenv("BENCH_TEST_CAP_PERMILLE");
        if (e && *e) pm = strtoul(e, NULL, 10);
        cap = (uint32_t)((uint64_t)cap * pm / 1000);
        printf("  TEST BUILD: bucket capacity cut to %lu per mille of the"
               " estimate's (%u records per region before the row-class"
               " layout; each class keeps its margin)\n", pm, cap);
    }
    /* --row-cap (finding 132): cap is the estimate for a row that keeps all
     * of its positions, and each region gets its row class's share of it */
    lay = bklay_make(cap, cfg->row_cap, cfg->sieve_skip, cfg->logI,
                     cfg->log_region);
    if (!bklay_fits(lay, nregion_alloc)) {
        fprintf(stderr, "  pipeline: a bucket array of %u regions of up to %u"
                " records reaches 2^32 slots, past its 32-bit addressing; use a"
                " larger --region or a smaller --slab-j\n", nregion_alloc, cap);
        rc = -1;
        goto done;
    }
    {
        size_t freeB = 0, totalB = 0;
        char capdesc[96];
        uint32_t cmin = UINT32_MAX, cmax = 0;
        for (uint32_t j = 0; j < 6; j++) {
            const uint32_t c = lay.s * bklay_f(lay, j) + lay.m;
            if (c < cmin) cmin = c;
            if (c > cmax) cmax = c;
        }
        if (lay.s)
            snprintf(capdesc, sizeof capdesc, "%u to %u records by row class"
                     " (--row-cap)", cmin, cmax);
        else
            snprintf(capdesc, sizeof capdesc, "%u records each (uniform%s)",
                     cmax, cfg->row_cap ? "" : ", --no-row-cap");
        need = (size_t)bklay_slots_max(lay, nregion_alloc) * 4;
        PIPE_CK(cudaMemGetInfo(&freeB, &totalB));
        printf("  bucket array %u regions, %s, 4 B = %.2f GB, shared by both"
               " sides (%.2f GB free)\n", nregion_alloc, capdesc,
               need / 1073741824.0, freeB / 1073741824.0);
        runlog_note("bucket", "%u regions, %s, %.2f GB", nregion_alloc,
                    capdesc, need / 1073741824.0);
        if (need + PIPE_VRAM_MARGIN > freeB) {
            fprintf(stderr, "  pipeline: bucket array does not fit\n");
            if (cfg->probe_stats) cfg->probe_stats->oom = 1;
            rc = -1;
            goto done;
        }
        PIPE_CK(cudaMalloc(&d_bucket, need));
    }
    /* The OTHER capacity a job can undersize, reported beside the bucket array
     * because the two are the pair the per-slab soft skips fire on and the pair
     * the degraded stop's remedy message has to choose between. An operator
     * reading "mostly trial-division skips: check mfb and PIPE_K" needs to know
     * what PIPE_K this binary actually carries, and it is a build-time knob, so
     * nothing else in the run says. degradecheck.sh reads it from here to tell
     * "this build cannot trigger the ceiling" apart from "the ceiling broke". */
    printf("  large-prime list %d records per survivor (PIPE_K)\n", PIPE_K);
    PIPE_CK(cudaMalloc(&d_cursor, (size_t)nregion_alloc * 4));
    PIPE_CK(cudaMalloc(&d_overflow, 4));

    /* ---- one-time setup, hoisted out of the q loop ---- */
    /* Device memory, by stage. The bucket array dominates on a big-area job
     * like c183 and is a minority of the total on a small-area one like the
     * c151, so "the bucket array is the footprint" is only true at one end.
     * Print the actual split rather than inviting anyone to model it. */
#define VRAM_MARK(label)                                                        \
    do {                                                                        \
        if (vram_reporting) {                                                   \
            size_t fb_ = 0, tb_ = 0;                                            \
            if (pipe_mem_info_optional((label), &fb_, &tb_) == 0) {            \
                printf("    %-28s %6.2f GB   (%.2f GB free)\n", label,          \
                       (vram_prev - (double)fb_) / 1073741824.0,                \
                       fb_ / 1073741824.0);                                     \
                vram_prev = (double)fb_;                                        \
            } else {                                                            \
                vram_reporting = 0;                                             \
            }                                                                   \
        }                                                                       \
    } while (0)
    {
        size_t fb_ = 0, tb_ = 0;
        if (pipe_mem_info_optional("stage-report baseline", &fb_, &tb_) == 0) {
            vram_prev = (double)fb_;
            printf("  device memory by stage:\n");
            vram_prev += (double)need; /* bucket is already allocated */
            VRAM_MARK("bucket array");
        } else {
            vram_reporting = 0;
        }
    }
    if (cuda_optin_smem_limit(&optin_smem_limit))
        { rc = -1; goto done; }
    if (pipe_side_init<SLABBED>(fb1, fbs1, cfg, bound1, xmax_alloc,
                                optin_smem_limit, &S1, 1) ||
        pipe_side_init<SLABBED>(fb0, fbs0, cfg, bound0, xmax_alloc,
                                optin_smem_limit, &S0, 0))
        { rc = -1; goto done; }
    {
        const size_t apply_smem =
            S1.apply_smem > S0.apply_smem ? S1.apply_smem : S0.apply_smem;
        /* MaxDynamicSharedMemorySize belongs to each k_apply specialization.
         * Setting it independently while initializing the two sides is wrong:
         * the second side can lower the limit required by the first. All four
         * of pipe_apply_kern's instances: the launch picks SSTAIL per q and
         * NGATE per side, and setting one this run never launches is harmless. */
        for (int g = 0; g < 2; g++)
            for (int t = 0; t < 2; t++)
                PIPE_CK(cudaFuncSetAttribute(pipe_apply_kern<SLABBED>(g, t),
                    cudaFuncAttributeMaxDynamicSharedMemorySize, (int)apply_smem));
        for (int t = 0; t < 2; t++)
            PIPE_CK(cudaFuncSetAttribute(pipe_apply_kern<SLABBED>(0, t, 1),
                cudaFuncAttributeMaxDynamicSharedMemorySize, (int)apply_smem));
        PIPE_CK(cudaFuncSetAttribute(pipe_apply_kern<SLABBED>(0, 0, 1, 1),
            cudaFuncAttributeMaxDynamicSharedMemorySize, (int)apply_smem));
        PIPE_CK(cudaFuncSetAttribute(pipe_apply_kern<SLABBED>(0, 0, 0, 1),
            cudaFuncAttributeMaxDynamicSharedMemorySize, (int)apply_smem));
        for (int t = 0; t < 2; t++)
            PIPE_CK(cudaFuncSetAttribute(pipe_apply_ovf_kern<SLABBED>(t),
                cudaFuncAttributeMaxDynamicSharedMemorySize, (int)apply_smem));
        /* Apply's blocks per SM, and whether shared memory is what limits
         * them. Losing the third block used to be silent: finding 128's
         * 2,1147+ ran apply 16-18% slower with clean output, and the k_apply
         * comment's budget leaves 48 B with --tiny-table's tables (256 B
         * without). The count is the device's own
         * occupancy calculation, so it holds on every architecture. It covers
         * every instance this run can launch -- both SSTAIL ones, the
         * NGATE pair under --norm-gate, and the NORM_INTERP pair under
         * --norm interp -- and prints the fewest, naming the
         * most when they differ. */
        {
            const int apply_thr = cfg->apply_threads ? cfg->apply_threads : 512;
            int nb = -1, nb_hi = 0, smem_limits = 0;
            for (int g = 0; g <= (cfg->norm_gate ? 1 : 0); g++)
                for (int t = 0; t < 2; t++) {
                    int n = 0, n_nosmem = 0;
                    PIPE_CK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&n,
                        pipe_apply_kern<SLABBED>(g, t), apply_thr, apply_smem));
                    PIPE_CK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&n_nosmem,
                        pipe_apply_kern<SLABBED>(g, t), apply_thr, 0));
                    if (nb < 0 || n < nb) nb = n;
                    if (n > nb_hi) nb_hi = n;
                    smem_limits |= n < n_nosmem;
                }
            if (cfg->norm_mode == NORM_INTERP) {
                for (int t = 0; t < 2; t++) {
                    int n = 0, n_nosmem = 0;
                    PIPE_CK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&n,
                        pipe_apply_kern<SLABBED>(0, t, 1), apply_thr, apply_smem));
                    PIPE_CK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&n_nosmem,
                        pipe_apply_kern<SLABBED>(0, t, 1), apply_thr, 0));
                    if (nb < 0 || n < nb) nb = n;
                    if (n > nb_hi) nb_hi = n;
                    smem_limits |= n < n_nosmem;
                }
                {
                    int n = 0, n_nosmem = 0;
                    PIPE_CK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&n,
                        pipe_apply_kern<SLABBED>(0, 0, 1, 1), apply_thr, apply_smem));
                    PIPE_CK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&n_nosmem,
                        pipe_apply_kern<SLABBED>(0, 0, 1, 1), apply_thr, 0));
                    if (nb < 0 || n < nb) nb = n;
                    if (n > nb_hi) nb_hi = n;
                    smem_limits |= n < n_nosmem;
                }
            }
            {
                int n = 0, n_nosmem = 0;
                PIPE_CK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&n,
                    pipe_apply_kern<SLABBED>(0, 0, 0, 1), apply_thr, apply_smem));
                PIPE_CK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&n_nosmem,
                    pipe_apply_kern<SLABBED>(0, 0, 0, 1), apply_thr, 0));
                if (nb < 0 || n < nb) nb = n;
                if (n > nb_hi) nb_hi = n;
                smem_limits |= n < n_nosmem;
            }
            if (cfg->sparse_apply) {
                for (int t = 0; t < 2; t++) {
                    int n = 0, n_nosmem = 0;
                    PIPE_CK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&n,
                        pipe_apply_ovf_kern<SLABBED>(t), apply_thr, apply_smem));
                    PIPE_CK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&n_nosmem,
                        pipe_apply_ovf_kern<SLABBED>(t), apply_thr, 0));
                    if (nb < 0 || n < nb) nb = n;
                    if (n > nb_hi) nb_hi = n;
                    smem_limits |= n < n_nosmem;
                }
            }
            printf("  apply: %d block%s of %d threads per SM, %zu B shared memory"
                   " each%s", nb, nb == 1 ? "" : "s", apply_thr, apply_smem,
                   smem_limits ? " -- shared memory is the limit" : "");
            if (nb < nb_hi)
                printf(" -- the fewest of its instances; another runs %d", nb_hi);
            printf("\n");
            if (cfg->small_sieve && fbs1 && fbs1->n) {
                const char *no_ph = getenv("PIPE_TEST_NO_PHASE");
                const int ph_disabled = (no_ph && atoi(no_ph) != 0);
                if (cfg->logI <= 16 && cfg->J <= 32768u && !ph_disabled) {
                    printf("  small-sieve thread tier (side 1): Q32 fixed-point"
                           " (per-q fallback if m>65536 or g>256)\n");
                    runlog_note("ss-phase", "Q32 fixed-point (side 1)");
                } else {
                    const char *why = ph_disabled ? "PIPE_TEST_NO_PHASE"
                                    : (cfg->logI > 16 ? "logI > 16" : "J > 32768");
                    printf("  small-sieve thread tier (side 1): magic-multiply (%s)\n", why);
                    runlog_note("ss-phase", "magic-multiply (%s)", why);
                }
            }
            if (cfg->sparse_apply) {
                int sp_nb = -1, sp_hi = 0;
                /* Above logI 16 ONLY the 1-row chunked instance is in the
                 * binary, so querying r == 2 would ask about the same kernel
                 * twice, force sp_nb == sp_hi, and advertise the 2-row 31968 B
                 * figure for an instance that does not exist -- which is the
                 * number a tuning session reads to reason about occupancy. */
                const int sp_rmax =
                    SPARSE_APPLY_LOG_NHALF(cfg->logI) ? 1 : 2;
                for (int r = 1; r <= sp_rmax; r++)
                    for (int t = 0; t < 2; t++) {
                        int n = 0;
                        PIPE_CK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&n,
                            pipe_apply_sparse_kern<SLABBED>(r, t,
                                SPARSE_APPLY_LOG_NHALF(cfg->logI)), 512, 0));
                        if (sp_nb < 0 || n < sp_nb) sp_nb = n;
                        if (n > sp_hi) sp_hi = n;
                    }
                printf("  sparse apply: %d block%s of 512 threads per SM"
                       " (%s B static shared memory%s)",
                       sp_nb, sp_nb == 1 ? "" : "s",
                       sp_rmax == 1 ? "32160" : "32160 / 31968",
                       SPARSE_APPLY_LOG_NHALF(cfg->logI)
                       ? "; rows split into half-row chunks, so logI 17 costs"
                         " no more of it than logI 16" : "");
                if (sp_nb < sp_hi)
                    printf(" -- the fewest of its instances; another runs %d", sp_hi);
                printf("\n");
            }
        }
    }
    VRAM_MARK("factor bases + bitmaps");
    PIPE_CK(cudaMalloc(&d_two, (size_t)nbitword_alloc * 4));
    if (cfg->fill_gate && cfg->fill_gate_shift)
        PIPE_CK(cudaMalloc(&d_gate, (size_t)((nbitword_alloc +
                           (1u << cfg->fill_gate_shift) - 1) >>
                           cfg->fill_gate_shift) * 4));
    if (cfg->fill_gate && cfg->fill_gate_coarse > 0) {
        /* Sized for the resolved D. cfg->fill_gate_coarse is already the
         * FINAL plan's value here (run_pipeline derives the rules from the
         * calibrated plan before dispatch), so this buffer and the fold in
         * pipe_side_sieve_issue cannot disagree about its length. */
        const uint32_t nfw = (nbitword_alloc + (1u << cfg->fill_gate_shift) - 1) >>
                             cfg->fill_gate_shift;
        PIPE_CK(cudaMalloc(&d_gate_c,
                           (size_t)(((nfw + (1u << cfg->fill_gate_coarse) - 1) >>
                                     cfg->fill_gate_coarse) * 4)));
    }
    PIPE_CK(cudaMalloc(&d_n, 8));   /* {survivors, row-0 points dropped} */
    PIPE_CK(cudaMalloc(&d_pre, 8));
    /* Untimed warm-up, n = 0 so it touches nothing. Everything above this line
     * is cudaMalloc/cudaMemcpy, so without it k_transform is the first kernel
     * launched and the one-time CUDA cost -- module load, and on a card with
     * no native cubin the PTX JIT -- lands inside the FIRST q's transform
     * window and is then divided by the band length. At 1340 q that is ~0.15 ms
     * on a 0.954 ms figure; on a 50-q band it is ~4 ms on the same figure.
     * run_bench got this fix (finding 48) and this path, which the RUNBOOK
     * points at as the honest source for transform, did not.
     *
     * Lazy module loading is per-kernel, so this warms k_transform only; fill
     * and apply still pay their own first-launch cost inside q0. They are the
     * reps-stable stages and the cost is one-time either way, but a band short
     * enough to care should be treated as a warm-up run, not a measurement. */
    k_transform<SLABBED, COMPACT><<<blocks, cfg->threads>>>(S1.primes, S1.roots, S1.plat, 0u,
        cfg->logI, cfg->J, 1, 0, 0, 1, S1.d_nproj, S1.d_nlost, S1.walk_cur);
    PIPE_CK(cudaDeviceSynchronize());
    PIPE_CK(cudaGetLastError());
    if (pipe_td_init(&C, fbs1, fbs0, POLY, nbitword_alloc, cfg->logI)) { rc = -1; goto done; }
    VRAM_MARK("trial division context");
    /* The cross-q cofactor queue. Per-q the candidate count is ~1,956, which
     * would run the rho kernel at 3% occupancy; the queue accumulates across
     * special-q and flushes ~67 q worth at a time. With it resident, only the
     * ~2% of records that become relations are read back, and the 295 MB
     * candidate file and its ~3 ms/q of host emission are gone. */
    if (cfg->cofactor && cofq_init(&Q, &QO, CQ_FLUSH,
                                   cfg->cof_meth0, cfg->cof_meth1,
                                   cfg->ecm_b1, cfg->ecm_b2, cfg->ecm_curves,
                                   cfg->cof_abort_side,
                                   cfg->cof_limbs0, cfg->cof_limbs,
                                   cfg->cof_mixed))
        { rc = -1; goto done; }
    if (cfg->cofactor) VRAM_MARK("cofactor queue");
    /* --fill-concurrent's admission check, deliberately LAST.
     *
     * It ran beside the first bucket array at first, and that was wrong: the
     * factor bases, bitmaps, trial-division context and cofactor queue had not
     * been allocated yet, so the check passed on free memory that was already
     * spoken for and the run died at the next cudaMalloc instead. Here the
     * remainder is real. The 512 MB margin then only has to cover the per-q
     * buffers that grow on demand afterwards, measured at ~0.12 GB at 15e --
     * the same margin the first bucket array uses, for the same reason.
     *
     * The second array is deliberately the same `cap` rather than one derived
     * from side 0's own est: a smaller cap for the smaller side would change
     * where k_fill_atomic overflows, which changes which records are dropped,
     * which changes the relations. Sizing each side to its own est is a real
     * saving and a SEPARATE change -- it cannot ride along inside one whose
     * gate is output identity.
     *
     * REFUSED, NOT SILENTLY DROPPED. An operator who passed the flag and got a
     * serial run would quote the timings as concurrent. Same rule as the
     * harness_only list in bench_main. */
    if (cfg->fill_concurrent) {
        /* Charge the cursor array too, not just the bucket. It is small
         * against the margin, but this check exists precisely so the run
         * refuses cleanly instead of dying at the next cudaMalloc, and a
         * check that does not count what the next four lines allocate is
         * the same bug in miniature. */
        const size_t need2 = need + (size_t)nregion_alloc * 4 + 4;
        size_t f2 = 0, t2 = 0;
        PIPE_CK(cudaMemGetInfo(&f2, &t2));
        if (need2 + PIPE_VRAM_MARGIN > f2) {
            fprintf(stderr,
                    "  pipeline: --fill-concurrent needs a second bucket array"
                    " + cursors of %.2f GB and only %.2f GB is free after"
                    " setup.\n"
                    "  Drop the flag, or lower the area (J, then logI).\n",
                    need2 / 1073741824.0, f2 / 1073741824.0);
            if (cfg->probe_stats) cfg->probe_stats->oom = 1;
            rc = -1;
            goto done;
        }
        PIPE_CK(cudaMalloc(&d_bucket_c, need));
        PIPE_CK(cudaMalloc(&d_cursor_c, (size_t)nregion_alloc * 4));
        PIPE_CK(cudaMalloc(&d_overflow_c, 4));
        PIPE_CK(cudaStreamCreate(&st_side[0]));
        PIPE_CK(cudaStreamCreate(&st_side[1]));
        concurrent = 1;
        printf("  --fill-concurrent: a SECOND bucket array (%.2f GB), the two"
               " sides on two streams\n", need / 1073741824.0);
        printf("  NOTE: per-side fill/apply times now OVERLAP; the band report"
               " subtracts the overlap\n");
        VRAM_MARK("second bucket array");
    }
    /* --q-pipeline's admission check, after every other allocation for the
     * same reason as --fill-concurrent's above: free memory is only real once
     * the factor bases, TD context and cofactor queue are resident.
     *
     * It needs a second copy of what the next q's k_transform writes while
     * this q's resieve still reads it: plat for every bucketed entry and
     * rowrt for the row tier. On a slabbed plan, where the next SLAB is also
     * sieved under this slab's TD, a third walk-cursor buffer per entry
     * (walk_spare; see pside_rotate_walk). NOT a second bucket array --
     * sieves stay ordered on one stream, so the next fill starts only after
     * this apply is done with the buckets.
     *
     * SINGLE-QUEUED, NOT REFUSED, when it does not fit: the flag asks for a
     * speed-up, and a job that runs today must keep running. The banner and
     * the run log say which happened. */
    if (cfg->q_pipeline) {
        char why[160] = "";
        size_t extra = 0;
        for (int side = 0; side < 2; side++) {
            const side_t *S = side ? &S1 : &S0;
            extra += (size_t)S->nfb * sizeof(plat_entry_t) + (size_t)S->nrow_fill * 4;
            if (SLABBED) extra += (size_t)S->nfb * sizeof(walk_cur_t);
        }
        /* bench_main refuses these combinations on the command line; a caller
         * reaching this public entry point another way gets the same answer
         * as every other exclusion here, one q at a time. */
        if (concurrent || cfg->qspan) {
            snprintf(why, sizeof why, "%s excludes it",
                     concurrent ? "--fill-concurrent" : "--qspan");
        } else {
            size_t f3 = 0, t3 = 0;
            PIPE_CK(cudaMemGetInfo(&f3, &t3));
            if (extra + PIPE_VRAM_MARGIN > f3)
                snprintf(why, sizeof why, "it needs %.2f GB more and %.2f GB"
                         " is free", extra / 1073741824.0, f3 / 1073741824.0);
        }
        if (!why[0]) {
            /* An allocation that fails AFTER the check passed -- another
             * process took the memory, or (WSL2) the driver's free figure was
             * optimistic -- is not a reason to fail a band that runs
             * single-queued. Undo the partial set, clear the error (an
             * out-of-memory status is not sticky) and fall back. */
            cudaError_t e = cudaSuccess;
            for (int side = 0; side < 2 && e == cudaSuccess; side++) {
                side_t *S = side ? &S1 : &S0;
                e = cudaMalloc(&S->plat_alt, (size_t)S->nfb * sizeof(plat_entry_t));
                if (e == cudaSuccess && S->nrow_fill)
                    e = cudaMalloc(&S->rowrt_alt, (size_t)S->nrow_fill * 4);
                if (e == cudaSuccess && SLABBED)
                    e = cudaMalloc(&S->walk_spare,
                                   (size_t)S->nfb * sizeof(walk_cur_t));
            }
            if (e == cudaSuccess)
                e = cudaStreamCreateWithFlags(&st_sv, cudaStreamNonBlocking);
            if (e != cudaSuccess) {
                cudaGetLastError();
                for (int side = 0; side < 2; side++) {
                    side_t *S = side ? &S1 : &S0;
                    cudaFree(S->plat_alt);   S->plat_alt = NULL;
                    cudaFree(S->rowrt_alt);  S->rowrt_alt = NULL;
                    cudaFree(S->walk_spare); S->walk_spare = NULL;
                }
                if (st_sv) { cudaStreamDestroy(st_sv); st_sv = 0; }
                snprintf(why, sizeof why, "allocating it failed (%s)",
                         cudaGetErrorString(e));
            }
        }
        if (why[0]) {
            printf("  --q-pipeline: staying single-queued, because %s\n", why);
            runlog_note("q-pipeline", "single-queued: %s", why);
        } else {
            qpipe = 1;
            /* Under --q-pipeline, cap k_resieve_scatter_coarse to 2 blocks/SM
             * (1024 threads/SM, 32-64 KB SMEM) so k_apply_sparse (512 threads,
             * ~32 KB SMEM) can co-reside on every 1536-thread SM instead of
             * stalling behind 3-block resieve waves (row 68; thread-slot bound
             * even at 2^28's 16 KB SMEM). Single-queued keeps full occupancy. */
            if (C.rs_nsm > 0) {
                const int cap2 = C.rs_nsm * 2;
                if (C.rs_blocks[0] > cap2) C.rs_blocks[0] = cap2;
                if (C.rs_blocks[1] > cap2) C.rs_blocks[1] = cap2;
            }
            if (SLABBED)
                printf("  --q-pipeline: each slab's sieve under the previous"
                       " slab's trial division, across q too; a second"
                       " transform set and a third walk-cursor set (%.2f GB)\n",
                       extra / 1073741824.0);
            else
                printf("  --q-pipeline: two special-q in flight, a second"
                       " transform set (%.2f GB)\n", extra / 1073741824.0);
            printf("  NOTE: stage times now include sharing the card with the"
                   " other q; only wall clock per q is additive, and"
                   " `unaccounted` and GPU-accounted / wall are not reported\n");
            runlog_note("q-pipeline", "%s, +%.2f GB",
                        SLABBED ? "slabs and q overlapped" : "two q in flight",
                        extra / 1073741824.0);
            if (!cfg->td_ahead)
                printf("  --no-td-ahead: trial division's record pass and"
                       " enqueue wait for the host's count\n");
            VRAM_MARK("q-pipeline transform set");
        }
    } else {
        runlog_note("q-pipeline", "off");
    }
    /* --fill-ahead: a second bucket array, cursors and overflow word, a
     * stream and six events. One slab per q only: a slabbed q's later slabs
     * would need the walk cursors and per-q tables the ahead fill's q has
     * already moved on (finding 120's lead 1b, the same obstacle). Off, not
     * refused, when it cannot run, like --q-pipeline. */
    if (cfg->fill_ahead) {
        char why[160] = "";
        /* the second bucket array, and a third transform set per side */
        size_t extra = need + (size_t)nregion_alloc * 4 + 4;
        for (int side = 0; side < 2; side++) {
            const side_t *S = side ? &S1 : &S0;
            extra += (size_t)S->nfb * sizeof(plat_entry_t) + (size_t)S->nrow_fill * 4;
        }
        if (!qpipe) {
            snprintf(why, sizeof why, "the pipeline is single-queued");
        } else if (SLABBED) {
            snprintf(why, sizeof why, "this plan has several slabs per q");
        } else {
            size_t f4 = 0, t4 = 0;
            PIPE_CK(cudaMemGetInfo(&f4, &t4));
            if (extra + PIPE_VRAM_MARGIN > f4)
                snprintf(why, sizeof why, "it needs %.2f GB more and %.2f GB"
                         " is free", extra / 1073741824.0, f4 / 1073741824.0);
        }
        if (!why[0]) {
            cudaError_t e = cudaMalloc(&d_bucket_fa, need);
            if (e == cudaSuccess) e = cudaMalloc(&d_cursor_fa, (size_t)nregion_alloc * 4);
            if (e == cudaSuccess) e = cudaMalloc(&d_overflow_fa, 4);
            if (e == cudaSuccess) e = cudaStreamCreateWithFlags(&st_fa, cudaStreamNonBlocking);
            if (e == cudaSuccess) {
                int pri_least = 0, pri_greatest = 0;
                e = cudaDeviceGetStreamPriorityRange(&pri_least, &pri_greatest);
                if (e == cudaSuccess)
                    e = cudaStreamCreateWithPriority(&st_rs, cudaStreamNonBlocking,
                                                     pri_greatest);
            }
            for (int w = 0; w < 2 && e == cudaSuccess; w++) {
                e = cudaEventCreate(&fa_t0[w]);
                if (e == cudaSuccess) e = cudaEventCreate(&fa_t1[w]);
                if (e == cudaSuccess)
                    e = cudaEventCreateWithFlags(&ws_free[w], cudaEventDisableTiming);
            }
            for (int side = 0; side < 2 && e == cudaSuccess; side++) {
                side_t *S = side ? &S1 : &S0;
                S->xplat[0] = S->plat;   S->xplat[1] = S->plat_alt;
                S->xrowrt[0] = S->rowrt; S->xrowrt[1] = S->rowrt_alt;
                S->xev0[0] = S->ev[0];   S->xev4[0] = S->ev[4];
                e = cudaMalloc(&S->xplat[2], (size_t)S->nfb * sizeof(plat_entry_t));
                if (e == cudaSuccess && S->nrow_fill)
                    e = cudaMalloc(&S->xrowrt[2], (size_t)S->nrow_fill * 4);
                for (int t = 1; t < 3 && e == cudaSuccess; t++) {
                    e = cudaEventCreate(&S->xev0[t]);
                    if (e == cudaSuccess) e = cudaEventCreate(&S->xev4[t]);
                }
            }
            if (e != cudaSuccess) {
                /* Undo the partial set, as --q-pipeline's fallback above
                 * does: the band runs without it, and a stream left in
                 * st_fa would still take every k_transform */
                cudaGetLastError();
                pside_release_sets(&S1); pside_release_sets(&S0);
                cudaFree(d_bucket_fa);   d_bucket_fa = NULL;
                cudaFree(d_cursor_fa);   d_cursor_fa = NULL;
                cudaFree(d_overflow_fa); d_overflow_fa = NULL;
                if (st_fa) { cudaStreamDestroy(st_fa); st_fa = 0; }
                if (st_rs) { cudaStreamDestroy(st_rs); st_rs = 0; }
                for (int w = 0; w < 2; w++) {
                    if (fa_t0[w]) { cudaEventDestroy(fa_t0[w]); fa_t0[w] = NULL; }
                    if (fa_t1[w]) { cudaEventDestroy(fa_t1[w]); fa_t1[w] = NULL; }
                    if (ws_free[w]) { cudaEventDestroy(ws_free[w]); ws_free[w] = NULL; }
                }
                snprintf(why, sizeof why, "allocating it failed (%s)",
                         cudaGetErrorString(e));
            }
        }
        if (why[0]) {
            printf("  --fill-ahead: off, because %s\n", why);
            runlog_note("fill-ahead", "off: %s", why);
        } else {
            fa = 1;
            printf("  --fill-ahead: the q after next prepared during this q's TD,"
                   " its transforms and side-1 fill beside the next q's sieve;"
                   " a second bucket array and a third transform set (%.2f GB)\n",
                   extra / 1073741824.0);
            runlog_note("fill-ahead", "on, +%.2f GB", extra / 1073741824.0);
            VRAM_MARK("fill-ahead bucket array");
        }
    }
    /* Confined 1-wave grid and dedicated work-stealing counter for slabbed
     * gated side-0 fill (k_fill_s0_dyn). 8 blocks/SM x 128 threads on cards
     * with >= 1536 threads/SM (67% occupancy, leaving 512 threads + 24K regs
     * + 100 KB SMEM/SM free so stream-0 TD co-resides inside fill_s0); 4
     * blocks/SM on 1024-thread SMs (Turing). Dedicated 4-byte counter so it
     * never aliases TD's C.d_rs_next on stream 0. */
    if constexpr (SLABBED) {
        if (cfg->fill_s0_dyn && cfg->fill_gate && !concurrent) {
            int s0_dev = 0, s0_nsm = 0, s0_maxthr = 0;
            if (cudaGetDevice(&s0_dev) == cudaSuccess &&
                cudaDeviceGetAttribute(&s0_nsm, cudaDevAttrMultiProcessorCount,
                                       s0_dev) == cudaSuccess &&
                cudaDeviceGetAttribute(&s0_maxthr, cudaDevAttrMaxThreadsPerMultiProcessor,
                                       s0_dev) == cudaSuccess &&
                s0_nsm > 0) {
                if (cudaMalloc(&d_s0_next, 4) == cudaSuccess) {
                    s0_grid = (uint32_t)s0_nsm * ((s0_maxthr >= 1536) ? 8u : 4u);
                } else {
                    cudaGetLastError();
                    d_s0_next = NULL;
                }
            } else {
                cudaGetLastError();
            }
        }
    }
    /* --resieve-scan (finding 118): side 0's fill stores each record's
     * factor-base index at the record's own slot of an array laid out as the
     * bucket array, so every record it stores has an index slot, and
     * k_record_scan copies the pairs into a list that grows on demand. Half
     * the bucket capacity a region, as it was, overflowed in 28 of 40 of
     * 2,1147+'s slabs (its fullest side-0 regions hold 86% of a row's
     * capacity); the row-class layout's saving pays for the full size
     * (finding 132). --resieve-scan-cap N is a test knob: only a region's
     * first N slots get an index, which drives the walk fallback as N slots
     * a region did. Like --q-pipeline, OFF rather than refused when it does
     * not fit: side 0 is then walked, as it always was.
     *
     * On slabbed gated side-0 fills with --fill-u2 (default), no row tier and
     * unbounded index, free VRAM also upgrades the index allocation to 2x
     * (interleaved uint2 {rec, fbi}, one 8-byte store per hit instead of two
     * 4-byte stores). As an optional claim it always requires 2*PIPE_VRAM_MARGIN
     * (matching --slab-fill-ahead below), plus --slab-fill-ahead's footprint
     * and 16 MiB slack for alignment/small allocations when --slab-fill-ahead
     * is enabled, so u2 can never crowd out --slab-fill-ahead or TD growth. */
    if (cfg->resieve_scan) {
        char why[160] = "";
        rs_icap = cfg->resieve_scan_cap ? cfg->resieve_scan_cap : UINT32_MAX;
        rs_pcap = cfg->resieve_scan_pairs ? cfg->resieve_scan_pairs : PIPE_RS_PAIRS_INIT;
        size_t ineed = need;
        /* ... + the 3-word rscan buffer below. Paired with the
         * cudaMalloc: a word added there belongs here too. */
        const size_t pneed = (size_t)rs_pcap * 8 + 12;
        /* both side-0 walk kernels have a uint2 form, so the kernel choice
         * (--fill-s0-dyn, or its device fallback) does not enter */
        const int can_s0_u2 = SLABBED && cfg->fill_u2 && rs_icap == UINT32_MAX &&
                              S0.nrow_fill == 0;
        const size_t u2_slack = 16u * 1024u * 1024u;
        const size_t u2_reserve = (SLABBED && cfg->slab_fill_ahead > 0 && qpipe && !fa)
            ? (need + (size_t)nregion_alloc * 4 + 4 + (size_t)S1.nfb * sizeof(walk_cur_t) +
               u2_slack + 2 * (size_t)PIPE_VRAM_MARGIN)
            : (2 * (size_t)PIPE_VRAM_MARGIN);
        if (concurrent || !cfg->fill_gate) {
            snprintf(why, sizeof why, "it needs the fill gate");
        } else {
            size_t f4 = 0, t4 = 0;
            PIPE_CK(cudaMemGetInfo(&f4, &t4));
            if (can_s0_u2 && 2 * need + pneed + u2_reserve <= f4) {
                rs_u2 = 1;
                ineed = 2 * need;
            } else if (ineed + pneed + PIPE_VRAM_MARGIN > f4) {
                snprintf(why, sizeof why, "it needs %.2f GB more and %.2f GB"
                         " is free", (ineed + pneed) / 1073741824.0,
                         f4 / 1073741824.0);
            }
        }
        if (!why[0]) {
            /* as for --q-pipeline: a failure after the check passed falls
             * back instead of failing the band. If a 2x interleaved attempt
             * fails at any allocation (including rp_x/rp_p/d_rsc/events after
             * d_ridx succeeded), free the partial set and retry once at 1x. */
            cudaError_t e = cudaSuccess;
            for (int attempt = 0; attempt < 2; attempt++) {
                e = cudaMalloc(&d_ridx, ineed);
                if (e == cudaSuccess) e = cudaMalloc(&rp_x, (size_t)rs_pcap * 4);
                if (e == cudaSuccess) e = cudaMalloc(&rp_p, (size_t)rs_pcap * 4);
                if (e == cudaSuccess) e = cudaMalloc(&d_rsc, 12);
                if (e == cudaSuccess) e = cudaEventCreate(&escan);
                if (e == cudaSuccess) e = cudaEventCreate(&escan0);
                if (e == cudaSuccess) break;
                cudaGetLastError();
                cudaFree(d_ridx); cudaFree(rp_x); cudaFree(rp_p); cudaFree(d_rsc);
                d_ridx = rp_x = rp_p = d_rsc = NULL;
                if (escan) { cudaEventDestroy(escan); escan = NULL; }
                if (escan0) { cudaEventDestroy(escan0); escan0 = NULL; }
                if (!rs_u2) break;
                rs_u2 = 0;
                ineed = need;
            }
            if (e != cudaSuccess)
                snprintf(why, sizeof why, "allocating it failed (%s)",
                         cudaGetErrorString(e));
        }
        if (why[0]) {
            printf("  --resieve-scan: side 0 is walked, because %s\n", why);
            runlog_note("resieve-scan", "off: %s", why);
        } else {
            char capped[80] = "";
            rs_on = rs_granted = 1;
            if (cfg->resieve_scan_cap)
                snprintf(capped, sizeof capped, ", %u slots a region at most"
                         " (--resieve-scan-cap)", rs_icap);
            printf("  --resieve-scan: side 0 resieved from its own records;"
                   " %s%s, %.2f GB, pair list %u\n",
                   rs_u2 ? "interleaved record+index array"
                         : "index in the bucket array's layout",
                   capped, ineed / 1073741824.0, rs_pcap);
            runlog_note("resieve-scan", "on, %s%s, +%.2f GB",
                        rs_u2 ? "interleaved record+index" : "index as the buckets",
                        capped, (ineed + pneed) / 1073741824.0);
            VRAM_MARK(rs_u2 ? "side-0 record+index (uint2)" : "side-0 record index");
        }
    } else {
        runlog_note("resieve-scan", "off");
    }
    /* --slab-fill-ahead: a second bucket array, its cursors and overflow
     * word, a fourth side-1 walk-cursor buffer, a stream of the greatest
     * priority and two pairs of timing events. After --resieve-scan, so the
     * options already measured keep their claim on the memory. Off, not
     * refused, when it cannot run, like --fill-ahead. It asks for twice the
     * usual margin: what is allocated after it (trial division's buffers grow
     * at the first q, fatally if that fails) has only the margin left, and an
     * optional claim should not be what takes it. That growth was 0.03 GB at
     * I16 on the NFS@Home job, against 0.5 GB of margin.
     *
     * Its grid: SLAB_FILL_BLOCKS_DEFAULT per SLAB_FILL_DEFAULT_SMS SMs, scaled
     * by this card's count, since it is a count of slots per SM (finding 160);
     * --slab-fill-blocks overrides. */
    if (cfg->slab_fill_ahead > 0) {
        char why[160] = "";
        const size_t extra = need + (size_t)nregion_alloc * 4 + 4 +
                             (size_t)S1.nfb * sizeof(walk_cur_t);
        int sdev = 0, nsm = 0;
        if (!SLABBED) {
            snprintf(why, sizeof why, "this plan has one slab per q (that is"
                     " --fill-ahead's)");
        } else if (!qpipe) {
            snprintf(why, sizeof why, "the pipeline is single-queued");
        } else if (fa) {
            /* never: --fill-ahead is one slab's. Kept as a check, because
             * issue_side1 and the record scan's stream assume it (below). */
            snprintf(why, sizeof why, "--fill-ahead is on too (internal)");
        } else if (cudaGetDevice(&sdev) != cudaSuccess ||
                   cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount,
                                          sdev) != cudaSuccess || nsm <= 0) {
            cudaGetLastError();
            snprintf(why, sizeof why, "the card's SM count could not be read");
        } else {
            size_t f5 = 0, t5 = 0;
            /* ROW 88: PRICE --sym's CLAIM HERE AND STAND DOWN IN ITS FAVOUR.
             * --sym's grant is taken well below this one and declines ITSELF
             * rather than failing, so without this term a card that fits only
             * one of the two keeps --slab-fill-ahead (worth -7.6% on the job
             * finding 199 measured) and loses --sym (-16.9%) -- the smaller
             * win, chosen silently, with both default-on on sm_120 and nothing
             * in the command line to show for it. That inversion appeared the
             * moment row 88 stopped the two being exclusive.
             *
             * The arithmetic is duplicated from the --sym block rather than
             * shared because that block allocates host arrays as it walks the
             * slabs and this gate must allocate nothing; keep the two in step
             * (symcheck's VRAM arm runs the pair). */
            size_t symneed = 0;
            if (cfg->sym && cfg->sym_have && cfg->sq_side == 1) {
                const uint32_t sns = slab_plan->nslab;
                for (uint32_t sl = 0; sl < sns; sl++)
                    symneed += (size_t)(I * slab_rows_at(slab_plan, cfg->J, sl)) >> 5;
                symneed *= 4;
                if (SLABBED && sns > 1)
                    /* sizeof(uint32_t), NOT sizeof(walk_cur_t): the snapshot
                     * is packed to 4 B/entry by k_sym_walk_pack. Pricing it at
                     * walk_cur_t's 8 here would overstate --sym's claim by
                     * nslab x nfb x 4 -- 1.27 GB at 16 slabs -- and stand this
                     * grant down for room that --sym does not actually take. */
                    symneed += (size_t)sns * S1.nfb * sizeof(uint32_t);
            }
            PIPE_CK(cudaMemGetInfo(&f5, &t5));
            if (extra + symneed + 2 * (size_t)PIPE_VRAM_MARGIN > f5)
                snprintf(why, sizeof why, "it needs %.2f GB more%s, with twice"
                         " the usual margin, and %.2f GB is free",
                         extra / 1073741824.0,
                         symneed ? " beside --sym's orbit snapshot, which has"
                                   " priority" : "",
                         f5 / 1073741824.0);
        }
        if (!why[0]) {
            /* as for --q-pipeline: a failure after the check passed falls
             * back instead of failing the band */
            cudaError_t e = cudaMalloc(&d_bucket_fa, need);
            if (e == cudaSuccess) e = cudaMalloc(&d_cursor_fa, (size_t)nregion_alloc * 4);
            if (e == cudaSuccess) e = cudaMalloc(&d_overflow_fa, 4);
            if (e == cudaSuccess)
                e = cudaMalloc(&S1.walk_x, (size_t)S1.nfb * sizeof(walk_cur_t));
            if (e == cudaSuccess) {
                int pri_least = 0, pri_greatest = 0;
                e = cudaDeviceGetStreamPriorityRange(&pri_least, &pri_greatest);
                if (e == cudaSuccess)
                    e = cudaStreamCreateWithPriority(&st_sfa, cudaStreamNonBlocking,
                                                     pri_greatest);
            }
            for (int w = 0; w < 2 && e == cudaSuccess; w++) {
                e = cudaEventCreate(&fa_t0[w]);
                if (e == cudaSuccess) e = cudaEventCreate(&fa_t1[w]);
            }
            if (e == cudaSuccess) e = cudaEventCreate(&sfa_tr0);
            if (e == cudaSuccess) e = cudaEventCreate(&sfa_tr1);
            if (e != cudaSuccess) {
                cudaGetLastError();
                cudaFree(d_bucket_fa);   d_bucket_fa = NULL;
                cudaFree(d_cursor_fa);   d_cursor_fa = NULL;
                cudaFree(d_overflow_fa); d_overflow_fa = NULL;
                cudaFree(S1.walk_x);     S1.walk_x = NULL;
                if (st_sfa) { cudaStreamDestroy(st_sfa); st_sfa = 0; }
                for (int w = 0; w < 2; w++) {
                    if (fa_t0[w]) { cudaEventDestroy(fa_t0[w]); fa_t0[w] = NULL; }
                    if (fa_t1[w]) { cudaEventDestroy(fa_t1[w]); fa_t1[w] = NULL; }
                }
                if (sfa_tr0) { cudaEventDestroy(sfa_tr0); sfa_tr0 = NULL; }
                if (sfa_tr1) { cudaEventDestroy(sfa_tr1); sfa_tr1 = NULL; }
                snprintf(why, sizeof why, "allocating it failed (%s)",
                         cudaGetErrorString(e));
            }
        }
        if (why[0]) {
            printf("  --slab-fill-ahead: off, because %s%s\n", why,
                   cfg->slab_fill_saved ? "; saved setting" : "");
            runlog_note("slab-fill-ahead", "off: %s%s", why,
                        cfg->slab_fill_saved ? "; saved setting" : "");
        } else {
            sfa = 1;
            sfa_blocks = cfg->slab_fill_blocks ? cfg->slab_fill_blocks
                : (int)(((long long)SLAB_FILL_BLOCKS_DEFAULT * nsm +
                         SLAB_FILL_DEFAULT_SMS / 2) / SLAB_FILL_DEFAULT_SMS);
            if (sfa_blocks < 1) sfa_blocks = 1;
            /* The across-q clause is CONDITIONAL as of row 88: it does not run
             * once --sym is granted, and that grant happens below this point,
             * so the most this banner can say is "unless". The definite
             * statement is printed from the grant itself.
             *
             * It stays inside the `.*` that tune.sh:570 and tunedgate.sh
             * (139/147/155/157) match between "each later slab" and
             * "N x M at the greatest priority" -- keep it there, or those five
             * parsers stop finding the grid. */
            printf("  --slab-fill-ahead: each later slab's side-1 fill beside the"
                   " previous slab's side-1 apply%s,"
                   " %d x %d at the greatest"
                   " priority%s; a second bucket array and a fourth side-1"
                   " walk-cursor buffer (%.2f GB)%s\n",
                   (cfg->sym && cfg->sym_have && cfg->sq_side == 1)
                       ? ", and -- unless the --sym grant below succeeds, which"
                         " turns this half off -- the next q's side-1 transform"
                         " and slab-0 fill beside this q's last"
                       : ", and the next q's side-1 transform and slab-0 fill"
                         " beside this q's last",
                   sfa_blocks,
                   FILL_THREADS_DEFAULT,
                   !cfg->slab_fill_blocks ? "" :
                   cfg->slab_fill_saved ? " [tuned]" : " [--slab-fill-blocks]",
                   extra / 1073741824.0,
                   cfg->slab_fill_default ? "; this card's default" :
                   cfg->slab_fill_saved ? "; saved setting" : "");
            if (cfg->fill_rows)
                printf("  --slab-fill-ahead: the row tier (--fill-rows %d) runs at"
                       " its own full grid in the ahead fill, not confined; not"
                       " timed\n", cfg->fill_rows);
            runlog_note("slab-fill-ahead", "on%s, %d x %d on %d SMs, +%.2f GB",
                        cfg->slab_fill_default ? " (this card's default)" :
                        cfg->slab_fill_saved ? " (saved setting)" : "",
                        sfa_blocks, FILL_THREADS_DEFAULT, nsm,
                        extra / 1073741824.0);
            VRAM_MARK("slab fill-ahead bucket array");
        }
    } else if (cfg->slab_fill_default && SLABBED && qpipe) {
        /* where it could run: say why it does not, and how to try it */
        printf("  --slab-fill-ahead: off, this card's default: on by default"
               " only on sm_120 (Blackwell) with no row tier, where it was"
               " timed; --slab-fill-ahead to use it, bench/tune.sh to time"
               " it\n");
        runlog_note("slab-fill-ahead", "off: this card's default");
    } else if (cfg->slab_fill_saved && SLABBED && qpipe) {
        printf("  --slab-fill-ahead: off (saved setting)\n");
        runlog_note("slab-fill-ahead", "off (saved setting)");
    } else {
        runlog_note("slab-fill-ahead", "off");
    }
    /* --cof-async: deliberately AFTER every sieve admission check
     * (--fill-concurrent, --q-pipeline, --fill-ahead, --resieve-scan,
     * --slab-fill-ahead), so ~88 MB of flush overlap can never refuse a
     * --fill-concurrent run or force --q-pipeline single-queued on a tight
     * card. Also checks PIPE_VRAM_MARGIN so it never eats into the per-q
     * growth headroom. Default degrades cleanly to inline; explicit
     * --cof-async refuses rather than quietly running serial. */
    if (cof_async) {
        const size_t spare_need = cofq_spare_bytes(&Q);
        size_t f6 = 0, t6 = 0;
        const char *fail_why = NULL;
        int irc = 0;
        PIPE_CK(cudaMemGetInfo(&f6, &t6));
        if (spare_need + PIPE_VRAM_MARGIN > f6) {
            irc = -1;
            fail_why = "the second cofactor queue does not fit";
        } else {
            irc = cofq_init_spare(&A.spare, &Q);
            if (irc) fail_why = "the second cofactor queue does not fit";
        }
#ifdef PIPE_COF_ASYNC_NO_SPARE
        /* Gate hook (`make DEFS=-DPIPE_COF_ASYNC_NO_SPARE`) to exercise both
         * fallback/refusal paths on cards with plenty of VRAM. */
        if (!irc) cofq_free(&A.spare, NULL);
        irc = -1;
        fail_why = "the second cofactor queue does not fit";
#endif
        if (!irc) {
            int plo = 0, phi = 0;
            /* Least priority so the q loop's kernels win any freed SM; on
             * current CUDA parts leastPriority is 0 (the default), so this
             * ties rather than yields today. Non-blocking is load-bearing: a
             * blocking stream implicitly syncs with the legacy default stream
             * the q loop uses and would erase the overlap. */
            cudaError_t se = cudaDeviceGetStreamPriorityRange(&plo, &phi);
            if (se == cudaSuccess)
                se = cudaStreamCreateWithPriority(&A.stream,
                                                  cudaStreamNonBlocking, plo);
            if (se != cudaSuccess) {
                (void)cudaGetLastError();
                cofq_free(&A.spare, NULL);
                if (A.stream) { cudaStreamDestroy(A.stream); A.stream = 0; }
                irc = -1;
                fail_why = "creating the flush stream failed";
            }
        }
        if (!irc && cofa_init_worker(&A)) {
            cofq_free(&A.spare, NULL);
            if (A.stream) { cudaStreamDestroy(A.stream); A.stream = 0; }
            irc = -1;
            fail_why = "starting the flush worker thread failed";
        }
        if (irc) {
            if (cfg->cof_async_set) {
                fprintf(stderr, "--cof-async: %s; rerun without it to flush"
                        " inline\n", fail_why);
                rc = -1; goto done;
            }
            printf("  cofactor queue: inline -- %s (--no-cof-async to silence"
                   " this)\n", fail_why);
            cof_async = 0;
        } else {
            VRAM_MARK("cofactor queue, spare buffers");
            printf("  cofactor queue: async, double-buffered (--no-cof-async: inline)\n");
        }
    } else if (cfg->cofactor) {
        printf("  cofactor queue: inline (--no-cof-async)\n");
    }
    /* --sym: room to keep one leader's algebraic sieve for its orbit.
     *
     * Taken last, out of what is left after every other grant, and DROPPED
     * rather than fatal if it does not fit -- the band then sieves every q in
     * full, which is the same band, only slower.  NOTE THE GRANT ORDER: this
     * is taken AFTER --slab-fill-ahead's second workspace and walk_x, so on a
     * card tight enough for only one of the two it is --sym that stands down
     * -- and --sym is much the bigger win (finding 199 prices both).  Check
     * the banner on the largest jobs before assuming the pair fits.
     *
     * --fill-ahead and --fill-concurrent are refused rather than worked
     * around, for two DIFFERENT reasons: --fill-ahead rotates side 1's
     * transform SET at the q boundary (next_set/use_set, which ignores the
     * follower test pside_swap_alt carries), so a follower would read its own
     * plattices instead of its leader's; --fill-concurrent issues side 0
     * before side 1's bitmap exists, and a follower has no side 1 to gate on.
     * bench_main turns those two off when --sym is in play, so reaching here
     * with either on is an internal error, not a user error.
     *
     * --slab-fill-ahead IS allowed as of row 88, and the reason it can be is
     * narrow: its within-q ahead fill is the same q's OWN side-1 fill, issued
     * early from a copy of the side, so it is also the right place to take
     * the follower's walk snapshot -- see slab_fill_ahead below.  Its ACROSS-q
     * variant is a different q's fill and stays off under --sym; the call
     * site says why. */
    if (cfg->sym && cfg->sym_have && cfg->sq_side == 1) {
        if (fa || concurrent) {
            fprintf(stderr, "  internal error: --sym with --fill-ahead"
                    " or --fill-concurrent still on\n");
            rc = -1;
            goto done;
        }
        {
            const uint32_t ns = slab_plan->nslab;
            size_t words = 0, wneed = 0, f6 = 0, t6 = 0;
            sym_soff = (uint32_t *)calloc(ns, sizeof(uint32_t));
            sym_nsurv = (uint32_t *)calloc(ns, sizeof(uint32_t));
            if (!sym_soff || !sym_nsurv) { rc = -1; goto done; }
            for (uint32_t sl = 0; sl < ns; sl++) {
                sym_soff[sl] = (uint32_t)words;
                words += (size_t)(I * slab_rows_at(slab_plan, cfg->J, sl)) >> 5;
            }
            /* Only a slabbed plan needs the cursors, and only a MULTI-slab
             * one: at one slab nothing rotates S1.walk_cur between the
             * leader's fill and the follower's resieve -- the fill writes
             * walk_next, and a follower skips both pside_swap_alt and
             * pside_rotate_walk -- so S1 still holds the leader's cursors.
             * Above one slab it does not: S1.walk_cur has been rotated to the
             * last slab's, and each slab needs the cursors IT started from. */
            if (SLABBED && ns > 1)
                /* sizeof(*sym_walk) == 4 unconditionally now. It used to track
                 * pl_traits' COMPACT-dependent walk_t; the snapshot is packed
                 * instead, so this must agree with the VRAM guard above and
                 * with k_sym_walk_pack's destination stride. */
                wneed = (size_t)ns * S1.nfb * sizeof(*sym_walk);
            if (cudaMemGetInfo(&f6, &t6) != cudaSuccess) {
                cudaGetLastError();
                f6 = 0;
            }
            const size_t need6 = words * 4 + wneed;
            /* 2*PIPE_VRAM_MARGIN, not 1 as upstream has it. This is an
             * OPTIONAL claim taken after all one-time setup -- it declines
             * itself rather than failing -- and this tree's rule for those is
             * two margins (see --resieve-scan above and --slab-fill-ahead
             * below), because trial division's buffers grow at the FIRST Q,
             * fatally if that allocation fails. One margin would let --sym
             * take memory that TD growth then cannot have, turning a run that
             * would have completed without it into a first-q failure instead
             * of a declined --sym. Upstream carries 1 + pipe_inst_reserve()
             * instead; that reserve is the VRAM --instances siblings have
             * claimed, a feature NOT ported here (row 84), so the term is
             * identically zero -- restore it alongside the second margin when
             * that row lands, or this check will hand one instance memory
             * another has already reserved. */
            if (need6 + 2 * (size_t)PIPE_VRAM_MARGIN > f6) {
                printf("  --sym: off, because keeping one orbit's algebraic"
                       " sieve needs %.2f GB and %.2f GB is free\n",
                       need6 / 1073741824.0, f6 / 1073741824.0);
                runlog_note("sym", "off: needs %.2f GB, %.2f GB free",
                            need6 / 1073741824.0, f6 / 1073741824.0);
            } else {
                cudaError_t e = cudaMalloc(&sym_surv, words * 4);
                if (e == cudaSuccess && wneed)
                    e = cudaMalloc(&sym_walk, wneed);
                if (e != cudaSuccess) {
                    cudaGetLastError();
                    cudaFree(sym_surv); sym_surv = NULL;
                    cudaFree(sym_walk); sym_walk = NULL;
                    printf("  --sym: off, because allocating %.2f GB failed"
                           " (%s)\n", need6 / 1073741824.0, cudaGetErrorString(e));
                    runlog_note("sym", "off: allocation failed");
                } else {
                    sym_on = 1;
                    /* 2.27 GB at 16 slabs, 3.54 before the pack -- the single
                     * biggest line in the report, and it was absent from it. */
                    VRAM_MARK("sym orbit snapshot");
                    printf("  --sym: %s algebraic polynomial -- one algebraic"
                           " sieve per orbit of special-q, %.2f GB\n",
                           sym_name(cfg->sym_have), need6 / 1073741824.0);
                    printf("  --sym: a follower is sieved on the leader's basis"
                           " MAPPED, so this band's (a,b) are not those of a"
                           " --no-sym run\n");
                    runlog_note("sym", "on: %s, %.2f GB, %u slab(s)",
                                sym_name(cfg->sym_have), need6 / 1073741824.0, ns);
                    /* Row 88: said here rather than in --slab-fill-ahead's own
                     * banner above, because that one prints BEFORE this grant
                     * and the grant can still decline -- in which case the
                     * across-q fill does run and the banner would have lied. */
                    if (sfa) {
                        printf("  --slab-fill-ahead: within-q only under --sym"
                               " -- each leader's slabs 0 and 1 fill inline, the"
                               " across-q fill is off (its q may be a follower,"
                               " which has no side-1 sieve)\n");
                        runlog_note("slab-fill-ahead", "within-q only (--sym)");
                    }
                    /* Said out loud, because the band report of a control run
                     * reads "0 shared, N leader(s), M not shared" -- which is
                     * also what a BROKEN --sym run would report, and the two
                     * must not be confusable in a log. */
                    if (!cfg->sym_reuse) {
                        printf("  --sym-no-reuse: the control -- orbits grouped"
                               " and bases mapped as --sym does, but every"
                               " special-q sieved in full\n");
                        runlog_note("sym", "no-reuse: control, nothing shared");
                    }
                }
            }
        }
    } else if (cfg->sym_have && cfg->sq_side != 1) {
        printf("  --sym: off, because the special-q is on side %d and the"
               " symmetry is the algebraic polynomial's\n", cfg->sq_side);
        runlog_note("sym", "off: special-q not on side 1");
    } else if (cfg->sym_have) {
        runlog_note("sym", "off (--no-sym)");
    }
    /* Deliberately here and not above the --sym block: the snapshot is the
     * largest optional claim in the run, so a report that stopped short of it
     * listed every grant except the one most likely to have taken the room. */
#undef VRAM_MARK
    /* Name the fill knobs in the banner: a knob the log does not show is one
     * a reader cannot prove was live. */
    if (cfg->fill_rows)
        printf("  --fill-rows %d: q < %d*I filled by row (side 1: %u entries,"
               " side 0: %u), %s\n", cfg->fill_rows, cfg->fill_rows,
               S1.nrow, S0.nrow,
               cfg->fill_row_bands ? "fixed row bands" : "auto row bands");
    if (!cfg->fill_merge) {
        runlog_note("fill-merge", "off");
    } else if (SLABBED) {
        printf("  --fill-merge: off, because this plan has several slabs per q\n");
        runlog_note("fill-merge", "off: several slabs per q");
    } else {
        char who[2][80];
        for (int side = 0; side < 2; side++) {
            const side_t *S = side ? &S1 : &S0;
            const fill_merge_grid_t g = pipe_fill_merge_grid(cfg, S->nrow_fill,
                    pipe_row_bands(cfg, slab_plan->jmax), fblocks, fthreads);
            if (pipe_fill_one_launch<SLABBED>(cfg, S->nrow_fill, S->nfb))
                snprintf(who[side], sizeof who[side],
                         "one launch of %u+%u blocks x %u, %u row entries",
                         g.rblocks, g.fwalk, g.bt, S->nrow_fill);
            else
                snprintf(who[side], sizeof who[side], "two launches");
        }
        printf("  --fill-merge: q < %d*I by row; side 1: %s; side 0: %s\n",
               pipe_fill_merge_cut(cfg), who[1], who[0]);
        runlog_note("fill-merge", "rows<%d*I side1: %s; side0: %s",
                    pipe_fill_merge_cut(cfg), who[1], who[0]);
    }
    {
        const int skip57 = pipe_fill_skip57<SLABBED>(cfg);
        if (skip57)
            printf("  --fill-skip57: fill also drops positions where 5 or 7 divides both i and j\n");
        runlog_note("fill-skip57", "%s", skip57 ? "on" : "off");
    }
    if (cfg->resieve_rows)
        printf("  --resieve-rows: the same tier is resieved by row\n");
    if (cfg->fill_gate)
        printf("  --fill-gate: side 0 stores fill records only under side 1's"
               " survivors, 1 gate bit per %u positions%s\n",
               1u << cfg->fill_gate_shift,
               cfg->fill_gate_shift_default ? ", this card's default" : "");
    if (cfg->fill_gate && cfg->fill_gate_coarse > 0)
        printf("  --fill-gate-coarse: probed first, 1 coarse bit per %u"
               " positions%s\n",
               1u << (cfg->fill_gate_shift + cfg->fill_gate_coarse),
               cfg->fill_gate_coarse_auto ? " (auto, by this card's L2)" : "");
    /* This states the RESOLVED SETTING, and deliberately does not claim that
     * anything was banded: it cannot know. The launch loops additionally
     * require nregion (or rows) >= fill_passes, and a gated side-0 fill that
     * runs in k_fill_s0_dyn is not banded at all. Announcing banding from
     * cfg->fill_passes alone would print "7 region bands" for a run that made
     * a single launch -- and since fillcheck.sh greps this line, that made
     * every new --fill-passes arm able to pass VACUOUSLY, which is the one
     * failure those arms exist to catch. The proof now comes from
     * pipe_side_sieve_issue, which prints only when it really bands. */
    if (cfg->fill_passes > 1 && (SLABBED || cfg->fill_merge))
        printf("  --fill-passes requested: up to %d %s bands%s;"
               " each side reports below what it actually bands\n",
               cfg->fill_passes, SLABBED ? "region" : "row",
               cfg->fill_passes_auto ? " (auto, by this card's L2)" : "");
    s0_dyn = SLABBED && cfg->fill_s0_dyn && cfg->fill_gate && !concurrent &&
             s0_grid != 0 && d_s0_next != NULL &&
             (!rs_on || rs_icap == UINT32_MAX);
    if constexpr (SLABBED) {
        if (s0_dyn) {
            printf("  --fill-s0-dyn: slabbed gated side-0 fill runs k_fill_s0_dyn"
                   " (%u x %d, ignoring --fill-blocks/--fill-threads%s)\n",
                   s0_grid, FILL_S0_THREADS,
                   rs_u2 ? ", interleaved uint2 records"
                   : (rs_on && !cfg->fill_u2) ? ", separate record and index arrays (--no-fill-u2)"
                   : "");
            runlog_note("fill-s0", "k_fill_s0_dyn %u x %d%s",
                        s0_grid, FILL_S0_THREADS,
                        rs_u2 ? ", uint2"
                        : (rs_on && !cfg->fill_u2) ? ", no uint2 (--no-fill-u2)"
                        : "");
        } else if (cfg->fill_gate && !concurrent) {
            const char *why_s0 = !cfg->fill_s0_dyn
                                   ? (cfg->fill_s0_dyn_default ? "this card's default"
                                                               : "--no-fill-s0-dyn")
                               : (rs_on && rs_icap != UINT32_MAX) ? "--resieve-scan-cap"
                               : "device query/alloc fallback";
            printf("  --fill-s0-dyn: off (%s); side-0 fill runs k_fill_atomic"
                   " (%d x %d%s)\n", why_s0, fblocks, fthreads,
                   rs_u2 ? ", interleaved uint2 records"
                   : (rs_on && !cfg->fill_u2) ? ", separate record and index arrays (--no-fill-u2)"
                   : "");
            runlog_note("fill-s0", "k_fill_atomic %d x %d (%s)%s",
                        fblocks, fthreads, why_s0,
                        rs_u2 ? ", uint2"
                        : (rs_on && !cfg->fill_u2) ? ", no uint2 (--no-fill-u2)"
                        : "");
        } else {
            runlog_note("fill-s0", "k_fill_atomic %d x %d (ungated)",
                        fblocks, fthreads);
        }
    } else {
        runlog_note("fill-s0", "unslabbed");
    }
    if (cfg->norm_mode == NORM_INTERP)
        printf("  --norm interp: side 1's apply uses guarded 128-cell quadratic"
               " log-norm interpolation (approximate; exact Horner fallback on"
               " steep/sign-change spans%s)\n",
               cfg->norm_mode_default ? "; this card's default" : "");
    else if (cfg->norm_mode_default) {
        const uint32_t athr = (uint32_t)(cfg->apply_threads ? cfg->apply_threads : 512);
        if (!norm_interp_shape_ok(cfg->logI, cfg->log_region, athr))
            printf("  --norm horner: side 1's apply uses exact per-position Horner"
                   " log norm (default interp needs --region in 7..logI and"
                   " 64..960 words/warp in multiples of 64)\n");
        else
            printf("  --norm horner: side 1's apply uses exact per-position Horner"
                   " log norm (this card's default; --norm interp is on by"
                   " default only on sm_86, sm_89, sm_90 and sm_120, where it"
                   " was timed)\n");
    } else {
        printf("  --norm horner: side 1's apply uses exact per-position Horner"
               " log norm\n");
    }
    if (cfg->norm_gate)
        printf("  --norm-gate: side 0's apply computes the log norm only under"
               " side 1's survivors\n");
    if (cfg->sparse_apply)
        printf("  --sparse-apply: side 0's apply compacts side 1's survivors"
               " %s (%s%s)\n",
               SPARSE_APPLY_LOG_NHALF(cfg->logI) ? "chunk-wide" : "row-wide",
               SPARSE_APPLY_LOG_NHALF(cfg->logI) ? "1 chunk/block"
               : cfg->sparse_apply_rows == 1 ? "1 row/block"
               : cfg->sparse_apply_rows == 2 ? "2 rows/block"
               : "auto 2-row/1-row/dense",
               cfg->sparse_apply_default ? "; this card's default" : "");
    else if (cfg->sparse_apply_default && cfg->norm_gate) {
        const int athr = cfg->apply_threads ? cfg->apply_threads : 512;
        if (cfg->logI < SPARSE_APPLY_LOGI_MIN || cfg->logI > SPARSE_APPLY_LOGI_MAX ||
            cfg->log_region < SPARSE_APPLY_REGION_MIN || cfg->log_region > cfg->logI ||
            athr != 512)
            printf("  --sparse-apply: off (needs logI in %d..%d, --region in"
                   " %d..logI-chunk, and --apply-threads 512)\n",
                   SPARSE_APPLY_LOGI_MIN, SPARSE_APPLY_LOGI_MAX,
                   SPARSE_APPLY_REGION_MIN);
        else
            printf("  --sparse-apply: off, this card's default: on by default"
                   " only on sm_86 (Ampere), sm_89 (Ada), sm_90 (Hopper) and"
                   " sm_120 (Blackwell), where it was timed; --sparse-apply to"
                   " use it\n");
    }
    if (cfg->small_sieve) {
        printf("  --tiny-fold: %s\n", cfg->tiny_fold
               ? "small-sieve moduli that are powers of two <= 32 are added at"
                 " apply's init, not walked"
               : "off, those moduli are walked");
        printf("  --tiny-table: %s\n", cfg->tiny_table
               ? "small-sieve moduli 3, 5, 7 and 9 are added at apply's init"
                 " from two per-region tables where they carry >= 1 hit per"
                 " position, walked elsewhere (the band summary says where)"
               : "off, those moduli are walked");
    }

    /* Serial mode points BOTH sides at the one workspace on the legacy default
     * stream, which is what the two sides have always shared -- so the slab
     * loop below runs the identical sequence of launches on the identical
     * stream as before the issue/join split. Concurrent mode gives side 0 the
     * second array and each side its own stream. */
    bk1.bucket = d_bucket; bk1.cursor = d_cursor;
    bk1.overflow = d_overflow; bk1.lay = lay;
    bk1.index = bk1.index_ovf = NULL; bk1.icap = 0;
    bk1.u2 = 0; bk1.s0_grid = 0; bk1.s0_next = NULL;
    bk1.stream = concurrent ? st_side[1] : 0;
    if (concurrent) {
        bk0.bucket = d_bucket_c; bk0.cursor = d_cursor_c;
        bk0.overflow = d_overflow_c; bk0.lay = lay;
        bk0.stream = st_side[0];
        bk0.index = bk0.index_ovf = NULL; bk0.icap = 0;
        bk0.u2 = 0; bk0.s0_grid = 0; bk0.s0_next = NULL;
    } else {
        bk0 = bk1;
        /* Redundant today -- bk1.stream is provably 0 on this branch -- and
         * kept deliberately: it pins the serial arm to the legacy default
         * stream at the one place a reader looks to see which side gets which
         * stream, so a later edit to the ternary above cannot hand the serial
         * path a side stream by accident. */
        bk0.stream = 0;
    }
    /* --q-pipeline: both sides on the one non-blocking sieve stream, so the
     * gate's side-1-before-side-0 order is stream order and the shared bucket
     * array is never filled by two q at once; TD and cofactorisation stay on
     * the legacy stream, which a non-blocking stream does not wait for. */
    if (qpipe) {
        bk1.stream = st_sv;
        bk0 = bk1;
    }
    /* --resieve-scan: side 0's fill writes the index; side 1's never does */
    if (rs_on) {
        bk0.index = d_ridx; bk0.icap = rs_icap; bk0.index_ovf = d_rsc + 2;
        bk0.u2 = rs_u2;
    }
    if (s0_dyn) {
        bk0.s0_grid = s0_grid;
        bk0.s0_next = d_s0_next;
    }
    /* --fill-ahead's two workspaces: the first is the array above. Only the
     * storage alternates; each side keeps its stream and index settings
     * (use_ws, in the band's block below). */
    ws[0] = bk1; ws[1] = bk1;
    ws[1].bucket = d_bucket_fa; ws[1].cursor = d_cursor_fa; ws[1].overflow = d_overflow_fa;

    if (cfg->relations && cfg->candidates &&
        !strcmp(cfg->relations, cfg->candidates)) {
        fprintf(stderr, "  --relations and --candidates must differ\n");
        rc = -1; goto done;
    }
    /* Written through temporaries and renamed only on success: a band that
     * fails at q 20 must not leave files that look like a complete run.
     *
     * The .part is nonetheless the DURABLE artifact, not scratch. The rename is
     * only the "band completed" marker; an interrupted run leaves the .part and
     * its sidecar in place to be resumed, and this used to delete both. */
    /* Build BOTH staging names before opening either file. Failing on the
     * candidates name after fr is open would, on a resume, already have
     * ftruncated the relation .part to the checkpointed prefix -- and the
     * jump to done: discards with keep_partial = ckpt_written = 0, deleting
     * a .part that holds every earlier session's work. bench_main gates both
     * paths on ckpt_path_usable() before this, so these cannot fire; they
     * keep run_pipeline safe as the public entry point it is. */
    if ((cfg->relations && ckpt_part_path(cfg->relations, rtmp, sizeof rtmp)) ||
        (cfg->candidates && ckpt_part_path(cfg->candidates, ctmp, sizeof ctmp))) {
        fprintf(stderr, "run_pipeline: output path too long for its .part name\n");
        rc = -1; goto done;
    }
    /* Binary mode, on every staging open, on both platforms. Three things
     * depend on it and all three fail quietly in text mode on Windows:
     * relations are a wire format shipped to msieve/CADO, and a CRLF copy is
     * not the same file the Linux build produces; every reader of these two
     * paths opens "rb", so a line stored as "\r\n" reaches the parser with a
     * stray \r and is counted a bad relation by the resume gate; and the
     * checkpoint records bench_tell() on this stream to compare against a
     * physical stat size, which a translating stream makes a different
     * number, so bench_truncate() would cut mid-line on resume. */
    if (cfg->relations) {
        if (cfg->resume) {
            /* Truncate to the checkpointed prefix before appending. This is
             * what makes a torn final line from a kill -9 a non-problem: the
             * partial write is discarded rather than parsed. */
            if (!(fr = fopen(rtmp, "r+b"))) { perror(rtmp); rc = -1; goto done; }
            if (bench_truncate(fr, cfg->resume_rel_bytes) ||
                bench_seek(fr, cfg->resume_rel_bytes)) {
                perror(rtmp); rc = -1; goto done;
            }
        } else if (!(fr = fopen(rtmp, "wb"))) {
            perror(rtmp); rc = -1; goto done;
        }
    }
    if (cfg->candidates) {
        if (cfg->resume) {
            if (!(fc = fopen(ctmp, "r+b"))) { perror(ctmp); rc = -1; goto done; }
            if (bench_truncate(fc, cfg->resume_cand_bytes) ||
                bench_seek(fc, cfg->resume_cand_bytes)) {
                perror(ctmp); rc = -1; goto done;
            }
        } else if (!(fc = fopen(ctmp, "wb"))) {
            perror(ctmp); rc = -1; goto done;
        }
    }
    /* Only meaningful once there is a relation file to point at. */
    /* Unconditional, NOT under `if (fr)`. pipe_checkpoint returns 0 -- success
     * -- at its own `if (!fr || !cfg->relations)` guard, so pipe_try_checkpoint
     * sets ckpt_written even when nothing was written, and the terminal-status
     * messages below then format ck.nrel/ck.next_q. With ck left indeterminate
     * that is undefined behaviour, reachable by any policy stop in a run with
     * no --relations (i.e. plain benchmarking). Zeroing costs nothing. */
    memset(&ck, 0, sizeof ck);
    if (fr) {
        ckpt_fingerprint(POLY, cfg, ck.fp);
        /* --resume starts from an existing valid sidecar; preserve the .part
         * even if this session fails before advancing the checkpoint. */
        if (cfg->resume) {
            ckpt_written = 1;
            ck.next_q = cfg->resume_q; ck.next_rho = cfg->resume_rho;
            ck.rel_bytes = cfg->resume_rel_bytes;
            ck.cand_bytes = cfg->resume_cand_bytes;
            ck.nrel = cfg->resume_nrel; ck.nqdone = cfg->resume_nq;
        }
        ck.scale = cfg->scale; ck.scale0 = cfg->scale0;
        ck.allowance = cfg->allowance; ck.allowance0 = cfg->allowance0;
        ckpt_armed = 1;
        /* See bench_stop_hook_install: on Windows this is a console control
         * handler, because signal(SIGTERM) is never delivered there. A task
         * stopped with TerminateProcess still runs nothing at all, so
         * --stop-file remains the only reliable managed stop on Windows. */
        stop_hooked = bench_stop_hook_install(pipe_request_stop) == 0;
        g_pipe_stop = 0;
    }

    /* ---- the band ---- */
    {
    const double t_band = host_ms();
    /* The whole band's progress fraction ALREADY on disk when this session
     * started -- what the ETA below has to divide by, and 0.0 on a band that
     * never resumed. Taken with this session's own counters zeroed (nqdone 0,
     * relations = base_rel, current_q = cfg->qmin, which bench_main has
     * already moved to the checkpoint's next_q) so it lands on the right
     * value in each of pipe_progress_fraction's four branches rather than
     * only the q-range one. */
    const double frac_band_start =
        pipe_progress_fraction(cfg, qgen != NULL, nq, 0u, cfg->qmin,
                               base_rel, base_nq);
    double t_report = t_band, t_ckpt = t_band;
    /* The \r line is for a human watching a terminal. Redirected to a file it
     * is a single unreadable line that grows a carriage return every 30 s, so
     * a redirect gets whole lines every five minutes instead -- ~864 of them
     * over a three-day band rather than 8,640.
     *
     * FIVE MINUTES IS THIS STREAM'S OWN CONSTANT, not --log-every. Reading the
     * log's period here coupled two unrelated outputs: `--log-every 86400`
     * with no --log at all would have left a redirected run printing one
     * progress line per day, and a plain redirect with no logging flags would
     * have silently moved from 30 s to 300 s because log_every_s defaults to
     * 300 whether or not a log exists. The run log (--log) is a separate,
     * richer stream on its own clock. */
    const int reporting_to_tty = bench_stdout_is_tty();
    const double report_ms = reporting_to_tty ? 30000.0 : 300000.0;
#ifdef HAVE_BOINC
    double t_boinc_report = t_band - 1000.0; /* report after the first q */
#endif
    /* The side-0 special-q polynomial that used to be built here is gone:
     * qsel_validate() derives G = Y1*x + Y0 itself when sq_side == 0, so the
     * per-q gate below covers what pipe_check_root() did and more. */
    /* From here on a stall is a stall: every phase below is milliseconds, so
     * the watchdog's give-up threshold can be trusted. It is deliberately NOT
     * armed during setup, where factor-base generation and a multi-gigabyte
     * resume scan sit under one coarse label and can legitimately run for
     * minutes. */
    wd_arm_kill();
    /* --q-pipeline: the special-q selected ahead of the loop top that will
     * process it, during the previous q's last slab (prepared before that
     * slab's join, issued after its intersection, finding 114; or, under
     * --q-prep, prepared and issued during its trial division). spec_qr
     * replays the source step's outcome there, and spec_issued says its
     * sieve is already running on st_sv. A q that was prepared but not
     * issued -- the norm-width skip, the stop flag, or a soft skip of the
     * previous q -- is prepared again by the loop top, which only then warns
     * and counts a skip. */
    int spec_have = 0, spec_issued = 0, spec_qr = 0;
    int sfa_pre = 0;       /* --slab-fill-ahead: next q pulled + side-1 pre-transformed & slab-0 ahead-filled */
    int spec_sfa_tr = 0;   /* spec q's side-1 transform was timed on sfa_tr0..sfa_tr1 */
    qsel_t spec_raw = {};
    double spec_th1 = 0, spec_th0 = 0;
    /* Row 53 / Row 75: per-slab-index auto selector history for --sparse-apply
     * (side-1 survivor density + side-0 1-row overflow feedback). */
    sp_auto_hist_t sp_hist;
    sp_auto_hist_init(&sp_hist);
    /* One step of the special-q source: 1 = a q, 0 = none left, -1 = failure.
     * qlist first, then the streaming generator. The loop top and the
     * --q-pipeline issue point both pull through this, and both ask
     * count_limit_before first. */
    /* --fill-ahead: point both sides at workspace w */
    auto use_ws = [&](int w) {
        bk1.bucket = bk0.bucket = ws[w].bucket;
        bk1.cursor = bk0.cursor = ws[w].cursor;
        bk1.overflow = bk0.overflow = ws[w].overflow;
    };
    /* --sym: THE ORBIT GROUPING IS NOT HERE ANY MORE, and that is a
     * correctness requirement rather than tidiness.  It used to buffer one
     * q's roots in this loop and emit them leader-first, so the band's
     * emission order was this lambda's, while bench_main's resume winds the
     * SOURCE forward to the checkpoint's (q, rho).  The two orders differ
     * inside every multi-root q, so a resumed band discarded selections the
     * grouping had moved later -- never sieving them -- or re-emitted ones
     * it had moved earlier, duplicating relations, and exited 0 either way.
     * Measured on sym4er at q=2000029: the source emits rho = 621866,
     * 705413, 1294616, 1378163 and the grouping emitted 621866, 1378163,
     * 705413, 1294616.
     *
     * Grouping at the source (sqgen_set_symmetry, sym_group_qlist) makes the
     * emission order the source order again, so every resume, stop and
     * checkpoint path is correct unchanged.  It also decouples the order
     * from sym_on: the grouping used to be gated on it, so whether a band's
     * q came out in orbit order depended on whether the snapshot allocation
     * had succeeded.  Now the CLI decides the order, and sym_on decides only
     * whether a follower reads the leader's sieve or falls back to a full
     * one -- which --sym-no-reuse proves emits the same bytes. */
    auto pull_q = [&](uint32_t idx, qsel_t *out) -> int {
        if (idx < nq) { *out = qlist[idx]; return 1; }
        if (qgen) {
            const int r = sqgen_next(qgen, out);
            return r < 0 ? -1 : (r > 0 ? 1 : 0);
        }
        return 0;
    };
    /* The q-lattice this selection is to be sieved on.  A leader gets
     * qlat_build's own reduction; a follower gets the LEADER's reduction with
     * the symmetry applied, which is a basis of the follower's lattice in
     * which cell (i,j) carries the same algebraic norm as the leader's cell
     * (i,j).  That is the whole mechanism: it is why the follower can read
     * the leader's survivor bitmap and walk cursors unchanged, and why there
     * is no reflection and no lost i = -I/2 column.
     *
     * Returns -1 if the mapped basis is not a basis of this q's lattice,
     * which sym_map_qlat checks rather than assumes. */
    auto build_lat = [&](const qsel_t *sel, qlat_t *L) -> int {
        qlat_t Ld;
        if (!sel->sym_map) {
            qlat_build(L, sel->q, sel->rho, POLY->skew);
            return 0;
        }
        qlat_build(&Ld, sel->q, sel->sym_leader_rho, POLY->skew);
        if (sym_map_qlat(&Ld, sel->sym_map, sel->rho, L)) {
            fprintf(stderr, "  q=%llu rho=%llu: the symmetry map of the"
                    " orbit leader's basis (rho=%llu) is not a basis of this"
                    " lattice\n", (unsigned long long)sel->q,
                    (unsigned long long)sel->rho,
                    (unsigned long long)sel->sym_leader_rho);
            return -1;
        }
        return 0;
    };
    /* --sym: what this special-q is to the snapshot.
     *   0  sieve it in full and keep nothing (every q, with --sym off)
     *   1  LEADER: sieve it in full and keep its algebraic sieve
     *   2  FOLLOWER: skip side 1 and read the snapshot instead
     *
     * A follower falls back to 0 unless the snapshot is its own leader's AND
     * every slab of it completed.  That covers a resume landing mid-orbit, a
     * leader passed over on norm width, and a leader whose slab was abandoned
     * to a bucket overflow -- in each of which the follower is simply an
     * ordinary q, sieved in full on the same mapped basis, so the band's
     * output does not depend on whether the sharing happened.
     *
     * --sym-no-reuse makes every follower take that branch, which is the only
     * way to exercise it DETERMINISTICALLY: a stop cuts an orbit only when
     * the checkpoint happens to land past its leader, and nothing in the
     * band's own output says whether it did (`symcheck ... resumeat <q>
     * <rho>` prices a given checkpoint, and is what keeps a stop/resume gate
     * from passing vacuously).  The LEADER's branch is
     * deliberately left alone there: its snapshot is taken and goes unread,
     * so the control and --sym differ in the follower path and in nothing
     * else, and a difference between them can only come from that path. */
    auto sym_mode_of = [&](const qsel_t *sel) -> int {
        if (!sym_on) return 0;
        if (!sel->sym_map) return 1;
        if (!cfg->sym_reuse) return 0;
        return (!sym_broken && sym_slabs_issued == slab_plan->nslab &&
                sym_q == sel->q && sym_rho == sel->sym_leader_rho) ? 2 : 0;
    };
    /* This slab's slice of the snapshot. */
    auto sym_bits_at = [&](uint32_t sl) -> uint32_t * {
        return sym_on ? sym_surv + sym_soff[sl] : NULL;
    };
    /* --sym: a leader's slab has been joined, so the copies queued behind its
     * apply have landed and this slice of the snapshot is the sieve a
     * follower will read.  A follower may read ANY slice only once every one
     * of them has got this far: a q abandoned at slab k leaves the slices
     * above k holding the PREVIOUS leader's sieve, which is the one way this
     * mechanism could silently sieve the wrong thing. */
    auto sym_slab_done = [&](uint32_t sl) {
        sym_nsurv[sl] = S1.nsurv;
    };
    /* The generator's budget, checked before pulling position idx with `done`
     * q completed. Enforced here as well as in the generator, because a
     * resumed run hands sqgen no limit at all -- see the sqgen_create comment
     * in bench_main.cu. Without this the budget would not exist. A qlist is
     * bounded by its own length. */
    auto count_limit_before = [&](uint32_t idx, uint32_t done) -> int {
        return idx >= nq && qgen && cfg->nq_max && done >= cfg->nq_max;
    };
    /* Both sides' preparation, short-circuiting on failure or skip like the
     * `||` chain it replaced: 0, PIPE_Q_SKIP, or negative. One side being
     * unfittable is enough to pass over the q, and running side 0 after side
     * 1 failed would launch work against a sticky error and blame side 0. */
    auto prepare_sides = [&](const qlat_t *L, double *h1, double *h0,
                             int quiet_skip, int skip_s1_tr = 0,
                             cudaStream_t stx0 = 0, int symm = 0) -> int {
        /* --sym: a follower runs NO side-1 kernel, so it prepares no side 1.
         * That is not only an economy -- it is what keeps S1.plat and
         * S1.rowrt the LEADER's, which is what the follower's resieve must
         * walk with the leader's cursors.  Its own transform would index the
         * same hits by a permuted factor-base entry and the cursors would no
         * longer match it.
         *
         * The threshold is the leader's by the same argument that lets the
         * sieve be shared: the map is an isometry, so the two lattices sample
         * norms of the same size and pipe_side_prepare_q would return the
         * same number -- including its norm-width skip, which the leader
         * already passed.
         *
         * symm is LAST, after upstream's skip_s1_tr and stx0, so that a
         * future upstream call passing those positionally cannot bind one of
         * them to symm.  The cost is one explicit call site below. */
        if (symm == 2) { *h1 = sym_th1; }
        else {
            /* --fill-ahead: the transforms on st_fa, so the fill behind them
             * need not wait for this q's apply on st_sv */
            const int p1 = pipe_side_prepare_q<SLABBED>(fb1, fbs1, L, POLY, cfg, 1,
                                                        cfg->scale, blocks, &S1, h1,
                                                        st_sv, quiet_skip, st_fa,
                                                        skip_s1_tr);
            if (p1 != 0) return p1;
            if (symm == 1) sym_th1 = *h1;
        }
        return pipe_side_prepare_q<SLABBED>(fb0, fbs0, L, POLY, cfg, 0,
                                            cfg->scale0, blocks, &S0, h0,
                                            st_sv, quiet_skip,
                                            stx0 ? stx0 : st_fa);
    };
    /* One side's sieve issue for one slab. Side 0 is gated on side 1's bitmap
     * when the gate is on, which it never is under --fill-concurrent. `part`
     * is --fill-ahead's: side 1 split into a fill and an apply. */
    auto issue_side = [&](int side, uint32_t xmax, uint32_t j_base,
                          const pipe_part_t *part = NULL,
                          uint32_t slab_idx = 0u, int symm = 0) -> int {
        /* --sym: side 0 is gated on side 1's survivors, and for a follower
         * those are the leader's, in the snapshot.  Same bitmap, same
         * coordinates -- the mapped basis is what makes that true. */
        const uint32_t *s1b = (symm == 2) ? sym_bits_at(slab_idx) : S1.survbits;
        const sym_snap_t<COMPACT> snap = {
            sym_bits_at(slab_idx),
            sym_walk ? sym_walk + (size_t)slab_idx * S1.nfb : NULL
        };
        if (side && symm == 1 && slab_idx + 1 > sym_slabs_issued)
            sym_slabs_issued = slab_idx + 1;
        return side
            ? pipe_side_sieve_issue<SLABBED>(fb1, cfg, 1, xmax, j_base, &bk1,
                                             fblocks, fthreads, &S1, NULL, NULL,
                                             part, 1, NULL,
                                             symm == 1 ? &snap : NULL)
            : pipe_side_sieve_issue<SLABBED>(fb0, cfg, 0, xmax, j_base, &bk0,
                                             fblocks, fthreads, &S0,
                                             cfg->fill_gate ? s1b : NULL,
                                             d_gate, NULL,
                                             sp_auto_hist_choose(&sp_hist, slab_idx,
                                                                 xmax >> cfg->logI),
                                             d_gate_c);
    };
    /* --slab-fill-ahead: slab sl's side-1 fill, on st_sfa into the workspace
     * the slab just issued on st_sv is not using, released by S1.ev[2]. The
     * issue just made recorded that on st_sv immediately ahead of its side-1
     * apply, so this fill reaches the card ~50 us after the apply does (a
     * wait on another stream's event, finding 133): the order finding 159
     * measured, where a fill on the card first gained nothing. Everything
     * that read the workspace before -- the slab two back, its side-1 apply,
     * side-0 fill and apply and record scan -- is ahead of that event on
     * st_sv. The fill reads the cursors the issued slab's fill wrote
     * (walk_next) and writes walk_x, which the next issue point's turn makes
     * sl's walk_next; a copy of the side carries the two pointers, since
     * pipe_side_sieve_issue's fill reads them from it and writes nothing
     * back. The grid is confined (sfa_blocks, resolved at the grant): at the
     * full one it takes every block slot the apply frees (findings 148, 158).
     * Its blocks are FILL_THREADS_DEFAULT wide whatever --fill-threads says,
     * the only shape timed; wider ones would undo the confinement.
     *
     * The release on S1.ev[2] stands in for "the workspace is free". That
     * holds because the workspace's last reader, slab s-1's record scan, is
     * on st_sv ahead of it, which holds because the early side-1 apply that
     * moves the scan to st_rs (early1) needs --fill-ahead, never granted with
     * this. The q boundary (slab_fill_ahead_next_q below, STATUS row 50)
     * needs no event of its own for the same reason: its fill goes into
     * ws[sv_ws ^ 1], slab nslab - 2's, whose last reader, that slab's record
     * scan, is on st_sv ahead of the S1.ev[2] it waits on (recorded just
     * before slab nslab - 1's side-1 apply). The two stay separate lambdas
     * around one issue call: they differ in the q, plattice and cursors. */
    auto slab_fill_ahead = [&](uint32_t sl, int symm = 0) -> int {
        const int w = sv_ws ^ 1;
        pbkt_t b = ws[w];
        b.stream = st_sfa;
        side_t Sx = S1;
        Sx.walk_cur = S1.walk_next;
        Sx.walk_next = S1.walk_x;
        /* --sym (row 88): THE AHEAD FILL IS SLAB sl's FILL, so it is also the
         * only place slab sl's starting cursors still exist to be copied.
         * Without --slab-fill-ahead the ordinary issue takes both snapshots
         * at once; with it, slab sl's issue is apply-only (issue_side1 below
         * passes PIPE_PART_APPLY when a fill ran ahead) and an apply-only
         * issue jumps straight to `apply:`, PAST the walk copy.  Leave the
         * snapshot to that issue and every follower replays slab sl from
         * whatever the previous leader left in the slice -- a wrong sieve
         * with no error anywhere, which is the one failure this mechanism
         * can have.  So the fill that runs takes the copy, wherever it runs.
         *
         * Sx.walk_cur is the right source by the same bookkeeping the fill
         * uses: at slab sl - 1's issue point the turn has already promoted
         * the cursors slab sl starts from into S1.walk_next (walk_cur holds
         * slab sl - 1's, which its TD still reads), and pipe_side_sieve_issue
         * copies from the side it is handed, not from S1.
         *
         * surv stays NULL: a fill-only issue never reaches the survivor copy,
         * which belongs to the apply and is taken by the issue above. */
        const sym_snap_t<COMPACT> snap = {
            NULL,
            sym_walk ? sym_walk + (size_t)sl * S1.nfb : NULL
        };
        /* --sym: S1.ev[2] alone does NOT order this copy against the reader it
         * can overwrite. The slice written here is read by a FOLLOWER's
         * trial division (views_and_prep sets tdS1.walk_sym to it -- NOT
         * walk_cur, which is now the leader's live rotated cursors), which runs
         * on the legacy stream, while st_sfa is cudaStreamNonBlocking and so
         * has no implicit ordering against it -- and for a follower S1.ev[2]
         * is stale from its leader, exactly as sv_sfa was. etd is recorded
         * behind TD's last reader of the cursors, which is the dependency that
         * actually matters; the query keeps the wait off the fast path when TD
         * has already finished, as slab_fill_ahead_next_q does for the same
         * reason. Ordering the q-BOUNDARY case this way is impossible -- there
         * the current q's last-slab TD has not been enqueued yet -- which is
         * why issue_side1 does not call this at sl == 0 under --sym. */
        if (symm == 1 && snap.walk && !pipe_event_done(etd) &&
            CUDA_CHECKED(cudaStreamWaitEvent(st_sfa, etd, 0)))
            return -1;
        const pipe_part_t p = { PIPE_PART_FILL, S1.ev[2], fa_t0[w], fa_t1[w] };
        const int r = pipe_side_sieve_issue<SLABBED>(fb1, cfg, 1,
                I * slab_rows_at(slab_plan, cfg->J, sl), slab_jbase_at(slab_plan, sl),
                /* sp_auto_mode 1 and gate_coarse NULL are the defaults this
                 * call used before snap was added -- spelled out because snap
                 * is parameter 15 and they are 13 and 14, which is exactly how
                 * row 81's own side-1 call site was first got wrong. */
                &b, sfa_blocks, FILL_THREADS_DEFAULT, &Sx, NULL, NULL, &p,
                1, NULL, symm == 1 ? &snap : NULL);
        if (!r) { sfa_next = w; sfa_qseq = sv_qseq; sfa_slab = sl; }
        return r;
    };
    /* --slab-fill-ahead across the q boundary (STATUS row 50). NOT CALLED
     * UNDER --sym -- the call site carries the reason and what it costs.
     * Called at
     * slab = nslab - 2's issue point, right after issuing slab nslab - 1 on
     * st_sv (which recorded S1.ev[2] immediately before slab nslab - 1's
     * side-1 apply and after slab nslab - 2's record scan). Pulls next_qi
     * once into spec_raw; if valid, waits on S1.ev[2] (so slab nslab - 2's
     * intersect/rscan are untouched and slab nslab - 1's apply reaches the
     * card first), runs side-1 k_transform into S1.plat_alt / S1.rowrt_alt /
     * S1.walk_x on st_sfa, then launches its slab-0 side-1 ahead fill into
     * workspace sv_ws ^ 1 and S1.walk_next (this q's dead last-slab output).
     * Zero extra VRAM. */
    auto slab_fill_ahead_next_q = [&](uint32_t next_qi) -> int {
        spec_have = 1; spec_issued = 0; spec_sfa_tr = 0;
        spec_th1 = spec_th0 = 0; spec_fa = -1;
        sfa_pre = 0;
        wd_phase("q.select_next");
        spec_qr = pull_q(next_qi, &spec_raw);
        if (spec_qr != 1) return 0;
        qsel_t vq = spec_raw;
        if (qsel_validate(&vq, POLY, cfg->sq_side) != QSEL_VALID) return 0;
        qlat_build(&spec_L, vq.q, vq.rho, POLY->skew);
        /* The watchdog names the q being worked on, as prepare_next_q has
         * it: the next one while its transform and fill are issued. The
         * caller names this q again afterwards, on every return. */
        wd_q((unsigned long long)vq.q, (unsigned long long)vq.rho,
             (unsigned long long)nqdone);
        wd_phase("q.fill_ahead_next");
        /* Load-bearing etd wait: under intra-q deferred E[14] the previous
         * slab's TD may still be reading S1.walk_x on the legacy stream when
         * slab nslab - 2 reaches its issue point. Waiting on etd (recorded
         * behind that TD's last reader of walk_cur, plat and rowrt) orders
         * both owners ahead of the next q's transform: S1.plat_alt and
         * S1.rowrt_alt hold the previous q's transform for any nslab
         * (pside_swap_alt at its boundary), read last by that q's last-slab TD
         * and resieve; S1.walk_x, after this issue point's turn, is the start
         * of slab nslab - 3 of this q (nslab >= 3), read by its TD, or for
         * nslab == 2 the previous q's last-slab start, read by that q's TD. */
        if (!pipe_event_done(etd) &&
            CUDA_CHECKED(cudaStreamWaitEvent(st_sfa, etd, 0)))
            return -1;
        if (CUDA_CHECKED(cudaStreamWaitEvent(st_sfa, S1.ev[2], 0)) ||
            pipe_side_transform<SLABBED>(&S1, fb1, &spec_L, cfg, blocks,
                                         S1.plat_alt, S1.rowrt_alt, S1.walk_x,
                                         sfa_tr0, sfa_tr1, st_sfa))
            return -1;
        const int w = sv_ws ^ 1;
        pbkt_t b = ws[w];
        b.stream = st_sfa;
        side_t Sx = S1;
        Sx.plat      = S1.plat_alt;
        Sx.rowrt     = S1.rowrt_alt;
        Sx.walk_cur  = S1.walk_x;
        Sx.walk_next = S1.walk_next;
        Sx.ev[4]     = sfa_tr1;
        const pipe_part_t p = { PIPE_PART_FILL, NULL, fa_t0[w], fa_t1[w] };
        if (pipe_side_sieve_issue<SLABBED>(fb1, cfg, 1,
                I * slab_rows_at(slab_plan, cfg->J, 0u), slab_jbase_at(slab_plan, 0u),
                &b, sfa_blocks, FILL_THREADS_DEFAULT, &Sx, NULL, NULL, &p))
            return -1;
        sfa_next = w;
        sfa_qseq = sv_qseq + 1;
        sfa_slab = 0u;
        sfa_pre  = 1;
        return 0;
    };
    /* Side 1 of slab sl on st_sv. Under --slab-fill-ahead: into the next
     * workspace in turn, only its apply when its fill ran ahead (waiting on
     * that fill's end), and then the next slab's fill ahead beside it.
     * Otherwise issue_side(1), with --fill-ahead's part as given. */
    auto issue_side1 = [&](uint32_t sl, uint32_t xm, uint32_t jb,
                           const pipe_part_t *part, int symm = 0) -> int {
        if (!sfa) return issue_side(1, xm, jb, part, sl, symm);
        if (part) {
            /* --fill-ahead's apply part: never granted with this (above) */
            fprintf(stderr, "  internal error: slab %u's side 1 was issued with"
                    " --fill-ahead's part under --slab-fill-ahead\n", sl);
            return -1;
        }
        if (sl == 0) sv_qseq++;
        sv_ws ^= 1;
        use_ws(sv_ws);
        sv_sfa = sfa_next;
        sfa_next = -1;
        if (sv_sfa >= 0 && (sv_sfa != sv_ws || sfa_qseq != sv_qseq || sfa_slab != sl)) {
            fprintf(stderr, "  internal error: a side-1 fill ran ahead for q #%llu"
                    " slab %u into workspace %d, and the issue is q #%llu slab %u"
                    " in %d\n", sfa_qseq, sfa_slab, sv_sfa, sv_qseq, sl, sv_ws);
            return -1;
        }
        const pipe_part_t ap = { PIPE_PART_APPLY, sv_sfa >= 0 ? fa_t1[sv_sfa] : NULL,
                                 NULL, NULL };
        if (issue_side(1, xm, jb, sv_sfa >= 0 ? &ap : NULL, sl, symm)) return -1;
        /* symm goes through: a leader's ahead fill owes the next slab's walk
         * snapshot, and nothing else in this lambda needs it.
         *
         * BUT NOT FROM slab 0 UNDER --sym. Slab 0 is issued from the PREVIOUS
         * q's last slab (issue_behind_isect at the q boundary), so an ahead
         * fill for slab 1 issued here would write snapshot slice 1 while the
         * q still running may be a follower whose own slice 1 is live -- and
         * at nslab == 2 that slice is its LAST slab's, whose trial division
         * the host has not even enqueued yet, so no event can order the two.
         * The result is a follower replaying side 1 from the NEXT leader's
         * cursors: wrong relations, no error, exit 0. nslab == 2 is the
         * minimum slabbed plan, so this is reachable, and both the 4-slab
         * gate and the 8-slab A/B miss it by construction (cofcheck carries a
         * 2-slab arm for exactly this).
         *
         * Cost: slab 1's fill runs inline too, so 2 of nslab side-1 fills are
         * unhidden under --sym rather than 1. At nslab == 2 that is the whole
         * feature, which is the honest outcome -- there is no within-q slab to
         * run ahead of at two slabs. */
        if (sl == 0 && sym_on) return 0;
        return sl + 1 < slab_plan->nslab ? slab_fill_ahead(sl + 1, symm) : 0;
    };
    /* --fill-ahead: a just-prepared q's side-1 fill into workspace w, on
     * st_fa behind its transforms, once w's previous owner is done with it
     * (ws_free). S1 must point at that q's transform set. */
    auto fill_ahead = [&](int w) -> int {
        const uint32_t xm = I * slab_rows_at(slab_plan, cfg->J, 0);
        pbkt_t b = ws[w];
        b.stream = st_fa;
        const pipe_part_t p = { PIPE_PART_FILL, ws_free[w], fa_t0[w], fa_t1[w] };
        return pipe_side_sieve_issue<SLABBED>(fb1, cfg, 1, xm,
                                              slab_jbase_at(slab_plan, 0), &b,
                                              fblocks, fthreads, &S1, NULL, NULL, &p);
    };
    /* --fill-ahead: the next transform set in turn, and both sides pointed
     * at a set */
    auto next_set = [&]() -> int { last_set = (last_set + 1) % 3; return last_set; };
    auto use_set = [&](int t) { pside_use_set(&S1, t); pside_use_set(&S0, t); };
    /* --q-pipeline: both sides of slab `sl` (of the q currently prepared)
     * issued back to back on st_sv, with no host wait; the joins come at the
     * loop top that consumes it. A failed issue leaves launches in flight, so
     * the stream is drained before the caller unwinds. Counted (n_ahead_*),
     * so a band shows how often each kind of overlap actually happened.
     * Under --fill-ahead (one slab, so sl is the next q's 0) it goes into the
     * next q's workspace, and side 1 is only its apply when the fill ran
     * ahead. */
    auto issue_ahead = [&](uint32_t sl, int sides, int symm) -> int {
        const uint32_t xm = I * slab_rows_at(slab_plan, cfg->J, sl);
        const uint32_t jb = slab_jbase_at(slab_plan, sl);
        const pipe_part_t ap = { PIPE_PART_APPLY, spec_fa >= 0 ? fa_t1[spec_fa] : NULL,
                                 NULL, NULL };
        /* the next q's workspace, and its transform set and per-q host
         * state: no q has been prepared since it, so pside_t holds its */
        if (fa) { use_ws(cur_ws ^ 1); use_set(spec_tset); }
        /* `sides`: 1 and 2 are side 1 and side 0 alone, for --fill-ahead's
         * early side-1 apply; 3 both */
        /* --sym: a follower's side 1 is not issued -- not here either, where
         * it would otherwise be issued a whole q early. */
        if (((sides & 1) && symm != 2 &&
             issue_side1(sl, xm, jb, spec_fa >= 0 ? &ap : NULL, symm)) ||
            ((sides & 2) && issue_side(0, xm, jb, NULL, sl, symm))) {
            cudaStreamSynchronize(st_sv);
            if (st_fa) cudaStreamSynchronize(st_fa);
            if (st_sfa) cudaStreamSynchronize(st_sfa);
            return -1;
        }
        if ((sides & 1) && spec_fa >= 0) n_fill_ahead++;
        return 0;
    };
    for (uint32_t qi = 0;; qi++) {
        qsel_t generated, checked;
        const qsel_t *cur;
        qlat_t Lq;
        float ts1[3] = {0,0,0}, ts0[3] = {0,0,0}, tis = 0, trs = 0;
        float tsfa = 0;   /* --slab-fill-ahead's fills this q, beside applies */
        double th1 = 0, th0 = 0, qwall = host_ms(), tv = 0;
        double hspan0 = 0, hreg = 0, prologue_q = 0;
        /* Per-q locals for the same reason prologue_q is one: the
         * report divides every region by N == nqdone, so a q that is
         * abandoned before the accumulation block must contribute to
         * NEITHER side of that ratio. Charged straight into the
         * accumulators, they were added by lost q that never reached
         * nqdone++, inflating exactly these three lines against an
         * honest acc_qspan/acc_hspan and silently breaking the
         * region-sum reconciliation -- the hazard the comment at the
         * accumulation block names for the prologue. */
        double prep_q = 0, tdprep_q = 0, slab_q = 0;
        /* Same rule as prep_q/tdprep_q/slab_q, but these two cannot be
         * localised the same way: acc_td is charged per SLAB inside the loop,
         * and pipe_td_perq adds into tm several levels down. Snapshot and roll
         * back instead, on the one path that abandons a q after charging them
         * -- the all-slabs-skipped `continue` below, which does not increment
         * nqdone. Left alone, `acc_td / N` and the tm-derived `dev` divide a
         * numerator that includes lost q by a denominator that excludes them,
         * and the `unaccounted` residual can go negative. */
        const double     acc_td_q0 = acc_td;
        const double     acc_ovl_q0 = acc_ovl;
/* Abandoning a q means every band-level accumulator it charged INSIDE the slab
 * loop has to come back, because `nqdone` is not incremented and the band
 * summary still prints: the totals would then be divided by an N that excludes
 * the q, and `unaccounted` can go negative. That is the un-reconcilable stage
 * total finding 94 exists to forbid.
 *
 * It is a macro because there are THREE abandon sites, not one -- the nq_lost
 * path, the barren-q skip (a fully-sieved q with no two-sided survivor, no
 * longer a hard failure), and the cofactor-gate abort. Twice now this rollback
 * has been written out by hand at
 * one site and missed at the others: first acc_ovl was added to nq_lost alone,
 * then acc_td and tm were restored at the hard-failure break and not at the two
 * below it. Open-coding it is what keeps producing that bug.
 *
 * NOT included, deliberately: `nslab_skipped` and `ntd_skipped`. They are raw
 * band totals reported as counts, never divided by N, and a skip that really
 * happened should stay counted. The rule binds the per-q TIME accumulators. */
/* EXCEPT the previous q's record pass, owed into this one under --q-pipeline
 * (finding 135) and paid at its first trial division: that is a completed
 * q's work, and rolling it back with this q's took it out of the band's
 * `record` stage (carry_rec, carry_td). */
#define PIPE_Q_ROLLBACK() do { acc_td = acc_td_q0 + carry_td; acc_ovl = acc_ovl_q0; \
                               tm = tm_q0; tm.record += carry_rec; } while (0)
        const pipe_tm_t  tm_q0     = tm;
        int carry = C.rec_pending;
        double carry_td = 0, carry_rec = 0;
        if (cfg->qspan) { hspan0 = host_ms(); PIPE_CK(cudaEventRecord(qspan0)); }
        uint32_t hn = 0, nacc = 0, ncand = 0, nrel = 0;
        uint32_t hrow0 = 0;    /* row-0 points k_intersect_compact dropped */
        uint64_t side_surv1 = 0, side_surv0 = 0;
        uint32_t cofgate_found[2] = {0, 0};
        int td_verified = 0;
        /* The host loop exists to write files. With inline cofactorisation and
         * no candidate file, nothing reads the host mirrors, so neither the
         * copies nor the loop have to happen.
         *
         * cfg->emit_cof is NOT a third case: --emit-cof is in harness_only and
         * is rejected outright under --pipeline, so it is always NULL here.
         * Including it made this look like it had three outcomes when it has
         * two, and the end-of-band stats fold-in depends on this and
         * accumulate_stats being exact complements. */
        const int want_host = !cfg->cofactor || fc;

        wd_phase("q.select");
        int pre_issued = 0, ts_read = 0, ts1_read = 0, q_sfa_tr = 0, qr;
        /* --fill-ahead: this q's workspace, the one a q issued ahead was
         * issued into; q_fa says its side-1 fill ran ahead there */
        int q_fa = -1, q_tset = 0;
        /* --fill-ahead: the q after next becomes the next (slot A), carrying
         * what the issue point needs into this q's next_* below */
        int promoted = 0, promo_ready = 0;
        unsigned long long promo_wq = 0, promo_wrho = 0;
        if (fa) { cur_ws ^= 1; use_ws(cur_ws); }
        if (spec_have) {
            /* Pulled during the previous q's last slab. Its outcome is replayed
             * below, so a failed or exhausted source is reported at the same
             * loop top, with the same nqdone, as it would have been. */
            spec_have = 0;
            qr = spec_qr;
            generated = spec_raw;
            pre_issued = spec_issued;
            if (pre_issued) {
                th1 = spec_th1; th0 = spec_th0; q_fa = spec_fa; q_tset = spec_tset;
                q_sfa_tr = spec_sfa_tr;
            }
            spec_sfa_tr = 0;
            if (spec2.have) {
                spec2.have = 0;
                spec_have = 1; spec_issued = 0;
                spec_qr = spec2.qr; spec_raw = spec2.raw;
                spec_th1 = spec2.th1; spec_th0 = spec2.th0;
                spec_fa = spec2.fa; spec_tset = spec2.tset; spec_L = spec2.L;
                promoted = 1; promo_ready = spec2.ready;
                promo_wq = spec2.wq; promo_wrho = spec2.wrho;
            }
        } else if (count_limit_before(qi, nqdone)) {
            count_limit_reached = 1;
            break;
        } else {
            qr = pull_q(qi, &generated);
        }
        if (qr < 0) {
            fprintf(stderr, "  special-q generator failed after %u q\n",
                    nqdone);
            rc = -1; break;
        }
        if (qr == 0) {
            if (cfg->nq_max && nqdone >= cfg->nq_max)
                count_limit_reached = 1;
            else
                source_exhausted = 1;
            break;
        }
        cur = &generated;
        /* Validate again at the consumer boundary. bench_main validates every
         * input before scale derivation, but run_pipeline is a public entry
         * point and the streaming generator supplies later q directly here. */
        checked = *cur;
        {
            const qsel_validate_result_t qv =
                qsel_validate(&checked, POLY, cfg->sq_side);
            if (qv != QSEL_VALID) {
                const char *why = qv == QSEL_ERR_Q_RANGE ? "q outside [2,2^32)"
                                : qv == QSEL_ERR_Q_COMPOSITE ? "composite q"
                                : qv == QSEL_ERR_NOT_ROOT ? "rho is not a root"
                                : qv == QSEL_ERR_SIDE ? "invalid special-q side"
                                : "invalid exact polynomial";
                fprintf(stderr, "  q=%llu rho=%llu: special-q rejected: %s\n",
                        (unsigned long long)checked.q,
                        (unsigned long long)checked.rho, why);
                rc = -1; break;
            }
        }
        cur = &checked;
        /* The context every later report is read against, set HERE and not
         * further down: the seed checkpoint and the 30 s periodic checkpoint
         * below both already work on THIS q, and pipe_try_checkpoint's fsync is
         * the one host phase that can legitimately block for seconds. Set after
         * those, a stall in them was reported against the PREVIOUS special-q --
         * exactly the confusion the placement is supposed to prevent. */
        wd_q((unsigned long long)cur->q, (unsigned long long)cur->rho,
             (unsigned long long)nqdone);

        /* A cofactor queue can first fill in slab 1, 2, ... of q0. Such a
         * flush contains a partial q and is not a resume point. Seed a safe
         * empty/prefix checkpoint before any work so a crash can always keep
         * the .part and replay this q from a whole-q boundary. Check !nqdone
         * first and join any flush before reading ckpt_written so the flag is
         * never read while the flush worker could be writing it. */
        if (fr && cfg->cofactor && !nqdone) {
            if (cof_async && A.busy && cofa_wait(&A, &Q)) { rc = -1; break; }
            if (!ckpt_written && Q.n == 0)
                pipe_try_checkpoint(POLY, cfg, &ck, &QO, fr, fc, cur,
                                    base_rel + Q.nrel, base_nq + nqdone,
                                    &ckpt_written, &ckpt_warned);
        }

        /* ---- degradation ceiling ----
         *
         * A POLICY STOP, exactly like the norm-width cap above and for the
         * same reason. The per-slab soft skips trade yield for keeping the
         * band alive, which is right for a transient; past a point a band
         * that keeps making that trade has stopped doing the work it was
         * given, and nothing else will say so -- skipping is designed not to
         * fail the task, so the alternative is exiting 0 having emitted
         * almost nothing.
         *
         * Checked HERE, at the top of a q with no work done for it, because
         * that makes `cur` exactly the resume point and because the previous
         * q's ev[4] synchronise has already drained the stream. Checking it
         * mid-slab-loop would checkpoint a partial q.
         *
         * It drains and checkpoints -- every relation already earned is valid
         * and is kept -- but reports PIPE_RC_DEGRADED, so the exit status
         * says the band as a whole is not creditable. Draining is what this
         * shares with a clean stop; "the work unit succeeded" is not. See
         * BENCH_EXIT_DEGRADED in bench.h. */
        if (nq_lost >= (unsigned long long)PIPE_LOST_MAX ||
            nslab_skipped >= (unsigned long long)PIPE_SLAB_SKIP_MAX) {
            runlog_warn("  ** stopping at q=%llu: %llu slab(s) skipped and"
                        " %llu special-q lost entirely (limits %d slab / %d"
                        " q). The band ran, but its yield no longer means"
                        " anything. %s Relations already written are kept and"
                        " are valid.",
                        (unsigned long long)cur->q, nslab_skipped, nq_lost,
                        PIPE_SLAB_SKIP_MAX, PIPE_LOST_MAX,
                        /* Which remedy to name follows the MAJORITY, not
                         * the mere presence of a trial-division skip: one
                         * truncated list among a thousand bucket overflows
                         * used to print the PIPE_K advice and steer the
                         * operator away from the actual cause. Norm overflow
                         * is fatal now, so a TD skip can only be a truncated
                         * list -- a PIPE_K/mfb problem, never a bucket one. */
                        ntd_skipped * 2 >= nslab_skipped
                          ? "Mostly trial-division skips: the large-prime list"
                            " ran past PIPE_K per survivor, so check mfb and"
                            " PIPE_K rather than the bucket array."
                          : "Mostly bucket overflow: check this job's bucket"
                            " array size first (the counts above separate the"
                            " two).");
            wd_phase("stop.cofq_flush");
            if (cof_async && cofa_wait(&A, &Q)) { rc = -1; break; }
            if (cfg->cofactor && Q.n &&
                cofq_flush(&Q, &QO, cfg->lim0, cfg->lpb0, cfg->lim, cfg->lpb,
                           cfg->cof_rounds, cfg->cof_budget, cfg->cof_chunk, blocks,
                           cfg->threads, fr)) { rc = -1; break; }
            /* Guarded on fr, like the clean stop above and like the
             * norm-width cap: without a relation file there is nothing to
             * checkpoint, and letting ckpt_written be set anyway would print a
             * "resume at q=" line naming a .part that does not exist. */
            if (fr)
                pipe_try_checkpoint(POLY, cfg, &ck, &QO, fr, fc, cur,
                                    base_rel + (cfg->cofactor ? Q.nrel
                                        : (unsigned long long)acc_rel),
                                    base_nq + nqdone, &ckpt_written,
                                    &ckpt_warned);
            stopped = 1;
            degraded = 1;
            break;
        }

        /* ---- clean stop ----
         *
         * Checked here, with the next (q, rho) in hand but no work done for it,
         * because that pair is exactly the resume point: drain the queue so
         * every q already sieved reaches the file, checkpoint, and leave this
         * one for the next session. A planned stop loses nothing.
         *
         * This runs AFTER the validation gate above so that the pair written to
         * the sidecar is always one a rerun will accept -- and with the rho
         * qsel_validate canonicalised, not whatever width the source supplied.
         *
         * The stop file is for unattended runs, where there is no terminal to
         * press ^C in and a job queue needs a way to ask for the card back. */
        if (fr && !g_pipe_stop && cfg->stopfile && (qi & 63) == 0 &&
            bench_path_exists(cfg->stopfile)) {
            printf("\n  stop file %s exists\n", cfg->stopfile);
            g_pipe_stop = 1;
        }
        if (fr && g_pipe_stop) {
            printf("\n  stopping cleanly at q=%llu; draining the cofactor"
                   " queue\n", (unsigned long long)cur->q);
            wd_phase("stop.cofq_flush");
            if (cof_async && cofa_wait(&A, &Q)) { rc = -1; break; }
            if (cfg->cofactor && Q.n &&
                cofq_flush(&Q, &QO, cfg->lim0, cfg->lpb0, cfg->lim, cfg->lpb,
                           cfg->cof_rounds, cfg->cof_budget, cfg->cof_chunk, blocks,
                           cfg->threads, fr)) { rc = -1; break; }
            pipe_try_checkpoint(POLY, cfg, &ck, &QO, fr, fc, cur,
                                base_rel + (cfg->cofactor ? Q.nrel
                                                          : (unsigned long long)acc_rel),
                                base_nq + nqdone, &ckpt_written, &ckpt_warned);
            stopped = 1;
            break;
        }
        /* Without --cofactor the host join loop writes each q's relations as it
         * finishes, so every q boundary is a valid resume point and the only
         * question is how often to pay the fsync. Under --cofactor this is
         * handled at the flush instead, on the same PIPE_CKPT_MS clock, and
         * doing it here as well would record a point the queue's contents are
         * not in the file for. */
        if (fr && !cfg->cofactor && qi && host_ms() - t_ckpt > PIPE_CKPT_MS) {
            t_ckpt = host_ms();
            pipe_try_checkpoint(POLY, cfg, &ck, &QO, fr, fc, cur,
                                base_rel + (unsigned long long)acc_rel,
                                base_nq + nqdone, &ckpt_written, &ckpt_warned);
        }

        wd_phase("q.lattice");
        if (build_lat(cur, &Lq)) { rc = -1; break; }
        /* --sym: what this q is to the snapshot, decided once.  A LEADER
         * takes the snapshot over from here, so a follower of the previous
         * orbit can no longer read it -- which is safe because an orbit's
         * members are consecutive and a leader's slab 0 is only ever issued
         * ahead from the LAST slab of the q before it. */
        const int q_sym = sym_mode_of(cur);
        if (q_sym == 1) {
            sym_q = cur->q; sym_rho = cur->rho;
            /* NOT sym_slabs_issued = 0, AND THAT IS THE WHOLE POINT OF
             * pre_issued HERE.  --q-pipeline issues a leader's slab 0 from
             * inside the PREVIOUS q's last slab, before this line runs, so
             * zeroing the count here throws that issue away.  With one slab
             * it is the only one there is, the count never reaches nslab, and
             * every follower in the band falls back to a full sieve -- the
             * feature silently does nothing, at full cost, with no wrong
             * answer to show for it.  A q that was NOT issued ahead starts at
             * zero as it must. */
            sym_slabs_issued = pre_issued ? 1u : 0u;
            sym_broken = 0;
            n_sym_leader++;
        } else if (q_sym == 2) {
            n_sym_shared++;
        } else if (sym_on && cur->sym_map) {
            n_sym_missed++;
        }
        if (cfg->verbose_q)
            printf("\n  q = %llu, rho = %llu\n",
                   (unsigned long long)cur->q,
                   (unsigned long long)cur->rho);

        {
            /* SHORT-CIRCUITS ON FAILURE, like the `||` chain this replaced.
             * Running side 0 after side 1 has already failed launches more CUDA
             * work against a sticky error, and CUDA_CHECKED then reports side 0
             * for side 1's fault. A SKIP short-circuits too -- one side being
             * unfittable is enough to pass over the q, and the warning naming
             * the side has already been printed by the side that raised it. */
            if (cfg->qspan) {
                prologue_q = host_ms() - hspan0;
                hreg = host_ms();
            }
            wd_phase("q.prepare");
            /* --fill-ahead: this q's transform set, a fresh one when it is
             * prepared here */
            if (fa) {
                if (!pre_issued) q_tset = next_set();
                use_set(q_tset);
            }
            /* A q issued ahead was prepared at the issue point. */
            const int pq = pre_issued ? 0
                                      : prepare_sides(&Lq, &th1, &th0, 0,
                                                      0, 0, q_sym);
            if (pq == PIPE_Q_SKIP) {
                if (++nqskip >= (unsigned long long)PIPE_SKIP_MAX) {
                    /* A POLICY STOP, NOT A CRASH. Falling out with rc = -1
                     * skipped the post-loop cofactor flush (guarded on rc == 0)
                     * and threw away every relation queued since the last one,
                     * then reported the band as FAILED with no checkpoint. This
                     * is a deliberate stop on a known condition, so it drains
                     * and checkpoints exactly like the stop-file path.
                     *
                     * IT DOES NOT EXIT LIKE ONE. `capped` carries the reason
                     * out to the return mapping, which reports it as
                     * PIPE_RC_UNSUPPORTED: draining is what the two stops share,
                     * "this work unit succeeded" is not. */
                    if (g_pipe_need_limbs > 0)
                        runlog_warn("  ** %llu special-q skipped for norm width;"
                                    " this build is too narrow for the job."
                                    " Rebuild with `make BN_LIMBS=%d` (this"
                                    " build carries %d) and run ./normscan over"
                                    " the band first.",
                                    nqskip, g_pipe_need_limbs, BN_LIMBS);
                    else
                        runlog_warn("  ** %llu special-q skipped for norm width;"
                                    " this build is too narrow for the job and"
                                    " no supported BN_LIMBS is wide enough for"
                                    " every skipped (q,rho). Run ./normscan"
                                    " over the band.", nqskip);
                    wd_phase("stop.cofq_flush");
                    if (cof_async && cofa_wait(&A, &Q)) { rc = -1; break; }
                    if (cfg->cofactor && Q.n &&
                        cofq_flush(&Q, &QO, cfg->lim0, cfg->lpb0, cfg->lim,
                                   cfg->lpb, cfg->cof_rounds, cfg->cof_budget, cfg->cof_chunk,
                                   blocks, cfg->threads, fr)) { rc = -1; break; }
                    /* Guarded on fr, like the degradation ceiling above.
                     * pipe_checkpoint returns 0 -- success -- at its own
                     * `if (!fr || !cfg->relations)` guard, i.e. it reports
                     * success for correctly doing nothing, so calling this
                     * unguarded set ckpt_written with no sidecar on disk and
                     * the terminal message then printed "checkpoint written,
                     * resume at q=0" naming a .part that was never created.
                     * Reachable only by plain benchmarking on a too-narrow
                     * build, so it cost a wrong message rather than a wrong
                     * outcome -- but the two policy stops must not disagree
                     * about the same hazard. */
                    if (fr)
                        pipe_try_checkpoint(POLY, cfg, &ck, &QO, fr, fc, cur,
                                            base_rel + (cfg->cofactor ? Q.nrel
                                                : (unsigned long long)acc_rel),
                                            base_nq + nqdone, &ckpt_written,
                                            &ckpt_warned);
                    stopped = 1;
                    capped = 1;
                    break;
                }
                continue;              /* next q; nqdone is not incremented */
            }
            if (cfg->qspan) { prep_q   = host_ms() - hreg; hreg = host_ms(); }
            wd_phase("q.td_prepare");
            /* A q issued ahead had its tables built when it was prepared. */
            const int td_ahead = pipe_td_take_next(&C, &Lq, pre_issued);
            if (pq < 0 ||
                (!td_ahead && pipe_td_prepare_q(&C, fbs1, fbs0, &Lq, cfg, &tm, &S1, &S0))) {
                rc = -1; break;
            }
            /* AFTER the skip check, not before: last_q names the band's final
             * progress point and feeds the BOINC fraction, and a skipped q was
             * never sieved. */
            last_q = *cur;
        }

        /* Only the area-dependent part lives inside this loop. For
         * SLABBED=false slab_plan has exactly one entry and if constexpr
         * removes every continuation-state operation from device code. */
        if (cfg->qspan) { tdprep_q = host_ms() - hreg; hreg = host_ms(); }
        uint32_t nslab_skipped_q = 0;   /* soft-skipped slabs, THIS q */
        /* --q-pipeline: the slab about to be processed was already issued,
         * at the previous slab's issue point (or, for slab 0, the previous
         * q's). Only its joins remain, and its walk cursors were turned
         * there. */
        int ahead = pre_issued;
        /* --q-pipeline: the next q was prepared during this q's last slab
         * (next_prepared), and may be issued (next_ready); its (q, rho) for
         * the watchdog at the issue. q-level because the end-of-q drain
         * below needs them after the slab loop. */
        int next_prepared = promoted, next_ready = promo_ready;
        unsigned long long next_wq = promo_wq, next_wrho = promo_wrho;
        /* --q-prep: the next q's preparation was moved from before this q's
         * last join to its trial division (td_busy_wait), and is still owed. */
        int prep_deferred = 0;
        /* The next slab's cursors were already turned at THIS slab's issue
         * point, so the end-of-slab advance must not swap them again. Set
         * only at that issue point, cleared at the top of every slab: one
         * meaning, one slab. */
        int rotated = 0;
        /* Intra-q deferred E[14] state: e14_hn, e14_slab and e14_td_ms hold
         * the deferred slab's survivor count, slab index and launch-side TD
         * time until E[14] confirms it was not truncated (matching the
         * non-deferred TDF_LIST_TRUNCATED and slab-0 checkpoint paths);
         * td_adv_rows holds the deferred pipe_td_advance_small delta so d_sm
         * stays at the deferred slab's j_base until pay_e14 completes. */
        uint32_t e14_hn = 0, e14_slab = 0, td_adv_rows = 0;
        double e14_td_ms = 0.0;
        /* This slab's candidates into the cofactor queue at Q.n: n of them, or
         * with dn TD's device count of at most n. Shared by spec_enqueue, the
         * normal post-TD enqueue, and pay_e14's rare ccap-growth path. */
        auto enqueue = [&](uint32_t n, const uint32_t *dn) -> int {
            return cof_enqueue(blocks, cfg->threads,
                               C.d_ccof[0], C.d_cbits[0],
                               C.d_ccof[1], C.d_cbits[1], C.d_ca, C.d_cb,
                               C.d_cfac[0], C.d_cfn[0],
                               C.d_cfac[1], C.d_cfn[1],
                               n, Q.n, cfg->lpb0, cfg->lpb, &Q, dn);
        };
        /* In-loop cofactor flush + slab-0 periodic checkpoint. Shared by both
         * the main slab enqueue site and pay_e14's rare ccap-growth path so
         * neither can flush inline while an async flush is in flight. */
        auto flush_in_loop = [&](uint32_t fl_slab) -> int {
            auto want_ck = [&] {
                return fr && fl_slab == 0 &&
                    (!ckpt_written || host_ms() - t_ckpt > PIPE_CKPT_MS);
            };
            if (cof_async) {
                /* Hand-over barrier: enqueues wrote Q on stream 0 and the
                 * flush thread reads them on A.stream. td_record_join just
                 * drained stream 0 past prior enqueues in the common case, and
                 * this catches rec_pending == 0 too. */
                if (CUDA_CHECKED(cudaStreamSynchronize(0))) return -1;
                /* Serialised: join any prior flush before handing over the
                 * next so relation order is identical to the inline path. */
                if (cofa_wait(&A, &Q)) return -1;
                /* Evaluated AFTER cofa_wait, since the flush thread writes
                 * ckpt_written. */
                if (want_ck()) {
                    t_ckpt = host_ms();
                    A.ck_pending  = 1;
                    A.ck_P        = POLY;
                    A.ck          = &ck;
                    A.ck_O        = &QO;
                    A.ck_fc       = fc;
                    A.ck_base_rel = base_rel;
                    A.ck_written  = &ckpt_written;
                    A.ck_warned   = &ckpt_warned;
                    A.ck_next     = *cur;
                    A.ck_nq       = base_nq + nqdone;
                }
                cofa_start(&A, &Q, &QO, cfg, blocks, fr);
                return 0;
            }
            if (cofq_flush(&Q, &QO, cfg->lim0, cfg->lpb0,
                           cfg->lim, cfg->lpb, cfg->cof_rounds,
                           cfg->cof_budget, cfg->cof_chunk,
                           blocks, cfg->threads, fr))
                return -1;
            if (want_ck()) {
                t_ckpt = host_ms();
                pipe_try_checkpoint(POLY, cfg, &ck, &QO, fr, fc, cur,
                                    base_rel + Q.nrel,
                                    base_nq + nqdone,
                                    &ckpt_written, &ckpt_warned);
            }
            return 0;
        };
        /* Drain an intra-q deferred E[14] join from an earlier slab of this q.
         * Fast path (nacc <= ccap): synchronises E[14], checks flags, and adds
         * the slab's survivors, TD time and already-enqueued candidates. Rare
         * growth path (nacc > ccap): pipe_td_e14_join grew cand buffers and
         * re-ran the record pass, so we flush Q if needed (and attempt a
         * checkpoint when the deferred slab is slab 0) and enqueue pnacc here. */
        auto pay_e14 = [&]() -> int {
            if (!C.e14_pending) return 0;
            uint32_t pnacc = 0;
            int grew = 0;
            const uint32_t phn = e14_hn;
            const uint32_t pslab = e14_slab;
            const double ptd_ms = e14_td_ms;
            e14_hn = 0;
            e14_slab = 0;
            e14_td_ms = 0.0;
            const double e0 = host_ms();
            const int er = pipe_td_e14_join<SLABBED>(&C, &Lq, cfg, blocks,
                                                     cfg->threads, !want_host,
                                                     &tm, &pnacc, &grew);
            const double join_ms = host_ms() - e0;
            if (er < 0) return -1;
            if (er > 0) {
                ntd_skipped++;
                nslab_skipped++;
                nslab_skipped_q++;
                return 0;
            }
            acc_td += ptd_ms + join_ms;
            hn += phn;
            nacc += pnacc;
            if (grew) {
                if (cfg->cofactor && pnacc) {
                    const double cf0 = host_ms();
                    double cf_t = 0;
                    if (Q.n + pnacc > Q.cap) {
                        const double j0 = host_ms();
                        if (pipe_td_record_join(&C, &tm)) return -1;
                        cf_t += host_ms() - j0;
                        wd_phase("slab.cofq_flush");
                        if (flush_in_loop(pslab)) return -1;
                    }
                    if (pnacc > Q.cap) {
                        runlog_warn("  q=%llu: %u candidates exceeds the"
                                    " %u-slot cofactor queue",
                                    (unsigned long long)cur->q, pnacc, Q.cap);
                        return -1;
                    }
                    wd_phase("slab.cof_enqueue");
                    if (enqueue(pnacc, NULL)) return -1;
                    wd_phase("slab.trialdiv");
                    Q.n += pnacc;
#if COFQ_TEST_HASH
                    tb_qh_host++;
#endif
                    acc_td += cf_t;
                    tm.cofac += host_ms() - cf0 - cf_t;
                }
            } else if (cfg->cofactor && pnacc) {
                Q.n += pnacc;
#if COFQ_TEST_HASH
                tb_qh_spec++;
#endif
            }
            return 0;
        };
        /* The per-q continuation advance, factored out because THREE paths
         * must run it and one of them is a skip: the ordinary end of the slab
         * loop, and the trial-division skip that keeps going. Returns -1 on a
         * device failure. Skipping it leaves the next slab reading the
         * previous slab's walk positions against its own j_base. When the
         * next slab was issued ahead, its cursors were already rotated at the
         * issue point; only trial division's small-prime origin moves here. */
        auto advance_slab = [&](uint32_t sl, uint32_t rows) -> int {
            if constexpr (SLABBED) {
                if (sl + 1 < slab_plan->nslab) {
                    if (C.e14_pending) {
                        /* Defer advancing d_sm until pay_e14 finishes so the
                         * rare nacc > ccap re-record still sees this slab's
                         * j_base. */
                        td_adv_rows += rows;
                    } else if (pipe_td_advance_small(&C, rows, blocks, cfg->threads)) {
                        return -1;
                    }
                    if (!rotated) {
                        /* --slab-fill-ahead needs --q-pipeline, which turns
                         * the cursors at every issue point; a swap here
                         * would put the ahead fill's output out of turn */
                        if (S1.walk_x) {
                            fprintf(stderr, "  internal error: slab %u advanced"
                                    " without its issue point's turn under"
                                    " --slab-fill-ahead\n", sl);
                            return -1;
                        }
                        std::swap(S1.walk_cur, S1.walk_next);
                        std::swap(S0.walk_cur, S0.walk_next);
                    }
                }
            } else {
                (void)sl; (void)rows;
            }
            return 0;
        };
        for (uint32_t slab = 0; slab < slab_plan->nslab; slab++) {
            wd_slab(slab, slab_plan->nslab);
            const uint32_t j_base = slab_jbase_at(slab_plan, slab);
            const uint32_t J_here = slab_rows_at(slab_plan, cfg->J, slab);
            const uint32_t xmax = I * J_here;
            const uint32_t nbitword = xmax >> 5;
            float sf1 = 0, sa1 = 0, sf0 = 0, sa0 = 0;
            float sfa1 = 0;      /* --slab-fill-ahead: this slab's ahead fill */
            int sfa_used = 0;
            uint32_t hn_s = 0, nacc_s = 0;
            double td_start, tv_before, cf_start, join_start;

            /* Split soft from hard. A positive return is "this slab is
             * unusable, skip it"; negative is a real device/API failure that
             * the band cannot continue past. Short-circuit || is kept: if
             * side 1 is unusable there is no point sieving side 0, and the
             * skip below means neither side's survbits are ever read. */
            int sv1, sv0 = 0;
            rotated = 0;
            /* --q-pipeline: preparing the next q. This q's transform time
             * first (preparing the next q records the same two events again,
             * and that wait also guarantees this q's table uploads have left
             * the pinned staging buffers the preparation overwrites); then
             * the plat/rowrt sets swap and, slabbed, the walk cursors turn,
             * because the next q's k_transform writes them while this q's TD
             * still reads its own (tdS1/tdS0, taken before). Pulls the next
             * q once -- the source is a generator -- and leaves spec_* for
             * the loop top. next_ready says it is prepared and may be issued.
             * Shared by both call sites so the two cannot drift. */
            td_side_t tdS1 = {}, tdS0 = {};
            auto prepare_next_q = [&](int defer_td_tables = 0) -> int {
                if (pipe_read_transform(&S1, &S0, ts1_read ? NULL : &ts1[0], &ts0[0])) return -1;
                ts_read = 1;
                const int pre = sfa_pre;
                sfa_pre = 0;
                /* THE PULL COMES FIRST, ahead of the swap below, because with
                 * --sym the swap depends on what was pulled: a follower runs
                 * no side-1 transform, so swapping side 1's set would leave
                 * S1.plat holding the q BEFORE its leader -- which is exactly
                 * what the follower's resieve must not walk.  Nothing between
                 * here and the swap reads plat: the pull is host-only, and so
                 * is the sfa_pre read above. */
                if (!spec_have) {
                    spec_have = 1;
                    wd_phase("q.select_next");
                    spec_qr = pull_q(qi + 1, &spec_raw);
                }
                const int nsym = spec_qr == 1 ? sym_mode_of(&spec_raw) : 0;
                /* --fill-ahead: the next set in turn instead of the other of
                 * two */
                if (fa) {
                    spec_tset = next_set();
                    use_set(spec_tset);
                } else {
                    /* side 1's set stays put for a follower: it is the
                     * leader's, and the follower is about to read it */
                    if (nsym != 2) pside_swap_alt(&S1);
                    pside_swap_alt(&S0);
                }
                /* Slabbed: the next q's k_transform writes walk_cur, which
                 * this last slab's TD still reads; turn the cursors as for a
                 * next slab. Under across-q --slab-fill-ahead (pre), side 1's
                 * transform already wrote walk_x and its slab-0 ahead fill
                 * wrote walk_next, so promote walk_x -> walk_cur and preserve
                 * walk_next while keeping this slab's start in walk_spare. */
                if (SLABBED) {
                    if (pre)            pside_rotate_walk_sfa_q(&S1);
                    else if (nsym != 2) pside_rotate_walk(&S1);
                    pside_rotate_walk(&S0);
                }
                spec_issued = 0; spec_sfa_tr = 0;
                spec_th1 = spec_th0 = 0;
                spec_fa = -1;
                if (spec_qr == 1) {
                    qsel_t vq = spec_raw;
                    if (qsel_validate(&vq, POLY, cfg->sq_side) == QSEL_VALID) {
                        qlat_t Ln;
                        if (pre) {
                            Ln = spec_L;
                        } else {
                            /* build_lat is qlat_build for a q with no map,
                             * and the leader's basis mapped for a follower. */
                            if (build_lat(&vq, &Ln)) return -1;
                            spec_L = Ln;
                        }
                        next_wq = vq.q; next_wrho = vq.rho;
                        /* The watchdog names the q being worked on: the next
                         * one while it is prepared, this one again after. */
                        wd_q((unsigned long long)vq.q, (unsigned long long)vq.rho,
                             (unsigned long long)nqdone);
                        wd_phase("q.prepare_next");
                        /* Under across-q --slab-fill-ahead, side 0's k_transform
                         * runs on st_sfa beside side 1's slab-0 apply instead of
                         * serialising ahead of it on st_sv. Wait for this slab's
                         * side-0 fill (S0.ev[2]) first so its dead output cursor
                         * (now S0.walk_cur) is free. */
                        cudaStream_t stx0 = 0;
                        if (pre) {
                            if (!pipe_event_done(S0.ev[2]) &&
                                CUDA_CHECKED(cudaStreamWaitEvent(st_sfa, S0.ev[2], 0)))
                                return -1;
                            stx0 = st_sfa;
                        }
                        /* Silent here, and the setup print is left as the
                         * single-queued run leaves it: a q prepared ahead is
                         * not yet a q the band has reached. */
                        const int nv = norm_verbose;
                        norm_verbose = 0;
                        const int pn = prepare_sides(&Ln, &spec_th1, &spec_th0,
                                                     1, pre, stx0, nsym);
                        norm_verbose = nv;
                        /* Its small-prime TD tables too, so its loop top only
                         * swaps them in (pipe_td_take_next). */
                        /* --fill-ahead: its side-1 fill, now, before the
                         * host builds the tables below */
                        const int pf = pn == 0 && fa ? fill_ahead(cur_ws ^ 1) : 0;
                        if (pn == 0 && fa && !pf) spec_fa = cur_ws ^ 1;
                        /* the fill's issue named itself; the tables are not it */
                        wd_phase("q.prepare_next");
                        const int pt = (pn == 0 && !pf && !defer_td_tables)
                            ? pipe_td_prepare_next(&C, fbs1, fbs0, &Ln, cfg, &tm, st_sv, &S1, &S0)
                            : 0;
                        wd_q((unsigned long long)cur->q, (unsigned long long)cur->rho,
                             (unsigned long long)nqdone);
                        if (pn < 0 || pt || pf) return -1;
                        /* A skip is not issued: the loop top prepares the q
                         * again, warns and counts it if it gets that far. */
                        next_ready = pn == 0;
                        if (next_ready && pre) spec_sfa_tr = 1;
                    }
                    /* An invalid q is not issued; the loop top validates it
                     * again and fails there, exactly as it would have. */
                }
                return 0;
            };
            /* --fill-ahead: the q after next, during this q's TD, once the
             * next q's sieve is issued (spec_issued) and nothing is in
             * spec2. Its uploads queue on st_sv behind that sieve, which
             * reads the tables they replace; its transforms and side-1 fill
             * go on st_fa, into this q's workspace (its records are scanned)
             * and the set after the next q's, so they run beside the next
             * q's applies. First the next q's TD tables, one ahead as ever,
             * on the legacy stream ahead of its TD; and the pinned staging
             * this rewrites is free once the next q's uploads have run
             * (ev_up, behind this q's sieve, which is joined). */
            auto want_after_next = [&]() -> int {
                return fa && spec_have && spec_issued && !spec2.have &&
                       slab + 1 == slab_plan->nslab && !g_pipe_stop &&
                       !count_limit_before(qi + 2, nqdone + 2);
            };
            auto prepare_after_next = [&]() -> int {
                if (CUDA_CHECKED(cudaEventSynchronize(S1.ev_up)) ||
                    CUDA_CHECKED(cudaEventSynchronize(S0.ev_up)))
                    return -1;
                /* the next q's TD tables last: they are needed only at its
                 * TD, and the transforms are what the card waits on */
                auto next_tables = [&]() -> int {
                    return !(C.sm_next_ok && C.sm_next_q == spec_L.q &&
                             C.sm_next_rho == spec_L.rho) &&
                           pipe_td_prepare_next(&C, fbs1, fbs0, &spec_L, cfg, &tm, 0, &S1, &S0);
                };
                spec2.have = 1; spec2.ready = 0; spec2.fa = -1;
                spec2.th1 = spec2.th0 = 0;
                wd_phase("q.select_after_next");
                spec2.qr = pull_q(qi + 2, &spec2.raw);
                if (spec2.qr != 1) return next_tables() ? -1 : 0;
                qsel_t vq = spec2.raw;
                /* an invalid q is not issued; its loop top fails on it */
                if (qsel_validate(&vq, POLY, cfg->sq_side) != QSEL_VALID)
                    return next_tables() ? -1 : 0;
                if (build_lat(&vq, &spec2.L)) return -1;
                spec2.wq = vq.q; spec2.wrho = vq.rho;
                wd_q((unsigned long long)vq.q, (unsigned long long)vq.rho,
                     (unsigned long long)nqdone);
                wd_phase("q.prepare_after_next");
                spec2.tset = next_set();
                use_set(spec2.tset);
                const int nv = norm_verbose;
                norm_verbose = 0;
                const int pn = prepare_sides(&spec2.L, &spec2.th1, &spec2.th0, 1);
                norm_verbose = nv;
                const int pf = pn == 0 ? fill_ahead(cur_ws) : 0;
                wd_phase("q.prepare_after_next");
                wd_q((unsigned long long)cur->q, (unsigned long long)cur->rho,
                     (unsigned long long)nqdone);
                if (pn < 0 || pf) return -1;
                /* a skip is not issued: its loop top prepares it again */
                spec2.ready = pn == 0;
                if (spec2.ready) { spec2.fa = cur_ws; n_two_ahead++; }
                return next_tables() ? -1 : 0;
            };
            /* ONE POINT, every arm: once this slab is fully issued and before
             * its last join. TD's views are taken here (nothing between here
             * and TD changes them, except the swap and rotation below, which
             * is why they come first). On --q-pipeline's last slab, the next
             * q is prepared here too, on the host, while this slab's sieve
             * runs -- not after this q's intersect, where the card waited for
             * it (0.39 ms/q at C143, finding 113). Its uploads and k_transform
             * queue on st_sv behind this slab's apply. Same stop and budget
             * conditions as the issue point used, which now only issues.
             *
             * NOT HERE when this slab's sieve has already finished (--q-prep
             * auto): there is then no wait to hide the preparation in, and
             * the card idled through it and the next q's TD tables -- ~0.4 ms
             * in 48% of C143's q (finding 120). It moves to this slab's trial
             * division (td_busy_wait), after the intersection and TD's
             * kernels are queued. --q-prep td moves it always, join never.
             *
             * A FAILURE HERE MAY NOT BE THE PREPARATION'S. This slab's sieve
             * is still in flight, so a fault in its fill or apply surfaces
             * at the first CUDA call made here, not at its join. Drain, and
             * say so, rather than let the error name the next q's upload. */
            auto want_next_q = [&]() -> int {
                return qpipe && slab + 1 == slab_plan->nslab && !g_pipe_stop &&
                       !count_limit_before(qi + 1, nqdone + 1);
            };
            auto views_and_prep = [&]() -> int {
                tdS1 = pipe_td_side(&S1);
                tdS0 = pipe_td_side(&S0);
                /* --sym: plat and rowrt are already the leader's -- a
                 * follower prepared no side 1 -- but the walk cursors are
                 * per SLAB, and only a fill advances them.  The resieve
                 * replays them, so it gets the leader's, from the snapshot
                 * taken inside the leader's own slab. */
                if (q_sym == 2 && sym_walk)
                    /* walk_sym, not walk_cur: the snapshot is packed to 4 B
                     * and walk_cur is walk_t. Assigning it here used to work
                     * only because both were pl_traits<COMPACT>::walk_t. */
                    tdS1.walk_sym = sym_walk + (size_t)slab * S1.nfb;
                if (!want_next_q()) return 0;
                /* --fill-ahead: prepared already, two ahead, during the
                 * previous q's TD (promoted from spec2 at the loop top) */
                if (next_prepared) return 0;
                /* S0.ev[5] is the last of this slab's sieve on its stream */
                if (cfg->q_prep == PIPE_QPREP_TD ||
                    (cfg->q_prep == PIPE_QPREP_AUTO && pipe_event_done(S0.ev[5]))) {
                    prep_deferred = 1;
                    return 0;
                }
                next_prepared = 1;
                if (prepare_next_q()) {
                    /* and st_fa, where the preparation may have queued the
                     * next q's transforms and fill */
                    cudaError_t e = cudaStreamSynchronize(st_sv);
                    if (st_fa) {
                        const cudaError_t ef = cudaStreamSynchronize(st_fa);
                        if (e == cudaSuccess) e = ef;
                    }
                    if (st_sfa) {
                        const cudaError_t ef = cudaStreamSynchronize(st_sfa);
                        if (e == cudaSuccess) e = ef;
                    }
                    fprintf(stderr, "  q=%llu: the error above surfaced while"
                            " preparing the next q, with this q's last slab"
                            " still sieving (%s); either may be its source\n",
                            (unsigned long long)cur->q, cudaGetErrorString(e));
                    return -1;
                }
                return 0;
            };
            /* --q-prep: the deferred preparation, run by pipe_td_perq once
             * phase 2 is queued -- the card has that to itself while the host
             * works -- and issued, as the issue point would have, if it may
             * be. The intersection and record scan were already waited for,
             * so nothing the next sieve overwrites is still read (it queues
             * behind them on st_sv in any case), and TD reads none of it. Its
             * time comes out of TD's (t_busy). */
            double t_busy = 0;
            auto td_busy_wait = [&]() -> int {
                const int deferred = prep_deferred && want_next_q();
                prep_deferred = 0;
                if (!deferred && !want_after_next()) return 0;
                const double h0 = host_ms();
                int r = 0;
                if (deferred) {
                    const int defer_td = sfa;
                    next_prepared = 1;
                    r = prepare_next_q(defer_td);
                    if (!r && next_ready && !g_pipe_stop) {
                        wd_q(next_wq, next_wrho, (unsigned long long)nqdone);
                        wd_phase("q.issue_next");
                        r = issue_ahead(0, 3, sym_mode_of(&spec_raw));
                        if (!r) { spec_issued = 1; n_ahead_q++; n_ahead_td++; }
                        if (!r && defer_td) {
                            wd_phase("q.prepare_next");
                            r = pipe_td_prepare_next(&C, fbs1, fbs0, &spec_L, cfg, &tm, 0, &S1, &S0);
                        }
                        wd_q((unsigned long long)cur->q, (unsigned long long)cur->rho,
                             (unsigned long long)nqdone);
                    }
                }
                /* --fill-ahead: and the q after next, behind it */
                if (!r && want_after_next()) r = prepare_after_next();
                wd_phase("slab.trialdiv");
                t_busy += host_ms() - h0;
                if (!r) return 0;
                /* This slab's TD is in flight: a fault in it can surface in
                 * the preparation's calls as easily as in their own. Every
                 * stream drains (st_fa holds the preparations' transforms
                 * and fills), so the unwind frees nothing still in use. */
                cudaStreamSynchronize(st_sv);
                if (st_fa) cudaStreamSynchronize(st_fa);
                if (st_sfa) cudaStreamSynchronize(st_sfa);
                const cudaError_t e = cudaStreamSynchronize(0);
                fprintf(stderr, "  q=%llu slab %u: the error above surfaced while"
                        " preparing the next q under this slab's trial division"
                        " (%s); either may be its source\n",
                        (unsigned long long)cur->q, slab, cudaGetErrorString(e));
                return -1;
            };
            if (ahead) {
                ahead = 0;
                if (views_and_prep()) { rc = -1; break; }
                /* --q-pipeline: both sides were issued back to back on st_sv
                 * at the previous slab's or q's issue point, so only the joins
                 * remain.
                 * On a soft skip this behaves like the concurrent arm: side 0
                 * ran anyway, and the q is abandoned below either way. */
                /* --sym: a follower had no side-1 work issued for it, so
                 * there is nothing to join; the leader's count stands in.
                 * s1_mean_record was upstream's recorder; ours is row 75's
                 * sp_auto_hist_record_s1, which takes the histogram. */
                if (q_sym == 2) {
                    sv1 = 0;
                    S1.nsurv = sym_nsurv[slab];
                    sp_auto_hist_record_s1(&sp_hist, slab, S1.nsurv, J_here);
                    /* ROW 88: and sv_sfa stops describing this slab. It is
                     * assigned ONLY in issue_side1, which a follower never
                     * calls, so without this it keeps the leader's last slab's
                     * value -- making every follower slab count an ahead fill
                     * that is not its own (the band report read 7 of 8 where 3
                     * ran) and re-time the leader's last fill into this q's
                     * `side-1 fill ahead` total. Harmless to the relations,
                     * which is why the identity gate passes either way; wrong
                     * in every number. Could not arise before row 88: only
                     * --sym makes a q that issues no side 1, and --sym forbade
                     * --slab-fill-ahead. */
                    sv_sfa = -1;
                } else {
                    sv1 = pipe_side_sieve_join(1, &S1, &sf1, &sa1, 1);
                    if (!sv1) {
                        sp_auto_hist_record_s1(&sp_hist, slab, S1.nsurv, J_here);
                        if (q_sym == 1) sym_slab_done(slab);
                    }
                }
                /* --fill-ahead: side 1's fill ran on st_fa, timed there; the
                 * apply waited on its end, so both events are complete */
                if (sv1 >= 0 && q_fa >= 0)
                    sf1 += (float)time_kernel(fa_t0[q_fa], fa_t1[q_fa]);
                /* --slab-fill-ahead: on st_sfa beside the previous slab's
                 * apply; read now, while its events are this slab's, and
                 * banked apart (tsfa) with the slab's other times below */
                if (sv1 >= 0 && sv_sfa >= 0) {
                    sfa1 = (float)time_kernel(fa_t0[sv_sfa], fa_t1[sv_sfa]);
                    sfa_used = 1;
                }
                if (sv1 >= 0 && q_sfa_tr && slab == 0) {
                    if (CUDA_CHECKED(cudaEventSynchronize(sfa_tr1))) {
                        cudaStreamSynchronize(st_sv);
                        rc = -1; break;
                    }
                    ts1[0] = time_kernel(sfa_tr0, sfa_tr1);
                    ts1_read = 1;
                }
                /* Side 1 failing hard is not a reason to call into a sticky
                 * error again and have it blamed on side 0. Drain the stream
                 * so `done:` frees nothing a kernel is still writing. */
                if (sv1 < 0) cudaStreamSynchronize(st_sv);
                else sv0 = pipe_side_sieve_join(0, &S0, &sf0, &sa0, 1);
            } else if (concurrent) {
                /* Both sides go to the device before either is awaited, and
                 * NOTHING between the two issues may touch the legacy default
                 * stream -- see pipe_side_sieve_issue. The short-circuit below
                 * is therefore gone in this arm: side 0 has already been
                 * issued by the time side 1's overflow is known. That costs a
                 * wasted side-0 slab on the rare soft skip and buys the thing
                 * the option exists for.
                 *
                 * It also makes S0's walk state current on that path, where
                 * the serial arm leaves it stale -- but the `break` below
                 * abandons the whole q either way, so no later slab reads it
                 * and the two arms stay behaviourally identical. Do not use
                 * this to turn that break into a continue: it would be correct
                 * HERE and wrong in the serial arm, which is exactly the kind
                 * of divergence output identity cannot catch. */
                int i1 = issue_side(1, xmax, j_base);
                int i0 = i1 ? -1 : issue_side(0, xmax, j_base, NULL, slab);
                /* A failed ISSUE leaves launches in flight with nobody to
                 * await them, and `done:` below frees the bucket array they
                 * are writing into. Drain before unwinding. */
                if (i1 || i0) { cudaDeviceSynchronize(); rc = -1; break; }
                /* qpipe is never granted with --fill-concurrent: views only. */
                if (views_and_prep()) { rc = -1; break; }
                sv1 = pipe_side_sieve_join(1, &S1, &sf1, &sa1, concurrent);
                /* NO --sym handling here ON PURPOSE: this is the
                 * --fill-concurrent path, and bench_main REFUSES
                 * --fill-concurrent together with --sym, so q_sym is never
                 * anything but 0 by the time control reaches it. One of the
                 * four call sites git did not mark as a conflict -- checked,
                 * not missed (row 81). */
                if (!sv1) sp_auto_hist_record_s1(&sp_hist, slab, S1.nsurv, J_here);
                sv0 = pipe_side_sieve_join(0, &S0, &sf0, &sa0, concurrent);
                /* NOTHING collapses sv0 into sv1 here, and an earlier
                 * `if (sv1 > 0 && sv0 > 0) sv0 = 0;` was dead code: below,
                 * sv0 is read only by `sv1 < 0 || sv0 < 0` and
                 * `sv1 > 0 || sv0 > 0`, and with sv1 > 0 both already take the
                 * branch they would take anyway. Skipped slabs are counted per
                 * q, never per side.
                 *
                 * What DOES differ between the arms is stderr, not control
                 * flow: a slab where both sides overflow calls runlog_warn
                 * twice here and once in the serial arm, so the rate-limit
                 * budget of 8 is reached after 4 such slabs rather than 8 and
                 * the "further overflows summarised" line lands on a different
                 * slab. The end-of-band total is unaffected, and two lines
                 * naming two sides is arguably the more useful report -- but it
                 * is a real divergence that the relations-identity gate cannot
                 * see, so it is recorded rather than papered over. */
            } else if (q_sym == 2) {
                /* --sym: THE WHOLE POINT.  No transform, no fill, no apply
                 * and no join on side 1 -- the leader's bitmap, cursors and
                 * survivor count for this slab stand in for all of it, and
                 * they are already on the card.  Side 0 then runs exactly as
                 * it would have, gated on the same bitmap it would have been
                 * gated on. */
                sv1 = 0;
                S1.nsurv = sym_nsurv[slab];
                sp_auto_hist_record_s1(&sp_hist, slab, S1.nsurv, J_here);
                /* ROW 88: see the matching reset in the --q-pipeline branch
                 * above -- sv_sfa is the leader's until issue_side1 runs, and
                 * a follower never calls it. */
                sv_sfa = -1;
                sv0 = issue_side(0, xmax, j_base, NULL, slab, q_sym);
                if (!sv0 && views_and_prep()) {
                    cudaDeviceSynchronize();
                    rc = -1; break;
                }
                if (!sv0)
                    sv0 = pipe_side_sieve_join(0, &S0, &sf0, &sa0, concurrent);
                if (sv0 < 0) cudaDeviceSynchronize();
            } else {
                /* --slab-fill-ahead: and the next slab's fill beside its apply */
                sv1 = issue_side1(slab, xmax, j_base, NULL, q_sym);
                if (!sv1) {
                    sv1 = pipe_side_sieve_join(1, &S1, &sf1, &sa1, concurrent);
                    if (!sv1) {
                        sp_auto_hist_record_s1(&sp_hist, slab, S1.nsurv, J_here);
                        if (q_sym == 1) sym_slab_done(slab);
                    }
                }
                if (sv1 >= 0 && sv_sfa >= 0) {
                    sfa1 = (float)time_kernel(fa_t0[sv_sfa], fa_t1[sv_sfa]);
                    sfa_used = 1;
                }
                if (!sv1) {
                    /* --fill-gate: side 1 has been joined, so its bitmap for
                     * this slab is complete. Refused with --fill-concurrent,
                     * whose side 0 is issued before side 1 finishes. */
                    sv0 = issue_side(0, xmax, j_base, NULL, slab);
                    if (!sv0 && views_and_prep()) {
                        cudaDeviceSynchronize();
                        rc = -1; break;
                    }
                    if (!sv0)
                        sv0 = pipe_side_sieve_join(0, &S0, &sf0, &sa0, concurrent);
                }
                /* The SAME hazard as the concurrent arm's, and it is NOT
                 * ruled out by joining side 1 before side 0 is issued: an
                 * issue that fails does so at one of the four API calls
                 * AFTER k_fill_atomic is already launched, so it returns -1
                 * with a kernel writing the bucket array and its join
                 * skipped. Then `done:` cudaFrees that array underneath it.
                 * -1 only; a soft skip (+1) has been through join and has
                 * already synchronised. */
                if (sv1 < 0 || sv0 < 0) cudaDeviceSynchronize();
            }
            /* --sym: this leader's algebraic sieve is not to be reused.  Any
             * abandonment will do, whichever side raised it: the q stops
             * here, so the slabs above this one keep the PREVIOUS leader's
             * sieve, and a bucket overflow means even this slab's is not to
             * be trusted. */
            if ((sv1 || sv0) && q_sym == 1) sym_broken = 1;
            if (sv1 < 0 || sv0 < 0) { rc = -1; break; }
            if (sv1 > 0 || sv0 > 0) {
                /* Skipped BEFORE the intersect/TD/emit below, so nothing from
                 * this slab reaches the relation file: never a wrong record.
                 *
                 * BREAK, NOT CONTINUE, and that is a correctness requirement
                 * rather than a policy choice. Under SLABBED the bottom of
                 * this loop advances the per-q continuation state -- the
                 * k_tdsmall_advance origin and both sides' walk_cur/walk_next
                 * swap -- and a `continue` jumps straight over it. Every
                 * LATER slab of this q would then sieve with the previous
                 * slab's walk positions against its own j_base: wrong log
                 * sums, wrong survivors, and a trial division one slab out of
                 * step, which can leave a composite in the cofactor and emit
                 * it as a large prime. Skipping a slab is a yield loss;
                 * carrying stale state into the next one is a bad relation.
                 *
                 * Advancing the state here instead does NOT work IN THE
                 * SERIAL ARM: side 0 is issued only under `if (!sv1)`, so on a
                 * side-1 soft skip its fill never ran and S0.walk_next holds
                 * the PREVIOUS slab's output -- there is nothing correct to
                 * swap in. Under --fill-concurrent side 0 IS issued and its
                 * state IS current, which is why the note at the concurrent
                 * arm forbids using that to turn this break into a continue:
                 * the repair would be right in one arm and wrong in the other.
                 * Abandoning the rest of the q is the cheap, obviously-correct
                 * repair in both; slabs already emitted keep their relations. */
                /* --slab-fill-ahead: the next slab's fill, issued beside this
                 * slab's apply, may still be writing a workspace and a cursor
                 * buffer that the next q's preparation and fill reuse, on
                 * other streams. Rare: wait it out. */
                sfa_pre = 0;
                if (sfa_next >= 0) {
                    const int w = sfa_next;
                    sfa_next = -1;
                    if (CUDA_CHECKED(cudaEventSynchronize(fa_t1[w]))) {
                        rc = -1; break;
                    }
                }
                nslab_skipped   += slab_plan->nslab - slab;
                nslab_skipped_q += slab_plan->nslab - slab;
                break;
            }
            if (cfg->sparse_apply && cfg->sparse_apply_rows == 0)
                sp_auto_hist_record_s0(&sp_hist, slab, S0.joined_sp_mode,
                                       S0.joined_sp_ovf,
                                       J_here << SPARSE_APPLY_LOG_NHALF(cfg->logI));
            ts1[1] += sf1; ts1[2] += sa1;
            ts0[1] += sf0; ts0[2] += sa0;
            /* --slab-fill-ahead: a skipped slab's, like its fill and apply,
             * is not counted; nor is a fill abandoned with its q */
            tsfa += sfa1;
            if (sfa_used) n_slab_fill_ahead++;
            if (concurrent) {
                /* The overlap the two sides actually achieved, measured on one
                 * origin. Both side streams are released by the same
                 * default-stream fence, so WHICH ev[1] the GPU stamps first is
                 * launch noise, not the issue order -- an earlier version
                 * assumed side 1 always started first and then clamped each
                 * slab's result at zero, which keeps every over-estimate and
                 * discards the matching under-estimates. That is a biased
                 * estimator, and it biases the reported sieve stage LOW.
                 *
                 * Take S1.ev[1] as the origin and let d1 carry the sign: side 1
                 * spans [0, sf1+sa1], side 0 spans [d1, d1+sf0+sa0], and the
                 * pair spans from the earlier start to the later end. The one
                 * extra driver read is d1, which is genuinely new information;
                 * side 1's own end is sf1+sa1, already in hand from join. */
                /* Both ev[1] are complete here only because join() synced
                 * each side's ev[5], which is later in stream order -- a
                 * guarantee established in ANOTHER function, which is exactly
                 * what the ev[4] reads after the slab loop refuse to rely on.
                 * time_kernel discards cudaEventElapsedTime's status, so a
                 * not-ready event would report 0 ms AND latch cudaErrorNotReady
                 * for the NEXT slab's cudaGetLastError to report as a fatal
                 * failure of a healthy side. Both syncs are already satisfied,
                 * so they cost microseconds; do not remove them. */
                if (CUDA_CHECKED(cudaEventSynchronize(S1.ev[1])) ||
                    CUDA_CHECKED(cudaEventSynchronize(S0.ev[1]))) {
                    rc = -1; break;
                }
                const double d1 = time_kernel(S1.ev[1], S0.ev[1]);
                const double e1 = (double)sf1 + sa1;
                const double e0 = d1 + sf0 + sa0;
                const double span = (e1 > e0 ? e1 : e0) - (d1 < 0 ? d1 : 0);
                /* Signed, and accumulated signed: the clamp belongs once at
                 * print time, not per slab. */
                acc_ovl += (double)sf1 + sa1 + sf0 + sa0 - span;
            }
            side_surv1 += S1.nsurv; side_surv0 += S0.nsurv;

            wd_phase("slab.intersect");
            /* --q-pipeline: the intersection and record scan run on st_sv,
             * behind this slab's sieve and ahead of the next, so neither
             * handoff crosses streams: on this host a kernel waiting on
             * another stream's event starts ~51 us after it, against ~3.5 us
             * in stream order (finding 133). (Behind the early side-1 apply,
             * the scan moves to st_rs, below.) They overwrite d_two, C.d_cnt,
             * C.d_sum (under fuse_prep), C.d_gbase/C.d_bsum (under row 76
             * preranked on st_rs) and the pair list (rp), which the previous
             * slab's TD reads on the legacy stream: st_sv waits for etd,
             * recorded inside pipe_td_perq behind every reader of d_two,
             * C.d_cnt, C.d_sum, C.d_gbase and rp (after both resieves, and
             * after phase 1's d_cnt readback on empty slabs). That wait is
             * load-bearing
             * under intra-q deferred E[14], where the previous slab's TD may
             * still be running on the legacy stream -- and once etd completes,
             * the intersection and next sieve run beside that TD's remaining
             * phase 2, record pass and k_cof_enqueue (finding 135, finding
             * 180). Single-queued, all of it stays on the legacy stream. */
            const cudaStream_t sis = qpipe ? st_sv : 0;
            if (qpipe && !pipe_event_done(etd))
                PIPE_CK(cudaStreamWaitEvent(st_sv, etd, 0));
            const int is_th = (cfg->threads < 256) ? cfg->threads : 256;
            const int fuse_prep = ((is_th & 31) == 0) && ((nbitword % TD_GROUP_W) == 0)
                               && C.d_cnt && C.d_sum;
            PIPE_CK(cudaMemsetAsync(d_n, 0, 8, sis));
            if (!fuse_prep) PIPE_CK(cudaMemsetAsync(d_pre, 0, 8, sis));
            /* No clear of d_two: intersection stores every word outright. */
            PIPE_CK(cudaEventRecord(ea, sis));
            /* --sym: a follower intersects against the LEADER's side-1
             * snapshot, not its own survbits, which it never filled.  Both
             * paths take it -- upstream's fused prepare and the compact
             * fallback -- because which one runs is decided by threadgroup
             * arithmetic that knows nothing about symmetry. */
            uint32_t *const s1bits = q_sym == 2 ? sym_bits_at(slab) : S1.survbits;
            if (fuse_prep) {
                k_intersect_bitmap<SLABBED><<<blocks, is_th, 0, sis>>>(
                    s1bits, S0.survbits, nbitword, cfg->logI,
                    Lq.a1, Lq.b1, (int64_t)Lq.q,
                    d_n, d_two, j_base, d_n + 1, C.d_cnt, C.d_sum);
            } else {
                k_intersect_compact<1, SLABBED><<<blocks, cfg->threads, 0, sis>>>(
                    s1bits, S0.survbits, nbitword, cfg->logI,
                    Lq.a0, Lq.a1, Lq.b0, Lq.b1, (int64_t)Lq.q,
                    NULL, NULL, NULL, 0u, d_n, d_pre, d_two, NULL, j_base, d_n + 1);
            }
            PIPE_CK(cudaEventRecord(eb, sis));
            /* --fill-ahead: the next q's side-1 apply, now. It needs only this
             * slab's intersection to be done with S1.survbits, which it
             * follows on st_sv (--fill-ahead runs only under --q-pipeline); its fill
             * ran ahead into its own workspace, and nothing it touches is
             * read by the record scan below. Its side 0, whose fill does
             * overwrite what the scan reads, goes at the issue point behind
             * the record scan as before. Saves the card waiting through the
             * issue's calls (k_record_scan -> k_apply, 3.6% at c135). */
            int early1 = 0;
            if (fa && slab + 1 == slab_plan->nslab && next_prepared && next_ready &&
                !g_pipe_stop && spec_fa >= 0) {
                /* the watchdog names the next q while it is issued, as at
                 * the issue point */
                wd_q(next_wq, next_wrho, (unsigned long long)nqdone);
                wd_phase("q.issue_next.side1");
                if (issue_ahead(0, 1, sym_mode_of(&spec_raw))) {
                    const cudaError_t e = cudaStreamSynchronize(st_sv);
                    fprintf(stderr, "  q=%llu slab %u: the error above surfaced"
                            " while issuing the next q's side-1 apply, with this"
                            " slab's intersection still running (%s); either may"
                            " be its source\n", (unsigned long long)cur->q, slab,
                            cudaGetErrorString(e));
                    rc = -1; break;
                }
                wd_q((unsigned long long)cur->q, (unsigned long long)cur->rho,
                     (unsigned long long)nqdone);
                wd_phase("slab.intersect");
                /* the record scan below reads this q's workspace through bk0,
                 * which the issue pointed at the next q's */
                use_ws(cur_ws);
                early1 = 1;
            }
            /* --resieve-scan: side 0's records on two-sided survivors, copied
             * out HERE because the issue point below hands the bucket array
             * to the next fill (behind the scan) before this slab's TD runs.
             * Its counters ride the same wait as the count. d_rsc[1] is the
             * fill's own.
             *
             * With the early side-1 apply queued on st_sv, the scan, the
             * copies and eisect go on st_rs behind eb instead: in stream order
             * behind the apply, the scan had the card to itself (0% of it
             * overlapped, against 79% in the apply's tail on the legacy
             * stream). At the greatest priority its blocks are dispatched
             * ahead of the apply's undispatched ones, so eisect completes long
             * before st_sv reaches its wait on it at the issue point -- and a
             * wait on an event already complete costs what stream order does
             * (~3.5 us), where one still pending when its stream reaches it
             * costs ~35-50 us (finding 134). The host's wait returns then too,
             * so TD is queued behind the apply instead of after it. */
            const cudaStream_t srs = early1 ? st_rs : sis;
            if (early1) PIPE_CK(cudaStreamWaitEvent(st_rs, eb, 0));
            /* Row 76: on 1-slab --fill-ahead (early1), run TD's 10-15 us rank
             * scan and base/cnt copies on high-priority st_rs right behind eb
             * (ahead of k_record_scan), so the scan is not starved behind
             * st_sv's side-1 apply for 1-4.5 ms. Safe because eb follows etd
             * (last reader of d_gbase/d_cnt) and !C.e14_pending ensures prior
             * q already read C.ev[0..1]. */
            const uint32_t rk_ng = nbitword / TD_GROUP_W;
            const uint32_t rk_nb = (rk_ng + 1023u) >> 10;
            /* The bound is d_bsum's capacity, nothing else. k_scan_pass1_v4
             * writes rk_nb block totals into it and k_scan_pass2 scans them in
             * TD_SCAN2_CHUNK-sized passes, so any rk_nb that FITS is handled:
             * pipe_td_phase1 below already runs these same three kernels with
             * the same formula (nb4 at pipe_td_phase1's ngroup, which is this
             * rk_ng) and no bound at all. The guard used to read `<= 1024u`,
             * which is neither d_bsum's size (C.nb = 4 * rk_nb, allocated at
             * pipe_td_init) nor a limit of the scan, and it silently switched
             * row 76 off for every 1-slab plan at xmax >= 2^29 -- c183 at
             * J 16384 is exactly such a plan, and the `rank scan ahead` line
             * is absent from its band report while every smaller 1-slab job
             * in work/profile-20261230 reports it on every q. With row 76 off
             * so is skip_sync, and c183 then spent 7.83 ms/q (max 10.19 ms)
             * inside the cudaStreamSynchronize(0) below. */
            const uint32_t rk_cap = pipe_test_rk_nb_max(C.nb);
            const int preranked = early1 && fuse_prep && !SLABBED && !C.e14_pending &&
                                  C.d_gbase && C.d_bsum && rk_ng > 0u &&
                                  (nbitword % TD_GROUP_W) == 0u && rk_nb <= rk_cap;
            if (preranked) {
                PIPE_CK(cudaEventRecord(C.ev[0], srs));
                k_scan_pass1_v4<<<rk_nb, TD_SCAN_BLK, 0, srs>>>(
                    C.d_cnt, rk_ng, C.d_gbase, C.d_bsum);
                k_scan_pass2<<<1, TD_SCAN2_THREADS, 0, srs>>>(C.d_bsum, rk_nb);
                k_scan_pass3_v4<<<rk_nb, TD_SCAN_BLK, 0, srs>>>(
                    C.d_gbase, rk_ng, C.d_bsum);
                PIPE_CK(cudaEventRecord(C.ev[1], srs));
                PIPE_CK(cudaMemcpyAsync(&C.h_rb->base, C.d_gbase + rk_ng - 1u, 4,
                                        cudaMemcpyDeviceToHost, srs));
                PIPE_CK(cudaMemcpyAsync(&C.h_rb->cnt, C.d_cnt + rk_ng - 1u, 4,
                                        cudaMemcpyDeviceToHost, srs));
                n_preranked++;
            }
            /* The record scans' empty-region early-out (finding 195).
             * d_sum is an exact OR-summary of the `two` bits they test and
             * is already written -- by k_intersect_bitmap under fuse_prep,
             * ahead of eb, which srs waits on -- so this is output-
             * identical. NULL below --region 11, where a region is less
             * than one summary word, and when prep is not fused on this
             * path d_sum is not this q's. */
            const uint32_t *const rs_sum =
                (fuse_prep && cfg->log_region >= 11
                 && !pipe_test_no_rscan_skip()) ? C.d_sum : NULL;
            if (rs_on) {
                /* [0..1] only, never 12: [2] is the fill's and is live. */
                PIPE_CK(cudaMemsetAsync(d_rsc, 0, 8, srs));
                PIPE_CK(cudaEventRecord(escan0, srs));
                if (bk0.u2) {
                    k_record_scan_u2<<<xmax >> cfg->log_region, PIPE_SCAN_THREADS, 0, srs>>>(
                        (const uint2 *)d_ridx, bk0.cursor,
                        bklay_at(bk0.lay, SLABBED ? j_base : 0u), cfg->log_region,
                        d_two, S0.primes, rp_x, rp_p,
                        rs_pcap, d_rsc, rs_sum, d_rsc + 1);
                } else {
                    k_record_scan<<<xmax >> cfg->log_region, PIPE_SCAN_THREADS, 0, srs>>>(
                        (const uint32_t *)bk0.bucket, bk0.cursor,
                        bklay_at(bk0.lay, SLABBED ? j_base : 0u), d_ridx,
                        bk0.icap, cfg->log_region,
                        d_two, S0.primes, rp_x, rp_p,
                        rs_pcap, d_rsc, rs_sum, d_rsc + 1);
                }
                PIPE_CK(cudaEventRecord(escan, srs));
                PIPE_CK(cudaMemcpyAsync(C.h_rb->rscan, d_rsc, 12,
                                        cudaMemcpyDeviceToHost, srs));
            }
            /* The count by an async copy queued after eb (so the intersect
             * timing excludes it) and one wait, on the stream where the
             * kernel and the copy run -- not a synchronous round trip after
             * the wait (finding 113). */
            /* both words of d_n: isect and isect_row0 (layout asserted at
             * pipe_td_t) */
            PIPE_CK(cudaMemcpyAsync(&C.h_rb->isect, d_n, 8,
                                    cudaMemcpyDeviceToHost, srs));
            /* --fill-ahead: this q's workspace is free once its records are
             * scanned; its applies were joined above */
            if (fa) PIPE_CK(cudaEventRecord(ws_free[cur_ws], srs));
            /* what the host waits on below, and the next sieve on st_sv
             * behind the early apply, ahead of anything issued next */
            if (qpipe) PIPE_CK(cudaEventRecord(eisect, srs));

            /* ---- --q-pipeline issue point ----
             *
             * The next unit of work -- the next slab of this q, or after the
             * last slab the next q -- is sieved on st_sv while this slab is
             * trial-divided on the legacy stream. It is issued HERE, before
             * the wait for the intersection below, so the card does not idle
             * through that wait's round trip and the issue's launches (1.2% of
             * C143's wall, finding 120). The next sieve overwrites what the
             * work just queued reads -- both survbits (the intersection), the
             * bucket array, its cursors and side 0's index (k_record_scan)
             * and the index's overflow word d_rsc[1] (its copy) -- which is
             * why all of it runs on st_sv, ahead of the next sieve in stream
             * order, or behind the early side-1 apply on st_rs, where st_sv
             * first waits on eisect (issue_behind_isect).
             *
             * The issue reads nothing that wait returns: the joins and any
             * bucket-overflow skip came before, and TD reads none of it. One
             * thing decided after the wait does change what the issued sieve
             * may touch: the next fill is configured with side 0's index
             * while rs_on, and a pair list that then fails to grow turns the
             * scan off, so that branch drains st_sv before freeing the index.
             * Any other decision below the wait that would reconfigure the
             * next sieve needs the same drain.
             *
             * TD's view of each side (tdS1/tdS0) was taken before this slab's
             * last join (views_and_prep), before anything moved. A next slab
             * turns the walk cursors here (pside_rotate_walk); a next q was
             * already prepared there, which swapped plat/rowrt (its
             * k_transform would otherwise overwrite them under this q's
             * resieve), so here it is only issued -- unless its preparation
             * was deferred to this slab's TD (--q-prep), which then issues it
             * itself (td_busy_wait) and finds nothing issued here.
             *
             * Everything the loop top checks for the next q -- stop, ceiling,
             * checkpoints -- still runs there, before any of its output is
             * consumed; a q issued here and then not processed is simply
             * drained at the loop exit and resumed from, never counted. */
            auto issue_behind_isect = [&](uint32_t sl, int sides, int symm) -> int {
                if ((!early1 || !CUDA_CHECKED(cudaStreamWaitEvent(st_sv, eisect, 0))) &&
                    !issue_ahead(sl, sides, symm))
                    return 0;
                /* This slab's intersection and record scan are still queued
                 * ahead on st_sv (or st_rs), so a fault in either can surface
                 * in the issue's calls as easily as in its own -- the case
                 * views_and_prep reports the same way. */
                cudaError_t e = cudaStreamSynchronize(st_sv);
                if (early1) {               /* both, whatever the first said */
                    const cudaError_t er = cudaStreamSynchronize(st_rs);
                    if (e == cudaSuccess) e = er;
                }
                if (st_sfa) {               /* the ahead fill the issue made */
                    const cudaError_t ef = cudaStreamSynchronize(st_sfa);
                    if (e == cudaSuccess) e = ef;
                }
                fprintf(stderr, "  q=%llu slab %u: the error above surfaced"
                        " while issuing the next %s, with this slab's"
                        " intersection still running (%s); either may be its"
                        " source\n", (unsigned long long)cur->q, slab,
                        sl ? "slab" : "q", cudaGetErrorString(e));
                return -1;
            };
            if (qpipe && slab + 1 < slab_plan->nslab) {
                /* The next slab of this q. Its fill starts from this slab's
                 * output cursor; the cursor this slab started from stays with
                 * its TD (tdS1/tdS0 above), so the three turn. plat and rowrt
                 * belong to the whole q and are not touched. No stop or
                 * budget check: a q is never left half-sieved, single-queued
                 * or not. */
                pside_rotate_walk(&S1);
                pside_rotate_walk(&S0);
                rotated = 1;
                wd_phase("slab.issue_next");
                if (issue_behind_isect(slab + 1, 3, q_sym)) { rc = -1; break; }
                ahead = 1;
                n_ahead_slab++;
                /* --sym (row 88): the WITHIN-q ahead fill above is allowed,
                 * this across-q one is not, and the difference is that this
                 * one runs the NEXT q's side-1 transform (into plat_alt) and
                 * fills slab 0 from it.  For a follower that is work whose
                 * result is never applied -- a follower issues no side 1, so
                 * nothing consumes the workspace and sfa_next is left set for
                 * an issue that never comes, which trips issue_side1's
                 * q-sequence guard at the NEXT leader.  For a new leader it
                 * would be correct but needs its slab-0 walk snapshot written
                 * a whole q early, against a sym_q/sym_rho that still name
                 * the previous orbit.  Keeping it off also keeps sfa_pre
                 * clear under --sym, so pside_rotate_walk_sfa_q never runs
                 * beside the follower test at the q boundary -- one whole
                 * interaction that then does not exist.
                 *
                 * What it costs: slab 0 of each leader fills inline, so 1 of
                 * nslab side-1 fills stays unhidden (1 in 8 on the jobs
                 * finding 199 profiled).  The other nslab - 1 are covered.
                 * Lifting this is the remainder of row 88. */
                if (sfa && !sym_on && slab + 2 == slab_plan->nslab && !g_pipe_stop &&
                    !count_limit_before(qi + 1, nqdone + 1)) {
                    const int fr = slab_fill_ahead_next_q(qi + 1);
                    wd_q((unsigned long long)cur->q, (unsigned long long)cur->rho,
                         (unsigned long long)nqdone);
                    if (fr) {
                        /* As issue_behind_isect reports it: this slab's
                         * intersection and record scan and the next slab's
                         * sieve are queued ahead, so a fault in any of them
                         * can surface in the next q's calls. */
                        cudaError_t e = cudaStreamSynchronize(st_sv);
                        const cudaError_t ef = cudaStreamSynchronize(st_sfa);
                        if (e == cudaSuccess) e = ef;
                        fprintf(stderr, "  q=%llu slab %u: the error above surfaced"
                                " while issuing the next q's side-1 transform and"
                                " slab-0 fill ahead, with this slab's intersection"
                                " and slab %u's sieve still running (%s); any of"
                                " them may be its source\n",
                                (unsigned long long)cur->q, slab, slab + 1,
                                cudaGetErrorString(e));
                        rc = -1; break;
                    }
                }
            } else if (qpipe && next_prepared) {
                /* The next q, after this q's last slab, prepared before its
                 * join (views_and_prep). Issued only if the stop flag is still
                 * clear: a q prepared and not issued is consumed at the loop
                 * top like any other, after the end-of-q drain below. */
                /* once its side 1 went early, its side 0 must follow */
                if (early1 || (next_ready && !g_pipe_stop)) {
                    wd_q(next_wq, next_wrho, (unsigned long long)nqdone);
                    wd_phase("q.issue_next");
                    if (issue_behind_isect(0, early1 ? 2 : 3,
                                           sym_mode_of(&spec_raw))) { rc = -1; break; }
                    wd_q((unsigned long long)cur->q, (unsigned long long)cur->rho,
                         (unsigned long long)nqdone);
                    spec_issued = 1;
                    n_ahead_q++;
                }
            }

            wd_phase("slab.intersect_wait");
            /* --q-pipeline: eisect, not st_sv, which holds the next sieve now */
            PIPE_CK(qpipe ? cudaEventSynchronize(eisect) : cudaStreamSynchronize(0));
            PIPE_CK(cudaGetLastError());
            tis += time_kernel(ea, eb);
            hn_s = C.h_rb->isect;
            hrow0 += C.h_rb->isect_row0;
            /* Side 0 from the pairs only if every record found an index slot
             * and the list held every pair; otherwise this slab walks side 0
             * as before, and the list grows for the next. A list that cannot
             * grow turns the scan off for the band rather than failing it. */
            pipe_rpairs_t rpv = { rp_x, rp_p, 0 };
            const pipe_rpairs_t *rpp = NULL;
            if (rs_on) {
                trs += time_kernel(escan0, escan);
                const uint32_t np = C.h_rb->rscan[0];
                if (rs_sum) {
                    n_rs_skip   += C.h_rb->rscan[1];
                    n_rs_region += (xmax >> cfg->log_region);
                }
                if (C.h_rb->rscan[2]) {
                    n_rs_idx++;
                } else if (np > rs_pcap) {
                    const uint32_t ncap = np + np / 2 + 1024;
                    n_rs_grow++;
                    /* The sieve issued above never touches the pair list, but
                     * cudaFree may still wait it out. Growth is a band's
                     * first-slab event (1M pairs to start, 75K-210K measured
                     * per slab, finding 118), so that stall is left alone. */
                    cudaFree(rp_x); cudaFree(rp_p);
                    rp_x = rp_p = NULL;
                    cudaError_t e = PIPE_RS_TEST_GROW_FAIL
                        ? cudaErrorMemoryAllocation
                        : cudaMalloc(&rp_x, (size_t)ncap * 4);
                    if (e == cudaSuccess) e = cudaMalloc(&rp_p, (size_t)ncap * 4);
                    if (e == cudaSuccess) {
                        rs_pcap = ncap;
                    } else {
                        /* Off for the band, and everything only the scan
                         * used goes back too -- the index is 0.90 GB at I16,
                         * and the TD buffers that grow later want it more.
                         * The next sieve, issued above, still writes the
                         * index and d_rsc[1]: drain it first. Then nothing
                         * reads them -- this slab's scan is done, the next
                         * slab is not scanned (rs_on), and later fills are
                         * issued without the index. */
                        cudaGetLastError();
                        if (st_sv && CUDA_CHECKED(cudaStreamSynchronize(st_sv))) {
                            rc = -1; break;
                        }
                        cudaFree(rp_x); cudaFree(rp_p);
                        cudaFree(d_ridx); cudaFree(d_rsc);
                        rp_x = rp_p = d_ridx = d_rsc = NULL;
                        rs_on = 0; rs_u2 = 0;
                        bk0.index = bk0.index_ovf = NULL; bk0.icap = 0;
                        bk0.u2 = 0;
                        runlog_warn("  --resieve-scan: growing the pair list to"
                                    " %u failed (%s); side 0 is walked for the"
                                    " rest of the band", ncap,
                                    cudaGetErrorString(e));
                    }
                } else {
                    rpv.n = np;
                    rpp = &rpv;
                    n_rs_scan++;
                }
            }

            /* Pay the previous slab's deferred E[14] join (if any) BEFORE
             * starting td_start so pay_e14 is the sole acc_td timing owner
             * (matching the post-slab-loop call site, with no double-count),
             * and before advancing d_sm or launching this slab's TD so Q.n is
             * up to date and E[0..14] / h_rb->ctr are free. */
            if (C.e14_pending) {
                wd_phase("slab.trialdiv");
                if (pay_e14()) { rc = -1; break; }
            }
            td_start = host_ms();
            tv_before = tv;
            int spec_enq = 0;      /* this slab's k_cof_enqueue went in TD */
            {
                uint32_t n = 0;
                /* nqdone, NOT qi: these gates run on the first q actually
                 * SIEVED. Keyed on the loop index they were silently disabled
                 * for the whole band by a single skipped q at qi == 0 --
                 * --cofgate would then report success having never found any
                 * reference overlap, and --td-verify would reconstruct nothing
                 * while still reporting a pass. */
                const int do_verify = nqdone == 0 && cfg->td_verify && hn_s != 0 &&
                    (!td_verified || cfg->cofgate);
                /* --q-pipeline (--td-ahead): k_cof_enqueue, queued by
                 * pipe_td_perq behind its record pass and ahead of its wait
                 * on the counter block, on the device's count, when the
                 * queue has room for every candidate the slab could have:
                 * then no flush is due before it, as the host's count below
                 * would have found too (finding 135). Only ever offered
                 * under inline cofactorisation (want_host off). */
                auto spec_enqueue = [&](const uint32_t *d_cnt, uint32_t bound) -> int {
                    if ((uint64_t)Q.n + bound > Q.cap) return 0;
                    wd_phase("slab.cof_enqueue");
                    const int r = enqueue(bound, d_cnt);
                    wd_phase("slab.trialdiv");
                    return r ? -1 : 1;
                };
                wd_phase("slab.trialdiv");
                if (td_adv_rows) {
                    if (pipe_td_advance_small(&C, td_adv_rows, blocks, cfg->threads)) {
                        rc = -1; break;
                    }
                    td_adv_rows = 0;
                }
                /* the previous q's owed record pass, paid here as
                 * pipe_td_perq would pay it first thing, and noted so that
                 * a rollback of this q keeps it */
                if (carry) {
                    const double r0 = tm.record, h0 = host_ms();
                    if (pipe_td_record_join(&C, &tm)) { rc = -1; break; }
                    carry_rec = tm.record - r0; carry_td = host_ms() - h0;
                    carry = 0;
                }
                const int do_defer_e14 = qpipe && cfg->td_ahead && cfg->cofactor &&
                    slab + 1 < slab_plan->nslab;
                const int tdrc = pipe_td_perq<SLABBED>(&C, &Lq, cfg, &tdS1, &tdS0,
                                          d_two, qpipe ? etd : NULL, xmax,
                                          j_base, blocks, cfg->threads, do_verify,
                                          &n, &nacc_s, &tm, &tv, want_host,
                                          !want_host, cofgate_found, rpp,
                                          td_busy_wait, qpipe && cfg->td_ahead,
                                          spec_enqueue, &spec_enq, do_defer_e14,
                                          fuse_prep, preranked);
                if (tdrc < 0) { rc = -1; break; }
                /* A slab with no survivors returns before phase 2, so a
                 * deferred preparation (or --fill-ahead's) is still owed:
                 * pay it now. */
                if ((prep_deferred || want_after_next()) && td_busy_wait()) {
                    rc = -1; break;
                }
                if (tdrc > 0) {
                    /* Untrustworthy TD: drop THIS slab only and carry on.
                     *
                     * Unlike the bucket-overflow skip above, the continuation
                     * state here is intact and can simply be advanced. That
                     * skip has to abandon the whole q because in the serial arm
                     * side 0 is issued only under `if (!sv1)`, so its fill
                     * never ran and S0.walk_next holds the PREVIOUS slab's
                     * output -- and because the concurrent arm, where it DID
                     * run, must not diverge from it. Reaching HERE means
                     * sv1 == sv0 == 0: both k_fill_atomic launches completed
                     * and both walk_next buffers are current, so the ordinary
                     * end-of-loop advance is exactly right and the remaining
                     * slabs keep their yield.
                     *
                     * What must NOT happen is a bare `continue`, which would
                     * skip that advance and leave every later slab a step out
                     * of date against its own j_base. */
                    if (advance_slab(slab, J_here)) { rc = -1; break; }
                    ntd_skipped++;
                    nslab_skipped++;
                    nslab_skipped_q++;
                    continue;
                }
                if (nqdone == 0 && cfg->td_verify && !td_verified && hn_s != 0)
                    td_verified = 1;
                if (n != hn_s) {
                    fprintf(stderr,
                            "  q=%llu slab %u: intersect counted %u survivors,"
                            " rank scan %u\n",
                            (unsigned long long)cur->q, slab, hn_s, n);
                    rc = -1; break;
                }
                const double slab_td_ms = host_ms() - td_start - (tv - tv_before) - t_busy;
                if (C.e14_pending) {
                    e14_td_ms = slab_td_ms;
                    e14_slab = slab;
                } else {
                    acc_td += slab_td_ms;
                }
            }
            if (C.e14_pending) e14_hn = hn_s;
            else               hn += hn_s;
            nacc += nacc_s;

            cf_start = host_ms();
            /* The record pass's owed wait (pipe_td_record_join), charged to
             * trial division as it was inside pipe_td_perq, not to the
             * cofactor stage whose bracket it now sits in. A no-op when
             * nothing is owed. */
            double cf_td = 0;
            auto td_record_join = [&]() -> int {
                const double j0 = host_ms();
                const int r = pipe_td_record_join(&C, &tm);
                cf_td += host_ms() - j0;
                return r;
            };
            /* A queue flush is safe inside a q, but it is NOT a new resume
             * point once an earlier slab of this q has been emitted. Resume
             * truncates to the previous whole-q checkpoint, so a crash still
             * replays the q atomically. */
#if COFQ_TEST_HASH
            if (cfg->cofactor && nacc_s) (spec_enq ? tb_qh_spec : tb_qh_host)++;
#endif
            if (cfg->cofactor && nacc_s && spec_enq) {
                /* queued in pipe_td_perq (spec_enqueue) at Q.n, with room
                 * for a bound on nacc_s: only the count is left */
                Q.n += nacc_s;
            } else if (cfg->cofactor && nacc_s) {
                if (Q.n + nacc_s > Q.cap) {
                    /* before the flush, so its synchronous work is not
                     * charged with this slab's record pass */
                    if (td_record_join()) { rc = -1; break; }
                    wd_phase("slab.cofq_flush");
                    if (flush_in_loop(slab)) { rc = -1; break; }
                }
                if (nacc_s > Q.cap) {
                    runlog_warn("  q=%llu slab %u: %u candidates exceeds the"
                                " %u-slot cofactor queue",
                                (unsigned long long)cur->q, slab, nacc_s, Q.cap);
                    rc = -1; break;
                }
                wd_phase("slab.cof_enqueue");
                if (enqueue(nacc_s, NULL)) { rc = -1; break; }
                /* Single-queued, the enqueue is queued, so the card has work
                 * through this wait and the one below. Under --q-pipeline
                 * neither is paid here: the host goes on to the next slab's
                 * join and intersection, which then run beside the record
                 * pass and the enqueue instead of after them -- the card sat
                 * idle from the enqueue's end through the host's wake-up, the
                 * loop top and the intersection's launches (k_cof_enqueue ->
                 * k_intersect_compact, 2.0% of c135's wall, finding 135).
                 * The next pipe_td_perq pays the record wait first and drains
                 * the enqueue at its phase 1 wait (or, under 1-slab
                 * --fill-ahead skip_sync, orders phase 2 behind it on the
                 * legacy stream and drains before pipe_td_grow reallocation
                 * and at E[14] ahead of pipe_td_grow_cand), ahead of anything
                 * that could free what either reads; a flush, here or at the
                 * loop top, runs behind both on the legacy stream. A fault in
                 * either now surfaces in a later call, and still ends the
                 * band. */
                if (!qpipe) {
                    if (td_record_join()) { rc = -1; break; }
                    /* Under --cof-async sync stream 0 rather than the whole
                     * device so an in-flight flush on A.stream keeps running;
                     * keep the original device sync untouched when inline. */
                    if (CUDA_CHECKED(cof_async ? cudaStreamSynchronize(0)
                                               : cudaDeviceSynchronize()) ||
                        CUDA_CHECKED(cudaGetLastError())) { rc = -1; break; }
                }
                Q.n += nacc_s;
            }
            /* --cof-async: join a finished flush here (outside BOTH enqueue
             * arms, including spec_enqueue and deferred-E14 slabs) so
             * --target-rels and the progress line see its relations a whole
             * flush interval sooner. Cannot block: fin is already 1, and
             * cofa_wait updates Q's scalar statistics only. */
            if (cof_async && A.busy &&
                A.fin->load(std::memory_order_acquire)) {
                if (cofa_wait(&A, &Q)) { rc = -1; break; }
            }
            /* Single-queued, nothing is owed here: pipe_td_perq leaves the
             * record wait owed only when this slab has candidates and they
             * are cofactored inline rather than written out (want_host ==
             * 0), which is the block above, and its one way through pays it.
             * Under --q-pipeline that way leaves it owed, to the next slab's
             * pipe_td_perq or the end of the band. Its breaks leave it owed
             * and end the band, where pipe_td_free's cudaFree waits the
             * record pass out. */
            acc_td += cf_td;
            tm.cofac += host_ms() - cf_start - cf_td;

            join_start = host_ms();
            wd_phase("slab.join");
            for (uint32_t k = 0; want_host && k < nacc_s; k++) {
                int64_t a = C.h_ca[k], b = C.h_cb[k];
                const uint32_t c0 = C.h_cfn[0][k], c1 = C.h_cfn[1][k];
                const uint32_t *f0 = C.h_cfac[0] + (size_t)k * TD_FMAX;
                const uint32_t *f1 = C.h_cfac[1] + (size_t)k * TD_FMAX;
                const int b0 = C.h_cbits[0][k], b1 = C.h_cbits[1][k];
                char buf[BN_DEC_MAX];
                if (c0 > TD_FMAX || c1 > TD_FMAX) {
                    fprintf(stderr, "  q=%llu: a candidate has %u/%u factors,"
                            " more than the %d recorded; raise TD_FMAX\n",
                            (unsigned long long)cur->q, c0, c1, TD_FMAX);
                    rc = -1; break;
                }
                std::sort((uint32_t *)f0, (uint32_t *)f0 + c0);
                std::sort((uint32_t *)f1, (uint32_t *)f1 + c1);
                if (b < 0) { a = -a; b = -b; }
                if (b0 <= (int)cfg->lpb0 && b1 <= (int)cfg->lpb) {
                    nrel++;
                    if (fr && !cfg->cofactor) {
                        fprintf(fr, "%lld,%lld:", (long long)a, (long long)b);
                        for (uint32_t z = 0; z < c0; z++)
                            fprintf(fr, "%s%x", z ? "," : "", f0[z]);
                        if (b0 > 1)
                            fprintf(fr, "%s%llx", c0 ? "," : "",
                                    (unsigned long long)strtoull(
                                        bn_to_dec(&C.h_ccof[0][k], buf), NULL, 10));
                        fputc(':', fr);
                        for (uint32_t z = 0; z < c1; z++)
                            fprintf(fr, "%s%x", z ? "," : "", f1[z]);
                        if (b1 > 1)
                            fprintf(fr, "%s%llx", c1 ? "," : "",
                                    (unsigned long long)strtoull(
                                        bn_to_dec(&C.h_ccof[1][k], buf), NULL, 10));
                        fputc('\n', fr);
                    }
                    continue;
                }
                ncand++;
                if (cfg->cofactor) continue;
                if (fc) {
                    fprintf(fc, "%s%s,", b0 > (int)cfg->lpb0 ? "-" : "",
                            bn_to_dec(&C.h_ccof[0][k], buf));
                    fprintf(fc, "%s%s:%lld,%lld:",
                            b1 > (int)cfg->lpb ? "-" : "",
                            bn_to_dec(&C.h_ccof[1][k], buf),
                            (long long)a, (long long)b);
                    for (uint32_t z = 0; z < c0; z++)
                        fprintf(fc, "%s%x", z ? "," : "", f0[z]);
                    fputc(':', fc);
                    for (uint32_t z = 0; z < c1; z++)
                        fprintf(fc, "%s%x", z ? "," : "", f1[z]);
                    fputc('\n', fc);
                }
            }
            tm.join += host_ms() - join_start;
            if (rc) break;

            if (advance_slab(slab, J_here)) { rc = -1; break; }
        }
        /* If a later slab broke out on a sieve soft-skip while an earlier
         * slab's E[14] join was still owed, pay it now before q accounting or
         * rollback runs. On a hard error (rc != 0), clear the flag and let
         * pipe_td_free drain. */
        if (!rc && C.e14_pending) {
            wd_phase("slab.trialdiv");
            if (pay_e14()) rc = -1;
        } else if (rc) {
            C.e14_pending = 0;
        }
        /* A next q prepared during this q's last slab and NOT issued -- the
         * stop flag rose, this q was abandoned on a soft skip, or the next
         * q skips -- still has its table uploads in flight from the pinned
         * staging buffers, and the loop top is about to prepare it again
         * into the same buffers. ev[4] is recorded after those uploads:
         * wait for it. This is the fourth drain pipe_side_prepare_q's
         * comment lists. (Finding 114's review: the soft-skip case is not
         * reachable by any gate, as degradecheck.sh explains.) */
        if (sfa_pre) {
            sfa_pre = 0;
            if (sfa_next >= 0) {
                const int w = sfa_next;
                sfa_next = -1;
                if (CUDA_CHECKED(cudaEventSynchronize(fa_t1[w])) && !rc)
                    rc = -1;
            }
        }
        if (next_prepared && !spec_issued) {
            /* ev_up for the uploads under --fill-ahead, where ev[4] no longer
             * follows them, and the ahead fill, whose workspace the loop
             * top's own fill reuses */
            cudaError_t e1 = cudaEventSynchronize(S1.ev[4]);
            cudaError_t e0 = cudaEventSynchronize(S0.ev[4]);
            if (e1 == cudaSuccess) e1 = cudaEventSynchronize(S1.ev_up);
            if (e0 == cudaSuccess) e0 = cudaEventSynchronize(S0.ev_up);
            if (e1 == cudaSuccess && spec_fa >= 0)
                e1 = cudaEventSynchronize(fa_t1[spec_fa]);
            if (sfa_next >= 0) {
                const int w = sfa_next;
                sfa_next = -1;
                if (e1 == cudaSuccess) e1 = cudaEventSynchronize(fa_t1[w]);
            }
            /* --fill-ahead: pside_t may point at another set by now */
            if (fa && e1 == cudaSuccess) e1 = cudaEventSynchronize(S1.xev4[spec_tset]);
            if (fa && e0 == cudaSuccess) e0 = cudaEventSynchronize(S0.xev4[spec_tset]);
            if (!rc && (e1 != cudaSuccess || e0 != cudaSuccess)) {
                CUDA_CHECKED(e1 != cudaSuccess ? e1 : e0);
                rc = -1;
            }
        }
        if (cfg->qspan) { slab_q   = host_ms() - hreg; hreg = host_ms(); }
        if (rc) {
            /* Same rule as the nq_lost rollback below, on the other exit. This
             * q's fill and apply times live in ts1/ts0 and are never banked
             * into acc_fi/acc_ap, but acc_ovl was banked PER SLAB inside the
             * loop -- and the band summary still prints after a hard failure
             * (`if (nqdone)` below), so leaving it in would subtract this dead
             * q's overlap from a sieve total made only of the q that did
             * complete. Un-reconcilable stage total, finding 94's rule.
             *
             * ALL THREE, not just acc_ovl. An earlier version of this rollback
             * restored the accumulator that prompted it and left acc_td and tm
             * charged -- acc_td is banked per slab and tm.join/tm.td/tm.rank
             * inside the slab loop and pipe_td_perq, so a q that dies on slab 3
             * of 4 leaves all of them holding work that nqdone never counts.
             * `TD + classify, wall` and `= device total` then print divided by
             * an N that excludes the q, and `unaccounted` can go negative: the
             * same defect, one accumulator over. The rule is the rule the
             * comment states -- every band-level accumulator written inside the
             * slab loop is restored here -- and it is not satisfied by
             * restoring whichever one was noticed. */
            PIPE_Q_ROLLBACK();
            break;
        }
        /* Deferred from pipe_side_prepare_q, which no longer blocks on the
         * transform. Same events, same subtraction, same reported number --
         * only the moment of reading moved.
         *
         * This USED to argue that the slab loop above always ended with a
         * cudaEventSynchronize on each side's ev[3], so ev[4] (earlier in
         * stream order) was complete for free. That argument is DEAD: a slab
         * that soft-skips on side 1 short-circuits side 0 entirely
         * (the serial arm joins side 1 before side 0 is issued at all), so
         * S0.ev[3] is not recorded for that slab, and a q whose every slab
         * skips that way reaches here having never synchronised side 0.
         * --fill-concurrent does issue both, but that arm must not be the
         * reason this is safe either -- the flag is off by default. The explicit
         * ev[4] synchronises below are what make this safe now -- they are
         * load-bearing, not the belt-and-braces the next comment calls them.
         * Do not reinstate the ev[3] reasoning. */
        /* On the ordinary path the slab loop's ev[5] has already covered
         * these, so they cost microseconds; on the all-slabs-skipped path
         * above they are the ONLY thing that drains side 0. Either way they
         * make the read structurally safe rather than dependent on a
         * guarantee established in another function. time_kernel discards
         * cudaEventElapsedTime's status (see time_kernel in
         * bench_kernels.cu), so a
         * not-ready event would silently report 0 ms AND latch
         * cudaErrorNotReady for the next unrelated cudaGetLastError to
         * report as fatal. Do not remove these to save the microseconds. */
        /* --q-pipeline read them when it prepared the next q. --fill-ahead
         * reads this q's own set's events: a q prepared two ahead was
         * transformed two preparations ago. */
        if (fa) {
            if (CUDA_CHECKED(cudaEventSynchronize(S1.xev4[q_tset])) ||
                CUDA_CHECKED(cudaEventSynchronize(S0.xev4[q_tset]))) {
                rc = -1; goto done;
            }
            ts1[0] = time_kernel(S1.xev0[q_tset], S1.xev4[q_tset]);
            ts0[0] = time_kernel(S0.xev0[q_tset], S0.xev4[q_tset]);
        } else if (!ts_read && pipe_read_transform(&S1, &S0, ts1_read ? NULL : &ts1[0], &ts0[0])) {
            rc = -1; goto done;
        }
        /* --sym: a follower ran no side-1 transform, so S1's transform events
         * still hold the LEADER's -- which would be counted a second time. */
        if (q_sym == 2) ts1[0] = 0;
        /* This is the original pre-slabbing invariant: an entire special-q
         * with no two-sided survivors is suspicious and remains fatal. Empty
         * individual slabs are allowed; only their sum is tested here.
         * Row 0's (+-1, 0) count as survivors for this test although the
         * intersection drops them (finding 156): a q whose only survivors
         * were there sieved correctly and is an empty q, as it was before
         * the drop, not a fault. */
        if (!hn && (nslab_skipped_q || !hrow0)) {
            /* A fully-sieved q with no two-sided survivor used to be fatal --
             * "something is wrong, and that invariant predates slabbing" --
             * but two SNFS jobs have since produced legitimate barren q: a
             * special-q root landing within a few units of a lattice boundary
             * (rho ~= q/2 or 2q/3) walks the transform into a degenerate
             * corner that yields nothing. 15^251-1 died at exactly
             * q=828778199 (3*rho == 17 mod q) and q=885998473 (2*rho == -19
             * mod q), reproducibly, and the checkpoint can never advance
             * past a fatal q, so every resume re-died there and the band was
             * unfinishable. Count it, keep it visible on stderr, roll back,
             * move on. A soft-skipped zero is explained the same way and is
             * not converted into a dead task by the back door either; and a
             * device gone truly bad still shows -- every q then lands here,
             * the band ends with no yield, and nq_barren sits in the band
             * summary. */
            if (nslab_skipped_q)
                nq_lost++;
            else {
                nq_barren++;
                fprintf(stderr,
                        "  pipeline: q=%llu sieved clean and found no"
                        " two-sided survivors; skipping the barren q"
                        " (%llu so far)\n",
                        (unsigned long long)cur->q, nq_barren);
            }
            /* Roll back the accumulators this q already charged. The others
             * are either held in a local above (ts1/ts0, so acc_fi and acc_ap
             * never see this q) or added after this point.
             *
             * acc_ovl BELONGS HERE and was missed when it was added: it is
             * banked per slab inside the loop, while the fill and apply times
             * it corrects are banked per q below and are dropped on this path.
             * Left in, a q that reached here would subtract an overlap from a
             * sieve total that was never charged the matching per-side time --
             * understating `sieve, both sides` and overstating `unaccounted`,
             * which is the un-reconcilable stage total finding 94 exists to
             * forbid. Any future band-level accumulator written inside the
             * slab loop has to be added here too. */
            PIPE_Q_ROLLBACK();
            continue;              /* next q; nqdone is not incremented */
        }
        if (nqdone == 0 && cfg->cofgate &&
            (!cofgate_found[0] || !cofgate_found[1])) {
            fprintf(stderr,
                    "  trial-division cofactor gate found no reference overlap"
                    " on side%s%s across the complete q\n",
                    cofgate_found[0] ? "" : " 0",
                    cofgate_found[1] ? "" : " 1");
            PIPE_Q_ROLLBACK();
            rc = -1; break;
        }

        if (cfg->verbose_q) {
            printf("  side 1: transform %.3f + fill %.3f + apply %.3f = %7.3f ms,"
                   " %8llu survivors (bound %u)%s\n",
                   ts1[0], ts1[1], ts1[2], ts1[0] + ts1[1] + ts1[2],
                   (unsigned long long)side_surv1, S1.BOUND,
                   SLABBED ? " [slabbed]" : "");
            if (sfa)
                printf("  side 1: and fill ahead %.3f ms, beside the previous"
                       " slabs' applies\n", tsfa);
            /* Gated, side 0's own count is not its survivor population: its
             * fill skips every position side 1 rejected. */
            printf("  side 0: transform %.3f + fill %.3f + apply %.3f = %7.3f ms,"
                   " %8llu survivors (bound %u)%s%s\n",
                   ts0[0], ts0[1], ts0[2], ts0[0] + ts0[1] + ts0[2],
                   (unsigned long long)side_surv0, S0.BOUND,
                   cfg->fill_gate ? " [gated by side 1]" : "",
                   SLABBED ? " [slabbed]" : "");
        }

        t_verify += tv;
        acc_tr += ts1[0] + ts0[0];
        acc_fi += ts1[1] + ts0[1];
        acc_ap += ts1[2] + ts0[2];
        acc_sfa += tsfa;
        if (cfg->qspan) {
            /* Every readback in this q has already synchronised, so this is a
             * no-op drain; it is here so the elapsed read below cannot see a
             * not-ready event (time_kernel discards the status). */
            acc_tail += host_ms() - hreg;   /* already inside if (qspan) */
            PIPE_CK(cudaEventRecord(qspan1));
            acc_hspan += host_ms() - hspan0;   /* host clock, before the sync */
            /* Only now, on a q that actually completed -- every other region
             * timer accumulates here too, and N is nqdone. Charging a SKIPPED
             * q's prologue would break the reconciliation silently. */
            acc_prologue += prologue_q;
            acc_prep     += prep_q;
            acc_tdprep   += tdprep_q;
            acc_slab     += slab_q;
            PIPE_CK(cudaEventSynchronize(qspan1));
            acc_qspan += time_kernel(qspan0, qspan1);
        }
        acc_isect += tis; acc_rscan += trs; acc_host += th1 + th0;
        acc_wall += host_ms() - qwall - tv;
        acc_surv += hn; acc_cand += ncand; acc_rel += nrel;   /* host path only */
        nqdone++;
        norm_verbose = 0;      /* the first q's setup is printed; the rest are not */
#ifdef HAVE_BOINC
        if (!cfg->probe_stats) {
            /* base_rel, exactly as the --target-rels stop test does it a
             * few lines below: without it a resumed run reports progress
             * towards the target as though it had produced nothing.
             * Skipped on --auto calibration probes (cfg->probe_stats != NULL)
             * so short probe bands never push the BOINC progress bar to 99%
             * before the workunit's real band starts. */
            const unsigned long long progress_rels = base_rel + (cfg->cofactor
                ? Q.nrel : (unsigned long long)acc_rel);
            const double now = host_ms();
            const int terminal_known =
                (!qgen && nqdone == nq) ||
                (cfg->target_rels && progress_rels >= cfg->target_rels);
            if (now - t_boinc_report >= 1000.0 || terminal_known) {
                double fraction = pipe_progress_fraction(
                    cfg, qgen != NULL, nq, nqdone, cur->q, progress_rels,
                    base_nq);
                /* Leave the final one percent for the after-band cofactor flush,
                 * output close/rename, cleanup, and bench_boinc_finish(). A
                 * successful workunit reports exactly 1.0 only after main has
                 * completed successfully. */
                if (fraction > 0.99) fraction = 0.99;
                bench_boinc_fraction_done(fraction);
                t_boinc_report = now;
            }
        }
#endif
        /* --target-rels: stop once enough relations exist. Under inline
         * cofactorisation the only running total the host has without a per-q
         * readback is Q.nrel, which advances at FLUSH boundaries -- so this
         * overshoots by at most one flush (~256 q here; under --cof-async
         * Q.nrel also lags by the flush still in flight, which is why the
         * opportunistic join above runs outside every enqueue arm), well under
         * 1% of any useful target. Sieving upward until satisfied is what you
         * actually want when the question is "enough for the matrix", since
         * the yield per q falls as q grows and guessing the range wastes
         * either time or relations. */
        if (cfg->target_rels) {
            /* base_rel is what earlier sessions already wrote. Counting only
             * this session's would make a resumed run sieve the whole target
             * again from scratch. */
            unsigned long long have = base_rel + (cfg->cofactor
                                                  ? Q.nrel
                                                  : (unsigned long long)acc_rel);
            if (have >= cfg->target_rels) {
                printf("\n  --target-rels %llu reached after %llu q (%llu relations)\n",
                       (unsigned long long)cfg->target_rels,
                       base_nq + nqdone, have);
                target_reached = 1;
                break;
            }
        }
        /* ncand and nrel are produced by the host join loop, which does not run
         * under inline cofactorisation -- so printing them there reported a
         * flat "0 joint candidates, 0 relations" for every q of the band. The
         * progress line below was fixed for this; this branch was not, and it
         * is the one somebody passes --verbose-q to read. Report what is
         * actually known per q rather than a variable that stayed at its
         * initialiser; the device counters are folded in after the band. */
        if (cfg->verbose_q && hrow0)
            printf("  q=%llu: %u row-0 point%s (+-1, 0) dropped by the"
                   " intersection (finding 156)\n",
                   (unsigned long long)cur->q, hrow0, hrow0 == 1 ? "" : "s");
        if (cfg->verbose_q) {
            if (want_host)
                printf("  q=%llu: %u survivors, %u joint candidates,"
                       " %u relations\n",
                       (unsigned long long)cur->q, hn, ncand, nrel);
            else
                printf("  q=%llu: %u survivors, %u joint candidates"
                       " (relations counted on the device; see band summary)\n",
                       (unsigned long long)cur->q, hn, nacc);
        }
        /* Under inline cofactorisation the host has no per-q relation count --
         * the counters accumulate on the device and Q.nrel only advances at a
         * flush. Reporting acc_rel there showed a flat 0 for the whole run,
         * which on a multi-hour band looks exactly like failure.
         *
         * Q.nrel is not enough on its own either. It advances at a FLUSH, and a
         * flush is 131,072 candidates -- ~67 q on the c183 this was tuned
         * against, but 686 q on the SNFS job, which enqueues 191 records per q
         * instead of 1,956. That is 41 s of "0 rel" before the counter can
         * move at all, and `--relations` stages to NAME.part until the band
         * ends, so `ls` agrees with it. A run that was working normally, with
         * 63,000 candidates queued that went on to yield 39,710 relations, read
         * as a dead run. So carry the queue occupancy alongside -- it advances
         * every q, on every job -- and label it as candidates, which is what it
         * counts.
         *
         * Progress is reported against whichever goal is actually in force: a
         * relation target if one was given, otherwise an explicit --nq count,
         * generated numeric q interval, or list length. Rate-limited to one
         * update per report_ms -- 30 s on a terminal, where it is a single \r
         * line and a band runs for hours, and the log's own period when stdout
         * is redirected and each update costs a line.
         */
        /* Two consumers on two clocks: the console line, and the run log,
         * which is due on its own period and carries the four numbers that say
         * whether the progress ones can be compared to anything (runlog.h,
         * finding 53). Both predicates are evaluated every q -- deliberately,
         * rather than short-circuiting one against the other, which would skip
         * the log's clock on exactly the q where both came due and post the
         * record a special-q late. The shared arithmetic below is done once
         * for whichever is asking. */
        const int console_due = !cfg->verbose_q &&
            (host_ms() - t_report > report_ms || (!qgen && qi + 1 == nq));
        const int log_due = runlog_due();
        if (console_due || log_due) {
            /* Two different numbers, and mixing them is how a resumed run
             * reports a nonsense rate: the goal is measured against everything
             * on disk, the RATE only against what this session produced in the
             * time this session has been running. */
            const unsigned long long mine = cfg->cofactor
                ? Q.nrel : (unsigned long long)acc_rel;
            const unsigned long long rels = base_rel + mine;
            const double el = (host_ms() - t_band) / 1000.0;
            const double rps = el > 0 ? mine / el : 0.0;
            double frac, eta;
            if (console_due) t_report = host_ms();
            frac = pipe_progress_fraction(cfg, qgen != NULL, nq, nqdone,
                                             cur->q, rels, base_nq);
            if (cfg->target_rels)
                /* Already resume-correct: the remainder counts base_rel and
                 * the rate is session-only, so the two clocks never mix. */
                eta = rps > 0 ? ((double)cfg->target_rels - rels) / rps : 0.0;
            else {
                /* `el` is THIS SESSION's elapsed; `frac` is the WHOLE BAND's
                 * (pipe_progress_fraction reports on the operator's band, by
                 * design -- see its header). `el * (1/frac - 1)` assumes `el`
                 * produced all of `frac`, so on a resumed run it credits
                 * earlier sessions' q to this session's clock. That does not
                 * merely start the ETA low: it makes it a straight line
                 * through the origin in `el`, so a resumed band's ETA GROWS
                 * as it runs. work/AS3366-2281 resumed 27.2% done and read
                 * 2m, then 10m, then eta=0.21h at +300 s against a true
                 * ~4.4 h. The rate three lines up already avoids this with
                 * session-only `mine`; the comment there warns about exactly
                 * the mixing this line was doing.
                 *
                 * Divide by the progress THIS SESSION made instead. Until the
                 * session has moved the fraction at all there is nothing to
                 * extrapolate from, so leave eta non-finite: the run log then
                 * prints `eta=--`, and the console takes its
                 * `else if (rps > 0.0)` branch and prints `ETA inf` -- a
                 * reading that was unreachable before this change and is now
                 * the first report of every resumed band until dfrac moves.
                 * Deliberate, because it is not a number anyone can act on,
                 * but it IS `ETA inf` and not a blank. 0.0 instead would print
                 * "ETA 0h 00m", the reading both branches exist to prevent. */
                const double dfrac = frac - frac_band_start;
                eta = dfrac > 0.0 ? el * (1.0 - frac) / dfrac : (double)INFINITY;
            }
            if (eta < 0.0) eta = 0.0;
            if (console_due) {
                /* Q.n counts queued CANDIDATE records, not relations -- only
                 * ~2/3 of them survive splitting on this job, and the band
                 * summary keeps nseen and nrel apart for that reason. Labelled
                 * "cand" so the line cannot be read as pending relations.
                 *
                 * Shown only while the queue holds work the relation count
                 * cannot see yet, so a steady-state line stays as it was --
                 * which means the line CHANGES WIDTH when cofq_flush resets
                 * Q.n to 0. A \r without an erase leaves the tail of the longer
                 * line on screen ("...ETA 0h 12m  cand"), so clear to
                 * end-of-line rather than trusting a trailing pad to cover the
                 * widest case. */
                char queued[32] = "";
                /* The erase-to-end-of-line and the carriage return are a
                 * terminal's, not a file's: redirected, they make one line
                 * carrying an ANSI escape per update. A redirect gets plain
                 * newline-terminated lines instead. */
                const char *end = reporting_to_tty ? "\033[K\r" : "\n";
                const uint32_t pending_cand = Q.n + (A.busy ? A.inflight_n : 0u);
                if (cfg->cofactor && pending_cand)
                    snprintf(queued, sizeof queued, " +%u cand", pending_cand);
                /* rps == 0 means "no relation has flushed yet", not "done".
                 * eta is 0 there as a sentinel, and printing it as 0h 00m says
                 * the band is finishing at the exact moment nothing has been
                 * counted -- which is the reading this line exists to prevent. */
                if (rps > 0.0 && isfinite(eta)) {
                    /* Do not cast the complete ETA to an int: immediately
                     * after the first cofactor flush it can legitimately be
                     * millions of hours. Keep the unbounded hour count as a
                     * double and cast only the modulo-60 minute component. */
                    const double eta_hours = floor(eta / 3600.0);
                    const int eta_minutes =
                        (int)fmod(floor(eta / 60.0), 60.0);
                    printf("    q=%llu  %u q  %llu rel%s  %.0f rel/s  %.1f%%"
                           "  ETA %.0fh %02dm%s",
                           (unsigned long long)cur->q, nqdone, rels, queued,
                           rps, 100.0 * frac, eta_hours, eta_minutes, end);
                } else if (rps > 0.0) {
                    printf("    q=%llu  %u q  %llu rel%s  %.0f rel/s  %.1f%%"
                           "  ETA inf%s",
                           (unsigned long long)cur->q, nqdone, rels, queued,
                           rps, 100.0 * frac, end);
                } else {
                    printf("    q=%llu  %u q  %llu rel%s  -- rel/s  %.1f%%"
                           "  ETA --h --m%s",
                           (unsigned long long)cur->q, nqdone, rels, queued,
                           100.0 * frac, end);
                }
            }
            if (log_due) {
                /* The same progress numbers, plus what makes them auditable.
                 *
                 * GPU-accounted/wall is the running form of the band summary's
                 * line, and identical to it in construction: the cofactor
                 * queue is out of BOTH terms because its flush is host-timed
                 * and mixes device and host work, and leaving it in the
                 * denominator alone would make the ratio move with survivor
                 * density -- a dense band would read as a contended host on an
                 * idle box. Compare it against your own idle baseline on the
                 * same card, job and band length; an absolute reading is not
                 * meaningful (finding 53).
                 *
                 * Utilisation, board watts and load average are sampled here
                 * rather than averaged: this is a spot check that says whether
                 * the box was busy, not a power measurement. The metric of
                 * record is whole-box watts from a meter (STATUS.md item 6),
                 * and a board sensor cannot be promoted to it. */
                const double devsum = tm.rank + tm.emit + tm.summary
                    + tm.resieve + tm.td + tm.classify + tm.compact + tm.record;
                const double denom = acc_wall - tm.cofac;
                const double accwall = denom > 0.0
                    ? (acc_tr + acc_fi + acc_ap - pipe_ovl_credit(acc_ovl)
                       + acc_isect + acc_rscan + devsum) / denom
                    : 0.0;
                /* Two q in flight: the next q's sieve time overlaps this q's
                 * host-clocked TD, so the stage sum is no measure of how busy
                 * the card was and can pass 1.0. No credit is computable from
                 * these timers, so say so rather than print a number. */
                char accwall_s[32];
                if (qpipe) snprintf(accwall_s, sizeof accwall_s, "acc/wall=n/a");
                else snprintf(accwall_s, sizeof accwall_s, "acc/wall=%.3f", accwall);
                char gpu[48] = "gpu=n/a", pwr[32] = "board=n/a";
                char eta_s[32] = "eta=--";
                double load[3] = {0.0, 0.0, 0.0};
                unsigned int util = 0;
                double watts = 0.0;
                if (runlog_gpu_util(&util) == 0)
                    snprintf(gpu, sizeof gpu, "gpu=%u%%", util);
                if (runlog_gpu_watts(&watts) == 0)
                    snprintf(pwr, sizeof pwr, "board=%.1fW", watts);
#ifdef _WIN32
                /* Unix load average has no direct Win32/MSVC equivalent.
                 * Keep the status field but mark it unavailable on Windows. */
                load[0] = -1.0;
#else
                if (getloadavg(load, 3) < 1) load[0] = -1.0;
#endif
                if (rps > 0.0 && isfinite(eta))
                    snprintf(eta_s, sizeof eta_s, "eta=%.2fh", eta / 3600.0);
                runlog_record(
                    "q=%llu nq=%llu rel=%llu cand=%u rel/s=%.1f pct=%.2f %s"
                    " ms/q=%.2f %s %s %s load=%.2f",
                    (unsigned long long)cur->q,
                    base_nq + (unsigned long long)nqdone, rels,
                    cfg->cofactor ? Q.n : 0u, rps, 100.0 * frac, eta_s,
                    nqdone ? acc_wall / nqdone : 0.0, accwall_s, gpu, pwr,
                    load[0]);
            }
        }
        fflush(stdout);
    }

    /* A streamed source discovers its end only when the NEXT pull returns 0,
     * so the in-loop 30-second reporter cannot know that the preceding q was
     * terminal. Give it an explicit terminal line instead of leaving the last
     * visible progress sample up to 30 seconds stale. */
    if (!cfg->verbose_q && qgen && !rc && nqdone &&
        (source_exhausted || count_limit_reached)) {
        const unsigned long long rels = base_rel + (cfg->cofactor
            ? Q.nrel : (unsigned long long)acc_rel);
        char queued[32] = "";
        const uint32_t pending_cand = Q.n + (A.busy ? A.inflight_n : 0u);
        if (cfg->cofactor && pending_cand)
            snprintf(queued, sizeof queued, " +%u cand", pending_cand);
        /* The erase clears the tail of the \r line this one replaces, and the
         * leading newline breaks away from it. Both are a terminal's, not a
         * file's: redirected, the progress line above already ended in a
         * newline, so the lead would only add a blank line. */
        const char *erase = reporting_to_tty ? "\033[K" : "";
        const char *lead = reporting_to_tty ? "\n" : "";
        if (count_limit_reached)
            /* base_nq + nq_max reconstructs what the operator actually typed:
             * a resumed run holds only the REMAINING budget in cfg->nq_max, so
             * echoing it raw prints a number nobody passed, next to a q count
             * that then disagrees with it. */
            printf("%s    q=%llu  %llu q  %llu rel%s  [--nq %llu reached]%s\n",
                   lead, (unsigned long long)last_q.q, base_nq + nqdone, rels,
                   queued, base_nq + cfg->nq_max, erase);
        else
            printf("%s    q=%llu  %llu q  %llu rel%s  [q range exhausted]%s\n",
                   lead, (unsigned long long)last_q.q, base_nq + nqdone, rels,
                   queued, erase);
    }

#ifdef HAVE_BOINC
    if (!cfg->probe_stats && !rc && nqdone) {
        const unsigned long long rels = base_rel + (cfg->cofactor
            ? Q.nrel : (unsigned long long)acc_rel);
        double fraction = pipe_progress_fraction(
            cfg, qgen != NULL, nq, nqdone, last_q.q, rels, base_nq);
        if (fraction > 0.99) fraction = 0.99;
        bench_boinc_fraction_done(fraction);
    }
#endif

    }   /* t_band scope */

    /* --q-pipeline: a q issued ahead and never consumed (the band stopped,
     * ran out, or reached its target) is drained here, before anything below
     * reads results. Its relations are never used, but a device fault in it
     * is still a fault, and must not vanish at `done:`. */
    if (st_sv && CUDA_CHECKED(cudaStreamSynchronize(st_sv)) && rc == 0)
        rc = -1;
    /* --slab-fill-ahead: and that q's next slab's fill, issued beside it */
    if (st_sfa && CUDA_CHECKED(cudaStreamSynchronize(st_sfa)) && rc == 0)
        rc = -1;
    /* --q-pipeline: and the last slab's record pass, left owed (finding 135).
     * The final flush below would wait it out too, but tm.record wants its
     * time. */
    if (rc == 0 && pipe_td_record_join(&C, &tm)) rc = -1;

    /* Fold in the device-side candidate counters. Under inline cofactorisation
     * the host loop never ran, so acc_cand and acc_rel are still zero and these
     * are the only counts there are. The overflow check lands here rather than
     * per q: the alternative was a blocking readback every q, which cost more
     * than the host loop it replaced. A truncated factor list still fails the
     * run -- just at the end of the band rather than inside it. */
    if (!rc && cfg->cofactor && !fc) {      /* exactly !want_host */
        uint32_t cs[3] = {0, 0, 0};
        if (CUDA_CHECKED(cudaMemcpy(cs, C.d_stats, 12,
                                    cudaMemcpyDeviceToHost)))
            rc = -1;
        else {
            acc_rel += cs[0]; acc_cand += cs[1];
            if (cs[2]) {
                runlog_warn("  %u candidates in this band have more than the"
                            " %d recorded factors; raise TD_FMAX", cs[2],
                            TD_FMAX);
                rc = -1;
            }
        }
    }

    /* The last partial flush (and any tail wait on an in-flight async flush)
     * happens AFTER the band loop, so its cost is not in acc_wall. On a band
     * shorter than one flush that is the ENTIRE cofactorisation, which is why
     * it is carried separately and added back rather than folded into the
     * per-q average. */
    if (rc == 0 && cfg->cofactor && (Q.n || (cof_async && A.busy))) {
        const double cf0 = host_ms();
        wd_phase("band.final_cofq_flush");
        if (cof_async && cofa_wait(&A, &Q)) rc = -1;
        if (rc == 0 && Q.n) {
            cofac_tail_n = Q.n;
            if (cofq_flush(&Q, &QO, cfg->lim0, cfg->lpb0, cfg->lim, cfg->lpb,
                           cfg->cof_rounds, cfg->cof_budget, cfg->cof_chunk, blocks, cfg->threads, fr))
                rc = -1;
        }
        /* Its batch, inside the timer: the file must hold it before it is
         * closed, so the band pays for it here as the inline emit did, and
         * COMPLETE must count it. A band shorter than one flush emits all of
         * its relations here (testsieve.sh's samples). */
        if (rc == 0) cofq_writer_wait(&QO);
        cofac_tail = host_ms() - cf0;
    } else if (cof_async && A.busy) {
        (void)cofa_wait(&A, &Q);
    }
    if (rc == 0 && !stopped && cfg->target_rels && !target_reached) {
        const unsigned long long have = base_rel + (cfg->cofactor
            ? Q.nrel : (unsigned long long)acc_rel);
        if (have >= cfg->target_rels) {
            printf("\n  --target-rels %llu reached by the final cofactor flush"
                   " after %llu q (%llu relations)\n",
                   (unsigned long long)cfg->target_rels, base_nq + nqdone, have);
            target_reached = 1;
        } else if (count_limit_reached) {
            runlog_warn(
                    "\n  note: --nq %llu reached after %llu q with %llu relations;"
                    " --target-rels %llu was not reached",
                    base_nq + cfg->nq_max, base_nq + nqdone, have,
                    (unsigned long long)cfg->target_rels);
        } else if (source_exhausted) {
            runlog_warn(
                    "\n  WARNING: special-q source exhausted after %llu q with"
                    " %llu relations; --target-rels %llu was NOT reached",
                    base_nq + nqdone, have,
                    (unsigned long long)cfg->target_rels);
        }
    }
    {
        /* A clean stop is not a completed band: the .part and its sidecar stay,
         * and the final name is not claimed. Renaming here would present a
         * partial band as a finished one and strand the rest of the q range. */
        const int commit = (rc == 0 && !stopped);
        if (pipe_finalize_outputs(&QO, &fr, &fc, cfg, rtmp, ctmp, commit,
                                  ckpt_written))
            rc = -1;
        outputs_finalized = 1;
        if (commit && rc == 0 && ckpt_armed) {
            char cp[CKPT_PATH_MAX], rp[CKPT_PATH_MAX], rtp[CKPT_PATH_MAX];
            /* Cannot fail here: the same name was built for every checkpoint
             * this band wrote, into a buffer of the same size. Checked anyway
             * because the band is already committed -- a stale sidecar is a
             * better outcome than an ignored return value. */
            if (ckpt_ckpt_path(cfg->relations, cp, sizeof cp) == 0)
                remove(cp);      /* nothing left to resume */
            /* A BOINC recovery budget spans the whole workunit, not merely one
             * checkpoint interval. Clear it only after the final output has
             * committed; otherwise a deterministic resume defect could write
             * one good checkpoint per attempt and restart forever. */
            if (ckpt_recovery_path(cfg->relations, rp, sizeof rp) == 0)
                remove(rp);
            if (ckpt_recovery_tmp_path(cfg->relations, rtp, sizeof rtp) == 0)
                remove(rtp);
        }
    }
#ifdef HAVE_BOINC
    /* !stopped, NOT just rc == 0. rc is still 0 here for a stopped or capped
     * band -- the PIPE_RC_ mapping runs at `done:` -- so this reported 0.99 for
     * a band that took a signal after 30 of 1000 q. The client would show 99%,
     * then the restarted session reports 3% and the progress bar and the
     * remaining-time estimate both jump backwards. The 0.99 means "the band is
     * finished and only the flush, rename and cleanup remain"; a stop has the
     * whole band left. Gated on !cfg->probe_stats so calibration probes never
     * move the workunit's BOINC progress bar. */
    if (!cfg->probe_stats && rc == 0 && !stopped) bench_boinc_fraction_done(0.99);
#endif
    if (rc == 0) {
        /* Query only after the scientific output is committed. Per-q buffers
         * grow on demand, so this remains useful telemetry, but its failure is
         * never allowed to change a completed workunit into an error. */
        size_t fb_ = 0, tb_ = 0;
        if (pipe_mem_info_optional("steady-state report", &fb_, &tb_) == 0) {
            printf("\n  device memory, steady state: %.2f GB in use of %.2f GB"
                   " (%.2f GB free)\n",
                   (tb_ - fb_) / 1073741824.0, tb_ / 1073741824.0,
                   fb_ / 1073741824.0);
            if (cfg->probe_stats) {
                cfg->probe_stats->vram_used_gb  = (tb_ - fb_) / 1073741824.0;
                cfg->probe_stats->vram_total_gb = tb_ / 1073741824.0;
                cfg->probe_stats->vram_free_gb  = fb_ / 1073741824.0;
            }
        }
    }
    if (rc) {
        const char *fate = ckpt_written
            ? "the .part is kept; rerun the same command to resume"
            : "nothing was checkpointed, so no output is kept";
        /* Into the log as well as stderr. A band that dies on its FIRST q
         * never reaches the summary below -- that whole block is guarded on
         * nqdone -- so without this the log ends with a header, possibly a few
         * heartbeats, and no indication that anything went wrong. Read a week
         * later, or under BOINC where stderr is a separate upload, that is
         * indistinguishable from a run still in progress. */
        if (qgen)
            runlog_warn("  band FAILED after %u generated q; %s",
                        nqdone, fate);
        else
            runlog_warn("  band FAILED after %u of %u q; %s",
                        nqdone, nq, fate);
    }
    /* The outcome chain and the band summary now live in pipe_band_report();
     * its cfg->relations-vs-fr invariant travelled with it. Do NOT reintroduce
     * an `fr` test here either: pipe_finalize_outputs above has already closed
     * fr and nulled it. */
    /* A CALIBRATION PROBE SAYS NONE OF THIS. Every arm below is operator
     * advice about a band's resumable output ("rerun to resume at q=...",
     * "NO checkpoint could be written ... Fix what prevented it"), and a probe
     * band has no output to resume: slabcal clears cfg->relations, so a stop
     * during calibration falls to the bare `else if (stopped)` arm and prints
     * a resumability error for a band that was never meant to write anything.
     * A SIGTERM from BOINC landing during calibration would show that before
     * the real band had started. The calibrator reports its own probe
     * outcomes (slabcal_why), so nothing is lost by staying quiet here.
     * stderr is otherwise deliberately left live for probes -- this is the
     * one class of message that is purely about a real band's artefacts. */
        {   /* band summary: populated then handed to pipe_band_report */
            pipe_report_t R;
            memset(&R, 0, sizeof R);
            R.acc.ap = acc_ap;
            R.acc.fi = acc_fi;
            R.acc.host = acc_host;
            R.acc.hspan = acc_hspan;
            R.acc.isect = acc_isect;
            R.acc.ovl = acc_ovl;
            R.acc.prep = acc_prep;
            R.acc.prologue = acc_prologue;
            R.acc.qspan = acc_qspan;
            R.acc.rscan = acc_rscan;
            R.acc.sfa = acc_sfa;
            R.acc.slab = acc_slab;
            R.acc.tail = acc_tail;
            R.acc.td = acc_td;
            R.acc.tdprep = acc_tdprep;
            R.acc.tr = acc_tr;
            R.acc.wall = acc_wall;
            R.acc.cand = acc_cand;
            R.acc.rel = acc_rel;
            R.acc.surv = acc_surv;
            R.n.ahead_q = n_ahead_q;
            R.n.ahead_slab = n_ahead_slab;
            R.n.ahead_td = n_ahead_td;
            R.n.fill_ahead = n_fill_ahead;
            R.n.preranked = n_preranked;
            R.n.rs_grow = n_rs_grow;
            R.n.rs_idx = n_rs_idx;
            R.n.rs_region = n_rs_region;
            R.n.rs_scan = n_rs_scan;
            R.n.rs_skip = n_rs_skip;
            R.n.slab_fill_ahead = n_slab_fill_ahead;
            R.n.sym_leader = n_sym_leader;
            R.n.sym_missed = n_sym_missed;
            R.n.sym_shared = n_sym_shared;
            R.n.two_ahead = n_two_ahead;
            R.capped = capped;
            R.ckpt_written = ckpt_written;
            R.cof_async = cof_async;
            R.degraded = degraded;
            R.fa = fa;
            R.qpipe = qpipe;
            R.rc = rc;
            R.rs_granted = rs_granted;
            R.rs_on = rs_on;
            R.sfa = sfa;
            R.stopped = stopped;
            R.sym_on = sym_on;
            R.nqdone = nqdone; R.cofac_tail_n = cofac_tail_n;
            R.nqskip = nqskip; R.nq_lost = nq_lost;
            R.nslab_skipped = nslab_skipped;
            R.base_nq = base_nq; R.base_rel = base_rel;
            R.t_verify = t_verify; R.cofac_tail = cofac_tail;
            R.s0.prep_q = S0.prep_q; R.s0.tab_q = S0.tab_q;
            R.s0.sp_ovf_blocks = S0.sp_ovf_blocks;
            for (int i_ = 0; i_ < 3; i_++) R.s0.sp_slabs[i_] = S0.sp_slabs[i_];
            R.s1.prep_q = S1.prep_q; R.s1.tab_q = S1.tab_q;
            R.s1.phase_q = S1.phase_q;
            pipe_band_report(&R, cfg, &A, &Q, &QO, &ck, &tm);
        }

#undef PIPE_CK
#undef PIPE_VRAM_MARGIN
#undef PIPE_Q_ROLLBACK
done:
    if (cfg->probe_stats) {
        if (rc != 0 &&
            g_last_cuda_err.load(std::memory_order_relaxed) == cudaErrorMemoryAllocation)
            cfg->probe_stats->oom = 1;
        cfg->probe_stats->nslab_skipped = (uint64_t)nslab_skipped;
        cfg->probe_stats->nq_lost       = (uint64_t)nq_lost;
        cfg->probe_stats->stopped       = stopped;
        cfg->probe_stats->degraded      = degraded;
        cfg->probe_stats->capped        = capped;
    }
    /* BELOW `done:`, not above it, so "always reported" is literally true.
     * Every PIPE_CK failure is `rc = -1; goto done`, so sited above this label
     * the whole summary was skipped by exactly the runs that most need it: a
     * band that soft-skipped 400 slabs and then died on a cudaMemcpy reported
     * "band FAILED" with no hint that the yield had already gone, which is
     * the difference between "transient device fault" and "the bucket array
     * was undersized the whole time".
     *
     * To the log rather than stdout: under BOINC stdout dies with the slot
     * directory, and a task that silently yielded less than it should have is
     * exactly what a validator operator needs to see. */
#if COFQ_TEST_HASH
    fprintf(stderr, "  tb_qh: %llu slab(s) enqueued in TD, %llu after\n",
            tb_qh_spec, tb_qh_host);
#endif
    if (nslab_skipped)
        runlog_warn("  %llu slab(s) skipped or abandoned -- this band's yield"
                    " is short by whatever those slabs held. (This total"
                    " covers bucket overflow AND the trial-division causes"
                    " below; a bucket overflow also abandons the remaining"
                    " slabs of its special-q, which are counted here too.)",
                    nslab_skipped);
    if (ntd_skipped)
        runlog_warn("  of those, %llu were single slabs dropped for a"
                    " large-prime list truncated past PIPE_K per survivor,"
                    " which usually means mfb or PIPE_K needs attention",
                    ntd_skipped);
    if (nq_lost)
        runlog_warn("  %llu special-q produced nothing because every slab of"
                    " them was skipped", nq_lost);
    if (nq_barren)
        runlog_warn("  %llu special-q sieved clean and found no two-sided"
                    " survivor (a degenerate root near a lattice boundary);"
                    " they were skipped, not fatal", nq_barren);
    if (stop_hooked) bench_stop_hook_remove();
    /* Stop and join the persistent flush worker BEFORE pipe_finalize_outputs
     * and before freeing Q/QO: it may still be flushing Q's old buffers,
     * posting to QO, writing to fr, or updating ckpt_written. */
    cofa_stop(&A);
    /* CUDA failures can jump here from any stage. Normal completion already
     * finalized exactly once above; an early jump closes and discards here --
     * but still honours a written checkpoint, since a .part that a sidecar
     * describes is resumable work whatever killed this session. */
    if (!outputs_finalized) {
        if (pipe_finalize_outputs(&QO, &fr, &fc, cfg, rtmp, ctmp, 0, ckpt_written))
            rc = -1;
    }
    /* A special-q issued ahead and never consumed may still be sieving, and
     * under --fill-ahead a prepared one still filling; the next q's TD
     * tables may still be uploading (st_sv, or the legacy stream when built
     * two ahead) from the buffers pipe_td_free releases; and st_rs, under
     * the early side-1 apply, the record scan into the pair list and index
     * freed below. */
    if (st_sv) cudaStreamSynchronize(st_sv);
    if (st_fa) cudaStreamSynchronize(st_fa);
    if (st_rs) cudaStreamSynchronize(st_rs);
    if (st_sfa) cudaStreamSynchronize(st_sfa);
    cudaStreamSynchronize(0);
    pipe_td_free(&C);
    cofq_free(&Q, &QO);
    if (A.spare.cap) cofq_free(&A.spare, NULL);
    if (A.stream) cudaStreamDestroy(A.stream);
    pside_release_sets(&S1); pside_release_sets(&S0);
    pside_free(&S1); pside_free(&S0);
    cudaFree(d_bucket); cudaFree(d_cursor); cudaFree(d_overflow);
    if (st_sv) cudaStreamDestroy(st_sv);
    cudaFree(d_bucket_fa); cudaFree(d_cursor_fa); cudaFree(d_overflow_fa);
    if (st_fa) cudaStreamDestroy(st_fa);
    if (st_rs) cudaStreamDestroy(st_rs);
    if (st_sfa) cudaStreamDestroy(st_sfa);
    for (int w = 0; w < 2; w++) {
        if (fa_t0[w]) cudaEventDestroy(fa_t0[w]);
        if (fa_t1[w]) cudaEventDestroy(fa_t1[w]);
        if (ws_free[w]) cudaEventDestroy(ws_free[w]);
    }
    if (sfa_tr0) cudaEventDestroy(sfa_tr0);
    if (sfa_tr1) cudaEventDestroy(sfa_tr1);
    cudaFree(d_bucket_c); cudaFree(d_cursor_c); cudaFree(d_overflow_c);
    if (st_side[0]) cudaStreamDestroy(st_side[0]);
    if (st_side[1]) cudaStreamDestroy(st_side[1]);
    cudaFree(d_two); cudaFree(d_n); cudaFree(d_pre); cudaFree(d_gate);
    cudaFree(d_gate_c);
    cudaFree(sym_surv); cudaFree(sym_walk);
    free(sym_soff); free(sym_nsurv);
    cudaFree(d_ridx); cudaFree(rp_x); cudaFree(rp_p); cudaFree(d_rsc);
    cudaFree(d_s0_next);
    if (escan) cudaEventDestroy(escan);
    if (escan0) cudaEventDestroy(escan0);
    if (ea) cudaEventDestroy(ea);
    if (eb) cudaEventDestroy(eb);
    if (eisect) cudaEventDestroy(eisect);
    if (etd) cudaEventDestroy(etd);
    if (qspan0) cudaEventDestroy(qspan0);
    if (qspan1) cudaEventDestroy(qspan1);
    /* ONE place maps the band's four outcomes onto the return code, and it is
     * after every cleanup path that can still turn a success into a failure.
     * Everything above works in the internal 0/-1 convention, so no `rc < 0`
     * test anywhere in this function had to learn about the new values.
     *
     * A stop with no checkpoint is a FAILURE, not a stop: there is nothing to
     * resume, so calling it resumable is what would make a client restart it
     * forever. See `enum bench_outcome` in bench.h. */
    /* The ceiling is deliberately NOT re-tested here. By this point a band
     * that left the loop any way other than the loop-top stop has FINISHED:
     * `commit` above renamed the .part onto the final --relations name and
     * removed the checkpoint sidecars. Reporting DEGRADED then would tell a
     * BOINC client to record an application error for a complete work unit
     * whose resume state has already been deleted, and would contradict the
     * one thing exit 5 promises -- that the relations are waiting in the
     * .part. A band that finishes under its own steam is a success with loud
     * warnings (see the end-of-band summary above), not an error.
     *
     * The cost is the documented hole: a band whose LAST q crosses a limit
     * exits 0. That is the same hole PIPE_SKIP_MAX has, and for the same
     * reason -- these counters are a backstop, not the primary defence.
     *
     * `degraded` is tested before `stopped` because both are set together by
     * the ceiling; it carries ckpt_written for the same reason `stopped`
     * does, since a stop with nothing to resume from is a failure however it
     * was reached. */
    if (rc == 0) {
        /* capped carries the SAME ckpt_written test as degraded below, and
         * for the same reason: with --relations set and no checkpoint
         * written, pipe_finalize_outputs ran with keep_partial = 0 and
         * DELETED the staged relation file. Reporting UNSUPPORTED there
         * ("rebuild with a wider BN_LIMBS") describes a build problem to
         * BOINC for a session whose output was destroyed and which has no
         * resume point -- the operator rebuilds and restarts from q0 with no
         * indication anything was lost. The rebuild advice is still correct
         * and still on stderr; the exit status has to say the session failed.
         * Left unconditional, this was the one hazard the two policy stops
         * still disagreed about after the rest of this was made symmetric. */
        if (capped)         rc = (!cfg->relations || ckpt_written)
                                     ? PIPE_RC_UNSUPPORTED : PIPE_RC_FAIL;
        /* "No relation file was requested" is NOT the no-checkpoint failure:
         * with no --relations there was never any output to resume, which is
         * the plain benchmarking case the ceiling exists to serve -- a
         * degraded band there must still report DEGRADED so the rate is not
         * read as a slow card. Only a run that HAS a relation file and could
         * not checkpoint it is unresumable, and that is the failure.
         *
         * cfg->relations, NOT fr, for the reason spelled out at the terminal
         * messages above: pipe_finalize_outputs has already closed fr and set
         * it to NULL, so `!fr` was unconditionally true here and the
         * PIPE_RC_FAIL arm could never be taken. A degraded band that asked
         * for relations and could not write a single checkpoint reported
         * DEGRADED -- resumable -- when nothing of it is resumable. */
        else if (degraded)  rc = (!cfg->relations || ckpt_written)
                                     ? PIPE_RC_DEGRADED : PIPE_RC_FAIL;
        else if (stopped)   rc = ckpt_written ? PIPE_RC_STOPPED : PIPE_RC_FAIL;
    }
    return rc;
}

/* Dispatch a band to the right run_pipeline_impl specialisation.
 *
 * Factored out of run_pipeline for slabcal.cuh, which runs probe bands and
 * must choose the SAME specialisation the real band would: near a clamp a
 * rung can resolve to an unslabbed plan, and timing that as <true> would
 * charge it slab overhead the real run never pays, biasing the rung it is
 * compared against.
 *
 * TWO parameters where the upstream this came from has one. SLABBED is the
 * plan's own `enabled`; COMPACT is the walk-state rule, which depends on the
 * whole region and not on the plan, so it is computed here from cfg exactly
 * as run_pipeline's own prints describe it.
 *
 * The prints and runlog_note calls deliberately STAY in run_pipeline: a probe
 * announcing "walk state: compact" would defeat the muting that is the point
 * of calibration, and tune.sh greps that output. */
static int pipe_impl_compact_walk(const bench_cfg_t *cfg)
{
    const uint64_t whole_area = ((uint64_t)1 << cfg->logI) * (uint64_t)cfg->J;
    const int force_wide = (getenv("PIPE_TEST_WIDE_WALK") != NULL &&
                            atoi(getenv("PIPE_TEST_WIDE_WALK")) != 0);
    return (cfg->logI <= 30 && whole_area <= (uint64_t)PL_COMPACT_END &&
            !force_wide);
}

static int pipe_impl_any(const slab_plan_t *P, const fb_t *fb1,
                         const fb_t *fbs1, const fb_t *fb0, const fb_t *fbs0,
                         const qsel_t *qlist, uint32_t nq, sqgen_t *qgen,
                         const poly_t *POLY, const bench_cfg_t *cfg)
{
    if (!P->enabled)
        /* One-slab plans always satisfy I * J <= 2^31 (slab_area_jmax), so
         * the unslabbed path is only ever instantiated compact -- matching
         * run_pipeline's own third branch. */
        return run_pipeline_impl<false, true>(fb1, fbs1, fb0, fbs0, qlist, nq,
                                              qgen, POLY, cfg, P);
    if (pipe_impl_compact_walk(cfg))
        return run_pipeline_impl<true, true>(fb1, fbs1, fb0, fbs0, qlist, nq,
                                             qgen, POLY, cfg, P);
    return run_pipeline_impl<true, false>(fb1, fbs1, fb0, fbs0, qlist, nq,
                                          qgen, POLY, cfg, P);
}

/* Startup slab-size calibration. After pipe_impl_any because it runs probe
 * bands through it, before run_pipeline because that is its only caller. */
#include "slabcal.cuh"

extern "C" int run_pipeline(const fb_t *fb1, const fb_t *fbs1,
                            const fb_t *fb0, const fb_t *fbs0,
                            const qsel_t *qlist, uint32_t nq, sqgen_t *qgen,
                            const poly_t *POLY, const bench_cfg_t *cfg)
{
    slab_plan_t plan;
    uint32_t pmax1 = fb_max_td_prime(fbs1);
    uint32_t pmax0 = fb_max_td_prime(fbs0);
    uint32_t pmax = pmax1 > pmax0 ? pmax1 : pmax0;

    if (cfg->probe_stats)
        memset(cfg->probe_stats, 0, sizeof(*cfg->probe_stats));

    if (slab_make_plan(cfg->logI, cfg->log_region, cfg->J, pmax,
                       cfg->slab_j, &plan)) {
        fprintf(stderr,
                "  pipeline: cannot make a safe slab plan for logI=%d J=%u"
                " (largest direct-test prime %u, requested --slab-j %u)\n",
                cfg->logI, cfg->J, pmax, cfg->slab_j);
        return -1;
    }
    /* ---- the slab target from the card --------------------------------- *
     *
     * Before the saved-tuning note below, so that note sees the plan the band
     * will really run -- tune.sh reads its slab count from that line.
     * slabcal.cuh has the measurements; it returns 0 to keep the built-in
     * default and declines outright under --slab-j or --no-slab-calib. */
    const uint32_t calib_rows =
        slabcal_rows(fb1, fbs1, fb0, fbs0, qlist, nq, qgen != NULL, POLY, cfg,
                     pmax, &plan);
    if (calib_rows && slab_make_plan(cfg->logI, cfg->log_region, cfg->J, pmax,
                                     calib_rows, &plan)) {
        /* It planned once already, inside the probe that chose it, so this
         * cannot fail -- but a plan is what the whole band is built on and a
         * silent fallthrough with a half-built one is not a risk worth taking
         * for a line of code. */
        fprintf(stderr, "  pipeline: the calibrated slab plan (%u rows/slab)"
                " could not be rebuilt; using the built-in default\n",
                calib_rows);
        if (slab_make_plan(cfg->logI, cfg->log_region, cfg->J, pmax,
                           cfg->slab_j, &plan)) return -1;
    }
    /* ---- the L2 fill rules, from THE PLAN THE BAND WILL RUN -------------
     *
     * PR #13 resolves --fill-gate-coarse and --fill-passes once in
     * bench_main, from cfg.slab_j. On this tree that is the PRE-calibration
     * request -- usually 0 for auto -- so on any card where slabcal moves the
     * plan (which is every small-L2 card, the ones these rules exist for) the
     * band would run fill rules computed for a geometry it is not using. The
     * same applies to --fill-gate-shift's card default, which row 83 lists as
     * open. All three are re-derived here, from `plan`, which is final: the
     * calibration above has already chosen and rebuilt it.
     *
     * fcfg is what gets dispatched. A flag the user set by name is copied
     * through untouched -- fill_rules_for_plan only revisits values its
     * *_auto marks say were derived. */
    bench_cfg_t fcfg = *cfg;
    {
        fill_rules_t in, out;
        in.gate_coarse = cfg->fill_gate_coarse;
        in.passes      = cfg->fill_passes;
        in.gate_shift  = cfg->fill_gate_shift;
        in.gate_shift_from_card = cfg->fill_gate_shift_default;
        fill_rules_for_plan(cfg->logI, cfg->log_region,
                            plan.enabled ? plan.jmax : cfg->J,
                            (size_t)cfg->l2_bytes, plan.enabled, cfg->pipeline,
                            cfg->fill_gate, cfg->fill_gate_coarse_auto,
                            cfg->fill_passes_auto, cfg->fill_gate_shift_card,
                            FILL_GATE_SHIFT_DEFAULT, &in, &out);
        fcfg.fill_gate_coarse = out.gate_coarse;
        fcfg.fill_passes      = out.passes;
        fcfg.fill_gate_shift  = out.gate_shift;
        fcfg.fill_gate_shift_default = out.gate_shift_from_card;
        /* AUTHORITATIVE, and it has to be recorded here. bench_main emits its
         * "fill" note (with gate shift=N) before calling run_pipeline, i.e.
         * before calibration has chosen the plan these three values depend on,
         * so that note can name a gate shift this band never ran -- the one
         * where the card default applied to the pre-calibration jmax and not
         * to the calibrated one. A sweep that reads the logs would then credit
         * the result to the wrong configuration, which is the mixup finding
         * 78's method note exists to prevent. This note wins over that one. */
        runlog_note("fill-plan", "gate-shift=%d%s coarse=%d%s passes=%d%s",
                    fcfg.fill_gate ? fcfg.fill_gate_shift : 0,
                    fcfg.fill_gate_shift_default ? " (card)" : "",
                    fcfg.fill_gate ? fcfg.fill_gate_coarse : 0,
                    cfg->fill_gate_coarse_auto ? " (auto)" : "",
                    fcfg.fill_passes,
                    cfg->fill_passes_auto ? " (auto)" : "");
    }
    cfg = &fcfg;
    /* Saved tuning's slab check, here because this is the first point the
     * real plan exists (it depends on the largest small-factor-base prime),
     * and against the plan the run executes with, so the two cannot
     * disagree. tune.sh records the plan's slab count from this line. */
    {
        const uint32_t nsl = plan.enabled ? plan.nslab : 1u;
        printf("tuned-plan: %u slab%s per q\n", nsl, nsl == 1 ? "" : "s");
        if (cfg->tuned_nslab > 0 && ((uint32_t)cfg->tuned_nslab > 1) != (nsl > 1)) {
            printf("tuned: note: the saved entry was tuned on a plan of %d"
                   " slab%s per q and this one has %u; a re-tune for this shape"
                   " may find other settings\n", cfg->tuned_nslab,
                   cfg->tuned_nslab == 1 ? "" : "s", nsl);
            runlog_note("tuned-plan", "tuned on %d slabs per q, this plan %u",
                        cfg->tuned_nslab, nsl);
        }
    }
    /* The A/B record path leaves no other trace: the stage label is the same on
     * both branches and the checkpoint job text does not carry the flag, so a
     * sweep log that mixes the two kernels would have no tell. Finding 78's
     * method note is what this is for -- an entire sweep was discarded there
     * over a harness mixup caught only by row ordering. */
    if (cfg->td_record_scalar)
        printf("  recording pass: SCALAR (one thread per candidate,"
               " --td-record-scalar) -- the pre-finding-77 path, for A/B only\n");

    const uint64_t whole_area = ((uint64_t)1 << cfg->logI) * (uint64_t)cfg->J;
    const int force_wide = (getenv("PIPE_TEST_WIDE_WALK") != NULL &&
                            atoi(getenv("PIPE_TEST_WIDE_WALK")) != 0);
    if (plan.enabled) {
        const uint32_t perf_jmax = slab_perf_jmax(cfg->logI, cfg->log_region,
                                                  cfg->J);
        const int compact_walk = (cfg->logI <= 30 &&
                                  whole_area <= (uint64_t)PL_COMPACT_END &&
                                  !force_wide);
        if (calib_rows)
            printf("  j-slabbing: %u slab%s, up to %u rows/slab"
                   " (measured on this card at startup; --no-slab-calib"
                   " keeps the built-in default)\n",
                   plan.nslab, plan.nslab == 1 ? "" : "s", plan.jmax);
        else if (!cfg->slab_j && perf_jmax != 0xffffffffu)
            printf("  j-slabbing: %u slab%s, up to %u rows/slab"
                   " (auto target %u bucket regions at --region %d;"
                   " safety bounds may reduce it further)\n",
                   plan.nslab, plan.nslab == 1 ? "" : "s", plan.jmax,
                   (unsigned)SLAB_PERF_REGIONS, cfg->log_region);
        else
            printf("  j-slabbing: %u slab%s, up to %u rows/slab"
                   " (<=2^31 local-position safety bound)\n",
                   plan.nslab, plan.nslab == 1 ? "" : "s", plan.jmax);
        /* The prints stay here and the dispatch goes through pipe_impl_any,
         * which recomputes this same rule. Asserted rather than assumed: the
         * two must not be able to drift, because a probe timed as the wrong
         * specialisation is a silently wrong calibration, not a crash. */
        if (compact_walk != pipe_impl_compact_walk(cfg)) {
            fprintf(stderr, "  pipeline: internal error -- the walk-state rule"
                    " disagrees with pipe_impl_any's copy of it\n");
            return -1;
        }
        if (compact_walk) {
            printf("  walk state: compact (8 B/ideal, 4 B cursor)\n");
            runlog_note("walk-state", "compact (8 B/ideal, 4 B cursor)");
        } else {
            const char *why = force_wide ? "PIPE_TEST_WIDE_WALK" : "I*J > 2^31";
            printf("  walk state: wide (24 B/ideal, 8 B cursor; %s)\n", why);
            runlog_note("walk-state", "wide (24 B/ideal, 8 B cursor; %s)", why);
        }
        return pipe_impl_any(&plan, fb1, fbs1, fb0, fbs0, qlist, nq, qgen,
                             POLY, cfg);
    }
    /* One-slab plans always satisfy I * J <= 2^31 (slab_area_jmax), so the
     * rule can only be overridden from OUTSIDE it -- PIPE_TEST_WIDE_WALK,
     * which pipe_impl_any honours on this path too. Ask that same function
     * rather than hardcoding compact here: a banner naming a specialisation
     * the run did not use mislabels the log, the runlog note and every gate
     * that greps either (the new wide-walk arm asserts on exactly these two
     * strings). The slabbed branch above cross-checks the rule; this one had
     * no check to drift from. */
    if (pipe_impl_compact_walk(cfg)) {
        printf("  walk state: compact (8 B/ideal)\n");
        runlog_note("walk-state", "compact (8 B/ideal)");
    } else {
        printf("  walk state: wide (24 B/ideal, 8 B cursor;"
               " PIPE_TEST_WIDE_WALK)\n");
        runlog_note("walk-state",
                    "wide (24 B/ideal, 8 B cursor; PIPE_TEST_WIDE_WALK)");
    }
    return pipe_impl_any(&plan, fb1, fbs1, fb0, fbs0, qlist, nq, qgen,
                         POLY, cfg);
}

#endif  /* CUDA_SIEVE_PIPELINE_CUH */
