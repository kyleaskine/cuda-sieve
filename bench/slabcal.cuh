/* slabcal.cuh -- ask the card what slab size it wants, at startup.
 *
 * Included from pipeline.cuh AFTER pipe_impl_any and BEFORE run_pipeline,
 * since it calls the former and is called by the latter.
 *
 * ---- why this exists -------------------------------------------------- *
 *
 * slab.h's auto policy is one constant, SLAB_PERF_REGIONS, for every GPU.
 * It was measured on an RTX 3090 and an RTX 5070, and its own comment already
 * records that an L40 wanted twice it and calls the question "a per-card
 * autotune candidate". A sweep of twelve cards (2026-12-12, c183 at logI 15,
 * 288 q, the ladder 1..64 slabs, every arm byte-identical at 13,438 relations
 * / sha 51d61b75) settled it: the policy resolves to ONE slab per q on every
 * card measured, and one slab is optimal on four of twelve.
 *
 *   card          L2      best    auto costs
 *   GTX 1080 Ti   2.75 MB  8 slabs   60.7%
 *   TITAN Xp      3 MB     4         46.9%
 *   Tesla T4      4 MB     4         44.6%
 *   Quadro RTX 6000 6 MB   2         16.6%
 *   RTX 2080 Ti   5.5 MB   4         14.9%
 *   V100 32GB     6 MB     4         12.9%
 *   RTX A5000     6 MB     2          4.7%
 *   A10           6 MB     2          3.2%
 *   RTX 3090      6 MB     1          0%
 *   A100-SXM4    40 MB     1          0%
 *   H200         60 MB     1          0.2%
 *   RTX 4090     72 MB     1          0%
 *
 * NO CONSTANT CAN SERVE THAT TABLE, in either direction. Pinning 4 slabs --
 * right for five of the twelve -- costs the A100 40%, the 4090 52% and the
 * 3090 14%. Pinning 1 is what shipped. The large-cache cards are punished by
 * over-slabbing as hard as the small-cache ones are by under-slabbing.
 *
 * NOR IS A COMPILED TABLE HONEST YET. Total L2 orders the penalty and
 * nothing else computable does: SM count inverts it (the 64-SM A5000 beats
 * the 80-SM V100 and the 72-SM RTX 6000), and L2 per SM is refuted outright
 * (the 3090 has the smallest share of any card in the table and the smallest
 * penalty). But the three 6 MB Ampere parts still want 2, 2 and 1 slabs with
 * no mechanism separating them, and twelve points with two confounded
 * parameters predicts nothing about a card nobody has run. A
 * tuned_card_defaults entry would be silently wrong for every GPU not in it,
 * which on a volunteer project is most of them.
 *
 * So ask the hardware. It costs a handful of special-q at startup, against a
 * work unit measured in hours, and it answers for the card in front of it.
 *
 * ---- what makes the search safe --------------------------------------- *
 *
 * EVERY ONE OF THE TWELVE CURVES IS UNIMODAL: monotone down to its optimum
 * and monotone up after it, no local minima anywhere, at every rung from 1 to
 * 64 slabs. A fixed three-point probe -- what the HIP and Metal ports do --
 * cannot reach 8 slabs from 1, which is where the 1080 Ti's 60.7% lives.
 *
 * UNIMODALITY ALONE IS NOT THE WHOLE PRECONDITION, and upstream's comment
 * (which this file otherwise follows) overstates it. A greedy walk that stops
 * at the first rung failing to beat the incumbent by SLABCAL_MIN_GAIN needs
 * MORE than unimodality: it needs every step from the top rung down to the
 * optimum to clear that margin. A curve can be perfectly unimodal, fall 1% at
 * its first step and 20% at its second, and this walk will stop at the first
 * and never see the second.
 *
 * work/port-r83/laddercheck.c proves both halves of that against this file's
 * own definitions. Over 3,367 synthetic unimodal shapes: where every
 * pre-optimum step clears the margin the walk reaches the optimum 1,458 times
 * out of 1,458 -- the guarantee holds exactly -- and the remaining 1,909,
 * which have a shallow step before a steeper one, ALL stop early, giving up
 * as much as 146% in the worst synthetic case.
 *
 * WHY IT IS STILL SOUND TO SHIP. Two reasons, and neither is "it cannot
 * happen":
 *   - On the twelve measured cards it does not happen. The narrowest real
 *     pre-optimum step in the sweep was the A10's first, 3.0-3.3%, above the
 *     2% margin; the 1080 Ti's was 21.8%. Every measured card is in the class
 *     where the guarantee holds, which is what the 6 card shapes in
 *     laddercheck assert.
 *   - The failure is a MISSED GAIN, never a regression. The walk keeps the
 *     best rung it actually reached, so the worst outcome is the built-in
 *     default -- exactly what shipped before calibration existed.
 *
 * If a volunteer's card ever turns out to want a plan this walk will not
 * reach, the fix is to separate the two jobs the margin is doing: keep
 * looking while a rung is not clearly WORSE (`ms < best * (1 + margin)`), and
 * adopt a new best only when it is clearly BETTER (`ms < best * (1 - margin)`).
 * That costs at most one extra rung on a card whose curve rises immediately
 * -- which is every large-L2 card, so it is not free -- and it is a
 * deliberate deviation from upstream, so it wants its own measurement rather
 * than being folded in here.
 *
 * It also bounds the cost of a wrong answer. Near the optimum the curve is
 * flat (the 2080 Ti's best two rungs differ by 1.6%, the RTX 6000's by 0.5%),
 * so a noise-induced one-rung miss costs a few percent; far from it the curve
 * is steep, so the rungs that matter announce themselves (the 1080 Ti's first
 * step down is 21.8%). The measured per-card noise floor in that sweep was
 * 0.2-1.0%, taken for free from `--slab-j auto` against `--slab-j 16384`,
 * which resolve to the same configuration.
 *
 * ---- and what it measures --------------------------------------------- *
 *
 * PER-Q WALL OF A PROBE BAND, with the cofactoriser off. Not the sieve stage:
 * trial division, resieve and classify run once per slab, so the cost of a
 * finer plan does not stop at the sieve, and the sieve figure also credits a
 * multi-slab probe with slab-under-TD overlap that a one-slab probe cannot
 * earn -- ranked on it, rungs near a tie lean toward more slabs. The usual
 * objection to wall, that it carries the cofactoriser, does not apply: the
 * probe runs without one. The 12-card sweep ranked rungs on wall, so this is
 * also the quantity the table above was validated on. (The first version of
 * this file ranked on the sieve and argued against wall; review caught it.)
 *
 * BEST OF TWO PER RUNG, because the first time anything runs it is slow for
 * reasons that have nothing to do with the plan: the GPU ramping out of idle
 * clocks, CUDA 12's lazy module loading (on first launch of each kernel, and
 * the unslabbed and slabbed paths are DIFFERENT instantiations, so both the
 * one-slab and the first multi-slab rung pay it), a cold L2, a cold
 * allocator. Measured on a T4, the one-slab base read 320.6 ms in one
 * process and 294.2 in the next -- a 9% spread on the rung every later one
 * is compared against. Inflating the base is the dangerous direction: it
 * makes the first step down look like a gain, and on a big-cache card the
 * first step down costs 27-32% (A100, RTX 4090). The second reading of each
 * rung is warm; the minimum is the honest one.
 *
 * Every rung is timed on the SAME special-q -- the run's real first one -- so
 * nothing about which q it is enters the comparison.
 *
 * KNOWN RESIDUAL BIAS, bounded: a real one-slab band keeps two special-q in
 * flight under --q-pipeline, and a one-q probe cannot, while a multi-slab
 * probe still overlaps its own slabs. So one slab is slightly handicapped
 * here. The sweep bounds what that can cost: the only card where the top two
 * rungs were within the 2% margin is the RTX 3090 (40.29 vs 40.66 ms/q), so
 * the worst case is a ~1% miss on a knife-edge card, against 3-61% won
 * elsewhere.
 */
#ifndef CUDA_SIEVE_SLABCAL_CUH
#define CUDA_SIEVE_SLABCAL_CUH

/* A step must beat the incumbent by this much to be taken.
 *
 * Twice the 0.2-1.0% run-to-run spread the sweep measured on 288-q bands, and
 * the tie goes to the incumbent on purpose: fewer slabs is less bucket memory
 * and one fewer walk of every bucketed entry's lattice state, so a dead heat
 * is not a draw. A one-q probe is noisier than a 288-q band, which is what
 * best-of-two is for (see "BEST OF TWO" above); the margin is not asked to
 * absorb a cold first reading. On the sweep's twelve cards the narrowest real
 * gain was the A10's first step, 3.0-3.3% of wall depending on the round, and
 * the RTX 3090's top two rungs (40.29 vs 40.66) are the one pair inside it. */
#define SLABCAL_MIN_GAIN 0.02

/* A ceiling on RUNGS, not on probes (each rung is probed SLABCAL_REPEATS
 * times): the walk stops itself at the first rung that does not pay, so this
 * only bounds a pathological curve. 8 reaches 128 slabs from one, well past
 * the 64 the sweep found monotonically awful.
 *
 * What a probe costs, measured on a T4 (the expensive case: four rungs, the
 * walk down to 4 slabs and the one beyond it): 1.4-1.5 s for four single
 * probes, ~0.37 s each, so ~3 s at best of two, against a work unit
 * measured in hours. */
#define SLABCAL_MAX_RUNGS 8
#define SLABCAL_REPEATS   2

/* Special-q per probe band. FOUR, NOT ONE, AND THIS IS A DEVIATION FROM
 * UPSTREAM -- measured on this tree, 2026-12-23, because at one q the probe
 * ranks the rungs BACKWARDS here.
 *
 * Upstream probes a single q and records the reason it is safe to:
 * "KNOWN RESIDUAL BIAS, bounded: a real one-slab band keeps two special-q in
 * flight under --q-pipeline, and a one-q probe cannot, while a multi-slab
 * probe still overlaps its own slabs. So one slab is slightly handicapped
 * here... the worst case is a ~1% miss on a knife-edge card."
 *
 * On THIS tree it is not ~1%, it is the whole answer. c183 at logI 15 on an
 * RTX 5070 (48 MB L2), 1 slab against 2, every arm byte-identical, three
 * interleaved rounds per point behind the quiet-card guard of
 * work/port-r83/quietab.py:
 *
 *     nq      1 slab    2 slabs    ranking
 *      1      37.19      36.45     2 slabs by 2.0%   <- what a 1-q probe sees
 *      2      31.31      34.51     1 slab by 10.2%
 *      4      25.32      28.74     1 slab by 13.5%
 *      8      23.66      26.70     1 slab by 12.8%
 *     16      22.90      25.90     1 slab by 13.1%
 *
 * The ranking INVERTS between 1 q and 2 q, and a one-q probe lands on the
 * wrong side of it. On a real 48-q band 1 slab wins by 14.9% (22.38 against
 * 25.71 ms/q, 6 of 6 interleaved rounds, 2,267 relations in every arm), so
 * the plan a one-q probe prefers is the plan that costs ~15%.
 *
 * Why it bites here and not upstream: cross-q overlap is a much larger share
 * of this tree's wall after rows 60, 61, 62 and 74, so the overlap a one-slab
 * arm is denied by a one-q probe is worth far more than it was in the sweep
 * that set this policy. The bias was never wrong upstream -- it was measured
 * on a tree where it was small.
 *
 * WHY FOUR AND NOT TWO. Two is the first rung that ranks correctly here, so
 * two would do on this card and four is one rung of deliberate margin. The
 * margin is bought because this rung is demonstrably fragile: an earlier,
 * CONTAMINATED reading of the same table (a GPU LA job cycling on the card)
 * put the inversion between 2 q and 4 q and had nq=2 ranking BACKWARDS by
 * 1.3%, where the quiet-card reading has it ranking correctly by 10.2%. A
 * constant pinned to the first correct rung on one card, measured once, is
 * pinned to the noisiest point of the curve. Four costs ~1.5 s more of
 * startup against a work unit of hours.
 *
 * Note also what nq=1 says: 2.0% is EXACTLY SLABCAL_MIN_GAIN. Upstream's
 * one-q probe on this card therefore sits precisely on its own accept
 * threshold, which is why the pre-deviation code was observed picking two
 * different plans on consecutive runs. It is not merely biased here, it is
 * biased to within rounding of the margin that decides the step.
 *
 * It is NOT a tuned constant: it is the smallest q count measured to rank
 * correctly, plus one rung, and a card whose crossover sits higher would
 * need more. */
/* Overridable so the q count can be swept without editing this file:
 *   make bench DEFS=-DSLABCAL_PROBE_Q=16u
 * Such a build is a PRICING BUILD and refuses --relations, so a sweep measures
 * calibration's CHOICE and leaves relation identity to the production binary. */
#ifndef SLABCAL_PROBE_Q
#define SLABCAL_PROBE_Q   4u
#endif

/* A rung whose PLAN was refused, distinct from every PIPE_RC_. The live codes
 * are 0, -1, 2, 3 and 5; -1000 is far outside that and outside -2, which is
 * PIPE_RC_NOVRAM in Greg's tree and would collide if his VRAM chooser is ever
 * ported. Without it a refused plan returns -1 with rc left at PIPE_RC_OK and
 * is reported as "it reported no special-q", pointing the operator at the
 * band when nothing ever ran. */
#define SLABCAL_RC_NOPLAN (-1000)

/* The next rung down the ladder from `jmax`, quantised, or 0 when the ladder
 * has ended.
 *
 * A PURE FUNCTION ON PURPOSE: it is the only part of the walk that does not
 * need a GPU, and the whole walk's termination rests on it. work/port-r83/
 * laddercheck.c compiles THIS DEFINITION (extracted from this file, not
 * retyped) and proves over every (jmax, quantum) pair that the ladder is
 * strictly decreasing, stays on the quantum, and terminates.
 *
 * Halving a row count already at the quantum floors to zero, and
 * slab_make_plan would refuse it in any case, so returning 0 is how the
 * ladder ends rather than a failure. The `>= jmax` test is not redundant with
 * `!next`: it is what makes "strictly decreasing" true for every input rather
 * than for the ones that happen to divide, and without it a quantum larger
 * than jmax would hand back jmax itself and the walk would reprobe the same
 * rung until SLABCAL_MAX_RUNGS stopped it. */
static uint32_t slabcal_next_rung(uint32_t jmax, uint32_t quantum)
{
    uint32_t next;
    if (!quantum) return 0u;
    next = jmax / 2u;
    next -= next % quantum;
    if (!next || next >= jmax) return 0u;
    return next;
}

/* One throwaway band of one special-q at `rows` rows/slab. Returns its wall
 * clock per q in ms, or -1 if that rung could not be planned or did not
 * finish.
 * `*jmax_out` is the plan that ACTUALLY ran, which near a clamp is not
 * `rows`; it is what must be reported and, if it wins, reused. */
static double slabcal_probe(const fb_t *fb1, const fb_t *fbs1,
                            const fb_t *fb0, const fb_t *fbs0,
                            const qsel_t *qlist, const poly_t *POLY,
                            const bench_cfg_t *cfg, uint32_t pmax,
                            uint32_t rows, uint32_t nqprobe,
                            uint32_t *jmax_out, int *rc_out)
{
    slab_plan_t cplan;
    bench_cfg_t ccfg = *cfg;
    int rc;

    *rc_out = PIPE_RC_OK;
    if (!rows || slab_make_plan(cfg->logI, cfg->log_region, cfg->J, pmax,
                                rows, &cplan)) {
        /* Say which failure this is: no GPU work ran, so "no special-q" would
         * send the reader looking at the band instead of the plan. */
        *rc_out = SLABCAL_RC_NOPLAN;
        return -1.0;
    }
    *jmax_out = cplan.jmax;

    /* A probe must not be able to write. Every output path is cleared rather
     * than relied upon to stay shut: with no --relations there is no .part
     * and so no checkpoint, which is the one that would otherwise let a
     * discarded q into a resumable file. --cofgate and --qlist are read-only
     * and stay.
     *
     * cofactor OFF is not merely an output question. Inline ECM/rho runs
     * whether or not a relation path is set, it does not depend on the slab
     * plan, and it is the single most expensive thing in a band -- paying for
     * it once per rung would multiply the calibration's cost for a number
     * nothing here reads.
     *
     * nq_max nqprobe bounds the band, and the generator built below supplies
     * the q past qlist[0], so the probe is exactly nqprobe special-q and then
     * stops. See SLABCAL_PROBE_Q for why it is not 1: at one q this probe
     * ranks the rungs backwards on this tree. */
    ccfg.relations = NULL; ccfg.candidates = NULL; ccfg.emit = NULL;
    ccfg.emit_cof  = NULL; ccfg.dump       = NULL; ccfg.survbits = NULL;
    ccfg.other_bits = NULL;
    ccfg.stopfile  = NULL; ccfg.logpath    = NULL;
    ccfg.cofactor  = 0;    ccfg.cof_async = 0; ccfg.td_verify = 0;
    ccfg.target_rels = 0;  ccfg.nq_max     = nqprobe;
    ccfg.resume    = 0;    ccfg.restart    = 0;
    /* No inst/instances to clear: --instances is not in this tree. */
    ccfg.slab_j    = cplan.jmax;
    ccfg.calib_pass = 1;

    /* THE FILL RULES FOR THIS RUNG, NOT FOR THE DEFAULT PLAN.
     *
     * --fill-gate-coarse, --fill-passes and --fill-gate-shift's card default
     * are all functions of the slab's region count and gate size, i.e. of
     * jmax. Probing rung A with rung B's fill rules does not merely add
     * noise -- it times a configuration that will never run, and since the
     * rules change WHICH KERNEL SHAPE the fill takes, a rung can be ranked
     * on a fill it would not use. That is how a calibration picks the wrong
     * plan and reports a confident percentage for it.
     *
     * This is the probe half of the fix; run_pipeline does the same from the
     * final plan once a rung has won. A flag the user named is untouched. */
    {
        fill_rules_t in, out;
        in.gate_coarse = cfg->fill_gate_coarse;
        in.passes      = cfg->fill_passes;
        in.gate_shift  = cfg->fill_gate_shift;
        in.gate_shift_from_card = cfg->fill_gate_shift_default;
        fill_rules_for_plan(cfg->logI, cfg->log_region, cplan.jmax,
                            cfg->l2_bytes, cplan.enabled, cfg->pipeline,
                            cfg->fill_gate, cfg->fill_gate_coarse_auto,
                            cfg->fill_passes_auto, cfg->fill_gate_shift_card,
                            FILL_GATE_SHIFT_DEFAULT, &in, &out);
        ccfg.fill_gate_coarse = out.gate_coarse;
        ccfg.fill_passes      = out.passes;
        ccfg.fill_gate_shift  = out.gate_shift;
        ccfg.fill_gate_shift_default = out.gate_shift_from_card;
    }

    /* Dispatched through pipe_impl_any exactly as the real band is, NOT
     * forced to <true>: near a clamp a rung can resolve to an unslabbed plan,
     * and the run that used it would take the <false> specialisation. Timing
     * it as <true> would charge it slab overhead the real run never pays and
     * bias the rung it is being compared against. */
    /* bench_stdout_silence(), this tree's existing helper -- the same dup/
     * dup2 to the null device that upstream added as bench_stdout_mute(),
     * already here for the --auto probe and sharing its bench_stdout_restore.
     *
     * stdout muted as well as the log: a probe prints a band's whole setup --
     * bucket sizing, grids, the q-pipeline decision -- at a plan the real band
     * will not run, and scripts read that output with grep. tune.sh decides
     * whether --slab-fill-ahead can run from "--q-pipeline: each slab's
     * sieve...", which any multi-slab probe prints even on a job whose real
     * plan is one slab. stderr stays: see slabcal_why below. */
    {
        const int muted = bench_stdout_silence();
        /* PROCESS-WIDE STATE THE PROBE MUST GIVE BACK. Muting output is not
         * enough: a probe that consumes a once-only budget spends it for the
         * real band, which then runs with that warning permanently unavailable
         * -- and under BOINC stderr is the only channel home.
         *
         *   norm_verbose      run_pipeline_impl clears it after the first
         *                     completed q and never restores it, so without
         *                     this the FIRST probe prints the norm setup into
         *                     /dev/null and the real band prints none at all.
         *                     Measured: the band's two "norm setup" blocks
         *                     vanish on a calibrated run. bench_main does the
         *                     same save/restore around --auto probes.
         *   g_warned_*        "warn once" budgets (8 bucket overflows, 4
         *                     truncated factor lists) charged where the
         *                     counter is incremented INSIDE the runlog_warn
         *                     argument, i.e. before runlog_quiet drops the
         *                     message. 17 probe bands over the same q exhaust
         *                     them, and the real band's first real overflow
         *                     then goes unreported.
         *
         * poly.c's nclamp_reported is deliberately NOT reset here: it guards a
         * printf that its own comment keeps ungated on norm_verbose, and a
         * flushed-to-zero norm is a property of the POLYNOMIAL, not of the
         * plan, so reporting it once per process is correct. */
        const int saved_nv = norm_verbose;
        const int saved_ovf = g_warned_bucket_ovf;
        const int saved_trunc = g_warned_td_trunc;
        runlog_quiet(1);
        bench_boinc_progress_suspend(1);
        /* A PRIVATE GENERATOR, not the run's.
         *
         * In a --qrange run the caller holds ONE qsel and a generator that
         * supplies the rest, so `qlist` alone cannot furnish nqprobe q and
         * upstream's NULL generator silently pins every probe to one q --
         * which is the configuration that ranks backwards here. Passing the
         * run's own generator instead would consume the special-q the real
         * band is about to sieve, which is why upstream passes NULL.
         *
         * So the probe builds its own, starting just above qlist[0], and
         * frees it. Every rung gets the SAME q set (the generator is
         * deterministic from its qmin), the real generator is untouched, and
         * a probe still cannot advance the run's q stream. If it cannot be
         * created the probe falls back to the single q it was given rather
         * than failing calibration. */
        /* qmax 0 (OPEN), not cfg->qmax, and that is not laziness: on a
         * closed single-q range (--qrange Q:Q) cfg->qmax == qlist[0].q, so
         * qmin = q+1 > qmax and sqgen_create refuses with "q range must lie
         * in [2, 2^32)" on stderr -- once per probe -- and hands back NULL,
         * dropping the probe to the one-q configuration this file exists to
         * avoid. The count is already bounded by nqprobe - 1, so an open
         * upper end cannot run away; and probing a few q above the band's
         * last is harmless, since a probe's relations are discarded. */
        sqgen_t *pg = nqprobe > 1u
            ? sqgen_create(POLY, cfg->sq_side, qlist[0].q + 1u, 0,
                           nqprobe - 1u)
            : NULL;
        if (nqprobe > 1u && !pg) ccfg.nq_max = 1u;
        rc = pipe_impl_any(&cplan, fb1, fbs1, fb0, fbs0, qlist,
                           1u, pg, POLY, &ccfg);
        if (pg) sqgen_free(pg);
        bench_boinc_progress_suspend(0);
        runlog_quiet(0);
        g_warned_td_trunc = saved_trunc;
        g_warned_bucket_ovf = saved_ovf;
        norm_verbose = saved_nv;
        bench_stdout_restore(muted);
    }

    *rc_out = rc;
    if (rc != PIPE_RC_OK || g_pipe_band_wall_ms < 0.0) return -1.0;
    return g_pipe_band_wall_ms;
}

/* Why a probe did not finish, for the one line the calibrator prints. The
 * probe ran with the run log quiet, so this line is the only record a BOINC
 * project gets of a fault inside one: it names the band's own outcome and,
 * where the runtime holds one, the CUDA error, so a probe that hit a device
 * fault does not read like a curve that turned. */
static const char *slabcal_why(int rc, char *buf, size_t n)
{
    /* GET, not PEEK: peeking leaves a non-sticky error latched, and the next
     * cudaGetLastError() in the REAL band would then return the probe's error
     * and blame a kernel that was fine. The value is being consumed for this
     * report anyway. */
    const cudaError_t e = cudaGetLastError();
    /* No PIPE_RC_NOVRAM branch: that code is defined by the free-VRAM slab
     * chooser, which this tree does not carry (see slabcal_rows). An
     * allocation failure arrives here as PIPE_RC_FAIL with the CUDA error
     * still latched, which the `e` test below names exactly. */
    const char *what =
        rc == PIPE_RC_STOPPED     ? "stopped by a signal or stop file" :
        rc == PIPE_RC_DEGRADED    ? "it skipped slabs or lost records past the degrade limit" :
        rc == PIPE_RC_UNSUPPORTED ? "the build is too narrow for this q" :
        rc == SLABCAL_RC_NOPLAN   ? "no slab plan exists at that size" :
        rc == PIPE_RC_OK          ? "it reported no special-q" :
                                    "it failed";
    if (e != cudaSuccess)
        snprintf(buf, n, "%s; CUDA: %s", what, cudaGetErrorString(e));
    else
        snprintf(buf, n, "%s", what);
    return buf;
}

/* Walk the slab ladder downward from the auto plan and return the rows/slab
 * to force, or 0 to keep auto. `auto_plan` is the plan slab.h just built.
 *
 * DOWNWARD ONLY, and that is a boundary rather than a shortcut. The auto
 * plan's jmax is the performance policy's memory intent; above it, bucket
 * memory is a free-VRAM question and --slab-vram is the mechanism that owns
 * it (vram_model.h). A probe also allocates less than the real band will --
 * it runs with the cofactoriser off -- so a rung that fitted here and not
 * there would be the worst possible way to learn the difference. On all
 * twelve cards of the sweep auto resolved to one slab, the top of the
 * ladder, so there was nowhere above it to go in any case. */
static uint32_t slabcal_rows(const fb_t *fb1, const fb_t *fbs1,
                             const fb_t *fb0, const fb_t *fbs0,
                             const qsel_t *qlist, uint32_t nq, int have_qgen,
                             const poly_t *POLY, const bench_cfg_t *cfg,
                             uint32_t pmax, const slab_plan_t *auto_plan)
{
    const uint32_t quantum = slab_row_quantum(cfg->logI);
    /* How many q a probe gets.
     *
     * NOT bounded by `nq`, and that distinction is the whole fix: in a
     * --qrange run `nq` is ONE -- the caller holds a single qsel and a
     * generator supplies the rest -- so clamping to it pins every probe to
     * one q, which is the configuration measured to rank the rungs backwards
     * (see SLABCAL_PROBE_Q). The probe builds its own generator, so the qlist
     * length is not a limit on it.
     *
     * What DOES bound it:
     *   - the band's own q budget, --nq: probing more q than the run will
     *     sieve is absurd, and on a 2-q run a 4-q probe would dominate it;
     *   - the qlist, but only with NO generator (an explicit --qlist), where
     *     synthesising extra q would sieve ones the run never will. */
    const uint32_t nq_budget = cfg->nq_max ? cfg->nq_max : SLABCAL_PROBE_Q;
    const uint32_t nq_avail  = have_qgen ? SLABCAL_PROBE_Q : nq;
    uint32_t nqprobe = SLABCAL_PROBE_Q;
    if (nq_budget < nqprobe) nqprobe = nq_budget;
    if (nq_avail  < nqprobe) nqprobe = nq_avail;
    if (!nqprobe) nqprobe = 1u;
    const double t_start = host_ms();
    double best_ms = -1.0, base_ms = -1.0;
    uint32_t best_rows = 0, cur = 0;
    int nprobe = 0, rc = PIPE_RC_OK;

    if (!cfg->slab_calib || cfg->slab_j || !quantum || !nq || !qlist)
        return 0;
    /* NOT INSIDE AN --auto PROBE. cfg->probe_stats is this tree's marker for
     * a parameter-search probe band (pipeline.cuh uses it for exactly this
     * kind of suppression), and bench_main's pcfg = *base_cfg carries
     * slab_calib = 1 straight into both probe run_pipeline calls. Left
     * unguarded, every probe point pays a whole ladder -- measured at +1.6 s
     * on a 5.4 s auto calibration with the geometry PINNED, and it scales
     * with the probe count once the geometry search is doing its job -- and
     * worse, each probe would then be timed on a plan calibration chose for
     * it, so the search compares shapes measured under different plans. The
     * final band of an --auto run still calibrates: it has no probe_stats. */
    if (cfg->probe_stats)
        return 0;
    /* A probe that cannot get at least two q is the one-q configuration this
     * file exists to avoid (see SLABCAL_PROBE_Q: at one q the rungs rank
     * BACKWARDS on this tree, and the gap is 2.0% against a MIN_GAIN of
     * 2%). Measuring in it would be worse than not measuring: better to keep
     * the derived default than to force a plan chosen from a ranking known
     * to invert. Reached by --nq 1, by --q/--rho (no generator, so nq_avail
     * is 1), and by a one-entry --qlist. */
    if (nqprobe < 2u)
        return 0;
    /* NO --slab-vram GUARD HERE, and that is deliberate rather than an
     * omission. Upstream also has a free-VRAM slab chooser and refuses to run
     * both mechanisms on one number. That chooser is NOT in this tree: it
     * ships OFF upstream (it cost 37% of wall on a V100 and 56% on an A10
     * against the gain on the RTX 4090 it was built on), so it was skipped
     * rather than ported. If it is ever brought over, the guard comes with
     * it -- two mechanisms moving the slab target is how the HIP fork's
     * calibration came to be overridden on every calibrated run. */
    /* DOES run under an applied saved-tuning entry. tune.sh calibrates once
     * and pins every arm it times to that plan (it reads the slab-calib line
     * printed below), so an entry's knobs were timed on the plan calibration
     * picks -- and production calibrating again is what lands it back there.
     * Declining here would do the opposite: run the knobs on the built-in
     * plan they were never timed on, and lose the calibration's gain on
     * exactly the cards someone cared enough to tune. If the two runs land in
     * different slab classes, run_pipeline's tuned-plan note says so. */

    /* DELIBERATELY NOT gated on the performance trigger having fired.
     *
     * The HIP and Metal ports skip calibration when slab_perf_jmax() reports
     * that the geometry sits inside the hysteresis band and should not be
     * split for performance alone. That gate would have skipped EVERY CARD IN
     * THE TABLE ABOVE: at logI 15 with J 16384 and --region 14 the area is
     * exactly one target, under the two-target split trigger, which is
     * precisely why auto returns one slab -- and one slab is the answer that
     * costs the 1080 Ti 60.7%. The case the gate excludes is the case worth
     * measuring. */

    cur = auto_plan->jmax;

    /* ---- ONE DISCARDED WARM-UP BAND, before any rung is timed -----------
     *
     * Best-of-SLABCAL_REPEATS does not cover this, and the gap was predicted
     * before it was seen. laddercheck.c models the cold start two ways: spent
     * on the first probe (what upstream measured -- best-of-two rejects it,
     * asserted) and decaying gradually across the whole calibration (not
     * measured by anyone -- best-of-two does NOT reject it, reported). Under
     * the second model the BASE rung is read cold in both of its repeats
     * while every later rung is read warm, so the base is inflated, the first
     * step down looks like a gain, and the walk takes a plan that is worse.
     *
     * THE CARD HAS NOW BEEN ASKED, AND THE MODEL IS NOT WHAT IT SHOWED.
     * An earlier batch of 23 calibration runs on an RTX 5070 had 2 step down
     * to 8192 rows/slab claiming 16.1% and 21.2%, both visibly slower
     * overall, and that looked like this cold start. It was not: a GPU
     * linear-algebra benchmark had been cycling on the same card in 60 s
     * bursts with 20 s waits throughout those measurements, and a point
     * sample of nvidia-smi cannot see a job that cycles. Re-run behind a
     * guard that demands 30 s of CONTINUOUS quiet (work/port-r83/quietab.py),
     * calibration kept the correct default 48 times out of 48, in two
     * independent batches of 24, with no run discarded for contention. The
     * mis-picks did not reproduce. They were CONTENTION, not a cold start --
     * consistent with the card's SM clock never falling below 2587 MHz while
     * idle, and with host load being innocent (6 of 6 correct under eight
     * busy host threads).
     *
     * So this warm-up band is NOT load-bearing, and is deliberately kept on
     * narrow grounds that do not depend on the model: it is one probe, and
     * moving the lazy module load of BOTH pipeline instantiations and the
     * first allocations out of the measurement is right whatever the ramp
     * does. Its result is ignored -- not even used as the base. If startup
     * cost ever has to be cut, THIS is the first thing to delete: nothing
     * measured on this card justifies it, and laddercheck.c's Model B, which
     * predicted the gap, remains reported rather than asserted precisely
     * because no card has ever shown it. */
    {
        uint32_t wjmax = 0; int wrc = PIPE_RC_OK;
        const double w = slabcal_probe(fb1, fbs1, fb0, fbs0, qlist, POLY, cfg,
                                       pmax, cur, nqprobe, &wjmax, &wrc);
        nprobe++;
        /* A warm-up that cannot run is not a reason to stop: the ladder's own
         * first rung will fail the same way and report it properly. */
        (void)w;
    }

    printf("\n  slab calibration: walking down from %u rows/slab against"
           " %u special-q from q=%llu (wall ms/q, best of %d)\n",
           cur, nqprobe, (unsigned long long)qlist[0].q, SLABCAL_REPEATS);

    for (int rung = 0; rung < SLABCAL_MAX_RUNGS; rung++) {
        uint32_t jmax = 0;
        double ms = -1.0;

        /* Best of SLABCAL_REPEATS: see "BEST OF TWO" above. A failure on any
         * repeat makes the rung unusable -- a plan that faults one time in
         * two is not one to run a work unit on. */
        for (int k = 0; k < SLABCAL_REPEATS; k++) {
            const double t = slabcal_probe(fb1, fbs1, fb0, fbs0, qlist, POLY,
                                           cfg, pmax, cur, nqprobe, &jmax, &rc);
            nprobe++;
            if (t < 0.0) { ms = -1.0; break; }
            if (ms < 0.0 || t < ms) ms = t;
        }
        if (ms < 0.0) {
            /* A rung that cannot be planned or does not finish is a stop, not
             * a failure of the run: the real band has not started and keeps
             * whatever was best so far, or auto. Named, with its reason,
             * because a silent stop here reads exactly like a curve that
             * turned. To stderr, which a BOINC project gets back. */
            char why[256];
            fprintf(stderr, "    %6u rows/slab: not usable (%s); slab"
                    " calibration stops here\n", cur,
                    slabcal_why(rc, why, sizeof why));
            break;
        }
        {
            const uint32_t nsl = ((uint32_t)cfg->J + jmax - 1u) / jmax;
            if (best_ms < 0.0) {
                base_ms = best_ms = ms;
                best_rows = jmax;
                printf("    %6u rows/slab, %2u slab%s: %8.2f  (the built-in"
                       " default)\n", jmax, nsl, nsl == 1 ? " " : "s", ms);
            } else {
                const double d = 100.0 * (ms - best_ms) / best_ms;
                const int better = ms < best_ms * (1.0 - SLABCAL_MIN_GAIN);
                printf("    %6u rows/slab, %2u slab%s: %8.2f  %+6.1f%%%s\n",
                       jmax, nsl, nsl == 1 ? " " : "s", ms, d,
                       better ? "" : "   <- no gain; stopping");
                if (!better) break;
                best_ms = ms; best_rows = jmax;
            }
        }
        /* The next rung down. See slabcal_next_rung: the ladder ends itself. */
        {
            const uint32_t next = slabcal_next_rung(jmax, quantum);
            if (!next) break;
            cur = next;
        }
    }

    if (best_rows == 0 || best_rows == auto_plan->jmax || base_ms <= 0.0) {
        printf("  slab calibration: keeping the built-in default, %u"
               " rows/slab (%.1f s, %d probe%s)\n", auto_plan->jmax,
               (host_ms() - t_start) / 1000.0, nprobe,
               nprobe == 1 ? "" : "s");
        runlog_note("slab-calib", "default %u rows/slab kept, %d probes",
                    auto_plan->jmax, nprobe);
        /* For tune.sh, which pins every arm it times to this plan with
         * --slab-j: one fixed format, printed whatever the outcome. */
        printf("slab-calib: %u rows/slab\n", auto_plan->jmax);
        return 0;
    }
    {
        const uint32_t nsl = ((uint32_t)cfg->J + best_rows - 1u) / best_rows;
        printf("  slab calibration: %u rows/slab, %u slab%s -- %.1f%%"
               " faster than the built-in default (%.1f s, %d probes)\n",
               best_rows, nsl, nsl == 1 ? "" : "s",
               100.0 * (base_ms - best_ms) / base_ms,
               (host_ms() - t_start) / 1000.0, nprobe);
        runlog_note("slab-calib", "%u rows/slab (%u slabs), %.2f ms/q"
                    " against %.2f at the default %u, %d probes",
                    best_rows, nsl, best_ms, base_ms, auto_plan->jmax, nprobe);
        printf("slab-calib: %u rows/slab\n", best_rows);
    }
    return best_rows;
}

#endif  /* CUDA_SIEVE_SLABCAL_CUH */
