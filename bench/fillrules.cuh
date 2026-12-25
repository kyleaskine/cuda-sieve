#ifndef CUDA_SIEVE_FILLRULES_CUH
#define CUDA_SIEVE_FILLRULES_CUH

/* ---- the L2-keyed fill rules, derived FROM A SLAB PLAN -----------------
 *
 * Ported from PR #13 `a63ed082` (MakerOfDopamine, 2026-12-11), which added
 * --fill-gate-coarse and --fill-passes and resolved both in bench_main from
 * `cfg.slab_j`. On this tree that would be WRONG, and silently so.
 *
 * WHY THIS IS ITS OWN FILE. Our tree has since taken row 83 (`8b06f79`,
 * Greg's `slabcal.cuh`), which PROBES several slab plans at startup and then
 * runs the one that timed best. `cfg.slab_j` at option-parse time is the
 * pre-calibration request -- usually 0, meaning auto -- so a rule resolved
 * there is resolved against a plan that may not be the plan the band runs.
 * Worse, each calibration probe would then run with fill rules computed for
 * a DIFFERENT geometry than the probe's own, so the calibration would rank
 * its rungs on the wrong configuration and could pick the wrong one.
 *
 * Both of a63ed08's rules are functions of the slab's region count and gate
 * size, i.e. of `jmax`, so they are recomputed here for whatever plan is in
 * hand. The same function is called from three places and must give the same
 * answer for the same plan:
 *
 *   1. bench_main, from the pre-calibration plan -- so --help, the banner and
 *      every path that never calibrates (--slab-j, --no-slab-calib, a saved
 *      tuning entry) behave exactly as upstream intends;
 *   2. slabcal_probe, per CANDIDATE plan -- so each rung is timed with the
 *      fill rules that rung would really run with;
 *   3. run_pipeline_impl, from the FINAL calibrated plan -- so the band runs
 *      the rules its own geometry asks for.
 *
 * The same ordering trap already applies to --fill-gate-shift's card default
 * (bench_main.cu, `g2_bytes`), which row 83 lists as open; it is folded in
 * here so all three move together.
 *
 * A user-supplied flag always wins: the `*_auto` fields say whether a value
 * was derived, and only derived values are recomputed.
 *
 * NOT CUDA. Host arithmetic only, so slabcal.cuh, pipeline.cuh and
 * bench_main.cu can all include it without a device dependency. */

#include <stdint.h>
#include <stddef.h>

typedef struct {
    int gate_coarse;    /* --fill-gate-coarse D; 0 = off */
    int passes;         /* --fill-passes P; 1 = one pass */
    int gate_shift;     /* --fill-gate-shift N */
    /* 1 = gate_shift is this card's default, for the banner. Reported rather
     * than inferred from "the value changed": the rule is idempotent, so a
     * card whose default equals the base default changes nothing and would
     * otherwise be reported as if no default applied. */
    int gate_shift_from_card;
} fill_rules_t;

/* Bytes in the fine gate for a slab of `jmax` rows at `gate_shift`.
 *
 * One gate bit per 2^gate_shift positions, 8 bits to the byte, so
 *   bytes = xmax / (8 * 2^gate_shift),  xmax = 2^logI * jmax.
 *
 * This is the formula a63ed08's own commit message uses ("at 2^29 positions
 * per slab and shift 3 the gate is 8 MB": 2^29 / 64 = 8 MiB). Note that
 * bench_main's long-standing `g2_bytes = (xmax_b + 31u) >> 5` is this same
 * quantity AT SHIFT 2 and nothing else -- the "2" in the name is the shift,
 * which is easy to misread as "bytes, roughly". */
static uint64_t fill_gate_bytes(int logI, uint32_t jmax, int gate_shift)
{
    const uint64_t xmax = ((uint64_t)1u << logI) * (uint64_t)jmax;
    return (xmax >> gate_shift) >> 3;
}

/* Open append lines held by one fill launch over `nregion` regions: fill
 * appends to one bucket per region, so one partly written 128-byte L2 line
 * stays open per region (a63ed08's measurement and constant: "A slab of
 * 32,768 regions keeps 4 MB of partly written lines open, all of a 3070's
 * L2"). 128 B/line is from that commit message and is NOT verified on this
 * tree; if it is ever measured and differs, this is the one place to change. */
#define FILL_APPEND_LINE_BYTES 128u

/* Derive the rules for one slab plan.
 *
 * `jmax`     rows in a slab of the plan in hand (plan.jmax, or the
 *            unslabbed J when no plan applies).
 * `l2`       device L2 bytes; 0 disables every rule (no card queried yet).
 * `slabbed`  whether the plan actually slabs: --fill-passes bands a SLABBED
 *            k_fill_atomic (and a one-slab --fill-merge walk), and the
 *            coarse gate only earns its fold when a gate exists at all.
 * `in`       the current resolved values plus their `*_auto` marks.
 *
 * Writes `out`; any value whose `*_auto` mark is 0 is copied through
 * unchanged, because the user asked for it by name. */
static void fill_rules_for_plan(int logI, int log_region, uint32_t jmax,
                                size_t l2, int slabbed, int pipeline,
                                int fill_gate,
                                int coarse_auto, int passes_auto,
                                int gate_shift_card, int gate_shift_base,
                                const fill_rules_t *in, fill_rules_t *out)
{
    *out = *in;
    if (!jmax) return;

    /* ---- --fill-gate-shift, the card default (pre-existing rule) --------
     * 2 at logI <= 16 on cards with >= 48 MB L2 when the slab's shift-2 gate
     * fits inside a third of L2. Unchanged in effect; only the plan it reads
     * is now the right one.
     *
     * IDEMPOTENT ON PURPOSE. This runs up to three times for one band, on
     * three different plans, so it must not depend on what a previous call
     * left behind: it either applies the card default or RESTORES the base
     * default, never "applies it again". Written as a one-way `if`, a plan
     * whose gate no longer fits would keep a shift granted to the plan before
     * it. gate_shift_card < 0 means no default applies (no card entry, or the
     * user or a saved entry set the shift by name), and then the incoming
     * value is already what was asked for and is left exactly alone. */
    out->gate_shift_from_card = 0;
    if (gate_shift_card >= 0 && pipeline && fill_gate) {
        const int fits = (l2 > 0 &&
                          fill_gate_bytes(logI, jmax, 2) * 3u <= (uint64_t)l2);
        out->gate_shift = fits ? gate_shift_card : gate_shift_base;
        out->gate_shift_from_card = fits;
    }

    /* ---- --fill-gate-coarse auto ---------------------------------------
     * Only when the slab's gate outgrows HALF of L2, where its random probes
     * miss to DRAM (a63ed08, RTX 3070 with 4 MB of L2: an 8 MB gate at 2^29
     * positions and shift 3; c183 -6.5%, c194 -11.9%), and then the least D
     * that brings the coarse gate inside a QUARTER. A 2 MB gate on that card
     * (c147) was better probed alone -- upstream measured +1-2% with any D --
     * which is why the trigger is L2/2 and not simply "it does not fit". */
    if (coarse_auto) {
        out->gate_coarse = 0;
        if (pipeline && fill_gate && l2 > 0) {
            const uint64_t gbytes = fill_gate_bytes(logI, jmax, out->gate_shift);
            const uint64_t lim = (uint64_t)l2 / 4u;
            if (lim && gbytes > 2u * lim) {
                int d = 1;
                while (d < 5 && (gbytes >> d) > lim) d++;
                out->gate_coarse = d;
            }
        }
    }

    /* ---- --fill-passes auto --------------------------------------------
     * Enough region bands that one band's append frontier takes at most half
     * of L2 (a63ed08: 2 passes at 32,768 regions on a 4 MB card, c194 -6.3%).
     * Capped at 4: each pass re-reads every entry's cursor, so the per-pass
     * overhead grows while the frontier saving does not.
     *
     * Only on a slabbed plan. An unslabbed k_fill_atomic has no walk
     * continuation to resume from, and the one-slab --fill-merge path gets
     * its own `walk_pass` buffer, which pipe_side_init only allocates when
     * this rule has already asked for passes -- so this must not depend on
     * anything decided after that allocation. */
    if (passes_auto) {
        out->passes = 1;
        if (pipeline && l2 > 0 && slabbed) {
            const uint64_t nreg = (((uint64_t)1u << logI) * (uint64_t)jmax) >> log_region;
            const uint64_t half = (uint64_t)l2 / 2u;
            if (half) {
                const uint64_t np = (nreg * FILL_APPEND_LINE_BYTES + half - 1u) / half;
                out->passes = np < 1u ? 1 : (np > 4u ? 4 : (int)np);
            }
        }
    }
}

#endif  /* CUDA_SIEVE_FILLRULES_CUH */
