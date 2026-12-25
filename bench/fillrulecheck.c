/* fillrulecheck -- host gate for the L2 fill rules in fillrules.cuh.
 *
 * WHY A HOST GATE. --fill-gate-coarse and --fill-passes both switch themselves
 * OFF on a card with 16 MB or more of L2, so on the 48 MB RTX 5070 this tree
 * is developed on the auto path can never be exercised at all: every local run
 * takes the "off" branch. fillcheck.sh can force the flags and prove the
 * KERNELS are output-identical, but it cannot test the RULE that decides when
 * to set them -- which is the part that has to be right on hardware we do not
 * have.
 *
 * The rule is pure host arithmetic, so it is tested here against the numbers
 * PR #13's own commit message states for the card it was measured on (an RTX
 * 3070 with 4 MB of L2), plus the two cards we have measured on.
 *
 * Build and run:  make fillrulecheck && ./fillrulecheck
 * (also run by `make check`)
 */

#include <stdio.h>
#include <string.h>

/* The header is .cuh by name but contains no CUDA; this is the point of
 * keeping it that way, so the rule can be tested without a device. */
#include "fillrules.cuh"

#define MB (1024u * 1024u)

static int fails = 0;
static int checks = 0;

static void expect(const char *what, long got, long want)
{
    checks++;
    if (got == want) {
        printf("  ok   %-56s %ld\n", what, got);
    } else {
        printf("  FAIL %-56s got %ld, want %ld\n", what, got, want);
        fails++;
    }
}

/* One call with everything auto. logI/log_region/jmax describe the plan. */
static fill_rules_t rules(int logI, int log_region, unsigned jmax, size_t l2,
                          int slabbed, int gate_shift)
{
    fill_rules_t in, out;
    in.gate_coarse = -1;           /* auto */
    in.passes      = 0;            /* auto */
    in.gate_shift  = gate_shift;
    in.gate_shift_from_card = 0;
    fill_rules_for_plan(logI, log_region, jmax, l2, slabbed,
                        1 /* pipeline */, 1 /* fill_gate */,
                        1 /* coarse auto */, 1 /* passes auto */,
                        -1 /* no card default for the shift */, 3,
                        &in, &out);
    return out;
}

/* The checks live in their own function so that main's count assertion sits
 * OUTSIDE them. With the assertion at the end of the same function, an early
 * `return` -- the very thing a bisect adds -- skips the assertion too, and the
 * gate still exits 0 having run three checks. Tested by mutation: an early
 * return after block 1 is now caught. */
static void run_all(void)
{
    printf("fillrulecheck: the L2 fill rules, against PR #13's own numbers\n");

    /* ---- 1. The RTX 3070, 4 MB L2: the card a63ed08 was measured on ----
     * Its commit message states both results outright:
     *   "A slab of 32,768 regions keeps 4 MB of partly written lines open,
     *    all of a 3070's L2 ... Automatic: the least P with 128 B x regions
     *    / P <= L2/2, at most 4"            -> 2 passes at 32,768 regions
     *   "At 2^29 positions per slab and shift 3 the gate is 8 MB"
     *    with the coarse gate wanted inside L2/4 = 1 MB   -> D = 3
     * 2^29 positions at logI 16 is jmax 8192; 32,768 regions at log_region
     * 14 is the same slab. So ONE plan produces both of the commit's numbers,
     * which is a strong check that the port reads the rule the same way. */
    {
        const fill_rules_t r = rules(16, 14, 8192, 4u * MB, 1, 3);
        printf(" RTX 3070, 4 MB L2, logI 16, 8192 rows/slab (2^29 positions,"
               " 32768 regions):\n");
        expect("--fill-passes (commit says 2)", r.passes, 2);
        expect("--fill-gate-coarse (gate 8 MB, coarse <= 1 MB)", r.gate_coarse, 3);
        expect("the gate really is 8 MB", (long)fill_gate_bytes(16, 8192, 3), 8L * MB);
    }

    /* ---- 2. "switch themselves off on cards with 16 MB or more" ----
     * The commit's own stated safety property, and the reason this port is a
     * no-op on the development card. Checked at the boundary and above it.
     *
     * BUT THE CLAIM AS WORDED IS FALSE, and the last three checks say so. The
     * trigger is the GATE'S SIZE AGAINST L2, not L2 alone, so it is the
     * default region target that makes a big-L2 card exempt, not the card. At
     * the area-bound jmax the same 48 MB card does reach the auto path:
     *   logI 16, jmax 32768, shift 3 -> gate = 2^16 * 32768 / 64 = 32 MB
     *   32 MB > L2/2 = 24 MB, so the coarse gate fires; the least D with
     *   coarse <= L2/4 = 12 MB is 2 (D=1 would be 16 MB).
     * Worth pinning: a local `--region 16` run can therefore auto-enable the
     * coarse gate, which the Makefile comment used to assert was impossible. */
    {
        const fill_rules_t a = rules(16, 14, 8192, 16u * MB, 1, 3);
        const fill_rules_t b = rules(16, 14, 8192, 48u * MB, 1, 3);
        printf(" the >= 16 MB L2 switch-off (the commit's own claim):\n");
        expect("16 MB L2: passes", a.passes, 1);
        expect("16 MB L2: coarse", a.gate_coarse, 0);
        expect("48 MB L2 (this RTX 5070): passes", b.passes, 1);
        expect("48 MB L2 (this RTX 5070): coarse", b.gate_coarse, 0);

        /* ...and the counter-case that makes the claim a statement about the
         * REGION TARGET rather than about the card. Same 48 MB L2, jmax at
         * the area bound: the gate is 32 MB, over L2/2, and the rule fires. */
        const fill_rules_t c = rules(16, 16, 32768, 48u * MB, 0, 3);
        printf(" the same card at the area-bound jmax (--region 16):\n");
        expect("48 MB L2, jmax 32768: the gate is 32 MB",
               (long)fill_gate_bytes(16, 32768, 3), 32L * MB);
        expect("48 MB L2, jmax 32768: coarse FIRES (not off)", c.gate_coarse, 2);
        expect("...and unslabbed, so still no banding", c.passes, 1);
    }

    /* ---- 3. The rented RTX 3060, 2 MB L2: where we measured -20.4% ----
     * Both geometries the sweep ran, at the 4096 rows/slab that row 83's
     * calibration picks on that card. These are the values the port must
     * produce for the deciding A/B to mean anything. */
    {
        const fill_rules_t i16 = rules(16, 14, 4096, 2u * MB, 1, 3);
        const fill_rules_t i15 = rules(15, 14, 4096, 2u * MB, 1, 3);
        printf(" RTX 3060, 2 MB L2, calibration's 4096 rows/slab:\n");
        expect("logI 16: passes (16384 regions = 2 MB frontier)", i16.passes, 2);
        expect("logI 16: coarse (gate 4 MB, coarse <= 512 KB)", i16.gate_coarse, 3);
        expect("logI 16: the gate really is 4 MB",
               (long)fill_gate_bytes(16, 4096, 3), 4L * MB);
        expect("logI 15: passes (8192 regions = 1 MB frontier)", i15.passes, 1);
        expect("logI 15: coarse (gate 2 MB, coarse <= 512 KB)", i15.gate_coarse, 2);
    }

    /* ---- 4. The cap, and the trigger that is NOT "it does not fit" ----
     * Upstream found a 2 MB gate on a 4 MB card better probed alone (+1-2%
     * with any D), so the coarse gate triggers at L2/2, not at L2/4. A rule
     * that merely asked "does it fit in a quarter" would turn it on there and
     * lose. */
    {
        const fill_rules_t big = rules(17, 14, 32768, 2u * MB, 1, 3);
        fill_rules_t in, out;
        printf(" the cap and the L2/2 trigger:\n");
        expect("passes capped at 4", big.passes, 4);
        /* gate exactly L2/2: must stay OFF (> 2*lim is strict) */
        in.gate_coarse = -1; in.passes = 0; in.gate_shift = 3;
        in.gate_shift_from_card = 0;
        fill_rules_for_plan(16, 14, 2048, 4u * MB, 1, 1, 1, 1, 1, -1, 3, &in, &out);
        expect("gate exactly L2/2 (2 MB of 4 MB): coarse stays off",
               out.gate_coarse, 0);
    }

    /* ---- 5. An unslabbed plan cannot band ----
     * There is no walk continuation to resume from, so --fill-passes must not
     * be derived for one. pipe_side_init allocates walk_pass from this same
     * answer, so a rule that said otherwise would hand the launch loop a null
     * buffer. */
    {
        const fill_rules_t u = rules(16, 14, 8192, 2u * MB, 0 /* not slabbed */, 3);
        printf(" an unslabbed plan:\n");
        expect("passes stays 1", u.passes, 1);
        /* 4, not 3: at 2 MB of L2 the quarter-limit is 512 KB, so D walks
         * one step further than it does on the 4 MB card above. Worked
         * through here because the first version of this test said 3, copied
         * from the 3070 case -- the rule was right and the expectation was
         * wrong. gate 8 MB -> 4, 2, 1 MB, 512 KB: D = 4. */
        expect("coarse still applies (it needs no walk state)", u.gate_coarse, 4);
    }

    /* ---- 6. No card queried ----
     * l2 == 0 is "we have not asked the device yet". Every rule must be off,
     * because guessing would be worse than the default on an unknown card. */
    {
        const fill_rules_t z = rules(16, 14, 8192, 0, 1, 3);
        printf(" no card queried (l2 = 0):\n");
        expect("passes", z.passes, 1);
        expect("coarse", z.gate_coarse, 0);
    }

    /* ---- 7. A FLAG THE USER NAMED IS NEVER TOUCHED ----
     * The whole three-pass design rests on this: if a derived value and a
     * named value were indistinguishable, re-deriving per plan would silently
     * overwrite what the user asked for. */
    {
        fill_rules_t in, out;
        in.gate_coarse = 0;      /* user said --fill-gate-coarse 0 */
        in.passes      = 3;      /* user said --fill-passes 3 */
        in.gate_shift  = 1;      /* user said --fill-gate-shift 1 */
        in.gate_shift_from_card = 0;
        fill_rules_for_plan(16, 14, 8192, 2u * MB, 1, 1, 1,
                            0 /* coarse NOT auto */, 0 /* passes NOT auto */,
                            -1, 3, &in, &out);
        printf(" user-named flags on a card where auto would override:\n");
        expect("--fill-gate-coarse 0 survives", out.gate_coarse, 0);
        expect("--fill-passes 3 survives", out.passes, 3);
        expect("--fill-gate-shift 1 survives", out.gate_shift, 1);
    }

    /* ---- 8. IDEMPOTENCE, the property the three-pass design needs ----
     * fill_rules_for_plan runs up to three times for one band (bench_main,
     * slabcal_probe per rung, run_pipeline from the final plan). Feeding its
     * own output back in must change nothing, or a rung's rules could leak
     * into the next rung's. Tested for the gate shift in particular, which is
     * the one that was previously written as a one-way `if`. */
    {
        fill_rules_t a, b, in;
        in.gate_coarse = -1; in.passes = 0; in.gate_shift = 3;
        in.gate_shift_from_card = 0;
        fill_rules_for_plan(16, 14, 4096, 48u * MB, 1, 1, 1, 1, 1, 2, 3, &in, &a);
        /* feed a straight back, still marked auto */
        fill_rules_for_plan(16, 14, 4096, 48u * MB, 1, 1, 1, 1, 1, 2, 3, &a, &b);
        printf(" idempotence (the rule runs up to 3x per band):\n");
        expect("48 MB card takes the card shift 2", a.gate_shift, 2);
        expect("second pass does not move it", b.gate_shift, a.gate_shift);
        expect("and reports its provenance", a.gate_shift_from_card, 1);
        /* now the same values on a card whose gate does NOT fit: the shift
         * must RETURN to the base default, not keep the one it was granted */
        {
            fill_rules_t c;
            fill_rules_for_plan(16, 14, 32768, 2u * MB, 1, 1, 1, 1, 1, 2, 3, &a, &c);
            expect("a plan whose gate no longer fits returns to base 3",
                   c.gate_shift, 3);
            expect("and says the card default did not apply",
                   c.gate_shift_from_card, 0);
        }
    }

}

int main(void)
{
    run_all();
    /* The count is a check in its own right. Without it, a block that stops
     * executing -- an early return added while bisecting, a block guarded out
     * behind an #if -- prints "0 failed" and exits 0, and `make check` reports
     * all gates passed while the coarse-gate, cap, unslabbed, user-flag and
     * idempotence rules went untested. An arm must prove it measured what it
     * claims. Bump this when you add a check; that is the point. */
    if (checks != 29) {
        printf("  FAIL expected 29 checks, ran %d -- a block did not run,"
               " so \"0 failed\" would have meant nothing\n", checks);
        fails++;
    }
    printf("fillrulecheck: %d checks, %d failed\n", checks, fails);
    if (fails == 0) printf("fillrulecheck: all rules as specified\n");
    else            printf("fillrulecheck: FAILED\n");
    return fails ? 1 : 0;
}
