# Constraint-necessity round (C1 to C8): verdicts, 2026-12-08

Eight Sonnet 5.5 agents, one per constraint of `PROBLEM.md`. (Eight Opus 5.5 agents were launched first and all eight were
stopped by the content safeguard before doing any work; relaunched on Sonnet.) Each agent's notes, scripts and raw output are
in `constraints/C<n>/`. Reports were returned as text; the numbers below are the agents' own, not yet independently reviewed.
No advisor review was available to the agents. Every "gain" below is a model or proxy figure unless it says measured.

| C | Constraint | Needed for correctness? | Needed for efficiency? | Best relaxation found | Worth a track? |
|---|---|---|---|---|---|
| C1 | common root mod N | **Yes** (proof: each prime p of N must divide Res(f,g)); a common degree-k factor mod N also works | **Yes**, k=1: k>=2 forces Res >= N^k; toy yield 30-90x worse | none; the only no-common-root method is a birthday search, about sqrt(N) | no |
| C2 | deg g = 1 | **No** (two quadratics factor toy N end to end) | **Yes** from about 50 digits: loss 1.4x (61 d), 2.7x (100 d), 3.4x (121 d) on E-like scores of real pairs | none; the pair that would win needs a root of a tiny polynomial mod N, which is as hard as factoring | no |
| C3 | f irreducible, primitive | **No**, and no loss of generality: a reducible f either factors N (gcd) or has an irreducible factor that works, and is never worse pointwise | no | none needed; reducible f is vanishingly rare in a search | no (add a gcd check) |
| C4 | f, g in Z[x] | not strictly, but every larger ring collapses to Z or needs special structure in N | larger rings gain nothing | **exact lattice search over the whole admissible set for a given g, including a cofactor c = f(m)/N** (likely the idea in "Better polynomials for GNFS"; not read) | small step inside size optimisation |
| C5 | two parameters, one region | No (three parameters, odd regions, non-coprime pairs all stay valid) | **Two parameters win** from about 48 digits; coprimality removes redundant rows only | the best region is star-shaped with spikes along the real roots of f; a rectangle gets 0.77-0.78 of its yield at equal area (model) | one cheap measurement |
| C6 | exactly two polynomials | at least two rings needed, k+1 >= 2 all work (toy) | **Yes at 120-200 digits**: best case 0-10% (needs a nearly free algebraic smoothness test), realistic +10..80% loss per extra field | MNFS, rotation families, factories all valid, none pays | no |
| C7 | both sides smooth, one bound | **No** (different bounds and large primes work in the toy chain) | some sparsity is needed; asymmetric bounds + large primes are standard | asymmetric bounds worth 14-17% of model cost at 150 d, but that is a sieve parameter, not a polynomial property | evaluator only |
| C8 | cheap search | not a constraint on (f,g) | it is the **optimum of an allocation problem**: f* = gamma * eps, about 4-9% of sieve cost; very flat | adaptive stopping and a sorted, value-of-information root-optimisation cascade: 1-3.5% of total cost (model) | software-only |

## What the round says as a whole
* None of the eight constraints can be dropped for a large gain. Two are not needed for correctness (C2, C3, C7 in part) but
  every alternative measured worse in efficiency. The standard problem statement is close to a local optimum.
* Leads that survive, all single-digit percent and all unreviewed:
  1. **C4**: exact lattice optimisation over (cofactor, skew) in size optimisation. Measured gap of the usual local descent to the exact
     optimum: 0.05-1.1 bit at a balanced start, 1-2.4 bits at a leading-coefficient-1 start, up to about 10 bits when cofactors up to 3000
     are allowed (an upper bound: the start was poor). Proxy is log2 of the norm product, not yield. Decider (their proposal): 20 of
     our 120-digit composites, top 10 pairs, report the change in norm product, then in E, then in measured yield.
  2. **C8**: adaptive stopping and a Weitzman-style stopping rule over candidates sorted by size score. No published use in NFS
     found (medium confidence; L6). Decider: dump (size score, root-optimised E) for at least 200 candidates per size to measure the
     correlation rho (current estimate 0.7-0.8 rests on three single samples).
  3. **C7/C4 evaluator**: measure how far Murphy E ranks wrongly against real yield on our siever (the 240-digit paper reports 10%);
     alpha-dependent independence correction (2-5%, three points); sample-sieve the top 3-5.
  4. **C5 region shape**: a region extended along the real roots of f could save up to about 34% of area at equal relations in the
     continuum model, before the cost of enumerating an odd shape. This is a sieve-side question, and large model-to-measurement gaps are likely.
* Correction of an earlier number: PROBLEM.md quoted "3x search buys +9 to 11% in Murphy E". C8 found that the 3x polynomials equal the
  best 1x window (c110 6.009e-6, c120 3.609e-6, c135 1.988e-6), so the gain relative to the mean of the 1x windows is +7.5% (se 1.9, n=4,
  four sizes), and the best-of-n slope per 3x effort is about +5 to 6.6%. The 9-11% was measured against window 0 and includes window luck.
* A faster search is worth little: a 2x faster search is worth about 3.5% of a job (C8 model; COMPARISON.md says 2-4%).

## Process incidents
* All eight Opus agents stopped at once on the content safeguard; relaunched on Sonnet (the user accepted this on 2026-12-05).
* C5 reported starting and at once killing one background shell loop (a rule breach, harmless). C4 ran code from the lattice code in `~/.local` Python (not `-I`).
* Agents had no advisor tool; their reviews are replaced by the independent review step of the plan.
