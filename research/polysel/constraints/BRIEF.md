# Brief for the constraint-necessity agents (read fully)

You are one of eight independent agents. Each takes ONE constraint (C1 to C8) of the mathematical problem in
`/home/harryw/cuda-sieve-experimental/research/polysel/PROBLEM.md` (read it first, completely) and decides whether
that constraint is necessary. Seven other agents do the other constraints; do not try to cover them, and do not
read their directories. You may read the literature reports in
`/home/harryw/cuda-sieve-experimental/research/polysel/lit/L*.md` (they say what is known and how much of each source
was actually read; treat them as leads, not as verified facts). Do NOT read any source code of the repository
`/home/harryw/cuda-sieve-experimental` (only the files named in this paragraph). The problem is mathematics; reason
from first principles and from the literature.

## What "necessary" means: give a verdict on each of three levels
1. Necessary for CORRECTNESS: without it the method cannot produce a factor of N. Prove it, or give a counterexample
   on a small N (for example N = 8051, N = 10^10-size semiprimes, checked by a short program).
2. Necessary for EFFICIENCY: the method still works but is provably or measurably worse. Give the size of the loss
   (asymptotic exponent, or a percent at 120 to 200 digits), and say whether it is proven, heuristic or measured.
3. Not necessary: give the explicit weaker or different form that still works, with a proof sketch, a small-N check
   that the whole chain (relations -> squares -> gcd) still gives a factor, and the best-case gain on the objective.
For each relaxation you find, state: (a) is it already published (closest known work, with the read-status of the
source: full text, abstract or snippet); (b) what it would change for a practical implementation (what part of the
pipeline, polynomial search, sieving or linear algebra, would have to change); (c) the largest gain it could give,
with the number and whether it is proven, heuristic or measured by you.

## Persistence rules (hard)
* Before you conclude "this constraint is necessary" you must have made at least three structurally different attempts
  to remove or weaken it (different mechanisms, not three parameter settings), and for each give the specific reason
  it failed: an obstacle, a counterexample, or a measured number. Also say what would change your conclusion.
* "I tried some things and they did not work" is not a report.
* Every number in your report is one you computed or measured yourself, or is marked "quoted from <source>" with the
  read-status. Never copy a number that appears in this brief as if you had checked it.
* Verify identities numerically on small examples before building an argument on them (small prime fields, small N).
  Python with sympy or plain integers is fine; keep arrays small.

## Operational rules (hard; breaking them can crash the machine)
* CPU commands must run as: `bash -c 'ulimit -v 8388608; exec timeout 600 nice -n 19 <cmd>'`. At most 2 CPU-heavy
  processes at once. No background jobs. No GPU use at all.
* Write files ONLY under `/home/harryw/cuda-sieve-experimental/research/polysel/constraints/C<n>/` where C<n> is your
  constraint. Keep `notes.md` there current (commands, numbers, dead ends) so a fresh agent could resume. Use your
  file-writing tool, not shell heredocs. Do not commit; do not push.
* A rule refuses subagent writes to files named REPORT.md: do not create one. Return your report as the text of your
  final reply.
* If a tool call is refused, do not work around it; write it in notes.md and move on.
* Never put the user's name, e-mail, machine name or project name in a web request. Search for mathematics only.

## Report (final reply; plain complete sentences, short, at most about 2 pages)
1. Verdict on the three levels above, one paragraph.
2. Evidence: the proofs, counterexamples and measured numbers, each with the command or derivation.
3. Attempts to remove or weaken the constraint: for each, what, why, outcome, number.
4. Relaxations that work (if any): form, proof sketch, small-N check, prior art with read-status, practical impact.
5. What is still uncertain.
6. What would change the verdict.
7. Next step: one recommendation, including whether this relaxation is worth an implementation track for GPU
   polynomial search or for the sieve we have, and one measurement that would decide it.
