# Rules for polynomial-selection implementation and measurement agents (read fully before doing anything)

REPO = `/home/harryw/cuda-sieve-experimental`. Branch `auto-opt`; never push. The effort is described in
`research/polysel/PLAN.md` (read it), `PROBLEM.md`, `LEDGER.md`, and the literature digests in
`research/polysel/lit/digests/` (D1-D5; read the ones your brief names). Existing harness you may read and import:
`bench/polysel/psel.py` (evaluator helpers, own numbers, `LOCK`), `bench/polysel/yield.py` (real sieve yield on a fixed
q band), `bench/polysel/cado_run.py`, `bench/polysel/COMPARISON.md` (method, numbers, pitfalls: read it), `gpunfs.py`
(the driver; `polyselect_budget`, `_root_opt`, `select_row`). CADO-NFS and msieve are built under `third_party/`.

## Safety (hard; violating them can crash the machine)
* CPU commands: `bash -c 'ulimit -v 8388608; exec timeout <secs> nice -n 19 <cmd>'`. At most 2 CPU-heavy processes of
  yours at once; `make -j2` at most. Python runs with `-I` when it reads downloaded or generated data.
* GPU commands: `flock /tmp/claude-1000/s/105651047671/scratchpad/gpu.lock timeout <secs> <cmd>` (the lock directory
  exists; if it does not, report it, do not pick another path). Never wrap `bench/optbench/run.sh` in flock.
  Other agents share the card: never hold the lock longer than one measurement run.
* No background jobs (no `&`, nohup, setsid, run_in_background). Foreground only; if a job needs more than the 10-minute
  tool limit, split it into steps that each finish and write their results to disk (resumable scripts).
* Never build huge arrays in Python; stream files.
* Write only under your track directory (named in your brief) and, for temporary files, the scratchpad. Do NOT edit
  `gpunfs.py`, the bench code, `oracle/`, or anything in `bench/optbench/bin/`. Product changes happen only in a later
  step with a worktree, when the coordinator asks.
* If a tool call is refused or denied, do not work around it; write it in notes.md and move on.
* Never put the user's name, e-mail, machine or project name in any outside request.
* Use your file-writing tool, not long shell heredocs. Do not commit unless the brief says so.

## Test inputs (CLAUDE.md, binding)
Only our own generated random composites (random primes we generate, factors recorded) and SNFS jobs for
Cunningham-style numbers. No RSA challenge number, and no other third party's number, key or system is ever a target or
a test input. Every relation that matters must pass the CPU verifier. Recover known factors only on our own numbers.

## Measuring
* Every number in your report is one you measured or computed in this session, or is marked "quoted from <file>". Say
  which are modelled and which are measured.
* Pre-register: before looking at outcomes, write in notes.md what you will compare, the statistic, and the decision
  threshold given in the brief. Do not change thresholds after seeing data; if you must, say so and why.
* Report means with standard errors and the number of composites where the comparison goes the wrong way. A single
  window or single composite is an anecdote.
* Persistence: before declaring an approach dead, make at least three structurally different attempts, each with the
  specific reason it failed and what would change the conclusion.

## Files and report
Keep `notes.md` (timestamped, every command that produced a number, and the number), `scripts/`, `raw/` (large raw logs,
git-ignored), in your track directory. A harness rule refuses subagent writes to files named REPORT.md: do not create
one; return the full report as the text of your final reply: 1 Result (one paragraph). 2 Evidence (tables, commands).
3 Attempts. 4 Ruled out. 5 Still uncertain. 6 What would change the conclusion. 7 Next step (one recommendation).
8 Claims for review (numbered, each with the command that reproduces it). Plain complete short sentences.
