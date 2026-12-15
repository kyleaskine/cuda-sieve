# D4: Silverman 2007, Lenstra et al. 1993 (F9), Karnin et al. 2013, Gama-Nguyen-Regev 2010

Written 2026-12-09 by a digest agent. Scripts: `D4_toy_checks.py` (arithmetic checks, Sequential Halving, cost model) and
`D4_ridge_check.py` (region shape in Silverman's own smoothness model). Both run with `python3 -I`, numpy and scipy only, fixed seeds.
Page notes: Silverman printed page = PDF page + 104. Lenstra et al. printed page = PDF page + 317. Gama et al. printed page = PDF
page + 255 (PDF p.1 is the HAL cover). Karnin et al. has no printed numbers in the text layer, so PDF page = ICML page.
Nothing here was fetched from the web. No tool call was refused. All four PDFs have a clean text layer. Lenstra et al. loses
superscripts (2^103 appears as "2103", a^5 as "a5"), so I reconstructed those from context. Silverman has the same problem
(41^89+1 appears as "4189 + 1"), and I checked each reconstruction against the stated M values.

## 1. What the papers do, and read status

* Silverman (2007): guidelines for the parameters of the Special NFS (factor-base sizes, sieve region, large-prime bounds, trial-division
  bound, coding). The new result is a variational argument that the optimal sieve region has a boundary of constant smoothness
  probability, so it is not a rectangle. Polynomial choice gets one page.
* Lenstra, Lenstra, Manasse, Pollard (1993): the factorisation of F9 = 2^512+1 with the first SNFS run at this scale. It is a narrative
  of one job, with parameters, yields and the matrix stage.
* Karnin, Koren, Somekh (ICML 2013): best-arm identification in stochastic bandits. Two algorithms: Exponential-Gap Elimination (fixed
  confidence) and Sequential Halving (fixed budget), with bounds close to the lower bound.
* Gama, Nguyen, Regev (EUROCRYPT 2010): pruned lattice enumeration with a cost model from the Gaussian heuristic, and the idea of
  "extreme pruning": prune so hard that success probability is tiny, then restart many times.

Read status per section (all text read through `pdftotext -layout`):

| Paper | Section | Status |
|---|---|---|
| Silverman | 1 (intro, parameter list) PDF 1-4 | read in full |
| Silverman | 2 (sieve region, Thm 2.2) PDF 4-10 | read in full |
| Silverman | 3 (factor base, LP) PDF 10-13 | read in full |
| Silverman | 4 (choice of polynomial) PDF 14 | read in full |
| Silverman | 5, 6 (coding, space) PDF 15-16 | read in full |
| Silverman | 7 (Tables 1, 2, notes) PDF 17-19 | read in full |
| Lenstra | 1-2 (history, factoring background) PDF 3-11 | skimmed (read 2.7-2.8 on the NFS size heuristic) |
| Lenstra | 3 (attempts on F9) PDF 12-13 | read in full |
| Lenstra | 4 (algebraic number theory) PDF 13-19 | skimmed (not needed for the questions) |
| Lenstra | 5 (the NFS used), 6 (sieving), 7 (dependencies) PDF 19-28 | read in full |
| Karnin | 1, 2, 3 PDF 1-5 | read in full |
| Karnin | 4 (Sequential Halving, Thm 4.1, proof) PDF 5-6 | read in full |
| Karnin | 5 (experiments), 6 (discussion) PDF 6-8 | read (graphs not inspected) |
| Gama | 1 (intro, results, open questions) PDF 2-5 | read in full |
| Gama | 2 (preliminaries), 3 (enumeration) PDF 5-8 | read in full |
| Gama | 4 (pruned enumeration, running time, success probability) PDF 9-12 | read in full |
| Gama | 5.1-5.3 (extreme pruning cost, asymptotics start) PDF 12-15 | read (needed for Eq. 7) |
| Gama | 5.3 rest, 6 (experiments), appendices PDF 15-23 | not read |

## 2. Methods precisely

### 2.1 Silverman: the model and Theorem 2.2

* Setting. Relations are pairs (b,a). The two norms are N1 = a + bM (integer side) and N2 = Norm(a + b*alpha) (algebraic side). Factor
  bases have k1 = k2 = k primes each, with p_max ~ k log k.
* Smoothness model (printed p.108, PDF 4). "Let G(b, a) denote the probability that both norms are simultaneously smooth for the point
  (b, a)." With no large primes, G = u^-u v^-v, where u = log|N1| / log(k log k) and v = log|N2| / log(k log k). This rests on
  Canfield-Erdos-Pomerance (Theorem 2.1). The paper says "we assume that the norms behave as random integers with respect to their
  divisibility properties". So the model has no alpha term, no Murphy E, and no root-density correction.
* Work model (2.1)-(2.2), (Table 1 note 2). Sieving one column b over a in [-amax, amax] costs W = 2 amax (sum 1/p_i + sum 1/norm(I_j)),
  about 4 amax loglog p_max. "Work is defined as log log pmax times the area actually sieved." This is an operation count. It ignores
  cache effects, trial division and splitting.
* Variational problem. Minimise 4 loglog p_max * integral of Omega(b) db subject to integral of integral of G da db >= k1+k2+1.
  The first variation gives (2.9): 4 loglog p_max + lambda (G(b,Omega(b)) + G(b,-Omega(b))) = 0.
* Theorem 2.2 (p.110, PDF 6): "Suppose the boundary of an optimal sieve region is a Riemann integrable function of b. Then at that
  boundary, the probability of finding a successful relation must be constant." For a symmetric region this is (2.10):
  G(b, Omega(b)) = -2 loglog p_max / lambda.
* Recipe (p.112-113). Choose B (about Work/20, with Work from Table 1) and Omega(B) (about 10 B). Compute lambda and G(B,Omega(B)) by
  Sorenson's method [20]. For b = 100j (j=1..100) and b = 10000j, binary-search Omega(b) so that (2.10) holds, rounded to a multiple of the
  cache-sized piece C. "In practice, when using two large primes, Omega(b) can only be determined empirically."
* Optimal factor base without large primes, (3.1)-(3.6): T(k) = 2k/G with u = v; k_opt = exp(sqrt(C W(C e^2))), W the Lambert function, C
  = log|N(a_max + b_max M)|. For large primes "the optimal size is determined empirically" (p.114).
* Polynomial choice (Section 4, p.118). Four forms are listed for N = 41^89+1 and compared by hand. Table 2 (p.123) gives degree by size of N.

### 2.2 Lenstra et al.: what was done

* Ring Z[2^(1/5)]. The ring map sends alpha = -2^(3/5) to 2^103 mod n, where n = F9/2424833 (148 digits). The
  linear side is a + 2^103 b. The algebraic norm is a^5 - 8 b^5 (p.336-337, PDF 19-20). The text layer garbles the sentence that says 2^103
  is "not much bigger than" a root of n. It is consistent with n^(1/5) (n is about 2^489, so n^(1/5) is about 2^98).
* Smoothness conditions (5.3)-(5.5): gcd(a,b) = 1; |a + 2^103 b| is built from primes below B1 and at most one larger prime below 10^8; |a^5 - 8b^5|
  is built from primes below B2 and at most one larger prime below 10^8. B1 = 1,295,377 and B2 = 1,294,973 (p.337).
* Sieving: 2.2 million values of b, 0 < b < 2.5*10^6, each over 10^8 consecutive a centred roughly at 8^(1/5) b. Small b first.
* Yield prediction from sample runs (p.341, Figure 1 on p.342): the number of fulls plus partials found for 300 consecutive b starting at
  i*10^5, for i = 1..40, for two interval lengths.

### 2.3 Karnin et al.: Sequential Halving (Algorithm 2, p.6)

* Input: budget T, n arms. S_0 = all arms. For r = 0 .. ceil(log2 n) - 1: pull each arm of S_r exactly t_r = floor(T / (|S_r| ceil(log2 n)))
  times, using only this round's pulls; S_{r+1} = the ceil(|S_r|/2) arms with the largest empirical mean. Output the last arm.
* Setting (p.2): rewards are random variables bounded in [0,1], mean p_i, arms ordered p_1 > p_2 >= ...; Delta_i = p_1 - p_i. Each pull is an
  independent sample of one arm. Cost per pull is one unit.
* Theorem 4.1 (p.5): "Algorithm 2 correctly identifies the best arm with probability at least 1 - 3 log2 n * exp(-T / (8 H2 log2 n))."
  Here H2 = max over i != 1 of i / Delta_i^2. Equivalent form: T = O(H2 log n log(log n / delta)) for success probability 1 - delta.
* Proof (p.6): Lemma 4.2 is Hoeffding, Pr[mean_1 < mean_i] <= exp(-t Delta_i^2 / 2). Lemma 4.3 bounds the chance that the best arm is dropped
  in round r by 3 exp(-(T / (8 log2 n)) * Delta_{i_r}^2 / i_r) with i_r = n / 2^(r+2), by Markov's inequality on the number of the top
  three quarters of arms that beat arm 1. A union bound over rounds finishes it.
* Exponential-Gap Elimination (Algorithm 1, p.3; fixed confidence): in round r, eps_r = 2^-r / 4 and delta_r = delta / (50 r^3); sample every
  surviving arm (2/eps_r^2) ln(2/delta_r) times, run MedianElimination to estimate the best mean, and drop arms more than eps_r below it.
  Theorem 3.1 (p.4): O(sum over i of Delta_i^-2 log(...)) pulls. The text layer shows the last factor as "log 1/delta  log 1/Delta_i". The
  proof (Lemma 3.5) gives log(s/delta) with s about log2(1/Delta_i), so I read it as log(delta^-1 log Delta_i^-1).

### 2.4 Gama et al.: pruning cost model

* Enumeration tree nodes at depth k: H_k = (1/2) V_k(R) / prod_{i=n+1-k..n} ||b*_i|| (Eq. 3, p.263 printed, PDF 8), from Heuristic 1 (the
  Gaussian heuristic: the number of lattice points in a set S is about vol(S) / vol(L)).
* Pruned tree: radii R_1 <= ... <= R_n = R. Nodes N = (1/2) sum_k V_{R_1..R_k} / prod ||b*_i|| over the cylinder-intersection volumes (Eq. 4, PDF 10).
* Success probability under Heuristic 2 (the target's coordinates in the Gram-Schmidt basis look uniform on a sphere): p_succ =
  Pr over u uniform on S^(n-1) of [for all j, sum_{l<=j} u_l^2 <= R_j^2 / R_n^2] (Eq. 6, PDF 12). Both quantities are estimated by Monte Carlo or
  exactly through a Dirichlet identity.
* Extreme pruning (Algorithm 1, PDF 12): repeat { randomise and reduce the basis; enumerate the pruned tree } until a vector of length <= R is found.
* Expected time (Eq. 7, PDF 13): T_extreme = (T_reduc + T_node * N) / p_succ. The radii are tuned by random local search on Eq. 7 (Section 5.2).

## 3. Numbers, with page references and baselines

### Silverman

| Item | Number | Where | Baseline and remark |
|---|---|---|---|
| Abstract gain | "15% speed increase in practice" | printed 105 | not stated what it is measured against |
| Body gain | "about a 17% reduction in sieve time over the best rectangular region" | printed 113 | same number is "17% run-time improvement over 2^617+1" at p.121 |
| Table 1 Work, 2^617+1 | 2.24e14, 24.8M relations, rectangle amax=20M, B=2M | printed 121 | I recompute 2*20e6*2e6*loglog(1.38e7) = 8.0e13*2.80 = 2.240e14 |
| Table 1 Work, 2^619+1 | 1.86e14, 23.5M relations, 8 steps of Omega(b) from 50M to 16M | printed 121 | I recompute 6.62e13 area * 2.80 = 1.853e14. Ratio 0.830. |
| Relations per unit Work | 11.1 (617) vs 12.6 (619) million per 1e14 | my arithmetic | 14% more relations per unit work for 619 |
| 5.6x note | 2^617+1 took 5.6 times less than 10^181+1 | printed 122 | Work ratio 1.25e15 / 2.24e14 = 5.58. The paper blames sub-optimal FB (300K) and LP (100M) for 10^181+1. |
| 10^197-1 vs 10^194+1 | "required half of the amount of sieving" | printed 122 | Table: 1.11e15 vs 2.06e15, ratio 0.54. Different degree and FB size. |
| k_opt (no large primes) | 13,660,000 for u = 59.17/log k | printed 116 | I recompute exp(sqrt(59.17 * W(59.17 e^2))) = 1.367e7. Matches. |
| Sieve time breakdown, 2^653+1, 4e5 < b < 4.5e5 | sieve 78.2%, factoring successes with resieve 15.6%, scanning 2.5%, other 3.7% | printed 122 | 211,478 s at 4.229 s per b; Omega = 13M; 3.2 GHz P4 |
| QS replacing SQUFOF | factor "slightly more than 2" faster for 50-60 bit cofactors, about 2.3% of the run | printed 122 | |
| Coprimality trick | saves 20-25% of sieve time | printed 119 | |
| Table 2 degrees | 80-100 digits: 3 or 4; 100-120: 4 or 5; 120-160: 5; 160-180 and 180-200: 5 or 6 | printed 123 | "drawn from the author's experience" |
| Table 2 LP bounds and numbers | (1,1) up to 100 digits, (2,1) at 100-140, (2,2) at 140-200; LP 20M to 500M | printed 123 | a pair (c,d) is the number of large primes on the left and right |
| Mixed FB sizes | 12^167+1 (the text layer prints "12167 + 1") used 750K integer-side and 400K algebraic-side primes (Montgomery, note 7) | printed 121-122 | |

### Lenstra et al.

| Item | Number | Where | Remark |
|---|---|---|---|
| Sieving effort | about 340 mips-years (1 mips-year = 3.15e13 instructions) | printed 340 | 8 min per b, 2.2e6 b = 33.5 machine-years; 340 / 33.5 = 10.2 mips per machine. Consistent. |
| Wall clock | more than 3000 mips for five weeks, about 700 DEC3100 equivalents | printed 340 | 3000 * 5/52 = 287 mips-years; consistent with 340 given the early weeks |
| Relations needed | about 200,000: 4,944 come from Z[2^(1/5)] directly (2.5%) and about 195,000 from the search; obtained 4,944 + 45,719 + 176,025 = 226,688 | printed 337, 340, 343 | I re-added: 226,688. Matches |
| Fulls and partials | 45,719 full, 3,114,327 partial, 176,025 cycles; only about one fifth of the partials were useful | printed 340 | |
| Factor base | 99,700 rational primes below 1,295,377 and 99,500 algebraic first-degree primes; 3 units | printed 337, 343 | |
| a-interval | 10^8 values per b, centred roughly at 8^(1/5) b | printed 339 | |
| Interval halved | "halving the length of the a-interval would reduce the average yield per b-value by only 15%" | printed 343 | I compute efficiency per unit area x0.85/0.5 = 1.7 |
| Better parameters | about 1.5e7 values of a per b, b up to about 5.5e6, "about 40% of the time that we actually spent" | printed 343 | 1.5e7*5.5e6 / (1e8*2.2e6) = 0.375. Consistent. |
| Matrix | 226,688 x 199,203, 11,264,596 nonzeros (49.7 per row); structured elimination to 72,413 x 72,213 in "a few hours" on one workstation; about one day to build the dense matrix | printed 343-344 | |
| Solve | 3 hours on a 65,536-processor Connection Machine, twice (first run crashed in the output routine); backup Gaussian elimination estimated under 7 weeks | printed 344-345 | |
| Naive scaling that was rejected | "6 * (2.5)^3 = 90 weeks" for a 200,000-matrix | printed 344 | |
| ECM before NFS | Brent 5000 curves with B1 240,000-400,000, 200 hours on a VP 100; "if there had been a prime factor less than 10^30, it would almost certainly have been found" | printed 329-330 | |

Time split for the job, in the paper's own terms: sieving about 340 mips-years over five weeks; matrix reduction and solution a few hours to
about one day of workstation time plus 6 hours on the Connection Machine. There is no polynomial search in this paper, so the search cost is
zero. The polynomial was fixed by the structure of 2^512+1. No alternative polynomial is mentioned anywhere I read.

### Karnin et al.

| Item | Number | Where |
|---|---|---|
| Table 1 gaps to the lower bound | fixed confidence: O(log log(1/Delta)) vs previous O(log(n/Delta)); fixed budget: O(H~ log log n) vs O(H~ log n) | PDF 3 |
| Bound | error <= 3 log2 n * exp(-T/(8 H2 log2 n)) | PDF 5 |
| Experiments | 6 setups, n = 20, 40, 80 arms, Bernoulli rewards with best arm at 0.5, 3000 runs each, budget set to H pulls; Table 2 budgets from 7,600 (setup 1, 20 arms) to 1,436,445 (setup 5, 80 arms) | PDF 6-7 |
| Result | "Sequential Halving algorithm has similar performance to that of Successive Reject, yet presents better performance overall and scales better with the number of arms" | PDF 8 |

### Gama et al.

| Item | Number | Where |
|---|---|---|
| Asymptotic speed-ups | about 2^(n/4) = 1.189^n for good non-extreme pruning at success at least 95%; about (2-eps)^(n/2) = 1.414^n for extreme pruning, "roughly the square" | printed 259 (PDF 4) |
| Dim 110 dense knapsack | 62.12 CPU days (1.86 GHz core) vs "1.38e9 CPU years" for plain Schnorr-Euchner on a BKZ-35 basis; speed-up 8.1e9 | printed 259 (PDF 4) |
| Dim 100 | 1.73 CPU days vs 482,000 CPU years; speed-up 1.0e8 | same |
| Re-check | 1.38e9 * 365 / 62.12 = 8.1e9; 482,000 * 365 / 1.73 = 1.02e8 | my arithmetic; matches |
| Linear pruning | success probability "exactly 1/n" (Claim, PDF 15) | I checked by Monte Carlo (400,000 draws): n=3: 0.3327; n=6: 0.1661; n=10: 0.0999; n=20: 0.0500. Matches 1/n |
| Baselines | the 1.38e9 and 482,000 CPU-year figures are extrapolations of node counts, not runs ("it would have taken") | PDF 4 |

## 4. Answers to the three questions

### Q1 (Silverman, and Lenstra et al. where relevant)

**Is polynomial degree and form part of the parameterisation?** Only weakly. The paper's list of parameters is introduced with "Once the degree
has been selected, the parametric choices for the algorithm are:" (printed 107), so degree is fixed before the model starts. Item 6 of that list
reads "The choice of polynomial, although for SNFS this is very limited." (printed 108). Section 4 compares four forms of N = 41^89+1 by hand,
using the size of the coefficient and of M: "The choice between polynomials 1 and 2 is fairly close and performance will be comparable."
(printed 118). Table 2 gives degree by size. There is no optimisation over degree or form, no cost model that has degree as a variable, and
no use of alpha or Murphy E.

**What model of sieving time does he fit?** He does not fit one. He derives (i) an operation-count model, W = 4 amax loglog p_max per column
(2.2), and total time proportional to the sieved area; (ii) a smoothness model G = u^-u v^-v with no large primes; (iii) T(k) = 2k/G for the
factor-base size. Table 1 reports "Work" = loglog p_max times area, which is the same operation count and not a timing. The one measured
time split is for 2^653+1 (sieve 78.2%). His own text says that with large primes the model is unusable: "This exercise would be academic,
however, since in practice we allow large prime factorizations and the right hand side of (2.4) is unknown in that case." (printed 112).

**What gain does a better choice give?** The paper reports two gains that bear on this, and both are confounded.
* Region shape: "about a 17% reduction in sieve time over the best rectangular region" (printed 113), abstract "15%". The only evidence is
  the comparison 2^619+1 against 2^617+1 (printed 121). These are different numbers (N differs by a factor 4), with different polynomials
  (x^5+2 with M = 2^124 against 4x^5+1 with M = 2^123), and the author states that the polynomial coefficient and M both differ ("the
  latter had a value of M that was also exactly a factor of 2 larger"). Nothing is run twice on the same N. So the 17% mixes shape, polynomial
  and number. The paper also says the best Omega(b) was not available: "Acquiring optimal values for B and Omega(B) from experience will
  require CPU resources not available to this author" (printed 114). The abstract's 15% and the body's 17% disagree, and the body does not
  say which one is the measured one. I recomputed the Table 1 Work figures from the stated regions (2.240e14 and 1.853e14, Section 3 above),
  so the 17% is a faithful reading of the table. It is not a controlled experiment.
* Polynomial choice: no number. The qualitative statements are "Larger numbers sometimes take less time than smaller ones" (41^83+1 with x^5 + 41^2
  against 41^86+1 with 41 x^5 + 1) and the pair 10^121+3^121 against 10^121+9^121, where the linear norm coefficient is 9^11 against 3^11 and the
  second is slower (printed 118). No percentages are given.
* The 5.6x between 2^617+1 and 10^181+1 (printed 122) is caused by factor-base and large-prime bounds, per the author. It shows that
  parameters matter by a large factor and that polynomial form was not the cause.

**Does it leave a gap a better polynomial could fill?** Yes, but the paper cannot say how large. Gaps it states or shows:
1. No scoring function for SNFS polynomials beyond "norm size", and no alpha. It says (printed 117): "Research needs to be done to quantify this
   effect. We need a function for NFS similar to the Knuth-Schroeppel function for the Quadratic Sieve, but which takes into account the size of the
   Galois group." (The effect: small primes that split completely.)
2. No systematic enumeration. Four forms are listed by hand for one number. No translation x -> x+k, no skew search, no search over the choice of
   multiplier (the "rewrite N as c1 (a^w)^d + c2" step on p.105 is done by hand).
3. Open question stated for the large-prime parameters over the region: "To this author's knowledge no one has investigated this possibility" (printed 117).
4. The author did not collect data to fit Omega(B): "Data on possibly optimal values of Omega(B) was not collected from earlier factorizations." (printed 114).

What this does not show is that a better SNFS polynomial exists. For a Cunningham number the form of f is forced by the algebraic structure of N,
so the room is in the choice among a handful of rewritings, in translation, and in skew. These papers give no measurement of that room.
Lenstra et al. add nothing here: F9 used one hand-chosen quintic and the paper does not mention any alternative. Confidence: high for what the papers
contain, medium for the statement "the gap is small", which is my judgement.

### Q2 (Karnin et al. and Gama et al.)

**2a. Karnin: the statement in a form that could be applied.** Map candidates to arms and one fixed unit of sample sieving to a pull.
* Arms: n candidate polynomials surviving the cheap stages. Pull: sieve one fixed work unit (for example one special-q, or one fixed batch of
  (a,b) cells) for candidate i; the reward X in [0,1] is the normalised relation yield of that unit. p_i is the mean over the population of units.
* Algorithm: Sequential Halving of Section 2.3 with total budget T pulls.
* Guarantee (Theorem 4.1): P[chosen arm is not the best] <= 3 log2 n * exp(-T / (8 H2 log2 n)), H2 = max_{i>=2} i / Delta_i^2.
* Check on a small instance (`D4_toy_checks.py`, K2): n = 8, p_1 = 0.5, p_i = 0.45 for the others (Delta = 0.05), so H2 = 8/0.0025 = 3200.
  The bound is below 1 only for T >= 1.7e5 (9 exp(-T/76800) = 1) and reaches 0.05 at T = 398,819 pulls (49,852 per arm). Simulation (4000 repeats): error 0.54 at
  T = 800, 0.24 at 3,200, 0.021 at 12,800, 0/4000 at 51,200. So the bound is conservative by at least a factor 31 in budget at the 5% level. The
  algorithm is far better than the bound; the bound cannot be used for budgeting.
* A statement that looks wrong: page 2 says "It is not difficult to prove that the ratio H~ := H/H2 has 1 <= H~ <= ln 2n" with H = sum_{i>=2} Delta_i^-2.
  With all gaps equal, H = (n-1)/Delta^2 and H2 = n/Delta^2, so H/H2 = (n-1)/n < 1 (K1 in my script: 0.75, 0.875, 0.984 for n = 4, 8, 64). The
  inequality is true if H includes the best arm with Delta_1 := Delta_2, as in Audibert et al. It is a harmless off-by-one in the text, and it does
  not affect Theorem 4.1, which uses H2 only. Lemma 4.3 also uses i_r = n/2^(r+2), which is below 1 in the last round. The authors say "It is easy to
  verify that the analysis holds for any n"; I did not re-derive that boundary case.

**2b. Karnin: assumptions that fail for NFS candidates.**
1. Reward model. The pulls must be independent, identically distributed, bounded in [0,1]. Relation yield per special-q is a count with a mean that
   depends on q (decay with q) and on the number of roots, and its tail is not bounded. Rescaling by the largest possible yield shrinks every
   Delta_i, and H2 grows with the square of the range. Hoeffding (Lemma 4.2) is the only concentration tool in the paper. There is no variance-based bound.
2. The goal. The theorem is about the exact best arm. For NFS we want a near-best candidate; many candidates differ by 1-3% in E, which makes H2
   huge and the bound empty. The paper treats an epsilon-best arm only in the fixed confidence setting (Theorem 3.2), and says for the fixed-budget
   case only "Some of our results can be readily extended to this setup; we defer details to the full version of the paper" (footnote 1, PDF 2).
3. Costs. A pull costs one unit for every arm. A candidate with a different skew or size has a different time per special-q. The bound counts
   pulls, not seconds, and the paper has nothing for unequal costs.
4. Independence between arms. The proof does not need arms to be independent of each other. Lemma 4.2 is Hoeffding on the difference of two arms'
   means and Lemma 4.3 uses linearity of expectation. Common special-q across arms would make the pulls positively correlated, which should reduce
   the variance of the difference. That is my reading of the proof; the paper does not say it. What the proof does need is independence of the pulls of
   one arm. Sieving the same special-q twice, or overlapping (a,b) cells, breaks that. Also, many candidates are near-duplicates (same stage-1 hit,
   rotations, translations). They create many arms with Delta_i near 0, which makes H2 large for no benefit.
5. A stream, not a set. Sequential Halving needs all n arms at the start. Stage 1 generates candidates one after another, and the stopping question
   ("stop searching now") is outside this paper.
6. No prior score. The algorithm is oblivious: all arms start with the same budget. A cheap deterministic score with unknown correlation to the true
   mean is not in the model. Repeating a deterministic evaluation (size optimisation, root optimisation to a fixed effort) gives the same value, so it
   is not a pull. Halving applies to root optimisation only if effort can be increased in steps (multi-fidelity), which is not in this paper (see L6, Hyperband).
7. The constants: 3 log2 n and 8 make the bound loose (above).

**2c. Gama et al.: the cost model in a form that could be applied.** Eq. 7: T_extreme = (T_reduc + T_node * N) / p_succ. Map: one trial = generate a
candidate and compute its cheap score (cost c1, the analogue of T_reduc); the expensive exact evaluation (root optimisation to fixed effort, cost c2)
is run only if the cheap score passes a threshold with pass fraction a (the analogue of the pruning radius; T_node * N becomes a*c2); success = the exact
score is in the top fraction tau of the candidate population. Then

  expected cost per success = (c1 + a * c2) / P[Z >= z_tau and S >= s_a],

where S is the cheap score, Z the exact score, and s_a is the threshold that passes a fraction a. Gama's regime of "extreme pruning" corresponds to small a.

Toy with numbers (`D4_toy_checks.py`, G2 and G3): (S, Z) bivariate normal with correlation rho, tau = 1%, c2/c1 = 20.
| rho | best pass fraction a* | cost per success in units of c1 | gain over no filter (2100 c1) |
|---|---|---|---|
| 0.3 | 0.10 | 976 | 2.15x |
| 0.5 | 0.05 | 554 | 3.79x |
| 0.7 | 0.05 | 326 | 6.45x |
| 0.8 | 0.03 | 247 | 8.49x |
| 0.9 | 0.02 | 188 | 11.2x |
With c2/c1 = 100: gain 3.3x (rho 0.3), 6.9x (0.5), 13.5x (0.7), 19x (0.8), 27x (0.9). If a* is chosen assuming rho = 0.8 (a = 0.03) and the true rho
is 0.3, 0.5, 0.7, 0.9, the cost is 1234, 601, 327, 189 against the best 976, 554, 326, 188: the loss from a wrong rho is at most 26% in this range, and
the filter still beats no filter by 1.7x at rho = 0.3. At fixed budget (20,000 c1, c2/c1 = 20) the mean of the best exact Z among the evaluated candidates is
3.21 with no filter, and with the best pass fraction tested it is 3.55 (rho 0.3, a = 0.10), 3.83 (rho 0.6, a = 0.02), 3.95 (rho 0.8, a = 0.01), 3.98 (rho 0.9,
a = 0.01). The gain is 0.3 to 0.8 standard deviations of Z at equal cost. To turn that into a percentage of E one needs the standard deviation of E among
candidates, which is not in any of these papers. These numbers are a model: they assume a Gaussian joint law, equal cost per candidate, and independence
of candidates.

**2d. Gama et al.: assumptions that fail for NFS candidates.**
1. p_succ in Gama comes from geometry. Heuristic 2 says the target vector looks uniformly distributed relative to the reduced basis, which makes Eq. 6
   computable. For NFS the matching quantity is the joint law of (size score, root-optimised E), which nobody has published (L6) and which we do not have.
   Its tail is what matters, because a* is small. A Gaussian copula can badly misjudge the conditional tail.
2. The pruning bound is a necessary condition. Projections obey ||pi_k(v)|| <= ||v||, so pruning only loses the target when the radii are too tight, and
   the loss probability is computed from the same geometry. A size score is not a bound on E. It is a statistical predictor.
3. One hidden target against a maximum. Gama needs one specific vector. NFS needs the best of many, and near-best is acceptable. That makes success
   probability per candidate larger than in the lattice case, which favours pruning, but it changes what "p_succ" means (a quantile, not a hit).
4. Independent restarts. Gama re-randomises the basis, so each trial is a fresh draw (Heuristic 2 per trial). NFS candidates come in correlated families.
5. Equal cost per node. Gama's T_node is one constant. The cost of root optimisation depends on the candidate. Expected cost is enough if cost and score are
   independent, which is not shown.
6. The cost of tuning. Gama tunes R_k by random local search on Eq. 7 and says in Section 4 "In principle, this analysis can be used to optimize the choice
   of the bounding function in the pruning algorithm. However, we did not attempt to do that" (printed 264). The cost of tuning a filter is outside Eq. 7.
7. The numbers in the dimension 100 and 110 comparison are extrapolated baselines. They say nothing about NFS.

**2e. A combined toy (K3 in my script): sieve-stage selection with a noisy pull and a cheap prior.** 256 candidates, true value 1 + 0.10 Z, pulls with sd 0.30,
mean regret of the selected candidate relative to the best, with the cheap score treated as free:
| Pulls per arm on average | rho | uniform | Sequential Halving | top 25% by score, then uniform | top 25% by score, then Sequential Halving |
|---|---|---|---|---|---|
| 8 | 0.0 | 6.74% | 1.67% | 5.90% | 4.23% |
| 8 | 0.6 | 6.95% | 1.72% | 2.52% | 1.00% |
| 8 | 0.9 | 6.80% | 1.67% | 2.44% | 0.93% |
| 32 | 0.0 | 2.50% | 0.28% | 4.34% | 3.79% |
| 32 | 0.6 | 2.51% | 0.29% | 0.94% | 0.38% |
| 32 | 0.9 | 2.62% | 0.27% | 0.76% | 0.15% |
Reading: Sequential Halving alone beats uniform allocation by a factor 4 to 9 in regret (1,500 repeats, seed fixed). A free cheap filter plus Sequential
Halving beats Sequential Halving alone only when rho is high enough: at 32 pulls per arm it is worse at rho 0.6 (0.38% against 0.29%) and better at rho 0.9
(0.15% against 0.27%); at 8 pulls per arm it is worse at rho 0.3 (2.13% against 1.62%) and better at rho 0.6 (1.00% against 1.72%). It hurts badly at rho = 0
(3.79% against 0.28% at 32 pulls). The filter is more useful when the pull budget is small. That is
the point: the value of the cascade is set by rho and by the noise-to-spread ratio (0.3 / 0.1 here), and neither is known for NFS.

### Q3 (Which of the four leads do these papers inform, strictly)

* Lead 1 (exact lattice optimisation over cofactor c and skew): none of the four papers touches it. Silverman chooses among forms by hand, F9 used one
  fixed polynomial, and Karnin and Gama are about search allocation. Verdict NO. Confidence high.
* Lead 2 (adaptive stopping and a value-of-information cascade, with rho and the gain per tenfold effort): Karnin and Gama contain no NFS and no
  polynomial selection. They give two generic tools. (i) Eq. 7 gives the form of the cost-per-success objective for a filter threshold (my toy
  above). (ii) Sequential Halving fits the last stage only (sample sieving of the top few) and only when pulls are noisy and repeatable. Neither paper
  gives rho or any NFS number. Lenstra et al. (printed 341) do use short sample sieve runs to predict the relation count of a parameter choice,
  but not to rank polynomials. Verdict PARTLY at the level of general theory, NO for any NFS prior art. Confidence medium-high.
* Lead 3 (a predictor of real yield better than Murphy E, tested on a real siever, asymmetric bounds, sample sieving of the top few): Silverman's G is a
  plain smoothness model (no alpha, no E, no independence correction) and is not tested against measured yields beyond a qualitative remark ("This shape
  of this graph is in close agreement with that of Figure 3.1 in [7], which gives actual yields", printed 109). He does use asymmetric factor bases
  (k1 not equal to k2: for 3^125+1 the linear norm is near 10^43 b against 10^25, and Table 1 has 12^167+1), and Table 2 lists numbers of large primes
  per side. Lenstra et al. show a sample-sieve extrapolation, with the honest caveat that yield was easier to predict than cycle formation.
  Verdict NO for an E' type predictor, PARTLY for "sample sieving and asymmetric bounds are old practice". Confidence medium.
* Lead 4 (sieve region extended along the real roots of f): Silverman Section 2 is the closest prior art, and it goes only part of the way. It proves
  that the optimal boundary is a constant-probability contour (so a rectangle is not optimal), mentions the ridge in Graph #1 ("The ridges are regions where
  -a/b is close to a real root of g(x)"; the text says g, but the norm in question is f's, so I read it as a typo), and then says that for the region he
  derives the roots do not matter: "When f(x) does have a real root, the value of Omega(b) that satisfies (2.9) lies sufficiently far from a/b that the real
  roots make no difference." (printed 112). So the spike idea is not in the paper, and the paper dismisses it for the SNFS parameters it considers (b up to
  1.5e6, Omega from 16M to 50M, so a/b of the ridge is about 1.1 and always inside). It leaves open the case where the ridge is outside the central interval
  (large root, small skew-adjusted Omega). Lenstra et al. centre the a-interval "roughly at 8^(1/5) b", say "the fact that centering it at 0 would have been
  better did not bother us", and report that halving the interval costs 15% of yield per b, which is evidence that the tails of the region add yield slowly.
  My check with Silverman's own G (no large primes, signed a, `D4_ridge_check.py`): for f = x^5+2 and for f = 4x^5+1 at the yield of the 2^617+1 rectangle,
  the full superlevel set has 0.969-0.974 of the area of the best rectangle (a 3% gain), and the thin spikes along the real root outside the central
  interval make up 3.3-4.0% of the area. The spike runs on to the end of my b range (1e7) as a strip of width about 3e4. The result is stable between grids
  of 1e4 and 2.5e3 in a. This is a model without large primes and without a per-row start-up cost, and the real rectangle (4e7 x 2e6) is 40-65% larger than
  the model's best rectangle, so the model is not calibrated. Verdict PARTLY (the principle of a superlevel-set region is there; the spike is not,
  and the author says it does not matter in his regime). Confidence medium. The size of the gain for GNFS polynomials is open.

## 5. Measurement questions and contradictions

### Measurement questions for implementation agents
1. The joint law of (size score S, root-optimised E) for at least 200 candidates per size, kept as a table. From it compute the conditional success
   table P[E in top tau | S in top a] for tau = 1% and 5%, not only the overall correlation. Eq. 7 needs this table, and my toy shows the optimal a* moves
   from 0.10 to 0.02 as rho moves from 0.3 to 0.9.
2. The standard deviation of E (in percent) among the candidates that reach root optimisation. Without it the gain in "Z units" cannot be turned into a gain in E.
3. The per-special-q relation count for the top 10 candidates: coefficient of variation, a tail index, and the dependence on q. This sets the noise-to-spread
   ratio of a sample-sieve pull (0.3/0.1 in my toy is a guess), and tells whether Hoeffding-type bounds (bounded in [0,1]) are even the right language.
4. Time per special-q across candidates (is cost independent of E?) and the cost c1 and c2 per stage on the GPU.
5. Yield against a-interval length on our siever, one candidate, 2-4 lengths. Lenstra et al. measured 15% loss for halving, in 1990 with different
   parameters. This calibrates the tails of the region and tells whether Lead 4 has any room (cheap).
6. A direct test of Silverman's G against measured yield per cell across the region, including the ridge near the real root of f. If G is wrong by a
   factor of 2 near the ridge, the spike result changes.

### Contradictions and corrections to earlier claims
* CONSTRAINTS_SUMMARY, lead 4 (C5): "a region extended along the real roots of f could save up to about 34% of area ... a rectangle gets 0.77-0.78 of its yield
  at equal area (model)". Silverman's own text says the real roots make no difference for his region (printed 112), and his measured gain over rectangles
  is 15-17% for a confounded comparison. In his smoothness model I get 0.97 (a 3% gain) for the best level set against the best rectangle. The models
  differ and I do not know the C5 model; this should be reconciled before any work is done on this lead. The two claims do not directly contradict
  each other, because Silverman's G has no large primes and C5's model is not known to me.
* L6, "the log log factor is necessary when gaps are unknown": Karnin et al. (PDF 8) say only "We do not believe that this gap can be removed algorithmically;
  in fact, even in a very simple MAB problem with merely two arms, it is not clear how this can be accomplished without prior knowledge of the underlying
  parameters." That is a fixed-confidence statement and is not a proof. The fixed-budget bound for Sequential Halving has no log log term. It has H2 and log2 n.
* L6, "the cost of tuning the coefficients is itself a published quantity (Aono)": Gama et al. themselves tune with random local search on Eq. 7 and do not give
  a tuning cost (Section 5.2). Not a contradiction, but the original paper does not supply the number.
* L6 reports GNR's 1.38e9 CPU years next to 62.12 CPU days as a speed-up; the paper's own wording is "it would have taken", an extrapolation (agrees with L6's note).
* L3 says no published gain exists for SNFS-specific polynomial tuning; consistent. Silverman gives two gains (15-17% and 5.6x) but neither isolates the polynomial.
* PDF_INDEX_A: Silverman sieve-region section is PDF 4-10 (printed 108-114), not "PDF p3-6". Lenstra's section 5 is PDF 19-22 and section 6 PDF 22-26, as the index says.
* Silverman internal inconsistencies: abstract 15% against body 17%; "five digits larger" (note 5, printed 122) against Table 1 digits 185 and 181 (four);
  "g(x)" for "f(x)" near Graph #1. None changes a conclusion.
* Silverman Theorem 2.2 is a first-variation (stationarity) condition for a single symmetric interval per b. It is not a proof of global optimality, and it
  does not cover a region that is disconnected in a (a central interval plus ridge spikes). He remarks (printed 111) that G(b,Omega) and G(b,-Omega) are almost
  equal, which is the justification for the symmetry assumption, and says that numerical experiments with different upper and lower bounds showed "very little observable difference". No data is shown.

### Open, future-work and "we do not know" sentences found
* Silverman (printed 114): "Acquiring optimal values for B and Omega(B) from experience will require CPU resources not available to this author."
* Silverman (printed 117): "Research needs to be done to quantify this effect. We need a function for NFS similar to the Knuth-Schroeppel function for the Quadratic Sieve,
  but which takes into account the size of the Galois group."
* Silverman (printed 117): on varying the number and size of large primes over the region, "To this author's knowledge no one has investigated this possibility."
* Silverman (printed 112): "Getting an analytic estimate for the improvement given by the optimal sieve region would require a second main term in the theorem of Canfield, Erdos and Pomerance".
* Silverman (printed 117): "The size of the matrix is not very predictable as a function of large prime parameters".
* Lenstra et al. (printed 343): "Still, we cannot be certain that this would have given rise to the same number of cycles." (about the cheaper parameter set).
* Lenstra et al. (printed 341): "It is, however, hard to predict how many partials are needed to produce a given number of cycles."
* Lenstra et al. (printed 328): "It remains to be tested whether for numbers in realistic ranges the number field sieve beats the quadratic sieve, if one does not restrict to special classes of numbers like Fermat numbers and Cunningham numbers." (text layer, lightly garbled)
* Karnin et al. (PDF 8): "We do not believe that this gap can be removed algorithmically". Also PDF 2, footnote 1: results for several best arms "we defer details to the full version of the paper".
* Gama et al. (printed 260, PDF 5): "We expect extreme pruning to improve the performance of lattice reduction algorithms [32,13], but we leave it to future work to assess its precise impact."
  And (printed 264, PDF 9): on optimising the bounding function with the analysis, "we did not attempt to do that".

## 6. New ideas (unverified)

* Sequential Halving over candidates with a common set of special-q for all arms (paired design). Why: the proof of Lemma 4.2 suggests that positive correlation between arms
  reduces the variance of the difference, so fewer pulls may be needed; not tested.
* Use Eq. 7 as the objective to set the size-score cut for root optimisation, with the table of measurement question 1. Why: it prices the cut by cost per good candidate instead of
  by a fixed top-k; the toy shows the gain is 2x to 11x per good candidate at c2/c1 = 20 over no filter, and the choice is not very sensitive to rho.
* Treat Silverman's open sentence on varying the number and size of large primes over the region as a GPU question: near the origin the norms are small and false hits
  dominate cofactor work; a lower LP bound there could cut cofactorisation time. Why: cofactorisation is a large share of time on a GPU siever.
* Measure Silverman's G (without alpha) against Murphy-style E on our siever, cell by cell, as a cheap baseline before E'-type predictors. Why: it separates the effect of
  the local root density from the effect of norm size.
* A line siever pays a start-up cost per row, so a thin spike along a root costs about as much per row as a long interval. A special-q lattice siever may make a root
  spike cheap, because the (i,j) region is mapped linearly. Why: this would decide whether the 3% in my model is reachable at all; not checked.
* Gama's observation that an idea like extreme pruning "is one of the underlying ideas in Lenstra's elliptic curve factoring method" (printed 259) points to a different
  use for us: many cheap low-probability trials with restarts, the same shape as running many cheap candidate generators. Why: it is a way to phrase the C8 allocation problem; no new result.
