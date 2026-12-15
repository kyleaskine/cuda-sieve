# L7: Fast alpha kernels for NFS root optimisation

## 1. Question

For a polynomial pair (f, g) and a linear rotation f_{u,v} = f + (u x + v) g, the expected number of roots of f_{u,v} modulo a prime power p^e depends only on (u, v) mod p^e. The alpha value alpha(f_{u,v}) is a sum over primes p of such local terms. The cost centre of root optimisation is searching a large box of (u, v) for the best alpha. This report asks which algorithms are published for that search (root sieve, sublattices, CRT, lattice sieving of the (u, v) plane, float versus exact arithmetic, memory layout, parallelisation, GPU ports), what they cost, which cross-discipline ideas fit the structure "sum over primes of a function of (u, v) mod p", and whether any such idea is already published.

## 2. Summary answer

1. Murphy's root sieve (thesis 1999, p.84; Bai-Brent-Thome Algorithm 1) fills a U x V array by, for each prime power p^e <= B, each x mod p^e and each u mod p^e, solving for v mod p^e and adding the p-valuation contribution to all slots congruent to (u, v). Cost O(UV B / log B), dominated by the UV term. Read: full text of the Bai-Brent-Thome paper, and thesis pp. 84-86 (read as page images).
2. Bai-Brent-Thome "faster root sieve" (arXiv 1212.1958, Algorithm 2) removes the prime-power loops for primes p not dividing the discriminant. For each x mod p it computes one u-bar with u-bar g^2(x) = f(x) g'(x) - f'(x) g(x) mod p; for every u != u-bar, the root contributes simply p/(p^2-1) to the slot (u, v(u)). Only the one u-bar slot needs a lift. Cost about UV sum_{p<=B} (log B)/(log p) versus UV sum_p 1 for the naive form; at B=200 this is 2705 versus 46 "operations" in their count. Their asymptotic is still O(UV B / log B), so this is a constant-factor saving, not a complexity change. Their count for B = 200 is about UV * sum_{p<=B} (log B)/(log p) = 2705 operations for Murphy's form versus UV * sum_{p<=B} 1 = 46 for Algorithm 2 (Section 5 of the paper). Read: full text.
3. Two-stage method (Bai-Brent-Thome Section 5): stage 1 picks a rotation (u0, v0) mod M = product of small prime powers p_i^{e_i} by CRT over per-prime good (u_i, v_i) lists (either a root sieve of the pair matrix of size (prod p_i^{e_i})^2 or a p^2-ary lifting tree per prime power). Stage 2 root-sieves the sublattice (u0 + gamma M, v0 + beta M), (gamma, beta) in Z^2, for larger primes. Because the sublattice has one point per M^2 box points, the sieve array shrinks by a factor of about M^2. Read: full text. This is the closest published analogue to the user's "best residue classes modulo first primes plus CRT" structure.
4. The Kleinjung 2008 slides (CADO workshop, 30 pages, read as images) give a collision-based method for finding l, m with l^2 | N - m^d and small remainder: generate pairs (p, i) with p^2 | N - (m0+i)^d, sort by i, and output l = p1 p2 for each collision. Cost O(M log M / (P log P) + P/log P) per their analysis. This is structurally an incidence count of points in F_p^2-like pairs (p, i) sharing a residue class in i, and it is the one published "incidence/collision" method I found for polynomial selection. It is for size/Kleinjung-1 style generation, not for the alpha box search.
5. No published GPU implementation of root optimisation or alpha search was found. The only NFS GPU work found is Miele-Bos-Kleinjung-Lenstra CHES 2014 (cofactorisation on a GTX 580; total time 2961 s to 2564 s and 1602 s to 1300 s in two settings per the CATREL slides). Confidence the GPU gap is real: medium (search-based, not exhaustive).
6. Published numbers for polynomial selection cost: the RSA-768 factorisation announcement (search snippet only) gives about 20 core-years for polynomial selection at BSI in 2005 and another 20 core-years at EPFL in 2007, with no separate root-optimisation figure. A Korean CADO-NFS paper (secondary, unverified) says root optimisation is about 90% of total polynomial-optimisation time.
7. Murphy's alpha for the rational side is alpha(F) = sum_{p<=B} (1 - q_p p/(p+1)) log p/(p-1) for unramified p, where q_p is the number of roots of F mod p (thesis p.49 eq. (3.10)-(3.11), read as image; Bai-Brent-Thome Section 2.3 after eq. (4)). For ramified p, BBT state that counting roots mod p is not enough and prime-power counts are needed.
8. Confidence: high on the Murphy and Bai-Brent-Thome algorithms (read). Medium on the absence of published GPU or FFT/character-sum alpha search (search only, not exhaustive). Low on CADO's exact float/integer implementation (source fetch failed, 404 on the raw GitHub path).

## 3. Sources

**S1. Bai, Brent, Thome, "Root optimization of polynomials in the number field sieve", arXiv:1212.1958 (Dec 2012); Math. Comp. 84 (2015) 2447-2457; also IACR ePrint 2012/691.** URLs seen: https://arxiv.org/pdf/1212.1958 (read as page images, 12 pages); https://eprint.iacr.org/2012/691 (abstract only). Read-status: full text (arXiv version). What matters:
- Section 3 "Root sieve", Algorithm 1 (Murphy's root sieve, complexity UV B/log B), Algorithm 2 (faster root sieve using u-bar), and the operation counts (2705 vs 46 for B=200).
- Section 5 "A two-stage method": CRT combination of per-prime rotations, sublattice (u0 + gamma M, v0 + beta M), Algorithm 3 for multiple roots, memory bound p^{2e} versus depth-first lifting tree (memory usage often smaller than a sieve array of size p^{2e}).
- Remark 5.1: "we may want to tune the parameters ... We can run a test root sieve in short intervals. The set of parameters which generates the best score is then used." This is an empirical parameter-tuning statement.
- Numbers: no timings or hardware in the arXiv version (the 12 pages contain no experiment section). The ePrint abstract mentions no timings. The Math. Comp. version is not retrieved, so it may differ; open item.
- Proven: Hensel-based lift counts (Lemma 2.2, eq. (4) for expected p-valuation nu_p = n_p p/(p^2-1)). Heuristic: expected valuation under uniform random integers (Section 2.3).

**S2. Murphy, B. A., PhD thesis, ANU, July 1999, "Polynomial selection for the number field sieve integer factorisation algorithm".** URL seen: https://maths-people.anu.edu.au/brent/pd/Murphy-thesis.pdf (read as page images, pages 49, 70-73, 84-86 by thesis numbering). Read-status: partial, from page images; not read end to end. What matters:
- p.49 eq. (3.13) and below: alpha = sum_{p<=B} [1/(p-1) - cont_p(v)] log p. Table 3.3 gives actual vs expected cont_p for p<100 for P11 (alpha definitions for f and F).
- p.70-73 (Chapter 4 "Modelling Yield"): yield estimate X_f approx (|I|/K) sum over K sub-intervals of rho(u_f(x)) + (1-gamma) rho(u_f(x)-1)/log f(x), with u_f(x) = (log f(x) + alpha(f))/log B. Estimated vs actual yield within 4-17% for tested polynomials (Table 4.8). Numbers: K = 10^5, B = 1.6e6 and 2.7e6 for 105-107 digit factorisations (EMPIRICAL).
- p.84-86 (Chapter 5, "Finding Good Polynomials"): Step 3 is the sieve-like search over (j1, j0) with f + (j1 x - j0)(x - m); for each small p and each j1 the j0 solutions of f(l) = 0 mod p^k are solved, and cont_p is recorded in an array of length p^k. Step 5.2.1 ranks polynomials by E(F1, F2) = sum_K rho(u_F1(theta_i)) rho(u_F2(theta_i)) with K = 1000 directional samples. Note 5.2.2: ranking independent of B "in practice".
- p.84 quoted: "the values in the j1, j0 array approximate alpha(F_{j1,j0}) over the small primes considered" (this is the thesis root sieve, Algorithm 1 in S1).

**S3. Kleinjung, T., "Polynomial Selection", talk at CADO workshop 2008, slides (30 pages).** URL seen: https://members.loria.fr/EThome/cado2008/slides/kleinjung.pdf (read as page images, pages 1-20 of 30). Read-status: full for read pages (1-20); pages 21-30 not read. What matters:
- Skewness s: minimise max |a_i| s^{i - d/2} (slides p.5-6), and the "polynomials with large skewness" construction f = x^4 + a3 x^3 + ... with g = lx - m, N = m^4 + a3 l m^3 + ... (p.10-13).
- Collision method for l, m with l^2 | N - m^d (p.17-18): set m0 = N^{1/d}, m = m0 + i, i in [-M, M]; set l = p1 p2 with p_i in P = [P, 2P]; generate (p, i) with p^2 | N - (m0+i)^d; sort by i; each collision (p1, i), (p2, i) with p1 != p2 gives l = p1 p2, m = m0 + i.
- Analysis (p.18-20): number of pairs approx M/(P log P), number of collisions approx M/(4 P^2 (log P)^2), cost O(M log M / (P log P) + P/log P), result |a_{d-2}| approx dM m0/P^4 scaled.
- Slide 12 says "How can we find such polynomial pairs (with cost << 2^64)?" This is a stated open problem in the talk.
- No timings or hardware in the read pages.

**S4. Bai, S., PhD thesis, ANU 2011, "Polynomial selection for the number field sieve".** URL seen: https://maths-people.anu.edu.au/~brent/pd/Bai-thesis.pdf (read first 3 pages only: dedication, acknowledgements; table of contents not reached). Read-status: snippet only for the chapter contents. Per search snippets: Section 6 covers root optimisation and Hensel lifting; a later chapter covers lattice reduction for polynomial selection. Open: read the thesis chapter 6 and its experimental section (need page offset; the PDF is about 150 pages).

**S5. Barbulescu, R., Lachand, A., "Some mathematical remarks on the polynomial selection in NFS", arXiv:1403.0184.** URL seen: https://arxiv.org/pdf/1403.0184 (fetch returned binary; saved file not read). Read-status: search snippet only. Per snippet: rigorous definition of alpha(f) and a statement that alpha is computed from root counts modulo prime powers. Open: read section defining alpha.

**S6. Kleinjung, T., "On polynomial selection for the general number field sieve", Math. Comp. 75 (2006).** URL seen: https://www.ams.org/journals/mcom/2006-75-256/S0025-5718-06-01870-9 (landing page only). Read-status: title only. Per the 2008 slides (S3), the topics there include the reduction to a monic algebraic polynomial; I did not read the 2006 paper.

**S7. Miele, Bos, Kleinjung, Lenstra, "Cofactorization on Graphics Processing Units", CHES 2014.** URLs seen: https://core.ac.uk/download/148009064.pdf (search snippet); https://www.iacr.org/workshops/ches/ches2014/presentations/0925_Session_07/0925_Session_07_1.pdf (search snippet); CATREL slides https://www.lix.polytechnique.fr/~guillevic/catrel-workshop/Andrea_Miele_CATRELworkshop.pdf (search snippet). Read-status: snippet only. Per snippets: GPU cofactorisation on a GTX 580 (one thread per candidate pair, kernels per polynomial value); total times 2961 s to 2564 s and 1602 s to 1300 s in two large-prime settings; conclusion that GPUs help post-sieving and that power needs weighing. Not root optimisation.

**S8. CADO-NFS polyselect source (ropt_stage2.c, twocubics.c).** Search snippets point to polyselect/ropt_stage2.c (ropt stage 2, a "root sieve" on the j-line with multiple-root lifting) and twocubics.c. Read-status: snippet only. The raw GitHub fetch returned 404 and a DragonFly cross-reference returned a certificate error. Open: read polyselect/ropt_stage2.c for the float vs integer alpha, heap, and data layout.

**S9. Guillevic and co-authors on alpha for tower NFS (search snippet).** Per search: a C implementation of alpha for NFS in cado-nfs is mentioned. Read-status: snippet only.

**S10. Barbulescu/Lachand arXiv:1408.0718 "Improvements to the number field sieve for non-prime finite fields"** (search snippet): defines E(f,g) as a sum over sample points of smoothness-function products, maximised over small linear combinations. Read-status: snippet only.

**S11. McGuire, Robinson, "A New Angle on Lattice Sieving for the Number Field Sieve", arXiv:2001.10860** (already indexed in research/lit/PDF_INDEX.md as T2 entry 21, not reread here). Search snippet: reports alpha of -3.6 and -12.6 for its two polynomials and ranks by a 3d Murphy E score on CPU. Read-status: snippet only in this session.

**S12. Coxon, "Montgomery's method of polynomial selection for the number field sieve", arXiv:1412.6011.** URL seen: https://arxiv.org/pdf/1412.6011 (fetch returned binary; saved, not read). Read-status: snippet only. Per snippet: objective is to minimise the size of values over the sieving pairs.

**S13. Bai, Brent, Thome: Math. Comp. 84 (2015) 2447-2457 version (AMS landing page).** Read-status: abstract/title only.

## 4. Open problems and "no analogue known" statements

- Kleinjung 2008 slides, p.14 (quoted): "How can we find such polynomial pairs (with cost << 2^64)?" This is a stated open problem for the large-skewness construction; it is about generation, not about alpha search.
- Kleinjung 2008 slides, p.20: "How can we reduce this further?" (storage for the factor base, lattice sieving; not alpha).
- Bai-Brent-Thome arXiv 1212.1958, Section 5.1 Remark 5.1: tuning of the parameter set (p_i, e_i, M) is done "by trying several sets of parameters" and a test root sieve; no analytic optimum is given. This is an empirical, not an open-problem, statement, but it marks where a bound-based search would plug in.
- Bai-Brent-Thome Section 3: "The straightforward way is ... impractical since the permissible bounds on U, V are often huge." Motivation for sieving, not a formal open problem.
- Murphy thesis p.72 (Section 4.2.3, quoted): "We conclude that the approach described in Section 4.2.2 to estimating yield is useful." This is a yield-model statement with no optimality claim.

## 5. Closest existing work to the cross-discipline ideas

- Incidence counting over lines in F_p^2. The root sieve is exactly this in disguise: for fixed p and x mod p, the condition f(x) + (ux + v) g(x) = 0 mod p is a line in the (u, v) plane over F_p (Bai-Brent-Thome Section 3, Algorithm 2 lines 3-5: "compute v such that f(x) + u x g(x) + v g(x) = 0 mod p"). For each x there is one line, and the alpha contribution is a sum of indicator functions of lines. Algorithm 2 is the "points-on-lines" counting with the one tangent direction u-bar handled separately (the tangency is the discriminant-like condition u g^2(x) = f g' - f' g). This identifies the published structure; no paper I read uses FFT or a finite-geometry bound on the total.
- Kleinjung 2008 collision method (S3) is the published incidence/collision approach for generation.
- Radon-transform or FFT over (u, v): not found in NFS literature. Each prime contributes a function on (Z/p^e)^2 that is a sum of line indicators, so its 2D DFT is supported on the dual lines; the full alpha sum is therefore a sum over primes of 2D convolutions with line-indicator kernels. A search for this as an FFT method returned nothing (search only).
- Hierarchical or branch-and-bound with an upper bound from the first primes: the two-stage method (S1 Section 5) is a crude form, choosing a lattice coset by small primes and sieving the rest. The branch-and-bound form (prune a coset when its partial alpha plus the best possible remaining contribution exceeds the current best) is not published as far as I found.
- Kloosterman/character-sum viewpoints: not found for NFS root counts.
- Lattice-point enumeration with pruning: Bai thesis chapter on lattice reduction for polynomial selection exists (S4, snippet); I did not read it.

## 6. Excluded sources

- DragonFly cross-reference of CADO ropt_stage2.c: fetch refused (TLS name mismatch); not used for claims.
- arXiv 1212.1958 webfetch summary attempt: returned binary; the content was read instead from the saved file, not from the summary.
- Korean CADO-NFS paper (koreascience JAKO201621650895675): secondary source for the "90% of time in ropt" claim; excluded from the summary as unverified.
- Core/ECM and cuda-mpqs pages: not about root optimisation or NFS alpha; not used.
- The Register 2010 article on RSA-768 effort: conflicts with the announcement's core-year figure; the announcement is used.

## 7. Wanted PDFs I could not open

- T0: none. The Bai-Brent-Thome arXiv PDF covers the algorithms.
- T1: Bai thesis, "Polynomial selection for the number field sieve" (ANU 2011). Citation: S. Bai, PhD thesis, ANU, 2011. URLs seen: https://maths-people.anu.edu.au/~brent/pd/Bai-thesis.pdf. Want: chapter 6 (root optimisation) and its experimental section (times, hardware, CRT parameter choices, memory). Filename: research/lit/pdf/bai-2011-polyselect-thesis.pdf.
- T1: Murphy thesis full read, chapters 3, 5 (root sieve and the "j1, j0" sieve, p.84-86 in thesis numbering). URL: https://maths-people.anu.edu.au/brent/pd/Murphy-thesis.pdf. Want: exact alpha convention for prime powers and its cost; the remaining E-function sampling details. Filename: research/lit/pdf/murphy-1999-polyselect-thesis.pdf (already seen as page images; full text needed for citation-grade claims).
- T1: Kleinjung 2008 slides pages 21-30 (CADO workshop). URL: https://members.loria.fr/EThome/cado2008/slides/kleinjung.pdf. Want: whatever is on p.21-30 (possibly root optimisation timings). Filename: research/lit/pdf/kleinjung-2008-polyselect-talk.pdf.
- T1: Bai, Brent, Thome, Math. Comp. 84 (2015) version. URL: https://www.ams.org/journals/mcom/2015-84-295/S0025-5718-2015-02926-3 (landing page only) and https://maths-people.anu.edu.au/brent/pd/rpb254.pdf (not fetched). Want: any experimental section that the arXiv version lacks. Filename: research/lit/pdf/bai-brent-thome-2015-rootopt-mc.pdf.
- T2: Barbulescu, Lachand arXiv:1403.0184 (rigorous alpha). URL: https://arxiv.org/pdf/1403.0184. Filename: research/lit/pdf/barbulescu-lachand-2014-polysel-remarks.pdf.
- T2: Coxon arXiv:1412.6011 (Montgomery's method). URL: https://arxiv.org/pdf/1412.6011. Filename: research/lit/pdf/coxon-2014-montgomery-polysel.pdf.
- T2: CADO-NFS polyselect/ropt_stage2.c source (code, not PDF). URL pattern: https://github.com/cado-nfs/cado-nfs/blob/master/polyselect/ropt_stage2.c (raw 404 seen with the path above; use the repository). Want: float vs integer alpha, heap, lattice enumeration.
- T2: Miele, Bos, Kleinjung, Lenstra CHES 2014 (GPU cofactorisation) full PDF: https://core.ac.uk/download/148009064.pdf. Filename: research/lit/pdf/miele-2014-gpu-cofactorization.pdf. Want: GPU kernel layout and timings, for comparison only.
- T3: Kleinjung 2006 Math. Comp. full text. Filename: research/lit/pdf/kleinjung-2006-polyselect.pdf.

## 8. Questions the implementation agents should answer by measurement

1. Algorithm 2's saving (Bai-Brent-Thome): for the local (u,v) grid used by our ropt, how many slot updates per prime does the u-bar form save versus the naive per-(u,v) form? Measure at U = V = 2^10 for B in {100, 200, 1000}.
2. CRT stage (Section 5.1): with M = product of the first k prime powers and a sublattice stride M, what fraction of the box is discarded by the u0 > U test, and how does stage-2 slot count scale with M? Measure for k = 3, 4, 5.
3. Float versus integer alpha: does summing log p / (p-1) terms in float32 change the ranking of the top 100 (u,v) candidates versus float64 or exact rational sums? Measure rank correlation and the ranking of the true best.
4. Branch-and-bound pruning (not in the literature): with the first primes fixed, what is the empirical bound gap (max possible remaining contribution minus the actual remaining contribution) for B = 200 and the top-N cosets? This decides whether pruning by an upper bound from small primes saves more than the CRT stage.
5. Memory layout: compare row-major vs (u-bar, v) blocked layout for the per-prime line updates on the RTX 3070 (cache hit rate; the update is a sum of line indicators, so strided writes are the likely bottleneck).
6. GPU port: the line updates for each x in F_p are independent across x for fixed p; measure a kernel that assigns one thread per (x, u-bar) with atomic adds against a per-(u,v) float array, versus a kernel per (u,v) tile. Report time per box and atomic conflict rate.
7. FFT check: for a single prime p, is the 2D DFT of the line-indicator sum (sum over x in F_p of 1_{line_x}) cheaper than direct accumulation at the box sizes we use? Expected no for small p; measure the crossover prime.
8. Verify the claimed Murphy/Bai-Brent-Thome asymptotics with our own timing: time versus UV for fixed B, and time versus B at fixed UV; the slope should match UV B / log B if the implementation is in the same regime.
