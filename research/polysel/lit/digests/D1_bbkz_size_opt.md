# D1: Bai, Bouvier, Kruppa, Zimmermann, "Better polynomials for GNFS" (Math. Comp. 85, 2016) and Bouvier's thesis, chapter 3

Written 2026-12-09 by a digest agent. Page numbers: for the paper (HAL preprint, 13 PDF pages) the PDF page is the printed page plus 1
(PDF page 1 is the HAL cover). For the thesis (French, 130 PDF pages) the PDF page is the printed page plus 6. All "log" values in the
paper are natural logarithms (checked: exp(100.02 - 94.91) = 165.7, which the paper calls "about 166"). 1 nat = 1.4427 bits.

## 1. What the paper does, and what I read

The paper adds one integer degree of freedom to GNFS size optimisation, the "multiplier" l (thesis: "multiplicateur c"). A polynomial pair
with Res(f,g) = l*n is allowed instead of only Res = n. The pair is found by LLL on a 5-dimensional lattice (d = 6) at a fixed skewness s,
followed by the usual local descent. Translations that feed the lattice step come from a new resultant-in-q heuristic. The tests are on
105 raw degree-6 polynomials for RSA-768, 5795 raw degree-5 polynomials for RSA-512, ten raw RSA-896 polynomials, and two RSA-1024 pairs.
It reports a polynomial for RSA-768 with higher Murphy E than the one used for the record (E +3.3 percent and +5.6 percent; sieve test +7 and
+5 percent relations per special-q). The RSA numbers are only the authors' test data. We do not use them as inputs.

Read status:
* Paper, all 13 PDF pages: read in full (pdftotext, every page, including tables, the reference list and the author block).
* Thesis table of contents, introduction, section 2.2 (polynomial selection overview): read in full.
* Thesis chapter 3 (printed 44-67, PDF 50-73): read in full. Sections 3.4.1 and 3.4.2 (geometric progressions, degree-3 pairs) were read
  but are not relevant to the leads. The appendix tables were skimmed (I recomputed norms from them).
* Thesis section 4.3 (the 180-digit discrete-log record, printed 74-75), the passage on polynomial selection: read. Rest of chapter 4: not read.
* Chapter 5 (filtering), chapter 1 (ECM): not read. There is no thesis chapter on polynomial-selection cost. The only cost numbers are the
  scattered ones in section 7 below.

## 2. The method, precisely

Setting: g = m2*x - m1 (linear), f of degree d (d = 6 in the text, "straightforward to generalize", any d >= 3 per paper section 3.3), common
root m1/m2 mod n, raw f from Kleinjung's algorithm (c_d, c_{d-1} small, c_{d-2} small-ish, c_{d-3}..c_0 about m1).

Quality models (paper section 2.1; thesis section 3.1.2):
* Size: log of the skewed L2 norm, 1/2 * log( s^{-d} * integral over the unit disc of F(s cos t, sin t)^2 r^(2d+1) dr dt ). For d = 6 this is
  1/2 * log( pi/7168 * Q(c~) ) with c~_i = c_i * s^(i-3) and Q the quadratic form of equation (2.2) (diagonal 231,21,7,5,7,21,231 and positive
  cross terms 42 c0c2, 14 c0c4, 10 c0c6, 14 c1c3, 10 c1c5, 10 c2c4, 14 c2c6, 14 c3c5, 42 c4c6). The skewness is the s that minimises it (roots
  of a degree-d polynomial in s^2).
* Combined score: log L2 norm + alpha(F). Murphy E: average of rho((log|F|+alpha_F)/log B1) * rho((log|G|+alpha_G)/log B2) over sample points on
  the boundary of the sieve region (paper (2.3); the paper's text writes y_i = r cos(theta_i), a typo for sin; the thesis (3.7) uses an ellipse
  with semi-axes r*s and r/s).

Classical size optimisation (paper section 3.1; thesis Algorithms 3.4 and 3.5). Translation f(x+k) with g(x+k); rotation f + (u3 x^3 + u2 x^2 + u1 x + u0)*g.
Rotation degree is at most d-3 because c_d, c_{d-1} are kept small. Resultant is unchanged.
* Local descent (thesis Algorithm 3.4, printed p. 55): state is (f, g), translation step k and rotation steps r_0..r_{d-3}, all starting at 1.
  Loop: try f(x+k) then f(x-k); for each i try f + r_i x^i g then f - r_i x^i g; accept a move if the norm (with optimal skew) drops. If anything improved,
  double that step, otherwise halve it (not below 1). Stop when no move improves and all steps are 1.
* Initial translations (paper 3.1.1; thesis Algorithm 3.5): c_{d-3}(k) of f(x+k) is a cubic in k. For each real root, take floor or ceiling,
  whichever gives smaller |c_{d-3}|, translate, reduce the lower coefficients by rotation, run local descent. Also run descent on the untranslated pair.
  Keep the best.

The new step (paper section 3.3; thesis section 3.3.3 and Algorithm 3.6, printed p. 58):
1. Fix a skewness s. Paper: "it thus suffices to consider a few values of s, say s = 10^3, 10^4, 10^5, 10^6" (printed p. 6). Also "If one wants the
   first vector of L to be not much larger than the last one in norm, one will take s <= (m1/c6)^(1/6)".
2. Build the lattice with basis vectors (as columns, coordinates scaled by s^i on the coefficient of x^i): v_f = (c_0, c_1 s, ..., c_d s^d) for f, and
   v_i = X^i * g = (..., -m1 s^i, m2 s^(i+1), ...) for i = 0..d-3. For d = 6 the lattice has dimension 5 inside R^7.
3. LLL-reduce. A short vector has the form (l*c_d, l*c_{d-1}, l*c_{d-2} + t m2, l*c_{d-3} - t m1 + u m2, ...), that is the polynomial
   l*f + (t x^3 + u x^2 + v x + w)*g after dividing coordinate i by s^i. l is any nonzero integer (thesis: "tout multiplicateur non nul"). Then
   Res(l f + ..., g) = l * Res(f,g) = l*n. I verified with sympy that Res_x(l f + (t x^3 + 3x^2) g, g) = l * Res(f,g) for linear g.
4. Thesis Algorithm 3.6 line 12: every reduced basis vector whose f-coefficient (l) is nonzero is passed on, not only the shortest. Each is polished by
   local descent (Algorithm 3.4, with translations and rotations of degree <= d-3).
5. Translations k fed into step 2 (paper section 3.4, thesis section 3.3.4). Rotation by t x^(d-3) with an integer t on top of l*f is the same as a
   rational rotation q = t/l on f. Put fhat = f(x+k) + q x^(d-3) g(x+k). For d = 6:
   chat_4(k) = 15 c6 k^2 + 5 c5 k + c4 + q m2 and chat_3(k) = 20 c6 k^3 + 10 c5 k^2 + 4 c4 k + q m2 k + c3 - q m1.
   (I verified both against f(x+k) + q x^3 g(x+k) with sympy.) Res_k(chat_3, chat_4) has degree 3 in q (verified with sympy; paper: "1 or 3 real
   roots"). For d = 5 the degree is 2 (thesis). Procedure: take the real roots of that resultant in q (if only one real root, also its extrema, paper:
   "experiments show that it is necessary to consider also extrema"). Approximate each by rationals (continued fractions, Farey, or all fractions with
   bounded denominator). For each rational q, the roots in k of chat_4 and chat_3 are close; round them. These k are the translations. Add k = i*10^j
   for small i, j ("helps to locate a few good values of k which are missed", paper 3.4.2).
6. For every (k, s): translate f and g, run steps 2-4, keep the polynomial with the smallest norm.
No bound on l, no number of rational approximations, no number of LLL calls and no running time are given. Nothing says how many (k, s) pairs are tried.

## 3. Is the optimisation exact?

No. Every layer is a heuristic or an approximation:
* LLL, not exact shortest vector. (In dimension 5 LLL is very often exact in practice, but the paper never checks.)
* The lattice norm is the Euclidean norm of (s^i c_i), a diagonal proxy. The real norm (2.2) has positive cross terms. The paper then adds local
  descent on the real norm, which patches the mismatch but is itself a local method.
* Skewness is a grid of four values, not optimised jointly with the lattice vector. The paper's own evidence that this is acceptable: "In practice the
  polynomial ... corresponding to the shortest vector is the same for a large range of skewness s" (printed p. 6, PDF p. 7). That is an observation, no data.
* Translation k comes from heuristic candidates (resultant roots, i*10^j), not from a search. The thesis admits the same for chat_3/chat_4.
* Direct evidence that the result is not optimal: RSA-896 raw polynomial #8 (printed p. 10). CADO-NFS 2.1 gives 79.36, the new algorithm 80.72, 1.36 nats
  worse, although l = 1 is inside the new search space. So the translation/skew/descent layers miss better points in at least 1 of 10 cases.
* The thesis says so in its conclusion (printed p. 65, PDF p. 71): "Les améliorations proposées pour le problème de l'optimisation de la taille ne
  permettent pas encore d'être sûr de trouver le minimum global. Pour cela, il faudrait regarder du côté des algorithmes d'optimisation globale."
  It then suggests the Lasserre moment method (SDP with integer variables) and dismisses it: no multiprecision integer SDP solver is known to the author.
* Also thesis printed p. 54 (PDF 60): "pour les degrés plus grands, c'est-à-dire d in {6, 7}, l'algorithme de descente locale est souvent bloqué dans des
  minima locaux éloignés du minimum global", and for d in {3,4,5} the local minimum is "souvent suffisamment petit".
  All the improvements "se basent sur l'idée d'utiliser l'algorithme de descente locale avec plusieurs points de départs assez éloignés".

So the method is "multi-start local descent where the starts come from a small lattice and a translation heuristic". It is not an exact lattice search.

## 4. All numbers, with baselines

Size score (natural log of skewed L2 norm; smaller is better).
| Data | Baseline | Result | Gain | Page |
|---|---|---|---|---|
| RSA-768, 105 raw d=6 | raw 80.75 (sd 1.00) | translation+descent (paper 3.1.1) 70.34 (sd 0.60); LLL+multiplier (3.3) 68.42 (sd 0.72) | 1.92 nats = 2.77 bits against 3.1.1 | paper Table 1, printed p. 7 |
| same, thesis | raw 80.75 | Algorithm 3.5 (translation+descent, thesis version) 69.84 (sd 0.56); Algorithm 3.6 68.42 (sd 0.72) | 1.42 nats = 2.05 bits | thesis Table 3.1, printed p. 58 |
| RSA-512, 5795 raw d=5 | raw 53.54 (sd 1.96) | CADO-NFS 2.1 50.43 (sd 1.49); new 49.36 (sd 0.62) | 1.07 nats = 1.54 bits; spread falls from 1.49 to 0.62 | Table 1 right, thesis Table 3.2 |
| RSA-896, 10 raw d=6 | CADO-NFS 2.1 82.34 mean | new 79.94 mean | 2.40 nats; worse in #8 by 1.36 | printed p. 10 |
| RSA-1024 | Lenstra et al. 2003 polynomial 100.02 | A1024 94.91 (re-optimised) | exp(5.11) = 166 on the algebraic norm | printed p. 10 |

Note that the "raw" baseline gives 10.4 nats to the classical method already, and the multiplier step adds 1.4 to 1.9 nats on top. The gain over
raw is 12.3 nats, so the multiplier step is about 12 to 16 percent of the total size reduction (1.42/12.33 and 1.92/12.33).

Murphy E, RSA-768 (B1 = 1.1e9, B2 = 2.0e8, area 2.362e18), after size AND root optimisation:
| Method | mean log L2 | mean alpha | mean E | mean E of "top 100" | source |
|---|---|---|---|---|---|
| plain local descent only (paper "Local optimization") | 80.65 | -7.777 | 3.37e-14 | 1.53e-13 | paper Table 2, printed p. 8 |
| Algorithm 3.5 (translation + descent), thesis | 71.86 | -7.019 | 8.60e-14 | 2.14e-13 | thesis Table 3.3, printed p. 60 |
| LLL + multiplier (paper 3.3 = thesis Alg 3.6) | 69.90 | -6.812 | 1.10e-13 | 2.53e-13 | both |
The paper's headline comparison (E 3.37e-14 to 1.10e-13, factor 3.26) uses plain local descent as baseline. Plain descent changes the mean norm only from
80.75 to 80.65 (compare Table 1 and Table 2), so it is a weak baseline. The fair baseline is translation+descent, which only the thesis reports:
factor 1.28 on the mean E (1.10e-13 / 8.60e-14) and 1.18 on the top-100 mean (2.53/2.14). My recomputation of the ratios: 3.26, 1.65 (paper), 1.28, 1.18 (thesis).
Alpha is worse after the new method (-6.812 against -7.019); the E gain comes from size alone, net of that loss.

Sanity check of the size-to-E conversion (my own, with a numerical Dickman rho): at u about 3 and ln B = 20.8, one nat of combined score is worth
about 10 percent of E (d ln rho/du = -2.14 at u = 3.1, divided by 20.8). The combined-score gain after root optimisation is
(71.86-7.019) - (69.90-6.812) = 64.84 - 63.09 = 1.75 nats, which predicts about +19 percent. Observed is +28 percent. So the rule of thumb "1 nat of size is worth about 10 percent of E at
u about 3" is consistent within a factor 1.5.

Better RSA-768 polynomials (printed p. 8-9; thesis printed p. 60 and Table 3.7):
* Original RSA-768 polynomial: log L2 = 64.08, E = 4.28e-13.
* A768: multiplier l = 36 (I checked: c6 = 3258961776 = 36 * 90526716, exact). log L2 = 65.40 (I recomputed 65.3998 from the printed coefficients), E = 4.42e-13 (+3.3 percent).
* B768: multiplier l = 15 (c6 22604400 = 15 * 1506960, exact). E = 4.52e-13 (+5.6 percent). The paper prints log L2 = 63.39 (Table 3). I recomputed
  64.392 from the printed coefficients; the thesis prints 64.39. The paper's 63.39 is a typo.
* Both new pairs have a LARGER log norm than the pair used for the record (65.40 and 64.39 against 64.08). Their E is higher because alpha is better. The size score alone does not rank them.
* Sieve test, same binary and parameters as the record, special-q range of length 10^5 starting at 3.4e9: A768 gives +7 percent relations per special-q, +5 percent per second;
  B768 gives +5 percent per special-q, +3 percent per second (printed p. 9; thesis p. 60). One range, one run each, no confidence interval.
  E-predicted gains are 1.033 and 1.056. Measured/predicted per special-q: 1.036 (A) and 0.994 (B); per second: 1.017 and 0.975.
  The E ranking (B above A) is reversed in the measured relations per special-q (A 7 percent, B 5 percent), a rank swap of about two points, which is probably inside the noise of a single 10^5-q run (the paper gives none).

RSA-1024 (printed p. 10):
* Paper: B1024 has E = 7.26e-12 against 9.75e-13 for the 2003 polynomial of Lenstra et al.: a factor 7.4 (I recomputed 7.45). It "was found in a few cpu hours only". It also beats Kleinjung's 2005 polynomial (E 6.79e-12) only by 7 percent (7.26/6.79 = 1.069).
* Thesis (printed p. 61 and 66) reports a DIFFERENT B1024: multiplier c = 5, log-norm 91.90 (recomputed 91.903), E = 8.86e-12, factor 9.1 over the 2003 polynomial (8.86/0.975 = 9.09), "après l'équivalent d'environ 1000 heures de calcul", beating Kleinjung's by 30 percent (8.86/6.79 = 1.305).
  The paper's B1024 has log L2 = 88.51 (recomputed 88.505) and m2 = 479811439908216194249453. So the two sources describe two different polynomials, and "a few cpu hours" against "about 1000 hours" differ by a factor of order 100 (the thesis polynomial is better by 22 percent in E).
* Sieve time for RSA-1024 against RSA-768, same B1 = B2 = 1e11 and area 1e18: the RSA-768 polynomial has E = 3.56e-9. Paper: 490 times (3.56e-9/7.26e-12 = 490.4, checked); thesis: 402 times (3.56e-9/8.86e-12 = 401.8, checked). The previous claim was about 1000.
  This ratio assumes sieving time is proportional to 1/E at identical B and area, which is a crude model.

Thesis footnote on the 180-digit discrete-log polynomial (printed p. 74): selection took "l'équivalent de 2 mois de calcul sur un coeur" of an E5-2650; footnote 4: "En utilisant le nouvel algorithme d'optimisation de la taille ... une meilleure paire de polynômes a été trouvée, avec une valeur E de Murphy plus grande d'environ 7 %, en deux fois moins de temps."
Sieving in that record took 49.5 core-years (printed p. 75). Selection is thus 2/12/49.5 = 0.34 percent of sieving time there, a much smaller fraction than the 3-12 percent in PROBLEM.md (different task: discrete log, not factoring).

## 5. Verdicts

### Lead 1: exact lattice optimisation over (cofactor, skew) inside size optimisation instead of local descent
Verdict: PARTLY. Confidence: high (0.9) on what the paper contains.
* The cofactor lattice is YES, already published and implemented. Paper section 3.2: "We propose a more general class, such that Res(f, g) = l*n, where l is a small integer, which we call the 'multiplier'". The C4 agent's c = f(m)/N is exactly this l (for linear g, Res(f,g) = F(m1,m2) = c*N).
  Paper section 3.3: the rotation coefficients and l are found together as one short vector of a lattice built from f and X^i g. The paper says the implementation is in CADO-NFS (printed p. 10, conclusion: "Those algorithms are implemented in CADO-NFS").
* The skew part is handled by a grid of four values and the observation that the best vector is unchanged "for a large range of skewness". There is no joint optimisation.
* What is NOT in the paper and would be new: (a) exact enumeration (Fincke-Pohst or CVP) of the best l, rotation vector instead of LLL, under the true L2 Gram matrix (cross terms) instead of the diagonal proxy; (b) a list of the m best vectors, not LLL's reduced basis; (c) a certified bound on the l range (the paper gives none; examples have l = 36, 15, 5);
  (d) any measurement of the gap between "LLL + grid + descent" and the optimum; (e) joint search with translation; (f) an objective that includes alpha, i.e. how l changes the root property.
* What remains open, per the authors: global optimality (thesis conclusion, quoted above). The paper's conclusion has no open-problem sentence and no future-work sentence at all.

### Lead 2: adaptive stopping, sorted cascade
Verdict: NO for adaptive stopping and the correlation rho; PARTLY at the qualitative level. Closest sentence (thesis printed p. 47, PDF 53): "La norme d'un polynôme est peu coûteuse à calculer et sert comme première approximation pour repérer les bonnes paires de polynômes. Ensuite, la grandeur alpha, un peu plus coûteuse à calculer, est utilisée pour faire un tri supplémentaire. Et finalement, la valeur E de Murphy, plus coûteuse à calculer mais plus précise, permet de choisir la meilleure paire".
That is the sorted cascade (norm, alpha, E), described informally with no stopping rule and no correlation numbers. The paper does not report any rank correlation between size score and final E.
Warning for anyone using Table 2: "Top 100" averages (E 2.53e-13) are far above the all-polynomial mean (1.10e-13), but the data set has only 105 raw polynomials. A top-100 mean of 105 items cannot be 2.3 times the mean of all of them, so "top 100" must be over a larger pool (probably the root-optimised outputs). The data cannot be used to estimate rho. Confidence: medium.

### Lead 3: better predictor than Murphy E on a real siever
Verdict: NO for a new predictor; a small PARTLY for an E-versus-real-siever check. Paper section 4.1 gives two E/sieve pairs (above). E predicts the +5 percent per second within about 2.5 percent, but the rank order of A768 and B768 is swapped for relations per special-q. No asymmetric bounds are varied, no sample sieving is used to choose between polynomials, and the sieve range is 10^5 special-q. Sentence in the paper (section 2.1.3): "The combined score is only a rough estimate to compare polynomials. In practice, it is only trustful when the differences between polynomials are large." The paper's own Table 3 shows the norm failing to rank (A768 and B768 have worse norm than the original and better E).

### Lead 4: sieve region extended along the real roots of f
Verdict: NO. The region is a circle or an ellipse in the (a,b) plane, parametrised by skew only (paper (2.1), (2.3); thesis (3.4), (3.7)). Confidence: high.

## 6. Comparison with the C4 agent's framing (notes read AFTER the paper)

Source: research/polysel/constraints/C4/notes.md. C4 optimises J = ||F||_s * ||G||_s for a fixed g, over all rotations of degree <= d-1 and all cofactors c <= cmax, by CVP with a certified optimum on a skew grid ("exact"). It compares this with a "CADO-like local descent" (translation + rotation).
1. C4's guess that "exact lattice search for a given g including a cofactor c" is likely the BBKZ idea is right for the cofactor. The rotation lattice in BBKZ is the same object as C4's coset lattice, restricted to degrees <= d-3.
2. C4's baseline is the pre-2014 method. The incumbent (CADO-NFS since 2.1, per the paper) is LLL + multiplier + translations + descent (thesis Algorithm 3.6). The relevant gap for lead 1 is therefore "BBKZ algorithm to exact optimum", which nobody has measured. C4's 0.05-1.1 bit gap, and the 1-2.4 bit gap at the leading-coefficient-1 start, are gaps from plain descent, not from BBKZ.
3. Scale comparison. The paper's gain from LLL+multiplier over translation+descent on real raw polynomials (d = 6, RSA-768 data) is 1.42 to 1.92 nats = 2.05 to 2.77 bits on average. C4's exact-minus-descent gap is 0.05 to 1.1 bit (0.035 to 0.76 nat) at its balanced start. So the BBKZ method already captures more than C4's measured exact-versus-descent gap. The remaining gap from BBKZ to exact can therefore be expected to be smaller than C4's numbers.
   The test sets are different, so this is only an order-of-magnitude argument. Confidence: medium.
4. Units: the paper is in nats, C4 in bits (log2). 1 bit = 0.693 nat.
5. The thesis's remark that descent is stuck for d = 6, 7 and mostly fine for d <= 5 matches C4's pattern (gap zero at d = 4, up to 2.4 bits at d = 6, 7). Two independent observations agree on direction. C4 found 1.24 bits at d = 5 for two of four seeds, where the thesis says d = 5 is usually fine.
6. C4's exact search is for FIXED g. In BBKZ the translation k changes g (g(x+k) = m2 x - (m1 - k m2)), and each k gives a different lattice. For Kleinjung raw polynomials with c3 about m1 (A768: m1 = 1.5e37, raw c3 = 7.3e36), rotation by x^3 g cannot shrink c3 (c3/m1 = 0.47 is already within the reduction range), and translation by k0 = -1591376391 takes c3 to -1.4e27 and the norm from 81.82 to 77.36 (paper printed p. 5). C4's finding that translation is worth at most 0.01 bit (its experiment e5) applies after descent has finished, not as a source of start points. In the BBKZ regime translation is essential. So the exact-for-fixed-g search is not nested in, and does not contain, the (translation, lattice) search.
7. C4's J includes ||G||_s, which grows with skew (|G| about m2*s*U at the corner a = sU). BBKZ's size step uses only ||F|| ("we may assume that log|G| does not vary much", printed p. 2). C4's objective is the more faithful one for high skew. Murphy E in the paper does include G.
8. The ">= 10 bits" C4 gain for cofactors up to 3000 comes from a bad start (leading coefficient 1, m = N^(1/d)), where raw coefficients are all about m and descent is stuck. The paper's multipliers are 36, 15 and 5. There is also a price: the resultant bound says ||F|| * ||G||^d is about l*n, so at balanced norms a multiplier l costs about ln(l)/(d+1) nats (my derivation, not in the paper): 0.51 nats for l = 36, 0.23 for l = 5 at d = 6, and about 1.1 nats for l = 3000. This is small against the 1.4-1.9 nats gained but caps useful l.
9. C4 reports that the gap is "proxy: log2 of the norm product, not yield". The paper adds the evidence that this proxy can even rank in the wrong direction (A768/B768 vs the original, section 4). Any yield claim must use E after root optimisation.

## 7. Measurement questions for implementation agents

1. On our own generated composites (c100 to c150, d = 4, 5, 6), implement the paper's Algorithm 3.6 (small set of s, K from the cubic resultant in q, LLL, descent on every basis vector with l nonzero). Compare against (i) translation + descent, (ii) exact enumeration of the best (l, rotation) at each (k, s) under the true Gram. Report the difference in nats, then in E after root optimisation, then in measured relations per second on our siever. Report per candidate, not only means (the paper reports sd 0.72 on the size score, so single-candidate differences are comparable to the effect).
2. Ablation the paper does not give: run the same K and s with l forced to 1 (all else equal). The paper credits the gain to l without separating it from the new translations. Report the distribution of chosen l and how often l > 1 beats l = 1 in the final E.
3. Is l a source of alpha? The three multipliers found (36, 15, 5) are all {2,3,5}-smooth, and c6 of raw polynomials is typically chosen smooth. A factor p | l puts a projective root at p. Measure alpha with and without the small primes of l. (Unverified guess, see section 8.)
4. How many (k, s) starts does one candidate need? Count the starts, LLL calls, time per candidate. The paper gives no timing. The only timing is the thesis footnote, 2 times faster for +7 percent E on one discrete-log pair.
5. Skew grid: for each candidate record the best vector over s in {few values} and the loss from using only one s. The paper's skew-insensitivity claim has no data.
6. Which degree benefits: the paper shows d = 5 gain 1.07 nats against d = 6 1.4-1.9 nats. Measure d = 4 (C4 predicts none).
7. E versus real yield: sieve-test the top 3-5 of our own candidates for 10^5 special-q and at least two repeats, to put an error bar on the "E predicts within 2.5 percent" statement.
8. Elasticity: recompute d ln E / d (combined score) at our own B and region. My Dickman estimate at the RSA-768 setting is 10 percent per nat; the thesis data imply about 14 percent per nat (ln 1.279 / 1.75).

## 8. Contradictions with the earlier reports and constraint round

* L0 (section 3.6) and L2 (S4, "LLL/BKZ search") call the method an "LLL/BKZ" or "LLL/BBKZ" step. BBKZ are the authors' initials. The paper uses LLL only and never mentions BKZ. The "new degree of freedom" is the integer multiplier l on f (Res = l*n), as L2 item 8 says.
* CONSTRAINTS_SUMMARY, C4 row: "likely the idea in Better polynomials for GNFS; not read". Confirmed for the cofactor part; not confirmed that the paper is exact (it is not).
* CONSTRAINTS_SUMMARY, lead 1: "Measured gap of the usual local descent to the exact optimum". "Usual" is the pre-2014 usual. The usual method in CADO-NFS since 2.1 already includes LLL with a multiplier (per the paper). I did not read CADO or msieve source (rule), so I do not know what msieve's size optimiser does (unverified: I recall that msieve has no multiplier, but I have not read it).
* PROBLEM.md says search costs 3 to 12 percent of sieve cost. The one fully stated cost in the thesis is 2 core-months of selection against 49.5 core-years of sieving, 0.34 percent (discrete log, 180 digits). Other regime (discrete log), but 9 to 35 times lower.
* The paper and the thesis disagree on B1024 (E 7.26e-12 against 8.86e-12, c unstated against c = 5, a few cpu hours against about 1000 hours, norm 88.51 against 91.90), on the translation+descent mean (70.34 against 69.84), and on B768's norm (63.39 against 64.39; I recomputed 64.39, so the paper has a typo).
* Table 2 of the paper compares against plain local descent, not the translation-based classical method. Quoted in secondary summaries, "3.3 times higher E" overstates the gain over the classical method (factor 1.28 mean and 1.18 on the top).

## 9. New ideas (all unverified)

1. Use only multipliers that are products of small primes (2, 3, 5, 7) and give the lattice rotation a weight bonus for it: the multipliers found so far (36, 15, 5) are 5-smooth. Why: a prime p | l puts one extra projective root at p, which may help alpha. Measure first (question 3).
2. Replace the combinatorial translation search by a continuous minimisation of the real norm in (k, q) jointly (smooth function: the norm in k at fixed f is a polynomial of degree 2d+2 per C4's e5), then round and run the lattice step at the rounded k. Why: the paper's resultant-in-q heuristic only controls c_{d-2} and c_{d-3}, not the norm.
3. Treat all short lattice vectors (not only the reduced basis) with l <= L as separate candidates for root optimisation. Why: different l change the leading coefficient and thus alpha; root optimisation is cheap compared to a lost 1-2 nats.
4. Since 3 of 3 best polynomials in the paper have a worse norm than the best known but a better E, select by combined score or E after a cheap rotation search rather than by size score at every stage. Why: size ranks the wrong way in Table 3 (A768 vs original).
5. Use the thesis footnote as a test of the cost model: the new size optimiser halved search time at the same quality on one discrete-log job. Why: it suggests size optimisation was a significant share of search cost before, so exactness (slower) could cost more than it earns. Measure the share of search time spent in size optimisation before building an exact solver.
