# P34: prior-art search for Idea 3 (a yield predictor better than Murphy E) and Idea 4 (non-rectangular sieving regions)

## 1. Question

Idea 3: is there published work, after the David and Zimmermann E' paper (2020), that ranks NFS polynomials by a predictor of real sieving yield better than Murphy E, and validates it on an actual siever? The search covered large-prime and cofactor effects, asymmetric smoothness bounds (lim0/lim1, lpb0/lpb1), alpha-dependent corrections for the independence of the two sides, and sample sieving of top candidates.

Idea 4: is there published work that chooses the sieving region in the (a,b) plane or the special-q (i,j) region as something other than a skewed rectangle, such as a star, a region elongated along the real roots of f, or an adaptive region per special-q? The search covered Franke-Kleinjung, line sieving, "sieve region shape", ellipse versus rectangle, and Murphy's thesis discussion of the sieve area.

Search coverage caveat: the search tool returned mostly pre-2020 material. No 2021-2026 paper citing E' was found. Semantic Scholar's citation list and the IACR ePrint and Asiacrypt PDFs returned HTTP 403, and the CWI thesis page timed out. So the "no post-2020 citer" finding is weak evidence, not proof of absence.

## 2. Summary answer

Idea 3 (PARTLY published, confidence medium-high). E' (David and Zimmermann, 2020) already replaces alpha with a distribution for Y = sum X_p log p, and was validated on a real siever (CADO-NFS) in two ways: cumulative CPU time over 100 RSA-120-sized inputs (Fig. 5), and one pair of polynomials with a 15% relation-count discrepancy (Sect. 2.5, Sect. 4). Its own text admits that B=2000 may be too small to estimate alpha. Large-prime and cofactor effects are not in E' or E. Murphy's thesis models 1LP and 2LP yield as a function of alpha (Sect. 4.1.3-4.1.4), but I did not find a published predictor that combines that with E' and validates it on a siever. I found no published alpha-dependent correction for the independence of the two sides, and no published asymmetric-bound (lim0/lim1 or lpb0/lpb1) yield predictor validated against sieving at the per-polynomial level. The sample-sieve step on top candidates is common practice (RSA-240, DLP-240), but is documented as practice, not measured.

Idea 4 (PARTLY published, confidence low-medium). The rectangle with skew is the published standard (Murphy thesis, Kleinjung 2008 slides, Franke-Kleinjung 2005). Non-rectangular regions do appear in the literature, but in higher dimensions: a box beats a sphere in 3D (McGuire-Robinson, Sect. 3.1) and in 4D (Robinson, arXiv 2212.04999, abstract). I found no 2D sieving paper that uses a star, an ellipse, or a per-special-q adaptive region as the sieving region. Murphy's ellipse appears only in the yield analysis, not in the siever. Murphy's future-work item on "regions of maximal yield (usually, real roots)" points at where the region is placed, not at its shape.

Overall: a predictor validated per polynomial on a siever is an open gap in the text I could reach. Idea 4 in 2D looks open, but the search for it was thin.

## 3. Sources

### 3.1 David and Zimmermann, "A new ranking function for polynomial selection in the number field sieve", Contemporary Mathematics 754 (2020), pp. 315-325. DOI 10.1090/CONM/754/15139. HAL hal-02151093v4 (submitted 17 Jun 2020).
- URLs seen: https://hal.archives-ouvertes.fr/hal-02151093 (search result); local copy research/polysel/lit/pdf/literature/david-zimmermann-2020-ranking.pdf (author deposit, 13 pages).
- Read-status: full text (all 13 pages, read as page images).
- What it says that matters:
  - E' replaces alpha by a measure mu in the E integral (Eq. 3): "we propose to replace the constant alpha(f) by a measure mu in Equation (2)" (p. 5, Sect. 3). Y is modelled as a scaled non-central chi-squared with parameters k, lambda fitted to E[Y] and Var[Y] (p. 8, step (3)).
  - Only f is changed: "for linear polynomial selection, where g(x) has degree 1 ... X_p(g) has the same distribution for every polynomial g(x)" (p. 6, Remark).
  - Motivating example (Sect. 2.5, p. 4): E1 = 1.02e-10 and E2 = 1.11e-10 for (f1,g1) and (f2,g2), but sieving gave 26214 vs 24715 relations, so E picked the worse pair. Sect. 2.5 says the discrepancy is "about 15%". With B=2000, E' gives 2.47e-10 and 2.28e-10 and selects (f1,g1). With B=10000 (p. 10), E gives 1.03e-10 and 1.12e-10, and E' gives 3.63e-10 and 3.37e-10, so E' selects (f1,g1).
  - Validation (Sect. 4, p. 10; Fig. 5, p. 9): 100 RSA-120-size inputs factored by CADO-NFS with E and with E'. Fig. 5 plots t'/t as a cumulative CPU-time ratio. For 56 of 100 inputs the same pair is chosen. The text says: "apart from a few outliers, the new function E' either finds the same polynomial pair or a better one." The single outlier at ratio about 1.044 is attributed to B being too small: "B = 2000 might be too small to accurately estimate alpha(f)".
  - The validation is per input (cumulative CPU time over 100 inputs). It is not a per-polynomial correlation with sieve yield over a large candidate set.
  - Appendix (p. 11): "Taking a larger upper integration bound for t gives worse results", and the setup is B_f = 30940618 and B_g = 17246818, area A = 2^27 B_f, lpb 2^29 on each side (not a yield model with lim/lpb as inputs).
- Numbers: E and E' values above. Tested on 100 inputs. Sieving: 1000 special-q from 2e7, factor bases 1e7 and 2e7, 2 large primes per side (Appendix, p. 11).
- Status of claims: E' is EMPIRICAL (CADO timing, one example). The distributional model is HEURISTIC (non-central chi-squared fit, Fig. 4). The independence of p-valuations is assumed in Eq. (4) ("If p and q are distinct primes, the p-valuation and q-valuation of F(a,b) are independent").

### 3.2 "Comparing the difficulty of factorization and discrete logarithm: a 240-digit experiment", arXiv 2006.06197 (2020). Authors not checked against the text; the local file is research/lit/pdf/boudot-2020-rsa240.pdf (the reference list there cites David-Zimmermann as ref. 14).
- URLs seen: https://arxiv.org/pdf/2006.06197 (search result); local text extraction of research/lit/pdf/boudot-2020-rsa240.pdf.
- Read-status: full text of Sect. 3 and 3.1 read (the polynomial selection section). Other sections read by keyword only.
- What it says that matters:
  - Polynomial-selection workflow (Sect. 3, p. 6): "the most important task in polynomial selection is to quickly discard the less promising pairs, and efficiently rank the promising ones with a sequence of estimators ... Finally, a small-scale sieving test can be run ... We followed exactly this approach, using the Murphy-E value ... as well as the modified estimator E' ... We performed sample sieving for a few dozen of the best candidates. Cado-NFS can do this easily with the random-sample option."
  - Sect. 3.1 RSA-240 (p. 7): "We kept 40 polynomial pairs: the top 20 with the best Murphy-E values, and the top 20 with the modified E' value. After some sample sieving, two clear winners emerged, and distinguishing between both was actually quite hard. In the end we chose the one optimized for the classical Murphy-E value."
  - Sect. 3.1 DLP-240 (p. 7): "the very best handful of polynomials provided almost identical yields."
  - Key quote for the gap (Sect. 3.1, p. 7): "Note that although there is a clear correlation between the efficiency of a polynomial pair and its Murphy-E value, the ranking is definitely not perfect [14]; in particular, the top scoring polynomial pair according to Murphy-E finds 10% fewer relations than the above one."
- Numbers: RSA-240 polynomial search 76 core-years, 12 days of calendar time. DLP-240 search 152 core-years. Top-20 E and top-20 E' candidates were sample-sieved. The 10% gap is for one pair.
- Status: EMPIRICAL (one pair, 10%). Sample sieving on a few dozen candidates: PRACTICE, not measured as a rank-correlation study.

### 3.3 Murphy, "Polynomial selection for the number field sieve integer factorisation algorithm", PhD thesis, ANU (1999).
- URLs seen: https://maths-people.anu.edu.au/brent/pd/Murphy-thesis.pdf (search result); local text extraction of research/polysel/lit/pdf/literature/murphy-1999-thesis.pdf.
- Read-status: text extraction; read Sect. 4.2 (Remark 4.2.1 area), 4.1.3-4.1.4 (heading and passage at the 2LP/1LP model), 5.2.2 (skewed-region passage), 6.1 (ranking correlation passage), and 7.2 (Further Work). Other chapters by keyword only.
- What it says that matters:
  - Ranking reliability (Sect. 6.1, RSA-130, printed about p. 94-95): "The former method has correlation r = 0.53 and the latter r = 0.91 with the ranking revealed by the sieving experiments." The 18 quintics here are ranked by sieve yield. This is the earliest published check of a ranking against real sieve yield on a set of polynomials, and it is the baseline E' would have to beat.
  - Independence assumption (Ch. 4, passage after Remark 4.2.1): "It is reasonable to assume that these yields are independent. That being the case, the likelihood of a given x = a causing both f1(a) and f2(a) to be simultaneously smooth will increase if the regions of maximal yield of f1 and f2 coincide." This is the point Idea 3 wants to refine. The thesis states independence as an assumption and does not correct for alpha.
  - Large primes (Sect. 4.1.3-4.1.4, and passage around line 2840 of the extract): "We also adapt Boender's method to consider 1LP- and 2LP- yields as a function of alpha." So 1LP and 2LP yield as functions of alpha are modelled in the thesis, but they are not combined into E.
  - Sieve region for skewed polynomials (Sect. 5.2, printed about p. 100-110): "The natural sieving region for skewed polynomials is a rectangle S whose length (x-direction) to width ratio is s, with s > 1. We fit a different S to each polynomial. In practice we encounter s values up to approximately 10^6."
  - Yield variation across the region (Remark 4.2.1): "the yield of f varies greatly across the region", and "Most values of x in the sieve region are not close to real roots of f."
  - Ellipse (Sect. 5.2.2, passage near line 4346): "Consider F1 and F2 around an ellipse of fixed area, whose major and minor axes are in the ratio s." The ellipse is used to compute the profile of an analysis integral, not as the sieving region.
  - Future work (Sect. 7.2, printed pp. 113-114): "When using several non-linear polynomials, the proximity of regions of maximal yield (usually, real roots) should be considered." And: "It should be possible to introduce a sieve-like procedure to identify non-skewed F1 with good non-projective root properties."
  - Sampled sieving (Remark 6.2.1, RSA-140): "we used a sample of b-values across the region rather than every b-value in a short interval." The thesis notes this may over- or under-emphasise projective behaviour modulo small primes.
- Numbers: r = 0.91 (E) vs r = 0.53 (other method) on 18 polynomials (RSA-130). The best polynomial found was 47% better in full yield than the one used for RSA-130.
- Status: EMPIRICAL (RSA-130, one set of 18 quintics). The yield model is HEURISTIC.

### 3.4 Lenstra, Tromer, Shamir, Kortsmit, Dodson, Hughes, Leyland, "Factoring estimates for a 1024-bit RSA modulus" (the paper's header gives the authors; I did not verify the venue from the extract).
- URLs seen: https://cs-people.bu.edu/tromer/papers/factorest.pdf (fetched; the server returned the PDF as binary, saved locally and text-extracted).
- Read-status: text extraction; read Sect. 1 (intro passage), Sect. 2 (bounds definitions and cycle-yield passage) and Sect. 3 (effort). Other sections by keyword only.
- What it says that matters:
  - Separate bounds per side (Sect. 2): "Fix rational smoothness and semi-smoothness bounds yr and zr and algebraic ones ya and za, with yr <= zr and ya <= za. Fix the number of large primes on the rational side la and ... on the algebraic side."
  - Yield target (Sect. 2): T(yr, ya) = pi(yr) + pi(ya) - pi(min(yr, ya))/d!. The cycles are counted as if the two sides were combined, with no correction for correlation between the sides.
  - Validation (Sect. 1): "Unfortunately, there is no a priori way to evaluate how close the resulting estimates are to the actual yield. To validate the estimates, we therefore ran extensive (semi-)smoothness tests on the actual numbers that would appear in an NFS factoring attempt." This is a validation of smoothness probabilities, not of cycle yield.
  - Large-prime cycle yield (Sect. 2, "Cycle yield"): "The number of relations required to obtain T independent cycles is determined by the matching behavior of the large primes. This behavior varies from factorization to factorization and is not yet well understood."
  - Open problem (Sect. 1, p. 2 of extract): "In particular we did not attempt to address the uncertainties referred to above, namely to analyse the cycle-matching behavior of relations involving large primes. We are not aware of any progress in that area."
- Status: HEURISTIC (smoothness probabilities as numerical approximation), and an explicit open problem for cycle matching with large primes.

### 3.5 Kleinjung, "Polynomial selection" (EPFL slides, 2008) (local: research/lit/pdf or research/polysel/lit/pdf/literature/kleinjung-2008-polyselect-talk.pdf).
- Read-status: text extraction, keyword grep only.
- What it says: the skewed sieving area is "-A s <= a <= A s, 0 < b <= sqrt(A s) for some s (skewness)". The slides also say "If skewness were equal to size of sieving area: form of sieving area: -A <= a <= A, b = 1 (one line)." So the skew is a rectangle in (a,b), and in the limit it becomes a line (line sieving).
- Status: EMPIRICAL-free design statement; no yield comparison.

### 3.6 Franke and Kleinjung, 2005 lattice sieving paper (title not checked against the extract) (local: research/lit/pdf/franke-kleinjung-2005-lattice.pdf).
- Read-status: text extraction; read the definition passage in Sect. 1 and the parallelization passage in Sect. 3.
- What it says that matters: "to carry out lattice sieving for a special q pair, one calculates a reduced basis ... Then one looks for pairs (a, b) = i(a0, b0) + j(a1, b1), with (i, j) belonging to the sieving region A defined by the two conditions -I/2 <= i < I/2 and 0 < j <= J." So the 2D lattice-sieve region is a rectangle in (i,j), and the skew enters through the weighted reduction of the basis. "For highly skewed GNFS polynomials, a weighted scalar product is used for the reduction." The parallelization passage says: "For line sieving, we suppose that the 'mathematical' sieving region is a + ([0, A] cap Z) x Z ..."
- Status: full definition of the rectangle in (i,j). No alternative region shape is discussed.

### 3.7 McGuire and Robinson, "Lattice sieving in three dimensions for discrete log in medium characteristic", J. Math. Cryptology (2020); arXiv 2001.10860 under the title "A New Angle on Lattice Sieving for the Number Field Sieve".
- URLs seen: https://arxiv.org/pdf/2001.10860 (search); local text extraction of research/lit/pdf/mcguire-robinson-2020-3d-sieving.pdf.
- Read-status: text extraction; read the passages in Sect. 3.1 and 3.2 that discuss the region shape, and the abstract (search snippet). Other sections by keyword only.
- What it says that matters:
  - Box versus sphere (Sect. 3.1): "Our enumeration here is similar to Babai's 'nearest plane' algorithm ... However, it is significantly different in that we sieve in a box, as opposed to a sphere." And: "We outperform the space sieve by over 2.5x. Note also that sieving in a rectangular region is fundamental to Franke and Kleinjung's 2d lattice sieve algorithm, and its success depends on the shape of this region."
  - Sphere enumeration in lattice sieving was tried before: "This idea has been used before for lattice enumeration in a sphere, however it has not been applied successfully to lattice sieving for the NFS." (line from the same section, seen in the grep output).
  - Boundaries (Sect. 3.2 area): "shows that dealing with the boundaries of the sieving region is not trivial."
- Numbers: sieve region 2^9 x 2^10 x 2^10 in one record example, which is larger than before because of the faster enumeration.
- Status: EMPIRICAL (speed in discrete-log record, 3D), not a yield per unit of sieving.
- Note: the search summary said this paper "ranked polynomials by their 3d Murphy E-score" and used "a large prime bound of 2^28". I did not verify that in the text, so I do not rely on it.

### 3.8 Robinson, "An implementation of the extended tower number field sieve using 4d sieving in a box and a record computation in F_p^4", arXiv 2212.04999 (v3 Feb 2024).
- URLs seen: https://arxiv.org/abs/2212.04999 (fetched; the summariser's text, not the full PDF); https://arxiv.org/html/2212.04999v3 (search result, not opened).
- Read-status: abstract (fetched through a summariser). Other content snippet only.
- What it says that matters: the abstract says that sieving "in a 4-dimensional box (orthotope)" is faster than sieving in a 4-dimensional hypersphere. The search snippet gives over 1000 relations per core-hour at 512 bits for the box, against just over 800 for the sphere, with the sphere limited to 30 of 40 cores by memory. These numbers are snippet-only and I did not confirm them in the text.
- Status: EMPIRICAL (4D, extended tower field). It is the most direct published "shape matters" measurement I found, but it is not 2D NFS.

### 3.9 Coxon, "On nonlinear polynomial selection for the number field sieve", arXiv 1109.6398 (2011).
- Read-status: search snippet only.
- What it says: "the sieve region can be approximated by a rectangle, and ... its area is roughly set by the size of the input number N", so the rectangle's shape depends on one skew parameter, A/B. It also says highly skewed polynomials suit a large-skew region. Pre-2020; relevant to Idea 4 only as the standard rectangle view.

### 3.10 Bouillaguet, Fleury, Fouque, Kirchner, "We are on the same side. Alternative sieving strategies for the number field sieve", IACR ePrint 2023/801 (and slides in research/lit/pdf/bouillaguet-2023-same-side-slides.pdf).
- URLs seen: https://eprint.iacr.org/2023/801 (fetched, abstract excerpts).
- Read-status: abstract (fetched). The slides are local and were not read.
- What it says: sieving strategies organised by prime size on both sides, with an experimental evaluation. It does not treat polynomial ranking or region shape. Not relevant to Ideas 3 and 4 except that it is a post-2020 NFS sieving paper.

### 3.11 msieve README (NFS section).
- URLs seen: https://github.com/upiter/msieve/blob/master/README.NFS.md (fetched and summarised).
- Read-status: fetched, quotes checked against the summary.
- What it says: "We measure the goodness of a polynomial primarily by its Murphy E score" and "A larger E score is better." Also: "Msieve's polynomial selection does not do test sieving." For large inputs, "it might be important to take the top few polynomials and experiment with them."
- Status: practice statement by the software author.

### 3.12 Ekkelkamp, "On the amount of sieving in factorization methods", PhD thesis, Leiden (2010) (local, research/polysel/lit/pdf/literature/ekkelkamp-2010-sieving-amount.pdf).
- Read-status: local index note only (PDF_INDEX_A.md); not re-read for this task.
- Index note: Ch. 4.6.1 "size of the sample sieve test" (PDF p. 92-94), which may be the closest published treatment of sample-sieve size. Worth reading for Idea 3.

### 3.13 Not opened (search snippet only): Guillevic and Singh, "On the alpha value of polynomials in the tower number field sieve", Math. Cryptology 1(1) (2021), ePrint 2019/885.
- Read-status: search snippet only. The eprint URL returned 403.
- Relevance: alpha correction, pre-2020 preprint, but the published version may be post-2020. Relevant to Idea 3's alpha correction.

## 4. Open problems and "no analogue known" statements

- Lenstra et al. (3.4), Sect. 1: "In particular we did not attempt to address the uncertainties referred to above, namely to analyse the cycle-matching behavior of relations involving large primes. We are not aware of any progress in that area."
- Lenstra et al. (3.4), Sect. 2, Cycle yield: "The number of relations required to obtain T independent cycles is determined by the matching behavior of the large primes. This behavior varies from factorization to factorization and is not yet well understood."
- Lenstra et al. (3.4), Sect. 1: "there is no a priori way to evaluate how close the resulting estimates are to the actual yield."
- Murphy thesis (3.3), Ch. 4: "It is reasonable to assume that these yields are independent." Stated as an assumption, not analysed.
- Murphy thesis (3.3), Sect. 7.2: "When using several non-linear polynomials, the proximity of regions of maximal yield (usually, real roots) should be considered."
- Murphy thesis (3.3), Sect. 7.2: "It should be possible to introduce a sieve-like procedure to identify non-skewed F1 with good non-projective root properties."
- David and Zimmermann (3.1), Sect. 4: "B = 2000 might be too small to accurately estimate alpha(f)." And Sect. 3 remark (p. 6): alpha(g) is not replaced by a distribution, because for linear g "X_p(g) has the same distribution for every polynomial g(x)". The authors also say non-linear selection "might make sense to replace also alpha(g) by a distribution."
- David and Zimmermann (3.1), Sect. 3, p. 8: independence of p-valuations is used to add moments, "If p and q are distinct primes, the p-valuation and q-valuation of F(a,b) are independent". No analysis of side-to-side dependence is offered.
- Boudot et al. (3.2), Sect. 3.1: "the ranking is definitely not perfect [14]". The paper does not offer a fix.
- Murphy thesis (3.3), Remark 4.2.1 and passage after: "the likelihood ... will increase if the regions of maximal yield of f1 and f2 coincide." This is a qualitative statement about the region, not a quantitative model.

## 5. Closest existing work

Idea 3: The closest existing work is E' (3.1). It already does the following: it replaces alpha by a distribution, fits a non-central chi-squared, and checks against CADO-NFS on 100 inputs and on one pair. What it does not do, as far as I can see:
- It does not include the large-prime or cofactor structure of the relations. Murphy's 1LP/2LP model (3.3) is a function of alpha only and is not combined with E'.
- It does not model asymmetric bounds (lim0 versus lim1, lpb0 versus lpb1). Lenstra et al. (3.4) give the separate-bound yield formula, but no per-polynomial validation.
- It does not validate a rank correlation over many polynomials. Murphy's correlation (r = 0.91, RSA-130, 3.3) and the RSA-240 remark (3.2) are the only per-polynomial checks I found.
- It does not correct for side-to-side dependence (the independence assumption, Murphy and E').
So the gap is real, but narrow: a combined predictor (E' plus large-prime model with per-side bounds, validated by rank correlation with sieve yield over many candidates) is not in the text I could reach.

Idea 4: The closest existing work is Franke-Kleinjung (3.6) for the 2D rectangle, and McGuire-Robinson (3.7) and Robinson (3.8) for 3D and 4D box versus sphere. Murphy's ellipse (3.3, Sect. 5.2.2) is for analysis, not sieving. I did not find a 2D sieve using a star, an ellipse, or a per-special-q adaptive region. The per-polynomial skewed rectangle (Murphy 3.3, "We fit a different S to each polynomial") is the nearest thing to adaptivity, and it is per polynomial, not per special-q.

## 6. Excluded

- Search summary claim that "a 2024-era paper by David and Zimmermann" exists: wrong. The paper is 2020. Excluded.
- Search summary claim that a 2001.10860 paper used a 3D Murphy E score and a large prime bound 2^28: not verified in text. Excluded from the findings.
- Search summary attribution of the 1024-bit yield estimate to "Hughes and Lenstra": the paper's author list is Lenstra, Tromer, Shamir, Kortsmit, Dodson, Hughes, Leyland (3.4). The attribution in the summary is incorrect, so I use the paper's own author list.
- "A 2024 eprint on ranking by sieving yield": no such paper was found. Excluded.
- Bath "Reflections on the number field sieve" (core.ac.uk/download/161910099.pdf): search snippet only. It may cover yield over the sieve region and large-prime variants. Not used; listed as a wanted PDF.
- Le Gluher, Spaenlehauer, Thome, arXiv 2007.02730 (asymptotic complexity optimisation): not about ranking or region shape. Excluded.
- Korean-language article (koreascience JAKO201632747975246): search snippet only, and it makes claims about CADO-NFS I could not check. Excluded.
- CSE 291 lecture slides (loria.fr): secondary teaching material, snippet only. Excluded.
- Postlethwaite PhD thesis (Royal Holloway 2021, pure.royalholloway.ac.uk 44281767): URL returned 403. Its topic is unknown. The only related hit was a lattice-reduction paper by the same author, so it is probably a lattice-sieve-kernel thesis, not NFS. Excluded as unverified.
- The msieve and mersenneforum forum thread results (escatter11.fullerton.edu forum): not opened. Excluded as unverified.

## 7. Wanted PDFs I could not open

Ordered by tier.

- T1: Robinson, "An implementation of the extended tower number field sieve using 4d sieving in a box ...", arXiv 2212.04999 (v3, Feb 2024). URLs seen: https://arxiv.org/abs/2212.04999 (abstract only); https://arxiv.org/html/2212.04999v3 (search result). Want: the exact box versus sphere relations-per-core-hour table, the region shapes tested, and whether any per-special-q adaptive region was tried. Filename: research/lit/pdf/robinson-2024-exTNFS-4d-box.pdf.
- T1: CWI thesis-style paper "predicting NFS sieving effort from a short sieving test by splitting relations by number of large primes". URLs seen: https://ir.cwi.nl/pub/12758/12758B.pdf (search result; the fetch timed out). Want: the prediction method for 1LP, 2LP and 3LP classes, its accuracy against a full sieve, and any treatment of per-side large-prime bounds. Filename: research/lit/pdf/cwi-12758-sieving-effort-prediction.pdf.
- T1: Guillevic and Singh, "On the alpha value of polynomials in the tower number field sieve", ePrint 2019/885 / Math. Cryptology 1(1) (2021). URLs seen: https://eprint.iacr.org/2019/885.pdf (403); a Math. Cryptology link in the search results. Want: whether alpha is validated against sieving yield and whether any correction for the two sides is given. Filename: research/lit/pdf/guillevic-singh-2019-alpha-tnfs.pdf.
- T1: Bath "Reflections on the number field sieve" (2007 technical report, core.ac.uk/download/161910099.pdf; search snippet). Want: its large-prime yield model over a sieve region and whether it is validated. Filename: research/lit/pdf/bath-2007-reflections-nfs.pdf.
- T2: CADO-NFS polyselect documentation and the sample-sieve (random-sample) option, and any polyselect ranking code (gitlab.inria.fr/cado-nfs). Not reached in this session. Want: the default candidate counts, the rank used before sieve test, and whether lim/lpb feed into the ranking. Filename: research/lit/pdf/cado-nfs-polyselect-doc.pdf (or a text export).
- T2: RSA-250 record polynomial data (caramba.loria.fr/rsa250.txt, search result, not opened). Want: the number of candidates ranked and the sample-sieve step, if recorded. Filename: research/lit/pdf/rsa250-record-report.pdf.
- T2: Asiacrypt 2021 paper on lattice enumeration in higher dimensions for Tower NFS (www.iacr.org/archive/asiacrypt2021/130900207/130900207.pdf; 403). Want: whether region shape (box or sphere) is compared to rectangles in 2D. Filename: research/lit/pdf/asiacrypt2021-130900207-lattice-enum.pdf.
- T2: Mersenneforum NFS threads on polynomial selection and sieve tests (escatter11.fullerton.edu/nfs/forum_thread.php?id=549; search result). Want: any user measurements of E rank versus sieve yield. Filename: research/lit/pdf/mersenneforum-nfs-polysel-thread.txt.
- T3: Bai, Brent, Thome, "Root optimization of polynomials in the number field sieve" (arXiv 1212.1958). Search snippet only. Want: the alpha definition used for ranking after root optimization, with B. Filename: research/lit/pdf/bai-brent-thome-2015-root-opt.pdf.
- T3: Kleinjung 2006 polynomial selection paper: already local (research/polysel/lit/pdf/literature/kleinjung-2006-polyselect.pdf), not re-read here.

## 8. Questions the implementation agents should answer by measurement

1. Rank correlation (Spearman and Kendall) between E, E' (B = 2000 and B = 10000) and actual sieve yield, over 40 to 100 polynomial pairs for our own generated composites with recorded factors (oracle/*.factors.txt). Sample-sieve the same region for each candidate. Does E' beat E on top-k selection, not just on average?
2. Whether a large-prime-aware predictor (1LP and 2LP yields as functions of alpha, from Murphy 4.1.3-4.1.4) changes the ranking when lpb0 and lpb1 are changed, for example lpb 28 versus 29 on each side.
3. Whether the side-independence assumption (Murphy Ch. 4) holds in our siever: compare the relation count of the joint sieve with the product of the single-side yields on the same region.
4. Sieve-region shape on our RTX 3070 path: at equal area, compare a skewed rectangle (current) with a rectangle elongated along the real roots of f, and with an ellipse of the same area. Report yield per second, not yield per candidate.
5. Per-special-q adaptive region: measure the variance of yield across (i,j) sub-rectangles for a few special-q, to see if an adaptive shape would gain anything before implementing it.
6. The sample size needed for sample sieving to reproduce the full-sieve ranking (compare with Ekkelkamp 4.6.1 once read).
