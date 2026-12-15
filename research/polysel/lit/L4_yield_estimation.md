# L4: How well does the Murphy E score predict real sieving yield, and what predicts it better?

## 1. Question

How well does Murphy's E score (together with alpha, and the sieve area and bounds at which it is
evaluated) predict the real sieving yield of a polynomial pair? What better predictors or selection
methods exist? What measured gap exists between predicted and real yield? The scope covers Murphy's
derivation, its assumptions, known failures, proposed improvements (E', sieving tests, sampling-based
estimators), and the practice of test-sieving the top candidates.

## 2. Summary answer

- Murphy's E (thesis 1999, eqs. 5.6-5.8) is the sum, over K = 1000 angles on one ellipse of fixed area and skew s, of rho(u_F1) * rho(u_F2), with u_F = (log|F| + alpha(F)) / log B and rho the Dickman function. It is evaluated on a boundary curve, not integrated over the whole sieve area. It assumes the two sides are independent and that only the smoothness bound B matters (no large-prime model).
- Murphy's own practice: at most about 20 pairs with the highest E go to short sieving tests (thesis p. 87).
- Measured gap, one case: in the RSA-240 polynomial search (Boudot et al. 2020, p. 8), "the top scoring polynomial pair according to Murphy-E finds 10% fewer relations" than the pair chosen by sample sieving. The authors write that the correlation with efficiency is clear but the ranking is "definitely not perfect".
- The best few candidates by E often give nearly identical yields ("the very best handful of polynomials provided almost identical yields", same paper, p. 7-8). The real spread is therefore at the 10% level among the top candidates, and the E ranking can misorder them.
- David and Zimmermann (2020) propose E' because E can miss the best pair; the claim is seen only in a search snippet. Their full text could not be opened (blocked). E' is used in CADO-NFS practice as a second estimator alongside E (Boudot et al. p. 7).
- Lenstra et al. (2003) found that (rho, sigma_1) yield estimates, validated against real smoothness counts, are "systematically somewhat higher" than the tested counts (ratios about 0.6-1.1 in the tables read). They did not test the independence of the two sides, and large-prime cycle matching was not modelled. They state "We are not aware of any progress in that area."
- Sieve-sample predictors (Ekkelkamp, thesis 2010, abstract read only; Bai, Brent, Thome 2012, section 2.1) claim to predict the total relation count needed for a factorization "within 2%" from a short sieve. This is a prediction of the total count, not a per-polynomial yield ranking, and the claim is not verified here.
- Confidence: medium. The Murphy thesis E definition, the Boudot numbers, the Lenstra validation and the Bai-Brent-Thome section 2 were read in full. The E' paper, Ekkelkamp's thesis, and the Murphy 1998 yield paper were not readable in full.

## 3. Sources

### S1. Murphy, B.A., "Polynomial Selection for the Number Field Sieve Integer Factorisation Algorithm", PhD thesis, ANU, July 1999
- URL seen: https://maths-people.anu.edu.au/brent/pd/Murphy-thesis.pdf
- Read-status: full text of printed pp. 80-82 (Section 5.1) and pp. 86-88 (Sections 5.2-5.3), read from the PDF the WebFetch harness saved locally (the fetch tool itself could not extract the text). Other sections not read.
- Definition (eq. 5.6, 5.7; printed p. 86): for a single polynomial F with root-property term alpha(F), u_F(theta) = (log|F(cos theta, sin theta)| + alpha(F)) / log B. The theta_i are the midpoints of K = 1000 equal sub-intervals of [0, pi]. Then E(F) = sum_i rho(u_F(theta_i)). For a pair, E(F1, F2) = sum_i rho(u_F1(theta_i)) rho(u_F2(theta_i)). Each side has its own smoothness bound B_F.
- Skewed version (eq. 5.8; p. 87): the same sum on the ellipse with axes s^(1/2) and s^(-1/2), so the area is fixed and the ratio is s.
- Assumptions visible in the text: (a) the smoothness probability of a value of size exp(u log B) is rho(u), so the two sides are taken as independent (the product); (b) the sum samples one closed curve (fixed radius r = 1), not an integral over the sieve area; (c) alpha(F) enters additively in u as a root-property correction; (d) only the smoothness bound B enters, so there is no large-prime model.
- Note 5.2.1 (p. 86): E(F) may only be compared between polynomials of the same degree, and E(F1, F2) only between pairs of the same degrees.
- Note 5.2.2 (p. 86): "We observe the ranking induced by E to be independent of variations in B. Amongst all polynomials this is not necessarily true, but amongst a set of candidate polynomials in practice we expect this to be the case."
- Practice (p. 87): "For any given N, at most approximately twenty polynomial pairs with highest E ratings will then be subjected to short sieving experiments."
- Section 5.3 (p. 88): isolating the best polynomials "without sieving" is done "by profiling the smoothness probability of each pair F1, F2 (adjusted for root properties), across the appropriate sieve region."
- Section 5.1 (pp. 80-81), Table 5.2: alpha for random polynomials in five cases ranges in mean from -1.88 to 1.16 (min -3.54, max 2.63); this shows the spread of the root term that E uses.
- Read-status for the claim about yield numbers: none in these pages. No measured correlation between E and yield is given in the pages read.

### S2. Boudot, Gaudry, Guillevic, Heninger, Thome, Zimmermann, "Comparing the difficulty of factorization and discrete logarithm: a 240-digit experiment", CRYPTO 2020; arXiv 2006.06197; IACR ePrint 2020/697
- URLs seen: https://arxiv.org/pdf/2006.06197 (fetch failed to extract text), local copy research/lit/pdf/boudot-2020-rsa240.pdf (read).
- Read-status: full text of PDF pp. 3, 6-8, 19-20, 27-30 (sections 1, 2, 3, 3.1, 4 start, 6.2-6.4 and the references, appendix A and B). The work's numbers are literature data. They are not used here as test inputs.
- Section 3 (p. 6): the goal is "to quickly discard the less promising pairs, and efficiently rank the promising ones with a sequence of estimators, from coarse-grained estimators to finer-grained ones. Finally, a small-scale sieving test can be run in order to select the polynomial pair..."
- Section 3 (p. 7), RSA-240: about 76 core-years for the polynomial search, 12 days. "We kept 40 polynomial pairs: the top 20 with the best Murphy-E values, and the top 20 with the modified E' value [14]. After some sample sieving, two clear winners emerged." The chosen pair was optimised for classical Murphy-E with |Res(f0,f1)| = 120N.
- Section 3 (p. 7), DLP-240: about 152 core-years, 18 days. "We kept the 100 best pairs according to their Murphy-E value, and chose the winning polynomial pair based on the results of sample sieving."
- Section 3.1 (p. 8), the key gap statement: "As in the RSA-240 case, the very best handful of polynomials provided almost identical yields... Note that although there is a clear correlation between the efficiency of a polynomial pair and its Murphy-E value, the ranking is definitely not perfect [14]; in particular, the top scoring polynomial pair according to Murphy-E finds 10% fewer relations than the above one."
- Reference [14] (checked in the reference list, p. 27): N. David and P. Zimmermann, "A New Ranking Function for Polynomial Selection in the Number Field Sieve", Contemporary Mathematics (to appear), https://hal.inria.fr/hal-02151093.
- Sample sieving is done with CADO-NFS random-sample option (p. 7).

### S3. Lenstra, Tromer, Shamir, Kortsmit, Dodson, Hughes, Leyland, "Factoring estimates for a 1024-bit RSA modulus", ASIACRYPT 2003
- URL seen: https://cs-people.bu.edu/tromer/papers/factorest.pdf (fetch failed to extract text), local copy saved by the harness (read).
- Read-status: full text of PDF pp. 1-2, 6-9, 11-12 (Sections 1-6 start). Sections 3 and 4 partly.
- Section 1 (p. 2), validation statement: "Unfortunately, there is no a priori way to evaluate how close the resulting estimates are to the actual yield. To validate the estimates, we therefore ran extensive (semi-)smoothness tests on the actual numbers that would appear in an NFS factoring attempt." The estimates use Dickman rho and sigma_1 smoothness probabilities integrated over the sieve region (Sec. 3, p. 6).
- Section 3 (p. 6): "Because it has never been doubted that the probability that N_r(a,b) and N_a(a,b) are smooth equals the product of the smoothness probabilities, we did not test that assumption."
- Section 5 (p. 11): "More than 100 billion values have been tested for degrees 6 and 7." Tables 4-6 (d = 6, RSA-1024 parameters, literature data): counts of semi-smooth values, actual(estimated). Examples from Table 5 (algebraic side N_a, d = 6): 163 (187.36), 115 (129.13), 47 (58.41), 19 (24.63), 11 (9.62), 3 (3.46), 10 (16.87). Ratios actual/estimate are about 0.6-1.1, mostly 0.8-0.9 at larger counts. The authors say "the estimated value is systematically somewhat higher than the actual value", attributed to averaging over numbers below a bound while tested values lie near the bound, partly offset by the asymptotic approximation (correction term about +0.423 rho(v_r - 1) / log N_r(a,b)).
- Section 1 (p. 2), open problem: "In particular we did not attempt to address the uncertainties referred to above, namely to analyse the cycle-matching behavior of relations involving large primes. We are not aware of any progress in that area."
- Section 6 (p. 12): for Coppersmith's multiple-polynomial variant, "The fact that fp and pp yield increase may not be that effective, since large primes match only if they occur in the norm of the same polynomial."

### S4. Bai, Brent, Thome, "Root optimization of polynomials in the number field sieve", arXiv 1212.1958 (2012); Math. Comp. 84 (2015)
- URL seen: https://arxiv.org/pdf/1212.1958 (saved locally by the harness; read).
- Read-status: full text of pp. 1-3 (sections 1-2.3). Later sections not read.
- Section 2.1 (p. 2): "A sieving experiment over short intervals is a relatively accurate method to compare polynomial pairs. It is often used to compare several polynomial candidates in the final stage of the polynomial selection. Ekkelkamp [5] also described a method for predicting the number of relations needed in the sieving. The method conducts a short sieving test and simulates relations based on the test results. Experiments show that the prediction of the number of relations is within 2% of the number of relations needed in the actual factorization."
- Section 2.2 (p. 3): a Murphy-type integral with the assumptions "a rectangular sieving region is used where |a| <= U and 0 < b <= U" and "polynomial values |F(a,b)| and |G(a,b)| behave like random integers of similar size", with the multiplier 6/pi^2. A coarser proxy for comparing pairs is the L2-type norm (eq. 2) of F over the skewed square, which "roughly requires that the size of |F(a,b)| and |G(a,b)| is small on average over all (a,b)". The paper notes that computing the rho integral "is time-consuming, especially if there are many candidates".
- Section 2 (p. 2): the Dickman-de Bruijn rho satisfies u rho'(u) + rho(u-1) = 0. Canfield-Erdos-Pomerance gives the frequency for large u.

### S5. Ekkelkamp, W.H., "On the amount of sieving in factorization methods", PhD thesis, Leiden University, defended 2010-01-20
- URL seen: https://scholarlypublications.universiteitleiden.nl/handle/1887/14567 (abstract summary read; full text is redirected to a library delivery page and was not fetched).
- Read-status: abstract summary only (via fetch summary), plus search snippets. The CWI copy at https://ir.cwi.nl/pub/16869 was unreachable in this session.
- Claim: for the NFS, it predicts "the required number of relations and the corresponding sieving time by sieving a small sample and simulating relations drawn from the observed distribution." Predictions "are within 2%" of the relations needed in real factorizations. The method is described by the same author in a 2008 ANTS paper, "Predicting the Sieving Effort for the Number Field Sieve" (LNCS, pp. 167-179), per search snippet only.

### S6. Murphy, B.A., "Modelling the yield of number field sieve polynomials", ANTS-III (1998), LNCS 1423, pp. 137-150, DOI 10.1007/BFb0054858
- URL seen: https://unpaywall.org/10.1007%2FBFb0054858 (redirect only; not read), https://scilit.com/publications/2a7637cfdc9dacf2a99cdac98cf4b8a9 (metadata).
- Read-status: snippet and metadata only.
- Snippet claims (secondary, unverified): the paper treats the yield of polynomials from Montgomery's selection method, presents sieving experiments and proposes a preliminary model across the sieving region; "Estimates of the effect of the second property show that it may effect yield by as much as a factor of two." The second property is not identified in the snippet.

### S7. David, N., Zimmermann, P., "A New Ranking Function for Polynomial Selection in the Number Field Sieve", Contemporary Mathematics (AMS, 2020), hal-02151093
- URLs seen: https://hal.archives-ouvertes.fr/hal-02151093, https://hal.inria.fr/hal-02151093, https://researchr.org/publication/DavidZ20; all blocked (access challenge page or timeout). Full text not read.
- Read-status: search snippet only.
- Snippet claims: the classical Murphy-E ranking "can miss, by a non-negligible factor, the best pair a sieving test would have found"; the paper proposes E' and compares it with E in its final section; the extreme case of skipping the sieving test is treated. Boudot et al. (S2) cite it for E'.

### S8. Kleinjung, T., "On polynomial selection for the general number field sieve", Math. Comp. 75 (2006) 2037-2047
- Read-status: bibliographic record only (AMS page; snippet). Full text not read. Listed in the S2 reference list as [25].

### S9. Dickman rho versus Buchstab omega and semismooth counting
- Sources seen (search snippets only): arXiv 1301.5293 "Approximately Counting Semismooth Integers" (generalised Buchstab identity; rho(u) plus a correction with rho(u-1) and a (1-gamma)x/log x factor; benchmarked to x = 2^40; authors not verified); arXiv 2604.22058 (Weingartner, 2026; Psi(x,y) ~ x rho(u), rough numbers ~ x omega(u)/log y). Read-status: snippet only. The Encyclopedia of Mathematics entry notes de Bruijn's approach loses accuracy when large comparable quantities are subtracted.
- Relevance: E uses rho only. A large-prime (semismooth) model would need the correction term, which is where the Buchstab-type refinement would enter. No source found compares E-with-correction against measured yield.

### S10. Bernstein, D.J., Lenstra, A.K., "A general number field sieve implementation", in Lenstra and Lenstra (eds.), The Development of the Number Field Sieve, LNM 1554 (1993), pp. 103-126
- Read-status: table-of-contents snippet only. Body not retrieved.

### S11. msieve polynomial selection scoring
- No msieve source, README or documentation was found by search. Read-status: none. The score used by msieve is not known from this search.

## 4. Open problems and "no analogue known" statements

1. Lenstra et al. 2003, Section 1, p. 2: "we did not attempt to address the uncertainties referred to above, namely to analyse the cycle-matching behavior of relations involving large primes. We are not aware of any progress in that area." (Open for large-prime yield prediction.)
2. Lenstra et al. 2003, Section 3, p. 6: "we did not test that assumption" (independence of the two sides' smoothness). Untested in that work.
3. Murphy 1999, Note 5.2.2, p. 86: the ranking is "independent of variations in B. Amongst all polynomials this is not necessarily true." Stated as an expectation for candidate sets, not verified.
4. Boudot et al. 2020, Section 3.1, p. 8: "the ranking is definitely not perfect."
5. Bai, Brent, Thome 2012, Section 2.2, p. 3: rectangular region and random-integer assumptions for the Murphy-type integral (stated as assumptions).
6. Murphy 1999, Section 5.3, p. 88: profiling of pairs "without sieving" is stated as the aim; the accuracy is not quantified in the thesis pages read.
7. Lenstra et al. 2003, Section 6, p. 12: the effect of large-prime matching on multi-polynomial variants: "may not be that effective".

## 5. Closest existing work to new ideas

- Sample sieving plus simulation (Ekkelkamp; Bai-Brent-Thome section 2.1): a short sieve as the basis of a relation simulator. This is already the closest known analogue to a per-candidate sampling estimator.
- Smoothness-count validation (Lenstra et al. 2003 Section 5): tested semi-smooth counts against rho/sigma_1 estimates; the same method applied per candidate pair would give an estimate-vs-sieve comparison, which is what Boudot's sample sieving does informally.
- E' (David-Zimmermann 2020) is the closest published fix to E's misranking; it is not read.

## 6. Excluded

- Pages on researchr.org and HAL (access blocked, no content).
- Search results for generic smooth-number asymptotics (Gorodetsky, de Bruijn Lambda) were not used as sources for NFS yield; they do not address E or yield.
- Third-party RSA challenge data in S2 and S3 (RSA-240, RSA-250, RSA-1024) is cited only as literature numbers. None is used as a test input.

## 7. Wanted PDFs I could not open

- T0: David, N., Zimmermann, P., "A New Ranking Function for Polynomial Selection in the Number Field Sieve" (2020). URLs seen: https://hal.inria.fr/hal-02151093 (blocked), https://core.ac.uk/download/362232364.pdf (403). Want: the definition of E', the experiments comparing E and E' with the sieved yield (rank of the best-yielding pair in E order; percentages), and the statement on skipping the sieving test. Filename: research/lit/pdf/david-zimmermann-2020-ranking.pdf
- T1: Ekkelkamp, W.H., "On the amount of sieving in factorization methods" (Leiden 2010). URL seen: https://scholarlypublications.universiteitleiden.nl/handle/1887/14567 (full text behind a library redirect). Want: the sampling procedure, the sample size needed for the 2% accuracy, the measured predicted-vs-actual table, and whether E is used. Filename: research/lit/pdf/ekkelkamp-2010-sieving-amount.pdf
- T1: Murphy, B.A., "Modelling the yield of number field sieve polynomials", ANTS-III (1998). DOI 10.1007/BFb0054858. Want: the sieving experiments, the yield model, and the factor-two property. Filename: research/lit/pdf/murphy-1998-ants-yield.pdf
- T1: Kleinjung, T., "On polynomial selection for the general number field sieve", Math. Comp. 75 (2006). DOI 10.1090/S0025-5718-06-01870-9. Want: the alpha/size/root ranking and any yield statements. Filename: research/lit/pdf/kleinjung-2006-polyselect.pdf
- T2: Kleinjung, T., "Cofactorisation strategies for the NFS and an estimate for the sieving step for factoring 1024-bit integers" (SHARCS'06 slides). URL seen: http://www.hyperelliptic.org/tanja/SHARCS/slides06.html (not fetched). Want: the large-prime yield model. Filename: research/lit/pdf/kleinjung-2006-sharcs-cofactor.pdf
- T2: Bernstein, D.J., Lenstra, A.K., "A general number field sieve implementation" (1993), LNM 1554 pp. 103-126. Want: any yield-to-smoothness comparison from the implementation. Filename: research/lit/pdf/bernstein-lenstra-1993-gnfs-impl.pdf
- T2: Bai, S., "Polynomial selection for the number field sieve", ANU thesis 2011. URL seen: https://maths-people.anu.edu.au/~brent/pd/Bai-thesis.pdf (not read in full). Want: the chapter on E and any measured sieve test vs ranking. Filename: research/lit/pdf/bai-2011-thesis.pdf
- T3: arXiv 1301.5293 "Approximately Counting Semismooth Integers". Want: the semismooth correction term for a large-prime E. Filename: research/lit/pdf/semismooth-1301.5293.pdf

## 8. Questions the implementation agents should answer by measurement

1. On a pool of candidate pairs from our own generator (with known factors in oracle/*.factors.txt), what is the Spearman rank correlation between E (or E with the large-prime correction) and the measured relations per second on the GPU sieve? Report the rank of the best-yielding pair in E order.
2. Measure the spread of real yield among pairs whose E values are within 1%, 5% and 10% of each other. Boudot et al. report about 10% for the top pair.
3. Measure the independence assumption directly: the joint smooth rate of (norm_f, norm_g) pairs over our sieve region versus the product of the marginal rates.
4. Measure the calibration error of rho-based predictions against our own smooth counts per side, at our factor-base bounds, at several (a, b) sizes. Compare with the 0.6-1.1 actual/estimate range in Lenstra et al.
5. Test whether a short sieve of a random subset of (a, b) pairs (for example 1-2% of the area) predicts the full-area relation count within 2%, as claimed by Ekkelkamp and Bai-Brent-Thome, on our own test numbers.
6. Measure how much of the yield variation among candidates is explained by the skew s and area shape by sieving the same polynomial at different s with the same E.
7. Measure the effect of the large-prime bound on the E ranking: does the ranking of the top 20 by E change when the rho term is replaced by a semismooth term (with the Buchstab-type correction)?
