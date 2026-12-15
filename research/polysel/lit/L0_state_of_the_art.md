# L0: State of the art of polynomial selection for GNFS

## 1. Question

Reconstruct the state of the art of polynomial selection (polsel) for the General Number Field Sieve (GNFS, 100-250 digit general integers):

(a) the pipeline (generation by base-m or Kleinjung 2008, size optimisation, root optimisation, Murphy E ranking) and the practical cost of each stage relative to sieving at about 120, 150, 180, 220 and 240 digits;
(b) how Murphy E improves with search effort, and how E translates to sieving time;
(c) what is PROVEN, HEURISTIC, EMPIRICAL or BELIEVED (existence and size of base-m polynomials, expected best E versus effort, optimal degree, lower bounds on norm products);
(d) the open problems, quoted from papers, theses and talks;
(e) which degree (4, 5, 6) is used at which digit size, and why.

Read-status legend used below: FT = full text read (PDF pages viewed); AB = abstract read; SN = search snippet only; SUM = read only through a WebFetch summary (not raw text, verify before quoting); NR = not read.

## 2. Summary answer

1. Pipeline: generation (base-m, then Kleinjung 2008 "a_{d-2} small by construction"), size optimisation (translation plus rotation, local descent, Thome slides), root optimisation (Bai-Brent-Thome 2015, Hensel lifting plus a root sieve), then sample sieving or E/E' filtering of the top candidates (Boudot 2020).
2. Measured cost share of polsel: RSA-240 (240 digits) used 76 core-years of search out of about 1000 core-years total (7.6%, FT). RSA-768 (232 digits) used about half a year on 80 cores, about 3% of sieving (FT). Kleinjung's 2008 slides give polsel/sieve ratios of about 4% (RSA-512, 155 digits), about 1.6% (RSA-576, 174 digits) and about 0.14% (RSA-640, 193 digits) (FT, units and wall/CPU basis unclear). I found NO source giving polsel cost at 120, 150, 180 or 220 digits.
3. Murphy E gains: Murphy's RSA-140 selection gave a 2x cut in expected sieving time (extrapolated from RSA-130) and a 1.4x smaller matrix (FT, thesis p.13). The top Murphy-E pair for RSA-240 finds about 10% fewer relations than the pair chosen by sample sieving (FT, Boudot 2020 p.8). I found no source giving a measured E-gain per tenfold of search effort. This is a gap.
4. Degree: asymptotic optimum d = (3 ln N / ln ln N)^(1/3) (heuristic). Records: d=5 for RSA-140 (1999), d=6 for RSA-768 and RSA-240 (2009, 2019). CADO-NFS default parameter files: d=4 at a 90-digit example, d=5 at 100, 150 and 200 digits (SUM). Applying the asymptotic formula (my arithmetic, no o(1) terms) gives d about 4.7 at 80 digits, 5.0 at 100, 5.3 at 120, 5.7 at 155, 6.3 at 232 digits.
5. Proven vs heuristic: the base-m / Kleinjung constructions are algebraic identities (PROVEN); their yield, the expected count of good pairs (e.g. 2^64 for RSA-768 class), the asymptotic degree and the E model are HEURISTIC or EMPIRICAL. Murphy's E model matches sieving experiments to a stated accuracy (EMPIRICAL). Ekkelkamp's sieve-yield prediction is within 2% (SUM).
6. Open: Murphy (1999) calls polsel "a major open problem for the number field sieve since its inception" (AB). RSA-768 authors (2010) say the search "is the subject of active research" (FT). Murphy asks whether quintics have more roots mod p "on average" (FT, p.50). See section 4.
7. Confidence: medium. Murphy 1999, Kleinjung 2008 slides, Kleinjung 2010 and Boudot 2020 were read in substance. Bai-Brent-Thome and CADO parameter files were read only through summaries. Bai-Bouvier-Kruppa-Zimmermann 2016 (the newest size-optimisation method) was NOT read in full, and that is the main gap.

## 3. Sources

### 3.1 Kleinjung, Aoki, Franke, Lenstra, Thome, Bos, Gaudry, Kruppa, Montgomery, Osvik, te Riele, Timofeev, Zimmermann, "Factorization of a 768-bit RSA modulus", CRYPTO 2010, LNCS 6223, pp. 333-350
- URLs: local copy research/lit/pdf/kleinjung-2010-rsa768.pdf (read); https://ir.cwi.nl/pub/16870/16870D.pdf (SN).
- Read status: FT, pp. 333-337 (sections 1, 2.1, 2.2, 2.3 first part).
- What it says: polsel took "half a year on 80 processors", "about 3% of the main task, the sieving", which "took almost two years on many hundreds of machines" and "would have taken about fifteen hundred years" on one 2.2 GHz core. 80 cores x half a year is about 40 core-years. Search was over "at least 2*10^18 pairs" (p.337). An earlier 2005 search of "three months on a cluster of 80 Opteron cores (20 core years)" gave "three pairs of polynomials of comparable quality"; a 2007 EPFL search of about 20 core-years found "a couple of candidates of similar quality" (p.337). Degrees: f1 of degree 6, f2 linear (d1=6, d2=1), leading coefficient of f1 a multiple of 258060 (p.337).
- On the search: "How the search is best conducted is the subject of active research; current approaches are guided by experience, helped by luck, and profit from patience." (p.336). The paper also says the search "involves extensive searches, comparing choices based on smoothness probabilities" (p.336).
- Numbers: polsel about 3% of sieving; sieving about 1500 single-core years; at least 2*10^18 pairs examined. The leading-coefficient search bound for RSA-240 is in 3.2 (Boudot 2020).

### 3.2 Boudot, Gaudry, Guillevic, Heninger, Thome, Zimmermann, "Comparing the difficulty of factorization and discrete logarithm: a 240-digit experiment", CRYPTO 2020 (arXiv:2006.06197)
- URLs: https://arxiv.org/pdf/2006.06197 (SN); local copy research/lit/pdf/boudot-2020-rsa240.pdf (read).
- Read status: FT, pp. 1-8 (sections 1-3.1, 4 start), plus pp. 14-15 (section 4.2, not relevant).
- What it says: RSA-240 polsel used Kleinjung's algorithm with improvements from [3], degrees 1 and 6, "P = 2*10^7", leading coefficient f1,6 divisible by 2, 3, 5, 7, 11 (FT p.7). Search up to f1,6 = 2*10^12. Cost "about 76 core-years", "12 days of calendar time". They kept the top 20 by Murphy-E and top 20 by the modified E' of [14]; sample sieving decided between two winners. Caveat: "the ranking is definitely not perfect [14]"; the top Murphy-E pair found 10% fewer relations than the chosen pair (FT p.8).
- DLP-240 (795-bit prime) used Joux-Lercier with d=4, "which is optimal for this size", search about 152 core-years, 18 days, kept the top 100 by Murphy-E (FT p.7).
- Totals: about 1000 core-years for RSA-240 and 3200 core-years for DLP-240, measured on Xeon Gold 6130 cores (FT p.2). So polsel is 7.6% of the RSA-240 total.
- Read-only snippet: RSA-250 sieving about 2450 core-years plus about 250 core-years of matrix (from a news summary, not checked against the paper; do not use without verification).

### 3.3 Murphy, B. A., "Polynomial selection for the number field sieve integer factorisation algorithm", PhD thesis, ANU, July 1999
- URLs: https://maths-people.anu.edu.au/brent/pd/Murphy-thesis.pdf (cached locally as a PDF; read); search results list the same URL.
- Read status: AB, TOC, pp. 11, 12-13, 50, 73-74 (FT for these pages); other chapters NR.
- What it says:
  - Abstract (AB): "Polynomial selection has been a major open problem for the number field sieve since its inception." The thesis models "polynomial yield" from size and root properties.
  - p.11: for RSA-140, "we fix a degree d (for us usually d = 5) then seek m ~ N^(1/(d+1))". The quadratic-pair method "is too low to compete with quintic polynomials" for sufficiently large integers.
  - p.13 (section 1.4.3): RSA-140 selection gave "a decrease by a factor of two in the expected sieving time (extrapolated from RSA-130)" and a matrix about 1.4x smaller. RSA-140 pair yield about 8x a random pair; RSA-155 about 13.5x.
  - p.74 (summary of section 4.2.4): "With the degree d as high as d = 5 we find polynomials with much better root properties than when d = 2 ... due to extra tricks ... which rely on d being at least four." Root properties can change yield "by up to a factor of 4" for RSA-size N (model, Fig. 4.6, alpha in [-7, 0]).
  - p.50 (section 3.2.4): choice of d "is crucial to controlling the size of the values inspected"; "A thorough examination of this topic is not within the scope of this thesis."
  - Definition of E: the thesis models yield via alpha(F) and a Dickman-rho sieve model (chapters 3-4, TOC seen; body not read beyond pp. 50, 73-74). I did not read the exact formula for the Murphy E score as used by CADO-NFS. The Bai-Brent-Thome summary (3.5) says their paper does not define Murphy E and uses alpha instead.

### 3.4 Kleinjung, T., "Polynomial selection", slides, CADO workshop Nancy 2008
- URLs: https://members.loria.fr/EThome/cado2008/slides/kleinjung.pdf (fetch returned binary; cached copy read).
- Read status: FT, all 30 slides.
- What it says: the "2008 algorithm" gives a_{d-2} small by construction, "yields very large skewness values", "has never been published" and is "implemented in Cado-NFS" (slide 3). Asymptotic degree d = (3 log N / log log N)^(1/3) with sieving area about L(1/3, (64/9)^(1/3)) (slide "Asymptotic considerations"). Remark: "polynomial pairs of degree d and d-1 would be ok", but for the coefficient-range product "= L(1, 7/8) => cannot find such polynomial pairs" (same slide). Note: the RSA-768-class example "expect to find 2^64 such polynomial pairs" with cost much less than 2^64 (slide "Polynomials with large skewness"). Analysis: for M = 2^90, P = 2^39, one collision costs 2^46 pairs (slide "Analysis"). "Some results" table (last slide):
  - RSA512: sieving about 0.25 a, polsel 4 d (three runs), improvement 0.84, 0.8, 0.84;
  - RSA576: sieving about 2.5 a, polsel 15 d, improvement 0.87;
  - RSA640: sieving about 20 a, polsel 10 d, improvement 0.77 (?).
  - "improvement = time for new pol. pair / time for old pol. pair". Units of "a" and "d" are years and days as printed; the basis (single core or cluster) is not stated.

### 3.5 Bai, Brent, Thome, "Root optimization of polynomials in the number field sieve", Math. Comp. 84 (2015), 2447-2457 (arXiv:1212.1958, IACR ePrint 2012/691)
- URLs: https://arxiv.org/abs/1212.1958 (AB); https://ar5iv.arxiv.org/html/1212.1958 (SUM); https://eprint.iacr.org/2012/691 (SN).
- Read status: AB; SUM for the body.
- What it says: quality is "modelled in terms of size and root properties". Root property: expected p-valuation nu_p(F) = n_p p/(p^2-1) (Eq. 4 per SUM). alpha(F) = sum over p <= B of (1/(p-1) - nu_p(F)) log p, "often negative". Algorithms: Hensel lifting plus a root sieve on congruence classes modulo small prime powers. Operation count (SUM, Sec. 4): Murphy's root sieve about U V sum(log B / log p) against Algorithm 2 about U V sum(1); at B = 200 these are about 2705 and 46 (an operation count, not a measured speed-up). Quintic or sextic f with linear g is the normal case; "sextic polynomials were used for RSA-768" (SUM).
- Numbers: no E improvement or runtime figures given (SUM).

### 3.6 Bai, Bouvier, Kruppa, Zimmermann, "Better polynomials for GNFS", Math. Comp. 85 (2016), 861-873, DOI 10.1090/mcom3048
- URLs seen: https://www.ams.org/journals/mcom/2016-85-298/S0025-5718-2015-03048-8 (AB/SN); https://hal.archives-ouvertes.fr/hal-01089507 and https://hal.science/hal-01089507/document (both blocked, Anubis).
- Read status: AB and SN only. NOT read in full.
- What it says (AB, SN): "a new degree of freedom" that "further improve[s] the size property"; a polynomial for RSA-768 better than the one used, and a polynomial for RSA-1024 "that outperforms the best published one" (UNSW seminar abstract, SN). Per CSE291 slides (FT, slide 12) the method is described in "Better polynomials for GNFS" and the CADO source.
- BBKZ improvement is an LLL/BBKZ lattice step before local descent (CSE291 lecture slide 11, FT: "Apply the LLL algorithm before calling the local descent algorithm to pre-optimize the starting polynomial pair").

### 3.7 Thome, E., "CSE291-14: The Number Field Sieve", lecture slides, UCSD, Feb 2022 (part 4b: polynomial selection)
- URLs: https://members.loria.fr/EThome/teaching/2022-cse-291-14/slides/cse-291-14-lecture-09.pdf (read via local copy).
- Read status: FT, slides 1-14 of 61 (part 4b and the NFS overview).
- What it says: size optimisation by translation t and rotation r (slide 9, goal "minimize some size estimator"). Local descent "Works fine for d <= 5" (slide 10); "for larger degrees, the local descent algorithm is often stuck in minima close to the starting polynomial pair" (slide 11). Ideas: initial translations (slide 12, example for d=6) and LLL pre-optimisation (slide 11). Polsel conditions (slide 14): f1 and f2 irreducible, coprime, common root mod N; "linear polynomial selection: deg(f1) = 1 ... in practice d = deg(f2) in {4, 5, 6} depending on the size of N." Slide 8: modular computations of roots of N - x^d mod p can be amortised with a special-q-like technique, "aim at m1 = p1 p2 q with fixed q".

### 3.8 Yang, Meng, Wang, Wang, Zhang, "Polynomial selection for the number field sieve in an elementary geometric view", IACR ePrint 2013/583 (rev. 2019)
- URL: https://eprint.iacr.org/2013/583 (AB).
- Read status: AB.
- What it says: an "ideal" criterion (small leading coefficient, uniform skew, alternating signs); two practical criteria: keep the leading coefficient small, and make the d-2 coefficient negative. States these "are confirmed by lots of experiments and adopted by Cado-NFS" (AB). No numbers in the abstract. Treat as EMPIRICAL folklore until the body is read.

### 3.9 CADO-NFS parameter files (tasks.polyselect.*)
- URLs: https://github.com/cado-nfs/cado-nfs/blob/master/parameters/factor/params.c100 (SUM); params.c90, c150, c200 (same host, SUM). The gitlab.inria.fr raw URL is blocked (Anubis).
- Read status: SUM. Values as summarised; verify against the raw files before use.
- c100 (SUM): degree 5, P = 7000, admax = 1680, adrange = 60, incr = 30, nq = 15625, nrkeep = 24, ropteffort = 1.2.
- c150 (SUM): degree 5, P = 290000, admin = 2160, admax = 14e4, adrange = 1260, incr = 420, nq = 156250, nrkeep = 72, sopteffort = 3, ropteffort = 25.
- c200 (SUM): degree 5, P = 1e7, admax = 1e7, adrange = 1e3, incr = 60, nq = 3125, nrkeep = 200 (no ropteffort).
- c90 documented example (SUM): degree 4, P = 10000 ("setting a large value will most likely find better polynomials, but the number of found polynomials will be smaller"), admin = 0, admax = 100e3, incr = 60, nrkeep = 40 ("number of polynomials kept in stage 1 (size optimization)"), adrange = 5000, nq = 256, sopteffort = 0, ropteffort = 0.2 ("how much effort is spent in stage 2 (rootsieve)"; rootsieve time roughly proportional).
- Note: the c150 and c200 degree-5 defaults and the c90 degree-4 example are CADO defaults, not an optimality result.

### 3.10 msieve
- URL: https://github.com/radii/msieve/blob/master/Readme.nfs (SUM); https://github.com/radii/msieve (SUM).
- Read status: SUM.
- What it says: the Readme describes polynomial generation as Step 1 of four ("Select Polynomial"), with "NFS works better if you budget a sizable chunk of time for selecting polynomials", a time limit option, and restartability. It gives no degree rule, no E figure and no timing. Cites Murphy 1999 and Kleinjung 2006 as background.

### 3.11 Kleinjung, T., "On polynomial selection for the general number field sieve", Math. Comp. 75 (2006), 2037-2047
- URLs: https://www.ams.org/journals/mcom/2006-75-256/S0025-5718-06-01870-9 (AB, SN).
- Read status: AB. Body NR.
- What it says: an improvement of the Montgomery-Murphy first stage, extending it to non-monic linear g (AB as paraphrased in search). No numbers read.

### 3.12 Bai, S., "Polynomial selection for the number field sieve", PhD thesis, ANU, Sep 2011
- URL: https://maths-people.anu.edu.au/~brent/pd/Bai-thesis.pdf (cached locally; read).
- Read status: AB (abstract), front matter. Chapters NR (table of contents partly seen in search snippet: "two-stage method", Stage 1 and Stage 2 under a root-sieve chapter).
- What it says (abstract, FT): polsel in three stages: generation, size optimisation, root optimisation. Size optimisation "is based on determining a translation and then locally optimizing"; root optimisation "based on Hensel's lifting lemma and a root sieve on congruence classes modulo small prime powers"; "some recent progress on polynomial selection using lattice reduction".

### 3.13 David, N. and Zimmermann, P., "A new ranking function for polynomial selection in the number field sieve" (HAL hal-02151093)
- URLs: https://hal.archives-ouvertes.fr/hal-02151093 (blocked, Anubis). Search snippet (SN) only.
- Read status: SN. The modified estimator E' is cited by Boudot 2020 (FT p.7) as "the modified estimator E' suggested in [14]".

## 4. Open problems and "no analogue known" statements

Quotes with location and read-status.

1. Murphy 1999, abstract (AB): "Polynomial selection has been a major open problem for the number field sieve since its inception."
2. Murphy 1999, section 3.2.4, p.50 (FT): "Quintic polynomials for example, can have more roots in Z_p for p >= 3 than quadratic polynomials, but (on average) do they?" and "A thorough examination of this topic is not within the scope of this thesis."
3. Murphy 1999, section 4.2.4, p.73 (FT): "It is not clear in advance that we should expect differences in yield similar to those exhibited on quadratic polynomials" (for larger N).
4. Kleinjung et al. 2010, section 2.2, p.336 (FT): "How the search is best conducted is the subject of active research; current approaches are guided by experience, helped by luck, and profit from patience."
5. Kleinjung et al. 2010, section 2.2, p.336 (FT): "Exploiting this involves extensive searches, comparing choices based on smoothness probabilities ..."; the search "is the subject of active research" (same page).
6. Boudot et al. 2020, section 3.1, p.7 (FT): "Note that although there is a clear correlation between the efficiency of a polynomial pair and its Murphy-E value, the ranking is definitely not perfect [14]."
7. Kleinjung 2008 slides, "Asymptotic considerations" (FT): the product of coefficient ranges L(1, 7/8) gives "cannot find such polynomial pairs"; "polynomial pairs of degree d and d-1 would be ok" (remark on same slide). Heuristic; open whether a construction reaches it.
8. Kleinjung 2008 slides, "Size optimization / larger degree" and Thome 2022 slide 11 (FT): "for larger degrees, the local descent algorithm is often stuck in minima close to the starting polynomial pair".
9. Bai, Brent, Thome 2015 (SUM, sections 2.3, 5.3): ramified primes need "careful computation modulo prime powers", the general case is left open; "Size [is] ignored" in their root algorithms; quadratic rotations "can be used for sextic polynomials" but no results are given; stage 2 discards points off the sublattice "which may miss" good polynomials, "often happens" but not quantified.
10. Kleinjung 2010, section 2.2 (FT): base-m construction gives coefficients n^(o(1)) "for n -> infinity" only; the "exploitation" to get small coefficients is open.
11. Thome 2022 slide 12 (FT): the initial-translation rule (roots of the cubic a_{d-3}) is a heuristic choice ("some methods are also used", "more details in Better polynomials for GNFS and source code"); no proof of coverage.

## 5. Closest existing work to new ideas

- Amortised special-q style computation of modular roots of N - x^d mod p over a fixed q (Thome 2022 slide 8; Kleinjung 2008 "Special q" slide, FT): "Initialisation costs drop ... cost drops to a few modular additions + multiplications per generated pair". This is the closest existing idea to a GPU-friendly polsel stage 1 (batch modular arithmetic across q). It is not a GPU result.
- Root sieve on congruence classes mod small prime powers (Bai-Brent-Thome 2015) is the existing root-optimisation method; any GPU root sieve would be an implementation of this, not a new algorithm.
- The E' ranking of David-Zimmermann (SN) is the existing answer to the ranking failure noted by Boudot 2020.

## 6. Excluded

- Wikipedia pages (General number field sieve, SNFS) cited only as pointers. The SNFS degree rule (d=6 typical, d=5 or 4 for special forms) is for special-form numbers, not GNFS.
- A small single-case study claiming d=4 beats d=5 at 100 digits (search snippet, Iraqi journal). One number, no protocol. Not used.
- The Korean paper (koreascience JAKO201632747975246): not read; search snippets only.
- A typeset.io copy of Kleinjung 2006 and the Bouvier PhD slides (www.math.u-bordeaux.fr Bouvier.thesis.slides.pdf, read partly: only the section outline, not the polsel slides): not used for numbers.
- The cognition.com RSA-260 blog: not used for polsel.
- Media summary giving RSA-250 sieve core-years (2450): unverified snippet, not used.

## 7. Wanted PDFs I could not open

Tier T0 (blocks the track):
1. Bai, Bouvier, Kruppa, Zimmermann, "Better polynomials for GNFS", Math. Comp. 85 (2016). URLs seen: https://hal.archives-ouvertes.fr/hal-01089507 (Anubis block), https://hal.science/hal-01089507/document (Anubis block), https://www.ams.org/journals/mcom/2016-85-298/S0025-5718-2015-03048-8 (abstract only). Want: the size-optimisation algorithm with the new degree of freedom; the quantitative gain in size vs previous RSA-768 pair; the search cost; the E values for RSA-768 and RSA-1024 pairs; any "open" sentence. Suggested filename: research/lit/pdf/bai-bouvier-kruppa-zimmermann-2016-better-polynomials.pdf.

Tier T1:
2. David, Zimmermann, "A new ranking function for polynomial selection in the NFS" (E'). URLs: https://hal.archives-ouvertes.fr/hal-02151093 (blocked); core.ac.uk variant not reached. Want: the E' formula; the failure example of Murphy E; the correlation with sieve yield. Filename: research/lit/pdf/david-zimmermann-2019-E-prime-ranking.pdf.
3. Kleinjung, "On polynomial selection for the general number field sieve", Math. Comp. 75 (2006). URL: https://www.ams.org/journals/mcom/2006-75-256/S0025-5718-06-01870-9 (abstract only). Want: the 2006 search statistics and E or norm values vs search effort. Filename: research/lit/pdf/kleinjung-2006-polyselect.pdf.
4. Bai, Brent, Thome 2015 journal version (arXiv:1212.1958 full PDF). URL: https://arxiv.org/pdf/1212.1958 (not fetched raw). Want: the root-sieve algorithm, the table of E gains, the stage-2 costs. Filename: research/lit/pdf/bai-brent-thome-2015-root-opt.pdf.
5. Murphy 1999 thesis chapters 5-7 (the local copy is read at pp. 11-13, 50, 73-74 only). Want: the E definition (chapter 4/5), the polsel-time table, the conclusions/further-work list (chapter 7). Filename: research/lit/pdf/murphy-1999-thesis.pdf (already cached as the local file under the tool-results directory; copy).

Tier T2:
6. Bouvier, C., PhD thesis (Lorraine, 2015), NFS size-optimisation chapter; slides at https://www.math.u-bordeaux.fr/~cbouvier002/thesis/Bouvier.thesis.slides.pdf (read only the outline). Want: E-vs-time tables for size optimisation. Filename research/lit/pdf/bouvier-2015-thesis.pdf.
7. Bai 2011 thesis chapters on root optimisation (cached local, read abstract only). Want: the stage-2 root-sieve cost and the E-gain tables. Filename research/lit/pdf/bai-2011-thesis.pdf.
8. Yang et al. 2013 (ePrint 2013/583) full text. Want: the "ideal" criterion experiments. Filename research/lit/pdf/yang-2013-geometric-polyselect.pdf.
9. RSA-220 paper, Bai, Gaudry, Kruppa, Thome, Zimmermann, CADO-NFS (HAL hal-01315738). Want: polsel and sieve core-years at 220 digits (the missing data point). Filename research/lit/pdf/bai-2016-rsa220.pdf.

Tier T3:
10. CADO-NFS parameter files params.c120 ... c200 raw (GitHub, SUM only so far) and CADO-NFS polyselect documentation.
11. msieve Readme.nfs raw (SUM).

## 8. Questions for measurement (implementation agents)

1. On our own generated composites at 120, 150, 180 digits (factors recorded in oracle/*.factors.txt), measure wall time of polyselect (CADO stage 1 with nrkeep and stage 2 with ropteffort) against the sieve time to a fixed relation count. This fills the gap at 120/150/180 digits.
2. Measure best Murphy E (and E') as a function of effort: sweep nq, P and admax by factors of 10 and record E of the best pair and the sieve time after sample sieving. This answers "E per tenfold effort" for our setup.
3. Check how well Murphy E predicts the sieve yield on our own pairs (sample sieving over a q-range, as in Boudot 2020 section 3.1). Report the rank correlation, and the fraction of relations lost by taking the top E pair (Boudot reported 10%).
4. Find the degree break-even by digit size: for the same effort, compare d=5 and d=6 (and d=4 at 100 digits) on our composites, measuring total time to the same number of relations.
5. Measure the root-optimisation (ropteffort) gain against its time: the E gain per second of stage 2.
6. Test whether amortised modular root computation over special-q (Thome 2022 slide 8) is the dominant cost of stage 1 on our hardware, before any GPU effort on polsel.
7. Confirm the CADO defaults summarised in section 3.9 against the raw parameter files; those numbers are SUM and must not be quoted as verified.
