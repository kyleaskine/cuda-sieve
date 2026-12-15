# Wanted PDFs for the polynomial-selection effort (merged from L0-L7, deduplicated, re-tiered by the coordinator)

Please put the files into `research/lit/pdf/` (git-ignored) under the suggested filenames. Tiers: T0 = a track cannot
be judged or a novelty claim cannot be made without it (two at most); T1 = top-ranked for a track, or wanted by
two or more agents, or a cross-discipline lead; T2 = important or may reveal ideas; T3 = background.
"Open host" means the agents saw a direct URL that serves the file but their fetch tool returned undecoded bytes;
a plain browser download should work. "Blocked" means the host refused the agents (bot protection or login).
Source code (CADO-NFS, msieve) is NOT wanted from you: both are already in `third_party/` and the implementation
agents can read them locally.

## T0 (two)

1. **Bai, Bouvier, Kruppa, Zimmermann, "Better polynomials for GNFS", Math. Comp. 85 (2016), pp. 2347-2367.**
   Wanted by L0 (T0), L1, L2, L3, L5 (T1). URLs seen: https://hal.archives-ouvertes.fr/hal-01089507 and
   https://hal.science/hal-01089507/document (both blocked); https://www.ams.org/journals/mcom/2016-85-298/S0025-5718-2015-03048-8
   (abstract only). Want: the construction with the new degree of freedom (the integer multiplier c in c*f1 + r*f0),
   its gain in size and E against earlier pairs, its cost, any "future work" sentence. This is the newest published
   change to size/root optimisation, so no novelty claim in that area is safe without it.
   File: `research/lit/pdf/bai-bouvier-kruppa-zimmermann-2016-better-polynomials.pdf`

2. **David, Zimmermann, "A new ranking function for polynomial selection in the number field sieve" (E'), 2020.**
   Wanted by L4 (T0), L0, L6 (T1). URLs seen: https://hal.inria.fr/hal-02151093 and https://hal.archives-ouvertes.fr/hal-02151093
   (blocked); https://core.ac.uk/download/362232364.pdf (403). Want: the E' formula, the example where Murphy E
   misranks, the measured agreement between E, E' and real sieve yield, the number of candidates sample-sieved.
   This is the closest published work to an evaluator track.
   File: `research/lit/pdf/david-zimmermann-2020-ranking.pdf`

## T1

3. **Bai, PhD thesis, "Polynomial selection for the number field sieve", ANU 2011.** Wanted by L1, L2 (T0), L3, L4, L7.
   Open host: https://maths-people.anu.edu.au/~brent/pd/Bai-thesis.pdf. Want: chapter 4 (the two Kleinjung algorithms
   as Bai describes them, costs), chapter 6 (root optimisation: effort-to-alpha curves, timings, hardware, CRT
   parameters), any statement of what is open. File: `research/lit/pdf/bai-2011-thesis.pdf`

4. **Murphy, PhD thesis, "Polynomial selection for the number field sieve integer factorisation algorithm", ANU 1999.**
   Wanted by L0-L5, L7 (seven agents). Open host: https://maths-people.anu.edu.au/brent/pd/Murphy-thesis.pdf.
   Want: alpha (sect. 3.2.3), E (sect. 5.2.1, eq. 5.7), the root sieve (pp. 84-86), the yield model, the
   further-work list. L4 and L7 read parts as page images only. File: `research/lit/pdf/murphy-1999-thesis.pdf`

5. **Kleinjung, "On polynomial selection for the general number field sieve", Math. Comp. 75 (2006), 2037-2047.**
   Wanted by L0-L5, L7 (L1 ranks it T0 for stage 1). URLs seen: https://www.ams.org/journals/mcom/2006-75-256/S0025-5718-06-01870-9
   (403 / abstract only); https://typeset.io/pdf/on-polynomial-selection-for-the-general-number-field-sieve-2ds2ee3iub.pdf
   (not opened). Want: the leading-coefficient construction, the lemma behind the collision search, size optimisation
   for non-monic linear g, any stated cost. File: `research/lit/pdf/kleinjung-2006-polyselect.pdf`

6. **Kleinjung, CADO workshop 2008 slides on polynomial selection, pages 21-30** (pages 1-20 were read by L1 and L7).
   Open host: https://members.loria.fr/EThome/cado2008/slides/kleinjung.pdf. Want: the last third, which L7 thinks
   covers root optimisation and timings. File: `research/lit/pdf/kleinjung-2008-polyselect-talk.pdf`

7. **Ekkelkamp, "On the amount of sieving in factorization methods", PhD thesis, Leiden 2010.** L4. URL seen:
   https://scholarlypublications.universiteitleiden.nl/handle/1887/14567 (library redirect). Want: the sampling
   procedure, sample size for the claimed 2% accuracy, the predicted-versus-actual table. This is the one published
   yield predictor that is not E. File: `research/lit/pdf/ekkelkamp-2010-sieving-amount.pdf`

8. **Murphy, "Modelling the yield of number field sieve polynomials", ANTS-III (1998), LNCS 1423, DOI 10.1007/BFb0054858.**
   L4. Want: the sieving experiments behind the yield model. File: `research/lit/pdf/murphy-1998-ants-yield.pdf`

9. **Gama, Nguyen, Regev, "Lattice enumeration using extreme pruning", EUROCRYPT 2010 (full version).** L6, cross-discipline
   (same shape: cheap bound, expensive exact test). Not on the author page. Want: the pruning-profile cost model.
   File: `research/lit/pdf/gama-nguyen-regev-extreme-pruning.pdf`

10. **Prest, Zimmermann, "Non-linear polynomial selection for the number field sieve", J. Math. Cryptol. 2012 (HAL inria-00540483).**
    L5 (T1). Blocked (Anubis). Want: degree-3 nonlinear pairs, resultant bound, digit range, measured yield.
    File: `research/lit/pdf/prest-zimmermann-nonlinear-polyselect.pdf`

11. **Coxon, "On the number field sieve: polynomial selection and smooth elements in number fields", PhD thesis, Queensland 2012.**
    L3 (T1). URL seen: https://core.ac.uk/download/15154606.pdf (not fetched). Want: the chapter on special
    number field sieve factorisations, section "Polynomial selection methods for special cases".
    File: `research/lit/pdf/coxon-2012-polyselect-thesis.pdf`

12. **Lenstra, Lenstra, Manasse, Pollard, "The factorization of the ninth Fermat number", Math. Comp. 61 (1993), 319-349.**
    L3 (T1). Open host: https://pub.math.leidenuniv.nl/~lenstrahw/PUBLICATIONS/1993f/art.pdf. Want: the polynomial,
    the time split, any remark on special polynomials. File: `research/lit/pdf/lenstra-1993-f9.pdf`

13. **Silverman, "Optimal parameterization of SNFS", J. Math. Cryptology 1(2) (2007), DOI 10.1515/JMC.2007.007.**
    L3 ranked it T0; the coordinator holds the T0 slots for two papers and puts this at the top of T1. Only an
    aggregator page was seen (https://www.bohrium.com/paper-details/optimal-parameterization-of-snfs/811993433953533952-18683).
    Want: whether the model covers polynomial degree and form. File: `research/lit/pdf/silverman-2007-optimal-snfs.pdf`

## T2

14. Bai, Brent, Thome, "Root optimization of polynomials in the number field sieve", Math. Comp. 84 (2015) journal version
    (L2 and L7 read the arXiv text, 1212.1958, in full; the journal version may add an experimental section).
    https://maths-people.anu.edu.au/brent/pd/rpb254.pdf. File: `research/lit/pdf/bai-brent-thome-2015-root-opt.pdf`
15. Bouvier, PhD thesis (Lorraine 2015), size-optimisation chapter. Only slides seen
    (https://www.math.u-bordeaux.fr/~cbouvier002/thesis/Bouvier.thesis.slides.pdf). `research/lit/pdf/bouvier-2015-thesis.pdf`
16. Bai, Gaudry, Kruppa, Thome, Zimmermann, "Factorization of RSA-220 with CADO-NFS" (HAL hal-01315738): the missing
    cost data point at 220 digits (polynomial selection versus sieving). `research/lit/pdf/bai-2016-rsa220.pdf`
    (Reading a paper about a published factorisation is fine; no such number is ever a test input here.)
17. Yang et al., ePrint 2013/583, geometric/"ideal" polynomial criterion. `research/lit/pdf/yang-2013-polyselect.pdf`
18. Murphy, Brent, "On quadratic polynomials for the number field sieve", ANU TR-CS-97-17,
    https://maths-people.anu.edu.au/brent/ftp/rpb178tr.html. `research/lit/pdf/murphy-brent-1998-quadratic.pdf`
19. Barbulescu, Lachand, arXiv:1403.0184 (rigorous alpha; asymptotic smooth proportion). `research/lit/pdf/barbulescu-lachand-1403.0184.pdf`
20. Coxon, arXiv:1109.6398 (nonlinear selection, sections 4-5) and arXiv:1412.6011 (Montgomery's method), full texts.
    `research/lit/pdf/coxon-1109.6398.pdf`, `research/lit/pdf/coxon-1412.6011.pdf`
21. Kleinjung, "Cofactorisation strategies for the NFS and an estimate for the sieving step for factoring 1024-bit integers",
    SHARCS 2006 slides (http://www.hyperelliptic.org/tanja/SHARCS/slides06.html). `research/lit/pdf/kleinjung-2006-sharcs-cofactor.pdf`
22. Bernstein, Lenstra, "A general number field sieve implementation", LNM 1554 (1993), pp. 103-126. `research/lit/pdf/bernstein-lenstra-1993.pdf`
23. Buhler, Lenstra, Pomerance, "Factoring integers with the number field sieve", LNM 1554 (1993), pp. 50-94 (SNFS degree/form table).
    `research/lit/pdf/buhler-lenstra-pomerance-1993-nfs.pdf`
24. Gaudry, Gremy, Videau, "Collecting relations for the NFS in GF(p^6)", LMS J. Comput. Math. 2016 (Galois-orbit sieving).
    `research/lit/pdf/gaudry-gremy-videau-2016.pdf`
25. Hyperband, arXiv:1603.06560 sections 3-4, and Karnin-Koren-Somekh ICML 2013 (successive halving bound),
    http://proceedings.mlr.press/v28/karnin13.pdf. `research/lit/pdf/hyperband-1603.06560.pdf`, `research/lit/pdf/karnin-2013-halving.pdf`
26. Elkenbracht-Huizing 1996 pp. 104-114: already in `research/lit/pdf/`; L5 read only pp. 99-104 (no action for you).

## T3

27. Barbulescu, Gaudry, Guillevic, Morain, arXiv:1408.0718 (use v3): GJL and conjugation, automorphism list for the siever question.
28. Sarkar, Singh, ePrint 2015/944 and 2016/537: method A and conjugation for composite n.
29. Joux, Lercier, "Improvements to the general number field sieve for discrete logarithms in prime fields", Math. Comp. 72 (2003),
    https://perso.univ-rennes1.fr/reynald.lercier/file/JL03.pdf.
30. Joux, Lercier, Smart, Vercauteren, "The NFS in the medium prime case", CRYPTO 2006,
    https://iacr.org/archive/crypto2006/41170323/41170323.pdf.
31. Yang/semismooth counting, arXiv:1301.5293 ("Approximately counting semismooth integers").
32. Cunningham tables (Brillhart-Montgomery-Silverman) for Aurifeuillian splits; Thome 2022 CSE291 lecture 9 slides;
    Miele-Bos-Kleinjung-Lenstra CHES 2014 is already in `research/lit/pdf/`.
(Suggested filenames for T3: any short name; keep the arXiv/ePrint number in it.)
