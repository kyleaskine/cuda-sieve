# L2: size optimisation and root optimisation of GNFS polynomials

## 1. Question

What are Murphy's alpha and E, and their known weaknesses? How do the rotation f + (ux+v)g and the root sieve work (Murphy; Kleinjung; Bai-Brent-Thome 2015; Bai-Bouvier-Kruppa-Zimmermann 2016; Bai's 2011 thesis; CADO-NFS polyselect_ropt; msieve)? What are the search-box sizes, the role of a third rotation parameter w and of translation, how alpha is approximated and then computed exactly, how much alpha improves with effort, what is unsolved, and what is known about GPU ports? Also: size optimisation by norm minimisation over translations, rotations and skewness (Kleinjung, Bai-Zimmermann, CADO sopt), its complexity, and what is open.

Caveat up front: this run was short. I read the two Bai-Brent-Thome-era and Murphy-E papers in full (via ar5iv HTML), parts of Thome's 2022 lecture slides, and two sections of the RSA-768 paper already in the repository. I could not open the Bai thesis, the 2016 BBKZ paper, Kleinjung's 2006 paper, the Murphy thesis, or the CADO-NFS source. Several questions (effort-to-alpha curves, size-optimisation complexity, a third rotation parameter w, GPU ports) are therefore not answered from a read source. They are listed as gaps.

## 2. Summary answer

1. Murphy's alpha is alpha(f) = sum over primes p of (log p)(1/(p-1) - cont_p(f)), where cont_p(f) is the average p-valuation of F(a,b) over coprime pairs. Root form: alpha_p(f) = log p (1/(p-1) - (p/(p+1)) sum_k n_{p^k}(f)/p^k). Read in arXiv 1403.0184, sections 2.1-2.2. Status: PROVEN (convergence and error bound in that paper).
2. Murphy's E(F,G) combines alpha with the real roots and a sieve-region average. The text says it "takes into account the real roots ... but it is more costly to compute and not much more accurate than alpha(f)" (1403.0184, section 1). No formula for E is given in any source I read. Confidence in that weakness claim: medium (one source, secondhand quote).
3. Rotation: f_{u,v}(x) = f(x) + (ux+v) g(x) with g linear. It leaves g and the rotated pair's norm structure intact and changes only root properties (Bai-Brent-Thome, section 3). Read, full text.
4. Root sieve (Murphy's, Algorithm 1 in Bai-Brent-Thome): cost O(UV*B/log B) for a search box |u|<=U, |v|<=V and root bound B. A faster root sieve (Algorithm 2) handles only primes and gives a count of 46 versus 2705 operations at B=200. These are operation counts, not timings. Read, full text.
5. Two-stage method: Stage 1 searches small residues mod each prime power, Stage 2 sieves the sublattice (u0 + gamma M, v0 + beta M) with M the product of the chosen prime powers, costing about O(UV*B/(M^2 log B)). Read, full text.
6. The 2015 paper reports no measured alpha gains or runtimes. The effort-to-alpha curve is therefore not established from any source I read. Confidence: high that the gap exists in this paper; the answer must come from the Bai thesis or BBKZ 2016.
7. Size optimisation (Kleinjung 2008 as shown in Thome's slides): translation f1(X+t) and rotation f1 + r f0 (deg r < bound) keep Res(f0,f1) invariant. Local descent (small translation or rotation that lowers the norm, repeated) works for d <= 5. For larger d it gets stuck, and two fixes are used: initial translations from integer roots of a cubic in t, and an LLL pre-optimisation. Read from slides 9-13, which are readable.
8. BBKZ 2016 (as summarised in slide 13): an LLL/BKZ search over the lattice spanned by the coefficient vectors of f1, f0, X f0, X^2 f0, ... finds c f1 + r f0 with integer c, not restricted to c = 1. The output pair has Res(f0~, f1~) = c Res(f0, f1). This is the "new degree of freedom". Read from slides only; the paper itself was not opened.
9. Murphy-style averaged smoothness over the sieve region has "no explicit formula for rho" and is "too costly" (Thome slide 22). The L2 rectangular norm, which is an exact polynomial in the coefficients (slides 23-24), is used as the cheaper second criterion. Read from slides.
10. Unsolved, per the sources read: a provably optimal rotation/translation, a better objective than E at modest cost, and a joint optimisation of skewness, rotation and translation. The 1403.0184 paper asks for the maximum of alpha on E(d,I) and whether the variance of alpha has a Gaussian limit (both open). GPU work on root optimisation: no source found. Confidence: low on the GPU question because I did not search for it.

## 3. Sources

**S1. Bai, Brent, Thome, "Root optimization of polynomials in the number field sieve", Math. Comp. 84 (2015), no. 295, 2447-2457. DOI 10.1090/S0025-5718-2015-02926-3. arXiv:1212.1958 (ePrint 2012/691).**
- URLs seen: https://ar5iv.arxiv.org/html/1212.1958 (read); https://arxiv.org/pdf/1212.1958 (returned binary, not readable); https://www.ams.org/journals/mcom/2015-84-295/S0025-5718-2015-02926-3 (search result only).
- Read status: full text (via ar5iv HTML, through a summarising fetch). Quotes below are the fetch summariser's paraphrase, not verbatim text. Check before quoting.
- What matters: rotation f_{u,v} = f + (ux+v)g, g = m2 x - m1 (section 3). Murphy's root sieve (Algorithm 1) accumulates weighted valuations nu_p(F) log p over all rotations, with Hensel lifting for prime powers. Algorithm 2 (section 4) handles primes only: each simple root adds p/(p^2-1) to all rotations sharing its residue, and multiple roots are detected for about one in p values of u. Section 5: two-stage sublattice method, block sieving suggested for cache misses (section 5.3). The method is in CADO-NFS (section 6).
- Numbers: UV*B/log B operations (Alg. 1); 2705 vs 46 operations at B=200 (section 4); Stage 2 about UV*B/(M^2 log B). No alpha gains, runtimes or effort curves are reported ("no reported alpha improvements or timing experiments").
- Alpha approximation: alpha(F) = sum_{p<=B} (1/(p-1) - nu_p(F)) log p, with nu_p(F) = n_p p/(p^2-1) for unramified p with n_p roots (equation 4). Exact alpha is computed "with a large bound B" only for the surviving candidates (section 3).

**S2. arXiv:1403.0184, "Some mathematical remarks on the polynomial selection in NFS" (author list not confirmed from the read text; a search snippet names Barbulescu and Lachand).**
- URLs seen: https://ar5iv.arxiv.org/html/1403.0184 (read); https://arxiv.org/pdf/1403.0184 (binary, not readable).
- Read status: full text (ar5iv, through a summariser).
- What matters: Definition 2.1: alpha_p(f) = (log p)(1/(p-1) - cont_p(f)); Proposition 2.3 root form; Lemma 2.2 bounds n_{p^k}(f) by 2 deg(f) p^{min(2 val_p(Disc f), k)}; Section 2.2 proves convergence with a truncation error bound (equation 7). Example 2.6: |alpha(F) - 2.39| < 1 for a particular quadratic form. Proposition 3.2: alpha(g) is the same for every linear g, equal to 12 log A - gamma - log(2 pi) (about 0.56 as stated); this is the basis of the statement that the linear polynomial has little influence on alpha. Section 1 states Murphy's E "takes into account the real roots ... but it is more costly ... and not much more accurate than alpha(f)".
- Size optimisation, translation, skewness: not discussed in this paper. Rotation/translation interplay: not discussed.
- Numbers: as above.

**S3. Emmanuel Thome, "CSE291-14: The Number Field Sieve", lecture 9 slides (Feb 2022). URL: https://members.loria.fr/EThome/teaching/2022-cse-291-14/slides/cse-291-14-lecture-09.pdf (fetched; saved PDF read by page images).**
- Read status: slides 1-34 read. Slides 35-38 and 39-61 were mostly sieving animation frames. The root-property and root-optimisation slides (listed in the deck's plan as "Root properties", "Forcing good alpha(f): the root optimization", "Polynomial selection in Cado-NFS") did not come out in my pass. Treat slide-based claims as "slide-read, not paper-read".
- Size optimisation (slides 9-13): size optimisation changes (f0, f1) to (f0(X+t), f1(X+t)) and (f0, f1 + r f0) with deg r < bound, and seeks t and r minimising a size estimator of f1(X+t) + r f0(X+t). Res is preserved. Local descent (small translation or rotation that lowers the norm, repeated) works for d <= 5 (slide 10). For larger d it is "often stuck in minima close to the starting polynomial pair" (slide 11). Ideas: initial translations from integer approximations of roots of a cubic polynomial in t built from the coefficients of f1 (slide 12; CADO uses constant values i*10^j too), and an LLL pre-optimisation (slide 11). Slide 14 plots log||f|| for RSA-768 (d=6): raw polynomials cluster near 76-82, after local descent near 70, after initial translations plus LLL near 68. These are read off the plot, approximate.
- BBKZ (slide 13): see S4.
- Root/sieve estimators (slides 17-30): skewed sieve region [-A sqrt(S), A sqrt(S)] x [0, A/sqrt(S)] mapped to the unskewed case by a squeeze (slides 25-26). Averaged smoothness over [-A,A]^2 integrating the Dickman rho of log|F(x,y)|/log B: "more accurate than the infinity norm" but "too costly. No explicit formula for rho" (slide 22). L2 rectangular norm: the integral of F(x,y)^2 over [-A,A]^2 equals A^{2 deg F} times the integral over [-1,1]^2, which is "much easier to compute" and is the "second main criterion" (slides 23-24, with a Sage-style formula).
- Special-q lattice sieving (slides 27-30) reproduces the lattice picture used in sieving, not root optimisation.

**S4. Shi Bai, Cyril Bouvier, Alexander Kruppa, Paul Zimmermann, "Better polynomials for GNFS", Math. Comp. 85 (2016), 861-873 (published electronically 2015).**
- URLs seen: https://www.ams.org/journals/mcom/2016-85-298/S0025-5718-2015-03048-8 (search result only); https://hal.archives-ouvertes.fr/hal-01089507 (blocked by an access-control page; not read).
- Read status: abstract fragment in a search snippet ("we propose a new kind of polynomials for GNFS: with a new degree of freedom, we further improve the size property"); plus slides 12-14 of S3 (secondhand). Full text: NOT read.
- What matters: a lattice (BBKZ, LLL/BKZ) search that outputs (f0~, f1~) with c f1 + r f0 and integer c; this gives a new degree of freedom and new initial translations. Reported quality: a RSA-1024-scale polynomial said to beat the published one, and one for RSA-768 said to beat the one used (seminar abstract by Zimmermann, secondhand; treat as unverified).

**S5. Kleinjung, Aoki, Franke, Lenstra, Thome, Bos, Gaudry, Kruppa, Montgomery, Osvik, te Riele, Timofeev, Zimmermann, "Factorization of a 768-bit RSA modulus", 2010 (local copy research/lit/pdf/kleinjung-2010-rsa768.pdf; pages 334-336 read).**
- Read status: full text of sections 2.1-2.2 (pp. 334-336) read as page images. Section 2.2 and its remarks on polynomial search are the relevant part.
- What matters: "How the search is best conducted is the subject of active research; current approaches are guided by experience, helped by luck, and profit from patience." (p. 336, read directly). Polynomial search trades off coefficient size, number of real roots, roots modulo small primes, smoothness of leading coefficients, and sieving experiments. Polynomial pairs for RSA-768 used d1 = 6, d2 = 1, obtained from a search of about 20 core-years (p. 336).
- Note: this paper uses RSA-768 only as a literature example. It is not a test input (per the repository rules).

**S6. Kleinjung, "On polynomial selection for the general number field sieve", Math. Comp. 75 (2006), 2037-2047.** URL seen (search result only): https://www.ams.org/journals/mcom/2006-75-256/S0025-5718-06-01870-9. Read status: snippet/title only. Per a search snippet, it improves on Montgomery-Murphy polynomial selection, and it is the algorithm later used for recent GNFS records.

**S7. Shi Bai, PhD thesis, ANU, 2011.** URL seen (search result): https://maths-people.anu.edu.au/~brent/pd/Bai-thesis.pdf. Read status: NOT read (the fetch path returns binary PDF data in this tool; not opened). Snippet only: describes polynomial selection as generation, size optimisation, and root optimisation, with size optimisation based on finding a translation and then a local search.

**S8. B. A. Murphy, PhD thesis, ANU, 1999.** URL seen (search result): https://maths-people.anu.edu.au/brent/pd/Murphy-thesis.pdf. Read status: NOT read. Snippet only. Source of the original alpha and E definitions (per the snippet and S2's citations).

**S9. CADO-NFS polyselect source (ropt_stage2.c, auxiliary.c, size_optimization.c).** URLs seen (search results): https://grok.dragonflybsd.org/xref/dports/math/cado-nfs/cado-nfs-f4284e2391121b2bfb97bc4880b6273c7250dc2f/polyselect/ropt_stage2.c?a=true and .../auxiliary.c?a=true. Read status: snippet only. Fetch failed (TLS hostname mismatch on the mirror). Snippet: ropt_stage2.c is a root sieve and it includes size_optimization.h. auxiliary.c holds shared norm and skewness routines. No parameter list or sopt input format was seen.

**S10. Apparent other sources seen in search (not read):** the Bai-Brent-Thome arXiv abstract is the same work as S1. The ar5iv HTML was used in place of the arXiv PDF because the PDF returns binary data in this tool. Other search results (a Kleinjung-Bos-Lenstra Mersenne factory paper, a 2008 Nancy workshop) were not opened.

## 4. Open problems and "no analogue known" statements

Quotations marked [summary] come from a fetch summariser and are not checked verbatim. Quotations marked [read] were read in the page image.

- S2 section 1 [summary]: "In the current state of research, it seems out of reach to obtain in the general case an equation in which both members depend on the binary forms."
- S2 section 1 [summary]: the general asymptotic (equation 1) is stated as a conjecture "in a domain to be made precise".
- S2 section 4.1 [summary]: practicality of the NFS modification is left to future work; "the main difficulty is to enumerate the ideals whose norm is bounded by a given constant".
- S2 section 5, question 1 [summary]: what is the maximum of alpha on a given E(d,I)?
- S2 section 5, question 2 [summary]: can a variance of alpha be defined? Experiments suggest a Gaussian limit as m goes to infinity, not proven.
- S2 section 1 [summary]: the linear polynomial's independence of alpha is "one can make the conjecture" based on experiments; Proposition 3.2 gives the linear case.
- S1 section 5.3 [summary]: a polynomial with good alpha(F) may have poor p-valuation for some p dividing M, so restricting to the sublattice could miss good candidates.
- S1 section 5.3 [summary]: "some trials are often needed to decide the sieving bounds (U,V)"; size properties were ignored in the root step.
- S1 section 5.3 [summary]: quadratic rotations for sextic polynomials are proposed as an extension, with the sublattice generalised to three variables. This is the closest published pointer to a "third rotation parameter"; it is an extension mentioned, not worked out.
- S1 Remark 5.1 [summary]: the choice of primes and exponents is heuristic and should be tuned by test sieves.
- S3 slide 9-10 [read]: "Hard to find the global minimum. We have to settle for a local minimum."
- S3 slide 11 [read]: for larger degree, local descent is "often stuck in minima close to the starting polynomial pair".
- S3 slide 22 [read]: averaged-smoothness estimator is "too costly. No explicit formula for rho."
- S5 section 2.2 [read]: "How the search is best conducted is the subject of active research; current approaches are guided by experience, helped by luck, and profit from patience."
- S4 (not read): the abstract says the new degree of freedom "further improve[s] the size property". Whether the root property is also improved is not established from what I read.

## 5. Closest existing work to any new idea

- The "averaged smoothness over the sieve region" estimator (S3 slide 22) and the L2 rectangular norm (S3 slides 23-24) are the closest existing work to a better objective than E. The L2 norm is an exact polynomial in the coefficients, so it is cheap. Its relation to E in terms of ranking quality is not established in any source I read.
- Joint skewness, rotation and translation: S3 slides 25-26 show skewness reduces to a squeeze of the sieve region, and S3 slide 9 shows translation and rotation as size moves. I found no source that optimises the three jointly. Closest work: BBKZ (S4) on the size side, Bai-Brent-Thome (S1) on the root side. Whether this combined search is actually open is not verified, since the Bai thesis was not read.
- Block sieving for cache (S1 section 5.3) is the only GPU-relevant pointer I found in the root-optimisation sources. It is an idea from the paper, not a GPU port.

## 6. Excluded sources and why

- Anubis-blocked HAL copy of BBKZ 2016 (hal-01089507): access denied; not read.
- arXiv PDFs (1212.1958, 1403.0184) returned binary data in this tool; read via ar5iv HTML instead.
- CADO-NFS mirror (grok.dragonflybsd.org): TLS hostname mismatch; snippet only.
- No crank or patently false sources were encountered.

## 7. Wanted PDFs I could not open

- **T0. Bai, PhD thesis, ANU 2011.** URL seen: https://maths-people.anu.edu.au/~brent/pd/Bai-thesis.pdf. Want: effort-to-alpha curves for root optimisation; size-optimisation descriptions and timings; the two-stage parameters used; any statement of what is open. Suggested filename: research/lit/pdf/bai-thesis-2011.pdf.
- **T1. Bai, Bouvier, Kruppa, Zimmermann, "Better polynomials for GNFS", Math. Comp. 85 (2016).** URLs seen: https://hal.archives-ouvertes.fr/hal-01089507 (blocked), https://www.ams.org/journals/mcom/2016-85-298/S0025-5718-2015-03048-8. Want: the exact BBKZ lattice construction (the c and r parameters, bounds), the new translations, the numerical gains with timings, and any future-work sentence. Suggested filename: research/lit/pdf/bai-bouvier-kruppa-zimmermann-2016-better-polys.pdf.
- **T1. Murphy, PhD thesis, ANU 1999.** URL seen: https://maths-people.anu.edu.au/brent/pd/Murphy-thesis.pdf. Want: the exact definition of E(F,G) (formula, weights, sieve-region average) and the original alpha definition. Suggested filename: research/lit/pdf/murphy-1999-thesis.pdf.
- **T1. Kleinjung, "On polynomial selection for the general number field sieve", Math. Comp. 75 (2006).** URL seen: https://www.ams.org/journals/mcom/2006-75-256/S0025-5718-06-01870-9. Want: the lemma used for collisions and the size-optimisation step. Suggested filename: research/lit/pdf/kleinjung-2006-polyselect.pdf.
- **T2. CADO-NFS polyselect sources.** Want: the list of parameters of polyselect_ropt (degree, bound on u and v, stage limits, precision), the sopt input format, and how the two stages chain. Use the git repository source through the mirror, not a PDF. Suggested filename: n/a (source code).
- **T3. Thome 2022 lecture slides, slides 35-61.** Want: the root-property and root-optimisation slides that did not extract. Suggested filename: research/lit/pdf/thome-2022-cse291-14-lecture09.pdf (the PDF is already in the tool-results cache, not saved here).

## 8. Questions the implementation agents should answer by measurement

- How does the cost of Algorithm 1 versus Algorithm 2 (S1) compare in wall time, for a given U, V, B on our own generated test composites? Count is given; time is not.
- How much does local descent plus initial translations plus LLL (S3, slides 11-14) reduce the log norm for d = 5 and d = 6 on our own generated composites? The RSA-768 plot gives an order of magnitude only.
- Does the L2 rectangular norm (S3 slides 23-24) rank candidate polynomials in the same order as Murphy's E on our test sieves? Test with real sieving yield, not just a rank correlation.
- In double precision, how accurate is the alpha sum over p <= B for the B used, compared with the truncation bound in S2 equation 7?
- What fraction of root-optimisation time goes to the collision/root-sieve step versus lifting multiple roots to prime powers (S1 Algorithm 2)?
- Does a third rotation parameter (quadratic rotation, S1 section 5.3) give a measurable alpha gain for sextic polynomials at our sizes? This is only an idea in S1, not a worked method.

## Note on this run

The two strongest sources here (S1 and S2) were read via their ar5iv HTML and are fully covered. The size-optimisation and BBKZ content is from slides, and the effort-to-alpha, complexity and GPU questions are not answered by any source I actually read. Anything in this report marked [summary] should be verified against the original text before it is cited in the repository's RESULTS or STATUS notes.
