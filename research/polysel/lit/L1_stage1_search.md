# L1: Stage 1 of polynomial selection for GNFS

## 1. Question

Stage 1 of GNFS polynomial selection: how the leading coefficient a_d and the first
polynomial pair are searched. This covers Kleinjung's 2006 and 2008 algorithms (a_d as a
product of primes p_i congruent to 1 mod d, lattice or collision search for m0, use of
a_{d-1} and a_{d-2}), Murphy's and Montgomery's earlier methods, msieve's stage 1 and its
CUDA variant, CADO-NFS polyselect, and any GPU or distributed (NFS@Home) work. Wanted: exact
algorithm, complexity per good candidate as a function of N, dominant cost, data structures,
precision, speed-ups and hardware, and open problems stated by the authors.

## 2. Summary answer

1. Kleinjung 2008 (as stated in his 2008 CADO workshop slides and Thomé's 2022 slides):
   take m0 near the d-th root of N, sieve primes p in [P, 2P] and offsets i in a window
   of size about 4P^2 with p^2 | N - (m0+i)^d, sort the pairs by i, and turn each
   collision (p1,i),(p2,i) into l = p1*p2, m = m0+i. This yields pairs with |a_{d-2}|
   about d*m0/P^2 (or the sharper bound in the slides). Read: slides, full text.
2. Kleinjung's own cost analysis (heuristic): pairs about M/(P log P), collisions about
   M/(4P^2 (log P)^2), cost O(M log M/(P log P) + P/log P). For the 768-bit example in
   the slides (M = 2^90, P = 2^39) about one collision for 2^46 pairs. Confidence in the
   formulas: medium (read from slides, not from the 2006 paper).
3. The collision search (sorting or bucketing by i) and the modular roots of N - x^d mod p
   are the time-consuming steps (Thomé's slides, slide 7-8). Kleinjung's special-q trick
   amortises the roots; the slides say the per-pair cost then drops to a few modular
   additions and multiplications.
4. Arithmetic is integer only (modular roots, collision sort, LLL on a (d+1)-dimensional
   lattice). Floating point appears only in size/skew scoring, which the sources do not
   detail. Confidence: medium.
5. Scale in practice (RSA-768, read in the 2010 paper): about 20 core-years per search
   (80 Opteron cores for 3 months, BSI 2005), a second search of about 20 core-years at
   EPFL 2007, at least 2*10^18 pairs (f1, f2) considered, polynomial selection about 3%
   of total effort. Confidence: high for these numbers (stated in the source).
6. Kleinjung's 2008 algorithm is stated in Thomé's 2022 slides to have "never been
   published". Its only detailed description I could read is the slides plus the 2022
   lecture slides. Confidence that the slides match the CADO code: medium (not checked
   against source).
7. Nonlinear and GP-based methods (Montgomery, Koo-Jo-Kwon, Coxon) reach size exponents
   such as N^{1/4} at d=2 and N^{5/24} at d=3 (Coxon 2011/2013, Theorem 4.6, proven bound
   for sufficiently large N). The authors state that constructing good geometric
   progressions for large N is open. Confidence: high for the statements read.
8. No GPU implementation of stage 1 (Kleinjung-style collision search) was found in the
   literature. msieve's GPU stage 1 exists only as changelog snippets (unverified).
   NFS@Home is documented as a lattice-sieving project; no distributed polynomial
   selection was found. Confidence: medium (search results only).
9. Open-problem statements found: Coxon (p.4 and p.10), Barbulescu-Lachand (p.2),
   RSA-768 paper (p.336), Kleinjung slides ("how can we find such polynomial pairs with
   cost << 2^64"), Thomé slide 5 ("this isn't so appealing"), and the "many alternative
   approaches" list in Kleinjung's "Some tricks" slide.
10. Overall confidence: medium. The 2006 Math Comp paper (the source for the a_d product
    of primes construction) could not be opened.

## 3. Sources

Read-status key: FT = full text read (page images via the PDF reader); AB = abstract or
first pages only; SN = search snippet / title only.

**S1. N. Kleinjung, "Polynomial Selection", slides, CADO workshop, Nancy, 2008.**
URL seen: https://members.loria.fr/EThome/cado2008/slides/kleinjung.pdf (30 pages, PDF
bytes saved by the fetch tool; read as images). Read-status: FT (all 30 slides).
What it says:
- Target: a_d < N^{1/(d+1)}, m near (N/a_d)^{1/d}, so |a_{d-1}| is of order a_d and
  the remaining coefficients are of size (N/a_d)^{1/d}. Coefficients a_{d-2}, ..., a_3 are
  "too big"; "biggest problem a_{d-2}" (slide "Polynomials with large skewness" / "Brief
  summary").
- Skewness: change sieve region to -A*sqrt(s) <= a <= A*sqrt(s), 0 < b <= A/sqrt(s),
  minimise max |a_i| s^{i-d/2}.
- Algorithm (slides "General problem", "Analysis"): set m0 = d-th root of N, m = m0+i,
  i in [-M, M]; P = [P, 2P]; (1) generate pairs (p, i) with p^2 | N - (m0+i)^d; (2) sort by
  second entry i; (3) for each collision (p1,i), (p2,i) with p1 != p2 output l = p1 p2,
  m = m0 + i. Result: |a_{d-2}| approx |N - m^d|/(l^2 m^{d-2}) < dMm0/P^4.
- Analysis (slides "Analysis"): number of pairs about M/(P log P), number of collisions
  about M/(4P^2 (log P)^2), cost O(M log M/(P log P) + P/log P). For the 768-bit example
  M = 2^90, P = 2^39: about 1 collision, bound about 2^128, cost 2^46 pairs. With M = P^2:
  cost per collision O(P (log P)^2), |a_{d-2}| < d m0/P^2.
- Asymptotics (slide "Asymptotic considerations"): d = (3 log N / log log N)^{1/3}; the
  product of coefficient ranges is L(1, 7/8), and the slide concludes "cannot find such
  polynomial pairs"; "polynomial pairs of degree d and d-1 would be ok".
- Special q (slide "Special q"): choose q and s with q^2 | N - (m0+s)^d, set l = l' q. The
  expensive modular root of N - x^d mod p is reused across many q; "inversion modulo p^2
  for many q simultaneously" leaves "a few modular additions + multiplications per pair".
- Storage (slides "Motivation"): lattice-sieve factor base 12 bytes per element reduced
  to 5-8 bytes; this concerns sieving storage, not stage 1.
- Results table (slide "Some results"): RSA512 polynomial selection 4 d each
  (improvement 0.84, 0.80, 0.84 vs old pair); RSA576 15 d (0.87); RSA640 10 d (0.77, with
  question mark). Sieving times 0.25 a, 2.5 a, 20 a. Hardware not stated in the slides.
- "Some tricks" slide: replace l = p1 p2 by l = c p with c in C, p in P (two sets), search
  collisions between c-pairs and p-pairs and within p-pairs; "many alternative approaches",
  e.g. C = {c : p|c => p = 1 mod 4}, P = {c : p|c => p = 3 mod 4}.
- Confidence: formulas as printed in slides; they are not proven in the slides.

**S2. T. Thomé, "CSE291-14: The Number Field Sieve", lecture slides, Feb 2022, part 4b/4c.**
URL seen: https://members.loria.fr/EThome/teaching/2022-cse-291-14/slides/cse-291-14-lecture-09.pdf
Read-status: FT (slides 1-18 read; 19 onward not read).
- Slide 3: "New polynomial selection algorithm, presented at a workshop in Nancy in 2008.
  Better than the previous algorithm. Has never been published. Implemented in Cado-NFS.
  A new way to make a_{d-2} small by construction. Yields very large skewness values."
- Slides 4-6 ("Handy tool", "Solving the auxiliary problem"): with a_d = 1, a_{d-1} = 0,
  m0-bar = ceil(d-th root of N); list pairs (p, i), p in P = [P, 2P], i in
  [-4P^2, 4P^2], p^2 | N - (m0-bar + i)^d; sort by i; collisions give m1 = p1 p2,
  m0 = m0-bar + i. Bound |a_{d-2}| <= 4 d m0/P^2 + 2P^2. Slide 5: "But this isn't so
  appealing." The general case is reduced to a_d = 1, a_{d-1} = 0 by translation and
  scaling (slide 6, N' = d^d a_d^{d-1} N).
- Slide 7 ("Time-consuming steps"): the expensive part is "the search for collisions".
  Practice: bucket the i values in lists indexed by floor(i / 2^16); for each list hit a
  2^16-byte array; cost of finding a collision is "rare", so check (p1, p2) more carefully.
- Slide 8: a second avenue is the modular computation of roots of N - x^d mod p_i; amortise
  with special-q (m1 = p1 p2 q with fixed q).
- Slide 18 ("Polynomial selection workplan"): "Collect many of them (thousands, millions),
  compute some slightly more accurate quality estimator. Rank the results... keep about a
  dozen polynomials, and do sieving tests on each."
- Slides 9-14 (size optimisation, translation and rotation, BBKZ/LLL with new degree of
  freedom c f1 + r f0, Bai-Bouvier-Kruppa-Zimmermann): second-stage methods, not stage 1.
  Slide 13 gives the BBKZ idea. Slide 14 RSA-768 d=6 result plot.
- Confidence: high for the quoted statements.

**S3. T. Kleinjung et al., "Factorization of a 768-bit RSA modulus", CRYPTO 2010, LNCS 6223, pp. 333-350.**
Local copy: research/lit/pdf/kleinjung-2010-rsa768.pdf. Read-status: FT for pp. 1-6
(sections 1, 2.1-2.3). Not read: later sections.
- p.333: "We spent half a year on 80 processors on polynomial selection. This was about 3% of
  the main task, the sieving." Sieving would take about 1500 years on one 2.2 GHz Opteron.
- p.336: "One method is known that produces two good polynomials of degrees greater than one
  (namely twice degree two [5])... A search of three months on a cluster of 80 Opteron cores
  (i.e., 3/12 * 80 = 20 core years), conducted at BSI in 2005... produced three pairs of
  polynomials of comparable quality." "A renewed search at EPFL in the spring of 2007... again
  after spending about 20 core years."
- p.336-337: "the leading coefficient of f2 allowed 11 (search at BSI) or 10 (EPFL) prime
  factors equal to 1 mod 6 and at most one other factor < 2^15.5." The leading coefficient
  of f1 is a multiple of 258060 = 2^2 * 3 * 5 * 11 * 17 * 23. "At least 2*10^18 pairs (f1, f2)
  were considered." Here f2 is linear (d2 = 1, p.335), yet the primes are required to be
  1 mod 6, the degree of f1; the paper does not explain this link, so treat it as read but
  unexplained.
- p.336 (open problem, quoted): "Exploiting this involves extensive searches, comparing
  choices based on smoothness probabilities... How the search is best conducted is the
  subject of active research; current approaches are guided by experience, helped by luck,
  and profit from patience."
- Confidence: high for numbers (stated); medium for the 1 mod 6 reading.

**S4. N. Coxon, "On nonlinear polynomial selection for the number field sieve", arXiv:1109.6398v2 (June 2013), Math. Comp. status not checked.**
URL seen: https://arxiv.org/pdf/1109.6398. Read-status: FT (pp. 1-20 read as images).
- Section 1 (p.1): "Linear algorithms were introduced during the development of NFS by
  Montgomery and Murphy [36], and Kleinjung [19, 20]." Linear algorithms are used in
  record factorisations "culminating in the factorisation of a 768-bit RSA modulus [21]".
- Section 2.1.2 (p.4, Corollary 2.3 and remark): "For large N without special form, how to
  find polynomials that are close to attaining the lower bound in Corollary 2.3 remains an
  open problem."
- Section 3.2 (p.9-10): LLL on the lattice L_{m,d} of coefficient vectors orthogonal to
  (1, m, ..., m^d) mod N; geometric progression c with ratio m mod N; constructing
  progressions with small norm. p.10: "For large N, the problem of how to efficiently
  construct geometric progressions that satisfy (3.4) remains open for all parameters
  (d, l) != (2, 3)." Quote is from the rendered page; wording may differ slightly.
- Section 4 (p.13-15): Theorem 4.1 characterises GPs (a, p, m, k parameters); Lemma 4.2;
  Algorithm 4.5 (LLL on a d x (d+1) matrix). Theorem 4.6 (proven, for given parameters):
  ||f_i||_{2,s} <= s^{...} (2^{...} (a/ ...) ||c||)^{...}. Heuristic (p.14): "ax^d - kN has
  on average one root modulo each prime"; Koo-Jo-Kwon "Remark 5 suggest using values of k
  that contain a product of small primes" (p.15).
- Section 4.1 (p.17): for sufficiently large N, ||f_i||_{2,s} = O(N^{(1/d)(d^2-2d+2)/(d^2-d+2)})
  (as printed). Examples: O(N^{1/4}) for d=2, O(N^{5/24}) for d=3, O(N^{5/28}) for d=4.
  Corollary 2.3 says the exponent is optimal for d=2. Confidence high for the statements read.
- Confidence: high for quoted statements; the complexity exponents are proven bounds in
  the paper, not measured.

**S5. N. Coxon, "Montgomery's method of polynomial selection for the number field sieve", arXiv:1412.6011v1 (18 Dec 2014).**
URL seen: https://arxiv.org/pdf/1412.6011. Read-status: AB (pp. 1-2 only).
- Montgomery's method: a length 2d-1 geometric progression c mod N gives a full-rank matrix
  C; the kernel lattice gives two degree-d polynomials with common root m mod N. p.1:
  "Obtaining sufficiently many pairs... is the most time consuming stage of the number field
  sieve, with the time taken greatly influenced by the choice of polynomials."
- Remaining sections (analysis, existence of progressions) not read.

**S6. R. Barbulescu, A. Lachand, "Some mathematical remarks on the polynomial selection in NFS", arXiv:1403.0184v2 (12 Mar 2014).**
URL seen: https://arxiv.org/pdf/1403.0184. Read-status: AB (pp. 1-2 only).
- p.2: "Using one of the two methods of Kleinjung ([Kle06], [Bai11] Sections 4.1 and [Kle08],
  [Bai11] Section 4.2), one generates a large number of pairs of polynomials f and g, such that
  f is irreducible and g linear... For each pair one computes Murphy's E(F,G) or alpha(f)."
  This is a pointer to Kleinjung 2006 and 2008 as "Section 4.1" and "Section 4.2" of Bai's
  thesis (secondhand).
- p.2 (open, quoted): "In the current state of research, it seems out of reach to obtain in
  the general case an equation in which both members depend on the binary forms."
- Conjectured asymptotic (heuristic, p.2, Eq. (1)) for smooth values of binary forms.

**S7. S. Bai, R. P. Brent, E. Thomé, "Root optimization of polynomials in the number field sieve", arXiv:1212.1958v1 (Dec 2012).**
URL seen: https://arxiv.org/pdf/1212.1958. Read-status: AB (pp. 1-2 only).
- Section 2: "Let f(x) = sum c_i x^i and g(x) = m2 x - m1... The standard method to generate
  such polynomial pairs is to expand n in base-(m1, m2)." p.2: "one can choose an algebraic
  polynomial f(x) which has many roots modulo small primes." This is the root-property idea
  that stage 1 selection uses (secondhand to stage 1). Root optimization itself is later
  stage; not read further.

**S8. B. A. Murphy, "Polynomial Selection for the Number Field Sieve Integer Factorisation Algorithm", PhD thesis, ANU, July 1999.**
URL seen: https://maths-people.anu.edu.au/brent/pd/Murphy-thesis.pdf. Read-status: AB
(title page, declaration, abstract). Table of contents not reached.
- Abstract (read): "Polynomial selection has been a major open problem for the number field
  sieve since its inception. We address the problem by modelling polynomial yield, and giving
  methods for finding polynomials with good yield." Used for RSA-140 and RSA-155.
- Secondhand (search snippet citing Murphy): the E-value is explained in [Mur99, Sec 5.2.1,
  Eq. 5.7, p.86]. Not verified in the thesis text.

**S9. S. Bai, PhD thesis, "Polynomial Selection for the Number Field Sieve", ANU, Sep 2011.**
URL seen: https://maths-people.anu.edu.au/~brent/pd/Bai-thesis.pdf. Read-status: AB
(title page and declaration only). The thesis is the cited source for Kleinjung 2006
(Section 4.1) and Kleinjung 2008 (Section 4.2) in S6, secondhand.

**S10. T. Kleinjung, "On polynomial selection for the general number field sieve", Math. Comp. 75(256) (2006), 2037-2047, DOI 10.1090/S0025-5718-06-01870-9.**
URL seen: https://www.ams.org/journals/mcom/2006-75-256/S0025-5718-06-01870-9. Read-status:
SN (search snippet and abstract only). The AMS page returns HTTP 403 to the fetch tool.
- Abstract (snippet): the paper "presents an improvement of the polynomial selection method
  of Montgomery and Murphy which has been used in recent GNFS records". The snippet also says
  the lemma "extends the first part of the Montgomery-Murphy algorithm to nonlinear linear
  polynomials"; the snippet cuts off at "We choose a_d and".
- Secondhand (S4, S6): the Chinese-remainder construction of parameters and Lemma 2.1 of this
  paper are used in Coxon's Algorithm 4.3. The "a_d = product of primes that are 1 mod d"
  construction could not be checked against the text.

**S11. S. Kruppa, P. Zimmermann, C. Bouvier, S. Bai, "Better polynomials for GNFS", Math. Comp. (2016), DOI 10.1090/mcom3048; HAL hal-01089507.**
Read-status: SN (search snippet). Adjacent work (later stage: size and root optimisation
with a new degree of freedom). Cited by Thomé's slides for size optimisation. Not stage 1.

**S12. CADO-NFS (polyselect2l, twocubics.c).** URL seen in search snippet:
https://grok.dragonflybsd.org/xref/dports/math/cado-nfs/cado-nfs-f4284e2391121b2bfb97bc4880b6273c7250dc2f/polyselect/twocubics.c.
Read-status: SN (snippet). The fetch tool failed on this host (TLS hostname mismatch).
- Snippet: twocubics.c is described as "polynomial selection using Kleinjung's algorithm"
  (secondhand). Thomé's slides (S2, slide 12): "more details in 'Better polynomials for GNFS'
  and in the source code." The CADO polyselect source was not read.

**S13. msieve (stage 1 and GPU).** Read-status: SN only.
- SourceForge activity log (search snippet): a commit that "begins transforming GPU stage 1 to
  use structures of arrays and decouples p/q values from their roots" (work in progress) and
  CUDA library updates in the msieve-lacuda branch. URL: https://sourceforge.net/p/msieve/activity
- Softpedia (third-party, search snippet): Msieve 1.5.1 "reworked GPU polynomial selection
  code so that stage 1 runs far faster on a GPU". URL: https://mac.softpedia.com/get/Development/Libraries/Msieve.shtml
- No stage 1 source or documentation was read. The GitHub mirror (github.com/radii/msieve)
  was not fetched.

**S14. Miele, Bos, Kleinjung, Lenstra, "Cofactorization on Graphics Processing Units", CHES 2014, ePrint 2014/397.**
Local copy: research/lit/pdf/miele-2014-cofactorization-gpu.pdf (not read in this pass).
Search snippet only. It is GPU work in NFS but on cofactorisation (relation collection), not
polynomial selection. Included for context only.

**S15. NFS@Home (escatter11.fullerton.edu/nfs), search snippets only.** The project page and
forum describe lattice sieving as its focus. A 2015 forum thread "Statistics for C187
polynomial selection" appears in a listing; who ran it and whether it was distributed is not
shown. Unconfirmed.

**S16. Wikipedia GNFS (search snippet, secondhand).** Says polynomial selection is normally
done by Kleinjung's GPL software or by msieve.

## 4. Open problems and "no analogue known" statements

(Quoted or closely paraphrased, with location.)

1. Coxon 2011/2013, Section 2.1.2, p.4: "For large N without special form, how to find
   polynomials that are close to attaining the lower bound in Corollary 2.3 remains an open
   problem."
2. Coxon 2011/2013, Section 3.2, p.10: "For large N, the problem of how to efficiently
   construct geometric progressions that satisfy (3.4) remains open for all parameters
   (d, l) != (2, 3)." (Wording from the rendered page; check the PDF.)
3. Coxon 2011/2013, Section 4, p.14: heuristic that "ax^d - kN has on average one root
   modulo each prime". This is an assumption, not proven.
4. Coxon 2011/2013, Section 4, p.15 (citing Koo-Jo-Kwon, Remark 5): suggestion to use k
   containing a product of small primes so that each prime has a root. This is an idea the
   author records, not an open problem.
5. RSA-768 paper (Kleinjung et al. 2010), p.336: "How the search is best conducted is the
   subject of active research; current approaches are guided by experience, helped by luck,
   and profit from patience."
6. RSA-768 paper, p.336: "there is a lot of freedom in the choices of m, f1, and f2"
   (paraphrase of the section 2.2 text).
7. Kleinjung 2008 slides, "Polynomials with large skewness": "expect to find 2^64 such polynomial
   pairs", then "How can we find such polynomial pairs (with cost << 2^64)?" The slides do not
   answer this question; the algorithm of the following slides is the proposed route.
8. Kleinjung 2008 slides, "Asymptotic considerations": "cannot find such polynomial pairs"
   with the product of coefficient ranges L(1, 7/8), and "polynomial pairs of degree d and
   d-1 would be ok". The slide leaves the degree-d case open.
9. Kleinjung 2008 slides, "Some tricks" (last slide): "many alternative approaches, e.g. ..."
   with the list left open ("..."). This is the authors' invitation to vary C and P sets.
10. Kleinjung 2008 slides, "Motivation" (last slide): "How can we reduce this further?"
    (lattice sieve storage, not stage 1).
11. Thomé 2022 slide 5 (on the a_d = 1, a_{d-1} = 0 pair construction): "But this isn't so
    appealing." Slide 3: "Has never been published."
12. Barbulescu-Lachand 2014, p.2: "In the current state of research, it seems out of reach to
    obtain in the general case an equation in which both members depend on the binary forms."

## 5. Closest existing work to new ideas noticed

- Collision search with a larger alphabet: Kleinjung's "Some tricks" slide (C and P sets,
  collisions between c-pairs and p-pairs and within p-pairs) is the closest existing
  generalisation of the two-prime collision. The slide gives no complexity for it.
- Special-q amortisation of modular roots (Kleinjung 2008 slides, Thomé 2022 slide 8) is the
  closest published idea to a GPU-friendly stage 1: the expensive root computation is reused
  and the inner loop is modular additions and multiplications.
- The nonlinear GP methods of Coxon (Section 4, Lemma 4.2, Algorithm 4.5) give a different
  lattice construction for the same objective; the open problem in item 2 above is where a
  new algorithm could enter.

## 6. Excluded sources

- Kleinjung 2006 full text: not reached (AMS HTTP 403). Kept as wanted (T0).
- Kruppa et al. 2016 "Better polynomials": adjacent stage (size and root optimisation), not
  stage 1. Abstract only.
- msieve SourceForge activity and Softpedia pages: changelog snippets and a third-party
  download page. Not documentation of the algorithm; unverified.
- Wikipedia GNFS and NFSNET: general background, secondhand.
- research/lit/pdf/cuda-mpqs-2610.07126.pdf: a GPU self-initialising quadratic sieve, not NFS.
  Not relevant to stage 1 of NFS.
- research/lit/pdf/kleinjung-bos-lenstra-mersenne-factory-2014.pdf: special-form NFS
  (Mersenne), not general stage 1. Not read in this pass.
- research/lit/pdf/miele-2014-cofactorization-gpu.pdf: GPU cofactorisation, not polynomial
  selection. Not read in this pass.
- NFS@Home: sieving project. No distributed polynomial selection found.
- "gnfs-gpu-lab": no hits in any search (general or GPU-specific).
- Bernstein et al. "ECM on graphics cards" (snippet): ECM, not polynomial selection.

## 7. Wanted PDFs I could not open

Ordered by tier.

- **T0. Kleinjung, "On polynomial selection for the general number field sieve", Math. Comp.
  75 (2006), 2037-2047.** URL seen: https://www.ams.org/journals/mcom/2006-75-256/S0025-5718-06-01870-9
  (403). Want: the a_d-as-product-of-primes construction, the lattice or collision search for
  m0, the precision needed, and any stated cost per good candidate.
  Suggested filename: research/lit/pdf/kleinjung-2006-polyselect-mcom.pdf
- **T1. Bai, PhD thesis (ANU 2011), "Polynomial Selection for the Number Field Sieve".**
  URL seen: https://maths-people.anu.edu.au/~brent/pd/Bai-thesis.pdf. Want: Sections 4.1 and
  4.2 (the two Kleinjung algorithms as described by Bai), plus the complexity discussion. The
  fetch saved raw bytes but the text was not extracted (only the title page and declaration
  were reached). Suggested filename: research/lit/pdf/bai-2011-polyselect-thesis.pdf
- **T1. Murphy, PhD thesis (ANU 1999).** URL seen:
  https://maths-people.anu.edu.au/brent/pd/Murphy-thesis.pdf. Want: Section 5.2.1 (E-value,
  Eq. 5.7) and the stage 1 method (Montgomery-Murphy). Suggested filename:
  research/lit/pdf/murphy-1999-polyselect-thesis.pdf
- **T1. Kruppa, Zimmermann, Bouvier, Bai, "Better polynomials for GNFS", Math. Comp. 2016,
  DOI 10.1090/mcom3048.** URL seen: https://hal.archives-ouvertes.fr/hal-01089507. Want: the
  second-stage method with the new degree of freedom (adjacent to stage 1, but the slides
  cite it). Suggested filename: research/lit/pdf/kruppa-2016-better-polynomials.pdf
- **T2. CADO-NFS polyselect2l.c and twocubics.c.** Source files, not PDFs. URL seen (snippet):
  https://grok.dragonflybsd.org/... (TLS error). Canonical: https://gitlab.inria.fr/cado-nfs/cado-nfs
  (not opened). Want: the exact a_d / collision loop and its data structures. Not a PDF; for
  the implementation agent to read in the repository mirror, if permitted.
- **T2. msieve stage 1 source (gnfs/poly).** URL seen: https://www.github.com/radii/msieve
  (not fetched). Want: the stage 1 loop, the GPU stage 1 kernels, and the precision used.
- **T2. Coxon, "Montgomery's method", arXiv:1412.6011, full text.** Want: Sections 3-5
  (analysis of when geometric progressions exist). Suggested filename:
  research/lit/pdf/coxon-2014-montgomery-polyselect.pdf
- **T2. Bai, Brent, Thomé, "Root optimization", arXiv:1212.1958, full text.** Want: the root
  optimisation algorithm and its cost. Suggested filename:
  research/lit/pdf/bai-2012-root-optimization.pdf
- **T3. Elkenbracht-Huizing 1996 (local copy research/lit/pdf/elkenbracht-huizing-1996-multipoly-gnfs.pdf).**
  Not read in this pass. Multi-polynomial sieving, possibly relevant to stage 1 use of many
  pairs.

## 8. Questions the implementation agents should answer by measurement

1. Does the 2008 Kleinjung collision search, in the CADO implementation, use the bucketing
   by floor(i / 2^16) described in the 2022 slides, and what fraction of time does sorting
   or bucketing take versus the modular roots? (Measure on a small composite of our own,
   with oracle factors.)
2. What is the ratio of time spent in sqrt/root computation of N - x^d mod p to the time in
   the collision loop, before and after special-q amortisation? The slides say the per-pair
   cost drops to a few modular ops, but no figure is given.
3. What is the number of collisions per unit of pair generation as a function of P and M
   (the formula M/(4P^2 (log P)^2) in the slides), checked against a count on our own
   test numbers?
4. Does the product of primes p_i congruent to 1 mod d for a_d (from Kleinjung 2006, per
   the RSA-768 paper's "1 mod 6" observation) change the yield of good a_{d-2} compared
   with a_d = 1? A controlled experiment on our own generated composites would answer it.
5. What precision is needed? The sources are integer-only in the collision step. Measure
   whether any float (for the skew or size score) is needed in our implementation.
6. How much a GPU helps: pair generation (embarrassingly parallel over p and i) is a likely
   win; the collision join is a sort. Measure the cost of a GPU sort of pairs versus the CPU
   bucket list on our hardware.
