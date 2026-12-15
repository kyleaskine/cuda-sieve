# L3: Polynomial selection for the special number field sieve (SNFS)

## 1. Question

How are SNFS polynomials built for Cunningham-type numbers (b^n +/- 1, algebraic factors, Fermat, Mersenne and generalised forms): the degree by size, the linear (rational) polynomial, reciprocal forms, algebraic factors and Aurifeuillian splittings. What is optimised afterwards (translation, rotation, skew, root optimisation), what gain is published, what is done by hand that could be automated, and what is known for non-Cunningham "semi-special" numbers.

## 2. Summary answer

- SNFS takes N = r^e +/- s with small r, s. The algebraic polynomial f has small coefficients and a root m mod N, so f(m) = 0 mod N. Rational side is linear, g(x) = a x - b with g(m) = 0 mod N. Typical degree for b^n +/- 1 is 6, with degree 4 or 8 when 5 | n, degree 5 when 11 | n, degree 8 when 17 | n (Wikipedia SNFS page, read via summary; medium confidence, the page is the only source for the divisibility rule).
- The degree rule "about (3 log N / log log N)^(1/3)" is a conjecture, tagged [citation needed] on the source page. Treat it as folklore.
- Kleinjung, Bos, Lenstra (Mersenne factory, 2014) read by me directly: for 2^n - 1 they use a shared degree-8 algebraic polynomial f_I = X^8 - 2 (n = +/-1 mod 8) and f_II = X^8 - 8 (n = +/-3 mod 8), with common roots m_n = 2^k (so 8k is close to n+1 modulo n), and per-number rational polynomials g_n = X - 2^k or 2^k X - 1 (Table 1, PDF p.9). A degree-6 X^6 - 2 was considered and rejected by them for different reasons (PDF p.8). This is the most concrete published SNFS parameter table I found.
- Quantitative: the same paper's asymptotic analysis (Sec 2.5, PDF p.7, read by me) gives SNFS-factory cost L((4/3)^(2/3)) ~ L(1.211) per number versus L((32/9)^(1/3)) ~ L(1.526) for individual SNFS, after precomputation L((4/3)^(5/3)) ~ L(1.615). Their own estimate for the 17 numbers: about 4915 core-years total against an estimated 10,000 to 15,000 for individual SNFS (local digest of the paper, PDF p.18, not re-read by me).
- The paper's abstract claims the factory reduces effort "by more than 50%" (read, abstract). Sec 2.4 (PDF p.6, read by me) says the 50% figure is asymptotic and that practical experiments with Coppersmith's method were not known to them.
- Lenstra, Lenstra, Manasse, Pollard (1993) factored F9 = 2^512 + 1 by SNFS in 1990 (snippet only; I could not read the paper, which the fetch tool returned as undecoded PDF bytes). The Kleinjung et al. paper footnote confirms that F9 was the trigger for the invention of the NFS (PDF p.6, footnote 3).
- No published quantitative gain from SNFS-specific polynomial tuning (translation, rotation, root optimisation) was found. The root-optimisation paper (Bai, Brent, Thome 2015) gives no numbers in its abstract, and I could not read its body. Confidence in "no such number exists" is low, since I could not read Murphy, Bai, or Coxon.
- Aurifeuillian splittings are known for bases 2, 3, 5, 6, 7, 10, 11, 12 in the Cunningham tables (snippet only). I found no published general algorithm that produces them automatically for an arbitrary b.
- Automation gaps found: the choice of m_n and the reciprocal rational form g_n, the extra quintic f'_1 for n = 1177 and 1199 (Table 1), and the choice of a shared algebraic polynomial across numbers are all done by hand in the Mersenne paper. CADO-NFS SNFS polyselect was marked "Todo" in a 2015 slide deck (snippet only, possibly out of date).
- Confidence: medium on the Mersenne-factory parameters and costs (read directly); low on the degree and divisibility rule (summary of one wiki page); low on everything the Murphy, Bai, Coxon and Silverman sources might say (not read).

## 3. Sources

**S1. Kleinjung, Bos, Lenstra, "Mersenne factorization factory", ASIACRYPT 2014; ePrint 2014/653.**
- URLs seen: https://eprint.iacr.org/2014/653 (abstract, read); local copy research/lit/pdf/kleinjung-bos-lenstra-mersenne-factory-2014.pdf (pages 6-9 read by me as images, incl. Sec 2.4, 2.5, 3.1, 3.2, Table 1); local digest research/lit/PDF_DIGEST.md item 6 (other sections, read by another agent).
- Read status: full text for PDF pp.6-9; abstract plus local digest for the rest.
- Says: SNFS factory with one shared algebraic polynomial and many rational polynomials (Sec 2.5). Cost analysis with exponents alpha, beta, gamma, delta, optimum gamma = (3 delta)^(-1/2) (Sec 2.5, PDF p.7). Polynomials used: f_I = X^8 - 2, f_II = X^8 - 8 (Sec 3.2, PDF p.8), and Table 1 (PDF p.9) with common roots m_n (for example 2^126, 2^139, 2^144, 2^149 in the f_I batch) and rational g_n = X - 2^k (n = -1 mod 8) or 2^k X - 1 (n = 1 mod 8), so the rational side is a reciprocal-type form. For n = 1177 and 1199 an extra quintic f'_1 = X^5 + X^4 - 4X^3 - 3X^2 + 3X + 1 is used with m' = 2^107 + 2^-107 (Table 1).
- Derived by me (check by hand): f_I(2^126) = 2^1008 - 2 = 2 (2^1007 - 1), so f_I(2^126) = 0 mod (2^1007 - 1). In general f_I(2^k) = 2^(8k) - 2 is 0 mod 2^n - 1 when 8k is congruent to 1 mod n, which explains why the roots m_n in Table 1 are powers of two.
- Numbers: SNFS factory costs (Sec 2.5). Totals from local digest (PDF p.13, p.18): relation collection 3665 core-years for S_I, matrices about 1250 core-years, about 4915 core-years total. Individual SNFS "would have cost ten to fifteen thousand core years for all n in S_I" (estimate, PDF p.18, digest only).
- Degree remark (Sec 3.2, PDF p.8): degree 6 (X^6 - 2) "has a relatively large rational counterpart" and rational sieving "could have been appropriate", while "overall degree 8 can be expected to work faster ... despite the fact that it requires two algebraic polynomials"; "Degree 7 would require three algebraic polynomials and may be even worse than degree 6". These are judgments, not measurements.

**S2. Wikipedia, "Special number field sieve" (read via summarizer; several sections read).**
- URL seen: https://en.wikipedia.org/wiki/Special_number_field_sieve
- Read status: summary of the lead, method, parameter choice, limitations and references.
- Says: SNFS needs a polynomial f of suitable degree with small coefficients and x with f(x) = 0 mod N, and ax + b = 0 mod N with |a|, |b| <= N^(1/d). Example: 3^479 + 1 with x^6 + 3, x = 380. For b^n +/- 1, degree 6 is typical; 4 or 8 if 5 | n; 5 if 11 | n; 8 if 17 | n. Fibonacci and Lucas numbers have SNFS polynomials but are harder to build (example: F709 with a quintic in n). Factorisation by SNFS is preferred only when the primitive part is less than about one third factored; otherwise GNFS is preferred (cites Cunningham project p.147). Complexity L_n[1/3, (32/9)^(1/3)] (cites Pomerance 1996). Further reading: Silverman 2007, LLMP 1993, Buhler-Lenstra-Pomerance 1993.
- Numbers: degree 4 to 8 at feasible sizes (claim tagged [citation needed]).
- Open or unresolved: the optimal degree is "conjectured" (citation needed). The non-UFD case "needs additional complications", not elaborated.

**S3. Lenstra, Lenstra, Manasse, Pollard, "The factorization of the ninth Fermat number", Math. Comp. 61 (1993), 319-349.**
- URLs seen: https://www.ams.org/mcom/1993-61-203/S0025-5718-1993-1182953-4/ (metadata); https://pub.math.leidenuniv.nl/~lenstrahw/PUBLICATIONS/1993f/art.pdf (fetch returned undecoded PDF bytes; not read).
- Read status: snippet/title only.
- Snippet says: F9 was factored in 1990 with the NFS; the two large factors (99 and 49 digits, with a 7-digit factor) were found by NFS on the number field Q(2^(1/5)) (snippet wording "fifth-root 2"); about 700 workstations, four months. Snippet also says the NFS is far more effective on Fermat and Cunningham numbers than on general numbers.
- Unverified; I want the polynomial and the sieve parameters from the paper body.

**S4. Silverman, "Optimal parameterization of SNFS", J. Math. Cryptology 1(2) (2007), 105-124, DOI 10.1515/JMC.2007.007.**
- URLs seen: https://www.bohrium.com/paper-details/optimal-parameterization-of-snfs/811993433953533952-18683 (aggregator summary, not the paper); citation via Wikipedia.
- Read status: aggregator summary only.
- Summary (unverified): the optimal sieve region for SNFS is not rectangular; the boundary is a curve of constant success chance; the factor-base size can be derived from equations without large-prime variation.
- This is the most directly relevant paper for "SNFS parameter optimisation" and I could not open it.

**S5. Murphy, "Polynomial selection for the number field sieve", PhD thesis ANU 1999.**
- URLs seen: https://maths-people.anu.edu.au/brent/pd/Murphy-thesis.pdf (fetch returned undecoded PDF bytes, not read); https://openresearch-repository.anu.edu.au/items/2cb5de9e-16d4-418c-a4ee-a7c5ae035082 (metadata).
- Read status: snippet/title only.
- Snippet says: Murphy models polynomial yield, defines alpha(f) and E(F,G) for pairs; the thesis is the basis of the GNFS polynomial method. It is the main candidate for SNFS-specific passages (Chapter 2.3) and I could not verify any.

**S6. Coxon, "On the number field sieve: polynomial selection and smooth elements in number fields", PhD thesis, Queensland 2012.**
- URLs seen: https://core.ac.uk/download/15154606.pdf (not fetched); arXiv 1109.6398 (nonlinear polynomial selection, not read).
- Read status: snippet/title only.
- Snippet says the thesis has a chapter "Characteristics of special number field sieve factorisations", with a section "Polynomial selection methods for special cases". This is the best lead for SNFS polynomial construction that I found.

**S7. Bai, "Polynomial selection for the number field sieve", PhD thesis ANU 2011; Bai, Brent, Thome, "Root optimization of polynomials in the number field sieve", Math. Comp. 84 (2015).**
- URLs seen: https://maths-people.anu.edu.au/~brent/pd/Bai-thesis.pdf (fetch returned undecoded bytes, not read); https://arxiv.org/abs/1212.1958 (abstract read).
- Read status: abstract only for the 2015 paper; snippet/title only for the thesis.
- Abstract says: GNFS polynomial quality is modelled by size and root properties; the paper describes algorithms for polynomials with "very good root properties". No quantitative claim and no SNFS mention in the abstract.

**S8. Kleinjung, "On polynomial selection for the general number field sieve", Math. Comp. 75 (2006), 2037-2047.**
- URL seen: https://www.ams.org/journals/mcom/2006-75-256/S0025-5718-06-01870-9 (metadata page).
- Read status: abstract/snippet only.
- Says it extends the first part of the Montgomery-Murphy method to nonmonic linear polynomials. This matters for SNFS because the rational side can be nonmonic (as in the 2^k X - 1 forms of S1).

**S9. Buhler, Lenstra, Pomerance, "Factoring integers with the number field sieve", LNM 1554 (1993), 50-94.**
- URLs seen: https://www.cs.umd.edu/~gasarch/TOPICS/factoring/1993_Book_TheDevelopmentOfTheNumberField.pdf; Leiden copy (scholarlypublications.universiteitleiden.nl) (search snippet only).
- Read status: snippet only.
- Snippet says the SNFS polynomial example is X^5 + 8 (search snippet, unverified in context).

**S10. CADO-NFS, 2015 workshop slides (Gaudry / Thome / Zimmermann, CATREL workshop material).**
- URLs seen: https://www.lix.polytechnique.fr/Labo/Aurore.Guillevic/catrel-workshop/Pierrick_Gaudry_CATRELworkshop.pdf (search snippet only).
- Read status: snippet only.
- Snippet says SNFS polynomial selection is "Todo" in CADO-NFS, Kleinjung's algorithm is production-ready, and hand-built polynomial pairs can be imported. Dated, check the current docs.

**S11. University of Lorraine lecture notes on polynomial selection (cse-291-14 lectures 08 and 09).**
- URLs seen: https://members.loria.fr/EThome/teaching/2022-cse-291-14/slides/cse-291-14-lecture-08.pdf; ...-lecture-09.pdf (search snippets only).
- Read status: snippet only.
- Snippet says: size optimisation starts from translations and uses LLL-based reduction (BBKZ); local descent gets stuck near the starting pair for larger degrees; applying LLL before local descent helps.

**S12. Prime-Wiki / rieselprime.de, "SNFS polynomial selection".**
- URL seen: https://rieselprime.de/ziki/SNFS_polynomial_selection (fetched via summarizer; same content as S2 with a few extra points).
- Read status: full page via summarizer.
- Says: the rational side is "a + b m" with f(m) = 0 mod n; uses Franke's ggnfs-lasieve4 notes for an example; GNFS preferred when the primitive part is more than one-third factored. Points to Silverman 2007 and LLMP 1993. No optimisation recipe given.

**S13. msieve and GGNFS practice (Monico GGNFS docs, Gilchrist beginners' guide, Wikipedia NFS).**
- URLs seen: https://www.lehigh.edu/~bad0/ggnfs-doc.pdf; https://www.math.ttu.edu/~cmonico/software/ggnfs/ (search snippets only); https://blog.csdn.net/mymotoe6/article/details/141363215 (not used as a source for facts).
- Read status: snippet only.
- Snippets say: GGNFS docs on SNFS polynomial selection are out of date per their own disclaimer; GGNFS works well for SNFS inputs up to about 150-160 digits; msieve polyselect is said to be aimed at smaller numbers; factmsieve.py uses msieve for polyselect by default, with the Kleinjung/Franke pol51 tool as an option.

**S14. Aurifeuillian background (Purdue slides, Wikipedia).**
- URLs seen: https://www.cs.purdue.edu/homes/ssw/aurif/but.pdf; https://www.cs.purdue.edu/homes/ssw/aurif/mark.pdf; https://en.wikipedia.org/wiki/Cunningham_Project (search snippets only).
- Read status: snippet only.
- Snippets say: 3^(3m)+1 always splits cyclotomically as (3^m+1)(3^(2m) - 3^m + 1); the Aurifeuille identity 2^(4k-2) + 1 = (2^(2k-1) - 2^k + 1)(2^(2k-1) + 2^k + 1) splits 2^58 + 1 (checked by hand: (a+1)^2 - b^2 with a = 2^(2k-1), b = 2^k). Cunningham tables list Aurifeuillian splits for bases 2, 3, 5, 6, 7, 10, 11, 12.

## 4. Open problems and "no analogue known" statements

- Mersenne factory, Sec 2.4, PDF p.6: "It remains to be seen, however, if for such small l individual processing is not better if each composite uses a carefully selected pair of polynomials as in [17], and if that effect can be countered by increasing the rational search space a bit while decreasing the smoothness bounds."
- Mersenne factory, Sec 2.4, PDF p.6: "We are not aware of practical experimentation with Coppersmith's method."
- Mersenne factory, Sec 3.2, PDF p.8: "Another possibility would have been to select the single degree 6 polynomial X^6 - 2 ... Atypically, rational sieving could have been appropriate, whereas ..." (the paper does not measure this).
- Mersenne factory, Sec 3.2, PDF p.8: "Degree 7 would require three algebraic polynomials and may be even worse than degree 6 for our sets of numbers, but would have had the advantage that numbers of the form 2^n + 1 could have been included too."
- Mersenne factory, Sec 4.4 (digest, PDF p.12): the extra quintic f'_1 for n = 1177 and 1199 is found and used; no general rule given for when to add one (local digest; I read only up to Table 1).
- Wikipedia SNFS: "The optimal degree ... is conjectured" (tagged citation needed).
- Wikipedia SNFS: the non-UFD case "requires additional complications", not detailed.
- Fibonacci and Lucas numbers: SNFS polynomials exist but "are harder to construct" (Wikipedia; no method given).

## 5. Closest existing work to new ideas

- Shared algebraic polynomial across many SNFS targets, with per-target rational polynomials (Mersenne factory, S1). Coppersmith's factory idea (Coppersmith 1993, not read) is the origin.
- Choosing a power of two as m for numbers b^n - 1 when b = 2 and the algebraic polynomial is X^d - 2 or X^d - 8 (S1, Table 1). The sieve norm stays small because the coefficients are small. This is a known construction, so any "new" version must beat it on the same numbers.
- Nonmonic rational polynomial 2^k X - 1 as the rational side (S1, Table 1; S8 for the general theory).

## 6. Excluded sources

- https://www.bohrium.com/... (aggregator summary of Silverman 2007): used only as a pointer, not as evidence.
- https://blog.csdn.net/mymotoe6/... (personal blog): not used for facts.
- https://typeset.io/pdf/... and similar mirrors: not used; the publisher or author copies are preferable.
- https://en.wikipedia.org/wiki/Aurifeuillean_factorization and the Cunningham Project article: only snippets; no claims relied upon.
- The PDF-bytes fetches (Lenstra 1993, Murphy thesis, Bai thesis, CADO 2008 Kleinjung slides): the fetch tool returned undecoded PDF streams, so no content was read. Not excluded on merit, only unreadable here.

## 7. Wanted PDFs I could not open

T0 (track cannot start without it):
1. Silverman, "Optimal parameterization of SNFS", J. Math. Cryptology 1(2) 2007, DOI 10.1515/JMC.2007.007. URLs seen: https://www.bohrium.com/paper-details/optimal-parameterization-of-snfs/811993433953533952-18683 (aggregator only). Want: the SNFS-specific parameter model, and whether it covers polynomial choice and degree by size. Suggested filename: research/lit/pdf/silverman-2007-optimal-snfs.pdf.

T1 (extremely important):
2. Murphy, "Polynomial selection for the number field sieve", ANU PhD thesis 1999. URLs seen: https://maths-people.anu.edu.au/brent/pd/Murphy-thesis.pdf (undecoded by the fetch tool). Want: Chapter 2.3 and any SNFS section; the E-score and rotation, and whether translation is optimised in the special case. Suggested filename: research/lit/pdf/murphy-1999-polyselect-thesis.pdf.
3. Coxon, "On the number field sieve: polynomial selection and smooth elements in number fields", Queensland PhD thesis 2012. URLs seen: https://core.ac.uk/download/15154606.pdf (not fetched). Want: the chapter "Characteristics of special number field sieve factorisations" and its section "Polynomial selection methods for special cases". Suggested filename: research/lit/pdf/coxon-2012-polyselect-thesis.pdf.
4. Lenstra, Lenstra, Manasse, Pollard, "The factorization of the ninth Fermat number", Math. Comp. 61 (1993) 319-349. URLs seen: https://pub.math.leidenuniv.nl/~lenstrahw/PUBLICATIONS/1993f/art.pdf (undecoded). Want: the F9 polynomial, sieve parameters, time split, and any statement on the form of special polynomials. Suggested filename: research/lit/pdf/lenstra-1993-f9.pdf.

T2 (important or could reveal new ideas):
5. Bai, "Polynomial selection for the number field sieve", ANU PhD thesis 2011. URLs seen: https://maths-people.anu.edu.au/~brent/pd/Bai-thesis.pdf (undecoded). Want: the size score and root-score definitions, the translation and rotation procedure, and any special-form discussion. Suggested filename: research/lit/pdf/bai-2011-polyselect-thesis.pdf.
6. Bai, Brent, Thome, "Root optimization of polynomials in the number field sieve", Math. Comp. 84 (2015). URLs seen: https://arxiv.org/pdf/1212.1958 (not fetched as PDF; abstract read). Want: root-optimisation gains in percent and the sieve-time effect. Suggested filename: research/lit/pdf/bai-brent-thome-2015-root-opt.pdf.
7. Kleinjung, "On polynomial selection for the general number field sieve", Math. Comp. 75 (2006). URLs seen: https://www.ams.org/journals/mcom/2006-75-256/S0025-5718-06-01870-9 (metadata only). Want: the nonmonic linear case, which is the SNFS rational side. Suggested filename: research/lit/pdf/kleinjung-2006-polyselect.pdf.
8. Buhler, Lenstra, Pomerance, "Factoring integers with the number field sieve", LNM 1554 (1993) 50-94. URLs seen: https://www.cs.umd.edu/~gasarch/TOPICS/factoring/1993_Book_TheDevelopmentOfTheNumberField.pdf (not fetched). Want: the SNFS section and the degree and form table. Suggested filename: research/lit/pdf/buhler-lenstra-pomerance-1993-nfs.pdf.

T3 (supplementary):
9. Cunningham tables, base 6 and base 3 Aurifeuillian formulas (Brillhart, Montgomery, Silverman, "Tables of Fibonacci and Lucas factorizations"; Cunningham Project book). URLs seen: https://en.wikipedia.org/wiki/Cunningham_Project (snippet only). Want: the list of Aurifeuillian splits by base. Suggested filename: research/lit/pdf/cunningham-aurifeuille-tables.pdf.
10. CADO-NFS 2015 slides (Gaudry et al.): URL seen above, snippet only. Want: current status of SNFS polyselect in CADO-NFS. Suggested filename: research/lit/pdf/cado-2015-catrel-slides.pdf.

## 8. Questions the implementation agents should answer by measurement

1. On our own generated composites of the form b^n +/- 1 (or with our own small-coefficient construction), how do the sieving yield (relations per core-second) and the matrix size change between: (a) degree 6 X^6 - c, (b) degree 8 X^8 - c with two algebraic polynomials, (c) the nonmonic rational side 2^k X - 1 versus the monic X - m? Compare with the Mersenne-factory choice of degree 8.
2. Does a translation of the algebraic polynomial f(X + t) for small t (a choice the literature mentions only in passing) change the sieve yield on the same m, measured on our own numbers with factors recorded in oracle/*.factors.txt?
3. For a given SNFS target, how much of the rational-side time is saved by choosing m so the rational value is smooth at small bounds? Measure the fraction of rational smooth hits, not only a size score.
4. Does a root-optimised (Bai-Brent-Thome style) SNFS pair give a measurable percent change in sieve time per relation over the naive pair? Test on our own composites of known factorisation only.
5. How often does an extra quintic f'_1 (as in the Mersenne table for n = 1177, 1199) beat the shared degree-8 pair? Measure on our own numbers and record the rule used.
6. Our own generated composite with a small-coefficient multiple (non-Cunningham "semi-special" form): does a shared-algebraic-polynomial approach (Mersenne-factory style) produce a yield within a stated factor of GNFS for the same size? Measure, do not assume.
