# P12: prior-art search for two polynomial-selection leads (NFS)

## 1. Question

Idea 1: replace local descent over translation and rotation in NFS size optimisation by an exact lattice or closest-vector search over the whole admissible set for a fixed linear polynomial g, including the integer cofactor (multiplier) and the skewness. Is this already published?

Idea 2: an adaptive stopping rule, or a sorted value-of-information cascade over polynomial candidates (size score, then root optimisation, then sample sieving), or a bandit / successive-halving / optimal-stopping treatment of polynomial search effort. Also: any published scatter plot or correlation of size score against final root-optimised Murphy E.

## 2. Summary answer

- Idea 1 is PARTLY published. Bai, Bouvier, Kruppa, Zimmermann (MoC 2016) already use an integer multiplier l > 1 and an LLL lattice over (translation fixed, rotation, multiplier, a few skewness values), followed by local descent. Confidence in this reading: high (full text read).
- The exact, global search over the whole admissible set (translation, rotation, multiplier and skewness jointly) is NOT published as far as I found. The 2016 authors only use "a few values of s" and a resultant-based heuristic for translations. Bouvier's 2016 thesis says the size optimisation "does not yet guarantee the global minimum" and proposes Lasserre / SDP over integers as future work. Confidence: medium (HAL and AMS copies blocked; CADO source not readable).
- Idea 2, bandit / successive-halving / optimal stopping for NFS polynomial search: NO hit in five targeted queries (plus ML-only results). Confidence: medium (search only, no full-text survey).
- Idea 2, sorted size-then-root-then-sieve cascade: PARTLY published as a fixed pipeline. Bai thesis (2011) and BBKZ (2016) both say optimise size first, then root; BBKZ keep the top candidates by Murphy E and then sieve-test. No adaptive stopping rule or value-of-information ordering was found. Confidence: medium-high for the pipeline, medium for the absence of an adaptive rule.
- Scatter plot or correlation of size score against final root-optimised E: NO published scatter found. Published tables give only means (BBKZ Table 2; Bouvier Table 3.3). Bai thesis Fig. 5.1 correlates L2 with l-infinity norm over translations, not with E. Confidence: medium (the full HAL text was blocked).
- Caveat from the literature: David and Zimmermann (2020) argue that the classical Murphy E ranking "might fail to correctly rank polynomial pairs" (abstract seen only in search snippet). This bears directly on any cascade that relies on E.

## 3. Sources

Read-status key: FULL = I read the text (rendered pages); PARTIAL = some sections read; SUMMARY = read only through a WebFetch summary, quotes are not verified by me; SNIPPET = search-result text only; NOT READ = blocked or binary.

**S1. Bai, Bouvier, Kruppa, Zimmermann, "Better polynomials for GNFS", Math. Comp. 85 (2016) 861-873, DOI 10.1090/mcom3048.** URL seen: https://members.loria.fr/PZimmermann/papers/sopt-final.pdf (preprint). Read-status: FULL for sections 1-5 and Tables 1-4. References not read.
- Size optimisation (Sec. 3, 3.3): "Choose a positive integer s (corresponding to the skewness of f) and form the following lattice ... Using the LLL algorithm, one obtains short vectors". Then "one applies some local optimization procedure."
- Multiplier (Sec. 3.2-3.3): "Previous work has focused on l = 1 only; here we allow the multiplier l > 1." Also: "Res(lf + ..., g) = ln."
- Skewness (Sec. 3.3): "In practice the polynomial ... corresponding to the shortest vector is the same for a large range of skewness s; it thus suffices to consider a few values of s (for example s = 10^3, 10^4, 10^5, 10^6)." This is a direct statement that the skewness is not searched jointly and exactly.
- Translation (Sec. 3.4.1): a resultant Res(c_{d-3}(k), c_{d-2}(k)) in q = t/l; roots and extrema are approximated by rationals; "experiments show that it is necessary to consider also extrema of the resultant and not only the root." Heuristic, not exhaustive.
- Sec. 3.4.2: translations k = i*10^j for small i, j, "helps to locate a few good values of k which are missed by the above algorithm."
- Sec. 2.2: "We produce and choose the best polynomials in terms of Murphy's E score in root optimization."
- Sec. 2.1.3: Murphy E is "a (relatively) reliable ranking function to identify the best polynomials without test sieving" (read from rendered page; exact wording of the parenthesis may differ slightly).
- Table 1: RSA-768 raw log L2 80.75; Sec. 3.1.1 method 69.84; LLL method (Sec. 3.3) 68.42. This is an EMPIRICAL, mean-only comparison.
- Table 2 (after size and root optimisation, 10^5 polynomials, RSA-768): Sec. 3.1.1: log L2 71.86, alpha -7.019, mean E 8.60e-14, top-100 E 2.14e-13. Sec. 3.3: 69.90, -6.812, 1.10e-13, 2.53e-13. Text: "Assuming that Murphy's E score provides an accurate estimation of the yield rate, we can see that the new method produces polynomials with much higher yield rate on average." Means only, no scatter.
- Sec. 3.3 (end): the LLL method "works better on average than the previous methods"; no claim of global optimality.
- Sec. 4.1: the RSA-768 polynomial A768 uses multiplier 36 and B768 uses 15; "could not have been found with previously known methods." A sieve test over 10^5 special-q: about 7% more relations per special-q.
- Sec. 4.3: "we expect a much better polynomial with a real search of a few thousands cpu years" (RSA-1024; found with about a thousand CPU hours).
- Numbers: 10^5 raw sextic pairs for RSA-768; 5795 pairs for RSA-512 (degree 5). EMPIRICAL.

**S2. Bai, "Polynomial Selection for the Number Field Sieve", PhD thesis ANU, Sep 2011.** URL seen: https://maths-people.anu.edu.au/~brent/pd/Bai-thesis.pdf. Read-status: PARTIAL (front matter, abstract, TOC; Ch. 5 Size optimisation pp. 61-71 read; Ch. 8 pp. 95-96 read; Ch. 6 and Ch. 7 not read).
- Abstract: "The size optimization is based on determining a translation and then locally optimizing the polynomial."
- Sec. 5.2 (p. 63-64): "Standard iterative methods, such as gradient descent, are slow and tend to get stuck in local minima. For efficiency, we use a local descent method to optimize the size." Also: "it performs badly for sextic polynomials. Many iterations get stuck at local minima."
- Sec. 5.3 (p. 65): "To overcome local minima, we could try some standard global optimization methods such as simulated annealing. However, they do not seem to work well in our experiments, perhaps due to the huge search space and large coefficients."
- Sec. 5.3.2 (p. 67): minimise c_3(k) over translations by taking the nearest integer to real roots of a cubic. Heuristic, analytic.
- Sec. 5.3 (p. 71): "size-root (in order) optimization often behaves much better than root-size optimization in experiments. Therefore, it is suggested to optimize the size property first and then the root property." EMPIRICAL.
- Sec. 5.3 (p. 70-71): "a reduction of 10 in norm is common. A following root optimization can further reduce the combined norm by 7-11." EMPIRICAL, with no E values.
- Sec. 5.1 (p. 62): "We make the assumption that the L2-norm and l-infinity-norms are correlated." Fig. 5.1 (p. 63): log L2 and l-infinity against translation; correlation of norms only, not against E.
- Sec. 8.2 (p. 96): "it is not known whether it is necessary or how to optimize the root and size properties for the two non-linear polynomials of similar degree." Also: "It is not known whether the methods for sextic polynomials can be modified to cater for septic polynomials."

**S3. Bouvier, PhD thesis (Lorraine, 2016, in French), "Algorithms for integer factorization and discrete logarithm computation".** URL seen: https://www.math.u-bordeaux.fr/~cbouvier002/thesis/Bouvier.thesis.20160226.screen.pdf and thesis page https://www.math.u-bordeaux.fr/~cbouvier002/thesis.html. Read-status: PARTIAL (TOC; Sec. 3.3.4-3.3.5 pp. 56-60; Table 3.3 p. 60; conclusion p. 65). Sections 3.1, 3.2, 3.4 not read.
- Sec. 3.3.3 (p. 56-57): "Les travaux précédents n'autorisaient qu'un multiplicateur égal à 1." Translation: previous work allowed only multiplier 1. The thesis then allows any non-zero multiplier c, "ce qui permet d'obtenir de meilleures paires."
- Sec. 3.3.4 (p. 57): simultaneous minimisation of coefficients of degree d-2 and d-3 by a rational parameter q and resultant roots, with Farey/continued-fraction approximations. Heuristic.
- Algorithm 3.6 (p. 58): for each translation k in a set K and each skewness s in a set S, an LLL call on vectors v_f, v_0,...,v_delta, then Algorithm 3.4. Translation: "Deux polynomes f et g ... S un ensemble de skewness."
- Table 3.3 (p. 60), RSA-768, 10^5 pairs: log-norm 71.86 (Alg 3.5) vs 69.90 (Alg 3.6); mean E 8.60e-14 vs 1.10e-13; top-100 E 2.14e-13 vs 2.53e-13. Read on p. 59: "En supposant que la valeur E de Murphy est une estimation precise du rendement ...".
- Conclusion (p. 65), decisive for Idea 1, verbatim: "Les ameliorations proposees pour le probleme de l'optimisation de la taille ne permettent pas encore d'etre sur de trouver le minimum global." Then the thesis says a global method would be needed, e.g. Lasserre moments and SDP "avec variables entieres", and says: "a notre connaissance il n'existe pas de solveur multiprecision pour resoudre des problemes d'optimisation SDP avec des variables entieres." (To our knowledge there is no multiprecision solver for SDP with integer variables.) Stated as a future direction.

**S4. Bai, Brent, Thomé, "Root optimization of polynomials in the number field sieve", Math. Comp. 84 (2015), arXiv:1212.1958.** URL seen: https://ar5iv.labs.arxiv.org/html/1212.1958 and arXiv abstract page. Read-status: SUMMARY (I did not read the text directly; quotes below come from a WebFetch summary and should be checked against the paper).
- Sec. 2.1 (per summary): "A sieving experiment over short intervals is a relatively accurate method to compare polynomial pairs." And: Ekkelkamp "conducts a short sieving test and simulates relations based on the test results", with "within 2%" prediction of the relation count.
- Sec. 2.4 (per summary): "Many polynomials can have comparable size after size optimization." "Rotation can affect both size and root properties."
- No scatter plot or correlation of size against E (per summary). No explicit open problem section.

**S5. Murphy, "Polynomial Selection for the Number Field Sieve Integer Factorisation Algorithm", PhD thesis ANU, July 1999.** URL seen: https://maths-people.anu.edu.au/brent/pd/Murphy-thesis.pdf. Read-status: cover page only (body NOT READ, the file is binary and the chapter on the E function was not located).

**S6. Kleinjung, "Polynomial Selection" (CADO workshop slides, Nancy 2008).** URL seen: https://members.loria.fr/EThome/cado2008/slides/kleinjung.pdf. Read-status: PARTIAL (slides 1-6 of 30 read as rendered images).
- Slide 5-6: skewness defined by changing the sieving area to -A sqrt(s) <= a <= A sqrt(s), 0 < b <= A/sqrt(s), and "want to minimise max(|a_i| s^{i-d/2})". Generation-side only; no size search. Slides 7-30 not read.

**S7. Kleinjung, "On polynomial selection for the general number field sieve", Math. Comp. 75 (2006) 2037-2047, DOI 10.1090/S0025-5718-06-01870-9.** Read-status: SNIPPET only (AMS page returned HTTP 403). Search snippet: the paper "improves the polynomial selection method of Montgomery and Murphy". No size-search detail read.

**S8. David, Zimmermann, "A new ranking function for polynomial selection in the number field sieve", Contemporary Mathematics (AMS, 2020), HAL hal-02151093.** Read-status: SNIPPET only (HAL page blocked by an access-control page). Search snippet: "the classical ranking might fail to correctly rank polynomial pairs and propose a new ranking function" and "only a few polynomial pairs are kept after ranking". This is the most relevant unread source for Idea 2.

**S9. Coxon, "On nonlinear polynomial selection for the number field sieve", arXiv:1109.6398 (rev. 2013).** Read-status: SNIPPET only. Search snippets: nonlinear selection "reduces to instances of ... finding short vectors in lattices"; "skew" defined as the minimiser of a coefficient norm. Its lattice use is for generation of nonlinear pairs, not for size optimisation of a linear pair.

**S10. Coxon, "Montgomery's method of polynomial selection for the number field sieve", arXiv:1412.6011.** Read-status: NOT READ (saved file is a binary PDF; the text stream was not decodable through my tools).

**S11. Thomé, CSE 291 lecture 09 slides (UCSD 2022).** URL seen: https://members.loria.fr/EThome/teaching/2022-cse-291-14/slides/cse-291-14-lecture-09.pdf. Read-status: SUMMARY/SNIPPET (direct fetch returned binary). Per the summary: local descent "works fine for d <= 5", "often stuck ... for larger degrees", suggested fix LLL pre-optimisation; "implemented in Cado-NFS". Not verified by me.

**S12. Zimmermann, "Better Polynomials for GNFS", UNSW talk, 21 Sep 2016.** URL seen: https://members.loria.fr/PZimmermann/talks/unsw.pdf. Read-status: NOT READ (binary). Could contain a plot of size against E or search notes; worth reading as text.

**S13. Bouvier and Coxon talk on Montgomery's method (2016), and Bouvier defence slides.** URL seen: https://www.math.u-bordeaux.fr/~cbouvier002/thesis/Bouvier.thesis.slides.pdf. Read-status: NOT READ (binary via fetch; search snippet only).

**S14. CADO-NFS polyselect source (polyselect2l.c, polyselect3, sopt).** URLs tried: https://gitlab.inria.fr/cado-nfs/cado-nfs/-/raw/master/polyselect/polyselect2l.c (blocked by an access-control page); https://grok.dragonflybsd.org/source/xref/dports/math/cado-nfs/cado-nfs-f4284e2391121b2bfb97bc4880b6273c7250dc2f/polyselect/ (TLS certificate name mismatch; not reachable). Read-status: NOT READ. Search snippet: a mirror of an old commit's polyselect/auxiliary.c covering the scale-factor s and circular-integral formulas. No CADO source text was read by me.

**S15. Fullerton NFS@Home forum thread id=549 and msieve NFS readme copy.** Read-status: the thread page was a login page (NOT READ). A forum page copy of the msieve NFS readme appeared in search as a snippet only: stage 1 finds a "hit", stage 2 completes the pair and optimises alpha and E; "a single stage 1 hit can generate many complete polynomials in stage 2." SNIPPET.

**S16. Mersenneforum threads on size optimisation / sopt / msieve stage 2.** Read-status: none found in searches (two queries).

## 4. Open problems and "no analogue known" statements

- Bouvier thesis, Conclusion, p. 65 (French; quoted above): "ne permettent pas encore d'etre sur de trouver le minimum global" and the integer-SDP remark "a notre connaissance il n'existe pas de solveur multiprecision ...". This is the closest statement to Idea 1's exact-search claim, and it says the global problem is open (as of 2016).
- BBKZ 2016, Sec. 3.3: "it suffices to consider a few values of s." This is an implicit limitation: skewness is not searched exactly.
- Bai thesis 2011, Sec. 5.3, p. 65: global methods such as simulated annealing "do not seem to work well in our experiments, perhaps due to the huge search space and large coefficients."
- Bai thesis 2011, Sec. 8.2, p. 96: "it is not known whether it is necessary or how to optimize the root and size properties for the two non-linear polynomials of similar degree."
- Bai thesis 2011, Sec. 8.2, p. 96: "It is not known whether the methods for sextic polynomials can be modified to cater for septic polynomials."
- BBKZ 2016, Sec. 4.3: "we expect a much better polynomial with a real search of a few thousands cpu years." A statement about search effort that is not quantified; relevant to Idea 2.
- Bai-Brent-Thomé 2015 Sec. 2.1 (summary only): "Ekkelkamp also described a method for predicting the number of relations needed in the sieving." Not an open problem, but the method was not analysed for early stopping.

## 5. Closest existing work

**Idea 1 (exact lattice / CVP over the whole admissible set, with multiplier and skewness):**
- BBKZ 2016 (S1), Sec. 3.3: LLL over a lattice whose basis includes the multiplier l and a few skewness values; then local descent. This is the closest published method. It differs from the idea in that it is heuristic and does not search over all skewness values exactly.
- Bouvier 2016 (S3), Algorithm 3.6: LLL over a set of translations k and skewness s. Same family, with a finite set of translations and skewness values.
- Bai 2011 (S2), Sec. 5.3.2 and Sec. 5.3 end: analytic choice of translation and a discussion of why global search fails.
- Coxon (S9, arXiv 1109.6398) and Montgomery's method (S10): lattice short-vector approach for generating nonlinear pairs, not for size optimisation of a fixed g.
- Conclusion: the multiplier, the LLL lattice and a few skewness values are published (2016). An exact joint search over translation, rotation, multiplier and skewness is not in the sources I read, and the 2016 authors explicitly leave the global problem open. So the new part of Idea 1 is the exact (not heuristic) search, plus any algorithm that makes it tractable.

**Idea 2 (adaptive stopping, value-of-information cascade, bandits):**
- BBKZ 2016 (S1), Sec. 2.2: the three-step pipeline (generate, size, root) and "We produce and choose the best polynomials in terms of Murphy's E score in root optimization."
- Bai thesis (S2), Sec. 5.3, p. 71: size first, then root, "suggested", with empirical support.
- David and Zimmermann 2020 (S8, snippet only): E ranking "might fail"; this is the paper to read before relying on E as a value estimate.
- Bai-Brent-Thomé 2015 (S4, summary only): short sieving test as a "relatively accurate method to compare polynomial pairs"; Ekkelkamp's yield prediction within 2%.
- Successive halving and bandits: the only hits were machine-learning papers (hyperparameter tuning) and a 2026 best-arm preprint on screening. Not NFS. Excluded from the report body (see Sec. 6).

## 6. Excluded

- arXiv 2508.14818, 2602.18186, 2007.05670, 2410.22854, 1811.06149 (bandit / successive-halving papers on ML hyperparameters or general best-arm identification): not about factoring; the screening idea is generic and already well known in ML. Excluded.
- scikit-learn successive-halving example: documentation, not relevant.
- arXiv 2001.10860 (McGuire-Robinson, 3D lattice sieving): uses Murphy E for ranking but is about sieving, not polynomial search effort. Local copy exists at research/lit/pdf/mcguire-robinson-2020-3d-sieving.pdf; not read by me for this task.
- Crank or false claims: none encountered.
- Pages not readable (access-control interstitials, not a judgement on content): HAL hal-01089507 and hal-02151093; AMS mcom 2016 (HTTP 403); core.ac.uk/download/362232364.pdf; GitLab raw CADO file; NFS@Home forum thread 549 (login page).

## 7. Wanted PDFs I could not open

- **T0**: David and Zimmermann, "A new ranking function for polynomial selection in the number field sieve" (Contemporary Math, 2020; HAL hal-02151093). URLs seen: https://hal.archives-ouvertes.fr/hal-02151093 (blocked), https://researchr.org/publication/DavidZ20 (metadata only). Want: the exact failure mode of Murphy E ranking, and any data relating E to measured sieving yield (scatter or table). Suggested filename: research/lit/pdf/david-zimmermann-2020-ranking.pdf. Rationale: this is the only candidate source for an E-versus-yield correlation, and it governs whether a size-then-E cascade is sound.
- **T1**: Murphy 1999 thesis, body (the E-function chapter and the size/root selection chapter). URL seen: https://maths-people.anu.edu.au/brent/pd/Murphy-thesis.pdf (binary; I read only the cover). Want: how Murphy chooses how many candidates to keep, and whether he compared size score with final yield. Filename: research/lit/pdf/murphy-1999-thesis-body.pdf (the file is already downloaded at the thesis URL; re-read with page ranges).
- **T1**: Zimmermann, UNSW 2016 talk on BBKZ. URL seen: https://members.loria.fr/PZimmermann/talks/unsw.pdf (binary). Want: any plot relating size, alpha, E or sieve yield. Filename: research/lit/pdf/zimmermann-2016-unsw-sopt.pdf.
- **T1**: Kleinjung 2006, "On polynomial selection for the general number field sieve", Math. Comp. 75. DOI 10.1090/S0025-5718-06-01870-9. Want: the size-optimisation section (translation and rotation) and any statement on search cost. Filename: research/lit/pdf/kleinjung-2006-polyselect.pdf.
- **T1**: CADO-NFS polyselect source for sopt / polyselect2l / polyselect3 (current tree). URLs seen: GitLab raw URL (blocked), grok mirror (TLS mismatch). Want: the actual search loop (is the multiplier searched? is skewness searched or fixed? what is the stopping rule?). Not a PDF: store as research/polysel/lit/cado_sopt_notes.txt if obtained (notes only).
- **T2**: Bai, Brent, Thomé 2015 full text (arXiv 1212.1958). URL seen: https://arxiv.org/pdf/1212.1958 (not read directly). Want: sec. 2.1 sieving test and Ekkelkamp method; sec. 2.4 size-then-root. Filename: research/lit/pdf/bai-brent-thome-2015-rootopt.pdf.
- **T2**: Coxon, arXiv 1109.6398 full text. URL: https://arxiv.org/pdf/1109.6398 (snippet only). Want: whether lattice reduction is used for any size optimisation step. Filename: research/lit/pdf/coxon-2011-nonlinear.pdf.
- **T2**: Coxon, arXiv 1412.6011 (Montgomery's method). URL: https://arxiv.org/pdf/1412.6011 (binary, not decoded). Want: any statement on the size search over the admissible set. Filename: research/lit/pdf/coxon-2014-montgomery.pdf.
- **T2**: Ekkelkamp, sieving-test yield prediction (1996-era thesis or paper, cited in arXiv 1212.1958). Not located. Want: the prediction method and its error. Filename: research/lit/pdf/ekkelkamp-yield.pdf.
- **T3**: Kleinjung 2008 slides, slides 7-30. URL: https://members.loria.fr/EThome/cado2008/slides/kleinjung.pdf (binary; read 1-6). Filename: research/lit/pdf/kleinjung-2008-slides.pdf.
- **T3**: Bouvier defence slides. URL: https://www.math.u-bordeaux.fr/~cbouvier002/thesis/Bouvier.thesis.slides.pdf (binary). Filename: research/lit/pdf/bouvier-2016-defence-slides.pdf.
- **T3**: Bai 2011 thesis, ch. 6 (root optimisation) and ch. 7 (lattice reduction for generation), pp. 73-94, not read. URL: https://maths-people.anu.edu.au/~brent/pd/Bai-thesis.pdf. Filename: already downloaded for the thesis; re-read pp. 87-94.

## 8. Questions the implementation agents should answer by measurement

1. On one fixed set of raw sextic pairs (for example 10^5 from the existing generator), does an exact or near-exact integer search over (translation, rotation, multiplier, skewness) reach a lower size score than local descent plus LLL at the same CPU budget? Report log L2 and the minimum, not only means.
2. For the same candidates, what is the Spearman correlation between size score (after size optimisation) and final root-optimised Murphy E, and between size score and the sieve yield on a short special-q window? Is the top-100 by size enough to contain the top-1 by E (and by sieve yield)?
3. How many skewness values are needed before the best polynomial stops changing (BBKZ claims "a few")? Measure the fraction of optima that change with s.
4. Does a successive-halving rule (size score, then root opt, then short sieve, keep the top fraction at each stage) give the same final best polynomial as the full pipeline, at what fraction of the cost? Use the known factors of the test composites (the oracle files) to check end to end.
5. Is the E-to-yield relation stable across size classes (for example by binning size score), or does E misrank pairs as David and Zimmermann suggest? This decides whether any cascade can rely on E.
6. Does multiplier l > 1 change the root optimisation outcome (the BBKZ claim that multiplier pairs give better E, not only better size)?
