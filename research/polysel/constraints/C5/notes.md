# C5 notes (agent: Sonnet 5.5), constraint C5 = two parameters (a,b), coprime, one region R

All commands: `bash -c 'ulimit -v 8388608; exec timeout 600 nice -n 19 <cmd>'`, cwd = this directory. No GPU. (One mistake: I started one
background shell loop for D=48; killed it at once, reran in the foreground. Some foreground calls were auto-moved to background by the tool.)

## Scripts and results (everything below computed by me)
- `e1_asymptotic.py`: L[1/3,c] for t-parameter relations (a+b alpha+..., box H^t, norms alg m^(t-1)H^d, rat m^(t-1)H, balance sieve=linear algebra).
  t=2: 1.9230 (sanity: equals (64/9)^(1/3)); t=3: 2.1165; t=4: 2.2013; t=5: 2.2492.
- `e2_practical_model.py`, `e2b_crossover.py`, `e2c_smallN.py`: Dickman model (independent sides, no alpha), need 1.2*pi(B) relations, optimise d,B,H.
  log10(W3/W2) full cube: 60 dig +1.72, 100 +2.13, 130 +2.35, 160 +2.68, 200 +3.28, 250 +4.51 (250 at B-grid edge 3e12).
  Slab (|c|<=frac*H) never better than full cube or t=2. Crossover: t=3 wins only if the per-dimension multiplier mu < ~m^0.75 (m=N^(1/(d+1))).
  Model at 26/40/60 digits: t=2 best d=3 (5.87/7.56/9.49 log10W at 26/40/60, d=4 at 60), t=3 best d=5-6 (7.04/8.98/11.2).
- `e3_gen.py` (generates C brute force, trial division, __int128), `e3_check_*.py`: own random composites. Count of doubly B-smooth pairs at equal #candidates (coprime only):
  * D=22 d=3 B=3000 W=2.0e6 (N=1922106050247741568909=87886501387*21870321607): t=2 712 full / 6460 1LP ; t=3 cube H=C=79: 61 / 654; slab H=200,C=12: 20/403; H=30,C=400: 27/286.
  * D=26 N=14690672510592816552496499=7945610009927*1848904299637, B=5000, W=4.0e6: t=2 d=3 361/3810, d=4 561/4782, d=5 238/1951;
    t=3 (H=C=100) d=3 50/390, d=4 464/2558, d=5 481/3584, d=6 476/3841.
  * D=36 N=198039850771690436158177849050858053=620927200828250221*318942140894337593, B=1e4, W=1.0e7: t=2 d=3 320/3002, d=4 298/2644, d=5 168/1492;
    t=3 (H=C=135) d=4 59/329, d=5 74/675, d=6 236/1405, d=7 409/2324.
  * D=48 (e3_D48_d*.info), B=3e4, W=2.0e7: t=2 d=3 45/728, d=4 227/1884, d=5 281/2304; t=3 d=8 (H=C=171): 127/760 (only d=8 run; d=6,7,9 not run). t=3/t=2best at equal candidates: D=26 0.86 (full) 0.80 (1LP); D=36 1.28 / 0.77; D=48 0.45 / 0.33.
  Reading: at <=36 digits t=3 (at larger d) is within +-30% of the best t=2 (full-smooth count slightly higher at 36 digits, 1LP lower), per candidate.
  Dickman-model check (e3_check_sides.py): t=3 per-side model within 1.1-1.2x; t=2 model over-predicts alg side 1.8x, rat 1.26x;
  JOINT: t=3 sides are positively correlated (measured joint / product of marginals = 3.8x at D=26 d=4, 2.6x at D=36 d=7), t=2 sides are not (0.96-1.0x, 1.08 at D=48).
  So the independent-Dickman model is biased against t=3 by roughly 10x at these sizes; I could not brute-force at >=100 digits to see if the bias persists.
- `e4_region.py` -> `poly.json`: degree-5 example, N = 4573067324716882167661188903674604271089725929440477735903861262433404211109558307111181812397503937
  = 88242514097387837400325040613996357330286001981939 * 51823855785317595631769792223108457285732278377083 (random primes I generated),
  f = [7147278754245998088, 2497157099574767306, -2547994106012840995, 16689757271322481, -77499415, 148] (c0..c5), m=31476698627690937853, alpha_f=-0.17, skew 665.
- `e5_region_opt.py`, `e5b_checks.py`, `e5c_discrete.py`, `e5d_formula.py`: level-set optimum vs rectangle/ellipse, B=1e9, S=1e13..1e17, area S, continuum model, b>=1 cut.
  Y/Yopt: best rectangle 0.774-0.782, best ellipse 0.802-0.810, half-disc 0.802-0.810, square 0.772-0.78 (skew 665); with skew=1 rect 0.90, ellipse 0.93, disc 0.51.
  Grid refinement NT 6000->24000 moves rect/opt from 0.778 to 0.767. Discrete integer-point sum vs continuum for rectangle: 5.58e-6 vs 5.45e-6 (2%).
  Optimum is a star with spikes at a/b = real roots of f (-1.25, 2.26, 151.7), hull area/region area ~90 (very non-convex). First-order law
  r*(theta) = C (|F_theta|^wF |G_theta|^wG)^(-1/(d wF + wG)), wF=1+ln uF, fits ln r* with residual std 0.012 (ln r* spans 2.9).
  Y ~ S^-0.39 locally -> at equal relation count, area saving by the optimum region ~ 1 - 0.775^(1/0.61) = 0.34 (upper bound, no enumeration overhead).
- `e7_specialq.py`: special-q (union of lattice regions, q on alg side, Gauss-reduced-like basis, no duplicates) vs plain region at equal enumerated points:
  Y_spq/Y_rect = 2.8..5.1, Y_spq/Y_opt-plain = 2.2..3.9 (Q=1e7..1e9, I=2^12..2^14).
- `e6_rank.py`, `pairs_D22_d3_t2.txt`: D=22 d=3 B=3000 H=1000, no gcd filter: 4796 doubly smooth pairs, only 712 coprime (85% redundant).
  GF(2) rank (integer-valuation columns): coprime 632; +noncoprime 655; coprime+D_p(all p<=B) 836; all three 836; coprime + D_p for the 67 primes dividing some gcd = 655.
  => non-coprime rows lie in span(coprime rows, D_p), D_p = (d mod 2) e_p^F + e_p^G (these need no sieving).
- McGuire-Robinson 2020 (arXiv:2001.10860, pp.1-4 read): 3D sieve a+bx+cx^2 is for DL in F_{p^6}; not factoring.
