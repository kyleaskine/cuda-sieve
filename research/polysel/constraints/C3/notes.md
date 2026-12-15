# C3 notes (irreducible, primitive f)

Resume instructions: scripts are in this directory; run each as
`bash -c 'ulimit -v 8388608; exec timeout 600 nice -n 19 python3 -I <script>'` (or `gp -q <script.gp>`).
No GPU, no background jobs, no source code of the repo read. Advisor tool was unavailable.

## Plan (three+ structurally different lines)
A. reducible f (dichotomy theorem + gcd + measurements)            -> A_reducible.py
B. non-monic / non-maximal-order / non-squarefree f, toy full NFS chain in PARI -> B_chain.gp
C. alpha(f) and Galois group / root structure                      -> C_alpha.py (+gp)

## Status log
- [start] directory created, literature skimmed (lit/L5 mentions Galois action only as snippet).

## Results so far (all reproducible; seeds fixed in scripts)
- A_reducible.gp -> A_out.txt (A1,A3,A4); A2.gp -> A2_out.txt (density of reducible polys). Run as
  `bash -c 'ulimit -v 8388608; exec timeout 600 nice -n 19 gp -q A_reducible.gp < /dev/null'` (ALWAYS `< /dev/null`, gp waits on stdin otherwise).
- GP pitfalls: `my(a=1,b=a)` does NOT see a; multi-line for/while at top level of a file needs `{ }`.
- A1: N=pq (14-bit primes), f=f1*f2 irreducible factors, all roots m of f mod N: split fraction 0.495-0.510, "N|f1(m)" ~0.25, "N|f2(m)" ~0.25,
  both=0, violations of dichotomy = 0 (about 55k (f,m) pairs over 5 degree patterns).
- A2: reducible fraction among polys with |a_i|<=H: ~ c/H, c=0.8..1.3 for d=4..6 (H=2..1000); 0 of 20000 at H=1e5.
- A3: 8051=f(90), f=x^2-49: gcd(m-7,N)=83. 4x^4+1 at 2^k: Aurifeuillian split of 2^(4k+2)+1 (k=2..6) via gcd.
- A4: spurious cofactor cost at A=300,B=2000: yield ratio smooth(F1)/smooth(F1F2) = 6.3x (3+3), 28x (2+4), 2.1x (3+2).
- B_chain.gp/B_run.gp/B_run2.gp: toy NFS (N~1e12, d=3,4, A=450, B=1500), exact maximal-order valuations, quad chars. All variants gave the factors:
  V0 base-m (lead 1108, index 2216), V0m monic, V1 lead 6 (index 6), V2 x->7x (index 760088), reducible whole-case (f0*(x^2+x+2), f0*(x-5)),
  reducible split case (3 instances: every kernel vector gives a factor for 2 of 4 sign combos, i.e. 100% per vector).
  Outputs captured below in B_out.txt.

## Line C results (files C_lib.gp, C_test.gp, C_run1..5.gp, outputs C1_out.txt .. C5_out.txt)
- C_lib.gp: exact Murphy alpha (Hensel-lifting E_p for ramified / p|lead primes), validated by Monte Carlo (C_test.gp: exact vs MC agree to 3 digits on 8 cases incl. p|disc, p|lead) and rho(2)=0.30685, rho(3)=0.048608.
- C1 (100-digit own composite, d=5, P=2000, rotations |u|,|v|<=60): monic base-m mean alpha +1.16 sd 0.76; c=210j: -0.41; c=2310j: -0.53; random c same range: +0.61;
  best-of-n E[min alpha]: n=10 -0.02, n=100 -0.84, n=1000 -1.60.  Base-m family is deficient in roots because f(m)=N != 0 mod p (q_p mean (p-1)/p).
  rho multiplier: alpha shift -1/-2/-3/-5 -> x1.16/1.34/1.56/2.08 (ln|F|=75,B=2^25), x1.17/1.37/1.61/2.20 (ln|F|=110,B=2^27).
- C2 Galois groups (reduced polys, P=2000): S5 mean alpha 1.14 sd 0.50 (n=150); C5 0.95 sd 1.48 range -1.28..4.38 (n=41 conductors; root freq 0:0.80, 5:0.19);
  D5 1.54 sd 0.41 (n=34); F20 (x^5-c) 0.81 sd 0.50 (n=49); A5 only 2 polys. mean #roots ~0.95-0.99 for all (Burnside), so means equal; only spread differs. alpha of C5 depends on conductor, fixed by the field (p=2,3,5,7 splitting is not selectable).
- C3: fraction of random cubics |a_i|<=H that are C3: H=10..640 -> 3.5e-3 ... 4.3e-6, local exponent about -1.5 (count ~ H^2.5).
- C4: E proxy (rotated quintics, 800 polys): ln E vs alpha slope -0.211, corr -0.958; 3 real roots vs 1: E(alpha=0) 1.863e-8 vs 1.742e-8 (+7%, s.e. 0.3%), confounded by rotation.
- C5: ceiling of alpha if q_p=min(d,p+1) at all p<=Q: d=5: Q=7 -> -4.07, Q=13 -> -5.74; d=6: Q=7 -> -4.69, Q=13 -> -6.78 (random mean +0.57).
- Literature (snippets only via web search): Lenstra et al / Springer 'Modifications to NFS' (Coppersmith) says nonmonic no real difficulty, reducible f probably factors N; Bhargava arXiv 2111.06507 abstract: non-S_n count O(H^{n-1}); Gallagher H^{n-1/2}log H (arXiv math/0503714 eq 7.3); Dietmann arXiv 1010.5341.
- Dead ends / not done: no chain test with non-squarefree f (argued: chain reduces to radical h since h(M)=0 mod N when N squarefree); no test of Galois-automorphism sieving savings (argued: rational side g unrelated, no gain for linear g).
