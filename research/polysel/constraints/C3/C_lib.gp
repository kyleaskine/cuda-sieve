\\ Murphy alpha for binary forms F(a,b) = b^d f(a/b), exact local expectation E_p of v_p(F(a,b)) over random coprime (a,b).
\\ alpha(f) = sum_p log(p) * (1/(p-1) - E_p).   E_p = sum_{k>=1} n_k / (p^(k-1) (p+1)),
\\ n_k = #{ (a:b) in P^1(Z/p^k) : p^k | F(a,b) }  (exact, via Hensel-lifting tree in the two charts).

\\ lifting count for a univariate integer polynomial h over chart; start0 = list of residues mod p that are roots mod p.
liftcounts(h, p, K, start0) = {
  my(R, cnt, pk, nxt, j, r, cap);
  cnt = vector(K); R = start0; cnt[1] = #R; pk = p; cap = 200000;
  for(k=2, K,
    nxt = List();
    for(i=1, #R, r = R[i];
       for(j=0, p-1, my(t); t = r + j*pk; if(subst(h, x, t) % (pk*p) == 0, listput(nxt, t))));
    R = Vec(nxt); pk *= p; cnt[k] = #R;
    if(#R > cap, return(-1));
    if(#R == 0, break));
  cnt;
}

\\ exact E_p for any p (also p | lead, p | disc)
Ep_general(f, p) = {
  my(d, rv, K, cA, cB, n, E, h0);
  d = poldegree(f); rv = polrecip(f);          \\ F(1,s) = s^d f(1/s) = polrecip(f)(s)
  K = 14;
  \\ chart A: (t:1), root of f mod p ; chart B: (1:s), s = 0 mod p, needs p | f lead
  my(sA, sB);
  sA = List(); for(t=0,p-1, if(subst(f,x,t)%p==0, listput(sA,t)));
  cA = liftcounts(f, p, K, Vec(sA)); if(type(cA)=="t_INT", return(-1));
  if(pollead(f)%p==0, cB = liftcounts(rv, p, K, [0]), cB = vector(K));
  if(type(cB)=="t_INT", return(-1));
  n = cA + cB;
  E = sum(k=1,K, n[k] / (p^(k-1)*(p+1)));
  \\ geometric tail assuming the count has stabilised
  E += n[K] * p^(1-K) / ((p+1)*(p-1));
  E;
}

\\ alpha(f) summed over primes <= P (f squarefree).
alphaF(f, P) = {
  my(a, c, fp, d);
  a = 0.; c = pollead(f); fp = deriv(f,x); d = poldegree(f);
  forprime(p=2, P,
    my(E, simple);
    simple = (c % p != 0) && (poldegree(gcd(Mod(f,p), Mod(fp,p))) == 0);
    if(simple,
       E = #polrootsmod(f,p) * p / (p^2-1),
       E = Ep_general(f, p); if(E < 0, E = 0));
    a += log(p) * (1/(p-1) - E));
  a;
}

\\ per-prime root count q_p = #projective roots (distinct), for statistics
qp(f, p) = {my(c=pollead(f)); #polrootsmod(f,p) + if(c%p==0,1,0)};

\\ Dickman rho table on [0, 12], step 1/1000
mkrho() = {my(n, v, h); n=12000; h=1/1000; v=vector(n+1, i, 1.);
  for(i=1002, n+1, my(u); u=(i-1)*h; v[i] = v[i-1] - h*(v[i-1001]/(u-h) + v[i-1000]/u)/2);
  v};
rhotab = mkrho();
rho(u) = {if(u<=1, return(1.)); if(u>=12, return(0.)); my(i,w); i=floor(u*1000)+1; w=u*1000-floor(u*1000); (1-w)*rhotab[i] + w*rhotab[i+1]};
