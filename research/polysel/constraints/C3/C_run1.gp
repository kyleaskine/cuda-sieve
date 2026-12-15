\\ Part C1: alpha distribution of random (S_5-type) rotated base-m quintics for a 100-digit own composite,
\\ the effect of leading coefficients divisible by 2*3*5*7 and 2*3*5*7*11, best-of-n curves, rho-multipliers.
read("C_lib.gp");
setrand(31415);
P = 2000;
\\ own random composite, 100 digits (two random 50-digit primes)
p1 = nextprime(10^49 + random(9*10^49)); q1 = nextprime(10^49 + random(9*10^49)); N = p1*q1;
printf("N has %d digits\n", #digits(N));
d = 5;

\\ base-m with prescribed leading coefficient c:  N = c*m^d + R,  R written in base m (d digits)  -> f(m) = N
mkf(N, c, d) = {my(m, R, cc, f); m = sqrtnint(N\c, d); R = N - c*m^d; if(R<0 || R>=m^d, return(0));
  cc = digits(R, m); while(#cc < d, cc = concat([0], cc));
  f = c*x^d; for(i=1,d, f += cc[i]*x^(d-i)); [f, m]};

\\ rotation: f + (u*x + v)*(x - m)  keeps f(m) = N
rot(f, m, u, v) = f + (u*x+v)*(x-m);

stats(v, label) = {my(n, s, mu, sd, w); n=#v; mu=vecsum(v)/n; sd=sqrt(sum(i=1,n,(v[i]-mu)^2)/(n-1)); w=vecsort(v);
  printf("%-34s n=%5d  mean=%7.3f  sd=%6.3f  min=%7.3f  q01=%7.3f  q05=%7.3f  median=%7.3f  max=%7.3f\n", label, n, mu, sd, w[1], w[max(1,n\100)], w[max(1,n\20)], w[(n+1)\2], w[n]); [mu,sd,w]};

\\ (1) monic base-m (c=1), random rotations
vA = List(); nirr=0;
{ for(t=1, 2500, my(r, f, u, v); r = mkf(N, 1, d); u = random(121)-60; v = random(121)-60; f = rot(r[1], r[2], u, v);
   if(!polisirreducible(f), next); nirr++; listput(vA, alphaF(f, P))); }
resA = stats(Vec(vA), "c=1 (monic), rotations |u|,|v|<=60");

\\ (2) leading coefficient with many small prime factors, with rotation, random multiple
vB = List();
for(t=1, 1200, my(c, r, f); c = 210*(1+random(40)); r = mkf(N, c, d); f = rot(r[1], r[2], random(121)-60, random(121)-60); if(!polisirreducible(f), next); listput(vB, alphaF(f, P)));
resB = stats(Vec(vB), "c = 210*j, j<=40, with rotation");
vB2 = List();
for(t=1, 800, my(c, r, f); c = 2310*(1+random(10)); r = mkf(N, c, d); f = rot(r[1], r[2], random(121)-60, random(121)-60); if(!polisirreducible(f), next); listput(vB2, alphaF(f, P)));
resB2 = stats(Vec(vB2), "c = 2310*j, j<=10, with rotation");
\\ random leading coefficient of comparable size (no divisibility forced)
vC = List();
for(t=1, 1200, my(c, r, f); c = 210*(1+random(40)) + 1 + random(209); r = mkf(N, c, d); f = rot(r[1], r[2], random(121)-60, random(121)-60); if(!polisirreducible(f), next); listput(vC, alphaF(f, P)));
resC = stats(Vec(vC), "c random in same range, with rotation");

\\ best-of-n curve (expected minimum of n draws) from the monic-rotation sample, by resampling 400 times
w = resA[3]; nA = #w;
bestof(w, n) = {my(s, mn); s=0; for(k=1,400, mn=10^9; for(i=1,n, mn=min(mn, w[1+random(#w)])); s+=mn); s/400};
print("best-of-n expected alpha (monic, rotated sample):");
foreach([1,10,100,1000], nn, printf("  n=%5d  E[min alpha]=%7.3f\n", nn, bestof(w, nn)));

\\ rho multiplier for alpha shift: probability of smoothness ratio rho((L+alpha)/lnB)/rho(L/lnB)
print("smoothness-probability ratio for a shift of alpha (model: P = rho((ln|F|+alpha)/ln B)):");
{
foreach([[75., 2^25], [90., 2^26], [110., 2^27]], z, my(L, B, lnB, u0); L=z[1]; B=z[2]; lnB=log(B); u0=L/lnB;
  printf("  ln|F|=%.0f (|F|~1e%.0f), B=2^%.0f: u=%.2f rho=%.3e ;", L, L/log(10), log(B)/log(2), u0, rho(u0));
  foreach([-1,-2,-3,-5], da, printf("  alpha %+d -> x%.2f", da, rho((L+da)/lnB)/rho(u0))); print());
}
