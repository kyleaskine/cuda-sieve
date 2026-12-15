\\ Part C4: Murphy-E-like proxy for rotated monic base-m quintics (100-digit own composite):
\\ E = max over skew s of mean over region of rho((ln|F|+alphaF)/lnB) * rho((ln|G|+alphaG)/lnB), G = a - b*m (alphaG ~ 0.57).
\\ Reports how E (with and without alpha) depends on alpha and on the number of real roots.
read("C_lib.gp");
setrand(4242);
P = 1000;
p1 = nextprime(10^49 + random(9*10^49)); q1 = nextprime(10^49 + random(9*10^49)); N = p1*q1; d = 5;
mkf1(N, d) = {my(m, R, cc, f); m = sqrtnint(N, d); R = N - m^d; cc = digits(R, m); while(#cc < d, cc = concat([0], cc)); f = x^d; for(i=1,d, f += cc[i]*x^(d-i)); [f, m]};
lnB = log(2^22); Wd = 3.0e5; alG = 0.57;
Eproxy(f, m, alF) = {
  my(best, bests, nth, nt, svals, E, s, th, t, a, b, Fv, Gv, tot, fr, cf);
  nth = 24; nt = 4; best = 0.; cf = Vec(f);   \\ cf[1]=a_d ... cf[d+1]=a_0
  for(k=0, 14, s = 2.^(2*k);          \\ skew grid 1 .. 2^28
    tot = 0.;
    for(i=1, nth, th = Pi*(i-0.5)/nth;
      for(j=1, nt, t = sqrt((j-0.5)/nt);
        a = Wd*sqrt(s)*cos(th)*t; b = Wd/sqrt(s)*sin(th)*t;
        Fv = abs(subst(f, x, a/b)*b^d); Gv = abs(a - b*m);
        if(Fv < 2 || Gv < 2, next);
        tot += rho((log(Fv)+alF)/lnB) * rho((log(Gv)+alG)/lnB)));
    E = tot/(nth*nt); if(E > best, best = E));
  best};
rows = List();
{ for(t=1, 800, my(r, f, u, v, al, nr, E1, E0); r = mkf1(N, d); u = random(61)-30; v = random(61)-30;
    f = r[1] + (u*x+v)*(x-r[2]); if(!polisirreducible(f), next);
    al = alphaF(f, P); nr = polsturm(f);
    E1 = Eproxy(f, r[2], al); E0 = Eproxy(f, r[2], 0.);
    listput(rows, [al, nr, E1, E0])); }
n = #rows; printf("polys: %d\n", n);
{ foreach([1,3,5], k, my(c, sa, se1, se0); c=0; sa=0; se1=0; se0=0;
  for(i=1,n, if(rows[i][2]==k, c++; sa+=rows[i][1]; se1+=rows[i][3]; se0+=rows[i][4]));
  my(m0, v0); m0=se0/c; v0=0; for(i=1,n, if(rows[i][2]==k, v0+=(rows[i][4]-m0)^2));
  if(c, printf("real roots=%d: count=%3d  mean alpha=%6.3f  mean E(with alpha)=%.3e  mean E(alpha=0)=%.3e  (s.e. of the latter %.1e)\n", k, c, sa/c, se1/c, se0/c, sqrt(v0/(c-1)/c)))); }
\\ E vs alpha: bin by alpha tercile
{ my(v, ord); v = vector(n, i, rows[i]); ord = vecsort(v, 1);
  for(g=0, 2, my(lo, hi, sa, se1, se0, c); lo = g*n\3+1; hi = (g+1)*n\3; sa=0; se1=0; se0=0; c=0;
     for(i=lo, hi, c++; sa+=ord[i][1]; se1+=ord[i][3]; se0+=ord[i][4]);
     printf("alpha tercile %d: mean alpha=%6.3f  mean E=%.3e  mean E(alpha=0)=%.3e\n", g+1, sa/c, se1/c, se0/c)); }
\\ correlation of ln E1 with alpha
{ my(xa, ye, mx, my1, sxy, sxx, syy); xa = vector(n, i, rows[i][1]); ye = vector(n, i, log(max(rows[i][3],1e-300)));
  mx = vecsum(xa)/n; my1 = vecsum(ye)/n; sxy = sum(i=1,n,(xa[i]-mx)*(ye[i]-my1)); sxx = sum(i=1,n,(xa[i]-mx)^2); syy = sum(i=1,n,(ye[i]-my1)^2);
  printf("regression ln E on alpha: slope=%.3f  corr=%.3f\n", sxy/sxx, sxy/sqrt(sxx*syy)); }
