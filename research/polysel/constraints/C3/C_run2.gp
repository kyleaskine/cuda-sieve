\\ Part C2: alpha and root statistics by Galois group (quintic fields), intrinsic polynomials (small coefficients).
read("C_lib.gp");
setrand(2718);
P = 2000;

\\ aggregate: for each polynomial, alpha and the multiset of q_p (number of distinct projective roots mod p)
famstats(L, label) = {
  my(n, al, qs, tot, cnt, mu, sd, w);
  n = #L; al = vector(n); cnt = vector(8); tot = 0;
  for(i=1, n, al[i] = alphaF(L[i], P);
     forprime(p=7, P, my(q); q = qp(L[i], p); cnt[min(q,7)+1]++; tot++));
  mu = vecsum(al)/n; sd = if(n>1, sqrt(sum(i=1,n,(al[i]-mu)^2)/(n-1)), 0); w = vecsort(al);
  printf("%-28s fields=%3d  alpha: mean=%7.3f sd=%6.3f min=%7.3f max=%7.3f   freq of #roots mod p (p in 7..2000) = 0:%.3f 1:%.3f 2:%.3f 3:%.3f 4:%.3f 5:%.3f   mean q=%.3f\n",
     label, n, mu, sd, w[1], w[n], cnt[1]/tot, cnt[2]/tot, cnt[3]/tot, cnt[4]/tot, cnt[5]/tot, cnt[6]/tot, sum(k=0,7,k*cnt[k+1])/tot);
  [mu,sd,al];
}

\\ S5: random monic quintics with |coeff|<=7 and Galois group S5
LS = List();
{ while(#LS < 150, my(f); f = x^5 + sum(i=0,4,(random(15)-7)*x^i); if(!polisirreducible(f), next);
    if(polgalois(f)[1]==120, listput(LS, f))); }
rS = famstats(Vec(LS), "S5 (random, |a_i|<=7)");

\\ C5: conductors p = 1 mod 5 (prime) up to 1000, and 25
LC = List(); forprime(p=11, 1000, if(p%5==1, listput(LC, polsubcyclo(p,5)))); listput(LC, polsubcyclo(25,5));
rC = famstats(Vec(LC), "C5 (cyclic, prime conductor)");
{ my(a, pp); a=rC[3]; pp=List(); forprime(p=11,1000, if(p%5==1, listput(pp,p)));
  printf("  C5 alpha by conductor (first 12): "); for(i=1,12, printf("%d:%.2f ", pp[i], a[i])); print(); }

\\ D5
LD = nflist("D5", [20000, 600000]);
rD = famstats(LD, "D5 (dihedral)");
\\ F20: pure quintics x^5 - c
LF = List(); forstep(c=2,80,1, if(issquarefree(c), listput(LF, x^5 - c)));
rF = famstats(Vec(LF), "F20 (x^5 - c, c squarefree)");
\\ A5: trinomials x^5 + a x + b with A5 group
LA = List();
{ for(a=-60,60, for(b=-60,60, if(b==0, next); my(f); f = x^5 + a*x + b; if(polisirreducible(f) && issquare(5^5*b^4+4^4*a^5), if(polgalois(f)[1]==60, listput(LA, f))))); }
rA = famstats(Vec(LA), "A5 (trinomials, square disc)");
