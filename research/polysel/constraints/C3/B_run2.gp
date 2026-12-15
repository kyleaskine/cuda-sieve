read("B_chain.gp");
setrand(777);
A = 450; Bd = 1500;
\\ --- reducible, "whole" case: N | f1(M) (f1 = base-m cubic), f2 spurious quadratic or linear
N = mkN(20); d=3; m = floor(N^(1/(d+1)))+1; while(poldegree(basem(N,d,m))<>d, m++);
f0 = basem(N,d,m);
chain(N, m, f0*(x^2+x+2), A, Bd, "V3a reducible: f = f0*(x^2+x+2), N | f0(M), spurious quadratic");
chain(N, m, f0*(x-5), A, Bd, "V3b reducible: f = f0*(x-5), spurious linear factor");

\\ --- reducible, "split" case: p | f1(M), q | f2(M), f1,f2 irreducible quadratics with small coefficients
mksplit(M) = {
  my(f1,f2,v1,v2,p,q);
  while(1,
    f1 = 0; until(poldegree(f1)==2 && polisirreducible(f1), f1 = sum(i=0,2,(random(13)-6)*x^i));
    f2 = 0; until(poldegree(f2)==2 && polisirreducible(f2), f2 = sum(i=0,2,(random(13)-6)*x^i));
    if(f1==f2, next);
    v1=abs(subst(f1,x,M)); v2=abs(subst(f2,x,M));
    my(F1,F2); F1=factor(v1); F2=factor(v2); p=F1[#F1~,1]; q=F2[#F2~,1];
    if(p>3000 && q>3000 && p<>q && v2%p && v1%q, return([f1,f2,p*q,p,q])));
}
{
for(t=1,3, my(M,r); M=1000+random(200); r=mksplit(M);
   printf("\nsplit-case instance: M=%d f1=%s f2=%s p=%d q=%d   gcd(f1(M),N)=%d\n", M, r[1], r[2], r[4], r[5], gcd(subst(r[1],x,M), r[3]));
   chain(r[3], M, r[1]*r[2], A, Bd, Str("V4 reducible split case #", t)));
}
