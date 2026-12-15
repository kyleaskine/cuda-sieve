\\ Line A: reducible f.  Run: gp -q A_reducible.gp
default(parisize, 200000000);
setrand(12345);

\\ ---- A1: dichotomy and split frequency -------------------------------------
\\ For N = p*q, f = f1*f2 (f1,f2 irreducible, random small coefficients), every m with f(m)=0 mod N:
\\ classify by (g1 = gcd(f1(m),N), g2 = gcd(f2(m),N)).
\\ split: some g_i is a proper divisor -> factor of N for free.
\\ whole: N | f1(m) or N | f2(m) (no proper divisor) -> that irreducible factor alone is a valid polynomial.
\\ (anything else would falsify the dichotomy: we count it as "violation")
randirr(deg,H) = {my(f); until(polisirreducible(f), f = sum(i=0,deg, (random(2*H+1)-H)*x^i); if(poldegree(f)<>deg, f=0)); f};
rootsN(f,p,q) = {my(rp=polrootsmod(f,p), rq=polrootsmod(f,q)); my(L=List()); for(i=1,#rp, for(j=1,#rq, listput(L, chinese(Mod(lift(rp[i]),p), Mod(lift(rq[j]),q))))); L};
A1(d1,d2,trials,pbits,H) = {
  my(split=0, whole1=0, whole2=0, viol=0, tot=0, noroot=0, cnt_both=0);
  for(t=1,trials,
    my(p=nextprime(random(2^pbits)+2^(pbits-1)), q=nextprime(random(2^pbits)+2^(pbits-1)));
    if(p==q, next);
    my(N=p*q, f1=randirr(d1,H), f2=randirr(d2,H), f=f1*f2);
    my(L=rootsN(f,p,q));
    if(#L==0, noroot++; next);
    for(k=1,#L,
      my(m=lift(L[k]), v1=subst(f1,x,m), v2=subst(f2,x,m));
      my(g1=gcd(v1,N), g2=gcd(v2,N));
      tot++;
      if((g1>1 && g1<N) || (g2>1 && g2<N), split++,
        if(g1==N && g2==N, cnt_both++; whole1++,
          if(g1==N, whole1++, if(g2==N, whole2++, viol++)))));
  );
  printf("deg pattern (%d,%d) pbits=%d H=%d : (f,m) pairs=%d  split=%d (%.3f)  whole1(f1|N)=%d whole2(f2|N)=%d both=%d  VIOLATIONS=%d  (polys with no root mod N: %d)\n",
    d1,d2,pbits,H,tot,split,split/tot,whole1,whole2,cnt_both,viol,noroot);
}
print("== A1 dichotomy / split frequency ==");
A1(1,3,3000,14,20);
A1(2,2,3000,14,20);
A1(1,4,3000,14,20);
A1(2,3,3000,14,20);
A1(3,3,2000,14,20);

\\ ---- A2: density of reducible polynomials in a coefficient box -------------
print("== A2 fraction of reducible polynomials, |a_i|<=H ==");
dens(d,H,n) = {my(r=0,c=0); for(i=1,n, my(f=sum(j=0,d,(random(2*H+1)-H)*x^j)); if(poldegree(f)<>d,next); c++; if(!polisirreducible(f), r++)); [r,c,r/c]};
Dl=[3,4,5,6]; Hl=[2,5,10,30,100,1000,100000];
for(i=1,#Dl, for(j=1,#Hl, my(dd=Dl[i], hh=Hl[j], n=if(hh<=100,40000,20000), v=dens(dd,hh,n));
   printf("d=%d H=%6d  reducible %d / %d = %.5f   H*frac=%.3f\n",dd,hh,v[1],v[2],v[3],hh*v[3])));

\\ ---- A3: special cases ---------------------------------------------------------
print("== A3 explicit examples ==");
N=8051; m=90; f=x^2-49; print("8051 = f(90), f=(x-7)(x+7): gcd(f1(m),N) = ", gcd(m-7,N), " , ", N/gcd(m-7,N));
\\ Sophie Germain / Aurifeuillian: 4 y^4 + 1 = (2y^2+2y+1)(2y^2-2y+1),  N = 2^(4k+2)+1 = f(2^k) with f = 4x^4+1
foreach([2,3,4,5,6],k, my(Nk=2^(4*k+2)+1, mm=2^k, f1=2*mm^2+2*mm+1, f2=2*mm^2-2*mm+1); printf("k=%d N=2^%d+1 : f(m)=N? %d, gcd(2m^2+2m+1,N)=%d (cofactor %d)\n",k,4*k+2,subst(4*x^4+1,x,mm)==Nk, gcd(f1,Nk), Nk/gcd(f1,Nk)));

\\ ---- A4: what does a spurious cofactor cost? --------------------------------
\\ f = f1*f2, only f1(m)=0 mod N usable (f2 spurious).  Count (a,b) coprime, |a|<=A, 1<=b<=A, with F smooth vs F1 smooth.
print("== A4 yield loss from a spurious cofactor ==");
smooth(n,B) = {n=abs(n); if(n==0,return(0)); my(fa=factor(n,B)); my(r=fa[#fa~,1]); (r<=B)};   \\ factor(n,B) leaves cofactor with no prime <=B
A4(d1,d2,A,B) = {
  my(f1=randirr(d1,60), f2=randirr(d2,60), f=f1*f2, c1=0,c2=0,tot=0);
  for(b=1,A, for(a=-A,A, if(gcd(a,b)<>1,next); tot++;
     my(F1=b^d1*subst(f1,x,a/b), F2=b^d2*subst(f2,x,a/b));
     my(s1=smooth(F1,B)); c1+=s1; if(s1 && smooth(F2,B), c2++)));
  printf("deg(%d,%d) A=%d B=%d: pairs=%d  smooth(F1)=%d (%.5f)  smooth(F1*F2)=%d (%.5f)  ratio=%.1fx\n",d1,d2,A,B,tot,c1,c1/tot,c2,c2/tot,if(c2,c1/c2,-1));
}
A4(3,3,300,2000);
A4(2,4,300,2000);
A4(3,2,300,2000);
