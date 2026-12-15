read("C_lib.gp");
setrand(5);
print("rho(2)=",rho(2.)," expect ",1-log(2)," rho(3)=",rho(3.)," expect 0.0486083; rho(5)=",rho(5.)," expect 3.54e-4");
\\ Monte Carlo check of Ep for ramified / non-monic examples
mc(f,p,n) = {my(s=0,c=0,d=poldegree(f)); while(c<n, my(a=random(2*10^9)-10^9, b=1+random(10^9)); if(gcd(a,b)<>1, next); c++; s+=valuation(b^d*subst(f,x,a/b), p)); s/c};
test(f,p) = printf("f=%s p=%d  exact E_p=%.5f  MC=%.5f\n", f, p, Ep_general(f,p), mc(f,p,300000));
test(x^3-7, 7); test(x^3-7,3); test(x^3-7,2);
test(x^4+2*x^2+9*x+3, 3);
test(6*x^3+5*x+1, 2); test(6*x^3+5*x+1, 3);
test(18*x^3+5*x^2+x+7, 3);
test((x-2)^2*(x+5)+7*x, 7);
\\ fast path vs general path agreement
f=x^5-3*x^3+x+11; forprime(p=2,40, if(pollead(f)%p && poldegree(gcd(Mod(f,p),Mod(deriv(f,x),p)))==0, my(e1=#polrootsmod(f,p)*p/(p^2-1), e2=Ep_general(f,p)); if(abs(e1-e2)>1e-9, print("MISMATCH p=",p," ",e1," ",e2))));
print("fast/general check done");
