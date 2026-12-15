\\ usage: gp -q -s... with global vars D (digits), d (degree), B (bound), seed, outfile
\\ builds our own random composite N=p*q (p,q random primes of D/2 digits), base-m poly, writes instance file.
setrand(seed);
h=D\2;
p=nextprime(random(9*10^(h-1))+10^(h-1));
q=nextprime(random(9*10^(h-1))+10^(h-1));
N=p*q;
m=sqrtnint(N,d+1)+1+sh;     \\ shift param gives a different polynomial
c=digits(N,m);               \\ c[1] is the leading coefficient, c[d+1] the constant
f=sum(i=1,#c,c[i]*x^(#c-i));
if(poldegree(f)!=d,error("deg"));
if(subst(f,x,m)%N!=0,error("f(m)!=0 mod N"));
if(!polisirreducible(f),error("f reducible"));
write(outfile,N," ",p," ",q);
write(outfile,d," ",m," ",B);
write(outfile,concat(vector(d+1,i,Str(polcoeff(f,i-1)," "))));
forprime(pp=2,B, r=polrootsmod(f,pp); if(#r==0,next); write(outfile,pp," ",#r," ",concat(vector(#r,j,Str(lift(r[j])," ")))));
