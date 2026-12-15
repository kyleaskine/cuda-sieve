import sys, random, math, sympy
C=[34243, 37768, 11721, -18665, 107997]; M=107996
a,b,c,x=sympy.symbols('a b c x'); cs=sympy.symbols('c0:5')
f=sum(cs[i]*x**i for i in range(5))
F2=sympy.lambdify((a,b,*cs),sympy.resultant(f,a-b*x,x),'math')
F3=sympy.lambdify((a,b,c,*cs),sympy.resultant(f,a-b*x+c*x**2,x),'math')
primes=list(sympy.primerange(2,300))
random.seed(1)
def meas(t,H,Cm,n=30000):
    tot=0; totr=0; k=0
    for _ in range(n):
        A=random.randint(-H,H); Bv=random.randint(1,H) if t==2 else random.randint(-H,H); Cv=random.randint(1,Cm) if t==3 else 0
        if math.gcd(math.gcd(A,Bv),Cv)!=1: continue
        v=abs(F2(A,Bv,*C)) if t==2 else abs(F3(A,Bv,Cv,*C))
        r=abs(A-Bv*M+Cv*M*M)
        s=0.0; sr=0.0
        for p in primes:
            while v%p==0: v//=p; s+=math.log(p)
            while r%p==0: r//=p; sr+=math.log(p)
        tot+=s; totr+=sr; k+=1
    return tot/k, totr/k
base=sum(math.log(p)/(p-1) for p in primes)
print("random-integer expectation of ln(smooth part, p<300) =",base)
for t,H,Cm in [(2,1414,0),(3,100,100)]:
    print(t,H,Cm,"alg, rat mean ln(p<300 part):",meas(t,H,Cm))
