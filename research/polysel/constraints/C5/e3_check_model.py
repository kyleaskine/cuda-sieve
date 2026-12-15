import sys, random, math, sympy, numpy as np
sys.argv=['x']
from e2_practical_model import lrho_v
C=[61165,-90700,-77850,209386]; M=209384
a,b,c,x=sympy.symbols('a b c x'); cs=sympy.symbols('c0:4')
f=sum(cs[i]*x**i for i in range(4))
F2=sympy.lambdify((a,b,*cs),sympy.resultant(f,a-b*x,x),'math')
F3=sympy.lambdify((a,b,c,*cs),sympy.resultant(f,a-b*x+c*x**2,x),'math')
random.seed(5)
def est(t,H,Cm,B,n=40000):
    s=0.0
    for _ in range(n):
        A=random.randint(-H,H); Bv=random.randint(1,H) if t==2 else random.randint(-H,H); Cv=random.randint(1,Cm) if t==3 else 0
        if t==2: al=F2(A,Bv,*C); ra=A-Bv*M
        else: al=F3(A,Bv,Cv,*C); ra=A-Bv*M+Cv*M*M
        al=abs(al); ra=abs(ra)
        if al==0 or ra==0: continue
        s+=math.exp(float(lrho_v(math.log(al)/math.log(B)))+float(lrho_v(math.log(ra)/math.log(B))))
    return s/n
for (t,H,Cm) in [(2,1000,0),(3,79,79),(3,200,12),(3,30,400)]:
    p=est(t,H,Cm,3000)
    W={2:2001000,3:None}[2] if t==2 else (2*H+1)**2*Cm
    print(t,H,Cm,"model p=%.3e  -> predicted full-smooth hits (coprime frac applied roughly) %.0f"%(p,p*W*0.6079 if t==2 else p*W*0.83))
