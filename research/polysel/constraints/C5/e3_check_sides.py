import sys, random, math, sympy
from e2_practical_model import lrho_v
D,dd,t,H,Cm,B=int(sys.argv[1]),int(sys.argv[2]),int(sys.argv[3]),int(sys.argv[4]),int(sys.argv[5]),int(sys.argv[6])
import re
src=open('e3_D%d_d%d.c'%(D,dd)).read()
C=[int(x) for x in re.search(r'C\[\d+\] = \{([^}]*)\}',src).group(1).replace('LL','').split(',')]
M=int(re.search(r'M = (\d+)LL',src).group(1))
a,b,c,x=sympy.symbols('a b c x'); cs=sympy.symbols('c0:%d'%(dd+1))
f=sum(cs[i]*x**i for i in range(dd+1))
F=sympy.lambdify((a,b,c,*cs),sympy.resultant(f,a-b*x+(c*x**2 if t==3 else 0),x),'math')
random.seed(3); n=30000; sa=sr=0.0; k=0
for _ in range(n):
    A=random.randint(-H,H); Bv=random.randint(1,H) if t==2 else random.randint(-H,H); Cv=random.randint(1,Cm) if t==3 else 0
    if math.gcd(math.gcd(A,Bv),Cv)!=1: continue
    al=abs(F(A,Bv,Cv,*C)); ra=abs(A-Bv*M+Cv*M*M)
    sa+=math.exp(float(lrho_v(math.log(al)/math.log(B)))); sr+=math.exp(float(lrho_v(math.log(ra)/math.log(B)))); k+=1
print("model mean rho: alg=%.4e rat=%.4e  -> expected counts per 1e6 coprime cands: alg=%.0f rat=%.0f"%(sa/k,sr/k,sa/k*1e6,sr/k*1e6))
