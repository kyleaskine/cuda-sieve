import sys,time; sys.path.insert(0,'.')
from e1 import *
d=4
N,p,q=genN(100,7)
m=iroot(N,d); f=[];r=N
for i in range(d): f.append(r%m); r//=m
f.append(r)
a,b=m,1
print("N digits",len(str(N)),"m",m, "f",[len(str(abs(x))) for x in f])
j0,s0=bestJ(f,a,b); print("raw",j0/math.log(2),s0)
t=time.time()
f1,a1,b1,tt,j1,s1=descent(f,a,b,None,maxpass=3)
print("desc",j1/math.log(2),s1,tt,len(str(abs(a1))),[len(str(abs(x))) for x in f1],time.time()-t)
print(f)
g=[-a,b]
for j in range(d):
    for dl in (1,-1,2**20,-2**20):
        f2=rotate(f,g,j,dl)
        print(j,dl,J(f2,a,b,s0)/math.log(2), J(f,a,b,s0)/math.log(2))
f2=translate(f,5); print(J(f2,a-5,1,s0)/math.log(2))
print(lognorm(f,s0)/math.log(2), lognorm(g,s0)/math.log(2))
