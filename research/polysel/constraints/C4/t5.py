import sys,time,itertools; sys.path.insert(0,'.')
from lib import *
d=4
N,p,q=genN(100,3)
m=iroot(N,d+1); a,b=m,1
for P,Q in ((1,1),(3,1),(1,3),(8,1),(2,5)):
    ph,f,c=best_f(a,b,N,d,P,Q)
    Mi=gram_int(d,P,Q); Lc=Mi[0][0]*(2*d+1)//4
    # brute force: add small combos of g x^i
    best=phi(f,Mi); bestf=f
    for co in itertools.product(range(-3,4),repeat=d):
        h=list(f)
        for i,cc in enumerate(co):
            h[i]+=-a*cc; h[i+1]+=b*cc
        if h[d]==0: continue
        v=phi(h,Mi)
        if v<best: best=v; bestf=h
    print(P,Q,"c",c,"log2||F||",0.5*math.log2(ph),"bruteforce improved?", best<phi(f,Mi), "f_d",f[d])
