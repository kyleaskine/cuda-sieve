import math, numpy as np, json
import e5_region_opt as E
from e2_practical_model import lrho_v
P=json.load(open('poly.json')); s0=P['skew']; af=P['alpha_f']; ag=P['alpha_g']; c=[float(x) for x in P['f']]; m=float(P['m'])
lnB=math.log(2e6); S=2e7
E.SKEW[0]=s0
th,lr,Dn,cum=E.build(s0,lnB,NT=12000,NR=900,rmin=1.0,rmax=1e10)
# best rectangle (continuous)
best=(0,)
for k in np.linspace(-3,3,121):
    asp=math.exp(k); Y=math.sqrt(S/(2*asp)); X=asp*Y
    rr=np.minimum(X/np.maximum(np.abs(np.cos(th)),1e-12),Y/np.maximum(np.sin(th),1e-12))
    a2,i2=E.region_yield(th,lr,cum,rr)
    if i2/a2>best[0]: best=(i2/a2,asp,X,Y)
print("continuous best rect: Y=%.4e aspect=%.3f X=%.3e Y=%.3e"%best)
_,asp,X,Y=best
sq=math.sqrt(s0); A=sq*X; Bm=Y/sq
print("integer rectangle |a|<=%.0f, 1<=b<=%.0f"%(A,Bm))
tot=0.0; cnt=0
for b in range(1,int(Bm)+1):
    a=np.arange(-int(A),int(A)+1,dtype=np.float64)
    F=sum(ci*a**i*float(b)**(5-i) for i,ci in enumerate(c))
    G=a-m*b
    u1=(np.log(np.abs(F)+1e-300)+af)/lnB; u2=(np.log(np.abs(G)+1e-300)+ag)/lnB
    tot+=np.exp(lrho_v(u1)+lrho_v(u2)).sum(); cnt+=len(a)
print("discrete: Y=%.4e (points %d, vs S=%.3e)"%(tot/cnt,cnt,S))
