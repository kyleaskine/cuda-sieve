import math, numpy as np, json
import e5_region_opt as E
P=json.load(open('poly.json')); s0=P['skew']; lnB=math.log(1e9); S=1e15
# 1. resolution test
for NT,NR in ((6000,700),(24000,1400)):
    E.SKEW[0]=s0
    th,lr,Dn,cum=E.build(s0,lnB,NT=NT,NR=NR)
    rad=E.opt_region(th,lr,Dn,S); A,I=E.region_yield(th,lr,cum,rad)
    Y=4*S*0+0
    # best rect
    best=0
    for k in np.linspace(-3,3,121):
        asp=math.exp(k); Yr=math.sqrt(S/(2*asp)); X=asp*Yr
        rr=np.minimum(X/np.maximum(np.abs(np.cos(th)),1e-12),Yr/np.maximum(np.sin(th),1e-12))
        a2,i2=E.region_yield(th,lr,cum,rr); best=max(best,i2/a2)
    print(f"NT={NT} NR={NR}: Yopt={I/A:.5e}  Yrect={best:.5e}  ratio={best/(I/A):.4f}")
# 2. shape of optimum: fraction of area in thin needle, rows
sq=math.sqrt(s0)
b=rad*np.sin(th)/sq; a=rad*np.cos(th)*sq
dth=th[1]-th[0]
print("opt region: max b = %.3e, max |a| = %.3e (rect-equivalent for S: a~%.2e, b~%.2e)"%(b.max(),np.abs(a).max(),math.sqrt(S*s0/2),math.sqrt(S/2/s0)))
# area fraction by radius quantile
r2=0.5*rad**2*dth; order=np.argsort(-rad); cs=np.cumsum(r2[order])/r2.sum()
for q in (0.01,0.05,0.2): 
    k=np.searchsorted(cs,q); print(f"  the {k+1} angular cells (of {len(th)}) with largest radius hold {q:.0%} of the area; their radius >= {rad[order][k]:.2e} (median radius {np.median(rad):.2e})")
# angular profile at some angles: direction (a/b) of the spikes: local maxima of rad
from scipy.signal import argrelmax
mx=argrelmax(rad,order=20)[0]
for j in mx[np.argsort(-rad[mx])][:6]:
    print(f"  spike at theta={th[j]:.5f} -> a/b = {a[j]/max(b[j],1e-9):.4e}, r*={rad[j]:.3e}, b*={b[j]:.2e}, a*={a[j]:.2e}")
print("real roots of f:", np.sort(np.roots([float(x) for x in P['f']][::-1]).real[np.abs(np.roots([float(x) for x in P['f']][::-1]).imag)<1e-6*np.abs(np.roots([float(x) for x in P['f']][::-1]))]))
