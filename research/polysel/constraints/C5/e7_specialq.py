#!/usr/bin/env python3
"""E7: special-q (union of lattice-restricted regions) vs one plain region at equal number of enumerated points, deg-5 example."""
import json, math, numpy as np
import e5_region_opt as E
from e2_practical_model import lrho_v
P=json.load(open('poly.json')); s0=P['skew']; af=P['alpha_f']; ag=P['alpha_g']; c=[float(x) for x in P['f']]; m=float(P['m'])
lnB=math.log(1e9); sq=math.sqrt(s0); d=5
rng=np.random.default_rng(1)
def Dq(x,y,q):
    """x,y skewed-plane coords of points; algebraic norm divided by q"""
    a=sq*x; b=y/sq
    F=sum(ci*a**i*b**(d-i) for i,ci in enumerate(c)); G=a-m*b
    lF=np.log(np.abs(F)+1e-300)-math.log(q)
    return np.exp(lrho_v((lF+af)/lnB)+lrho_v((np.log(np.abs(G)+1e-300)+ag)/lnB))
for Q,I in ((1e8,2**14),(1e8,2**12),(1e7,2**14),(1e9,2**14)):
    n=2_000_000
    qs=Q*(1+rng.random(20))      # sample q in [Q,2Q]
    Ys=[]
    for q in qs:
        # reduced lattice basis in skewed coordinates: nearly orthogonal, lengths ~ sqrt(q) (random angle 70..110deg, lengths product = q)
        th=math.radians(rng.uniform(70,110)); l1=math.sqrt(q)*rng.uniform(0.8,1.2); l2=q/(l1*math.sin(th))
        v1=np.array([l1,0.0]); v2=np.array([l2*math.cos(th),l2*math.sin(th)])
        cc=rng.uniform(-I,I,n); ee=rng.uniform(0,I,n)
        x=cc*v1[0]+ee*v2[0]; y=cc*v1[1]+ee*v2[1]
        ok=(y>0)
        Ys.append(Dq(x[ok],y[ok],q).mean())
    Yq=np.mean(Ys)
    nq=Q/math.log(1.5*Q)
    Wtot=nq*2*I*I
    # plain: best rect of area Wtot
    E.SKEW[0]=s0
    th,lr,Dn,cum=E.build(s0,lnB,NT=6000,NR=800,rmax=1e14)
    best=0
    for k in np.linspace(-3,3,61):
        asp=math.exp(k); Yr=math.sqrt(Wtot/(2*asp)); X=asp*Yr
        rr=np.minimum(X/np.maximum(np.abs(np.cos(th)),1e-12),Yr/np.maximum(np.sin(th),1e-12))
        a2,i2=E.region_yield(th,lr,cum,rr); best=max(best,i2/a2)
    rad=E.opt_region(th,lr,Dn,Wtot); a3,i3=E.region_yield(th,lr,cum,rad)
    print(f"Q={Q:.0e} I={I} #q={nq:.2e} Wtot={Wtot:.2e}: Y_specialq={Yq:.3e} (min/max over 20 q: {min(Ys):.2e}/{max(Ys):.2e})  Y_plain_rect={best:.3e}  Y_plain_opt={i3/a3:.3e}  -> specialq/plain_rect={Yq/best:.2f}  specialq/plain_opt={Yq/(i3/a3):.2f}",flush=True)
