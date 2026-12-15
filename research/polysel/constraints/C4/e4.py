# Line C: semi-special / structured large coefficients.  Explicit norm computations with exact skewed L2 norms.
import sys, math, random
sys.path.insert(0,'.')
from lib import *
import numpy as np
L2=math.log(2)
# Dickman rho by Euler stepping
def make_rho(umax=12, h=1e-3):
    n=int(umax/h); rho=np.ones(n+1); k1=int(1/h)
    for i in range(k1+1, n+1):
        u=i*h
        # u rho'(u) = -rho(u-1) ; trapezoid on integral form: rho(u)=rho(u-h) - h*rho(u-1-h/2..)/ (u-h/2)
        rho[i]=rho[i-1]-h*0.5*(rho[i-1-k1]+rho[i-k1])/(u-h/2)
    return lambda u: float(np.interp(u, np.arange(n+1)*h, rho)) if u<umax else 0.0
rho=make_rho()
def Jbits(f, g):
    """log2 of min_s ||F||_s*||G||_s  (normalised area-4 region), f,g coefficient lists (x^0..)"""
    best=None
    for k in range(-400,401):
        s=math.exp(k*0.1)
        v=lognorm(f,s)+lognorm(g,s)
        if best is None or v<best[0]: best=(v,s)
    return best[0]/L2, best[1]
def yield_ratio(Jbits_val, d, A_bits, B_bits):
    """relative yield rho(uF)rho(uG) with product norm = 2^{Jbits}*A^{d+1}; split evenly? use exact split not available -> assume balanced norms"""
    tot=Jbits_val+(d+1)*A_bits
    u=(tot/2)/B_bits
    return rho(u)**2
d=int(sys.argv[1]); digits=int(sys.argv[2]); Abits=int(sys.argv[3]); Bbits=int(sys.argv[4])
rng=random.Random(3)
N,p,q=genN(int(digits*3.3219/2),42)
m0=iroot(N,d+1)
# GNFS reference: base-m at N^{1/(d+1)}, descent not needed; use best exact (c<=30) from best_f scan
def exact_gnfs():
    best=None
    for ks in range(-6,7):
        s=math.exp(ks*0.5)
        fr=Fraction(s).limit_denominator(1000)
        ph,f,c=best_f(m0,1,N,d,fr.numerator,fr.denominator,cmax=30)
        v=0.5*math.log(ph)+lognorm([-m0,1],float(fr))
        if best is None or v<best[0]: best=(v,f,c)
    return best
bg=exact_gnfs()
J_gnfs=bg[0]/L2
print(f"N={len(str(N))} digits d={d}; GNFS (exact optimum for g=x-N^(1/(d+1)), c<={bg[2]}): log2 J = {J_gnfs:.2f}; 2*log2(N)/(d+1)={2*math.log2(N)/(d+1):.2f}")
print(f"  at A=2^{Abits}, B=2^{Bbits}: relative yield rho(u)^2 (balanced split) = {yield_ratio(J_gnfs,d,Abits,Bbits):.3e}")
print("special-form family: f has d+1 random coefficients of size ~C, g=x-m, f(m)=N*k (k=1): log2 J vs log10 C")
rows=[]
for e10 in (0,3,6,10,14,18,20,22,24,26,28,30):
    C=10**e10
    m=int(round((N/ max(C,1))**(1/d)))
    # random f with |coeff|<=C and f(m) = N exactly? take N = f(m): choose random f, m ~ (N/C)^(1/d): just use random f and m (norm computation only)
    f=[rng.randint(-C,C) for _ in range(d+1)]
    if f[d]==0: f[d]=1
    # rescale m so that f(m) ~ N (only affects G size slightly): use m as computed
    J,s=Jbits(f,[-m,1])
    rows.append((e10,J))
    print(f"  C=1e{e10:2d}: m=1e{math.log10(m):.1f}  log2 J={J:.2f}  (GNFS {J_gnfs:.2f}; gain {J_gnfs-J:+.2f} bits) rel.yield {yield_ratio(J,d,Abits,Bbits):.3e}")
# break-even C
es=[r[0] for r in rows]; Js=[r[1] for r in rows]
for i in range(len(rows)-1):
    if (Js[i]-J_gnfs)*(Js[i+1]-J_gnfs)<0:
        t=(J_gnfs-Js[i])/(Js[i+1]-Js[i]); print(f"  break-even log10 C* ~ {es[i]+t*(es[i+1]-es[i]):.1f} ; fraction of digits of N = {(es[i]+t*(es[i+1]-es[i]))/math.log10(N):.3f}; theory (d-1)/(d(d+1))={(d-1)/(d*(d+1)):.3f}")
# density of N <= X = 10^digits that admit f(m)=kN, deg d, ||f||<=C, m>=2, any f (d+1 free coefficients), k<=K
X=10.0**digits
print("density of integers N<=X representable as f(m)/k (||f||<=C, deg d, k<=K) ~ min(1, K * C^(d+1) * (X K/C)^(1/d) / (X K))  [counting estimate, log10]")
for e10 in (10,14,16,18,20,22,24,26):
    for K in (1,10**3,10**6):
        C=10.0**e10
        dens=K*(C**(d+1))*((X*K/C)**(1/d))/(X*K)
        print(f"  log10 C={e10}, K={K:>8}: log10 density={math.log10(dens):8.2f}")
