# Translation slice: for the descent's final (f,g,s), minimise J over REAL t exactly (critical points of a degree-(2d+2) polynomial) and compare.
import sys, time
sys.path.insert(0,'.')
import e1
from e1c import *
import sympy as sp
d=int(sys.argv[1]); digits=int(sys.argv[2]); seeds=int(sys.argv[3]); ridx=int(sys.argv[4])
e1.SMAX[0]=float(2**44)
tt=sp.symbols('t')
def poly_phi_t(f, s):
    """phi_F(t) for f(x+t) with skew s (rational), as sympy Poly in t"""
    d=len(f)-1
    ft=[sum(f[i]*sp.binomial(i,j)*tt**(i-j) for i in range(j,d+1)) for j in range(d+1)]
    M=gram_int(d,s.numerator,s.denominator)   # proportional to M (true) times Lc*(PQ)^d -- constant factor irrelevant
    expr=sum(ft[i]*M[i][j]*ft[j] for i in range(d+1) for j in range(d+1))
    return sp.Poly(sp.expand(expr),tt)
def poly_phi_g(a,b,s):
    M=gram_int(1,s.numerator,s.denominator)
    g=[-a+tt*b, b]    # g(x+t) = b x + (b t - a)
    expr=sum(g[i]*M[i][j]*g[j] for i in range(2) for j in range(2))
    return sp.Poly(sp.expand(expr),tt)
for sd in range(seeds):
    N,p,q=genN(int(digits*3.3219/2),900*d+sd)
    m=iroot(N,ridx); f=[];r=N
    for i in range(d): f.append(r%m); r//=m
    f.append(r)
    a,b=m,1
    j0,s0=bestJ(f,a,b)
    t0=time.time()
    f1,a1,b1,tdesc,j1,s1=descent(f,a,b,None,maxpass=80)
    s1=min(s1,e1.SMAX[0])
    s=sp.Rational(Fraction(s1).limit_denominator(1000).numerator, Fraction(s1).limit_denominator(1000).denominator)
    PF=poly_phi_t(f1,s); PG=poly_phi_g(a1,b1,s)
    P=PF*PG
    dP=P.diff(tt)
    roots=[r for r in dP.nroots(n=60,maxsteps=2000) if abs(sp.im(r))<1e-20*max(1,abs(r))]
    cands=[sp.re(r) for r in roots]+[0]
    vals=[(float(sp.log(P.eval(c))/2)/L if P.eval(c)>0 else 1e9, c) for c in cands]
    vals.sort(key=lambda z:z[0])
    j_t0=float(sp.log(P.eval(0))/2)/L
    # integer translation at the real optimum: round and re-evaluate exactly
    bt=vals[0][1]; ti=int(sp.floor(bt+sp.Rational(1,2)))
    j_ti=float(sp.log(P.eval(ti))/2)/L
    print(f"d={d} {len(str(N))}dig seed={sd}: raw log2J(optimal s)={j0/L:.2f} descent={j1/L:.2f} | poly-in-t at fixed s: J(t=0)={j_t0:.2f}, #real critical pts={len(roots)}, global real-t min={vals[0][0]:.2f} at t={float(bt):.3e}, rounded integer t -> {j_ti:.2f}  (0.5*log2 scale, J incl. factor const) [{time.time()-t0:.0f}s]",flush=True)
