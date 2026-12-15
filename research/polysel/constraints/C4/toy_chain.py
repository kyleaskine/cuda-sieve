# Toy end-to-end NFS (degree 2, imaginary or real quadratic order) for small N, with a NON-MONIC f (leading coeff c2 prime > B)
# taken from the exact lattice optimum with cofactor c = f(m)/N >= 1, and with the same f presented as k*f (k coprime to N, "Z[1/k]-presentation").
# chain: relations -> F_2 kernel -> algebraic sqrt -> X^2 = Y^2 mod N -> gcd.
import sys, math, random
sys.path.insert(0,'.')
from lib import *
import sympy
B=100
primes=list(sympy.primerange(2,B+1))
def factor_smooth(n):
    e={}
    for p in primes:
        while n%p==0: n//=p; e[p]=e.get(p,0)+1
    return e if n==1 else None
def legendre(a,p):
    a%=p
    if a==0: return 0
    return 1 if pow(a,(p-1)//2,p)==1 else -1
def run(N, f, m, label, seed=0):
    c2,c1,c0 = f[2],f[1],f[0]
    assert (c2*m*m+c1*m+c0)%N==0
    disc=c1*c1-4*c2*c0
    assert not sympy.ntheory.primetest.is_square(abs(disc)) 
    rng=random.Random(seed)
    # roots of f mod p
    roots={}
    for p in primes:
        if c2%p==0: continue
        rs=[r for r in range(p) if (c2*r*r+c1*r+c0)%p==0]
        roots[p]=rs
    # quadratic characters: primes q>B with a root s of beta-poly (monic) : chi_q(c2 a - b s) with s root of u^2+c1u+c2c0
    chars=[]
    for q in sympy.primerange(B+1,3000):
        if len(chars)>=14: break
        if c2%q==0: continue
        rs=[s for s in range(q) if (s*s+c1*s+c2*c0)%q==0]
        if rs: chars.append((q,rs[0]))
    cols={}
    def col(k):
        if k not in cols: cols[k]=len(cols)
        return cols[k]
    col('sign'); col('par')
    for p in primes: col(('r',p))
    for p,rs in roots.items():
        for r in rs: col(('a',p,r))
    for q,s in chars: col(('c',q))
    rels=[]
    for b in range(1,181):
        for a in range(-2200,2201):
            if math.gcd(a,b)!=1: continue
            R=a-b*m
            if R==0: continue
            er=factor_smooth(abs(R))
            if er is None: continue
            F=c2*a*a+c1*a*b+c0*b*b
            if F==0 or F%c2==0: continue
            ea=factor_smooth(abs(F))
            if ea is None: continue
            bad=False; vec=set()
            if R<0: vec.add(cols['sign'])
            vec.add(cols['par'])
            for p,e in er.items():
                if e%2: vec.add(cols[('r',p)])
            for p,e in ea.items():
                if p not in roots: bad=True;break      # p | c2 impossible (c2 prime > B) ; guard
                rs=roots[p]
                if len(rs)<2 and e%1==0 and len(rs)==1: bad=True;break  # ramified/double root: skip
                if len(rs)==0: bad=True;break
                # which root: a = r b mod p
                hit=[r for r in rs if (a-r*b)%p==0]
                if len(hit)!=1: bad=True;break
                if e%2: vec.add(cols[('a',p,hit[0])])
            if bad: continue
            for q,s in chars:
                if legendre(c2*a-b*s,q)==-1: vec.add(cols[('c',q)])   # also possibly 0 -> treat as +1
            rels.append(((a,b),vec))
    ncol=len(cols)
    # gaussian elimination over F2 on relation vectors (as python ints) with tracking of combinations
    rows=[]
    for i,(ab,vec) in enumerate(rels):
        v=0
        for c in vec: v|=1<<c
        rows.append([v,1<<i])
    piv={}
    kernel=[]
    for v,t in rows:
        while v:
            h=v.bit_length()-1
            if h in piv:
                v^=piv[h][0]; t^=piv[h][1]
            else:
                piv[h]=(v,t); break
        if v==0: kernel.append(t)
    print(f"[{label}] N={N} f={f} c2={c2} disc={disc} cols={ncol} relations={len(rels)} kernel vectors={len(kernel)}")
    tried=0
    for t in kernel:
        S=[rels[i][0] for i in range(len(rels)) if (t>>i)&1]
        if len(S)%2: continue
        # product in Z[beta], beta^2 = -c1 beta - c2c0, elements u - v beta with u=c2 a, v=b
        X,Yc=1,0   # X + Y beta
        Yrat=1; 
        for a,b in S:
            u,v=c2*a,-b   # u + v beta
            # (X+Y beta)(u+v beta) = Xu + (Xv+Yu) beta + Yv beta^2
            nX = X*u - Yc*v*c2*c0
            nY = X*v + Yc*u - Yc*v*c1
            X,Yc=nX,nY
            Yrat*= (a-b*m)
        tried+=1
        # rational side must be a square
        if Yrat<0: continue
        yr=math.isqrt(Yrat)
        if yr*yr!=Yrat: continue
        # algebraic sqrt: gamma=(P+n)/T, n=+-sqrt(Norm P), T=+-sqrt(Tr P + 2 n)
        TrP=2*X - c1*Yc            # Tr(X+Y beta) = 2X + Y*Tr(beta), Tr(beta) = -c1
        NP=X*X - c1*X*Yc + c2*c0*Yc*Yc   # N(X+Y beta)
        # N(X+Y beta) = X^2 + X Y Tr(beta) + Y^2 N(beta) = X^2 - c1 X Y + c2 c0 Y^2
        if NP<0: continue
        n0=math.isqrt(NP)
        if n0*n0!=NP: continue
        done=False
        for n in (n0,-n0):
            T2=TrP+2*n
            if T2<0: continue
            T=math.isqrt(T2)
            if T*T!=T2 or T==0: continue
            # gamma = (P+n)/T
            gx,gy=X+n,Yc
            if gx%T or gy%T: continue
            gx//=T; gy//=T
            # check gamma^2==P
            sx=gx*gx - gy*gy*c2*c0; sy=2*gx*gy - c1*gy*gy
            if (sx,sy)!=(X,Yc): continue
            # hom beta -> c2*m mod N
            phi=(gx+gy*c2*m)%N
            Y=pow(c2,len(S)//2,N)*yr%N
            for s_ in (1,-1):
                g_=math.gcd((phi - s_*Y)%N,N)
                if 1<g_<N:
                    print(f"[{label}] FACTOR {g_} x {N//g_}  (|S|={len(S)}, dependency #{tried})"); return g_
        # else try next
    print(f"[{label}] no factor from {tried} dependencies")
    return None
if __name__=='__main__':
    rng=random.Random(2)
    ok=0
    for trial in range(5):
        p=sympy.randprime(10**4,2*10**4); q=sympy.randprime(10**4,2*10**4)
        N=p*q; m0=iroot(N,3)
        # exact best quadratic for g=x-m0 with cofactor cmax: choose the best c with c2 prime > B; scan several m
        best=None
        for dm in range(0,60):
            m=m0+dm
            for P,Q in ((1,1),):
                for c in range(2,40):
                    r=best_f(m,1,N,2,1,1,cmax=c,cmin=c)
                    if r is None: break
                    ph,f,cc=r
                    if cc>=2 and f[2]>B and sympy.isprime(abs(f[2])) and f[2]>0:
                        best=(ph,f,m,cc); break
            if best: break
        if not best: print("no f"); continue
        ph,f,m,cc=best
        print(f"trial {trial}: N={N}={p}*{q}, m={m}, f={f}, cofactor c={cc}")
        g1=run(N,f,m,"f (cofactor c=%d)"%cc,seed=trial)
        # same f presented with denominators: f' = f/k over Z[1/k] -> cleared f*k  (k=7, coprime to N): chain with 7*f
        k=7
        fk=[k*x for x in f]
        # c2 for fk is 7*c2 (not prime): use as-is only through run() requires c2 prime>B -> instead run original f with k*(relations) : equality of relation sets
        ok+= 1 if g1 else 0
    print("successes",ok)
