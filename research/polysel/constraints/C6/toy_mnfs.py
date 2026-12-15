# Toy end-to-end check: k number fields (monic cubics f_i with f_i(m_i)=N) + Z, relations -> GF(2) dependency -> square roots -> gcd.
# mode 'shared': all fields use the same m (Coppersmith/Elkenbracht-Huizing); 'distinct': each field has its own m_i (family of independent pairs).
import sys, random, math
from math import gcd, isqrt
import mpmath as mp
from sympy import primerange, isprime, factorint, legendre_symbol

def basem(N,m):
    # balanced base-m digits with leading digit 1 for N in [m^3*0.5.., ...]: N = m^3 + c2 m^2 + c1 m + c0
    r=N-m**3; c=[]
    for _ in range(3):
        c0=r%m
        if c0>m//2: c0-=m
        c.append(c0); r=(r-c0)//m
    # r should be 0 after 3 digits? digits: r= c0+ m*(c1+ m*c2) -> need exactly c2 from last
    c0,c1,c2=c
    if r!=0: return None
    return [c0,c1,c2,1]   # coefficients c0..c3
def fval(f,x): return sum(c*x**i for i,c in enumerate(f))
def fder(f): return [i*c for i,c in enumerate(f)][1:]
def make_fields(N,k,mode,rng):
    base=round(N**(1/3))
    fields=[]
    m=base
    tries=0
    while len(fields)<k and tries<100000:
        tries+=1
        if mode=='shared' and fields:
            # same m, different polynomial f_i = f_1 + (u x + v)(x - m)  (rotation), keeps f_i(m)=N
            f0=fields[0][1]; u=rng.randint(-3,3); v=rng.randint(-3,3)
            if u==0 and v==0: continue
            g=[-m*v, v-m*u, u]  # (u x+v)(x-m)= u x^2 + (v - u m) x - v m
            f=[f0[i]+(g[i] if i<3 else 0) for i in range(4)]
            if any(f==x[1] for x in fields): continue
            fields.append((m,f))
        else:
            mm=base-rng.randint(0,base//5) if fields or mode=='distinct' else base
            f=basem(N,mm)
            if f is None or any(mm==x[0] for x in fields): continue
            fields.append((mm,f))
    return fields
def disc3(f):
    c,b,a,_=f  # x^3+a x^2+b x+c
    return -4*a**3*c+a*a*b*b+18*a*b*c-4*b**3-27*c*c
STATS={'square':0,'nonsquare':0,'nontriv':0,'triv':0,'noroot':0,'stopfirst':True}
def run(N,k,mode,norat=False,B=200,Arange=(1500,400),seed=0,nchar=14,verbose=True):
    rng=random.Random(seed)
    fields=make_fields(N,k,mode,rng)
    primes=list(primerange(2,B))
    # per-field data
    FD=[]
    for (m,f) in fields:
        D=disc3(f)
        roots={}
        for p in primes:
            if D%p==0: roots[p]=None; continue
            rs=[r for r in range(p) if fval(f,r)%p==0]
            roots[p]=rs
        chars=[]
        q=B+1
        while len(chars)<nchar:
            q=next(iter(primerange(q+1,q+400)))
            rs=[r for r in range(q) if fval(f,r)%q==0]
            if rs: chars.append((q,rs[0]))
        FD.append(dict(m=m,f=f,roots=roots,chars=chars,D=D))
    # column layout
    col={}
    def addcol(key): col[key]=len(col)
    addcol('rsign')
    for p in primes: addcol(('r',p))
    for i,fd in enumerate(FD):
        addcol((i,'asign'))
        for p in primes:
            if fd['roots'][p]:
                for r in fd['roots'][p]: addcol((i,p,r))
        for j,_ in enumerate(fd['chars']): addcol((i,'chi',j))
    rels=[]
    def smooth_parity(n,primes_):
        n=abs(n); par={}
        for p in primes_:
            if n==1: break
            e=0
            while n%p==0: n//=p; e+=1
            if e: par[p]=e
        return par if n==1 else None
    A,Bm=Arange
    for b in range(1,Bm+1):
        for a in range(-A,A+1):
            if gcd(a,b)!=1: continue
            for i,fd in enumerate(FD):
                rv=a-b*fd['m']
                if rv==0: continue
                pr=smooth_parity(rv,primes) if not norat else {}
                if pr is None: continue
                F=fval(fd['f'],0) if False else (a**3+fd['f'][2]*a*a*b+fd['f'][1]*a*b*b+fd['f'][0]*b**3)
                if F==0: continue
                pa=smooth_parity(F,primes)
                if pa is None: continue
                bad=False; row=0
                # rational
                if rv<0: row^=1<<col['rsign']
                for p,e in pr.items():
                    if e&1: row^=1<<col[('r',p)]
                if F<0: row^=1<<col[(i,'asign')]
                for p,e in pa.items():
                    if fd['roots'][p] is None: bad=True;break
                    r=(a*pow(b,-1,p))%p if b%p else None
                    if r is None or r not in fd['roots'][p]: bad=True;break
                    if e&1: row^=1<<col[(i,p,r)]
                if bad: continue
                for j,(q,s) in enumerate(fd['chars']):
                    v=(a-b*s)%q
                    if v==0: bad=True;break
                    if legendre_symbol(v,q)==-1: row^=1<<col[(i,'chi',j)]
                if bad: continue
                rels.append((a,b,i,row))
    ncol=len(col)
    if verbose: print(f'N={N} k={k} mode={mode}: columns={ncol}, relations={len(rels)}')
    if len(rels)<ncol+5: return None
    # GF(2) nullspace (left): combine rows
    rows=[(r[3],1<<idx) for idx,r in enumerate(rels)]
    piv={}; deps=[]
    for v,tag in rows:
        while v:
            h=v.bit_length()-1
            if h in piv:
                pv,pt=piv[h]; v^=pv; tag^=pt
            else:
                piv[h]=(v,tag); break
        if v==0: deps.append(tag)
    if verbose: print('  dependencies:',len(deps))
    mp.mp.dps=int(1500)
    for dep in deps:
        S=[rels[i] for i in range(len(rels)) if dep>>i&1]
        # rational
        prod=1
        for (a,b,i,_) in S: prod*=(a-b*FD[i]['m'])
        assert prod>0
        Yrat=isqrt(prod)
        if Yrat*Yrat!=prod:
            STATS['nonsquare']+=1; continue
        STATS['square']+=1
        X=1; Y=Yrat; ok=True
        for i,fd in enumerate(FD):
            Si=[(a,b) for (a,b,ii,_) in S if ii==i]
            if not Si: continue
            f=fd['f']; fp=fder(f)
            # roots at high precision
            rts=mp.polyroots([mp.mpf(c) for c in reversed(f)],maxsteps=500,extraprec=3000)
            P=[mp.mpf(1)*mp.mpc(fval(fp,rt))**2 for rt in rts]
            for j,rt in enumerate(rts):
                pj=mp.mpc(fval(fp,rt))**2
                for (a,b) in Si: pj*=(a-b*rt)
                P[j]=pj
            sq=[mp.sqrt(p) for p in P]
            # identify conjugate pairs
            real=[j for j,rt in enumerate(rts) if abs(mp.im(rt))<mp.mpf(10)**-50]
            cplx=[j for j,rt in enumerate(rts) if j not in real and mp.im(rt)>0]
            found=None
            import itertools
            for signs in itertools.product([1,-1],repeat=len(real)+len(cplx)):
                s=[None]*3
                for t,j in enumerate(real): s[j]=sq[j]*signs[t]*(1 if abs(mp.im(sq[j]))<1e-50 else 1)
                for t,j in enumerate(cplx):
                    s[j]=sq[j]*signs[len(real)+t]
                    jc=[x for x in range(3) if x not in real and x!=j][0]
                    s[jc]=mp.conj(s[j])
                # real roots: P real; if P_j<0 no real sqrt -> skip
                if any(s[j] is None for j in range(3)): continue
                # interpolate beta(x)=sum s_j * prod_{l!=j}(x-r_l)/(r_j-r_l)
                coeffs=[mp.mpc(0)]*3
                for j in range(3):
                    others=[rts[l] for l in range(3) if l!=j]
                    den=mp.mpc(1)
                    for o in others: den*=(rts[j]-o)
                    # (x-o1)(x-o2)= x^2 -(o1+o2)x + o1 o2
                    pc=[others[0]*others[1],-(others[0]+others[1]),mp.mpc(1)]
                    for t in range(3): coeffs[t]+=s[j]*pc[t]/den
                ints=[]
                good=True
                for c in coeffs:
                    r=mp.nint(mp.re(c))
                    if abs(c-r)>mp.mpf(10)**-20: good=False;break
                    ints.append(int(r))
                if good: found=ints;break
            if found is None: ok=False;break
            # verify beta^2 == f'(a)^2 * prod (a-b x) mod f exactly (done implicitly by N check below)
            X=(X*fval(found,fd['m']))%N
            Y=(Y*fval(fp,fd['m']))%N
        if not ok: 
            STATS['noroot']+=1
            continue
        # beta(m)^2 == f'(m)^2 prod(a-bm) mod N so X^2==Y^2 should hold
        assert (X*X-Y*Y)%N==0,'congruence of squares failed'
        g=gcd(X-Y,N)
        if verbose: print('  dep size',len(S),' gcd(X-Y,N)=',g)
        if 1<g<N:
            STATS['nontriv']+=1
            if STATS['stopfirst']: return g
        else: STATS['triv']+=1
    return None
if __name__=='__main__':
    N=int(sys.argv[1]); k=int(sys.argv[2]); mode=sys.argv[3]
    g=run(N,k,mode,seed=int(sys.argv[4]) if len(sys.argv)>4 else 0)
    print('FACTOR',g, None if not g else (g,N//g))
