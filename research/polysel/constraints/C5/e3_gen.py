#!/usr/bin/env python3
"""Generate C source for E3 (brute-force count of doubly B-smooth pairs, t=2 vs t=3 at equal number of candidates).
usage: e3_gen.py D d seed  -> writes e3_D{D}_d{d}.c and prints N, p, q, f, m"""
import sys, random, sympy
D, d, seed = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
random.seed(seed)
def rp(k): return sympy.nextprime(random.randrange(10**(k-1), 10**k))
p, q = rp(D//2), rp(D - D//2)
N = p*q
def iroot(n, k):
    lo, hi = 0, 1 << (n.bit_length()//k + 2)
    while lo < hi:
        mid = (lo+hi+1)//2
        if mid**k <= n: lo = mid
        else: hi = mid-1
    return lo
m = iroot(N, d+1)
# signed base-m digits
c = []; n = N
for i in range(d):
    r = n % m
    if r > m//2: r -= m
    c.append(r); n = (n - r)//m
c.append(n)
assert sum(ci*m**i for i, ci in enumerate(c)) == N
print("N", N, "p", p, "q", q, "m", m, "f", c)
a, b, cc, x = sympy.symbols('a b c x')
cs = sympy.symbols('c0:%d' % (d+1))
f = sum(cs[i]*x**i for i in range(d+1))
F2 = sympy.expand(sympy.resultant(f, a - b*x, x))
F3 = sympy.expand(sympy.resultant(f, a - b*x + cc*x**2, x))
ccode = lambda e: sympy.ccode(e).replace('pow', 'ipow')
src = r'''
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <math.h>
typedef __int128 i128; typedef unsigned __int128 u128; typedef int64_t i64; typedef uint64_t u64;
static i64 C[%(d1)d] = {%(cvals)s};
static const i64 M = %(m)s;
static i64 gcd3(i64 a, i64 b, i64 c){ if(a<0)a=-a; if(b<0)b=-b; if(c<0)c=-c; while(b){i64 t=a%%b;a=b;b=t;} while(c){i64 t=a%%c;a=c;c=t;} return a; }
static u64 *P; static int NP;
static int smooth_cof(u128 v, u64 B, u64 L, int *cls){ /* returns 1 if v is B-smooth (cls=0) or B-smooth times one prime <=L (cls=1) */
  if(v==0) return 0;
  for(int i=0;i<NP;i++){ u64 p=P[i]; if(v < ((u128)1<<64)){ u64 w=(u64)v; while(w%%p==0) w/=p; v=w; } else { while(v%%p==0) v/=p; } if(v==1){*cls=0; return 1;} if(i==24){ u128 lim=1; for(int k=0;k<6;k++) lim*=B; if(v>lim) return 0; } }
  if(v<=L){*cls=1; return 1;} return 0; }
#define c0 C[0]
%(defs)s
int main(int argc,char**argv){
  int t=atoi(argv[1]); u64 B=strtoull(argv[2],0,10); long H=atol(argv[3]); long Cmax=atol(argv[4]); int coprime=atoi(argv[5]);
  u64 L = (argc>6)? strtoull(argv[6],0,10) : 30*B;
  P=malloc(sizeof(u64)*10000000); NP=0; { char*s=calloc(B+1,1); for(u64 i=2;i<=B;i++){ if(!s[i]){P[NP++]=i; for(u64 j=i*i;j<=B;j+=i) s[j]=1;} } }
  long cand=0, hits_full=0, hits_lp=0, copr=0, sA=0, sR=0;
  double slogA=0, slogR=0; 
  for(long cc=(t==3?1:0); cc<=(t==3?Cmax:0); cc++)
  for(long b=(t==2?1:-H); b<=H; b++)
  for(long a=-H;a<=H;a++){
    if(t==2 && b<=0) continue;
    if(t==3){ /* sign symmetry: c>0 already */ }
    cand++;
    if(coprime && gcd3(a,b,cc)!=1) continue;
    copr++;
    i128 A = (t==2)? ALG2(a,b) : ALG3(a,b,cc);
    if(A<0) A=-A;
    i128 R = (t==2)? ((i128)a - (i128)b*M) : ((i128)a - (i128)b*M + (i128)cc*M*M);
    if(R<0) R=-R;
    int c1,c2;
    int sa=smooth_cof((u128)A,B,L,&c1); int sr=smooth_cof((u128)R,B,L,&c2);
    if(sa&&c1==0) sA++; if(sr&&c2==0) sR++;
    if(!sa||!sr) continue;
    if(c1==0&&c2==0){ hits_full++; if(getenv("DUMP")) fprintf(stderr,"%%ld %%ld %%ld\n",a,b,cc); }
    if(c1+c2<=1) hits_lp++;
  }
  printf("[single-side full-smooth: alg=%%ld rat=%%ld of %%ld] ",sA,sR,copr); printf("t=%%d B=%%llu H=%%ld Cmax=%%ld coprime=%%d candidates=%%ld coprime_cands=%%ld full_smooth=%%ld smooth_or_1LP(<=%%llu)=%%ld\n",t,(unsigned long long)B,H,Cmax,coprime,cand,copr,hits_full,(unsigned long long)L,hits_lp);
  return 0; }
'''
def cexpr(expr, vs):
    P = sympy.Poly(expr, *vs, *cs)
    terms = []
    names = ['a', 'b', 'c'][:len(vs)] + ['C[%d]' % i for i in range(d+1)]
    for mon, coef in P.terms():
        fac = []
        for nm, e in zip(names, mon):
            fac += ['(i128)%s' % nm] * e
        terms.append('(%s)*(%s)' % (int(coef), '*'.join(fac) if fac else '1'))
    return ' + '.join(terms)
defs = "#define ALG2(a,b) (%s)\n#define ALG3(a,b,c) (%s)\n" % (cexpr(F2, (a, b)), cexpr(F3, (a, b, cc)))
out = src % dict(d1=d+1, cvals=','.join(str(v)+'LL' for v in c), m=str(m)+'LL', defs=defs)
out = out.replace('#define c0 C[0]\n', '')
open('e3_D%d_d%d.c' % (D, d), 'w').write(out)
