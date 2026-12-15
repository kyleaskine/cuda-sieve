"""Do the rankings of candidate (f,g) pairs change when the objective counts (B,L,2LP)-semismooth values and/or
asymmetric bounds instead of B-smooth with one bound?  Synthetic pool at 150 digits, d=5 (assumptions printed)."""
import numpy as np
from scipy.stats import spearmanr, kendalltau
import dick
rng=np.random.default_rng(5)
D=150; d=5; lnN=D*np.log(10); LN=lnN
M=4000
sf=rng.uniform(-1,1,M)          # ln of ||f||_eff relative to N^(1/(d+1))  (size-opt quality), assumed spread
aF=rng.uniform(-8,-2,M)         # alpha_F, assumed
sg=rng.uniform(-1,3,M)          # ln||g|| relative to N^(1/(d+1))  (larger b1), assumed
aG=rng.uniform(-0.5,1.5,M)      # alpha_G, assumed
tn,tw=np.polynomial.legendre.leggauss(80); tn=(tn+1)/2; tw/=2
# semismooth tables (heuristic), k=1.5
ug=np.linspace(0,30,3001)
tab={}
def ss(k,nlp):
    key=(k,nlp)
    if key not in tab: tab[key]=dick.semismooth(ug,k,nlp,nv=60)
    return tab[key]
def semi(u,k,nlp):
    if nlp==0: return dick.rho(u)
    return np.interp(np.clip(u,0,30),ug,ss(k,nlp))
def Y(lnBF,lnBG,k,nlp,lnA=7.5*np.log(10)):
    out=np.zeros(M)
    for t,w in zip(tn,tw):
        lnr=lnA+0.5*np.log(t)
        uF=np.maximum((LN/(d+1)+sf+d*lnr+aF)/lnBF,0)
        uG=np.maximum((LN/(d+1)+sg+lnr+aG)/lnBG,0)
        out+=w*semi(uF,k,nlp)*semi(uG,k,nlp)
    return np.log(out)
L10=np.log(10)
models={
 "M0 rho, B_F=B_G=1e9":      Y(9*L10,9*L10,1.5,0),
 "M1 rho, B_F=1e9.2,B_G=1e8.8": Y(9.2*L10,8.8*L10,1.5,0),
 "M2 2LP(k=1.5), sym 1e9":   Y(9*L10,9*L10,1.5,2),
 "M3 2LP, asym 1e9.2/1e8.8": Y(9.2*L10,8.8*L10,1.5,2),
 "M4 rho, B_F=1e10,B_G=1e8": Y(10*L10,8*L10,1.5,0),
 "M5 1LP(k=1.5) sym 1e9":    Y(9*L10,9*L10,1.5,1),
}
names=list(models)
base=models[names[0]]
print("pool size",M,"; spreads: ln|f| U(-1,1), alpha_F U(-8,-2), ln|g| U(-1,3), alpha_G U(-.5,1.5) (ASSUMED)")
for n in names[1:]:
    top=lambda y: set(np.argsort(-y)[:40])
    print(f"{n:30s} spearman vs M0 = {spearmanr(base,models[n])[0]:.4f}  kendall={kendalltau(base,models[n])[0]:.4f}  top-40 overlap={len(top(base)&top(models[n]))}/40  yield(top1 of M0) loss under this model: {np.exp(models[n].max()-models[n][np.argmax(base)]):.3f}x")
