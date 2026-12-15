import sys, numpy as np
def test(rows,label):
    a=np.array(rows,dtype=float)
    n,nf,ng,nfg=a[:,0],a[:,1],a[:,2],a[:,3]
    E=nf*ng/n; V=nf*ng*(n-nf)*(n-ng)/(n*n*np.maximum(n-1,1))
    N,F,G,J=n.sum(),nf.sum(),ng.sum(),nfg.sum()
    print(f"{label:34s} strata={len(a):3d} both={int(J)} expected={E.sum():.1f} ratio={J/E.sum():.4f} +-{np.sqrt(V.sum())/E.sum():.4f}  z={(J-E.sum())/np.sqrt(V.sum()):.1f}  unstratified={J/(F*G/N):.3f}")
for fn in sys.argv[1:]:
    S=[];S1=[];R=[]
    for ln in open(fn):
        t=ln.split()
        if t[0]=='S': S.append([int(x) for x in t[3:7]]); S1.append([int(t[3])]+[int(x) for x in t[7:10]])
        elif t[0]=='R': R.append([int(x) for x in t[3:7]])
    print("==",fn)
    test(S,"size strata (1/8 u), smooth")
    test(S1,"size strata, <=1LP both sides")
    if R: test(R,"rough-part strata (P0), smooth")
