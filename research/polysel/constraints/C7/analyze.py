import sys, numpy as np
def load(fn):
    return np.loadtxt(fn, dtype=np.int64, ndmin=2)
def test(n,nf,ng,nfg,label):
    n=n.astype(float);nf=nf.astype(float);ng=ng.astype(float);nfg=nfg.astype(float)
    E=nf*ng/n
    V=nf*ng*(n-nf)*(n-ng)/(n*n*np.maximum(n-1,1))
    # unstratified
    N=n.sum();F=nf.sum();G=ng.sum();J=nfg.sum()
    unstr=J/(F*G/N)
    z=(J-E.sum())/np.sqrt(V.sum())
    print(f"{label:28s} N={int(N)} nF={int(F)} nG={int(G)} both={int(J)} | unstratified both/(nF*nG/N)={unstr:.3f} | stratified expected={E.sum():.1f} ratio={J/E.sum():.4f} +-{np.sqrt(V.sum())/E.sum():.4f} (1 sd) z={z:.2f}")
    return J/E.sum()
for fn in sys.argv[1:]:
    a=load(fn)
    print("==",fn,"strata:",len(a))
    test(a[:,2],a[:,3],a[:,4],a[:,5],"B-smooth both")
    test(a[:,2],a[:,6],a[:,7],a[:,8],"<=1LP(L=B^1.5) both")
    # by F-size band: split strata into 3 groups by binF
    for lo,hi in [(0,99)]:
        pass
