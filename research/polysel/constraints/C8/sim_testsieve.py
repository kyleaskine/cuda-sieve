"""C8 (c): value of test sieving the top-j candidates (best-arm identification, fixed budget).
Model: n=1e4 candidates, ln E = SX z (lognormal, SX=0.2188), true ln yield = kappa*ln E + eta, eta~N(0,s_eta^2) (kappa=0.83, s_eta=0.031 measured in fit_yield.py,
but those are cross-engine residuals, an upper bound on within-pool noise).  Test sieve of each of the top-j by E gives ln yield + N(0, s_m^2), s_m = 1/sqrt(R_test) (Poisson).
Pick the best measured.  gain = mean(ln yield of pick) - mean(ln yield of E-top).  Also the oracle (best true yield among the top j)."""
import numpy as np
rng=np.random.default_rng(9)
SX=0.2188; kappa=0.83; s_eta=0.031; n=10000; reps=4000
z=np.sort(rng.standard_normal((reps,n)),axis=1)[:,::-1][:,:200]
lnE=SX*z
for s_m in (0.0,0.01,0.02,0.04):
    row=[]
    for j in (1,2,3,5,10,20,50,100,200):
        eta=rng.normal(0,s_eta,(reps,j))
        ty=kappa*lnE[:,:j]+eta
        meas=ty+rng.normal(0,s_m,(reps,j))
        pick=ty[np.arange(reps),meas.argmax(1)]
        row.append('j=%d:%+.1f%%'%(j,100*(pick.mean()-(kappa*lnE[:,0]+eta[:,0]).mean())))
    print('s_m=%.2f (R_test=%s relations) gain in ln-yield vs taking the top-E: '%(s_m,'inf' if s_m==0 else int(1/s_m**2)),' '.join(row))
