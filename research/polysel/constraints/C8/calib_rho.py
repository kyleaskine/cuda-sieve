"""Which rho (corr of size-score with final score) reproduces the measured gain from a 4x deeper root-opt pool?
Data (bench/polysel/data/pool.jsonl, msieve -npr on CADO size-opt pool, top-k by size score): c110 k15->60: +6.1%, c120 k20->80: +2.6%, c135 k48->192: 0.0%.
Model as in sim_pipeline.py (lognormal final score SX=0.2188, n raw candidates = 1x-window candidate counts 4473/5811/15538)."""
import numpy as np
rng=np.random.default_rng(5)
SX=0.2188
for rho in (0.4,0.6,0.7,0.8,0.9,0.95):
    out=[]
    for n,k in ((4473,15),(5811,20),(15538,48)):
        g=[]
        for _ in range(400):
            z=rng.standard_normal(n); s=rho*z+np.sqrt(1-rho**2)*rng.standard_normal(n)
            o=np.argsort(-s)
            g.append(np.exp(SX*(z[o[:4*k]].max()-z[o[:k]].max()))-1)
        out.append('%.1f%%'%(100*np.mean(g)))
    print('rho=%.2f  expected gain of 4x deeper pool at c110/c120/c135-like (n,k): %s'%(rho,' '.join(out)))
