"""MODELLED: bias of the measured regret from timing noise. Treat the measured spu as truth, add log-normal noise sd s to every
candidate (one run each, as measured), and compute the regret of P1's pick against the min of the noisy values; compare with the noise-free regret."""
import sys, os, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import analysis_c110 as an
comps = an.load(False); ids = sorted(comps)
rng = np.random.default_rng(3)
for s in (0.0, 0.0015, 0.003, 0.005, 0.01, 0.02):
    out = []
    for c in ids:
        M = [x for x in comps[c] if x['spu']]
        sp = np.array([x['spu'] for x in M]); i1 = int(np.argmax([x['P1'] for x in M]))
        n = sp[None, :] * np.exp(rng.normal(0, s, (4000, len(sp))))
        out.append(100 * (n[:, i1] / n.min(axis=1)).mean() - 100)
    print('noise sd %.2f%%: modelled mean measured regret of the P1 pick %.2f%%' % (100 * s, np.mean(out)))
