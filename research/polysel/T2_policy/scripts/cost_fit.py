"""Cost model from T0's recorded walls (c110): stage-1+size-opt wall vs sum of work-unit WCT; ropt per candidate; yield wall."""
import sys, os, glob, re, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import t2lib
D = t2lib.load()
X, W, NF, NC = [], [], [], []
for d in D:
    fs = glob.glob(os.path.join(t2lib.T0, d['id'], 'stage1_files', '*'))
    wct = []
    for f in fs:
        for l in open(f):
            if l.startswith('# Stat: total phase took (WCT)'):
                wct.append(float(l.split()[-1].rstrip('s')))
    X.append(sum(wct)); W.append(d['comp']['wall_stage1_sopt']); NF.append(len(fs)); NC.append(d['N'])
X, W, NF, NC = map(np.array, (X, W, NF, NC))
A = np.c_[np.ones(len(X)), X / 4]
co, res, _, _ = np.linalg.lstsq(A, W, rcond=None)
r = W - A @ co
print('wall_stage1_sopt = c0 + m * sum(WU WCT)/4 : c0 = %.2f s, m = %.3f, resid sd %.2f s; wall mean %.2f sd %.2f; sumWCT mean %.1f sd %.1f; files mean %.1f' % (co[0], co[1], r.std(ddof=2), W.mean(), W.std(ddof=1), X.mean(), X.std(ddof=1), NF.mean()))
print('per-file wall share (sumWCT/4/files) = %.3f s' % (np.mean(X / 4 / NF)))
print('alt: wall = c0 + m*files: ', np.round(np.linalg.lstsq(np.c_[np.ones(len(NF)), NF], W, rcond=None)[0], 3), ' (little files variation)')
print('wall per candidate (all-in) mean %.2f ms; ropt wall per candidate (table 80) mean %.3f s sd %.3f; driver ropt wall mean %.2f' % (
    1e3 * np.mean(W / NC), np.mean([d['comp']['wall_ropt_table'] / 80 for d in D]), np.std([d['comp']['wall_ropt_table'] / 80 for d in D], ddof=1), np.mean([d['comp']['wall_driver_ropt'] for d in D])))
yw = [r['yields'][0]['wall_bench'] for d in D for r in d['rows'] if r['yields']]
print('yield wall_bench mean %.2f sd %.2f n=%d' % (np.mean(yw), np.std(yw), len(yw)))
