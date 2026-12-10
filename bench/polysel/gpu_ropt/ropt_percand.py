#!/usr/bin/env python3
"""Per-candidate MurphyE across several polyselect_ropt outputs (keyed by input index);
prints only the candidates whose output E differs, then the sum of E per file.
usage: ropt_percand.py A.out B.out ..."""
import re,sys
def idx(p):
    d={}
    for blk in open(p).read().split('### root-optimized polynomial')[1:]:
        k=int(blk.split('###')[0]); m=re.search(r'MurphyE\([^)]*\)=([0-9.eE+-]+)',blk)
        d[k]=float(m.group(1))
    return d
fs=sys.argv[1:]; ds=[idx(f) for f in fs]
print('idx '+' '.join(f[:14].ljust(14) for f in fs))
for k in sorted(ds[0]):
    v=[d.get(k) for d in ds]
    if len(set(v))>1: print(k, ' '.join('%.4e'%x for x in v))
print('sumE', ' '.join('%.5e'%sum(d.values()) for d in ds))
