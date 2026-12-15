import sys, re, math, numpy as np
skew = 4517.199
rows = {}
for l in open(sys.argv[1] if len(sys.argv) > 1 else 'raw/specialq.tsv'):
    r = l.rstrip('\n').split('\t'); rows[(r[1], r[2])] = r
rows = list(rows.values())
def tup(s): return tuple(int(x) for x in re.findall(r'-?\d+', s))
def blk(r, o): return dict(fk=float(r[o]), rect=float(r[o + 1]), free=float(r[o + 2]), lev=float(r[o + 3]), p2=float(r[o + 9]), ell=float(r[o + 10]))
rec = []
for r in rows:
    q = int(r[1]); v1, v2 = tup(r[5]), tup(r[6])
    n = lambda w: w[0] ** 2 / skew + skew * w[1] ** 2
    ex = 0.5 * math.log2(max(n(v1), n(v2)) / min(n(v1), n(v2))) - max(0.0, math.log2(skew / q))
    A, B = blk(r, 7), blk(r, 18)
    rec.append(dict(ex=ex, fk=max(A['fk'], B['fk']), rect=max(A['rect'], B['rect']), free=max(A['free'], B['free']), lev=A['lev'],
                    p2=max(A['p2'], B['p2']), ell=max(A['ell'], B['ell'])))
def se(x): return x.std(ddof=1) / math.sqrt(len(x)) if len(x) > 1 else float('nan')
def show(name, sel):
    S = [d for d in rec if sel(d['ex'])]
    if len(S) < 2: return
    g = lambda k: np.array([d[k] / d['lev'] for d in S])
    print(f"{name:22s} n={len(S):2d} | FK/level {g('fk').mean():.3f}+-{se(g('fk')):.3f} | p2-rect/level {g('p2').mean():.3f}+-{se(g('p2')):.3f} | best rect/level {g('rect').mean():.3f}+-{se(g('rect')):.3f} (min {g('rect').min():.3f}) | free-centre rect/level {g('free').mean():.3f} | ellipse/level {g('ell').mean():.3f}+-{se(g('ell')):.3f}")
print(len(rec), 'distinct (q,root) lattices; ratios are yield at equal number of lattice points, model M2, CADO c110 polynomial')
show('all', lambda e: True)
show('excess <= 4 (kept)', lambda e: e <= 4)
for lo, hi in ((0, 1), (1, 2), (2, 3), (3, 4), (4, 9)):
    show(f'excess in [{lo},{hi})', lambda e, lo=lo, hi=hi: lo <= e < hi)
K = [d for d in rec if d['ex'] <= 4]
lv = np.array([d['lev'] / d['rect'] - 1 for d in K]); print(f"level-set gain over best-aspect rectangle (excess<=4): mean {100*lv.mean():.2f}% se {100*se(lv):.2f}% max {100*lv.max():.1f}%; pairs with gain >= 10%: {(lv >= 0.10).sum()} of {len(K)}")
lv2 = np.array([d['lev'] / d['fk'] - 1 for d in K]); print(f"level-set gain over the FK rectangle (excess<=4): mean {100*lv2.mean():.2f}% se {100*se(lv2):.2f}%; of which rectangle re-aspecting gives {100*np.mean([d['rect']/d['fk']-1 for d in K]):.2f}% and a centred ellipse {100*np.mean([d['ell']/d['fk']-1 for d in K]):.2f}%")
