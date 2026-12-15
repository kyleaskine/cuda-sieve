"""T2 helpers: load the c110 table and pools. Run with python3 -I (this file is imported by path)."""
import json, os
import numpy as np

T0 = '/home/harryw/cuda-sieve-experimental/research/polysel/T0_data/raw'
OUT = '/home/harryw/cuda-sieve-experimental/research/polysel/T2_policy'
SIEVE_S0 = 10.4e-6 * 10.0e6 * 1.05      # SIEVE_US_PER_REL[110] x target x 1.05 oversieve = 109.2 s
JOB = 284.7727272727273                  # gpunfs.expected_total_seconds(110)
N_Q = 7751                               # special-q per 100000-q yield band (bench.out "band of 7751 pairs")


def load(digits=110):
    rows = [json.loads(l) for l in open(os.path.join(T0, 'c%d.jsonl' % digits))]
    comps = {c['composite']: c for c in json.load(open(os.path.join(T0, 'c%d_composites.json' % digits)))}
    ids = sorted(comps)
    pools = {}
    for cid in ids:
        pl = [json.loads(l) for l in open(os.path.join(T0, cid, 'pool.jsonl'))]
        pools[cid] = pl
    out = []
    for cid in ids:
        r = [x for x in rows if x['id'] == cid]
        r.sort(key=lambda x: x['pool_index'])
        pl = pools[cid]
        N = len(pl)
        assert N == comps[cid]['pool_size']
        s_all = np.array([p['exp_E'] for p in pl])          # sorted by size_rank (ascending exp_E)
        ad_all = np.array([int(p['file'].split('.')[-1].split('-')[0]) for p in pl])   # work-unit file start (2 ads per file)
        idx = np.array([x['pool_index'] for x in r])
        d = dict(id=cid, N=N, comp=comps[cid], s_all=s_all, ad_all=ad_all, idx=idx,
                 s=np.array([x['size_exp_E'] for x in r]),
                 lnE=np.log(np.array([x['E'] for x in r])),
                 rE=np.array([np.nan if x['ropt_exp_E'] is None else x['ropt_exp_E'] for x in r], float),
                 kind=np.array([x['sample_kind'] for x in r]),
                 ykind=np.array([x['yield_kind'] or '' for x in r]),
                 lsec=np.array([np.log(x['yield_sec_per_urel']) if x['yield_sec_per_urel'] else np.nan for x in r]),
                 in_drv=np.array([x['in_driver_ropt_set'] for x in r]),
                 rows=r)
        assert (np.abs(d['s'] - s_all[idx]) < 1e-9).all()
        out.append(d)
    return out
