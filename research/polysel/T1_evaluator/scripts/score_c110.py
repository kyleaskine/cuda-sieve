#!/usr/bin/env python3
"""Step 1 of 'analysis c110': score every root-optimised candidate (80 per composite) of T0's c110 table with the
pre-registered predictors (notes.md A0).  Resumable: one file raw/c110_scores/<id>.jsonl per composite.
usage: python3 -I score_c110.py [--tmax SECS]      (run under: bash -c 'ulimit -v 8388608; exec timeout 590 nice -n 19 python3 -I ...')
Predictor columns written per candidate: E_table, E_mine, P2, P3, P4, P5, P9a, P9b (+ info: alpha_mine, VarE ratios, k)."""
import argparse, json, math, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import eprime as ep

T1 = os.path.dirname(HERE)
SIZE = int(os.environ.get('T1_SIZE', '110'))
TABLE = os.path.join(T1, '..', 'T0_data', 'raw', 'c%d.jsonl' % SIZE)
OUT = os.path.join(T1, 'raw', 'c%d_scores' % SIZE)

# evaluator parameters = psel.eval_params(d); f = algebraic side 1 (alim, lpba, mfba), g = rational side 0 (rlim, lpbr, mfbr) of gpunfs.select_row(d)
CFG = {110: dict(area=2.0 ** 23 * 240000, area_real=2.0 ** 25 * 240000, bf=2.0 ** 27, bg=2.0 ** 26, f=(2000000, 27, 52), g=(1300000, 26, 50), q=290000.0),
       120: dict(area=2.0 ** 23 * 600000, area_real=2.0 ** 25 * 600000, bf=2.0 ** 28, bg=2.0 ** 27, f=(3400000, 28, 54), g=(2500000, 27, 52), q=650000.0),
       100: dict(area=2.0 ** 21 * 180000, area_real=2.0 ** 23 * 180000, bf=2.0 ** 26, bg=2.0 ** 25, f=(800000, 26, 51), g=(650000, 25, 48), q=270000.0)}[SIZE]
AREA, AREA_REAL, BF, BG = CFG['area'], CFG['area_real'], CFG['bf'], CFG['bg']
SMF = ep.smooth_lp(*CFG['f'])
SMG = ep.smooth_lp(*CFG['g'])
LNQ = math.log(CFG['q'])
SMF_Q = ep.SmoothFn(lambda x: SMF(x - LNQ), 'lp f shifted by -ln q')


def poly_of(r):
    p = r['ropt_poly']
    cs = [int(p['c%d' % i]) for i in range(6)]
    return ep.Poly(cs, p['Y0'], p['Y1'], float(r['skew_common']), int(r['N']))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tmax', type=float, default=500)
    a = ap.parse_args()
    t0 = time.time()
    os.makedirs(OUT, exist_ok=True)
    byid = {}
    for line in open(TABLE):
        r = json.loads(line)
        byid.setdefault(r['id'], []).append(r)
    for cid in sorted(byid):
        fn = os.path.join(OUT, cid + '.jsonl')
        if os.path.exists(fn + '.done'):
            continue
        if time.time() - t0 > a.tmax:
            break
        tc = time.time()
        with open(fn, 'w') as f:
            for r in byid[cid]:
                poly = poly_of(r)
                e_mine = ep.murphy_e(poly, BF, BG, AREA)
                v2, i2 = ep.eprime(poly, AREA, BF, BG, B=2000, cut=6.0, return_info=True)
                v3, i3 = ep.eprime(poly, AREA, BF, BG, B=2000, cut=10.0, law='exact', return_info=True)
                v4, i4 = ep.eprime(poly, AREA, BF, BG, B=10000, cut=6.0, fallback='gamma', return_info=True)
                v5, i5 = ep.eprime(poly, AREA, smooth_f=SMF, smooth_g=SMG, B=2000, cut=6.0, return_info=True)
                v9a = ep.eprime(poly, AREA_REAL, smooth_f=SMF, smooth_g=SMG, B=2000, cut=6.0)
                v9b = ep.eprime(poly, AREA, smooth_f=SMF_Q, smooth_g=SMG, B=2000, cut=6.0)
                f.write(json.dumps({
                    'id': cid, 'pool_index': r['pool_index'], 'E_table': r['E'], 'E_mine': e_mine,
                    'P2': v2, 'P3': v3, 'P4': v4, 'P5': v5, 'P9a': v9a, 'P9b': v9b,
                    'alpha_mine': i2['alpha_f'], 'ratio2': i2['ratio_var_over_mean'], 'law2': i2['law'],
                    'ratio4': i4['ratio_var_over_mean'], 'k4': i4['k'], 'law4': i4['law'], 'law5': i5['law'],
                    'mass2': i2.get('mass_in_cut'), 'mass3': i3.get('mass_in_cut'), 'E_plain_B2000': i2['E'],
                }) + '\n')
        open(fn + '.done', 'w').write('ok\n')
        print('%s done in %.1f s' % (cid, time.time() - tc), flush=True)


main()
