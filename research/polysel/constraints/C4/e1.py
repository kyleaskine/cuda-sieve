import sys, time
sys.path.insert(0,'.')
from lib import *

SMAX=[float('inf')]
def J(f, a, b, s):
    s = min(s, SMAX[0])
    g = [-a, b]
    return lognorm(f, s) + lognorm(g, s)

def bestJ(f, a, b):
    best = None
    for k in range(-80, 81):
        u = k*0.75
        v = J(f, a, b, math.exp(u))
        if best is None or v < best[0]: best = (v, math.exp(u))
    # refine
    u0 = math.log(best[1])
    lo, hi = u0-0.75, u0+0.75
    gr = (math.sqrt(5)-1)/2
    F = lambda u: J(f, a, b, math.exp(u))
    x1 = hi-gr*(hi-lo); x2 = lo+gr*(hi-lo); f1, f2 = F(x1), F(x2)
    for _ in range(40):
        if f1 < f2: hi, x2, f2 = x2, x1, f1; x1 = hi-gr*(hi-lo); f1 = F(x1)
        else: lo, x1, f1 = x1, x2, f2; x2 = lo+gr*(hi-lo); f2 = F(x2)
    u = (lo+hi)/2
    return F(u), math.exp(u)

def descent(f, a, b, rng, maxpass=400):
    d = len(f)-1
    ttot = 0
    cur, s = bestJ(f, a, b)
    maxbits = max(abs(x).bit_length() for x in f+[a])
    steps = [2**k for k in range(maxbits, -1, -1)]
    for ps in range(maxpass):
        improved = False
        moves = [('t', None)] + [('r', j) for j in range(d)]
        for kind, j in moves:
            for st in steps:
                for sg in (1, -1):
                    delta = sg*st
                    if kind == 't':
                        f2 = translate(f, delta); a2 = a - delta*b; b2 = b
                    else:
                        f2 = rotate(f, [-a, b], j, delta); a2, b2 = a, b
                    v = J(f2, a2, b2, s)
                    if v < cur - 1e-9:
                        f, a, cur = f2, a2, v
                        if kind == 't': ttot += delta
                        improved = True
        cur2, s2 = bestJ(f, a, b)
        if cur2 < cur: cur, s = cur2, s2
        if not improved: break
    return f, a, b, ttot, cur, s

def exactJ(a, b, N, d, s):
    fr = Fraction(s).limit_denominator(1000)
    P, Q = fr.numerator, fr.denominator
    rows = lattice_basis(a % N, b, N, d)
    g = [-a, b]
    mult = 1
    while True:
        out, Mi = svp_exact(rows, d, P, Q, mult=mult)
        best = None
        for ph, v in out:
            if v[d] == 0: continue          # need degree d
            val = lognorm(v, float(fr)) + lognorm(g, float(fr))
            if best is None or val < best[0]: best = (val, v)
        if best is not None: return best
        mult *= 4

if __name__ == '__main__':
    d = int(sys.argv[1]); digits = int(sys.argv[2]); seeds = int(sys.argv[3])
    bits_each = int(digits*3.3219/2)
    L = math.log(2)
    for sd in range(seeds):
        N, p, q = genN(bits_each, 1000*d+sd)
        m = iroot(N, d)
        f = []
        r = N
        for i in range(d):
            f.append(r % m); r //= m
        f.append(r)
        a, b = m, 1
        j0, s0 = bestJ(f, a, b)
        t0 = time.time()
        f1, a1, b1, tt, j1, s1 = descent(f, a, b, None)
        # exact at descent's final (a1,b1,s1)
        ex = exactJ(a1, b1, N, d, s1)
        # exact + local translation scan and skew scan
        bestex = ex
        bt = 0
        for k in list(range(0, 61)):
            for sg in (1, -1):
                t = sg*(2**k if k > 0 else 0)
                if k == 0 and sg == -1: continue
                a2 = a1 - t
                # re-optimise skew coarsely
                for ds in (-1.0, -0.5, 0.0, 0.5, 1.0):
                    e = exactJ(a2, b1, N, d, s1*math.exp(ds))
                    if e and e[0] < bestex[0]: bestex = e; bt = t
        print(f"d={d} digits={len(str(N))} seed={sd} | J_raw(log2)={j0/L:.2f} J_descent={j1/L:.2f} J_exact@desc_t={ex[0]/L:.2f} J_exact_scan={bestex[0]/L:.2f}  (N^{{1/(d+1)}} log2={math.log2(N)/(d+1):.2f}; 2*that={2*math.log2(N)/(d+1):.2f}) time={time.time()-t0:.0f}s", flush=True)
