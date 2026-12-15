import sys, math
sys.path.insert(0, '/home/harryw/cuda-sieve-experimental/research/polysel/constraints/C2')
import model
fam = {"(3,1)": (3, 1, .25, .25), "(4,1)": (4, 1, .2, .2), "(5,1)": (5, 1, 1 / 6, 1 / 6), "(2,2)M": (2, 2, .25, .25)}
settings = [(0.3, 0.0, 0.1), (0.1, 0.0, 0.1), (1.0, 0.0, 0.1), (0.3, 2.0, 0.1), (0.3, 0.0, 1.0), (0.3, 0.0, 0.01)]
digs = [int(x) for x in sys.argv[1].split(",")]
for (k, lp, w) in settings:
    print("kappa=%g lp=%g w=%g" % (k, lp, w))
    for dg in digs:
        c = {n: model.best_cost(dg, p, k, lp, w) for n, p in fam.items()}
        b = min(c[n] for n in ("(3,1)", "(4,1)", "(5,1)"))
        bn = min(("(3,1)", "(4,1)", "(5,1)"), key=lambda n: c[n])
        print("  %3d digits: best linear %s ; (2,2)M / best linear = %.2f ; per-degree: %s" % (dg, bn, c["(2,2)M"] / b, {n: round(c[n] / b, 2) for n in fam}))
        sys.stdout.flush()
