"""C8 (a): optimal search/sieve allocation, extreme-value model, Monte Carlo check.

Model (all assumptions explicit):
  * the search produces n i.i.d. candidates (after all pipeline stages) with final score X (a stand-in for Murphy E);
    the best one M_n = max X_i is used for sieving.  M_n is sampled EXACTLY: M_n = Q(1 - q), q = 1 - U**(1/n)
    with the same U for every n (common random numbers => smooth cost curve).
  * search cost t = c*n (linear in n).  Sieve cost S(M) = S_ref * (M/M_ref)**(-gamma).
  * total C(n) = c*n + E[S(M_n)].  Optimal search fraction f = c n*/E[S] = -dlnE[S]/dlnn  (exact calculus).
    Closed form claim: f* = gamma * eps  where eps = dlnE[M_n]/dlnn  (up to Jensen).
  * Families are calibrated so that the relative sd of the best of n_w candidates (one 'window') is SIGMA_W,
    which is the quantity the user's c100..c135 windows measured (pooled 0.067, see fit_windows in notes.md).
Run: bash -c 'ulimit -v 8388608; exec timeout 600 nice -n 19 python3 sim_alloc.py'
"""
import numpy as np
from scipy.special import ndtri
from scipy.optimize import brentq

rng = np.random.default_rng(12345)
NU = 6000
LNU = np.log(rng.random(NU))
SIGMA_W = 0.067
NW = 1e4


def qtail(n):
    """q = 1 - U**(1/n), computed stably, for every common random number."""
    return -np.expm1(LNU / n)


def make_family(name, par):
    if name == "lognormal":      # X = exp(s Z); Gumbel domain, slowly varying
        return lambda q: np.exp(-par * ndtri(q))
    if name == "exp-tail":       # X = mu + beta*Exp ; par = beta/mu ; mu=1
        return lambda q: 1.0 - par * np.log(q)
    if name == "pareto":         # X = Pareto(alpha) ; par = 1/alpha
        return lambda q: q ** (-par)
    if name == "bounded-k1":     # X = 1 - w*V, V uniform (density flat at xmax) ; par = w
        return lambda q: 1.0 - par * q
    if name == "bounded-k2":     # V has cdf v^2 (density vanishing at xmax)
        return lambda q: 1.0 - par * np.sqrt(q)
    raise ValueError(name)


def rel_sd(name, par, n=NW):
    Q = make_family(name, par)
    M = Q(qtail(n))
    return M.std() / M.mean()


def calibrate(name):
    lo, hi = {"lognormal": (1e-4, 3.0), "exp-tail": (1e-5, 1.0), "pareto": (1e-4, 0.45),
              "bounded-k1": (1e-3, 0.95 * NW), "bounded-k2": (1e-3, 0.9 * NW ** 0.5)}[name]
    return brentq(lambda p: rel_sd(name, p) - SIGMA_W, lo, hi, xtol=1e-12)


def eps_M(Q, n, h=0.05):
    a = Q(qtail(n * np.exp(-h))).mean()
    b = Q(qtail(n * np.exp(h))).mean()
    return (np.log(b) - np.log(a)) / (2 * h)


def optimise(Q, gamma, c_over_Sref, Mref, grid=np.exp(np.linspace(np.log(NW / 30), np.log(NW * 3000), 500))):
    best = None
    for n in grid:
        M = Q(qtail(n))
        if (M <= 0).any():
            continue
        S = ((M / Mref) ** (-gamma)).mean()           # in units of S_ref
        C = c_over_Sref * n + S
        if best is None or C < best[0]:
            best = (C, n, S)
    return best


if __name__ == "__main__":
    fams = ["lognormal", "exp-tail", "pareto", "bounded-k1", "bounded-k2"]
    print("calibration: relative sd of the best of n_w=%g candidates = %.3f" % (NW, SIGMA_W))
    pars = {f: calibrate(f) for f in fams}
    for f in fams:
        Q = make_family(f, pars[f])
        e = eps_M(Q, NW)
        g3 = Q(qtail(3 * NW)).mean() / Q(qtail(NW)).mean() - 1
        g10 = Q(qtail(10 * NW)).mean() / Q(qtail(NW)).mean() - 1
        print("%-11s par=%.5g eps(n_w)=%.4f gain/3x=%.2f%% /10x=%.2f%% | eps at 10 n_w=%.4f 100 n_w=%.4f 0.3 n_w=%.4f"
              % (f, pars[f], e, 100 * g3, 100 * g10, eps_M(Q, 10 * NW), eps_M(Q, 100 * NW), eps_M(Q, 0.3 * NW)))
    print()
    print("Baseline: c is set so that the optimum is exactly n*=n_w (today's budget is optimal).  Then search gets k times faster")
    print("(c -> c/k; k<1 = sieve faster).  n*/nw, f* = c n*/E[S] (MC), gamma*eps(n*) (formula), and C = total cost / baseline total cost")
    for gamma in (0.77, 1.0, 1.3):
        for f in fams:
            Q = make_family(f, pars[f])
            Mref = Q(qtail(NW)).mean()
            h = 0.02
            Sa = ((Q(qtail(NW * np.exp(-h))) / Mref) ** (-gamma)).mean(); Sb = ((Q(qtail(NW * np.exp(h))) / Mref) ** (-gamma)).mean()
            S0 = ((Q(qtail(NW)) / Mref) ** (-gamma)).mean()
            c0 = -(Sb - Sa) / (NW * (np.exp(h) - np.exp(-h)))   # dE[S]/dn = -c at the optimum n_w
            C0 = c0 * NW + S0
            print("gamma=%.2f %-11s baseline f*=%.4f  (gamma*eps=%.4f)" % (gamma, f, c0 * NW / S0, gamma * eps_M(Q, NW)))
            for k in (1 / 100, 1 / 10, 1, 3, 10, 30, 100, 1000):
                C, n, S = optimise(Q, gamma, c0 / k, Mref)
                print("      k=%-6g n*/nw=%-8.3g f*=%.4f gam*eps(n*)=%.4f  C/C0=%.3f   Smin/S0=%.3f" % (k, n / NW, (c0 / k) * n / S, gamma * eps_M(Q, n), C / C0, S / S0))
    print()
    print("Flatness (gamma=1, exp-tail and pareto and bounded-k2): total cost relative to optimum when n = x * n*, c set so n*=n_w")
    for f in ("exp-tail", "pareto", "bounded-k2"):
        Q = make_family(f, pars[f]); Mref = Q(qtail(NW)).mean(); gamma = 1.0
        h = 0.02
        Sa = ((Q(qtail(NW * np.exp(-h))) / Mref) ** (-gamma)).mean(); Sb = ((Q(qtail(NW * np.exp(h))) / Mref) ** (-gamma)).mean()
        c0 = -(Sb - Sa) / (NW * (np.exp(h) - np.exp(-h)))
        def Cn(x):
            n = NW * x
            return c0 * n + ((Q(qtail(n)) / Mref) ** (-gamma)).mean(), c0 * n / ((Q(qtail(n)) / Mref) ** (-gamma)).mean()
        Copt = Cn(1.0)[0]
        print(f, " ".join("x=%.3g: +%.1f%% (f=%.3f)" % (x, 100 * (Cn(x)[0] / Copt - 1), Cn(x)[1]) for x in (0.1, 0.3, 0.5, 2, 3, 10)))
