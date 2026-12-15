"""C8 (c): two-stage pipeline allocation (raw candidate -> cheap size score s -> expensive root-opt -> final score z).

Assumptions (explicit):
  * ln(final score) = SX*z, z ~ N(0,1) across raw candidates (lognormal final score; SX=0.2188 calibrated in sim_alloc.py so that the
    relative sd of the best of n_w=1e4 candidates is 6.7%, the measured window-to-window sd).
  * cheap score s ~ N(0,1) with corr(s,z)=rho, so z | s ~ N(rho s, 1-rho^2).  rho is UNMEASURED (the data needed).
  * costs: c1 per raw candidate (stage 1 + size-opt), c2 per root-opt.  Total = c1*n + c2*(#root-opts) + S(best final).
    S(z) = S_ref*exp(-gamma*SX*(z - zref)), zref = E[max of n_w draws].  S_ref = 1 (units of one sieve job).
  * policies: P0 root-opt everything (n); P1 generate n, root-opt the top k by s (fixed cut, today's practice);
    P2 online threshold s>=tau; P3 one-step-lookahead (Weitzman/Pandora style) index rule with adaptive stopping.
Run: bash -c 'ulimit -v 8388608; exec timeout 600 nice -n 19 python3 sim_pipeline.py'
"""
import sys
import numpy as np
from scipy.special import ndtr, ndtri

rng = np.random.default_rng(777)
SX = 0.2188
NW = 1e4
GAMMA = 1.0
B = GAMMA * SX
# zref = E[max of NW N(0,1)] by Monte Carlo on exact max sampling
_u = rng.random(20000)
ZREF = float((-ndtri(-np.expm1(np.log(_u) / NW))).mean())


def S_of(z):
    return np.exp(-B * (z - ZREF))


def draw(n, reps, rho):
    z = rng.standard_normal((reps, n))
    w = rng.standard_normal((reps, n))
    s = rho * z + np.sqrt(1 - rho ** 2) * w
    return s, z


def eval_P0(n, c1, c2, reps=400):
    # root-opt everything: best of n final; exact max sampling
    u = rng.random(reps)
    zmax = -ndtri(-np.expm1(np.log(u) / n))
    return float(np.mean((c1 + c2) * n + S_of(zmax)))


def eval_P1(n, k, rho, c1, c2, reps=300):
    s, z = draw(n, reps, rho)
    idx = np.argpartition(-s, k - 1, axis=1)[:, :k]
    zbest = np.take_along_axis(z, idx, axis=1).max(axis=1)
    return float(np.mean(c1 * n + c2 * k + S_of(zbest))), float(np.mean(zbest))


def cond_gain(sv, M, rho, c2):
    """g(s,M) = E[(S(M) - S(z))^+ | s] for z|s ~ N(rho s, 1-rho^2)  (closed form, lognormal partial expectation)."""
    m = rho * sv
    v = 1 - rho ** 2
    sd = np.sqrt(v)
    SM = S_of(M)
    a = SM * (1 - ndtr((M - m) / sd))
    b = np.exp(-B * (m - ZREF) + 0.5 * B * B * v) * ndtr((m - B * v - M) / sd)
    return a - b


def lookahead_value(M, rho, c1, c2):
    sg = np.linspace(-6, 6, 1201)
    wt = np.exp(-0.5 * sg ** 2); wt /= wt.sum()
    g = cond_gain(sg[None, :], np.asarray(M)[:, None], rho, c2)
    return (wt[None, :] * np.maximum(g - c2, 0)).sum(axis=1) - c1


def eval_P3(rho, c1, c2, reps=400, nmax=200000):
    # stop threshold M_stop: lookahead_value(M)=0 (decreasing in M)
    Mg = np.linspace(0.0, 6.0, 601)
    lv = lookahead_value(Mg, rho, c1, c2)
    ok = np.where(lv <= 0)[0]
    Mstop = Mg[ok[0]] if len(ok) else Mg[-1]
    M = np.full(reps, -np.inf)
    active = np.ones(reps, bool)
    cost = np.zeros(reps)
    nro = np.zeros(reps)
    n = np.zeros(reps)
    t = 0
    while active.any() and t < nmax:
        t += 1
        a = np.where(active)[0]
        z = rng.standard_normal(a.size); w = rng.standard_normal(a.size)
        s = rho * z + np.sqrt(1 - rho ** 2) * w
        n[a] += 1
        Ma = np.where(np.isfinite(M[a]), M[a], -6.0)
        do = cond_gain(s, Ma, rho, c2) > c2          # root-opt iff expected saving exceeds c2
        nro[a] += do
        M[a] = np.where(do, np.maximum(M[a], z), M[a])
        active[a] = M[a] < Mstop
    cost = c1 * n + c2 * nro + S_of(M)
    return float(cost.mean()), Mstop, float(n.mean()), float(nro.mean()), float(np.std(cost))


def eval_P4(n, rho, c1, c2, reps=300, kmax=800):
    """generate n raw candidates, keep them all (recall allowed), root-opt in descending s order (the Weitzman index order when the
    index is monotone in s) and stop as soon as the one-step expected saving g(s_next, M) <= c2."""
    s, z = draw(n, reps, rho)
    order = np.argsort(-s, axis=1)[:, :kmax]
    s = np.take_along_axis(s, order, axis=1); z = np.take_along_axis(z, order, axis=1)
    M = np.full(reps, -6.0); opened = np.zeros(reps); active = np.ones(reps, bool)
    for j in range(kmax):
        if not active.any():
            break
        go = active & (cond_gain(s[:, j], M, rho, c2) > c2)
        opened += go
        M = np.where(go, np.maximum(M, z[:, j]), M)
        active = go
    return float(np.mean(c1 * n + c2 * opened + S_of(M))), float(opened.mean()), float(np.std(c1 * n + c2 * opened + S_of(M)))


def eval_P0_adaptive(c, reps=3000):
    """single-stage (every candidate fully evaluated at cost c): stop when one-step expected saving <= c (reservation-value rule)."""
    Mg = np.linspace(0, 6, 1201)
    # E[(S(M)-S(z))^+] for z ~ N(0,1)
    g = S_of(Mg) * (1 - ndtr(Mg)) - np.exp(-B * (0 - ZREF) + 0.5 * B * B) * ndtr(-B - Mg)
    ok = np.where(g <= c)[0]
    Mstop = Mg[ok[0]]
    M = np.full(reps, -np.inf); n = np.zeros(reps); act = np.ones(reps, bool)
    while act.any():
        a = np.where(act)[0]
        z = rng.standard_normal(a.size)
        n[a] += 1
        M[a] = np.maximum(M[a], z)
        act[a] = M[a] < Mstop
    cost = c * n + S_of(M)
    return float(cost.mean()), float(cost.std()), float(n.mean()), Mstop


if __name__ == "__main__":
    # costs: c1*n_w = 0.034 S_ref ; ratio c2/c1 from the user's measured CADO profile (about 60..340; 190 at c135)
    for ratio in [int(a) for a in sys.argv[1:]] or [190]:
        c1 = 0.034 / NW
        c2 = ratio * c1
        print("=== c2/c1 = %d  (c1*n_w = %.3f, c2 = %.2e)" % (ratio, c1 * NW, c2))
        for rho in (0.3, 0.6, 0.8, 0.9, 0.97):
            cand = []
            for n in (3000, 6000, 12000, 24000):
                for kfrac in (0.0005, 0.001, 0.002, 0.004, 0.008, 0.016, 0.03, 0.06, 0.12):
                    k = max(2, int(n * kfrac))
                    cst, zb = eval_P1(n, k, rho, c1, c2, reps=60)
                    cand.append((cst, n, k, kfrac))
            cand.sort()
            best = None   # second pass, fresh randomness, 4 best cells x 800 reps (removes the min-of-noisy-grid bias)
            for _, n, k, kfrac in cand[:4]:
                cst = np.mean([eval_P1(n, k, rho, c1, c2, reps=100)[0] for _ in range(8)])
                if best is None or cst < best[0]:
                    best = (cst, n, k, kfrac)
            p0 = min((eval_P0(n, c1, c2), n) for n in (100, 200, 400, 800, 1600, 3200, 6400))
            p4 = min((np.mean([eval_P4(n, rho, c1, c2, reps=100)[0] for _ in range(8)]), n) for n in (6000, 12000, 24000))
            p3 = eval_P3(rho, c1, c2, reps=2000)
            print("rho=%.2f  P1 best: cost %.4f at n=%d k=%d (k/n=%.2f%%) | P0(all root-opt) %.4f at n=%d | P4 sorted+Weitzman-stop %.4f at n=%d | P3 streaming %.4f (n̄=%.0f, root-opts %.1f, sd %.3f)"
                  % (rho, best[0], best[1], best[2], 100 * best[3], p0[0], p0[1], p4[0], p4[1], p3[0], p3[2], p3[3], p3[4]))
        sys.stdout.flush()

    print("--- single-stage fixed n vs adaptive stopping (reservation rule): c = cost per candidate / S_ref")
    for c in (1e-5, 3e-5, 1e-4, 3e-4, 1e-3):
        fx = min((np.mean([eval_P0(n, c, 0.0, reps=400) for _ in range(5)]), n) for n in np.unique(np.round(np.geomspace(20, 20000, 40)).astype(int)))
        ad = eval_P0_adaptive(c)
        print("c=%.0e fixed-n best %.4f (n=%d) | adaptive %.4f (sd %.3f, mean n %.0f)" % (c, fx[0], fx[1], ad[0], ad[1], ad[2]))
