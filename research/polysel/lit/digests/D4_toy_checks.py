#!/usr/bin/env python3
"""Small numeric checks behind D4_snfs_and_search_theory.md. Run: python3 -I D4_toy_checks.py
Only numpy/scipy. No files read or written. Seeds fixed."""
import math
import numpy as np
from scipy.special import lambertw  # S3 (region model) moved to D4_ridge_check.py
from scipy.stats import norm, multivariate_normal

rng = np.random.default_rng(12345)


def hdr(s):
    print("\n=== " + s + " ===")


# ---------------------------------------------------------------- Silverman
hdr("S1: Work column of Table 1 recomputed from the stated regions (Work = loglog(pmax) * area)")
k = 1.0e6
pmax = k * math.log(k)
ll = math.log(math.log(pmax))
print("pmax=%.3e  loglog pmax=%.3f" % (pmax, ll))
area617 = 2 * 20e6 * 2e6  # a in [-20M,20M], b in [1,2M]
steps = [(50e6, 100e3), (30e6, 100e3), (25e6, 100e3), (20e6, 500e3), (19e6, 300e3), (18e6, 200e3), (17e6, 100e3), (16e6, 100e3)]
area619 = 2 * sum(o * d for o, d in steps)
print("2^617+1: area=%.3e  work=%.3e  (Table 1: 2.24e14)" % (area617, area617 * ll))
print("2^619+1: area=%.3e  work=%.3e  (Table 1: 1.86e14)" % (area619, area619 * ll))
print("ratio of Table-1 Work 619/617 = %.4f  -> reduction %.1f%%" % (1.86 / 2.24, 100 * (1 - 1.86 / 2.24)))
print("ratio of areas 619/617 = %.4f" % (area619 / area617))
print("relations per unit Work: 617: %.2f/1e14 ... " % (24.8e6 / 2.24e14 * 1e14 / 1e6), "619: %.2f (M relations per 1e14 work)" % (23.5e6 / 1.86e14 * 1e14 / 1e6))
print("Table 1 note 5: Work(10^181+1)/Work(2^617+1) = %.2f (paper: 5.6)" % (1.25e15 / 2.24e14))

hdr("S2: optimal factor-base size (3.6) k_opt = exp(sqrt(C*W(C e^2))), C from u = 59.17/log k")
for C in (59.17, 59.86, 58.48):
    z = lambertw(C * math.e ** 2).real
    print("C=%.2f  W=%.4f  k_opt=%.3e" % (C, z, math.exp(math.sqrt(C * z))))
print("paper: k_opt ~ 13,660,000 for u=59.17/log k (p.116 printed)")

hdr("S4: Lenstra et al. F9: arithmetic on section 6")
print("machine-years at 8 min per b, 2.2e6 b: %.1f ; paper total 340 mips-years -> %.1f mips/machine" % (2.2e6 * 8 / 60 / 24 / 365, 340 / (2.2e6 * 8 / 60 / 24 / 365)))
print("3000 mips for 5 weeks = %.0f mips-years (paper: about 340)" % (3000 * 5 / 52.18))
print("halved a-interval alternative: 1.5e7*5.5e6 / (1e8*2.2e6) = %.3f (paper: about 40%%)" % (1.5e7 * 5.5e6 / (1e8 * 2.2e6)))
print("yield per area when interval halved (yield per b x0.85, area x0.5): efficiency x%.2f" % (0.85 / 0.5))
print("relations: 4944+45719+176025 = %d (paper 226688)" % (4944 + 45719 + 176025))

# ---------------------------------------------------------------- Karnin
hdr("K1: is 1 <= H/H2 <= ln 2n as stated on p.2? equal gaps, n arms, H=sum_{i>=2}1/D^2, H2=max_{i>=2} i/D_i^2")
for n in (4, 8, 64):
    D = 0.05
    H = (n - 1) / D ** 2
    H2 = max(i / D ** 2 for i in range(2, n + 1))
    print("n=%d  H=%.0f  H2=%.0f  H/H2=%.4f  (claimed >= 1; ln 2n=%.2f)" % (n, H, H2, H / H2, math.log(2 * n)))

hdr("K2: Sequential Halving on n=8 Bernoulli arms p1=0.5, others 0.45: empirical error vs Theorem 4.1 bound")


def seq_halving(mu_sampler, n, T, rng):
    S = np.arange(n)
    rounds = math.ceil(math.log2(n))
    for r in range(rounds):
        t = T // (len(S) * rounds)
        if t < 1:
            t = 1
        est = np.array([mu_sampler(i, t, rng) for i in S])
        keep = math.ceil(len(S) / 2)
        order = np.argsort(-est, kind="stable")
        S = S[order[:keep]]
        if len(S) == 1:
            break
    return S[0]


p = np.array([0.5] + [0.45] * 7)


def bern_mean(i, t, rng):
    return rng.binomial(t, p[i]) / t


n = 8
H2 = max(i / (p[0] - p[i - 1]) ** 2 for i in range(2, n + 1))
print("H2 = %.0f" % H2)
for T in (800, 3200, 12800, 51200, 200000, 400000):
    reps = 4000
    err = 0
    for _ in range(reps):
        if seq_halving(bern_mean, n, T, rng) != 0:
            err += 1
    bound = 3 * math.log2(n) * math.exp(-T / (8 * H2 * math.log2(n)))
    print("T=%7d  empirical error=%.4f  Thm 4.1 bound=%.4f%s" % (T, err / reps, min(bound, 99), "  (bound > 1: vacuous)" if bound > 1 else ""))
T_needed = 8 * H2 * math.log2(n) * math.log(3 * math.log2(n) / 0.05)
print("T needed by Thm 4.1 for error <= 0.05: %.0f pulls (= %.0f per arm)" % (T_needed, T_needed / n))

hdr("K3: NFS-shaped toy. 256 candidates, true value mu_i = 1+0.10 Z_i, noisy pull sd 0.30, cheap score corr rho with Z")
n = 256
sd_pull = 0.30
spread = 0.10


def run_toy(rho, t0, reps=1500, keep_frac=0.25):
    T = n * t0
    res = {k: [] for k in ("uniform", "SH", "filter+uniform", "filter+SH")}
    top5 = {k: 0 for k in res}
    for _ in range(reps):
        Z = rng.standard_normal(n)
        mu = 1 + spread * Z
        s = rho * Z + math.sqrt(1 - rho ** 2) * rng.standard_normal(n)
        best = mu.max()
        thr5 = np.quantile(mu, 0.95)

        def sampler(i, t, rg):
            return mu[i] + sd_pull * rg.standard_normal() / math.sqrt(t)

        def sh_on(idx, Tb):
            S = np.array(idx)
            rounds = math.ceil(math.log2(len(S))) if len(S) > 1 else 0
            for r in range(rounds):
                t = max(1, Tb // (len(S) * rounds))
                est = np.array([sampler(i, t, rng) for i in S])
                S = S[np.argsort(-est, kind="stable")[:math.ceil(len(S) / 2)]]
            return S[0]

        def uni_on(idx, Tb):
            idx = np.array(idx)
            t = max(1, Tb // len(idx))
            est = np.array([sampler(i, t, rng) for i in idx])
            return idx[np.argmax(est)]

        m = int(n * keep_frac)
        top_idx = np.argsort(-s)[:m]
        picks = {
            "uniform": uni_on(range(n), T),
            "SH": sh_on(range(n), T),
            "filter+uniform": uni_on(top_idx, T),
            "filter+SH": sh_on(top_idx, T),
        }
        for k_, i in picks.items():
            res[k_].append((best - mu[i]) / best)
            top5[k_] += mu[i] >= thr5
    return {k_: (100 * np.mean(v), top5[k_] / reps) for k_, v in res.items()}


for t0 in (8, 32):
    for rho in (0.0, 0.3, 0.6, 0.9):
        r = run_toy(rho, t0)
        print("t0=%2d pulls/arm avg, rho=%.1f | regret%% (P[top5%%]): " % (t0, rho) + "  ".join("%s %.2f (%.2f)" % (k_, a, b) for k_, (a, b) in r.items()))

# ---------------------------------------------------------------- Gama et al.
hdr("G1: check the Claim p.15: P[for all j: sum_{i<=j} u_i^2 <= j/n] = 1/n for u uniform on S^{n-1}")
for nn in (3, 6, 10, 20):
    N = 400000
    g = rng.standard_normal((N, nn))
    u2 = g ** 2 / np.sum(g ** 2, axis=1, keepdims=True)
    cs = np.cumsum(u2, axis=1)
    ok = np.all(cs <= (np.arange(1, nn + 1) / nn) + 1e-12, axis=1)
    print("n=%2d  MC=%.5f  1/n=%.5f" % (nn, ok.mean(), 1 / nn))

hdr("G2: Eq.(7)-style cost per success for a cheap-score filter. success = true Z in top tau; cost/cand = c1 + a*c2")


def ps(a, rho, tau):
    # P(Z >= z_tau and S >= s_a) for standard bivariate normal with corr rho
    z = norm.isf(tau)
    s = norm.isf(a)
    # P(Z>=z,S>=s) = 1 - Phi(z) - Phi(s) + Phi2(z,s)
    mv = multivariate_normal(mean=[0, 0], cov=[[1, rho], [rho, 1]])
    return 1 - norm.cdf(z) - norm.cdf(s) + mv.cdf([z, s])


def cost_per_success(a, rho, tau, ratio):
    return (1 + a * ratio) / ps(a, rho, tau) if a < 1 else (1 + ratio) / tau


tau = 0.01
for ratio in (20, 100):
    print("-- c2/c1 = %d, tau = %.2f; no-filter cost per success = %.0f c1 --" % (ratio, tau, (1 + ratio) / tau))
    grid = np.array([0.5, 0.3, 0.2, 0.1, 0.05, 0.03, 0.02, 0.01, 0.005])
    for rho in (0.3, 0.5, 0.7, 0.8, 0.9):
        costs = [cost_per_success(a, rho, tau, ratio) for a in grid]
        j = int(np.argmin(costs))
        print("rho=%.1f  best pass-fraction a*=%.3f  cost=%.0f  gain vs no filter = %.2fx" % (rho, grid[j], costs[j], (1 + ratio) / tau / costs[j]))

print("-- misspecification: choose a* assuming rho=0.8, true rho differs (c2/c1=20) --")
ratio = 20
grid = np.array([0.5, 0.3, 0.2, 0.1, 0.05, 0.03, 0.02, 0.01, 0.005])
a_assumed = grid[int(np.argmin([cost_per_success(a, 0.8, tau, ratio) for a in grid]))]
for rho in (0.3, 0.5, 0.7, 0.8, 0.9):
    cfix = cost_per_success(a_assumed, rho, tau, ratio)
    copt = min(cost_per_success(a, rho, tau, ratio) for a in grid)
    print("true rho=%.1f: cost with a=%.3f is %.0f vs best %.0f (x%.2f), no filter %.0f" % (rho, a_assumed, cfix, copt, cfix / copt, (1 + ratio) / tau))

hdr("G3: fixed budget, expected best true Z among the expensively evaluated, c2/c1=20, budget 20000 c1 (MC)")
budget = 20000
ratio = 20
for rho in (0.3, 0.6, 0.8, 0.9):
    row = []
    for a in (1.0, 0.2, 0.1, 0.05, 0.02, 0.01):
        ncand = int(budget / (1 + a * ratio))
        nev = max(1, int(ncand * a))
        reps = 300
        vals = []
        for _ in range(reps):
            Z = rng.standard_normal(ncand)
            S = rho * Z + math.sqrt(1 - rho ** 2) * rng.standard_normal(ncand)
            top = np.argsort(-S)[:nev]
            vals.append(Z[top].max())
        row.append("a=%.2f(n=%d,ev=%d): %.3f" % (a, ncand, nev, np.mean(vals)))
    print("rho=%.1f  " % rho + "  ".join(row))
