#!/usr/bin/env python3
"""D4: signed-a version of Silverman's G=u^-u v^-v (no large primes) to see whether a superlevel set grows spikes along the
real root of f. Run: python3 -I D4_ridge_check.py. numpy only."""
import math
import numpy as np

k = 1.0e6
L = math.log(k * math.log(k))


def Gv(x):
    # smoothness probability model: 1 for x<=1, else x^-x
    x = np.maximum(x, 1.0)
    return np.exp(-x * np.log(x))


def setup(lnM, c4, c0, Bmax, Amax, nb=300, na=12001):
    bs = np.geomspace(1, Bmax, nb)
    a = np.linspace(-Amax, Amax, na)
    da = a[1] - a[0]
    u = (np.log(bs) + lnM) / L                      # rational norm ~ b*M (a << b*M)
    F = np.abs(c4 * a[None, :] ** 5 + c0 * bs[:, None] ** 5) + 1.0
    v = np.log(F) / L
    G = Gv(u)[:, None] * Gv(v)
    return bs, a, da, G


def run(lnM, c4, c0, label, Bmax=1.0e7, Amax=6.0e7, na=12001):
    bs, a, da, G = setup(lnM, c4, c0, Bmax, Amax, na=na)
    db = np.gradient(bs)
    a0 = -(c0 / c4) ** 0.2                           # real root of c4 x^5 + c0 = 0, ridge a = a0*b
    # target yield: rectangle |a|<=2e7, b<=2e6 (the 2^617+1 region)
    Y = lambda mask: float(np.sum(G * mask * db[:, None]) * da)
    rect = lambda A, B: (np.abs(a)[None, :] <= A) & (bs[:, None] <= B)
    Y0 = Y(rect(2.0e7, 2.0e6))
    # best rectangle at yield Y0
    best = None
    for B in np.geomspace(3e5, 1e7, 60):
        lo, hi = 1e5, Amax
        if Y(rect(hi, B)) < Y0:
            continue
        for _ in range(40):
            mid = math.sqrt(lo * hi)
            lo, hi = (mid, hi) if Y(rect(mid, B)) < Y0 else (lo, mid)
        ar = 2 * hi * B
        if best is None or ar < best[0]:
            best = (ar, hi, B)
    # full superlevel set {G >= g*} at yield Y0
    glo, ghi = 1e-40, 1.0
    for _ in range(80):
        gm = math.sqrt(glo * ghi)
        glo, ghi = (gm, ghi) if Y(G >= gm) > Y0 else (glo, gm)
    full = (G >= glo)
    area_full = float(np.sum(full * db[:, None]) * da)
    # central (single symmetric interval) part: |a| <= first |a|>0 at which G drops below g*, scanning outward from a=0
    # use the set of a with G>=g* connected to the a-index of a=0
    i0 = len(a) // 2
    central = np.zeros_like(full)
    for j in range(len(bs)):
        row = full[j]
        l = i0
        while l > 0 and row[l - 1]:
            l -= 1
        r = i0
        while r < len(a) - 1 and row[r + 1]:
            r += 1
        central[j, l:r + 1] = True if row[i0] else False
    area_central = float(np.sum(central * db[:, None]) * da)
    spike_area = area_full - area_central
    print("%s: ridge a/b = %.4f" % (label, a0))
    print("   target yield %.3e (rect 4e7 x 2e6 area %.3e); best rectangle area %.3e (A=%.2e, B=%.2e)" % (Y0, 2 * 2e7 * 2e6, best[0], best[1], best[2]))
    print("   full superlevel set area %.3e (%.3f of best rectangle); central connected part %.3e; ridge spikes outside it %.3e (%.1f%% of full)" % (area_full, area_full / best[0], area_central, spike_area, 100 * spike_area / area_full))
    Bend = bs[np.where(full.any(axis=1))[0][-1]]
    jb = np.argmin(np.abs(bs - Bend))
    cols = np.where(full[jb])[0]
    print("   region reaches b=%.2e; at that b the set has a in [%.2e, %.2e]; |ridge a|=%.2e" % (Bend, a[cols[0]], a[cols[-1]], abs(a0) * Bend))


run(123 * math.log(2), 4.0, 1.0, "f=4x^5+1, M=2^123 (2^617+1)")
run(124 * math.log(2), 1.0, 2.0, "f=x^5+2, M=2^124 (2^619+1)")
print("--- resolution check: da = 2.5e3 (na=48001) ---")
run(124 * math.log(2), 1.0, 2.0, "f=x^5+2, M=2^124 (2^619+1), finer grid", na=48001)
