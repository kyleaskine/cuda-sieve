"""Dickman rho and semismooth (large prime) probabilities, tabulated. Heuristic model only."""
import numpy as np

from numpy.polynomial import chebyshev as C
H = 1.0 / 2000
UMAX = 60.0
_DEG = 48
_xn = np.cos(np.pi * (np.arange(_DEG + 1) + 0.5) / (_DEG + 1))  # chebyshev nodes
_pieces = []  # chebyshev coefficient arrays for rho on [n, n+1], n = 0..
_pieces.append(np.array([1.0]))  # n = 0: rho = 1
_endval = [1.0]
def _eval_piece(n, u):
    x = 2 * (u - n) - 1
    return C.chebval(x, _pieces[n])
for n in range(1, int(UMAX)):
    u = n + (_xn + 1) / 2
    g = _eval_piece(n - 1, u - 1) / u       # rho_{n-1}(u-1)/u
    gc = C.chebfit(_xn, g, _DEG)
    ic = C.chebint(gc, lbnd=-1) * 0.5       # d u = dx/2 ; integral from u=n
    p = -ic
    p[0] += _endval[-1]
    _pieces.append(p)
    _endval.append(float(C.chebval(1.0, p)))
from scipy.optimize import brentq as _brentq
from scipy.special import gammaln as _gl
def _saddle(u):
    xi = _brentq(lambda x: np.expm1(x) - u * x, 0.5, 90)
    k = np.arange(1, 160)
    ein = np.sum(np.exp(k * np.log(xi) - np.log(k) - _gl(k + 1)))
    dxi = xi / (1 + u * xi - u)
    return np.sqrt(dxi / (2 * np.pi)) * np.exp(np.euler_gamma - u * xi + ein) / (1 + 0.0695 / u)
_u1 = np.arange(0, int(10 / H) + 1) * H
_r1 = np.array([_eval_piece(min(int(x), len(_pieces) - 1), x) for x in _u1])
_u2 = np.arange(10.01, UMAX + 1e-9, 0.01)
_r2 = np.array([_saddle(x) for x in _u2])
_u = np.concatenate([_u1, _u2])
_rho = np.concatenate([_r1, _r2])
_logrho = np.log(np.maximum(_rho, 1e-300))
_n = len(_u)


def rho(u):
    u = np.asarray(u, dtype=float)
    out = np.exp(np.interp(np.clip(u, 0, UMAX), _u, _logrho))
    out = np.where(u <= 0, 1.0, out)
    return out


def _rho_raw(u):
    return rho(np.maximum(u, 0.0)) * (u >= 0)


def semismooth(u, k, nlp=2, nv=120):
    """P(n of size B^u has all primes <= B except at most nlp primes in (B, B^k]).
    heuristic: P = sum_j (1/j!) * int_{[1,k]^j} rho(u - sum v_i) prod dv_i / v_i ."""
    u = np.asarray(u, dtype=float)
    tot = rho(u).astype(float)
    if nlp >= 1:
        v = np.linspace(1, k, nv)
        w = np.ones(nv) * (v[1] - v[0]); w[0] *= .5; w[-1] *= .5
        w = w / v
        t1 = np.zeros_like(u)
        for vi, wi in zip(v, w):
            t1 += wi * _rho_raw(u - vi)
        tot = tot + t1
    if nlp >= 2:
        v = np.linspace(1, k, nv // 2)
        w = np.ones(len(v)) * (v[1] - v[0]); w[0] *= .5; w[-1] *= .5
        w = w / v
        t2 = np.zeros_like(u)
        for vi, wi in zip(v, w):
            for vj, wj in zip(v, w):
                t2 += 0.5 * wi * wj * _rho_raw(u - vi - vj)
        tot = tot + t2
    return np.minimum(tot, 1.0)


if __name__ == "__main__":
    for u in [1, 2, 3, 4, 5, 6, 8, 10]:
        print(u, float(rho(u)))
    print("semismooth u=6,k=1.5,nlp 0/1/2", [float(semismooth(6.0, 1.5, n)) for n in (0, 1, 2)])
