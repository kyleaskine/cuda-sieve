"""Joint law of (size score S=-s, final Y=ln E): composite offset + piecewise-linear g(S) + S-dependent sd + empirical standardised residuals.
Used to complete the pool (impute Y for candidates not root-optimised) and as the fitted law of the online rule (policy c)."""
import numpy as np

KNOTS = np.array([-28.3, -29.0, -30.0, -32.0])     # hinge knots on S (S is about -26.8 (best) to -39 (worst))


def basis(S):
    S = np.asarray(S, float)
    cols = [S + 30.0] + [np.minimum(S - k, 0.0) for k in KNOTS]      # slope change below each knot (S falling = worse)
    return np.stack(cols, axis=1)


def sd_fun(S, c):
    return np.exp(c[0] + c[1] * (np.asarray(S, float) + 28.5) + c[2] * np.minimum(np.asarray(S, float) + 31.0, 0.0))


class Law:
    def __init__(self, comps, use=None):
        """fit on the table of composites `comps` (list of dicts from t2lib.load)"""
        Xs, Ys = [], []
        for d in comps:
            Xs.append(basis(-d['s']))
            Ys.append(d['lnE'])
        c = np.array([np.log(0.1), 0.0, 0.0])
        for it in range(6):
            sd = [sd_fun(-d['s'], c) for d in comps]
            Xw, Yw = [], []
            for X, Y, s_ in zip(Xs, Ys, sd):
                w = 1.0 / s_
                mx = (X * w[:, None] ** 2).sum(0) / (w ** 2).sum()
                my = (Y * w ** 2).sum() / (w ** 2).sum()
                Xw.append((X - mx) * w[:, None])
                Yw.append((Y - my) * w)
            self.b = np.linalg.lstsq(np.vstack(Xw), np.concatenate(Yw), rcond=None)[0]
            res = []
            for X, Y, s_ in zip(Xs, Ys, sd):
                w = 1.0 / s_
                off = ((Y - X @ self.b) * w ** 2).sum() / (w ** 2).sum()
                res.append(Y - X @ self.b - off)
            # sd fit: regress log(r^2) on the shape terms (gaussian: E log r^2 = log sigma^2 - 1.27)
            S_all = np.concatenate([-d['s'] for d in comps])
            r_all = np.concatenate(res)
            A = np.c_[np.ones_like(S_all), S_all + 28.5, np.minimum(S_all + 31.0, 0.0)]
            co = np.linalg.lstsq(A, np.log(r_all ** 2 + 1e-12) + 1.2704, rcond=None)[0]
            c = np.array([co[0] / 2, co[1] / 2, co[2] / 2])
        self.c = c
        sd_all = sd_fun(S_all, c)
        self.z = r_all / sd_all                      # standardised residual pool
        self.res_sd = r_all.std()

    def mean(self, S):
        return basis(S) @ self.b

    def sd(self, S):
        return sd_fun(S, self.c)

    def offset(self, S, Y):
        """composite offset from a set of (S, Y) pairs known for that composite"""
        w = 1.0 / self.sd(S) ** 2
        return ((Y - self.mean(S)) * w).sum() / w.sum()

    def draw(self, S, off, rng):
        S = np.asarray(S, float)
        return off + self.mean(S) + self.sd(S) * rng.choice(self.z, len(S))
