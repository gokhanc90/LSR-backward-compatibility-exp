"""Statistics of the manuscript: the collection-stratified paired bootstrap, Holm's correction, the two-way random-effects interval and the
risk-sensitive measures."""
import numpy as np
from scipy import stats as st

import config as C


class Frame:
    """Per-query values (x100) of many systems on several collections and upgrades. Every statistic is the macro average over collections of
    the mean over upgrades. The bootstrap resamples the queries of each collection (one multinomial draw per replicate, in collection order),
    and the same resample serves every system and upgrade, so that differences are paired.
    values(name, old, new) -> {label: per-query array}"""

    def __init__(self, values, names, pairs, labels, seed, n_boot=C.BOOT):
        self.names, self.pairs, self.labels = list(names), list(pairs), list(labels)
        self.ix = {(o, n, s): i for i, (o, n, s) in enumerate((o, n, s) for o, n in self.pairs for s in self.labels)}
        rng = np.random.default_rng(seed)
        self.point, self.boot = {}, {}
        for name in self.names:
            V = np.stack([values(name, o, n)[s] for o, n in self.pairs for s in self.labels]).astype(np.float64)
            W = rng.multinomial(V.shape[1], np.full(V.shape[1], 1 / V.shape[1]), size=n_boot).astype(np.float64)
            self.point[name], self.boot[name] = V.mean(1), (W @ V.T) / V.shape[1]

    def series(self, s, names=None, pairs=None):
        """-> (point, bootstrap replicates) of one system"""
        names, pairs = names or self.names, pairs or self.pairs
        cols = [self.ix[o, n, s] for o, n in pairs]
        return float(np.mean([self.point[d][cols].mean() for d in names])), np.mean([self.boot[d][:, cols].mean(1) for d in names], 0)

    def diff(self, a, b, names=None, pairs=None):
        pa, ba = self.series(a, names, pairs)
        pb, bb = self.series(b, names, pairs)
        return pa - pb, ba - bb

    def stat(self, a, b, names=None, pairs=None):
        return summary(*self.diff(a, b, names, pairs))

    def mean(self, names=None, pairs=None):
        return {s: self.series(s, names, pairs)[0] for s in self.labels}

    def lowest(self, labels, pairs=None):
        """the lowest of system - OMV over a migration's states: (point, bootstrap)"""
        po, bo = self.series("OMV", pairs=pairs)
        pts = [self.series(s, pairs=pairs) for s in labels]
        return min(p - po for p, _ in pts), np.min(np.stack([b - bo for _, b in pts]), 0)


def two_sided_p(b):
    return float(min(1.0, 2 * min((b <= 0).mean(), (b >= 0).mean())))


def summary(point, boot):
    return dict(delta=float(point), ci95=[float(x) for x in np.percentile(boot, [2.5, 97.5])], p=two_sided_p(boot),
                p025=float(np.percentile(boot, 2.5)))


def holm(tests):
    """adds p_holm to each test of a family"""
    ps = [t["p"] for t in tests]
    run = 0.0
    for rank, i in enumerate(np.argsort(ps)):
        run = max(run, min(1.0, (len(ps) - rank) * ps[i]))
        tests[i]["p_holm"] = float(run)
    return tests


def random_effects(X):
    """X = (collections, upgrades) cell means. The mean with a two-way random-effects standard error (no replication):
    Var(mean) = s_c^2 / c + s_p^2 / p + s_e^2 / (c p), negative components set to 0; t interval with min(c, p) - 1 degrees of freedom."""
    X = np.asarray(X, dtype=np.float64)
    c, p = X.shape
    m = float(X.mean())
    rm, cm = X.mean(1), X.mean(0)
    ms_c = p * float(((rm - m) ** 2).sum()) / (c - 1)
    ms_p = c * float(((cm - m) ** 2).sum()) / (p - 1)
    ms_e = float(((X - rm[:, None] - cm[None, :] + m) ** 2).sum()) / ((c - 1) * (p - 1))
    v_c, v_p = max(0.0, (ms_c - ms_e) / p), max(0.0, (ms_p - ms_e) / c)
    se = float(np.sqrt(v_c / c + v_p / p + ms_e / (c * p)))
    t = float(st.t.ppf(0.975, min(c, p) - 1))
    return dict(mean=m, ci95=[m - t * se, m + t * se])


def risk(system, base, alpha):
    """URisk (Wang et al., 2012): losses against the baseline weighted by 1 + alpha; TRisk (Dincer et al., 2014): URisk / its standard error"""
    d = 100.0 * (np.asarray(system) - np.asarray(base))
    z = np.where(d >= 0, d, (1 + alpha) * d)
    se = float(z.std(ddof=1) / np.sqrt(len(z)))
    return float(z.mean()), (float(z.mean()) / se if se > 0 else 0.0)


def gm(x):
    """geometric mean"""
    return float(np.exp(np.log(np.asarray(x, dtype=float)).mean()))
