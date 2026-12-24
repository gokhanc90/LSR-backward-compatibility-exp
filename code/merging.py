"""The method and its rivals: the refresh state, ranking, the Q-Q tail line and the other lines, the standard and literature merges, and the
share model of Section 3.2. Everything is a pure function except Tmc, which keeps running statistics over the queries.

A mixed index holds R (re-encoded documents, new vectors) and O (the rest, old vectors). Each part is scored with its own query; the old-side
scores of O can be mapped onto the new scale by a per-query line fitted on the calibration sample C, whose documents have both encodings, or,
for TMC, by a line from the top scores of R and O.
"""
import numpy as np

import config as C

# ---------------------------------------------------------------- the refresh state

def refresh_sets(N, seed, stages):
    """C (a random 10% of the documents) and the nested re-encoded sets R_f = C + the first round(f N) - |C| documents of a random order of
    the rest"""
    rng = np.random.default_rng(seed)
    sample = np.sort(rng.choice(N, int(round(C.C_SHARE * N)), replace=False))
    order = rng.permutation(np.setdiff1d(np.arange(N), sample))
    sets = {}
    for f in stages:
        R = np.zeros(N, bool)
        R[sample] = True
        R[order[:max(int(round(f * N)) - len(sample), 0)]] = True
        sets[f] = R
    return sample, sets


def order_sets(Do, kind, seed, stages):
    """the same C, but the rest is re-encoded topic by topic (topic = the heaviest term of the old vector, the topics in random order) or with
    the longest documents (the most terms in the old vector) first; ties in random order"""
    N = Do.shape[0]
    sample, _ = refresh_sets(N, seed, stages)
    rest, rng = np.setdiff1d(np.arange(N), sample), np.random.default_rng(seed + 1)
    tie = rng.random(len(rest))
    if kind == "topic":
        term = np.asarray(Do.argmax(axis=1)).ravel()
        groups = np.unique(term[rest])
        rank = np.zeros(int(term.max()) + 1, np.int64)
        rank[groups] = rng.permutation(len(groups))
        order = rest[np.lexsort((tie, rank[term[rest]]))]
    else:
        order = rest[np.lexsort((tie, -np.asarray((Do > 0).sum(1)).ravel()[rest]))]
    sets = {}
    for f in stages:
        R = np.zeros(N, bool)
        R[sample] = True
        R[order[:max(int(round(f * N)) - len(sample), 0)]] = True
        sets[f] = R
    return sample, sets


# ---------------------------------------------------------------- ranking and evaluation

def topk(S, d_ids, k=1000):
    """dense score rows -> (run {row: [(doc id, score)]}, ranked document indices per row): score desc, ties by doc id, score > 0"""
    run, tops = {}, []
    for r in range(S.shape[0]):
        s = S[r]
        kk = min(k, len(s))
        top = np.argpartition(-s, kk - 1)[:kk]
        top = top[np.lexsort((d_ids[top], -s[top]))]
        top = top[s[top] > 0]
        run[r] = [(d_ids[j], float(s[j])) for j in top]
        tops.append(top)
    return run, tops


def ranked(s, mask, d_ids, k=1000):
    """the indices of the k largest positive scores within mask: score desc, ties by doc id"""
    idx = np.flatnonzero(mask & (s > 0))
    if len(idx) > k:  # keep every document tied with the k-th score, so that the cut follows the doc-id rule too
        idx = idx[s[idx] >= -np.partition(-s[idx], k - 1)[k - 1]]
    return idx[np.lexsort((d_ids[idx], -s[idx]))][:k]


class Evaluator:
    """per-query nDCG@10 and R@100 with ir_measures; a query without any retrieved document gets 0"""
    MEASURES = {"ndcg": "nDCG@10", "r100": "R(rel=1)@100"}

    def __init__(self, qrels, measures=None):
        import ir_measures
        self.measures = measures or self.MEASURES
        parsed = {short: ir_measures.parse_measure(m) for short, m in self.measures.items()}
        self.short = {str(p): s for s, p in parsed.items()}
        self.ev = ir_measures.evaluator(list(parsed.values()), qrels)

    def __call__(self, run):
        out = {s: {q: 0.0 for q in run} for s in self.measures}
        for m in self.ev.iter_calc({q: dict(docs) for q, docs in run.items() if docs}):
            s = self.short[str(m.measure)]
            if m.query_id in out[s]:
                out[s][m.query_id] = m.value
        return out


# ---------------------------------------------------------------- per-query lines fitted on C (rows = queries, columns = C)

def qq_line(A, B, K=C.K_TAIL):
    """the Q-Q tail line: least squares a ~ alpha + beta b between the k = min(K, positives on each side) largest values of each side, each
    sorted on its own. The identity when k < MIN_POS, the old side is flat or beta <= 0."""
    alpha, beta = np.zeros(A.shape[0]), np.ones(A.shape[0])
    for r in range(A.shape[0]):
        a, b = np.sort(A[r])[::-1], np.sort(B[r])[::-1]
        k = min(K, int((a > 0).sum()), int((b > 0).sum()))
        if k < C.MIN_POS:
            continue
        a, b = a[:k], b[:k]
        bb = b - b.mean()
        if (bb ** 2).sum() == 0:
            continue
        be = float((bb * (a - a.mean())).sum() / (bb ** 2).sum())
        if be > 0:
            beta[r], alpha[r] = be, float(a.mean() - be * b.mean())
    return alpha, beta


def paired_line(A, B):
    """a paired regression instead of the Q-Q line: least squares a ~ b over the documents of C in the top K of either side and positive on
    both; the identity under the Q-Q line's conditions"""
    alpha, beta = np.zeros(A.shape[0]), np.ones(A.shape[0])
    for r in range(A.shape[0]):
        a, b = A[r], B[r]
        k = min(C.K_TAIL, len(a))
        idx = np.union1d(np.argpartition(-a, k - 1)[:k], np.argpartition(-b, k - 1)[:k])
        idx = idx[(a[idx] > 0) & (b[idx] > 0)]
        if len(idx) < C.MIN_POS:
            continue
        x, y = b[idx], a[idx]
        xx = x - x.mean()
        if (xx ** 2).sum() == 0:
            continue
        be = float((xx * (y - y.mean())).sum() / (xx ** 2).sum())
        if be > 0:
            beta[r], alpha[r] = be, float(y.mean() - be * x.mean())
    return alpha, beta


def pooled_line(A, B):
    """one line for many queries: the k sorted pairs of every row pooled, then least squares; the identity under the usual conditions"""
    pairs = [(np.sort(A[r])[::-1], np.sort(B[r])[::-1]) for r in range(A.shape[0])]
    ks = [min(C.K_TAIL, int((a > 0).sum()), int((b > 0).sum())) for a, b in pairs]
    a = np.concatenate([np.zeros(0)] + [p[0][:k].astype(np.float64) for p, k in zip(pairs, ks)])
    b = np.concatenate([np.zeros(0)] + [p[1][:k].astype(np.float64) for p, k in zip(pairs, ks)])
    if len(a) < C.MIN_POS or b.max() == b.min():
        return 0.0, 1.0
    bb = b - b.mean()
    be = float((bb * (a - a.mean())).sum() / (bb ** 2).sum())
    return (0.0, 1.0) if be <= 0 else (float(a.mean() - be * b.mean()), be)


def apply_line(S, alpha, beta):
    """g(x) = max(alpha + beta x, 1e-6) for x > 0; x <= 0 stays 0, so a line never makes a non-matching document retrievable"""
    g = np.maximum(alpha[:, None] + beta[:, None] * S, 1e-6)
    return np.where(S > 0, g, 0.0)


def tail_ratio(A, B):
    """per query: mean of the k largest new-side scores of C over the mean of the k largest old-side ones (k of the Q-Q line); nan if k = 0"""
    out = np.full(A.shape[0], np.nan)
    for r in range(A.shape[0]):
        a, b = np.sort(A[r])[::-1][:C.K_TAIL], np.sort(B[r])[::-1][:C.K_TAIL]
        k = min(C.K_TAIL, int((a > 0).sum()), int((b > 0).sum()))
        if k > 0:
            out[r] = float(a[:k].astype(np.float64).mean() / b[:k].astype(np.float64).mean())
    return out


# ---------------------------------------------------------------- standard merges: each list put on its own scale

def standard_values(method, s, idx, size):
    x = s[idx].astype(np.float64)
    if method == "RRF":
        return 1.0 / (60 + np.arange(1, len(x) + 1))
    flat = len(x) == 0 or x.max() == x.min()
    if method == "MM":
        return np.ones(len(x)) if flat else (x - x.min()) / (x.max() - x.min())
    if method == "Z":
        return np.zeros(len(x)) if flat else (x - x.mean()) / x.std()
    raise ValueError(method)


def standard_merge(method, s_r, s_o, idx_r, idx_o, n_r, n_o, d_ids, k=1000):
    """-> (document indices, merged values): value desc, ties by doc id. The values are what the evaluator sees."""
    idx = np.concatenate([idx_r, idx_o])
    val = np.concatenate([standard_values(method, s_r, idx_r, n_r), standard_values(method, s_o, idx_o, n_o)])
    order = np.lexsort((d_ids[idx], -val))[:k]
    return idx[order], val[order]


# ---------------------------------------------------------------- merges of the federated-search literature

FORMS = (lambda x: x, np.log, np.sqrt, lambda x: 1.0 / x)  # SAFE's curve shapes (Shokouhi & Zobel): linear, log, sqrt, power


def least_squares(x, y):
    """-> (slope, intercept, R²) of y on x; R² = 0 when either side is flat"""
    xx, yy = x - x.mean(), y - y.mean()
    sxx, syy = float((xx ** 2).sum()), float((yy ** 2).sum())
    if sxx == 0:
        return 0.0, float(y.mean()), 0.0
    slope = float((xx * yy).sum() / sxx)
    return slope, float(y.mean() - slope * x.mean()), 0.0 if syy == 0 else float((xx * yy).sum() ** 2 / (sxx * syy))


def safe_curve(s_new_c, n_o, n_c):
    """SAFE: the new-side scores of C against their estimated rank in O; the best of four curve shapes -> (shape, slope, intercept) or None"""
    w = np.sort(s_new_c[s_new_c > 0].astype(np.float64))[::-1]
    if len(w) < 3:
        return None
    position = np.arange(1, len(w) + 1, dtype=np.float64) * (n_o / n_c)
    best = None
    for i, fn in enumerate(FORMS):
        m, e, r2 = least_squares(fn(position), w)
        if best is None or r2 > best[3]:
            best = (i, m, e, r2)
    return best[:3]


def ssl_line(s_new_c, s_old_c):
    """SSL (Si & Callan): least squares new ~ old over the 10 documents of C with the highest old-side score among those positive on both;
    None when fewer than 3, flat, or the slope <= 0"""
    idx = np.flatnonzero((s_new_c > 0) & (s_old_c > 0))
    if len(idx) < 3:
        return None
    idx = idx[np.argsort(-s_old_c[idx], kind="stable")[:10]]
    x, y = s_old_c[idx].astype(np.float64), s_new_c[idx].astype(np.float64)
    if x.max() == x.min():
        return None
    a, b, _ = least_squares(x, y)
    return None if a <= 0 else (a, b)


def sum_values(x):
    """Montague & Aslam's Sum: shift the minimum to 0 and divide by the sum"""
    x = x.astype(np.float64)
    if len(x) == 0:
        return x
    y = x - x.min()
    return y / y.sum() if y.sum() > 0 else np.full(len(x), 1.0 / len(x))


def his_values(pool, x):
    """HIS: the share of a pool of past scores at or below each score"""
    return np.searchsorted(pool, x.astype(pool.dtype), side="right") / max(len(pool), 1)


def folds(n_q):
    """HIS's past queries: the queries split at random into two folds; a fold's history = the first HISTORY queries of the other fold"""
    perm = np.random.default_rng(C.FOLD_SEED).permutation(n_q)
    parts = perm[::2], perm[1::2]
    fold = np.zeros(n_q, np.int64)
    fold[parts[1]] = 1
    return fold, [parts[1][:C.HISTORY], parts[0][:C.HISTORY]]


class Tmc:
    """tail-matched calibration, the training-free step of PoTAS (Byun et al., 2026, Eqs. 4 to 7) without its adapter: the means and standard
    deviations of the top scores of R and O, at depths proportional to f and 1 - f and pooled over the earlier queries, give the slope; the
    current query adjusts the intercept. One object per stage and query side; line() is called once per query, in arrival order."""

    def __init__(self, f):
        depth = lambda k, share: max(2, int(round(k * share)))
        self.r, self.o = depth(C.TMC_K, f), depth(C.TMC_K, 1 - f)
        self.r2, self.o2 = depth(C.TMC_K2, f), depth(C.TMC_K2, 1 - f)
        self.new, self.old = np.zeros(3), np.zeros(3)  # count, sum, sum of squares of the earlier queries' top scores

    def line(self, a, b):
        """a, b = the largest scores of R and of O (descending) -> (alpha, beta) for the scores of O; the first query uses its own tails"""
        mine = [np.array([len(u), u.sum(), (u ** 2).sum()], np.float64) for u in (a[:self.r], b[:self.o])]
        zn, zo = (self.new, self.old) if min(self.new[0], self.old[0]) >= 2 else mine
        alpha, beta = 0.0, 1.0
        if min(zn[0], zo[0]) >= 2:
            (mn, sn), (mo, so) = ((z[1] / z[0], float(np.sqrt(max(z[2] / z[0] - (z[1] / z[0]) ** 2, 0.0)))) for z in (zn, zo))
            if sn > 0 and so > 0:
                slope = so / sn
                pooled = mo - slope * mn
                a2, b2 = a[:self.r2], b[:self.o2]
                shift = C.TMC_BETA * (b2.mean() - slope * a2.mean()) + (1 - C.TMC_BETA) * pooled if len(a2) and len(b2) else pooled
                alpha, beta = -shift / slope, 1.0 / slope
        self.new += mine[0]
        self.old += mine[1]
        return alpha, beta


def literature_merge(idx_r, val_r, idx_o, val_o, d_ids, k=1000):
    """-> document indices: value desc, then rank in the own list, then doc id. The evaluator gets the positions."""
    idx = np.concatenate([idx_r, idx_o])
    val = np.concatenate([val_r, val_o])
    own = np.concatenate([np.arange(len(idx_r)), np.arange(len(idx_o))])
    return idx[np.lexsort((d_ids[idx], own, -val))[:k]]


# ---------------------------------------------------------------- the share of the top 10 from R (Sections 3.2 and 5.1)

def law(f, kappa):
    return f / (f + (1.0 - f) * kappa)


def law_from_share(s10, f, f0=0.10):
    """kappa from a query's own naive share at f0 (smoothed (10 s + 0.5) / 11), then the share at f"""
    s = (10.0 * np.asarray(s10, dtype=np.float64) + 0.5) / 11.0
    return law(f, (f0 / (1.0 - f0)) * (1.0 - s) / s)


def kappa_count(a, b, m=10):
    """the fallback estimator: (#{old-side scores above the m-th largest new-side score} + 0.5) / (m + 0.5); nan with fewer than m"""
    pos = a[a > 0]
    if len(pos) < m:
        return np.nan
    a_m = np.partition(pos, len(pos) - m)[len(pos) - m]
    return (float((b > a_m).sum()) + 0.5) / (m + 0.5)


def tail_fit(x, n):
    """an exponential upper tail: least squares x_(j) = mu + sigma z_j, z_j = -ln(j / (n + 1)), on the k largest positive values of x
    (k = min(50, positives) >= 10) -> (mu, sigma), or None"""
    pos = x[x > 0]
    if len(pos) > C.K_TAIL:
        pos = np.partition(pos, len(pos) - C.K_TAIL)[len(pos) - C.K_TAIL:]
    top = np.sort(pos)[::-1].astype(np.float64)
    if len(top) < C.MIN_POS:
        return None
    z = -np.log(np.arange(1, len(top) + 1, dtype=np.float64) / (n + 1.0))
    zz = z - z.mean()
    sigma = float((zz * (top - top.mean())).sum() / (zz ** 2).sum())
    return (float(top.mean() - sigma * z.mean()), sigma) if sigma > 0 else None


def share_tail(mu_n, sg_n, mu_o, sg_o, f, N, top=10, iters=120):
    """the predicted share of R in the top 10 when R (f N documents) and O ((1 - f) N) have the fitted exponential tails: the threshold t at
    which the two expected counts sum to 10, by bisection, then R's count over 10"""
    m_r, m_o = f * N, (1.0 - f) * N
    counts = lambda t: (m_r * np.exp(np.minimum(0.0, -(t - mu_n) / sg_n)), m_o * np.exp(np.minimum(0.0, -(t - mu_o) / sg_o)))
    lo = np.minimum(mu_n, mu_o) - 1.0
    hi = np.maximum(mu_n + sg_n * np.log(max(m_r, 1.0)), mu_o + sg_o * np.log(max(m_o, 1.0))) + 1.0
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        c_r, c_o = counts(mid)
        above = c_r + c_o > top
        lo, hi = np.where(above, mid, lo), np.where(above, hi, mid)
    return np.clip(counts(0.5 * (lo + hi))[0] / top, 0.0, 1.0)


def share_predictions(A, B, N, stages):
    """per query, the share of the top 10 from R predicted from C alone (A, B = new-side and old-side scores on C) at each stage: the tail
    estimator; where a tail cannot be fitted, the count estimator; where that fails too, the share f"""
    n_c = A.shape[1]
    kap = np.array([kappa_count(A[i], B[i]) for i in range(A.shape[0])])
    fits = [(tail_fit(A[i], n_c), tail_fit(B[i], n_c)) for i in range(A.shape[0])]
    ok = np.array([a is not None and b is not None for a, b in fits])
    par = np.array([(a[0], a[1], b[0], b[1]) if a is not None and b is not None else (np.nan,) * 4 for a, b in fits], np.float64).reshape(-1, 4)
    out = {}
    for f in stages:
        p = np.where(np.isnan(kap), f, law(f, np.where(np.isnan(kap), 1.0, kap)))
        if ok.any():
            p[ok] = share_tail(par[ok, 0], par[ok, 1], par[ok, 2], par[ok, 3], f, N)
        out[f] = p
    return out
