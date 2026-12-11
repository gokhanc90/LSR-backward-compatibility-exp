"""The streaming protocol of Qiao et al. (Section 5.4) on the LoTTE streams of MURR, with exact retrieval.

    python stream.py <old> <new> [--workers 6]     # tiny v3 (Qiao et al.'s upgrade) or one of the six upgrades

Writes results/stream/<old>__<new>/stream<st>.npz with "<measure>|<system>|S<switch>|s<session>" per query (Success@5 and nDCG@10, NaN
for queries not yet in the stream; the static systems have switch 0). Candidate lists are cached in data/stream_candidates/.

Three streams split the documents and queries into five sessions. The index grows session by session; at the switch S the new model
takes over: documents of sessions >= S are encoded with it. The systems: OMV, NMV and CV-old (static), CV-mixed (new query on the mixed
index), Qiao et al.'s rank fusion (RF) and representation fusion (RepF), and ours: QQ-n and QQ-f (calibration sample Z = a random 10% of
the documents, re-encoded at the switch), QQ-n' (calibration from the arriving documents only), HIS-n and SSL-n.

A score <q, d> does not depend on the stream, so every pair of query and document encoding is scored once over all documents, and for each
stream, session and membership in Z the top 100 of every query is kept. A system's top 100 is the merge of the lists of the parts it
covers, under its own scores; this is exact because every map of scores used here keeps the order within a list.
"""
import argparse
import os
from multiprocessing import Pool

import numpy as np
import scipy.sparse as sp

import config as C
import data
import merging as M

TOP = 100
ROLES = {"nn": ("new", "new"), "no": ("new", "old"), "oo": ("old", "old"), "on": ("old", "new"), "fo": ("fus", "old"), "fn": ("fus", "new")}
STATIC = ("OMV", "NMV", "CV-old")
SYSTEMS = ("OMV", "NMV", "CV-old", "CV-mixed", "RF", "RepF", "QQ-n", "QQ-f", "QQ-n'")
LIT = ("HIS-n", "SSL-n")  # the six upgrades only
G = {}  # set before the worker pool forks


# ---------------------------------------------------------------- encodings and candidate lists

def encodings(old, new):
    """-> ({"old", "new", "fus"}: query matrix and its cache name, {"old", "new"}: document matrix path and its cache name). Qiao et al.'s
    upgrade uses sentence-transformers' encodings, except v3's documents (lightning-ir; the two agree to a cosine of 0.9999)."""
    qiao = (old, new) == ("tiny", "v3")
    qdir = lambda m: C.ENC / m / ("stream-st" if qiao else "stream")
    ddir = lambda m: C.ENC / m / ("stream-st" if m == "tiny" else "stream")
    qname = lambda m: m + ("-st" if qiao else "")
    Q = {"old": (sp.load_npz(qdir(old) / "queries.npz").tocsr().astype(np.float32), qname(old)),
         "new": (sp.load_npz(qdir(new) / "queries.npz").tocsr().astype(np.float32), qname(new))}
    Q["fus"] = ((0.5 * (Q["old"][0] + Q["new"][0])).tocsr(), f"fus_{qname(old)}_{qname(new)}")
    D = {"old": (ddir(old) / "docs.npz", old + ("-st" if old == "tiny" else "")), "new": (ddir(new) / "docs.npz", new)}
    return Q, D


def part_indices(idx):
    """[stream][session][in Z] -> sorted document indices"""
    return [[[np.flatnonzero((ds == j) & (idx["z"] == bool(z))) for z in (0, 1)] for j in range(5)] for ds in idx["doc_session"]]


def top_of(sub, cols, depth=TOP):
    """per row: the top `depth` columns by (score desc, column asc), exact for ties at the boundary, positive scores only"""
    b, n = sub.shape
    k = min(depth, n)
    kth = np.partition(sub, n - k, axis=1)[:, n - k]
    thr = np.where(kth > 0, kth, np.nextafter(np.float32(0), np.float32(1))).astype(sub.dtype)
    rr, cc = np.nonzero(sub >= thr[:, None])
    vals = sub[rr, cc]
    order = np.lexsort((cc, -vals, rr))
    rr, cc, vals = rr[order], cc[order], vals[order]
    pos = np.arange(len(rr)) - np.searchsorted(rr, np.arange(b))[rr]
    keep = pos < k
    out_i, out_v = np.full((b, k), -1, np.int64), np.zeros((b, k), np.float32)
    out_i[rr[keep], pos[keep]] = cols[cc[keep]]
    out_v[rr[keep], pos[keep]] = vals[keep]
    return out_i, out_v


def score_batch(args):
    b0, b1 = args
    S = (G["Q"][b0:b1] @ G["DT"]).toarray()
    idx = np.full((3, 5, 2, b1 - b0, TOP), -1, np.int32)
    val = np.zeros((3, 5, 2, b1 - b0, TOP), np.float32)
    for st in range(3):
        for j in range(5):
            for z in (0, 1):
                cols = G["parts"][st][j][z]
                if len(cols):
                    i, v = top_of(S[:, cols], cols)
                    idx[st, j, z, :, :i.shape[1]], val[st, j, z, :, :v.shape[1]] = i, v
    return b0, idx, val


def candidates(Qm, qname, dpath, dname, parts, workers):
    """the top-100 lists of one query encoding on one document encoding: idx, val (stream, session, in Z, query, rank)"""
    path = C.DATA / "stream_candidates" / f"{qname}__{dname}.npz"
    if not path.exists():
        n = C.STREAM_DOCS
        G.update(Q=Qm, DT=sp.load_npz(dpath).tocsr().astype(np.float32).T.tocsr(), parts=parts)
        m, batch = Qm.shape[0], int(max(1, min(128, 1e8 // n)))
        I, V = np.full((3, 5, 2, m, TOP), -1, np.int32), np.zeros((3, 5, 2, m, TOP), np.float32)
        with Pool(workers) as pool:
            for b0, i, v in pool.imap_unordered(score_batch, [(b0, min(b0 + batch, m)) for b0 in range(0, m, batch)]):
                I[:, :, :, b0:b0 + i.shape[3]], V[:, :, :, b0:b0 + v.shape[3]] = i, v
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(path.with_name(path.name[:-4] + ".tmp.npz"), idx=I, val=V)
        os.replace(path.with_name(path.name[:-4] + ".tmp.npz"), path)
        G.clear()
    z = np.load(path)
    return z["idx"], z["val"]


# ---------------------------------------------------------------- merging lists and the systems

def merge(lists, top=TOP):
    """lists of (idx, val) over disjoint document sets -> the top `top`: value desc, then document index; idx -1 = none"""
    I = np.concatenate([x[0] for x in lists], 1).astype(np.int64)
    V = np.concatenate([np.asarray(x[1], np.float64) for x in lists], 1)
    valid = I >= 0
    order = np.lexsort((np.where(valid, I, np.iinfo(np.int64).max), np.where(valid, -V, np.inf)), axis=1)[:, :top]
    I, V = np.take_along_axis(I, order, 1), np.take_along_axis(V, order, 1)
    return I, np.where(I >= 0, V, 0.0)


def rank_fusion(old, new, top=TOP):
    """Qiao et al.'s rank_fusion_minmax: min-max normalised scores of the old and the new system's lists, weights 0.5; ties by document"""
    (Io, Vo), (In, Vn) = old, new
    I_out, V_out = np.full((Io.shape[0], top), -1, np.int64), np.zeros((Io.shape[0], top))
    for r in range(Io.shape[0]):
        fused = {}
        for I, V in ((Io, Vo), (In, Vn)):
            s = {int(d): float(v) for d, v in zip(I[r], V[r]) if d >= 0}
            mn, rg = (min(s.values()), max(max(s.values()) - min(s.values()), 1e-9)) if s else (0.0, 1.0)
            for d, v in s.items():
                fused[d] = fused.get(d, 0.0) + 0.5 * (v - mn) / rg
        for c, (d, v) in enumerate(sorted(fused.items(), key=lambda x: (-x[1], x[0]))[:top]):
            I_out[r, c], V_out[r, c] = d, v
    return I_out, V_out


def lists(role, st, sessions, zs, rows):
    Ci, Cv = G["C"][role]
    return [(Ci[st, j, z][rows], Cv[st, j, z][rows]) for j in sessions for z in zs]


def fit(st, rows, old_role, sessions):
    """the Q-Q tail line on Z within `sessions` (the candidate lists hold every value of the top 50)"""
    A = np.concatenate([G["C"]["nn"][1][st, j, 1][rows] for j in sessions], 1)
    B = np.concatenate([G["C"][old_role][1][st, j, 1][rows] for j in sessions], 1)
    return M.qq_line(A, B)


def mapped(lsts, line):
    return [(i, np.where(i >= 0, M.apply_line(v, *line), 0.0)) for i, v in lsts]


def rank(name, st, S, s, rows):
    """(idx, val) of a system's top 100 for the query rows at stream st, switch S, session s; before the switch every system is OMV"""
    every, both = range(0, s + 1), (0, 1)
    if name == "OMV" or (name not in STATIC and s < S):
        return merge(lists("oo", st, every, both, rows))
    if name == "NMV":
        return merge(lists("nn", st, every, both, rows))
    if name == "CV-old":
        return merge(lists("no", st, every, both, rows))
    old, new = range(0, S), range(S, s + 1)
    if name == "CV-mixed":
        return merge(lists("no", st, old, both, rows) + lists("nn", st, new, both, rows))
    if name == "RepF":
        return merge(lists("fo", st, old, both, rows) + lists("fn", st, new, both, rows))
    if name == "RF":
        return rank_fusion(merge(lists("oo", st, old, both, rows) + lists("on", st, new, both, rows)), rank("CV-mixed", st, S, s, rows))
    r_c = lists("nn", st, old, (1,), rows) + lists("nn", st, new, both, rows)  # R = Z of the backlog + the new sessions, new encoding
    if name == "QQ-n":
        return merge(mapped(lists("no", st, old, (0,), rows), fit(st, rows, "no", old)) + r_c)
    if name == "QQ-f":
        return merge(mapped(lists("fo", st, old, (0,), rows), fit(st, rows, "fo", old)) + r_c)
    if name == "QQ-n'":  # nothing of the backlog re-encoded: Z within the new sessions calibrates
        return merge(mapped(lists("no", st, old, both, rows), fit(st, rows, "no", new)) + lists("nn", st, new, both, rows))
    raise ValueError(name)


# ---------------------------------------------------------------- HIS and SSL in the stream

def history(query_session, n_q):
    """HIS's past queries: the folds of merging.folds; a query of fold h uses the first 50 queries of the other fold that belong to session 0"""
    perm = np.random.default_rng(C.FOLD_SEED).permutation(n_q)
    parts = perm[::2], perm[1::2]
    fold = np.zeros(n_q, np.int64)
    fold[parts[1]] = 1
    return fold, {(st, h): parts[1 - h][query_session[st][parts[1 - h]] == 0][:C.HISTORY] for st in range(3) for h in (0, 1)}


def his_values(st, fold, role, parts_, V):
    out, x = np.zeros(V.shape), V.astype(np.float32)
    for h in (0, 1):
        sel = np.flatnonzero(fold == h)
        if len(sel):
            pools = [G["pools"][st, h, role, j, z] for j, z in parts_]
            cnt = sum(np.searchsorted(p, x[sel], side="right") for p in pools)
            out[sel] = cnt / max(sum(len(p) for p in pools), 1)
    return out


def ssl_lines(st, rows, cal):
    """per row merging.ssl_line on the whole calibration sample, from the merged old-side list of Z; when that list is full and holds fewer
    than 10 documents positive on both sides, the line is computed directly on every document of the sample"""
    I, V = merge([(G["C"]["no"][0][st, j, z][rows], G["C"]["no"][1][st, j, z][rows]) for j, z in cal])
    rr, cc = np.nonzero(I >= 0)
    sn = np.full(I.shape, np.nan)
    sn[rr, cc] = G["snew"](rows[rr], I[rr, cc])
    slope, icpt, has = np.ones(len(rows)), np.zeros(len(rows)), np.zeros(len(rows), bool)
    cal_docs = None
    for r in range(len(rows)):
        both = np.flatnonzero((I[r] >= 0) & (sn[r] > 0))
        if len(both) < 10 and (I[r] >= 0).all():
            if cal_docs is None:
                cal_docs = np.sort(np.concatenate([G["parts"][st][j][z] for j, z in cal]))
            line = M.ssl_line(*G["ssl_direct"](rows[r], cal_docs))
        elif len(both) < 3:
            line = None
        else:
            x, y = V[r, both[:10]], sn[r, both[:10]]
            a, b, _ = M.least_squares(x, y) if x.max() != x.min() else (0.0, 0.0, 0.0)
            line = (a, b) if a > 0 else None
        if line is not None:
            slope[r], icpt[r], has[r] = line[0], line[1], True
    return slope, icpt, has


def lit_rank(name, st, S, s, rows):
    """HIS-n and SSL-n on the index of QQ-n (R = Z of the backlog + the new sessions, O = the rest of the backlog); evaluated by position"""
    if s < S:
        return rank("OMV", st, S, s, rows)
    old, new = range(0, S), range(S, s + 1)
    r_parts, o_parts = [(j, 1) for j in old] + [(j, z) for j in new for z in (0, 1)], [(j, 0) for j in old]
    R = merge([(G["C"]["nn"][0][st, j, z][rows], G["C"]["nn"][1][st, j, z][rows]) for j, z in r_parts])
    O = merge([(G["C"]["no"][0][st, j, z][rows], G["C"]["no"][1][st, j, z][rows]) for j, z in o_parts])
    if name == "SSL-n":
        slope, icpt, has = ssl_lines(st, rows, [(j, 1) for j in old])
        Vr, Vo = R[1], np.where(has[:, None], slope[:, None] * O[1] + icpt[:, None], O[1])
    else:
        fold = G["fold"][rows]
        Vr, Vo = his_values(st, fold, "nn", r_parts, R[1]), his_values(st, fold, "no", o_parts, O[1])
    I = np.concatenate([R[0], O[0]], 1).astype(np.int64)
    Vv = np.concatenate([np.asarray(Vr, np.float64), np.asarray(Vo, np.float64)], 1)
    own = np.concatenate([np.broadcast_to(np.arange(R[0].shape[1]), R[0].shape), np.broadcast_to(np.arange(O[0].shape[1]), O[0].shape)], 1)
    valid, big = I >= 0, np.iinfo(np.int64).max
    order = np.lexsort((np.where(valid, I, big), np.where(valid, own, big), np.where(valid, -Vv, np.inf)), axis=1)[:, :TOP]
    I = np.take_along_axis(I, order, 1)
    return I, np.where(I >= 0, TOP - np.arange(TOP)[None, :], 0).astype(np.float64)


# ---------------------------------------------------------------- evaluation

def evaluate_job(args):
    import ir_measures
    from ir_measures import Success, nDCG
    st, name = args
    idx = G["idx"]
    q_ids, doc_ids, q_sess = idx["query_ids"], idx["doc_ids"], idx["query_session"][st]
    res = {}
    for S, s in ([(0, s) for s in range(5)] if name in STATIC else [(S, s) for S in (1, 2, 3, 4) for s in range(5)]):
        rows = np.flatnonzero(q_sess <= s)
        I, V = lit_rank(name, st, S, s, rows) if name in LIT else rank(name, st, S, s, rows)
        run = {q_ids[r]: {doc_ids[d]: float(v) for d, v in zip(I[k], V[k]) if d >= 0} for k, r in enumerate(rows)}
        out = {m: np.full(len(q_ids), np.nan, np.float32) for m in ("Success@5", "nDCG@10")}
        for m in out:
            out[m][rows] = 0.0
        pos = {q_ids[r]: r for r in rows}
        for x in ir_measures.evaluator([Success @ 5, nDCG @ 10], G["qrels"][st, s]).iter_calc({q: d for q, d in run.items() if d}):
            if x.query_id in pos:
                out["Success@5" if str(x.measure).startswith("Success") else "nDCG@10"][pos[x.query_id]] = x.value
        res.update({f"{m}|{name}|S{S}|s{s}": v for m, v in out.items()})
    return st, res


def run(old, new, workers):
    idx = data.stream_index()
    n, m = len(idx["doc_ids"]), len(idx["query_ids"])
    parts = part_indices(idx)
    Q, D = encodings(old, new)
    cand = {role: candidates(Q[qe][0], Q[qe][1], *D[de], parts, workers) for role, (qe, de) in ROLES.items()}
    systems = SYSTEMS + (LIT if old != "tiny" else ())
    G.update(idx=idx, C=cand, parts=parts, qrels={})
    for st in range(3):
        for s in range(5):
            merged = {}
            for j in range(s + 1):
                for q, docs in data.stream_qrels(st + 1, j).items():
                    merged.setdefault(q, {}).update(docs)
            G["qrels"][st, s] = merged
    if old != "tiny":  # HIS's pools and SSL's new-side scores need the vectors
        Dm = {side: sp.load_npz(D[side][0]).tocsr().astype(np.float32) for side in ("old", "new")}
        zrows = np.flatnonzero(idx["z"])
        zpos = np.full(n, -1, np.int64)
        zpos[zrows] = np.arange(len(zrows))
        Dz = {side: Dm[side][zrows] for side in Dm}
        fold, hist = history(idx["query_session"], m)
        rows_all = np.unique(np.concatenate([np.asarray(v, np.int64) for v in hist.values()]))
        at = {int(r): i for i, r in enumerate(rows_all)}
        pools = {}
        for role, (qe, de) in (("nn", ("new", "new")), ("no", ("new", "old"))):
            DT, batch = Dm[de].T.tocsr(), int(max(1, min(128, 1e8 // n)))
            Sx = np.empty((len(rows_all), n), np.float32)
            for b0 in range(0, len(rows_all), batch):
                Sx[b0:b0 + batch] = (Q[qe][0][rows_all[b0:b0 + batch]] @ DT).toarray()
            for (st, h), hr in hist.items():
                sub = Sx[[at[int(r)] for r in hr]]
                for j in range(5):
                    for z in (0, 1):
                        v = sub[:, parts[st][j][z]]
                        pools[st, h, role, j, z] = np.sort(v[v > 0].astype(np.float32))
            del Sx, DT
        Qn = Q["new"][0]

        def snew(q_rows, docs):
            zr, out = zpos[docs], np.empty(len(q_rows))
            for a in range(0, len(q_rows), 50_000):
                out[a:a + 50_000] = np.asarray(Qn[q_rows[a:a + 50_000]].multiply(Dz["new"][zr[a:a + 50_000]]).sum(1)).ravel()
            return out

        def ssl_direct(row, cal_docs):
            zr = zpos[cal_docs]
            return ((Dz["new"][zr] @ Qn[row].T).toarray().ravel().astype(np.float32), (Dz["old"][zr] @ Qn[row].T).toarray().ravel().astype(np.float32))

        G.update(fold=fold, pools=pools, snew=snew, ssl_direct=ssl_direct)
        del Dm
    acc = {st: {} for st in range(3)}
    with Pool(workers) as pool:
        for st, res in pool.imap_unordered(evaluate_job, [(st, name) for st in range(3) for name in systems]):
            acc[st].update(res)
    out = C.RESULTS / "stream" / f"{old}__{new}"
    out.mkdir(parents=True, exist_ok=True)
    for st in range(3):
        np.savez_compressed(out / f"stream{st + 1}.npz", query_ids=idx["query_ids"], query_session=idx["query_session"][st], **acc[st])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("old")
    ap.add_argument("new")
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    run(a.old, a.new, a.workers)
