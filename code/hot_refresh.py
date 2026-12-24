"""The hot refresh (Sections 3 and 4): every system of a setting for one collection, upgrade and draw, per query.

    python hot_refresh.py <setting> [--collections ...] [--draws ...] [--workers 8]      # settings: config.SETTINGS

Writes results/<setting>/<draw>/<collection>/<old>__<new>.npz with, per query:
  ndcg|<system>, r100|<system>              nDCG@10 and R@100; merged systems as <system>:<f>, static ones (draw0 only) without a stage
  top10R|<system>:<f>                       the share of the top 10 that comes from R
  pred:<f>, ratio                           the share predicted from C alone (Section 5.1) and the tail ratio of QQ-n's line on C
  base, lost|<system>:0.10 (draw0)          relevant documents in OMV's top 10, and how many of them the system no longer ranks in its top 10
  cost|..., pool|..., index:<f>, old_copy   postings and storage (held-out setting, draw0)
"""
import argparse
import os
import time
import traceback
from multiprocessing import Pool

import numpy as np

import config as C
import data
import merging as M

SOURCES = {"new": ("n", "n"), "cv": ("n", "o"), "omv": ("o", "o"), "fused": ("f", "o"), "rev": ("o", "n")}  # (query, document encoding)
STATIC = {"OMV": "omv", "NMV": "new", "CV": "cv", "fusion": "fused", "REV": "rev"}
LINES = {  # system -> (score of R, score of O, line fitted on C)
    "naive": ("new", "cv", None), "QQ-n": ("new", "cv", "qq"), "QQ-o": ("new", "omv", "qq"), "QQ-f": ("new", "fused", "qq"),
    "QQ-oo": ("rev", "omv", "qq"), "naive-oo": ("rev", "omv", None), "raw-o": ("new", "omv", None),
    "QQ-n-paired": ("new", "cv", "paired"), "QQ-n@global": ("new", "cv", "global"), "QQ-f@full": ("new", "fused", "full"),
}
STANDARD = {"RRF-n": "RRF", "MM-n": "MM", "Z-n": "Z"}  # O ranked under the new query
LITERATURE = {"SAFE-n": ("SAFE", "cv"), "SUM-n": ("SUM", "cv"), "SSL-n": ("SSL", "cv"), "SSL-f": ("SSL", "fused"),
              "HIS-n": ("HIS", "cv"), "HIS-f": ("HIS", "fused")}
TMC = {"TMC-n": "cv", "TMC-f": "fused"}  # score of O; mapped by merging.Tmc


def run(setting, draw, Qn, Qo, Dn, Do, d_ids, q_ids, qrels, exclude_self):
    """-> {key: per-query array} for one collection, upgrade and draw"""
    _, _, stages, systems = C.SETTINGS[setting]
    N, n_q = Do.shape[0], len(q_ids)
    sample, sets = M.order_sets(Do, setting, C.DRAWS[draw], stages) if setting in ("topic", "longest") else M.refresh_sets(N, C.DRAWS[draw], stages)
    tmc = {(s, f): M.Tmc(f) for s in TMC if s in systems for f in stages}
    arrival = np.random.default_rng(C.ARRIVAL_SEED).permutation(n_q)  # the queries are processed in this order; only TMC depends on it
    static = STATIC if draw == "draw0" else {}
    lines = {s: LINES[s] for s in systems if s in LINES}
    standard = {s: STANDARD[s] for s in systems if s in STANDARD}
    stale = [(f"{s[:5]}@{f0:.2f}:{f1:.2f}", s[:5], f0, f1) for s in systems if s.endswith("@stale") for f0, f1 in C.STALE]  # HIS-x@<built>:<used>
    literature = {s: LITERATURE[s] for s in LITERATURE if s in systems or s in {base for _, base, _, _ in stale}}
    Q = {"n": Qn, "o": Qo, "f": (0.5 * (Qo + Qn)).tocsr()}
    DT = {"n": Dn.T.tocsr(), "o": Do.T.tocsr()}
    need = set(static.values()) | {"new", "cv"} | {v[0] for v in lines.values()} | {v[1] for v in lines.values()} | {v[1] for v in literature.values()} | {TMC[s] for s, _ in tmc}
    pos = {d: i for i, d in enumerate(d_ids)} if exclude_self else {}
    ev = M.Evaluator(qrels)
    rel = {}
    for r in qrels:
        if r.relevance > 0:
            rel.setdefault(r.query_id, set()).add(r.doc_id)
    acc, top10 = {}, {}

    def score(rows, srcs):
        S = {s: (Q[SOURCES[s][0]][rows] @ DT[SOURCES[s][1]]).toarray() for s in sorted(srcs)}
        for i, q in enumerate(q_ids[rows]):  # BEIR's ignore_identical_ids
            j = pos.get(q)
            if j is not None:
                for m in S.values():
                    m[i, j] = 0.0
        return S

    def sink(name, qb, run_, tops, R):
        for short, vals in ev(run_).items():
            acc.setdefault(f"{short}|{name}", {}).update(vals)
        if R is not None:
            acc.setdefault(f"top10R|{name}", {}).update({q: float(R[t[:10]].mean()) if len(t) else np.nan for q, t in zip(qb, tops)})
            if draw == "draw0" and name.endswith(":0.10"):
                acc.setdefault(f"lost|{name}", {}).update({q: sum(d not in {x for x, _ in run_[q][:10]} for d in top10["OMV"][q]) for q in qb})

    # HIS: pools of the past queries' scores, per fold and stage; one line per fold for QQ-n@global
    fold, hist = M.folds(n_q)
    pools, glob = {}, {}
    his_src = sorted({src for s, (m, src) in literature.items() if m == "HIS"})
    if his_src:
        parts = {}
        for h, rows in enumerate(hist):
            rows = np.asarray(rows)
            for b0 in range(0, len(rows), 8):
                S = score(rows[b0:b0 + 8], {"new"} | set(his_src))
                for f, R in sets.items():
                    for i in range(S["new"].shape[0]):
                        s = S["new"][i][R]
                        parts.setdefault((h, f, "new"), []).append(s[s > 0])
                        for src in his_src:
                            s = S[src][i][~R]
                            parts.setdefault((h, f, src), []).append(s[s > 0])
        pools = {k: np.sort(np.concatenate(v)) for k, v in parts.items()}
    if "QQ-n@global" in lines:
        for h, rows in enumerate(hist):
            S = score(np.asarray(rows), {"new", "cv"})
            glob[h] = M.pooled_line(S["new"][:, sample], S["cv"][:, sample])

    batch = int(max(1, min(128, 1e8 // max(N, 1))))
    for b0 in range(0, n_q, batch):
        rows = arrival[b0:b0 + batch]
        qb = list(q_ids[rows])
        S = score(rows, need)
        for name, src in static.items():
            run_, tops = M.topk(S[src], d_ids)
            run_ = {qb[i]: v for i, v in run_.items()}
            if name == "OMV":
                top10["OMV"] = {q: [d for d, _ in run_[q][:10] if d in rel.get(q, ())] for q in qb}
                acc.setdefault("base", {}).update({q: len(top10["OMV"][q]) for q in qb})
            sink(name, qb, run_, tops, None)
        A, B = S["new"][:, sample], S["cv"][:, sample]
        for f, p in M.share_predictions(A, B, N, stages).items():
            acc.setdefault(f"pred:{f:.2f}", {}).update(dict(zip(qb, p)))
        acc.setdefault("ratio", {}).update(dict(zip(qb, M.tail_ratio(A, B))))
        # the old-side scores of O, mapped by each system's line
        mapped = {}
        for name, (r_src, o_src, ln) in lines.items():
            if ln is None:
                mapped[name] = S[o_src]
                continue
            if ln == "qq":
                al, be = M.qq_line(S[r_src][:, sample], S[o_src][:, sample])
            elif ln == "full":
                al, be = M.qq_line(S[r_src][:, sample], S[o_src][:, sample], K=len(sample) + 1)
            elif ln == "paired":
                al, be = M.paired_line(S[r_src][:, sample], S[o_src][:, sample])
            else:
                al, be = (np.array([glob[fold[i]][k] for i in rows]) for k in (0, 1))
            mapped[name] = M.apply_line(S[o_src], al, be)
        ssl = {src: [M.ssl_line(S["new"][i][sample], S[src][i][sample]) for i in range(len(qb))]
               for src in {src for m, src in literature.values() if m == "SSL"}}
        for f in stages:
            R = sets[f]
            n_r = int(R.sum())
            for name, (r_src, _, _) in lines.items():
                run_, tops = M.topk(np.where(R[None, :], S[r_src], mapped[name]), d_ids)
                sink(f"{name}:{f:.2f}", qb, {qb[i]: v for i, v in run_.items()}, tops, R)
            if not (standard or literature):
                continue
            lists_r = [M.ranked(S["new"][i], R, d_ids) for i in range(len(qb))]
            lists_o = {src: [M.ranked(S[src][i], ~R, d_ids) for i in range(len(qb))] for src in {v[1] for v in literature.values()} | {"cv"}}
            for name in (s for s, g in tmc if g == f):
                al, be = zip(*(tmc[name, f].line(S["new"][i][lists_r[i]].astype(np.float64), S[TMC[name]][i][lists_o[TMC[name]][i]].astype(np.float64))
                               for i in range(len(qb))))
                run_, tops = M.topk(np.where(R[None, :], S["new"], M.apply_line(S[TMC[name]], np.array(al), np.array(be))), d_ids)
                sink(f"{name}:{f:.2f}", qb, {qb[i]: v for i, v in run_.items()}, tops, R)
            for name, method in standard.items():
                run_, tops = {}, []
                for i, q in enumerate(qb):
                    top, val = M.standard_merge(method, S["new"][i], S["cv"][i], lists_r[i], lists_o["cv"][i], n_r, N - n_r, d_ids)
                    run_[q] = [(d_ids[j], float(v)) for j, v in zip(top, val)]
                    tops.append(top)
                sink(f"{name}:{f:.2f}", qb, run_, tops, R)
            curves = [M.safe_curve(S["new"][i][sample], N - n_r, len(sample)) for i in range(len(qb))] if "SAFE-n" in literature else None
            merges = [(name, method, src, f) for name, (method, src) in literature.items() if name in systems]
            merges += [(st_name, "HIS", LITERATURE[base][1], f0) for st_name, base, f0, f1 in stale if f1 == f]
            for name, method, src, f_pool in merges:
                run_, tops = {}, []
                for i, q in enumerate(qb):
                    idx_r, idx_o = lists_r[i], lists_o[src][i]
                    val_r, raw_o = S["new"][i][idx_r].astype(np.float64), S[src][i][idx_o].astype(np.float64)
                    if method == "SAFE":
                        c = curves[i]
                        val_o = raw_o if c is None else c[1] * M.FORMS[c[0]](np.arange(1, len(idx_o) + 1, dtype=np.float64)) + c[2]
                    elif method == "SSL":
                        line = ssl[src][i]
                        val_o = raw_o if line is None else line[0] * raw_o + line[1]
                    elif method == "SUM":
                        val_r, val_o = M.sum_values(val_r), M.sum_values(raw_o)
                    else:
                        h = fold[rows[i]]
                        val_r = M.his_values(pools[h, f_pool, "new"], S["new"][i][idx_r])
                        val_o = M.his_values(pools[h, f_pool, src], S[src][i][idx_o])
                    top = M.literature_merge(idx_r, val_r, idx_o, val_o, d_ids)
                    run_[q] = [(d_ids[j], float(len(top) - k)) for k, j in enumerate(top)]
                    tops.append(top)
                sink(name if "@" in name else f"{name}:{f:.2f}", qb, run_, tops, R)
    out = {k: np.array([v[q] for q in q_ids], dtype=np.float64) for k, v in acc.items()}
    if setting == "heldout" and draw == "draw0":
        out.update(postings(Qn, Qo, Dn, Do, sets, sample, hist))
    return out


def postings(Qn, Qo, Dn, Do, sets, sample, hist):
    """query-time work as postings touched (sum over the query's active terms of the term's document frequency in each part traversed) and
    the size of the index in postings; HIS's pools as the number of positive past scores they hold"""
    df = lambda D, mask: np.asarray((D[np.flatnonzero(mask)] > 0).sum(0)).ravel().astype(np.float64)
    act = lambda Q: (Q > 0).astype(np.float64)
    An, Af = act(Qn), act((0.5 * (Qo + Qn)).tocsr())
    on = lambda A, D, mask: np.asarray(A @ df(D, mask)).ravel()
    Cm = np.zeros(Do.shape[0], bool)
    Cm[sample] = True
    out = {"old_copy": np.array([(Do[sample] > 0).sum()], np.float64)}
    DnT, DoT = Dn.T.tocsr(), Do.T.tocsr()
    for f, R in sets.items():
        k = f"{f:.2f}"
        naive = on(An, Dn, R) + on(An, Do, ~R)
        out[f"cost|HIS-n:{k}"] = naive
        out[f"cost|QQ-n:{k}"] = naive + on(An, Do, Cm)
        out[f"cost|QQ-f:{k}"] = on(An, Dn, R) + on(Af, Do, ~R) + on(Af, Do, Cm)
        out[f"index:{k}"] = np.array([(Dn[np.flatnonzero(R)] > 0).sum() + (Do[np.flatnonzero(~R)] > 0).sum()], np.float64)
        pool = []
        for rows in hist:
            rows, cnt = np.asarray(rows), 0
            for b0 in range(0, len(rows), 8):
                for Qx, DTx, mask in ((Qn, DnT, R), (Qn, DoT, ~R)):
                    Sx = (Qx[rows[b0:b0 + 8]] @ DTx).tocsr()
                    cnt += int(mask[Sx.indices[Sx.data > 0]].sum())
            pool.append(cnt)
        out[f"pool|HIS-n:{k}"] = np.array(pool, np.float64)
    return out


def job(args):
    setting, draw, name, old, new = args
    path = C.RESULTS / setting / draw / name / f"{old}__{new}.npz"
    if path.exists():
        return f"{path}: exists"
    try:
        t0 = time.time()
        Qn, Qo, Dn, Do, d_ids, q_ids, qrels = data.load_upgrade(name, old, new)
        out = run(setting, draw, Qn, Qo, Dn, Do, d_ids, q_ids, qrels, name in C.SELF_EXCLUDED)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name[:-4] + ".tmp.npz")
        np.savez_compressed(tmp, qids=q_ids, docs=np.array([len(d_ids)]), **out)
        os.replace(tmp, path)
        return f"{path}: {time.time() - t0:.0f} s"
    except Exception:
        return f"FAILED {path}\n{traceback.format_exc()}"


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("setting", choices=list(C.SETTINGS))
    ap.add_argument("--collections", nargs="+")
    ap.add_argument("--draws", nargs="+")
    ap.add_argument("--upgrades", nargs="+", help="e.g. v3-distil__v3")
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    colls, draws, _, _ = C.SETTINGS[a.setting]
    upgrades = C.NO_UNICOIL if a.setting == "pooled" else C.UPGRADES  # the pooled vectors of unicoil cannot be checked (README.md)
    upgrades = [(o, w) for o, w in upgrades if not a.upgrades or f"{o}__{w}" in a.upgrades]
    jobs = [(a.setting, d, n, o, w) for d in (a.draws or draws) for n in (a.collections or colls) for o, w in upgrades]
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    with Pool(a.workers) as pool:
        for msg in pool.imap_unordered(job, jobs):
            print(msg, flush=True)
