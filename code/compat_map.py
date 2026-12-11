"""The compatibility map (Section 5.1): every new query encoder on every old index, for the 11 models whose embeddings lsr-benchmark stores
for its 15 collections; and a check of our retrieval pipeline against Qiao et al.'s Table 1.

    python compat_map.py map      # -> results/map/<collection>.npz: "ndcg|<index model>|<query model>" per query (index = query: OMV = NMV)
    python compat_map.py qiao     # -> results/map/qiao_table1.json (needs NFCorpus and SciFact encoded with v3, v3-distil, v3-doc, v3-lex)
"""
import json
import sys

import numpy as np

import config as C
import data
import merging as M

MODELS = list(C.LSRB_MODELS.values())
QIAO_TABLE1 = {  # (query model, index model) -> nDCG@10 x 100 on (NFCorpus, SciFact), Qiao et al. (SIGIR 2026), Table 1
    ("v3", "v3"): (36.3, 71.6), ("v3-distil", "v3-distil"): (35.5, 69.2), ("v3", "v3-distil"): (35.4, 70.2), ("v3-doc", "v3-doc"): (34.9, 70.7),
    ("v3", "v3-doc"): (34.4, 67.2), ("v3-lex", "v3-lex"): (35.3, 72.8), ("v3", "v3-lex"): (35.3, 71.0)}


def run_map(short):
    q_ids, qrels = data.lsrb_queries(short)
    d_ids = np.array(data.read_ids(data.lsrb_dir(short, "v3") / "doc" / "doc-ids.txt"))
    Q = {m: data.lsrb_side(short, m, "query", q_ids) for m in MODELS}
    D = {m: data.lsrb_side(short, m, "doc", d_ids) for m in MODELS}
    ev = M.Evaluator(qrels, {"ndcg": "nDCG@10"})
    out = {}
    for o in MODELS:
        DT = D[o].T.tocsr()
        for n in MODELS:
            run, _ = M.topk((Q[n] @ DT).toarray(), d_ids)
            res = ev({q_ids[r]: docs for r, docs in run.items()})["ndcg"]
            out[f"ndcg|{o}|{n}"] = np.array([res[q] for q in q_ids])
    (C.RESULTS / "map").mkdir(parents=True, exist_ok=True)
    np.savez_compressed(C.RESULTS / "map" / f"{short}.npz", qids=np.array(q_ids), **out)


def qiao():
    rows = []
    for (qm, dm), target in QIAO_TABLE1.items():
        for name, tgt in zip(("nfcorpus", "scifact"), target):
            q_ids, _, qrels = data.load_queries(name)
            ids, D, _ = data.load_encoding(dm, name, q_ids)
            Q = data.load_encoding(qm, name, q_ids)[2]
            run, _ = M.topk((Q @ D.T.tocsr()).toarray(), np.array(ids))
            res = M.Evaluator(qrels, {"ndcg": "nDCG@10"})({q_ids[r]: v for r, v in run.items()})["ndcg"]
            rows.append(dict(query=qm, index=dm, dataset=name, ours=round(100 * float(np.mean(list(res.values()))), 2), qiao=tgt))
    (C.RESULTS / "map").mkdir(parents=True, exist_ok=True)
    (C.RESULTS / "map" / "qiao_table1.json").write_text(json.dumps(dict(rows=rows), indent=1))


if __name__ == "__main__":
    if sys.argv[1] == "map":
        for s in C.LSRB.values():
            run_map(s)
    else:
        qiao()
