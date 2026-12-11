"""Collections, queries and relevance judgments.

    python data.py lsrb       # download lsr-benchmark's stored embeddings of the 11 models (compatibility map, development data)
    python data.py streams    # build the index of the LoTTE streams of MURR (download them first, see README.md)

Conventions: document text = title + " " + text; at most QUERY_CAP queries with a relevant document per collection, drawn with a fixed
seed in the order of the query file; the qrels of the kept queries.
"""
import json
import os
import subprocess
import sys
from collections import namedtuple
from pathlib import Path

import numpy as np
import scipy.sparse as sp

import config as C

Qrel = namedtuple("Qrel", "query_id doc_id relevance")
VOCAB = 30522  # bert-base-uncased, shared by every model here


def cap(queries, qrels):
    """queries [(id, text)] -> the ones with a relevant document, at most QUERY_CAP of them (seeded), and their qrels"""
    rel = {q.query_id for q in qrels if q.relevance > 0}
    qs = [(q, t) for q, t in queries if q in rel]
    if len(qs) > C.QUERY_CAP:
        keep = np.sort(np.random.default_rng(C.QUERY_SEED).choice(len(qs), C.QUERY_CAP, replace=False))
        qs = [qs[i] for i in keep]
    keep_ids = {q for q, _ in qs}
    return [q for q, _ in qs], [t for _, t in qs], [q for q in qrels if q.query_id in keep_ids]


# ---------------------------------------------------------------- BEIR, LoTTE, CQADupStack, ANTIQUE (ir_datasets) and Wikipedia (HF mirrors)

def irds_id(name):
    for table in (C.DEV, C.HELDOUT, C.POOLED, C.POOLED_TOPICS, C.FRESH):
        if name in table:
            return table[name]
    raise KeyError(name)


def wiki_files(name):
    from huggingface_hub import hf_hub_download
    repo = C.WIKI[name]
    get = lambda r, f: hf_hub_download(r, f, repo_type="dataset", revision=C.WIKI_REVISION[r])
    return (get(repo, "corpus/corpus-00000-of-00001.parquet"), get(repo, "queries/queries-00000-of-00001.parquet"),
            get(repo + "-qrels", "test.tsv"))


def load_docs(name):
    """-> (document ids, texts)"""
    if name in C.WIKI:
        import pyarrow.parquet as pq
        t = pq.read_table(wiki_files(name)[0], columns=["_id", "title", "text"])
        return ([str(x) for x in t.column("_id").to_pylist()],
                [f"{ti or ''} {tx}".strip() for ti, tx in zip(t.column("title").to_pylist(), t.column("text").to_pylist())])
    import ir_datasets
    ids, texts = [], []
    for d in ir_datasets.load(irds_id(name)).docs_iter():
        ids.append(d.doc_id)
        texts.append(f"{getattr(d, 'title', '') or ''} {d.text}".strip())
    return ids, texts


def load_queries(name):
    """-> (query ids, texts, qrels)"""
    if name in C.WIKI:
        import pyarrow.parquet as pq
        files = wiki_files(name)
        qrels = []
        with open(files[2], encoding="utf-8") as fh:
            assert fh.readline().rstrip("\n").split("\t")[:3] == ["query-id", "corpus-id", "score"]
            for line in fh:
                if line.strip():
                    q, d, s = line.rstrip("\n").split("\t")[:3]
                    qrels.append(Qrel(q, d, int(s)))
        t = pq.read_table(files[1], columns=["_id", "text"])
        return cap([(str(i), x) for i, x in zip(t.column("_id").to_pylist(), t.column("text").to_pylist())], qrels)
    import ir_datasets
    ds = ir_datasets.load(irds_id(name))
    return cap([(q.query_id, q.default_text()) for q in ds.queries_iter()], list(ds.qrels_iter()))


# ---------------------------------------------------------------- encodings on disk

def read_ids(path):
    return [x for x in Path(path).read_text().split("\n") if x]


def load_encoding(model, name, q_ids):
    """-> (document ids, documents CSR, queries CSR) of one model on one collection, float32. FEVER and Climate-FEVER take their rows
    from the encoding of the shared corpus."""
    d = C.ENC / model / name
    assert read_ids(d / "qids.txt") == list(q_ids), f"{model}/{name}: query ids differ from load_queries"
    ids = read_ids(d / "doc_ids.txt")
    if name in C.FEVER_UNION:
        u = C.ENC / model / "fever-union"
        pos = {x: i for i, x in enumerate(read_ids(u / "doc_ids.txt"))}
        D = sp.load_npz(u / "docs.npz").tocsr()[np.fromiter((pos[x] for x in ids), np.int64, len(ids))]
    else:
        D = sp.load_npz(d / "docs.npz").tocsr()
    Q = sp.load_npz(d / "queries.npz").tocsr()
    assert D.shape[0] == len(ids) and Q.shape[0] == len(q_ids)
    return ids, D.astype(np.float32), Q.astype(np.float32)


def load_upgrade(name, old, new):
    """-> (Qn, Qo, Dn, Do, document ids, query ids, qrels) of one upgrade on one collection"""
    if name in C.LSRB.values():
        return lsrb_upgrade(name, old, new)
    q_ids, _, qrels = load_queries(name)
    ids_o, Do, Qo = load_encoding(old, name, q_ids)
    ids_n, Dn, Qn = load_encoding(new, name, q_ids)
    assert ids_o == ids_n, "the two encodings list the documents in different orders"
    return Qn, Qo, Dn, Do, np.array(ids_o), np.array(q_ids), qrels


# ---------------------------------------------------------------- lsr-benchmark (stored embeddings of 11 models on 15 collections)

MANIFEST = C.DATA / "lsrb_manifest.json"


def lsrb_download():
    """lsr-benchmark's download-embeddings for every collection and model; the paths go to data/lsrb_manifest.json"""
    from lsr_benchmark.datasets import TIRA_DATASET_ID_TO_IR_DATASET_ID as IRDS
    cli = os.environ.get("LSRB", str(Path(sys.executable).parent / "lsr-benchmark"))
    man = json.loads(MANIFEST.read_text()) if MANIFEST.exists() else {}
    for tira_id in C.LSRB:
        for emb in C.LSRB_MODELS:
            if man.get(tira_id, {}).get(emb):
                continue
            res = subprocess.run([cli, "download-embeddings", "--dataset", IRDS[tira_id], "--embedding", emb], capture_output=True, text=True,
                                 env={**os.environ, "TIRA_CACHE_DIR": str(C.TIRA_CACHE)})
            lines = [x for x in res.stdout.strip().splitlines() if x.strip()]
            path = lines[-1].strip() if lines else ""
            ok = res.returncode == 0 and Path(path, "doc", "doc-embeddings.npz").exists()
            print(f"{'OK ' if ok else 'ERR'} {tira_id} {emb} {path if ok else res.stderr.strip()[-300:]}", flush=True)
            if ok:
                man.setdefault(tira_id, {})[emb] = path
                MANIFEST.parent.mkdir(parents=True, exist_ok=True)
                MANIFEST.write_text(json.dumps(man, indent=1))


def lsrb_dir(short, model):
    tira = {s: t for t, s in C.LSRB.items()}[short]
    emb = {s: e for e, s in C.LSRB_MODELS.items()}[model]
    return Path(json.loads(MANIFEST.read_text())[tira][emb])


def lsrb_queries(short):
    """-> (query ids with a relevant document, in the order of v3's query file; qrels). The Web, Misinfo and Robust04 subsamples are private on
    TIRA, so their topics and qrels come from ir_datasets' original collections."""
    import ir_datasets
    import lsr_benchmark
    from lsr_benchmark.datasets import TIRA_DATASET_ID_TO_IR_DATASET_ID as IRDS
    tira = {s: t for t, s in C.LSRB.items()}[short]
    try:
        lsr_benchmark.register_to_ir_datasets(tira)
        qrels = list(ir_datasets.load(f"lsr-benchmark/{tira}").qrels_iter())
    except ValueError as e:
        if "private" not in str(e):
            raise
        qrels = list(ir_datasets.load(IRDS[tira]).qrels_iter())
    rel = {q.query_id for q in qrels if q.relevance > 0}
    return [q for q in read_ids(lsrb_dir(short, "v3") / "query" / "query-ids.txt") if q in rel], qrels


def lsrb_side(short, model, side, ids):
    """one model's stored embeddings of one side ('doc' or 'query'), rows reordered to `ids`"""
    d = lsrb_dir(short, model) / side
    own = read_ids(d / f"{side}-ids.txt")
    z = np.load(d / f"{side}-embeddings.npz")
    m = sp.csr_matrix((z["data"].astype(np.float32), z["indices"], z["indptr"]), shape=(len(z["indptr"]) - 1, VOCAB))
    pos = {x: i for i, x in enumerate(own)}
    return m[[pos[x] for x in ids]]


def lsrb_upgrade(short, old, new):
    q_ids, qrels = lsrb_queries(short)
    d_ids = read_ids(lsrb_dir(short, "v3") / "doc" / "doc-ids.txt")
    return (lsrb_side(short, new, "query", q_ids), lsrb_side(short, old, "query", q_ids), lsrb_side(short, new, "doc", d_ids),
            lsrb_side(short, old, "doc", d_ids), np.array(d_ids), np.array(q_ids), qrels)


# ---------------------------------------------------------------- the LoTTE streams of MURR

STREAM_SRC = C.DATA / "lotte-streams-for-murr"
STREAM_IDX = C.DATA / "streams_index"


def stream_qrels(st, s):
    """{query id: {doc id: relevance}} of session s of stream st (1..3), as Qiao et al. read them"""
    out = {}
    for line in (STREAM_SRC / "qrels" / f"test_D{st}_{s}.qrels").read_text().splitlines():
        parts = line.strip().split()
        if len(parts) >= 4:
            out.setdefault(parts[0], {})[parts[2]] = int(parts[3])
    return out


def stream_queries(st, s):
    rows = [json.loads(x) for x in (STREAM_SRC / "queries" / f"test_D{st}_{s}.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
    return [str(r["query_id"]) for r in rows], [r["text"] for r in rows]


def build_stream_index():
    """documents and queries sorted by id, the session of each in each of the three streams, and the calibration sample Z (10%)"""
    import pandas as pd
    STREAM_IDX.mkdir(parents=True, exist_ok=True)
    frames = {st: pd.concat([pd.read_parquet(STREAM_SRC / "docs" / f"test_D{st}_{s}.parquet", columns=["docid"]).assign(session=s)
                             for s in range(5)], ignore_index=True) for st in (1, 2, 3)}
    for f in frames.values():
        f["docid"] = f["docid"].astype(str)
    doc_ids = np.sort(frames[1]["docid"].unique())
    doc_session = np.stack([pd.Series(f["session"].values, index=f["docid"].values).reindex(doc_ids).values.astype(np.int8)
                            for f in frames.values()])
    q_sess = {st: {q: s for s in range(5) for q in stream_queries(st, s)[0]} for st in (1, 2, 3)}
    query_ids = np.sort(np.array(list(q_sess[1])))
    query_session = np.stack([np.array([q_sess[st][q] for q in query_ids], np.int8) for st in (1, 2, 3)])
    assert len(doc_ids) == C.STREAM_DOCS and len(query_ids) == C.STREAM_QUERIES
    z = np.zeros(len(doc_ids), bool)
    z[np.sort(np.random.default_rng(C.Z_SEED).choice(len(doc_ids), int(round(0.10 * len(doc_ids))), replace=False))] = True
    (STREAM_IDX / "doc_ids.txt").write_text("\n".join(doc_ids))
    (STREAM_IDX / "query_ids.txt").write_text("\n".join(query_ids))
    np.save(STREAM_IDX / "doc_session.npy", doc_session)
    np.save(STREAM_IDX / "query_session.npy", query_session)
    np.save(STREAM_IDX / "z.npy", z)


def stream_index():
    """-> dict(doc_ids, doc_session (3, N), query_ids, query_session (3, M), z (N,))"""
    return dict(doc_ids=np.array((STREAM_IDX / "doc_ids.txt").read_text().split("\n")), doc_session=np.load(STREAM_IDX / "doc_session.npy"),
                query_ids=np.array((STREAM_IDX / "query_ids.txt").read_text().split("\n")),
                query_session=np.load(STREAM_IDX / "query_session.npy"), z=np.load(STREAM_IDX / "z.npy"))


if __name__ == "__main__":
    {"lsrb": lsrb_download, "streams": build_stream_index}[sys.argv[1]]()
