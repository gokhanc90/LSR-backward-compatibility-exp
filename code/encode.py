"""Encode collections with the six models (lightning-ir, commit 637bfa6, checkpoint default lengths, fp32).

    python encode.py collection <name> [--models ...]   # documents in chunks of 20,000 (resumable) and the queries
    python encode.py fever-union [--models ...]         # FEVER and Climate-FEVER share one Wikipedia corpus: encoded once
    python encode.py pooled [--models ...]              # LoTTE pooled, assembled from the encodings of its five topics by text
    python encode.py stream [--models ...]              # the stream documents, assembled from the topic encodings; the stream queries
    python encode.py stream-st tiny|v3                  # sentence-transformers' encodings for Qiao et al.'s upgrade (other venv)

Output: data/encodings/<model>/<collection>/{docs.npz, doc_ids.txt, queries.npz, qids.txt}; data/encodings/<model>/stream/.
"""
import argparse
import os

import numpy as np
import scipy.sparse as sp

import config as C
import data

CHUNK, BATCH = 20_000, 32
SIX = ("v3", "v3-distil", "v2-distil", "webis", "os-v2", "unicoil")
TOPICS = ("science", "recreation", "technology", "lifestyle", "writing")  # the stream documents are "<topic><LoTTE id>"


def load_encoder(model):
    """lightning-ir's BiEncoderModule. A local snapshot (gated models) is aliased to its Hugging Face id, because lightning-ir picks the
    query-side configuration by checkpoint name."""
    import torch
    from lightning_ir import BiEncoderModule
    from lightning_ir.base import CHECKPOINT_MAPPING, POST_LOAD_CALLBACKS, STATE_DICT_KEY_MAPPING
    hf_id = C.MODELS[model][0]
    src = hf_id
    if model in C.LOCAL:
        src = str(C.MODELS_DIR / C.LOCAL[model])
        for table in (CHECKPOINT_MAPPING, STATE_DICT_KEY_MAPPING, POST_LOAD_CALLBACKS):
            if hf_id in table:
                table[src] = table[hf_id]
    module = BiEncoderModule(model_name_or_path=src)
    module.eval().to("cuda")
    torch.set_grad_enabled(False)
    return module


def encode(module, texts, side):
    """texts -> CSR (n, vocab) in input order; batches of 32, longest texts first; a batch that runs out of GPU memory is split in halves"""
    import torch
    from lightning_ir.data import IndexBatch, SearchBatch

    def forward(chunk, ids):
        with torch.inference_mode():
            if side == "query":
                emb = module.forward(SearchBatch(queries=chunk, query_ids=ids)).query_embeddings
            else:
                emb = module.forward(IndexBatch(doc_ids=ids, docs=chunk)).doc_embeddings
        return sp.csr_matrix(emb.embeddings.squeeze(1).float().cpu().numpy())

    def safe(chunk, ids):
        try:
            return forward(chunk, ids)
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            if len(chunk) == 1:
                raise
            h = len(chunk) // 2
            return sp.vstack([safe(chunk[:h], ids[:h]), safe(chunk[h:], ids[h:])]).tocsr()

    order = np.argsort([-len(t) for t in texts], kind="stable")
    blocks = [safe([texts[j] for j in order[i:i + BATCH]], [str(j) for j in order[i:i + BATCH]]) for i in range(0, len(texts), BATCH)]
    inverse = np.empty_like(order)
    inverse[order] = np.arange(len(order))
    return sp.vstack(blocks).tocsr()[inverse]


def save(path, m):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name[:-4] + ".tmp.npz")
    sp.save_npz(tmp, m.tocsr())
    os.replace(tmp, path)


def write_ids(path, ids):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(ids) + "\n")


def encode_docs(module, out, texts):
    """documents in chunks of CHUNK, each saved, so that an interrupted run resumes at the last finished chunk"""
    parts = []
    for c in range(0, len(texts), CHUNK):
        p = out / f"chunk_{c // CHUNK:05d}.npz"
        if not p.exists():
            save(p, encode(module, texts[c:c + CHUNK], "doc"))
        parts.append(p)
    D = sp.vstack([sp.load_npz(p) for p in parts]).tocsr()
    save(out / "docs.npz", D)
    for p in parts:
        p.unlink()
    return D


def encode_collection(model, name):
    out = C.ENC / model / name
    if (out / "queries.npz").exists():
        return
    d_ids, d_texts = data.load_docs(name)
    q_ids, q_texts, _ = data.load_queries(name)
    module = load_encoder(model)
    encode_docs(module, out, d_texts)
    write_ids(out / "doc_ids.txt", d_ids)
    save(out / "queries.npz", encode(module, q_texts, "query"))
    write_ids(out / "qids.txt", q_ids)


def encode_fever_union(model):
    """FEVER's documents in their order, then Climate-FEVER's documents that FEVER lacks, encoded once; each collection keeps its own
    document list (rows of the union) and its queries"""
    out = C.ENC / model / "fever-union"
    docs = {n: data.load_docs(n) for n in C.FEVER_UNION}
    seen = set(docs["fever"][0])
    extra = [i for i, d in enumerate(docs["climate-fever"][0]) if d not in seen]
    u_ids = docs["fever"][0] + [docs["climate-fever"][0][i] for i in extra]
    u_texts = docs["fever"][1] + [docs["climate-fever"][1][i] for i in extra]
    module = load_encoder(model)
    if not (out / "docs.npz").exists():
        encode_docs(module, out, u_texts)
        write_ids(out / "doc_ids.txt", u_ids)
    for n in C.FEVER_UNION:
        q_ids, q_texts, _ = data.load_queries(n)
        write_ids(C.ENC / model / n / "doc_ids.txt", docs[n][0])
        save(C.ENC / model / n / "queries.npz", encode(module, q_texts, "query"))
        write_ids(C.ENC / model / n / "qids.txt", q_ids)


def pooled_docs(model):
    """LoTTE pooled = the union of its five topics: each pooled document takes the row of the first topic document with the same text"""
    d_ids, d_texts = data.load_docs("lotte-pooled")
    where = {}
    for t, name in enumerate(C.POOLED_TOPICS):
        for r, text in enumerate(data.load_docs(name)[1]):
            where.setdefault(text, (t, r))
    tr = np.array([where[x] for x in d_texts], np.int64)
    mats = [sp.load_npz(C.ENC / model / name / "docs.npz").tocsr() for name in C.POOLED_TOPICS]
    offset = np.cumsum([0] + [m.shape[0] for m in mats[:-1]])
    return d_ids, sp.vstack(mats, format="csr")[offset[tr[:, 0]] + tr[:, 1]]


def assemble_pooled(model):
    d_ids, D = pooled_docs(model)
    out = C.ENC / model / "lotte-pooled"
    save(out / "docs.npz", D)
    write_ids(out / "doc_ids.txt", d_ids)
    q_ids, q_texts, _ = data.load_queries("lotte-pooled")
    save(out / "queries.npz", encode(load_encoder(model), q_texts, "query"))
    write_ids(out / "qids.txt", q_ids)


def assemble_stream_docs(model, idx):
    """the stream's document matrix in index order, from the encodings of the five LoTTE topics (test split)"""
    d_ids = idx["doc_ids"]
    topic_of = np.array([next(t for t in TOPICS if d.startswith(t)) for d in d_ids])
    blocks, order = [], []
    for t in TOPICS:
        base = C.ENC / model / f"lotte-{t}"
        pos = {x: i for i, x in enumerate(data.read_ids(base / "doc_ids.txt"))}
        rows = np.flatnonzero(topic_of == t)
        blocks.append(sp.load_npz(base / "docs.npz").tocsr()[np.array([pos[d[len(t):]] for d in d_ids[rows]], np.int64)])
        order.append(rows)
    M = sp.vstack(blocks).tocsr()
    inv = np.empty(len(d_ids), np.int64)
    inv[np.concatenate(order)] = np.arange(len(d_ids))
    return M[inv].astype(np.float32)


def stream_query_texts(idx):
    texts = {}
    for s in range(5):
        ids, tx = data.stream_queries(1, s)
        texts.update(zip(ids, tx))
    return [texts[q] for q in idx["query_ids"]]


def encode_stream(model):
    idx = data.stream_index()
    out = C.ENC / model / "stream"
    if not (out / "docs.npz").exists():
        save(out / "docs.npz", assemble_stream_docs(model, idx))
    if not (out / "queries.npz").exists():
        save(out / "queries.npz", encode(load_encoder(model), stream_query_texts(idx), "query").astype(np.float32))


def encode_stream_st(model):
    """Qiao et al.'s upgrade SPLADE-Tiny -> SPLADE-v3, encoded as they encode: sentence-transformers' SparseEncoder, default settings,
    batches of 32, weights <= 1e-7 dropped. SPLADE-Tiny: documents and queries; v3: queries (its documents are the lightning-ir ones)."""
    import pandas as pd
    from sentence_transformers import SparseEncoder
    idx = data.stream_index()
    enc = SparseEncoder(str(C.MODELS_DIR / C.LOCAL[model]), device="cuda")
    out = C.ENC / model / "stream-st"

    def to_csr(t, n):
        t = t.coalesce().cpu()
        i, v = t.indices().numpy(), t.values().numpy().astype(np.float32)
        keep = np.abs(v) > 1e-7
        m = sp.csr_matrix((v[keep], (i[0][keep], i[1][keep])), shape=(n, t.shape[1]), dtype=np.float32)
        m.sum_duplicates()
        m.sort_indices()
        return m

    texts = stream_query_texts(idx)
    save(out / "queries.npz", to_csr(enc.encode_query(texts, batch_size=BATCH, convert_to_sparse_tensor=True, show_progress_bar=False), len(texts)))
    if model == "tiny":
        doc_text = {}
        for s in range(5):
            f = pd.read_parquet(data.STREAM_SRC / "docs" / f"test_D1_{s}.parquet", columns=["docid", "text"])
            doc_text.update(zip(f["docid"].astype(str), f["text"]))
        parts = []
        for c in range(0, len(idx["doc_ids"]), 50_000):
            p = out / f"chunk_{c // 50_000:03d}.npz"
            if not p.exists():
                ids = idx["doc_ids"][c:c + 50_000]
                save(p, to_csr(enc.encode_document([doc_text[d] for d in ids], batch_size=BATCH, convert_to_sparse_tensor=True,
                                                   show_progress_bar=False), len(ids)))
            parts.append(p)
        save(out / "docs.npz", sp.vstack([sp.load_npz(p) for p in parts]).tocsr())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["collection", "fever-union", "pooled", "stream", "stream-st"])
    ap.add_argument("name", nargs="?")
    ap.add_argument("--models", nargs="+", default=list(SIX))
    a = ap.parse_args()
    if a.what == "stream-st":
        encode_stream_st(a.name)
    else:
        for m in a.models:
            {"collection": lambda: encode_collection(m, a.name), "fever-union": lambda: encode_fever_union(m),
             "pooled": lambda: assemble_pooled(m), "stream": lambda: encode_stream(m)}[a.what]()
