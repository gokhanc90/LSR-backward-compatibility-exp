# Upgrading learned sparse retrievers during re-encoding

This repository holds the code of the paper *Upgrading Learned Sparse Retrievers During Re-Encoding: Calibrating the
Mixed Index and Switching the Query Encoder Late*. From the public data, it reproduces Tables 2 to 6, the data of
Figures 2 to 6 and most numbers of the text (Table 1 is the notation, Figure 1 a drawing).

Some checks that only the text reports are not included: ZR; percentile rank, SAFE, sum normalization, TMC, QQ-oo and
the two other orders on the development data; the line fitted without the old copy of C; the 5% sample and other values
of K; NQ and LoTTE science, and SSL and the fused query on the pooled LoTTE collection; the share of queries for which
SSL keeps the raw scores; the growth of the score difference toward the top (Section 5.1); whether the fresh forums
share documents with LoTTE (Section 6); and, in the stream, QQ-oo, HIS-f and SSL-f, and QQ-f with the sample from the
arriving documents. Some further numbers of the text follow from the stored per-query results, but `paper.py` does not
print them.

## What reproduces what

| Paper | Script | Output |
|---|---|---|
| Sections 3 and 4: the calibrated merge, its rivals and the share model | `code/merging.py` | (functions) |
| Sections 5.1 and 5.3, Figure 2: the new query on the old index and the old query on the new index | `code/compat_map.py map` | `results/map/` |
| Section 5.1: our pipeline against Qiao et al.'s Table 1 | `code/compat_map.py qiao` | `results/map/qiao_table1.json` |
| Sections 3.1, 4, 5.1 to 5.3, 5.5 and 6, Figures 3 to 5, Tables 2 to 4: the hot refresh | `code/hot_refresh.py dev`, `lsrb`, `heldout`, `topic`, `longest`, `pooled`, `fresh` | `results/<setting>/` |
| Sections 4, 5.4 and 6, Table 5: the Wikipedia collections | `code/hot_refresh.py wiki` | `results/wiki/` |
| Section 5.4, Figure 6, Table 6: the streaming protocol | `code/stream.py <old> <new>` | `results/stream/` |
| Tables 2 to 6, the data of Figures 2 to 6 and most numbers of the text | `code/paper.py` | `paper/` |

`paper.py` writes `paper/table2.csv` to `table6.csv`, `paper/figure2.csv` to `figure6.csv` (the plotted values) and
`paper/text.csv` (the numbers of the text, one row each with its section, a description and, where the text gives one,
the 95% interval).

## Files

- `config.py`: the settings of the experiments: models and their revisions, the six upgrades, the collections, the
  seeds, the constants of the method, and the systems run in each setting.
- `data.py`: collections, queries and relevance judgments (ir_datasets, the BEIR authors' Hugging Face mirrors,
  lsr-benchmark, the LoTTE streams).
- `encode.py`: encoding with lightning-ir; sentence-transformers for Qiao et al.'s upgrade.
- `merging.py`: the method and its rivals: the refresh state, ranking, the Q-Q tail line, the standard and literature
  merges, the share model.
- `hot_refresh.py`: the hot-refresh experiment; one run is one collection, upgrade and draw. The settings `topic` and
  `longest` re-encode the held-out collections in the two other orders of Table 3.
- `stream.py`: the streaming protocol of Qiao et al. with exact retrieval.
- `compat_map.py`: the compatibility map of the 11 lsr-benchmark models; the check against Qiao et al.'s Table 1.
- `stats.py`: the collection-stratified paired bootstrap, Holm's correction, the random-effects interval, URisk and TRisk.
- `paper.py`: the tables, the data of the figures and the numbers of the text.
- `qiao_stream_values.json`: Qiao et al.'s published values of their streaming protocol (Success@5), against which our
  reproduction of the protocol is checked.

The code uses the paper's names. Static systems: OMV (old query, old index), NMV (new query, new index), CV (new query,
old index), REV (old query, new index) and fusion (the mean of the two queries on the old index). Merges: naive, QQ-n,
QQ-o, QQ-f, QQ-oo, naive-oo, raw-o, RRF-n, MM-n (min-max), Z-n (z-score), SAFE-n, SUM-n (sum normalization), SSL-n,
SSL-f, HIS-n, HIS-f, TMC-n and TMC-f; the suffix names the query that scores the old part. QQ-n@global and QQ-f@full are
the variants of the line in Section 5.5. QQ-n-paired (a paired regression) and HIS-x@a:b (HIS with the pool of stage a
used at stage b) are further checks that the paper does not report. A merge is stored as `<system>:<f>`, for example
`ndcg|QQ-n:0.10`. In `results/stream/`, CV-old is CV, CV-mixed the mixed index, RF and RepF rank and representation
fusion, and QQ-n' is QQ-n with the sample from the arriving documents. The keys there are
`<measure>|<system>|S<switch>|s<session>`.

## Environment

Linux (`stream.py` needs forked worker processes), Python 3.11, one NVIDIA GPU with 16 GB and CUDA 12.4, and 125 GB of
RAM (the largest Wikipedia pair needs about 40 GB).
`requirements.txt` pins every package of the main environment, among them torch 2.6.0+cu124, transformers 4.57.6,
lightning-ir at commit `637bfa6` (the commit lsr-benchmark's embeddings were made with), lsr-benchmark at commit
`fd5b3fd`, ir_datasets 0.6.3 and ir_measures 0.4.3. `requirements-st.txt` is a second environment with
sentence-transformers 5.7.0, used only to encode Qiao et al.'s upgrade as they encode it.

```
python3.11 -m venv .venv
.venv/bin/pip install --extra-index-url https://download.pytorch.org/whl/cu124 -r requirements.txt
python3.11 -m venv .venv-st
.venv-st/bin/pip install --extra-index-url https://download.pytorch.org/whl/cu124 -r requirements-st.txt
```

## Models

| Short name | Hugging Face id | Revision |
|---|---|---|
| v3 | `naver/splade-v3` (gated) | `fdfeceb91d7b9de7985b38addd3ba9f53a59a355` |
| v3-distil | `naver/splade-v3-distilbert` | `2db06b86d65e316e2ca9907aa1aa8be6f8c4e739` |
| v2-distil | `naver/splade_v2_distil` | `b5e5ebfb992c31a99ba3be148fb9d841f5c6d6a1` |
| webis | `webis/splade` | `917217a7991182ffa816b5ca1435f91720a98610` |
| os-v2 | `opensearch-project/opensearch-neural-sparse-encoding-v2-distill` | `269e6638b2c4f648996691f6d751495285d8f330` |
| unicoil | `castorini/unicoil-noexp-msmarco-passage` | `5e81be56f0ab665168ca8a5fbbedf27888989028` |
| tiny | `rasyosef/splade-tiny` | `7391972eac4411e33efff5fad27b886ec97895c0` |
| v3-doc, v3-lex | `naver/splade-v3-doc`, `naver/splade-v3-lexical` (gated) | `763c8c2d6402d5ee6557c87b57bd4f9750098951`, `4a02d9704d7b460f0cc6c714c5309d07d1923cfb` |

The gated models and SPLADE-Tiny are read from local snapshots in `models/` (or `$MODELS_DIR`), for example
`huggingface-cli download naver/splade-v3 --revision fdfeceb91d7b9de7985b38addd3ba9f53a59a355 --local-dir
models/splade-v3` (from the repository root) after accepting the model's terms; likewise `models/splade-v3-doc`,
`models/splade-v3-lexical` and `models/splade-tiny`. lightning-ir downloads the other models. The revisions are the ones
that the study used. The code does not enforce them (it passes only the id), so check before encoding that a model has
not changed since.

## Data

- BEIR, LoTTE, CQADupStack and ANTIQUE come through ir_datasets (ids in `config.py`); every collection keeps at most
  1000 queries with a relevant document, drawn with a fixed seed.
- The four Wikipedia collections come from the BEIR authors' Hugging Face mirrors at the revisions in `config.py`.
- The compatibility map and the lsr-benchmark part of the development data use lsr-benchmark's stored embeddings
  (`python data.py lsrb`, about 18 GB); the qrels of its Web, Misinfo and Robust04 subsamples come from ir_datasets'
  original collections.
- The LoTTE streams of MURR: `huggingface-cli download hltcoe/lotte-streams-for-murr --repo-type dataset --revision
  9d2fb03c17c540a037fb6e2a2f8bbfbd9cfcdd41 --local-dir data/lotte-streams-for-murr` (from the repository root), then
  `python data.py streams`.

The study's `data/` folder took about 183 GB, NQ's encodings included; this code needs somewhat less. Encoding the six
models costs about 5 GPU hours per million documents.

## Running everything

From the repository root, in this order:

```
cd code
source ../.venv/bin/activate
export OMP_NUM_THREADS=1

python data.py lsrb
for c in nfcorpus scifact scidocs fiqa trec-covid touche quora arguana cqa-english cqa-gaming cqa-tex lotte-lifestyle \
         lotte-recreation lotte-writing antique lotte-technology lotte-science cqa-programmers cqa-gis cqa-physics cqa-unix \
         lotte-dev-recreation lotte-dev-lifestyle lotte-dev-writing lotte-dev-science dbpedia hotpotqa; do
  python encode.py collection $c
done
python encode.py collection nfcorpus --models v3-doc v3-lex
python encode.py collection scifact --models v3-doc v3-lex
python encode.py fever-union
python encode.py pooled
python data.py streams
python encode.py stream
../.venv-st/bin/python encode.py stream-st tiny
../.venv-st/bin/python encode.py stream-st v3

python compat_map.py map
python compat_map.py qiao
for s in dev lsrb heldout topic longest fresh; do python hot_refresh.py $s; done
for s in pooled wiki; do python hot_refresh.py $s --workers 2; done
python stream.py tiny v3
for p in "v2-distil v3" "v2-distil v3-distil" "v3-distil v3" "unicoil v3" "webis v3" "os-v2 v3"; do python stream.py $p; done

python paper.py
```

`hot_refresh.py` and `stream.py` run their jobs in parallel (`--workers`; a job of `pooled` or `wiki` needs up to about
40 GB of RAM). `hot_refresh.py` skips finished result files, so a run can be restarted, whereas `stream.py` reuses only
its candidate lists. Files of an earlier version of this code must be deleted first: they lack the systems that were
added later (TMC in `results/heldout`). On one CPU core a pair of models takes under a minute on SciFact and between 20
minutes and two hours on a Wikipedia collection.

## Notes

- Set `OMP_NUM_THREADS=1` in the shell before running the scripts; with more threads, sums can differ in the last
  digits.
- Importing lightning-ir sets torch's float32 matrix multiplication to TF32 for the whole process; every lightning-ir
  encoding of the study was made that way.
- uniCOIL's encoder in this lightning-ir commit is not deterministic on the GPU (for a token repeated in a text it keeps
  an arbitrary occurrence's weight), so re-encoded uniCOIL vectors differ slightly from the study's. For the same reason
  the pooled LoTTE rows of unicoil, which are assembled from its topic encodings, could not be checked against a direct
  encoding, and the pooled collection is run without unicoil -> v3. The other five models passed that check (cosine at
  least 0.999999).
- If the BEIR server that ir_datasets downloads from does not answer (it did not in November 2026), the same
  collections are on the BEIR authors' Hugging Face mirrors, which `data.py` uses for Wikipedia.

## How this code was checked

The experiments of the paper were run with phase-by-phase code. Before its release, this code was checked against it,
starting from the study's stored encodings:

- Run again on SciFact, the lsr-benchmark's DL19, ArguAna and CQADupStack gis (two draws each), DBpedia-Entity (one
  upgrade), the streaming protocol (Qiao et al.'s upgrade and v2-distil -> v3, from the study's candidate lists) and the
  compatibility map (all 15 collections), it gave the same per-query values for every system (largest difference below
  1e-9), and the same 14 values of the check against Qiao et al.'s Table 1.
- Re-encoding SciFact with v3-distil gave the same vectors. The assembled document matrices of pooled LoTTE (checked for
  v3) and of the stream (v2-distil) were the same as the study's, and so were two of the stream's candidate lists for the
  first 35 queries.
- TMC and the two other orders were added later. After that, the settings `heldout`, `topic` and `longest` were run in
  full and gave the study's per-query values for every system (43 million comparisons, no difference above 1e-9).
- `paper.py`, run on these results and on the study's per-query results of the other settings, gave its numbers, tables
  and figures as they are in the manuscript. It was shortened afterwards; the short version gives the same values as the
  long one on the same input.
