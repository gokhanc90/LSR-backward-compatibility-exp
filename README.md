# Upgrading learned sparse retrievers during re-encoding

This repository holds the code of the paper *Upgrading Learned Sparse Retrievers During Re-Encoding: Calibrating the
Mixed Index and Switching the Query Encoder Last*. It reproduces every number, table and figure of the paper, from the
public data to the manuscript's macros.

## What reproduces what

| Paper | Script | Output |
|---|---|---|
| Section 3: the calibrated merge, its rivals and the share model | `code/merging.py` | (functions) |
| Section 5.1, Figure 2: the new query on the old index | `code/compat_map.py map` | `results/map/` |
| Section 5.1: our pipeline against Qiao et al.'s Table 1 | `code/compat_map.py qiao` | `results/map/qiao_table1.json` |
| Sections 5.1 to 5.3 and 6, Figures 3 to 5, Tables 2 to 4: the hot refresh | `code/hot_refresh.py dev`, `lsrb`, `heldout`, `pooled`, `fresh` | `results/<setting>/` |
| Section 5.4, Table 5: the Wikipedia collections | `code/hot_refresh.py wiki` | `results/wiki/` |
| Section 5.4, Figure 6, Table 6: the streaming protocol | `code/stream.py <old> <new>` | `results/stream/` |
| Every number, table and figure | `code/paper.py` | `paper/` |

`paper.py` writes `paper/macros.tex` (one `\newcommand` for each number of the text), `paper/tab_*.tex` and
`paper/fig_*.tex` (pgfplots); the manuscript reads these files.

## Files

- `config.py`: every setting of the study: models and their revisions, the six upgrades, the collections, the seeds,
  the constants of the method, and the systems run in each setting.
- `data.py`: collections, queries and relevance judgments (ir_datasets, the BEIR authors' Hugging Face mirrors,
  lsr-benchmark, the LoTTE streams).
- `encode.py`: encoding with lightning-ir; sentence-transformers for Qiao et al.'s upgrade.
- `merging.py`: the method and its rivals: the refresh state, ranking, the Q-Q tail line, the standard and literature
  merges, the share model.
- `hot_refresh.py`: the hot-refresh experiment; one run is one collection, upgrade and draw.
- `stream.py`: the streaming protocol of Qiao et al. with exact retrieval.
- `compat_map.py`: the compatibility map of the 11 lsr-benchmark models; the check against Qiao et al.'s Table 1.
- `stats.py`: the collection-stratified paired bootstrap, Holm's correction, the random-effects interval, URisk and TRisk.
- `paper.py`: the numbers, tables and figures of the paper.
- `qiao_stream_values.json`: Qiao et al.'s published values of their streaming protocol (Success@5), against which our
  reproduction of the protocol is checked.

The code uses the paper's names. Static systems: OMV (old query, old index), NMV (new query, new index), CV (new query,
old index), REV (old query, new index) and fusion (the mean of the two queries on the old index). Merges: naive, QQ-n,
QQ-o, QQ-f, QQ-oo, naive-oo, raw-o, RRF-n, MM-n (min-max), Z-n (z-score), SAFE-n, SUM-n (sum normalization), SSL-n,
SSL-f, HIS-n and HIS-f; the suffix names the query that scores the old part. QQ-n-paired, QQ-n@global and QQ-f@full are
the variants of the line in Section 6, and HIS-x@a:b is HIS with the pool of stage a used at stage b. A merge is stored
as `<system>:<f>`, for example `ndcg|QQ-n:0.10`.

## Environment

Python 3.11, one NVIDIA GPU with 16 GB and CUDA 12.4, and 125 GB of RAM (the largest Wikipedia pair needs about 40 GB).
`requirements.txt` pins every package of the study, among them torch 2.6.0+cu124, transformers 4.57.6, lightning-ir at
commit `637bfa6` (the commit lsr-benchmark's embeddings were made with), lsr-benchmark at commit `fd5b3fd`,
ir_datasets 0.6.3 and ir_measures 0.4.3. `requirements-st.txt` is a second environment with sentence-transformers
5.7.0, used only to encode Qiao et al.'s upgrade as they encode it.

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
`huggingface-cli download naver/splade-v3 --revision fdfeceb91d7b9de7985b38addd3ba9f53a59a355 --local-dir models/splade-v3`
after accepting the model's terms; likewise `models/splade-v3-doc`, `models/splade-v3-lexical` and `models/splade-tiny`.
lightning-ir downloads the other models.

## Data

- BEIR, LoTTE, CQADupStack and ANTIQUE come through ir_datasets (ids in `config.py`); every collection keeps at most
  1000 queries with a relevant document, drawn with a fixed seed.
- The four Wikipedia collections come from the BEIR authors' Hugging Face mirrors at the revisions in `config.py`.
- The compatibility map and the lsr-benchmark part of the development data use lsr-benchmark's stored embeddings
  (`python data.py lsrb`, about 18 GB); the queries and qrels of its Web, Misinfo and Robust04 subsamples come from
  ir_datasets' original collections.
- The LoTTE streams of MURR: `huggingface-cli download hltcoe/lotte-streams-for-murr --repo-type dataset --revision
  9d2fb03c17c540a037fb6e2a2f8bbfbd9cfcdd41 --local-dir data/lotte-streams-for-murr`, then `python data.py streams`.

The encodings take about 183 GB in `data/`. Encoding the six models costs about 5 GPU hours per million documents.

## Running everything

From `code/`, in this order:

```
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
for s in dev lsrb heldout pooled fresh wiki; do python hot_refresh.py $s; done
python stream.py tiny v3
for p in "v2-distil v3" "v2-distil v3-distil" "v3-distil v3" "unicoil v3" "webis v3" "os-v2 v3"; do python stream.py $p; done

python paper.py
```

`hot_refresh.py` and `stream.py` run their jobs in parallel (`--workers`); finished result files are skipped, so a run
can be restarted. On one CPU core a pair of models takes under a minute on SciFact and between 20 minutes and two hours
on a Wikipedia collection.

## Notes

- Run with `OMP_NUM_THREADS=1` (`hot_refresh.py` sets it); with more threads, sums can differ in the last digits.
- Importing lightning-ir sets torch's float32 matrix multiplication to TF32 for the whole process; every encoding of the
  study was made that way.
- uniCOIL's encoder in this lightning-ir commit is not deterministic on the GPU (for a token repeated in a text it keeps
  an arbitrary occurrence's weight), so re-encoded uniCOIL vectors differ slightly from the study's. For the same reason
  the pooled LoTTE rows of unicoil, which are assembled from its topic encodings, could not be checked against a direct
  encoding, and the pooled collection is run without unicoil -> v3. The other models' encodings reproduce exactly.
- If the BEIR server that ir_datasets downloads from does not answer (it did not in November 2026), the same
  collections are on the BEIR authors' Hugging Face mirrors, which `data.py` uses for Wikipedia.

## How this code was checked

The experiments of the paper were run with phase-by-phase code. Before its release, this code was checked against it:

- Run again on SciFact, the lsr-benchmark's DL19, ArguAna and CQADupStack gis (two draws each), DBpedia-Entity (one
  upgrade), the streaming protocol (Qiao et al.'s upgrade and v2-distil -> v3) and the compatibility map (all 15
  collections), it gave the same per-query values for every system (largest difference below 1e-9), and the same 14
  values of the check against Qiao et al.'s Table 1.
- Re-encoding SciFact with v3-distil gave the same vectors; the assembled document matrices of pooled LoTTE and of the
  stream, and the stream's candidate lists, were the same as the study's.
- `paper.py`, run on the study's per-query results, gave every number, table and figure of the manuscript unchanged.
