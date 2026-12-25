"""The settings of the study in one place: paths, models, the six upgrades, the collections, the seeds and the constants of the
method. The other scripts read their settings from here."""
import os
from pathlib import Path

# ---------------------------------------------------------------- paths
ROOT = Path(os.environ.get("LSRBC_ROOT", Path(__file__).resolve().parents[1]))
DATA = ROOT / "data"            # downloaded data and encodings
ENC = DATA / "encodings"        # ENC/<model>/<collection>/{docs.npz, doc_ids.txt, queries.npz, qids.txt}
RESULTS = ROOT / "results"      # per-query results of every experiment
PAPER = ROOT / "paper"          # the numbers, tables and figures of the manuscript
MODELS_DIR = Path(os.environ.get("MODELS_DIR", ROOT / "models"))           # local snapshots of the gated models
TIRA_CACHE = Path(os.environ.get("TIRA_CACHE_DIR", ROOT / "tira_cache"))   # lsr-benchmark's stored embeddings

# ---------------------------------------------------------------- models
MODELS = {  # short name -> (Hugging Face id, revision used in the study)
    "v3": ("naver/splade-v3", "fdfeceb91d7b9de7985b38addd3ba9f53a59a355"),
    "v3-distil": ("naver/splade-v3-distilbert", "2db06b86d65e316e2ca9907aa1aa8be6f8c4e739"),
    "v2-distil": ("naver/splade_v2_distil", "b5e5ebfb992c31a99ba3be148fb9d841f5c6d6a1"),
    "webis": ("webis/splade", "917217a7991182ffa816b5ca1435f91720a98610"),
    "os-v2": ("opensearch-project/opensearch-neural-sparse-encoding-v2-distill", "269e6638b2c4f648996691f6d751495285d8f330"),
    "unicoil": ("castorini/unicoil-noexp-msmarco-passage", "5e81be56f0ab665168ca8a5fbbedf27888989028"),
    "tiny": ("rasyosef/splade-tiny", "7391972eac4411e33efff5fad27b886ec97895c0"),          # the old model of Qiao et al.'s stream
    "v3-doc": ("naver/splade-v3-doc", "763c8c2d6402d5ee6557c87b57bd4f9750098951"),         # only for the check against Qiao et al.'s Table 1
    "v3-lex": ("naver/splade-v3-lexical", "4a02d9704d7b460f0cc6c714c5309d07d1923cfb"),     # the same
}
LOCAL = {"v3": "splade-v3", "v3-doc": "splade-v3-doc", "v3-lex": "splade-v3-lexical", "tiny": "splade-tiny"}  # loaded from MODELS_DIR
UPGRADES = (("v2-distil", "v3"), ("v2-distil", "v3-distil"), ("v3-distil", "v3"), ("unicoil", "v3"), ("webis", "v3"), ("os-v2", "v3"))
NO_UNICOIL = tuple(p for p in UPGRADES if p[0] != "unicoil")

# lsr-benchmark: the stored embeddings of 11 models (embedding name -> short name) on 15 subsampled collections (TIRA id -> short name)
LSRB_MODELS = {
    "naver-splade-v3": "v3", "naver-splade-v3-distilbert": "v3-distil", "naver-splade_v2_distil": "v2-distil", "webis-splade": "webis",
    "naver-splade-v3-lexical": "v3-lex", "opensearch-project-opensearch-neural-sparse-encoding-v2-distill": "os-v2",
    "castorini-unicoil-noexp-msmarco-passage": "unicoil", "naver-splade-v3-doc": "v3-doc",
    "opensearch-project-opensearch-neural-sparse-encoding-doc-v2-mini": "os-doc-v2-mini",
    "opensearch-project-opensearch-neural-sparse-encoding-doc-v2-distill": "os-doc-v2",
    "opensearch-project-opensearch-neural-sparse-encoding-doc-v3-distill": "os-doc-v3",
}
INFERENCE_FREE = {"os-doc-v2-mini", "os-doc-v2", "os-doc-v3"}  # the same IDF query vector, so CV = OMV among the three
LSRB = {
    "trec-28-deep-learning-passages-20250926-training": "dl19", "trec-29-deep-learning-passages-20250926-training": "dl20",
    "trec-18-web-20251008-test": "web09", "trec-19-web-20251008-test": "web10", "trec-20-web-20251008-test": "web11",
    "trec-21-web-20251008-test": "web12", "trec-22-web-20251008-test": "web13", "trec-23-web-20251008-test": "web14",
    "trec-28-misinfo-20251008_1-test": "misinfo19", "trec-33-rag-20250926_1-training": "rag24",
    "trec-robust-2004-fold-1-20250927-test": "robust04-f1", "trec-robust-2004-fold-2-20250926-test": "robust04-f2",
    "trec-robust-2004-fold-3-20250926-test": "robust04-f3", "trec-robust-2004-fold-4-20250926-test": "robust04-f4",
    "trec-robust-2004-fold-5-20250926-test": "robust04-f5",
}

# ---------------------------------------------------------------- collections (ir_datasets ids)
DEV = {"nfcorpus": "beir/nfcorpus/test", "scifact": "beir/scifact/test", "scidocs": "beir/scidocs", "fiqa": "beir/fiqa/test",
       "trec-covid": "beir/trec-covid", "touche": "beir/webis-touche2020/v2", "quora": "beir/quora/test"}
HELDOUT = {"arguana": "beir/arguana", "cqa-english": "beir/cqadupstack/english", "cqa-gaming": "beir/cqadupstack/gaming",
           "cqa-tex": "beir/cqadupstack/tex", "lotte-lifestyle": "lotte/lifestyle/test/search", "lotte-recreation": "lotte/recreation/test/search",
           "lotte-writing": "lotte/writing/test/search", "antique": "antique/test", "lotte-technology": "lotte/technology/test/search"}
POOLED = {"lotte-pooled": "lotte/pooled/test/search"}  # assembled from the encodings of its five topics
POOLED_TOPICS = {"lotte-lifestyle": HELDOUT["lotte-lifestyle"], "lotte-recreation": HELDOUT["lotte-recreation"],
                 "lotte-writing": HELDOUT["lotte-writing"], "lotte-technology": HELDOUT["lotte-technology"],
                 "lotte-science": "lotte/science/test/search"}
FRESH = {"cqa-programmers": "beir/cqadupstack/programmers", "cqa-gis": "beir/cqadupstack/gis", "cqa-physics": "beir/cqadupstack/physics",
         "cqa-unix": "beir/cqadupstack/unix", "lotte-dev-recreation": "lotte/recreation/dev/search",
         "lotte-dev-lifestyle": "lotte/lifestyle/dev/search", "lotte-dev-writing": "lotte/writing/dev/search",
         "lotte-dev-science": "lotte/science/dev/search"}
WIKI = {"dbpedia": "BeIR/dbpedia-entity", "hotpotqa": "BeIR/hotpotqa", "fever": "BeIR/fever", "climate-fever": "BeIR/climate-fever"}
WIKI_REVISION = {  # the BEIR authors' Hugging Face mirrors (the BEIR server did not answer in November 2026)
    "BeIR/fever": "426aea4d30c65c041f093ae072e25fb5a0e64659", "BeIR/fever-qrels": "64cd0e4ef9b63a88ac8e69d1133a2f649acd4745",
    "BeIR/climate-fever": "d4edc15f76aef202e29b730b4d6801a7dd70df01", "BeIR/climate-fever-qrels": "ca2c7ed51cf8b40c10c23a099a27eceb3678156b",
    "BeIR/dbpedia-entity": "6029bd92b4a912ce92b2b0972999e297f76dbcbc", "BeIR/dbpedia-entity-qrels": "c81f61ac54bbd5f162f9dc6ad36e236e2aeb8d82",
    "BeIR/hotpotqa": "a7e8bab212f5a89f9be1bc9b654aa6dfa317f32b", "BeIR/hotpotqa-qrels": "b15429e9244c8ec966985d7778427c3b1543b314",
}
FEVER_UNION = ("fever", "climate-fever")  # one Wikipedia corpus: encoded once, as FEVER's documents followed by Climate-FEVER's others
# BEIR's ignore_identical_ids: a document whose id equals the query id is not a valid result (the query is itself in the corpus)
SELF_EXCLUDED = {"quora", "arguana", "cqa-english", "cqa-gaming", "cqa-tex", "cqa-programmers", "cqa-gis", "cqa-physics", "cqa-unix",
                 "dbpedia", "hotpotqa", "fever", "climate-fever"}
QUERY_CAP, QUERY_SEED = 1000, 20261031  # at most 1000 queries with a relevant document per collection

# ---------------------------------------------------------------- the hot refresh
DRAWS = {"draw0": 20261030, "draw1": 20261101, "draw2": 20261102, "draw3": 20261103, "draw4": 20261104}  # C and the re-encoding order
C_SHARE = 0.10                                    # the calibration sample C
STAGES = (0.10, 0.25, 0.50)                       # the refresh stages f
STAGES_FIVE = (0.10, 0.25, 0.50, 0.75, 0.90)      # the stages of the late-switch path
SWITCH = 0.50                                     # the stage f_s at which the path switches from QQ-oo to QQ-n
K_TAIL, MIN_POS = 50, 10                          # the Q-Q line: the K largest scores of each side, at least MIN_POS of them
HISTORY, FOLD_SEED = 50, 20261105                 # HIS: past queries per fold
TMC_K, TMC_K2, TMC_BETA = 20, 50, 0.75            # TMC: the constants of PoTAS (Byun et al., 2026, Section 6.1)
ARRIVAL_SEED = 20261223                           # TMC: the random order in which the queries arrive
STALE = ((0.10, 0.25), (0.10, 0.50), (0.25, 0.50))  # HIS with the pool of an earlier stage: (built at, used at)

# The systems of each setting (names as in the manuscript). Static systems are run with draw0 only.
STATIC = ("OMV", "NMV", "CV", "fusion", "REV")
DEV_SYSTEMS = ("naive", "QQ-n", "QQ-o", "QQ-f", "QQ-n-paired", "QQ-n@global", "QQ-f@full", "RRF-n", "MM-n", "Z-n",
               "SSL-n", "SSL-f", "HIS-n", "HIS-f")
ORDERED = ("QQ-n", "QQ-f", "SSL-n", "SSL-f", "HIS-n", "HIS-f", "TMC-n", "TMC-f")  # the two non-random orders of Table 3
SETTINGS = {  # name -> (collections, draws, stages, merged systems)
    "dev": (tuple(DEV), ("draw0",), STAGES, DEV_SYSTEMS),
    "lsrb": (tuple(LSRB.values()), ("draw0",), STAGES, DEV_SYSTEMS),
    "heldout": (tuple(HELDOUT), tuple(DRAWS), STAGES,
                ("naive", "QQ-n", "QQ-o", "QQ-f", "raw-o", "SAFE-n", "SUM-n", "SSL-n", "SSL-f", "HIS-n", "HIS-f", "HIS-n@stale", "HIS-f@stale", "TMC-n", "TMC-f")),
    "topic": (tuple(HELDOUT), tuple(DRAWS), STAGES[1:], ORDERED),
    "longest": (tuple(HELDOUT), tuple(DRAWS), STAGES[1:], ORDERED),
    "pooled": (tuple(POOLED), ("draw0",), STAGES, ("naive", "QQ-n", "HIS-n")),
    "fresh": (tuple(FRESH), tuple(DRAWS), STAGES_FIVE, ("naive", "QQ-n", "QQ-o", "QQ-f", "QQ-oo", "naive-oo")),
    "wiki": (tuple(WIKI), ("draw0",), STAGES, ("naive", "QQ-n", "QQ-f", "QQ-oo", "naive-oo", "SSL-n", "SSL-f", "HIS-n", "HIS-f")),
}

# ---------------------------------------------------------------- the streaming protocol of Qiao et al. (LoTTE streams of MURR)
STREAMS_REPO, STREAMS_REVISION = "hltcoe/lotte-streams-for-murr", "9d2fb03c17c540a037fb6e2a2f8bbfbd9cfcdd41"
STREAM_DOCS, STREAM_QUERIES = 2_819_103, 10_025
Z_SEED = 20261110  # the calibration sample of the stream: 10% of the documents

# ---------------------------------------------------------------- bootstrap seeds (one per analysis, as in the study)
BOOT = 10_000
SEED_DEV, SEED_LSRB, SEED_HELDOUT, SEED_FRESH, SEED_WIKI = 20261031, 20261030, 20261106, 20261117, 20261106
