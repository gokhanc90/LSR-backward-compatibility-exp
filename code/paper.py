"""Tables 2 to 6, the data of Figures 2 to 6 and most numbers of the text, from the per-query results in results/.

    python paper.py     -> paper/table2.csv ... table6.csv, figure2.csv ... figure6.csv, text.csv

Values are points of nDCG@10 (x100), in the stream of Success@5. A statistic is the mean over the six upgrades of the macro average over
collections. On the held-out and fresh collections the merges are averaged over the five draws first (draw0 alone for the lost documents and,
on the held-out collections, for the top-10 shares, the postings and the queries that get worse). Intervals: the collection-stratified paired
bootstrap (stats.Frame).
"""
import csv
import json
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

import config as C
import merging as M
from stats import Frame, gm, holm, random_effects, risk, summary

RES, OUT = C.RESULTS, C.PAPER
F, F5 = ("0.10", "0.25", "0.50"), ("0.10", "0.25", "0.50", "0.75", "0.90")
UP, NO_UNI, DRAWS = list(C.UPGRADES), list(C.NO_UNICOIL), list(C.DRAWS)
DEV, LSRB, HELD, FRESH, WIKI = (list(x) for x in (C.DEV, C.LSRB.values(), C.HELDOUT, C.FRESH, C.WIKI))
MEAN = (None, None)  # the row of the mean over the upgrades
TEXT = []


# ---------------------------------------------------------------- output and reading

def table(name, header, rows):
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / f"{name}.csv", "w", newline="", encoding="utf-8") as h:
        csv.writer(h).writerows([header] + [[round(float(x), 4) if isinstance(x, (float, np.floating)) else x for x in r] for r in rows])


def say(section, what, *values, ci=("", "")):
    """one row of text.csv; several values (stages, collections ...) stand in one cell, separated by slashes"""
    TEXT.append([section, what, values[0] if len(values) == 1 else " / ".join(f"{v:.4f}" for v in values), *ci])


def quote(section, what, t):
    say(section, what, t["delta"], ci=t["ci95"])


@lru_cache(None)
def npz(setting, draw, name, o, w):
    return dict(np.load(RES / setting / draw / name / f"{o}__{w}.npz"))


def frame(setting, draws, names, pairs=UP, seed=C.SEED_HELDOUT, measure="ndcg", n_boot=C.BOOT):
    """the statistics of a setting: static systems from draw0, the merges averaged over the draws"""
    def values(name, o, w):
        zs = [npz(setting, d, name, o, w) for d in draws]
        return {k.split("|")[1]: 100 * (np.mean([z[k] for z in zs], 0) if ":" in k else zs[0][k]) for k in zs[0] if k.startswith(measure + "|")}
    labels = set.intersection(*(set(values(x, o, w)) for x in names for o, w in pairs))
    return Frame(values, names, pairs, sorted(labels), seed, n_boot)


def cells(setting, names, fn):
    """fn(per-query results of draw0) for every upgrade (rows) and collection (columns)"""
    return np.array([[fn(npz(setting, "draw0", x, o, w)) for x in names] for o, w in UP])


def share(setting, names, s):
    return cells(setting, names, lambda z: np.nanmean(z[f"top10R|{s}"])).mean()


# ---------------------------------------------------------------- the compatibility map (lsr-benchmark, 11 models): Figure 2

MODELS = list(C.LSRB_MODELS.values())
zm = [dict(np.load(RES / "map" / f"{s}.npz")) for s in LSRB]
ND = np.array([[100 * np.mean([np.nanmean(z[f"ndcg|{o}|{q}"]) for z in zm]) for q in MODELS] for o in MODELS])  # row: index, column: query encoder
pairs = [(i, j) for i in range(len(MODELS)) for j in range(len(MODELS)) if i != j]
UPS = [(i, j) for i, j in pairs if ND[j, j] > ND[i, i] and not {MODELS[i], MODELS[j]} <= C.INFERENCE_FREE]  # genuine upgrades: the new model is better
table("figure2", ["old index", "new query encoder", "CV - OMV", "genuine upgrade"], [[MODELS[i], MODELS[j], ND[i, j] - ND[i, i], (i, j) in UPS] for i, j in pairs])
for section, name, d in (("5.1", "CV", [ND[i, j] - ND[i, i] for i, j in UPS]), ("5.3", "REV", [ND[j, i] - ND[i, i] for i, j in UPS])):
    say(section, f"map: upgrades with {name} below OMV, of {len(d)}", sum(bool(x < 0) for x in d))
    say(section, f"map: {name} - OMV, mean over the upgrades", np.mean(d))
qiao = json.loads((RES / "map" / "qiao_table1.json").read_text())["rows"]
say("5.1", "largest difference from Qiao et al.'s Table 1", max(abs(r["ours"] - r["qiao"]) for r in qiao))

# ---------------------------------------------------------------- the groups of collections: Figures 3 and 4, Tables 2 and 3

fd, fl = frame("dev", ["draw0"], DEV, seed=C.SEED_DEV), frame("lsrb", ["draw0"], LSRB, seed=C.SEED_LSRB, n_boot=1)
fh, fo = frame("heldout", DRAWS, HELD), {k: frame(k, DRAWS, HELD) for k in ("topic", "longest")}
ff, fw = frame("fresh", DRAWS, FRESH, seed=C.SEED_FRESH), frame("wiki", ["draw0"], WIKI, seed=C.SEED_WIKI)
md, mh, mf, mw = fd.mean(), fh.mean(), ff.mean(), fw.mean()
for group, setting, names in (("held-out", "heldout", HELD), ("fresh", "fresh", FRESH), ("Wikipedia", "wiki", WIKI)):
    zs = [npz(setting, "draw0", x, *UP[0]) for x in names]
    say("4", f"{group}: queries", sum(len(z["qids"]) for z in zs))
    say("4", f"{group}: documents", " / ".join(str(int(z["docs"][0])) for z in zs))


def ends(m, start, s, stages=F, end="NMV"):
    """a curve over the stages; f = 0 and 1 are static systems"""
    return [(0, m[start])] + [(float(f), m[f"{s}:{f}"]) for f in stages] + [(1, m[end])]


rows = [("BEIR", s, *p) for s, start in (("naive", "CV"), ("QQ-n", "CV"), ("QQ-o", "OMV"), ("QQ-f", "fusion")) for p in ends(md, start, s)]
rows += [("held-out", s, *p) for s, start in (("naive", "CV"), ("QQ-n", "CV"), ("HIS-n", "CV"), ("SSL-n", "CV"), ("QQ-f", "fusion")) for p in ends(mh, start, s)]
table("figure3", ["collections", "system", "f", "nDCG@10"], rows + [("BEIR", "OMV", "", md["OMV"]), ("held-out", "OMV", "", mh["OMV"])])
table("figure4", ["system", "top-10 share from R at f = 0.10"],
      [[s, share("heldout", HELD, f"{s}:0.10")] for s in ("naive", "raw-o", "SAFE-n", "SUM-n", "SSL-n", "HIS-n", "QQ-n", "QQ-f")])

rows = []
for o, w in UP + [MEAN]:
    m = fh.mean(pairs=[(o, w)]) if o else mh
    d = {s: m[s] - m["OMV"] for s in m}
    rows.append([f"{o} -> {w}" if o else "mean", m["OMV"], d["NMV"], d["naive:0.10"], d["QQ-n:0.10"], d["HIS-n:0.10"], d["QQ-f:0.10"],
                 *(m[f"QQ-n:{f}"] - m[f"HIS-n:{f}"] for f in F), 1 - d["QQ-n:0.10"] / d["naive:0.10"]])
table("table2", ["upgrade", "OMV", "NMV - OMV", "naive", "QQ-n", "HIS-n", "QQ-f", *(f"QQ-n - HIS-n, {f}" for f in F), "share of the naive loss that QQ-n removes"], rows)

rows, half = [], 0.0  # Holm over a row's three values of the random order and over its four other values
for q, b in [(f"QQ-{x}", f"{r}-{x}") for x in "nf" for r in ("HIS", "SSL", "TMC")]:
    ts = holm([fh.stat(f"{q}:{f}", f"{b}:{f}") for f in F]) + holm([fo[k].stat(f"{q}:{f}", f"{b}:{f}") for k in fo for f in F[1:]])
    rows += [[f"{q} - {b}", *where, t["delta"], *t["ci95"], t["p_holm"]] for t, where in zip(ts, [("random", f) for f in F] + [(k, f) for k in fo for f in F[1:]])]
    half = max([half] + [abs(e - t["delta"]) for t in ts for e in t["ci95"]])
table("table3", ["contrast", "order", "f", "difference", "ci low", "ci high", "p (Holm)"], rows)
say("5.2", "Table 3: largest distance of an interval end from its value", half)

# ---------------------------------------------------------------- development data and held-out test, Sections 3.1, 5.1, 5.2, 5.5 and 6

quote("5.1", "BEIR: naive - OMV at 0.10", fd.stat("naive:0.10", "OMV"))
say("3.1", "QQ-f - QQ-o per stage, BEIR and lsr-benchmark", *(fr.diff(f"QQ-f:{f}", f"QQ-o:{f}")[0] for fr in (fd, fl) for f in F))
say("6", "top-10 share from R at 0.10, RRF, min-max and z-score, BEIR and lsr-benchmark",
    *(share(s, x, f"{b}:0.10") for s, x in (("dev", DEV), ("lsrb", LSRB)) for b in ("RRF-n", "MM-n", "Z-n")))
say("5.5", "BEIR: loss of QQ-n without its line at 0.10", fd.diff("QQ-n:0.10", "naive:0.10")[0])
say("5.5", "BEIR: loss of QQ-f fitted on all positive scores, per stage", *(fd.diff(f"QQ-f:{f}", f"QQ-f@full:{f}")[0] for f in F))
say("5.5", "BEIR: loss of QQ-n with one line per half of the queries, per stage", *(fd.diff(f"QQ-n:{f}", f"QQ-n@global:{f}")[0] for f in F))
ratio = cells("dev", DEV, lambda z: np.nanquantile(z["ratio"], 0.5) if np.isfinite(z["ratio"]).any() else np.nan)
say("5.1", "BEIR: 50 highest new-side over old-side scores on C, median query, per upgrade", *np.nanmedian(ratio, 1))
a1, a2 = fh.stat("naive:0.10", "OMV"), fh.stat("QQ-n:0.10", "naive:0.10")
quote("5.1", "held-out: naive - OMV at 0.10", a1)
quote("5.2", "held-out: QQ-n - naive at 0.10", a2)
say("5.2", "held-out: share of the naive loss that QQ-n removes", -a2["delta"] / a1["delta"])
quote("5.2", "held-out: QQ-f - QQ-n at 0.10", fh.stat("QQ-f:0.10", "QQ-n:0.10"))
(p1, b1), (p2, b2), (p3, b3) = (fh.diff(f"{a}:0.10", f"{b}:0.10") for a, b in (("QQ-f", "QQ-n"), ("QQ-n", "HIS-n"), ("QQ-n", "SSL-n")))
quote("5.2", "held-out: that gain minus the larger gain of QQ-n over HIS-n and SSL-n", summary(p1 - max(p2, p3), b1 - np.maximum(b2, b3)))
cell = {(x, p): fh.mean(names=[x], pairs=[p]) for x in HELD for p in UP}
v = random_effects([[cell[x, p]["QQ-n:0.10"] - cell[x, p]["HIS-n:0.10"] for p in UP] for x in HELD])
say("5.2", "held-out: QQ-n - HIS-n at 0.10, collections and upgrades as random", v["mean"], ci=v["ci95"])
fp = frame("pooled", ["draw0"], ["lotte-pooled"], NO_UNI, n_boot=1)
say("5.5", "pooled LoTTE without unicoil: QQ-n - HIS-n per stage", *(fp.diff(f"QQ-n:{f}", f"HIS-n:{f}")[0] for f in F))
for what, fn in (("postings of QQ-n over HIS-n", lambda z, f: z[f"cost|QQ-n:{f}"].sum() / z[f"cost|HIS-n:{f}"].sum()),
                 ("postings of QQ-f over QQ-n", lambda z, f: z[f"cost|QQ-f:{f}"].sum() / z[f"cost|QQ-n:{f}"].sum()),
                 ("pools of HIS over the index", lambda z, f: z[f"pool|HIS-n:{f}"].mean() / z[f"index:{f}"][0]),
                 ("old copy of C over the index", lambda z, f: z["old_copy"][0] / z[f"index:{f}"][0])):
    say("5.5", f"held-out: {what}, per stage", *(gm([gm(r) for r in cells("heldout", HELD, lambda z: fn(z, f))]) for f in F))
say("6", "held-out: QQ-o - OMV per stage", *(fh.diff(f"QQ-o:{f}", "OMV")[0] for f in F))
for s in ("naive", "HIS-n", "TMC-n", "QQ-n", "QQ-f"):
    say("6", f"held-out: share of queries more than 10 points below OMV at 0.10, {s}", cells("heldout", HELD, lambda z: np.mean(z[f"ndcg|{s}:0.10"] < z["ndcg|OMV"] - 0.10)).mean())


def lost(setting, names, s):
    """share of OMV's relevant top-10 documents that a merge pushes out of the top 10"""
    return cells(setting, names, lambda z: z[f"lost|{s}:0.10"].sum() / z["base"].sum()).mean()


for s in ("naive", "HIS-n", "QQ-n", "QQ-f"):  # ANTIQUE is left out: its two lower grades mark answers that are not relevant
    say("6", f"held-out without ANTIQUE: share of OMV's relevant top-10 documents pushed out at 0.10, {s}", lost("heldout", [x for x in HELD if x != "antique"], s))
for alpha in (1, 5):
    t = [risk(npz("heldout", d, x, o, w)["ndcg|QQ-f:0.10"], npz("heldout", "draw0", x, o, w)["ndcg|OMV"], alpha)[1] for d in DRAWS for x in HELD for o, w in UP]
    say("6", f"held-out: share of the {len(t)} collections x upgrades x draws with TRisk < -2 for QQ-f, alpha = {alpha}", np.mean(np.array(t) < -2))

# ---------------------------------------------------------------- the share model, Sections 5.1 and 5.4

STAGE = np.array([float(f) for f in F])


def shares(setting, names, draws):
    """for every collection, upgrade and stage: the predicted and the measured top-10 share of the naive merge over the queries with both, the
    measured one over all queries, and the loss of the naive merge to QQ-n"""
    out = np.full((len(names), len(UP), len(F), 4), np.nan)
    for i, x in enumerate(names):
        for j, (o, w) in enumerate(UP):
            zs = [npz(setting, d, x, o, w) for d in draws]
            for k, f in enumerate(F):
                m = np.concatenate([z[f"top10R|naive:{f}"] for z in zs])
                out[i, j, k, 2:] = np.nanmean(m), 100 * np.mean([z[f"ndcg|QQ-n:{f}"] - z[f"ndcg|naive:{f}"] for z in zs])
                if f"pred:{f}" in zs[0]:
                    p = np.concatenate([z[f"pred:{f}"] for z in zs])
                    ok = np.isfinite(m) & np.isfinite(p)
                    out[i, j, k, :2] = p[ok].mean(), m[ok].mean()
    return out


def predictor(section, group, sh):
    p, m = (sh[..., i].reshape(-1, len(F)) for i in (0, 1))
    say(section, f"{group}: share predicted from C, mean absolute error", np.abs(p - m).mean())
    say(section, f"{group}: share predicted from C, rank correlation, mean over the stages", np.mean([spearmanr(p[:, k], m[:, k]).correlation for k in range(len(F))]))


def law_error(setting, names, draws):
    """Eq. (1) with kappa from each query's own share at 0.10, for the shares at 0.25 and 0.50: the mean absolute error of the mean share of a
    collection and upgrade, and of the share of a single query"""
    e = []
    for z in (npz(setting, d, x, o, w) for x in names for o, w in UP for d in draws):
        for f in F[1:]:
            a, b = z["top10R|naive:0.10"], z[f"top10R|naive:{f}"]
            ok = np.isfinite(a) & np.isfinite(b)
            p = M.law_from_share(a[ok], float(f))
            e.append((abs(p.mean() - b[ok].mean()), np.abs(p - b[ok]).mean()))
    return np.mean(e, 0)


say("5.1", "lsr-benchmark: shares at 0.25 and 0.50 from Eq. (1), mean absolute error per collection and upgrade", law_error("lsrb", LSRB, ["draw0"])[0])
say("5.1", "held-out: the same, mean absolute error per query", law_error("heldout", HELD, DRAWS)[1])
sf, sd = shares("fresh", FRESH, DRAWS), np.concatenate([shares(s, x, ["draw0"]) for s, x in (("dev", DEV), ("lsrb", LSRB))])
predictor("5.1", "fresh", sf)
say("5.1", "fresh: error of assuming no bias", np.abs(sf[..., 2] - STAGE).mean())
say("5.1", "fresh: predicted excess share against the loss, rank correlation within a collection", np.mean([spearmanr((s[..., 0] - STAGE).ravel(), s[..., 3].ravel()).correlation for s in sf]))
xs, ys = (sd[..., 2] - STAGE).ravel(), sd[..., 3].ravel()  # the loss per unit of excess share, from the development data
say("5.1", "fresh: loss predicted from the excess share, mean absolute error", np.abs(xs @ ys / (xs @ xs) * (sf[..., 0] - STAGE) - sf[..., 3]).mean())
predictor("5.4", "Wikipedia", shares("wiki", WIKI, ["draw0"]))

# ---------------------------------------------------------------- the query encoder switched late, Section 5.3: Table 4 and Figure 5


def crossing(m, stages):
    """where QQ-n overtakes QQ-oo, by linear interpolation between the stages"""
    prev = None
    for f in stages:
        d = m[f"QQ-n:{f}"] - m[f"QQ-oo:{f}"]
        if d >= 0:
            return float(f) if prev is None else prev[0] + (float(f) - prev[0]) * (-prev[1]) / (d - prev[1])
        prev = (float(f), d)


def lowest(section, what, fr, states, pairs=None):
    p, b = fr.lowest(states, pairs)
    say(section, what, p, ci=np.percentile(b, [2.5, 97.5]))


def gain(section, what, fr, a, b, pairs=None):
    """the difference between the lowest points of two migrations"""
    (pa, ba), (pb, bb) = fr.lowest(a, pairs), fr.lowest(b, pairs)
    quote(section, what, summary(pa - pb, ba - bb))


QQN = [f"QQ-n:{f}" for f in F5]
STATES = [f"QQ-oo:{f}" for f in F5 if float(f) <= C.SWITCH] + [f"QQ-n:{f}" for f in F5 if float(f) >= C.SWITCH]  # the late-switch path QL, with both sides of the switch
QL = [s for s in STATES if s != f"QQ-oo:{C.SWITCH:.2f}"]  # its five stages
W_QL, W_QQN = ["OMV", *STATES, "NMV"], ["CV", *QQN, "NMV"]  # the whole migrations
rows = []
for o, w in UP + [MEAN]:
    m = ff.mean(pairs=[(o, w)]) if o else mf
    d = {s: m[s] - m["OMV"] for s in m}
    rows.append([f"{o} -> {w}" if o else "mean", d["NMV"], d["CV"], d["REV"], *(d[f"{s}:{f}"] for s in ("QQ-oo", "QQ-n") for f in F), min(d[s] for s in W_QL), min(d[s] for s in W_QQN)])
table("table4", ["upgrade", "NMV", "CV", "REV", *(f"{s}, {f}" for s in ("QQ-oo", "QQ-n") for f in F), "lowest point QL", "lowest point QQ-n"], rows)
say("5.3", "Table 4: lowest points of QL and QQ-n, mean of the six rows", *np.mean([r[-2:] for r in rows[:-1]], 0))
rows = [(s, *p) for s, start, end in (("naive-oo", "OMV", "REV"), ("QQ-oo", "OMV", "REV"), ("QQ-n", "CV", "NMV"), ("QQ-f", "fusion", "NMV")) for p in ends(mf, start, s, F5, end)]
rows += [("QL", f, x) for f, x in [(0, mf["OMV"])] + [(float(s.split(":")[1]), mf[s]) for s in STATES] + [(1, mf["NMV"])]]
table("figure5", ["system", "f", "nDCG@10"], rows + [("OMV", "", mf["OMV"])])
for ps, group in ((None, "fresh"), (NO_UNI, "fresh without unicoil -> v3")):
    quote("5.3", f"{group}: QQ-oo - QQ-n at 0.10", ff.stat("QQ-oo:0.10", "QQ-n:0.10", pairs=ps))
    quote("5.3", f"{group}: QL - OMV just after the switch", ff.stat(f"QQ-n:{C.SWITCH:.2f}", "OMV", pairs=ps))
    lowest("5.3", f"{group}: lowest point of QL over the five stages", ff, QL, ps)
    lowest("5.3", f"{group}: lowest point of QQ-n over the five stages", ff, QQN, ps)
    gain("5.3", f"{group}: their difference", ff, QL, QQN, ps)
    lowest("5.3", f"{group}: lowest point of QL with the state just before the switch", ff, STATES, ps)
    lowest("5.3", f"{group}: lowest point of QQ-n over the whole migration", ff, W_QQN, ps)
    gain("5.3", f"{group}: difference of the lowest points over the whole migration, QL - QQ-n", ff, W_QL, W_QQN, ps)
say("5.3", "fresh: naive-oo - OMV at 0.10", mf["naive-oo:0.10"] - mf["OMV"])
say("6", "fresh: stage at which QQ-n overtakes QQ-oo", crossing(mf, F5))
r100 = frame("fresh", DRAWS, FRESH, seed=C.SEED_FRESH, measure="r100", n_boot=1).mean()
say("6", "fresh: R@100 of the naive merge and of QQ-n at 0.10, and of OMV", r100["naive:0.10"], r100["QQ-n:0.10"], r100["OMV"])
for s in ("QQ-n", "QQ-oo"):
    worse = [np.mean([100 * npz("fresh", d, x, o, w)[f"ndcg|{s}:0.10"] - 100 * npz("fresh", "draw0", x, o, w)["ndcg|OMV"] < -10 for d in DRAWS]) for o, w in UP for x in FRESH]
    say("6", f"fresh: share of queries more than 10 points below OMV at 0.10, {s}", np.mean(worse))
say("6", "fresh: share of OMV's relevant top-10 documents pushed out at 0.10, QQ-oo", lost("fresh", FRESH, "QQ-oo"))

# ---------------------------------------------------------------- four Wikipedia collections, Section 5.4: Table 5

dm = {x: fw.mean(names=[x]) for x in WIKI}
table("table5", ["collection", "OMV", "NMV - OMV", "naive", "QQ-n", "QQ-f", "QQ-n - HIS-n"],
      [[x, m["OMV"], *(m[s] - m["OMV"] for s in ("NMV", "naive:0.10", "QQ-n:0.10", "QQ-f:0.10")), m["QQ-n:0.10"] - m["HIS-n:0.10"]] for x, m in [*dm.items(), ("mean", mw)]])
for a, b in (("naive", "OMV"), ("QQ-n", "naive"), ("QQ-oo", "QQ-n")):
    quote("5.4", f"Wikipedia: {a} - {b} at 0.10", fw.stat(f"{a}:0.10", b if b == "OMV" else f"{b}:0.10"))
say("5.4", "Wikipedia: QQ-n over HIS-n and SSL-n, QQ-f over HIS-f and SSL-f, per stage", *(fw.diff(f"QQ-{x}:{f}", f"{r}-{x}:{f}")[0] for x in "nf" for r in ("HIS", "SSL") for f in F))
W3_QL, W3_QQN = ["OMV", "QQ-oo:0.10", "QQ-oo:0.25", "QQ-oo:0.50", "QQ-n:0.50", "NMV"], ["CV", "QQ-n:0.10", "QQ-n:0.25", "QQ-n:0.50", "NMV"]
lowest("5.4", "Wikipedia: lowest point of QL over the whole migration", fw, W3_QL)
lowest("5.4", "Wikipedia: lowest point of QQ-n over the whole migration", fw, W3_QQN)
gain("5.4", "Wikipedia: their difference", fw, W3_QL, W3_QQN)
gain("5.4", "Wikipedia without unicoil -> v3: their difference", fw, W3_QL, W3_QQN, NO_UNI)
say("5.4", "Wikipedia: CV - OMV of unicoil -> v3", fw.diff("CV", "OMV", pairs=[("unicoil", "v3")])[0])
say("6", "Wikipedia: stage at which QQ-n overtakes QQ-oo", crossing(mw, F))
three = {s: np.mean([dm["dbpedia"][s], dm["hotpotqa"][s], (dm["fever"][s] + dm["climate-fever"][s]) / 2]) for s in mw}
say("5.4", "Wikipedia, FEVER and Climate-FEVER as one: naive - OMV and QQ-n - HIS-n at 0.10", three["naive:0.10"] - three["OMV"], three["QQ-n:0.10"] - three["HIS-n:0.10"])

# ---------------------------------------------------------------- the streaming protocol of Qiao et al., Section 5.4: Table 6 and Figure 6

LATE, AFTER = (2, 3, 4), [(S, s) for S in (1, 2, 3, 4) for s in range(S, 5)]  # switches; (switch, session) from the switch on


def stream(o, w):
    """{(system, switch, session): Success@5 x 100, mean over the three streams}; the static systems, stored as switch 0, at every switch"""
    zs = [dict(np.load(RES / "stream" / f"{o}__{w}" / f"stream{st}.npz")) for st in (1, 2, 3)]
    out = {}
    for k in zs[0]:
        if k.startswith("Success@5|"):
            _, s, S, x = k.split("|")
            for switch in ((1, 2, 3, 4) if S == "S0" else (int(S[1:]),)):
                out[s, switch, int(x[1:])] = 100 * float(np.mean([np.nanmean(z[k].astype(np.float64)) for z in zs]))
    return out, zs


def at(c, a, b):
    """a - b at the switch session, for the switches 2, 3 and 4"""
    return [c[a, S, S] - c[b, S, S] for S in LATE]


def span(c, a, bs):
    """the smallest and the largest a - b over all switches and sessions"""
    v = [c[a, S, s] - c[b, S, s] for b in bs for S, s in AFTER]
    return min(v), max(v)


cq, zq = stream("tiny", "v3")
c6 = {p: stream(*p)[0] for p in UP}
six, five = ({k: float(np.mean([c6[p][k] for p in ps])) for k in c6[UP[0]]} for ps in (UP, [p for p in UP if p[0] != "webis"]))
table("figure6", ["system", "switch", "session", "Success@5"], [[s, S, x, cq[s, S, x]] for s in ("OMV", "NMV", "CV-mixed", "RF", "RepF", "QQ-n", "QQ-f") for S in (1, 2, 3, 4) for x in range(5)])
COLS = (("NMV", "OMV"), ("CV-old", "OMV"), ("CV-mixed", "OMV"), ("QQ-n", "OMV"), ("QQ-f", "OMV"), ("QQ-n", "HIS-n"), ("QQ-n", "SSL-n"), ("QQ-n", "RepF"))
rows = [[name, *(float(np.mean(at(c, a, b))) if (b, 2, 2) in c else "" for a, b in COLS)]
        for name, c in [*((f"{o} -> {w}", c6[o, w]) for o, w in UP), ("mean of the six", six), ("SPLADE-Tiny -> v3", cq)]]
table("table6", ["upgrade", *(f"{a} - {b}" for a, b in COLS)], rows)
published = json.loads((Path(__file__).resolve().parent / "qiao_stream_values.json").read_text())  # static systems: a list; the others: a list per switch
d = [100 * float(np.nanmean(z[f"Success@5|{s}|S{S}|s{x}"])) - 100 * v for st, z in enumerate(zq, 1) for s, r in published[str(st)].items()
     for S, vs in (r.items() if isinstance(r, dict) else [(0, r)]) for x, v in enumerate(vs)]
say("5.4", f"stream: largest difference from Qiao et al.'s {len(d)} published values", max(abs(x) for x in d))
say("5.4", "stream: queries", len(zq[0]["query_ids"]))
say("5.4", "stream: documents", C.STREAM_DOCS)
for what, s in (("mixed index", "CV-mixed"), ("QQ-n", "QQ-n")):
    say("5.4", f"SPLADE-Tiny -> v3: {what} - OMV at the switches 2, 3 and 4", *at(cq, s, "OMV"))
for name, c in (("SPLADE-Tiny -> v3", cq), ("mean of the six", six)):
    for b, what in (("RF", "rank fusion"), ("RepF", "representation fusion")):
        say("5.4", f"{name}: QQ-n - {what}, smallest and largest", *span(c, "QQ-n", [b]))
say("5.4", "SPLADE-Tiny -> v3: QQ-n with the arriving sample - QQ-n, smallest and largest", *span(cq, "QQ-n'", ["QQ-n"]))
drops = [(p, S) for p in UP for S in (1, 2, 3, 4) if c6[p]["CV-mixed", S, S] < c6[p]["OMV", S, S]]
say("5.4", "six upgrades: mixed index - OMV at the switches 2 to 4, smallest and largest", *(f([x for p in UP for x in at(c6[p], "CV-mixed", "OMV")]) for f in (min, max)))
for q, what in (("QQ-n", "QQ-n"), ("QQ-n'", "QQ-n with the arriving sample")):
    say("5.4", f"six upgrades: smallest share of the drop at a switch that {what} recovers",
        min((c6[p][q, S, S] - c6[p]["CV-mixed", S, S]) / (c6[p]["OMV", S, S] - c6[p]["CV-mixed", S, S]) for p, S in drops))
    say("5.4", f"without webis -> v3: {what} - the two fusions, smallest and largest", *span(five, q, ["RF", "RepF"]))

table("text", ["section", "what", "value", "ci low", "ci high"], TEXT)
print(f"5 tables, the data of 5 figures and {len(TEXT)} rows of numbers written to {OUT}")
