"""Extension of ../run_benchmark.py (unchanged): (A) Scania APS on the FULL official 16,000-row test set with
Scania's own misclassification cost under a top-k% inspection budget; (B) UCI hydraulic rig (id 447), severe
internal pump leakage. Conventions (loading, preprocessing, models, tuning space, recall@k tie handling) are
imported from ../run_benchmark.py. Per-run results are appended to results/extension_runs.jsonl (resumable).
"""

import argparse
import json
import math
import sys
import time
import warnings
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import run_benchmark as rb  # noqa: E402

warnings.filterwarnings("ignore")

MODELS = rb.MODELS
COST_FP, COST_FN = 10, 500
COST_QUOTE = ('Cost_1 = 10 and cost_2 = 500 ... In this case Cost_1 refers to the cost that an unnessecary check '
              'needs to be done by an mechanic at an workshop, while Cost_2 refer to the cost of missing a faulty '
              'truck, which may cause a breakdown. Total_cost = Cost_1*No_Instances + Cost_2*No_Instances.')
APS_SIZES = [1600, 3200, 6400]
APS_SEEDS = list(range(5))
APS_BUDGETS = [0.025, 0.05, 0.10]
HYD_SIZES = [100, 200, 400, 800]
HYD_SEEDS = list(range(10))
HYD_SENSORS = ["PS1", "PS2", "PS3", "PS4", "PS5", "PS6", "EPS1", "FS1", "FS2", "TS1", "TS2", "TS3", "TS4",
               "VS1", "CE", "CP", "SE"]


# ---------------------------------------------------------------- metrics

def caught_at(y, s, frac):
    """Expected failures in the top ceil(frac*n) (fractional tie split, identical to rb.recall_at)."""
    return rb.recall_at(y, s, frac) * y.sum(), math.ceil(frac * len(y))


def budget_cost(y, s, frac):
    caught, k = caught_at(y, s, frac)
    return float(COST_FP * (k - caught) + COST_FN * (y.sum() - caught))


def reference_costs(y):
    P, N = int(y.sum()), len(y)
    rnd = {}
    for f in APS_BUDGETS:
        k = math.ceil(f * N)
        caught = k * P / N
        rnd[fkey(f)] = float(COST_FP * (k - caught) + COST_FN * (P - caught))
    return {"checkNothing": float(COST_FN * P), "checkEverything": float(COST_FP * (N - P)), "random": rnd}


def fkey(f):
    return f"{f * 100:g}"


def aps_metrics(y, s):
    m = {"averagePrecision": float(average_precision_score(y, s)), "rocAuc": float(roc_auc_score(y, s)),
         "recall5": rb.recall_at(y, s, 0.05), "recall10": rb.recall_at(y, s, 0.10)}
    for f in APS_BUDGETS:
        m[f"cost{fkey(f).replace('.', '_')}"] = budget_cost(y, s, f)
    return m


def hyd_metrics(y, s):
    return {"averagePrecision": float(average_precision_score(y, s)), "rocAuc": float(roc_auc_score(y, s)),
            "recall10": rb.recall_at(y, s, 0.10), "recall20": rb.recall_at(y, s, 0.20)}


# ---------------------------------------------------------------- models

def chunked_proba(clf, X, chunk):
    idx = list(clf.classes_).index(1)
    if not chunk or len(X) <= chunk:
        return clf.predict_proba(X)[:, idx]
    return np.concatenate([clf.predict_proba(X[i:i + chunk])[:, idx] for i in range(0, len(X), chunk)])


def run_models(X_ctx, y_ctx, X_te, y_te, seed, ckpt, metric_fn, chunk):
    out = {}
    for name in MODELS:
        t0 = time.perf_counter()
        info = {}
        if name == "TabICLv2":
            clf = rb.make_tabicl(ckpt, seed).fit(X_ctx, y_ctx)
            s = chunked_proba(clf, X_te, chunk)
        else:
            if name == "GB default":
                clf = HistGradientBoostingClassifier(random_state=seed).fit(X_ctx, y_ctx)
            elif name == "GB tuned":
                clf, info = rb.tune_gb(X_ctx, y_ctx, seed)
            else:
                clf = make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=5000))
                clf.fit(X_ctx, y_ctx)
            s = clf.predict_proba(X_te)[:, list(clf.classes_).index(1)]
        sec = time.perf_counter() - t0
        out[name] = {**metric_fn(y_te, s), "seconds": sec, **({"tuning": info} if info else {})}
    return out


# ---------------------------------------------------------------- data

def load_aps_full(data_dir):
    Xtr, ytr = rb.load_aps(data_dir / "aps" / "aps_failure_training_set.csv")
    Xts, yts = rb.load_aps(data_dir / "aps" / "aps_failure_test_set.csv")
    return Xtr, ytr, Xts, yts


def load_hydraulic(zip_path):
    """34 features: per-cycle mean and std (numpy default, ddof=0) of each of the 17 sensor files.
    Target: profile col 3 (internal pump leakage) == 2 (severe). Features cached next to the zip."""
    cache = zip_path.with_name("hydraulic_features.npz")
    if cache.exists():
        d = np.load(cache)
        X, prof = d["X"], d["profile"]
    else:
        import pandas as pd
        with ZipFile(zip_path) as z:
            names = {Path(n).name: n for n in z.namelist()}
            feats = []
            for s in HYD_SENSORS:
                a = pd.read_csv(z.open(names[f"{s}.txt"]), sep="\t", header=None).to_numpy(float)
                feats += [a.mean(axis=1), a.std(axis=1)]
            prof = pd.read_csv(z.open(names["profile.txt"]), sep="\t", header=None).to_numpy(float)
        X = np.column_stack(feats)
        np.savez(cache, X=X, profile=prof)
    return X, (prof[:, 2] == 2).astype(int), prof


# ---------------------------------------------------------------- runner

def open_log(path):
    done = {}
    if path.exists():
        for line in path.read_text().splitlines():
            r = json.loads(line)
            done[r["key"]] = r
    return done, path.open("a")


def part_a(args, done, log):
    Xtr, ytr, Xts, yts = load_aps_full(args.data_dir)
    seeds_for = {n: APS_SEEDS for n in APS_SIZES}
    if args.seeds_6400 is not None:
        seeds_for[6400] = APS_SEEDS[: args.seeds_6400]
    for n in args.aps_sizes:
        for seed in seeds_for.get(n, APS_SEEDS):
            key = f"aps_full|{n}|{seed}"
            if key in done:
                continue
            t0 = time.perf_counter()
            idx, redraws = rb.stratified_context(ytr, n, seed)
            prep = rb.fit_prep(Xtr[idx], ytr[idx], True)
            res = run_models(prep(Xtr[idx]), ytr[idx], prep(Xts), yts, seed, args.checkpoint, aps_metrics, args.chunk)
            rec = {"key": key, "dataset": "aps_full", "n": n, "seed": seed, "redraws": redraws,
                   "ctxPos": int(ytr[idx].sum()), "testRows": len(yts), "testPos": int(yts.sum()), "results": res}
            done[key] = rec
            log.write(json.dumps(rec) + "\n")
            log.flush()
            print(key, {m: (round(r["averagePrecision"], 3), int(r["cost5"]), round(r["seconds"], 1))
                        for m, r in res.items()}, f"total {time.perf_counter() - t0:.0f}s", flush=True)


def part_b(args, done, log):
    X, y, _ = load_hydraulic(args.hydraulic_zip)
    pool, test = train_test_split(np.arange(len(y)), test_size=800, stratify=y, random_state=0)
    pool, test = np.sort(pool), np.sort(test)
    for seed in HYD_SEEDS[: args.hyd_seeds]:
        for n in HYD_SIZES:
            key = f"hydraulic|{n}|{seed}"
            if key in done:
                continue
            idx, redraws = rb.stratified_context(y[pool], n, seed)
            idx = pool[idx]
            res = run_models(X[idx], y[idx], X[test], y[test], seed, args.checkpoint, hyd_metrics, 0)
            rec = {"key": key, "dataset": "hydraulic", "n": n, "seed": seed, "redraws": redraws,
                   "ctxPos": int(y[idx].sum()), "testRows": len(test), "testPos": int(y[test].sum()), "results": res}
            done[key] = rec
            log.write(json.dumps(rec) + "\n")
            log.flush()
            print(key, {m: round(r["averagePrecision"], 3) for m, r in res.items()}, flush=True)


def check_chunking(args):
    """Small case: n=1600 seed 0 context, first 2,000 official test rows; unchunked vs chunks of 500."""
    Xtr, ytr, Xts, yts = load_aps_full(args.data_dir)
    idx, _ = rb.stratified_context(ytr, 1600, 0)
    prep = rb.fit_prep(Xtr[idx], ytr[idx], True)
    clf = rb.make_tabicl(args.checkpoint, 0).fit(prep(Xtr[idx]), ytr[idx])
    Xt = prep(Xts[:2000])
    a = chunked_proba(clf, Xt, 0)
    b = chunked_proba(clf, Xt, 500)
    res = {"rows": 2000, "chunk": 500, "maxAbsDiff": float(np.abs(a - b).max()),
           "spearmanRankIdentical": bool((np.argsort(a, kind="stable") == np.argsort(b, kind="stable")).all())}
    print(json.dumps(res))
    (args.out / "chunk_check.json").write_text(json.dumps(res, indent=1) + "\n")


# ---------------------------------------------------------------- summary

def curve_paired(rs, keys, paired_metrics, lower_better):
    curve, paired = [], []
    for n in sorted({r["n"] for r in rs}):
        sub = [r for r in rs if r["n"] == n]
        for m in MODELS:
            e = {"contextSize": n, "model": m, "runs": len(sub)}
            for k, short in keys:
                v = np.array([r["results"][m][k] for r in sub])
                e[f"{short}Mean"] = float(v.mean())
                e[f"{short}Std"] = float(v.std(ddof=1)) if len(sub) > 1 else 0.0
            if m == "GB tuned":
                e["tuningFallbacks"] = sum("fallback" in r["results"][m].get("tuning", {}) for r in sub)
            curve.append(e)
        for metric, name in paired_metrics:
            a = np.array([r["results"]["TabICLv2"][metric] for r in sub])
            g = np.array([r["results"]["GB tuned"][metric] for r in sub])
            if metric in lower_better:
                a, g = -a, -g
            paired.append({"contextSize": n, "metric": name, "tabiclWins": int((a > g + 1e-9).sum()),
                           "ties": int((np.abs(a - g) <= 1e-9).sum()), "gbTunedWins": int((g > a + 1e-9).sum())})
    return curve, paired


def summarize(args, done, deviations):
    runs = list(done.values())
    out = {"generatedAt": datetime.now(timezone.utc).isoformat(timespec="seconds"), "protocol": PROTOCOL,
           "versions": {**{p: version(p) for p in ["tabicl", "scikit-learn", "torch", "numpy"]},
                        "python": sys.version.split()[0]},
           "costDefinition": {"source": "aps_failure_description.txt", "quote": COST_QUOTE,
                              "costFalsePositive": COST_FP, "costFalseNegative": COST_FN},
           "aps_full": None, "hydraulic": None, "deviations": deviations}
    if (args.out / "chunk_check.json").exists():
        out["chunkCheck"] = json.loads((args.out / "chunk_check.json").read_text())
    ra = [r for r in runs if r["dataset"] == "aps_full"]
    if ra:
        _, _, _, yts = load_aps_full(args.data_dir)
        keys = [("averagePrecision", "ap"), ("rocAuc", "auc"), ("recall5", "recall5"), ("recall10", "recall10"),
                ("cost2_5", "cost2_5"), ("cost5", "cost5"), ("cost10", "cost10"), ("seconds", "seconds")]
        curve, paired = curve_paired(ra, keys, [("averagePrecision", "averagePrecision"), ("cost5", "cost5")], {"cost5"})
        out["aps_full"] = {"testRows": len(yts), "testFailures": int(yts.sum()), "prevalence": float(yts.mean()),
                           "reference": reference_costs(yts), "curve": curve, "paired": paired,
                           "contextRedraws": int(sum(r["redraws"] for r in ra))}
    rh = [r for r in runs if r["dataset"] == "hydraulic"]
    if rh:
        X, y, prof = load_hydraulic(args.hydraulic_zip)
        keys = [("averagePrecision", "ap"), ("rocAuc", "auc"), ("recall10", "recall10"), ("recall20", "recall20"),
                ("seconds", "seconds")]
        # balanced design: keep seeds completed at every n
        ns = {r["n"] for r in rh}
        full = {sd for sd in {r["seed"] for r in rh} if sum(r["seed"] == sd for r in rh) == len(ns)}
        rh = [r for r in rh if r["seed"] in full]
        curve, paired = curve_paired(rh, keys, [("averagePrecision", "averagePrecision")], set())
        out["hydraulic"] = {"cycles": len(y), "features": X.shape[1], "testRows": rh[0]["testRows"],
                            "testFailures": rh[0]["testPos"], "positiveRate": float(y.mean()),
                            "targetDefinition": "profile.txt column 3 (internal pump leakage) == 2 (severe leakage)",
                            "pumpLeakageCounts": {str(int(v)): int((prof[:, 2] == v).sum()) for v in np.unique(prof[:, 2])},
                            "curve": curve, "paired": paired, "contextRedraws": int(sum(r["redraws"] for r in rh))}
    (args.out / "extension_summary.json").write_text(json.dumps(out, indent=1) + "\n")
    return out


PROTOCOL = {
    "partA": ("Scania APS. Test = full official test set (16,000 rows, 375 failures), no subsampling. Context = stratified draw "
              "of n in {1600,3200,6400} rows from the official 60,000-row training set (rb.stratified_context, random_state=seed), "
              "seeds 0-4. 'na' -> missing; preprocessing fitted on context only (keep columns >=50% non-missing with non-zero std, "
              "median impute, SelectKBest(f_classif, k=min(64, kept)))."),
    "partB": ("UCI 447 hydraulic rig, 2,205 cycles. Features = per-cycle mean and std of each of the 17 sensor files (34). "
              "Target = profile.txt column 3 (internal pump leakage) == 2 (severe). Fixed stratified test of 800 cycles "
              "(train_test_split random_state=0); context = stratified draw of n in {100,200,400,800} from the remaining 1,405 "
              "(random_state=seed), seeds 0-9. No preprocessing. Not a time-ordered deployment test."),
    "models": {"TabICLv2": "TabICLClassifier(tabicl-classifier-v2-20260212, n_estimators=4, n_jobs=4, device=cpu, random_state=seed); no tuning; test rows scored in chunks of --chunk rows against the same fitted context",
               "GB default": "HistGradientBoostingClassifier(random_state=seed)",
               "GB tuned": "identical to run_benchmark.tune_gb (RandomizedSearchCV n_iter=20, StratifiedKFold(min(3,#pos)), AP scoring)",
               "Logistic regression": "StandardScaler + LogisticRegression(class_weight='balanced', max_iter=5000)"},
    "metrics": ("AP, ROC AUC, recall@k% (top ceil(k*n_test), fractional tie split, = run_benchmark.recall_at), wall-clock seconds "
                "(fit+predict, + tuning for GB tuned). APS cost at budget k in {2.5,5,10}%: check the top ceil(k*16000) by score; "
                "cost = 10 x (checked non-failures) + 500 x (failures not checked), ties split fractionally (expected value). "
                "References: check nothing = 500 x 375; check everything = 10 x 15,625; random at k = analytic expectation."),
    "paired": "per n: runs where TabICLv2 better / equal / worse than GB tuned (AP higher is better; cost lower is better)",
    "std": "sample std (ddof=1)",
}


def main():
    build = Path(__file__).resolve().parents[3] / "archive" / "build-history" / ".build-foundationagents-demo"
    here = Path(__file__).resolve().parent
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--part", choices=["A", "B", "check", "summary"], required=True)
    p.add_argument("--data-dir", type=Path, default=build / "data")
    p.add_argument("--hydraulic-zip", type=Path, default=build / "data" / "hydraulic" / "hydraulic.zip")
    p.add_argument("--checkpoint", type=str, default=str(build / "tabicl-classifier-v2-20260212.ckpt"))
    p.add_argument("--out", type=Path, default=here / "results")
    p.add_argument("--aps-sizes", type=int, nargs="+", default=APS_SIZES)
    p.add_argument("--seeds-6400", type=int, default=None, help="reduce seeds for n=6400 (budget fallback)")
    p.add_argument("--hyd-seeds", type=int, default=10)
    p.add_argument("--chunk", type=int, default=4000, help="TabICL test-row chunk size (0 = unchunked)")
    p.add_argument("--deviation", action="append", default=[], help="deviation note recorded in the summary")
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.part == "check":
        return check_chunking(args)
    done, log = open_log(args.out / "extension_runs.jsonl")
    if args.part == "A":
        part_a(args, done, log)
    elif args.part == "B":
        part_b(args, done, log)
    log.close()
    dev_path = args.out / "deviations.json"
    devs = json.loads(dev_path.read_text()) if dev_path.exists() else []
    devs += [d for d in args.deviation if d not in devs]
    dev_path.write_text(json.dumps(devs, indent=1) + "\n")
    s = summarize(args, done, devs)
    print(json.dumps({k: s[k] is not None for k in ["aps_full", "hydraulic"]}))


if __name__ == "__main__":
    main()
