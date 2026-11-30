"""Multi-dataset, multi-seed benchmark: TabICLv2 (frozen, in-context) vs gradient boosting baselines
for ranking production units / machines for inspection.

Protocol is fixed in advance and documented in benchmark/README.md and in summary.json["protocol"].
Per-run results are appended to <out>/runs.jsonl so an interrupted run resumes where it stopped.
"""

import argparse
import hashlib
import io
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
import pandas as pd
from scipy.stats import loguniform
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

SIZES = [100, 200, 400, 800, 1600]
SEEDS = list(range(10))
MODELS = ["TabICLv2", "GB default", "GB tuned", "Logistic regression"]
TUNE_ITER = 20
TUNE_SPACE = {
    "learning_rate": loguniform(0.01, 0.3),
    "max_leaf_nodes": [7, 15, 31, 63],
    "max_depth": [None, 3, 5, 8],
    "min_samples_leaf": [5, 10, 20, 40],
    "l2_regularization": [0.0, 0.1, 1.0, 10.0],
    "max_iter": [50, 100, 200, 400],
}
AI4I_FEATURES = ["Type", "Air temperature [K]", "Process temperature [K]",
                 "Rotational speed [rpm]", "Torque [Nm]", "Tool wear [min]"]
AI4I_LEAK = ["TWF", "HDF", "PWF", "OSF", "RNF"]
TYPE_CODE = {"L": 0, "M": 1, "H": 2}
SOURCES = {
    "secom": "https://archive.ics.uci.edu/dataset/179/secom",
    "ai4i": "https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset",
    "aps": "https://archive.ics.uci.edu/dataset/421/aps+failure+at+scania+trucks",
}


# ---------------------------------------------------------------- data

def load_secom(archive_path):
    """Identical to ../benchmark.py: rows sorted chronologically by timestamp."""
    with ZipFile(archive_path) as archive:
        features = np.loadtxt(io.BytesIO(archive.read("secom.data")))
        labels = archive.read("secom_labels.data").decode().splitlines()
    times, outcomes = [], []
    for line in labels:
        outcome, timestamp = line.split(maxsplit=1)
        outcomes.append(int(outcome) == 1)
        times.append(datetime.strptime(timestamp.strip().strip('"'), "%d/%m/%Y %H:%M:%S"))
    order = np.argsort(times, kind="stable")
    return features[order], np.array(outcomes, dtype=int)[order], np.array(times)[order]


def chronological_boundary(times, ratio):
    boundary = round(len(times) * ratio)
    while times[boundary - 1] == times[boundary]:
        boundary -= 1
    return boundary


def load_ai4i(path):
    df = pd.read_csv(path, encoding="utf-8-sig")
    X = df[AI4I_FEATURES].copy()
    X["Type"] = X["Type"].map(TYPE_CODE)
    return df, X.to_numpy(float), df["Machine failure"].to_numpy(int)


def load_aps(path):
    df = pd.read_csv(path, skiprows=20, na_values=["na"])
    y = (df.pop("class") == "pos").to_numpy(int)
    return df.to_numpy(float), y


def safe_f_classif(X, y):
    f, p = f_classif(X, y)
    return np.nan_to_num(f, nan=0.0, posinf=1e12), np.nan_to_num(p, nan=1.0)


def fit_prep(X_ctx, y_ctx, select):
    """SECOM rule (from ../benchmark.py), fitted on context only: keep columns >=50% non-missing with
    non-zero std, median-impute, SelectKBest(f_classif, k<=64). select=False -> identity."""
    if not select:
        return lambda X: X
    retained = np.flatnonzero((np.isfinite(X_ctx).sum(axis=0) >= len(X_ctx) / 2)
                              & (np.nanstd(X_ctx, axis=0) > 0))
    prep = make_pipeline(SimpleImputer(strategy="median"),
                         SelectKBest(safe_f_classif, k=min(64, len(retained))))
    prep.fit(X_ctx[:, retained], y_ctx)
    return lambda X: prep.transform(X[:, retained])


def stratified_context(y_pool, n, seed, min_pos=2):
    """Stratified draw of n indices; redraw deterministically (seed + 1000*k) if < min_pos positives."""
    for attempt in range(50):
        idx, _ = train_test_split(np.arange(len(y_pool)), train_size=n, stratify=y_pool,
                                  random_state=seed + 1000 * attempt)
        if y_pool[idx].sum() >= min_pos:
            return np.sort(idx), attempt
    raise RuntimeError("could not draw context with enough positives")


# ---------------------------------------------------------------- models & metrics

def recall_at(y, s, frac):
    """Fraction of test failures within the top-k scores, k = ceil(frac*n). Ties at the cut-off are
    split fractionally (expected value under random tie-breaking), so constant scores give ~frac."""
    k = math.ceil(frac * len(y))
    t = np.sort(s)[::-1][k - 1]
    above, tied = s > t, s == t
    caught = y[above].sum() + (k - above.sum()) / tied.sum() * y[tied].sum()
    return float(caught / y.sum())


def metrics(y, s):
    return {"averagePrecision": float(average_precision_score(y, s)),
            "rocAuc": float(roc_auc_score(y, s)),
            "recall10": recall_at(y, s, 0.10), "recall20": recall_at(y, s, 0.20)}


def make_tabicl(checkpoint, seed):
    from tabicl import TabICLClassifier
    return TabICLClassifier(model_path=checkpoint, allow_auto_download=False, device="cpu",
                            n_estimators=4, n_jobs=4, random_state=seed)


def tune_gb(X, y, seed):
    """Randomized search (20 configs, stratified 3-fold, AP). Fallbacks: n_splits=min(3, #pos);
    if #pos < 2 or every config fails -> default HGB. Returns (fitted model, info)."""
    n_pos = int(y.sum())
    n_splits = min(3, n_pos, int(len(y) - n_pos))
    if n_splits < 2:
        return HistGradientBoostingClassifier(random_state=seed).fit(X, y), {"fallback": "too few positives"}
    search = RandomizedSearchCV(
        HistGradientBoostingClassifier(random_state=seed), TUNE_SPACE, n_iter=TUNE_ITER,
        scoring="average_precision", cv=StratifiedKFold(n_splits, shuffle=True, random_state=seed),
        random_state=seed, n_jobs=4, error_score=np.nan, refit=True)
    try:
        search.fit(X, y)
        if not np.isfinite(search.best_score_):
            raise ValueError("all configs NaN")
    except Exception as exc:  # noqa: BLE001
        return HistGradientBoostingClassifier(random_state=seed).fit(X, y), {"fallback": str(exc)[:80]}
    params = {k: (float(v) if isinstance(v, (float, np.floating)) else v) for k, v in search.best_params_.items()}
    return search.best_estimator_, {"folds": n_splits, "cvAP": float(search.best_score_), "best": params}


def run_models(X_ctx, y_ctx, X_te, y_te, seed, checkpoint, keep_scores=False):
    out = {}
    for name in MODELS:
        t0 = time.perf_counter()
        info = {}
        if name == "TabICLv2":
            clf = make_tabicl(checkpoint, seed).fit(X_ctx, y_ctx)
        elif name == "GB default":
            clf = HistGradientBoostingClassifier(random_state=seed).fit(X_ctx, y_ctx)
        elif name == "GB tuned":
            clf, info = tune_gb(X_ctx, y_ctx, seed)
        else:
            clf = make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=5000))
            clf.fit(X_ctx, y_ctx)
        s = clf.predict_proba(X_te)[:, list(clf.classes_).index(1)]
        sec = time.perf_counter() - t0
        out[name] = {**metrics(y_te, s), "seconds": sec, **({"tuning": info} if info else {})}
        if keep_scores:
            out[name]["_clf"], out[name]["_scores"] = clf, s
    return out


# ---------------------------------------------------------------- experiment plans

def secom_tasks(secom_zip, quick):
    """Rolling origin: three consecutive test windows of 12.5% of rows each (chronological boundaries at
    62.5/75/87.5/100%). Context = the n most recent records before the window start. Plus the primary
    split identical to ../benchmark.py (test = latest 25%), with n up to the full 1,175 earlier records."""
    X, y, times = load_secom(secom_zip)
    b = [chronological_boundary(times, r) for r in (0.625, 0.75, 0.875)] + [len(y)]
    tasks = []
    windows = [(f"window{i + 1}", b[i], b[i + 1]) for i in range(3)]
    sizes = [100, 400] if quick else SIZES
    for wname, start, end in windows:
        for n in sizes:
            if n <= start:
                tasks.append(("secom", "rolling", wname, n, 0, start - n, start, start, end))
    p = b[1]
    for n in ([100, 400] if quick else [100, 200, 400, 800]) + [p]:
        tasks.append(("secom", "primary", "latest25", n, 0, p - n, p, p, len(y)))
    return X, y, times, b, tasks


def run_all(args):
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    runs_path = out / "runs.jsonl"
    done = {}
    if runs_path.exists():
        for line in runs_path.read_text().splitlines():
            r = json.loads(line)
            done[r["key"]] = r
    log = runs_path.open("a")

    def record(key, payload):
        payload["key"] = key
        done[key] = payload
        log.write(json.dumps(payload) + "\n")
        log.flush()

    sizes = [100, 400] if args.quick else SIZES
    seeds = SEEDS[: args.seeds] if not args.quick else [0, 1]
    ckpt = str(args.checkpoint)
    info = {}

    # ---- SECOM
    X, y, times, b, tasks = secom_tasks(args.data_dir / "secom.zip" if (args.data_dir / "secom.zip").exists()
                                        else args.secom, args.quick)
    info["secom"] = {"rows": len(y), "features": X.shape[1], "boundaries": b,
                     "windows": {f"window{i + 1}": {"start": times[b[i]].isoformat(), "end": times[b[i + 1] - 1].isoformat(),
                                                    "rows": b[i + 1] - b[i], "failures": int(y[b[i]:b[i + 1]].sum())}
                                 for i in range(3)},
                     "primary": {"testRows": len(y) - b[1], "testFailures": int(y[b[1]:].sum())}}
    for (_, scheme, wname, n, seed, c0, c1, t0, t1) in tasks:
        key = f"secom|{scheme}|{wname}|{n}|{seed}"
        if key in done:
            continue
        Xc, yc = X[c0:c1], y[c0:c1]
        prep = fit_prep(Xc, yc, select=True)
        res = run_models(prep(Xc), yc, prep(X[t0:t1]), y[t0:t1], seed, ckpt)
        record(key, {"dataset": "secom", "scheme": scheme, "window": wname, "n": n, "seed": seed,
                     "ctxPos": int(yc.sum()), "testRows": t1 - t0, "testPos": int(y[t0:t1].sum()), "results": res})
        print(key, {m: round(r["averagePrecision"], 3) for m, r in res.items()}, flush=True)

    # ---- AI4I
    df, Xa, ya = load_ai4i(args.data_dir / "ai4i" / "ai4i2020.csv")
    pool_idx, test_idx = train_test_split(np.arange(len(ya)), test_size=2000, stratify=ya, random_state=0)
    pool_idx, test_idx = np.sort(pool_idx), np.sort(test_idx)
    info["ai4i"] = {"rows": len(ya), "features": Xa.shape[1], "testRows": len(test_idx), "testFailures": int(ya[test_idx].sum())}
    # ---- APS
    Xtr, ytr = load_aps(args.data_dir / "aps" / "aps_failure_training_set.csv")
    Xts, yts = load_aps(args.data_dir / "aps" / "aps_failure_test_set.csv")
    _, aps_test = train_test_split(np.arange(len(yts)), test_size=4000, stratify=yts, random_state=0)
    aps_test = np.sort(aps_test)
    info["aps"] = {"rows": len(ytr) + len(yts), "trainRows": len(ytr), "officialTestRows": len(yts),
                   "features": Xtr.shape[1], "testRows": len(aps_test), "testFailures": int(yts[aps_test].sum())}

    plans = {"ai4i": (Xa[pool_idx], ya[pool_idx], Xa[test_idx], ya[test_idx], False),
             "aps": (Xtr, ytr, Xts[aps_test], yts[aps_test], True)}
    for ds in args.datasets:
        if ds == "secom":
            continue
        Xp, yp, Xt, yt, select = plans[ds]
        for seed in seeds:  # seed-outer: a time-truncated run still has balanced seeds across n
            for n in sizes:
                key = f"{ds}|random|-|{n}|{seed}"
                if key in done:
                    continue
                idx, redraws = stratified_context(yp, n, seed)
                prep = fit_prep(Xp[idx], yp[idx], select)
                res = run_models(prep(Xp[idx]), yp[idx], prep(Xt), yt, seed, ckpt)
                record(key, {"dataset": ds, "scheme": "random", "window": "-", "n": n, "seed": seed, "redraws": redraws,
                             "ctxPos": int(yp[idx].sum()), "testRows": len(yt), "testPos": int(yt.sum()), "results": res})
                print(key, {m: round(r["averagePrecision"], 3) for m, r in res.items()},
                      f"tabicl {res['TabICLv2']['seconds']:.1f}s", flush=True)
    log.close()

    demo = build_demo(df, Xa, ya, pool_idx, test_idx, ckpt)
    (out / "demo_replay.json").write_text(json.dumps(demo, indent=1) + "\n")
    summary = summarize(list(done.values()), info, args, (args.data_dir / "secom.zip" if (args.data_dir / "secom.zip").exists() else args.secom))
    (out / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    print(json.dumps(summary["headline"], indent=1))


# ---------------------------------------------------------------- demo replay

DEMO_FEATS = [("type", "Product grade", "", "Type"),
              ("airTemp", "Air temperature", "K", "Air temperature [K]"),
              ("processTemp", "Process temperature", "K", "Process temperature [K]"),
              ("rpm", "Rotational speed", "rpm", "Rotational speed [rpm]"),
              ("torque", "Torque", "Nm", "Torque [Nm]"),
              ("toolWear", "Tool wear", "min", "Tool wear [min]")]
FAILURE_NAMES = {"TWF": "Tool wear", "HDF": "Heat dissipation", "PWF": "Power", "OSF": "Overstrain", "RNF": "Random"}
TYPE_NAME = {0: "L", 1: "M", 2: "H"}


def build_demo(df, Xa, ya, pool_idx, test_idx, ckpt):
    """Context: the n=800, seed-0 draw used in the benchmark. Shift: stratified 400-row subsample of the
    fixed test set (random_state=0, redraw with +1000 until >=12 failures), listed in UDI order."""
    ctx, _ = stratified_context(ya[pool_idx], 800, 0)
    ctx = pool_idx[ctx]
    yt = ya[test_idx]
    for attempt in range(50):
        shift, _ = train_test_split(np.arange(len(yt)), train_size=400, stratify=yt, random_state=attempt * 1000)
        if yt[shift].sum() >= 12:
            break
    shift = np.sort(test_idx[shift])
    Xc, yc, Xs, ys = Xa[ctx], ya[ctx], Xa[shift], ya[shift]
    typical = np.median(Xc, axis=0)
    vals, counts = np.unique(Xc[:, 0], return_counts=True)
    typical[0] = vals[np.argmax(counts)]

    tab = make_tabicl(ckpt, 0).fit(Xc, yc)
    s_tab = tab.predict_proba(Xs)[:, 1]
    gb, _ = tune_gb(Xc, yc, 0)
    s_gb = gb.predict_proba(Xs)[:, 1]
    # occlusion: all 400 rows x 6 features in one batched predict
    occl = np.repeat(Xs, Xs.shape[1], axis=0)
    for j in range(Xs.shape[1]):
        occl[j::Xs.shape[1], j] = typical[j]
    s_occ = tab.predict_proba(occl)[:, 1].reshape(len(Xs), Xs.shape[1])
    contrib = s_tab[:, None] - s_occ

    def fmt(j, v):
        return TYPE_NAME[int(v)] if j == 0 else float(v)

    rows = []
    for i, gi in enumerate(shift):
        r = df.iloc[gi]
        ftype = next((FAILURE_NAMES[c] for c in AI4I_LEAK if r[c] == 1), None) if ys[i] == 1 else None
        order = np.argsort(-contrib[i], kind="stable")
        rows.append({
            "id": int(r["UDI"]),
            "values": {DEMO_FEATS[j][0]: fmt(j, Xs[i, j]) for j in range(6)},
            "actual": int(ys[i]), "failureType": ftype,
            "scores": {"TabICLv2": float(s_tab[i]), "GB tuned": float(s_gb[i])},
            "reasons": {"TabICLv2": [{"feature": DEMO_FEATS[j][0], "value": fmt(j, Xs[i, j]),
                                      "typical": fmt(j, typical[j]), "contribution": float(contrib[i, j])} for j in order]},
        })
    return {
        "dataset": "AI4I 2020 (synthetic, UCI)",
        "note": ("Synthetic milling-process data (UCI id 601, CC BY 4.0). Context = 800 labelled records "
                 "(stratified draw, seed 0); shift = 400 records stratified from the held-out test set "
                 f"(random_state={attempt * 1000}), in UDI order. Reasons are occlusion attributions: score drop "
                 "when one feature is replaced by its context median (mode for product grade). They describe model "
                 "sensitivity, not physical causes. Failure-mode columns are never model inputs; failureType is "
                 "shown only after reveal. 'Random' failures are by construction unpredictable."),
        "contextRows": 800, "testRows": int(len(shift)), "testFailures": int(ys.sum()),
        "features": [{"key": k, "label": lab, "unit": u} for k, lab, u, _ in
                     [DEMO_FEATS[4], DEMO_FEATS[5], DEMO_FEATS[3], DEMO_FEATS[2], DEMO_FEATS[1], DEMO_FEATS[0]]],
        "typical": {DEMO_FEATS[j][0]: fmt(j, typical[j]) for j in range(6)},
        "metrics": {"TabICLv2": {"averagePrecision": float(average_precision_score(ys, s_tab)), "rocAuc": float(roc_auc_score(ys, s_tab))},
                    "GB tuned": {"averagePrecision": float(average_precision_score(ys, s_gb)), "rocAuc": float(roc_auc_score(ys, s_gb))}},
        "rows": rows,
    }


# ---------------------------------------------------------------- summary

def sha(path):
    with open(path, "rb") as fh:
        return hashlib.file_digest(fh, "sha256").hexdigest()


def summarize(runs, info, args, secom_zip):
    meta = {
        "secom": ("UCI SECOM (semiconductor line)", "real", info["secom"]["rows"], info["secom"]["features"],
                  info["secom"]["primary"]["testRows"], info["secom"]["primary"]["testFailures"]),
        "ai4i": ("AI4I 2020 Predictive Maintenance", "synthetic", info["ai4i"]["rows"], info["ai4i"]["features"],
                 info["ai4i"]["testRows"], info["ai4i"]["testFailures"]),
        "aps": ("APS Failure at Scania Trucks", "real", info["aps"]["rows"], info["aps"]["features"],
                info["aps"]["testRows"], info["aps"]["testFailures"]),
    }

    def curve_and_paired(rs):
        curve, paired = [], []
        for n in sorted({r["n"] for r in rs}):
            sub = [r for r in rs if r["n"] == n]
            for m in MODELS:
                v = lambda k: np.array([r["results"][m][k] for r in sub])  # noqa: E731
                e = {"contextSize": n, "model": m, "runs": len(sub)}
                for k, short in [("averagePrecision", "ap"), ("rocAuc", "auc"), ("recall10", "recall10"), ("recall20", "recall20")]:
                    e[f"{short}Mean"], e[f"{short}Std"] = float(v(k).mean()), float(v(k).std(ddof=1)) if len(sub) > 1 else 0.0
                e["secondsMean"] = float(v("seconds").mean())
                if m == "GB tuned":
                    e["tuningFallbacks"] = sum("fallback" in r["results"][m].get("tuning", {}) for r in sub)
                curve.append(e)
            for metric in ["averagePrecision", "recall20"]:
                a = np.array([r["results"]["TabICLv2"][metric] for r in sub])
                g = np.array([r["results"]["GB tuned"][metric] for r in sub])
                paired.append({"contextSize": n, "metric": metric, "tabiclWins": int((a > g + 1e-12).sum()),
                               "ties": int((np.abs(a - g) <= 1e-12).sum()), "gbTunedWins": int((g > a + 1e-12).sum())})
        return curve, paired

    datasets, headline = [], {}
    for ds in ["secom", "ai4i", "aps"]:
        rs = [r for r in runs if r["dataset"] == ds]
        if not rs:
            continue
        name, kind, rows, feats, te_rows, te_fail = meta[ds]
        main = [r for r in rs if r["scheme"] in ("rolling", "random")]
        if ds != "secom":  # keep only seeds completed at every context size (balanced design)
            n_sizes = len({r["n"] for r in main})
            full = {sd for sd in {r["seed"] for r in main} if sum(r["seed"] == sd for r in main) == n_sizes}
            main = [r for r in main if r["seed"] in full]
        curve, paired = curve_and_paired(main)
        prev = te_fail / te_rows
        entry = {"key": ds, "name": name, "kind": kind, "source": SOURCES[ds], "rows": rows, "features": feats,
                 "testRows": te_rows, "testFailures": te_fail, "prevalence": prev,
                 "random": {"averagePrecision": prev, "recall10": 0.1, "recall20": 0.2},
                 "curve": curve, "paired": paired}
        if ds == "secom":
            entry["curveNote"] = ("curve/paired = rolling origin, 3 chronological test windows of 12.5% each; "
                                  "testRows/testFailures/prevalence/random refer to the primary latest-25% split")
            entry["windows"] = info["secom"]["windows"]
            entry["random"]["rollingPrevalence"] = {w: d["failures"] / d["rows"] for w, d in info["secom"]["windows"].items()}
            pc, pp = curve_and_paired([r for r in rs if r["scheme"] == "primary"])
            entry["primarySplit"] = {"note": "Single split identical to ../benchmark.py (test = latest 25%), context = n most recent earlier records; 1,175 = all earlier records. One run per n.",
                                     "curve": pc, "paired": pp}
        if ds == "aps":
            entry["officialTrainRows"], entry["officialTestRows"] = info["aps"]["trainRows"], info["aps"]["officialTestRows"]
        entry["contextRedraws"] = int(sum(r.get("redraws", 0) for r in rs))
        datasets.append(entry)

        get = lambda n, m, k: next(e[k] for e in curve if e["contextSize"] == n and e["model"] == m)  # noqa: E731
        ns = sorted({e["contextSize"] for e in curve})
        h = {}
        for k, label in [("apMean", "AP"), ("recall20Mean", "recall20")]:
            for rival in ["GB tuned", "GB default", "Logistic regression"]:
                wins = [n for n in ns if get(n, "TabICLv2", k) > get(n, rival, k)]
                h[f"tabiclBeats{rival.replace(' ', '')}On{label}AtSizes"] = wins or "none"
        best = {n: max(MODELS, key=lambda m: get(n, m, "apMean")) for n in ns}
        h["bestModelByMeanAP"] = {str(n): m for n, m in best.items()}
        h["tabiclMeanAPOverPrevalence"] = {str(n): round(get(n, "TabICLv2", "apMean") / prev, 2) for n in ns}
        headline[ds] = h

    data_files = {"secom.zip": secom_zip, "ai4i2020.csv": args.data_dir / "ai4i" / "ai4i2020.csv",
                  "aps_failure_training_set.csv": args.data_dir / "aps" / "aps_failure_training_set.csv",
                  "aps_failure_test_set.csv": args.data_dir / "aps" / "aps_failure_test_set.csv",
                  "checkpoint": args.checkpoint}
    return {
        "generatedAt": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "protocol": {
            "task": "binary failure prediction, evaluated as a ranking for an inspection budget",
            "quick": bool(args.quick),
            "contextSizes": [100, 400] if args.quick else SIZES,
            "seeds": [0, 1] if args.quick else SEEDS[: args.seeds],
            "secom": ("Rows sorted by timestamp. Rolling origin: test windows = rows in [62.5%,75%), [75%,87.5%), "
                      "[87.5%,100%) (chronological boundaries moved back to not split equal timestamps); context = the n most recent "
                      "records before each window (n <= available); seed 0. Primary split: test = latest 25% (as ../benchmark.py), "
                      "n in {100,200,400,800,1175=all earlier}. Preprocessing fitted on context only: keep columns >=50% non-missing "
                      "and non-zero std, median impute, SelectKBest(f_classif, k=min(64, kept))."),
            "ai4i": ("Inputs: Type (L=0,M=1,H=2), air temp, process temp, rpm, torque, tool wear. Dropped: UDI, Product ID, "
                     "TWF/HDF/PWF/OSF/RNF (leakage). Fixed stratified test of 2,000 rows (train_test_split random_state=0); context = "
                     "stratified draw of n rows from the remaining 8,000 (random_state=seed); no further preprocessing."),
            "aps": ("Official test set (16,000) -> fixed stratified 4,000-row subsample (random_state=0); context = stratified draw of n "
                    "rows from the official 60,000-row training set (random_state=seed). 'na' -> missing; SECOM preprocessing rule "
                    "fitted on context only (up to 64 features)."),
            "contextDraw": "stratified; if <2 positives, redraw with random_state=seed+1000*k (count recorded as contextRedraws)",
            "models": {
                "TabICLv2": "TabICLClassifier(checkpoint tabicl-classifier-v2-20260212, n_estimators=4, device=cpu, random_state=seed); no tuning",
                "GB default": "HistGradientBoostingClassifier(random_state=seed)",
                "GB tuned": {"search": f"RandomizedSearchCV n_iter={TUNE_ITER}, StratifiedKFold(min(3,#pos), shuffle, random_state=seed), scoring=average_precision, refit on full context",
                             "space": {"learning_rate": "loguniform(0.01,0.3)", "max_leaf_nodes": [7, 15, 31, 63], "max_depth": [None, 3, 5, 8],
                                       "min_samples_leaf": [5, 10, 20, 40], "l2_regularization": [0, 0.1, 1, 10], "max_iter": [50, 100, 200, 400]},
                             "fallback": "default HGB if <2 positives or all configs fail"},
                "Logistic regression": "StandardScaler + LogisticRegression(class_weight='balanced', max_iter=5000)",
                "Random": "analytic: AP = test prevalence, recall@k% = k%",
            },
            "metrics": ("average precision, ROC AUC, recall@10%/20% = fraction of test failures in the top ceil(frac*n_test) scores "
                        "(ties at cut-off split fractionally), seconds = wall-clock fit+predict (+ tuning for GB tuned) on shared CPU"),
            "paired": "per (dataset, n): count of runs where TabICLv2 > / = / < GB tuned on the metric (same context, same test)",
            "std": "sample std (ddof=1) across runs",
        },
        "versions": {**{p: version(p) for p in ["tabicl", "scikit-learn", "torch", "numpy", "pandas", "scipy"]},
                     "python": sys.version.split()[0]},
        "sha256": {k: sha(v) for k, v in data_files.items() if Path(v).exists()},
        "datasets": datasets,
        "headline": headline,
    }


def main():
    build = Path(__file__).resolve().parents[3] / ".build-foundationagents-demo"
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir", type=Path, default=build / "data",
                   help="dir with ai4i/ai4i2020.csv and aps/aps_failure_{training,test}_set.csv")
    p.add_argument("--secom", type=Path, default=build / "secom.zip", help="secom.zip (used if not in --data-dir)")
    p.add_argument("--checkpoint", type=Path, default=build / "tabicl-classifier-v2-20260212.ckpt")
    p.add_argument("--out", type=Path, default=Path(__file__).resolve().parent / "results")
    p.add_argument("--seeds", type=int, default=10, help="number of context draws per n (seeds 0..k-1)")
    p.add_argument("--datasets", nargs="+", default=["secom", "ai4i", "aps"])
    p.add_argument("--quick", action="store_true", help="smoke test: n in {100,400}, seeds {0,1}")
    run_all(p.parse_args())


if __name__ == "__main__":
    main()
