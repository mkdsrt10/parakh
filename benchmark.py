import argparse
import hashlib
import io
import json
import time
from datetime import datetime
from importlib.metadata import version
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.impute import SimpleImputer
from sklearn.metrics import average_precision_score
from sklearn.pipeline import make_pipeline
from tabicl import TabICLClassifier


def load_secom(archive_path):
    with ZipFile(archive_path) as archive:
        features = np.loadtxt(io.BytesIO(archive.read("secom.data")))
        labels = archive.read("secom_labels.data").decode().splitlines()

    times, outcomes = [], []
    for line in labels:
        outcome, timestamp = line.split(maxsplit=1)
        outcomes.append(int(outcome) == 1)
        times.append(datetime.strptime(timestamp.strip().strip('"'), "%d/%m/%Y %H:%M:%S"))

    if len(features) != len(outcomes):
        raise ValueError("Feature and label row counts differ.")
    order = np.argsort(times, kind="stable")
    return features[order], np.array(outcomes, dtype=int)[order], np.array(times)[order], order + 1


def chronological_boundary(times, ratio):
    boundary = round(len(times) * ratio)
    while times[boundary - 1] == times[boundary]:
        boundary -= 1
    return boundary


def run_benchmark(dataset, checkpoint):
    features, outcomes, times, ids = load_secom(dataset)
    split = chronological_boundary(times, 0.75)
    train, test = features[:split], features[split:]
    y_train, y_test = outcomes[:split], outcomes[split:]
    retained = np.flatnonzero(
        (np.isfinite(train).sum(axis=0) >= len(train) / 2) & (np.nanstd(train, axis=0) > 0)
    )
    prep = make_pipeline(SimpleImputer(strategy="median"), SelectKBest(f_classif, k=min(64, len(retained))))
    x_train = prep.fit_transform(train[:, retained], y_train)
    x_test = prep.transform(test[:, retained])
    models = {
        "TabICLv2": TabICLClassifier(
            model_path=checkpoint, allow_auto_download=False, device="cpu",
            n_estimators=4, n_jobs=4, random_state=0,
        ),
        "Gradient boosting": HistGradientBoostingClassifier(random_state=0),
    }
    scores, metrics = {}, {}
    for name, classifier in models.items():
        started = time.perf_counter()
        classifier.fit(x_train, y_train)
        scores[name] = classifier.predict_proba(x_test)[:, 1]
        metrics[name] = {"averagePrecision": float(average_precision_score(y_test, scores[name]))}
        print(f"{name}: {metrics[name]}, {time.perf_counter() - started:.1f}s", flush=True)

    return {
        "dataset": "UCI SECOM",
        "totalRows": len(features),
        "totalFailures": int(outcomes.sum()),
        "trainRows": len(train),
        "trainFailures": int(y_train.sum()),
        "testRows": len(test),
        "testFailures": int(y_test.sum()),
        "inputFeatures": x_train.shape[1],
        "testStart": times[split].date().isoformat(),
        "testEnd": times[-1].date().isoformat(),
        "metrics": metrics,
        "sha256": {
            "data": hashlib.file_digest(dataset.open("rb"), "sha256").hexdigest(),
            "checkpoint": hashlib.file_digest(checkpoint.open("rb"), "sha256").hexdigest(),
        },
        "versions": {name: version(name) for name in ["tabicl", "scikit-learn", "torch", "numpy"]},
        "rows": [
            {
                "id": int(ids[split + i]),
                "time": times[split + i].isoformat(),
                "actual": int(y_test[i]),
                "scores": {name: float(values[i]) for name, values in scores.items()},
            }
            for i in range(len(test))
        ],
    }


def main():
    parser = argparse.ArgumentParser(description="Score a chronological SECOM holdout locally.")
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--results", required=True, type=Path)
    args = parser.parse_args()
    result = run_benchmark(args.dataset, args.checkpoint)
    args.results.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
