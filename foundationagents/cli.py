"""Command line: score | backtest | serve."""
from __future__ import annotations

import argparse
import csv
import math
import sys
import time

import numpy as np
import pandas as pd

from .core import (DataError, MissingCheckpoint, analyze, inspection_queue, make_model, model_name, parse_labels,
                   prepare)


def _fmt(v) -> str:
    if isinstance(v, float):
        return f"{v:.4g}" if abs(v) < 1e4 else f"{v:.0f}"
    return str(v)


def format_reason(r: dict) -> str:
    return f"{r['feature']} = {_fmt(r['value'])} (typical {_fmt(r['typical'])})"


def _read(path: str) -> pd.DataFrame:
    try:
        return pd.read_csv(path, encoding="utf-8-sig")
    except FileNotFoundError:
        raise DataError(f"File not found: {path}")
    except (pd.errors.ParserError, pd.errors.EmptyDataError, UnicodeDecodeError) as e:
        raise DataError(f"Could not read CSV {path}: {e}")


def cmd_score(a) -> int:
    hist, new = _read(a.history), _read(a.new)
    model = make_model(a.model, a.checkpoint)
    res = analyze(hist, new, a.label_col, a.id_col, model=model, top_k=a.top_k)
    queue_n = len(inspection_queue(res["rows"], a.budget))
    with open(a.out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["rank", "id", "score", "inspect", "reason_1", "reason_2", "reason_3"])
        for row in res["rows"]:
            rs = [format_reason(r) for r in row["reasons"][:3]] + [""] * 3
            w.writerow([row["rank"], row["id"], f"{row['score']:.4f}", int(row["rank"] <= queue_n), *rs[:3]])
    print(f"model: {res['model']}")
    print(f"rows scored: {res['scoredRows']} | context rows: {res['contextRows']} | "
          f"failures in history: {res['historyFailures']} | seconds: {res['seconds']:.1f}")
    if res["dropped"]:
        print(f"dropped empty/constant columns: {res['dropped']}")
    print(f"inspect top {queue_n} ({a.budget:.0%} budget) -> {a.out}")
    for row in res["rows"][:5]:
        why = "; ".join(format_reason(r) for r in row["reasons"][:2])
        print(f"  #{row['rank']:<3} {row['id']!s:<10} risk {row['score']:.3f}  {why}")
    return 0


def _caught(scores: np.ndarray, y: np.ndarray, budget: float) -> int:
    n = math.ceil(budget * len(y) - 1e-9)
    return int(y[np.argsort(-scores, kind="stable")[:n]].sum())


def cmd_backtest(a) -> int:
    from sklearn.metrics import average_precision_score

    df = _read(a.history)
    if a.time_col:
        if a.time_col not in df.columns:
            raise DataError(f"Time column '{a.time_col}' not found.")
        df = df.sort_values(a.time_col, kind="stable").drop(columns=a.time_col)
    if not 0 < a.holdout < 1:
        raise DataError("--holdout must be between 0 and 1.")
    cut = int(round(len(df) * (1 - a.holdout)))
    ctx, test = df.iloc[:cut], df.iloc[cut:]
    if a.label_col not in df.columns:
        raise DataError(f"Label column '{a.label_col}' not found.")
    p = prepare(ctx, test.drop(columns=a.label_col), a.label_col, a.id_col)
    y_test = parse_labels(test[a.label_col])
    if y_test.sum() == 0:
        raise DataError("The held-out slice contains no failures; use a larger --holdout.")

    kinds = [a.model] + (["gb"] if a.model != "gb" else [])
    results = {}
    for kind in kinds:
        m = make_model(kind, a.checkpoint)
        t0 = time.perf_counter()
        m.fit(p.X_hist, p.y)
        s = m.predict_proba(p.X_new)[:, 1]
        results[model_name(m)] = (s, time.perf_counter() - t0)

    nf = int(y_test.sum())
    print(f"context: first {len(ctx)} rows ({int(p.y.sum())} failures) | held out: last {len(test)} rows "
          f"({nf} failures)")
    budgets = (0.1, 0.2)
    head = f"{'':<20}" + "".join(f"{f'caught @{b:.0%}':>14}" for b in budgets) + f"{'avg precision':>15}{'seconds':>9}"
    print(head)
    print(f"{'Random (expected)':<20}" + "".join(f"{f'{b * nf:.1f}/{nf}':>14}" for b in budgets)
          + f"{y_test.mean():>15.3f}{'':>9}")
    for name, (s, secs) in results.items():
        print(f"{name:<20}" + "".join(f"{f'{_caught(s, y_test, b)}/{nf}':>14}" for b in budgets)
              + f"{average_precision_score(y_test, s):>15.3f}{secs:>9.1f}")
    return 0


def cmd_serve(a) -> int:
    from .server import serve
    return serve(port=a.port, host=a.host, static=a.static, model_kind=a.model, checkpoint=a.checkpoint)


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="foundationagents", description="Failure-risk inspection queue (TabICLv2).")
    sub = ap.add_subparsers(dest="cmd", required=True)

    def model_args(p):
        p.add_argument("--model", choices=["tabicl", "gb"], default="tabicl")
        p.add_argument("--checkpoint", default=None, help="TabICLv2 .ckpt (or $FOUNDATIONAGENTS_CHECKPOINT)")

    s = sub.add_parser("score", help="rank new records by failure risk")
    s.add_argument("--history", required=True); s.add_argument("--new", required=True)
    s.add_argument("--label-col", required=True); s.add_argument("--id-col", default=None)
    s.add_argument("--budget", type=float, default=0.2); s.add_argument("--top-k", type=int, default=50)
    s.add_argument("--out", required=True); model_args(s); s.set_defaults(fn=cmd_score)

    b = sub.add_parser("backtest", help="hold out the last rows of history and measure catch rate")
    b.add_argument("--history", required=True); b.add_argument("--label-col", required=True)
    b.add_argument("--id-col", default=None); b.add_argument("--time-col", default=None)
    b.add_argument("--holdout", type=float, default=0.25); model_args(b); b.set_defaults(fn=cmd_backtest)

    v = sub.add_parser("serve", help="JSON API + static web UI")
    v.add_argument("--port", type=int, default=8000); v.add_argument("--host", default="127.0.0.1")
    v.add_argument("--static", default="docs"); model_args(v); v.set_defaults(fn=cmd_serve)
    return ap


def main(argv=None) -> int:
    a = build_parser().parse_args(argv)
    try:
        return a.fn(a)
    except (DataError, MissingCheckpoint) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
