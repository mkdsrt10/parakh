"""Build the demo CSVs from the public UCI AI4I 2020 Predictive Maintenance dataset.

Usage:
    python sample_data/make_sample.py [--source path/to/ai4i2020.csv]

If --source is omitted, the dataset zip is downloaded (once) into
../.build-foundationagents-demo/data/ai4i/ relative to the research root.
"""
from __future__ import annotations

import argparse
import io
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

URL = "https://archive.ics.uci.edu/static/public/601/ai4i+2020+predictive+maintenance+dataset.zip"
HERE = Path(__file__).resolve().parent
DEFAULT_CACHE = HERE.parents[2] / ".build-foundationagents-demo" / "data" / "ai4i"
SEED = 2020
N_HISTORY, N_TODAY = 800, 200

COLUMNS = {
    "Type": "product_grade",
    "Air temperature [K]": "air_temp_k",
    "Process temperature [K]": "process_temp_k",
    "Rotational speed [rpm]": "spindle_speed_rpm",
    "Torque [Nm]": "torque_nm",
    "Tool wear [min]": "tool_wear_min",
}


def load_source(source: Path | None) -> pd.DataFrame:
    if source is None:
        source = DEFAULT_CACHE / "ai4i2020.csv"
        if not source.exists():
            DEFAULT_CACHE.mkdir(parents=True, exist_ok=True)
            print(f"Downloading {URL}")
            with urllib.request.urlopen(URL, timeout=60) as resp:
                data = resp.read()
            with zipfile.ZipFile(io.BytesIO(data)) as zf:
                zf.extract("ai4i2020.csv", DEFAULT_CACHE)
    return pd.read_csv(source, encoding="utf-8-sig")


def stratified_take(df: pd.DataFrame, n: int, fail_rate: float, rng: np.random.Generator,
                    blocks: int = 4) -> pd.DataFrame:
    """Stratify by label AND by position (UDI quarter), so every time slice of the
    sample has ~the base failure rate (keeps the chronological backtest meaningful)."""
    take = []
    quarter = pd.qcut(df["UDI"], blocks, labels=False)
    for b in range(blocks):
        part = df[quarter == b]
        nb = n // blocks + (1 if b < n % blocks else 0)
        n_fail = int(round(nb * fail_rate))
        take += list(rng.choice(part.index[part["Machine failure"] == 1], n_fail, replace=False))
        take += list(rng.choice(part.index[part["Machine failure"] == 0], nb - n_fail, replace=False))
    return df.loc[take].sort_values("UDI")  # keep the original (chronological) order


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--source", type=Path, default=None)
    args = ap.parse_args()

    raw = load_source(args.source)
    rate = raw["Machine failure"].mean()
    rng = np.random.default_rng(SEED)

    history = stratified_take(raw, N_HISTORY, rate, rng)
    rest = raw.drop(history.index)
    today = stratified_take(rest, N_TODAY, rate, rng)
    assert (today["Machine failure"] == 1).sum() >= 6

    def convert(df: pd.DataFrame) -> pd.DataFrame:
        # TWF/HDF/PWF/OSF/RNF are failure-mode flags (label leakage) -> excluded.
        out = pd.DataFrame({"part_id": [f"P{u:05d}" for u in df["UDI"]]})
        for src, dst in COLUMNS.items():
            out[dst] = df[src].to_numpy()
        out["result"] = np.where(df["Machine failure"].to_numpy() == 1, "fail", "pass")
        return out

    h, t = convert(history), convert(today)
    h.to_csv(HERE / "history.csv", index=False)
    t.drop(columns="result").to_csv(HERE / "today.csv", index=False)
    t[["part_id", "result"]].to_csv(HERE / "today_inspection_results.csv", index=False)
    print(f"source rows={len(raw)} failure rate={rate:.4f}")
    print(f"history.csv: {len(h)} rows, {int((h.result == 'fail').sum())} failures")
    print(f"today.csv:   {len(t)} rows, {int((t.result == 'fail').sum())} failures (hidden)")


if __name__ == "__main__":
    main()
