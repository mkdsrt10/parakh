"""Core pipeline: validate/encode tables, rank new rows by failure risk, explain flags.

The default model is TabICLv2, a pretrained tabular foundation model used purely
in-context: ``fit`` only stores the labelled history as context, no weights are
trained. ``gb`` (sklearn HistGradientBoosting) is an explicit, trained baseline.
"""
from __future__ import annotations

import math
import os
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

CHECKPOINT_ENV = "FOUNDATIONAGENTS_CHECKPOINT"
CHECKPOINT_URL = "https://huggingface.co/jingang/TabICL/resolve/main/tabicl-classifier-v2-20260212.ckpt"
MODEL_NAMES = {"tabicl": "TabICLv2", "gb": "Gradient boosting"}

FAIL_TOKENS = {"1", "1.0", "true", "fail", "failed", "ng"}
PASS_TOKENS = {"0", "0.0", "false", "pass", "passed", "ok"}


class DataError(ValueError):
    """Input problem with a human-readable message (safe to show to users)."""


class MissingCheckpoint(RuntimeError):
    pass


# --------------------------------------------------------------------------- data


def parse_labels(values) -> np.ndarray:
    """Map labels to 1 = failure, 0 = pass.

    Accepts 0/1, true/false, pass/fail, ok/ng (case-insensitive, whitespace ignored).
    """
    s = pd.Series(values)
    if s.isna().any():
        raise DataError(f"Label column has {int(s.isna().sum())} empty value(s); every history row needs a label.")
    tokens = s.astype(str).str.strip().str.lower()
    unknown = sorted(set(tokens) - FAIL_TOKENS - PASS_TOKENS)
    if unknown:
        raise DataError(
            f"Label column is not binary pass/fail: unexpected value(s) {unknown[:5]}. "
            "Use 0/1, true/false, pass/fail or ok/ng."
        )
    return tokens.isin(FAIL_TOKENS).to_numpy(dtype=int)


@dataclass
class Prepared:
    X_hist: np.ndarray
    y: np.ndarray
    X_new: np.ndarray
    features: list[str]
    categorical: list[bool]
    typical: dict            # feature -> display value (median / mode, from history)
    typical_encoded: np.ndarray
    ids: list
    new_values: list[dict]   # raw per-row values for display (None for missing)
    dropped: list[str] = field(default_factory=list)


def _clean(v):
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return None
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (np.floating,)):
        return None if np.isnan(v) else float(v)
    return v


def prepare(history_df: pd.DataFrame, new_df: pd.DataFrame, label_col: str, id_col: str | None = None) -> Prepared:
    """Validate and encode history (labelled) and new (unlabelled) tables.

    * features = columns present in both tables, minus the label/id columns
    * numeric columns stay numeric; anything else is ordinal-encoded using the
      categories seen in history (unseen categories in new rows -> imputed)
    * missing values: median (numeric) / mode (categorical), fitted on history only
    * columns that are empty or constant in history, or text columns with a unique
      value in every row (identifiers), are dropped
    """
    if history_df is None or len(history_df) == 0:
        raise DataError("History table is empty.")
    if new_df is None or len(new_df) == 0:
        raise DataError("New-records table is empty.")
    if label_col not in history_df.columns:
        raise DataError(f"Label column '{label_col}' not found in history. Columns: {list(history_df.columns)}")
    for name, df in (("history", history_df), ("new records", new_df)):
        if id_col and id_col not in df.columns:
            raise DataError(f"ID column '{id_col}' not found in {name}.")

    y = parse_labels(history_df[label_col])
    if y.sum() < 2:
        raise DataError(f"History needs at least 2 failures to learn from; found {int(y.sum())}.")
    if (1 - y).sum() < 2:
        raise DataError(f"History needs at least 2 passing rows; found {int((1 - y).sum())}.")

    skip = {label_col, id_col}
    shared = [c for c in history_df.columns if c not in skip and c in new_df.columns]
    if not shared:
        raise DataError("History and new records share no feature columns (besides label/id).")

    cols_h, cols_n, features, categorical, typical, typ_enc, dropped = [], [], [], [], {}, [], []
    for c in shared:
        h, n = history_df[c], new_df[c]
        h_num = pd.to_numeric(h, errors="coerce")
        n_num = pd.to_numeric(n, errors="coerce")
        is_num = h_num.notna().sum() == h.notna().sum() and n_num.notna().sum() == n.notna().sum()
        if is_num:
            hv, nv = h_num.to_numpy(float), n_num.to_numpy(float)
            if np.isnan(hv).all() or np.nanstd(hv) == 0:
                dropped.append(c)
                continue
            fill = float(np.nanmedian(hv))
            typical[c] = round(fill, 4)
        else:
            hs = h.dropna().astype(str).str.strip()
            cats = sorted(hs.unique())
            if len(cats) <= 1 or (len(cats) == len(hs) and len(hs) > 20):  # constant, or an identifier
                dropped.append(c)
                continue
            mapping = {k: i for i, k in enumerate(cats)}
            hv = h.astype(str).str.strip().map(mapping).where(h.notna()).to_numpy(float)
            nv = n.astype(str).str.strip().map(mapping).where(n.notna()).to_numpy(float)
            mode = hs.mode().sort_values().iloc[0]
            fill = float(mapping[mode])
            typical[c] = mode
        hv = np.where(np.isnan(hv), fill, hv)
        nv = np.where(np.isnan(nv), fill, nv)
        cols_h.append(hv); cols_n.append(nv)
        features.append(c); categorical.append(not is_num); typ_enc.append(fill)

    if not features:
        raise DataError(f"No usable feature columns: all shared columns are empty or constant ({dropped}).")

    ids = new_df[id_col].tolist() if id_col else list(range(1, len(new_df) + 1))
    raw = new_df[features]
    new_values = [{f: _clean(v) for f, v in zip(features, row)} for row in raw.itertuples(index=False, name=None)]
    return Prepared(
        X_hist=np.column_stack(cols_h), y=y, X_new=np.column_stack(cols_n),
        features=features, categorical=categorical, typical=typical,
        typical_encoded=np.array(typ_enc), ids=[_clean(i) for i in ids],
        new_values=new_values, dropped=dropped,
    )


# -------------------------------------------------------------------------- model


def resolve_checkpoint(path: str | None = None) -> Path:
    """Checkpoint from argument or $FOUNDATIONAGENTS_CHECKPOINT; raise if absent (never auto-download)."""
    p = path or os.environ.get(CHECKPOINT_ENV)
    if not p or not Path(p).expanduser().is_file():
        where = f"'{p}' does not exist" if p else f"no --checkpoint given and ${CHECKPOINT_ENV} is unset"
        raise MissingCheckpoint(
            f"TabICLv2 checkpoint not found ({where}).\n"
            f"Download it from {CHECKPOINT_URL}\n"
            f"then pass --checkpoint PATH or set {CHECKPOINT_ENV}. Or run with --model gb (baseline)."
        )
    return Path(p).expanduser()


def make_model(kind: str = "tabicl", checkpoint: str | None = None, n_estimators: int = 4, n_jobs: int = 4):
    """Return an unfitted sklearn-style classifier. No silent fallback between kinds."""
    if kind == "gb":
        from sklearn.ensemble import HistGradientBoostingClassifier
        return HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, random_state=0)
    if kind != "tabicl":
        raise ValueError(f"Unknown model '{kind}' (use tabicl or gb).")
    ckpt = resolve_checkpoint(checkpoint)
    from tabicl import TabICLClassifier

    class _CachedTabICL(TabICLClassifier):
        # TabICL reloads the checkpoint on every fit(); keep the weights after the first load.
        def _load_model(self):
            if getattr(self, "model_", None) is None:
                super()._load_model()

    return _CachedTabICL(model_path=str(ckpt), allow_auto_download=False, device="cpu",
                         n_estimators=n_estimators, n_jobs=n_jobs, random_state=0)


def model_name(model) -> str:
    return MODEL_NAMES["gb"] if type(model).__name__.startswith("HistGradient") else MODEL_NAMES["tabicl"]


# ------------------------------------------------------------------------ scoring


def _pick_reason_features(p: Prepared, max_features: int) -> list[int]:
    """Indices of the features to occlude: all of them, or if there are more than
    ``max_features``, those with the highest variance after min-max scaling each
    column to [0, 1] on history (so units do not matter)."""
    k = p.X_hist.shape[1]
    if k <= max_features:
        return list(range(k))
    lo, hi = p.X_hist.min(0), p.X_hist.max(0)
    var = ((p.X_hist - lo) / np.where(hi > lo, hi - lo, 1)).var(0)
    return sorted(np.argsort(-var)[:max_features].tolist())


def analyze(history_df: pd.DataFrame, new_df: pd.DataFrame, label_col: str, id_col: str | None = None,
            model=None, top_k: int = 50, max_reason_features: int = 12, n_reasons: int = 3) -> dict:
    """Score new rows and explain the top ones. Returns rows plus metadata.

    Reasons are occlusion attributions: for each of the top-``top_k`` rows and each
    candidate feature j, contribution_j = score(x) - score(x with feature j set to
    its typical history value (median, or mode for categoricals)). All occluded
    copies are scored in one batched predict call. At most ``max_reason_features``
    features are tried (highest scaled variance, see ``_pick_reason_features``).
    Up to ``n_reasons`` features with a positive contribution are returned per row
    (fewer if fewer features raise the score); rows beyond top-``top_k`` get [].

    These are model sensitivities -- which inputs moved this model's score -- not
    causes of failure. Validate them with process knowledge.
    """
    t0 = time.perf_counter()
    p = prepare(history_df, new_df, label_col, id_col)
    model = model if model is not None else make_model("tabicl")
    model.fit(p.X_hist, p.y)
    scores = model.predict_proba(p.X_new)[:, 1]
    order = np.argsort(-scores, kind="stable")

    reasons: dict[int, list[dict]] = {}
    k = min(top_k, len(order))
    if k > 0 and n_reasons > 0:
        feats = _pick_reason_features(p, max_reason_features)
        top = order[:k]
        batch = np.repeat(p.X_new[top], len(feats), axis=0)
        for r in range(k):
            for j, f in enumerate(feats):
                batch[r * len(feats) + j, f] = p.typical_encoded[f]
        occ = model.predict_proba(batch)[:, 1].reshape(k, len(feats))
        for r, i in enumerate(top):
            contrib = scores[i] - occ[r]
            # a feature already at its typical value cannot be a reason (occlusion is a no-op)
            moved = p.X_new[i, feats] != p.typical_encoded[feats]
            best = [j for j in np.argsort(-contrib, kind="stable") if moved[j] and contrib[j] > 0][:n_reasons]
            reasons[int(i)] = [{
                "feature": p.features[feats[j]],
                "value": p.new_values[i][p.features[feats[j]]],
                "typical": p.typical[p.features[feats[j]]],
                "contribution": round(float(contrib[j]), 4),
            } for j in best]

    rows = [{
        "id": p.ids[i], "score": round(float(scores[i]), 4), "rank": rank,
        "values": p.new_values[i], "reasons": reasons.get(int(i), []),
    } for rank, i in enumerate(order, start=1)]
    return {
        "model": model_name(model), "contextRows": int(len(p.y)), "historyFailures": int(p.y.sum()),
        "scoredRows": len(rows), "seconds": round(time.perf_counter() - t0, 2),
        "features": p.features, "typical": p.typical, "dropped": p.dropped, "rows": rows,
    }


def score(history_df: pd.DataFrame, new_df: pd.DataFrame, label_col: str, id_col: str | None = None,
          model=None, top_k: int = 50, max_reason_features: int = 12, n_reasons: int = 3) -> list[dict]:
    """Rank new rows by failure risk: list of {id, score, rank, values, reasons} sorted by score desc.

    ``reasons`` (top-``top_k`` rows only) are occlusion sensitivities, not causes; see ``analyze``.
    """
    return analyze(history_df, new_df, label_col, id_col, model, top_k, max_reason_features, n_reasons)["rows"]


def inspection_queue(scored: list[dict], budget: float) -> list[dict]:
    """Top ceil(budget * n) rows of an already-sorted score list."""
    if not 0 < budget <= 1:
        raise DataError("Budget must be in (0, 1], e.g. 0.2 for 20% of rows.")
    return scored[: math.ceil(budget * len(scored) - 1e-9)]
