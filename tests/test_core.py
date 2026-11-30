import json
import os
import threading
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from foundationagents import DataError, inspection_queue, make_model, parse_labels, prepare, score
from foundationagents.cli import main as cli_main

SAMPLE = Path(__file__).resolve().parents[1] / "sample_data"
CKPT = os.environ.get("FOUNDATIONAGENTS_CHECKPOINT")


def toy(n=60, seed=0):
    rng = np.random.default_rng(seed)
    torque = rng.normal(40, 5, n)
    grade = rng.choice(["L", "M", "H"], n)
    fail = (torque > 46).astype(int)
    df = pd.DataFrame({"part": [f"p{i}" for i in range(n)], "torque": torque, "grade": grade,
                       "const": 1.0, "result": np.where(fail, "FAIL", "pass")})
    return df


# ---------------------------------------------------------------- labels

@pytest.mark.parametrize("vals,expected", [
    ([0, 1, 1], [0, 1, 1]),
    (["pass", "FAIL", " Fail "], [0, 1, 1]),
    (["OK", "ng", "NG"], [0, 1, 1]),
    ([True, False, "true"], [1, 0, 1]),
    ([0.0, 1.0], [0, 1]),
])
def test_parse_labels(vals, expected):
    assert parse_labels(vals).tolist() == expected


@pytest.mark.parametrize("vals", [["pass", "maybe"], [0, 2], ["pass", None]])
def test_parse_labels_rejects(vals):
    with pytest.raises(DataError):
        parse_labels(vals)


# ------------------------------------------------------------ validation

def test_prepare_encodes_and_drops():
    h = toy()
    new = h.drop(columns="result").head(5).copy()
    new.loc[0, "grade"] = "Z"          # unseen category -> imputed
    new.loc[1, "torque"] = np.nan      # missing -> median
    p = prepare(h, new, "result", "part")
    assert p.features == ["torque", "grade"]
    assert "const" in p.dropped
    assert p.categorical == [False, True]
    assert not np.isnan(p.X_new).any()
    assert p.X_new[1, 0] == pytest.approx(h.torque.median())
    assert p.typical["grade"] in {"L", "M", "H"}
    assert p.ids == ["p0", "p1", "p2", "p3", "p4"]
    assert p.new_values[1]["torque"] is None


def test_id_like_text_column_dropped_without_id_col():
    h = toy()
    p = prepare(h, h.drop(columns="result"), "result")
    assert "part" in p.dropped and "part" not in p.features


@pytest.mark.parametrize("mutate,msg", [
    (lambda h, n: (h.drop(columns="result"), n), "Label column 'result' not found"),
    (lambda h, n: (h.assign(result="pass"), n), "at least 2 failures"),
    (lambda h, n: (h.assign(result=["pass"] * (len(h) - 1) + ["fail"]), n), "at least 2 failures"),
    (lambda h, n: (h, n.rename(columns={"torque": "a", "grade": "b", "const": "c"})), "share no feature"),
    (lambda h, n: (h, n.iloc[0:0]), "empty"),
    (lambda h, n: (h.assign(result=["x"] * len(h)), n), "not binary"),
])
def test_validation_errors(mutate, msg):
    h = toy()
    n = h.drop(columns=["result", "part"])
    h2, n2 = mutate(h, n)
    with pytest.raises(DataError, match=msg):
        prepare(h2, n2, "result", None)


def test_missing_id_column():
    h = toy()
    with pytest.raises(DataError, match="ID column"):
        prepare(h, h.drop(columns=["result", "part"]), "result", "part")


# ----------------------------------------------------------------- queue

@pytest.mark.parametrize("budget,n,expected", [(0.2, 200, 40), (0.1, 7, 1), (0.7, 10, 7), (1.0, 3, 3), (0.01, 5, 1)])
def test_queue_size(budget, n, expected):
    rows = [{"rank": i + 1} for i in range(n)]
    assert len(inspection_queue(rows, budget)) == expected


def test_queue_rejects_bad_budget():
    with pytest.raises(DataError):
        inspection_queue([{"rank": 1}], 0)


# ----------------------------------------------------------- scoring (gb)

def test_score_shape_and_reasons():
    h = toy(120)
    new = toy(30, seed=1).drop(columns="result")
    rows = score(h, new, "result", "part", model=make_model("gb"), top_k=5)
    assert len(rows) == 30
    assert [r["rank"] for r in rows] == list(range(1, 31))
    assert all(a["score"] >= b["score"] for a, b in zip(rows, rows[1:]))
    for r in rows[:5]:
        assert 0 <= len(r["reasons"]) <= 3
        for x in r["reasons"]:
            assert set(x) == {"feature", "value", "typical", "contribution"}
            assert x["contribution"] > 0
    assert all(r["reasons"] == [] for r in rows[5:])
    # the riskiest row is driven by torque in this toy problem
    assert rows[0]["reasons"][0]["feature"] == "torque"


def test_cli_end_to_end_gb(tmp_path, capsys):
    out = tmp_path / "q.csv"
    code = cli_main(["score", "--history", str(SAMPLE / "history.csv"), "--new", str(SAMPLE / "today.csv"),
                     "--label-col", "result", "--id-col", "part_id", "--model", "gb", "--out", str(out)])
    assert code == 0
    q = pd.read_csv(out)
    assert list(q.columns) == ["rank", "id", "score", "inspect", "reason_1", "reason_2", "reason_3"]
    assert len(q) == 200 and q["inspect"].sum() == 40
    assert " = " in q.loc[0, "reason_1"] and "(typical" in q.loc[0, "reason_1"]
    assert "rows scored: 200" in capsys.readouterr().out


def test_cli_missing_checkpoint(monkeypatch, capsys):
    monkeypatch.delenv("FOUNDATIONAGENTS_CHECKPOINT", raising=False)
    code = cli_main(["score", "--history", "x.csv", "--new", "y.csv", "--label-col", "r", "--out", "o.csv"])
    # file-not-found is reported before the model is built; both are clean exits with code 2
    assert code == 2
    code = cli_main(["score", "--history", str(SAMPLE / "history.csv"), "--new", str(SAMPLE / "today.csv"),
                     "--label-col", "result", "--out", "/dev/null"])
    assert code == 2 and "huggingface.co" in capsys.readouterr().err


def test_server_gb(tmp_path):
    from foundationagents.server import make_server
    httpd = make_server(port=0, static=str(tmp_path / "nope"), model_kind="gb")
    port = httpd.server_address[1]
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{port}"
    try:
        health = json.load(urllib.request.urlopen(base + "/api/health"))
        assert health == {"ok": True, "model": "Gradient boosting", "checkpoint": bool(CKPT)}
        assert b"API is running" in urllib.request.urlopen(base + "/").read()

        body = {"history_csv": (SAMPLE / "history.csv").read_text(), "new_csv": (SAMPLE / "today.csv").read_text(),
                "label_column": "result", "id_column": "part_id", "budget": 0.1}
        req = urllib.request.Request(base + "/api/score", json.dumps(body).encode(),
                                     {"Content-Type": "application/json"})
        res = json.load(urllib.request.urlopen(req))
        assert res["scoredRows"] == 200 and res["contextRows"] == 800
        assert sum(r["inspect"] for r in res["rows"]) == 20
        assert set(res["rows"][0]) == {"id", "rank", "score", "inspect", "values", "reasons"}

        bad = urllib.request.Request(base + "/api/score", json.dumps({**body, "label_column": "nope"}).encode())
        with pytest.raises(urllib.error.HTTPError) as e:
            urllib.request.urlopen(bad)
        assert e.value.code == 400 and "not found" in json.load(e.value)["error"]

        xo = urllib.request.Request(base + "/api/score", json.dumps(body).encode(), {"Origin": "http://evil.example"})
        with pytest.raises(urllib.error.HTTPError) as e:
            urllib.request.urlopen(xo)
        assert e.value.code == 403
    finally:
        httpd.shutdown()
        httpd.server_close()


# ----------------------------------------------------------- TabICL (slow)

@pytest.mark.slow
@pytest.mark.skipif(not CKPT, reason="FOUNDATIONAGENTS_CHECKPOINT not set")
def test_tabicl_sample_data():
    h = pd.read_csv(SAMPLE / "history.csv")
    new = pd.read_csv(SAMPLE / "today.csv")
    truth = pd.read_csv(SAMPLE / "today_inspection_results.csv")
    rows = score(h, new, "result", "part_id", model=make_model("tabicl", CKPT, n_estimators=2, n_jobs=2), top_k=10)
    assert len(rows) == 200 and rows[0]["reasons"]
    queue = {r["id"] for r in inspection_queue(rows, 0.2)}
    fails = set(truth.loc[truth.result == "fail", "part_id"])
    assert len(queue & fails) >= len(fails) // 2  # far above the 20% random expectation
