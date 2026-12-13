# Parakh

**Know which machine needs attention first.** Parakh (Hindi: to test for quality) ranks machine runs by failure risk, so a small maintenance crew's checks go where a breakdown is most likely. The same ranking works for deciding which parts to inspect. It works from two exports a plant already has, needs no new sensors and no model training per plant, and runs on a CPU inside the factory.

Built by team FoundationAgents for BUILD 2036, the TiE Global Summit 2026 hackathon (Frontier 04: Manufacturing Renaissance).

- **Live demo:** https://mkdsrt10.github.io/parakh/ (press **Guided tour**)
- **Demo video (1 minute):** https://mkdsrt10.github.io/parakh/walkthrough.mp4
- **Technical paper:** [Ranking parts for inspection with a frozen tabular foundation model](paper/README.md)
- **How it works:** a pretrained tabular foundation model ([TabICLv2](https://github.com/soda-inria/tabicl)) reads the plant's past cycles and their pass/fail results as examples, then scores new cycles. Its weights stay frozen.

## What is in this repository

| Path | What it is |
|---|---|
| `foundationagents/` | Scoring engine, command-line tool and local server |
| `docs/` | The demo: operator queue, quality lead console, plant setup, evidence. One offline HTML file |
| `web/` | Source template and build script for `docs/index.html` |
| `benchmark/` | Reproducible benchmark on three public datasets, with every individual run |
| `sample_data/` | A sample plant export built from the public AI4I 2020 dataset |
| `tests/` | Automated tests |
| `paper/` | Technical paper with methods, results and limitations. Built from the benchmark outputs |

## Run it

```bash
python -m venv .venv
.venv/bin/pip install -r requirements.txt
curl -L -o tabicl-classifier-v2-20260212.ckpt https://huggingface.co/jingang/TabICL/resolve/main/tabicl-classifier-v2-20260212.ckpt
export FOUNDATIONAGENTS_CHECKPOINT=$PWD/tabicl-classifier-v2-20260212.ckpt
```

Score today's cycles from the command line:

```bash
.venv/bin/python -m foundationagents score --history sample_data/history.csv --new sample_data/today.csv --label-col result --id-col part_id --budget 0.2 --out queue.csv
```

Backtest on your own history before trusting it:

```bash
.venv/bin/python -m foundationagents backtest --history sample_data/history.csv --label-col result --id-col part_id --holdout 0.25
```

Run the screens with live scoring on this machine, then open http://127.0.0.1:8000 and go to **Plant setup**:

```bash
.venv/bin/python -m foundationagents serve --port 8000 --static docs
```

Run the tests:

```bash
.venv/bin/python -m pytest -q
```

Add `--model gb` to any command to use the gradient-boosting baseline without the checkpoint.

## What a plant supplies

1. **History CSV:** past cycles with a part or cycle ID, the readings available at scoring time (for example spindle load, tool age, temperatures) and a pass/fail inspection result.
2. **Today's CSV:** new cycles with the same columns, without the result.

The server reads these files, scores them in memory and writes nothing. It binds to `127.0.0.1` by default and has no connection to machine controls.

## Benchmark

Each model sees the same earlier records and ranks the same later records. The protocol was fixed before the full run. Details, commands and every run are in [`benchmark/`](benchmark/README.md).

Share of failures in the top 10% of parts, by how many labelled records the plant has (mean of 10 runs):

| Dataset | Records | TabICLv2 | Tuned gradient boosting | Random checks |
|---|---|---|---|---|
| Scania truck air system (real) | 100 | 95% | 87% | 10% |
| Scania truck air system (real) | 1,600 | 99% | 97% | 10% |
| AI4I 2020 milling process (synthetic) | 100 | 61% | 45% | 10% |
| AI4I 2020 milling process (synthetic) | 1,600 | 87% | 84% | 10% |

- On these two datasets TabICLv2 beat tuned gradient boosting on average precision in 100 of 100 paired runs, with no training or tuning.
- On the SECOM semiconductor line (real) the result is **inconclusive**: every model is only a little better than random and the differences are within the noise.
- TabICLv2 is slower than gradient boosting on the wide Scania data (about 9 to 19 seconds against 1 to 5 on a laptop CPU).
- Limits: two real datasets, one inconclusive. AI4I is synthetic. Histories for AI4I and Scania are random draws, not time-ordered, so drift is not tested. A plant's own backtest is still required.

The demo's operator queue replays one 400-cycle AI4I shift: the top 40 cycles by TabICLv2 score contain 11 of the 14 failures. Tuned gradient boosting finds 12 at that budget on this one replay.

## Reasons shown to the operator

For each flagged part Parakh shows which readings move the risk score, measured by replacing one reading at a time with its typical value. These are model sensitivities. They are not a root-cause diagnosis.

## Rebuild the demo page

```bash
node web/build.mjs
```

## Data and licences

- Code: [AGPL-3.0](LICENSE). Copyright © 2026 mkdsrt10. For other licensing terms, contact the author.
- Datasets (not redistributed here, except the small AI4I-derived sample): [UCI SECOM](https://archive.ics.uci.edu/dataset/179/secom), [AI4I 2020](https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset) and [APS Failure at Scania Trucks](https://archive.ics.uci.edu/dataset/421/aps+failure+at+scania+trucks). See `benchmark/README.md` for their licences.
- Model: TabICLv2 is a third-party open model. See its [model card](https://huggingface.co/jingang/TabICL) for the checkpoint licence.
- No plant or customer data is included. Plant, line and part names in the demo are illustrative.
