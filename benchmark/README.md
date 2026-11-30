# FoundationAgents benchmark: TabICLv2 vs gradient boosting for inspection ranking

The question: if a plant hands over its labelled history (n records) and we rank new units for inspection,
does a frozen tabular foundation model (TabICLv2, in-context, no training, no tuning) find more failures
than the usual tabular baseline, gradient boosting, at the same budget?

The protocol below was fixed before the full run. Nothing was re-run or dropped after seeing results.

## Datasets

| key | dataset | kind | source / licence | test set | context pool |
|---|---|---|---|---|---|
| `secom` | UCI SECOM, semiconductor line, 1,567 rows, 590 sensors, 6.6% fail | real | [UCI 179](https://archive.ics.uci.edu/dataset/179/secom), CC BY 4.0 | chronological (see below) | earlier records only |
| `ai4i` | AI4I 2020 Predictive Maintenance, 10,000 rows, 6 inputs, 3.4% fail | **synthetic** (modelled on a milling process) | [UCI 601](https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset), CC BY 4.0 | fixed stratified 2,000 rows (seed 0) | other 8,000 |
| `aps` | APS Failure at Scania Trucks, 60k train + 16k test, 170 anonymised features, ~1.7% positive | real | [UCI 421](https://archive.ics.uci.edu/dataset/421/aps+failure+at+scania+trucks), CC BY 4.0 on UCI (the files carry a GPL-3.0 notice from Scania CV AB) | fixed stratified 4,000 of the official test set (seed 0) | official train set |

AI4I inputs: Type (L/M/H coded 0/1/2), air temperature, process temperature, rotational speed, torque, tool wear.
UDI, Product ID and the failure-mode columns TWF/HDF/PWF/OSF/RNF are never model inputs. They leak the label.

## Protocol

- **Context sizes** n ∈ {100, 200, 400, 800, 1600}.
- **AI4I / APS**: 10 stratified context draws per n (seeds 0-9). A draw with fewer than 2 positives is redrawn
  with `random_state = seed + 1000k`. The redraw count is recorded as `contextRedraws`.
  Seeds run in the outer loop so that a time-truncated run stays balanced. Only seeds finished at every n are summarised.
- **SECOM**, rolling origin, defined before running: rows sorted by timestamp. There are 3 consecutive test windows,
  covering rows [62.5%, 75%), [75%, 87.5%) and [87.5%, 100%). A boundary is moved back if it would split an
  identical timestamp. Context = the n most recent records before the window (only n ≤ available).
  The `curve`/`paired` entries average over these 3 windows. `primarySplit` repeats the split from `../benchmark.py`
  (test = latest 25%) with n ∈ {100, 200, 400, 800, 1175 = all earlier records}, one run each.
  Caveat: windows 1 and 3 contain only about 4 failures each, so SECOM numbers are very noisy.
- **Preprocessing** (SECOM and APS, fitted on context only, same rule as `../benchmark.py`): keep columns that are
  ≥50% non-missing with non-zero std, median-impute, then SelectKBest(f_classif, k = min(64, kept)).
  AI4I has no preprocessing. All models get identical inputs.
- **Models**
  - `TabICLv2`: `TabICLClassifier(checkpoint v2-20260212, n_estimators=4, cpu, random_state=seed)`. Defaults, no tuning.
  - `GB default`: `HistGradientBoostingClassifier(random_state=seed)`.
  - `GB tuned`: RandomizedSearchCV over 20 configs on the context. Folds: StratifiedKFold(min(3, #positives)).
    Scoring: average precision. Space: learning_rate loguniform(0.01, 0.3), max_leaf_nodes {7,15,31,63},
    max_depth {None,3,5,8}, min_samples_leaf {5,10,20,40}, l2 {0,0.1,1,10}, max_iter {50,100,200,400}.
    Refit on the full context. Falls back to the default model if there are fewer than 2 positives or every config fails.
    The recorded time includes tuning.
  - `Logistic regression`: StandardScaler + LogisticRegression(class_weight="balanced").
  - `Random`: analytic. AP = test prevalence, recall@k% = k%.
- **Metrics** on the test set:
  - average precision (AP) and ROC AUC.
  - recall@10% and recall@20%: the share of test failures caught when inspecting the top ceil(k·n_test) units.
    Tied scores at the cut-off are split fractionally.
  - wall-clock seconds for fit + predict on a shared Apple M1 Pro CPU. Another job was running at the same time,
    so treat times as rough.
- **Paired win rate** per (dataset, n): how many runs TabICLv2 beat, tied or lost to GB tuned, on the same
  context and test set, for AP and for recall@20%.

## Reproduce

```bash
VENV=../../.build-foundationagents-demo/venv   # tabicl 2.2.0, torch, scikit-learn, pandas
DATA=../../.build-foundationagents-demo/data
mkdir -p $DATA/ai4i $DATA/aps
curl -L -o $DATA/ai4i/ai4i.zip "https://archive.ics.uci.edu/static/public/601/ai4i+2020+predictive+maintenance+dataset.zip"
curl -L -o $DATA/aps/aps.zip  "https://archive.ics.uci.edu/static/public/421/aps+failure+at+scania+trucks.zip"
(cd $DATA/ai4i && unzip -o ai4i.zip) && (cd $DATA/aps && unzip -o aps.zip)
# from the repo root:
$VENV/bin/python benchmark/run_benchmark.py --quick --out /tmp/fa-quick   # smoke test, ~3 min
$VENV/bin/python benchmark/run_benchmark.py                               # full run (resumes from results/runs.jsonl)
```

Defaults: `--data-dir $DATA`, `--secom ../../.build-foundationagents-demo/secom.zip`,
`--checkpoint ../../.build-foundationagents-demo/tabicl-classifier-v2-20260212.ckpt`, `--out benchmark/results`.
The SHA-256 hashes of every input file are in `summary.json`.

Outputs:
- `results/summary.json`: curves, paired win rates, headline, protocol, versions, hashes.
- `results/runs.jsonl`: every individual run, including the GB-tuned best configs.
- `results/demo_replay.json`: AI4I replay for the operator UI. Context is the n=800, seed-0 draw.
  The 400-row "shift" is a stratified subsample of the fixed test set, redrawn if it has fewer than 12 failures.
  It contains TabICLv2 occlusion "reasons" for all 400 rows.

## Results

Full run of 2026-11-30: 10 seeds, all context sizes, no redraws, no GB-tuning fallbacks.
AP is average precision. Recall@20% is the share of failures caught when inspecting 20% of units.
Each cell is a mean over runs. "Wins" counts runs where TabICLv2 beat, tied or lost to GB tuned on the same context.

**UCI SECOM (semiconductor line)** (real; test 392 rows, 24 failures)

Rolling origin, 3 windows (random AP = mean window prevalence):

| n | runs | AP: TabICL / GB def / GB tuned / LogReg / random | recall@20%: TabICL / GB def / GB tuned / LogReg / random | sec TabICL / GB tuned | wins vs GB tuned AP (T-tie-G) | R@20 (T-tie-G) |
|---|---|---|---|---|---|---|
| 100 | 3 | 0.147 / 0.060 / 0.064 / 0.084 / 0.048 | 0.30 / 0.35 / 0.32 / 0.27 / 0.20 | 2.1 / 3.2 | 2-0-1 | 0-2-1 |
| 200 | 3 | 0.146 / 0.047 / 0.053 / 0.080 / 0.048 | 0.23 / 0.12 / 0.15 / 0.28 / 0.20 | 1.6 / 2.7 | 3-0-0 | 1-2-0 |
| 400 | 3 | 0.191 / 0.165 / 0.199 / 0.116 / 0.048 | 0.50 / 0.25 / 0.58 / 0.37 / 0.20 | 2.0 / 3.6 | 2-0-1 | 1-1-1 |
| 800 | 3 | 0.168 / 0.127 / 0.152 / 0.174 / 0.048 | 0.52 / 0.40 / 0.38 / 0.40 / 0.20 | 3.2 / 5.4 | 2-0-1 | 2-1-0 |

Primary split (latest 25%, as ../benchmark.py; 1 run each):

| n | runs | AP: TabICL / GB def / GB tuned / LogReg / random | recall@20%: TabICL / GB def / GB tuned / LogReg / random | sec TabICL / GB tuned | wins vs GB tuned AP (T-tie-G) | R@20 (T-tie-G) |
|---|---|---|---|---|---|---|
| 100 | 1 | 0.110 / 0.061 / 0.072 / 0.100 / 0.061 | 0.12 / 0.12 / 0.25 / 0.33 / 0.20 | 1.6 / 1.0 | 1-0-0 | 0-0-1 |
| 200 | 1 | 0.067 / 0.052 / 0.057 / 0.073 / 0.061 | 0.21 / 0.12 / 0.17 / 0.29 / 0.20 | 1.9 / 2.0 | 1-0-0 | 1-0-0 |
| 400 | 1 | 0.078 / 0.075 / 0.082 / 0.141 / 0.061 | 0.25 / 0.33 / 0.29 / 0.33 / 0.20 | 2.3 / 3.1 | 0-0-1 | 0-0-1 |
| 800 | 1 | 0.112 / 0.090 / 0.089 / 0.096 / 0.061 | 0.42 / 0.29 / 0.21 / 0.25 / 0.20 | 3.6 / 4.7 | 1-0-0 | 1-0-0 |
| 1175 | 1 | 0.077 / 0.084 / 0.066 / 0.111 / 0.061 | 0.25 / 0.29 / 0.25 / 0.46 / 0.20 | 4.9 / 7.2 | 1-0-0 | 0-1-0 |

AP std TabICL {100: 0.125, 200: 0.128, 400: 0.166, 800: 0.118}; GB tuned {100: 0.039, 200: 0.045, 400: 0.188, 800: 0.138}; redraws 0

**AI4I 2020 Predictive Maintenance** (synthetic; test 2000 rows, 68 failures)

| n | runs | AP: TabICL / GB def / GB tuned / LogReg / random | recall@20%: TabICL / GB def / GB tuned / LogReg / random | sec TabICL / GB tuned | wins vs GB tuned AP (T-tie-G) | R@20 (T-tie-G) |
|---|---|---|---|---|---|---|
| 100 | 10 | 0.342 / 0.129 / 0.178 / 0.260 / 0.034 | 0.78 / 0.54 / 0.60 / 0.64 / 0.20 | 1.4 / 1.5 | 10-0-0 | 9-0-1 |
| 200 | 10 | 0.434 / 0.209 / 0.219 / 0.317 / 0.034 | 0.81 / 0.67 / 0.70 / 0.72 / 0.20 | 1.5 / 2.1 | 10-0-0 | 9-1-0 |
| 400 | 10 | 0.558 / 0.274 / 0.346 / 0.425 / 0.034 | 0.88 / 0.75 / 0.84 / 0.75 / 0.20 | 1.7 / 2.4 | 10-0-0 | 7-1-2 |
| 800 | 10 | 0.632 / 0.387 / 0.482 / 0.442 / 0.034 | 0.92 / 0.89 / 0.90 / 0.78 / 0.20 | 2.2 / 3.1 | 10-0-0 | 7-1-2 |
| 1600 | 10 | 0.729 / 0.535 / 0.616 / 0.469 / 0.034 | 0.94 / 0.93 / 0.93 / 0.80 / 0.20 | 3.4 / 4.0 | 10-0-0 | 6-2-2 |

AP std TabICL {100: 0.084, 200: 0.07, 400: 0.059, 800: 0.062, 1600: 0.022}; GB tuned {100: 0.073, 200: 0.035, 400: 0.076, 800: 0.049, 1600: 0.075}; redraws 0

**APS Failure at Scania Trucks** (real; test 4000 rows, 94 failures)

| n | runs | AP: TabICL / GB def / GB tuned / LogReg / random | recall@20%: TabICL / GB def / GB tuned / LogReg / random | sec TabICL / GB tuned | wins vs GB tuned AP (T-tie-G) | R@20 (T-tie-G) |
|---|---|---|---|---|---|---|
| 100 | 10 | 0.579 / 0.240 / 0.426 / 0.602 / 0.024 | 0.99 / 0.82 / 0.96 / 0.98 / 0.20 | 8.6 / 1.0 | 10-0-0 | 9-1-0 |
| 200 | 10 | 0.612 / 0.348 / 0.431 / 0.520 / 0.024 | 1.00 / 0.92 / 0.92 / 0.94 / 0.20 | 8.8 / 1.8 | 10-0-0 | 10-0-0 |
| 400 | 10 | 0.663 / 0.491 / 0.488 / 0.539 / 0.024 | 1.00 / 0.97 / 0.96 / 0.90 / 0.20 | 10.7 / 2.6 | 10-0-0 | 8-2-0 |
| 800 | 10 | 0.712 / 0.566 / 0.535 / 0.548 / 0.024 | 1.00 / 0.99 / 0.96 / 0.80 / 0.20 | 12.2 / 3.5 | 10-0-0 | 9-1-0 |
| 1600 | 10 | 0.800 / 0.682 / 0.685 / 0.655 / 0.024 | 1.00 / 0.99 / 0.99 / 0.87 / 0.20 | 18.8 / 4.6 | 10-0-0 | 6-4-0 |

AP std TabICL {100: 0.08, 200: 0.073, 400: 0.08, 800: 0.054, 1600: 0.049}; GB tuned {100: 0.076, 200: 0.088, 400: 0.097, 800: 0.086, 1600: 0.05}; redraws 0

### Plain-language reading

- **APS (real trucks) and AI4I (synthetic milling):** TabICLv2 had the best mean AP of all models at every context
  size, with one exception: APS at n=100, where logistic regression was slightly higher (0.60 vs 0.58).
  - Against tuned gradient boosting, TabICLv2 won on AP in **100 of 100 paired runs** across these two datasets.
  - The gap is largest with small histories. On AI4I at n=100 the AP is 0.34 vs 0.18.
    On AI4I, TabICLv2 with 800 records (AP 0.63) slightly beats tuned GB with 1,600 records (0.62).
  - On recall@20% the margin is small because every model already catches most failures in the top 20%:
    APS 0.99-1.00 vs 0.92-0.99, AI4I 0.78-0.94 vs 0.60-0.93. TabICLv2 still won or tied in most paired runs.
- **SECOM (real semiconductor line):** inconclusive.
  - Every model is only 1.5-3x better than random.
  - The test windows hold only 4, 20 and 4 failures, so run-to-run variation (AP std 0.12-0.19) is as large as
    the differences between models.
  - TabICLv2 has the higher mean AP at 3 of 4 sizes, but on the primary latest-25% split logistic regression is
    best at n=400 and n=1175. No winner can be claimed.
- **Cost:** TabICLv2 needs no training or tuning, but on this shared CPU it is slower than GB tuned on APS
  (9-19 s vs 1-5 s for 4,000 test rows). On the small datasets it is similar or faster.
- **Caveats:**
  - One synthetic dataset, and only two real ones.
  - Context draws on AI4I and APS are random stratified samples, not chronological, so they ignore drift.
  - GB was tuned with a modest 20-config search.
  - Results are for TabICLv2 with `n_estimators=4` on CPU.
- **Demo replay** (`demo_replay.json`, AI4I, 400 rows, 14 failures):
  - TabICLv2: AP 0.68, AUC 0.94. GB tuned: AP 0.57, AUC 0.93.
  - Inspecting the top 80 rows catches 13 failures with TabICLv2 and 12 with GB tuned.
  - One AI4I failure in the shift has no failure-mode flag, a known quirk of the dataset, so its `failureType` is null.
  - The "reasons" are occlusion sensitivities, not causes.

