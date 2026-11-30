# Ranking parts for inspection with a frozen tabular foundation model

**A small-data benchmark on public manufacturing datasets, and the system built around it**

mkdsrt10 · Team FoundationAgents · November 2026 · [code](https://github.com/mkdsrt10/parakh) · [demo](https://mkdsrt10.github.io/parakh/)

## Abstract

A machining line can inspect only a fraction of what it makes. We treat inspection as a ranking problem under a fixed budget: given a plant's past cycles with pass/fail results, order today's cycles so that the checks the shift can afford land on the parts most likely to fail. We ask whether a pretrained tabular foundation model, used with frozen weights and no tuning, can do this better than gradient boosting, the standard tabular baseline, when a plant has only a few hundred labelled records.

On two of three public datasets the answer is yes. TabICLv2 beat tuned gradient boosting on average precision in 100 of 100 paired runs, at every history size from 100 to 1,600 records. The margin is largest when history is scarce: with 100 records, of which about 3 are failures, average precision on the AI4I milling data is 0.34 against 0.18. On the third dataset, a semiconductor line (SECOM), no model is reliably better than the others. We describe the method, the protocol, the results including the ones that do not favour the foundation model, and an open-source system that runs it on a CPU inside a plant.

## 1. The problem

Most plants inspect on a fixed sampling plan, such as every tenth part or the first part after a tool change. The plan spends the same effort everywhere, although risk is not spread evenly. A defect made between two checks is found later as scrap, as rework, or by the customer.

Meanwhile the machine already records readings for every cycle: spindle load or torque, tool age, speeds, temperatures. If those readings carry any signal about which cycles fail inspection, the same number of checks can catch more failures by being aimed.

We therefore frame the task as follows.

- **Input.** A history of *n* past cycles, each with readings **x** and an inspection result *y* ∈ {pass, fail}, and *m* new cycles with readings only.
- **Output.** A ranking of the *m* new cycles by estimated failure risk.
- **Use.** The operator inspects the top *k* cycles, where *k* is the shift's inspection budget.
- **Measure.** The share of the new cycles' failures that fall inside the top *k* (recall at the budget), and average precision as a budget-free summary of ranking quality.

Two properties of real plants shape the choice of model. First, labelled history is short: inspection results are expensive, lines change over, and failures are rare, so a new line may have a few hundred labelled cycles and a handful of failures. Second, a mid-size supplier has no data scientist to build and maintain a model for every line.

## 2. Why a tabular foundation model

Gradient-boosted trees have long been the strongest general method for tabular data [9, 10]. They need enough labelled rows to fit and, in practice, a tuning step for each dataset.

Tabular foundation models take a different route. TabPFN [1] and TabICL [2, 3] are transformers pretrained on millions of synthetic tabular tasks. At use time the labelled rows are given to the model as context and the unlabelled rows as queries, and predictions come from a single forward pass. This is in-context learning: no gradient step is taken on the user's data and the weights do not change. Published benchmarks report that these models match or beat tuned tree ensembles on small and medium datasets [1, 4, 5]. Most of that evidence comes from general benchmark suites. Evidence on manufacturing data is thin; one recent study evaluates TabPFN as a surrogate for process-parameter optimisation in high-mix, low-volume production [6].

Language models are a poor fit for this task. Applied to tables by serialising rows as text, they are competitive only with a handful of examples and fall behind standard methods as rows are added [7].

The appeal for a plant is practical. If a frozen model works from a few hundred rows, bringing up a new line means mapping two exports, with no training pipeline to build or maintain.

## 3. Method

### 3.1 Scoring

We use TabICLv2 [3] through its scikit-learn interface, with the authors' classification checkpoint (`tabicl-classifier-v2-20260212`), four ensemble members, CPU inference and default settings. "Fitting" stores the context and fits the model's own input preprocessing. The network weights stay frozen. The score for a new cycle is the predicted probability of failure, used only to rank.

Categorical readings are ordinal-encoded and missing values are imputed with the median (or mode), fitted on the history only. Constant and empty columns are dropped. For wide datasets we keep columns that are at least half non-missing and select up to 64 by a univariate F-test, again fitted on the history only, and give the same inputs to every model.

### 3.2 Reasons shown to the operator

A ranked list is easier to act on when it says why. For each flagged cycle we compute an occlusion attribution: for reading *j*, replace its value with the history's typical value (median or mode) and rescore.

> contribution<sub>j</sub> = score(**x**) − score(**x** with reading *j* set to its typical value)

All replacements for all flagged cycles go through the model in one batched call. The screen shows the readings with the largest positive contribution next to their typical values. These are sensitivities of the model, one reading at a time. They do not establish causes, and they miss interactions between readings.

### 3.3 System

The scoring engine, a command-line tool and a small HTTP server are in [`foundationagents/`](../foundationagents). The server reads two CSV files, scores in memory, writes nothing and binds to the local host. A single offline HTML page gives the operator a shift queue and gives the quality lead a budget control and a comparison with random sampling and a baseline. Scoring 200 new cycles from 800 past cycles, with reasons for the top 50, took about 2 seconds on a laptop CPU.

![Operator screen](figures/fig3_operator_queue.png)

*Figure 3. The operator's shift queue in the demo, replaying real model scores on the public AI4I dataset. Plant and part names are illustrative.*

## 4. Experimental protocol

The protocol was fixed before the full run. Nothing was re-run, dropped or tuned after results were seen. Full details and every individual run are in [`benchmark/`](../benchmark).

**Datasets.** All are public and all are binary failure prediction.

| Dataset | Kind | Rows | Inputs used | Failure rate in test | Evaluation |
|---|---|---|---|---|---|
| APS Failure at Scania Trucks [13] | Real, heavy-truck air pressure system | 76,000 | up to 64 of 170 | 2.4% | Fixed test set of 4,000 rows; history drawn at random from the official training set |
| AI4I 2020 Predictive Maintenance [12] | Synthetic, modelled on a milling process | 10,000 | 6 | 3.4% | Fixed test set of 2,000 rows; history drawn at random from the rest |
| SECOM [11] | Real, semiconductor line | 1,567 | up to 64 of 590 | 6.1% | Time-ordered: three consecutive test windows, history is the most recent earlier records |

For AI4I the failure-mode columns are removed from the inputs because they reveal the label.

**History sizes.** *n* ∈ {100, 200, 400, 800, 1,600} labelled records. For AI4I and Scania, 10 stratified random draws per size (seeds 0 to 9). For SECOM, three rolling time windows per size, with *n* up to 800.

**Models.** All receive identical inputs.

- **TabICLv2**: frozen weights, defaults, no tuning.
- **GB default**: scikit-learn histogram gradient boosting with default settings [10].
- **GB tuned**: the same, with a 20-configuration random search over learning rate, tree size, depth, leaf size, regularisation and iterations, scored by average precision in stratified 3-fold cross-validation on the history.
- **Logistic regression**: standardised inputs, balanced class weights.
- **Random**: the analytic expectation. Average precision equals the failure rate, and a *k*% budget catches *k*% of failures.

**Metrics.** Average precision (AP), the share of failures in the top 10% and top 20% of the ranking, ROC AUC, and wall-clock seconds for fit plus predict on an Apple M1 Pro CPU. For each history draw we also compare TabICLv2 with tuned gradient boosting on the same history and the same test set (a paired comparison).

**Software.** tabicl 2.2.0, scikit-learn 1.9.1, PyTorch 2.15.0, NumPy 2.5.5, Python 3.12.14.

## 5. Results

![Failures caught at a 10% budget](figures/fig1_recall_at_10pct.png)

*Figure 1. Share of test failures in the top 10% of the ranking, by labelled records available. Means over 10 runs (3 time windows for SECOM). Dashed line: random checks.*

![Average precision](figures/fig2_average_precision.png)

*Figure 2. Average precision for the same runs.*

### 5.1 Scania trucks (real)

Average precision, mean ± standard deviation over 10 runs. Best mean in bold.

| Labelled records | TabICLv2 | GB tuned | GB default | Logistic regression | Random |
|---|---|---|---|---|---|
| 100 | 0.579 ± 0.080 | 0.426 ± 0.076 | 0.240 ± 0.077 | **0.602 ± 0.075** | 0.024 |
| 200 | **0.612 ± 0.073** | 0.431 ± 0.088 | 0.348 ± 0.063 | 0.520 ± 0.101 | 0.024 |
| 400 | **0.663 ± 0.080** | 0.488 ± 0.097 | 0.491 ± 0.093 | 0.539 ± 0.115 | 0.024 |
| 800 | **0.712 ± 0.054** | 0.535 ± 0.086 | 0.566 ± 0.076 | 0.548 ± 0.110 | 0.024 |
| 1,600 | **0.800 ± 0.049** | 0.685 ± 0.050 | 0.682 ± 0.037 | 0.655 ± 0.091 | 0.024 |

Share of failures in the top 10%:

| Labelled records | TabICLv2 | GB tuned | GB default | Logistic regression | Random |
|---|---|---|---|---|---|
| 100 | 95% | 87% | 67% | **95%** | 10% |
| 200 | **96%** | 87% | 84% | 92% | 10% |
| 400 | **98%** | 93% | 92% | 88% | 10% |
| 800 | **99%** | 92% | 95% | 78% | 10% |
| 1,600 | **99%** | 97% | 98% | 86% | 10% |

### 5.2 AI4I milling (synthetic)

Average precision:

| Labelled records | TabICLv2 | GB tuned | GB default | Logistic regression | Random |
|---|---|---|---|---|---|
| 100 | **0.342 ± 0.084** | 0.178 ± 0.073 | 0.129 ± 0.052 | 0.260 ± 0.092 | 0.034 |
| 200 | **0.434 ± 0.070** | 0.219 ± 0.035 | 0.209 ± 0.056 | 0.317 ± 0.093 | 0.034 |
| 400 | **0.558 ± 0.059** | 0.346 ± 0.076 | 0.274 ± 0.069 | 0.425 ± 0.086 | 0.034 |
| 800 | **0.632 ± 0.062** | 0.482 ± 0.049 | 0.387 ± 0.062 | 0.442 ± 0.054 | 0.034 |
| 1,600 | **0.729 ± 0.022** | 0.616 ± 0.075 | 0.535 ± 0.054 | 0.469 ± 0.013 | 0.034 |

Share of failures in the top 10%:

| Labelled records | TabICLv2 | GB tuned | GB default | Logistic regression | Random |
|---|---|---|---|---|---|
| 100 | **61%** | 45% | 39% | 50% | 10% |
| 200 | **69%** | 49% | 48% | 57% | 10% |
| 400 | **77%** | 66% | 55% | 62% | 10% |
| 800 | **83%** | 81% | 70% | 64% | 10% |
| 1,600 | **87%** | 84% | 79% | 64% | 10% |

### 5.3 Paired comparison with tuned gradient boosting

Each row compares the two models on the same 10 history draws.

Scania:

| Labelled records | Failures among them (mean) | AP gain over tuned GB | Smallest gain in any run | Runs won on AP | Gain in failures caught at 10% | Runs won at 10% |
|---|---|---|---|---|---|---|
| 100 | 2 | +0.153 ± 0.079 | +0.034 | 10 of 10 | +8 points | 9 of 10 (0 tied) |
| 200 | 3 | +0.181 ± 0.124 | +0.043 | 10 of 10 | +10 points | 10 of 10 (0 tied) |
| 400 | 7 | +0.175 ± 0.081 | +0.069 | 10 of 10 | +5 points | 9 of 10 (0 tied) |
| 800 | 13 | +0.178 ± 0.079 | +0.074 | 10 of 10 | +6 points | 10 of 10 (0 tied) |
| 1,600 | 27 | +0.114 ± 0.048 | +0.062 | 10 of 10 | +2 points | 9 of 10 (1 tied) |

AI4I:

| Labelled records | Failures among them (mean) | AP gain over tuned GB | Smallest gain in any run | Runs won on AP | Gain in failures caught at 10% | Runs won at 10% |
|---|---|---|---|---|---|---|
| 100 | 3 | +0.164 ± 0.098 | +0.058 | 10 of 10 | +16 points | 10 of 10 (0 tied) |
| 200 | 7 | +0.215 ± 0.094 | +0.110 | 10 of 10 | +20 points | 10 of 10 (0 tied) |
| 400 | 14 | +0.212 ± 0.103 | +0.032 | 10 of 10 | +11 points | 8 of 10 (1 tied) |
| 800 | 27 | +0.149 ± 0.062 | +0.067 | 10 of 10 | +2 points | 7 of 10 (1 tied) |
| 1,600 | 54 | +0.113 ± 0.076 | +0.011 | 10 of 10 | +3 points | 8 of 10 (0 tied) |

TabICLv2 had the higher average precision in every one of the 100 paired runs. The runs are not independent, because all draws for a dataset share one test set, so we do not attach a significance level to that count.

### 5.4 SECOM (real): inconclusive

Average precision over three rolling time windows:

| Labelled records | TabICLv2 | GB tuned | GB default | Logistic regression | Random |
|---|---|---|---|---|---|
| 100 | **0.147 ± 0.125** | 0.064 ± 0.039 | 0.060 ± 0.026 | 0.084 ± 0.056 | 0.048 |
| 200 | **0.146 ± 0.128** | 0.053 ± 0.045 | 0.047 ± 0.038 | 0.080 ± 0.049 | 0.048 |
| 400 | 0.191 ± 0.166 | **0.199 ± 0.188** | 0.165 ± 0.167 | 0.116 ± 0.091 | 0.048 |
| 800 | 0.168 ± 0.118 | 0.152 ± 0.138 | 0.127 ± 0.094 | **0.174 ± 0.155** | 0.048 |

On the single split used in our first experiment (test set is the latest 25% of records, one run per size):

| Labelled records | TabICLv2 | GB tuned | GB default | Logistic regression |
|---|---|---|---|---|
| 100 | 0.110 | 0.072 | 0.061 | 0.100 |
| 200 | 0.067 | 0.057 | 0.052 | 0.073 |
| 400 | 0.078 | 0.082 | 0.075 | 0.141 |
| 800 | 0.112 | 0.089 | 0.090 | 0.096 |
| 1,175 | 0.077 | 0.066 | 0.084 | 0.111 |

The failure rate across the three windows averages 0.048, so every model is at most a few times better than random. The windows hold 4, 20 and 4 failures, and the standard deviations are as large as the differences between models. TabICLv2 has the best mean at two of four sizes in the rolling evaluation and logistic regression is best at three of five on the single split. We draw no conclusion from SECOM beyond this: the readings we selected carry little usable signal about failure, and no model fixes that.

### 5.5 Replay of one shift

The demo replays one draw: 800 AI4I records as history and a 400-cycle shift containing 14 failures.

| Inspection budget | Checks | TabICLv2 | Tuned GB | Random (expected) |
|---|---|---|---|---|
| 5% | 20 | 9 | 9 | 0.7 |
| 10% | 40 | 11 | 12 | 1.4 |
| 20% | 80 | 13 | 12 | 2.8 |
| 30% | 120 | 13 | 13 | 4.2 |

![Gain curve](figures/fig4_gain_curve.png)

*Figure 4. Failures caught as more of the shift is inspected, highest risk first.*

On this one shift the two models are within one failure of each other at every budget, and tuned gradient boosting is ahead by one at 10%. A single shift with 14 failures cannot separate them. The averages in Sections 5.1 to 5.3 can.

## 6. Findings

**1. A frozen model learns a usable ranking from two or three failures.** With 100 labelled records the history contains about 2 failures on Scania and 3 on AI4I. TabICLv2 reaches an average precision of 0.58 and 0.34 there, against failure rates of 0.024 and 0.034. The top 10% of its ranking holds 95% and 61% of the failures.

**2. The advantage over gradient boosting is largest when history is short, and narrows as it grows.** On AI4I the gain in failures caught at a 10% budget falls from 16 points at 100 records to 3 points at 1,600. The gain in average precision narrows less: it is still +0.11 on AI4I and +0.11 on Scania at 1,600 records. We did not test beyond 1,600 records and make no claim there.

**3. With very little history, a linear model beats boosted trees.** At 100 records logistic regression is ahead of tuned gradient boosting on both datasets, and on Scania it is level with TabICLv2 (0.60 against 0.58). From 200 records up, TabICLv2 leads both. Comparing a foundation model with gradient boosting alone would overstate its advantage at the smallest sizes. A simple linear baseline belongs in every small-data comparison.

| Labelled records | TabICLv2 AP minus logistic regression | Runs won | Tuned GB AP minus default GB | Runs where tuning helped |
|---|---|---|---|---|
| 100 | -0.023 | 5 of 10 | +0.186 | 10 of 10 |
| 200 | +0.092 | 8 of 10 | +0.083 | 8 of 10 |
| 400 | +0.124 | 9 of 10 | -0.003 | 5 of 10 |
| 800 | +0.164 | 9 of 10 | -0.031 | 3 of 10 |
| 1,600 | +0.144 | 10 of 10 | +0.003 | 5 of 10 |

*Scania. Left: TabICLv2 against logistic regression. Right: what tuning added to gradient boosting.*

**4. Tuning gradient boosting on a short history is unreliable.** On Scania the tuned model was about level with the default at 400 and 1,600 records and worse at 800. Cross-validating 20 configurations on folds that hold a handful of failures selects on noise. This is the step a plant would have to repeat for every line, and it is the step the in-context model removes.

**5. The budget metric saturates on easy problems.** On Scania every model puts about 80% or more of the failures in the top 20%, and the best puts nearly all of them there. Differences between models then show only at tighter budgets or in average precision. Reporting one budget alone would have hidden most of the result.

**6. No model rescues weak signal.** On SECOM all four models are close to random and to each other. A foundation model does not create information that the readings lack. This is why the system ships a backtest command, and why we treat a plant's own backtest as a precondition for using the queue.

**7. Zero training does not mean zero cost.** TabICLv2 scores in seconds on a CPU, but its time grows with the width and size of the history.

| Labelled records | AI4I: TabICLv2 | AI4I: tuned GB | Scania: TabICLv2 | Scania: tuned GB |
|---|---|---|---|---|
| 100 | 1.4 s | 1.4 s | 8.5 s | 1.0 s |
| 200 | 1.4 s | 2.1 s | 8.8 s | 1.8 s |
| 400 | 1.6 s | 2.4 s | 10.7 s | 2.6 s |
| 800 | 2.1 s | 3.0 s | 12.2 s | 3.5 s |
| 1,600 | 3.3 s | 4.0 s | 18.8 s | 4.6 s |

On the wide Scania data it is several times slower than tuned gradient boosting. For scoring a shift once, that is immaterial. For scoring every cycle in real time on a fast line, it would need measuring.

## 7. Limitations

- **Two real datasets, one inconclusive.** The positive result rests on one real dataset from truck fleets and one synthetic dataset modelled on milling. Neither is a machining line's inspection log.
- **No drift test where the model wins.** Histories for AI4I and Scania are random draws, so the history and the test set come from the same distribution. Real lines drift with tool wear, material lots and seasons. SECOM, the one time-ordered evaluation, is the dataset where nothing worked.
- **Ranking quality is not plant value.** We measure failures ranked into a budget. We have not shown earlier physical detection, fewer shipped defects or money saved in a factory.
- **One baseline family.** Gradient boosting was tuned with a 20-configuration random search. A larger search, or XGBoost, LightGBM or CatBoost, might close some of the gap.
- **One foundation model, one configuration.** Four ensemble members on CPU. We did not compare TabPFN or other models, and did not study calibration of the scores.
- **Attributions are one-at-a-time sensitivities.** They can mislead when readings interact or are strongly correlated.
- **Label quality.** Inspection results are assumed correct and complete. In a plant, parts that were never inspected have no label, which biases the history toward whatever the old sampling plan chose.

## 8. What would change our mind, and what comes next

The claim that matters is that this works on a real line, and that claim is untested. The next experiment is a backtest on one machining line's own exports, time-ordered, against the plant's current sampling plan and a tuned baseline, followed by a period of scoring in parallel with normal inspection. A result no better than the current plan on that data would count against the approach for that line, whatever the public benchmarks say.

Open questions we would test next: behaviour under drift with a rolling history; how many labelled failures are needed before the ranking is trustworthy; whether adding unlabelled cycles helps; and whether per-cycle scoring is fast enough at line rate.

## 9. Reproducing this

```bash
python -m venv .venv && .venv/bin/pip install -r requirements.txt
# download the checkpoint and the three datasets as described in benchmark/README.md
.venv/bin/python benchmark/run_benchmark.py --help
.venv/bin/python paper/build_paper.py      # rebuilds this document from benchmark/results/
```

Every number in Sections 5 and 6 is computed by `paper/build_paper.py` from `benchmark/results/summary.json`, `runs.jsonl` and `demo_replay.json`.

## References

1. N. Hollmann et al. "Accurate predictions on small data with a tabular foundation model." *Nature* 637, 2025. https://doi.org/10.1038/s41586-024-08328-6
2. J. Qu, D. Holzmüller, G. Varoquaux, M. Le Morvan. "TabICL: A Tabular Foundation Model for In-Context Learning on Large Data." ICML 2025. https://arxiv.org/abs/2502.05564
3. TabICLv2. arXiv:2602.11139, 2026. https://arxiv.org/abs/2602.11139. Code and checkpoint: https://github.com/soda-inria/tabicl
4. "TabPFN-2.5: Advancing the State of the Art in Tabular Foundation Models." arXiv:2511.08667, 2025. https://arxiv.org/abs/2511.08667
5. N. Erickson et al. "TabArena: A Living Benchmark for Machine Learning on Tabular Data." arXiv:2506.16791, 2025. https://arxiv.org/abs/2506.16791
6. "Foundation Models for Process Parameters Optimization: Evaluating TabPFN for Bayesian Optimization in HMLV Manufacturing." *Procedia CIRP*, 2026. https://www.sciencedirect.com/science/article/pii/S2212827126012394
7. S. Hegselmann et al. "TabLLM: Few-shot Classification of Tabular Data with Large Language Models." AISTATS 2023. https://arxiv.org/abs/2210.10723
8. Prior Labs. "Hitachi Rail case study." 2025 (vendor-reported). https://priorlabs.ai/case-studies/hitachi
9. L. Grinsztajn, E. Oyallon, G. Varoquaux. "Why do tree-based models still outperform deep learning on typical tabular data?" NeurIPS 2022. https://arxiv.org/abs/2207.08815
10. F. Pedregosa et al. "Scikit-learn: Machine Learning in Python." *JMLR* 12, 2011.
11. M. McCann, A. Johnston. "SECOM." UCI Machine Learning Repository, 2008. https://archive.ics.uci.edu/dataset/179/secom
12. S. Matzka. "AI4I 2020 Predictive Maintenance Dataset." UCI Machine Learning Repository, 2020. https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset
13. "APS Failure at Scania Trucks." UCI Machine Learning Repository, 2016. https://archive.ics.uci.edu/dataset/421/aps+failure+at+scania+trucks

---

*Cite as:* mkdsrt10. "Ranking parts for inspection with a frozen tabular foundation model." Technical report, November 2026. https://github.com/mkdsrt10/parakh/tree/main/paper
