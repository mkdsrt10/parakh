# Benchmark extension: Scania APS at full test scale, with Scania's own cost

Extends `../run_benchmark.py` (unchanged; its loaders, preprocessing, TabICL constructor, GB tuning search
and `recall_at` are imported, not copied). Protocol was fixed before any result was seen; TabICLv2 was not tuned.

## Protocol (Part A, Scania APS)
- Test: the **full official test set, 16,000 trucks, 375 APS failures** (prevalence 2.34%). No subsampling.
- History (context): stratified draw of n trucks from the official 60,000-row training set
  (`run_benchmark.stratified_context`, random_state=seed). Planned n in {1600, 3200, 6400}, seeds 0-4.
- Preprocessing fitted on the context only (as in `run_benchmark.fit_prep`): keep columns >=50% non-missing with
  non-zero std, median impute, `SelectKBest(f_classif, k=min(64, kept))`.
- Models, identical inputs: TabICLv2 (frozen checkpoint `tabicl-classifier-v2-20260212`, n_estimators=4, CPU,
  random_state=seed, no tuning), GB tuned (identical 20-config RandomizedSearchCV), GB default, logistic regression.
- TabICLv2 scores the 16,000 test rows in chunks of 4,000 against the same fitted context. Check on a small case
  (n=1600 seed-0 context, first 2,000 test rows, unchunked vs chunks of 500): max |difference| = 0.0, identical
  ranking (`results/chunk_check.json`).
- Metrics: AP, ROC AUC, recall@5%/10% (top ceil(k x 16,000), ties split fractionally), wall-clock seconds.
- **Cost (from `aps_failure_description.txt`)**: "Cost_1 = 10 and cost_2 = 500", where Cost_1 is "an unnessecary
  check ... by an mechanic at an workshop" and Cost_2 is "missing a faulty truck, which may cause a breakdown".
  Inspection-budget policy "check the top k% by score", k in {2.5, 5, 10}:
  cost = 10 x (checked trucks that are not failures) + 500 x (failures not checked).
  Reference policies on the same test set: check nothing, check everything, random checks at the same k
  (analytic expectation).
- Paired comparison: per n, runs where TabICLv2 beats / ties / loses to GB tuned on AP and on cost at k=5%
  (same context, same test set).

## Commands
```
PY=../../../archive/build-history/.build-foundationagents-demo/venv/bin/python
$PY run_extension.py --part check            # chunked vs unchunked TabICL scores
$PY run_extension.py --part A                # all APS runs (resumable via results/extension_runs.jsonl)
$PY run_extension.py --part A --aps-sizes 1600   # one size
$PY run_extension.py --part B                # hydraulic (Part B)
$PY run_extension.py --part summary          # rebuild results/extension_summary.json from the runs log
```

## Results, Part A (mean ± sample std over seeds; full 16,000-truck test set)

Reference policies (same test set, Scania cost): check nothing = **187,500**; check everything = 156,250;
random checks at 2.5% / 5% / 10% = 186,719 / 185,938 / 184,375.

| n | model | runs | AP | recall@5% | recall@10% | cost @2.5% | cost @5% | cost @10% | sec* |
|---|---|---|---|---|---|---|---|---|---|
| 1600 | TabICLv2 | 5 | 0.786 ± 0.036 | 0.930 ± 0.003 | 0.987 ± 0.003 | 49,822 | 17,612 ± 665 | 14,698 | 161 |
| 1600 | GB tuned | 5 | 0.672 ± 0.053 | 0.894 ± 0.015 | 0.972 ± 0.007 | 66,142 | 24,456 ± 2,915 | 17,656 | 8 |
| 1600 | GB default | 5 | 0.672 ± 0.035 | 0.895 ± 0.015 | 0.975 ± 0.014 | 62,674 | 24,344 ± 2,807 | 16,942 | 1 |
| 1600 | Logistic regression | 5 | 0.657 ± 0.018 | 0.835 ± 0.027 | 0.881 ± 0.025 | 60,430 | 35,768 ± 5,092 | 34,996 | 0 |
| 3200 | TabICLv2 | 5 | 0.821 ± 0.012 | 0.940 ± 0.006 | 0.987 ± 0.006 | 45,334 | 15,776 ± 1,228 | 14,800 | 198 |
| 3200 | GB tuned | 5 | 0.723 ± 0.049 | 0.902 ± 0.017 | 0.969 ± 0.014 | 58,680 | 22,916 ± 3,337 | 18,166 | 9 |
| 3200 | GB default | 5 | 0.746 ± 0.028 | 0.919 ± 0.007 | 0.978 ± 0.012 | 52,780 | 19,652 ± 1,320 | 16,432 | 1 |
| 3200 | Logistic regression | 5 | 0.641 ± 0.040 | 0.793 ± 0.054 | 0.822 ± 0.054 | 62,368 | 43,826 ± 10,330 | 46,216 | 0 |
| 6400 | TabICLv2 | 3 | 0.861 ± 0.021 | 0.955 ± 0.003 | 0.991 ± 0.002 | 37,480 | 12,920 ± 510 | 13,950 | 346 |
| 6400 | GB tuned | 3 | 0.804 ± 0.036 | 0.936 ± 0.021 | 0.984 ± 0.003 | 44,960 | 16,490 ± 3,983 | 15,310 | 13 |
| 6400 | GB default | 3 | 0.810 ± 0.020 | 0.935 ± 0.009 | 0.982 ± 0.002 | 46,150 | 16,660 ± 1,791 | 15,650 | 1 |
| 6400 | Logistic regression | 3 | 0.735 ± 0.030 | 0.883 ± 0.029 | 0.922 ± 0.027 | 51,590 | 26,690 ± 5,610 | 27,210 | 0 |

\*Seconds are contaminated by parallel runs and system swap pressure (see deviations); TabICLv2 at n=1600 took
~49 s per run when run alone, n=3200 ~75-95 s, n=6400 244-475 s. The GB/LR models are 1-2 orders of magnitude faster.

Paired, TabICLv2 vs GB tuned (same context, same test): AP 5/0/0 (n=1600), 5/0/0 (n=3200), 3/0/0 (n=6400);
cost at 5%: 5/0/0, 5/0/0, 3/0/0 (wins/ties/losses). 13/13 runs on each metric.

## Honest reading
- Strongest supported statement: on the full 16,000-truck Scania test set, checking the top 5% ranked by TabICLv2
  (800 trucks) with 3,200 historical trucks as context cost on average 15,776 (Scania's own cost definition), against
  187,500 for checking nothing, 185,938 for random checks at the same budget, and 22,916 for tuned gradient boosting;
  TabICLv2 had the lower cost in all 5 paired draws (and in all 13 draws across sizes).
- The margin over GB narrows as history grows (AP gap 0.11 -> 0.10 -> 0.06; cost@5% gap ~6.8k -> 7.1k -> 3.6k).
  At n=6400 only 3 draws were run and GB tuned's std is large; we did not test larger contexts (the full 60,000).
- Costs here are for a fixed inspection budget, not Scania's challenge setting (a threshold chosen freely on all
  60,000 training rows); the challenge winners' 9,920 is not directly comparable to these numbers.
- Because a missed failure costs 50x an unnecessary check, a 10% budget is cheaper than 5% for most models at
  n<=3200; at 10% the gaps between TabICLv2 and GB shrink (e.g. 14,800 vs 18,166 at n=3200; 13,950 vs 15,310 at
  n=6400). At 2.5% (400 checks for 375 failures) every model is expensive.
- TabICLv2 is far slower on CPU (minutes vs seconds per run).
- Part B (hydraulic test rig) was run after Part A; see the section at the end. It is an easy task, so it adds breadth more than discrimination.

## Deviations
1. n=6400 reduced to 3 seeds (0-2) after timing one run, per the pre-agreed fallback. n=1600/3200: full 5 seeds.
2. Wall-clock seconds are not clean (parallel processes; ~20 GB swap in use on the machine). Scores are unaffected.
3. Part B (UCI hydraulic, id 447) was not run in the first session for lack of time. It was run afterwards on the same machine with the protocol unchanged: target fixed in advance, full 10 seeds.
4. Two auxiliary files in `results/`: `chunk_check.json` and `deviations.json`.

## Part B results: hydraulic test rig (real)

UCI "Condition monitoring of hydraulic systems": 2,205 load cycles from a real test rig, 17 sensors. Features are the per-cycle mean and standard deviation of each sensor (34 features). Target, fixed in advance: severe internal pump leakage (22.3% of cycles). Fixed stratified test set of 800 cycles; history drawn from the rest; 10 draws per size.

Average precision, mean ± standard deviation:

| History (cycles) | TabICLv2 | GB tuned | GB default | Logistic regression | TabICLv2 ahead of GB tuned |
|---|---|---|---|---|---|
| 100 | 0.998 ± 0.001 | 0.962 ± 0.015 | 0.931 | 0.882 | 10 of 10 |
| 200 | 0.999 ± 0.000 | 0.988 ± 0.006 | 0.978 | 0.923 | 10 of 10 |
| 400 | 1.000 ± 0.000 | 0.995 ± 0.003 | 0.995 | 0.940 | 10 of 10 |
| 800 | 1.000 ± 0.000 | 0.998 ± 0.001 | 0.997 | 0.946 | 10 of 10 |

Reading: TabICLv2 is ahead of tuned gradient boosting in all 40 paired runs, and the gap is largest with 100 cycles. The task is easy: every model scores above 0.88, and tree models reach 0.998 by 800 cycles. Because 22% of cycles are positive, recall at a 10% budget is capped at about 45% for every model and is not informative here. Cycles come from a designed experiment on a rig and are drawn at random, so this is not a time-ordered deployment test.
