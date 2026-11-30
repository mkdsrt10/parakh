# Sample data

Built by `make_sample.py` from the **AI4I 2020 Predictive Maintenance Dataset**
(UCI Machine Learning Repository, id 601,
https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset).
Licence: **CC BY 4.0** (per UCI). Citation: S. Matzka, "Explainable Artificial
Intelligence for Predictive Maintenance Applications", AI4I 2020.

The data is **synthetic**: it is modelled on a milling process, not recorded at a
real factory. Use it to demo the workflow, not to make claims about real plants.

| File | Rows | Content |
|---|---|---|
| `history.csv` | 800 | past parts with `result` (pass/fail), 28 failures |
| `today.csv` | 200 | new parts, no `result` |
| `today_inspection_results.csv` | 200 | `part_id,result` for today's parts (8 failures), to check the queue afterwards |

Sampling: fixed seed (2020), stratified by label **and** by source-row quarter so every
time slice has roughly the base failure rate (3.39%); rows keep the source order
(UDI), which the `backtest` command treats as chronological. History and today rows
are disjoint.

## Column mapping

| Sample column | AI4I column |
|---|---|
| `part_id` | `P` + zero-padded `UDI` |
| `product_grade` | `Type` (L / M / H) |
| `air_temp_k` | `Air temperature [K]` |
| `process_temp_k` | `Process temperature [K]` |
| `spindle_speed_rpm` | `Rotational speed [rpm]` |
| `torque_nm` | `Torque [Nm]` |
| `tool_wear_min` | `Tool wear [min]` |
| `result` | `Machine failure` (1 = `fail`, 0 = `pass`) |

Excluded: `UDI`/`Product ID` (identifiers) and `TWF`, `HDF`, `PWF`, `OSF`, `RNF`
(failure-mode flags, which would leak the label).

Regenerate: `python sample_data/make_sample.py` (downloads the zip once into
`../.build-foundationagents-demo/data/ai4i/` relative to the research root, or pass
`--source ai4i2020.csv`).
