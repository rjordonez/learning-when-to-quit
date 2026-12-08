# Learning When to Quit: code for the final report

Data: LSApp (Aliannejadi et al., 2021), https://github.com/aliannejadi/LSApp

## Reproduce all results

```bash
pip install pandas numpy scipy scikit-learn matplotlib pyarrow torch   # Python 3.10-3.13 (torch has no 3.15 wheels yet)
git clone https://github.com/aliannejadi/LSApp.git
mkdir -p data && tar xzf LSApp/lsapp.tsv.gz -C data          # -> data/lsapp.tsv
python build_dataset.py data/lsapp.tsv data/examples.parquet  # (app, time) examples + splits, ~15 s
python run_models.py data/examples.parquet results/           # all models, tables, figure, latency, ~4 min
python error_analysis.py results/dev_preds.parquet results/   # error slices + 60 random dev errors
python gru_model.py data/lsapp.tsv data/examples.parquet results/  # Method 4: GRU over recent opens (appends to results/)
python calibrate.py results/                                   # global vs per-user vs rolling quit threshold
python plot_curves.py results/ latex/curves_final.pdf          # Figure 1a, now with the GRU
python compare_errors.py data/examples.parquet results/        # LR vs GRU vs trees on the error slices
```

Tsinghua App Usage dataset (download the .rar files from https://fi.ee.tsinghua.edu.cn/appusage/
and extract them into `tsinghua/`):

```bash
python convert_tsinghua.py tsinghua/App_usage_trace.txt tsinghua/App2Category.txt \
    tsinghua/Categorys.txt data/tsinghua_opens.tsv                        # traffic -> app opens
python build_dataset.py data/tsinghua_opens.tsv data/tsinghua_examples.parquet 5
python -c "import pandas as pd, numpy as np; d=pd.read_parquet('data/tsinghua_examples.parquet'); \
u=np.random.default_rng(0).choice(sorted(d.user.unique()),200,replace=False); \
d[d.user.isin(u)].reset_index(drop=True).to_parquet('data/tsinghua_examples_200u.parquet')"
python run_models.py data/tsinghua_examples_200u.parquet results_tsinghua/   # ~15 min
```

The reports are in `latex/`: `final.tex` (final report draft; figures `curves_final.pdf`,
`curves_tsinghua.pdf`, `curves_mac_final.pdf`) and `main.tex` (midterm, compiled `main.pdf`).
Both need the course's `icml2021.sty`, which is not in the repo (compile on Overleaf).

Outputs in `results/`: `metrics.csv` (main table), `hparams.csv` (dev tuning),
`dataset_stats.csv`, `cross_user.json`, `latency.csv`, `curves.pdf` (figure), `dev_error_sample.csv`.

## Our Mac data (training-sets/)

Sanitized macOS Screen Time sessions and power-log energy for both of our Macs
(see `training-sets/*/README.md`). macOS only keeps ~4 weeks of Screen Time and ~7-10 days of
power log, so re-run the extractor every week or so; it merges new rows into the CSVs:

```bash
python3 extract_mac.py training-sets/mac-sanitized          # on Pranet's Mac (stock python3 is enough)
python3 extract_mac.py training-sets/mac-sanitized-rex      # on Rex's Mac
```

To reproduce the Mac results, the energy evaluation and the calibration:

```bash
python convert_mac.py data/mac_opens.tsv training-sets/mac-sanitized training-sets/mac-sanitized-rex
python build_dataset.py data/mac_opens.tsv data/mac_examples.parquet 7
python run_models.py data/mac_examples.parquet results_mac/        # ~30 s; also own/other/pooled per Mac
python gru_model.py data/mac_opens.tsv data/mac_examples.parquet results_mac/   # ~20 s on Apple GPU
python energy_eval.py results_mac/scores.parquet results_mac \
    training-sets/mac-sanitized training-sets/mac-sanitized-rex     # energy saved vs regret
python calibrate.py results_mac/                                   # threshold policies, with energy
python battery_check.py training-sets/mac-sanitized results_mac/   # power-log energy vs battery drain
mkdir -p results_mac/battery_rex && \
python battery_check.py training-sets/mac-sanitized-rex results_mac/battery_rex/   # same check on Mac 2
python policy_eval.py results_mac/ training-sets/mac-sanitized training-sets/mac-sanitized-rex  # energy floor
python plot_curves.py results_mac/ latex/curves_mac_final.pdf    # Figure 2 (Mac curves)
python error_sample_mac.py data/mac_examples.parquet results_mac/  # final-model error analysis (40 dev errors)
```

Outputs in `results_mac/`: `metrics.csv`, `hparams.csv`, `latency.csv`, `dataset_stats.csv`,
`cross_user.json` (own/other/pooled PR-AUC per Mac), `energy.csv`, `energy_per_user.csv`,
`energy_coverage.csv`, `calibration.csv`, `calibration_per_user.csv`, `battery_check.csv`,
`battery_summary.csv`, `policy_eval.csv`, `curves.pdf` (Mac figure).
`battery_check.py` needs `battery.csv`, which only a laptop's extractor run produces.

`features.py` holds the feature code shared by `build_dataset.py`, `run_models.py` and the advisor.

## The advisor (the actual product)

`quit_advisor.py` runs the engineered logistic regression on your Mac every 10 minutes and
recommends quitting (or, with `--quit`, gracefully quits) running apps that are unlikely to be
used in the next 30 minutes and drew at least 0.02 W on average over the last 24 hours (from the
power log; `policy_eval.py` shows why a short look-back is worse). It never touches the frontmost app, apps
playing audio/video, downloading or in a call (power assertions), apps launched < 30 min ago,
or anything in `~/Library/Application Support/LearningWhenToQuit/allowlist.txt`. Its quit
threshold re-fits itself every decision from its own logged predictions (target: 5% of quit
apps reopened within 30 min).

```bash
pip install pandas numpy scipy scikit-learn pyobjc-framework-Cocoa
python quit_advisor.py train --extra training-sets/mac-sanitized-rex   # your Screen Time (+ partner data)
python quit_advisor.py once                                            # one decision, printed
python quit_advisor.py install                                         # run every 10 min from login, with notifications
python quit_advisor.py uninstall
```
`run` (which `install` starts through a per-user LaunchAgent) retrains the model weekly. Logs go to
`~/Library/Logs/LearningWhenToQuit.log`.

## Collecting our own macOS data (optional; not used by the results above)

```bash
pip3 install pyobjc-framework-Cocoa
nohup python3 mac_logger.py ~/app_logs > ~/app_logs/logger.out 2>&1 &
```
Writes `switches.csv` (every frontmost-app change) and `snapshots.csv` (per-app CPU,
Energy Impact, battery, audio every 60 s). Stop with `pkill -f mac_logger.py`.
