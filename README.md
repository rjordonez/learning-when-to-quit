# Learning When to Quit: midterm code

Data: LSApp (Aliannejadi et al., 2021), https://github.com/aliannejadi/LSApp

## Reproduce all results

```bash
pip install pandas numpy scipy scikit-learn matplotlib pyarrow
git clone https://github.com/aliannejadi/LSApp.git
mkdir -p data && tar xzf LSApp/lsapp.tsv.gz -C data          # -> data/lsapp.tsv
python build_dataset.py data/lsapp.tsv data/examples.parquet  # (app, time) examples + splits, ~15 s
python run_models.py data/examples.parquet results/           # all models, tables, figure, latency, ~4 min
python error_analysis.py results/dev_preds.parquet results/   # error slices + 60 random dev errors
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

The report itself is in `latex/` (main.tex, main.bib, curves*.pdf; compiled main.pdf).

Outputs in `results/`: `metrics.csv` (main table), `hparams.csv` (dev tuning),
`dataset_stats.csv`, `cross_user.json`, `latency.csv`, `curves.pdf` (figure), `dev_error_sample.csv`.

## Our Mac data (training-sets/)

Sanitized macOS Screen Time sessions and power-log energy for both of our Macs
(see `training-sets/*/README.md`). To reproduce the Mac results and the energy evaluation:

```bash
python convert_mac.py data/mac_opens.tsv training-sets/mac-sanitized training-sets/mac-sanitized-rex
python build_dataset.py data/mac_opens.tsv data/mac_examples.parquet 7
python run_models.py data/mac_examples.parquet results_mac/        # ~30 s; also own/other/pooled per Mac
python energy_eval.py results_mac/scores.parquet results_mac \
    training-sets/mac-sanitized training-sets/mac-sanitized-rex     # energy saved vs regret
```

Outputs in `results_mac/`: `metrics.csv`, `hparams.csv`, `dataset_stats.csv`,
`cross_user.json` (own/other/pooled PR-AUC per Mac), `energy.csv`, `energy_per_user.csv`,
`energy_coverage.csv`, `curves.pdf` (Figure 2).

## Collecting our own macOS data

```bash
pip3 install pyobjc-framework-Cocoa
nohup python3 mac_logger.py ~/app_logs > ~/app_logs/logger.out 2>&1 &
```
Writes `switches.csv` (every frontmost-app change) and `snapshots.csv` (per-app CPU,
Energy Impact, battery, audio every 60 s). Stop with `pkill -f mac_logger.py`.
