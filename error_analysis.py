"""Sample dev-set errors of the engineered logistic regression for manual analysis,
and print aggregate error rates by a few slices.

Usage: python error_analysis.py results/dev_preds.parquet results/
"""
import sys
import numpy as np
import pandas as pd

src, outdir = sys.argv[1], sys.argv[2]
d = pd.read_parquet(src)
d["pred"] = (d.lr_score >= d.lr_thresh).astype(int)
d["err"] = np.where((d.pred == 1) & (d.y == 0), "FP (kept, not reused)",
           np.where((d.pred == 0) & (d.y == 1), "FN (would quit, reused)", "correct"))
d["idle"] = pd.cut(d.rec_min, [0, 5, 30, 120, 360, 1440], labels=["<5m", "5-30m", "30m-2h", "2-6h", "6-24h"])

cols = ["user", "app_name", "last_app_name", "rec_min", "c1h", "c24h", "c7d", "hour",
        "hour_share", "trans_share", "lr_prob", "y", "err"]
errs = d[d.err != "correct"]
sample = errs.sample(60, random_state=467)[cols].round(3)
sample.to_csv(f"{outdir}/dev_error_sample.csv", index=False)

print("error mix:", d.err.value_counts(normalize=True).round(3).to_dict())
print("\nerror rate and positive rate by time since last use:")
print(d.groupby("idle", observed=True).agg(n=("y", "size"), pos_rate=("y", "mean"),
      fn=("err", lambda e: (e.str.startswith("FN")).mean()), fp=("err", lambda e: (e.str.startswith("FP")).mean())).round(3))
print("\nFN share among positives, by app (top 12 apps by positives):")
pos = d[d.y == 1]
g = pos.groupby("app_name").agg(n_pos=("y", "size"), missed=("pred", lambda p: 1 - p.mean()))
print(g.sort_values("n_pos", ascending=False).head(12).round(3))
print("\nmissed reuse when the app had NO opens in the past 7 days at that hour (hour_share==0):",
      round(1 - pos[pos.hour_share == 0].pred.mean(), 3), "n=", (pos.hour_share == 0).sum())
print("missed reuse when hour_share>0:", round(1 - pos[pos.hour_share > 0].pred.mean(), 3))
print("\nFP rate for is_last==1 negatives:", round(d[(d.y == 0) & (d.is_last == 1)].pred.mean(), 3),
      " vs is_last==0:", round(d[(d.y == 0) & (d.is_last == 0)].pred.mean(), 3))
print("\nper-user PR-AUC spread (dev):")
from sklearn.metrics import average_precision_score
pu = d.groupby("user").filter(lambda u: u.y.nunique() == 2).groupby("user").apply(
    lambda u: average_precision_score(u.y, u.lr_score), include_groups=False)
print(pu.describe().round(3))
print("\nSample of errors:\n", sample.head(25).to_string())
