"""Final-report error analysis: sample dev-set errors of the final model (engineered LR) on our Macs.

Uses the best-F1 dev threshold, writes 40 random errors for manual reading and prints which apps
the errors fall in.

Usage: python error_sample_mac.py data/mac_examples.parquet results_mac/
"""
import sys
import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve

examples, outdir = sys.argv[1], sys.argv[2]
COL = "s_Logistic regression (engineered, L2)"

sc = pd.read_parquet(f"{outdir}/scores.parquet")
d = pd.read_parquet(examples).merge(sc[["user", "t", "app", COL]], on=["user", "t", "app"])
d = d[d.split == "dev"].copy()

p, r, th = precision_recall_curve(d.y, d[COL])
f1 = 2 * p * r / (p + r + 1e-9)
thr = th[np.argmax(f1[:-1])]
d["pred"] = (d[COL] >= thr).astype(int)
d["err"] = np.where((d.pred == 1) & (d.y == 0), "FP", np.where((d.pred == 0) & (d.y == 1), "FN", "ok"))
print(f"best-F1 dev threshold {thr:.3f}:", d.err.value_counts().to_dict(), f"({len(d)} dev examples)")

errs = d[d.err != "ok"]
sample = errs.sample(40, random_state=467).copy()
sample["when"] = pd.to_datetime(sample.t, unit="m").dt.strftime("%a %H:%M")   # t is local minutes
cols = ["user", "app_name", "last_app_name", "rec_min", "c1h", "c24h", "c7d", "when", "hour_share",
        "is_last", COL, "y", "err"]
sample[cols].round(3).to_csv(f"{outdir}/dev_error_sample_final.csv", index=False)

print("\nerrors by type and app (top 12):")
print(errs.groupby(["err", "app_name"]).size().sort_values(ascending=False).head(12))
fp = errs[errs.err == "FP"]
top4 = fp.app_name.value_counts().head(4)
print(f"\ntop 4 apps hold {top4.sum() / len(fp):.0%} of false positives: {list(top4.index)}")
