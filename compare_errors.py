"""Do the GRU's errors differ from the engineered LR's on the midterm's error slices?

Each model is thresholded at its own best-F1 dev threshold (as in error_analysis.py) and we compare
dev error rates on the three slices from the midterm discussion:
  (1) false positives on apps that were just used (idle < 5 min; most recently opened app)
  (2) missed reuses of externally triggered apps (mail, contacts, phone/calls, messaging)
  (3) missed reuses at an hour when the app had never been used (hour_share == 0)

Usage: python compare_errors.py data/examples.parquet results/
Writes results/error_slices.csv
"""
import sys
import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve

ex_path, outdir = sys.argv[1], sys.argv[2]
df = pd.read_parquet(ex_path)
dv = df[df.split == "dev"].reset_index(drop=True)
sc = pd.read_parquet(f"{outdir}/scores.parquet")
sd = sc[sc.split == "dev"].reset_index(drop=True)
assert (sd.t.values == dv.t.values).all() and (sd.app.values == dv.app.values).all()

EXTERNAL = r"mail|contacts|phone|call|dialer|messag|whatsapp|messenger|sms"
METHODS = {"LR (engineered)": "s_Logistic regression (engineered, L2)", "GRU + features": "s_GRU + features",
           "Boosted trees": "s_Gradient-boosted trees"}


def best_f1_threshold(y, s):
    p, r, th = precision_recall_curve(y, s)
    f = 2 * p * r / np.maximum(p + r, 1e-12)
    return th[np.nanargmax(f[:-1])]


y = dv.y.values
neg, pos = y == 0, y == 1
ext = dv.app_name.str.lower().str.contains(EXTERNAL).values
slices = {
    "FP rate, negatives idle < 5 min": (neg & (dv.rec_min.values < 5), "fp"),
    "FP rate, negatives that are the last-opened app": (neg & (dv.is_last.values == 1), "fp"),
    "FP rate, all other negatives": (neg & (dv.rec_min.values >= 5) & (dv.is_last.values == 0), "fp"),
    "miss rate, externally triggered apps": (pos & ext, "fn"),
    "miss rate, app never used at this hour": (pos & (dv.hour_share.values == 0), "fn"),
    "miss rate, all other reuses": (pos & ~ext & (dv.hour_share.values > 0), "fn"),
}
rows = []
for name, col in METHODS.items():
    if col not in sd:
        continue
    s = sd[col].values
    pred = s >= best_f1_threshold(y, s)
    for sl, (m, kind) in slices.items():
        rate = pred[m].mean() if kind == "fp" else 1 - pred[m].mean()
        rows.append(dict(model=name, slice=sl, n=int(m.sum()), rate=rate))
res = pd.DataFrame(rows).pivot(index="slice", columns="model", values="rate")
res.insert(0, "n", pd.DataFrame(rows).groupby("slice").n.first())
res = res.loc[list(slices)]
res.to_csv(f"{outdir}/error_slices.csv")
print(res.round(3).to_string())
print("external apps matched:", sorted(dv.app_name[ext].unique())[:20])
