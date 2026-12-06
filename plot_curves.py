"""Redraw the test-set curves (precision-recall, idle apps closed vs regret) for every method in
<dir>/scores.parquet, including the GRU that gru_model.py adds after run_models.py made curves.pdf.

Usage: python plot_curves.py results/ latex/curves_final.pdf
"""
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import precision_recall_curve

outdir, dst = sys.argv[1], sys.argv[2]
sc = pd.read_parquet(f"{outdir}/scores.parquet")
te = sc[sc.split == "test"]
short = {"Recency rule (quit if idle > T)": "Recency rule", "Most-frequently-used (24h)": "MFU",
         "Logistic regression (3 features)": "LR (3 feat.)", "Naive Bayes (bucketed features)": "Naive Bayes",
         "Logistic regression (engineered, L2)": "LR (engineered)", "Gradient-boosted trees": "Boosted trees",
         "GRU + features": "GRU + features"}
yt = te.y.values
fig, ax = plt.subplots(1, 2, figsize=(9, 3.6))
for m, lab in short.items():
    if "s_" + m not in te:
        continue
    s = te["s_" + m].values
    p, r, _ = precision_recall_curve(yt, s)
    ax[0].plot(r, p, label=lab, lw=1.4)
    order = np.argsort(s); ys = yt[order]
    regret = np.cumsum(ys) / np.arange(1, len(ys) + 1)
    idle = np.cumsum(1 - ys) / (1 - yt).sum()
    start = min(2000, len(ys) // 20)  # skip the first quits, where the regret rate is too noisy to read
    ax[1].plot(regret[start:], idle[start:], label=lab, lw=1.4)
ax[0].set_xlabel("Recall (reused apps)"); ax[0].set_ylabel("Precision"); ax[0].set_title("Precision-recall (test)")
ax[1].set_xlim(0, 0.2); ax[1].axvline(0.05, color="gray", ls=":", lw=1)
ax[1].set_xlabel("Regret rate (quit apps reopened within 30 min)")
ax[1].set_ylabel("Fraction of idle apps closed"); ax[1].set_title("Quit policy trade-off (test)")
ax[0].legend(fontsize=7)
plt.tight_layout(); plt.savefig(dst)
print("wrote", dst)
