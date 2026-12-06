"""Energy-vs-regret evaluation on our own Mac data (the headline metric from the proposal).

For each test example (user, decision time t, open app a) we look up the energy macOS powerlog
attributes to app a in (t, t+10 min], i.e. until the next decision point. A policy that quits a
when its score is below tau saves that energy. We count savings only for apps that are NOT
reopened within 30 min (conservative: an app that is reopened is relaunched and costs energy again).
tau is chosen on dev so that 5% of quits are reopened within 30 minutes (regret), as in run_models.py.
Test examples with no powerlog coverage for that user are dropped.

Usage: python energy_eval.py results_mac/scores.parquet results_mac \
           training-sets/mac-sanitized training-sets/mac-sanitized-rex
(folder order must match convert_mac.py, i.e. user 0, 1, ...)
"""
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import precision_recall_curve

scores_path, outdir, folders = sys.argv[1], sys.argv[2], sys.argv[3:]
WIN = 10  # minutes until the next decision time

sc = pd.read_parquet(scores_path)
methods = [c[2:] for c in sc.columns if c.startswith("s_")]

# per-user powerlog energy, timestamps in local minutes (same clock as the examples)
energy = {}
for uid, f in enumerate(folders):
    e = pd.read_csv(f"{f}/app_energy.csv")
    loc = (pd.to_datetime(e.unix_ts, unit="s", utc=True).dt.tz_convert("America/Los_Angeles")
           .dt.tz_localize(None))
    e["t"] = (loc - pd.Timestamp("1970-01-01")).dt.total_seconds() / 60.0
    energy[uid] = e.groupby(["bundle_id", "t"]).energy.sum().reset_index()

def window_energy(d):
    out = np.full(len(d), np.nan)
    for uid, g in d.groupby("user"):
        e = energy[uid]
        times = np.sort(e.t.unique())
        covered = (np.searchsorted(times, g.t.values + WIN, side="right")
                   - np.searchsorted(times, g.t.values, side="right")) > 0
        val = np.zeros(len(g))
        for app, ga in g.groupby("app_name"):
            ea = e[e.bundle_id == app]
            if len(ea):
                cs = np.concatenate([[0], np.cumsum(ea.energy.values)])
                tt = ea.t.values
                pos = g.index.get_indexer(ga.index)
                val[pos] = cs[np.searchsorted(tt, ga.t.values + WIN, side="right")] - \
                           cs[np.searchsorted(tt, ga.t.values, side="right")]
        val[~covered] = np.nan
        out[d.index.get_indexer(g.index)] = val
    return out

sc = sc.reset_index(drop=True)
sc["energy"] = window_energy(sc)
sc.to_parquet(f"{outdir}/scores_energy.parquet")  # per-example energy, used by calibrate.py
dv = sc[sc.split == "dev"].reset_index(drop=True)
te = sc[(sc.split == "test") & sc.energy.notna()].reset_index(drop=True)

def regret_threshold(y, s, target=0.05):
    order = np.argsort(s); ys = y[order]
    regret = np.cumsum(ys) / np.arange(1, len(ys) + 1)
    ok = np.where(regret <= target)[0]
    return s[order][ok.max()] if len(ok) else -np.inf

def saved_at_regret(y, s, e, target=0.05):
    """Share of idle-app energy saved by the largest quit set (lowest scores first) whose
    realized regret is <= target. Uses test labels: for comparing curves, not for setting tau."""
    order = np.argsort(s); ys, es = y[order], e[order]
    regret = np.cumsum(ys) / np.arange(1, len(ys) + 1)
    ok = np.where(regret <= target)[0]
    return (np.cumsum(es * (ys == 0))[ok.max()] / es[ys == 0].sum()) if len(ok) else 0.0

rows = []
tot_idle = te.energy[te.y == 0].sum()
for m in methods:
    tau = regret_threshold(dv.y.values, dv["s_" + m].values)
    q = te["s_" + m].values <= tau
    rows.append(dict(method=m,
                     test_regret=te.y.values[q].mean() if q.any() else 0.0,
                     idle_apps_closed=(q & (te.y.values == 0)).sum() / (te.y.values == 0).sum(),
                     idle_energy_saved=te.energy.values[q & (te.y.values == 0)].sum() / tot_idle,
                     # matched comparison: read each method's test curve at 5 / 7.5 / 10% realized regret
                     **{f"saved_at_test_regret_{r:g}": saved_at_regret(te.y.values, te["s_" + m].values,
                                                                     te.energy.values, r) for r in (0.05, 0.075, 0.10)}))
res = pd.DataFrame(rows)
res.to_csv(f"{outdir}/energy.csv", index=False)

# per-user split of the best learned model
best = "Logistic regression (engineered, L2)"
tau = regret_threshold(dv.y.values, dv["s_" + best].values)
per_user = []
for u, g in te.groupby("user"):
    q = g["s_" + best].values <= tau; y = g.y.values
    per_user.append(dict(user=u, examples=len(g), regret=y[q].mean() if q.any() else 0.0,
                         idle_energy_saved=g.energy.values[q & (y == 0)].sum() / g.energy[y == 0].sum()))
pd.DataFrame(per_user).to_csv(f"{outdir}/energy_per_user.csv", index=False)

stats = dict(test_examples_with_energy=len(te), test_examples_total=int((sc.split == "test").sum()),
             share_of_energy_in_idle_apps=float(tot_idle / te.energy.sum()))
pd.Series(stats).to_csv(f"{outdir}/energy_coverage.csv")
print(res.round(3).to_string()); print(pd.DataFrame(per_user).round(3)); print(stats)

# figure: PR curve and energy-vs-regret curve on the Mac test set
short = {"Recency rule (quit if idle > T)": "Recency rule", "Most-frequently-used (24h)": "MFU",
         "Logistic regression (3 features)": "LR (3 feat.)", "Naive Bayes (bucketed features)": "Naive Bayes",
         "Logistic regression (engineered, L2)": "LR (engineered)", "Gradient-boosted trees": "Boosted trees", "GRU + features": "GRU + features"}
fig, ax = plt.subplots(1, 2, figsize=(9, 3.6))
yt = te.y.values
for m, lab in short.items():
    if "s_" + m not in te:
        continue
    s = te["s_" + m].values
    p, r, _ = precision_recall_curve(yt, s)
    ax[0].plot(r, p, label=lab, lw=1.4)
    order = np.argsort(s); ys = yt[order]; es = te.energy.values[order]
    regret = np.cumsum(ys) / np.arange(1, len(ys) + 1)
    saved = np.cumsum(es * (ys == 0)) / tot_idle
    start = 50
    ax[1].plot(regret[start:], saved[start:], label=lab, lw=1.4)
ax[0].set_xlabel("Recall (reused apps)"); ax[0].set_ylabel("Precision"); ax[0].set_title("Precision-recall (test)")
ax[1].set_xlim(0, 0.25); ax[1].axvline(0.05, color="gray", ls=":", lw=1)
ax[1].set_xlabel("Regret rate (quit apps reopened within 30 min)")
ax[1].set_ylabel("Fraction of idle-app energy saved"); ax[1].set_title("Energy vs. regret (test)")
ax[0].legend(fontsize=7)
plt.tight_layout(); plt.savefig(f"{outdir}/curves.pdf"); plt.savefig(f"{outdir}/curves.png", dpi=160)
