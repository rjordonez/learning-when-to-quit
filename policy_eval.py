"""Replay the full decision policy the advisor runs (proposal, "Decision policy"):

    quit a at t  iff  score(a, t) <= tau   and   a's average power over the past LOOKBACK min >= e_min

on the Mac test set (examples with power-log coverage). tau is the dev 5%-regret threshold of
the score alone; LOOKBACK and e_min are swept. Without an energy floor the policy also quits apps
that cost nothing to keep open, which risks a relaunch for no saving. We report flagged
(app, decision time) pairs and regretted ones per active hour (offline a flagged app stays open,
so the same app can be flagged at several decisions), realized regret, and the share of idle-app
energy (next 10 min) saved. Power-log energy is converted to watts with battery_check.py's fit
on Mac 1, an assumption for Mac 2.

Usage: python policy_eval.py results_mac/ training-sets/mac-sanitized training-sets/mac-sanitized-rex
Writes results_mac/policy_eval.csv
"""
import sys
import numpy as np
import pandas as pd

outdir, folders = sys.argv[1], sys.argv[2:]
WIN = 10
METHODS = ["Logistic regression (engineered, L2)", "GRU + features", "Recency rule (quit if idle > T)"]
k = pd.read_csv(f"{outdir}/battery_summary.csv", index_col=0).squeeze("columns")["joules_per_unit"]

sc = pd.read_parquet(f"{outdir}/scores_energy.parquet")
dv = sc[sc.split == "dev"]
te = sc[(sc.split == "test") & sc.energy.notna()].reset_index(drop=True)

# average power each app drew over the past LOOKBACK minutes, from the same power log and clock
LOOKBACKS = [10, 60, 1440]
past = {lb: np.zeros(len(te)) for lb in LOOKBACKS}
for uid, f in enumerate(folders):
    e = pd.read_csv(f"{f}/app_energy.csv")
    loc = pd.to_datetime(e.unix_ts, unit="s", utc=True).dt.tz_convert("America/Los_Angeles").dt.tz_localize(None)
    e["t"] = (loc - pd.Timestamp("1970-01-01")).dt.total_seconds() / 60.0
    g = te[te.user == uid]
    for app, ga in g.groupby("app_name"):
        ea = e[e.bundle_id == app].sort_values("t")
        if len(ea):
            cs = np.concatenate([[0], np.cumsum(ea.energy.values)])
            for lb in LOOKBACKS:
                past[lb][ga.index] = (cs[np.searchsorted(ea.t.values, ga.t.values, side="right")] -
                                      cs[np.searchsorted(ea.t.values, ga.t.values - lb, side="right")]) * k / (lb * 60)


def regret_threshold(y, s, target=0.05):
    order = np.argsort(s); ys = y[order]
    regret = np.cumsum(ys) / np.arange(1, len(ys) + 1)
    ok = np.where(regret <= target)[0]
    return s[order][ok.max()] if len(ok) else -np.inf


hours = te.groupby("user").t.nunique().sum() * WIN / 60
idle_energy = te.energy[te.y == 0].sum()
rows = []
for m in METHODS:
    tau = regret_threshold(dv.y.values, dv["s_" + m].values)
    settings = [(None, 0.0)] + [(lb, e) for lb in LOOKBACKS for e in (0.005, 0.02, 0.05, 0.1)]
    for lb, e_min in settings:
        q = te["s_" + m].values <= tau
        if lb is not None:
            q &= past[lb] >= e_min
        y = te.y.values
        rows.append(dict(method=m, lookback_min=lb if lb else "-", e_min_watts=e_min,
                         flagged_per_hour=q.sum() / hours,
                         regretted_per_hour=(q & (y == 1)).sum() / hours,
                         regret=y[q].mean() if q.any() else 0.0,
                         idle_energy_saved=te.energy.values[q & (y == 0)].sum() / idle_energy))
res = pd.DataFrame(rows)
res.to_csv(f"{outdir}/policy_eval.csv", index=False)
print(f"{hours:.0f} active test hours with power-log coverage")
print(res.round(3).to_string())
