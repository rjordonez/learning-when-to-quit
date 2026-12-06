"""Per-user calibration of the quit threshold tau (planned improvement (c) in the midterm).

A single tau chosen on the pooled dev set aims for 5% regret on average, but realized regret
varies by user and drifts over time (on our Macs every method overshot 5% on the Nov-Dec test
period). We compare three ways to set tau for each model's scores:

  global   one tau for everyone, chosen on pooled dev (what run_models.py reports)
  per-user each user's own dev tau (needs >= MIN_DEV quit candidates; otherwise global)
  rolling  recompute each user's tau every 6 hours from that user's own outcomes in the last
           7 days. After 30 minutes the deployed advisor (quit_advisor.py) knows, for every app that
           was open, whether it came back, so it can keep re-fitting tau on recent behaviour.
           Falls back to the dev tau until the user has MIN_DEV resolved examples in the window.
           (We first tried a per-quit stochastic update, tau -= eta * (reopened - 0.05); outcomes
           arrive in correlated bursts, so it either barely moved or collapsed the quit rate.)

Reports per policy: test regret, idle apps closed, the share of users whose own regret is
above 10%, and (Mac data, after energy_eval.py) the share of idle-app energy saved.

Usage: python calibrate.py results/            (LSApp)
       python calibrate.py results_mac/        (uses scores_energy.parquet if present)
Writes <dir>/calibration.csv and <dir>/calibration_per_user.csv.
"""
import os, sys
import numpy as np
import pandas as pd

outdir = sys.argv[1]
TARGET, H, MIN_DEV = 0.05, 30, 50
METHODS = ["Recency rule (quit if idle > T)", "Logistic regression (engineered, L2)", "GRU + features"]

path = f"{outdir}/scores_energy.parquet"
sc = pd.read_parquet(path if os.path.exists(path) else f"{outdir}/scores.parquet")
has_energy = "energy" in sc
dv = sc[sc.split == "dev"].reset_index(drop=True)
te = sc[sc.split == "test"].reset_index(drop=True)


def regret_threshold(y, s, target=TARGET):
    order = np.argsort(s); ys = y[order]
    regret = np.cumsum(ys) / np.arange(1, len(ys) + 1)
    ok = np.where(regret <= target)[0]
    return s[order][ok.max()] if len(ok) else -np.inf


def per_user_tau(d, col, tau_global):
    taus = {}
    for u, g in d.groupby("user"):
        taus[u] = regret_threshold(g.y.values, g[col].values) if len(g) >= MIN_DEV else tau_global
        if not np.isfinite(taus[u]):
            taus[u] = tau_global
    return taus


def rolling(d, hist, col, tau_fallback, window=7 * 1440, every=360):
    """Quit decisions on d with tau_u re-fit every `every` minutes on the user's resolved
    examples (label known, i.e. t + H <= now) from hist + d in the last `window` minutes."""
    q = np.zeros(len(d), dtype=bool)
    pool = pd.concat([hist, d])[["user", "t", "y", col]]
    for u, g in d.groupby("user"):
        pu = pool[pool.user == u].sort_values("t")
        pt, py, ps = pu.t.values, pu.y.values, pu[col].values
        tg, sg = g.t.values, g[col].values
        for b0 in np.arange(np.floor(tg.min() / every) * every, tg.max() + every, every):
            m = (tg >= b0) & (tg < b0 + every)
            if not m.any():
                continue
            w = (pt + H <= b0) & (pt > b0 - window)
            tau = regret_threshold(py[w], ps[w]) if w.sum() >= MIN_DEV else tau_fallback.get(u, np.inf)
            if not np.isfinite(tau):
                tau = tau_fallback.get(u, np.inf)
            q[g.index[m]] = sg[m] <= tau
    return q


def summarize(d, q):
    y = d.y.values
    per_user = []
    for u, g in d.assign(q=q).groupby("user"):
        if g.q.sum():
            per_user.append(g.y.values[g.q.values].mean())
    out = dict(test_regret=y[q].mean() if q.any() else 0.0,
               idle_apps_closed=(q & (y == 0)).sum() / max((y == 0).sum(), 1),
               users_regret_over_10pct=np.mean(np.array(per_user) > 0.10) if per_user else 0.0,
               n_users=len(per_user))
    if has_energy:
        m = d.energy.notna().values
        idle = m & (y == 0)
        out["idle_energy_saved"] = d.energy.values[q & idle].sum() / d.energy.values[idle].sum()
    return out


rows, user_rows = [], []
for col_name in METHODS:
    col = "s_" + col_name
    if col not in sc:
        print("skipping (not in scores):", col_name)
        continue
    tau_g = regret_threshold(dv.y.values, dv[col].values)
    taus = per_user_tau(dv, col, tau_g)
    policies = {
        "global tau (dev)": te[col].values <= tau_g,
        "per-user tau (dev)": te[col].values <= te.user.map(taus).fillna(tau_g).values,
        "rolling per-user tau (7 days)": rolling(te, dv, col, taus),
    }
    for pol, q in policies.items():
        rows.append(dict(method=col_name, policy=pol, **summarize(te, q)))
        print(rows[-1], flush=True)
        for u, g in te.assign(q=q).groupby("user"):
            user_rows.append(dict(method=col_name, policy=pol, user=u, quits=int(g.q.sum()),
                                  regret=g.y.values[g.q.values].mean() if g.q.any() else np.nan))

res = pd.DataFrame(rows)
res.to_csv(f"{outdir}/calibration.csv", index=False)
pd.DataFrame(user_rows).to_csv(f"{outdir}/calibration_per_user.csv", index=False)
print(res.round(3).to_string())
