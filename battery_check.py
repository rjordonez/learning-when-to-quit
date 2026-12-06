"""Check the power log's per-app energy against measured battery drain (proposal, challenge 4).

While the Mac runs on battery, the battery's discharge energy is voltage x current x time
(battery.csv, ~1 sample/min). We cut on-battery time into BIN-minute bins that are entirely
unplugged and compare, per bin, the summed app energy from app_energy.csv with the battery energy:
  * Pearson / Spearman correlation: does the app energy we evaluate with track real drain?
  * least-squares fit  battery_J = base_W * seconds + k * app_energy  (base = display, OS, ...):
    k converts power-log energy units to joules of battery, so the "idle-app energy saved" from
    energy_eval.py can be stated as a share of the battery actually drained.

Usage: python battery_check.py training-sets/mac-sanitized results_mac/
Writes results_mac/battery_check.csv (per bin) and prints the fit; if results_mac/scores_energy.parquet
exists, also the idle-app energy saved by the engineered LR as a share of total battery drain.
"""
import os, sys
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr

folder, outdir = sys.argv[1], sys.argv[2]
BIN = 30 * 60   # seconds
b = pd.read_csv(f"{folder}/battery.csv").sort_values("unix_ts")
e = pd.read_csv(f"{folder}/app_energy.csv")

b["bin"] = b.unix_ts // BIN
b["watts"] = -b.voltage_mv * b.instant_amperage_ma / 1e6          # > 0 while discharging
g = b.groupby("bin").agg(n=("watts", "size"), plugged=("external_connected", "max"),
                         watts=("watts", "mean"), level_start=("level", "first"), level_end=("level", "last"))
g = g[(g.plugged == 0) & (g.n >= 0.8 * BIN / 60)]                  # fully unplugged, few missing samples
g["battery_J"] = g.watts * BIN
e["bin"] = e.unix_ts // BIN
g = g.join(e.groupby("bin").energy.sum().rename("app_energy"), how="inner")
g = g[g.app_energy > 0]
g.to_csv(f"{outdir}/battery_check.csv")

r, pr = pearsonr(g.app_energy, g.battery_J)
rho, _ = spearmanr(g.app_energy, g.battery_J)
X = np.column_stack([np.full(len(g), BIN), g.app_energy])
(base_w, k), *_ = np.linalg.lstsq(X, g.battery_J.values, rcond=None)
app_share = (k * g.app_energy).sum() / g.battery_J.sum()
print(f"{len(g)} fully on-battery {BIN // 60}-min bins, mean draw {g.watts.mean():.2f} W "
      f"(charge {g.level_start.max():.0f}% -> {g.level_end.min():.0f}% over the period)")
print(f"correlation app energy vs battery energy: Pearson r = {r:.3f} (p = {pr:.1e}), Spearman = {rho:.3f}")
print(f"fit: battery = {base_w:.2f} W baseline + {k:.3e} J per power-log energy unit "
      f"(= {k * 1e9:.3f} nJ per unit); apps account for {app_share:.0%} of battery drain")
summary = dict(bins=len(g), mean_watts=g.watts.mean(), pearson_r=r, spearman=rho, base_watts=base_w,
               joules_per_unit=k, app_share_of_drain=app_share)

sc_path = f"{outdir}/scores_energy.parquet"
if os.path.exists(sc_path):
    # translate the engineered LR's saving into battery terms for user 0 (this folder's Mac)
    sc = pd.read_parquet(sc_path)
    te = sc[(sc.split == "test") & (sc.user == 0) & sc.energy.notna()]
    dv = sc[sc.split == "dev"]
    col = "s_Logistic regression (engineered, L2)"
    order = np.argsort(dv[col].values); ys = dv.y.values[order]
    ok = np.where(np.cumsum(ys) / np.arange(1, len(ys) + 1) <= 0.05)[0]
    tau = dv[col].values[order][ok.max()]
    q = (te[col].values <= tau) & (te.y.values == 0)
    saved_J = k * te.energy.values[q].sum()
    # decisions are 10 min apart and each example's energy covers the next 10 min, so the summed
    # energy of all open apps over the test examples covers the active test minutes once per app
    minutes = te.t.nunique() * 10
    summary.update(test_active_hours=minutes / 60, saved_watts=saved_J / (minutes * 60),
                   saved_share_of_drain=saved_J / (minutes * 60) / g.watts.mean())
    print(f"engineered LR at the dev 5% tau on this Mac's test period: saves {saved_J / (minutes * 60):.3f} W "
          f"on average over {minutes / 60:.0f} active hours = {summary['saved_share_of_drain']:.1%} of the "
          f"mean on-battery draw")
pd.Series(summary).to_csv(f"{outdir}/battery_summary.csv")
