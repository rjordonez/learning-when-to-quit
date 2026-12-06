"""Build (app, decision-time) examples from LSApp for the "will this app be reused
within H minutes?" task described in our proposal.

Phone adaptation of the macOS setup:
  * There is no list of "running apps" on Android logs, so the candidate set at time t
    is every app the user opened in the previous 24 hours (apps still in the recents list).
  * Decision times are every STEP minutes, but only while the user is active
    (at least one app opened in the previous 60 minutes), to skip sleep/off periods.
  * Label: 1 if the app is opened in (t, t+H], else 0.
All features use only events at or before t (no future leakage).

Usage: python build_dataset.py data/lsapp.tsv data/examples.parquet
"""
import sys
import numpy as np
import pandas as pd
from features import H, collapse_opens, user_examples

STEP = 10       # minutes between decision times
ACTIVE_WIN = 60      # user counts as active if any open in the last 60 min
# users need at least this much data for a chronological split
# (optional 3rd argument; we use 5 for Tsinghua, which only spans one week)
MIN_DAYS = float(sys.argv[3]) if len(sys.argv) > 3 else 7
MIN_OPENS = 200
SPLIT = (0.70, 0.85)  # train < 70% of the user's time span <= dev < 85% <= test

src, dst = sys.argv[1], sys.argv[2]
df = collapse_opens(pd.read_csv(src, sep="\t"))

apps = sorted(df.app_name.unique())
app_id = {a: i for i, a in enumerate(apps)}
df["a"] = df.app_name.map(app_id)
NA = len(apps)

rows = []
for uid, u in df.groupby("user_id"):
    t_all = u.t.values
    a_all = u.a.values
    span = t_all[-1] - t_all[0]
    if span < MIN_DAYS * 1440 or len(t_all) < MIN_OPENS:
        continue
    t0 = t_all[0]
    # decision times; skip the first day so history features are meaningful
    T = np.arange(t0 + 1440, t_all[-1] - H, STEP)
    # keep only active times
    idx_any = np.searchsorted(t_all, T, side="right")
    last_any = t_all[idx_any - 1]
    T = T[(T - last_any) <= ACTIVE_WIN]
    if len(T) == 0:
        continue
    frac = (T - t0) / span
    split = np.where(frac < SPLIT[0], "train", np.where(frac < SPLIT[1], "dev", "test"))
    ex = user_examples(t_all, a_all, T, NA)
    ex.insert(0, "user", uid)
    ex.insert(4, "split", split[ex.j.values])  # after user, j, t, app
    rows.append(ex.drop(columns="j"))

out = pd.concat(rows, ignore_index=True)
out["app_name"] = out.app.map(dict(enumerate(apps)))
out["last_app_name"] = out.last_app.map(dict(enumerate(apps)))
out.to_parquet(dst)
print(out.shape)
print(out.groupby("split").agg(n=("y", "size"), pos=("y", "mean"), users=("user", "nunique")))
