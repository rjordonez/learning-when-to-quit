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

H = 30          # prediction horizon (minutes)
STEP = 10       # minutes between decision times
CAND_WIN = 24 * 60   # an app is a candidate if used in the last 24h
ACTIVE_WIN = 60      # user counts as active if any open in the last 60 min
# users need at least this much data for a chronological split
# (optional 3rd argument; we use 5 for Tsinghua, which only spans one week)
MIN_DAYS = float(sys.argv[3]) if len(sys.argv) > 3 else 7
MIN_OPENS = 200
SPLIT = (0.70, 0.85)  # train < 70% of the user's time span <= dev < 85% <= test

src, dst = sys.argv[1], sys.argv[2]
df = pd.read_csv(src, sep="\t")
df = df[df.event_type == "Opened"].copy()
df["t"] = (pd.to_datetime(df.timestamp) - pd.Timestamp("1970-01-01")).dt.total_seconds() / 60.0  # minutes
df = df.sort_values(["user_id", "t"])
# collapse rapid re-opens of the same app (< 1 min apart) into one usage event
same = (df.user_id == df.user_id.shift()) & (df.app_name == df.app_name.shift()) & (df.t - df.t.shift() < 1)
df = df[~same]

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
    idx_any = np.searchsorted(t_all, T, side="right")
    last_app = a_all[idx_any - 1]           # most recently opened app (proxy for frontmost)
    mins_since_any = T - t_all[idx_any - 1]
    total_past = idx_any                     # all past opens of this user

    # transition counts last_app -> a, computed causally with a running matrix
    trans_time, trans_from, trans_to = [], [], []
    for i in range(1, len(a_all)):
        if a_all[i] != a_all[i - 1]:
            trans_time.append(t_all[i]); trans_from.append(a_all[i - 1]); trans_to.append(a_all[i])
    trans_time = np.array(trans_time)
    n_trans_before = np.searchsorted(trans_time, T, side="right")
    # snapshot of transition matrix at each decision time (only rows we need)
    M = np.zeros((NA, NA), dtype=np.int32)
    trans_rowsnap = np.zeros((len(T), NA), dtype=np.int32)
    k = 0
    for j in range(len(T)):
        while k < n_trans_before[j]:
            M[trans_from[k], trans_to[k]] += 1
            k += 1
        trans_rowsnap[j] = M[last_app[j]]
    trans_out_total = trans_rowsnap.sum(1)

    hourT = ((T // 60) % 24).astype(int)
    dowT = ((T // 1440 + 3) % 7).astype(int)  # epoch day 0 was a Thursday -> Mon=0
    hour_all = ((t_all // 60) % 24).astype(int)

    frac = (T - t0) / span
    split = np.where(frac < SPLIT[0], "train", np.where(frac < SPLIT[1], "dev", "test"))

    for a in np.unique(a_all):
        ta = t_all[a_all == a]
        ia = np.searchsorted(ta, T, side="right")
        has_past = ia > 0
        last = np.where(has_past, ta[np.maximum(ia - 1, 0)], -np.inf)
        rec = T - last
        cand = has_past & (rec <= CAND_WIN)
        if not cand.any():
            continue
        nxt = np.where(ia < len(ta), ta[np.minimum(ia, len(ta) - 1)], np.inf)
        y = (nxt - T) <= H
        c1h = ia - np.searchsorted(ta, T - 60, side="right")
        c24 = ia - np.searchsorted(ta, T - 1440, side="right")
        c7d = ia - np.searchsorted(ta, T - 7 * 1440, side="right")
        # share of this user's past opens that went to this app
        share = ia / np.maximum(total_past, 1)
        # this app's share of the user's past opens during the same hour of day
        ha = ((ta // 60) % 24).astype(int)
        same_hour_a = np.zeros(len(T)); same_hour_all = np.zeros(len(T))
        for h in range(24):
            m = hourT == h
            if not m.any():
                continue
            th_a = ta[ha == h]; th_all = t_all[hour_all == h]
            same_hour_a[m] = np.searchsorted(th_a, T[m], side="right")
            same_hour_all[m] = np.searchsorted(th_all, T[m], side="right")
        hour_share = same_hour_a / np.maximum(same_hour_all, 1)
        trans_share = trans_rowsnap[:, a] / np.maximum(trans_out_total, 1)
        # days on which the app was used (out of past days)
        # number of earlier calendar days on which the app was used
        ndays = np.searchsorted(np.unique(np.floor(ta / 1440)), np.floor(T / 1440), side="left")
        past_days = np.maximum(np.floor((T - t0) / 1440), 1)

        m = cand
        rows.append(pd.DataFrame({
            "user": uid, "t": T[m], "app": a, "split": split[m],
            "rec_min": rec[m], "c1h": c1h[m], "c24h": c24[m], "c7d": c7d[m],
            "share": share[m], "hour_share": hour_share[m], "trans_share": trans_share[m],
            "day_frac": (ndays[m] / past_days[m]).clip(0, 1),
            "hour": hourT[m], "dow": dowT[m], "last_app": last_app[m],
            "is_last": (last_app[m] == a).astype(int), "mins_since_any": mins_since_any[m],
            "y": y[m].astype(int),
        }))

out = pd.concat(rows, ignore_index=True)
out["app_name"] = out.app.map(dict(enumerate(apps)))
out["last_app_name"] = out.last_app.map(dict(enumerate(apps)))
out.to_parquet(dst)
print(out.shape)
print(out.groupby("split").agg(n=("y", "size"), pos=("y", "mean"), users=("user", "nunique")))
