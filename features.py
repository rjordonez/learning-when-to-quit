"""Feature code shared by build_dataset.py (offline examples), run_models.py (engineered LR)
and quit_advisor.py (live decisions), so training and deployment compute identical features."""
import numpy as np
import pandas as pd

H = 30               # prediction horizon (minutes)
CAND_WIN = 24 * 60   # an app is a candidate if used in the last 24h (offline data has no "running" list)
REC_BINS = [0, 5, 30, 120, 360, 1440]


def collapse_opens(df):
    """Opened events -> minutes since epoch, sorted, with re-opens of the same app < 1 min apart merged."""
    df = df[df.event_type == "Opened"].copy()
    df["t"] = (pd.to_datetime(df.timestamp) - pd.Timestamp("1970-01-01")).dt.total_seconds() / 60.0
    df = df.sort_values(["user_id", "t"])
    same = (df.user_id == df.user_id.shift()) & (df.app_name == df.app_name.shift()) & (df.t - df.t.shift() < 1)
    return df[~same]


def user_examples(t_all, a_all, T, NA, candidates=None):
    """Feature rows for one user's open stream (t_all sorted, a_all app ids) at decision times T.

    candidates=None: every app opened in the CAND_WIN before t (offline datasets).
    candidates=array of app ids: exactly those apps (live advisor: the apps actually running),
    each of which must have been opened at least once before t.
    Returns a DataFrame with the feature columns, the label y (opened in (t, t+H]) and the row's
    position j in T."""
    t_all, a_all, T = np.asarray(t_all), np.asarray(a_all), np.asarray(T, dtype=float)
    t0, span = t_all[0], t_all[-1] - t_all[0]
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

    rows = []
    for a in (np.unique(a_all) if candidates is None else np.asarray(candidates)):
        ta = t_all[a_all == a]
        ia = np.searchsorted(ta, T, side="right")
        has_past = ia > 0
        last = np.where(has_past, ta[np.maximum(ia - 1, 0)], -np.inf)
        rec = T - last
        cand = has_past & (rec <= CAND_WIN) if candidates is None else has_past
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
        # number of earlier calendar days on which the app was used
        ndays = np.searchsorted(np.unique(np.floor(ta / 1440)), np.floor(T / 1440), side="left")
        past_days = np.maximum(np.floor((T - t0) / 1440), 1)

        m = cand
        rows.append(pd.DataFrame({
            "j": np.nonzero(m)[0], "t": T[m], "app": a,
            "rec_min": rec[m], "c1h": c1h[m], "c24h": c24[m], "c7d": c7d[m],
            "share": share[m], "hour_share": hour_share[m], "trans_share": trans_share[m],
            "day_frac": (ndays[m] / past_days[m]).clip(0, 1),
            "hour": hourT[m], "dow": dowT[m], "last_app": last_app[m],
            "is_last": (last_app[m] == a).astype(int), "mins_since_any": mins_since_any[m],
            "y": y[m].astype(int),
        }))
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


# ---------------- engineered-LR inputs (Method 2) ----------------
NUM = ["rec_min", "c1h", "c24h", "c7d", "mins_since_any"]
FRAC = ["share", "hour_share", "trans_share", "day_frac", "is_last"]


def lr_dense(d):
    return np.column_stack([np.log1p(d[c]) for c in NUM] + [d[c] for c in FRAC])


def lr_cats(d):
    hb = (d.hour // 4).astype(int)  # 6 four-hour blocks
    return pd.DataFrame({
        "rec_bucket": np.digitize(d.rec_min, REC_BINS), "hour": d.hour, "dow": d.dow,
        "app": d.app, "last_app": d.last_app,
        "app_x_hourblock": d.app.astype(str) + "_" + hb.astype(str),
        "app_x_last": d.app.astype(str) + "_" + d.last_app.astype(str),
        "app_x_rec": d.app.astype(str) + "_" + np.digitize(d.rec_min, REC_BINS).astype(str),
    })
