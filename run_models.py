"""Train and evaluate baselines + ML methods on the LSApp-derived examples.

Usage: python run_models.py data/examples.parquet results/
Writes: results/metrics.csv, results/hparams.csv, results/*.pdf, results/dev_preds.parquet
"""
import sys, os, json
import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import CategoricalNB
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.metrics import average_precision_score, precision_recall_curve, f1_score
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

src, outdir = sys.argv[1], sys.argv[2]
os.makedirs(outdir, exist_ok=True)
df = pd.read_parquet(src)
tr, dv, te = (df[df.split == s].reset_index(drop=True) for s in ("train", "dev", "test"))

# ---------------- metrics ----------------
def best_f1_threshold(y, s):
    p, r, th = precision_recall_curve(y, s)
    f = 2 * p * r / np.maximum(p + r, 1e-12)
    i = np.nanargmax(f[:-1])
    return th[i]

def regret_threshold(y, s, target=0.05):
    """Largest score threshold tau such that quitting every app with s < tau has
    regret (fraction of quit apps that get reopened within H) <= target."""
    order = np.argsort(s)
    ys = y[order]
    regret = np.cumsum(ys) / np.arange(1, len(ys) + 1)
    ok = np.where(regret <= target)[0]
    if len(ok) == 0:
        return -np.inf
    k = ok.max()
    return s[order][k]

def quit_stats(y, s, tau):
    q = s <= tau
    regret = y[q].mean() if q.any() else 0.0
    idle_closed = (q & (y == 0)).sum() / max((y == 0).sum(), 1)
    return regret, idle_closed

all_dev, all_test = {}, {}

def evaluate(name, s_dev, s_test, rows):
    all_dev[name.strip()], all_test[name.strip()] = np.asarray(s_dev), np.asarray(s_test)
    y_d, y_t = dv.y.values, te.y.values
    th = best_f1_threshold(y_d, s_dev)
    tau = regret_threshold(y_d, s_dev, 0.05)
    reg_t, idle_t = quit_stats(y_t, s_test, tau)
    rows.append(dict(
        method=name,
        dev_prauc=average_precision_score(y_d, s_dev),
        test_prauc=average_precision_score(y_t, s_test),
        test_f1=f1_score(y_t, s_test >= th),
        test_regret_at_dev5=reg_t,
        test_idle_closed_at_dev5=idle_t,
    ))
    print(rows[-1], flush=True)

rows, hp_rows, test_scores = [], [], {}

# ---------------- baselines ----------------
# 1) recency rule: quit any app not used in the last T minutes (score = -minutes idle)
s = lambda d: -d.rec_min.values
evaluate("Recency rule (quit if idle > T)", s(dv), s(te), rows); test_scores["Recency rule"] = s(te)

# 2) most-frequently-used: keep apps with the most opens in the last 24h
s = lambda d: d.c24h.values + 1e-3 * d.c7d.values  # tie-break on weekly count
evaluate("Most-frequently-used (24h)", s(dv), s(te), rows); test_scores["MFU"] = s(te)

# 3) small logistic regression: recency, 24h count, hour of day
def small_feats(d):
    return np.column_stack([np.log1p(d.rec_min), np.log1p(d.c24h),
                            np.sin(2 * np.pi * d.hour / 24), np.cos(2 * np.pi * d.hour / 24)])
sc = StandardScaler().fit(small_feats(tr))
best = None
for C in [0.01, 0.1, 1, 10]:
    m = LogisticRegression(C=C, class_weight="balanced", max_iter=1000).fit(sc.transform(small_feats(tr)), tr.y)
    ap = average_precision_score(dv.y, m.decision_function(sc.transform(small_feats(dv))))
    hp_rows.append(dict(method="LR (3 features)", hparam="C", value=C, dev_prauc=ap))
    if best is None or ap > best[0]:
        best = (ap, m)
m = best[1]
best_small = m
evaluate("Logistic regression (3 features)", m.decision_function(sc.transform(small_feats(dv))),
         m.decision_function(sc.transform(small_feats(te))), rows)
test_scores["LR (3 feat.)"] = m.decision_function(sc.transform(small_feats(te)))

# ---------------- Method 1: Naive Bayes on bucketed features ----------------
REC_BINS = [0, 5, 30, 120, 360, 1440]
CNT_BINS = [0, 1, 2, 4, 8, 16, 1e9]
FRAC_BINS = [0, 0.02, 0.05, 0.1, 0.2, 0.4, 1.01]

def nb_feats(d):
    return np.column_stack([
        np.digitize(d.rec_min, REC_BINS),
        np.digitize(d.c1h, CNT_BINS), np.digitize(d.c24h, CNT_BINS), np.digitize(d.c7d, CNT_BINS),
        np.digitize(d.share, FRAC_BINS), np.digitize(d.hour_share, FRAC_BINS),
        np.digitize(d.trans_share, FRAC_BINS), np.digitize(d.day_frac, FRAC_BINS),
        d.hour, d.dow, d.app, d.last_app, d.is_last,
    ]).astype(int)

Xtr, Xdv, Xte = nb_feats(tr), nb_feats(dv), nb_feats(te)
mincat = np.maximum(np.maximum(Xtr.max(0), Xdv.max(0)), Xte.max(0)) + 1
best = None
for a in [0.01, 0.1, 1, 10]:
    nb = CategoricalNB(alpha=a, min_categories=mincat).fit(Xtr, tr.y)
    ap = average_precision_score(dv.y, nb.predict_log_proba(Xdv)[:, 1] - nb.predict_log_proba(Xdv)[:, 0])
    hp_rows.append(dict(method="Naive Bayes", hparam="alpha", value=a, dev_prauc=ap))
    if best is None or ap > best[0]:
        best = (ap, nb)
nb = best[1]
llr = lambda X: nb.predict_log_proba(X)[:, 1] - nb.predict_log_proba(X)[:, 0]
evaluate("Naive Bayes (bucketed features)", llr(Xdv), llr(Xte), rows); test_scores["Naive Bayes"] = llr(Xte)

# ---------------- Method 2: L2 logistic regression with engineered features ----------------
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

scd = StandardScaler().fit(lr_dense(tr))
ohe = OneHotEncoder(handle_unknown="ignore", min_frequency=20).fit(lr_cats(tr))
feat = lambda d: sp.hstack([sp.csr_matrix(scd.transform(lr_dense(d))), ohe.transform(lr_cats(d))]).tocsr()
Ftr, Fdv, Fte = feat(tr), feat(dv), feat(te)
print("LR feature dim:", Ftr.shape[1], flush=True)
best = None
for C in [0.001, 0.01, 0.1, 1]:
    m = LogisticRegression(C=C, class_weight="balanced", max_iter=2000, solver="lbfgs").fit(Ftr, tr.y)
    ap = average_precision_score(dv.y, m.decision_function(Fdv))
    hp_rows.append(dict(method="LR (engineered)", hparam="C", value=C, dev_prauc=ap))
    print("C", C, ap, flush=True)
    if best is None or ap > best[0]:
        best = (ap, m, C)
lr = best[1]
evaluate("Logistic regression (engineered, L2)", lr.decision_function(Fdv), lr.decision_function(Fte), rows)
test_scores["LR (engineered)"] = lr.decision_function(Fte)

# ablation: drop the interaction features
ohe2 = OneHotEncoder(handle_unknown="ignore", min_frequency=20).fit(lr_cats(tr).iloc[:, :5])
feat2 = lambda d: sp.hstack([sp.csr_matrix(scd.transform(lr_dense(d))), ohe2.transform(lr_cats(d).iloc[:, :5])]).tocsr()
m2 = LogisticRegression(C=best[2], class_weight="balanced", max_iter=2000).fit(feat2(tr), tr.y)
evaluate("  LR (engineered) w/o interactions", m2.decision_function(feat2(dv)), m2.decision_function(feat2(te)), rows)

# ---------------- Method 3: gradient-boosted trees ----------------
from sklearn.ensemble import HistGradientBoostingClassifier
GB_COLS = NUM + FRAC + ["hour", "dow", "app", "last_app"]
# the trees accept at most 255 categories: keep the 254 most common apps, map the rest to "other"
top_apps = tr.app.value_counts().index[:254]
app_code = {a: i for i, a in enumerate(top_apps)}
def gb_X(d):
    X = d[GB_COLS].copy()
    for c in ("app", "last_app"):
        X[c] = d[c].map(app_code).fillna(254)
    return X.to_numpy(dtype=float)
cat_mask = [c in ("app", "last_app") for c in GB_COLS]
best_gb = None
for lr_, leaves in [(0.1, 31), (0.1, 63), (0.05, 63), (0.1, 127)]:
    g = HistGradientBoostingClassifier(learning_rate=lr_, max_leaf_nodes=leaves, max_iter=300,
                                       categorical_features=cat_mask, class_weight="balanced",
                                       early_stopping=False, random_state=0).fit(gb_X(tr), tr.y)
    ap = average_precision_score(dv.y, g.decision_function(gb_X(dv)))
    hp_rows.append(dict(method="Gradient-boosted trees", hparam=f"lr={lr_},leaves={leaves}", value=leaves, dev_prauc=ap))
    print("GB", lr_, leaves, ap, flush=True)
    if best_gb is None or ap > best_gb[0]:
        best_gb = (ap, g)
gb = best_gb[1]
evaluate("Gradient-boosted trees", gb.decision_function(gb_X(dv)), gb.decision_function(gb_X(te)), rows)
test_scores["Boosted trees"] = gb.decision_function(gb_X(te))

# ---------------- inference latency ----------------
# One decision = score all open apps of one user at one time (median batch size from the test set)
import time
batch = int(te.groupby(["user", "t"]).size().median())
sample = te.iloc[:batch]
def latency(fn, reps=300):
    fn(sample)  # warm-up
    t0 = time.perf_counter()
    for _ in range(reps):
        fn(sample)
    return (time.perf_counter() - t0) / reps * 1000  # ms per decision
lat = {
    "Recency rule": latency(lambda d: -d.rec_min.values),
    "LR (3 features)": latency(lambda d: best_small.decision_function(sc.transform(small_feats(d)))),
    "Naive Bayes": latency(lambda d: llr(nb_feats(d))),
    "LR (engineered)": latency(lambda d: lr.decision_function(feat(d))),
    "Boosted trees": latency(lambda d: gb.decision_function(gb_X(d))),
}
lat_df = pd.DataFrame({"method": list(lat), "ms_per_decision": list(lat.values())})
lat_df["apps_per_decision"] = batch
lat_df.to_csv(f"{outdir}/latency.csv", index=False)
print(lat_df, flush=True)

# ---------------- cross-user generalization ----------------
users = np.array(sorted(df.user.unique()))
if len(users) >= 8:
    rng = np.random.default_rng(0)
    held = set(rng.choice(users, size=len(users) // 4, replace=False))
    tr_seen = tr[~tr.user.isin(held)]
    te_held = te[te.user.isin(held)]
    te_seen = te[~te.user.isin(held)]
    mx = LogisticRegression(C=best[2], class_weight="balanced", max_iter=2000).fit(feat(tr_seen), tr_seen.y)
    cross = dict(
        held_users=len(held),
        prauc_test_seen_users=average_precision_score(te_seen.y, mx.decision_function(feat(te_seen))),
        prauc_test_unseen_users=average_precision_score(te_held.y, mx.decision_function(feat(te_held))),
    )
else:
    # few users (our two Macs): for each user, compare a model trained on their own data,
    # on the other user(s) only, and on everyone pooled - all tested on that user's test period
    cross = {}
    fit = lambda d: LogisticRegression(C=best[2], class_weight="balanced", max_iter=2000).fit(feat(d), d.y)
    for u in users:
        tu = te[te.user == u]
        for kind, d in [("own", tr[tr.user == u]), ("other", tr[tr.user != u]), ("pooled", tr)]:
            cross[f"user{u}_{kind}"] = average_precision_score(tu.y, fit(d).decision_function(feat(tu)))
print("cross-user", cross, flush=True)

# ---------------- save ----------------
pd.DataFrame(rows).to_csv(f"{outdir}/metrics.csv", index=False)
pd.DataFrame(hp_rows).to_csv(f"{outdir}/hparams.csv", index=False)
json.dump({k: float(v) if not isinstance(v, int) else v for k, v in cross.items()}, open(f"{outdir}/cross_user.json", "w"), indent=1)

stats = df.groupby("split").agg(examples=("y", "size"), positives=("y", "sum"),
                                pos_rate=("y", "mean"), users=("user", "nunique"))
stats.to_csv(f"{outdir}/dataset_stats.csv")

dvo = dv.copy()
dvo["lr_score"] = lr.decision_function(Fdv)
dvo["lr_prob"] = lr.predict_proba(Fdv)[:, 1]
dvo["lr_thresh"] = best_f1_threshold(dv.y.values, dvo.lr_score.values)
dvo.to_parquet(f"{outdir}/dev_preds.parquet")
# every method's scores, for the energy evaluation (energy_eval.py)
sd = dv[["user", "t", "app", "app_name", "y"]].copy(); sd["split"] = "dev"
st = te[["user", "t", "app", "app_name", "y"]].copy(); st["split"] = "test"
for k in all_dev:
    sd["s_" + k], st["s_" + k] = all_dev[k], all_test[k]
pd.concat([sd, st]).to_parquet(f"{outdir}/scores.parquet")

# figures
yt = te.y.values
fig, ax = plt.subplots(1, 2, figsize=(9, 3.6))
for k, v in test_scores.items():
    p, r, _ = precision_recall_curve(yt, v)
    ax[0].plot(r, p, label=k, lw=1.4)
    order = np.argsort(v); ys = yt[order]
    n = np.arange(1, len(ys) + 1)
    regret = np.cumsum(ys) / n
    idle = np.cumsum(1 - ys) / (1 - yt).sum()
    start = 2000  # skip the first few quits, where the regret rate is too noisy to read
    ax[1].plot(regret[start:], idle[start:], label=k, lw=1.4)
ax[0].set_xlabel("Recall (reused apps)"); ax[0].set_ylabel("Precision"); ax[0].set_title("Precision-recall (test)")
ax[1].set_xlim(0, 0.2); ax[1].axvline(0.05, color="gray", ls=":", lw=1)
ax[1].set_xlabel("Regret rate (quit apps reopened within 30 min)")
ax[1].set_ylabel("Fraction of idle apps closed"); ax[1].set_title("Quit policy trade-off (test)")
ax[0].legend(fontsize=7)
plt.tight_layout(); plt.savefig(f"{outdir}/curves.pdf"); plt.savefig(f"{outdir}/curves.png", dpi=160)

hp = pd.DataFrame(hp_rows)
print(pd.DataFrame(rows).to_string()); print(hp.to_string()); print(stats)
