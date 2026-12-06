"""Method 4: a small GRU over the user's most recent app opens (the sequence model from the
midterm's "planned improvements").

For every (app a, decision time t) example from build_dataset.py, the input is the last K app
opens at or before t. Each step is:
    embedding(app) | log(minutes from that open to t) | log(gap to the previous open)
    | step app == a | hour-of-day sin/cos | valid (0 for left padding)
A 1-layer GRU summarizes the sequence; its last hidden state is concatenated with embedding(a)
and (for "GRU + features") the same standardized numeric features the engineered LR uses, then
a 2-layer MLP outputs the log-odds that a is opened in (t, t+30 min].

Training: BCE with a class-balanced positive weight (like the other methods' class_weight),
Adam, early stopping on dev PR-AUC; K and the hidden size are chosen on dev PR-AUC.
Results are APPENDED to the outputs of run_models.py (run that first):
    metrics.csv, hparams.csv, latency.csv  (rows whose method starts with "GRU" are replaced)
    scores.parquet                         (adds s_GRU... columns, used by energy_eval.py / calibrate.py)

Usage: python gru_model.py data/lsapp.tsv data/examples.parquet results/
       python gru_model.py data/mac_opens.tsv data/mac_examples.parquet results_mac/
"""
import sys, time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import average_precision_score, precision_recall_curve, f1_score

src, ex_path, outdir = sys.argv[1], sys.argv[2], sys.argv[3]
torch.manual_seed(0); np.random.seed(0)
dev = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
GRID_K = [10, 30]          # sequence length
GRID_H = [32, 64]          # GRU hidden size
EMB, MAX_EPOCHS, PATIENCE, BATCH = 32, 8, 2, 2048

# ---------------- the open stream, exactly as build_dataset.py builds it ----------------
ev = pd.read_csv(src, sep="\t")
ev = ev[ev.event_type == "Opened"].copy()
ev["t"] = (pd.to_datetime(ev.timestamp) - pd.Timestamp("1970-01-01")).dt.total_seconds() / 60.0
ev = ev.sort_values(["user_id", "t"])
same = (ev.user_id == ev.user_id.shift()) & (ev.app_name == ev.app_name.shift()) & (ev.t - ev.t.shift() < 1)
ev = ev[~same].reset_index(drop=True)

df = pd.read_parquet(ex_path)
tr, dv, te = (df[df.split == s].reset_index(drop=True) for s in ("train", "dev", "test"))

# app vocabulary: apps that are a candidate >= 20 times in train (as the LR's min_frequency); 0 = pad, 1 = other
vc = tr.app_name.value_counts()
vocab = {a: i + 2 for i, a in enumerate(sorted(vc[vc >= 20].index))}
NV = len(vocab) + 2
ev["v"] = ev.app_name.map(vocab).fillna(1).astype(int)

T0 = ev.t.min()        # times relative to the first open: float32 minutes since 1970 (~2.6e7) are only
G_t = ev.t.values - T0  # exact to 2 minutes, which would blur "minutes since that open"
G_v = ev.v.values
G_gap = np.where(ev.user_id.values == np.roll(ev.user_id.values, 1), G_t - np.roll(G_t, 1), 0.0)
G_gap[0] = 0.0
G_hour = (ev.t.values // 60) % 24
starts = {u: i for u, i in zip(*np.unique(ev.user_id.values, return_index=True))}
ends = {u: i + c for (u, i), c in zip(starts.items(), np.unique(ev.user_id.values, return_counts=True)[1])}

# per-example static numeric features (same transforms as the engineered LR)
NUM = ["rec_min", "c1h", "c24h", "c7d", "mins_since_any"]
FRAC = ["share", "hour_share", "trans_share", "day_frac", "is_last"]
def dense(d):
    return np.column_stack([np.log1p(d[c]) for c in NUM] + [d[c] for c in FRAC] +
                           [np.sin(2 * np.pi * d.hour / 24), np.cos(2 * np.pi * d.hour / 24),
                            np.sin(2 * np.pi * d.dow / 7), np.cos(2 * np.pi * d.dow / 7)]).astype(np.float32)
mu, sd = dense(tr).mean(0), dense(tr).std(0) + 1e-6

def pack(d):
    """Tensors for one split: pointer to the end of each example's history in the global stream."""
    end = np.empty(len(d), dtype=np.int64); start = np.empty(len(d), dtype=np.int64)
    for u, g in d.groupby("user").groups.items():
        s, e = starts[u], ends[u]
        end[g] = s + np.searchsorted(G_t[s:e], d.t.values[g] - T0, side="right")
        start[g] = s
    T = lambda x, dt=torch.float32: torch.as_tensor(np.array(x), dtype=dt, device=dev)
    return dict(end=T(end, torch.long), start=T(start, torch.long), t=T(d.t.values - T0),
                cand=T(d.app_name.map(vocab).fillna(1).values, torch.long),
                x=T((dense(d) - mu) / sd), y=T(d.y.values))

Gt, Gv = torch.tensor(G_t, dtype=torch.float32, device=dev), torch.tensor(G_v, device=dev)
Ggap = torch.as_tensor(np.log1p(G_gap), dtype=torch.float32, device=dev)
Ghs = torch.as_tensor(np.stack([np.sin(2 * np.pi * G_hour / 24), np.cos(2 * np.pi * G_hour / 24)], 1),
                      dtype=torch.float32, device=dev)

def seq_batch(P, idx, K):
    """(B, K) left-padded history of the last K opens at or before t."""
    end, start = P["end"][idx], P["start"][idx]
    pos = end[:, None] - K + torch.arange(K, device=dev)[None, :]
    valid = pos >= start[:, None]
    pos = pos.clamp(min=0)
    v = torch.where(valid, Gv[pos], torch.zeros_like(pos))
    age = torch.log1p((P["t"][idx][:, None] - Gt[pos]).clamp(min=0))
    is_c = (v == P["cand"][idx][:, None]) & (v > 1)
    num = torch.cat([age[..., None], Ggap[pos][..., None], is_c[..., None].float(), Ghs[pos],
                     valid[..., None].float()], -1) * valid[..., None]
    return v, num

class GRUQuit(nn.Module):
    def __init__(self, hidden, use_feats, n_dense):
        super().__init__()
        self.use_feats = use_feats
        self.emb = nn.Embedding(NV, EMB, padding_idx=0)
        self.gru = nn.GRU(EMB + 6, hidden, batch_first=True)
        head_in = hidden + EMB + (n_dense if use_feats else 0)
        self.head = nn.Sequential(nn.Linear(head_in, 64), nn.ReLU(), nn.Dropout(0.1), nn.Linear(64, 1))
    def forward(self, v, num, cand, x):
        _, h = self.gru(torch.cat([self.emb(v), num], -1))
        z = [h[-1], self.emb(cand)] + ([x] if self.use_feats else [])
        return self.head(torch.cat(z, -1)).squeeze(-1)

@torch.no_grad()
def score(model, P, K):
    model.eval(); out = []
    for i in range(0, len(P["y"]), 8192):
        idx = torch.arange(i, min(i + 8192, len(P["y"])), device=dev)
        v, num = seq_batch(P, idx, K)
        out.append(model(v, num, P["cand"][idx], P["x"][idx]).float().cpu())
    return torch.cat(out).numpy()

def train(Ptr, Pdv, K, hidden, use_feats):
    torch.manual_seed(0)
    model = GRUQuit(hidden, use_feats, Ptr["x"].shape[1]).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-5)
    ytr = Ptr["y"]
    lossf = nn.BCEWithLogitsLoss(pos_weight=((1 - ytr).sum() / ytr.sum()))
    ydv = Pdv["y"].cpu().numpy()
    best, best_state, bad = -1, None, 0
    for ep in range(MAX_EPOCHS):
        model.train(); t0 = time.time()
        perm = torch.randperm(len(ytr), device=dev)
        for i in range(0, len(perm), BATCH):
            idx = perm[i:i + BATCH]
            v, num = seq_batch(Ptr, idx, K)
            loss = lossf(model(v, num, Ptr["cand"][idx], Ptr["x"][idx]), ytr[idx])
            opt.zero_grad(); loss.backward(); opt.step()
        ap = average_precision_score(ydv, score(model, Pdv, K))
        print(f"  K={K} h={hidden} feats={use_feats} epoch {ep}: dev PR-AUC {ap:.4f} ({time.time() - t0:.0f}s)", flush=True)
        if ap > best:
            best, bad = ap, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= PATIENCE:
                break
    model.load_state_dict(best_state)
    return model, best

# ---------------- metrics (same definitions as run_models.py) ----------------
def best_f1_threshold(y, s):
    p, r, th = precision_recall_curve(y, s)
    f = 2 * p * r / np.maximum(p + r, 1e-12)
    return th[np.nanargmax(f[:-1])]

def regret_threshold(y, s, target=0.05):
    order = np.argsort(s); ys = y[order]
    regret = np.cumsum(ys) / np.arange(1, len(ys) + 1)
    ok = np.where(regret <= target)[0]
    return s[order][ok.max()] if len(ok) else -np.inf

Ptr, Pdv, Pte = pack(tr), pack(dv), pack(te)
y_d, y_t = dv.y.values, te.y.values
rows, hp_rows, scores, lat_rows = [], [], {}, []
for name, use_feats in [("GRU (sequence only)", False), ("GRU + features", True)]:
    best = None
    for K in GRID_K:
        for h in GRID_H:
            m, ap = train(Ptr, Pdv, K, h, use_feats)
            hp_rows.append(dict(method=name, hparam=f"K={K},hidden={h}", value=h, dev_prauc=ap))
            if best is None or ap > best[0]:
                best = (ap, m, K)
    _, m, K = best
    s_d, s_t = score(m, Pdv, K), score(m, Pte, K)
    th, tau = best_f1_threshold(y_d, s_d), regret_threshold(y_d, s_d)
    q = s_t <= tau
    rows.append(dict(method=name, dev_prauc=average_precision_score(y_d, s_d),
                     test_prauc=average_precision_score(y_t, s_t), test_f1=f1_score(y_t, s_t >= th),
                     test_regret_at_dev5=y_t[q].mean() if q.any() else 0.0,
                     test_idle_closed_at_dev5=(q & (y_t == 0)).sum() / max((y_t == 0).sum(), 1)))
    print(rows[-1], flush=True)
    scores[name] = (s_d, s_t)
    # latency: score one decision (median number of open apps) on the CPU, as the advisor would
    mc = m.to("cpu").eval()
    nb = int(te.groupby(["user", "t"]).size().median())
    v, num = (x.cpu() for x in seq_batch(Pte, torch.arange(nb, device=dev), K))
    args = (v, num, Pte["cand"][:nb].cpu(), Pte["x"][:nb].cpu())
    with torch.no_grad():
        mc(*args); t0 = time.perf_counter()
        for _ in range(200):
            mc(*args)
    lat_rows.append(dict(method=name, ms_per_decision=(time.perf_counter() - t0) / 200 * 1000, apps_per_decision=nb))
    m.to(dev)

def replace_rows(path, new):
    old = pd.read_csv(path)
    old = old[~old.method.str.strip().str.startswith("GRU")]
    pd.concat([old, pd.DataFrame(new)]).to_csv(path, index=False)

replace_rows(f"{outdir}/metrics.csv", rows)
replace_rows(f"{outdir}/hparams.csv", hp_rows)
replace_rows(f"{outdir}/latency.csv", lat_rows)
sc = pd.read_parquet(f"{outdir}/scores.parquet")
for name, (s_d, s_t) in scores.items():
    sc.loc[sc.split == "dev", "s_" + name] = s_d
    sc.loc[sc.split == "test", "s_" + name] = s_t
sc.to_parquet(f"{outdir}/scores.parquet")
print(pd.DataFrame(rows).round(4).to_string()); print(pd.DataFrame(lat_rows))
