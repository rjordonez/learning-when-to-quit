#!/usr/bin/env python3
"""Learning When to Quit: the on-device advisor (the product the proposal describes).

Every 10 minutes it scores each running app with the engineered logistic regression
(P(app is brought to the front in the next 30 min)) and recommends quitting, or with --quit
gracefully quits, apps that are unlikely to come back AND keep drawing power.

    python quit_advisor.py train [--extra training-sets/mac-sanitized-rex]
    python quit_advisor.py once  [--quit] [--notify]          # one decision, prints a table
    python quit_advisor.py run   [--quit] [--notify] [--every 10]   # retrains itself weekly
    python quit_advisor.py install [--quit]                   # start `run --notify` at every login
    python quit_advisor.py uninstall

Decision policy (proposal, Section 1):
  recommend quitting app a  iff  score(a) <= tau  and  a's average power over the last 24 h >= e_min
  and a is not: the frontmost app, holding a sleep/audio power assertion (playing audio or video,
  downloading, in a call, ...), launched in the last 30 minutes, or on the allowlist.
Apps not opened at all in Screen Time's history (~4 weeks) are recommended outright (if above e_min).
Power comes from the system power log (the same per-app energy the offline evaluation uses),
converted to watts with the fit to measured battery drain in battery_check.py. A 24-hour average
is used because in our replay (policy_eval.py) a floor on the last 10 minutes of energy (or an
instantaneous reading) selected recently used apps, more than doubling regret and halving savings,
while a 0.02 W floor on the 24-hour average cut regretted quits by 60% for 2 points of savings.
--quit uses NSRunningApplication.terminate(): the app quits normally, so one with unsaved work
asks the user instead of losing it.

tau starts at the value that gives 5% regret on the last 7 days of this Mac's history (held out
when training) and is then re-fit every decision from the advisor's own log: every scored app
whose 30-minute outcome is known (from Screen Time) in the last 7 days (calibrate.py, "rolling").

Data and features come from the same code as the offline experiments (extract_mac.read_usage for
Screen Time, features.user_examples / lr_dense / lr_cats), so the deployed model sees exactly the
inputs it was evaluated on. Needs: pip install pandas numpy scikit-learn pyobjc-framework-Cocoa
State lives in ~/Library/Application Support/LearningWhenToQuit/ (model.pkl, decisions.csv,
allowlist.txt: one bundle ID per line).
"""
import argparse, os, pickle, re, resource, subprocess, sys, tempfile, time
import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import OneHotEncoder, StandardScaler

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from features import H, collapse_opens, user_examples, lr_dense, lr_cats
from extract_mac import read_usage, read_powerlog_db, snapshot, POWERLOG_DIR

STATE = os.path.expanduser("~/Library/Application Support/LearningWhenToQuit")
MODEL, LOG, ALLOW = (os.path.join(STATE, f) for f in ("model.pkl", "decisions.csv", "allowlist.txt"))
C = 0.01             # inverse L2 strength chosen on the Mac dev set (results_mac/hparams.csv)
TARGET = 0.05        # regret target
STEP, ACTIVE_WIN = 10, 60
RECAL_DAYS, MIN_RESOLVED = 7, 50
E_MIN = 0.02         # minimum average power (W) over the last 24 h worth quitting for (policy_eval.py)
J_PER_UNIT = 9.314e-9   # joules of battery per power-log energy unit, fit on Mac 1 (battery_check.py)
RETRAIN_DAYS = 7     # `run` retrains when the model is older than this
AGENT_LABEL = "com.learningwhentoquit.advisor"
AGENT_PLIST = os.path.expanduser(f"~/Library/LaunchAgents/{AGENT_LABEL}.plist")
NEW_APP_MIN = 30     # never touch an app launched less than this many minutes ago
DEFAULT_ALLOW = {"com.apple.finder", "com.apple.Terminal", "com.googlecode.iterm2",
                 "com.apple.systempreferences", "com.apple.ActivityMonitor"}
SLEEP_ASSERTIONS = ("PreventUserIdleSystemSleep", "PreventUserIdleDisplaySleep", "PreventSystemSleep",
                    "NoIdleSleepAssertion", "NoDisplaySleepAssertion")


def local_tz():
    return os.path.realpath("/etc/localtime").split("zoneinfo/")[-1]


def to_minutes(unix):
    """Unix seconds -> local wall-clock minutes since 1970, the clock all features use."""
    loc = pd.to_datetime(pd.Series(unix, dtype="int64"), unit="s", utc=True).dt.tz_convert(local_tz()).dt.tz_localize(None)
    return ((loc - pd.Timestamp("1970-01-01")).dt.total_seconds() / 60.0).values


def opens_frame(usage_rows, user_id):
    """[(bundle, start_unix, end_unix)] -> LSApp-style Opened events (local time), as convert_mac.py."""
    u = pd.DataFrame(usage_rows, columns=["bundle_id", "start_unix", "end_unix"]).astype({"start_unix": int})
    ts = pd.to_datetime(u.start_unix, unit="s", utc=True).dt.tz_convert(local_tz()).dt.tz_localize(None)
    return pd.DataFrame({"user_id": user_id, "timestamp": ts.dt.strftime("%Y-%m-%d %H:%M:%S"),
                         "app_name": u.bundle_id.values, "event_type": "Opened"})


def screen_time_usage():
    with tempfile.TemporaryDirectory() as tmp:
        return read_usage(tmp)


# ---------------------------------------------------------------- training
def decision_examples(df, apps):
    """All (app, active decision time) examples for every user, as build_dataset.py (no split)."""
    app_id = {a: i for i, a in enumerate(apps)}
    out = []
    for uid, u in df.groupby("user_id"):
        t_all, a_all = u.t.values, u.app_name.map(app_id).values
        T = np.arange(t_all[0] + 1440, t_all[-1] - H, STEP)
        T = T[(T - t_all[np.searchsorted(t_all, T, side="right") - 1]) <= ACTIVE_WIN]
        if len(T):
            ex = user_examples(t_all, a_all, T, len(apps))
            ex.insert(0, "user", uid)
            out.append(ex)
    return pd.concat(out, ignore_index=True)


def fit(ex):
    scd = StandardScaler().fit(lr_dense(ex))
    ohe = OneHotEncoder(handle_unknown="ignore", min_frequency=20).fit(lr_cats(ex))
    X = sp.hstack([sp.csr_matrix(scd.transform(lr_dense(ex))), ohe.transform(lr_cats(ex))]).tocsr()
    lr = LogisticRegression(C=C, class_weight="balanced", max_iter=2000).fit(X, ex.y)
    return dict(scd=scd, ohe=ohe, lr=lr)


def score(model, ex):
    X = sp.hstack([sp.csr_matrix(model["scd"].transform(lr_dense(ex))), model["ohe"].transform(lr_cats(ex))]).tocsr()
    return model["lr"].decision_function(X)


def regret_threshold(y, s, target=TARGET):
    order = np.argsort(s); ys = np.asarray(y)[order]
    regret = np.cumsum(ys) / np.arange(1, len(ys) + 1)
    ok = np.where(regret <= target)[0]
    return np.asarray(s)[order][ok.max()] if len(ok) else -np.inf


def train(args):
    frames = [opens_frame(screen_time_usage(), 0)]
    for i, folder in enumerate(args.extra, start=1):   # pooled training matched own-data PR-AUC (cross_user.json)
        u = pd.read_csv(os.path.join(folder, "app_usage.csv"))
        frames.append(opens_frame(list(u.itertuples(index=False, name=None)), i))
    df = collapse_opens(pd.concat(frames))
    apps = sorted(df.app_name.unique())
    ex = decision_examples(df, apps)
    # tau: fit on everything except this Mac's last RECAL_DAYS, pick the 5%-regret threshold there
    cut = ex[ex.user == 0].t.max() - RECAL_DAYS * 1440
    held = (ex.user == 0) & (ex.t > cut)
    m_held = fit(ex[~held])
    tau = regret_threshold(ex[held].y.values, score(m_held, ex[held]))
    model = fit(ex) | dict(apps=apps, tau=float(tau), trained_at=time.time(),
                           extra=[os.path.abspath(f) for f in args.extra])
    os.makedirs(STATE, exist_ok=True)
    with open(MODEL, "wb") as f:
        pickle.dump(model, f)
    print(f"trained on {len(ex)} examples from {df.user_id.nunique()} Mac(s), {len(apps)} apps; "
          f"initial tau = {tau:.3f} ({held.sum()} held-out examples); saved {MODEL}")


# ---------------------------------------------------------------- live state of this Mac
def running_apps():
    from AppKit import NSWorkspace, NSApplicationActivationPolicyRegular
    ws = NSWorkspace.sharedWorkspace()
    front = ws.frontmostApplication()
    out = []
    for a in ws.runningApplications():
        if a.activationPolicy() != NSApplicationActivationPolicyRegular or a.bundleIdentifier() is None:
            continue
        launched = a.launchDate().timeIntervalSince1970() if a.launchDate() else 0.0
        out.append(dict(bundle=str(a.bundleIdentifier()), name=str(a.localizedName()),
                        pid=int(a.processIdentifier()), launched=launched, app=a))
    return out, (str(front.bundleIdentifier()) if front else None)


def busy_pids():
    """PIDs holding (or having coreaudiod hold on their behalf) a sleep-prevention assertion."""
    txt = subprocess.run(["pmset", "-g", "assertions"], capture_output=True, text=True, errors="replace", timeout=10).stdout
    pids, cur = set(), None
    for line in txt.splitlines():
        m = re.match(r"\s*pid (\d+)\(.*?\):.*?\s(\w+) named:", line)
        if m:
            cur = int(m.group(1)) if m.group(2) in SLEEP_ASSERTIONS else None
            if cur is not None:
                pids.add(cur)
            continue
        m = re.search(r"Created for PID: (\d+)", line)
        if m and cur is not None:
            pids.add(int(m.group(1)))
    return pids


def app_watts(hours=24):
    """bundle id -> average power (W) over the last `hours`, from the live power log."""
    with tempfile.TemporaryDirectory() as tmp:
        rows, _ = read_powerlog_db(snapshot(os.path.join(POWERLOG_DIR, "CurrentPowerlog.PLSQL"), tmp))
    e = pd.DataFrame(rows, columns=["unix", "bundle", "cpu", "cycles", "energy", "gpu", "ane"])
    if e.empty:
        return {}
    e = e.astype({"unix": int, "energy": float})
    now = time.time()
    span = min(hours * 3600, now - e.unix.min())     # the live log may cover less than `hours`
    e = e[e.unix > now - hours * 3600]
    return (e.groupby("bundle").energy.sum() * J_PER_UNIT / max(span, 600)).to_dict()


# ---------------------------------------------------------------- one decision
def current_tau(model, usage_t, usage_app):
    """Rolling recalibration: re-fit tau on our own logged scores whose outcome is now known."""
    if not os.path.exists(LOG):
        return model["tau"], 0
    log = pd.read_csv(LOG)
    now = time.time()
    log = log[(log.unix + H * 60 <= now) & (log.unix > now - RECAL_DAYS * 86400) & log.score.notna()]
    if len(log) < MIN_RESOLVED:
        return model["tau"], len(log)
    y = np.zeros(len(log), dtype=int)
    for b, g in log.groupby("bundle"):
        ts = np.sort(usage_t[usage_app == b])
        i = np.searchsorted(ts, g.unix.values, side="right")
        nxt = np.where(i < len(ts), ts[np.minimum(i, len(ts) - 1)], np.inf)
        y[log.index.get_indexer(g.index)] = (nxt - g.unix.values) <= H * 60
    tau = regret_threshold(y, log.score.values)
    return (tau if np.isfinite(tau) else model["tau"]), len(log)


def decide(args):
    r0, c0, w0 = resource.getrusage(resource.RUSAGE_SELF), resource.getrusage(resource.RUSAGE_CHILDREN), time.time()
    if not os.path.exists(MODEL):
        sys.exit(f"no model at {MODEL}: run `python quit_advisor.py train` first")
    with open(MODEL, "rb") as f:
        model = pickle.load(f)
    now = time.time()
    usage = screen_time_usage()   # all of Screen Time (~4 weeks), as in training: share-type features need it
    running, front = running_apps()
    if front:   # Screen Time writes a session when it ends: count the current app as opened now
        usage.append((front, str(int(now)), str(int(now))))
    df = collapse_opens(opens_frame(usage, 0))
    apps = list(model["apps"]) + sorted(set(df.app_name) - set(model["apps"]))
    app_id = {a: i for i, a in enumerate(apps)}
    t_all, a_all = df.t.values, df.app_name.map(app_id).values
    T = to_minutes([int(now)])

    allow = DEFAULT_ALLOW | ({l.strip() for l in open(ALLOW) if l.strip()} if os.path.exists(ALLOW) else set())
    busy, watts = busy_pids(), app_watts()
    tau, n_resolved = current_tau(model, np.array([float(r[1]) for r in usage]), np.array([r[0] for r in usage]))

    rows = []
    for a in running:
        r = dict(bundle=a["bundle"], name=a["name"], watts_24h=watts.get(a["bundle"], 0.0), score=np.nan)
        if a["bundle"] == front:                       r["status"] = "frontmost"
        elif a["bundle"] in allow:                     r["status"] = "allowlist"
        elif a["pid"] in busy:                         r["status"] = "busy (audio/download/call)"
        elif now - a["launched"] < NEW_APP_MIN * 60:   r["status"] = "just launched"
        else:                                          r["status"] = "candidate"
        rows.append(r)
    res = pd.DataFrame(rows)
    cand = res[res.status == "candidate"]
    with_hist = [b for b in cand.bundle if b in app_id and (a_all == app_id[b]).any()]
    if with_hist:
        ex = user_examples(t_all, a_all, T, len(apps), candidates=[app_id[b] for b in with_hist])
        res.loc[res.bundle.isin(with_hist), "score"] = res.bundle.map(dict(zip([apps[i] for i in ex.app], score(model, ex))))
    quit_m = (res.status == "candidate") & (res.watts_24h >= args.e_min) & (res.score.isna() | (res.score <= tau))
    res.loc[quit_m, "status"] = np.where(res.score[quit_m].isna(), "QUIT (unused for weeks)", "QUIT")
    res.loc[(res.status == "candidate") & (res.watts_24h < args.e_min), "status"] = "keep (low energy)"
    res.loc[res.status == "candidate", "status"] = "keep (likely reused)"

    # log every scored app for rolling recalibration
    os.makedirs(STATE, exist_ok=True)
    scored = res[res.score.notna()].assign(unix=int(now))[["unix", "bundle", "score", "watts_24h", "status"]]
    scored.to_csv(LOG, mode="a", header=not os.path.exists(LOG), index=False)

    targets = res[res.status.str.startswith("QUIT")]
    if args.quit:
        by_bundle = {a["bundle"]: a["app"] for a in running}
        for b in targets.bundle:
            by_bundle[b].terminate()   # graceful: apps with unsaved work prompt instead of losing it
    if args.notify and len(targets):
        msg = ", ".join(targets.name) + (" (quitting)" if args.quit else " look idle: consider quitting")
        msg = msg.replace("\\", "").replace('"', "'")
        subprocess.run(["osascript", "-e", f'display notification "{msg}" with title "Learning When to Quit"'])

    r1, c1 = resource.getrusage(resource.RUSAGE_SELF), resource.getrusage(resource.RUSAGE_CHILDREN)
    cpu = (r1.ru_utime + r1.ru_stime - r0.ru_utime - r0.ru_stime) + (c1.ru_utime + c1.ru_stime - c0.ru_utime - c0.ru_stime)
    print(time.strftime("%Y-%m-%d %H:%M"), f"tau={tau:.3f} ({'rolling, ' + str(n_resolved) + ' resolved' if n_resolved >= MIN_RESOLVED else 'initial'})",
          f"| decision took {time.time() - w0:.1f}s wall, {cpu:.2f}s CPU")
    with pd.option_context("display.width", 140, "display.max_colwidth", 40):
        print(res.sort_values(["status", "score"])[["name", "bundle", "watts_24h", "score", "status"]].round(3).to_string(index=False))
    return res


def install(args):
    """Start `run --notify` at every login with a per-user LaunchAgent (no admin rights needed)."""
    prog = [sys.executable, os.path.abspath(__file__), "run", "--notify"] + (["--quit"] if args.quit else [])
    log = os.path.expanduser("~/Library/Logs/LearningWhenToQuit.log")
    plist = f"""<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0"><dict>
  <key>Label</key><string>{AGENT_LABEL}</string>
  <key>ProgramArguments</key><array>{"".join(f"<string>{a}</string>" for a in prog)}</array>
  <key>RunAtLoad</key><true/>
  <key>ProcessType</key><string>Background</string>
  <key>StandardOutPath</key><string>{log}</string>
  <key>StandardErrorPath</key><string>{log}</string>
</dict></plist>
"""
    os.makedirs(os.path.dirname(AGENT_PLIST), exist_ok=True)
    with open(AGENT_PLIST, "w") as f:
        f.write(plist)
    subprocess.run(["launchctl", "bootstrap", f"gui/{os.getuid()}", AGENT_PLIST])
    print(f"installed {AGENT_PLIST}; logging to {log}")


def uninstall(_):
    subprocess.run(["launchctl", "bootout", f"gui/{os.getuid()}", AGENT_PLIST])
    if os.path.exists(AGENT_PLIST):
        os.remove(AGENT_PLIST)
    print("uninstalled")


def run(args):
    while True:
        try:
            with open(MODEL, "rb") as f:
                m = pickle.load(f)
            if time.time() - m["trained_at"] > RETRAIN_DAYS * 86400:
                train(argparse.Namespace(extra=[f for f in m.get("extra", []) if os.path.exists(f)]))
            decide(args)
        except Exception as e:   # keep the daemon alive; log and retry next round
            print("decision failed:", repr(e), flush=True)
        sys.stdout.flush()
        time.sleep(args.every * 60)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train"); t.add_argument("--extra", nargs="*", default=[], help="other Macs' training-sets folders")
    for name in ("once", "run"):
        s = sub.add_parser(name)
        s.add_argument("--quit", action="store_true", help="gracefully quit (default: only recommend)")
        s.add_argument("--notify", action="store_true", help="show a macOS notification")
        s.add_argument("--e-min", type=float, default=E_MIN, help="minimum 24-hour average power in watts")
        if name == "run":
            s.add_argument("--every", type=float, default=STEP, help="minutes between decisions")
    i = sub.add_parser("install"); i.add_argument("--quit", action="store_true", help="also quit, not only notify")
    sub.add_parser("uninstall")
    args = p.parse_args()
    {"train": train, "once": decide, "run": run, "install": install, "uninstall": uninstall}[args.cmd](args)


if __name__ == "__main__":
    main()
