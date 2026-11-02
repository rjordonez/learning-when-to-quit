"""Convert the Tsinghua App Usage traffic trace into LSApp-style "Opened" events.

The trace has one row per network request (user, YYYYMMDDhhmmss, base station, app id, bytes).
Apps also send traffic in the background, so we treat an app as "opened" when it produces
traffic after at least GAP_MIN minutes without any traffic from that app (start of a burst).

Usage: python convert_tsinghua.py tsinghua/App_usage_trace.txt tsinghua/App2Category.txt \
           tsinghua/Categorys.txt data/tsinghua_opens.tsv
"""
import sys, re
import pandas as pd

GAP_MIN = 5
trace, app2cat, cats, dst = sys.argv[1:5]

d = pd.read_csv(trace, sep=r"\s+", header=None, names=["user", "ts", "loc", "app", "bytes"])
d["time"] = pd.to_datetime(d.ts.astype(str), format="%Y%m%d%H%M%S")
d = d.sort_values(["user", "app", "time"])
gap = d.groupby(["user", "app"]).time.diff()
starts = d[gap.isna() | (gap > pd.Timedelta(minutes=GAP_MIN))].copy()

a2c = pd.read_csv(app2cat, sep=r"\s+", header=None, names=["app", "cat"])
cat_names = {}
for line in open(cats, encoding="utf-8", errors="ignore"):
    m = re.match(r"\s*(\d+)\s+'([^']*)'", line)
    if m:
        cat_names[int(m.group(1))] = m.group(2).replace("\\_", "_").strip()
starts = starts.merge(a2c, on="app", how="left")
starts["app_name"] = "app" + starts.app.astype(str) + " (" + starts.cat.map(cat_names).fillna("Unknown") + ")"

out = pd.DataFrame({"user_id": starts.user, "session_id": 0,
                    "timestamp": starts.time.dt.strftime("%Y-%m-%d %H:%M:%S"),
                    "app_name": starts.app_name, "event_type": "Opened"}).sort_values(["user_id", "timestamp"])
out.to_csv(dst, sep="\t", index=False)
print(f"{len(d):,} traffic records -> {len(out):,} app opens, {out.user_id.nunique()} users, "
      f"{out.app_name.nunique()} apps")
