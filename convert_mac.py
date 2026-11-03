"""Convert our sanitized macOS Screen Time sessions into LSApp-style "Opened" events.

Each foreground session (bundle_id, start_unix, end_unix) becomes one "Opened" event at its
start. Timestamps are converted from UTC to Los Angeles local time so hour-of-day features
match our real daily schedule. build_dataset.py then merges re-opens < 1 min apart.

Usage: python convert_mac.py data/mac_opens.tsv training-sets/mac-sanitized training-sets/mac-sanitized-rex
(user_id = position of the folder in the argument list: 0, 1, ...)
"""
import sys
import pandas as pd

dst, folders = sys.argv[1], sys.argv[2:]
rows = []
for uid, folder in enumerate(folders):
    u = pd.read_csv(f"{folder}/app_usage.csv")
    local = (pd.to_datetime(u.start_unix, unit="s", utc=True)
             .dt.tz_convert("America/Los_Angeles").dt.tz_localize(None))
    rows.append(pd.DataFrame({"user_id": uid, "session_id": 0,
                              "timestamp": local.dt.strftime("%Y-%m-%d %H:%M:%S"),
                              "app_name": u.bundle_id, "event_type": "Opened"}))
out = pd.concat(rows).sort_values(["user_id", "timestamp"])
out.to_csv(dst, sep="\t", index=False)
print(out.groupby("user_id").agg(opens=("app_name", "size"), apps=("app_name", "nunique"),
                                 first=("timestamp", "min"), last=("timestamp", "max")))
