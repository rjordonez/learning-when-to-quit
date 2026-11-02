#!/usr/bin/env python3
"""Lightweight macOS usage + energy logger for the project's own dataset.

Writes two CSV files to the output folder:
  switches.csv   one row per change of the frontmost app (exact timestamp)
  snapshots.csv  every 60 s: one row per running (Dock-visible) app with
                 frontmost flag, CPU %, Energy Impact (top's POWER column),
                 on-battery flag, battery %, audio-playing flag

Setup (once):   pip3 install pyobjc-framework-Cocoa
Run:            python3 mac_logger.py ~/app_logs
Keep it running in the background, e.g.:
                nohup python3 mac_logger.py ~/app_logs > ~/app_logs/logger.out 2>&1 &
Stop:           pkill -f mac_logger.py

Note: written without access to a Mac for testing - run it for a few minutes first
and check that both CSVs fill in as expected.
"""
import csv, os, re, subprocess, sys, time
from datetime import datetime

from AppKit import NSWorkspace, NSApplicationActivationPolicyRegular

POLL_S = 2          # how often to check which app is frontmost
SNAP_S = 60         # how often to write a full snapshot

out = os.path.expanduser(sys.argv[1] if len(sys.argv) > 1 else "~/app_logs")
os.makedirs(out, exist_ok=True)
sw_path, snap_path = os.path.join(out, "switches.csv"), os.path.join(out, "snapshots.csv")


def open_writer(path, header):
    new = not os.path.exists(path)
    f = open(path, "a", newline="")
    w = csv.writer(f)
    if new:
        w.writerow(header)
        f.flush()
    return f, w


sw_f, sw_w = open_writer(sw_path, ["timestamp", "app", "bundle_id"])
sn_f, sn_w = open_writer(snap_path, ["timestamp", "app", "bundle_id", "pid", "frontmost",
                                     "cpu", "energy_impact", "on_battery", "battery_pct",
                                     "audio_playing"])
ws = NSWorkspace.sharedWorkspace()


def now():
    return datetime.now().isoformat(timespec="seconds")


def frontmost():
    a = ws.frontmostApplication()
    return (str(a.localizedName()), str(a.bundleIdentifier())) if a else (None, None)


def running_apps():
    apps = []
    for a in ws.runningApplications():
        if a.activationPolicy() == NSApplicationActivationPolicyRegular:
            apps.append((str(a.localizedName()), str(a.bundleIdentifier()), int(a.processIdentifier())))
    return apps


def top_stats():
    """pid -> (cpu, power). Uses the 2nd sample from top, the first has no CPU deltas."""
    try:
        txt = subprocess.run(["top", "-l", "2", "-s", "1", "-n", "300", "-stats", "pid,cpu,power"],
                             capture_output=True, text=True, timeout=20).stdout
    except Exception:
        return {}
    block = txt.split("PID")[-1].splitlines()[1:]
    stats = {}
    for line in block:
        parts = line.split()
        if len(parts) >= 3 and parts[0].isdigit():
            try:
                stats[int(parts[0])] = (float(parts[1]), float(parts[2]))
            except ValueError:
                pass
    return stats


def battery():
    try:
        txt = subprocess.run(["pmset", "-g", "batt"], capture_output=True, text=True, timeout=5).stdout
    except Exception:
        return None, None
    on_batt = "Battery Power" in txt
    m = re.search(r"(\d+)%", txt)
    return int(on_batt), (int(m.group(1)) if m else None)


def audio_playing():
    # coreaudiod holds a sleep-prevention assertion while audio is playing
    try:
        txt = subprocess.run(["pmset", "-g", "assertions"], capture_output=True, text=True, timeout=5).stdout
    except Exception:
        return None
    return int("coreaudiod" in txt)


last_front, last_snap = None, 0.0
print(f"logging to {out}", flush=True)
while True:
    name, bid = frontmost()
    if name and bid != last_front:
        sw_w.writerow([now(), name, bid]); sw_f.flush()
        last_front = bid
    if time.time() - last_snap >= SNAP_S:
        last_snap = time.time()
        ts, stats = now(), top_stats()
        on_batt, pct = battery()
        audio = audio_playing()
        for app, b, pid in running_apps():
            cpu, power = stats.get(pid, (None, None))
            sn_w.writerow([ts, app, b, pid, int(b == bid), cpu, power, on_batt, pct, audio])
        sn_f.flush()
    time.sleep(POLL_S)
