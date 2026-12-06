#!/usr/bin/env python3
"""Extract (and sanitize) our own macOS usage + energy history into training-sets/<folder>/.

Reads two databases macOS already keeps; no logger needs to be running:
  Screen Time  ~/Library/Application Support/Knowledge/knowledgeC.db   (/app/usage, ~4 weeks)
  powerlog     /private/var/db/powerlog/Library/BatteryLife/CurrentPowerlog.PLSQL
               + Archives/*.PLSQL.gz                                   (~7-10 days)
Both are readable by a normal user on recent macOS (if not, grant the terminal Full Disk Access).

Writes app_usage.csv, app_energy.csv and battery.csv (charge level, voltage, current, plugged in;
used by battery_check.py). Only bundle IDs, timestamps and numeric energy/battery counters are kept: no URLs, window titles,
device names, hostnames, usernames or process names. Rows are MERGED into the existing CSVs
(deduplicated), so running this every few days grows the dataset beyond macOS's retention.

Standard library only, so it runs with the stock python3:
    python3 extract_mac.py training-sets/mac-sanitized          # Pranet's Mac
    python3 extract_mac.py training-sets/mac-sanitized-rex      # Rex's Mac
"""
import csv, glob, gzip, os, shutil, sqlite3, sys, tempfile
from datetime import datetime, timezone

APPLE_EPOCH = 978307200  # Core Data timestamps count from 2001-01-01
KNOWLEDGE = os.path.expanduser("~/Library/Application Support/Knowledge/knowledgeC.db")
POWERLOG_DIR = "/private/var/db/powerlog/Library/BatteryLife"
USAGE_COLS = ["bundle_id", "start_unix", "end_unix"]
ENERGY_COLS = ["unix_ts", "bundle_id", "cpu_time_s", "cpu_cycles", "energy", "gpu_energy_nj", "ane_energy_nj"]
BATTERY_COLS = ["unix_ts", "level", "voltage_mv", "amperage_ma", "instant_amperage_ma", "external_connected"]


def snapshot(db, tmp):
    """Copy a live sqlite db (+ its -wal/-shm) so we can read it without touching the original."""
    base = os.path.join(tmp, os.path.basename(db))
    for suffix in ("", "-wal", "-shm"):
        if os.path.exists(db + suffix):
            shutil.copyfile(db + suffix, base + suffix)
    return base


def read_usage(tmp):
    con = sqlite3.connect(snapshot(KNOWLEDGE, tmp))
    rows = con.execute(
        """SELECT ZVALUESTRING, CAST(ZSTARTDATE + ? AS INTEGER), CAST(ZENDDATE + ? AS INTEGER)
           FROM ZOBJECT
           WHERE ZSTREAMNAME = '/app/usage' AND ZVALUESTRING IS NOT NULL
             AND ZSOURCE IS NULL            -- this Mac only, not sessions synced from other devices
             AND ZENDDATE >= ZSTARTDATE""", (APPLE_EPOCH, APPLE_EPOCH)).fetchall()
    con.close()
    return [(b, str(s), str(e)) for b, s, e in rows]


def read_powerlog_db(path):
    """(app energy rows, battery sample rows) from one powerlog database."""
    con = sqlite3.connect(path)
    energy = con.execute(
        """SELECT CAST(timestamp AS INTEGER), BundleId, ROUND(cpu_time, 3), cpu_cycles, energy,
                  gpu_energy_nj, ane_energy_nj
           FROM PLCoalitionAgent_EventInterval_CoalitionInterval
           WHERE BundleId IS NOT NULL AND BundleId != ''""").fetchall()
    try:   # ~1 sample per minute: charge level, voltage (mV), current (mA, negative = discharging)
        battery = con.execute(
            """SELECT CAST(timestamp AS INTEGER), Level, Voltage, Amperage, InstantAmperage, ExternalConnected
               FROM PLBatteryAgent_EventBackward_Battery""").fetchall()
    except sqlite3.OperationalError:   # desktop Macs have no battery table
        battery = []
    con.close()
    fmt = lambda rows: [tuple("" if v is None else str(v) for v in r) for r in rows]
    return fmt(energy), fmt(battery)


def read_powerlog(tmp):
    energy, battery = read_powerlog_db(snapshot(os.path.join(POWERLOG_DIR, "CurrentPowerlog.PLSQL"), tmp))
    for gz in sorted(glob.glob(os.path.join(POWERLOG_DIR, "Archives", "*.PLSQL.gz"))):
        out = os.path.join(tmp, os.path.basename(gz)[:-3])
        with gzip.open(gz, "rb") as fi, open(out, "wb") as fo:
            shutil.copyfileobj(fi, fo)
        try:
            e, b = read_powerlog_db(out)
            energy += e; battery += b
        except sqlite3.DatabaseError as ex:  # an archive from an older schema: skip it
            print(f"  skipped {os.path.basename(gz)}: {ex}")
        os.remove(out)
    return energy, battery


def merge(path, header, new_rows, sort_key):
    """Union of the rows already in `path` and `new_rows` (exact duplicates removed)."""
    old = []
    if os.path.exists(path):
        with open(path, newline="") as f:
            r = csv.reader(f)
            assert next(r) == header, f"unexpected header in {path}"
            old = [tuple(x) for x in r]
    rows = sorted(set(old) | set(new_rows), key=sort_key)
    with open(path, "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(header)
        w.writerows(rows)
    return len(old), len(rows)


def day(ts):
    return datetime.fromtimestamp(int(ts), timezone.utc).strftime("%Y-%m-%d")


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    folder = sys.argv[1]
    os.makedirs(folder, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        usage = read_usage(tmp)
        energy, battery = read_powerlog(tmp)
    for name, header, rows, key in [
        ("app_usage.csv", USAGE_COLS, usage, lambda r: (int(r[1]), r[0])),
        ("app_energy.csv", ENERGY_COLS, energy, lambda r: (int(r[0]), r[1])),
        ("battery.csv", BATTERY_COLS, battery, lambda r: int(r[0]))]:
        before, after = merge(os.path.join(folder, name), header, rows, key)
        tcol = 1 if name == "app_usage.csv" else 0
        span = f"{day(min(r[tcol] for r in rows))} .. {day(max(r[tcol] for r in rows))}" if rows else "none"
        print(f"{name}: read {len(rows)} rows from this Mac ({span}); {before} -> {after} rows on disk")


if __name__ == "__main__":
    main()
