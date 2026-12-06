# Sanitized macOS data
Derived from macOS powerlog and Screen Time (knowledgeC); no URLs, device names, hostnames or usernames.
Timestamps are Unix epoch seconds (UTC). Join on `bundle_id`.
- `app_energy.csv`: per-app interval energy (powerlog CoalitionInterval; ~5 min rows; Sep 16-17, Oct 23-Nov 1 and Nov 29-Dec 6 2026). Columns: unix_ts, bundle_id, cpu_time_s, cpu_cycles, energy, gpu_energy_nj, ane_energy_nj.
- `app_usage.csv`: foreground sessions (knowledgeC `/app/usage`; Oct 3-Nov 1 and Nov 9-Dec 6 2026; Nov 2-8 had already aged out of Screen Time). Columns: bundle_id, start_unix, end_unix.
- `battery.csv`: battery samples (~1/min; Nov 30-Dec 6 2026). Columns: unix_ts, level (%), voltage_mv, amperage_ma, instant_amperage_ma (negative = discharging), external_connected.

Refresh with `python3 extract_mac.py training-sets/mac-sanitized` (merges new rows, keeps old ones).
