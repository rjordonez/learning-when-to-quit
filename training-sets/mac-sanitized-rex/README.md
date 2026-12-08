# Sanitized macOS data (second Mac)
Derived from macOS powerlog and Screen Time (knowledgeC); no URLs, device names, hostnames or usernames.
Timestamps are Unix epoch seconds (UTC). Join on `bundle_id`.
- `app_energy.csv`: per-app interval energy (powerlog CoalitionInterval; ~5 min rows; Oct 26-Nov 1 and Nov 21-Dec 7 2026). Columns: unix_ts, bundle_id, cpu_time_s, cpu_cycles, energy, gpu_energy_nj, ane_energy_nj.
- `battery.csv`: per-minute battery samples (Nov 21-Dec 7 2026). Columns: unix_ts, level, voltage_mv, amperage_ma, instant_amperage_ma, external_connected.
- `app_usage.csv`: foreground sessions (knowledgeC `/app/usage`; Oct 2-Nov 1 and Nov 16-Dec 7 2026; Nov 2-15 aged out before re-extraction). Columns: bundle_id, start_unix, end_unix.

Refresh on Rex's Mac with `python3 extract_mac.py training-sets/mac-sanitized-rex` (merges new rows, keeps old ones).
