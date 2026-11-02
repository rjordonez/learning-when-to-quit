# Sanitized macOS data
Derived from macOS powerlog and Screen Time (knowledgeC); no URLs, device names, hostnames or usernames.
Timestamps are Unix epoch seconds (UTC). Join on `bundle_id`.
- `app_energy.csv`: per-app interval energy (powerlog CoalitionInterval; ~5 min rows; Sep 16-17 and Oct 23-Nov 1 2026). Columns: unix_ts, bundle_id, cpu_time_s, cpu_cycles, energy, gpu_energy_nj, ane_energy_nj.
- `app_usage.csv`: foreground sessions (knowledgeC `/app/usage`; Oct 3-Nov 1 2026). Columns: bundle_id, start_unix, end_unix.
