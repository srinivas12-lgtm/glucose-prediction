# Timestamp Alignment & Missingness Report (Phase 3)

## 1. Timestamp Policy

Implemented in [timestamps.py](file:///d:/OneDrive/Desktop/glucose%20prediction/src/data/timestamps.py):
- Original timestamps are preserved and sorted chronologically per session.
- Sampling intervals (`delta_minutes`) are computed directly from consecutive actual timestamps.
- No blind resampling into an assumed complete grid is performed, and no interpolation is performed across gaps or missing CGM readings.
- Contiguous `segment_id` blocks break whenever `delta_minutes > 15.05` (`long_gap`), `delta_minutes < 14.95` (`short_irregular`), `cgm_mg_dl` is missing (`NaN`), or a timestamp is invalid/duplicate.
- Forecast targets at `+30` min and `+60` min are matched strictly via **actual timestamps** (`t + horizon ± 0.5 min`) **within the same `segment_id`**, never by blind row-offset indexing (`+2` / `+4`).

---

## 2. Verified Alignment Statistics

| Cohort | Total Rows | Exact `900.000s` Intervals | Sub-Second Jitter (`<=0.05m`) | Long Gaps (`>15.05m`) | Contiguous Segments | Aligned `30m` Targets | Aligned `60m` Targets | Both `30m` & `60m` Aligned | Rejected `30m` / `60m` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `T1DM` | 15,695 | 15,678 | 0 | 1 | 17 | 15,661 | 15,627 | 15,627 | 34 / 68 |
| `T2DM` | 112,475 | 112,342 | 13 | 11 | 120 | 112,223 | 111,985 | 111,985 | 239 / 477 |
| **Total** | **128,170** | **128,020** | **13** | **12** | **137** | **127,884** | **127,612** | **127,612** | **273 / 545** |

- **Non-grid target handling:** Any anchor whose `t + 30 min` or `t + 60 min` crosses a gap (`17.001`–`60.0` min), hits the `13`-row missing CGM block (`segment_id = -1`), or falls within the final 60 minutes of a segment is marked `unaligned_or_crosses_gap` (`target = NaN`) and excluded from supervised sequence generation. No silent time substitution is performed.
