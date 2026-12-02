# Data Preprocessing Report (Phase 3)

## 1. Pipeline Rules Enforced

1. Raw Excel files under `data/raw/` were accessed strictly read-only.
2. Missing CGM readings (`13` rows) were preserved as `NaN` with `cgm_status="missing"` and audited—never replaced with `0`.
3. Valid sensor-floor observations (`39.6 mg/dL`: `156` T1DM, `329` T2DM = `485` total) were preserved with `cgm_status="sensor_floor"` and `cgm_is_sensor_floor=True`.
4. No interpolation was applied across missing readings or recording gaps.
5. No rows were silently dropped; all flagged/excluded events are recorded in `data/interim/cleaning_audit_log.csv`.

---

## 2. Before vs. After Preprocessing Counts

| Metric | Before Cleaning (`validation_before_cleaning.csv`) | After Cleaning & Alignment |
|---|---:|---:|
| Total Sessions Loaded | `125` (`16` T1DM, `109` T2DM) | `125` |
| Total Rows | `128,170` (`15,695` T1DM, `112,475` T2DM) | `128,170` (zero rows silently deleted) |
| Missing / Invalid Timestamps | `0` / `0` | `0` / `0` |
| Duplicate Timestamps | `0` | `0` |
| Missing CGM Readings (`NaN`) | `13` (all in T2DM) | `13` preserved as `NaN` (`segment_id = -1`, excluded from windows/targets) |
| Non-Numeric / Implausible CGM (`<20` or `>600` mg/dL) | `0` / `0` | `0` / `0` |
| Sensor-Floor CGM Readings (`39.6 mg/dL`) | `485` (`156` T1DM, `329` T2DM) | `485` preserved (`cgm_status = "sensor_floor"`) |
| Valid Non-Missing CGM Readings | `128,157` (`15,695` T1DM, `112,462` T2DM) | `128,157` |
| Anomalous `CSII - bolus` (`acarbose 50 mg`) | `1` non-numeric cell | Excluded from numeric dose (`csii_bolus_present_flag = 0`, status `anomalous_medication`) |
| Non-Numeric `CSII` Suspend Events | `14` (`2` bolus T1DM, `10` basal T1DM, `2` basal T2DM) | Flagged via `insulin_suspend_flag = 1`, excluded from numeric dose |
| Stray `Insulin dose - i.v.` Header Cell | `1` cell in T2DM | Excluded from numeric dose (`insulin_iv_present_flag = 0`, status `stray_header`) |

---

## 3. Interim & Processed Artifacts Generated (Git-Ignored)

- `data/interim/schema_mappings.csv`, `validation_before_cleaning.csv`, `cleaning_audit_log.csv`
- `data/interim/meal_events.csv`, `insulin_events.csv`, `medication_events.csv`
- `data/interim/timestamp_alignment_stats.csv`, `patient_splits.csv`
- `data/interim/model_a_aligned.csv`, `model_b_full_aligned.csv`, `model_b_matched_aligned.csv`
- `data/processed/{model_a_full,model_a_matched,model_b_matched}/{train,val,test}.npz`, `metadata.csv`, `manifest.json`
