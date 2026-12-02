# Insulin & Oral Medication Parsing Report (Phase 3 — Updated in Phase 3.1)

> [!NOTE]
> **Updated in Phase 3.1:** Subcutaneous insulin formulations (`1,215` valid component events across `14` formulations) and oral medications (`3,174` component events across `15` entries) are now parsed individually without summing or unit conversion. See [INSULIN_REPRESENTATION_REPORT.md](file:///d:/OneDrive/Desktop/glucose%20prediction/reports/phase_3_1/INSULIN_REPRESENTATION_REPORT.md) and [MEDICATION_REPRESENTATION_REPORT.md](file:///d:/OneDrive/Desktop/glucose%20prediction/reports/phase_3_1/MEDICATION_REPRESENTATION_REPORT.md).

## 1. Parsing Policy

Implemented in [insulin_parser.py](file:///d:/OneDrive/Desktop/glucose%20prediction/src/data/insulin_parser.py) and [medication_parser.py](file:///d:/OneDrive/Desktop/glucose%20prediction/src/data/medication_parser.py):
- Subcutaneous (`sc`), CSII bolus (`csii_bolus`), CSII basal (`csii_basal`), intravenous (`iv`), and non-insulin oral medications (`non_insulin_agents`) are parsed independently.
- Explicit numeric `0` / `0.0` entries are preserved as `confirmed_zero` with `*_confirmed_zero_flag = 1`, strictly separate from `missing` (`NaN`, `*_present_flag = 0`).
- `45` T2DM sessions without valid insulin records retain `session_has_any_insulin_log = 0` and are **never** assumed to have confirmed zero insulin.

---

## 2. Verified Insulin Parsing Breakdown

| Cohort | Insulin Type | `valid_numeric` / `valid_freetext_parsed` | `confirmed_zero` (`0`) | `suspend_event` | `anomalous_medication` | `stray_header` | Missing (`NaN`) | Unit |
|---|---|---:|---:|---:|---:|---:|---:|---|
| `T1DM` | `sc` | 371 | 0 | 0 | 0 | 0 | 15,324 | `IU` |
| `T1DM` | `csii_bolus` | 217 | 4 | 2 | 0 | 0 | 15,472 | `IU` |
| `T1DM` | `csii_basal` | 372 | 13 | 10 | 0 | 0 | 15,300 | `IU/h` |
| `T1DM` | `iv` | 19 | 0 | 0 | 0 | 0 | 15,676 | `IU` |
| `T2DM` | `sc` | 828 | 0 | 0 | 0 | 0 | 111,647 | `IU` |
| `T2DM` | `csii_bolus` | 535 | 19 | 0 | 1 | 0 | 111,920 | `IU` |
| `T2DM` | `csii_basal` | 1,083 | 4 | 2 | 0 | 0 | 111,386 | `IU/h` |
| `T2DM` | `iv` | 9 | 0 | 0 | 0 | 1 | 112,465 | `IU` |

### Documented Anomalies Investigated
1. **`acarbose 50 mg` in `CSII - bolus` (`1` row in T2DM):** Classified as `anomalous_medication`, excluded from `csii_bolus_iu` (`csii_bolus_present_flag = 0`), original text retained in `insulin_events.csv`.
2. **Stray header `'CSII - basal insulin (Novolin R, IU / H)'` in `Insulin dose - i.v.` (`1` row in T2DM):** Classified as `stray_header`, excluded from `insulin_iv_iu` (`insulin_iv_present_flag = 0`).
3. **Insulin suspension events (`14` total):** `"temporarily suspend insulin delivery"` (`2` T1DM bolus, `10` T1DM basal, `2` T2DM basal) captured via `insulin_suspend_flag = 1`, separate from confirmed numerical `0`.

---

## 3. Non-Insulin Oral Hypoglycemic Medications

- `T1DM`: `144` non-empty rows -> `144` `parsed_dose` (`mg` normalized), `0` unparsed.
- `T2DM`: `2,171` non-empty rows -> `2,171` `parsed_dose` (`mg` normalized), `0` unparsed.
- **Total:** `2,315 / 2,315` (`100%`) parsed unambiguously (`mg`/`g`/`ug` normalized to `oral_agent_dose_mg`).
