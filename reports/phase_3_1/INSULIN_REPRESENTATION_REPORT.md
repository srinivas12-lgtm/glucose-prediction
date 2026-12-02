# Insulin Representation Report (Phase 3.1)

## 1. Formulation- & Route-Preserving Representation

Implemented in [insulin_parser.py](file:///d:/OneDrive/Desktop/glucose%20prediction/src/data/insulin_parser.py) and `InsulinEvent` ([schema.py](file:///d:/OneDrive/Desktop/glucose%20prediction/src/data/schema.py)):
- Multi-drug subcutaneous cells (e.g., `"Humulin R, 2 IU, insulin degludec, 12 IU"`, `"insulin detemir, 6 IU; Novolin R, 4 IU"`) are split into separate `InsulinEvent` records — **never** summed into one `IU` total.
- Source formatting quirks handled transparently: `"insulin glarigine"` (mapped to `insulin_glargine`) and `\xa0` non-breaking space in `"insulin\xa0glargine"`.
- Unrecognized formulations are assigned `insulin_type="unknown"` (`event_status="unknown_formulation"`), preserved in `insulin_events.csv`, and excluded from numeric Model B inputs.
- Confirmed `0` / `0.0` doses are preserved (`confirmed_zero`) distinctly from `missing` (`NaN`) and `suspend_event` (`"temporarily suspend insulin delivery"`).

---

## 2. Verified Insulin Event Breakdown (`data/interim/insulin_events.csv`, `3,518` Non-Missing Events)

| Cohort | Route | Canonical Formulation (`insulin_type`) | Event Status | Unit | Count |
|---|---|---|---|---|---:|
| `T1DM` | `csii_basal` | `novolin_r` | `valid_numeric` / `confirmed_zero` / `suspend_event` | `IU/h` | `372` / `13` / `10` |
| `T1DM` | `csii_bolus` | `novolin_r` | `valid_numeric` / `confirmed_zero` / `suspend_event` | `IU` | `217` / `4` / `2` |
| `T1DM` | `iv` | `novolin_r` | `valid_freetext_parsed` | `IU` | `19` |
| `T1DM` | `sc` | `novolin_r` (`156`), `humulin_r` (`76`), `insulin_degludec` (`39`), `gansulin_r` (`38`), `insulin_detemir` (`35`), `insulin_glargine` (`18`), `novolin_30r` (`7`), `novolin_50r` (`4`) | `valid_freetext_parsed` | `IU` | `373` (across `371` rows) |
| `T2DM` | `csii_basal` | `novolin_r` | `valid_numeric` / `confirmed_zero` / `suspend_event` | `IU/h` | `1,083` / `4` / `2` |
| `T2DM` | `csii_bolus` | `novolin_r` | `valid_numeric` / `confirmed_zero` | `IU` | `535` / `19` |
| `T2DM` | `csii_bolus` | `unknown` (`acarbose 50 mg`) | `anomalous_medication` | `NaN` | `1` (excluded from numeric features) |
| `T2DM` | `iv` | `novolin_r` | `valid_freetext_parsed` | `IU` | `9` |
| `T2DM` | `iv` | `unknown` (`CSII - basal insulin (Novolin R, IU / H)`) | `stray_header` | `NaN` | `1` (excluded from numeric features) |
| `T2DM` | `sc` | `insulin_aspart_70_30` (`234`), `insulin_degludec` (`139`), `novolin_30r` (`86`), `humulin_70_30` (`75`), `insulin_detemir` (`66`), `novolin_r` (`64`), `insulin_glulisine` (`42`), `insulin_aspart` (`38`), `insulin_glargine` (`37`), `gansulin_r` (`31`), `gansulin_40r` (`28`), `scilin_m30` (`2`) | `valid_freetext_parsed` | `IU` | `842` (across `828` rows) |

- **Unknown / unparsed `s.c.` formulations:** `0`.
