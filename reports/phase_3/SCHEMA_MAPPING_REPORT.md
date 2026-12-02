# Schema Mapping Report (Phase 3)

## 1. Adapter Coverage

- **Adapters:** `ShanghaiT1DMAdapter` (`16` sessions) and `ShanghaiT2DMAdapter` (`109` sessions) inheriting `BaseShanghaiAdapter`.
- **Sheet handling:** All `125` workbooks read via `sheet_name=0` to avoid failing on the `1` T2DM `.xlsx` file whose internal sheet tab name differs from its filename.
- **Unexpected columns detected:** `0` across all `125` files (any unexpected column encountered in future files is preserved and logged as `UNEXPECTED` rather than silently discarded).

---

## 2. Complete Raw-to-Canonical Column Mapping (`125` Sessions × `11` Columns = `1,375` Column Mappings)

| Cohort | Original Raw Header | Canonical Column | Unit Status | Unit | Files |
|---|---|---|---|---|---:|
| `T1DM` | `Date` | `timestamp` | `explicit` | `timestamp` | 16 |
| `T1DM` | `CGM (mg / dl)` | `cgm` | `explicit_header` | `mg/dL` | 16 |
| `T1DM` | `CBG (mg / dl)` | `cbg` | `explicit_header` | `mg/dL` | 16 |
| `T1DM` | `Blood Ketone (mmol / L)` | `blood_ketone` | `explicit_header` | `mmol/L` | 16 |
| `T1DM` | `Dietary intake` | `dietary_intake` | `explicit_header` | `text/g/ml` | 16 |
| `T1DM` | `饮食` | `dietary_intake_zh` | `explicit_header` | `text/g/ml` | 16 |
| `T1DM` | `Insulin dose - s.c.` | `insulin_sc` | `explicit_header` | `IU_text` | 16 |
| `T1DM` | `Non-insulin hypoglycemic agents` | `non_insulin_agents` | `explicit_header` | `mg/g_text` | 16 |
| `T1DM` | `CSII - bolus insulin (Novolin R, IU)` | `csii_bolus` | `explicit_header` | `IU` | 16 |
| `T1DM` | `CSII - basal insulin (Novolin R, IU / H)` | `csii_basal` | `explicit_header` | `IU/h` | 16 |
| `T1DM` | `Insulin dose - i.v.` | `insulin_iv` | `explicit_header` | `IU_text` | 16 |
| `T2DM` | `Date` | `timestamp` | `explicit` | `timestamp` | 109 |
| `T2DM` | `CGM (mg / dl)` | `cgm` | `explicit_header` | `mg/dL` | 107 |
| `T2DM` | `CGM ` | `cgm` | `inferred_range_unverified` | `mg/dL` | 2 |
| `T2DM` | `CBG (mg / dl)` | `cbg` | `explicit_header` | `mg/dL` | 107 |
| `T2DM` | `CBG ` | `cbg` | `inferred_unverified` | `mg/dL` | 2 |
| `T2DM` | `Blood Ketone (mmol / L)` | `blood_ketone` | `explicit_header` | `mmol/L` | 107 |
| `T2DM` | `Blood Ketone ` | `blood_ketone` | `inferred_unverified` | `mmol/L` | 2 |
| `T2DM` | `Dietary intake` | `dietary_intake` | `explicit_header` | `text/g/ml` | 109 |
| `T2DM` | `饮食` | `dietary_intake_zh` | `explicit_header` | `text/g/ml` | 107 |
| `T2DM` | `进食量` | `dietary_intake_zh` | `explicit_header` | `text/g/ml` | 2 |
| `T2DM` | `Insulin dose - s.c.` | `insulin_sc` | `explicit_header` | `IU_text` | 109 |
| `T2DM` | `Non-insulin hypoglycemic agents` | `non_insulin_agents` | `explicit_header` | `mg/g_text` | 109 |
| `T2DM` | `CSII - bolus insulin (Novolin R, IU)` | `csii_bolus` | `explicit_header` | `IU` | 106 |
| `T2DM` | `CSII - bolus insulin (Novolin R  IU)` | `csii_bolus` | `explicit_header` | `IU` | 1 |
| `T2DM` | `CSII - bolus insulin ` | `csii_bolus` | `inferred_unverified` | `IU` | 2 |
| `T2DM` | `CSII - basal insulin (Novolin R, IU / H)` | `csii_basal` | `explicit_header` | `IU/h` | 105 |
| `T2DM` | `CSII - basal insulin (Novolin R  IU / H)` | `csii_basal` | `explicit_header` | `IU/h` | 1 |
| `T2DM` | `CSII - basal insulin ` | `csii_basal` | `inferred_unverified` | `IU/h` | 2 |
| `T2DM` | `胰岛素泵基础量 (Novolin R, IU / H)` | `csii_basal` | `explicit_header` | `IU/h` | 1 |
| `T2DM` | `Insulin dose - i.v.` | `insulin_iv` | `explicit_header` | `IU_text` | 109 |

---

## 3. Documented Unit Uncertainty

Two T2DM sessions omit unit labels in their headers (`CGM `, `CBG `, `Blood Ketone `, `CSII - bolus insulin `, `CSII - basal insulin `). Their values fall cleanly inside `mg/dL` ranges (`39.6`–`468.0`), so `unit_status` is explicitly marked `"inferred_range_unverified"` rather than claiming independent documentation verification.
