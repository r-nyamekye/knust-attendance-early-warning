# Data contract (device to model)

Files in 02_data/raw/knust/ (real) or 02_data/synthetic/knust/ (demo). The feature code refuses files with missing columns.

| File | Columns | Notes |
|---|---|---|
| taps.csv | tag_hash, session_id, tap_time, device_id, phase, battery_v | tap_time in ISO 8601 (YYYY-MM-DDTHH:MM:SS). phase is alpha, beta or measure. Only measure rows reach results |
| sessions.csv | session_id, section, week, start_time | One row per scheduled class. start_time in ISO 8601 |
| roster.csv | tag_hash, student_key, section | Consenting students only. student_key is a study code, never an index number |
| records.csv | student_key, prior_cwa, repeat_flag, quiz1_score, quiz1_week, ca_total | From the registry and lecturer, after approval. ca_total is the label source and never a feature |

The key that links tag_hash and student_key to index numbers stays in 00_admin with the data steward.
