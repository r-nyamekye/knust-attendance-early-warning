# Crosswalk: OULAD activity to KNUST attendance

| Crosswalk feature | OULAD (cutoff-first) | KNUST (week 4) |
|---|---|---|
| xw_active_ratio | active days in 0..cutoff / (cutoff + 1) | sessions attended / sessions held |
| xw_recency_frac | days since last activity / (cutoff + 1) | days since last attended session / days elapsed |
| xw_longest_gap_frac | longest run of inactive days / (cutoff + 1) | longest absence streak / sessions held |
| xw_completed_first | first assessment submitted by the cutoff | quiz 1 known by week 4 |
| xw_score_norm | score / 100, or -1 if none by the cutoff | quiz 1 score / 100, or -1 if none by week 4 |

Out of the transfer comparison (no valid counterpart): click counts, IMD, education level, credit load.
KNUST-only features: punctuality (minutes late), prior CWA.
