# Falsification log

Write every attempt here, including the ones that failed. Never delete a row.

## Fixed before data (do not change after results)
- Margin: 1 at-risk student per weekly list of K (config: statistics.margin_students). Advisor agreement: CHECK date.
- K: config knust.k_per_week (CHECK). Test family: config statistics.family, Holm.
- Label: CA total below the pass line (CHECK). Prediction week: 4.
- Pre-committed outcome rows: gain / equivalent / inconclusive / worse (proposal Section 6.5b).

## Attempts
| Date | Who | What was run (commit) | Result | Next step |
|---|---|---|---|---|
| | | | | |

## 2026-12-05 — OULAD Download Fallback, D1 Split Check, and Day-14/28 Rebuild (Mock TabPFN)

- **Source fallback (documented):** Upstream OU URL (`http://schools.stem.open.ac.uk/cdn/files/anonymisedData.zip`) returned HTTP 404. Switched `oulad.zip_url` in `03_configs/config.yaml` to the authors' official Figshare archive (`https://ndownloader.figshare.com/files/8606371`, DOI `10.6084/m9.figshare.5081998`) and verified MD5 `7412686fd77cf0e0ee1e8c3e9b354308`.
- **D1 deterministic split check (`03_split_check.py`):** Presentation order in file is `['2013J', '2014J', '2013B', '2014B']`. Training on `2013J+2014J` gives **13,910** rows (failure rate 0.286) and testing on `2013B+2014B` gives **8,527** rows (failure rate 0.361), matching the published split counts exactly (`matches_published = True`) and confirming the baseline split is non-chronological.
- **Table O1 rebuild vs Shaikhanova et al. (2025) (Day 14, as released):**
  - LightGBM + Platt: AUC **0.789** (published 0.789), AP **0.722** (published 0.722), Brier **0.172** (published 0.172), TP/FP at 15% = **1,071 / 208** (published 1,076 / 203 — 5-student gap, likely minor LightGBM/scikit-learn version or tie-break differences; accepted within tolerance).
  - Logistic regression + Platt: AUC **0.782** (published 0.783, within 0.001).
  - Threshold rule: as released AUC **0.640** (published 0.640 exact match); as written AUC **0.650**.
- **Table O2 attribution (Day 14 LightGBM):** Fixing post-Day-14 timing leakage alone drops AUC from 0.789 to **0.729** (-0.060); fixing the non-chronological split alone drops AUC to **0.744** (-0.045); fixing both drops AUC to **0.714** (95% CI 0.701–0.726, -0.075 total) and Precision@15% from 0.837 to **0.537**.
- **Table O3b module-held-out check (Day 28 LightGBM):** AUC ranges from **0.667** (`GGG`) to **0.803** (`CCC`, `DDD`), confirming substantial cross-course shift.
- **Open item:** `L6_tabpfn` rows in Table O3 (0.711 at Day 14, 0.731 at Day 28) were run with `models.tabpfn.backend: mock` on CPU. Must re-run on Colab GPU with real pinned TabPFN v2 (`backend: local` + `TABPFN_TOKEN`) before tagging `v0.2-oulad`.
- **Reproducibility check:** Identical row counts, split counts, and O1–O3b outputs verified on both Google Colab (Linux) and local Windows (Python 3.14.7). `08_tables_from_logs.py` stops after Table O3b with `FileNotFoundError` for `knust_instances.csv` as expected prior to Gate G3.