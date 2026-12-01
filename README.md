# Week-4 early warning with device-logged class attendance (KNUST)

Starter repository for a capacity-aware early-warning study. It rebuilds a published OULAD pipeline
(Shaikhanova et al., 2025, https://doi.org/10.3390/bdcc9110297) as released and cutoff-first, then tests
whether class attendance logged by an offline ESP32 device helps a course advisor reach more at-risk
students at week 4, within the advisor's weekly capacity K.

Owners (CHECK): Richard (OULAD rebuild and ladder), Drusilla (scorer, statistics, null plan),
Ramessah (device), Nigel (permissions, consent, field, data steward).

## Quick start (demo, no data, no keys, no cost)

```
pip install -r requirements.txt
python -m pytest -q
python run_demo.py
```

Every demo table and figure says **SYNTHETIC DEMO DATA - not a result**. Delete demo outputs before
the real run: `python 04_src/10_release_check.py --clean-demo`. Full steps are in Appendix A: Testbed Guide.

## Steps

| Step | Script | Output | Table or figure | RQ |
|---|---|---|---|---|
| 0 | 04_src/00_check_env.py | screen | none | none |
| 1 | 04_src/01_get_data.py | 02_data/raw (OULAD, MD5 checked) | none | RQ2 |
| demo | 04_src/make_demo_data.py | 02_data/synthetic | none | none |
| 2 | 04_src/02_prepare_oulad.py | 02_data/processed/oulad_*.csv | none | RQ2 |
| 3 | 04_src/03_split_check.py | 01_audit/split_check.csv | none (D1 check) | RQ2 |
| 4 | 04_src/04_oulad_ladder.py | 05_experiments/logs/oulad_instances.csv | O1, O2, O3, O3b | RQ2 |
| 5 | 04_src/05_prepare_knust.py | 02_data/processed/knust_week*.csv | K1 | RQ1 |
| 6 | 04_src/06_knust_ladder.py | 05_experiments/logs/knust_instances.csv | K2, K2b, O4 | RQ1, RQ2 |
| 7 | 04_src/07_positive_control.py | 06_results/tables/positive_control.csv | supplement | RQ1 |
| 8 | 04_src/08_tables_from_logs.py | 06_results/tables, 06_results/figures | all tables, K3a, K3b, O4 | RQ1, RQ2 |
| 9 | 04_src/09_integrity_report.py | 06_results/tables/integrity_report.csv | supervisor only | none |
| 10 | 04_src/10_release_check.py | release/SHA256SUMS | none | none |

Shared modules: `scorer.py` (the one scorer), `stats.py` (bootstrap, corrected resampled t-test, TOST, Holm),
`models.py`, `rules.py`, `features_oulad.py`, `features_knust.py`, `analysis.py`, `common.py`.
All settings live in `03_configs/config.yaml`. No script hard-codes a setting.

## Rules
- Never commit data, consent forms, the hash key or tokens. The .gitignore blocks them, so do not force it.
- Never send participant data or records to an AI tool. Log every AI use in 07_docs/AI_USE_LOG.md.
- Never invent, edit, copy or top up taps, records or labels. The integrity report makes it visible.
- The margin, K, the test family and the label are fixed before data. Never change them after results.
- The repository is public while you build and analyse, private once results are final, and public again
  when the editor asks or at acceptance (with a Zenodo release).

## Data and licences
- OULAD: CC-BY 4.0, fetched at run time from the Open University page. Cite Kuzilek, Hlosta and Zdrahal (2017).
- KNUST data: collected with consent and permission. Never in this repository.
- Code and firmware: MIT (see LICENSE).
