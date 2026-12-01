# Release checklist

- [ ] Demo outputs deleted (python 04_src/10_release_check.py --clean-demo) before the real run
- [ ] All tests pass (python -m pytest -q)
- [ ] Positive control PASS on the real data before any null is read
- [ ] Every table in the paper made by 04_src/08_tables_from_logs.py from 05_experiments/logs
- [ ] Settings file frozen and tagged before data (git tag v0.1-prereg)
- [ ] python 04_src/10_release_check.py passes: no data, no secrets, no Gmail-blocked file types
- [ ] release/SHA256SUMS regenerated for the tagged version
- [ ] Licences: code MIT, firmware MIT, OULAD fetched at run time (CC-BY 4.0), no third-party data committed
- [ ] README maps each table and figure to its script and log file
- [ ] Zenodo archive and DOI at acceptance
