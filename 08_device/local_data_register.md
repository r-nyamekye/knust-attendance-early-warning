# Local data use register (fill before any data arrive)

| Dataset | Kind (S system, U user-end, L label) | Script | Only role | Table it feeds | Allowed users |
|---|---|---|---|---|---|
| taps.csv (phase measure) | U | 04_src/05_prepare_knust.py | KNUST test data for the attendance block | K1, K2 | Data steward runs. Group sees features only |
| taps.csv (enrol, alpha, beta) | U | 08_device/tools/enrol_to_roster.py, integrity report | Roster building and device checks. Never results | none | Data steward |
| health.csv | S | read by hand into the build and field logs | Device report (completeness, uptime, heat) | Device appendix | Device lead |
| records.csv | L | 04_src/05_prepare_knust.py | Label (CA result) and record features | K1, K2 | Data steward, after HuSSREC approval |
| roster.csv and issue list | link | 08_device/tools/enrol_to_roster.py | Links tags to study codes | none | Data steward only. Issue list stays in 00_admin |
