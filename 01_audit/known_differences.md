# Known differences

Anything the rebuild or the matched comparator could not match, and why. Each row goes into the paper.

| # | Item | Baseline (paper or code at c3f089a) | This study | Why |
|---|---|---|---|---|
| R1 | Exclusion | "withdrew before two weeks" (paper). Code drops every Withdrawn row | As released in the rebuild. A sensitivity row counts later withdrawers as at risk | Report the true label |
| R2 | Split | "first 70% by start date" (paper). Code: first 2 of 4 semester codes in file order | Released split for the rebuild. Chronological split for the ladder | The released split is not past-to-future |
| R3 | First-assessment score | Used whenever it exists, even if submitted after day 14 | Cutoff-first: only scores submitted by the cutoff | Post-cutoff leakage |
| R4 | Activity window | date <= 14, including pre-start days | Day 0 to the cutoff | Pre-start days are not in the window |
| R5 | Rule rung | Paper: three rules. Code: two rules | Both, scored as rankings with a tie-break | Ties make top-K undefined |
| R6 | LR C | "chosen by 5-fold CV". Code: 0.1 fixed | 0.1 fixed (mimic) | No search was run |
| R7 | Random forest | In Table 3, not in the code | Rebuilt from the paper text | No code released |
| R8 | Threshold | 85th percentile of test-set scores | K fixed before data | Test-set thresholding |
| R10 | Imputation | Median of the batch being predicted | Median fitted on training rows inside the pipeline | Small leak |
| R12 | Later cutoffs | Denominators and the completion check fixed at day 14 | All follow the cutoff | Horizon results were miscomputed |
| R13 | IMD band "10-20" | Not in the map, so median-imputed | Kept as released for both timings | Isolates timing and split in the attribution |
| M1 | Matched comparator | Same LightGBM, settings, folds, seeds, calibration and K | Feature count differs (records only) | By design: the attendance block is the claim |
| M2 | Firth regression (L3 sensitivity) | Not in the paper | Not in the starter. Add with statsmodels if time allows (CHECK) | Optional sensitivity |
| M3 | OULAD bootstrap | Paper reports no intervals | Rows resampled within module (repeat enrolments are rare in a test run) | A student-cluster bootstrap is a CHECK on real data |
