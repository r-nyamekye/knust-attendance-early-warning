# Model card (fill after the real run)

- Model: LightGBM (100 trees, learning rate 0.1, depth 5) with Platt scaling, baseline settings, never re-tuned.
- Inputs: six week-4 features (attendance block and record block, see config.yaml). No demographic inputs.
- Output: calibrated risk and a ranked list of K students for the course advisor.
- Intended use: research on one KNUST course. The model ran silently. No student was contacted because of it.
- Not for: decisions about individual students without a human advisor. Other courses without new validation.
- Evaluation: repeated stratified 5-fold cross-validation x 10, identical folds for every rung, student bootstrap.
- Subgroups: gap by gender with intervals (CHECK sample sizes per group).
- Limits: one course, about 200 students, a single cohort. Read nulls as inconclusive unless equivalence holds.
