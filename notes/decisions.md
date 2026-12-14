# Decisions log

## 2026-12-13
- Seed: 45 (agreed with Elif), used for every random_state.
- Data: fetch_ucirepo(id=468), then drop_duplicates() and reset_index(drop=True). Result: 12,205 sessions, 1,908 buyers (15.6%).
- Splits: train/test indices and folds are loaded from data/splits.json (made by Elif). No own splits for reported results.
- Month check for D2 (temporal split): December has 1,706 sessions and 12.7% buyers (216 buyers); the other months have 16.1% buyers (1,692 buyers). December is not in the training months of the temporal experiment.

## Tuning of Model A (regularized logistic regression)

**Date:** 2026-12-14

**Protocol.** Hyperparameters are tuned only on the 5 shared folds of the training part
(`splits.json`, seed 45). The test set is not used. `GridSearchCV` is run with `refit=False`
so that no model is ever refitted on data containing the test rows.

**Grid.** `C` in {1e-4, 1e-3, 1e-2, 1e-1, 1, 10, 100, 1000} and
`l1_ratio` in {0, 0.25, 0.5, 0.75, 1} (0 = L2, 1 = L1, in between = ElasticNet).
The deprecated `penalty` parameter is not used (scikit-learn 1.9.1).
`class_weight="balanced"`, solver `saga`, `max_iter=5000`.

**Selection criterion (fixed before looking at the test set).** Main metric: mean F1 of the
purchase class over the 5 validation folds. Differences smaller than the standard deviation
across folds (about 0.01) are treated as ties, because they are not larger than the
fold-to-fold variation.

**Result.** Best mean F1 (0.669 +/- 0.011) at `C = 0.01`, `l1_ratio = 0.5` (ElasticNet).
The best combinations for each penalty type are within 0.005 F1 of each other
(L2 0.664, ElasticNet 0.667-0.669, L1 0.668), so no penalty type is clearly better.
`C = 0.01` is inside the grid, not at its border.

**Tuned model, 5-fold validation (mean +/- std).**
F1 at 0.5: 0.669 +/- 0.013; F1 at the tuned threshold (0.483): 0.670 +/- 0.010;
ROC-AUC: 0.915 +/- 0.003; PR-AUC: 0.667 +/- 0.010.
Baseline before tuning (C = 1, L2): F1 at 0.5 = 0.646, ROC-AUC = 0.917, PR-AUC = 0.666.
Tuning improves F1 at 0.5 by about 0.02, but ROC-AUC and PR-AUC stay the same.

**Note on standard deviations.** `GridSearchCV` reports the population standard deviation
(divides by 5), while the tables printed from `pandas` use the sample standard deviation
(divides by 4). The values for the tuned model (0.013 for F1 at 0.5) use the sample
standard deviation; in the report we will always use the sample standard deviation.
**Threshold.**