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
The classification threshold is chosen on the out-of-fold predictions of the validation
folds only (maximising F1 along the precision-recall curve), never on the test set. For
the tuned logistic regression it is 0.552, close to 0.5. The F1 reported at the tuned
threshold is slightly optimistic, because the threshold is chosen and evaluated on the
same out-of-fold scores. The test set is evaluated once, with this fixed threshold.

## Tuning of Model A: update of 2026-12-15 (supersedes the numbers of 2026-12-14)

**Shared selection rule (agreed with Elif and Berrin).** The same rule for all three
models: choose the hyperparameters with the best mean PR-AUC over the 5 folds
(threshold-free). Configurations within one fold standard deviation of the best are ties;
among ties the simplest wins (smallest C; for the logistic regression, then the highest
l1_ratio, i.e. the sparsest model; this second tie-break is my proposal and still to be
confirmed). The threshold is chosen afterwards on the out-of-fold predictions, and F1 at
that threshold is the main metric between models. The earlier rule (best mean F1 at
threshold 0.5) was dropped because the best threshold differs between models.

**Result.** Best mean PR-AUC 0.670 +/- 0.007 (C = 0.01, l1_ratio = 0). 30 of the 40
configurations are within one standard deviation, so the grid barely separates them. The
rule selects C = 0.01, l1_ratio = 1 (L1).

**Chosen model, 5-fold validation (mean +/- sample std).** F1 at 0.5: 0.668 +/- 0.010;
F1 at the tuned threshold (0.552): 0.670 +/- 0.012; ROC-AUC: 0.912 +/- 0.002;
PR-AUC: 0.665 +/- 0.011. 9 of the 74 coefficients are non-zero.
## Variant without PageValues (decision D1), 2026-12-15

Same pipeline, same 5 folds and same selection rule as the model with PageValues
(best mean PR-AUC, ties within one fold standard deviation, simplest model wins).
73 features instead of 74. The test set was not used.

Selected: C = 0.01, l1_ratio = 1 (L1); 30 of the 40 configurations are within one
standard deviation of the best (PR-AUC 0.333). 10 of 73 coefficients are non-zero.
Tuned threshold: 0.557.

5-fold validation (mean +/- sample std): F1 at 0.5: 0.376 +/- 0.007; F1 at the tuned
threshold: 0.387 +/- 0.007; ROC-AUC: 0.735 +/- 0.012; PR-AUC: 0.332 +/- 0.017.
With PageValues: F1 at 0.5: 0.668; F1 tuned: 0.670; ROC-AUC: 0.912; PR-AUC: 0.665.

Reading: without PageValues PR-AUC and ROC-AUC fall by 0.33 and 0.18. The random
baseline has PR-AUC 0.156, so the model without PageValues is about 2 times better than
chance, the model with PageValues about 4 times. As decided in D1, the main result is
the one without PageValues and the one with PageValues is an upper bound. The size of the
drop shows why the decision matters, but it is not evidence of leakage: the reason for
D1 is that PageValues is probably not known while the shop still has to react.

## 17 Dec: final selection rule (D7) and rerun

Rule agreed by all three of us for all three models: best mean PR-AUC over the 5 validation folds;
configurations within one standard error (SE = sample std / sqrt(5)) of the best are ties;
among ties the simplest model wins (LR: smaller C, then higher l1_ratio; SVM: smaller C, then
smaller gamma; RF: larger min_samples_leaf, then smaller max_depth); grid-edge rule: if the chosen
value is at the border of the grid, one more value is added in that direction (validation folds
only); then the threshold is chosen on the out-of-fold scores. This is the one-standard-error
rule (Hastie, Tibshirani and Friedman, The Elements of Statistical Learning).

Implementation note: GridSearchCV reports the population std (ddof=0). For 5 folds,
SE = sample std / sqrt(5) = GridSearchCV std / 2. The report tables use the sample std (pandas).

C grid: 1e-4, 1e-3, 3e-3, 1e-2, 1e-1, 1, 10, 100, 1000 (the grid already started below 0.01).

### With PageValues (supersedes the 15 Dec numbers)
- Best mean PR-AUC 0.670, SE 0.0033, limit 0.667, 7 of 45 configurations tie.
- Chosen: C=0.01, l1_ratio=0.25 (ElasticNet).
- Validation folds: F1 at 0.5 0.667 ± 0.015; F1 at tuned threshold 0.668 ± 0.012 (threshold 0.553);
  ROC-AUC 0.916 ± 0.003; PR-AUC 0.668 ± 0.010.
- 22 of 74 coefficients non-zero. The result is within one std of the previous L1 model
  (F1 0.670), but ElasticNet keeps correlated variables together (e.g. ExitRates and
  BounceRates), so individual coefficients depend on the selection rule.

### Without PageValues (D1)
- Best mean PR-AUC 0.333, SE 0.0068, limit 0.327, 9 of 45 configurations tie.
- Chosen: C=0.01, l1_ratio=1.0 (L1), unchanged with the SE rule; 10 of 73 coefficients non-zero.
- Validation folds: F1 at 0.5 0.376 ± 0.007; F1 at tuned threshold 0.387 ± 0.007 (threshold 0.557);
  ROC-AUC 0.735 ± 0.012; PR-AUC 0.332 ± 0.017.

| Metric (validation folds) | With PageValues | Without PageValues | Difference |
|---|---|---|---|
| F1 at 0.5 | 0.667 | 0.376 | -0.291 |
| F1 at tuned threshold | 0.668 | 0.387 | -0.281 |
| ROC-AUC | 0.916 | 0.735 | -0.181 |
| PR-AUC | 0.668 | 0.332 | -0.336 |

Note: the F1 at the tuned threshold is slightly optimistic, because the threshold is chosen and
evaluated on the same out-of-fold scores. Odds ratios are per +1 SD of the scaled variable (for
PageValues: per +1 SD of log(1+PageValues)); month odds ratios have no reference category.

## 19 Dec: temporal split (D2) and error analysis of the logistic regression

### Temporal split (D2)
- Training on February-November (8,405 sessions, 16.1% buyers), validation on December (1,359
  sessions, 12.7% buyers = PR-AUC of a random classifier). Only train_idx is used, the test set
  is not touched. Month is dropped (December never occurs in the training months).
- Hyperparameters: the ones chosen by the shared 5-fold rule for each variant (not retuned);
  threshold fixed at 0.5. For a fair comparison the same models (without Month) were also run
  on the 5 shared random folds.

| Metric | With PageValues, random folds | With PageValues, December | Without PageValues, random folds | Without PageValues, December |
|---|---|---|---|---|
| F1 at 0.5 | 0.666 | 0.626 | 0.369 | 0.304 |
| ROC-AUC | 0.897 | 0.894 | 0.723 | 0.715 |
| PR-AUC | 0.655 | 0.625 | 0.293 | 0.228 |

- ROC-AUC stays within 0.01 of the random-fold value. PR-AUC and F1 fall mostly because December
  has a lower purchase rate (12.7% vs about 16%), which lowers precision for the same ranking.
- Limits: one validation month with about 170 buyers, no confidence interval, parameters and
  threshold not retuned.

### Error analysis (validation folds, out-of-fold predictions, threshold maximizing F1)
- With PageValues: TP 1167, FN 359, FP 800, TN 7438 (recall 0.765, precision 0.593).
  83.6% of the missed buyers have PageValues = 0 (no true positive has); false alarms have
  PageValues > 0 (99.9%), are mostly returning visitors and browse long.
- Without PageValues: TP 952, FN 574, FP 2446, TN 5792 (recall 0.624, precision 0.280).
  The model mostly detects long sessions in November and misses short purchases elsewhere.
- Descriptive only (no causal claims); the F1 threshold is chosen on the same predictions, so it
  is slightly optimistic. Files: results/logreg_temporal_split.csv and
  results/logreg_error_profile_*.csv.