# online-shoppers-purchase-intention
## Team decisions (15 December 2026, before any test-set evaluation)

- **D1 – PageValues.** The main feature set excludes `PageValues`; results with it are reported as an upper bound. Reason: availability. `PageValues` is probably not known while the shop still has to react. This is not a claim of leakage.
- **D2 – Temporal variant.** Train on Feb–Nov, test on Dec. `Month` is dropped in this variant because December never occurs in training (its one-hot columns would be all zeros). The base rate differs (16.1% train vs 12.7% Dec; PR-AUC baseline 0.127) and is discussed when interpreting results.
- **D3 – Metrics.** We report F1 at threshold 0.5 and at the tuned threshold, plus precision, recall, ROC-AUC and PR-AUC. The primary metric between our three models is F1 at the tuned threshold. ROC-AUC is mainly used for comparison with the literature.
- **D4 – Variation.** Cross-validation results are given as mean ± sample std over the 5 folds. The test set is used once, at the end, with bootstrap 95% confidence intervals.
- **D5 – Seed and splits.** Seed 45 for everything. All models use `data/splits.json`: 12,205 rows after removing 125 duplicates; train 9,764 (1,526 buyers), test 2,441 (382 buyers); 5 stratified folds.
- **D6 – Workflow.** No pushes to `main`; all changes go through pull requests. No W&B keys in the repository. Exact package versions are pinned in `requirements.txt` (Python 3.13, scikit-learn 1.9.1), and every notebook checks the scikit-learn version.
