# Decisions log

## 2026-12-13
- Seed: 45 (agreed with Elif), used for every random_state.
- Data: fetch_ucirepo(id=468), then drop_duplicates() and reset_index(drop=True). Result: 12,205 sessions, 1,908 buyers (15.6%).
- Splits: train/test indices and folds are loaded from data/splits.json (made by Elif). No own splits for reported results.
- Month check for D2 (temporal split): December has 1,706 sessions and 12.7% buyers (216 buyers); the other months have 16.1% buyers (1,692 buyers). December is not in the training months of the temporal experiment.