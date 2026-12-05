# Data contract between notebooks

Every notebook reads and writes these files **with exactly these names and
columns**, so the work of the five members plugs together without changes.
If you need to change something here, tell the team first.

## Shared constants (top cell of every notebook)

| Name | Value | Meaning |
|---|---|---|
| `KEY` | `id_student, code_module, code_presentation` | one row = one enrollment |
| `PREDICTION_DAY` | `28` | end of week 4 (days since module start) |
| `RANDOM_STATE` | `42` | every split / model seed |
| `ALERT_BUDGET` | `0.10` | top 10 % of test enrollments are flagged |

## Pipeline

```
data/raw/*.csv
   │  01_data_pipeline        (Youssef BaSSoumi)
   ▼
data/processed/enrollments.csv   KEY + date_registration + profile cols + final_result + at_risk
data/processed/splits.csv        KEY + split ("train"/"test") + fold (0..4, -1 for test)
   │  02_feature_engineering  (Ahmed Aziz Hasnaoui)
   ▼
data/processed/classification_table.csv   enrollments + vle_* + asm_* features
data/processed/feature_sets.json          {"A_profile": {"cat": [...], "num": [...]},
                                           "B_full":    {"cat": [...], "num": [...]}}
   │  03_classical_models (Imen Achour)   04_ensemble_models (Youssef Chaaben)
   ▼
results/predictions/<model>__<experiment>.csv   KEY + at_risk + score   (TEST rows only)
results/hyperparameters.json                    {"<model>__<experiment>": {"best_params": {...},
                                                                           "cv_average_precision": float}}
   │  05_evaluation           (Omnia Gtari)
   ▼
results/metrics.csv, results/figures/*.png  →  report
```

## Rules

- Model names: `logreg`, `knn`, `tree`, `bagging`, `random_forest`, `boosting`.
  Experiment names: `A_profile`, `B_full`.
- `final_result` and `at_risk` are **never** in `feature_sets.json`.
- Splits come only from `splits.csv`. Tune with `PredefinedSplit(train["fold"])`.
  Don't make a new split.
- Preprocessing (imputer, encoder, scaler) goes inside the sklearn `Pipeline`.
- Final test metrics are computed only in `05_evaluation`, the same way for every model.
- `data/processed/` is git-ignored: each member regenerates it by running 01 → 02.
  Commit code and notebooks, not data.
