# Feature engineering — Member 2 (Ahmed Aziz Hasnaoui)

## What this contribution delivers
| Deliverable | File |
|---|---|
| Feature-engineering script (all logic) | `src/oulad_risk/features.py` |
| Feature-engineering notebook | `notebooks/02_feature_engineering.ipynb` |
| Enrollment-level feature table (generated) | `data/processed/enrollment_features_day28.csv` |
| Data contract: feature groups for Experiments A/B (generated) | `data/processed/feature_groups_day28.json` |
| Feature dictionary | `docs/feature_dictionary.md` / `.csv` |
| Join diagram | `docs/join_diagram.md` (Mermaid) / `docs/join_diagram.png` |
| Tests (synthetic data) | `tests/test_features.py` |

## How to run
```bash
pip install -r requirements.txt
# put studentInfo.csv, studentRegistration.csv, studentVle.csv, studentAssessment.csv, assessments.csv in data/raw/
jupyter notebook notebooks/02_feature_engineering.ipynb      # or:
python -m src.oulad_risk.features --raw data/raw --out data/processed --day 28
pytest tests -q
```

## Design decisions (to confirm with the team)
1. **Prediction point = day 28** (end of week 4), changeable via `PREDICTION_DAY`. The notebook includes a comparison of days 14–42.
2. **Active enrollment at P**: `date_registration <= P` (or missing) and `date_unregistration` missing or `> P`. Students who left before P are not "at risk of future" cases and are excluded. Withdrawn students with a missing unregistration date are kept (cannot be proven to have left) and counted in the log.
3. **Aggregate first, join after**: VLE and assessments are reduced to one row per enrollment before the left joins; the key uniqueness and row count are asserted.
4. **No activity ⇒ zeros**, not dropped (`has_vle_activity` flag added).
5. **"Missed" assessment** = deadline <= P and no submission by P. Exams are ignored.
6. **Assessment scores are OFF** by default (`--include-scores` / `INCLUDE_SCORES=True`) because a mark may not be known at P.
7. **Not done here**: imputation, one-hot encoding, scaling → inside the training-fold pipeline (Members 3/4).
8. `date_registration` is in the *profile* group (Experiment A). Move it if the team thinks it is not "profile".

## Leakage protection
* `final_result`, `date_unregistration`, `at_risk` are never features (checked automatically).
* `check_no_future_information` deletes all VLE rows/submissions after P, rebuilds, and requires an identical table.

## Git: pushing to the repo
```bash
git clone https://github.com/bassyou04/oulad-at-risk.git && cd oulad-at-risk
git checkout -b feature/feature-engineering
# copy the files of this folder into the repo (keep the same paths), then:
git add src/oulad_risk/features.py notebooks/02_feature_engineering.ipynb docs/ tests/ requirements.txt
git add data/processed/feature_groups_day28.json     # small contract file
# add the big CSV only if the team agrees (check size / .gitignore):
# git add data/processed/enrollment_features_day28.csv
git commit -m "Add time-aware feature engineering (day 28), feature dictionary and join diagram"
git push -u origin feature/feature-engineering        # then open a Pull Request for Youssef BaSSoumi
```
Do **not** commit the raw OULAD CSVs.
