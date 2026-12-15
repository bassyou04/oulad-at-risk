# Identifying students at risk — OULAD

Second-year AI Engineering project. A binary classifier estimates, at a fixed
**prediction point**, the risk that a student still enrolled will **fail or
withdraw** from a module of the
[Open University Learning Analytics Dataset (OULAD)](https://analyse.kmi.open.ac.uk/open-dataset).

> **Research question:** do online activity and assignment submission data
> identify more at-risk students than profile information alone?

## Setup

- **Prediction point:** end of week 4 (day 28). You can change it in `src/oulad_risk/config.py`.
- **Population:** enrollments registered and not unregistered by day 28.
- **Target `at_risk`:** 1 = Fail / Withdrawn, 0 = Pass / Distinction.
- **Table:** one row per `(id_student, code_module, code_presentation)`.
- **Models:** logistic regression, k-NN, decision tree, bagging, random forest, histogram gradient boosting.
- **Protocol:** student-grouped train/test split, `StratifiedGroupKFold` tuning on train, preprocessing fitted inside each fold, the test set used once at the end.
- **Evaluation:** average precision, PR curve, and precision / recall / confusion matrix at a **10 % alert budget**. Profile-only and full features are compared with the same algorithm.

## Team notebooks

| Notebook | Owner | Produces |
|---|---|---|
| `01_data_pipeline.ipynb` | Youssef BaSSoumi | enrollment table, target, grouped splits |
| `02_feature_engineering.ipynb` | Ahmed Aziz Hasnaoui | classification table, feature sets, feature dictionary |
| `03_classical_models.ipynb` | Imen Achour | LogReg / KNN / Decision Tree predictions |
| `04_ensemble_models.ipynb` | Youssef Chaaben | Bagging / Random Forest / Boosting predictions |
| `05_evaluation.ipynb` | Omnia Gtari | metrics, PR curves, confusion matrices, error analysis |

Run them in order 01 → 05 (or all at once with `python scripts/run_all.py`).
The files passed between notebooks are defined in **`docs/data_contract.md`**.

`oulad_at_risk.ipynb` with `src/oulad_risk/data.py` and `modeling.py` is the **original
scaffold**. It uses an older feature set and its own split, so its numbers are **not** the project
results. The official pipeline is 01 → 05 with `src/oulad_risk/features.py`.

## Repository layout

```
├── data/raw/                 # put the 7 OULAD CSV files here (git-ignored)
├── data/processed/           # splits.csv + feature_sets.json (committed), tables (regenerated)
├── docs/
│   ├── data_contract.md      # files exchanged between notebooks
│   ├── join_diagram.md       # tables, keys, aggregation level (Mermaid)
│   └── feature_dictionary.md # source, calculation, availability per feature
├── notebooks/
│   ├── 01_data_pipeline.ipynb … 05_evaluation.ipynb   # official pipeline
│   └── oulad_at_risk.ipynb   # original scaffold (not the project results)
├── report/report_draft.md    # 3–4 page report (filled with the real results)
├── results/                  # predictions/, figures/, metrics.csv, conclusion.txt
├── scripts/run_all.py        # executes notebooks 01 → 05 end to end
├── scripts/make_synthetic_data.py  # fake data for smoke tests
├── tests/test_features.py    # unit tests of the feature pipeline (pytest)
└── src/oulad_risk/
    ├── features.py           # OFFICIAL: time-aware table, validation, leakage test, feature dictionary
    ├── config.py             # (scaffold) prediction day, alert budget, seeds
    ├── data.py               # (scaffold) older table builder used only by oulad_at_risk.ipynb
    └── modeling.py           # (scaffold) model grid used only by oulad_at_risk.ipynb
```

## Running it

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
# download OULAD and unzip the CSVs into data/raw/
pytest tests -q                    # unit tests of the feature pipeline (synthetic data)
python scripts/run_all.py          # raw CSVs -> table -> 6 models x 2 feature sets -> evaluation (~10 min)
```

Every notebook can also be run by hand in Jupyter, in order 01 → 05.

## Main result (test set, top 10 % alert budget)

See `results/conclusion.txt`, `results/metrics.csv` and `results/figures/`.

## Deliverables checklist

- [x] Reproducible notebooks that rebuild the table from the CSVs and run the experiments (`scripts/run_all.py`)
- [x] Join diagram and feature dictionary (`docs/`)
- [x] Comparison of 6 algorithms × 2 feature sets, PR curves, confusion matrices, error analysis (`results/`)
- [x] Data Preprocessing finding: missing `imd_band` (notebook 05 §1, report §4)
- [x] 3–4 page report: `report/final_report.pdf` (from `report/report_draft.md`)
- [x] Join diagram + feature dictionary as one PDF: `docs/join_diagram_and_feature_dictionary.pdf`
