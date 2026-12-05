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

These are guided templates. Every step is described with `# TODO` comments and
hints, and you replace each `...` with your code. Run them in order 01 → 05. The files
passed between notebooks are defined in **`docs/data_contract.md`**. Read it first.

`oulad_at_risk.ipynb` + `src/oulad_risk/` hold a complete reference
implementation of the whole pipeline. Use it to compare results at integration time.

## Repository layout

```
├── data/raw/                 # put the 7 OULAD CSV files here (git-ignored)
├── docs/
│   ├── data_contract.md      # files exchanged between notebooks
│   ├── join_diagram.md       # tables, keys, aggregation level (Mermaid)
│   └── feature_dictionary.md # source, calculation, availability per feature
├── notebooks/
│   ├── 01_data_pipeline.ipynb … 05_evaluation.ipynb   # team templates
│   └── oulad_at_risk.ipynb   # reference end-to-end implementation
├── results/                  # predictions/, figures/, metrics.csv
├── report/report_outline.md  # structure of the 3–4 page report
├── scripts/make_synthetic_data.py  # fake data for smoke tests
└── src/oulad_risk/
    ├── config.py             # prediction day, alert budget, seeds
    ├── data.py               # loading, filtering, aggregation, joins
    └── modeling.py           # splits, model grid, tuning, budget metrics
```

## Running it

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
# download OULAD and unzip the CSVs into data/raw/
jupyter notebook notebooks/oulad_at_risk.ipynb
```

## Deliverables checklist

- [x] Reproducible notebook that rebuilds the table from the CSVs
- [x] Join diagram and feature dictionary
- [ ] 3–4 page report (see `report/report_outline.md`)
- [ ] Section 4 of the notebook updated with *your* Data Preprocessing finding
