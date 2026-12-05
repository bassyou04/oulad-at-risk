# Report outline (3–4 pages)

1. **Introduction** — support-team goal, research question.
2. **Prediction point** — why end of week 4; population still enrolled at day 28.
3. **Data and class distribution** — final_result counts, at_risk rate, effect of the day-28 filter (withdrawals before day 28 removed).
4. **Link to the Data Preprocessing project** — the finding verified on training data and the preprocessing decision it drives.
5. **Classification table** — join diagram, aggregation level, leakage safeguards (see `docs/`).
6. **Method** — grouped split by student, pipelines fitted per fold, models compared, hyperparameter search by validation AP.
7. **Results** — CV table, test AP, PR curves, precision/recall + confusion matrix at the 10% alert budget, profile vs full.
8. **Error analysis** — profiles of false positives (passers flagged) and false negatives (missed fails/withdrawals).
9. **Conclusion** — number of additional future fails/withdrawals identified with activity + submission data at the same budget; limits.
