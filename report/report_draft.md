# Identifying students at risk with OULAD

*Second-year AI Engineering · Team: Youssef BaSSoumi, Ahmed Aziz Hasnaoui, Imen Achour, Youssef Chaaben, Omnia Gtari*

<!-- Editor note (not printed): every number comes from `python scripts/run_all.py` on the original OULAD CSVs.
Rebuild the PDF with `python scripts/build_report_pdf.py` (needs results/figures from run_all.py). -->

---

## 1. Introduction

The Open University wants to contact students who are likely to fail or withdraw while there is still time to help them.
We build a binary classifier that ranks the enrollments still active at a fixed prediction point by their risk of ending
the module with **Fail** or **Withdrawn**. Our research question is:

> **Do online activity and assignment submission data identify more at-risk students than profile information alone?**

We therefore compare two feature sets with the *same* algorithm, enrollments, splits and alert budget: **A — profile
only** and **B — profile + VLE activity + submissions**.

## 2. Prediction point

We predict at the **end of week 4 (day 28 after the module start)**. We compared candidate days 14–42 (notebook 02, §2):

| Day | Active enrollments | At-risk rate | With VLE activity | With ≥ 1 assessment already due |
|---:|---:|---:|---:|---:|
| 14 | 28,061 | 45.3 % | 94.2 % | 4.6 % |
| 21 | 27,883 | 44.9 % | 95.8 % | 56.7 % |
| **28** | **27,522** | **44.1 %** | **96.7 %** | **81.9 %** |
| 35 | 27,229 | 43.5 % | 97.2 % | 91.1 % |
| 42 | 27,012 | 43.1 % | 97.4 % | 91.0 % |

At day 14 almost no assessment is due yet (4.6 %), so the submission features would be empty. By day 28, **82 %** of
enrollments already have a deadline behind them (the median first deadline is day 21.5). Presentations last 234–269 days
(mean 256), so **about 89 % of the presentation still lies ahead**, which leaves time for support. Waiting until day 35–42
adds little (+9 points of assessment coverage), and every extra week loses more students who have already left.

**Population.** Enrollments registered by day 28 and **not unregistered on or before day 28**. Students who had already
left cannot be helped by an alert on day 28, so they are excluded: 5,071 of 32,593 enrollments are removed (5,055 had
unregistered, 16 had not registered yet). 93 Withdrawn students have no unregistration date. They are kept, because
nothing proves they had left by day 28.

## 3. Data and class distribution

One row = one enrollment (`id_student`, `code_module`, `code_presentation`): **27,522 rows**, a unique key. The target
`at_risk` = 1 for Fail/Withdrawn and 0 for Pass/Distinction. `final_result` is only used to build the label and is never
a model input.

| final_result | n | share |
|---|---:|---:|
| Pass | 12,356 | 44.9 % |
| Fail | 7,037 | 25.6 % |
| Withdrawn | 5,106 | 18.6 % |
| Distinction | 3,023 | 11.0 % |
| **at_risk = 1** | **12,143** | **44.1 %** |

*(notebook 01, class-distribution cell)*. The day-28 filter mainly removes **early withdrawals**, so in our population
Withdrawn is a smaller share than in the full dataset (31.2 % → 18.6 %). The classes are moderately imbalanced
(44 / 56), so we report average precision and precision/recall rather than accuracy.

## 4. Link to our Data Preprocessing project

**Finding from our earlier project: `imd_band` has missing values.** In the raw OULAD file the IMD band is sometimes
unknown (written `?`). We re-checked this on the **training rows only** (22,010 enrollments; the test set is not looked
at): **819 training enrollments (3.7 %)** have no IMD band. The finding still holds, and missing is not random: these
enrollments have an at-risk rate of **28.1 %**, against **44.6 %** for the others.

**Preprocessing decision.** Because "missing" carries information, we neither drop these rows nor impute the most frequent
band (that would hide the signal and mix these students with a real band). We read `?` as missing and encode it as an
explicit **`Missing` category**, one-hot encoded like the other bands. This is a constant fill that learns nothing from the
data, so it cannot leak information between folds. We also checked that the `10-20` band (written without `%` in the
raw file) is not split into two categories.

**Related check on the training data.** The same reasoning applies to VLE activity: the 709 training enrollments with
no click by day 28 have an at-risk rate of **83.1 %**, against 42.7 % for active ones. So a missing activity aggregate
means *zero activity*, not *unknown*: counts are filled with 0 (not the median), a `has_vle_activity` flag is added, and
these enrollments are kept. All imputers, encoders and scalers sit inside the scikit-learn `Pipeline`, so they are fitted
on each training fold only.

## 5. Classification table

The five source tables are each aggregated **to one row per enrollment before joining**, which avoids row multiplication
(join diagram: `docs/join_diagram.md`; feature dictionary with source, formula and availability time of all 34 features:
`docs/feature_dictionary.md`).

- **Profile (11, Experiment A)** (`studentInfo`, `studentRegistration`): module, presentation term (Feb/Oct), gender,
  region, highest education, IMD band, age band, disability, previous attempts, studied credits, registration date.
- **VLE activity (13)** (`studentVle`, rows with `date ≤ 28`): total clicks, records, active days, distinct resources,
  clicks per active day, first/last active day, days since last activity, clicks before the start, clicks in the last
  7 days and the 7 days before, click trend, activity flag.
- **Submissions (10)** (`studentAssessment` ⨝ `assessments` on `id_assessment`, `date_submitted ≤ 28`, exams excluded):
  assessments due, submitted, **missed (deadline ≤ 28 and nothing submitted; never counted before the deadline)**,
  submission rate (plain and weighted), late submissions, mean days before the deadline, submissions to date, first
  submission day, banked submissions.
- **Leakage safeguards:** scores are not used, because a mark is not known when the work is submitted. 905 enrollments
  with no activity are kept (left joins + 0). Automatic checks cover key uniqueness, row counts and forbidden columns. A
  **strong leakage test** deletes every VLE row and submission after day 28, rebuilds the table and requires it to be
  identical. The test passes. We also recomputed `total_clicks` and `n_due_missed` independently from the raw files:
  the values match.

## 6. Method

- **Split:** 80/20 train/test with `GroupShuffleSplit` grouped by `id_student` (22,010 / 5,512 enrollments; at-risk rate
  44.0 % / 44.5 %; no student in both sets). The 5 CV folds are built with `StratifiedGroupKFold` on train, saved in
  `splits.csv` and shared by all models through `PredefinedSplit`.
- **Models:** logistic regression, k-NN, decision tree (Imen); bagging, random forest, histogram gradient boosting
  (Youssef C.). Each model is tuned with `GridSearchCV` scored by **average precision**, inside a pipeline
  (most-frequent imputation + one-hot encoding for categories, median imputation for numbers, plus standardisation for the
  classical models).
- **Selection:** the algorithm used for the A vs B conclusion is the one with the best **validation** AP on B:
  **boosting**, with CV AP = 0.739 (logreg 0.737, random forest 0.734). The test set is used only once, in notebook 05.
- **Alert budget:** fixed in advance. The support team can contact the **top 10 %** of enrollments by risk score
  (552 of 5,512 test enrollments).

## 7. Results

**Table 1 — Test results of all models (A → B).** *(`results/comparison_A_vs_B_all_models.csv`)*

| Model | AP A | AP B | TP@10% A | TP@10% B | Extra at-risk found |
|---|---:|---:|---:|---:|---:|
| logreg | 0.603 | 0.757 | 395 | 511 | +116 |
| knn | 0.587 | 0.745 | 375 | 506 | +131 |
| tree | 0.577 | 0.720 | 365 | 508 | +143 |
| bagging | 0.589 | 0.751 | 371 | 511 | +140 |
| random_forest | 0.600 | 0.756 | 386 | 516 | +130 |
| boosting | 0.598 | 0.759 | 388 | 513 | +125 |

Random ranking AP = base rate = 0.445.

**Table 2 — Research question, boosting, top 10 % alert budget (test).** *(notebook 05, section 3)*

| | A — profile | B — full | B − A |
|---|---:|---:|---:|
| Average precision | 0.598 | 0.759 | +0.161 |
| Precision @ 10 % | 70.3 % | 92.9 % | +22.6 pts |
| Recall @ 10 % | 15.8 % | 20.9 % | +5.1 pts |
| Fails/withdrawals flagged (TP) | 388 | 513 | **+125** |
| Fails/withdrawals missed (FN) | 2,065 | 1,940 | −125 |
| Alerts on students who passed (FP) | 164 | 39 | −125 |

Paired bootstrap over test students (1,000 resamples; all enrollments of a student stay together): ΔTP 95 % interval
**+102 to +148**, ΔAP +0.143 to +0.179. B flags more at-risk students than A in 100 % of the resamples.

![Figure 1. Precision–recall curves on the test set (boosting). B lies above A at every recall level; the dots mark the 10 % alert budget.](../results/figures/pr_curve_A_vs_B.png) ![Figure 2. Confusion matrices at the 10 % alert budget (boosting, test set).](../results/figures/confusion_matrices_budget.png)

**Reading the results.** The gain holds for **all six algorithms**: AP rises by 0.14–0.16 and every model finds
116–143 more at-risk students within the same 552 alerts. The feature set matters far more than the algorithm. On B the
six models are within 0.04 AP of each other, and logistic regression is almost as good as boosting. Profile-only models are
clearly better than random (AP ≈ 0.60 vs 0.445), but out of 10 alerts only 7 concern students who really fail or
withdraw. With activity and submission data it is more than 9 out of 10.

![Figure 4. Test average precision of the six algorithms with profile-only (A) and full (B) features. The gain from B holds for every algorithm.](../results/figures/ap_all_models.png)

## 8. Error analysis

*(notebook 05, section 5)* For boosting with full features at the 10 % budget:

- **Who is caught:** 21.1 % of Withdrawn and 20.8 % of Fail students are flagged (223 and 290 alerts). Flagged at-risk
  students are almost silent by day 28: a median of 33 clicks over 3 active days, last seen 10 days before the
  prediction point, no submission, and the first assessment missed.
- **False positives** (39 alerts on students who passed, 35 Pass + 4 Distinction): at day 28 they look like the true
  positives (median 56 clicks over 6 days, first assessment missed, no submission). They are students who caught up later,
  which no day-28 model can know. They are more often aged 35–55 (36 % vs 23 % among TP). For a support team these are
  inexpensive errors (one contact with a student who would have passed).
- **False negatives** (1,940 missed): most of them look active at day 28. Their median is 194 clicks over 11 days, last
  seen 2 days before, with no assessment missed. Only 2.6 % had no activity and 80.9 % had already submitted at least one
  assessment. Their difficulties start *after* the prediction point. A second prediction point (for example after the
  2nd TMA) would be needed to catch them.
- With 552 alerts and 2,453 at-risk test enrollments, recall is **capped at 22.5 %**, even for a perfect model. Our B
  model reaches 20.9 %, i.e. **93 % of the maximum possible**. Recall must be read against that ceiling.

![Figure 3. Error analysis (boosting, B_full, 10 % budget): VLE clicks and risk score of each outcome group.](../results/figures/error_analysis.png)

## 9. Conclusion

With an alert budget of the top 10 % (**552** alerts on **5,512** test enrollments, 2,453 of whom later failed or
withdrew), the profile-only boosting model flags **388** future failures/withdrawals, and the same model with activity +
submission data flags **513**. That is **+125 additional at-risk students identified** (95 % bootstrap interval +102 to
+148), recall going from **15.8 %** to **20.9 %** and precision from **70.3 %** to **92.9 %**, while alerts on students who
passed go from **164** to **39**. Average precision rises from 0.598 to 0.759 (random ranking: 0.445).

**Answer to the research question:** **yes**. At the same alert budget, online activity and submission data identify
about a third more future failures/withdrawals than profile information alone (+125, +32 %), and the gain holds for every
algorithm we tested.

**Limits.** One prediction point (day 28). A single test split (we quantify this with the bootstrap). The modules and
presentations are 2013–2014 data and may not reflect current teaching. The profile features include sensitive attributes
(disability, IMD band, age), so a deployed system should be checked for unequal alert rates between groups. An alert is
only useful if a support action follows it.

**Reproducibility and deliverables.** The notebooks `01_data_pipeline` → `05_evaluation` rebuild the classification
table from the original OULAD CSV files and run every experiment end to end (`python scripts/run_all.py` runs them in
order, with `random_state = 42` everywhere). The join diagram and the feature dictionary (source, calculation and time of
availability of every feature) are delivered with this report.
