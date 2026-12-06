# Identifying students at risk with OULAD — report draft

*Second-year AI Engineering · Team: Youssef BaSSoumi, Ahmed Aziz Hasnaoui, Imen Achour, Youssef Chaaben, Omnia Gtari*

> **How to finish this draft:** run notebooks 01 → 05 on the real OULAD CSV files. Then replace every `[[…]]`
> with the value printed by the notebook. The cell or file it comes from is given in brackets. Export to PDF
> (3–4 pages including figures). Every number must come from the real run. Do not keep any placeholder.

---

## 1. Introduction

The Open University wants to contact students who are likely to fail or withdraw while there is still time to help them.
We build a binary classifier that ranks the enrollments still active at a fixed prediction point by their risk of ending
the module with **Fail** or **Withdrawn**. Our research question is:

> **Do online activity and assignment submission data identify more at-risk students than profile information alone?**

We therefore compare two feature sets with the *same* algorithm, enrollments, splits and alert budget: **A — profile
only** and **B — profile + VLE activity + submissions**.

## 2. Prediction point

We predict at the **end of week 4 (day 28 after the module start)**. By then students have about a month of VLE activity,
and in most presentations the first tutor-marked assignment (TMA) is close or already past, so the behavioural signal is useful.
More than [[x]] % of the presentation (about 240–270 days) still lies ahead, which leaves time for support. Week 2 has very
little behaviour. Waiting for a later deadline would miss many students who withdraw early.

**Population.** Enrollments registered by day 28 and **not unregistered on or before day 28**. Students who had already
left cannot be helped by an alert on day 28, so they are excluded ([[n_removed]] enrollments removed; notebook 01).

## 3. Data and class distribution

One row = one enrollment (`id_student`, `code_module`, `code_presentation`). The target `at_risk` = 1 for Fail/Withdrawn and 0
for Pass/Distinction. `final_result` is only used to build the label and is never a model input.

| final_result | n | share |
|---|---:|---:|
| Pass | [[ ]] | [[ ]] |
| Fail | [[ ]] | [[ ]] |
| Withdrawn | [[ ]] | [[ ]] |
| Distinction | [[ ]] | [[ ]] |
| **at_risk = 1** | **[[ ]]** | **[[ ]]** |

*(notebook 01, class-distribution cell)*. The day-28 filter mainly removes **early withdrawals**, so in our population
Withdrawn is a smaller share than in the full dataset ([[before]] % → [[after]] %).

## 4. Link to our Data Preprocessing project

> Keep **only** the finding we really reported in the Data Preprocessing project (notebook 05, section 1).

We verified on the **training rows only** ([[n_train]] enrollments) that [[finding — e.g. "enrollments with no VLE click by
day 28 have an at-risk rate of X % versus Y % for active ones"]]. This drives the following preprocessing decision:
[[decision — e.g. "a missing activity aggregate means zero activity: we fill counts with 0 and keep a `vle_no_activity`
flag instead of imputing the median; these enrollments are kept"]]. All imputers, encoders and scalers are inside the
scikit-learn `Pipeline`, so they are fitted on each training fold only. *(Figure: `results/figures/preprocessing_finding.png`)*

## 5. Classification table

The five source tables are each aggregated **to one row per enrollment before joining**, which avoids row multiplication
(join diagram: `docs/join_diagram.md`; feature dictionary: `docs/feature_dictionary.md`).

- **Profile** (`studentInfo`, `studentRegistration`): gender, region, highest education, IMD band, age band, disability,
  previous attempts, studied credits, registration date.
- **VLE activity** (`studentVle` ⨝ `vle`, rows with `date ≤ 28`): total clicks, active days, distinct resources, clicks per
  active day, clicks in the last week, days since last activity, clicks by activity type, no-activity flag.
- **Submissions** (`studentAssessment` ⨝ `assessments` on `id_assessment`, `date_submitted ≤ 28`, exams excluded):
  number submitted, late, banked, mean days early, first submission day, and **missed = due by day 28 − submitted**
  (an assessment is never counted as missed before its deadline).
- **Leakage safeguards:** no information after day 28. Scores are not used because marks are not known at submission time.
  Enrollments with no activity are kept (left joins + 0). The enrollment key is checked to be unique.

## 6. Method

- **Split:** 80/20 train/test with `GroupShuffleSplit` grouped by `id_student`, so no student is in both sets. The 5 CV folds are
  built with `StratifiedGroupKFold` on train and shared by all models (`PredefinedSplit`).
- **Models:** logistic regression, k-NN, decision tree (Imen); bagging, random forest, gradient boosting (Youssef C.).
  Each model is tuned with `GridSearchCV` scored by **average precision**, inside a pipeline (most-frequent imputation +
  one-hot encoding for categories, median imputation + standardisation for numbers).
- **Selection:** the algorithm used for the A vs B conclusion is the one with the best **validation** AP on B
  ([[best_model]], CV AP = [[ ]]). The test set is used only once, in notebook 05.
- **Alert budget:** the support team can contact the **top 10 %** of enrollments by risk score
  ([[n_alerts]] of [[n_test]] test enrollments).

## 7. Results

**Table 1 — Test results of all models (A → B).** *(`results/comparison_A_vs_B_all_models.csv`)*

| Model | AP A | AP B | TP@10% A | TP@10% B | Extra at-risk found |
|---|---:|---:|---:|---:|---:|
| logreg | | | | | |
| knn | | | | | |
| tree | | | | | |
| bagging | | | | | |
| random_forest | | | | | |
| boosting | | | | | |

Random ranking AP = base rate = [[ ]].

**Table 2 — Research question, [[best_model]], top 10 % alert budget (test).** *(notebook 05, section 3)*

| | A — profile | B — full | B − A |
|---|---:|---:|---:|
| Average precision | | | |
| Precision @ 10 % | | | |
| Recall @ 10 % | | | |
| Fails/withdrawals flagged (TP) | | | |
| Fails/withdrawals missed (FN) | | | |
| Alerts on students who passed (FP) | | | |

Paired bootstrap over test students (1000 resamples): ΔTP 95 % interval [[low]] to [[high]], ΔAP [[low]] to [[high]].

*Figure 1:* `pr_curve_A_vs_B.png`: the B curve lies above A at almost every recall level, and the dots mark the 10 % budget.
*Figure 2:* `confusion_matrices_budget.png`. *(Optional Figure 3: `ap_all_models.png`.)*

**Reading the results.** [[2–3 sentences: is the gain consistent across all 6 models (Table 1)? How far above random is
profile-only? Precision at the budget means "out of 10 alerts, X concern students who really fail or withdraw".]]

## 8. Error analysis

*(notebook 05, section 5; `error_analysis.png`)* For [[best_model]] with full features at the 10 % budget:

- **Who is caught:** [[ ]] % of Withdrawn and [[ ]] % of Fail students are flagged. Flagged students typically show
  [[no/very low VLE activity and missed the first TMA]].
- **False positives** ([[FP]] alerts on students who passed): [[their profile, e.g. low early activity but later recovered;
  often lower credits / later registration]]. For a support team these are inexpensive errors (one contact).
- **False negatives** ([[FN]] missed): most of them [[were active and submitted on time by day 28]]. Their difficulties
  start *after* the prediction point, so no day-28 model can see them. A second prediction point (for example after the
  2nd TMA) would be needed.
- Note that with 10 % alerts and an at-risk rate of [[ ]] %, recall is **capped at [[10 / base rate]] %**, even for a perfect
  model. Recall must be read against that ceiling.

## 9. Conclusion

> [[Paste `results/conclusion.txt`. It has this form:]]
> With an alert budget of the top 10 % (**N** alerts on **M** test enrollments), the profile-only model flags **a** future
> failures/withdrawals, and the model with activity + submission data flags **b**. That is **b − a additional** at-risk
> students identified (95 % bootstrap interval …), recall going from **x %** to **y %**, while alerts on students who passed
> go from **p** to **q**.

**Answer to the research question:** [[yes/no + one sentence]].

**Limits.** One prediction point (day 28). A single test split (we quantify this with the bootstrap). The modules and
presentations are 2013–2014 data and may not reflect current teaching. The profile features include sensitive attributes
(disability, IMD band, age), so a deployed system should be checked for unequal alert rates between groups. An alert is
only useful if a support action follows it.
