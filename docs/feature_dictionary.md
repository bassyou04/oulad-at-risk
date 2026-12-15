# Feature dictionary (prediction day = 28)

Enrollment key: `id_student + code_module + code_presentation`.

| feature | group | source_csv | calculation | available_at | notes |
|---|---|---|---|---|---|
| code_module | profile | studentInfo.csv | Module code as is (AAA-GGG) | At enrollment (before module start) | Part of the enrollment key AND a categorical feature. |
| presentation_term | profile | studentInfo.csv | Last character of code_presentation: 'B' (Feb start) or 'J' (Oct start) | At enrollment (before module start) | Year is NOT used (avoids a cohort identifier). |
| gender | profile | studentInfo.csv | As is (M/F) | At enrollment (before module start) |  |
| region | profile | studentInfo.csv | As is (13 UK regions) | At enrollment (before module start) |  |
| highest_education | profile | studentInfo.csv | As is (ordinal categories) | At enrollment (before module start) |  |
| imd_band | profile | studentInfo.csv | Index of Multiple Deprivation band; missing values replaced by the constant 'Missing' | At enrollment (before module start) | Constant fill, not fitted on data -> no leakage. |
| age_band | profile | studentInfo.csv | As is (0-35, 35-55, 55<=) | At enrollment (before module start) |  |
| disability | profile | studentInfo.csv | As is (Y/N) | At enrollment (before module start) |  |
| num_of_prev_attempts | profile | studentInfo.csv | As is | At enrollment (before module start) |  |
| studied_credits | profile | studentInfo.csv | As is | At enrollment (before module start) |  |
| date_registration | profile | studentRegistration.csv | Day of registration relative to module start (negative = before start) | At registration | Known at registration, so it is part of the profile-only baseline (Experiment A). |
| total_clicks | activity | studentVle.csv | sum(sum_click) per enrollment | Computed from VLE records with date <= 28 | 0 if the enrollment has no activity. |
| n_vle_records | activity | studentVle.csv | Number of VLE rows per enrollment | Computed from VLE records with date <= 28 |  |
| n_active_days | activity | studentVle.csv | Number of distinct dates with >= 1 click | Computed from VLE records with date <= 28 |  |
| n_resources | activity | studentVle.csv | Number of distinct id_site accessed | Computed from VLE records with date <= 28 |  |
| avg_clicks_per_active_day | activity | studentVle.csv | total_clicks / n_active_days (0 if no active day) | Computed from VLE records with date <= 28 |  |
| first_activity_day | activity | studentVle.csv | min(date) | Computed from VLE records with date <= 28 | NaN if no activity (impute in the training pipeline). |
| last_activity_day | activity | studentVle.csv | max(date) | Computed from VLE records with date <= 28 | NaN if no activity. |
| days_since_last_activity | activity | studentVle.csv | 28 - last_activity_day | Computed from VLE records with date <= 28 | NaN if no activity. |
| clicks_pre_start | activity | studentVle.csv | Clicks with date < 0 (before module start) | Computed from VLE records with date <= 28 |  |
| clicks_last_7d | activity | studentVle.csv | Clicks with 22 <= date <= 28 | Computed from VLE records with date <= 28 |  |
| clicks_prev_7d | activity | studentVle.csv | Clicks with 15 <= date <= 21 | Computed from VLE records with date <= 28 |  |
| click_trend | activity | studentVle.csv | clicks_last_7d - clicks_prev_7d | Computed from VLE records with date <= 28 | Negative = engagement dropping. |
| has_vle_activity | activity | studentVle.csv | 1 if >= 1 VLE record by P else 0 | Computed from VLE records with date <= 28 |  |
| n_assessments_due | assessment | assessments.csv (+ studentInfo for module) | Number of non-exam assessments of the module/presentation with deadline <= 28 | Deadlines are published in the module schedule | Same for all students of a module/presentation. |
| n_due_submitted | assessment | studentAssessment.csv + assessments.csv | Assessments due by P that have a submission with date_submitted <= P | Computed from submissions with date_submitted <= 28 and deadlines <= 28 |  |
| n_due_missed | assessment | studentAssessment.csv + assessments.csv | n_assessments_due - n_due_submitted (deadline passed, nothing submitted by P) | Computed from submissions with date_submitted <= 28 and deadlines <= 28 | An assessment is never 'missed' before its deadline. |
| submission_rate_due | assessment | studentAssessment.csv + assessments.csv | n_due_submitted / n_assessments_due | Computed from submissions with date_submitted <= 28 and deadlines <= 28 | NaN when nothing is due yet (impute in pipeline). |
| weighted_submission_rate_due | assessment | studentAssessment.csv + assessments.csv | Sum of weights of submitted due assessments / sum of weights of due assessments | Computed from submissions with date_submitted <= 28 and deadlines <= 28 | NaN when due weight is 0. |
| n_late_submissions | assessment | studentAssessment.csv + assessments.csv | Due assessments submitted after their deadline (date_submitted > deadline) | Computed from submissions with date_submitted <= 28 and deadlines <= 28 |  |
| mean_days_before_deadline | assessment | studentAssessment.csv + assessments.csv | Mean of (deadline - date_submitted) over submitted due assessments | Computed from submissions with date_submitted <= 28 and deadlines <= 28 | Positive = early, negative = late; NaN if none. |
| n_submissions_to_date | assessment | studentAssessment.csv | Distinct assessments submitted with date_submitted <= P (including early ones not yet due) | Computed from submissions with date_submitted <= 28 and deadlines <= 28 |  |
| first_submission_day | assessment | studentAssessment.csv | min(date_submitted) among submissions <= P | Computed from submissions with date_submitted <= 28 and deadlines <= 28 | NaN if no submission. |
| n_banked_submissions | assessment | studentAssessment.csv | Count of is_banked == 1 among submissions <= P | Computed from submissions with date_submitted <= 28 and deadlines <= 28 | Assessment results transferred from a previous attempt. |
| at_risk (TARGET) | target | studentInfo.csv | Fail/Withdrawn = 1; Pass/Distinction = 0 (from final_result) | Known only at module end - NEVER a feature |  |
