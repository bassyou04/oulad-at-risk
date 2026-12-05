# Feature dictionary

`D` = prediction day (default 28, end of week 4). All OULAD dates are days from
the module start. *Availability* = the earliest time the value is known.

## Identifiers and target

| Column | Source | Calculation | Availability |
|---|---|---|---|
| id_student, code_module, code_presentation | studentInfo | enrollment key | registration |
| final_result | studentInfo | raw — **not a feature** | end of module |
| at_risk | studentInfo | 1 if Fail/Withdrawn, 0 if Pass/Distinction — **target** | end of module |

## Profile features

| Feature | Source | Calculation | Availability |
|---|---|---|---|
| code_module | studentInfo | categorical | registration |
| gender, region, highest_education, age_band, disability | studentInfo | categorical, one-hot | registration |
| imd_band | studentInfo | categorical; `?` → missing → mode (fit on train fold) | registration |
| num_of_prev_attempts | studentInfo | integer | registration |
| studied_credits | studentInfo | integer | registration |
| date_registration | studentRegistration | day of registration (≤ D) | registration |

## Activity features (VLE, `date ≤ D`)

| Feature | Source | Calculation | Availability |
|---|---|---|---|
| vle_total_clicks | studentVle | sum of `sum_click` | day D |
| vle_active_days | studentVle | distinct `date` | day D |
| vle_distinct_resources | studentVle | distinct `id_site` | day D |
| vle_clicks_before_start | studentVle | clicks with `date < 0` | day 0 |
| vle_clicks_last_week | studentVle | clicks with `D-7 < date ≤ D` | day D |
| vle_days_since_last_active | studentVle | `D − max(date)`; no activity → D+30 | day D |
| vle_clicks_per_active_day | studentVle | total clicks / active days | day D |
| vle_clicks_{resource, oucontent, forumng, quiz, subpage, homepage} | studentVle + vle | clicks by `activity_type` (join on id_site) | day D |
| vle_no_activity | derived | 1 if no click recorded by D | day D |

## Submission features (non-exam assessments, `date_submitted ≤ D`)

| Feature | Source | Calculation | Availability |
|---|---|---|---|
| asm_n_submitted | studentAssessment ⋈ assessments | count of submissions | day D |
| asm_n_late | idem | submissions after deadline (`date_submitted > date`) | day D |
| asm_mean_days_early | idem | mean of `deadline − date_submitted` | day D |
| asm_first_submission_day | idem | min `date_submitted` | day D |
| asm_n_banked | idem | sum of `is_banked` | day D |
| asm_n_missed | assessments | assessments due ≤ D minus submitted (≥ 0) | day D |
| asm_mean_score *(optional, off)* | idem | mean score of assessments due and submitted ≤ D − 7 | assumes 7 days marking |

**Grades.** The dataset has no marking/return date, so scores are excluded by
default (`USE_SCORES = False` in `config.py`) to avoid leakage. If enabled, only
assessments due and submitted at least 7 days before D are used.
