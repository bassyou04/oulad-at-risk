"""
features.py - Time-aware feature engineering for the OULAD "students at risk" project.

Owner: Ahmed Aziz Hasnaoui (Member 2 - Feature engineering)

One row of the final table = one enrollment = id_student + code_module + code_presentation.
Every feature is computed using ONLY information available on or before PREDICTION_DAY
(days are relative to the module start, day 0). The target `at_risk` is derived from
`final_result` and is NEVER a model input.

Typical use
-----------
>>> from src.oulad_risk.features import load_raw, build_feature_table, validate_feature_table
>>> raw = load_raw("data/raw")
>>> table, groups, log = build_feature_table(raw, prediction_day=28)
>>> validate_feature_table(table, groups, prediction_day=28, expected_rows=log["n_enrollments_kept"])

Command line
------------
python -m src.oulad_risk.features --raw data/raw --out data/processed --day 28
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

# --------------------------------------------------------------------------------------
# Constants (the "data contract" shared with the team)
# --------------------------------------------------------------------------------------
KEY = ["id_student", "code_module", "code_presentation"]
TARGET = "at_risk"
PREDICTION_DAY = 28  # end of week 4 (proposed, to be confirmed by the team)
TARGET_MAP = {"Fail": 1, "Withdrawn": 1, "Pass": 0, "Distinction": 0}

CSV_FILES = {
    "student_info": "studentInfo.csv",
    "student_registration": "studentRegistration.csv",
    "student_vle": "studentVle.csv",
    "student_assessment": "studentAssessment.csv",
    "assessments": "assessments.csv",
}

# Columns that must never appear among the model inputs
FORBIDDEN_FEATURES = {
    "final_result", "at_risk", "date_unregistration",
    "id_student", "code_presentation",
}


# --------------------------------------------------------------------------------------
# 1. Loading
# --------------------------------------------------------------------------------------
def load_raw(raw_dir: str | Path) -> dict[str, pd.DataFrame]:
    """Load the five original OULAD CSV files into a dict of DataFrames."""
    raw_dir = Path(raw_dir)
    missing = [f for f in CSV_FILES.values() if not (raw_dir / f).exists()]
    if missing:
        raise FileNotFoundError(f"Missing files in {raw_dir}: {missing}")
    # OULAD writes missing values as "?" (e.g. 1,111 imd_band values). Read them as NaN so
    # build_profile_features can map them to the explicit "Missing" category.
    raw = {name: pd.read_csv(raw_dir / fname, na_values=["?"]) for name, fname in CSV_FILES.items()}

    numeric_columns = {
        "student_registration": ["date_registration", "date_unregistration"],
        "student_vle": ["date", "sum_click"],
        "student_assessment": ["date_submitted", "is_banked", "score"],
        "assessments": ["date", "weight"],
    }
    for name, columns in numeric_columns.items():
        for column in columns:
            raw[name][column] = pd.to_numeric(raw[name][column], errors="coerce")

    # studentVle is large: use compact dtypes
    v = raw["student_vle"]
    v["sum_click"] = v["sum_click"].fillna(0).astype("int32")
    return raw


# --------------------------------------------------------------------------------------
# 2. Base enrollment table (target + registration logic)
# --------------------------------------------------------------------------------------
def build_base_enrollments(
    student_info: pd.DataFrame,
    student_registration: pd.DataFrame,
    prediction_day: int = PREDICTION_DAY,
) -> tuple[pd.DataFrame, dict]:
    """
    Create the enrollment-level base table and keep only enrollments that are still
    active at the prediction point.

    Active at day P means:
      * registered on or before P (date_registration <= P; missing date is kept), AND
      * did not unregister on or before P (date_unregistration missing or > P).
    A missing date_unregistration does NOT by itself prove the enrollment is active
    (e.g. some 'Withdrawn' students have no date); those rows are kept (we cannot know
    they left) and counted in the log so the team is aware.
    """
    P = prediction_day
    si = student_info.copy()
    if si.duplicated(KEY).any():
        raise ValueError("studentInfo has duplicate enrollment keys")
    si[TARGET] = si["final_result"].map(TARGET_MAP)
    if si[TARGET].isna().any():
        raise ValueError("Unexpected final_result values: "
                         f"{si.loc[si[TARGET].isna(), 'final_result'].unique()}")
    si[TARGET] = si[TARGET].astype(int)

    reg = student_registration[KEY + ["date_registration", "date_unregistration"]]
    if reg.duplicated(KEY).any():
        raise ValueError("studentRegistration has duplicate enrollment keys")

    base = si.merge(reg, on=KEY, how="left", validate="one_to_one")

    registered = base["date_registration"].isna() | (base["date_registration"] <= P)
    still_enrolled = base["date_unregistration"].isna() | (base["date_unregistration"] > P)

    log = {
        "prediction_day": P,
        "n_enrollments_total": int(len(base)),
        "n_dropped_not_yet_registered": int((~registered).sum()),
        "n_dropped_unregistered_by_P": int((registered & ~still_enrolled).sum()),
        "n_withdrawn_without_unreg_date_kept": int(
            ((base["final_result"] == "Withdrawn") & base["date_unregistration"].isna()
             & registered).sum()),
    }
    base = base[registered & still_enrolled].reset_index(drop=True)
    log["n_enrollments_kept"] = int(len(base))
    log["pct_at_risk_kept"] = float(base[TARGET].mean())
    return base, log


# --------------------------------------------------------------------------------------
# 3. Profile (+ registration timing) features
# --------------------------------------------------------------------------------------
PROFILE_FEATURES = [
    "code_module", "presentation_term", "gender", "region", "highest_education",
    "imd_band", "age_band", "disability", "num_of_prev_attempts", "studied_credits",
    "date_registration",
]


def build_profile_features(base: pd.DataFrame) -> pd.DataFrame:
    """Profile features (one row per enrollment). code_module is already part of KEY."""
    out = base[KEY].copy()
    out["presentation_term"] = base["code_presentation"].str[-1]  # 'B' (Feb) / 'J' (Oct)
    for c in ["gender", "region", "highest_education", "age_band", "disability"]:
        out[c] = base[c]
    # constant fill (not data dependent -> no leakage risk)
    out["imd_band"] = base["imd_band"].fillna("Missing")
    out["num_of_prev_attempts"] = base["num_of_prev_attempts"]
    out["studied_credits"] = base["studied_credits"]
    out["date_registration"] = base["date_registration"]
    return out


# --------------------------------------------------------------------------------------
# 4. Online activity (VLE) features
# --------------------------------------------------------------------------------------
ACTIVITY_FEATURES = [
    "total_clicks", "n_vle_records", "n_active_days", "n_resources",
    "avg_clicks_per_active_day", "first_activity_day", "last_activity_day",
    "days_since_last_activity", "clicks_pre_start", "clicks_last_7d",
    "clicks_prev_7d", "click_trend", "has_vle_activity",
]


def build_vle_features(
    student_vle: pd.DataFrame, base: pd.DataFrame, prediction_day: int = PREDICTION_DAY
) -> pd.DataFrame:
    """
    Filter studentVle to date <= P, aggregate to ONE row per enrollment, then left-join
    onto the base table so enrollments without any activity are kept (counts = 0).
    """
    P = prediction_day
    v = student_vle.loc[student_vle["date"] <= P, KEY + ["id_site", "date", "sum_click"]]

    agg = v.groupby(KEY).agg(
        total_clicks=("sum_click", "sum"),
        n_vle_records=("sum_click", "size"),
        n_active_days=("date", "nunique"),
        n_resources=("id_site", "nunique"),
        first_activity_day=("date", "min"),
        last_activity_day=("date", "max"),
    )

    def window(mask: pd.Series, name: str) -> pd.Series:
        return v.loc[mask].groupby(KEY)["sum_click"].sum().rename(name)

    for s in (
        window(v["date"] < 0, "clicks_pre_start"),
        window(v["date"].between(P - 6, P), "clicks_last_7d"),
        window(v["date"].between(P - 13, P - 7), "clicks_prev_7d"),
    ):
        agg = agg.join(s, how="left")

    out = base[KEY].merge(agg.reset_index(), on=KEY, how="left", validate="one_to_one")

    out["has_vle_activity"] = out["n_active_days"].notna().astype(int)
    zero_cols = ["total_clicks", "n_vle_records", "n_active_days", "n_resources",
                 "clicks_pre_start", "clicks_last_7d", "clicks_prev_7d"]
    out[zero_cols] = out[zero_cols].fillna(0).astype(int)

    out["avg_clicks_per_active_day"] = np.where(
        out["n_active_days"] > 0, out["total_clicks"] / out["n_active_days"].replace(0, np.nan), 0.0
    )
    out["days_since_last_activity"] = P - out["last_activity_day"]  # NaN if never active
    out["click_trend"] = out["clicks_last_7d"] - out["clicks_prev_7d"]
    return out[KEY + ACTIVITY_FEATURES]


# --------------------------------------------------------------------------------------
# 5. Assessment submission features
# --------------------------------------------------------------------------------------
ASSESSMENT_FEATURES = [
    "n_assessments_due", "n_due_submitted", "n_due_missed", "submission_rate_due",
    "weighted_submission_rate_due", "n_late_submissions", "mean_days_before_deadline",
    "n_submissions_to_date", "first_submission_day", "n_banked_submissions",
]
SCORE_FEATURES = ["mean_score_to_date", "min_score_to_date", "n_scores_below_40"]


def build_assessment_features(
    student_assessment: pd.DataFrame,
    assessments: pd.DataFrame,
    base: pd.DataFrame,
    prediction_day: int = PREDICTION_DAY,
    include_scores: bool = False,
) -> pd.DataFrame:
    """
    studentAssessment is joined to assessments on id_assessment (many-to-one) so every
    submission gets its module, presentation and deadline.

    * An assessment is "due" at P if its deadline <= P (exams excluded). It is only
      called "missed" when the deadline has passed and no submission exists by P.
    * Only submissions with date_submitted <= P are used.
    * Scores are OFF by default: a score is only usable if the marking result is known
      at P. Enable with include_scores=True once the team has confirmed this.
    """
    P = prediction_day
    asm = assessments[["id_assessment", "code_module", "code_presentation",
                       "assessment_type", "date", "weight"]].rename(columns={"date": "deadline"})

    sa = student_assessment.merge(asm, on="id_assessment", how="left", validate="many_to_one")
    if sa["code_module"].isna().any():
        raise ValueError("Some submissions reference an unknown id_assessment")
    sa = sa[sa["date_submitted"] <= P].drop_duplicates(subset=KEY + ["id_assessment"])

    # --- (a) assessments due by P, crossed with enrollments of the same module/presentation
    due = asm.loc[(asm["deadline"] <= P) & (asm["assessment_type"] != "Exam"),
                  ["id_assessment", "code_module", "code_presentation", "deadline", "weight"]]
    pairs = base[KEY].merge(due, on=["code_module", "code_presentation"], how="left")
    pairs = pairs.merge(sa[["id_student", "id_assessment", "date_submitted"]],
                        on=["id_student", "id_assessment"], how="left")

    pairs["is_due"] = pairs["id_assessment"].notna()
    pairs["submitted"] = pairs["date_submitted"].notna()
    pairs["due_submitted"] = pairs["is_due"] & pairs["submitted"]
    pairs["missed"] = pairs["is_due"] & ~pairs["submitted"]
    pairs["late"] = pairs["due_submitted"] & (pairs["date_submitted"] > pairs["deadline"])
    pairs["days_before_deadline"] = (pairs["deadline"] - pairs["date_submitted"]).where(
        pairs["due_submitted"])
    w = pairs["weight"].fillna(0)
    pairs["w_due"] = w.where(pairs["is_due"], 0)
    pairs["w_sub"] = w.where(pairs["due_submitted"], 0)

    due_agg = pairs.groupby(KEY).agg(
        n_assessments_due=("is_due", "sum"),
        n_due_submitted=("due_submitted", "sum"),
        n_due_missed=("missed", "sum"),
        n_late_submissions=("late", "sum"),
        mean_days_before_deadline=("days_before_deadline", "mean"),
        w_due=("w_due", "sum"),
        w_sub=("w_sub", "sum"),
    ).reset_index()
    for c in ["n_assessments_due", "n_due_submitted", "n_due_missed", "n_late_submissions"]:
        due_agg[c] = due_agg[c].astype(int)
    due_agg["submission_rate_due"] = np.where(
        due_agg["n_assessments_due"] > 0,
        due_agg["n_due_submitted"] / due_agg["n_assessments_due"].replace(0, np.nan), np.nan)
    due_agg["weighted_submission_rate_due"] = np.where(
        due_agg["w_due"] > 0, due_agg["w_sub"] / due_agg["w_due"].replace(0, np.nan), np.nan)
    due_agg = due_agg.drop(columns=["w_due", "w_sub"])

    # --- (b) all submissions made by P (even for assessments not yet due)
    sub_agg = sa.groupby(KEY).agg(
        n_submissions_to_date=("id_assessment", "nunique"),
        first_submission_day=("date_submitted", "min"),
        n_banked_submissions=("is_banked", "sum"),
    )
    if include_scores:
        s = sa.assign(below40=sa["score"] < 40)
        sub_agg = sub_agg.join(s.groupby(KEY).agg(
            mean_score_to_date=("score", "mean"),
            min_score_to_date=("score", "min"),
            n_scores_below_40=("below40", "sum"),
        ))

    out = due_agg.merge(sub_agg.reset_index(), on=KEY, how="left", validate="one_to_one")
    for c in ["n_submissions_to_date", "n_banked_submissions"] + (
            ["n_scores_below_40"] if include_scores else []):
        out[c] = out[c].fillna(0).astype(int)

    cols = ASSESSMENT_FEATURES + (SCORE_FEATURES if include_scores else [])
    return out[KEY + cols]


# --------------------------------------------------------------------------------------
# 6. Assemble the classification table
# --------------------------------------------------------------------------------------
def build_feature_table(
    raw: dict[str, pd.DataFrame],
    prediction_day: int = PREDICTION_DAY,
    include_scores: bool = False,
) -> tuple[pd.DataFrame, dict, dict]:
    """
    Returns
    -------
    table  : one row per active enrollment: KEY + at_risk + all features
    groups : dict of feature-name lists (profile / activity / assessment)
    log    : row counts and filtering information
    """
    base, log = build_base_enrollments(
        raw["student_info"], raw["student_registration"], prediction_day)

    profile = build_profile_features(base)
    vle = build_vle_features(raw["student_vle"], base, prediction_day)
    asm = build_assessment_features(
        raw["student_assessment"], raw["assessments"], base, prediction_day, include_scores)

    table = base[KEY + [TARGET]]
    for part in (profile, vle, asm):
        table = table.merge(part, on=KEY, how="left", validate="one_to_one")

    groups = {
        "profile": PROFILE_FEATURES,
        "activity": ACTIVITY_FEATURES,
        "assessment": ASSESSMENT_FEATURES + (SCORE_FEATURES if include_scores else []),
    }
    log["n_rows_final"] = int(len(table))
    log["n_enrollments_without_vle_activity"] = int((table["has_vle_activity"] == 0).sum())
    return table, groups, log


# --------------------------------------------------------------------------------------
# 7. Validation / leakage checks
# --------------------------------------------------------------------------------------
def validate_feature_table(
    table: pd.DataFrame, groups: dict, prediction_day: int, expected_rows: int,
    strict: bool = True,
) -> pd.DataFrame:
    """Run integrity and leakage checks. Returns a DataFrame; raises if strict and any fail."""
    feats = [f for g in groups.values() for f in g]
    num = table[feats].select_dtypes(include=[np.number])
    checks = []

    def add(name, ok, detail=""):
        checks.append({"check": name, "passed": bool(ok), "detail": detail})

    add("enrollment key is unique", not table.duplicated(KEY).any(),
        f"{int(table.duplicated(KEY).sum())} duplicates")
    add("row count == active enrollments (no row multiplication / no drops)",
        len(table) == expected_rows, f"{len(table)} vs expected {expected_rows}")
    add("target is binary and complete", table[TARGET].isin([0, 1]).all())
    add("no forbidden column used as feature", not (set(feats) & FORBIDDEN_FEATURES),
        str(set(feats) & FORBIDDEN_FEATURES))
    add("every feature exists in table", set(feats) <= set(table.columns))
    add("no infinite values", not np.isinf(num.to_numpy(dtype=float)).any())
    add("last_activity_day <= prediction day",
        table["last_activity_day"].dropna().le(prediction_day).all())
    add("first_submission_day <= prediction day",
        table["first_submission_day"].dropna().le(prediction_day).all())
    add("n_due_submitted <= n_assessments_due",
        (table["n_due_submitted"] <= table["n_assessments_due"]).all())
    add("n_due_missed == n_assessments_due - n_due_submitted",
        (table["n_due_missed"] == table["n_assessments_due"] - table["n_due_submitted"]).all())
    add("count features are non-negative",
        (table[["total_clicks", "n_active_days", "n_resources", "n_submissions_to_date"]] >= 0
         ).all().all())
    add("enrollments with no activity are retained (zeros, not dropped)",
        (table.loc[table["has_vle_activity"] == 0, "total_clicks"] == 0).all(),
        f"{int((table['has_vle_activity'] == 0).sum())} enrollments without activity")
    res = pd.DataFrame(checks)
    if strict and not res["passed"].all():
        raise AssertionError("Feature table validation failed:\n" + res[~res["passed"]].to_string())
    return res


def check_no_future_information(
    raw: dict[str, pd.DataFrame], reference_table: pd.DataFrame,
    prediction_day: int = PREDICTION_DAY, include_scores: bool = False,
) -> bool:
    """
    Strong leakage test: delete every VLE record and every submission AFTER the prediction
    day, rebuild the whole table and require it to be IDENTICAL to the reference table.
    If any feature used future information, the two tables would differ.
    (Assessment deadlines are kept: they are part of the published module schedule.)
    """
    P = prediction_day
    truncated = dict(raw)
    truncated["student_vle"] = raw["student_vle"][raw["student_vle"]["date"] <= P]
    truncated["student_assessment"] = raw["student_assessment"][
        raw["student_assessment"]["date_submitted"] <= P]
    table2, _, _ = build_feature_table(truncated, P, include_scores)
    pd.testing.assert_frame_equal(
        reference_table.reset_index(drop=True), table2.reset_index(drop=True))
    return True


# --------------------------------------------------------------------------------------
# 8. Prediction-point justification helper
# --------------------------------------------------------------------------------------
def prediction_point_summary(raw: dict[str, pd.DataFrame], days=(14, 21, 28, 35, 42)) -> pd.DataFrame:
    """For each candidate day: enrollments still active, class balance, activity coverage."""
    rows = []
    vle = raw["student_vle"]
    for p in days:
        base, _ = build_base_enrollments(raw["student_info"], raw["student_registration"], p)
        active_keys = vle.loc[vle["date"] <= p, KEY].drop_duplicates().assign(_a=1)
        has = base[KEY].merge(active_keys, on=KEY, how="left")["_a"].notna().mean()
        asm = raw["assessments"]
        due = asm[(asm["date"] <= p) & (asm["assessment_type"] != "Exam")]
        share_with_due = base[["code_module", "code_presentation"]].merge(
            due[["code_module", "code_presentation"]].drop_duplicates().assign(_d=1),
            on=["code_module", "code_presentation"], how="left")["_d"].notna().mean()
        rows.append({
            "prediction_day": p,
            "n_active_enrollments": len(base),
            "pct_at_risk": round(100 * base[TARGET].mean(), 1),
            "pct_with_vle_activity": round(100 * has, 1),
            "pct_enrollments_with_assessment_due": round(100 * share_with_due, 1),
            "n_dropped_unregistered_by_P": int(len(raw["student_info"]) - len(base)),
        })
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------------------
# 9. Feature dictionary
# --------------------------------------------------------------------------------------
def _d(feature, group, source, calc, avail, note=""):
    return {"feature": feature, "group": group, "source_csv": source,
            "calculation": calc, "available_at": avail, "notes": note}


def feature_dictionary(include_scores: bool = False, prediction_day: int = PREDICTION_DAY) -> pd.DataFrame:
    P = prediction_day
    ENR = "At enrollment (before module start)"
    REG = "At registration"
    VLE = f"Computed from VLE records with date <= {P}"
    ASM = f"Computed from submissions with date_submitted <= {P} and deadlines <= {P}"
    rows = [
        # ---- profile
        _d("code_module", "profile", "studentInfo.csv", "Module code as is (AAA-GGG)", ENR,
           "Part of the enrollment key AND a categorical feature."),
        _d("presentation_term", "profile", "studentInfo.csv",
           "Last character of code_presentation: 'B' (Feb start) or 'J' (Oct start)", ENR,
           "Year is NOT used (avoids a cohort identifier)."),
        _d("gender", "profile", "studentInfo.csv", "As is (M/F)", ENR),
        _d("region", "profile", "studentInfo.csv", "As is (13 UK regions)", ENR),
        _d("highest_education", "profile", "studentInfo.csv", "As is (ordinal categories)", ENR),
        _d("imd_band", "profile", "studentInfo.csv",
           "Index of Multiple Deprivation band; missing values replaced by the constant 'Missing'", ENR,
           "Constant fill, not fitted on data -> no leakage."),
        _d("age_band", "profile", "studentInfo.csv", "As is (0-35, 35-55, 55<=)", ENR),
        _d("disability", "profile", "studentInfo.csv", "As is (Y/N)", ENR),
        _d("num_of_prev_attempts", "profile", "studentInfo.csv", "As is", ENR),
        _d("studied_credits", "profile", "studentInfo.csv", "As is", ENR),
        _d("date_registration", "profile", "studentRegistration.csv",
           "Day of registration relative to module start (negative = before start)", REG,
           "Team to confirm it belongs to the 'profile-only' baseline (Experiment A)."),
        # ---- activity
        _d("total_clicks", "activity", "studentVle.csv", "sum(sum_click) per enrollment", VLE,
           "0 if the enrollment has no activity."),
        _d("n_vle_records", "activity", "studentVle.csv", "Number of VLE rows per enrollment", VLE),
        _d("n_active_days", "activity", "studentVle.csv", "Number of distinct dates with >= 1 click", VLE),
        _d("n_resources", "activity", "studentVle.csv", "Number of distinct id_site accessed", VLE),
        _d("avg_clicks_per_active_day", "activity", "studentVle.csv",
           "total_clicks / n_active_days (0 if no active day)", VLE),
        _d("first_activity_day", "activity", "studentVle.csv", "min(date)", VLE,
           "NaN if no activity (impute in the training pipeline)."),
        _d("last_activity_day", "activity", "studentVle.csv", "max(date)", VLE, "NaN if no activity."),
        _d("days_since_last_activity", "activity", "studentVle.csv",
           f"{P} - last_activity_day", VLE, "NaN if no activity."),
        _d("clicks_pre_start", "activity", "studentVle.csv", "Clicks with date < 0 (before module start)", VLE),
        _d("clicks_last_7d", "activity", "studentVle.csv", f"Clicks with {P-6} <= date <= {P}", VLE),
        _d("clicks_prev_7d", "activity", "studentVle.csv", f"Clicks with {P-13} <= date <= {P-7}", VLE),
        _d("click_trend", "activity", "studentVle.csv", "clicks_last_7d - clicks_prev_7d", VLE,
           "Negative = engagement dropping."),
        _d("has_vle_activity", "activity", "studentVle.csv", "1 if >= 1 VLE record by P else 0", VLE),
        # ---- assessments
        _d("n_assessments_due", "assessment", "assessments.csv (+ studentInfo for module)",
           f"Number of non-exam assessments of the module/presentation with deadline <= {P}",
           "Deadlines are published in the module schedule",
           "Same for all students of a module/presentation."),
        _d("n_due_submitted", "assessment", "studentAssessment.csv + assessments.csv",
           "Assessments due by P that have a submission with date_submitted <= P", ASM),
        _d("n_due_missed", "assessment", "studentAssessment.csv + assessments.csv",
           "n_assessments_due - n_due_submitted (deadline passed, nothing submitted by P)", ASM,
           "An assessment is never 'missed' before its deadline."),
        _d("submission_rate_due", "assessment", "studentAssessment.csv + assessments.csv",
           "n_due_submitted / n_assessments_due", ASM, "NaN when nothing is due yet (impute in pipeline)."),
        _d("weighted_submission_rate_due", "assessment", "studentAssessment.csv + assessments.csv",
           "Sum of weights of submitted due assessments / sum of weights of due assessments", ASM,
           "NaN when due weight is 0."),
        _d("n_late_submissions", "assessment", "studentAssessment.csv + assessments.csv",
           "Due assessments submitted after their deadline (date_submitted > deadline)", ASM),
        _d("mean_days_before_deadline", "assessment", "studentAssessment.csv + assessments.csv",
           "Mean of (deadline - date_submitted) over submitted due assessments", ASM,
           "Positive = early, negative = late; NaN if none."),
        _d("n_submissions_to_date", "assessment", "studentAssessment.csv",
           "Distinct assessments submitted with date_submitted <= P (including early ones not yet due)", ASM),
        _d("first_submission_day", "assessment", "studentAssessment.csv",
           "min(date_submitted) among submissions <= P", ASM, "NaN if no submission."),
        _d("n_banked_submissions", "assessment", "studentAssessment.csv",
           "Count of is_banked == 1 among submissions <= P", ASM,
           "Assessment results transferred from a previous attempt."),
    ]
    if include_scores:
        S = "Only if the mark is known at P - CONFIRM WITH TEAM"
        rows += [
            _d("mean_score_to_date", "assessment", "studentAssessment.csv",
               "Mean score of submissions <= P", S, "Risk of leakage if marks arrive after P."),
            _d("min_score_to_date", "assessment", "studentAssessment.csv", "Min score of submissions <= P", S),
            _d("n_scores_below_40", "assessment", "studentAssessment.csv",
               "Submissions <= P with score < 40", S),
        ]
    rows.append(_d("at_risk (TARGET)", "target", "studentInfo.csv",
                   "Fail/Withdrawn = 1; Pass/Distinction = 0 (from final_result)",
                   "Known only at module end - NEVER a feature"))
    return pd.DataFrame(rows)


def export_feature_dictionary(csv_path, md_path, include_scores=False, prediction_day=PREDICTION_DAY):
    df = feature_dictionary(include_scores, prediction_day)
    df.to_csv(csv_path, index=False)
    lines = ["| " + " | ".join(df.columns) + " |", "|" + "---|" * len(df.columns)]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join(str(v).replace("|", "/") for v in r) + " |")
    Path(md_path).write_text(
        f"# Feature dictionary (prediction day = {prediction_day})\n\n"
        "Enrollment key: `id_student + code_module + code_presentation`.\n\n"
        + "\n".join(lines) + "\n", encoding="utf-8")
    return df


# --------------------------------------------------------------------------------------
# 10. Saving the data contract + CLI
# --------------------------------------------------------------------------------------
def save_outputs(table, groups, log, out_dir, prediction_day, include_scores=False) -> dict:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    table_path = out_dir / f"enrollment_features_day{prediction_day}.csv"
    table.to_csv(table_path, index=False)
    contract = {
        "prediction_day": prediction_day,
        "key": KEY,
        "target": TARGET,
        "include_scores": include_scores,
        "groups": groups,
        "experiment_A_profile_only": groups["profile"],
        "experiment_B_full": groups["profile"] + groups["activity"] + groups["assessment"],
        "categorical_features": [
            "code_module", "presentation_term", "gender", "region",
            "highest_education", "imd_band", "age_band", "disability"],
        "log": log,
    }
    (out_dir / f"feature_groups_day{prediction_day}.json").write_text(
        json.dumps(contract, indent=2), encoding="utf-8")
    return {"table": table_path}


def main():
    ap = argparse.ArgumentParser(description="Build the OULAD enrollment-level feature table")
    ap.add_argument("--raw", default="data/raw")
    ap.add_argument("--out", default="data/processed")
    ap.add_argument("--day", type=int, default=PREDICTION_DAY)
    ap.add_argument("--include-scores", action="store_true")
    ap.add_argument("--docs", default="docs", help="where to write the feature dictionary")
    a = ap.parse_args()

    raw = load_raw(a.raw)
    table, groups, log = build_feature_table(raw, a.day, a.include_scores)
    checks = validate_feature_table(table, groups, a.day, log["n_enrollments_kept"])
    print(checks.to_string(index=False))
    check_no_future_information(raw, table, a.day, a.include_scores)
    print("No-future-information test: PASSED")
    save_outputs(table, groups, log, a.out, a.day, a.include_scores)
    Path(a.docs).mkdir(parents=True, exist_ok=True)
    export_feature_dictionary(Path(a.docs) / "feature_dictionary.csv",
                              Path(a.docs) / "feature_dictionary.md", a.include_scores, a.day)
    print(json.dumps(log, indent=2))


if __name__ == "__main__":
    main()
