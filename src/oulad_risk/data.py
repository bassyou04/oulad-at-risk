"""Load the OULAD CSV files and build the classification table.

One row per enrollment (id_student, code_module, code_presentation), restricted
to enrollments still active at the prediction point. Every feature only uses
information recorded on or before that day.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import DATA_DIR, KEY, MARKING_DELAY, PREDICTION_DAY, USE_SCORES

PROFILE_CAT = [
    "code_module", "gender", "region", "highest_education",
    "imd_band", "age_band", "disability",
]
PROFILE_NUM = ["num_of_prev_attempts", "studied_credits", "date_registration"]


def load_raw(data_dir=DATA_DIR) -> dict[str, pd.DataFrame]:
    names = ["studentInfo", "studentRegistration", "studentVle", "vle",
             "studentAssessment", "assessments", "courses"]
    tables = {n: pd.read_csv(f"{data_dir}/{n}.csv", na_values=["?"]) for n in names}
    for n, df in tables.items():
        tables[n] = df.loc[:, ~df.columns.str.startswith("Unnamed")]
    return tables


def make_target(student_info: pd.DataFrame) -> pd.Series:
    """Class 1 = Fail or Withdrawn, class 0 = Pass or Distinction."""
    mapping = {"Fail": 1, "Withdrawn": 1, "Pass": 0, "Distinction": 0}
    return student_info["final_result"].map(mapping).astype(int)


def active_enrollments(reg: pd.DataFrame, day: int = PREDICTION_DAY) -> pd.DataFrame:
    """Registered on or before `day` and not unregistered on or before `day`."""
    registered = reg["date_registration"].isna() | (reg["date_registration"] <= day)
    still_in = reg["date_unregistration"].isna() | (reg["date_unregistration"] > day)
    return reg.loc[registered & still_in, KEY + ["date_registration"]]


def vle_features(svle: pd.DataFrame, vle: pd.DataFrame, day: int = PREDICTION_DAY) -> pd.DataFrame:
    """Aggregate clicks per enrollment up to and including `day`."""
    s = svle[svle["date"] <= day].merge(
        vle[["id_site", "activity_type"]], on="id_site", how="left")
    g = s.groupby(KEY)
    out = pd.DataFrame({
        "vle_total_clicks": g["sum_click"].sum(),
        "vle_active_days": g["date"].nunique(),
        "vle_distinct_resources": g["id_site"].nunique(),
        "vle_clicks_before_start": s[s["date"] < 0].groupby(KEY)["sum_click"].sum(),
        "vle_clicks_last_week": s[s["date"] > day - 7].groupby(KEY)["sum_click"].sum(),
        "vle_last_active_day": g["date"].max(),
    })
    out["vle_days_since_last_active"] = day - out.pop("vle_last_active_day")
    out["vle_clicks_per_active_day"] = out["vle_total_clicks"] / out["vle_active_days"]
    for act in ["resource", "oucontent", "forumng", "quiz", "subpage", "homepage"]:
        out[f"vle_clicks_{act}"] = s[s["activity_type"] == act].groupby(KEY)["sum_click"].sum()
    return out.reset_index()


def assessment_features(sa: pd.DataFrame, assess: pd.DataFrame, day: int = PREDICTION_DAY) -> pd.DataFrame:
    """Submission behaviour up to `day`, joined on id_assessment so each
    submission is tied to the assessment of the right module presentation."""
    a = assess[assess["assessment_type"] != "Exam"]
    s = sa.merge(a, on="id_assessment", how="inner")
    s = s[s["date_submitted"] <= day].copy()
    s["days_early"] = s["date"] - s["date_submitted"]
    s["late"] = (s["days_early"] < 0).astype(int)
    g = s.groupby(KEY)
    out = pd.DataFrame({
        "asm_n_submitted": g.size(),
        "asm_n_late": g["late"].sum(),
        "asm_mean_days_early": g["days_early"].mean(),
        "asm_first_submission_day": g["date_submitted"].min(),
        "asm_n_banked": g["is_banked"].sum(),
    })
    if USE_SCORES:
        cutoff = day - MARKING_DELAY
        marked = s[(s["date"] <= cutoff) & (s["date_submitted"] <= cutoff)]
        out["asm_mean_score"] = marked.groupby(KEY)["score"].mean()
    out = out.reset_index()

    # Assessments due by `day` in each presentation -> count of missed ones.
    due = (a[a["date"] <= day].groupby(["code_module", "code_presentation"])
           .size().rename("asm_n_due").reset_index())
    return out, due


def build_table(raw: dict[str, pd.DataFrame], day: int = PREDICTION_DAY) -> pd.DataFrame:
    info = raw["studentInfo"].copy()
    info["at_risk"] = make_target(info)

    active = active_enrollments(raw["studentRegistration"], day)
    vle = vle_features(raw["studentVle"], raw["vle"], day)
    asm, due = assessment_features(raw["studentAssessment"], raw["assessments"], day)

    # Left joins keep enrollments with no recorded activity / submission.
    table = (active
             .merge(info[KEY + [c for c in PROFILE_CAT if c != "code_module"]
                         + ["num_of_prev_attempts", "studied_credits", "final_result", "at_risk"]],
                    on=KEY, how="inner", validate="one_to_one")
             .merge(vle, on=KEY, how="left", validate="one_to_one")
             .merge(asm, on=KEY, how="left", validate="one_to_one")
             .merge(due, on=["code_module", "code_presentation"], how="left"))

    count_cols = [c for c in table.columns
                  if c.startswith("vle_clicks") or c in
                  ["vle_total_clicks", "vle_active_days", "vle_distinct_resources",
                   "asm_n_submitted", "asm_n_late", "asm_n_banked", "asm_n_due"]]
    table[count_cols] = table[count_cols].fillna(0)
    table["vle_no_activity"] = (table["vle_total_clicks"] == 0).astype(int)
    table["vle_days_since_last_active"] = table["vle_days_since_last_active"].fillna(day + 30)
    table["asm_n_missed"] = (table["asm_n_due"] - table["asm_n_submitted"]).clip(lower=0)

    assert not table.duplicated(KEY).any(), "enrollment key is not unique"
    return table.reset_index(drop=True)


def feature_sets(table: pd.DataFrame) -> dict[str, dict[str, list[str]]]:
    activity = [c for c in table.columns if c.startswith(("vle_", "asm_"))
                and c != "asm_n_due"]
    return {
        "profile": {"cat": PROFILE_CAT, "num": PROFILE_NUM},
        "full": {"cat": PROFILE_CAT, "num": PROFILE_NUM + activity},
    }
