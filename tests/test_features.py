"""Tests on a tiny synthetic OULAD (no real data needed). Run: pytest tests/ -q"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.oulad_risk.features import (KEY, build_feature_table, check_no_future_information,  # noqa: E402
                          validate_feature_table, prediction_point_summary)

P = 28


def make_raw():
    def si(s, mod, pres, res):
        return dict(code_module=mod, code_presentation=pres, id_student=s, gender="M",
                    region="Wales", highest_education="A Level or Equivalent", imd_band=None,
                    age_band="0-35", num_of_prev_attempts=0, studied_credits=60,
                    disability="N", final_result=res)

    student_info = pd.DataFrame([
        si(1, "AAA", "2013J", "Pass"),
        si(2, "AAA", "2013J", "Withdrawn"),   # unregisters day 10 -> dropped
        si(3, "AAA", "2013J", "Fail"),        # no VLE activity -> kept with zeros
        si(4, "AAA", "2013J", "Withdrawn"),   # unregisters day 50 -> kept
        si(5, "AAA", "2013J", "Pass"),        # registers day 40 -> dropped
        si(1, "BBB", "2014B", "Distinction"), # same student, 2nd enrollment, nothing due
    ])
    reg = pd.DataFrame([
        ("AAA", "2013J", 1, -20, np.nan), ("AAA", "2013J", 2, -10, 10),
        ("AAA", "2013J", 3, -5, np.nan), ("AAA", "2013J", 4, -30, 50),
        ("AAA", "2013J", 5, 40, np.nan), ("BBB", "2014B", 1, -15, np.nan),
    ], columns=["code_module", "code_presentation", "id_student",
                "date_registration", "date_unregistration"])
    assessments = pd.DataFrame([
        ("AAA", "2013J", 1, "TMA", 19, 50.0), ("AAA", "2013J", 2, "TMA", 40, 50.0),
        ("AAA", "2013J", 3, "Exam", np.nan, 100.0), ("BBB", "2014B", 4, "TMA", 60, 100.0),
    ], columns=["code_module", "code_presentation", "id_assessment",
                "assessment_type", "date", "weight"])
    sa = pd.DataFrame([
        (1, 1, 15, 0, 80), (1, 2, 25, 0, 70),   # on time; early for a later deadline
        (3, 1, 25, 0, 30),                      # late (deadline 19)
        (4, 2, 45, 0, 60),                      # after P -> must be ignored
    ], columns=["id_student", "id_assessment", "date_submitted", "is_banked", "score"])
    vle = pd.DataFrame([
        ("AAA", "2013J", 1, 11, -5, 3), ("AAA", "2013J", 1, 11, 0, 5),
        ("AAA", "2013J", 1, 12, 20, 10), ("AAA", "2013J", 1, 12, 28, 2),
        ("AAA", "2013J", 1, 12, 29, 100),       # future -> ignored
        ("AAA", "2013J", 4, 11, 3, 4),
    ], columns=["code_module", "code_presentation", "id_student", "id_site", "date", "sum_click"])
    return dict(student_info=student_info, student_registration=reg, student_vle=vle,
                student_assessment=sa, assessments=assessments)


def test_table_and_features():
    raw = make_raw()
    t, groups, log = build_feature_table(raw, P)
    assert len(t) == 4 and log["n_enrollments_kept"] == 4
    assert not t.duplicated(KEY).any()
    validate_feature_table(t, groups, P, 4)

    r = t.set_index(KEY)
    s1 = r.loc[(1, "AAA", "2013J")]
    assert s1.total_clicks == 20 and s1.n_active_days == 4 and s1.n_resources == 2
    assert s1.clicks_pre_start == 3 and s1.last_activity_day == 28
    assert s1.days_since_last_activity == 0
    assert s1.clicks_last_7d == 2 and s1.clicks_prev_7d == 10 and s1.click_trend == -8
    assert s1.n_assessments_due == 1 and s1.n_due_submitted == 1 and s1.n_due_missed == 0
    assert s1.n_late_submissions == 0 and s1.mean_days_before_deadline == 4
    assert s1.n_submissions_to_date == 2          # includes the early one

    s3 = r.loc[(3, "AAA", "2013J")]               # no activity, late submission
    assert s3.total_clicks == 0 and s3.has_vle_activity == 0
    assert s3.n_late_submissions == 1 and s3.mean_days_before_deadline == -6

    s4 = r.loc[(4, "AAA", "2013J")]               # missed the due assessment
    assert s4.n_due_missed == 1 and s4.submission_rate_due == 0
    assert s4.n_submissions_to_date == 0          # day-45 submission ignored

    b = r.loc[(1, "BBB", "2014B")]                # nothing due yet
    assert b.n_assessments_due == 0 and np.isnan(b.submission_rate_due)


def test_dropped_enrollments():
    t, _, log = build_feature_table(make_raw(), P)
    assert set(t.id_student) == {1, 3, 4}
    assert log["n_dropped_unregistered_by_P"] == 1
    assert log["n_dropped_not_yet_registered"] == 1


def test_no_future_information_and_scores():
    raw = make_raw()
    t, _, _ = build_feature_table(raw, P)
    assert check_no_future_information(raw, t, P)
    ts, g, _ = build_feature_table(raw, P, include_scores=True)
    assert check_no_future_information(raw, ts, P, include_scores=True)
    assert ts.set_index(KEY).loc[(1, "AAA", "2013J")].mean_score_to_date == 75


def test_question_mark_is_missing(tmp_path):
    """OULAD writes missing values as '?': they must become the 'Missing' imd_band category."""
    from src.oulad_risk.features import CSV_FILES, load_raw
    raw = make_raw()
    raw["student_info"].loc[0, "imd_band"] = "?"
    raw["student_info"].loc[1, "imd_band"] = "20-30%"
    for name, fname in CSV_FILES.items():
        raw[name].to_csv(tmp_path / fname, index=False)
    loaded = load_raw(tmp_path)
    assert loaded["student_info"]["imd_band"].isna().sum() == 5   # '?' + the 4 empty cells
    t, _, _ = build_feature_table(loaded, P)
    assert "?" not in set(t["imd_band"]) and "Missing" in set(t["imd_band"])


def test_prediction_point_summary():
    s = prediction_point_summary(make_raw(), days=(14, 28))
    assert list(s.prediction_day) == [14, 28]
