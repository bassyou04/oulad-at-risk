"""Write a small fake OULAD-shaped dataset, only to smoke-test the pipeline.

Usage: python scripts/make_synthetic_data.py <output_dir>
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

rng = np.random.default_rng(0)
out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
pres = [("AAA", "2013J"), ("BBB", "2014B"), ("CCC", "2014J")]
students = np.arange(1, 1501)

rows = []
for sid in students:
    for m, p in rng.choice(pres, size=rng.integers(1, 3), replace=False):
        rows.append((sid, m, p))
enr = pd.DataFrame(rows, columns=["id_student", "code_module", "code_presentation"])
n = len(enr)
engage = rng.normal(size=n)
res = np.where(engage + rng.normal(scale=1, size=n) > 0,
               rng.choice(["Pass", "Distinction"], n, p=[.8, .2]),
               rng.choice(["Fail", "Withdrawn"], n))
info = enr.assign(
    gender=rng.choice(["M", "F"], n), region=rng.choice(["North", "South", "Wales"], n),
    highest_education=rng.choice(["A Level", "HE", "Lower"], n),
    imd_band=rng.choice(["0-10%", "50-60%", "90-100%", "?"], n),
    age_band=rng.choice(["0-35", "35-55"], n), num_of_prev_attempts=rng.poisson(.2, n),
    studied_credits=rng.choice([60, 120], n), disability=rng.choice(["N", "Y"], n, p=[.9, .1]),
    final_result=res)
info.to_csv(out / "studentInfo.csv", index=False)

unreg = np.where(rng.random(n) < .15, rng.integers(-10, 200, n), np.nan)
enr.assign(date_registration=rng.integers(-100, 10, n),
           date_unregistration=unreg).to_csv(out / "studentRegistration.csv", index=False)

vle = pd.DataFrame({"id_site": range(100), "code_module": "AAA", "code_presentation": "2013J",
                    "activity_type": rng.choice(["resource", "oucontent", "forumng", "quiz"], 100),
                    "week_from": "", "week_to": ""})
vle.to_csv(out / "vle.csv", index=False)
sv = []
for i, r in enr.iterrows():
    for _ in range(max(0, int(rng.poisson(8 * np.exp(engage[i]))))):
        sv.append((r.code_module, r.code_presentation, r.id_student,
                   rng.integers(0, 100), rng.integers(-10, 60), rng.integers(1, 10)))
pd.DataFrame(sv, columns=["code_module", "code_presentation", "id_student", "id_site",
                          "date", "sum_click"]).to_csv(out / "studentVle.csv", index=False)

asm = pd.DataFrame([(m, p, 100 * k + j, t, d, w) for k, (m, p) in enumerate(pres)
                    for j, (t, d, w) in enumerate([("TMA", 20, 10), ("TMA", 60, 20), ("Exam", 250, 70)])],
                   columns=["code_module", "code_presentation", "id_assessment",
                            "assessment_type", "date", "weight"])
asm.to_csv(out / "assessments.csv", index=False)
sa = []
for i, r in enr.iterrows():
    for _, a in asm[(asm.code_module == r.code_module) & (asm.code_presentation == r.code_presentation)].iterrows():
        if rng.random() < 1 / (1 + np.exp(-engage[i] - 1)):
            sa.append((a.id_assessment, r.id_student, a.date + rng.integers(-5, 5), 0, rng.integers(30, 100)))
pd.DataFrame(sa, columns=["id_assessment", "id_student", "date_submitted", "is_banked",
                          "score"]).to_csv(out / "studentAssessment.csv", index=False)
pd.DataFrame({"code_module": [m for m, _ in pres], "code_presentation": [p for _, p in pres],
              "module_presentation_length": 260}).to_csv(out / "courses.csv", index=False)
print("synthetic data written to", out)
