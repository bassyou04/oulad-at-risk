# Join diagram — OULAD feature engineering (prediction day = 28)

Final grain: **one row per enrollment** = `id_student + code_module + code_presentation`.
Every raw table is aggregated to this grain BEFORE it is joined, so rows are never multiplied.

```mermaid
flowchart TD
    SI["studentInfo.csv<br/>grain: enrollment<br/>profile + final_result"] -->|"map final_result → at_risk<br/>(Fail/Withdrawn=1, Pass/Distinction=0)"| BASE
    SR["studentRegistration.csv<br/>grain: enrollment<br/>date_registration, date_unregistration"] -->|"KEY, one-to-one"| BASE
    BASE["BASE enrollments<br/>filter: registered ≤ P AND not unregistered ≤ P<br/>grain: enrollment"]

    VLE["studentVle.csv<br/>grain: student × site × day"] -->|"filter date ≤ P<br/>groupby KEY"| VAGG["VLE aggregate<br/>1 row / enrollment"]

    SA["studentAssessment.csv<br/>grain: student × assessment"] -->|"join on id_assessment<br/>(many-to-one)"| SAJ["submissions + module,<br/>presentation, deadline, weight"]
    AS["assessments.csv<br/>grain: assessment"] --> SAJ
    AS -->|"deadline ≤ P, no exams<br/>cross with enrollments of same<br/>module + presentation"| DUE["due assessments per enrollment"]
    SAJ -->|"filter date_submitted ≤ P"| DUE
    DUE -->|"groupby KEY"| AAGG["Assessment aggregate<br/>1 row / enrollment"]

    BASE -->|"LEFT JOIN on KEY (one-to-one)"| OUT
    VAGG -->|"LEFT JOIN on KEY (one-to-one)<br/>no activity → zeros"| OUT
    AAGG -->|"LEFT JOIN on KEY (one-to-one)"| OUT
    OUT["enrollment_features_day28.csv<br/>KEY + at_risk + features"]
```

| Step | Left table (grain) | Right table (grain) | Join key | Type |
|---|---|---|---|---|
| 1 | studentInfo (enrollment) | studentRegistration (enrollment) | id_student, code_module, code_presentation | one-to-one |
| 2 | studentAssessment (student×assessment) | assessments (assessment) | id_assessment | many-to-one |
| 3 | base enrollments | due assessments (module×presentation) | code_module, code_presentation | one-to-many, then re-aggregated to enrollment |
| 4 | base ⟕ VLE aggregate | — | KEY | one-to-one (left) |
| 5 | base ⟕ assessment aggregate | — | KEY | one-to-one (left) |
