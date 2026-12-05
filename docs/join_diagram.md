# Join diagram

Aggregation level of the final table: **one row per enrollment**
`(id_student, code_module, code_presentation)`. Prediction day `D = 28`.

```mermaid
flowchart LR
    REG["studentRegistration<br/>key: enrollment<br/>filter: registered ≤ D<br/>and not unregistered ≤ D"]
    INFO["studentInfo<br/>key: enrollment<br/>profile + final_result → at_risk"]
    SVLE["studentVle<br/>grain: enrollment × site × day<br/>filter: date ≤ D"]
    VLE["vle<br/>key: id_site"]
    SA["studentAssessment<br/>grain: student × assessment<br/>filter: date_submitted ≤ D"]
    AS["assessments<br/>key: id_assessment<br/>(module, presentation, deadline)<br/>Exams excluded"]

    SVLE -- "id_site (left)" --> VLEAGG
    VLE --> VLEAGG["VLE aggregates<br/>GROUP BY enrollment"]
    SA -- "id_assessment (inner)" --> ASAGG
    AS --> ASAGG["Submission aggregates<br/>GROUP BY enrollment"]
    AS --> DUE["Assessments due ≤ D<br/>GROUP BY module, presentation"]

    REG -- "enrollment key (inner, 1:1)" --> T[(Classification table<br/>1 row / enrollment)]
    INFO -- "enrollment key (inner, 1:1)" --> T
    VLEAGG -- "enrollment key (left, 1:1)<br/>missing → 0" --> T
    ASAGG -- "enrollment key (left, 1:1)<br/>missing → 0" --> T
    DUE -- "module, presentation (left)" --> T
```

Notes
- `studentAssessment` has no module columns: joining it to `assessments` on
  `id_assessment` attaches the right `code_module` / `code_presentation`.
- Activity is filtered and aggregated **before** the final join, so the join is
  1:1 and does not duplicate rows. `validate="one_to_one"` and a final
  uniqueness assertion check this in `src/oulad_risk/data.py`.
- Left joins keep enrollments with no recorded activity or submission.
