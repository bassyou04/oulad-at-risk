"""Grouped splits, model zoo, tuning and alert-budget evaluation."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (BaggingClassifier, HistGradientBoostingClassifier,
                              RandomForestClassifier)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, confusion_matrix,
                             precision_score, recall_score)
from sklearn.model_selection import (GridSearchCV, GroupShuffleSplit,
                                     StratifiedGroupKFold)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

from .config import ALERT_BUDGET, N_SPLITS, RANDOM_STATE, TEST_SIZE


def grouped_train_test_split(table, test_size=TEST_SIZE, seed=RANDOM_STATE):
    """All enrollments of one student land in the same split."""
    gss = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
    tr, te = next(gss.split(table, table["at_risk"], groups=table["id_student"]))
    return table.iloc[tr].reset_index(drop=True), table.iloc[te].reset_index(drop=True)


def preprocessor(cat, num):
    # Fitted inside each CV training fold because it lives in the Pipeline.
    return ColumnTransformer([
        ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                          ("ohe", OneHotEncoder(handle_unknown="ignore"))]), cat),
        ("num", Pipeline([("imp", SimpleImputer(strategy="median")),
                          ("sc", StandardScaler())]), num),
    ], sparse_threshold=0)  # HistGradientBoosting rejects sparse input


def model_grid():
    rs = RANDOM_STATE
    return {
        "logreg": (LogisticRegression(max_iter=2000, class_weight="balanced"),
                   {"clf__C": [0.01, 0.1, 1, 10]}),
        "knn": (KNeighborsClassifier(),
                {"clf__n_neighbors": [15, 51, 101], "clf__weights": ["uniform", "distance"]}),
        "tree": (DecisionTreeClassifier(random_state=rs, class_weight="balanced"),
                 {"clf__max_depth": [4, 6, 10], "clf__min_samples_leaf": [20, 100]}),
        "bagging": (BaggingClassifier(DecisionTreeClassifier(min_samples_leaf=10),
                                      n_estimators=100, random_state=rs, n_jobs=-1),
                    {"clf__max_samples": [0.5, 1.0]}),
        "random_forest": (RandomForestClassifier(n_estimators=300, random_state=rs,
                                                 n_jobs=-1, class_weight="balanced_subsample"),
                          {"clf__max_depth": [None, 12], "clf__min_samples_leaf": [5, 20]}),
        "hist_gb": (HistGradientBoostingClassifier(random_state=rs),
                    {"clf__learning_rate": [0.05, 0.1], "clf__max_leaf_nodes": [15, 31]}),
    }


def tune(name, train, cat, num, n_splits=N_SPLITS):
    est, grid = model_grid()[name]
    pipe = Pipeline([("prep", preprocessor(cat, num)), ("clf", est)])
    cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_STATE)
    search = GridSearchCV(pipe, grid, scoring="average_precision", cv=cv, n_jobs=-1)
    search.fit(train[cat + num], train["at_risk"], groups=train["id_student"])
    return search


def evaluate_at_budget(y_true, scores, budget=ALERT_BUDGET):
    """Flag the top `budget` share of enrollments by score."""
    y_true = np.asarray(y_true)
    k = int(np.ceil(budget * len(scores)))
    flagged = np.zeros(len(scores), dtype=int)
    flagged[np.argsort(-scores, kind="stable")[:k]] = 1
    tn, fp, fn, tp = confusion_matrix(y_true, flagged, labels=[0, 1]).ravel()
    return {
        "average_precision": average_precision_score(y_true, scores),
        "n_alerts": k,
        "precision_at_budget": precision_score(y_true, flagged, zero_division=0),
        "recall_at_budget": recall_score(y_true, flagged, zero_division=0),
        "at_risk_flagged (TP)": int(tp),
        "at_risk_missed (FN)": int(fn),
        "alerts_on_passers (FP)": int(fp),
        "passers_not_flagged (TN)": int(tn),
        "confusion_matrix": np.array([[tn, fp], [fn, tp]]),
        "flagged": flagged,
    }
