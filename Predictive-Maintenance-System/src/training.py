"""
training.py
-----------
Trains and compares multiple classification models on the predictive
maintenance dataset, scores them on a full metric suite, selects the
best model, tunes it, and persists every artifact the Streamlit app
needs (model, preprocessing pipeline, comparison table, ROC/PR curve
data, confusion matrices).

WHY RECALL IS THE PRIMARY SELECTION METRIC
--------------------------------------------
In predictive maintenance, a False Negative (predicting "No Failure"
when the machine actually fails) is far more expensive than a False
Positive (flagging a healthy machine for inspection). A missed failure
can mean unplanned downtime, safety incidents, and costly emergency
repairs — while a false alarm only costs a short, low-cost inspection.
Recall = TP / (TP + FN) directly measures how many real failures the
model catches, so we optimise for it first, while still reporting
Precision/F1/ROC-AUC for a complete picture.
"""

import time
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import (
    RandomForestClassifier, ExtraTreesClassifier,
    GradientBoostingClassifier, AdaBoostClassifier
)
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.model_selection import cross_val_score, RandomizedSearchCV, StratifiedKFold
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, classification_report,
    roc_curve, precision_recall_curve
)
from xgboost import XGBClassifier

from src.preprocessing import full_preprocessing_run
from src.utils import MODELS_DIR, REPORTS_DIR, Timer, save_model, save_json


MODEL_REGISTRY = {
    "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
    "Decision Tree": DecisionTreeClassifier(random_state=42),
    "Random Forest": RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1),
    "Extra Trees": ExtraTreesClassifier(n_estimators=200, random_state=42, n_jobs=-1),
    "Gradient Boosting": GradientBoostingClassifier(random_state=42),
    "AdaBoost": AdaBoostClassifier(random_state=42),
    "XGBoost": XGBClassifier(
        random_state=42, eval_metric="logloss", n_jobs=-1, verbosity=0
    ),
    "SVM": SVC(probability=True, random_state=42),
    "KNN": KNeighborsClassifier(n_neighbors=7),
    "Naive Bayes": GaussianNB(),
}


def evaluate_model(model, X_train, y_train, X_test, y_test, cv_folds=5):
    with Timer() as train_timer:
        model.fit(X_train, y_train)
    train_time = train_timer.elapsed

    with Timer() as pred_timer:
        y_pred = model.predict(X_test)
    pred_time = pred_timer.elapsed

    if hasattr(model, "predict_proba"):
        y_proba = model.predict_proba(X_test)[:, 1]
    else:
        y_proba = model.decision_function(X_test)
        y_proba = (y_proba - y_proba.min()) / (y_proba.max() - y_proba.min())

    cv_scores = cross_val_score(
        model, X_train, y_train, cv=StratifiedKFold(cv_folds, shuffle=True, random_state=42),
        scoring="recall", n_jobs=-1
    )

    metrics = {
        "Accuracy": accuracy_score(y_test, y_pred),
        "Precision": precision_score(y_test, y_pred, zero_division=0),
        "Recall": recall_score(y_test, y_pred, zero_division=0),
        "F1 Score": f1_score(y_test, y_pred, zero_division=0),
        "ROC AUC": roc_auc_score(y_test, y_proba),
        "CV Recall (mean)": cv_scores.mean(),
        "CV Recall (std)": cv_scores.std(),
        "Training Time (s)": train_time,
        "Prediction Time (s)": pred_time,
    }

    extras = {
        "confusion_matrix": confusion_matrix(y_test, y_pred).tolist(),
        "classification_report": classification_report(y_test, y_pred, zero_division=0, output_dict=True),
        "roc_curve": roc_curve(y_test, y_proba),
        "pr_curve": precision_recall_curve(y_test, y_proba),
        "y_proba": y_proba,
        "y_pred": y_pred,
    }

    return model, metrics, extras


def train_and_compare_all(X_train, y_train, X_test, y_test):
    results = {}
    fitted_models = {}
    extras_by_model = {}

    for name, model in MODEL_REGISTRY.items():
        print(f"Training {name} ...")
        fitted, metrics, extras = evaluate_model(model, X_train, y_train, X_test, y_test)
        results[name] = metrics
        fitted_models[name] = fitted
        extras_by_model[name] = extras

    comparison_df = pd.DataFrame(results).T.sort_values("Recall", ascending=False)
    return comparison_df, fitted_models, extras_by_model


def select_best_model(comparison_df: pd.DataFrame) -> str:
    """Best model = highest Recall (ties broken by ROC AUC)."""
    ranked = comparison_df.sort_values(["Recall", "ROC AUC"], ascending=False)
    return ranked.index[0]


def tune_best_model(best_name, X_train, y_train):
    """Light RandomizedSearchCV tuning tailored to the winning model family."""
    param_grids = {
        "Random Forest": {
            "n_estimators": [150, 200, 300, 400],
            "max_depth": [None, 8, 12, 16],
            "min_samples_split": [2, 4, 6],
            "class_weight": [None, "balanced"],
        },
        "Extra Trees": {
            "n_estimators": [150, 200, 300, 400],
            "max_depth": [None, 8, 12, 16],
            "min_samples_split": [2, 4, 6],
        },
        "XGBoost": {
            "n_estimators": [100, 200, 300],
            "max_depth": [3, 5, 7, 9],
            "learning_rate": [0.01, 0.05, 0.1, 0.2],
            "subsample": [0.7, 0.85, 1.0],
        },
        "Gradient Boosting": {
            "n_estimators": [100, 200, 300],
            "max_depth": [2, 3, 4, 5],
            "learning_rate": [0.01, 0.05, 0.1, 0.2],
        },
        "Decision Tree": {
            "max_depth": [None, 5, 8, 12, 16],
            "min_samples_split": [2, 4, 6, 10],
            "class_weight": [None, "balanced"],
        },
        "Logistic Regression": {
            "C": [0.01, 0.1, 1, 10, 100],
            "class_weight": [None, "balanced"],
        },
        "AdaBoost": {
            "n_estimators": [50, 100, 150, 200, 300],
            "learning_rate": [0.01, 0.05, 0.1, 0.5, 1.0],
        },
        "SVM": {
            "C": [0.1, 1, 10, 100],
            "kernel": ["rbf", "linear"],
            "gamma": ["scale", "auto"],
            "class_weight": [None, "balanced"],
        },
    }

    base_model = MODEL_REGISTRY.get(best_name)
    grid = param_grids.get(best_name)

    if base_model is None or grid is None:
        # No tuning grid defined for this model family -> return as-is.
        return None, None

    search = RandomizedSearchCV(
        base_model, grid, n_iter=15, scoring="recall", cv=3,
        random_state=42, n_jobs=-1
    )
    search.fit(X_train, y_train)
    return search.best_estimator_, search.best_params_


def run_full_training_pipeline(forced_model_name: str = None):
    """
    forced_model_name: if provided, skip Recall-based auto-selection and use this
    model instead (must be a key in MODEL_REGISTRY). Useful when a specific model
    family is preferred for deployment reasons (e.g. inference speed, maturity of
    tooling, team familiarity) even if it isn't the top-Recall performer.
    """
    prep = full_preprocessing_run()

    comparison_df, fitted_models, extras_by_model = train_and_compare_all(
        prep["X_train"], prep["y_train"], prep["X_test"], prep["y_test"]
    )

    if forced_model_name is not None:
        best_name = forced_model_name
        print(f"\nUsing forced model selection: {best_name} "
              f"(Recall-based winner was {select_best_model(comparison_df)})")
    else:
        best_name = select_best_model(comparison_df)
        print(f"\nBest model by Recall: {best_name}")

    tuned_model, best_params = tune_best_model(best_name, prep["X_train"], prep["y_train"])

    final_model = fitted_models[best_name]
    tuned_metrics = None
    if tuned_model is not None:
        _, tuned_metrics, tuned_extras = evaluate_model(
            tuned_model, prep["X_train"], prep["y_train"], prep["X_test"], prep["y_test"]
        )
        # Keep tuned model only if it's at least as good on recall
        if tuned_metrics["Recall"] >= comparison_df.loc[best_name, "Recall"]:
            final_model = tuned_model
            extras_by_model[best_name] = tuned_extras
            print(f"Tuned model improved/matched recall -> using tuned {best_name}")
        else:
            print(f"Tuned model did not improve recall -> keeping untuned {best_name}")

    # ---- Persist everything the app / notebooks need ----
    save_model(final_model, "best_model")
    save_model(prep["pipeline"], "preprocessing_pipeline")

    comparison_df.to_csv(REPORTS_DIR / "model_comparison.csv")

    best_extras = extras_by_model[best_name]
    save_json({
        "best_model_name": best_name,
        "selection_method": "forced" if forced_model_name else "recall",
        "recall_ranked_winner": select_best_model(comparison_df),
        "best_params": best_params,
        "feature_names": prep["feature_names"],
        "before_tuning_metrics": comparison_df.loc[best_name].to_dict(),
        "after_tuning_metrics": tuned_metrics,
        "confusion_matrix": best_extras["confusion_matrix"],
        "classification_report": best_extras["classification_report"],
    }, REPORTS_DIR / "best_model_report.json")

    # Save ROC / PR curve points for the app to plot without recomputation
    fpr, tpr, _ = best_extras["roc_curve"]
    prec, rec, _ = best_extras["pr_curve"]
    save_json({
        "roc": {"fpr": fpr.tolist(), "tpr": tpr.tolist()},
        "pr": {"precision": prec.tolist(), "recall": rec.tolist()},
    }, REPORTS_DIR / "curves.json")

    print("\nSaved: models/best_model.joblib, models/preprocessing_pipeline.joblib")
    print("Saved: reports/model_comparison.csv, reports/best_model_report.json, reports/curves.json")

    return comparison_df, best_name, final_model


if __name__ == "__main__":
    import sys
    forced = sys.argv[1] if len(sys.argv) > 1 else None
    comparison_df, best_name, final_model = run_full_training_pipeline(forced_model_name=forced)
    print("\n=== MODEL COMPARISON (sorted by Recall) ===")
    print(comparison_df.round(4))
