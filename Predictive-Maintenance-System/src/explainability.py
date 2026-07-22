"""
explainability.py
------------------
Wraps SHAP so the rest of the app can ask, in plain English, "why did the
model predict this?" without knowing anything about SHAP's API.

We use TreeExplainer when the underlying model is tree-based (Random
Forest, XGBoost, AdaBoost, Gradient Boosting, Extra Trees, Decision Tree)
since it's exact and fast. For any other model family we fall back to
the model-agnostic KernelExplainer on a small background sample.
"""

import numpy as np
import pandas as pd
import shap

TREE_BASED_MODELS = (
    "RandomForestClassifier", "XGBClassifier",
    "GradientBoostingClassifier", "ExtraTreesClassifier", "DecisionTreeClassifier",
)
# Note: AdaBoostClassifier is intentionally excluded — SHAP's TreeExplainer
# does not support sklearn's AdaBoost implementation, so it falls back to
# the model-agnostic KernelExplainer below.


def build_explainer(model, background_data: np.ndarray):
    model_name = type(model).__name__
    if model_name in TREE_BASED_MODELS:
        return shap.TreeExplainer(model)
    else:
        # KernelExplainer is slow -> use a small representative background sample
        sample = shap.sample(background_data, min(50, len(background_data)))
        predict_fn = lambda x: model.predict_proba(x)[:, 1]
        return shap.KernelExplainer(predict_fn, sample)


def compute_shap_values(explainer, X: np.ndarray):
    """
    Returns a 1D array of SHAP values for the POSITIVE (failure) class,
    regardless of whether the explainer returns a list (per-class) or
    a single array (binary output).
    """
    raw = explainer.shap_values(X)

    if isinstance(raw, list):
        # [class0_values, class1_values]
        return np.array(raw[1])
    raw = np.array(raw)
    if raw.ndim == 3:
        # shape (n_samples, n_features, n_classes)
        return raw[:, :, 1]
    return raw


def get_top_contributing_features(shap_values_row: np.ndarray, feature_names: list, feature_values_row,
                                   top_n: int = 5) -> pd.DataFrame:
    """
    Builds a tidy dataframe of the top-N features driving a single
    prediction, ranked by absolute SHAP impact, with direction (increases
    / decreases failure risk) so the UI/PDF can render it in plain English.
    """
    df = pd.DataFrame({
        "feature": feature_names,
        "shap_value": shap_values_row,
        "feature_value": feature_values_row,
    })
    df["abs_impact"] = df["shap_value"].abs()
    df["direction"] = np.where(df["shap_value"] > 0, "increases risk", "decreases risk")
    df = df.sort_values("abs_impact", ascending=False).head(top_n)
    return df.reset_index(drop=True)


def clean_feature_name(raw_name: str) -> str:
    """'num__Torque [Nm]' -> 'Torque [Nm]'; 'cat__Type_H' -> 'Type = H'"""
    name = raw_name.replace("num__", "").replace("cat__", "")
    if "Type_" in name:
        name = name.replace("Type_", "Type = ")
    return name


def explain_in_plain_english(top_features_df: pd.DataFrame) -> str:
    """Turns the top-features dataframe into a short natural-language paragraph."""
    lines = []
    for _, row in top_features_df.iterrows():
        clean_name = clean_feature_name(row["feature"])
        lines.append(
            f"- **{clean_name}** (value: {row['feature_value']:.2f}) {row['direction']} "
            f"by {abs(row['shap_value']):.3f} (SHAP impact)."
        )
    return "\n".join(lines)
