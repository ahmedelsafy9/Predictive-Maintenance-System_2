"""
prediction.py
--------------
The single entry point the Streamlit app (and any future API) calls to
go from raw machine parameters -> full prediction report:

    predict_machine(...) returns a PredictionResult containing:
        - failure prediction (0/1) and probability
        - risk level (Low/Medium/High/Critical)
        - top SHAP-contributing features + plain-English explanation
        - maintenance recommendations (from recommendation.py)

This guarantees the exact same feature engineering + scaling used during
training is applied identically at inference time (no train/serve skew).
"""

from dataclasses import dataclass
from datetime import datetime
import numpy as np
import pandas as pd

from src.preprocessing import engineer_features
from src.utils import (
    NUMERIC_FEATURES, ENGINEERED_FEATURES, CATEGORICAL_FEATURES,
    risk_level_from_probability, load_model
)
from src.explainability import (
    build_explainer, compute_shap_values, get_top_contributing_features,
    explain_in_plain_english, clean_feature_name
)
from src.recommendation import generate_recommendations


@dataclass
class PredictionResult:
    timestamp: str
    machine_id: str
    inputs: dict
    prediction: int
    prediction_label: str
    probability: float
    risk_level: str
    top_features: pd.DataFrame
    explanation_text: str
    recommendation_report: object  # RecommendationReport


def _build_input_row(air_temp, process_temp, rotational_speed, torque, tool_wear, machine_type) -> pd.DataFrame:
    row = pd.DataFrame([{
        "Air temperature [K]": air_temp,
        "Process temperature [K]": process_temp,
        "Rotational speed [rpm]": rotational_speed,
        "Torque [Nm]": torque,
        "Tool wear [min]": tool_wear,
        "Type": machine_type,
    }])
    row = engineer_features(row)
    feature_cols = NUMERIC_FEATURES + ENGINEERED_FEATURES + CATEGORICAL_FEATURES
    return row[feature_cols]


def predict_machine(
    air_temp: float,
    process_temp: float,
    rotational_speed: float,
    torque: float,
    tool_wear: float,
    machine_type: str,
    machine_id: str = "N/A",
    model=None,
    pipeline=None,
    background_data=None,
) -> PredictionResult:
    """
    background_data: transformed X_train sample used as the SHAP background
    distribution when the model isn't a tree model (kept optional so the
    Streamlit app can cache and pass it in rather than recomputing it).
    """
    if model is None:
        model = load_model("best_model")
    if pipeline is None:
        pipeline = load_model("preprocessing_pipeline")

    raw_row = _build_input_row(air_temp, process_temp, rotational_speed, torque, tool_wear, machine_type)
    X = pipeline.transform(raw_row)

    proba = float(model.predict_proba(X)[0, 1])
    pred = int(proba >= 0.5)
    risk = risk_level_from_probability(proba)

    # ---- SHAP explanation ----
    feature_names = list(pipeline.get_feature_names_out())
    explainer = build_explainer(model, background_data if background_data is not None else X)
    shap_vals = compute_shap_values(explainer, X)
    top_features = get_top_contributing_features(shap_vals[0], feature_names, X[0], top_n=5)
    explanation_text = explain_in_plain_english(top_features)

    # ---- Recommendations ----
    rec_report = generate_recommendations(
        air_temp=air_temp, process_temp=process_temp, rotational_speed=rotational_speed,
        torque=torque, tool_wear=tool_wear, machine_type=machine_type,
        failure_probability=proba,
    )

    return PredictionResult(
        timestamp=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        machine_id=machine_id,
        inputs={
            "Air temperature [K]": air_temp,
            "Process temperature [K]": process_temp,
            "Rotational speed [rpm]": rotational_speed,
            "Torque [Nm]": torque,
            "Tool wear [min]": tool_wear,
            "Type": machine_type,
        },
        prediction=pred,
        prediction_label="Failure" if pred == 1 else "No Failure",
        probability=proba,
        risk_level=risk,
        top_features=top_features,
        explanation_text=explanation_text,
        recommendation_report=rec_report,
    )


if __name__ == "__main__":
    from src.preprocessing import full_preprocessing_run
    prep = full_preprocessing_run()
    bg = prep["X_train"][:100]

    result = predict_machine(
        air_temp=302.5, process_temp=310.2, rotational_speed=1350,
        torque=62.0, tool_wear=215, machine_type="L", machine_id="TEST-001",
        background_data=bg,
    )
    print(f"Prediction: {result.prediction_label} (p={result.probability:.3f}) | Risk: {result.risk_level}")
    print("\nTop contributing features:")
    print(result.explanation_text)
    print("\nRecommendations:")
    for line in result.recommendation_report.summary_lines():
        print(" ", line)
    print("Urgency:", result.recommendation_report.urgency)
