"""
app.py
------
Predictive Maintenance System - Streamlit Application

An industrial-styled, dark-theme dashboard that lets a user explore the
data, compare models, run live predictions with SHAP explanations and
rule-based maintenance recommendations, review prediction history, and
export a PDF report.

Run with:  streamlit run app.py
"""

import os
import sys
from datetime import datetime

import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from src.utils import (
    RAW_DATA_PATH, MODELS_DIR, REPORTS_DIR, HISTORY_PATH,
    NUMERIC_FEATURES, ENGINEERED_FEATURES, load_json, load_model,
    risk_level_from_probability
)
from src.preprocessing import full_preprocessing_run, prepare_features
from src.prediction import predict_machine
from src.explainability import clean_feature_name
from src.report_generator import generate_pdf_report


# =========================================================================
# PAGE CONFIG + THEME
# =========================================================================
st.set_page_config(
    page_title="Predictive Maintenance System",
    page_icon="⚙️",
    layout="wide",
    initial_sidebar_state="expanded",
)

PRIMARY = "#FF8C42"      # industrial amber - CTAs, warnings
ACCENT = "#00C2A8"        # teal - healthy status, data highlights
BG = "#0B1220"
SURFACE = "#131B2E"
SURFACE_LIGHT = "#1B2740"
TEXT = "#E8EDF4"
MUTED = "#8A94A6"
RISK_COLORS = {"Low": "#2ECC71", "Medium": "#F1C40F", "High": "#E67E22", "Critical": "#E74C3C"}

CUSTOM_CSS = f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Chakra+Petch:wght@500;600;700&family=Inter:wght@400;500;600;700&display=swap');

html, body, [class*="css"]  {{
    font-family: 'Inter', sans-serif;
}}
h1, h2, h3, .metric-label {{
    font-family: 'Chakra Petch', sans-serif !important;
    letter-spacing: 0.02em;
}}
.stApp {{
    background: linear-gradient(180deg, {BG} 0%, #0E1626 100%);
    color: {TEXT};
}}
section[data-testid="stSidebar"] {{
    background-color: {SURFACE};
    border-right: 1px solid #22304A;
}}
.pms-card {{
    background: {SURFACE};
    border: 1px solid #22304A;
    border-radius: 12px;
    padding: 18px 20px;
    margin-bottom: 14px;
}}
.pms-kpi-value {{
    font-family: 'Chakra Petch', sans-serif;
    font-size: 30px;
    font-weight: 700;
    color: {PRIMARY};
}}
.pms-kpi-label {{
    font-size: 12px;
    color: {MUTED};
    text-transform: uppercase;
    letter-spacing: 0.08em;
}}
.pms-badge {{
    display: inline-block;
    padding: 4px 12px;
    border-radius: 999px;
    font-weight: 600;
    font-size: 13px;
}}
.pms-hero {{
    border-radius: 16px;
    padding: 28px 32px;
    background: radial-gradient(circle at 20% 20%, rgba(255,140,66,0.18), transparent 55%),
                radial-gradient(circle at 80% 0%, rgba(0,194,168,0.15), transparent 50%),
                {SURFACE};
    border: 1px solid #22304A;
    margin-bottom: 20px;
}}
.pms-divider {{
    border-top: 1px solid #22304A;
    margin: 10px 0 18px 0;
}}
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

PLOTLY_TEMPLATE = go.layout.Template()
PLOTLY_TEMPLATE.layout = go.Layout(
    paper_bgcolor=SURFACE,
    plot_bgcolor=SURFACE,
    font=dict(color=TEXT, family="Inter"),
    colorway=[PRIMARY, ACCENT, "#5DADE2", "#E74C3C", "#9B59B6", "#F1C40F"],
    xaxis=dict(gridcolor="#22304A", zerolinecolor="#22304A"),
    yaxis=dict(gridcolor="#22304A", zerolinecolor="#22304A"),
    legend=dict(bgcolor="rgba(0,0,0,0)"),
)


# =========================================================================
# CACHED LOADERS
# =========================================================================
@st.cache_data(show_spinner=False)
def get_clean_data():
    df = pd.read_csv(RAW_DATA_PATH)
    df_clean = prepare_features(df.drop_duplicates())
    return df_clean


@st.cache_resource(show_spinner=False)
def get_model_and_pipeline():
    model = load_model("best_model")
    pipeline = load_model("preprocessing_pipeline")
    return model, pipeline


@st.cache_data(show_spinner=False)
def get_reports():
    comparison_df = pd.read_csv(REPORTS_DIR / "model_comparison.csv", index_col=0)
    best_report = load_json(REPORTS_DIR / "best_model_report.json")
    curves = load_json(REPORTS_DIR / "curves.json")
    return comparison_df, best_report, curves


@st.cache_data(show_spinner=False)
def get_background_sample():
    prep = full_preprocessing_run()
    return prep["X_train"][:100]


def load_history() -> pd.DataFrame:
    if HISTORY_PATH.exists():
        return pd.read_csv(HISTORY_PATH)
    return pd.DataFrame(columns=[
        "Timestamp", "Machine ID", "Type", "Air temperature [K]", "Process temperature [K]",
        "Rotational speed [rpm]", "Torque [Nm]", "Tool wear [min]",
        "Prediction", "Probability", "Risk Level", "Urgency"
    ])


def append_history(result):
    df = load_history()
    row = {
        "Timestamp": result.timestamp,
        "Machine ID": result.machine_id,
        "Type": result.inputs["Type"],
        "Air temperature [K]": result.inputs["Air temperature [K]"],
        "Process temperature [K]": result.inputs["Process temperature [K]"],
        "Rotational speed [rpm]": result.inputs["Rotational speed [rpm]"],
        "Torque [Nm]": result.inputs["Torque [Nm]"],
        "Tool wear [min]": result.inputs["Tool wear [min]"],
        "Prediction": result.prediction_label,
        "Probability": round(result.probability, 4),
        "Risk Level": result.risk_level,
        "Urgency": result.recommendation_report.urgency,
    }
    df = pd.concat([df, pd.DataFrame([row])], ignore_index=True)
    df.to_csv(HISTORY_PATH, index=False)
    return df


def risk_badge(risk: str) -> str:
    color = RISK_COLORS.get(risk, MUTED)
    return f'<span class="pms-badge" style="background:{color}22;color:{color};border:1px solid {color}66;">{risk}</span>'


def gauge_chart(probability: float, risk: str):
    color = RISK_COLORS.get(risk, PRIMARY)
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=probability * 100,
        number={"suffix": "%", "font": {"size": 36, "color": TEXT}},
        gauge={
            "axis": {"range": [0, 100], "tickcolor": MUTED},
            "bar": {"color": color},
            "bgcolor": SURFACE_LIGHT,
            "borderwidth": 0,
            "steps": [
                {"range": [0, 25], "color": "rgba(46,204,113,0.2)"},
                {"range": [25, 50], "color": "rgba(241,196,15,0.2)"},
                {"range": [50, 75], "color": "rgba(230,126,34,0.2)"},
                {"range": [75, 100], "color": "rgba(231,76,60,0.2)"},
            ],
        },
        title={"text": "Failure Probability", "font": {"size": 14, "color": MUTED}},
    ))
    fig.update_layout(template=PLOTLY_TEMPLATE, height=280, margin=dict(l=20, r=20, t=50, b=10))
    return fig


# =========================================================================
# SIDEBAR NAVIGATION
# =========================================================================
st.sidebar.markdown(
    f"<h2 style='color:{PRIMARY};margin-bottom:0;'>⚙️ PredictMaint</h2>"
    f"<p style='color:{MUTED};font-size:13px;margin-top:2px;'>Industrial Failure Intelligence</p>",
    unsafe_allow_html=True,
)
st.sidebar.markdown("<div class='pms-divider'></div>", unsafe_allow_html=True)

PAGES = [
    "🏠 Home", "📊 EDA Dashboard", "🧠 Model Performance", "🔮 Prediction",
    "🔍 Explainability", "🛠️ Maintenance Recommendation", "🗂️ Prediction History", "ℹ️ About"
]
page = st.sidebar.radio("Navigate", PAGES, label_visibility="collapsed")

st.sidebar.markdown("<div class='pms-divider'></div>", unsafe_allow_html=True)
try:
    _, best_report_sidebar, _ = get_reports()
    st.sidebar.markdown(
        f"<div class='pms-card'><div class='pms-kpi-label'>Active Model</div>"
        f"<div class='pms-kpi-value' style='font-size:20px;'>{best_report_sidebar['best_model_name']}</div></div>",
        unsafe_allow_html=True,
    )
except FileNotFoundError:
    st.sidebar.warning("Run `python -m src.training` first to generate model artifacts.")

if "last_result" not in st.session_state:
    st.session_state.last_result = None


# =========================================================================
# HOME
# =========================================================================
def render_home():
    df = get_clean_data()
    try:
        comparison_df, best_report, _ = get_reports()
        has_model = True
    except FileNotFoundError:
        has_model = False

    st.markdown(f"""
    <div class='pms-hero'>
        <h1 style='margin-bottom:6px;'>Predictive Maintenance System</h1>
        <p style='color:{MUTED};font-size:16px;max-width:720px;'>
        A machine-learning system that predicts equipment failure before it happens —
        combining supervised classification, SHAP explainability, and a rule-based
        maintenance recommendation engine into one industrial dashboard.
        </p>
    </div>
    """, unsafe_allow_html=True)

    total = len(df)
    failures = int(df["Target"].sum())
    failure_rate = failures / total * 100

    kpis = [
        ("Total Machines Logged", f"{total:,}"),
        ("Observed Failures", f"{failures:,}"),
        ("Failure Rate", f"{failure_rate:.2f}%"),
        ("Machine Types", f"{df['Type'].nunique()}"),
    ]
    cols = st.columns(4)
    for c, (label, value) in zip(cols, kpis):
        c.markdown(
            f"<div class='pms-card'><div class='pms-kpi-label'>{label}</div>"
            f"<div class='pms-kpi-value'>{value}</div></div>", unsafe_allow_html=True
        )

    st.markdown("### Model Snapshot")
    if has_model:
        m = best_report["before_tuning_metrics"]
        cols2 = st.columns(5)
        metric_pairs = [
            ("Model", best_report["best_model_name"]),
            ("Recall", f"{m['Recall']*100:.1f}%"),
            ("Precision", f"{m['Precision']*100:.1f}%"),
            ("F1 Score", f"{m['F1 Score']*100:.1f}%"),
            ("ROC AUC", f"{m['ROC AUC']*100:.1f}%"),
        ]
        for c, (label, value) in zip(cols2, metric_pairs):
            c.markdown(
                f"<div class='pms-card'><div class='pms-kpi-label'>{label}</div>"
                f"<div class='pms-kpi-value' style='font-size:22px;'>{value}</div></div>",
                unsafe_allow_html=True
            )
    else:
        st.info("No trained model found yet. Run `python -m src.training` to train and generate model artifacts.")

    st.markdown("### System Workflow")
    workflow = go.Figure()
    steps = ["Raw Sensor\nData", "Cleaning &\nFeature Eng.", "Preprocessing\nPipeline",
             "Model Training\n& Selection", "SHAP\nExplainability", "Maintenance\nRecommendation", "Dashboard &\nPDF Report"]
    x = list(range(len(steps)))
    workflow.add_trace(go.Scatter(
        x=x, y=[0]*len(steps), mode="markers+text", text=steps, textposition="bottom center",
        marker=dict(size=26, color=PRIMARY, line=dict(width=2, color=ACCENT)),
        textfont=dict(color=TEXT, size=11),
    ))
    for i in range(len(steps)-1):
        workflow.add_annotation(x=x[i]+0.5, y=0, ax=x[i], ay=0, axref="x", ayref="y",
                                 xref="x", yref="y", showarrow=True, arrowhead=3, arrowcolor=ACCENT, arrowwidth=2)
    workflow.update_layout(
        template=PLOTLY_TEMPLATE, height=220, showlegend=False,
        xaxis=dict(visible=False), yaxis=dict(visible=False, range=[-1, 1]),
        margin=dict(l=10, r=10, t=10, b=60),
    )
    st.plotly_chart(workflow, use_container_width=True)


# =========================================================================
# EDA DASHBOARD
# =========================================================================
def render_eda():
    st.markdown("## 📊 Exploratory Data Analysis")
    df = get_clean_data()
    raw_df = pd.read_csv(RAW_DATA_PATH)

    with st.expander("Data Quality Summary", expanded=True):
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Rows (raw)", len(raw_df))
        c2.metric("Duplicate rows", int(raw_df.duplicated().sum()))
        c3.metric("Missing values", int(raw_df.isnull().sum().sum()))
        c4.metric("Rows after cleaning", len(df))

    st.markdown("#### Target Distribution")
    col1, col2 = st.columns([1, 1])
    with col1:
        target_counts = df["Target"].value_counts().rename({0: "No Failure", 1: "Failure"})
        fig = px.pie(values=target_counts.values, names=target_counts.index, hole=0.5,
                     color=target_counts.index, color_discrete_map={"No Failure": ACCENT, "Failure": "#E74C3C"})
        fig.update_layout(template=PLOTLY_TEMPLATE, height=320)
        st.plotly_chart(fig, use_container_width=True)
    with col2:
        ft_counts = df[df["Target"] == 1]["Failure Type"].value_counts()
        fig = px.bar(x=ft_counts.values, y=ft_counts.index, orientation="h",
                     labels={"x": "Count", "y": "Failure Type"})
        fig.update_layout(template=PLOTLY_TEMPLATE, height=320)
        st.plotly_chart(fig, use_container_width=True)
    st.caption(
        f"The dataset is highly imbalanced: only {df['Target'].mean()*100:.1f}% of machines actually fail, "
        "which is why SMOTE oversampling and Recall-based model selection matter for this problem."
    )

    st.markdown("#### Feature Distributions")
    feat = st.selectbox("Choose a feature", NUMERIC_FEATURES, key="eda_feat")
    col1, col2 = st.columns(2)
    with col1:
        fig = px.histogram(df, x=feat, color=df["Target"].map({0: "No Failure", 1: "Failure"}),
                            barmode="overlay", nbins=40, opacity=0.7,
                            color_discrete_map={"No Failure": ACCENT, "Failure": "#E74C3C"})
        fig.update_layout(template=PLOTLY_TEMPLATE, height=340, legend_title="")
        st.plotly_chart(fig, use_container_width=True)
    with col2:
        fig = px.box(df, x="Type", y=feat, color="Type")
        fig.update_layout(template=PLOTLY_TEMPLATE, height=340)
        st.plotly_chart(fig, use_container_width=True)

    st.markdown("#### Correlation Heatmap")
    corr_cols = NUMERIC_FEATURES + ENGINEERED_FEATURES + ["Target"]
    corr = df[corr_cols].corr()
    fig = px.imshow(corr, text_auto=".2f", color_continuous_scale="RdBu_r", zmin=-1, zmax=1, aspect="auto")
    fig.update_layout(template=PLOTLY_TEMPLATE, height=520)
    st.plotly_chart(fig, use_container_width=True)
    top_corr = corr["Target"].drop("Target").abs().sort_values(ascending=False)
    st.caption(f"**{clean_feature_name(top_corr.index[0])}** has the strongest linear relationship with failure "
               f"(|r| = {top_corr.iloc[0]:.2f}), though tree-based models capture non-linear interactions SHAP later reveals.")

    st.markdown("#### Rotational Speed vs Torque (by outcome)")
    fig = px.scatter(df, x="Rotational speed [rpm]", y="Torque [Nm]",
                      color=df["Target"].map({0: "No Failure", 1: "Failure"}),
                      opacity=0.5, color_discrete_map={"No Failure": ACCENT, "Failure": "#E74C3C"})
    fig.update_layout(template=PLOTLY_TEMPLATE, height=380, legend_title="")
    st.plotly_chart(fig, use_container_width=True)
    st.caption("Failures concentrate where speed is low and torque is high simultaneously — consistent with the "
               "heat-dissipation and overstrain failure mechanisms.")


# =========================================================================
# MODEL PERFORMANCE
# =========================================================================
def render_model_performance():
    st.markdown("## 🧠 Model Performance")
    try:
        comparison_df, best_report, curves = get_reports()
    except FileNotFoundError:
        st.warning("No trained model found. Run `python -m src.training` first.")
        return

    best_name = best_report["best_model_name"]
    m = best_report["before_tuning_metrics"]

    st.markdown(f"#### Best Model: `{best_name}` (selected by highest Recall)")
    cols = st.columns(5)
    metric_pairs = [
        ("Accuracy", m["Accuracy"]), ("Precision", m["Precision"]), ("Recall", m["Recall"]),
        ("F1 Score", m["F1 Score"]), ("ROC AUC", m["ROC AUC"]),
    ]
    for c, (label, value) in zip(cols, metric_pairs):
        c.markdown(
            f"<div class='pms-card'><div class='pms-kpi-label'>{label}</div>"
            f"<div class='pms-kpi-value' style='font-size:22px;'>{value*100:.2f}%</div></div>",
            unsafe_allow_html=True
        )

    st.info(
        "**Why Recall?** In predictive maintenance a missed failure (False Negative) can cause unplanned "
        "downtime or a safety incident, while a false alarm (False Positive) only costs a short inspection. "
        "Recall = TP / (TP + FN) measures how many real failures the model actually catches, so it's optimized first."
    )

    col1, col2 = st.columns(2)
    with col1:
        st.markdown("##### ROC Curve")
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=curves["roc"]["fpr"], y=curves["roc"]["tpr"], mode="lines",
                                  line=dict(color=PRIMARY, width=3), name=best_name))
        fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", line=dict(dash="dash", color=MUTED), name="Random"))
        fig.update_layout(template=PLOTLY_TEMPLATE, height=340, xaxis_title="False Positive Rate",
                           yaxis_title="True Positive Rate", showlegend=True)
        st.plotly_chart(fig, use_container_width=True)
    with col2:
        st.markdown("##### Precision-Recall Curve")
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=curves["pr"]["recall"], y=curves["pr"]["precision"], mode="lines",
                                  line=dict(color=ACCENT, width=3)))
        fig.update_layout(template=PLOTLY_TEMPLATE, height=340, xaxis_title="Recall", yaxis_title="Precision")
        st.plotly_chart(fig, use_container_width=True)

    col3, col4 = st.columns(2)
    with col3:
        st.markdown("##### Confusion Matrix")
        cm = np.array(best_report["confusion_matrix"])
        fig = px.imshow(cm, text_auto=True, color_continuous_scale="Oranges",
                         x=["Pred: No Failure", "Pred: Failure"], y=["Actual: No Failure", "Actual: Failure"])
        fig.update_layout(template=PLOTLY_TEMPLATE, height=340)
        st.plotly_chart(fig, use_container_width=True)
    with col4:
        st.markdown("##### Feature Importance")
        model, pipeline = get_model_and_pipeline()
        feature_names = [clean_feature_name(f) for f in pipeline.get_feature_names_out()]
        if hasattr(model, "feature_importances_"):
            imp = pd.Series(model.feature_importances_, index=feature_names).sort_values(ascending=True)
            fig = px.bar(x=imp.values, y=imp.index, orientation="h")
            fig.update_layout(template=PLOTLY_TEMPLATE, height=340, xaxis_title="Importance", yaxis_title="")
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.caption("Selected model does not expose native feature_importances_. See the Explainability page for SHAP-based importance.")

    st.markdown("#### Model Comparison (all algorithms)")
    st.dataframe(
        comparison_df.style.format("{:.4f}").background_gradient(subset=["Recall"], cmap="Oranges"),
        use_container_width=True
    )
    metric_to_plot = st.selectbox("Compare models by metric", ["Recall", "Accuracy", "Precision", "F1 Score", "ROC AUC"])
    fig = px.bar(comparison_df.sort_values(metric_to_plot, ascending=True),
                 x=metric_to_plot, y=comparison_df.sort_values(metric_to_plot, ascending=True).index, orientation="h")
    fig.update_layout(template=PLOTLY_TEMPLATE, height=420, yaxis_title="")
    st.plotly_chart(fig, use_container_width=True)


# =========================================================================
# PREDICTION
# =========================================================================
def render_prediction():
    st.markdown("## 🔮 Predict Machine Failure")
    model, pipeline = get_model_and_pipeline()
    background = get_background_sample()

    tab1, tab2 = st.tabs(["Single Machine", "Batch (CSV Upload)"])

    with tab1:
        with st.form("prediction_form"):
            c1, c2, c3 = st.columns(3)
            machine_id = c1.text_input("Machine ID", value=f"M-{np.random.randint(1000,9999)}")
            machine_type = c2.selectbox("Machine Type", ["L", "M", "H"])
            c3.markdown("&nbsp;", unsafe_allow_html=True)

            c1, c2 = st.columns(2)
            air_temp = c1.number_input("Air Temperature [K]", min_value=290.0, max_value=320.0, value=300.0, step=0.1)
            process_temp = c2.number_input("Process Temperature [K]", min_value=295.0, max_value=330.0, value=310.0, step=0.1)

            c1, c2, c3 = st.columns(3)
            rotational_speed = c1.number_input("Rotational Speed [rpm]", min_value=1000, max_value=3000, value=1500, step=10)
            torque = c2.number_input("Torque [Nm]", min_value=0.0, max_value=90.0, value=40.0, step=0.5)
            tool_wear = c3.number_input("Tool Wear [min]", min_value=0, max_value=260, value=100, step=1)

            submitted = st.form_submit_button("Run Prediction", use_container_width=True)

        if submitted:
            errors = []
            if process_temp < air_temp:
                errors.append("Process temperature is normally higher than air temperature — please double-check these values.")
            if errors:
                for e in errors:
                    st.error(e)
            else:
                with st.spinner("Running model inference and SHAP explanation..."):
                    result = predict_machine(
                        air_temp=air_temp, process_temp=process_temp, rotational_speed=rotational_speed,
                        torque=torque, tool_wear=tool_wear, machine_type=machine_type,
                        machine_id=machine_id, model=model, pipeline=pipeline, background_data=background,
                    )
                st.session_state.last_result = result
                append_history(result)

        result = st.session_state.last_result
        if result is not None:
            st.markdown("---")
            col1, col2 = st.columns([1, 1.4])
            with col1:
                st.plotly_chart(gauge_chart(result.probability, result.risk_level), use_container_width=True)
            with col2:
                st.markdown(
                    f"<div class='pms-card'>"
                    f"<div class='pms-kpi-label'>Prediction</div>"
                    f"<div class='pms-kpi-value' style='color:{'#E74C3C' if result.prediction else ACCENT}'>{result.prediction_label}</div>"
                    f"<div style='margin-top:10px;'>Risk Level: {risk_badge(result.risk_level)}</div>"
                    f"<div style='margin-top:10px;color:{MUTED};'>Machine ID: {result.machine_id} &nbsp;|&nbsp; {result.timestamp}</div>"
                    f"</div>", unsafe_allow_html=True
                )
                st.markdown(f"**Overall Urgency:** {risk_badge(result.recommendation_report.urgency)}", unsafe_allow_html=True)
                st.progress(result.recommendation_report.priority_score / 100,
                            text=f"Maintenance priority score: {result.recommendation_report.priority_score}/100")

            pdf_path = str(REPORTS_DIR / f"report_{result.machine_id}.pdf")
            if st.button("📄 Generate PDF Report"):
                generate_pdf_report(result, pdf_path)
                with open(pdf_path, "rb") as f:
                    st.download_button("⬇️ Download PDF Report", f, file_name=os.path.basename(pdf_path), mime="application/pdf")

            st.caption("See the **Explainability** and **Maintenance Recommendation** pages for the full breakdown of this prediction.")

    with tab2:
        st.markdown("Upload a CSV with columns: `Air temperature [K]`, `Process temperature [K]`, "
                     "`Rotational speed [rpm]`, `Torque [Nm]`, `Tool wear [min]`, `Type`")
        uploaded = st.file_uploader("Upload CSV for batch prediction", type=["csv"])
        if uploaded is not None:
            batch_df = pd.read_csv(uploaded)
            required_cols = ["Air temperature [K]", "Process temperature [K]", "Rotational speed [rpm]",
                              "Torque [Nm]", "Tool wear [min]", "Type"]
            missing = [c for c in required_cols if c not in batch_df.columns]
            if missing:
                st.error(f"Missing required columns: {missing}")
            else:
                with st.spinner(f"Scoring {len(batch_df)} machines..."):
                    results = []
                    for i, row in batch_df.iterrows():
                        r = predict_machine(
                            air_temp=row["Air temperature [K]"], process_temp=row["Process temperature [K]"],
                            rotational_speed=row["Rotational speed [rpm]"], torque=row["Torque [Nm]"],
                            tool_wear=row["Tool wear [min]"], machine_type=row["Type"],
                            machine_id=row.get("Machine ID", f"BATCH-{i}"),
                            model=model, pipeline=pipeline, background_data=background,
                        )
                        results.append({
                            "Machine ID": r.machine_id, "Prediction": r.prediction_label,
                            "Probability": round(r.probability, 4), "Risk Level": r.risk_level,
                            "Urgency": r.recommendation_report.urgency,
                        })
                results_df = pd.DataFrame(results)
                st.dataframe(results_df, use_container_width=True)
                csv = results_df.to_csv(index=False).encode("utf-8")
                st.download_button("⬇️ Download Batch Results CSV", csv, file_name="batch_predictions.csv", mime="text/csv")


# =========================================================================
# EXPLAINABILITY
# =========================================================================
def render_explainability():
    st.markdown("## 🔍 Explainability (SHAP)")
    result = st.session_state.last_result
    if result is None:
        st.info("Run a prediction on the **Prediction** page first to see its explanation here.")
        return

    st.markdown(f"Explaining prediction for **{result.machine_id}** — "
                f"predicted **{result.prediction_label}** with {result.probability*100:.1f}% probability.")

    top = result.top_features.copy()
    top["clean_name"] = top["feature"].apply(clean_feature_name)
    top = top.sort_values("shap_value")
    fig = px.bar(top, x="shap_value", y="clean_name", orientation="h",
                 color=top["shap_value"] > 0,
                 color_discrete_map={True: "#E74C3C", False: ACCENT},
                 labels={"shap_value": "SHAP value (impact on failure probability)", "clean_name": ""})
    fig.update_layout(template=PLOTLY_TEMPLATE, height=360, showlegend=False)
    st.plotly_chart(fig, use_container_width=True)

    st.markdown("#### Plain-English Explanation")
    st.markdown(result.explanation_text)

    st.caption("Red bars push the prediction toward **Failure**; teal bars push it toward **No Failure**. "
               "Bar length is the SHAP value — how much that feature moved the model's output for this specific machine.")


# =========================================================================
# MAINTENANCE RECOMMENDATION
# =========================================================================
def render_recommendation():
    st.markdown("## 🛠️ Maintenance Recommendation")
    result = st.session_state.last_result
    if result is None:
        st.info("Run a prediction on the **Prediction** page first to generate recommendations.")
        return

    report = result.recommendation_report
    st.markdown(f"**Overall Urgency:** {risk_badge(report.urgency)}", unsafe_allow_html=True)
    st.progress(report.priority_score / 100, text=f"Maintenance priority score: {report.priority_score}/100")
    st.markdown("---")

    for rec in report.recommendations:
        color = RISK_COLORS.get(rec.severity, MUTED)
        st.markdown(f"""
        <div class='pms-card' style='border-left:4px solid {color};'>
            <div style='font-weight:700;color:{color};'>{rec.severity} — {rec.trigger}</div>
            <div style='margin-top:6px;color:{TEXT};'><b>Issue:</b> {rec.issue}</div>
            <div style='margin-top:2px;color:{TEXT};'><b>Action:</b> {rec.action}</div>
        </div>
        """, unsafe_allow_html=True)


# =========================================================================
# PREDICTION HISTORY
# =========================================================================
def render_history():
    st.markdown("## 🗂️ Prediction History")
    df = load_history()
    if df.empty:
        st.info("No predictions logged yet. Run a prediction on the **Prediction** page.")
        return

    col1, col2, col3 = st.columns(3)
    machine_filter = col1.text_input("Search Machine ID")
    pred_filter = col2.selectbox("Prediction", ["All"] + sorted(df["Prediction"].unique().tolist()))
    risk_filter = col3.selectbox("Risk Level", ["All"] + sorted(df["Risk Level"].unique().tolist()))

    filtered = df.copy()
    if machine_filter:
        filtered = filtered[filtered["Machine ID"].str.contains(machine_filter, case=False, na=False)]
    if pred_filter != "All":
        filtered = filtered[filtered["Prediction"] == pred_filter]
    if risk_filter != "All":
        filtered = filtered[filtered["Risk Level"] == risk_filter]

    st.dataframe(filtered.sort_values("Timestamp", ascending=False), use_container_width=True)
    csv = filtered.to_csv(index=False).encode("utf-8")
    st.download_button("⬇️ Download History CSV", csv, file_name="prediction_history.csv", mime="text/csv")


# =========================================================================
# ABOUT
# =========================================================================
def render_about():
    st.markdown("## ℹ️ About This Project")
    st.markdown("""
This dashboard is the front-end of a full predictive-maintenance ML system built on the
**AI4I 2020 / "Machine Predictive Maintenance Classification"** dataset (10,000 machine
operating cycles, 5 physically-grounded failure modes).

**Pipeline:** raw sensor readings → cleaning & feature engineering → a shared
preprocessing pipeline (scaling + encoding) → SMOTE-balanced training across 10
classifier families → Recall-first model selection → hyperparameter tuning →
SHAP explainability → a rule-based maintenance recommendation engine → this
Streamlit dashboard, with downloadable PDF reports per prediction.

**Tech stack:** Python, Pandas, NumPy, scikit-learn, XGBoost, imbalanced-learn (SMOTE),
SHAP, Plotly, Streamlit, fpdf2.

**Project structure**
```
Predictive-Maintenance-System/
├── data/                    # raw dataset
├── notebook/                # EDA.ipynb, Model_Building.ipynb
├── models/                  # trained model + preprocessing pipeline (joblib)
├── reports/                 # metrics, curves, prediction history, PDF reports
├── src/                     # preprocessing / training / prediction / explainability / recommendation / utils
├── app.py                   # this Streamlit app
└── requirements.txt
```

Built as a portfolio-quality, production-inspired reference project — showcasing an
end-to-end ML system rather than a single notebook.
    """)


# =========================================================================
# ROUTER
# =========================================================================
ROUTES = {
    "🏠 Home": render_home,
    "📊 EDA Dashboard": render_eda,
    "🧠 Model Performance": render_model_performance,
    "🔮 Prediction": render_prediction,
    "🔍 Explainability": render_explainability,
    "🛠️ Maintenance Recommendation": render_recommendation,
    "🗂️ Prediction History": render_history,
    "ℹ️ About": render_about,
}

ROUTES[page]()
