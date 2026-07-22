# ⚙️ Predictive Maintenance System

An end-to-end machine learning system that predicts industrial machine failure **before it
happens** — combining supervised classification, SHAP explainability, and a rule-based
maintenance recommendation engine into one interactive, industrial-styled dashboard.

Built on the [Machine Predictive Maintenance Classification](https://www.kaggle.com/datasets/shivamb/machine-predictive-maintenance-classification)
dataset (AI4I 2020) — 10,000 recorded machine operating cycles across 5 physically-grounded
failure mechanisms.

> This is a portfolio-quality, production-inspired reference project: modular `src/` package,
> reproducible notebooks, a trained model with a full metric suite, SHAP explainability, and a
> live Streamlit app with PDF export — not just a single notebook.

---

## 📌 Table of Contents

- [Project Description](#-project-description)
- [Dataset](#-dataset)
- [Architecture](#-architecture)
- [Installation](#-installation)
- [Usage](#-usage)
- [Features](#-features)
- [Model Results](#-model-results)
- [Explainability](#-explainability)
- [Maintenance Recommendation Engine](#-maintenance-recommendation-engine)
- [Screenshots](#-screenshots--pages)
- [Project Structure](#-project-structure)
- [Future Improvements](#-future-improvements)
- [License](#-license)

---

## 📖 Project Description

Unplanned equipment failure is one of the most expensive problems in manufacturing. This
project builds a system that:

1. **Predicts** whether a machine is about to fail, from 5 live sensor readings.
2. **Explains** every prediction in plain English using SHAP, so a technician can trust *why*
   the model flagged a machine — not just *that* it did.
3. **Recommends** specific maintenance actions (replace tool, inspect motor, check cooling, etc.)
   based on which physical failure mechanism is at risk.
4. **Reports** — every prediction can be exported as a professional PDF for maintenance logs.

## 📊 Dataset

10,000 rows, 10 columns. Each row is one machine operating cycle.

| Column | Description |
|---|---|
| `UDI` | Unique row ID (not predictive) |
| `Product ID` | Product serial number (not predictive) |
| `Type` | Product quality variant: L (Low), M (Medium), H (High) |
| `Air temperature [K]` | Ambient temperature |
| `Process temperature [K]` | Tool/process temperature |
| `Rotational speed [rpm]` | Spindle speed |
| `Torque [Nm]` | Applied torque |
| `Tool wear [min]` | Cumulative tool usage |
| `Target` | 0 = No Failure, 1 = Failure (**prediction target**) |
| `Failure Type` | Heat Dissipation / Power / Overstrain / Tool Wear / Random Failures |

The dataset is highly imbalanced — **only ~3.4% of machines actually fail** — which drives two
key design decisions in this project: SMOTE oversampling during training, and selecting the
final model by **Recall** rather than Accuracy (see [Model Results](#-model-results)).

## 🏗 Architecture

```
Raw sensor data (CSV)
        │
        ▼
 Cleaning & Feature Engineering  (src/preprocessing.py)
        │   +5 engineered features: Temperature difference, Power,
        │    Tool wear rate, Strain index, Speed-Torque ratio
        ▼
 Preprocessing Pipeline  (scaling + one-hot encoding, fit on train only)
        │
        ▼
 Stratified Train/Test Split  ──▶  SMOTE (train only)
        │
        ▼
 Train & Compare 10 Classifiers  (src/training.py)
        │   Logistic Regression · Decision Tree · Random Forest · Extra Trees
        │   Gradient Boosting · AdaBoost · XGBoost · SVM · KNN · Naive Bayes
        ▼
 Select Best Model by Recall  ──▶  RandomizedSearchCV Tuning
        │
        ▼
 SHAP Explainability  (src/explainability.py)
        │
        ▼
 Rule-Based Maintenance Recommendation Engine  (src/recommendation.py)
        │
        ▼
 Streamlit Dashboard (app.py)  ──▶  PDF Report Export (src/report_generator.py)
```

Both training and inference paths call into the **same** `src/preprocessing.py` functions,
which eliminates train/serve skew — the #1 source of bugs in real ML systems.

## 💻 Installation

```bash
git clone <this-repo>
cd Predictive-Maintenance-System

python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

pip install -r requirements.txt
```

> **Using the real Kaggle dataset:** drop `predictive_maintenance.csv` (downloaded from the
> [Kaggle dataset page](https://www.kaggle.com/datasets/shivamb/machine-predictive-maintenance-classification))
> into `data/`, matching the exact filename. Every script in this repo reads that path and only
> depends on the column schema — no code changes needed.

## 🚀 Usage

**1. Train the model** (creates `models/*.joblib` and `reports/*`):
```bash
python -m src.training
```

**2. Explore the notebooks** (optional — the app doesn't require this step):
```bash
jupyter notebook notebook/EDA.ipynb
jupyter notebook notebook/Model_Building.ipynb
```

**3. Launch the dashboard:**
```bash
streamlit run app.py
```

**4. Run a prediction from Python directly:**
```python
from src.prediction import predict_machine

result = predict_machine(
    air_temp=302.5, process_temp=310.2, rotational_speed=1350,
    torque=62.0, tool_wear=215, machine_type="L", machine_id="M-001",
)
print(result.prediction_label, result.probability, result.risk_level)
```

## ✨ Features

- **8-page Streamlit dashboard**: Home · EDA Dashboard · Model Performance · Prediction ·
  Explainability · Maintenance Recommendation · Prediction History · About
- **10 trained & compared classifiers** with a full metric suite (Accuracy, Precision, Recall,
  F1, ROC AUC, cross-validated Recall, training/prediction time)
- **Automatic best-model selection by Recall**, with hyperparameter tuning that only keeps the
  tuned model if it matches or beats the untuned Recall
- **SHAP explainability** — global summary plots, per-prediction waterfall & force plots, and a
  plain-English explanation of the top contributing features
- **Rule-based maintenance recommendation engine** mapping risk factors (tool wear, torque,
  heat dissipation, power, speed) to specific technician actions and an urgency level
- **Interactive risk gauge, KPI cards, and prediction history** with search/filter
- **Single-machine and batch (CSV upload) prediction**
- **One-click downloadable PDF report** per prediction (prediction, probability, risk, SHAP
  explanation, recommendations)
- **Dark, industrial-themed UI** built with a custom Plotly/CSS design system

## 📈 Model Results

10 models were trained on a SMOTE-balanced training set and evaluated on an untouched,
real-world-imbalanced test set (2,000 rows, ~3.4% failures):

| Model | Accuracy | Precision | Recall | F1 Score | ROC AUC |
|---|---|---|---|---|---|
| AdaBoost (top Recall) | 94.05% | 35.43% | **91.18%** | 51.03% | 97.40% |
| SVM | 92.30% | 29.52% | 91.18% | 44.60% | 97.07% |
| Logistic Regression | 85.25% | 17.48% | 89.71% | 29.26% | 94.14% |
| Gradient Boosting | 95.70% | 43.38% | 86.76% | 57.84% | 98.04% |
| Random Forest | 97.85% | 64.04% | 83.82% | 72.61% | 98.05% |
| Decision Tree | 97.40% | 58.51% | 80.88% | 67.90% | 89.43% |
| **XGBoost** ⭐ (deployed) | 98.00% | 67.07% | 80.88% | 73.33% | **98.43%** |
| KNN | 93.35% | 31.21% | 79.41% | 44.81% | 90.73% |
| Extra Trees | 97.35% | 58.82% | 73.53% | 65.36% | 95.90% |
| Naive Bayes | 87.85% | 17.71% | 70.59% | 28.32% | 85.17% |

By pure Recall, **AdaBoost** is the automatic top pick (91.18%). This project deploys
**XGBoost** instead, by explicit choice — it has the highest Accuracy, Precision, F1, and ROC
AUC of every model tested, uses the native `TreeExplainer` for fast/exact SHAP explanations
(AdaBoost isn't supported by SHAP's TreeExplainer and falls back to a slower model-agnostic
explainer), and is a more common, better-tooled choice for production deployment. Hyperparameter
tuning via `RandomizedSearchCV` further improved it:

| | Accuracy | Precision | Recall | F1 Score | ROC AUC |
|---|---|---|---|---|---|
| XGBoost (untuned) | 98.00% | 67.07% | 80.88% | 73.33% | 98.43% |
| **XGBoost (tuned)** | 98.15% | 68.67% | **83.82%** | 75.50% | 98.14% |

Tuned hyperparameters: `n_estimators=300, max_depth=7, learning_rate=0.2, subsample=0.7`.

**Confusion Matrix (final deployed model — tuned XGBoost):**

| | Predicted: No Failure | Predicted: Failure |
|---|---|---|
| **Actual: No Failure** | 1,906 | 26 |
| **Actual: Failure** | 11 | 57 |

Out of 68 real failures in the test set, the model correctly caught 57 of them (missing 11), with
only 26 false alarms out of 1,932 healthy machines — a notably lower false-alarm rate than the
Recall-optimal AdaBoost model, at the cost of catching slightly fewer failures.

The model selection logic lives in `src/training.py` and supports either mode:

```bash
python -m src.training            # auto-select by Recall (would choose AdaBoost)
python -m src.training XGBoost    # force a specific model family (used for this deployment)
```

#### Why Recall is the primary metric

In predictive maintenance, a **False Negative** (predicting "No Failure" when the machine
actually fails) risks unplanned downtime, safety incidents, and expensive emergency repairs. A
**False Positive** only costs a short, low-cost inspection. Recall = TP / (TP + FN) directly
measures how many real failures the model catches — so it's the pipeline's default automatic
selection criterion, while Precision, F1, and ROC AUC are still tracked for a complete picture.
The deployed model in this repo (XGBoost) was chosen as an explicit override of that default —
see the note above for the reasoning — but the automatic Recall-based selection remains available
via `python -m src.training` with no arguments.

## 🔍 Explainability

Every prediction includes a SHAP-based explanation:

- **Global**: summary plots and mean-|SHAP value| feature importance across the whole test set
- **Per-prediction**: waterfall and force plots showing exactly which features pushed *this*
  specific machine's prediction up or down, plus a plain-English summary in the app, e.g.:

  > - **Strain index** (value: 3.20) increases risk by 4.309 (SHAP impact).
  > - **Rotational speed [rpm]** (value: -1.05) increases risk by 3.043 (SHAP impact).

`TreeExplainer` is used for tree-based models — including the deployed **XGBoost** model — for
fast, exact SHAP values. Model families SHAP's TreeExplainer doesn't support (e.g. scikit-learn's
`AdaBoostClassifier`) automatically fall back to the model-agnostic `KernelExplainer`.

## 🛠 Maintenance Recommendation Engine

A rule-based engine (`src/recommendation.py`) turns raw sensor values into concrete actions:

| Trigger | Recommended Action |
|---|---|
| High Tool Wear (≥200 min) | Replace the cutting tool immediately |
| High Torque × Tool Wear (Strain) | Inspect motor load and drivetrain |
| Poor Heat Dissipation | Check the cooling system / airflow |
| Power output out of range | Reduce operating speed, re-check calibration |
| High Rotational Speed | Reduce operating speed to lower stress |
| 2+ high/critical risk factors together | **Immediate maintenance required** |

Each recommendation carries a severity (Low/Medium/High/Critical), and the overall report
computes a blended **urgency level** and a **0-100 priority score** combining rule-based
severity with the model's predicted failure probability.

## 🖼 Screenshots / Pages

| Page | What it shows |
|---|---|
| 🏠 Home | KPIs, model snapshot, system workflow diagram |
| 📊 EDA Dashboard | Interactive Plotly charts: target distribution, feature histograms, boxplots, correlation heatmap, speed-vs-torque scatter |
| 🧠 Model Performance | Metric cards, ROC curve, Precision-Recall curve, confusion matrix, feature importance, full model comparison table |
| 🔮 Prediction | Single-machine form + batch CSV upload, risk gauge, PDF export |
| 🔍 Explainability | SHAP bar chart + plain-English explanation for the current prediction |
| 🛠️ Maintenance Recommendation | Prioritized action list with urgency badges |
| 🗂️ Prediction History | Searchable/filterable log of every prediction made |
| ℹ️ About | Project & architecture summary |

*(Launch the app with `streamlit run app.py` to see it live.)*

## 📁 Project Structure

```
Predictive-Maintenance-System/
├── data/
│   └── predictive_maintenance.csv
├── notebook/
│   ├── EDA.ipynb                 # feature dictionary, data quality, distributions, correlations
│   └── Model_Building.ipynb      # preprocessing, training, tuning, SHAP
├── models/
│   ├── best_model.joblib
│   └── preprocessing_pipeline.joblib
├── reports/
│   ├── model_comparison.csv
│   ├── best_model_report.json
│   ├── curves.json
│   └── prediction_history.csv
├── src/
│   ├── preprocessing.py          # cleaning, feature engineering, pipeline, SMOTE
│   ├── training.py                # train/compare/select/tune all models
│   ├── prediction.py              # single entry point: raw inputs -> full prediction report
│   ├── explainability.py          # SHAP wrapper (Tree/Kernel explainer, plain-English output)
│   ├── recommendation.py          # rule-based maintenance recommendation engine
│   ├── report_generator.py        # PDF report generation (fpdf2)
│   ├── generate_data.py           # synthetic data generator (fallback if Kaggle CSV unavailable)
│   └── utils.py                   # shared constants, paths, helpers
├── app.py                         # Streamlit dashboard
├── requirements.txt
└── README.md
```

## 🔮 Future Improvements

- Add LightGBM / CatBoost to the model comparison for completeness
- Serve the model behind a lightweight REST API (FastAPI) for integration with a real CMMS
- Add drift monitoring to detect when live sensor distributions diverge from training data
- Multi-class prediction of the specific `Failure Type`, not just binary failure/no-failure
- Persist prediction history to a real database instead of CSV for multi-user deployments

## 📄 License

This project is released under the MIT License. The underlying dataset is subject to its own
license on Kaggle — see the [dataset page](https://www.kaggle.com/datasets/shivamb/machine-predictive-maintenance-classification)
for details.
