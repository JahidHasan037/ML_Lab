import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from ml_pipeline import (
    MODEL_DISPLAY_TO_KEY,
    FEATURE_COLUMNS,
    FEATURE_BOUNDS,
    load_dataset,
    split_and_scale,
    train_model,
    predict_user,
    evaluate_on_test,
    compare_all_models,
    roc_curves_for_model,
    depression_risk_label,
    MODELS,
)

# =====================================================
# PAGE CONFIG
# =====================================================

st.set_page_config(
    page_title="Mental Health ML Web App",
    page_icon="🧠",
    layout="wide",
)

# =====================================================
# LOAD DATA & TRAIN (same as test.ipynb)
# =====================================================


@st.cache_resource(show_spinner="Training models (test.ipynb pipeline)...")
def get_pipeline():
    df = load_dataset()
    data = split_and_scale(df)
    comparison = compare_all_models(data)
    return data, comparison, df


data, comparison_df, raw_df = get_pipeline()

# =====================================================
# TITLE
# =====================================================

st.title("🧠 Mental Health ML Web App")
st.subheader("Thesis Project — predictions follow test.ipynb")
st.caption(
    "Data: Mental Health Classification.csv · "
    "Target: Depression_Type · "
    "train_test_split(0.2, random_state=42) · StandardScaler"
)
st.write("---")

# =====================================================
# SIDEBAR
# =====================================================

st.sidebar.title("⚙️ Model Selection")

model_display = st.sidebar.selectbox(
    "Choose ML Model",
    list(MODEL_DISPLAY_TO_KEY.keys()),
)

model_key = MODEL_DISPLAY_TO_KEY[model_display]
st.sidebar.success(f"Selected: {model_key}")

st.sidebar.markdown("### 📊 All models (test set accuracy)")
st.sidebar.dataframe(
    comparison_df.style.format({"Accuracy": "{:.2%}"}),
    use_container_width=True,
    hide_index=True,
)

best_acc = comparison_df["Accuracy"].max()
best_models = comparison_df[comparison_df["Accuracy"] == best_acc]["Model"].tolist()
st.sidebar.info(f"🏆 Best: {', '.join(best_models)} ({best_acc:.2%})")

# =====================================================
# INPUT — dataset features (not dummy sliders)
# =====================================================

st.header("📝 Patient / Survey Inputs")
st.write("Enter values using the same features as **test.ipynb** (excluding Depression_Type).")

@st.cache_resource(show_spinner=False)
def get_fitted_model(_model_key: str):
    return train_model(_model_key, data)


model = get_fitted_model(model_key)

half = (len(FEATURE_COLUMNS) + 1) // 2
left_features = FEATURE_COLUMNS[:half]
right_features = FEATURE_COLUMNS[half:]

col_left, col_right = st.columns(2)
user_values = {}

def _input_widget(col, feature: str) -> int:
    lo, hi = FEATURE_BOUNDS[feature]
    default = int(raw_df[feature].median())
    label = feature.replace("_", " ")
    binary = {
        "Gender", "Search_Depression_Online", "Worsening_Depression",
        "How many times you eat", "Self_Harm", "Mental_Health_Support",
    }
    if feature in binary:
        labels = {0: f"{label}: 0", 1: f"{label}: 1"}
        if feature == "Gender":
            labels = {0: "Female (0)", 1: "Male (1)"}
        idx = 0 if default == 0 else 1
        return int(col.selectbox(label, [0, 1],
                                 format_func=lambda x, l=labels: l[x],
                                 index=idx, key=f"inp_{feature}"))
    return int(col.slider(label, lo, hi, default, key=f"inp_{feature}"))

for feat in left_features:
    user_values[feat] = _input_widget(col_left, feat)
for feat in right_features:
    user_values[feat] = _input_widget(col_right, feat)

# =====================================================
# PREDICT
# =====================================================

predict_button = st.button("🔍 Predict Depression Type", type="primary")

if predict_button:
    prediction, proba = predict_user(
        model, data["scaler"], data["feature_columns"], user_values
    )

    confidence = float(np.max(proba)) if proba is not None else 1.0
    risk_level, message = depression_risk_label(prediction, confidence)

    st.write("")
    if "LOW" in risk_level:
        st.success(f"**{risk_level}**\n\n{message}")
    elif "MEDIUM" in risk_level:
        st.warning(f"**{risk_level}**\n\n{message}")
    elif "HIGH" in risk_level:
        st.warning(f"**{risk_level}**\n\n{message}")
    else:
        st.error(f"**{risk_level}**\n\n{message}")

    st.subheader("🎯 Model Prediction (test.ipynb target)")
    st.metric("Predicted Depression_Type", prediction)
    st.metric("Prediction confidence", f"{confidence * 100:.2f}%")

    if proba is not None:
        st.subheader("📊 Class probabilities")
        classes = data["classes"]
        prob_df = pd.DataFrame({
            "Depression_Type": classes,
            "Probability": proba,
        }).sort_values("Probability", ascending=False)
        st.bar_chart(prob_df.set_index("Depression_Type"))
        st.dataframe(prob_df.style.format({"Probability": "{:.2%}"}),
                     use_container_width=True, hide_index=True)

    # ---- evaluation on held-out test set (real metrics, not random) ----
    metrics = evaluate_on_test(model, data)

    st.write("---")
    st.success(f"✅ Test-set accuracy ({model_key}): {metrics['accuracy'] * 100:.2f}%")

    st.header("📈 Model Evaluation (test set — same as notebook)")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Accuracy", f"{metrics['accuracy'] * 100:.2f}%")
    m2.metric("Precision (weighted)", f"{metrics['precision'] * 100:.2f}%")
    m3.metric("Recall (weighted)", f"{metrics['recall'] * 100:.2f}%")
    m4.metric("F1 (weighted)", f"{metrics['f1'] * 100:.2f}%")

    st.subheader("Classification Report")
    st.code(metrics["classification_report"])

    st.subheader("📌 Confusion Matrix")
    cm = metrics["confusion_matrix"]
    labels = [str(c) for c in data["classes"]]
    cm_df = pd.DataFrame(cm, index=labels, columns=labels)
    st.dataframe(cm_df, use_container_width=True)

    # ROC — notebook plot_roc (OneVsRest); skip SVM/KNN if proba unsupported
    st.write("---")
    st.header("📉 ROC Curves (OneVsRest — test.ipynb)")
    try:
        base = MODELS[model_key]
        curves = roc_curves_for_model(base, data)
        fig, ax = plt.subplots(figsize=(8, 6))
        for class_id, fpr, tpr, roc_auc in curves:
            ax.plot(fpr, tpr, label=f"Class {class_id} (AUC={roc_auc:.2f})")
        ax.plot([0, 1], [0, 1], "k--")
        ax.set_xlabel("False Positive Rate")
        ax.set_ylabel("True Positive Rate")
        ax.set_title(f"ROC — {model_key}")
        ax.legend(fontsize=8, loc="lower right")
        st.pyplot(fig)
        plt.close(fig)
    except Exception as exc:
        st.warning(f"ROC not available for {model_key}: {exc}")

    st.write("---")
    st.header("🧾 User Input Summary")
    summary = pd.DataFrame({
        "Feature": list(user_values.keys()),
        "Value": list(user_values.values()),
    })
    st.dataframe(summary, use_container_width=True, hide_index=True)

# =====================================================
# MODEL COMPARISON CHART (notebook bar plot)
# =====================================================

st.write("---")
st.header("📊 Model Comparison (all models)")
fig_cmp, ax_cmp = plt.subplots(figsize=(10, 5))
ax_cmp.bar(comparison_df["Model"], comparison_df["Accuracy"])
ax_cmp.set_xticklabels(comparison_df["Model"], rotation=45, ha="right")
ax_cmp.set_ylabel("Accuracy")
ax_cmp.set_title("Model Comparison — test.ipynb")
ax_cmp.set_ylim(0, 1.05)
st.pyplot(fig_cmp)
plt.close(fig_cmp)

st.write("---")
st.caption("Developed for Thesis · Pipeline matches test.ipynb")
