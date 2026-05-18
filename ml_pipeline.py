"""
ML pipeline — mirrors test.ipynb training & prediction flow.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    auc,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.multiclass import OneVsRestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler, label_binarize
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

DATA_PATH = Path(__file__).resolve().parent / "Mental Health Classification.csv"
TARGET_COLUMN = "Depression_Type"
RANDOM_STATE = 42
TEST_SIZE = 0.2

# Same model names & estimators as test.ipynb
MODELS = {
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "Decision Tree": DecisionTreeClassifier(),
    "Random Forest": RandomForestClassifier(),
    "SVM": SVC(),
    "KNN": KNeighborsClassifier(),
    "Gradient Boosting": GradientBoostingClassifier(),
}

# Sidebar labels in app.py -> notebook keys
MODEL_DISPLAY_TO_KEY = {
    "Logistic Regression": "Logistic Regression",
    "Decision Tree": "Decision Tree",
    "Random Forest": "Random Forest",
    "Support Vector Machine": "SVM",
    "KNN": "KNN",
    "Gradient Boosting": "Gradient Boosting",
}

FEATURE_COLUMNS = [
    "Gender",
    "Age",
    "Education_Level",
    "Employment_Status",
    "Symptoms",
    "Low_Energy",
    "Low_SelfEsteem",
    "Search_Depression_Online",
    "Worsening_Depression",
    "Your overeating level",
    "How many times you eat",
    "SocialMedia_Hours",
    "SocialMedia_WhileEating",
    "Sleep_Hours",
    "Nervous_Level",
    "Depression_Score",
    "Coping_Methods",
    "Self_Harm",
    "Mental_Health_Support",
    "Suicide_Attempts",
]

# Input ranges from dataset (test.ipynb describe / unique values)
FEATURE_BOUNDS = {
    "Gender": (0, 1),
    "Age": (10, 35),
    "Education_Level": (0, 3),
    "Employment_Status": (0, 4),
    "Symptoms": (0, 14),
    "Low_Energy": (0, 2),
    "Low_SelfEsteem": (0, 2),
    "Search_Depression_Online": (0, 1),
    "Worsening_Depression": (0, 1),
    "Your overeating level": (0, 11),
    "How many times you eat": (0, 1),
    "SocialMedia_Hours": (0, 12),
    "SocialMedia_WhileEating": (0, 3),
    "Sleep_Hours": (3, 10),
    "Nervous_Level": (1, 10),
    "Depression_Score": (0, 30),
    "Coping_Methods": (0, 13),
    "Self_Harm": (0, 1),
    "Mental_Health_Support": (0, 1),
    "Suicide_Attempts": (0, 3),
}


def load_dataset() -> pd.DataFrame:
    df = pd.read_csv(DATA_PATH)
    df.columns = df.columns.str.strip()
    return df


def split_and_scale(df: pd.DataFrame):
    """Same steps as test.ipynb: split then StandardScaler."""
    X = df.drop(columns=[TARGET_COLUMN])
    y = df[TARGET_COLUMN]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    return {
        "X_train": X_train_scaled,
        "X_test": X_test_scaled,
        "y_train": y_train,
        "y_test": y_test,
        "scaler": scaler,
        "feature_columns": list(X.columns),
        "classes": np.sort(y.unique()),
    }


def build_model(name: str):
    """Fresh estimator instance (sklearn models are not reusable after fit)."""
    return MODELS[name]


def train_model(name: str, data: dict):
    model = build_model(name)
    model.fit(data["X_train"], data["y_train"])
    return model


def predict_user(model, scaler, feature_columns: list, user_row: dict):
    """Scale single row and predict — same transform as notebook test set."""
    X = pd.DataFrame([user_row], columns=feature_columns)
    X_scaled = scaler.transform(X)
    prediction = int(model.predict(X_scaled)[0])

    proba = None
    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(X_scaled)[0]

    return prediction, proba


def evaluate_on_test(model, data: dict) -> dict:
    y_test = data["y_test"]
    y_pred = model.predict(data["X_test"])

    return {
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred, average="weighted", zero_division=0),
        "recall": recall_score(y_test, y_pred, average="weighted", zero_division=0),
        "f1": f1_score(y_test, y_pred, average="weighted", zero_division=0),
        "confusion_matrix": confusion_matrix(y_test, y_pred),
        "classification_report": classification_report(y_test, y_pred, zero_division=0),
        "y_pred": y_pred,
    }


def compare_all_models(data: dict) -> pd.DataFrame:
    """Notebook cell: loop models, store accuracy."""
    results = {}
    for name in MODELS:
        model = train_model(name, data)
        y_pred = model.predict(data["X_test"])
        results[name] = accuracy_score(data["y_test"], y_pred)

    results_df = pd.DataFrame(results.items(), columns=["Model", "Accuracy"])
    return results_df.sort_values(by="Accuracy", ascending=False)


def roc_curves_for_model(base_model, data: dict):
    """
    test.ipynb plot_roc(): OneVsRestClassifier + per-class ROC.
  Returns list of (class_label, fpr, tpr, auc_score).
    """
    classes = data["classes"]
    y_test_bin = label_binarize(data["y_test"], classes=classes)
    n_classes = y_test_bin.shape[1]

    classifier = OneVsRestClassifier(base_model)
    classifier.fit(data["X_train"], data["y_train"])
    y_score = classifier.predict_proba(data["X_test"])

    curves = []
    for i in range(n_classes):
        fpr, tpr, _ = roc_curve(y_test_bin[:, i], y_score[:, i])
        curves.append((int(classes[i]), fpr, tpr, auc(fpr, tpr)))

    return curves


def depression_risk_label(depression_type: int, confidence: float) -> tuple[str, str]:
    """User-friendly risk band from predicted class (0–11)."""
    if depression_type <= 2:
        level, msg = "LOW RISK", "Lower depression type predicted. Continue healthy habits."
    elif depression_type <= 5:
        level, msg = "MEDIUM RISK", "Moderate depression type predicted. Monitor stress and sleep."
    elif depression_type <= 8:
        level, msg = "HIGH RISK", "Higher depression type predicted. Consider professional support."
    else:
        level, msg = "CRITICAL RISK", "Severe depression type predicted. Seek mental health support."

    msg += f" (confidence {confidence * 100:.1f}%)"
    return level, msg
