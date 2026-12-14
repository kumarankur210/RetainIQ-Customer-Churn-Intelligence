
import pandas as pd
import numpy as np
import joblib

from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix
)

# ==================================================
# 1. LOAD DATA
# ==================================================
BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "Telco-Customer-Churn-Cleaned.csv"

df = pd.read_csv(DATA_PATH)

print("=" * 60)
print("RETAINIQ - CHURN PREDICTION PIPELINE")
print("=" * 60)

customer_ids = df["customerID"].copy()
actual_churn = df["Churn"].astype(str).str.strip()

if not set(actual_churn.unique()).issubset({"Yes", "No"}):
    raise ValueError("Unexpected values in Churn column.")

y = actual_churn.map({"No": 0, "Yes": 1})
X = df.drop(columns=["customerID", "Churn"])

# ==================================================
# 2. PREPROCESSING
# ==================================================
numeric_features = X.select_dtypes(
    include=["number"]
).columns.tolist()

categorical_features = [
    col for col in X.columns
    if col not in numeric_features
]

numeric_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer([
    ("numeric", numeric_pipeline, numeric_features),
    ("categorical", categorical_pipeline, categorical_features)
])

# ==================================================
# 3. TRAIN / TEST SPLIT
# ==================================================
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nTraining rows:", len(X_train))
print("Testing rows:", len(X_test))

# ==================================================
# 4. TRAIN AND COMPARE MODELS
# ==================================================
model_definitions = {
    "Logistic Regression": LogisticRegression(
        max_iter=2000,
        class_weight="balanced",
        random_state=42
    ),
    "Random Forest": RandomForestClassifier(
        n_estimators=300,
        min_samples_leaf=2,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1
    )
}

results = []
trained_models = {}

for name, classifier in model_definitions.items():
    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", classifier)
    ])

    print(f"\nTraining {name}...")
    pipeline.fit(X_train, y_train)

    predictions = pipeline.predict(X_test)
    probabilities = pipeline.predict_proba(X_test)[:, 1]

    results.append({
        "Model": name,
        "Accuracy": accuracy_score(y_test, predictions),
        "Precision": precision_score(
            y_test, predictions, zero_division=0
        ),
        "Recall": recall_score(
            y_test, predictions, zero_division=0
        ),
        "F1 Score": f1_score(
            y_test, predictions, zero_division=0
        ),
        "ROC AUC": roc_auc_score(y_test, probabilities)
    })

    trained_models[name] = pipeline

    print("\nConfusion matrix:")
    print(confusion_matrix(y_test, predictions))

results_df = pd.DataFrame(results).sort_values(
    "ROC AUC", ascending=False
)

results_df.to_csv(
    BASE_DIR / "model_comparison.csv",
    index=False
)

print("\nMODEL COMPARISON")
print(results_df.to_string(
    index=False, float_format="%.4f"
))

# ==================================================
# 5. SELECT MODEL AND SAVE IT
# ==================================================
best_model_name = results_df.iloc[0]["Model"]
best_model = trained_models[best_model_name]

model_path = BASE_DIR / "retainiq_churn_model.joblib"
joblib.dump(best_model, model_path)

print("\nSelected model by test ROC-AUC:", best_model_name)
print("Saved trained model:", model_path)

# ==================================================
# 6. SCORE ALL CUSTOMERS
# ==================================================
# These are in-sample scores for the existing dataset.
# They are useful for a demo, not an unbiased evaluation
# of performance on new customers.
all_probabilities = best_model.predict_proba(X)[:, 1]

risk_df = pd.DataFrame({
    "customerID": customer_ids,
    "ActualChurn": actual_churn,
    "ChurnProbability": all_probabilities
})

risk_df["ChurnProbability"] = (
    risk_df["ChurnProbability"].round(4)
)

# Demo risk bands; these thresholds can be adjusted
# to match business capacity and retention costs.
risk_df["RiskCategory"] = pd.cut(
    risk_df["ChurnProbability"],
    bins=[-0.001, 0.30, 0.60, 1.0],
    labels=["Low", "Medium", "High"],
    include_lowest=True
).astype(str)

risk_df = risk_df.sort_values(
    "ChurnProbability", ascending=False
).reset_index(drop=True)

risk_df.insert(
    0, "RiskRank", range(1, len(risk_df) + 1)
)

risk_path = BASE_DIR / "RetainIQ_Customer_Churn_Risk.csv"
risk_df.to_csv(risk_path, index=False)

print("\nCUSTOMER RISK SUMMARY")
print(risk_df["RiskCategory"].value_counts())

print("\nTop 10 highest-risk customers:")
print(risk_df.head(10).to_string(index=False))

print("\nSaved customer risk file:", risk_path)
print("\nRetainIQ pipeline completed successfully.")
