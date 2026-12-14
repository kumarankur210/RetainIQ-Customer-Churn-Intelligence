

import pandas as pd
import numpy as np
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
    classification_report,
    confusion_matrix
)

# --------------------------------------------------
# 1. Load dataset
# --------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "Telco-Customer-Churn-Cleaned.csv"

df = pd.read_csv(DATA_PATH)

print("=" * 60)
print("RETAINIQ - CUSTOMER CHURN PREDICTION")
print("=" * 60)

# Remove customer ID from model features.
# Keep it separately for customer-level predictions.
customer_ids = df["customerID"].copy()

# Convert target into binary format
df["Churn"] = df["Churn"].astype(str).str.strip()

# Validate target labels
print("\nChurn labels:")
print(df["Churn"].value_counts())

if not set(df["Churn"].unique()).issubset({"Yes", "No"}):
    raise ValueError("Unexpected values found in the Churn column.")

y = df["Churn"].map({"No": 0, "Yes": 1})

X = df.drop(columns=["customerID", "Churn"])

# --------------------------------------------------
# 2. Identify numeric and categorical columns
# --------------------------------------------------
numeric_features = X.select_dtypes(include=["number"]).columns.tolist()
categorical_features = X.select_dtypes(
    include=["object", "category", "bool"]
).columns.tolist()

# Treat remaining non-numeric columns as categorical.
# This also handles columns stored as strings.
for col in X.columns:
    if col not in numeric_features and col not in categorical_features:
        categorical_features.append(col)

print("\nNumeric features:", numeric_features)
print("\nCategorical features:", categorical_features)

# --------------------------------------------------
# 3. Preprocess data
# --------------------------------------------------
numeric_pipeline = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

categorical_pipeline = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer(transformers=[
    ("numeric", numeric_pipeline, numeric_features),
    ("categorical", categorical_pipeline, categorical_features)
])

# --------------------------------------------------
# 4. Split data into training and test sets
# --------------------------------------------------
X_train, X_test, y_train, y_test, id_train, id_test = (
    train_test_split(
        X,
        y,
        customer_ids,
        test_size=0.20,
        random_state=42,
        stratify=y
    )
)

print("\nTraining customers:", len(X_train))
print("Testing customers:", len(X_test))

# --------------------------------------------------
# 5. Define and train models
# --------------------------------------------------
models = {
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

for model_name, classifier in models.items():
    pipeline = Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("classifier", classifier)
    ])

    print(f"\n{'-' * 60}")
    print("Training:", model_name)

    pipeline.fit(X_train, y_train)

    predictions = pipeline.predict(X_test)
    probabilities = pipeline.predict_proba(X_test)[:, 1]

    accuracy = accuracy_score(y_test, predictions)
    precision = precision_score(
        y_test, predictions, zero_division=0
    )
    recall = recall_score(
        y_test, predictions, zero_division=0
    )
    f1 = f1_score(y_test, predictions, zero_division=0)
    roc_auc = roc_auc_score(y_test, probabilities)

    results.append({
        "Model": model_name,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1 Score": f1,
        "ROC AUC": roc_auc
    })

    trained_models[model_name] = pipeline

    print("\nConfusion matrix:")
    print(confusion_matrix(y_test, predictions))

    print("\nClassification report:")
    print(classification_report(
        y_test,
        predictions,
        target_names=["Retained", "Churned"],
        zero_division=0
    ))

# --------------------------------------------------
# 6. Compare models
# --------------------------------------------------
results_df = pd.DataFrame(results)
results_df = results_df.sort_values(
    by="ROC AUC", ascending=False
)

print("\n" + "=" * 60)
print("MODEL COMPARISON")
print("=" * 60)
print(results_df.to_string(index=False, float_format="%.4f"))

# --------------------------------------------------
# 7. Save model comparison
# --------------------------------------------------
results_path = BASE_DIR / "model_comparison.csv"
results_df.to_csv(results_path, index=False)

print("\nSaved model comparison to:", results_path)
print("\nModel training and evaluation completed.")
