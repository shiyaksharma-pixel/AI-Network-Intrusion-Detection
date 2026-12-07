
# ==========================================
# AI-Based Network Intrusion Detection System
# ==========================================

# Import required libraries

import os
import glob
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)

print("Libraries imported successfully!")


# Define project directories

DATA_PATH = "data"
MODEL_PATH = "models"

# Create models folder if it does not exist

os.makedirs(MODEL_PATH, exist_ok=True)

print("Project directories configured!")


# Find all CSV files inside data folder

csv_files = glob.glob(
    os.path.join(DATA_PATH, "**", "*.csv"),
    recursive=True
)

# Check whether CSV files exist

if not csv_files:
    raise FileNotFoundError(
        "No CSV files found! Check your data folder."
    )

print("\nCSV files found:")

for file in csv_files:
    print(os.path.basename(file))

print("\nTotal CSV files:", len(csv_files))


# ==========================================
# PART E: LOAD DATASET
# ==========================================

print("\nLoading CICIDS2017 dataset...")

dataframes = []

for file in csv_files:

    print("Reading:", os.path.basename(file))

    df_temp = pd.read_csv(
        file,
        low_memory=False
    )

    # Clean column names
    df_temp.columns = df_temp.columns.str.strip()

    # Remove duplicate columns
    df_temp = df_temp.loc[
        :, ~df_temp.columns.duplicated()
    ]

    if "Label" not in df_temp.columns:
        print("Label column missing. Skipping file.")
        continue

    # Take a sample to reduce memory usage
    df_temp = df_temp.sample(
        n=min(20000, len(df_temp)),
        random_state=42
    )

    dataframes.append(df_temp)

if not dataframes:
    raise ValueError("No valid CSV datasets found!")

# Combine all datasets
df = pd.concat(
    dataframes,
    ignore_index=True
)

print("\nDataset loaded successfully!")
print("Dataset shape:", df.shape)

print("\nFirst five records:")
print(df.head())

print("\nAvailable columns:")
print(df.columns.tolist())

print("\nTraffic labels:")
print(df["Label"].value_counts())


# ==========================================
# PART F: DATA PREPROCESSING
# ==========================================

print("\nStarting data preprocessing...")

# Remove rows with missing target labels
df = df.dropna(subset=["Label"]).copy()

# Clean label names
df["Label"] = df["Label"].astype(str).str.strip()

# Convert labels into binary classes
# 0 = BENIGN
# 1 = ATTACK

y = (
    df["Label"]
    .str.upper()
    .ne("BENIGN")
    .astype(int)
)

# Remove original Label column
X = df.drop(columns=["Label"])

print("\nBinary classification completed!")

print("0 = BENIGN")
print("1 = ATTACK")

print("\nClass distribution:")
print(y.value_counts())

# ==========================================
# PART G: DATA VISUALIZATION
# ==========================================

plt.figure(figsize=(7, 5))

sns.countplot(
    x=y.map({0: "BENIGN", 1: "ATTACK"})
)

plt.title("Network Traffic Distribution")
plt.xlabel("Traffic Type")
plt.ylabel("Number of Records")

plt.tight_layout()
plt.savefig("traffic_distribution.png")

plt.show()

# ==========================================
# PART H: TRAIN TEST SPLIT
# ==========================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nDataset successfully divided!")

print("Training records:", len(X_train))
print("Testing records:", len(X_test))

print("Training class distribution:")
print(y_train.value_counts())

print("\nTesting class distribution:")
print(y_test.value_counts())

# ==========================================
# FEATURE SELECTION
# ==========================================

print("\nPreparing features and target...")

# Separate input features and target
X = df.drop("Label", axis=1)

# Convert original labels into binary classes
y = (
    df["Label"]
    .astype(str)
    .str.strip()
    .str.upper()
    .ne("BENIGN")
    .astype(int)
)

print("\nBinary target distribution:")
print(y.value_counts())

# Convert all features into numeric format
X = X.apply(pd.to_numeric, errors="coerce")

# Replace infinite values with NaN
X = X.replace([np.inf, -np.inf], np.nan)

# Remove columns containing only missing values
X = X.dropna(axis=1, how="all")

# Remove constant columns
X = X.loc[:, X.nunique(dropna=True) > 1]

print("Feature selection completed!")
print("Features:", X.shape[1])
print("Records:", X.shape[0])

# ==========================================
# TRAIN-TEST SPLIT
# ==========================================

from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nTrain-Test Split Completed!")
print("Training records:", X_train.shape[0])
print("Testing records:", X_test.shape[0])

print("\nTraining class distribution:")
print(y_train.value_counts())

print("\nTesting class distribution:")
print(y_test.value_counts())


# ==========================================
# MACHINE LEARNING MODEL TRAINING
# ==========================================

from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)

print("\nStarting Machine Learning Model Training...")

# Define models
models = {
    "Decision Tree": Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("model", DecisionTreeClassifier(
            random_state=42,
            class_weight="balanced"
        ))
    ]),

    "Random Forest": Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("model", RandomForestClassifier(
            n_estimators=50,
            random_state=42,
            n_jobs=-1,
            class_weight="balanced"
        ))
    ]),

    "Logistic Regression": Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("model", LogisticRegression(
            max_iter=1000,
            class_weight="balanced"
        ))
    ])
}

results = []
best_model = None
best_f1 = -1
best_model_name = ""

# Train and evaluate each model
for name, model in models.items():

    print(f"\nTraining {name}...")

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)
    precision = precision_score(
        y_test, predictions, zero_division=0
    )
    recall = recall_score(
        y_test, predictions, zero_division=0
    )
    f1 = f1_score(
        y_test, predictions, zero_division=0
    )

    results.append({
        "Model": name,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1 Score": f1
    })

    print(f"{name} Accuracy: {accuracy:.4f}")
    print(f"{name} Precision: {precision:.4f}")
    print(f"{name} Recall: {recall:.4f}")
    print(f"{name} F1 Score: {f1:.4f}")

    if f1 > best_f1:
        best_f1 = f1
        best_model = model
        best_model_name = name

# Compare all models
results_df = pd.DataFrame(results)

print("\n========== MODEL COMPARISON ==========")
print(results_df.to_string(index=False))

# Save best model
os.makedirs("models", exist_ok=True)

joblib.dump(best_model, "models/best_model.pkl")

print("\nBest Model:", best_model_name)
print("Best F1 Score:", round(best_f1, 4))
print("Best model saved successfully!")

# Detailed evaluation of best model
best_predictions = best_model.predict(X_test)

print("\n========== CLASSIFICATION REPORT ==========")
print(classification_report(
    y_test,
    best_predictions,
    target_names=["BENIGN", "ATTACK"],
    zero_division=0
))

print("\n========== CONFUSION MATRIX ==========")
print(confusion_matrix(y_test, best_predictions))
