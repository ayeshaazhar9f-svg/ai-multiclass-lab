# Import data handling libraries
import pandas as pd
import numpy as np

# Import visualization libraries
import matplotlib.pyplot as plt
import seaborn as sns

# Import machine learning utilities
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

# Import machine learning models
from sklearn.ensemble import RandomForestClassifier
from sklearn.ensemble import AdaBoostClassifier

# Import evaluation metrics
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

# Import MLflow for experiment tracking
import mlflow
import mlflow.sklearn

# Import joblib for saving models
import joblib

print("All libraries imported successfully!")


df = pd.read_csv("data/raw/Dry_Bean_Dataset.csv")

print(df.head())

'''import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load dataset
df = pd.read_csv("data/raw/Dry_Bean_Dataset.csv")

# =========================
# PART 8 — EDA STARTS HERE
# =========================

print(df.shape)

print(df.info())

print(df.isnull().sum())

print(df.describe())

print(df['Class'].value_counts())

plt.figure(figsize=(10,6))
sns.countplot(x='Class', data=df)
plt.title("Class Distribution")
plt.xticks(rotation=45)
plt.show()

plt.figure(figsize=(12,10))
sns.heatmap(
    df.drop('Class', axis=1).corr(),
    cmap='coolwarm'
)
plt.title("Feature Correlation Matrix")
plt.show()'''


import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split

# Load dataset
df = pd.read_csv("data/raw/Dry_Bean_Dataset.csv")


# =========================
# PART 9 — PREPROCESSING
# =========================

# Step 1: Encode labels
encoder = LabelEncoder()
df['Class'] = encoder.fit_transform(df['Class'])
print(df.head())

# Step 2: Split features and labels
X = df.drop('Class', axis=1)
y = df['Class']

# Step 3: Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42
)

print(X_train.shape)
print(X_test.shape)


# =========================
# PART 10 — RANDOM FOREST
# =========================

from sklearn.ensemble import RandomForestClassifier

# Step 1 — Create model
rf_model = RandomForestClassifier(random_state=42)

# Step 2 — Train model
rf_model.fit(X_train, y_train)

# Step 3 — Make predictions
rf_predictions = rf_model.predict(X_test)

print(rf_predictions[:10])  # show first 10 predictions


from sklearn.ensemble import AdaBoostClassifier

# =========================
# PART 11 — ADABOOST MODEL
# =========================

# Step 1 — Create model
ab_model = AdaBoostClassifier(random_state=42)

# Step 2 — Train model
ab_model.fit(X_train, y_train)

# Step 3 — Make predictions
ab_predictions = ab_model.predict(X_test)

print(ab_predictions[:10])  # show first 10 predictions


from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

# =========================
# PART 12 — MODEL EVALUATION
# =========================

# -------------------------
# Random Forest Evaluation
# -------------------------
print("Random Forest Results")

print("Accuracy:", accuracy_score(y_test, rf_predictions))

print("Precision:", precision_score(y_test, rf_predictions, average='weighted'))

print("Recall:", recall_score(y_test, rf_predictions, average='weighted'))

print("F1 Score:", f1_score(y_test, rf_predictions, average='weighted'))


# -------------------------
# AdaBoost Evaluation
# -------------------------
print("\nAdaBoost Results")

print("Accuracy:", accuracy_score(y_test, ab_predictions))

print("Precision:", precision_score(y_test, ab_predictions, average='weighted'))

print("Recall:", recall_score(y_test, ab_predictions, average='weighted'))

print("F1 Score:", f1_score(y_test, ab_predictions, average='weighted'))


# -------------------------
# Confusion Matrix (Random Forest)
# -------------------------
cm = confusion_matrix(y_test, rf_predictions)

plt.figure(figsize=(8,6))
sns.heatmap(cm, annot=True, fmt='d')

plt.title("Random Forest Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.show()


# =========================
# PART 13 — HYPERPARAMETER TUNING
# =========================

# Improved Random Forest Model
rf_model = RandomForestClassifier(
    n_estimators=200,
    max_depth=10,
    random_state=42
)

# Train improved model
rf_model.fit(X_train, y_train)

# Predictions
rf_tuned_predictions = rf_model.predict(X_test)

from sklearn.metrics import accuracy_score, f1_score

print("\nTuned Random Forest Results")

print("Accuracy:", accuracy_score(y_test, rf_tuned_predictions))

print("F1 Score:", f1_score(y_test, rf_tuned_predictions, average='weighted'))


# =========================
# PART 14 — CLASS IMBALANCE HANDLING
# =========================

# Balanced Random Forest
rf_balanced_model = RandomForestClassifier(
    n_estimators=200,
    class_weight='balanced',
    random_state=42
)

# Train model
rf_balanced_model.fit(X_train, y_train)

# Predictions
rf_balanced_predictions = rf_balanced_model.predict(X_test)

from sklearn.metrics import accuracy_score, f1_score

print("\nBalanced RF Results")

print("Accuracy:", accuracy_score(y_test, rf_balanced_predictions))

print("F1 Score:", f1_score(y_test, rf_balanced_predictions, average='weighted'))



# Start MLflow experiment tracking

with mlflow.start_run():

    # Create model

    rf_model = RandomForestClassifier(
        n_estimators=200,
        class_weight='balanced',
        random_state=42
    )

    # Train model

    rf_model.fit(X_train, y_train)

    # Make predictions

    predictions = rf_model.predict(X_test)

    # Calculate evaluation metrics

    accuracy = accuracy_score(
        y_test,
        predictions
    )

    # Log parameters

    mlflow.log_param(
        "n_estimators",
        200
    )

    mlflow.log_param(
        "class_weight",
        "balanced"
    )

    # Log metrics

    mlflow.log_metric(
        "accuracy",
        accuracy
    )

    # Save model

    mlflow.sklearn.log_model(
        rf_model,
        "random_forest_model"
    )

    print("Experiment logged successfully")



#=======================
      #PART16
#=======================
import os
import joblib

os.makedirs("models", exist_ok=True)

# Save Random Forest model
joblib.dump(
    rf_model,
    "models/random_forest.pkl"
)

# Save AdaBoost model
joblib.dump(
    ab_model,
    "models/adaboost.pkl"
)

print("Models saved successfully!")


# Import required modules

import mlflow
import mlflow.sklearn

from src.preprocessing import (
    load_data,
    preprocess_data
)

from src.train import (
    train_random_forest,
    train_adaboost
)

from src.evaluate import evaluate_model

from src.utils import save_model

# Load dataset

df = load_data()

# Preprocess dataset

X_train, X_test, y_train, y_test = preprocess_data(df)

# Start MLflow experiment tracking

with mlflow.start_run():

    # Train Random Forest model

    rf_model = train_random_forest(
        X_train,
        y_train
    )

    # Evaluate Random Forest model

    accuracy, precision, recall, f1 = evaluate_model(
        rf_model,
        X_test,
        y_test
    )

    # Log metrics in MLflow

    mlflow.log_metric("accuracy", accuracy)

    mlflow.log_metric("precision", precision)

    mlflow.log_metric("recall", recall)

    mlflow.log_metric("f1_score", f1)

    # Log model

    mlflow.sklearn.log_model(
        rf_model,
        "random_forest_model"
    )

    # Save model

    save_model(
        rf_model,
        "models/random_forest.pkl"
    )

    print("Pipeline executed successfully")










