import pandas as pd
import joblib
import json

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    balanced_accuracy_score,
    roc_auc_score,
    brier_score_loss,
    confusion_matrix
)


# Load test dataset

test_df = pd.read_csv("data/processed/test.csv")


# Load final trained model

model = joblib.load("models/final_model.pkl")


# Load model configuration

with open("models/model_config.json", "r") as file:
    config = json.load(file)


# Extract features and threshold

features = config["features"]
threshold = config["threshold"]

X_test = test_df[features]
y_test = test_df["correct"]


# Generate probabilities

probabilities = model.predict_proba(X_test)[:, 1]


# Generate binary predictions

predictions = (probabilities > threshold).astype(int)


# Confusion matrix

cm = confusion_matrix(
    y_test, predictions, labels=[1,0]
)

tn, fp, fn, tp = cm.ravel()

specificity = tn / (tn + fp)


# Calculate evaluation metrics

results = {
    "Accuracy": accuracy_score(y_test, predictions),

    "Precision": precision_score(
        y_test, predictions, zero_division=0
    ),

    "Recall": recall_score(
        y_test, predictions, zero_division=0
    ),

    "Specificity": specificity,

    "F1 Score": f1_score(y_test, predictions),

    "Balanced Accuracy": balanced_accuracy_score(
        y_test, predictions
    ),

    "ROC AUC": roc_auc_score(
        y_test, probabilities
    ),

    "Brier Score": brier_score_loss(
        y_test, probabilities
    )
}


# Display results

print("\nIndependent Test Evaluation")

print("\nTest Samples:", len(X_test))
print("Unique Students:", test_df["student_id"].nunique())
print("Threshold:", threshold)

print("\nConfusion Matrix:")
print(cm)

print("\nFinal Test Metrics:")

for metric, value in results.items():
    print(f"{metric}: {value:.4f}")


# Save evaluation results

results_df = pd.DataFrame(
    list(results.items()),
    columns=["Metric", "Value"]
)

results_df.to_csv(
    "data/processed/final_test_results.csv",
    index=False
)

print("\nFinal test results saved successfully.")