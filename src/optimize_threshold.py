import numpy as np
import pandas as pd
import joblib
import matplotlib.pyplot as plt
from sklearn.model_selection import GroupKFold, cross_val_predict
from sklearn.metrics import accuracy_score, precision_score
from sklearn.metrics import recall_score, f1_score
from sklearn.metrics import balanced_accuracy_score

train_df = pd.read_csv("data/processed/train.csv")

features = [
    "challenge_id",
    "attempt",
    "previous_attempts",
    "previous_correct",
    "previous_accuracy",
    "last_result",
    "is_first_attempt"
]

X = train_df[features]
y = train_df["correct"]
groups = train_df["student_id"]

model = joblib.load("models/random_forest.pkl")

cv = GroupKFold(n_splits=5)

probabilities = cross_val_predict(
    model,
    X,
    y,
    groups=groups,
    cv=cv,
    method="predict_proba"
)[:, 1]

thresholds = np.linspace(0.05, 0.95, 19)

results = []

for threshold in thresholds:
    predictions = (probabilities > threshold).astype(int)

    result = {
        "Threshold": threshold,
        "Accuracy": accuracy_score(y, predictions),
        "Precision": precision_score(
            y, predictions, zero_division=0
        ),
        "Recall": recall_score(
            y, predictions, zero_division=0
        ),
        "F1 Score": f1_score(
            y, predictions, zero_division=0
        ),
        "Balanced Accuracy": balanced_accuracy_score(
            y, predictions
        )
    }

    results.append(result)

results_df = pd.DataFrame(results)

best_result = results_df.loc[
    results_df["F1 Score"].idxmax()
]

print("Threshold Comparison:")
print(results_df.round(4).to_string(index=False))

print("\nBest threshold based on F1 Score:")
print(best_result.round(4))

results_df.to_csv(
    "data/processed/threshold_results.csv",
    index=False
)

plt.plot(
    results_df["Threshold"],
    results_df["Precision"],
    label="Precision"
)

plt.plot(
    results_df["Threshold"],
    results_df["Recall"],
    label="Recall"
)

plt.plot(
    results_df["Threshold"],
    results_df["F1 Score"],
    label="F1 Score"
)

plt.axvline(
    best_result["Threshold"],
    color="red",
    linestyle="--",
    label="Best Threshold"
)

plt.title("Random Forest Threshold Optimisation")
plt.xlabel("Classification Threshold")
plt.ylabel("Metric Score")
plt.legend()
plt.grid()
plt.show()