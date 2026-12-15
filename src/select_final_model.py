import pandas as pd
import numpy as np
import joblib
import json

from sklearn.base import clone
from sklearn.model_selection import GroupKFold
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import (
    brier_score_loss,
    roc_auc_score,
    f1_score,
    accuracy_score,
    precision_score,
    recall_score
)


train_df = pd.read_csv("data/processed/train.csv")

features = ["challenge_id", "attempt"]

X = train_df[features]
y = train_df["correct"]
groups = train_df["student_id"]

base_model = joblib.load(
    "models/tuned_random_forest.pkl"
)


methods = ["uncalibrated", "sigmoid", "isotonic"]

results = []

all_probabilities = {}

outer_cv = GroupKFold(n_splits=5)


for method in methods:

    probabilities = np.zeros(len(X))

    for train_idx, val_idx in outer_cv.split(
        X, y, groups=groups
    ):

        X_train = X.iloc[train_idx]
        y_train = y.iloc[train_idx]

        X_val = X.iloc[val_idx]

        train_groups = groups.iloc[train_idx]

        if method == "uncalibrated":

            model = clone(base_model)

        else:

            inner_cv = GroupKFold(n_splits=5)

            inner_splits = list(
                inner_cv.split(
                    X_train,
                    y_train,
                    groups=train_groups
                )
            )

            model = CalibratedClassifierCV(
                estimator=clone(base_model),
                method=method,
                cv=inner_splits,
                ensemble=False
            )

        model.fit(X_train, y_train)

        probabilities[val_idx] = (
            model.predict_proba(X_val)[:, 1]
        )

    all_probabilities[method] = probabilities

    results.append({
        "Method": method,
        "Brier Score": brier_score_loss(y, probabilities),
        "ROC AUC": roc_auc_score(y, probabilities)
    })


results_df = pd.DataFrame(results)

print("\nCalibration Method Comparison:")
print(results_df.round(6).to_string(index=False))


best_method = results_df.loc[
    results_df["Brier Score"].idxmin(),
    "Method"
]

print("\nBest Method:", best_method)


best_probabilities = all_probabilities[best_method]

thresholds = np.linspace(0.05, 0.95, 19)

threshold_results = []

for threshold in thresholds:

    predictions = (
        best_probabilities > threshold
    ).astype(int)

    threshold_results.append({
        "Threshold": threshold,
        "Accuracy": accuracy_score(y, predictions),
        "Precision": precision_score(
            y, predictions, zero_division=0
        ),
        "Recall": recall_score(y, predictions),
        "F1 Score": f1_score(y, predictions)
    })


threshold_df = pd.DataFrame(threshold_results)

best_row = threshold_df.loc[
    threshold_df["F1 Score"].idxmax()
]

best_threshold = float(best_row["Threshold"])

print("\nBest Threshold Results:")
print(best_row.round(4))


if best_method == "uncalibrated":

    final_model = clone(base_model)

else:

    final_splits = list(
        GroupKFold(n_splits=5).split(
            X, y, groups=groups
        )
    )

    final_model = CalibratedClassifierCV(
        estimator=clone(base_model),
        method=best_method,
        cv=final_splits,
        ensemble=False
    )


final_model.fit(X, y)

joblib.dump(
    final_model,
    "models/final_model.pkl"
)


configuration = {
    "algorithm": "Random Forest",
    "features": features,
    "calibration": best_method,
    "threshold": best_threshold
}

with open(
    "models/model_config.json", "w"
) as file:

    json.dump(configuration, file, indent=4)


results_df.to_csv(
    "data/processed/calibration_comparison.csv",
    index=False
)

threshold_df.to_csv(
    "data/processed/final_threshold_results.csv",
    index=False
)

print("\nFinal model and configuration saved.")