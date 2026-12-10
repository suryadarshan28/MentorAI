import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import GroupKFold, cross_val_predict
from sklearn.metrics import accuracy_score, precision_score
from sklearn.metrics import recall_score, f1_score
from sklearn.metrics import roc_auc_score, brier_score_loss

train_df = pd.read_csv("data/processed/train.csv")

y = train_df["correct"]
groups = train_df["student_id"]

feature_sets = {
    "Full Model": [
        "challenge_id",
        "attempt",
        "previous_attempts",
        "previous_correct",
        "previous_accuracy",
        "last_result",
        "is_first_attempt"
    ],
    "Reduced Model": [
        "challenge_id",
        "previous_attempts",
        "previous_accuracy",
        "last_result"
    ],
    "Minimal Model": [
        "challenge_id",
        "attempt"
    ],
    "Challenge Only": [
        "challenge_id"
    ]
}

cv = GroupKFold(n_splits=5)
results = []

for name, features in feature_sets.items():
    X = train_df[features]

    numerical_features = [
        feature for feature in features
        if feature != "challenge_id"
    ]

    preprocessor = ColumnTransformer([
        ("categorical", OneHotEncoder(handle_unknown="ignore"),
         ["challenge_id"]),
        ("numerical", StandardScaler(), numerical_features)
    ])

    model = Pipeline([
        ("preprocessing", preprocessor),
        ("classifier", RandomForestClassifier(
            n_estimators=200,
            random_state=42,
            n_jobs=-1
        ))
    ])

    probabilities = cross_val_predict(
        model,
        X,
        y,
        groups=groups,
        cv=cv,
        method="predict_proba"
    )[:, 1]

    predictions = (probabilities > 0.30).astype(int)

    result = {
        "Model": name,
        "Features": len(features),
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
        "ROC AUC": roc_auc_score(y, probabilities),
        "Brier Score": brier_score_loss(y, probabilities)
    }

    results.append(result)

results_df = pd.DataFrame(results)

print("Feature Selection Results:")
print(results_df.round(4).to_string(index=False))

results_df.to_csv(
    "data/processed/feature_selection_results.csv",
    index=False
)