import pandas as pd
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import GroupKFold, GridSearchCV

train_df = pd.read_csv("data/processed/train.csv")

features = ["challenge_id", "attempt"]

X = train_df[features]
y = train_df["correct"]
groups = train_df["student_id"]

preprocessor = ColumnTransformer([
    ("categorical", OneHotEncoder(handle_unknown="ignore"), ["challenge_id"]),
    ("numerical", StandardScaler(), ["attempt"])
])

model = Pipeline([
    ("preprocessing", preprocessor),
    ("classifier", RandomForestClassifier(
        n_estimators=200,
        random_state=42,
        n_jobs=1
    ))
])

param_grid = {
    "classifier__max_depth": [None, 4, 8],
    "classifier__min_samples_leaf": [1, 5, 15],
    "classifier__max_features": ["sqrt", 1.0]
}

cv = GroupKFold(n_splits=5)

grid_search = GridSearchCV(
    estimator=model,
    param_grid=param_grid,
    cv=cv,
    scoring={
        "roc_auc": "roc_auc",
        "brier": "neg_brier_score"
    },
    refit="brier",
    n_jobs=-1,
    verbose=2
)

grid_search.fit(X, y, groups=groups)

print("\nBest Hyperparameters:")
print(grid_search.best_params_)

print("\nBest Brier Score:")
print(-grid_search.best_score_)

results = pd.DataFrame(grid_search.cv_results_)

results["Brier Score"] = -results["mean_test_brier"]

print("\nTop 5 Configurations:")
print(
    results.sort_values("Brier Score")[
        ["params", "mean_test_roc_auc", "Brier Score"]
    ].head().to_string(index=False)
)

results.to_csv(
    "data/processed/tuning_results.csv",
    index=False
)

joblib.dump(
    grid_search.best_estimator_,
    "models/tuned_random_forest.pkl"
)

print("\nTuned model saved successfully")