import pandas as pd
import joblib
from sklearn.linear_model import LogisticRegression
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.dummy import DummyClassifier

from sklearn.ensemble import RandomForestClassifier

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

X_train = train_df[features]
y_train = train_df["correct"]

categorical_features = ["challenge_id"]

numerical_features = [
    "attempt",
    "previous_attempts",
    "previous_correct",
    "previous_accuracy",
    "last_result",
    "is_first_attempt"
]

preprocessor = ColumnTransformer([
    ("categorical", OneHotEncoder(handle_unknown="ignore"), categorical_features),
    ("numerical", StandardScaler(), numerical_features)
])

model = Pipeline([
    ("preprocessing", preprocessor),
    ("classifier", LogisticRegression(max_iter=1000))
])

model.fit(X_train, y_train)

baseline = DummyClassifier(strategy="most_frequent")
baseline.fit(X_train, y_train)

joblib.dump(model, "models/logistic_regression.pkl")
joblib.dump(baseline, "models/baseline.pkl")

print("Training samples:", len(X_train))
print("Input features:", len(features))
print("Model training completed successfully")
print("Models saved successfully")

random_forest = Pipeline([
    ("preprocessing", preprocessor),
    ("classifier", RandomForestClassifier(
        n_estimators=200,
        random_state=42,
        n_jobs=-1
    ))
])

random_forest.fit(X_train, y_train)

joblib.dump(random_forest, "models/random_forest.pkl")

print("Random Forest training completed successfully")

balanced_lr = Pipeline([
    ("preprocessing", preprocessor),
    ("classifier", LogisticRegression(
        max_iter=1000,
        class_weight="balanced"
    ))
])

balanced_lr.fit(X_train, y_train)

joblib.dump(
    balanced_lr,
    "models/balanced_logistic_regression.pkl"
)

print("Balanced Logistic Regression trained successfully")

balanced_rf = Pipeline([
    ("preprocessing", preprocessor),
    ("classifier", RandomForestClassifier(
        n_estimators=200,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1
    ))
])

balanced_rf.fit(X_train, y_train)

joblib.dump(
    balanced_rf,
    "models/balanced_random_forest.pkl"
)

print("Balanced Random Forest trained successfully")