import pandas as pd
import joblib

from sklearn.model_selection import GroupKFold, cross_val_predict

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


train_df = pd.read_csv("data/processed/train.csv")

features = ["challenge_id", "attempt"]

X = train_df[features]
y = train_df["correct"]
groups = train_df["student_id"]


model = joblib.load("models/tuned_random_forest.pkl")


cv = GroupKFold(n_splits=5)

probabilities = cross_val_predict(
    model,
    X,
    y,
    groups=groups,
    cv=cv,
    method="predict_proba"
)[:, 1]


threshold = 0.30

predictions = (probabilities > threshold).astype(int)


print("\nTuned Random Forest Results:")

print("Accuracy:", round(accuracy_score(y, predictions), 4))
print("Precision:", round(precision_score(y, predictions), 4))
print("Recall:", round(recall_score(y, predictions), 4))
print("F1 Score:", round(f1_score(y, predictions), 4))
print("Balanced Accuracy:", round(
    balanced_accuracy_score(y, predictions), 4
))

print("ROC AUC:", round(roc_auc_score(y, probabilities), 4))
print("Brier Score:", round(brier_score_loss(y, probabilities), 4))

print("\nConfusion Matrix:")
print(confusion_matrix(y, predictions))