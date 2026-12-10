import pandas as pd
import joblib
import matplotlib.pyplot as plt
from sklearn.model_selection import GroupKFold, cross_val_predict
from sklearn.metrics import accuracy_score, precision_score
from sklearn.metrics import recall_score, f1_score
from sklearn.metrics import balanced_accuracy_score
from sklearn.metrics import confusion_matrix, roc_auc_score
from sklearn.metrics import brier_score_loss
from sklearn.metrics import ConfusionMatrixDisplay, RocCurveDisplay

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


models = {
    "Baseline": joblib.load("models/baseline.pkl"),

    "Logistic Regression": joblib.load(
        "models/logistic_regression.pkl"
    ),

    "Random Forest": joblib.load(
        "models/random_forest.pkl"
    ),

    "Balanced Logistic Regression": joblib.load(
        "models/balanced_logistic_regression.pkl"
    ),

    "Balanced Random Forest": joblib.load(
        "models/balanced_random_forest.pkl"
    )
}

cv = GroupKFold(n_splits=5)

results = []

for name, model in models.items():

    probabilities = cross_val_predict(
        model,
        X,
        y,
        groups=groups,
        cv=cv,
        method="predict_proba"
    )[:, 1]

    predictions = (probabilities > 0.5).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y, predictions, labels=[0, 1]
    ).ravel()

    result = {
        "Model": name,
        "Accuracy": accuracy_score(y, predictions),
        "Precision": precision_score(y, predictions, zero_division=0),
        "Recall": recall_score(y, predictions, zero_division=0),
        "Specificity": tn / (tn + fp),
        "F1 Score": f1_score(y, predictions, zero_division=0),
        "Balanced Accuracy": balanced_accuracy_score(y, predictions),
        "ROC AUC": roc_auc_score(y, probabilities),
        "Brier Score": brier_score_loss(y, probabilities)
    }

    results.append(result)

    print("\nModel:", name)
    print("Confusion Matrix:")
    print(confusion_matrix(y, predictions, labels=[0, 1]))

    ConfusionMatrixDisplay.from_predictions(y, predictions)
    plt.title(name + " - Confusion Matrix")
    plt.show()

    RocCurveDisplay.from_predictions(y, probabilities)
    plt.title(name + " - ROC Curve")
    plt.show()

results_df = pd.DataFrame(results)

print("\nModel Comparison:")
print(results_df.round(4).to_string(index=False))

results_df.to_csv("data/processed/evaluation_results.csv", index=False)