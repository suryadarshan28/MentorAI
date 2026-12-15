import pandas as pd
import matplotlib.pyplot as plt
import joblib
import numpy as np

from sklearn.model_selection import GroupKFold, cross_val_predict
from sklearn.calibration import calibration_curve
from sklearn.metrics import brier_score_loss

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

actual_rate, predicted_rate = calibration_curve(
    y,
    probabilities,
    n_bins=10,
    strategy="uniform"
)

bins = np.linspace(0, 1, 11)

bin_ids = np.searchsorted(
    bins[1:-1],
    probabilities
)

counts = np.bincount(bin_ids, minlength=10)
counts = counts[counts > 0]

results = pd.DataFrame({
    "Samples": counts,
    "Mean Predicted Probability": predicted_rate,
    "Actual Success Rate": actual_rate,
    "Calibration Gap": predicted_rate - actual_rate
})

print("\nCalibration Results:")
print(results.round(4).to_string(index=False))

print("\nBrier Score:")
print(brier_score_loss(y, probabilities))

plt.figure(figsize=(8, 6))

plt.plot(
    [0, 1],
    [0, 1],
    linestyle="--",
    label="Perfect Calibration"
)

plt.plot(
    predicted_rate,
    actual_rate,
    marker="o",
    label="Random Forest"
)

plt.xlabel("Mean Predicted Probability")
plt.ylabel("Actual Success Rate")
plt.title("Random Forest Calibration Curve")
plt.legend()
plt.grid()
plt.tight_layout()
plt.show()