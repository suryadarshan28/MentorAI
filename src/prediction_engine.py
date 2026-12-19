import pandas as pd
import joblib
import json
import argparse
from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parents[1]


class PredictionEngine:

    def __init__(self):

        self.model = joblib.load(
            ROOT_DIR / "models/final_model.pkl"
        )

        with open(ROOT_DIR / "models/model_config.json", "r") as file:
            self.config = json.load(file)

        self.features = self.config["features"]
        self.threshold = self.config["threshold"]

        encoder = (
            self.model
            .named_steps["preprocessing"]
            .named_transformers_["categorical"]
        )

        self.valid_challenges = {
            int(challenge)
            for challenge in encoder.categories_[0]
        }


    def validate_input(self, challenge_id, attempt):

        if type(challenge_id) is not int:
            raise ValueError("Challenge ID must be an integer.")

        if challenge_id not in self.valid_challenges:
            raise ValueError(
                f"Supported IDs: {sorted(self.valid_challenges)}"
            )

        if type(attempt) is not int or attempt < 1:
            raise ValueError("Attempt must be a positive integer.")


    def predict(self, challenge_id, attempt):

        self.validate_input(challenge_id, attempt)

        input_data = pd.DataFrame([
            {
                "challenge_id": challenge_id,
                "attempt": attempt
            }
        ])

        input_data = input_data[self.features]

        probability = float(
            self.model.predict_proba(input_data)[0, 1]
        )

        prediction = int(probability > self.threshold)

        return {
            "challenge_id": challenge_id,
            "attempt": attempt,
            "success_probability": probability,
            "failure_probability": 1 - probability,
            "threshold": self.threshold,
            "prediction": prediction,
            "predicted_outcome": (
                "Correct" if prediction == 1 else "Incorrect"
            )
        }


if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description="Mentor AI Prediction Engine"
    )

    parser.add_argument("challenge_id", type=int)
    parser.add_argument("attempt", type=int)

    args = parser.parse_args()

    engine = PredictionEngine()

    try:
        result = engine.predict(
            args.challenge_id,
            args.attempt
        )

        print(json.dumps(result, indent=4))

    except ValueError as error:
        parser.error(str(error))