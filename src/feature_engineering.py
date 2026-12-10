import pandas as pd

df = pd.read_csv("data/processed/submissions.csv")

df = df.sort_values(
    by=["student_id", "challenge_id", "attempt"]
).reset_index(drop=True)

if df.duplicated(
    subset=["student_id", "challenge_id", "attempt"]
).any():
    raise ValueError("Duplicate attempt identifiers found")

groups = df.groupby(["student_id", "challenge_id"])

df["previous_attempts"] = groups.cumcount()

df["previous_correct"] = groups["correct"].transform(
    lambda x: x.shift(fill_value=0).cumsum()
)

df["previous_accuracy"] = (
    df["previous_correct"] / df["previous_attempts"]
).fillna(0)

df["last_result"] = groups["correct"].shift().fillna(-1).astype(int)

df["is_first_attempt"] = (df["previous_attempts"] == 0).astype(int)

df.to_csv("data/processed/features.csv", index=False)

print("Engineered dataset:")
print(df.head(10).to_string(index=False))

print("\nDataset shape:", df.shape)
print("\nMissing values:")
print(df.isnull().sum())

print("\nFeature engineering completed successfully")