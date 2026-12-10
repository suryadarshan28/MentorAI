import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

df = pd.read_csv("data/processed/features.csv")

splitter = GroupShuffleSplit(
    n_splits=1,
    test_size=0.2,
    random_state=42
)

train_index, test_index = next(
    splitter.split(df, groups=df["student_id"])
)

train_df = df.iloc[train_index]
test_df = df.iloc[test_index]

train_students = set(train_df["student_id"])
test_students = set(test_df["student_id"])

overlap = train_students.intersection(test_students)

print("Training dataset shape:", train_df.shape)
print("Testing dataset shape:", test_df.shape)

print("\nTraining students:", len(train_students))
print("Testing students:", len(test_students))
print("Overlapping students:", len(overlap))

print("\nTraining correct submission rate:")
print(train_df["correct"].mean() * 100)

print("\nTesting correct submission rate:")
print(test_df["correct"].mean() * 100)

assert len(overlap) == 0, "Student overlap detected"

train_df.to_csv("data/processed/train.csv", index=False)
test_df.to_csv("data/processed/test.csv", index=False)

print("\nDataset splitting completed successfully")