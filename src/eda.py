import pandas as pd

df = pd.read_csv("data/processed/submissions.csv")

print("First 5 rows:")
print(df.head())

print("\nDataset shape:")
print(df.shape)

print("\nDataset information:")
df.info()

print("\nMissing values:")
print(df.isnull().sum())

print("\nDuplicate rows:")
print(df.duplicated().sum())

print("\nUnique students:")
print(df["student_id"].nunique())

print("\nUnique challenges:")
print(df["challenge_id"].nunique())

print("\nSubmission results:")
print(df["correct"].value_counts())

print("\nOverall accuracy:")
print(df["correct"].mean() * 100)