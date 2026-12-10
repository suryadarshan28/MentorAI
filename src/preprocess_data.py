from pathlib import Path
import pandas as pd

dataset_path = Path("data/raw")
files = list(dataset_path.rglob("*.py"))

records = []
skipped = 0

for file in files:
    data = file.stem
    parts = data.split("_")

    if len(parts) != 4 or parts[0] not in ["b", "c"]:
        skipped += 1
        continue

    if not all(part.isdigit() for part in parts[1:]):
        skipped += 1
        continue

    if parts[0] == "c":
        correct = 1
    else:
        correct = 0

    challenge_id = int(parts[1])
    student_id = int(parts[2])
    attempt = int(parts[3])

    record = {
        "student_id": student_id,
        "challenge_id": challenge_id,
        "attempt": attempt,
        "correct": correct
    }

    records.append(record)

df = pd.DataFrame(records)

df = df.sort_values(
    by=["student_id", "challenge_id", "attempt"]
).reset_index(drop=True)

df.to_csv("data/processed/submissions.csv", index=False)

print(df.head(10))
print("\nDataset shape:", df.shape)
print("Skipped files:", skipped)
print("CSV file created successfully")