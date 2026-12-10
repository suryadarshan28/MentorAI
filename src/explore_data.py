from pathlib import Path

dataset_path = Path("data/raw")
files = list(dataset_path.rglob("*.py"))

print("Total Python files:", len(files))

print("\nFirst 10 filenames:")

for file in files[:10]:
    print(file.name)