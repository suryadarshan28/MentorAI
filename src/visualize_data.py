import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("data/processed/submissions.csv")

counts = df["correct"].value_counts().sort_index()

plt.bar(["Incorrect", "Correct"], counts, color=["red", "green"])

plt.title("Submission Result Distribution")
plt.xlabel("Submission Result")
plt.ylabel("Number of Submissions")
plt.show()
challenge_accuracy = df.groupby("challenge_id")["correct"].mean() * 100

print("\nCorrect submission rate by challenge:")
print(challenge_accuracy)

challenge_accuracy.plot(kind="bar", color="skyblue")

plt.title("Correct Submission Rate by Challenge")
plt.xlabel("Challenge ID")
plt.ylabel("Correct Submissions (%)")
plt.xticks(rotation=0)
plt.tight_layout()
plt.show()
attempt_stats = df.groupby("attempt")["correct"].agg(["mean", "count"])

attempt_stats["mean"] = attempt_stats["mean"] * 100

print("\nPerformance by attempt:")
print(attempt_stats.head(10))

attempt_stats.head(10)["mean"].plot(
    kind="line",
    marker="o",
    color="blue"
)

plt.title("Correct Submission Rate Across Attempts")
plt.xlabel("Attempt Number")
plt.ylabel("Correct Submissions (%)")
plt.grid()
plt.show()