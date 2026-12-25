
import pandas as pd
import matplotlib.pyplot as plt
import html
from pathlib import Path

# ----------------------------------
# 1. File paths
# ----------------------------------

BASE_DIR = Path(__file__).resolve().parent
CSV_FILE = BASE_DIR / "fpr_trial_results.csv"
GRAPH_DIR = BASE_DIR.parent / "graphs"

GRAPH_DIR.mkdir(exist_ok=True)

# ----------------------------------
# 2. Read and clean data
# ----------------------------------

df = pd.read_csv(CSV_FILE, dtype=str)

# Clean column names
df.columns = [
    html.unescape(col).replace("*", "").strip()
    for col in df.columns
]

# Clean values and convert to numbers
for col in df.columns:
    df[col] = (
        df[col]
        .str.replace("*", "", regex=False)
        .str.strip()
    )
    df[col] = pd.to_numeric(df[col], errors="coerce")

df = df.sort_values(["Target_FPR_Percent", "Trial"])

# ----------------------------------
# 3. Graph 1: Experimental FPR across trials
# ----------------------------------

plt.figure(figsize=(10, 6))

for target, group in df.groupby("Target_FPR_Percent"):
    plt.plot(
        group["Trial"],
        group["Experimental_FPR_Percent"],
        marker="o",
        label=f"Target FPR: {target}%"
    )

plt.xlabel("Trial Number")
plt.ylabel("Experimental False Positive Rate (%)")
plt.title("Experimental FPR Across Five Trials")
plt.xticks([1, 2, 3, 4, 5])
plt.grid(True, alpha=0.3)
plt.legend()
plt.tight_layout()

plt.savefig(GRAPH_DIR / "06_fpr_across_trials.png", dpi=300)
plt.close()

# ----------------------------------
# 4. Graph 2: Memory across trials
# ----------------------------------

plt.figure(figsize=(10, 6))

for target, group in df.groupby("Target_FPR_Percent"):
    plt.plot(
        group["Trial"],
        group["Memory_KB"],
        marker="s",
        label=f"Target FPR: {target}%"
    )

plt.xlabel("Trial Number")
plt.ylabel("Memory Consumption (KB)")
plt.title("Bloom Filter Memory Consumption Across Trials")
plt.xticks([1, 2, 3, 4, 5])
plt.grid(True, alpha=0.3)
plt.legend()
plt.tight_layout()

plt.savefig(GRAPH_DIR / "07_memory_across_trials.png", dpi=300)
plt.close()

# ----------------------------------
# 5. Graph 3: Insertion time across trials
# ----------------------------------

plt.figure(figsize=(10, 6))

for target, group in df.groupby("Target_FPR_Percent"):
    plt.plot(
        group["Trial"],
        group["Insertion_Seconds"],
        marker="^",
        label=f"Target FPR: {target}%"
    )

plt.xlabel("Trial Number")
plt.ylabel("Insertion Time (seconds)")
plt.title("Insertion Time Across Five Trials")
plt.xticks([1, 2, 3, 4, 5])
plt.grid(True, alpha=0.3)
plt.legend()
plt.tight_layout()

plt.savefig(GRAPH_DIR / "08_insertion_time_across_trials.png", dpi=300)
plt.close()

# ----------------------------------
# 6. Graph 4: Absent lookup time across trials
# ----------------------------------

plt.figure(figsize=(10, 6))

for target, group in df.groupby("Target_FPR_Percent"):
    plt.plot(
        group["Trial"],
        group["Absent_Lookup_Microseconds"],
        marker="D",
        label=f"Target FPR: {target}%"
    )

plt.xlabel("Trial Number")
plt.ylabel("Absent Lookup Time (microseconds)")
plt.title("Absent Lookup Time Across Five Trials")
plt.xticks([1, 2, 3, 4, 5])
plt.grid(True, alpha=0.3)
plt.legend()
plt.tight_layout()

plt.savefig(GRAPH_DIR / "09_lookup_time_across_trials.png", dpi=300)
plt.close()

print("All four trial-level graphs generated successfully!")
print(f"Graphs saved in: {GRAPH_DIR}")
