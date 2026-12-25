
import pandas as pd
import matplotlib.pyplot as plt
import html
from pathlib import Path

# ----------------------------------
# 1. File locations
# ----------------------------------

BASE_DIR = Path(__file__).resolve().parent
CSV_FILE = BASE_DIR / "fpr_summary_results.csv"
GRAPH_DIR = BASE_DIR.parent / "graphs"

GRAPH_DIR.mkdir(exist_ok=True)

# ----------------------------------
# 2. Read and clean CSV data
# ----------------------------------

df = pd.read_csv(CSV_FILE, dtype=str)

# Clean column names (handles accidental ** and HTML entities)
df.columns = [
    html.unescape(col).replace("*", "").strip()
    for col in df.columns
]

# Clean cell values and convert columns to numbers
for col in df.columns:
    df[col] = (
        df[col]
        .str.replace("*", "", regex=False)
        .str.strip()
    )
    df[col] = pd.to_numeric(df[col], errors="coerce")

# Sort by target false-positive rate
df = df.sort_values("Target_FPR_Percent")

x = df["Target_FPR_Percent"]

# ----------------------------------
# 3. Graph 1: Target FPR vs Memory
# ----------------------------------

plt.figure(figsize=(9, 6))

plt.errorbar(
    x,
    df["Memory_KB_Mean"],
    yerr=df["Memory_KB_StdDev"],
    marker="o",
    capsize=5,
    label="Bloom Filter"
)

plt.xscale("log")
plt.xlabel("Target False Positive Rate (%)")
plt.ylabel("Memory Consumption (KB)")
plt.title("Target False Positive Rate vs Memory Consumption")
plt.grid(True, alpha=0.3)
plt.legend()
plt.tight_layout()

plt.savefig(GRAPH_DIR / "01_fpr_vs_memory.png", dpi=300)
plt.close()

# ----------------------------------
# 4. Graph 2: Target FPR vs Insertion Time
# ----------------------------------

plt.figure(figsize=(9, 6))

plt.errorbar(
    x,
    df["Insertion_Seconds_Mean"],
    yerr=df["Insertion_Seconds_StdDev"],
    marker="s",
    capsize=5,
    label="Bloom Filter"
)

plt.xscale("log")
plt.xlabel("Target False Positive Rate (%)")
plt.ylabel("Insertion Time (seconds)")
plt.title("Target False Positive Rate vs Insertion Time")
plt.grid(True, alpha=0.3)
plt.legend()
plt.tight_layout()

plt.savefig(GRAPH_DIR / "02_fpr_vs_insertion_time.png", dpi=300)
plt.close()

# ----------------------------------
# 5. Graph 3: Target FPR vs Actual and Theoretical FPR
# ----------------------------------

plt.figure(figsize=(9, 6))

plt.errorbar(
    x,
    df["Experimental_FPR_Percent_Mean"],
    yerr=df["Experimental_FPR_Percent_StdDev"],
    marker="o",
    capsize=5,
    label="Experimental FPR"
)

plt.plot(
    x,
    df["Theoretical_FPR_Percent_Mean"],
    marker="s",
    linestyle="--",
    label="Theoretical FPR"
)

plt.plot(
    x,
    x,
    linestyle=":",
    label="Target FPR"
)

plt.xscale("log")
plt.yscale("log")
plt.xlabel("Target False Positive Rate (%)")
plt.ylabel("False Positive Rate (%)")
plt.title("Target vs Experimental vs Theoretical FPR")
plt.grid(True, alpha=0.3)
plt.legend()
plt.tight_layout()

plt.savefig(GRAPH_DIR / "03_fpr_accuracy_comparison.png", dpi=300)
plt.close()

# ----------------------------------
# 6. Graph 4: Target FPR vs Absent Lookup Time
# ----------------------------------

plt.figure(figsize=(9, 6))

plt.errorbar(
    x,
    df["Absent_Lookup_Microseconds_Mean"],
    yerr=df["Absent_Lookup_Microseconds_StdDev"],
    marker="D",
    capsize=5,
    label="Bloom Filter"
)

plt.xscale("log")
plt.xlabel("Target False Positive Rate (%)")
plt.ylabel("Absent Lookup Time (microseconds)")
plt.title("Target False Positive Rate vs Absent Lookup Time")
plt.grid(True, alpha=0.3)
plt.legend()
plt.tight_layout()

plt.savefig(GRAPH_DIR / "04_fpr_vs_lookup_time.png", dpi=300)
plt.close()

# ----------------------------------
# 7. Graph 5: Target FPR vs Number of Hash Functions
# ----------------------------------

plt.figure(figsize=(9, 6))

plt.plot(
    x,
    df["Hash_Functions_Mean"],
    marker="o",
    linestyle="-",
    label="Number of Hash Functions"
)

plt.xscale("log")
plt.xlabel("Target False Positive Rate (%)")
plt.ylabel("Number of Hash Functions")
plt.title("Target False Positive Rate vs Number of Hash Functions")
plt.grid(True, alpha=0.3)
plt.legend()
plt.tight_layout()

plt.savefig(GRAPH_DIR / "05_fpr_vs_hash_functions.png", dpi=300)
plt.close()

print("All five FPR graphs have been generated successfully!")
print(f"Graphs saved in: {GRAPH_DIR}")
