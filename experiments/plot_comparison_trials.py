
import pandas as pd
import matplotlib.pyplot as plt
import html
from pathlib import Path

# ==========================================
# 1. FILE PATHS
# ==========================================

BASE_DIR = Path(__file__).resolve().parent
CSV_FILE = BASE_DIR / "trial_results.csv"
GRAPH_DIR = BASE_DIR.parent / "graphs"

GRAPH_DIR.mkdir(exist_ok=True)

# ==========================================
# 2. LOAD AND CLEAN DATA
# ==========================================

df = pd.read_csv(CSV_FILE, dtype=str)

# Clean column names and HTML artifacts
df.columns = [
    html.unescape(col).replace("*", "").strip()
    for col in df.columns
]

# Clean values and convert to numeric
for col in df.columns:
    df[col] = (
        df[col]
        .str.replace("*", "", regex=False)
        .str.strip()
    )
    df[col] = pd.to_numeric(df[col], errors="coerce")

df = df.sort_values(["Dataset_Size", "Trial"])

# Calculate means and standard deviations from five trials
summary = df.groupby("Dataset_Size").agg(
    Bloom_Memory_Mean=("Bloom_Memory_KB", "mean"),
    Bloom_Memory_Std=("Bloom_Memory_KB", "std"),
    Hash_Memory_Mean=("Hash_Memory_KB", "mean"),
    Hash_Memory_Std=("Hash_Memory_KB", "std"),

    Bloom_Insertion_Mean=("Bloom_Insertion_Seconds", "mean"),
    Bloom_Insertion_Std=("Bloom_Insertion_Seconds", "std"),
    Hash_Insertion_Mean=("Hash_Insertion_Seconds", "mean"),
    Hash_Insertion_Std=("Hash_Insertion_Seconds", "std"),

    Bloom_Present_Mean=("Bloom_Present_Lookup_Microseconds", "mean"),
    Bloom_Present_Std=("Bloom_Present_Lookup_Microseconds", "std"),
    Hash_Present_Mean=("Hash_Present_Lookup_Microseconds", "mean"),
    Hash_Present_Std=("Hash_Present_Lookup_Microseconds", "std"),

    Bloom_Absent_Mean=("Bloom_Absent_Lookup_Microseconds", "mean"),
    Bloom_Absent_Std=("Bloom_Absent_Lookup_Microseconds", "std"),
    Hash_Absent_Mean=("Hash_Absent_Lookup_Microseconds", "mean"),
    Hash_Absent_Std=("Hash_Absent_Lookup_Microseconds", "std"),

    Bloom_FP_Mean=("Bloom_False_Positives", "mean"),
    Bloom_FP_Std=("Bloom_False_Positives", "std"),
    Hash_FP_Mean=("Hash_False_Positives", "mean"),
    Hash_FP_Std=("Hash_False_Positives", "std"),

    Bloom_FPR_Mean=("Experimental_FPR_Percent", "mean"),
    Bloom_FPR_Std=("Experimental_FPR_Percent", "std"),
    Theoretical_FPR=("Theoretical_FPR_Percent", "mean")
).reset_index()

x = summary["Dataset_Size"]


def save_graph(filename):
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(GRAPH_DIR / filename, dpi=300)
    plt.close()


# ==========================================
# GRAPH 1: MEMORY COMPARISON
# ==========================================

plt.figure(figsize=(9, 6))

plt.errorbar(
    x,
    summary["Bloom_Memory_Mean"],
    yerr=summary["Bloom_Memory_Std"],
    marker="o",
    capsize=5,
    label="Bloom Filter"
)

plt.errorbar(
    x,
    summary["Hash_Memory_Mean"],
    yerr=summary["Hash_Memory_Std"],
    marker="s",
    capsize=5,
    label="Hash Table"
)

plt.xscale("log")
plt.yscale("log")
plt.xlabel("Dataset Size (number of items)")
plt.ylabel("Memory Consumption (KB)")
plt.title("Memory Consumption: Bloom Filter vs Hash Table")

save_graph("17_trial_memory_comparison.png")


# ==========================================
# GRAPH 2: INSERTION TIME COMPARISON
# ==========================================

plt.figure(figsize=(9, 6))

plt.errorbar(
    x,
    summary["Bloom_Insertion_Mean"],
    yerr=summary["Bloom_Insertion_Std"],
    marker="o",
    capsize=5,
    label="Bloom Filter"
)

plt.errorbar(
    x,
    summary["Hash_Insertion_Mean"],
    yerr=summary["Hash_Insertion_Std"],
    marker="s",
    capsize=5,
    label="Hash Table"
)

plt.xscale("log")
plt.yscale("log")
plt.xlabel("Dataset Size (number of items)")
plt.ylabel("Insertion Time (seconds)")
plt.title("Insertion Time: Bloom Filter vs Hash Table")

save_graph("18_trial_insertion_comparison.png")


# ==========================================
# GRAPH 3: SUCCESSFUL LOOKUP COMPARISON
# ==========================================

plt.figure(figsize=(9, 6))

plt.errorbar(
    x,
    summary["Bloom_Present_Mean"],
    yerr=summary["Bloom_Present_Std"],
    marker="o",
    capsize=5,
    label="Bloom Filter"
)

plt.errorbar(
    x,
    summary["Hash_Present_Mean"],
    yerr=summary["Hash_Present_Std"],
    marker="s",
    capsize=5,
    label="Hash Table"
)

plt.xscale("log")
plt.xlabel("Dataset Size (number of items)")
plt.ylabel("Successful Lookup Time (microseconds)")
plt.title("Present Lookup: Bloom Filter vs Hash Table")

save_graph("19_trial_present_lookup.png")


# ==========================================
# GRAPH 4: UNSUCCESSFUL LOOKUP COMPARISON
# ==========================================

plt.figure(figsize=(9, 6))

plt.errorbar(
    x,
    summary["Bloom_Absent_Mean"],
    yerr=summary["Bloom_Absent_Std"],
    marker="o",
    capsize=5,
    label="Bloom Filter"
)

plt.errorbar(
    x,
    summary["Hash_Absent_Mean"],
    yerr=summary["Hash_Absent_Std"],
    marker="s",
    capsize=5,
    label="Hash Table"
)

plt.xscale("log")
plt.xlabel("Dataset Size (number of items)")
plt.ylabel("Unsuccessful Lookup Time (microseconds)")
plt.title("Absent Lookup: Bloom Filter vs Hash Table")

save_graph("20_trial_absent_lookup.png")


# ==========================================
# GRAPH 5: EXPERIMENTAL FPR COMPARISON
# ==========================================

plt.figure(figsize=(9, 6))

plt.errorbar(
    x,
    summary["Bloom_FPR_Mean"],
    yerr=summary["Bloom_FPR_Std"],
    marker="o",
    capsize=5,
    label="Experimental Bloom Filter FPR"
)

plt.plot(
    x,
    summary["Theoretical_FPR"],
    marker="s",
    linestyle="--",
    label="Theoretical Bloom Filter FPR"
)

plt.xscale("log")
plt.xlabel("Dataset Size (number of items)")
plt.ylabel("False Positive Rate (%)")
plt.title("Experimental vs Theoretical False Positive Rate")

save_graph("21_trial_fpr_comparison.png")


# ==========================================
# GRAPH 6: FALSE POSITIVE COUNT
# ==========================================

plt.figure(figsize=(9, 6))

plt.errorbar(
    x,
    summary["Bloom_FP_Mean"],
    yerr=summary["Bloom_FP_Std"],
    marker="o",
    capsize=5,
    label="Bloom Filter"
)

plt.plot(
    x,
    summary["Hash_FP_Mean"],
    marker="s",
    linestyle="--",
    label="Hash Table"
)

plt.xscale("log")
plt.xlabel("Dataset Size (number of items)")
plt.ylabel("Average False Positive Count")
plt.title("False Positives: Bloom Filter vs Hash Table")

save_graph("22_trial_false_positive_comparison.png")


# ==========================================
# GRAPH 7: MEMORY SAVINGS
# ==========================================

memory_savings = (
    (summary["Hash_Memory_Mean"] - summary["Bloom_Memory_Mean"])
    / summary["Hash_Memory_Mean"]
) * 100

plt.figure(figsize=(9, 6))

plt.plot(
    x,
    memory_savings,
    marker="o",
    linewidth=2,
    label="Bloom Filter Memory Savings"
)

plt.xscale("log")
plt.ylim(0, 100)
plt.xlabel("Dataset Size (number of items)")
plt.ylabel("Memory Reduction (%)")
plt.title("Memory Savings of Bloom Filter Compared to Hash Table")

save_graph("23_trial_memory_savings.png")


# ==========================================
# FINAL VALIDATION
# ==========================================

print("\nAll seven trial-based comparison graphs generated!")
print(f"Saved in: {GRAPH_DIR}")

print("\nNumber of trials per dataset size:")
print(df.groupby("Dataset_Size")["Trial"].count())

print("\nMemory savings:")
for size, saving in zip(x, memory_savings):
    print(f"{int(size):,} items: {saving:.2f}%")
