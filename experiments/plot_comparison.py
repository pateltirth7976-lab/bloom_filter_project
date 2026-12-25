
import pandas as pd
import matplotlib.pyplot as plt
import html
from pathlib import Path

# ==========================================
# 1. FILE PATHS
# ==========================================

BASE_DIR = Path(__file__).resolve().parent
CSV_FILE = BASE_DIR / "summary_results.csv"
GRAPH_DIR = BASE_DIR.parent / "graphs"

GRAPH_DIR.mkdir(exist_ok=True)

# ==========================================
# 2. LOAD AND CLEAN DATA
# ==========================================

df = pd.read_csv(CSV_FILE, dtype=str)

# Clean column names, including accidental HTML entities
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

df = df.sort_values("Dataset_Size")

x = df["Dataset_Size"]

# Common plotting function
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
    df["Bloom_Memory_KB_Mean"],
    yerr=df["Bloom_Memory_KB_StdDev"],
    marker="o",
    capsize=5,
    label="Bloom Filter"
)

plt.errorbar(
    x,
    df["Hash_Memory_KB_Mean"],
    yerr=df["Hash_Memory_KB_StdDev"],
    marker="s",
    capsize=5,
    label="Hash Table"
)

plt.xlabel("Dataset Size (number of items)")
plt.ylabel("Memory Consumption (KB)")
plt.title("Memory Consumption: Bloom Filter vs Hash Table")
plt.xscale("log")
plt.yscale("log")

save_graph("10_memory_comparison.png")


# ==========================================
# GRAPH 2: INSERTION TIME COMPARISON
# ==========================================

plt.figure(figsize=(9, 6))

plt.errorbar(
    x,
    df["Bloom_Insertion_Seconds_Mean"],
    yerr=df["Bloom_Insertion_Seconds_StdDev"],
    marker="o",
    capsize=5,
    label="Bloom Filter"
)

plt.errorbar(
    x,
    df["Hash_Insertion_Seconds_Mean"],
    yerr=df["Hash_Insertion_Seconds_StdDev"],
    marker="s",
    capsize=5,
    label="Hash Table"
)

plt.xlabel("Dataset Size (number of items)")
plt.ylabel("Insertion Time (seconds)")
plt.title("Insertion Time: Bloom Filter vs Hash Table")
plt.xscale("log")
plt.yscale("log")

save_graph("11_insertion_comparison.png")


# ==========================================
# GRAPH 3: PRESENT LOOKUP TIME
# ==========================================

plt.figure(figsize=(9, 6))

plt.errorbar(
    x,
    df["Bloom_Present_Lookup_Microseconds_Mean"],
    yerr=df["Bloom_Present_Lookup_Microseconds_StdDev"],
    marker="o",
    capsize=5,
    label="Bloom Filter"
)

plt.errorbar(
    x,
    df["Hash_Present_Lookup_Microseconds_Mean"],
    yerr=df["Hash_Present_Lookup_Microseconds_StdDev"],
    marker="s",
    capsize=5,
    label="Hash Table"
)

plt.xlabel("Dataset Size (number of items)")
plt.ylabel("Present Lookup Time (microseconds)")
plt.title("Successful Lookup Time: Bloom Filter vs Hash Table")
plt.xscale("log")

save_graph("12_present_lookup_comparison.png")


# ==========================================
# GRAPH 4: ABSENT LOOKUP TIME
# ==========================================

plt.figure(figsize=(9, 6))

plt.errorbar(
    x,
    df["Bloom_Absent_Lookup_Microseconds_Mean"],
    yerr=df["Bloom_Absent_Lookup_Microseconds_StdDev"],
    marker="o",
    capsize=5,
    label="Bloom Filter"
)

plt.errorbar(
    x,
    df["Hash_Absent_Lookup_Microseconds_Mean"],
    yerr=df["Hash_Absent_Lookup_Microseconds_StdDev"],
    marker="s",
    capsize=5,
    label="Hash Table"
)

plt.xlabel("Dataset Size (number of items)")
plt.ylabel("Absent Lookup Time (microseconds)")
plt.title("Unsuccessful Lookup Time: Bloom Filter vs Hash Table")
plt.xscale("log")

save_graph("13_absent_lookup_comparison.png")


# ==========================================
# GRAPH 5: FALSE POSITIVE RATE
# ==========================================

plt.figure(figsize=(9, 6))

plt.errorbar(
    x,
    df["Experimental_FPR_Percent_Mean"],
    yerr=df["Experimental_FPR_Percent_StdDev"],
    marker="o",
    capsize=5,
    label="Bloom Filter Experimental FPR"
)

plt.plot(
    x,
    df["Theoretical_FPR_Percent_Mean"],
    marker="s",
    linestyle="--",
    label="Bloom Filter Theoretical FPR"
)

plt.xlabel("Dataset Size (number of items)")
plt.ylabel("False Positive Rate (%)")
plt.title("Experimental vs Theoretical Bloom Filter FPR")
plt.xscale("log")

save_graph("14_false_positive_rate.png")


# ==========================================
# GRAPH 6: FALSE POSITIVE COUNTS
# ==========================================

plt.figure(figsize=(9, 6))

plt.errorbar(
    x,
    df["Bloom_False_Positives_Mean"],
    yerr=df["Bloom_False_Positives_StdDev"],
    marker="o",
    capsize=5,
    label="Bloom Filter"
)

plt.plot(
    x,
    df["Hash_False_Positives_Mean"],
    marker="s",
    linestyle="--",
    label="Hash Table"
)

plt.xlabel("Dataset Size (number of items)")
plt.ylabel("Average Number of False Positives")
plt.title("False Positive Count: Bloom Filter vs Hash Table")
plt.xscale("log")

save_graph("15_false_positive_count.png")


# ==========================================
# GRAPH 7: MEMORY EFFICIENCY
# ==========================================

plt.figure(figsize=(9, 6))

bloom_memory = df["Bloom_Memory_KB_Mean"]
hash_memory = df["Hash_Memory_KB_Mean"]

memory_reduction = (
    (hash_memory - bloom_memory) / hash_memory
) * 100

plt.plot(
    x,
    memory_reduction,
    marker="o",
    linewidth=2,
    label="Bloom Filter Memory Reduction"
)

plt.xlabel("Dataset Size (number of items)")
plt.ylabel("Memory Reduction (%)")
plt.title("Bloom Filter Memory Savings Compared to Hash Table")
plt.xscale("log")
plt.ylim(0, 100)

save_graph("16_memory_savings_percentage.png")


# ==========================================
# FINAL MESSAGE
# ==========================================

print("\nAll seven comparison graphs generated successfully!")
print(f"Graphs saved in: {GRAPH_DIR}")

print("\nMemory reduction by dataset size:")
for size, reduction in zip(x, memory_reduction):
    print(f"{int(size):,} items: {reduction:.2f}%")
