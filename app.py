
from pathlib import Path
import html
import re

import pandas as pd
import streamlit as st

# -----------------------------
# Page setup
# -----------------------------
st.set_page_config(
    page_title="Bloom Filter vs Hash Table",
    page_icon="📊",
    layout="wide"
)

BASE_DIR = Path(__file__).resolve().parent
EXP_DIR = BASE_DIR / "experiments"


def load_csv(filename):
    path = EXP_DIR / filename
    if not path.exists():
        st.error(f"File not found: {path}")
        st.stop()

    df = pd.read_csv(path, encoding="utf-8-sig")
    df.columns = [
        re.sub(r"[^a-z0-9]+", "_",
               html.unescape(str(c)).replace("*", "").strip().lower()).strip("_")
        for c in df.columns
    ]
    return df


def find_column(df, *names):
    """Find a column using possible names."""
    for name in names:
        key = name.lower().replace(" ", "_")
        if key in df.columns:
            return key
    return None


def show_metric(df, row, label, *columns, suffix=""):
    col = find_column(df, *columns)
    if col:
        value = row[col]
        if pd.notna(value):
            st.metric(label, f"{value:,.3f}{suffix}")


# -----------------------------
# Load experiment results
# -----------------------------
comparison = load_csv("summary_results.csv")
fpr = load_csv("fpr_summary_results.csv")

st.title("Bloom Filter vs Hash Table")
st.caption("A comparative study of memory-efficient membership testing")

st.markdown("""
This dashboard presents the results of two experiments:
- **Experiment 1:** Bloom Filter and Hash Table performance across different dataset sizes.
- **Experiment 2:** The effect of changing the Bloom Filter's target false-positive rate.
""")

# -----------------------------
# Experiment 1
# -----------------------------
st.header("Experiment 1 — Data Structure Comparison")

size_col = find_column(comparison, "dataset_size")
if size_col is None:
    st.error("Could not find the dataset-size column in summary_results.csv.")
    st.stop()

comparison[size_col] = pd.to_numeric(comparison[size_col], errors="coerce")
comparison = comparison.dropna(subset=[size_col]).sort_values(size_col)

sizes = comparison[size_col].tolist()
selected_size = st.selectbox(
    "Select dataset size",
    sizes,
    format_func=lambda x: f"{x:,.0f} items"
)

row = comparison[comparison[size_col] == selected_size].iloc[0]

st.subheader(f"Results for {selected_size:,.0f} items")

c1, c2, c3, c4 = st.columns(4)

with c1:
    show_metric(comparison, row, "Bloom Filter memory",
                "bloom_memory_kb_mean", suffix=" KB")
with c2:
    show_metric(comparison, row, "Hash Table memory",
                "hash_memory_kb_mean", suffix=" KB")
with c3:
    show_metric(comparison, row, "Bloom Filter insertion",
                "bloom_insertion_seconds_mean", suffix=" s")
with c4:
    show_metric(comparison, row, "Hash Table insertion",
                "hash_insertion_seconds_mean", suffix=" s")

c1, c2, c3, c4 = st.columns(4)

with c1:
    show_metric(comparison, row, "Bloom present lookup",
                "bloom_present_lookup_microseconds_mean", suffix=" µs")
with c2:
    show_metric(comparison, row, "Hash present lookup",
                "hash_present_lookup_microseconds_mean", suffix=" µs")
with c3:
    show_metric(comparison, row, "Bloom absent lookup",
                "bloom_absent_lookup_microseconds_mean", suffix=" µs")
with c4:
    show_metric(comparison, row, "Hash absent lookup",
                "hash_absent_lookup_microseconds_mean", suffix=" µs")

st.subheader("Performance across dataset sizes")

def comparison_chart(title, bloom_col, hash_col, y_label):
    if bloom_col in comparison.columns and hash_col in comparison.columns:
        chart_df = comparison.set_index(size_col)[[bloom_col, hash_col]].copy()
        chart_df.columns = ["Bloom Filter", "Hash Table"]
        st.markdown(f"**{title}**")
        st.line_chart(chart_df, x_label="Dataset size", y_label=y_label)


comparison_chart(
    "Memory usage",
    "bloom_memory_kb_mean",
    "hash_memory_kb_mean",
    "Memory (KB)"
)

comparison_chart(
    "Insertion time",
    "bloom_insertion_seconds_mean",
    "hash_insertion_seconds_mean",
    "Time (seconds)"
)

comparison_chart(
    "Present-item lookup time",
    "bloom_present_lookup_microseconds_mean",
    "hash_present_lookup_microseconds_mean",
    "Time (microseconds)"
)

comparison_chart(
    "Absent-item lookup time",
    "bloom_absent_lookup_microseconds_mean",
    "hash_absent_lookup_microseconds_mean",
    "Time (microseconds)"
)

st.markdown("**False-positive rate**")
fpr_col = find_column(comparison, "experimental_fpr_percent_mean")
if fpr_col:
    st.line_chart(
        comparison.set_index(size_col)[[fpr_col]],
        y_label="False-positive rate (%)"
    )

with st.expander("View complete Experiment 1 results"):
    st.dataframe(comparison, use_container_width=True)


# -----------------------------
# Experiment 2
# -----------------------------
st.divider()
st.header("Experiment 2 — False-Positive Rate Analysis")

target_col = find_column(
    fpr,
    "target_fpr_percent",
    "target_fpr",
    "target_rate_percent",
    "target_false_positive_rate"
)

if target_col is None:
    st.warning(
        "The target FPR column could not be identified. "
        "You can still view the full Experiment 2 table below."
    )
else:
    fpr[target_col] = pd.to_numeric(fpr[target_col], errors="coerce")
    fpr = fpr.dropna(subset=[target_col]).sort_values(target_col)

    selected_target = st.selectbox(
        "Select target false-positive rate",
        fpr[target_col].tolist(),
        format_func=lambda x: f"{x:g}%"
    )

    fpr_row = fpr[fpr[target_col] == selected_target].iloc[0]

    st.subheader(f"Target FPR: {selected_target:g}%")

    c1, c2, c3, c4 = st.columns(4)

    with c1:
        show_metric(fpr, fpr_row, "Memory",
                    "memory_kb_mean", "bloom_memory_kb_mean", suffix=" KB")
    with c2:
        show_metric(fpr, fpr_row, "Insertion time",
                    "insertion_seconds_mean",
                    "bloom_insertion_seconds_mean", suffix=" s")
    with c3:
        show_metric(fpr, fpr_row, "Experimental FPR",
                    "experimental_fpr_percent_mean", suffix="%")
    with c4:
        show_metric(fpr, fpr_row, "Theoretical FPR",
                    "theoretical_fpr_percent_mean", suffix="%")

    st.subheader("Effect of target FPR on memory")

    memory_col = find_column(
        fpr, "memory_kb_mean", "bloom_memory_kb_mean"
    )
    if memory_col:
        st.line_chart(
            fpr.set_index(target_col)[[memory_col]],
            y_label="Memory (KB)"
        )

    st.subheader("Experimental vs theoretical FPR")

    actual_col = find_column(fpr, "experimental_fpr_percent_mean")
    theoretical_col = find_column(fpr, "theoretical_fpr_percent_mean")

    if actual_col and theoretical_col:
        chart = fpr.set_index(target_col)[
            [actual_col, theoretical_col]
        ].copy()
        chart.columns = ["Experimental FPR", "Theoretical FPR"]
        st.line_chart(chart, y_label="False-positive rate (%)")

    with st.expander("View complete Experiment 2 results"):
        st.dataframe(fpr, use_container_width=True)


# -----------------------------
# Notes and limitations
# -----------------------------
st.divider()
st.subheader("How to interpret the results")

st.markdown("""
- A Bloom Filter saves memory by storing a compact bit array.
- A Bloom Filter can report false positives, but should not report false negatives
  for items that were inserted and queried consistently.
- A Hash Table provides exact membership results, but generally uses more memory.
- The implementation uses Python's built-in `set` for the Hash Table. This is
  highly optimized, so timing results compare these implementations, not only
  the underlying theoretical algorithms.
- Memory measurements represent incremental data-structure allocations;
  the pre-created input strings are not included.
""")

st.caption("Results are loaded from the experiment CSV files in the experiments folder.")
