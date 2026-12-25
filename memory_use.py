
import csv
import gc
import math
import random
import secrets
import statistics
import time
import tracemalloc
from src.bloom_filter import BloomFilter

# ------------------------------------------
# EXPERIMENTAL CONFIGURATION
# ------------------------------------------

DATASET_SIZE= 100000
TRIALS = 5
TARGET_RATES= [0.01, 0.005, 0.001, 0.0001]
ABSENT_QUERIES= 200000
PRESENT_QUERIES = 1000

# ------------------------------------------
# DATA GENERATION
# ------------------------------------------

def generate_emails(n, rng):
    return [
        f"user{i}_{rng.getrandbits(64)}@example.com"
        for i in range(n)
    ]
def generate_absent_emails(n, rng):
    return [
        f"absent_{rng.getrandbits(64)}@example.com"
        for _ in range(n)
    ]


# ------------------------------------------
# RUN ONE EXPERIMENT
# ------------------------------------------

def run_experiment(emails, absent_queries,
                   present_queries, target_fpr,
                   trial_number, seed):
    gc.collect()
    # Start memory tracking
    tracemalloc.start()
    bloom= BloomFilter(
        DATASET_SIZE,
        false_positive_rate=target_fpr
    )
    # Measure insertion time
    start= time.perf_counter()
    for email in emails:
        bloom.add(email)
    insertion_time= time.perf_counter() - start
    # Measure memory
    current_memory, _ = tracemalloc.get_traced_memory()
    memory_kb = current_memory / 1024
    tracemalloc.stop()
    # Check present items
    false_negatives = sum(
        1 for item in present_queries
        if not bloom.contains(item)
    )
    # Check absent items
    start = time.perf_counter()
    false_positives= sum(
        1 for item in absent_queries
        if bloom.contains(item)
    )
    lookup_time= time.perf_counter() - start
    # Calculate experimental FPR
    experimental_fpr = (
        false_positives / len(absent_queries)
    ) * 100
    # Calculate theoretical FPR
    m = bloom.size
    k = bloom.num_hashes
    n = len(emails)
    theoretical_fpr = (
        (1 - math.exp(-(k * n) / m)) ** k
    ) * 100
    result = {
        "Trial": trial_number,
        "Random_Seed": seed,
        "Dataset_Size": DATASET_SIZE,
        "Target_FPR_Percent": target_fpr * 100,
        "Bit_Array_Size": m,
        "Hash_Functions": k,
        "Memory_KB": memory_kb,
        "Insertion_Seconds": insertion_time,
        "False_Positives": false_positives,
        "False_Negatives": false_negatives,
        "Experimental_FPR_Percent": experimental_fpr,
        "Theoretical_FPR_Percent": theoretical_fpr,
        "Absent_Lookup_Microseconds": (
            lookup_time / len(absent_queries)
        ) * 1_000_000
    }
    del bloom
    gc.collect()
    return result


# ------------------------------------------
# SUMMARY CALCULATIONS
# ------------------------------------------

def calculate_summary(results):
    summary = []
    metrics= [
        "Memory_KB",
        "Insertion_Seconds",
        "False_Positives",
        "False_Negatives",
        "Experimental_FPR_Percent",
        "Theoretical_FPR_Percent",
        "Absent_Lookup_Microseconds",
        "Bit_Array_Size",
        "Hash_Functions"
    ]
    for target in TARGET_RATES:
        group = [
            row for row in results
            if row["Target_FPR_Percent"] == target * 100
        ]
        row = {
            "Target_FPR_Percent": target * 100,
            "Dataset_Size": DATASET_SIZE
        }
        for metric in metrics:
            values = [item[metric] for item in group]
            row[metric + "_Mean"] = statistics.mean(values)
            row[metric + "_StdDev"] = (
                statistics.stdev(values)
                if len(values) > 1 else 0
            )
        summary.append(row)
    return summary


# ------------------------------------------
# MAIN PROGRAM
# ------------------------------------------

def main():
    all_results= []
    print("=" * 55)
    print("BLOOM FILTER FALSE-POSITIVE RATE EXPERIMENT")
    print("=" * 55)
    print("Dataset size:", DATASET_SIZE)
    print("Independent trials:", TRIALS)
    print("Target FPR levels:", TARGET_RATES)
    for trial in range(1, TRIALS + 1):
        seed= secrets.randbits(32)
        rng = random.Random(seed)
        print(f"\nPreparing trial {trial}/{TRIALS}")
        # Generate one dataset for this trial.
        # Reuse it across all four configurations.
        emails= generate_emails(DATASET_SIZE, rng)
        present_queries= rng.sample(
            emails,
            PRESENT_QUERIES
        )
        absent_queries =generate_absent_emails(
            ABSENT_QUERIES,
            rng
        )
        for target in TARGET_RATES:
            print(
                f"Trial {trial}: Testing "
                f"target FPR {target * 100}%"
            )
            result= run_experiment(
                emails,
                absent_queries,
                present_queries,
                target,
                trial,
                seed
            )
            all_results.append(result)
            print(
                "Actual FPR:",
                round(
                    result["Experimental_FPR_Percent"],
                    5
                ),
                "%"
            )
            print(
                "Memory:",
                round(result["Memory_KB"], 2),
                "KB"
            )
        del emails
        del present_queries
        del absent_queries
        gc.collect()

    # Save individual trial results
    with open(
        "experiments/fpr_trial_results.csv",
        "w",
        newline=""
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=all_results[0].keys()
        )
        writer.writeheader()
        writer.writerows(all_results)

    # Calculate summary
    summary = calculate_summary(all_results)
    with open(
        "experiments/fpr_summary_results.csv",
        "w",
        newline=""
    ) as file:
        writer= csv.DictWriter(
            file,
            fieldnames=summary[0].keys()
        )
        writer.writeheader()
        writer.writerows(summary)
    print("\n" + "=" * 55)
    print("EXPERIMENT COMPLETED SUCCESSFULLY!")
    print("=" * 55)
    print("Total experiment runs:", len(all_results))
    print("Created:")
    print("experiments/fpr_trial_results.csv")
    print("experiments/fpr_summary_results.csv")
if __name__== "__main__":
    main()
