import csv
import gc
import random
import secrets
import statistics
import time
import tracemalloc
from src.bloom_filter import BloomFilter
from src.hash_table import HashTable

# Experimental configuration
DATASET_SIZES= [10000, 50000, 100000, 1000000]
TRIALS= 5
PRESENT_QUERIES= 1000
ABSENT_QUERIES = 10000
TARGET_FPR= 0.01
LOOKUP_ROUNDS= 5

def generate_emails(n, rng):
    """Generate a reproducible dataset using the supplied random generator."""
    return [
        f"user{i}_{rng.getrandbits(64)}@example.com"
        for i in range(n)
    ]

def measure_lookup(structure, queries):
    """Measure average lookup time in microseconds per query."""
    timings= []
    for _ in range(LOOKUP_ROUNDS):
        start= time.perf_counter()
        for item in queries:
            structure.contains(item)
        elapsed = time.perf_counter() - start
        timings.append(
            (elapsed / len(queries)) * 1_000_000
        )
    return statistics.mean(timings)

def measure_memory(structure_type, emails, expected_items):
    """
    Measure incremental memory allocated by the data structure.

    The input email strings are created before memory tracking.
    Therefore, this measures container storage and not the strings themselves.
    """

    gc.collect()
    tracemalloc.start()
    if structure_type== "bloom":
        structure= BloomFilter(
            expected_items,
            TARGET_FPR
        )
    else:
        structure= HashTable()
    for email in emails:
        structure.add(email)
    current_memory, _ = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    memory_kb = current_memory / 1024
    del structure
    gc.collect()
    return memory_kb


def run_trial(dataset_size, trial_number):
    """Run one independent comparison of both data structures."""
    seed = secrets.randbits(32)
    rng= random.Random(seed)
    print(
        f"\nDataset: {dataset_size:,} | "
        f"Trial: {trial_number}/{TRIALS}"
    )
    emails= generate_emails(dataset_size, rng)
    present_queries = rng.sample(
        emails,
        min(PRESENT_QUERIES, dataset_size)
    )
    absent_queries= [
        f"absent_{rng.getrandbits(64)}@example.com"
        for _ in range(ABSENT_QUERIES)
    ]
    # ---------------- BLOOM FILTER ----------------

    bloom= BloomFilter(dataset_size, TARGET_FPR)
    start= time.perf_counter()
    for email in emails:
        bloom.add(email)
    bloom_insertion= time.perf_counter() - start
    bloom_present_lookup= measure_lookup(
        bloom,
        present_queries
    )
    bloom_absent_lookup= measure_lookup(
        bloom,
        absent_queries
    )
    bloom_false_positives = sum(
        1 for item in absent_queries
        if bloom.contains(item)
    )
    bloom_false_negatives= sum(
        1 for item in present_queries
        if not bloom.contains(item)
    )
    bloom_fpr= (
        bloom_false_positives / len(absent_queries)
    ) * 100
    theoretical_fpr= (
        1 - (1 - 1 / bloom.size) **
        (bloom.num_hashes * dataset_size)
    ) ** bloom.num_hashes * 100
    del bloom
    gc.collect()

    # ---------------- HASH TABLE ----------------

    hash_table = HashTable()
    start= time.perf_counter()
    for email in emails:
        hash_table.add(email)
    hash_insertion= time.perf_counter() - start
    hash_present_lookup = measure_lookup(
        hash_table,
        present_queries
    )
    hash_absent_lookup = measure_lookup(
        hash_table,
        absent_queries
    )
    hash_false_positives= sum(
        1 for item in absent_queries
        if hash_table.contains(item)
    )
    hash_false_negatives= sum(
        1 for item in present_queries
        if not hash_table.contains(item)
    )
    del hash_table
    gc.collect()
    # ---------------- MEMORY MEASUREMENT ----------------

    bloom_memory = measure_memory(
        "bloom",
        emails,
        dataset_size
    )
    hash_memory= measure_memory(
        "hash",
        emails,
        dataset_size
    )
    print("Trial completed.")
    return {
        "Dataset_Size": dataset_size,
        "Trial": trial_number,
        "Random_Seed": seed,
        "Bloom_Memory_KB": bloom_memory,
        "Hash_Memory_KB": hash_memory,
        "Bloom_Insertion_Seconds": bloom_insertion,
        "Hash_Insertion_Seconds": hash_insertion,
        "Bloom_Present_Lookup_Microseconds": bloom_present_lookup,
        "Hash_Present_Lookup_Microseconds": hash_present_lookup,
        "Bloom_Absent_Lookup_Microseconds": bloom_absent_lookup,
        "Hash_Absent_Lookup_Microseconds": hash_absent_lookup,
        "Bloom_False_Positives": bloom_false_positives,
        "Hash_False_Positives": hash_false_positives,
        "Bloom_False_Negatives": bloom_false_negatives,
        "Hash_False_Negatives": hash_false_negatives,
        "Experimental_FPR_Percent": bloom_fpr,
        "Theoretical_FPR_Percent": theoretical_fpr
    }

def calculate_summary(rows):
    """Calculate mean and sample standard deviation for each dataset size."""
    metrics= [
        key for key in rows[0]
        if key not in ["Dataset_Size", "Trial", "Random_Seed"]
    ]
    summary_rows= []
    for dataset_size in DATASET_SIZES:
        group= [
            row for row in rows
            if row["Dataset_Size"] == dataset_size
        ]
        result= {"Dataset_Size": dataset_size}
        for metric in metrics:
            values= [row[metric] for row in group]
            result[f"{metric}_Mean"] = statistics.mean(values)
            result[f"{metric}_StdDev"] = (
                statistics.stdev(values)
                if len(values) > 1 else 0
            )
        summary_rows.append(result)
    return summary_rows

def main():
    trial_results= []
    print("Starting Bloom Filter vs Hash Table benchmark")
    print(f"Dataset sizes: {DATASET_SIZES}")
    print(f"Independent trials per size: {TRIALS}")
    for dataset_size in DATASET_SIZES:
        for trial_number in range(1, TRIALS + 1):
            result= run_trial(
                dataset_size,
                trial_number
            )
            trial_results.append(result)

    # Save individual trial results
    with open(
        "experiments/trial_results.csv",
        "w",
        newline=""
    ) as file:
        writer= csv.DictWriter(
            file,
            fieldnames=trial_results[0].keys()
        )
        writer.writeheader()
        writer.writerows(trial_results)

    # Calculate and save summary results
    summary_results= calculate_summary(trial_results)
    with open(
        "experiments/summary_results.csv",
        "w",
        newline=""
    ) as file:
        writer= csv.DictWriter(
            file,
            fieldnames=summary_results[0].keys()
        )
        writer.writeheader()
        writer.writerows(summary_results)
    print("\nAll experiments completed successfully!")
    print("Total independent trials:", len(trial_results))
    print("Created experiments/trial_results.csv")
    print("Created experiments/summary_results.csv")

if __name__ == "__main__":
    main()
