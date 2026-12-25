
import csv
import gc
import math
import random
import secrets
import statistics
import time
import tracemalloc
from src.bloom_filter import BloomFilter
from src.hash_table import HashTable


DATASET_SIZES = [10000, 50000, 100000, 1000000]

ABSENT_QUERIES= 5000
PRESENT_QUERIES= 1000
TRIALS= 3

TARGET_FPR= 0.01
TIMING_REPEATS= 5


def generate_emails(n, rng):

    emails = []
    for i in range(n):
        token= rng.getrandbits(64)
        emails.append(
            f"user{i}_{token}@example.com"
        )
    return emails

def measure_lookup(structure, queries):
    timings = []
    for _ in range(TIMING_REPEATS):
        start =time.perf_counter()
        for email in queries:
            structure.contains(email)
        elapsed = time.perf_counter() - start
        timings.append(
            elapsed / len(queries) * 1_000_000
        )
    return statistics.mean(timings)


def measure_memory(structure_type, emails, n):
    gc.collect()
    tracemalloc.start()
    if structure_type== "Bloom":
        structure = BloomFilter(
            expected_items=n,
            false_positive_rate=TARGET_FPR
        )
    else:
        structure= HashTable()
    for email in emails:
        structure.add(email)
    current, peak= tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return current / 1024

def run_trial(n, trial_number):
    seed= secrets.randbits(32)
    rng = random.Random(seed)
    emails= generate_emails(n, rng)
    present_queries= rng.sample(
        emails,
        min(PRESENT_QUERIES, n)
    )
    absent_queries = [
        f"unknown_{rng.getrandbits(64)}@otherdomain.com"
        for _ in range(ABSENT_QUERIES)
    ]
    print(f"\nDataset: {n} | Trial: {trial_number}")
    print(f"Random seed: {seed}")

    bloom = BloomFilter(
        expected_items=n,
        false_positive_rate=TARGET_FPR
    )
    start= time.perf_counter()
    for email in emails:
        bloom.add(email)

    bloom_insert= time.perf_counter() - start
    bloom_present = measure_lookup(
        bloom, present_queries
    )
    bloom_absent= measure_lookup(
        bloom, absent_queries
    )
    bloom_false_positives= sum(
        bloom.contains(email)
        for email in absent_queries
    )
    bloom_false_negatives = sum(
        not bloom.contains(email)
        for email in present_queries
    )
    bloom_fpr= (
        bloom_false_positives / len(absent_queries)
    ) * 100
    theoretical_fpr = (
        1 - math.exp(
            -bloom.num_hashes * n / bloom.size
        )
    ) ** bloom.num_hashes * 100
    bloom_memory = measure_memory(
        "Bloom", emails, n
    )

    hash_table = HashTable()
    start= time.perf_counter()
    for email in emails:
        hash_table.add(email)
    hash_insert= time.perf_counter() - start
    hash_present = measure_lookup(
        hash_table, present_queries
    )
    hash_absent= measure_lookup(
        hash_table, absent_queries
    )
    hash_false_positives= sum(
        hash_table.contains(email)
        for email in absent_queries
    )
    hash_false_negatives= sum(
        not hash_table.contains(email)
        for email in present_queries
    )
    hash_memory= measure_memory(
        "Hash", emails, n
    )
    print(
        "Bloom FPR:",
        round(bloom_fpr, 4), "%"
    )
    print(
        "Hash false positives:",
        hash_false_positives
    )
    print("Trial completed.")
    return {
        "Dataset_Size": n,
        "Trial": trial_number,
        "Random_Seed": seed,
        "Bloom_Bits": bloom.size,
        "Bloom_Hash_Functions": bloom.num_hashes,
        "Bloom_Memory_KB": bloom_memory,
        "Hash_Memory_KB": hash_memory,
        "Bloom_Insertion_Seconds": bloom_insert,
        "Hash_Insertion_Seconds": hash_insert,
        "Bloom_Present_Lookup_Microseconds": bloom_present,
        "Hash_Present_Lookup_Microseconds": hash_present,
        "Bloom_Absent_Lookup_Microseconds": bloom_absent,
        "Hash_Absent_Lookup_Microseconds": hash_absent,
        "Bloom_False_Positives": bloom_false_positives,
        "Hash_False_Positives": hash_false_positives,
        "Bloom_False_Negatives": bloom_false_negatives,
        "Hash_False_Negatives": hash_false_negatives,
        "Experimental_FPR_Percent": bloom_fpr,
        "Theoretical_FPR_Percent": theoretical_fpr
    }


def main():
    all_results= []
    for n in DATASET_SIZES:
        for trial in range(1, TRIALS + 1):
            result = run_trial(n, trial)
            all_results.append(result)

    with open(
        "experiments/trial_results.csv",
        "w",
        newline=""
    ) as file:
        writer= csv.DictWriter(
            file,
            fieldnames=all_results[0].keys()
        )
        writer.writeheader()
        writer.writerows(all_results)

    metric_columns = [
        "Bloom_Memory_KB",
        "Hash_Memory_KB",
        "Bloom_Insertion_Seconds",
        "Hash_Insertion_Seconds",
        "Bloom_Present_Lookup_Microseconds",
        "Hash_Present_Lookup_Microseconds",
        "Bloom_Absent_Lookup_Microseconds",
        "Hash_Absent_Lookup_Microseconds",
        "Experimental_FPR_Percent",
        "Theoretical_FPR_Percent"
    ]

    summary= []

    for n in DATASET_SIZES:
        rows= [
            row for row in all_results
            if row["Dataset_Size"] == n
        ]
        average_row = {
            "Dataset_Size": n
        }
        for metric in metric_columns:
            values= [row[metric] for row in rows]
            average_row[metric + "_Mean"] = (
                statistics.mean(values)
            )
            average_row[metric + "_StdDev"] = (
                statistics.stdev(values)
            )
        summary.append(average_row)
    with open(
        "experiments/summary_results.csv",
        "w",
        newline=""
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=summary[0].keys()
        )
        writer.writeheader()
        writer.writerows(summary)
    print("\n===================================")
    print("ALL EXPERIMENTS COMPLETED")
    print("===================================")
    print("Individual trials:")
    print("experiments/trial_results.csv")
    print("\nAverage results:")
    print("experiments/summary_results.csv")

if __name__ == "__main__":
    main()
