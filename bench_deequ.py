import os
os.environ["SPARK_VERSION"] = "3.5"

import json
import time
import statistics
import psutil
import pandas as pd
import numpy as np

from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql.types import *
import pydeequ
from pydeequ.analyzers import (
    AnalysisRunner, Size, Completeness, Mean, Minimum, Maximum
)
from pydeequ.checks import Check, CheckLevel
from pydeequ.verification import VerificationSuite, VerificationResult

RUNS = 5
DATA_DIR = "data"

def load_ground_truth():
    with open(f"{DATA_DIR}/ground_truth.json") as f:
        return json.load(f)

def get_spark():
    return (SparkSession.builder
        .master("local[*]")
        .appName("DeequBenchmark")
        .config("spark.jars.packages", pydeequ.deequ_maven_coord)
        .config("spark.jars.excludes", pydeequ.f2j_maven_coord)
        .config("spark.driver.memory", "4g")
        .config("spark.sql.shuffle.partitions", "8")
        .config("spark.ui.showConsoleProgress", "false")
        .config("spark.driver.extraJavaOptions", "-Dlog4j.logLevel=ERROR")
        .getOrCreate())

def run_once(spark, gt):
    start = time.perf_counter()

    # Load parquet into Spark
    src_spark = spark.read.parquet(f"{DATA_DIR}/source.parquet")
    tgt_spark = spark.read.parquet(f"{DATA_DIR}/target.parquet")

    # Normalize source amounts (same logic as other benchmarks)
    src_normalized = src_spark.withColumn(
        "base_amount",
        F.round(
            F.when(F.col("currency") == "USD", F.col("amount"))
             .when(F.col("currency") == "EUR", F.col("amount") * 1.08)
             .when(F.col("currency") == "GBP", F.col("amount") * 1.27)
             .when(F.col("currency") == "INR", F.col("amount") * 0.012)
             .otherwise(F.col("amount")), 2
        )
    ).withColumn("base_currency", F.lit("USD"))

    # --- Deequ verification on target ---
    check = (Check(spark, CheckLevel.Warning, "reconciliation_check")
        .isComplete("transaction_id")
        .isNonNegative("base_amount")
        .isContainedIn("base_currency", ["USD"])
        .isContainedIn("transaction_type", ["CREDIT", "DEBIT", "TRANSFER"])
        .isContainedIn("status", ["ACTIVE"]))

    verification_result = (VerificationSuite(spark)
        .onData(tgt_spark)
        .addCheck(check)
        .run())

    result_df = VerificationResult.checkResultsAsDataFrame(spark, verification_result)
    ge_passed = all(
        row["constraint_status"] == "Success"
        for row in result_df.collect()
    )

    # --- Cross-dataset reconciliation via Spark join ---
    src_sel = src_normalized.select(
        "transaction_id", "base_amount", "base_currency",
        "transaction_type", "transaction_date", "status"
    )
    tgt_sel = tgt_spark.select(
        "transaction_id", "base_amount", "base_currency",
        "transaction_type", "transaction_date", "status"
    )

    joined = src_sel.alias("s").join(
        tgt_sel.alias("t"),
        on="transaction_id",
        how="full_outer"
    )

    discrepancies = []

    # GHOST: in target only
    ghost_rows = joined.filter(F.col("s.transaction_id").isNull()) \
                       .select(F.col("t.transaction_id")).collect()
    for row in ghost_rows:
        discrepancies.append((row[0], "GHOST"))

    # ORPHANED: in source only
    orphaned_rows = joined.filter(F.col("t.transaction_id").isNull()) \
                          .select(F.col("s.transaction_id")).collect()
    for row in orphaned_rows:
        discrepancies.append((row[0], "ORPHANED"))

    # MUTATED: in both but values differ
    EPSILON = 0.01
    mutated_rows = joined.filter(
        F.col("s.transaction_id").isNotNull() &
        F.col("t.transaction_id").isNotNull() &
        (F.abs(F.col("s.base_amount") - F.col("t.base_amount")) > EPSILON)
    ).select(F.col("s.transaction_id")).collect()
    for row in mutated_rows:
        discrepancies.append((row[0], "MUTATED"))

    elapsed = time.perf_counter() - start
    return elapsed, discrepancies, ge_passed

def evaluate_precision_recall(detected, ground_truth):
    gt_mutated  = set(ground_truth["mutated_ids"])
    gt_orphaned = set(ground_truth["orphaned_ids"])
    ghost_start = ground_truth["ghost_id_start"]
    gt_ghost    = set(range(ghost_start, ghost_start + ground_truth["injected_ghost"]))

    detected_mutated  = set(r[0] for r in detected if r[1] == "MUTATED")
    detected_orphaned = set(r[0] for r in detected if r[1] == "ORPHANED")
    detected_ghost    = set(r[0] for r in detected if r[1] == "GHOST")

    def prf(detected_set, actual_set):
        tp = len(detected_set & actual_set)
        fp = len(detected_set - actual_set)
        fn = len(actual_set - detected_set)
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        recall    = tp / (tp + fn) if (tp + fn) > 0 else 0
        return precision, recall, tp, fp, fn

    return {
        "mutated":  dict(zip(["precision","recall","tp","fp","fn"], prf(detected_mutated,  gt_mutated))),
        "orphaned": dict(zip(["precision","recall","tp","fp","fn"], prf(detected_orphaned, gt_orphaned))),
        "ghost":    dict(zip(["precision","recall","tp","fp","fn"], prf(detected_ghost,    gt_ghost))),
    }

def main():
    print("="*55)
    print("BENCHMARK: PyDeequ + PySpark")
    print("="*55)
    print("Initializing Spark (first run takes ~30s)...")

    spark = get_spark()
    spark.sparkContext.setLogLevel("ERROR")

    gt    = load_ground_truth()
    times = []
    last_results = None
    ge_passed    = None

    for run in range(1, RUNS + 1):
        process    = psutil.Process(os.getpid())
        mem_before = process.memory_info().rss / (1024**2)

        elapsed, results, passed = run_once(spark, gt)
        last_results = results
        ge_passed    = passed

        mem_after = process.memory_info().rss / (1024**2)
        mem_delta = mem_after - mem_before
        times.append(elapsed)

        print(f"  Run {run}: {elapsed:.3f}s | Discrepancies: {len(results):,} | Deequ suite: {passed} | Mem delta: {mem_delta:.1f} MB")

    mean_time = statistics.mean(times)
    std_time  = statistics.stdev(times)

    print(f"\n--- Timing ({RUNS} runs) ---")
    print(f"  Mean: {mean_time:.3f}s  |  Std: {std_time:.3f}s")

    print(f"\n--- Detection Accuracy vs Ground Truth ---")
    metrics = evaluate_precision_recall(last_results, gt)
    for dtype, m in metrics.items():
        print(f"  {dtype.upper():10s} | Precision: {m['precision']:.4f} | Recall: {m['recall']:.4f} | TP: {m['tp']} | FP: {m['fp']} | FN: {m['fn']}")

    print(f"\n--- Deequ Suite ---")
    print(f"  Suite passed: {ge_passed}")
    print(f"  Note: Deequ validates column-level constraints.")
    print(f"  Cross-dataset reconciliation handled via Spark join layer.")

    print(f"\n--- Summary ---")
    print(f"  Total injected:  {gt['injected_mutated'] + gt['injected_orphaned'] + gt['injected_ghost']:,}")
    print(f"  Total detected:  {len(last_results):,}")
    print(f"  Mean time:       {mean_time:.3f}s ± {std_time:.3f}s")

    output = {
        "benchmark": "pydeequ_pyspark",
        "runs": RUNS,
        "times": times,
        "mean_time": mean_time,
        "std_time": std_time,
        "total_detected": len(last_results),
        "deequ_suite_passed": str(ge_passed),
        "precision_recall": metrics
    }
    with open("results_deequ.json", "w") as f:
        json.dump(output, f, indent=2)

    print(f"\n  Results saved to results_deequ.json")
    print("="*55)

    spark.stop()

if __name__ == "__main__":
    main()