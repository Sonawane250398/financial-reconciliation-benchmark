import pandas as pd
import numpy as np
import json
import time
import os
import psutil
import statistics
import great_expectations as gx
from great_expectations.expectations.expectation import ExpectationValidationResult

RUNS = 5
DATA_DIR = "data"

def load_ground_truth():
    with open(f"{DATA_DIR}/ground_truth.json") as f:
        return json.load(f)

def run_once():
    start = time.perf_counter()

    src = pd.read_parquet(f"{DATA_DIR}/source.parquet")
    tgt = pd.read_parquet(f"{DATA_DIR}/target.parquet")

    # Normalize source amounts
    conversion = {'USD': 1.0, 'EUR': 1.08, 'GBP': 1.27, 'INR': 0.012}
    src['base_amount'] = src.apply(
        lambda r: np.round(r['amount'] * conversion.get(r['currency'], 1.0), 2), axis=1
    )
    src['base_currency'] = 'USD'

    # --- Great Expectations v3 API ---
    context = gx.get_context()

    datasource = context.sources.add_or_update_pandas(name="benchmark_source")
    asset      = datasource.add_dataframe_asset(name="target_asset")
    batch_req  = asset.build_batch_request(dataframe=tgt)

    suite_name = "reconciliation_suite"
    try:
        context.delete_expectation_suite(suite_name)
    except Exception:
        pass
    suite = context.add_expectation_suite(expectation_suite_name=suite_name)

    validator = context.get_validator(
        batch_request=batch_req,
        expectation_suite_name=suite_name
    )

    # Schema/format expectations — what GE is designed for
    validator.expect_column_values_to_not_be_null("transaction_id")
    validator.expect_column_values_to_be_between("base_amount", min_value=0)
    validator.expect_column_values_to_be_in_set("base_currency", ["USD"])
    validator.expect_column_values_to_be_in_set(
        "transaction_type", ["CREDIT", "DEBIT", "TRANSFER"]
    )
    validator.expect_column_values_to_be_in_set("status", ["ACTIVE"])
    validator.save_expectation_suite(discard_failed_expectations=False)

    ge_result = validator.validate()
    ge_passed = ge_result["success"]

    # --- Cross-dataset reconciliation (merge layer) ---
    merged = pd.merge(
        src[['transaction_id', 'base_amount', 'base_currency',
             'transaction_type', 'transaction_date', 'status']],
        tgt[['transaction_id', 'base_amount', 'base_currency',
             'transaction_type', 'transaction_date', 'status']],
        on='transaction_id',
        how='outer',
        suffixes=('_src', '_tgt'),
        indicator=True
    )

    discrepancies = []

    for tid in merged[merged['_merge'] == 'right_only']['transaction_id']:
        discrepancies.append((tid, 'GHOST'))
    for tid in merged[merged['_merge'] == 'left_only']['transaction_id']:
        discrepancies.append((tid, 'ORPHANED'))

    both = merged[merged['_merge'] == 'both'].copy()
    EPSILON = 0.01
    mutated = both[
        (abs(both['base_amount_src'] - both['base_amount_tgt']) > EPSILON) |
        (both['transaction_type_src'] != both['transaction_type_tgt']) |
        (both['status_src'] != both['status_tgt'])
    ]
    for tid in mutated['transaction_id']:
        discrepancies.append((tid, 'MUTATED'))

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
    print("BENCHMARK: Great Expectations v3 Validation")
    print("="*55)

    gt    = load_ground_truth()
    times = []
    last_results = None
    ge_passed    = None

    for run in range(1, RUNS + 1):
        process    = psutil.Process(os.getpid())
        mem_before = process.memory_info().rss / (1024**2)

        elapsed, results, passed = run_once()
        last_results = results
        ge_passed    = passed

        mem_after  = process.memory_info().rss / (1024**2)
        mem_delta  = mem_after - mem_before
        times.append(elapsed)

        print(f"  Run {run}: {elapsed:.3f}s | Discrepancies: {len(results):,} | GE suite: {passed} | Mem delta: {mem_delta:.1f} MB")

    mean_time = statistics.mean(times)
    std_time  = statistics.stdev(times)

    print(f"\n--- Timing ({RUNS} runs) ---")
    print(f"  Mean: {mean_time:.3f}s  |  Std: {std_time:.3f}s")

    print(f"\n--- Detection Accuracy vs Ground Truth ---")
    metrics = evaluate_precision_recall(last_results, gt)
    for dtype, m in metrics.items():
        print(f"  {dtype.upper():10s} | Precision: {m['precision']:.4f} | Recall: {m['recall']:.4f} | TP: {m['tp']} | FP: {m['fp']} | FN: {m['fn']}")

    print(f"\n--- Great Expectations Suite ---")
    print(f"  Suite passed: {ge_passed}")
    print(f"  Note: GE validates schema/format only.")
    print(f"  Cross-dataset row reconciliation requires merge layer.")

    print(f"\n--- Summary ---")
    print(f"  Total injected:  {gt['injected_mutated'] + gt['injected_orphaned'] + gt['injected_ghost']:,}")
    print(f"  Total detected:  {len(last_results):,}")
    print(f"  Mean time:       {mean_time:.3f}s ± {std_time:.3f}s")

    output = {
        "benchmark": "great_expectations_v3",
        "runs": RUNS,
        "times": times,
        "mean_time": mean_time,
        "std_time": std_time,
        "total_detected": len(last_results),
        "ge_suite_passed": str(ge_passed),
        "precision_recall": metrics
    }
    with open("results_ge.json", "w") as f:
        json.dump(output, f, indent=2)

    print(f"\n  Results saved to results_ge.json")
    print("="*55)

if __name__ == "__main__":
    main()