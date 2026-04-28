import pandas as pd
import duckdb
import json
import time
import os
import psutil
import statistics

RUNS = 5
DATA_DIR = "data"

def load_ground_truth():
    with open(f"{DATA_DIR}/ground_truth.json") as f:
        return json.load(f)

def run_once():
    start = time.perf_counter()

    # Use DuckDB for normalization only (same engine as data generation)
    # Then hand normalized frames to pandas for in-memory merge
    # This isolates the merge strategy comparison fairly
    con = duckdb.connect()
    con.execute(f"CREATE VIEW source AS SELECT * FROM read_parquet('{DATA_DIR}/source.parquet')")
    con.execute(f"CREATE VIEW target AS SELECT * FROM read_parquet('{DATA_DIR}/target.parquet')")

    src = con.execute("""
        SELECT
            transaction_id,
            CASE currency
                WHEN 'USD' THEN amount
                WHEN 'EUR' THEN ROUND(amount * 1.08, 2)
                WHEN 'GBP' THEN ROUND(amount * 1.27, 2)
                WHEN 'INR' THEN ROUND(amount * 0.012, 2)
            END AS base_amount,
            'USD' AS base_currency,
            transaction_type,
            transaction_date,
            status
        FROM source
    """).df()

    tgt = con.execute("""
        SELECT transaction_id, base_amount, base_currency,
               transaction_type, transaction_date, status
        FROM target
    """).df()
    con.close()

    # Pandas in-memory full outer merge
    merged = pd.merge(
        src, tgt,
        on='transaction_id',
        how='outer',
        suffixes=('_src', '_tgt'),
        indicator=True
    )

    discrepancies = []

    ghost    = merged[merged['_merge'] == 'right_only']
    orphaned = merged[merged['_merge'] == 'left_only']

    for tid in ghost['transaction_id']:
        discrepancies.append((tid, 'GHOST'))
    for tid in orphaned['transaction_id']:
        discrepancies.append((tid, 'ORPHANED'))

    both = merged[merged['_merge'] == 'both'].copy()
    mutated = both[
        (both['base_amount_src'] != both['base_amount_tgt']) |
        (both['transaction_type_src'] != both['transaction_type_tgt']) |
        (both['status_src'] != both['status_tgt'])
    ]
    for tid in mutated['transaction_id']:
        discrepancies.append((tid, 'MUTATED'))

    elapsed = time.perf_counter() - start
    return elapsed, discrepancies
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

    p_m, r_m, tp_m, fp_m, fn_m = prf(detected_mutated,  gt_mutated)
    p_o, r_o, tp_o, fp_o, fn_o = prf(detected_orphaned, gt_orphaned)
    p_g, r_g, tp_g, fp_g, fn_g = prf(detected_ghost,    gt_ghost)

    return {
        "mutated":  {"precision": p_m, "recall": r_m, "tp": tp_m, "fp": fp_m, "fn": fn_m},
        "orphaned": {"precision": p_o, "recall": r_o, "tp": tp_o, "fp": fp_o, "fn": fn_o},
        "ghost":    {"precision": p_g, "recall": r_g, "tp": tp_g, "fp": fp_g, "fn": fn_g},
    }

def main():
    print("="*55)
    print("BENCHMARK: Naive Pandas Baseline")
    print("="*55)

    gt = load_ground_truth()
    times = []
    last_results = None

    for run in range(1, RUNS + 1):
        process = psutil.Process(os.getpid())
        mem_before = process.memory_info().rss / (1024**2)

        elapsed, results = run_once()
        last_results = results

        mem_after  = process.memory_info().rss / (1024**2)
        mem_delta  = mem_after - mem_before
        times.append(elapsed)

        print(f"  Run {run}: {elapsed:.3f}s | Discrepancies detected: {len(results):,} | Mem delta: {mem_delta:.1f} MB")

    mean_time = statistics.mean(times)
    std_time  = statistics.stdev(times)

    print(f"\n--- Timing ({RUNS} runs) ---")
    print(f"  Mean: {mean_time:.3f}s  |  Std: {std_time:.3f}s")

    print(f"\n--- Detection Accuracy vs Ground Truth ---")
    metrics = evaluate_precision_recall(last_results, gt)
    for dtype, m in metrics.items():
        print(f"  {dtype.upper():10s} | Precision: {m['precision']:.4f} | Recall: {m['recall']:.4f} | TP: {m['tp']} | FP: {m['fp']} | FN: {m['fn']}")

    print(f"\n--- Summary ---")
    print(f"  Total injected:  {gt['injected_mutated'] + gt['injected_orphaned'] + gt['injected_ghost']:,}")
    print(f"  Total detected:  {len(last_results):,}")
    print(f"  Mean time:       {mean_time:.3f}s ± {std_time:.3f}s")

    output = {
        "benchmark": "pandas_baseline",
        "runs": RUNS,
        "times": times,
        "mean_time": mean_time,
        "std_time": std_time,
        "total_detected": len(last_results),
        "precision_recall": metrics
    }
    with open("results_pandas.json", "w") as f:
        json.dump(output, f, indent=2)

    print(f"\n  Results saved to results_pandas.json")
    print("="*55)

if __name__ == "__main__":
    main()