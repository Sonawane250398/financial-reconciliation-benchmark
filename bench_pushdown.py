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

def run_once(con):
    start = time.perf_counter()

    results = con.execute("""
    WITH SourceNormalized AS (
        -- Apply same currency conversion as target before hashing
        -- This validates transformation correctness, not raw value equality
        SELECT
            transaction_id,
            CASE currency
                WHEN 'USD' THEN amount
                WHEN 'EUR' THEN ROUND(amount * 1.08, 2)
                WHEN 'GBP' THEN ROUND(amount * 1.27, 2)
                WHEN 'INR' THEN ROUND(amount * 0.012, 2)
            END AS base_amount,
            'USD'            AS base_currency,
            transaction_type,
            transaction_date,
            status
        FROM source
    ),
    SourceHash AS (
        SELECT
            transaction_id,
            md5(CONCAT_WS('|',
                CAST(transaction_id   AS VARCHAR),
                CAST(base_amount      AS VARCHAR),
                base_currency,
                transaction_type,
                CAST(transaction_date AS VARCHAR),
                status
            )) AS src_hash
        FROM SourceNormalized
    ),
    TargetHash AS (
        SELECT
            transaction_id,
            md5(CONCAT_WS('|',
                CAST(transaction_id   AS VARCHAR),
                CAST(base_amount      AS VARCHAR),
                base_currency,
                transaction_type,
                CAST(transaction_date AS VARCHAR),
                status
            )) AS tgt_hash
        FROM target
    )
    SELECT
        COALESCE(s.transaction_id, t.transaction_id) AS transaction_id,
        CASE
            WHEN s.transaction_id IS NULL THEN 'GHOST'
            WHEN t.transaction_id IS NULL THEN 'ORPHANED'
            ELSE 'MUTATED'
        END AS discrepancy_type
    FROM SourceHash s
    FULL OUTER JOIN TargetHash t
        ON s.transaction_id = t.transaction_id
    WHERE s.src_hash != t.tgt_hash
       OR s.transaction_id IS NULL
       OR t.transaction_id IS NULL
    """).fetchall()

    elapsed = time.perf_counter() - start
    return elapsed, results

def evaluate_precision_recall(detected, ground_truth):
    gt_mutated  = set(ground_truth["mutated_ids"])
    gt_orphaned = set(ground_truth["orphaned_ids"])
    ghost_start = ground_truth["ghost_id_start"]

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

    gt_ghost = set(range(ghost_start, ghost_start + ground_truth["injected_ghost"]))

    p_m, r_m, tp_m, fp_m, fn_m = prf(detected_mutated, gt_mutated)
    p_o, r_o, tp_o, fp_o, fn_o = prf(detected_orphaned, gt_orphaned)
    p_g, r_g, tp_g, fp_g, fn_g = prf(detected_ghost, gt_ghost)

    return {
        "mutated":  {"precision": p_m, "recall": r_m, "tp": tp_m, "fp": fp_m, "fn": fn_m},
        "orphaned": {"precision": p_o, "recall": r_o, "tp": tp_o, "fp": fp_o, "fn": fn_o},
        "ghost":    {"precision": p_g, "recall": r_g, "tp": tp_g, "fp": fp_g, "fn": fn_g},
    }

def main():
    print("="*55)
    print("BENCHMARK: Push-Down Hash Reconciliation (DuckDB)")
    print("="*55)

    con = duckdb.connect()
    con.execute(f"CREATE VIEW source AS SELECT * FROM read_parquet('{DATA_DIR}/source.parquet')")
    con.execute(f"CREATE VIEW target AS SELECT * FROM read_parquet('{DATA_DIR}/target.parquet')")

    gt = load_ground_truth()
    times = []
    last_results = None

    for run in range(1, RUNS + 1):
        process = psutil.Process(os.getpid())
        mem_before = process.memory_info().rss / (1024**2)

        elapsed, results = run_once(con)
        last_results = results

        mem_after = process.memory_info().rss / (1024**2)
        mem_delta = mem_after - mem_before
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

    # Save results for paper
    output = {
        "benchmark": "pushdown_duckdb",
        "runs": RUNS,
        "times": times,
        "mean_time": mean_time,
        "std_time": std_time,
        "total_detected": len(last_results),
        "precision_recall": metrics
    }
    with open("results_pushdown.json", "w") as f:
        json.dump(output, f, indent=2)

    print(f"\n  Results saved to results_pushdown.json")
    print("="*55)
    con.close()

if __name__ == "__main__":
    main()