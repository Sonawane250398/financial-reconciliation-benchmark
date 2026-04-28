# Financial Reconciliation Benchmark

Reproducible benchmark harness for the paper:
**"A Scalable Framework for End-to-End Financial Data Reconciliation and Validation in Multi-Layer Reporting Systems"**

> arXiv preprint: [link will be added after submission]

## Setup
```bash
pip install duckdb faker psutil pandas numpy great_expectations
python3 generate_data.py      # generates 5M row dataset with ground-truth injections
python3 bench_pushdown.py     # push-down DuckDB: 0.427s ± 0.009s
python3 bench_pandas.py       # pandas baseline: 3.261s ± 0.409s
```

## Results

| Framework | Time (µ ± σ) | Precision | Recall | Status |
|---|---|---|---|---|
| Push-down DuckDB | 0.427s ± 0.009s | 1.000 | 1.000 | ✅ |
| Pandas baseline | 3.261s ± 0.409s | 1.000* | 1.000 | ✅ |
| Great Expectations v1.17 | N/A | N/A | N/A | API incompatibility |
| AWS Deequ / PySpark 4.x | N/A | N/A | N/A | Scala 2.12/2.13 incompatibility |

\*Without ε=0.01 tolerance: 58% false positive rate on MUTATED category due to cross-engine float drift.

## Dataset

- 5,000,000 source transactions (log-normal amount distribution, seed=42)
- 3 injected discrepancy types: 5,000 MUTATED, 2,500 ORPHANED, 2,500 GHOST
- Ground truth serialized to `data/ground_truth.json`
- Fully deterministic — clone and run to get identical numbers

## Key Finding

Cross-engine floating-point arithmetic between Python and DuckDB produces a **58% false positive rate** on MUTATED record detection without epsilon tolerance. The push-down approach achieves exact deterministic matching with zero false positives by executing entirely within the storage engine.
