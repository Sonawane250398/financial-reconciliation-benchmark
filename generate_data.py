import duckdb
import random
import os
from faker import Faker
from datetime import datetime, timedelta

fake = Faker()
random.seed(42)
Faker.seed(42)

# CONFIG — adjust ROW_COUNT to control dataset size
# 5_000_000 rows ≈ 2-3 GB, good starting point
# 15_000_000 rows ≈ 8-10 GB if you want full 10 GB
ROW_COUNT = 5_000_000

DISCREPANCY_RATES = {
    "mutated":  0.001,   # 0.1% rows have wrong amount in target
    "orphaned": 0.0005,  # 0.05% rows exist in source but missing in target
    "ghost":    0.0005,  # 0.05% rows exist in target but not in source
}

OUTPUT_DIR = "data"
os.makedirs(OUTPUT_DIR, exist_ok=True)

print(f"[{datetime.now().strftime('%H:%M:%S')}] Generating {ROW_COUNT:,} source transactions...")

con = duckdb.connect()

# --- SOURCE TABLE ---
con.execute(f"""
CREATE TABLE source_transactions AS
SELECT
    ROW_NUMBER() OVER ()                          AS transaction_id,
    CAST(ABS(RANDOM() * 999999) AS INTEGER) + 1  AS account_id,
    ROUND(10 * EXP(RANDOM() * 5), 2)             AS amount,
    CASE (CAST(RANDOM() * 4 AS INTEGER))
        WHEN 0 THEN 'USD'
        WHEN 1 THEN 'EUR'
        WHEN 2 THEN 'GBP'
        ELSE 'INR'
    END                                           AS currency,
    CASE (CAST(RANDOM() * 3 AS INTEGER))
        WHEN 0 THEN 'CREDIT'
        WHEN 1 THEN 'DEBIT'
        ELSE 'TRANSFER'
    END                                           AS transaction_type,
    (DATE '2023-01-01' + INTERVAL (CAST(RANDOM() * 364 AS INTEGER)) DAY)::DATE AS transaction_date,
    'ACTIVE'                                      AS status
FROM range({ROW_COUNT})
""")

source_count = con.execute("SELECT COUNT(*) FROM source_transactions").fetchone()[0]
print(f"[{datetime.now().strftime('%H:%M:%S')}] Source rows generated: {source_count:,}")

# --- COMPUTE DISCREPANCY COUNTS ---
n_mutated  = int(ROW_COUNT * DISCREPANCY_RATES["mutated"])
n_orphaned = int(ROW_COUNT * DISCREPANCY_RATES["orphaned"])
n_ghost    = int(ROW_COUNT * DISCREPANCY_RATES["ghost"])

print(f"[{datetime.now().strftime('%H:%M:%S')}] Injecting discrepancies:")
print(f"  Mutated  (wrong amount): {n_mutated:,}")
print(f"  Orphaned (missing in target): {n_orphaned:,}")
print(f"  Ghost    (extra in target):   {n_ghost:,}")

# Pick IDs for each discrepancy type — no overlap
all_ids = list(range(1, ROW_COUNT + 1))
random.shuffle(all_ids)
mutated_ids  = set(all_ids[:n_mutated])
orphaned_ids = set(all_ids[n_mutated:n_mutated + n_orphaned])
# ghost IDs will be entirely new IDs beyond ROW_COUNT

# --- TARGET TABLE ---
# Starts as a copy of source, then we apply transformations + inject discrepancies
con.execute("""
CREATE TABLE target_transactions AS
SELECT
    transaction_id,
    account_id,
    -- Simulate currency conversion (business logic transformation)
    CASE currency
        WHEN 'USD' THEN amount
        WHEN 'EUR' THEN ROUND(amount * 1.08, 2)
        WHEN 'GBP' THEN ROUND(amount * 1.27, 2)
        WHEN 'INR' THEN ROUND(amount * 0.012, 2)
    END                      AS base_amount,
    'USD'                    AS base_currency,
    transaction_type,
    transaction_date,
    status
FROM source_transactions
""")

# Inject MUTATED rows — wrong amount in target
if n_mutated > 0:
    mutated_ids_str = ", ".join(str(i) for i in mutated_ids)
    con.execute(f"""
    UPDATE target_transactions
    SET base_amount = ROUND(base_amount * 1.15, 2)
    WHERE transaction_id IN ({mutated_ids_str})
    """)
    print(f"[{datetime.now().strftime('%H:%M:%S')}] Mutated rows injected: {n_mutated:,}")

# Inject ORPHANED rows — delete from target so they exist only in source
if n_orphaned > 0:
    orphaned_ids_str = ", ".join(str(i) for i in orphaned_ids)
    con.execute(f"""
    DELETE FROM target_transactions
    WHERE transaction_id IN ({orphaned_ids_str})
    """)
    print(f"[{datetime.now().strftime('%H:%M:%S')}] Orphaned rows injected: {n_orphaned:,}")

# Inject GHOST rows — add to target only, don't exist in source
if n_ghost > 0:
    ghost_start = ROW_COUNT + 1
    ghost_rows = [(ghost_start + i, random.randint(1, 999999), round(random.uniform(10, 50000), 2), "USD", "CREDIT", "2023-06-15", "ACTIVE") for i in range(n_ghost)]
    con.executemany("""
    INSERT INTO target_transactions VALUES (?, ?, ?, ?, ?, ?, ?)
    """, ghost_rows)
    print(f"[{datetime.now().strftime('%H:%M:%S')}] Ghost rows injected: {n_ghost:,}")

# --- SAVE GROUND TRUTH ---
ground_truth = {
    "total_source_rows": source_count,
    "total_target_rows": con.execute("SELECT COUNT(*) FROM target_transactions").fetchone()[0],
    "injected_mutated": n_mutated,
    "injected_orphaned": n_orphaned,
    "injected_ghost": n_ghost,
    "mutated_ids": sorted(list(mutated_ids)),
    "orphaned_ids": sorted(list(orphaned_ids)),
    "ghost_id_start": ROW_COUNT + 1,
}

import json
with open(f"{OUTPUT_DIR}/ground_truth.json", "w") as f:
    json.dump(ground_truth, f, indent=2)

# --- SAVE TO PARQUET ---
print(f"[{datetime.now().strftime('%H:%M:%S')}] Saving to parquet files...")
con.execute(f"COPY source_transactions TO '{OUTPUT_DIR}/source.parquet' (FORMAT PARQUET)")
con.execute(f"COPY target_transactions TO '{OUTPUT_DIR}/target.parquet' (FORMAT PARQUET)")

src_size = os.path.getsize(f"{OUTPUT_DIR}/source.parquet") / (1024**3)
tgt_size = os.path.getsize(f"{OUTPUT_DIR}/target.parquet") / (1024**3)

print(f"\n{'='*50}")
print(f"DATASET GENERATION COMPLETE")
print(f"{'='*50}")
print(f"Source parquet:     {src_size:.2f} GB  ({source_count:,} rows)")
print(f"Target parquet:     {tgt_size:.2f} GB")
print(f"Ground truth:       data/ground_truth.json")
print(f"Injected mutated:   {n_mutated:,}")
print(f"Injected orphaned:  {n_orphaned:,}")
print(f"Injected ghost:     {n_ghost:,}")
print(f"{'='*50}")

con.close()