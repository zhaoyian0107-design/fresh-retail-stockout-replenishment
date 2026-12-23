-- Project 1 M6: 7.87M-Row DuckDB Slow Query Optimization Benchmark (EXPLAIN ANALYZE Verified)
-- Dataset: data/FreshRetailNet-LT/data/train.parquet (7,869,549 rows, 315 MB, 18 cities x 770 days)
-- Engine: DuckDB 1.5 (local laptop benchmark, 3-run mean)
--
-- Summary of Real Measured Speedups:
--   Case 1 (Python pandas 19-col full load -> DuckDB column pruning + pushdown): 4,349.6 ms -> 475.1 ms (9.2x faster, 19.0 MB read)
--   Case 2 (Unpartitioned + strftime() filter -> Hive ym Partition Pruning):       601.7 ms ->  13.8 ms (43.5x faster, Exact Match)
--   Case 3 (Raw 7.87M Detail Join -> Filter & Pre-Aggregate + Partition Join):   1,112.6 ms ->  53.3 ms (20.9x faster, 80.8 MB -> 12.9 MB)
--   Case 4 (Raw 7.87M BI Query -> DWS Pre-Aggregated Mart 173k rows / 2.92 MB):  1,150.3 ms ->   9.5 ms (120.8x faster, 259.8 MB -> 1.0 MB)
--   Note on Self-Join vs Window LAG (584k pilot slice): DuckDB parallel hash join (~484 ms) matched window sort (~505 ms),
--   showing why real EXPLAIN ANALYZE profiling always beats blind textbook assumptions.

-- ============================================================================
-- Setup A: Build Hive-Partitioned Parquet by Year-Month (ym) (one-time 1.14s)
-- ============================================================================
COPY (
    SELECT
        city_id, store_id, product_id, first_category_id,
        CAST(dt AS DATE) AS dt,
        strftime(CAST(dt AS DATE), '%Y-%m') AS ym,
        sale_amount, stock_hour6_22_cnt, activity_flag, discount, holiday_flag, precpt
    FROM 'data/FreshRetailNet-LT/data/train.parquet'
) TO 'project1/data_cache/train_part_ym' (FORMAT PARQUET, PARTITION_BY (ym), OVERWRITE_OR_IGNORE);

-- ============================================================================
-- Setup B: Build DWS Pre-Aggregated Mart (173,835 rows, 2.92 MB, one-time 0.74s)
-- ============================================================================
COPY (
    SELECT
        city_id,
        first_category_id,
        CAST(dt AS DATE) AS dt,
        COUNT(*) AS n_rows,
        SUM(sale_amount) AS total_sale,
        SUM(stock_hour6_22_cnt) AS total_oos_hours,
        SUM(CASE WHEN stock_hour6_22_cnt > 0 THEN 1 ELSE 0 END) AS oos_rows,
        SUM(activity_flag) AS promo_rows,
        SUM(CASE WHEN activity_flag = 0 AND discount = 1.0 THEN 1 ELSE 0 END) AS clean_orig_rows,
        MAX(holiday_flag) AS holiday_flag,
        AVG(precpt) AS avg_precpt
    FROM 'data/FreshRetailNet-LT/data/train.parquet'
    GROUP BY city_id, first_category_id, CAST(dt AS DATE)
) TO 'project1/data_cache/dws_city_cat_daily.parquet' (FORMAT PARQUET);

-- ============================================================================
-- Case 1: Column Pruning + Predicate Pushdown (9.2x vs pandas full load)
-- ============================================================================
EXPLAIN ANALYZE
SELECT
    city_id,
    COUNT(*) AS n_rows,
    ROUND(AVG(sale_amount), 4) AS avg_sale,
    ROUND(SUM(stock_hour6_22_cnt) * 100.0 / (COUNT(*) * 16.0), 2) AS oos_pct
FROM 'data/FreshRetailNet-LT/data/train.parquet'
WHERE city_id = 11 AND dt >= '2025-07-01'
GROUP BY city_id;

-- ============================================================================
-- Case 2: Avoid Function on Filter Column + Hive Partition Pruning (43.5x)
-- ============================================================================
-- [SLOW: 601.7 ms | Data Read 92.3 MB] Function on dt breaks Min-Max / partition pruning
EXPLAIN ANALYZE
SELECT city_id, COUNT(*) AS n_rows, ROUND(AVG(sale_amount), 4) AS avg_sale
FROM 'data/FreshRetailNet-LT/data/train.parquet'
WHERE strftime(CAST(dt AS DATE), '%Y-%m') = '2025-07'
GROUP BY city_id
ORDER BY city_id;

-- [MID: 482.9 ms | Data Read 62.9 MB] Native range predicate enables Parquet Row-Group pruning
EXPLAIN ANALYZE
SELECT city_id, COUNT(*) AS n_rows, ROUND(AVG(sale_amount), 4) AS avg_sale
FROM 'data/FreshRetailNet-LT/data/train.parquet'
WHERE dt >= '2025-07-01' AND dt < '2025-08-01'
GROUP BY city_id
ORDER BY city_id;

-- [FAST: 13.8 ms | 43.5x speedup] Physical Hive partition pruning touches ONLY ym=2025-07 folder
EXPLAIN ANALYZE
SELECT city_id, COUNT(*) AS n_rows, ROUND(AVG(sale_amount), 4) AS avg_sale
FROM read_parquet('project1/data_cache/train_part_ym/**/*.parquet', hive_partitioning=true)
WHERE ym = '2025-07'
GROUP BY city_id
ORDER BY city_id;

-- ============================================================================
-- Case 3: Filter & Pre-Aggregate Before Join (20.9x | 80.8 MB -> 12.9 MB)
-- ============================================================================
-- [SLOW: 1,112.6 ms | Data Read 80.8 MB] Detail-level join before compacting
EXPLAIN ANALYZE
WITH prod_avg AS (
    SELECT product_id, AVG(sale_amount) AS prod_global_avg
    FROM 'data/FreshRetailNet-LT/data/train.parquet'
    GROUP BY product_id
)
SELECT
    t.city_id,
    t.first_category_id,
    COUNT(*) AS n_rows,
    ROUND(AVG(t.sale_amount - p.prod_global_avg), 4) AS avg_excess_sale
FROM 'data/FreshRetailNet-LT/data/train.parquet' t
JOIN prod_avg p ON t.product_id = p.product_id
WHERE t.city_id IN (11, 4) AND t.dt >= '2025-06-01'
GROUP BY t.city_id, t.first_category_id
ORDER BY t.city_id, t.first_category_id;

-- [FAST: 53.3 ms | Data Read 12.9 MB | 20.9x speedup] Partition prune + pre-aggregate before join
EXPLAIN ANALYZE
WITH prod_avg AS (
    SELECT product_id, AVG(sale_amount) AS prod_global_avg
    FROM read_parquet('project1/data_cache/train_part_ym/**/*.parquet', hive_partitioning=true)
    GROUP BY product_id
),
sub_agg AS (
    SELECT city_id, first_category_id, product_id, COUNT(*) AS n_rows, SUM(sale_amount) AS sum_sale
    FROM read_parquet('project1/data_cache/train_part_ym/**/*.parquet', hive_partitioning=true)
    WHERE ym >= '2025-06' AND city_id IN (11, 4)
    GROUP BY city_id, first_category_id, product_id
)
SELECT
    s.city_id,
    s.first_category_id,
    SUM(s.n_rows) AS n_rows,
    ROUND((SUM(s.sum_sale) - SUM(s.n_rows * p.prod_global_avg)) / SUM(s.n_rows), 4) AS avg_excess_sale
FROM sub_agg s
JOIN prod_avg p ON s.product_id = p.product_id
GROUP BY s.city_id, s.first_category_id
ORDER BY s.city_id, s.first_category_id;

-- ============================================================================
-- Case 4: DWS Pre-Aggregated Mart vs Raw 7.87M Detail Scan for BI (120.8x!)
-- ============================================================================
-- [SLOW: 1,150.3 ms | Data Read 259.8 MB] BI dashboard re-scans 7.87M raw rows twice
EXPLAIN ANALYZE
WITH city_base AS (
    SELECT city_id, SUM(stock_hour6_22_cnt) * 100.0 / (COUNT(*) * 16.0) AS city_oos_pct
    FROM 'data/FreshRetailNet-LT/data/train.parquet'
    GROUP BY city_id
)
SELECT
    t.city_id,
    t.first_category_id,
    COUNT(*) AS n_rows,
    ROUND(SUM(t.stock_hour6_22_cnt) * 100.0 / (COUNT(*) * 16.0), 2) AS cat_oos_pct,
    ROUND(MAX(c.city_oos_pct), 2) AS city_oos_pct
FROM 'data/FreshRetailNet-LT/data/train.parquet' t
JOIN city_base c ON t.city_id = c.city_id
WHERE t.dt >= '2025-01-01'
GROUP BY t.city_id, t.first_category_id
ORDER BY t.city_id, t.first_category_id;

-- [FAST: 9.5 ms | Data Read 1.0 MB | 120.8x speedup] Query compact DWS mart (173k rows, 2.92 MB)
EXPLAIN ANALYZE
WITH city_base AS (
    SELECT city_id, SUM(total_oos_hours) * 100.0 / (SUM(n_rows) * 16.0) AS city_oos_pct
    FROM 'project1/data_cache/dws_city_cat_daily.parquet'
    GROUP BY city_id
)
SELECT
    d.city_id,
    d.first_category_id,
    SUM(d.n_rows) AS n_rows,
    ROUND(SUM(d.total_oos_hours) * 100.0 / (SUM(d.n_rows) * 16.0), 2) AS cat_oos_pct,
    ROUND(MAX(c.city_oos_pct), 2) AS city_oos_pct
FROM 'project1/data_cache/dws_city_cat_daily.parquet' d
JOIN city_base c ON d.city_id = c.city_id
WHERE d.dt >= DATE '2025-01-01'
GROUP BY d.city_id, d.first_category_id
ORDER BY d.city_id, d.first_category_id;
