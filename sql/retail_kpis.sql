-- Run with DuckDB after installing it: pip install duckdb
SELECT dept_id, store_id,
       COUNT(*) AS observations,
       SUM(units_sold) AS units_sold,
       SUM(units_sold * sell_price) AS revenue,
       AVG(sell_price) AS average_price,
       AVG(discount_pct) AS average_discount_proxy
FROM read_parquet('data/processed/sales_model.parquet')
GROUP BY dept_id, store_id
ORDER BY revenue DESC;
