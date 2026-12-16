from retail_pricing.config import load_config
from retail_pricing.data import build_long_sales, merge_m5_tables

cfg = load_config()
parts = build_long_sales(
    cfg["data"]["raw_dir"], cfg["data"]["processed_dir"],
    cfg["data"]["max_items"], cfg["data"]["item_chunk_size"],
    cfg["data"]["start_day"], cfg["data"]["end_day"]
)
out = merge_m5_tables(
    cfg["data"]["raw_dir"], cfg["data"]["processed_dir"], parts,
    cfg["features"]["reference_price_weeks"], cfg["features"]["min_reference_price"]
)
print(f"Created {out}")
