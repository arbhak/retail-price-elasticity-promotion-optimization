from pathlib import Path
import pandas as pd
from retail_pricing.config import load_config
from retail_pricing.demand_model import train_demand_model
from retail_pricing.promotion import build_promotion_scenarios

cfg = load_config()
df = pd.read_parquet(Path(cfg["data"]["processed_dir"]) / "sales_model.parquet")
model, _, _ = train_demand_model(df, cfg, cfg["data"]["reports_dir"])
result = build_promotion_scenarios(model, df, cfg["optimization"]["max_rows"])
out = Path(cfg["data"]["reports_dir"]); out.mkdir(parents=True, exist_ok=True)
result.to_csv(out / "promotion_scenarios.csv", index=False)
print("Saved model-based scenario contrasts; these are not causal uplift estimates.")
