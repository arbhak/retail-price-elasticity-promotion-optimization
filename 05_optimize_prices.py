from pathlib import Path
import pandas as pd
from retail_pricing.config import load_config
from retail_pricing.demand_model import train_demand_model
from retail_pricing.optimization import optimize_prices

cfg = load_config()
df = pd.read_parquet(Path(cfg["data"]["processed_dir"]) / "sales_model.parquet")
model, _, _ = train_demand_model(df, cfg, cfg["data"]["reports_dir"])
result = optimize_prices(model, df, cfg)
out = Path(cfg["data"]["reports_dir"]); out.mkdir(parents=True, exist_ok=True)
result.to_csv(out / "price_recommendations.csv", index=False)
print(result.head())
