from pathlib import Path
import pandas as pd
from retail_pricing.config import load_config
from retail_pricing.elasticity import fit_department_elasticity, fit_store_department_elasticity

cfg = load_config()
df = pd.read_parquet(Path(cfg["data"]["processed_dir"]) / "sales_model.parquet")
out = Path(cfg["data"]["reports_dir"]); out.mkdir(parents=True, exist_ok=True)
fit_department_elasticity(df, cfg["elasticity"]["min_observations_per_group"]).to_csv(
    out / "elasticity_by_department.csv", index=False)
fit_store_department_elasticity(df, cfg["elasticity"]["min_observations_per_group"]*2).to_csv(
    out / "elasticity_by_store_department.csv", index=False)
print("Elasticity reports saved.")
