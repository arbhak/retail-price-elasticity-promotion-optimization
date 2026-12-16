from pathlib import Path
import pandas as pd
import mlflow
from retail_pricing.config import load_config
from retail_pricing.demand_model import train_demand_model

cfg = load_config()
df = pd.read_parquet(Path(cfg["data"]["processed_dir"]) / "sales_model.parquet")
if cfg["mlflow"]["enabled"]:
    mlflow.set_experiment(cfg["mlflow"]["experiment_name"])
    with mlflow.start_run():
        model, metrics, _ = train_demand_model(df, cfg, cfg["data"]["reports_dir"])
        mlflow.log_metrics(metrics)
else:
    model, metrics, _ = train_demand_model(df, cfg, cfg["data"]["reports_dir"])
print(metrics)
