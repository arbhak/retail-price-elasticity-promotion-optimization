from pathlib import Path
import yaml

def load_config(path="config/config.yaml"):
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    for key in ("raw_dir", "processed_dir", "reports_dir"):
        Path(cfg["data"][key]).mkdir(parents=True, exist_ok=True)
    return cfg
