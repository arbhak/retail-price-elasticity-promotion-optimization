import json
from pathlib import Path
import numpy as np
from xgboost import XGBRegressor
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from .features import CATEGORICAL_FEATURES, NUMERIC_FEATURES, prepare_model_frame
from .evaluation import regression_metrics

def train_demand_model(df, cfg, output_dir="reports"):
    d = prepare_model_frame(df).sort_values("date").copy()
    cutoff = d.date.max() - __import__("pandas").Timedelta(days=int(cfg["model"]["test_days"]))
    train, test = d[d.date <= cutoff], d[d.date > cutoff]
    max_rows = cfg["model"].get("max_train_rows")
    if max_rows and len(train) > int(max_rows):
        train = train.sample(int(max_rows), random_state=cfg["project"]["random_state"])

    cats = [c for c in CATEGORICAL_FEATURES if c in d]
    nums = [c for c in NUMERIC_FEATURES if c in d]
    prep = ColumnTransformer([
        ("cat", Pipeline([
            ("impute", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore"))
        ]), cats),
        ("num", Pipeline([("impute", SimpleImputer(strategy="median"))]), nums)
    ])
    estimator = XGBRegressor(
        n_estimators=cfg["model"]["n_estimators"],
        max_depth=cfg["model"]["max_depth"],
        learning_rate=cfg["model"]["learning_rate"],
        subsample=cfg["model"]["subsample"],
        colsample_bytree=cfg["model"]["colsample_bytree"],
        objective="reg:squarederror", random_state=cfg["project"]["random_state"],
        n_jobs=-1
    )
    pipe = Pipeline([("preprocess", prep), ("model", estimator)])
    cols = cats + nums
    pipe.fit(train[cols], train.units_sold)
    pred = np.maximum(pipe.predict(test[cols]), 0)
    metrics = regression_metrics(test.units_sold, pred)

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "demand_model_metrics.json").write_text(json.dumps(metrics, indent=2))
    pred_df = test[["date", "store_id", "item_id", "dept_id", "cat_id",
                    "sell_price", "reference_price", "discount_pct", "units_sold"]].copy()
    pred_df["predicted_units"] = pred
    pred_df.to_csv(out / "demand_test_predictions.csv", index=False)
    return pipe, metrics, pred_df
