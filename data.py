from pathlib import Path
import pandas as pd

def build_long_sales(raw_dir, processed_dir, max_items=None, chunk_size=250,
                     start_day=1, end_day=1913):
    raw_dir, processed_dir = Path(raw_dir), Path(processed_dir)
    path = raw_dir / "sales_train_validation.csv"
    if not path.exists():
        raise FileNotFoundError(f"Missing {path}; see data/README.md")
    header = pd.read_csv(path, nrows=0).columns.tolist()
    days = [c for c in header if c.startswith("d_")][start_day - 1:end_day]
    ids = ["id", "item_id", "dept_id", "cat_id", "store_id", "state_id"]
    parts, count = [], 0
    for chunk in pd.read_csv(path, usecols=ids + days, chunksize=chunk_size):
        if max_items is not None:
            remaining = max_items - count
            if remaining <= 0:
                break
            chunk = chunk.iloc[:remaining]
        long_df = chunk.melt(id_vars=ids, value_vars=days,
                             var_name="d", value_name="units_sold")
        long_df["units_sold"] = pd.to_numeric(long_df["units_sold"], errors="coerce").fillna(0)
        out = processed_dir / f"sales_long_part_{count:07d}.parquet"
        long_df.to_parquet(out, index=False)
        parts.append(out)
        count += len(chunk)
    if not parts:
        raise RuntimeError("No sales rows processed.")
    return parts

def merge_m5_tables(raw_dir, processed_dir, parts, reference_weeks=8,
                    min_reference_price=0.01):
    raw_dir, processed_dir = Path(raw_dir), Path(processed_dir)
    calendar = pd.read_csv(raw_dir / "calendar.csv")
    prices = pd.read_csv(raw_dir / "sell_prices.csv")
    sales = pd.concat([pd.read_parquet(p) for p in parts], ignore_index=True)

    cal_cols = ["d", "date", "wm_yr_wk", "weekday", "month", "year",
                "event_name_1", "event_type_1", "event_name_2", "event_type_2",
                "snap_CA", "snap_TX", "snap_WI"]
    sales = sales.merge(calendar[cal_cols], on="d", how="left")
    sales = sales.merge(prices, on=["store_id", "item_id", "wm_yr_wk"], how="left")
    sales["date"] = pd.to_datetime(sales["date"])
    sales["sell_price"] = pd.to_numeric(sales["sell_price"], errors="coerce")
    sales = sales.dropna(subset=["sell_price"]).sort_values(
        ["store_id", "item_id", "date"]
    )

    weekly = (sales[["store_id", "item_id", "wm_yr_wk", "sell_price", "date"]]
              .drop_duplicates(["store_id", "item_id", "wm_yr_wk"])
              .sort_values(["store_id", "item_id", "date"]).copy())
    weekly["reference_price"] = weekly.groupby(
        ["store_id", "item_id"]
    )["sell_price"].transform(
        lambda s: s.shift(1).rolling(reference_weeks, min_periods=2).median()
    )
    # For early weeks without sufficient prior history, use the current price.
    # Do not fill with a full-series median: that would leak future price information.
    weekly["reference_price"] = weekly["reference_price"].fillna(weekly["sell_price"])
    sales = sales.merge(
        weekly[["store_id", "item_id", "wm_yr_wk", "reference_price"]],
        on=["store_id", "item_id", "wm_yr_wk"], how="left"
    )
    sales["reference_price"] = sales["reference_price"].clip(lower=min_reference_price)
    sales["discount_pct"] = (
        (sales["reference_price"] - sales["sell_price"]) /
        sales["reference_price"]
    ).clip(lower=0, upper=0.95)
    sales["revenue"] = sales["units_sold"] * sales["sell_price"]
    sales["day_of_week"] = sales["date"].dt.dayofweek
    sales["month_num"] = sales["date"].dt.month
    sales["week_of_year"] = sales["date"].dt.isocalendar().week.astype(int)
    sales["is_weekend"] = sales["day_of_week"].isin([5, 6]).astype(int)
    sales["has_event"] = sales[["event_name_1", "event_name_2"]].notna().any(axis=1).astype(int)

    grouped = sales.groupby(["store_id", "item_id"], sort=False)["units_sold"]
    sales["units_lag_7"] = grouped.shift(7).fillna(0)
    sales["units_lag_28"] = grouped.shift(28).fillna(0)
    sales["units_roll_mean_28"] = sales.groupby(
        ["store_id", "item_id"], sort=False
    )["units_sold"].transform(
        lambda s: s.shift(1).rolling(28, min_periods=7).mean()
    ).fillna(0)

    out = processed_dir / "sales_model.parquet"
    sales.to_parquet(out, index=False)
    return out
