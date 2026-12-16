CATEGORICAL_FEATURES = [
    "item_id", "store_id", "dept_id", "cat_id", "state_id",
    "weekday", "event_type_1", "event_type_2"
]
NUMERIC_FEATURES = [
    "sell_price", "reference_price", "discount_pct", "day_of_week",
    "month_num", "week_of_year", "is_weekend", "has_event",
    "snap_CA", "snap_TX", "snap_WI", "units_lag_7",
    "units_lag_28", "units_roll_mean_28"
]

def prepare_model_frame(df):
    frame = df.copy()
    for c in CATEGORICAL_FEATURES:
        if c in frame:
            frame[c] = frame[c].fillna("Unknown").astype(str)
    for c in NUMERIC_FEATURES:
        if c in frame:
            frame[c] = frame[c].fillna(0)
    return frame
