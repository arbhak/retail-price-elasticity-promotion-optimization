import numpy as np
import pandas as pd
from .features import CATEGORICAL_FEATURES, NUMERIC_FEATURES

def optimize_prices(model, df, cfg):
    opt = cfg["optimization"]
    sample = df.sort_values("date").groupby(["store_id", "item_id"]).tail(1).copy()
    if len(sample) > opt["max_rows"]:
        sample = sample.sample(int(opt["max_rows"]), random_state=cfg["project"]["random_state"])
    rows = []
    for _, record in sample.iterrows():
        base = pd.DataFrame([record])
        current = float(record.sell_price)
        reference = max(float(record.reference_price), float(opt["min_price"]))
        low = max(float(opt["min_price"]), current * (1 + opt["min_price_change_pct"]))
        high = max(low, current * (1 + opt["max_price_change_pct"]))
        cost = reference * float(opt["assumed_unit_cost_fraction"])
        candidates = np.linspace(low, high, int(opt["candidate_points"]))
        cols = [c for c in CATEGORICAL_FEATURES + NUMERIC_FEATURES if c in base]

        def demand_at(price):
            scenario = base.copy()
            scenario["sell_price"] = price
            scenario["discount_pct"] = max(0, min(0.95, (reference-price)/reference))
            return max(0.0, float(model.predict(scenario[cols])[0]))

        demand = np.array([demand_at(p) for p in candidates])
        profits = (candidates - cost) * demand
        idx = int(np.argmax(profits))
        current_demand = demand_at(current)
        current_profit = (current-cost) * current_demand
        rows.append({
            "store_id": record.store_id, "item_id": record.item_id,
            "dept_id": record.dept_id, "current_price": current,
            "reference_price": reference, "assumed_unit_cost": cost,
            "recommended_price": float(candidates[idx]),
            "predicted_units_at_current_price": current_demand,
            "predicted_units_at_recommended_price": float(demand[idx]),
            "simulated_profit_at_current_price": float(current_profit),
            "simulated_profit_at_recommended_price": float(profits[idx]),
            "simulated_profit_change": float(profits[idx]-current_profit),
            "cost_assumption_fraction": float(opt["assumed_unit_cost_fraction"]),
            "interpretation": "Simulated profit using assumed unit cost; not realized profit"
        })
    return pd.DataFrame(rows)
