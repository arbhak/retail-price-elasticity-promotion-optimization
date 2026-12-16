import numpy as np
import statsmodels.formula.api as smf
import pandas as pd

def fit_department_elasticity(df, min_obs=100):
    # Positive-sales sample only; elasticity is conditional on positive observed sales.
    d = df[(df.units_sold > 0) & (df.sell_price > 0)].copy()
    d["log_units"] = np.log(d.units_sold)
    d["log_price"] = np.log(d.sell_price)
    d["month_factor"] = d.month_num.astype(str)
    d["weekday_factor"] = d.day_of_week.astype(str)
    rows = []
    for dept, g in d.groupby("dept_id"):
        if len(g) < min_obs or g.sell_price.nunique() < 3:
            continue
        try:
            fit = smf.ols(
                "log_units ~ log_price + C(item_id) + C(store_id) + C(month_factor) + C(weekday_factor)",
                data=g
            ).fit(cov_type="HC3")
            ci = fit.conf_int().loc["log_price"]
            rows.append({
                "dept_id": dept, "elasticity": fit.params["log_price"],
                "std_error": fit.bse["log_price"], "ci_lower": ci.iloc[0],
                "ci_upper": ci.iloc[1], "p_value": fit.pvalues["log_price"],
                "n_observations": int(fit.nobs), "r_squared": fit.rsquared
            })
        except Exception:
            pass
    return pd.DataFrame(rows)

def fit_store_department_elasticity(df, min_obs=250):
    d = df[(df.units_sold > 0) & (df.sell_price > 0)].copy()
    d["log_units"], d["log_price"] = np.log(d.units_sold), np.log(d.sell_price)
    rows = []
    for (store, dept), g in d.groupby(["store_id", "dept_id"]):
        if len(g) < min_obs or g.sell_price.nunique() < 3:
            continue
        fit = smf.ols(
            "log_units ~ log_price + C(item_id) + C(month_num) + C(day_of_week)", data=g
        ).fit(cov_type="HC3")
        ci = fit.conf_int().loc["log_price"]
        rows.append({
            "store_id": store, "dept_id": dept,
            "elasticity": fit.params["log_price"],
            "ci_lower": ci.iloc[0], "ci_upper": ci.iloc[1],
            "p_value": fit.pvalues["log_price"], "n_observations": int(fit.nobs)
        })
    return pd.DataFrame(rows)
