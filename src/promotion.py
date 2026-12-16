import pandas as pd
import numpy as np
import statsmodels.formula.api as smf
from .features import CATEGORICAL_FEATURES, NUMERIC_FEATURES

def build_promotion_scenarios(model_pipeline, df, max_rows=20000):
    # This is a predictive scenario contrast, not a causal treatment effect.
    d = df.sample(min(len(df), max_rows), random_state=42).copy()
    features = d.copy()
    for c in CATEGORICAL_FEATURES:
        if c in features:
            features[c] = features[c].fillna("Unknown").astype(str)
    for c in NUMERIC_FEATURES:
        if c in features:
            features[c] = features[c].fillna(0)
    cols = [c for c in CATEGORICAL_FEATURES + NUMERIC_FEATURES if c in features]
    observed = np.maximum(model_pipeline.predict(features[cols]), 0)
    reference = features.copy()
    reference["sell_price"] = reference["reference_price"]
    reference["discount_pct"] = 0.0
    no_discount = np.maximum(model_pipeline.predict(reference[cols]), 0)
    out = d[["date", "store_id", "item_id", "dept_id", "sell_price",
             "reference_price", "discount_pct"]].copy()
    out["predicted_units_observed_price"] = observed
    out["predicted_units_reference_price"] = no_discount
    out["predicted_unit_difference"] = observed - no_discount
    out["interpretation"] = "Predictive scenario contrast; not causal uplift"
    return out

def difference_in_differences(data, outcome, treated_col, post_col):
    """Basic DiD helper; requires parallel pre-trends and a defensible control group."""
    d = data[[outcome, treated_col, post_col]].dropna().copy()
    d["treated"], d["post"] = d[treated_col].astype(int), d[post_col].astype(int)
    fit = smf.ols(f"{outcome} ~ treated + post + treated:post", data=d).fit(cov_type="HC3")
    term = "treated:post"
    ci = fit.conf_int().loc[term]
    return {
        "did_estimate": float(fit.params[term]), "std_error": float(fit.bse[term]),
        "ci_lower": float(ci.iloc[0]), "ci_upper": float(ci.iloc[1]),
        "p_value": float(fit.pvalues[term]), "n_observations": int(fit.nobs)
    }
