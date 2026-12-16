# Power BI report guide

Import the following after running the Python scripts:
- `reports/elasticity_by_department.csv`
- `reports/elasticity_by_store_department.csv`
- `reports/promotion_scenarios.csv`
- `reports/price_recommendations.csv`
- `reports/demand_test_predictions.csv`

## Pages

1. **Executive Overview:** observed revenue, units, average price, revenue by department and date.
2. **Price Elasticity:** elasticity coefficient, confidence interval, p-value and observation count by department.
3. **Promotion Scenarios:** predicted units at observed price vs reference price. Label as model-based scenario analysis, not causal uplift.
4. **Price Optimization:** current vs recommended price, simulated profit change, assumed unit cost and price-change distribution.

## Suggested DAX

```DAX
Units Sold = SUM('sales_model'[units_sold])

Observed Revenue =
SUMX('sales_model', 'sales_model'[units_sold] * 'sales_model'[sell_price])

Average Selling Price = DIVIDE([Observed Revenue], [Units Sold])

Average Simulated Profit Change =
AVERAGE('price_recommendations'[simulated_profit_change])
```

Show the unit-cost assumption visibly on the optimization page. For a full dashboard, export a compact fact table from the processed Parquet data rather than loading all raw M5 rows.
