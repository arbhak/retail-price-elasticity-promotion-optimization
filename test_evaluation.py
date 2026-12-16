from retail_pricing.evaluation import regression_metrics

def test_metrics():
    result = regression_metrics([10, 20, 30], [12, 18, 31])
    assert result["mae"] > 0
    assert result["rmse"] > 0
    assert 0 <= result["wape"] < 1
