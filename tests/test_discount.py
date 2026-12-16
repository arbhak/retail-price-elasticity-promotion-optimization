def test_discount_proxy():
    reference, price = 10.0, 8.0
    discount = (reference-price)/reference
    assert round(discount, 3) == 0.2
