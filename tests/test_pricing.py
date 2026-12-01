import numpy as np

from var_models.pricing import black_scholes, bond_price


def test_zero_coupon_bond_is_discounted_face_value():
    assert np.isclose(bond_price(5.0, 4.0), 100 * np.exp(-0.04 * 5))


def test_coupon_bond_is_worth_more_than_zero():
    assert bond_price(5.0, 4.0, coupon_pct=3.0) > bond_price(5.0, 4.0)


def test_bond_price_is_vectorised_over_yields():
    prices = bond_price(2.0, np.array([1.0, 2.0, 3.0]), coupon_pct=2.0, payments_per_year=2)
    assert prices.shape == (3,) and np.all(np.diff(prices) < 0)


def test_put_call_parity():
    s, k, r, vol, t = 100.0, 95.0, 3.0, 0.25, 0.5
    call = black_scholes(s, k, r, vol, t, "call")
    put = black_scholes(s, k, r, vol, t, "put")
    assert np.isclose(call - put, s - k * np.exp(-0.03 * t))


def test_known_black_scholes_value():
    # Textbook example (Hull): S=42, K=40, r=10%, sigma=20%, T=0.5 -> call 4.76
    assert np.isclose(black_scholes(42, 40, 10.0, 0.2, 0.5, "call"), 4.76, atol=0.01)
