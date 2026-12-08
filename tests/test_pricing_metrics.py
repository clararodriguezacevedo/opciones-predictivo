import numpy as np
import pytest

from opciones import metrics, pricing


def test_bs_reference_value():
    # Hull, ejemplo 15.6, S 42 K 40 r 10% sigma 20% T 0.5
    call = pricing.bs_price(42, 40, 0.5, 0.10, 0.0, 0.20, True)
    put = pricing.bs_price(42, 40, 0.5, 0.10, 0.0, 0.20, False)
    assert call == pytest.approx(4.76, abs=0.01)
    assert put == pytest.approx(0.81, abs=0.01)


def test_put_call_parity():
    S, K, T, r, q, s = 100.0, np.array([80, 100, 120.0]), 0.3, 0.04, 0.01, 0.35
    c = pricing.bs_price(S, K, T, r, q, s, True)
    p = pricing.bs_price(S, K, T, r, q, s, False)
    assert np.allclose(c - p, S * np.exp(-q * T) - K * np.exp(-r * T))


def test_implied_vol_roundtrip_and_small_changes():
    rng = np.random.default_rng(0)
    n = 500
    S = rng.uniform(20, 500, n)
    K = S * rng.uniform(0.7, 1.3, n)
    T = rng.uniform(5, 120, n) / 365
    sigma = rng.uniform(0.1, 1.2, n)
    is_call = rng.random(n) < 0.5
    price = pricing.bs_price(S, K, T, 0.03, 0.0, sigma, is_call)
    iv = pricing.implied_vol(price, S, K, T, 0.03, 0.0, is_call)
    ok = np.isfinite(iv)
    assert ok.mean() > 0.95
    assert np.allclose(iv[ok], sigma[ok], atol=1e-4)
    # un cambio de un punto de volatilidad tiene que verse en la IV recuperada
    p2 = pricing.bs_price(100, 100, 0.25, 0.03, 0.0, 0.31, True)
    assert pricing.implied_vol(p2, 100, 100, 0.25, 0.03, 0.0, True) == pytest.approx(0.31, abs=1e-5)


def test_implied_vol_nan_outside_bounds():
    below = pricing.implied_vol(1.0, 110, 100, 0.25, 0.0, 0.0, True)
    assert np.isnan(below)
    assert np.isnan(pricing.implied_vol(1.0, 100, 100, 0.0, 0.0, 0.0, True))


def test_inside_spread_and_rel_error():
    bid, ask = np.array([1.0, 2.0, 3.0]), np.array([1.2, 2.2, 3.2])
    assert metrics.inside_spread(bid, ask, [1.1, 2.5, 3.0]) == pytest.approx(2 / 3)
    assert metrics.median_rel_error([1.0, 2.0], [1.1, 2.2]) == pytest.approx(0.1)
    assert metrics.spread_units([1.0], [1.2], [1.2])[0] == pytest.approx(1.0)
