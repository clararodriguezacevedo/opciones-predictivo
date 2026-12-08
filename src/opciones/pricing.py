# Black-Scholes con dividendo continuo y volatilidad implicita vectorizada
# T en anios, r y q continuas, is_call booleano, todo acepta arrays

from __future__ import annotations

import numpy as np
from scipy.special import ndtr

SIGMA_MIN = 1e-4
SIGMA_MAX = 5.0


def _d1_d2(S, K, T, r, q, sigma):
    vol_t = sigma * np.sqrt(T)
    with np.errstate(divide="ignore", invalid="ignore"):
        d1 = (np.log(S / K) + (r - q + 0.5 * sigma ** 2) * T) / vol_t
    return d1, d1 - vol_t


def bs_price(S, K, T, r, q, sigma, is_call):
    S, K, T, r, q, sigma = (np.asarray(a, dtype=float) for a in (S, K, T, r, q, sigma))
    d1, d2 = _d1_d2(S, K, T, r, q, sigma)
    disc_s, disc_k = S * np.exp(-q * T), K * np.exp(-r * T)
    call = disc_s * ndtr(d1) - disc_k * ndtr(d2)
    put = disc_k * ndtr(-d2) - disc_s * ndtr(-d1)
    return np.where(np.asarray(is_call, dtype=bool), call, put)


def bs_vega(S, K, T, r, q, sigma):
    d1, _ = _d1_d2(S, K, T, r, q, sigma)
    return S * np.exp(-q * T) * np.sqrt(T) * np.exp(-0.5 * d1 ** 2) / np.sqrt(2 * np.pi)


def no_arbitrage_bounds(S, K, T, r, q, is_call):
    disc_s, disc_k = S * np.exp(-q * T), K * np.exp(-r * T)
    is_call = np.asarray(is_call, dtype=bool)
    low = np.where(is_call, np.maximum(disc_s - disc_k, 0), np.maximum(disc_k - disc_s, 0))
    high = np.where(is_call, disc_s, disc_k)
    return low, high


def implied_vol(price, S, K, T, r, q, is_call, tol: float = 1e-6, max_iter: int = 100) -> np.ndarray:
    # biseccion vectorizada, NaN si el precio esta fuera de las cotas de no arbitraje
    price, S, K, T, r, q = np.broadcast_arrays(*(np.asarray(a, dtype=float) for a in (price, S, K, T, r, q)))
    is_call = np.broadcast_to(np.asarray(is_call, dtype=bool), price.shape)
    low_b, high_b = no_arbitrage_bounds(S, K, T, r, q, is_call)
    valid = np.isfinite(price) & (T > 0) & (price > low_b) & (price < high_b)
    lo = np.full(price.shape, SIGMA_MIN)
    hi = np.full(price.shape, SIGMA_MAX)
    for _ in range(max_iter):
        mid = 0.5 * (lo + hi)
        above = bs_price(S, K, T, r, q, mid, is_call) > price
        hi = np.where(above, mid, hi)
        lo = np.where(above, lo, mid)
        if np.nanmax(np.where(valid, hi - lo, 0.0), initial=0.0) < tol:
            break
    out = 0.5 * (lo + hi)
    return np.where(~valid | (out >= SIGMA_MAX * 0.999), np.nan, out)
