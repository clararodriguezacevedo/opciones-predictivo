# Metricas de valuacion, siempre ignorando filas con NaN

from __future__ import annotations

import numpy as np
import pandas as pd


def _clean(*arrays) -> list[np.ndarray]:
    arrs = [np.asarray(a, dtype=float) for a in arrays]
    ok = np.logical_and.reduce([np.isfinite(a) for a in arrs])
    return [a[ok] for a in arrs]


def mae(obs, pred) -> float:
    obs, pred = _clean(obs, pred)
    return float(np.mean(np.abs(pred - obs))) if len(obs) else np.nan


def rmse(obs, pred) -> float:
    obs, pred = _clean(obs, pred)
    return float(np.sqrt(np.mean((pred - obs) ** 2))) if len(obs) else np.nan


def median_rel_error(obs, pred, floor: float = 0.05) -> float:
    # error relativo mediano, el piso evita que las opciones de centavos dominen
    obs, pred = _clean(obs, pred)
    return float(np.median(np.abs(pred - obs) / np.maximum(np.abs(obs), floor))) if len(obs) else np.nan


def inside_spread(bid, ask, pred) -> float:
    # metrica de negocio, porcentaje de precios predichos dentro del bid ask
    bid, ask, pred = _clean(bid, ask, pred)
    return float(np.mean((pred >= bid) & (pred <= ask))) if len(pred) else np.nan


def spread_units(bid, ask, pred) -> np.ndarray:
    # error medido en medios spreads, 1 es caer justo en el bid o el ask
    bid, ask, pred = (np.asarray(a, dtype=float) for a in (bid, ask, pred))
    half = (ask - bid) / 2
    return np.abs(pred - (bid + ask) / 2) / np.where(half > 0, half, np.nan)


def per_group(df: pd.DataFrame, group: str, obs: str, pred: str, fn) -> pd.Series:
    return df.groupby(group).apply(lambda g: fn(g[obs], g[pred]), include_groups=False)
