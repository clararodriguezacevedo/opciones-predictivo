# El modelo final tiene que ser determinista con semillas fijas y dar lo mismo despues de guardarlo y recargarlo

import copy

import numpy as np
import pandas as pd
import pytest

from opciones import data
from opciones import modelo_final as mf


@pytest.fixture(scope="module")
def cfg():
    c = copy.deepcopy(data.load_final_config())
    # version chica de la misma configuracion para que el test sea barato
    m = c["ensamble"]["modelos"]
    m["hgb"]["params"].update(max_iter=10, min_samples_leaf=50)
    m["xgb"]["num_boost_round"] = 10
    m["lineal"]["params"]["n_fit"] = 2000
    return c


@pytest.fixture(scope="module")
def frame(cfg):
    rng = np.random.default_rng(0)
    n = 4000
    df = pd.DataFrame(rng.normal(0, 1, (n, len(cfg["features"]))).astype(np.float32), columns=cfg["features"])
    df.loc[rng.random(n) < 0.1, "log_iv_prev"] = np.nan
    df["es_call"] = (rng.random(n) < 0.5).astype(np.float32)
    df["reporte_en_plazo_prev"] = (rng.random(n) < 0.3).astype(np.float32)
    df["date"] = pd.Timestamp("2023-01-02") + pd.to_timedelta(rng.integers(0, 300, n), unit="D")
    df["expiration"] = df["date"] + pd.to_timedelta(rng.integers(7, 61, n), unit="D")
    df["act_symbol"] = rng.choice(["AAA", "BBB", "CCC"], n)
    df["T"] = ((df["expiration"] - df["date"]).dt.days / 365).astype(np.float32)
    df["spot"] = 100.0
    df["otm"] = rng.uniform(-0.3, 0.3, n)
    df["strike"] = np.where(df["es_call"] > 0.5, 100 * (1 + df["otm"]), 100 * (1 - df["otm"]))
    df["r"] = 0.03
    df["log_hv"] = np.log(rng.uniform(0.2, 0.5, n))
    df["log_iv_atm_prev"] = np.where(rng.random(n) < 0.1, np.nan, df["log_hv"] + rng.normal(0, 0.1, n))
    df["rv_hasta_venc"] = np.exp(df["log_hv"] + rng.normal(0, 0.3, n))
    df["y"] = np.maximum(rng.normal(0.02, 0.03, n), 0)
    return df


def test_determinista_y_recarga(cfg, frame, tmp_path):
    a = mf.FinalModel(cfg).fit(frame)
    b = mf.FinalModel(cfg).fit(frame)
    pa, la = a.predict(frame)
    pb, lb = b.predict(frame)
    assert np.isfinite(pa).all() and np.array_equal(pa, pb) and np.array_equal(la, lb)
    a.save({"prueba": True}, tmp_path)
    c = mf.FinalModel.load(tmp_path)
    assert np.array_equal(c.predict(frame)[0], pa)
    assert c.weights == pytest.approx({"hgb": 1 / 3, "xgb": 1 / 3, "lineal": 1 / 3})


def test_alternativa_b(cfg, frame, tmp_path):
    m = mf.FinalModel(cfg, ("hgb",)).fit(frame)
    assert m.weights == {"hgb": 1.0} and list(m.est) == ["hgb"]
    m.save({}, tmp_path)
    assert np.array_equal(mf.FinalModel.load(tmp_path).predict(frame)[0], m.predict(frame)[0])


def test_grupos_por_vencimiento(frame):
    g = mf.oof_groups(frame)
    assert set(np.unique(g)) <= {0, 1, 2}
    # un vencimiento nunca queda partido entre grupos
    assert frame.assign(g=g).groupby("expiration")["g"].nunique().max() == 1
