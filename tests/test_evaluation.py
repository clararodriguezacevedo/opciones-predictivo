# La evaluacion tiene que reconocer al mejor predictor, medir el sesgo y dar IC por bloques de vencimiento

import json

import numpy as np
import pandas as pd
import pytest

from opciones import evaluation as ev


@pytest.fixture
def frame():
    rng = np.random.default_rng(0)
    n_venc, per = 40, 400
    venc = np.repeat(pd.date_range("2023-01-06", periods=n_venc, freq="W-FRI"), per)
    # shock comun por vencimiento, las filas de un mismo vencimiento estan correlacionadas
    shock = np.repeat(rng.normal(0, 0.05, n_venc), per)
    truth = rng.uniform(0.01, 0.2, n_venc * per)
    y = np.maximum(truth + shock + rng.normal(0, 0.05, len(truth)), 0)
    return pd.DataFrame({
        "expiration": venc, "y": y, "pred": truth,
        "p_bs_hv": truth + rng.normal(0, 0.05, len(truth)),
        "p_mid": truth * 1.1, "p_bs_iv_prev": np.where(rng.random(len(truth)) < 0.2, np.nan, truth + 0.01),
        "congelada": rng.random(len(truth)) < 0.05,
        "otm": rng.normal(0, 0.1, len(truth)), "es_call": (rng.random(len(truth)) < 0.5).astype(float),
        "dte": rng.integers(7, 61, len(truth)), "vixcls": rng.uniform(12, 35, len(truth)),
        "spread_rel": rng.uniform(0, 0.6, len(truth)),
    })


def test_evaluate_ranks_and_bias(frame):
    e = ev.evaluate(frame, n_boot=300)
    assert e.n_vencimientos == 40 and e.n_filas == len(frame)
    m = e.mejora["p_bs_hv"]
    assert m.point > 0 and m.low > 0
    ok = ~frame["congelada"]
    assert e.sesgo["p_mid"].point == pytest.approx(frame.loc[ok, "p_mid"].sum() / frame.loc[ok, "y"].sum())
    assert e.mejora["p_mid"].point > 0
    p = e.pareado["p_bs_hv"]
    assert p.n == 40 and p.losses_b > 30
    res = e.resumen()
    assert set(res["rival"]) == {"p_bs_hv", "p_bs_iv_prev", "p_mid", "p_mid_liquido"}
    liq = (~frame["congelada"]) & (frame["spread_rel"] <= 0.15)
    manual = ((frame.loc[liq, "p_mid"] - frame.loc[liq, "y"]) ** 2).mean()
    assert e.ecm["p_mid_liquido"].point == pytest.approx(manual)


def test_same_rows_per_rival(frame):
    e = ev.evaluate(frame, n_boot=100)
    ok = frame["p_bs_iv_prev"].notna()
    manual = ((frame.loc[ok, "pred"] - frame.loc[ok, "y"]) ** 2).mean()
    assert e.ecm["modelo|p_bs_iv_prev"].point == pytest.approx(manual)
    ok = ~frame["congelada"]
    manual = ((frame.loc[ok, "p_mid"] - frame.loc[ok, "y"]) ** 2).mean()
    assert e.ecm["p_mid"].point == pytest.approx(manual)


def test_block_ci_wider_than_iid(frame):
    e = ev.evaluate(frame, n_boot=500)
    width_block = e.ecm["modelo"].high - e.ecm["modelo"].low
    iid = frame.assign(expiration=np.arange(len(frame)) % 40 + 0)
    rng = np.random.default_rng(1)
    iid["expiration"] = rng.permutation(iid["expiration"].to_numpy())
    e2 = ev.evaluate(iid, n_boot=500)
    assert width_block > 1.5 * (e2.ecm["modelo"].high - e2.ecm["modelo"].low)


def test_calibration_and_tramos(frame):
    e = ev.evaluate(frame, n_boot=100)
    cal = e.calibracion
    assert len(cal) == 10 and cal["pred_media"].is_monotonic_increasing
    assert np.corrcoef(cal["pred_media"], cal["pago_medio"])[0, 1] > 0.9
    t = e.tramos
    assert set(t["tramo"]) == {"moneyness", "tipo", "plazo", "vix", "spread"}
    assert t.loc[t["tramo"] == "tipo", "n"].sum() == len(frame)
    json.dumps(e.to_dict())


def test_rows_without_prediction_are_dropped(frame):
    f = frame.copy()
    f.loc[:99, "pred"] = np.nan
    assert ev.evaluate(f, n_boot=50).n_filas == len(f) - 100


def test_cheap_rich_reading(frame):
    f = frame.assign(bid_s=frame["pred"] * 1.2, ask_s=frame["pred"] * 1.3)
    f.loc[:999, ["bid_s", "ask_s"]] = (f.loc[:999, ["pred", "pred"]] * [0.7, 0.8]).to_numpy()
    cb = ev.evaluate(f, n_boot=100).cara_barata.set_index("lectura")
    assert cb.loc["barata", "n"] == 1000 and cb.loc["cara", "n"] == len(f) - 1000
    assert cb.loc["cara", "pago_sobre_precio"] < 1 < cb.loc["barata", "pago_sobre_precio"]
