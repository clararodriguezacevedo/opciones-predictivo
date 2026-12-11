# Las features tienen que reproducir casos armados a mano y no mirar fechas posteriores

import numpy as np
import pandas as pd
import pytest

from opciones import features as ft
from opciones import leakage as lk


def smile_chain(date="2024-03-01", sym="A", dtes=(20, 40), levels=(0.2, 0.4), b=0.05, c=0.1):
    rows = []
    for dte, a in zip(dtes, levels):
        T = dte / 365
        for lm in np.linspace(-0.25, 0.25, 11):
            x = lm / np.sqrt(T)
            iv = a + b * x + c * x ** 2
            for cp in ("Call", "Put"):
                rows.append({"act_symbol": sym, "date": pd.Timestamp(date),
                             "expiration": pd.Timestamp(date) + pd.Timedelta(days=dte), "dte": dte, "T": T,
                             "call_put": cp, "log_moneyness": lm, "iv_mid": iv, "bid": 1.0, "ask": 1.2, "mid": 1.1})
    return pd.DataFrame(rows)


def test_smile_fits_recovers_quadratic():
    fits = ft.smile_fits(smile_chain())
    assert np.allclose(fits["a"], [0.2, 0.4]) and np.allclose(fits["b"], 0.05) and np.allclose(fits["c"], 0.1)


def test_surface_by_date_interpolates_and_summarizes():
    ch = smile_chain()
    ch.loc[0, "bid"] = 0.0
    s = ft.surface_by_date(ch).iloc[0]
    assert s["iv_atm"] == pytest.approx(0.3)
    assert s["pend_plazo"] == pytest.approx(0.2 / 20 * 30)
    assert s["skew"] == pytest.approx(0.05) and s["curv"] == pytest.approx(0.1)
    assert s["n_cadena"] == len(ch) and s["frac_bid0"] == pytest.approx(1 / len(ch))
    assert s["spread_atm"] == pytest.approx(0.2 / 1.1)


def test_surface_one_side_has_no_atm():
    ch = smile_chain()
    ch = ch[ch["log_moneyness"] > 0.01]
    assert np.isnan(ft.surface_by_date(ch).iloc[0]["iv_atm"])


def surf_series(n=80, seed=0):
    rng = np.random.default_rng(seed)
    d = pd.bdate_range("2024-01-01", periods=n)
    return pd.DataFrame({"act_symbol": "A", "date": d, "iv_atm": 0.3 * np.exp(np.cumsum(rng.normal(0, 0.02, n)))})


def test_surface_history_uses_only_past():
    s = surf_series()
    h1 = ft.surface_history(s)
    s2 = s.copy()
    s2.loc[60:, "iv_atm"] *= 3
    h2 = ft.surface_history(s2)
    assert np.allclose(h1.loc[:59, ["rev_iv", "volvol"]].fillna(-1), h2.loc[:59, ["rev_iv", "volvol"]].fillna(-1))
    assert not np.allclose(h1.loc[60:, "rev_iv"], h2.loc[60:, "rev_iv"])
    flat = ft.surface_history(s.assign(iv_atm=0.3))
    assert np.allclose(flat["rev_iv"].dropna(), 0) and np.allclose(flat["volvol"].dropna(), 0)


def test_jump_frequency_counts_jumps_and_ignores_splits():
    rng = np.random.default_rng(1)
    d = pd.bdate_range("2022-01-03", periods=400)
    lr = rng.normal(0, 0.01, len(d))
    lr[200] = 0.15
    lr[300] = -np.log(2)
    sp = pd.DataFrame({"act_symbol": "A", "date": d, "spot": 100 * np.exp(np.cumsum(lr))})
    j = ft.jump_frequency(sp)
    assert j.loc[150:199, "frec_saltos"].max() < 0.02
    assert j.loc[200, "frec_saltos"] > j.loc[199, "frec_saltos"]
    # un salto contado suma cerca de 1/260, el split no suma
    assert j.loc[300, "frec_saltos"] - j.loc[299, "frec_saltos"] < 0.001


def iv_history():
    d = pd.bdate_range("2024-01-01", periods=60)
    iv = np.full(len(d), 0.5)
    iv[20:] = 0.35  # caida que no rebota, reporte el dia 20
    iv[40] = 0.2  # caida que rebota al dia siguiente, no es reporte
    return pd.DataFrame({"act_symbol": "A", "date": d, "iv_current": iv})


def test_earnings_events_need_no_future():
    ev = ft.earnings_events(iv_history())
    d = pd.bdate_range("2024-01-01", periods=60)
    assert len(ev) == 1 and ev.loc[0, "fecha_reporte"] == d[20] and ev.loc[0, "fecha_conocido"] == d[21]


def test_earnings_features_strict_and_projection():
    ev = ft.earnings_events(iv_history())
    d = pd.bdate_range("2024-01-01", periods=60)
    q = pd.DataFrame({"act_symbol": "A", "date": [d[21], d[22], d[22] + pd.Timedelta(days=200)], "dte": 30})
    f = ft.earnings_features(q, ev)
    assert np.isnan(f.loc[0, "dias_desde_reporte_prev"])
    dias = (d[22] - d[20]).days
    assert f.loc[1, "dias_desde_reporte_prev"] == dias and f.loc[1, "dias_hasta_reporte_prev"] == 91 - dias
    assert f.loc[1, "reporte_en_plazo_prev"] == 0.0
    assert 0 < f.loc[2, "dias_hasta_reporte_prev"] <= 91


def test_asof_join_is_strict():
    t = pd.DataFrame({"act_symbol": "A", "date": pd.to_datetime(["2024-01-01", "2024-01-03"]), "v": [1.0, 2.0]})
    q = pd.DataFrame({"act_symbol": "A", "date": pd.to_datetime(["2024-01-03", "2024-01-04", "2024-01-01"])})
    out = ft.asof_join(q, t, ["v"], suffix="_prev")
    assert out["v_prev"].tolist()[:2] == [1.0, 2.0] and np.isnan(out["v_prev"].iloc[2])
    assert ft.asof_join(q, t, ["v"], strict=False)["v"].tolist() == [2.0, 2.0, 1.0]


def panel_rows():
    return pd.DataFrame({
        "date": pd.to_datetime(["2024-03-01", "2024-03-04", "2024-03-02", "2024-02-19", "2024-03-01"]),
        "date_ef": pd.to_datetime(["2024-03-01", "2024-03-04", "2024-03-01", "2024-02-16", "2024-03-01"]),
        "act_symbol": "A", "expiration": pd.Timestamp("2024-04-05"), "strike": 100.0,
        "call_put": ["Call", "Put", "Call", "Call", "Call"], "spot": [100.0, 100, 100, 100, 120],
        "dte": [35, 32, 35, 50, 35], "log_moneyness": [0.0, 0.0, 0.0, 0.0, np.log(100 / 120)],
        "bid": [1.0, 1, 1, 1, 10], "ask": [1.2, 1.2, 1.2, 1.2, 11], "mid": [1.1, 1.1, 1.1, 1.1, 10.5],
        "pago_desc": [2.0, 0, 1, 1, 20], "sin_vencer": False, "bid_cero": False, "cruzada": False,
        "spot_discrepa": False, "evento_corporativo": [None, None, None, None, ""]})


def test_clean_flags_holidays_and_intrinsic():
    f = ft.clean_flags(panel_rows())
    # el sabado se queda (es el cierre del viernes), el lunes feriado se va, ask de 11 bajo el intrinseco de 20 tambien
    assert f["feriado"].tolist() == [False, False, False, True, False]
    assert f["ask_bajo_intrinseco"].tolist() == [False, False, False, False, True]
    assert ft.universe_mask(panel_rows()).tolist() == [True, True, True, False, False]
    assert ft.funnel(f)["mid"] == 3


def test_sample_u_reproducible_and_nested():
    df = panel_rows()
    u1, u2 = ft.sample_u(df), ft.sample_u(df.iloc[::-1])[::-1]
    assert np.allclose(u1, u2) and ((u1 >= 0) & (u1 < 1)).all()


def test_contract_features_and_stale():
    df = panel_rows().assign(T=35 / 365, hv=0.2, iv_prev=0.3, iv_atm_prev=0.25,
                             date_prev=pd.Timestamp("2024-02-28"))
    f = ft.contract_features(df)
    assert f.loc[4, "otm"] == pytest.approx(np.log(100 / 120))
    assert f.loc[0, "log_iv_hv_prev"] == pytest.approx(np.log(1.5))
    assert f.loc[0, "sonrisa_prev"] == pytest.approx(np.log(0.3 / 0.25))
    assert f.loc[0, "dias_cot_prev"] == 2
    s = pd.DataFrame({"bid": [1.0, 1.0], "ask": [1.2, 1.2], "bid_prev": [1.0, 1.0], "ask_prev": [1.2, 1.2],
                      "delta": [0.5, 0.5], "spot": [101.0, 100.1], "spot_prev": [100.0, 100.0]})
    assert ft.stale_flag(s).tolist() == [True, False]


def test_feature_names_pass_leakage_audit():
    issues = lk.check_forbidden_features(ft.FEATURES, target=ft.TARGET)
    assert [i for i in issues if i.severity == "error"] == []
    bad = lk.check_forbidden_features(ft.RIVALS + ["spread_rel", "bid_s"], target=ft.TARGET)
    assert len([i for i in bad if i.severity == "error"]) >= 3


def test_premium_encoding_uses_only_past_expirations():
    sums = pd.DataFrame({"act_symbol": ["A", "A", "B", "B"],
                         "expiration": pd.to_datetime(["2024-01-19", "2024-03-15", "2024-01-19", "2024-03-15"]),
                         "mid_s": [2.0, 100.0, 1.0, 1.0], "pago_s": [1.0, 1.0, 1.0, 1.0]})
    q = pd.DataFrame({"act_symbol": ["A", "A", "A", "B"],
                      "date": pd.to_datetime(["2024-01-19", "2024-02-01", "2025-06-01", "2024-02-01"])})
    e = ft.premium_encoding(q, sums, alpha=0.0)
    # el mismo dia del vencimiento todavia no cuenta, despues si, y fuera de la ventana de 12 meses no
    assert np.isnan(e[0]) or e[0] == 0
    assert e[1] == pytest.approx(np.log(2.0)) and e[3] == pytest.approx(0.0)
    assert np.isnan(e[2])
    shrunk = ft.premium_encoding(q, sums, alpha=3.0)
    # global de la ventana 3 sobre 2, vencimiento tipico con pago 1
    assert shrunk[1] == pytest.approx(np.log((2 + 3 * 1.5) / (1 + 3)))


def test_short_long_vol_and_skew_rel():
    rng = np.random.default_rng(2)
    d = pd.bdate_range("2024-01-01", periods=120)
    lr = rng.normal(0, 0.01, len(d))
    lr[100:] *= 4
    sp = pd.DataFrame({"act_symbol": "A", "date": d, "spot": 100 * np.exp(np.cumsum(lr))})
    h = ft.short_long_vol(sp)
    assert h.loc[90, "hv_vieja"] < 0.3 and h.loc[110, "hv_vieja"] > 0.2
    s = surf_series(n=300).assign(skew=np.r_[np.zeros(299), 5.0])
    hs = ft.surface_history(s)
    assert hs["skew_rel"].iloc[:60].isna().all() and hs["skew_rel"].iloc[-1] == pytest.approx(5.0)


def test_interaction_and_previous_mid():
    df = panel_rows().assign(T=35 / 365, hv=0.2, iv_prev=0.3, iv_atm_prev=0.25, date_prev=pd.Timestamp("2024-02-28"),
                             bid_prev=1.0, ask_prev=3.0, spot_prev=100.0)
    f = ft.contract_features(df)
    assert f.loc[4, "otm_x_iv_hv_prev"] == pytest.approx(np.log(100 / 120) * np.log(1.5))
    assert f.loc[0, "log_mid_s_prev"] == pytest.approx(np.log(0.02))


def test_vol_variant_prices_like_bs():
    from opciones import pricing
    df = pd.DataFrame({"rv_hasta_venc": [0.3, 0.0], "log_hv": np.log([0.2, 0.2]), "strike": [110.0, 90.0],
                       "spot": [100.0, 100.0], "T": [0.1, 0.1], "r": [0.05, 0.05], "es_call": [1.0, 0.0]})
    z = ft.vol_target(df)
    assert z[0] == pytest.approx(np.log(1.5)) and np.isnan(z[1])
    p = ft.price_from_vol(df, [np.log(1.5), 0.0])
    assert p[0] == pytest.approx(pricing.bs_price(100, 110, 0.1, 0.05, 0, 0.3, True) / 100)
    assert p[1] == pytest.approx(pricing.bs_price(100, 90, 0.1, 0.05, 0, 0.2, False) / 100)
