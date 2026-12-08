import numpy as np
import pandas as pd
import pytest

from opciones import pricing, targets as tg


def test_effective_date_weekend_and_holiday():
    d = pd.to_datetime(["2024-03-02", "2024-03-03", "2024-03-29", "2024-03-28"])
    assert list(tg.effective_date(d)) == list(pd.to_datetime(["2024-03-01", "2024-03-01", "2024-03-29",
                                                               "2024-03-28"]))
    # viernes santo sin mercado pasa al jueves
    cal = pd.to_datetime(["2024-03-27", "2024-03-28", "2024-04-01"]).to_numpy().astype("datetime64[ns]")
    assert tg.effective_date(["2024-03-29"], cal)[0] == pd.Timestamp("2024-03-28")


def test_rate_interpolation_by_hand():
    curve = np.array([[0.01, 0.02, 0.03, 0.05]])
    # a mitad de camino entre 3 y 6 meses
    assert tg.interp_rate(curve, [0.375])[0] == pytest.approx(0.025)
    # plana fuera del rango
    assert tg.interp_rate(curve, [5 / 365])[0] == pytest.approx(0.01)
    assert tg.interp_rate(curve, [2.0])[0] == pytest.approx(0.05)


def test_rate_curve_forward_fill_only():
    fred = pd.DataFrame({"date": pd.to_datetime(["2024-01-02", "2024-01-03", "2024-01-04"]),
                         "dgs1mo": [5.0, np.nan, 5.2], "dgs3mo": [5.0, np.nan, 5.2],
                         "dgs6mo": [5.0, np.nan, 5.2], "dgs1": [5.0, np.nan, 5.2]})
    cur = tg.rate_curve(fred)
    assert cur.loc[1, "dgs1mo"] == pytest.approx(np.log1p(0.05))
    r = tg.risk_free(cur, pd.to_datetime(["2024-01-03"]), np.array([0.1]))
    assert r[0] == pytest.approx(np.log1p(0.05))


def test_unadjust_splits_four_to_one():
    p = pd.DataFrame({"act_symbol": "X", "date": pd.to_datetime(["2020-08-27", "2020-08-28", "2020-08-31"]),
                      "close": [125.0, 124.8, 129.0], "stock_splits": [0.0, 0.0, 4.0]})
    out = tg.unadjust_splits(p)
    assert out["close_raw"].tolist() == pytest.approx([500.0, 499.2, 129.0])
    assert out["factor"].tolist() == pytest.approx([4, 4, 1])


def test_standard_split_classification():
    assert tg.is_standard_split([2, 0.5, 1.5, 0.1, 1.388, 9.295, 1.05]).tolist() == [True, True, True, True,
                                                                                    False, False, False]


def _bs_chain(S, r, T_days, strikes, date="2024-03-01"):
    d = pd.Timestamp(date)
    exp = d + pd.Timedelta(days=T_days)
    T = T_days / 365
    rows = []
    for K in strikes:
        for is_call, cp in ((True, "Call"), (False, "Put")):
            px = float(pricing.bs_price(S, K, T, r, 0.0, 0.3, is_call))
            rows.append({"act_symbol": "X", "date": d, "expiration": exp, "strike": K, "call_put": cp,
                         "bid": px - 0.01, "ask": px + 0.01})
    return pd.DataFrame(rows)


def test_parity_spot_recovers_spot():
    r = np.log1p(0.05)
    fred = pd.DataFrame({"date": pd.to_datetime(["2024-02-29"]), **{c: [5.0] for c in tg.RATE_COLUMNS}})
    ch = pd.concat([_bs_chain(101.3, r, 14, [90, 95, 100, 105, 110]), _bs_chain(101.3, r, 42, [100])])
    sp = tg.parity_spot(ch, tg.rate_curve(fred))
    assert len(sp) == 1
    assert sp.loc[0, "spot_paridad"] == pytest.approx(101.3, abs=1e-6)
    # usa el vencimiento mas corto y 3 strikes
    assert sp.loc[0, "n_pares"] == 3
    assert sp.loc[0, "T_paridad"] == pytest.approx(14 / 365)


def test_parity_spot_ignores_zero_bid():
    r = np.log1p(0.05)
    fred = pd.DataFrame({"date": pd.to_datetime(["2024-02-29"]), **{c: [5.0] for c in tg.RATE_COLUMNS}})
    ch = _bs_chain(50.0, r, 14, [48, 50, 60])
    ch.loc[ch["strike"] == 60, "bid"] = 0.0
    sp = tg.parity_spot(ch, tg.rate_curve(fred))
    assert sp.loc[0, "n_pares"] == 2
    assert sp.loc[0, "spot_paridad"] == pytest.approx(50.0, abs=1e-6)


def test_payoff_by_hand():
    assert tg.payoff([110, 90, 100], [100, 100, 100], [True, True, True]).tolist() == [10, 0, 0]
    assert tg.payoff([110, 90, 100], [100, 100, 100], [False, False, False]).tolist() == [0, 10, 0]


def test_split_ratio_between_and_corrected_payoff():
    ev = pd.DataFrame({"act_symbol": ["X"], "date": pd.to_datetime(["2020-08-31"]), "ratio": [4.0],
                       "tipo": ["split"]})
    sym = ["X", "X", "Y"]
    start = pd.to_datetime(["2020-08-28", "2020-08-31", "2020-08-28"])
    end = pd.to_datetime(["2020-09-18", "2020-09-18", "2020-09-18"])
    ratio = tg.split_ratio_between(ev, sym, start, end)
    assert ratio.tolist() == pytest.approx([4.0, 1.0, 1.0])
    # call de strike 500 cotizado antes del split, la accion termina en 130 post split
    assert tg.payoff(130 * ratio[0], 500, True) == pytest.approx(20.0)


def test_realized_vol_alternating_returns():
    dates = pd.bdate_range("2024-01-01", periods=21)
    lr = np.where(np.arange(20) % 2 == 0, 0.01, -0.01)
    price = 100 * np.exp(np.concatenate([[0.0], np.cumsum(lr)]))
    s = pd.DataFrame({"act_symbol": "X", "date": dates, "p": price})
    cv = tg.cumulative_variance(s, "p")
    rv = tg.realized_vol(cv, ["X"], [dates[0]], [dates[-1]])
    assert rv[0] == pytest.approx(0.01 * np.sqrt(252))


def test_realized_vol_irregular_series_counts_business_days():
    # una observacion cada dos dias habiles con retorno 0.02, varianza diaria 0.0002
    dates = pd.bdate_range("2024-01-01", periods=21)[::2]
    price = 100 * np.exp(0.02 * np.arange(len(dates)))
    s = pd.DataFrame({"act_symbol": "X", "date": dates, "p": price})
    rv = tg.realized_vol(tg.cumulative_variance(s, "p"), ["X"], [dates[0]], [dates[-1]])
    assert rv[0] == pytest.approx(np.sqrt(252 * 0.02 ** 2 / 2))


def test_price_on_or_before_gap():
    s = pd.DataFrame({"act_symbol": "X", "date": pd.to_datetime(["2024-03-28", "2024-04-10"]), "v": [1.0, 2.0]})
    out = tg.price_on_or_before(s, ["X", "X", "X"], pd.to_datetime(["2024-03-29", "2024-04-05", "2024-04-10"]),
                                "v", max_gap_days=4)
    assert out["v"].tolist()[0] == 1.0
    assert np.isnan(out["v"].tolist()[1])
    assert out["v"].tolist()[2] == 2.0


def test_previous_quote_with_carry():
    k = {"act_symbol": "X", "expiration": pd.Timestamp("2024-04-19"), "strike": 100.0, "call_put": "Call"}
    carry = pd.DataFrame([{**k, "date": pd.Timestamp("2024-02-28"), "iv": 0.3}])
    month = pd.DataFrame([{**k, "date": pd.Timestamp("2024-03-04"), "iv": 0.32},
                          {**k, "strike": 105.0, "date": pd.Timestamp("2024-03-01"), "iv": 0.4},
                          {**k, "date": pd.Timestamp("2024-03-01"), "iv": 0.31}])
    prev, last = tg.previous_quote(month, carry, ["iv"])
    assert prev["iv_prev"].tolist()[0] == pytest.approx(0.31)
    assert np.isnan(prev["iv_prev"].tolist()[1])
    assert prev["iv_prev"].tolist()[2] == pytest.approx(0.3)
    assert len(last) == 2


def test_detect_splits_marks_clean_halving():
    s = pd.DataFrame({"act_symbol": "X", "date": pd.bdate_range("2024-01-01", periods=4),
                      "spot_paridad": [200.0, 202.0, 101.5, 103.0]})
    ev = tg.detect_splits(s)
    assert len(ev) == 1
    assert ev["ratio"].iloc[0] == pytest.approx(2.0)
