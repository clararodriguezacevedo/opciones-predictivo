# Cada check tiene que encontrar el leakage plantado y no quejarse en el caso limpio

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold, cross_val_score
from sklearn.preprocessing import StandardScaler

from opciones import leakage as lk


@pytest.fixture
def quotes():
    rng = np.random.default_rng(0)
    n_sym, n_days, n_k = 20, 30, 5
    sym = np.repeat([f"S{i}" for i in range(n_sym)], n_days * n_k)
    date = np.tile(np.repeat(pd.date_range("2024-01-01", periods=n_days), n_k), n_sym)
    strike = np.tile(np.arange(n_k), n_sym * n_days)
    hv = rng.uniform(0.1, 0.6, len(sym))
    iv = hv + rng.normal(0, 0.05, len(sym))
    return pd.DataFrame({"act_symbol": sym, "date": date, "strike": strike, "hv_20": hv,
                         "moneyness": rng.normal(0, 0.1, len(sym)), "iv_target": iv})


def errors(issues):
    return [i for i in issues if i.severity == "error"]


def test_forbidden_catches_same_day_quote_columns():
    feats = ["bid", "ask", "vol", "delta", "iv_current", "mid_price", "call_iv", "act_symbol", "iv_target"]
    msgs = " ".join(str(i) for i in lk.check_forbidden_features(feats, target="iv_target"))
    for f in feats:
        assert f in msgs


def test_forbidden_accepts_lagged_and_legit():
    clean = ["hv_20", "rv_60", "spot", "underlying_price", "moneyness", "dte", "iv_prev", "mid_lag1", "vix"]
    assert errors(lk.check_forbidden_features(clean)) == []
    assert errors(lk.check_forbidden_features(["bid_ratio"], allow=["bid_ratio"])) == []


def test_group_and_temporal_split():
    assert errors(lk.check_group_disjoint(["A", "B"], ["B", "C"]))
    assert lk.check_group_disjoint(["A"], ["C"]) == []
    assert errors(lk.check_temporal_split(["2024-01-01", "2024-02-01"], ["2024-02-01"]))
    assert lk.check_temporal_split(["2024-01-01"], ["2024-01-03"], gap_days=1) == []
    assert errors(lk.check_folds_disjoint(["A", "A", "B"], [0, 1, 1]))


def test_row_overlap(quotes):
    assert errors(lk.check_row_overlap(quotes.iloc[:100], quotes.iloc[90:200]))
    assert lk.check_row_overlap(quotes.iloc[:100], quotes.iloc[100:200]) == []


def test_lagged_target_flags_future_and_same_day_but_not_past(quotes):
    key = ["act_symbol", "strike"]
    d = quotes.sort_values([*key, "date"]).copy()
    d["iv_next"] = d.groupby(key)["iv_target"].shift(-1)
    d["iv_copy"] = d["iv_target"]
    d["iv_prev"] = d.groupby(key)["iv_target"].shift(1)
    msgs = " ".join(map(str, lk.check_lagged_target(d, "iv_target", ["iv_next", "iv_copy", "iv_prev", "hv_20"],
                                                    key, "date")))
    assert "iv_next" in msgs and "iv_copy" in msgs
    assert "iv_prev" not in msgs and "hv_20" not in msgs


def test_target_proxy_and_single_feature_power(quotes):
    X = quotes[["hv_20", "moneyness"]].copy()
    X["leak"] = quotes["iv_target"] * 2 + 1
    y = quotes["iv_target"]
    assert [i.message.split()[0] for i in lk.check_target_proxies(X, y)] == ["leak"]
    X2 = quotes[["moneyness"]].copy()
    X2["nonmono"] = np.where(y > y.median(), y, y + 100)
    msgs = " ".join(map(str, lk.check_single_feature_power(X2, y, quotes["act_symbol"])))
    assert "nonmono" in msgs and "moneyness" not in msgs


def test_fitted_on_detects_scaler_fit_on_all(quotes):
    X = quotes[["hv_20", "moneyness"]]
    tr = X.iloc[:1000]
    good = StandardScaler().fit(tr)
    bad = StandardScaler().fit(X)
    assert lk.check_fitted_on(good, tr) == []
    assert errors(lk.check_fitted_on(bad, tr))


def test_permutation_canary(quotes):
    X = quotes[["hv_20", "moneyness"]]

    def fit_score(X, y, g):
        return cross_val_score(Ridge(), X, y, groups=g, cv=GroupKFold(5), scoring="r2").mean()

    issues, scores = lk.permutation_canary(fit_score, X, quotes["iv_target"], quotes["act_symbol"])
    assert issues == [] and max(scores) < 0.05
    with pytest.raises(lk.LeakageError):
        lk.assert_clean([lk.Issue("x", "error", "y")])
