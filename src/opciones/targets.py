# Capa de target, precio de la accion, tasas, pago al vencimiento y volatilidad realizada
# Es el unico modulo que mira el futuro a proposito (precio al vencimiento), la auditoria lo exime
# Convenciones, T en anios de 365 dias, tasas continuas en decimal, una fecha sin mercado es foto del ultimo dia habil

from __future__ import annotations

import numpy as np
import pandas as pd

from opciones import pricing

DAYS_YEAR = 365.0
TRADING_DAYS = 252
RATE_COLUMNS = ("dgs1mo", "dgs3mo", "dgs6mo", "dgs1")
RATE_TENORS = np.array([1 / 12, 0.25, 0.5, 1.0])
CHAIN_KEYS = ["act_symbol", "expiration", "strike", "call_put"]
# splits de manual, el resto de los ajustes de Yahoo son escisiones o dividendos en acciones
STANDARD_SPLITS = (2, 3, 4, 5, 6, 7, 8, 10, 15, 20, 25, 30, 40, 50, 100, 1.5, 1.25, 2.5)


def trading_calendar(prices: pd.DataFrame) -> np.ndarray:
    # dias con mercado abierto, la union de las fechas de Yahoo
    return np.sort(pd.to_datetime(prices["date"]).astype("datetime64[ns]").unique().to_numpy())


def effective_date(dates, calendar: np.ndarray | None = None) -> pd.Series:
    # la foto de un dia sin mercado (fin de semana o feriado) es la del ultimo dia habil anterior
    d = pd.to_datetime(pd.Series(dates)).astype("datetime64[ns]").reset_index(drop=True)
    if calendar is None:
        dow = d.dt.day_of_week
        back = np.where(dow == 5, 1, np.where(dow == 6, 2, 0))
        return d - pd.to_timedelta(back, unit="D")
    i = np.searchsorted(calendar, d.to_numpy(), side="right") - 1
    return pd.Series(calendar[np.clip(i, 0, None)], name=d.name)


def year_fraction(date, expiration) -> np.ndarray:
    return ((pd.to_datetime(expiration) - pd.to_datetime(date)) / pd.Timedelta(days=1)).to_numpy(float) / DAYS_YEAR


# tasas

def rate_curve(fred: pd.DataFrame) -> pd.DataFrame:
    # curva diaria en tasa continua, feriados con el ultimo dato anterior (solo hacia adelante)
    cur = fred[["date", *RATE_COLUMNS]].sort_values("date").copy()
    cur["date"] = pd.to_datetime(cur["date"]).astype("datetime64[ns]")
    cur[list(RATE_COLUMNS)] = np.log1p(cur[list(RATE_COLUMNS)].ffill() / 100)
    return cur.dropna(subset=list(RATE_COLUMNS)).reset_index(drop=True)


def interp_rate(curve_values: np.ndarray, T) -> np.ndarray:
    # interpolacion lineal en el plazo, plana fuera del rango de 1 mes a 1 anio
    T = np.clip(np.asarray(T, dtype=float), RATE_TENORS[0], RATE_TENORS[-1])
    i = np.clip(np.searchsorted(RATE_TENORS, T, side="right") - 1, 0, len(RATE_TENORS) - 2)
    w = (T - RATE_TENORS[i]) / (RATE_TENORS[i + 1] - RATE_TENORS[i])
    rows = np.arange(len(T))
    return curve_values[rows, i] * (1 - w) + curve_values[rows, i + 1] * w


def risk_free(curve: pd.DataFrame, dates, T) -> np.ndarray:
    # tasa al plazo T con la curva del ultimo dia habil con dato hasta la fecha
    q = pd.DataFrame({"date": pd.to_datetime(pd.Series(dates)).astype("datetime64[ns]").to_numpy(),
                      "_i": np.arange(len(T))})
    m = pd.merge_asof(q.sort_values("date"), curve, on="date", direction="backward").sort_values("_i")
    return interp_rate(m[list(RATE_COLUMNS)].to_numpy(float), T)


# precios de Yahoo

def unadjust_splits(prices: pd.DataFrame) -> pd.DataFrame:
    # Yahoo ajusta close por splits posteriores, factor es el producto de los splits despues de la fecha
    # close_raw es el precio que se veia ese dia, comparable con los strikes de la cadena
    p = prices.sort_values(["act_symbol", "date"]).reset_index(drop=True).copy()
    ratio = p["stock_splits"].where(p["stock_splits"] > 0, 1.0)
    lr = np.log(ratio)
    total = lr.groupby(p["act_symbol"]).transform("sum")
    p["factor"] = np.exp(total - lr.groupby(p["act_symbol"]).cumsum())
    p["close_raw"] = p["close"] * p["factor"]
    return p


def is_standard_split(ratio) -> np.ndarray:
    r = np.asarray(ratio, dtype=float)
    inv = np.where(r > 0, 1 / np.where(r > 0, r, 1), np.nan)
    std = np.asarray(STANDARD_SPLITS, dtype=float)
    near = lambda x: np.any(np.abs(x[..., None] / std - 1) < 0.01, axis=-1)  # noqa: E731
    return near(r) | near(inv)


def trailing_dividend_yield(prices: pd.DataFrame, window_days: int = 365) -> pd.Series:
    # dividendos de los ultimos 12 meses sobre el precio, ambos en la misma escala ajustada
    p = prices.sort_values(["act_symbol", "date"])
    s = p.set_index("date").groupby("act_symbol")["dividends"].rolling(f"{window_days}D").sum()
    s = s.reset_index(level=0, drop=True).to_numpy()
    y = s / p["close"].to_numpy()
    return pd.Series(np.log1p(y), index=p.index).reindex(prices.index)


# precio por paridad put call

def chain_pairs(chain: pd.DataFrame) -> pd.DataFrame:
    # una fila por accion, fecha, vencimiento y strike con mid de call y put, solo pares con bid positivo
    ok = (chain["bid"] > 0) & (chain["ask"] >= chain["bid"])
    c = chain.loc[ok, ["act_symbol", "date", "expiration", "strike", "call_put", "bid", "ask"]]
    c = c.assign(mid=(c["bid"] + c["ask"]) / 2)
    idx = ["act_symbol", "date", "expiration", "strike"]
    calls = c[c["call_put"] == "Call"].set_index(idx)["mid"].rename("call")
    puts = c[c["call_put"] == "Put"].set_index(idx)["mid"].rename("put")
    return pd.concat([calls, puts], axis=1, join="inner").reset_index()


def parity_spot(chain: pd.DataFrame, curve: pd.DataFrame, calendar: np.ndarray | None = None,
                n_strikes: int = 3, min_dte: int = 1) -> pd.DataFrame:
    # S = C - P + K e^{-rT}, ignora dividendos (da S menos el valor presente de los dividendos hasta T)
    # usa el vencimiento mas corto y los n strikes con |C - P| mas chico, mediana entre ellos
    pr = chain_pairs(chain)
    pr["date_ef"] = effective_date(pr["date"], calendar).to_numpy()
    pr["T"] = year_fraction(pr["date_ef"], pr["expiration"])
    pr = pr[pr["T"] * DAYS_YEAR >= min_dte]
    first = pr.groupby(["act_symbol", "date"])["expiration"].transform("min")
    pr = pr[pr["expiration"] == first].copy()
    pr["r"] = risk_free(curve, pr["date_ef"], pr["T"].to_numpy())
    pr["s_k"] = pr["call"] - pr["put"] + pr["strike"] * np.exp(-pr["r"] * pr["T"])
    pr["gap"] = (pr["call"] - pr["put"]).abs()
    pr = pr.sort_values(["act_symbol", "date", "gap"])
    top = pr.groupby(["act_symbol", "date"], sort=False).head(n_strikes)
    g = top.groupby(["act_symbol", "date"])
    out = g.agg(date_ef=("date_ef", "first"), spot_paridad=("s_k", "median"), s_min=("s_k", "min"),
                s_max=("s_k", "max"), n_pares=("s_k", "size"), exp_paridad=("expiration", "first"),
                T_paridad=("T", "first"))
    out["disp_paridad"] = (out["s_max"] - out["s_min"]) / out["spot_paridad"]
    # con quotes malos la paridad puede dar negativa
    out.loc[out["spot_paridad"] <= 0, "spot_paridad"] = np.nan
    return out.drop(columns=["s_min", "s_max"]).reset_index()


# eventos corporativos, una fila por accion y fecha desde la que rige el cambio
# ratio es acciones nuevas por accion vieja, el precio se divide por ratio (split 4 a 1 es ratio 4)

def yahoo_events(prices: pd.DataFrame) -> pd.DataFrame:
    ev = prices.loc[prices["stock_splits"] > 0, ["act_symbol", "date", "stock_splits"]]
    ev = ev.rename(columns={"stock_splits": "ratio"}).reset_index(drop=True)
    ev["tipo"] = np.where(is_standard_split(ev["ratio"]), "split", "ajuste")
    return ev


def detect_splits(spot: pd.DataFrame, value: str = "spot_paridad", tol: float = 0.06,
                  min_jump: float = 1.4) -> pd.DataFrame:
    # salto del precio por paridad entre fechas consecutivas que cae cerca de un ratio de split de manual
    # contra los splits de Yahoo acierta poco (muchas subas y caidas fuertes caen cerca de 1.5 o 2), solo sirve de marca
    s = spot[["act_symbol", "date", value]].dropna().sort_values(["act_symbol", "date"])
    jump = s.groupby("act_symbol")[value].shift(1) / s[value]
    r = jump.to_numpy(float)
    std = np.asarray(STANDARD_SPLITS, dtype=float)
    cand = np.concatenate([std, 1 / std])
    with np.errstate(invalid="ignore"):
        k = np.nanargmin(np.abs(np.where(np.isfinite(r), r, 1)[:, None] / cand - 1), axis=1)
        near = np.abs(r / cand[k] - 1) < tol
        big = (r > min_jump) | (r < 1 / min_jump)
    hit = near & big
    return pd.DataFrame({"act_symbol": s["act_symbol"].to_numpy()[hit], "date": s["date"].to_numpy()[hit],
                         "ratio": cand[k][hit], "salto": r[hit], "tipo": "salto_sospechoso"})


def event_log_ratio(events: pd.DataFrame, symbols, dates) -> np.ndarray:
    # suma de log ratios de los eventos con fecha menor o igual a la dada, por accion
    q = pd.DataFrame({"act_symbol": np.asarray(symbols),
                      "date": pd.to_datetime(pd.Series(dates)).astype("datetime64[ns]").to_numpy(),
                      "_i": np.arange(len(dates))})
    if events is None or events.empty:
        return np.zeros(len(q))
    ev = events.sort_values(["act_symbol", "date"]).copy()
    ev["date"] = pd.to_datetime(ev["date"]).astype("datetime64[ns]")
    ev["cl"] = np.log(ev["ratio"]).groupby(ev["act_symbol"]).cumsum()
    ev = ev.groupby(["act_symbol", "date"], as_index=False)["cl"].last()
    m = pd.merge_asof(q.sort_values("date"), ev.sort_values("date"), on="date", by="act_symbol",
                      direction="backward").sort_values("_i")
    return m["cl"].fillna(0.0).to_numpy()


def split_ratio_between(events: pd.DataFrame, symbols, start, end) -> np.ndarray:
    # producto de los ratios de los eventos en (start, end], 1 si no hubo
    return np.exp(event_log_ratio(events, symbols, end) - event_log_ratio(events, symbols, start))


# pago y volatilidad realizada

def payoff(S_T, K, is_call) -> np.ndarray:
    S_T, K = np.asarray(S_T, dtype=float), np.asarray(K, dtype=float)
    return np.where(np.asarray(is_call, dtype=bool), np.maximum(S_T - K, 0.0), np.maximum(K - S_T, 0.0))


def price_on_or_before(series: pd.DataFrame, symbols, dates, value: str, max_gap_days: int = 4,
                       extra=()) -> pd.DataFrame:
    # ultimo valor de la serie (act_symbol, date, value) en o antes de la fecha, NaN si el hueco es mayor
    q = pd.DataFrame({"act_symbol": np.asarray(symbols),
                      "date": pd.to_datetime(pd.Series(dates)).astype("datetime64[ns]").to_numpy(),
                      "_i": np.arange(len(dates))})
    s = series[["act_symbol", "date", value, *extra]].rename(columns={"date": "date_obs"})
    s["date_obs"] = s["date_obs"].astype("datetime64[ns]")
    s["date"] = s["date_obs"]
    m = pd.merge_asof(q.sort_values("date"), s.sort_values("date"), on="date", by="act_symbol",
                      direction="backward").sort_values("_i")
    gap = (m["date"] - m["date_obs"]).dt.days
    far = (gap > max_gap_days).to_numpy()
    out = {value: np.where(far, np.nan, m[value].to_numpy(float)), "date_obs": m["date_obs"].to_numpy(),
           "gap_dias": gap.to_numpy()}
    for c in extra:
        out[c] = np.where(far, None, m[c].to_numpy(object))
    return pd.DataFrame(out)


def price_series(prices: pd.DataFrame, spot: pd.DataFrame, events: pd.DataFrame) -> pd.DataFrame:
    # serie de precios por accion y dia habil, Yahoo desajustado donde hay y paridad donde no
    # precio_raw es comparable con los strikes de ese dia, precio_adj esta llevado a la escala de hoy por splits
    y = prices[["act_symbol", "date", "close_raw"]].rename(columns={"close_raw": "precio_raw"}).assign(fuente="yahoo")
    p = spot.loc[spot["spot_paridad"] > 0, ["act_symbol", "date_ef", "spot_paridad"]]
    p = p.rename(columns={"date_ef": "date", "spot_paridad": "precio_raw"}).drop_duplicates(
        ["act_symbol", "date"], keep="last").assign(fuente="paridad")
    p = p.merge(y[["act_symbol", "date"]].assign(_y=True), on=["act_symbol", "date"], how="left")
    p = p[p["_y"].isna()].drop(columns="_y")
    s = pd.concat([y, p], ignore_index=True)
    s["date"] = s["date"].astype("datetime64[ns]")
    s = s.sort_values(["act_symbol", "date"]).reset_index(drop=True)
    cl = event_log_ratio(events, s["act_symbol"], s["date"])
    total = np.zeros(len(s))
    if events is not None and not events.empty:
        tot = np.log(events["ratio"]).groupby(events["act_symbol"]).sum()
        total = s["act_symbol"].map(tot).fillna(0.0).to_numpy()
    s["precio_adj"] = s["precio_raw"] / np.exp(total - cl)
    return s


def cumulative_variance(series: pd.DataFrame, value: str) -> pd.DataFrame:
    # suma acumulada de retornos log al cuadrado y dias habiles transcurridos, por accion
    # con series irregulares un retorno que cubre varios dias cuenta todos esos dias habiles
    s = series[["act_symbol", "date", value]].dropna().sort_values(["act_symbol", "date"]).copy()
    s["date"] = s["date"].astype("datetime64[ns]")
    lr = np.log(s[value]).groupby(s["act_symbol"]).diff()
    s["cum_r2"] = (lr ** 2).fillna(0.0).groupby(s["act_symbol"]).cumsum()
    s["bd"] = np.busday_count(np.datetime64("2000-01-03"), s["date"].to_numpy().astype("datetime64[D]"))
    return s[["act_symbol", "date", "cum_r2", "bd"]]


def realized_vol(cumvar: pd.DataFrame, symbols, start, end, max_gap_days: int = 4) -> np.ndarray:
    # volatilidad realizada anualizada entre start y end (retornos en (start, end]), sin restar la media
    a = price_on_or_before(cumvar.assign(v=cumvar["cum_r2"]), symbols, start, "v", max_gap_days)
    b = price_on_or_before(cumvar.assign(v=cumvar["cum_r2"]), symbols, end, "v", max_gap_days)
    bd = cumvar[["act_symbol", "date", "bd"]]
    da = price_on_or_before(bd, symbols, start, "bd", max_gap_days)["bd"].to_numpy(float)
    db = price_on_or_before(bd, symbols, end, "bd", max_gap_days)["bd"].to_numpy(float)
    n = db - da
    with np.errstate(invalid="ignore", divide="ignore"):
        rv = np.sqrt(TRADING_DAYS * (b["v"].to_numpy(float) - a["v"].to_numpy(float)) / n)
    return np.where(n > 0, rv, np.nan)


def previous_quote(month: pd.DataFrame, carry: pd.DataFrame | None, cols) -> tuple[pd.DataFrame, pd.DataFrame]:
    # valor de cols en la cotizacion anterior del mismo contrato, carry trae la ultima del mes previo
    cols = list(cols)
    cur = month[CHAIN_KEYS + ["date", *cols]].assign(_cur=True, _i=np.arange(len(month)))
    both = cur if carry is None else pd.concat([carry.assign(_cur=False, _i=-1), cur], ignore_index=True)
    both = both.sort_values(CHAIN_KEYS + ["date"])
    g = both.groupby(CHAIN_KEYS, sort=False, observed=True)
    prev = g[["date", *cols]].shift(1)
    prev.columns = ["date_prev", *[f"{c}_prev" for c in cols]]
    prev = prev[both["_cur"].to_numpy()].set_axis(both.loc[both["_cur"], "_i"].to_numpy()).sort_index()
    last = both.drop_duplicates(CHAIN_KEYS, keep="last")
    return prev.reset_index(drop=True), last[CHAIN_KEYS + ["date", *cols]].reset_index(drop=True)


def bs(S, K, T, r, q, sigma, is_call) -> np.ndarray:
    with np.errstate(invalid="ignore", divide="ignore"):
        return pricing.bs_price(S, K, T, r, q, sigma, is_call)
