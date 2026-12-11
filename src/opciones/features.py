# Features de modelado, funciones puras sobre DataFrames
# Regla, todo lo que sale de cotizaciones de opciones o de la historia de la accion se toma de una fecha
# estrictamente anterior a la de la cotizacion (sufijo _prev). Lo unico del mismo dia es el spot, la HV,
# el plazo, el strike, el VIX y la tasa del cierre, que no salen del precio de la opcion que se valua

from __future__ import annotations

import numpy as np
import pandas as pd

from opciones import pricing
from opciones import targets as tg

SEED_KEY = "semilla42_opcion"  # clave de 16 caracteres del hash de muestreo
KEYS = ["act_symbol", "date", "expiration", "strike", "call_put"]

# universo decidido en el EDA
UNIVERSE = {"dte_min": 7, "dte_max": 60, "abs_log_moneyness_max": 0.30, "mid_min": 0.10,
            "tol_intrinseco": 0.005}
IV_RANGE = (0.01, 3.0)
SURFACE_DTE_TARGET = 30
EARNINGS = {"caida": np.log(0.85), "gap_max": 4, "rebote_max": 0.5, "sep_min": 30, "ciclo": 91,
            "tolerancia": 10}
STALE_MOVE = 0.10

FEATURES = [
    "log_moneyness", "otm", "mny_hv", "mny_std_prev", "T", "es_call",
    "log_hv", "log_iv_prev", "log_iv_hv_prev", "log_iv_atm_prev", "log_ivatm_hv_prev", "sonrisa_prev",
    "skew_prev", "curv_prev", "pend_plazo_prev", "dias_cot_prev",
    "spread_atm_prev", "frac_bid0_prev", "log_n_cadena_prev",
    "frec_saltos_prev", "volvol_prev", "rev_iv_prev", "log_spot",
    "dias_desde_reporte_prev", "dias_hasta_reporte_prev", "reporte_en_plazo_prev",
    "log_vix", "pend_vix", "tasa_3m",
    "enc_mid_12m_prev", "skew_rel_prev", "log_mid_s_prev", "otm_x_iv_hv_prev",
]
RIVALS = ["p_bs_hv", "p_bs_iv_prev", "p_mid"]
TARGET = "y"
# columnas que no son features, para evaluar, desglosar o valuar variantes
EXTRA = ["dte", "spot", "r", "spread_rel", "bid_s", "ask_s", "congelada", "rv_hasta_venc", "u",
         "vixcls", "log_dolar_vol_prev", "hv_vieja_prev"]


# limpieza y universo

def clean_flags(df: pd.DataFrame) -> pd.DataFrame:
    # una columna booleana por motivo de exclusion, en el orden del embudo
    S = df["spot"].to_numpy(float)
    K = df["strike"].to_numpy(float)
    is_call = (df["call_put"] == "Call").to_numpy()
    intrinsic = np.where(is_call, np.maximum(S - K, 0), np.maximum(K - S, 0))
    date = pd.to_datetime(df["date"])
    feriado = (date != pd.to_datetime(df["date_ef"])) & (date.dt.day_of_week < 5)
    evento = df["evento_corporativo"].fillna("").astype(str) != ""
    with np.errstate(invalid="ignore"):
        f = pd.DataFrame({
            "sin_pago": (df["sin_vencer"].to_numpy(bool) | ~np.isfinite(df["pago_desc"].to_numpy(float))
                         | ~(S > 0)),
            "sucia": (df["bid_cero"].to_numpy(bool) | df["cruzada"].to_numpy(bool)
                      | df["spot_discrepa"].fillna(False).to_numpy(bool) | evento.to_numpy()),
            "feriado": feriado.to_numpy(),
            "ask_bajo_intrinseco": df["ask"].to_numpy(float) < intrinsic - UNIVERSE["tol_intrinseco"] * S,
            "dte": ~df["dte"].between(UNIVERSE["dte_min"], UNIVERSE["dte_max"]).to_numpy(),
            "moneyness": ~(np.abs(df["log_moneyness"].to_numpy(float)) <= UNIVERSE["abs_log_moneyness_max"]),
            "mid": ~(df["mid"].to_numpy(float) >= UNIVERSE["mid_min"]),
        }, index=df.index)
    return f


def universe_mask(df: pd.DataFrame) -> np.ndarray:
    return ~clean_flags(df).any(axis=1).to_numpy()


def funnel(flags: pd.DataFrame) -> dict:
    # filas que quedan despues de cada filtro acumulado
    keep = np.ones(len(flags), bool)
    out = {"panel": len(flags)}
    for c in flags.columns:
        keep &= ~flags[c].to_numpy()
        out[c] = int(keep.sum())
    return out


def sample_u(df: pd.DataFrame) -> np.ndarray:
    # uniforme en [0, 1) por hash de la clave del contrato y la fecha, reproducible y anidada
    # u < f es una muestra de fraccion f, la de 1% esta dentro de la de 5%
    h = pd.util.hash_pandas_object(df[KEYS], index=False, hash_key=SEED_KEY).to_numpy()
    return (h >> np.uint64(11)).astype(np.float64) / float(2 ** 53)


# superficie de la accion por fecha, a partir de la cadena entera de ese dia

def _solve_quadratic(m: pd.DataFrame) -> pd.DataFrame:
    # minimos cuadrados de iv = a + b x + c x^2 desde las sumas de momentos, lineal si hay menos de 4 puntos
    n = m["n"].to_numpy(float)
    A = np.stack([np.stack([n, m["s1"], m["s2"]], -1), np.stack([m["s1"], m["s2"], m["s3"]], -1),
                  np.stack([m["s2"], m["s3"], m["s4"]], -1)], 1).astype(float)
    B = np.stack([m["y0"], m["y1"], m["y2"]], -1).astype(float)
    a = np.full(len(m), np.nan)
    b = np.full(len(m), np.nan)
    c = np.full(len(m), np.nan)
    quad = n >= 4
    det = np.linalg.det(A[quad]) if quad.any() else np.array([])
    okq = np.zeros(len(m), bool)
    okq[np.flatnonzero(quad)[np.abs(det) > 1e-12]] = True
    if okq.any():
        sol = np.linalg.solve(A[okq], B[okq][..., None])[..., 0]
        a[okq], b[okq], c[okq] = sol[:, 0], sol[:, 1], sol[:, 2]
    lin = ~okq & (n >= 2)
    den = n * m["s2"].to_numpy(float) - m["s1"].to_numpy(float) ** 2
    okl = lin & (np.abs(den) > 1e-12)
    s1, y0, y1 = (m[k].to_numpy(float) for k in ("s1", "y0", "y1"))
    with np.errstate(invalid="ignore", divide="ignore"):
        bl = (n * y1 - s1 * y0) / den
        al = (y0 - bl * s1) / n
    a[okl], b[okl] = al[okl], bl[okl]
    return pd.DataFrame({"a": a, "b": b, "c": c}, index=m.index)


def smile_fits(chain: pd.DataFrame) -> pd.DataFrame:
    # una fila por accion, fecha y vencimiento con nivel ATM, pendiente y curvatura de la sonrisa
    # x = log(K/S) / raiz(T) con las opciones fuera del dinero (calls arriba del spot, puts abajo)
    lm = chain["log_moneyness"].to_numpy(float)
    is_call = (chain["call_put"] == "Call").to_numpy()
    iv = chain["iv_mid"].to_numpy(float)
    ok = ((is_call == (lm >= 0)) & (chain["bid"].to_numpy(float) > 0) & (np.abs(lm) <= 0.3)
          & (iv > IV_RANGE[0]) & (iv < IV_RANGE[1]) & (chain["T"].to_numpy(float) > 0))
    c = chain.loc[ok, ["act_symbol", "date", "expiration", "dte"]].copy()
    x = lm[ok] / np.sqrt(chain["T"].to_numpy(float)[ok])
    y = iv[ok]
    c["n"] = 1.0
    c["s1"], c["s2"], c["s3"], c["s4"] = x, x ** 2, x ** 3, x ** 4
    c["y0"], c["y1"], c["y2"] = y, x * y, x ** 2 * y
    c["xmin"], c["xmax"] = x, x
    g = c.groupby(["act_symbol", "date", "expiration"], sort=False, observed=True)
    m = g[["n", "s1", "s2", "s3", "s4", "y0", "y1", "y2"]].sum()
    m["dte"] = g["dte"].first()
    m["xmin"], m["xmax"] = g["xmin"].min(), g["xmax"].max()
    fit = _solve_quadratic(m)
    # nivel ATM solo si hay strikes a los dos lados del spot, si no es extrapolacion
    fit.loc[~((m["xmin"] <= 0) & (m["xmax"] >= 0)), "a"] = np.nan
    fit.loc[~((fit["a"] > IV_RANGE[0]) & (fit["a"] < IV_RANGE[1])), "a"] = np.nan
    fit["dte"] = m["dte"]
    return fit.reset_index()


def surface_by_date(chain: pd.DataFrame) -> pd.DataFrame:
    # resumen por accion y fecha, nivel ATM a 30 dias, skew y curvatura del vencimiento mas cercano a 30 dias,
    # pendiente de plazo por 30 dias, spread relativo ATM, fraccion de bid cero y tamano de la cadena
    key = ["act_symbol", "date"]
    fits = smile_fits(chain)
    f = fits.dropna(subset=["a"]).sort_values([*key, "dte"])
    lo = f[f["dte"] <= SURFACE_DTE_TARGET].groupby(key).last()[["dte", "a"]]
    hi = f[f["dte"] >= SURFACE_DTE_TARGET].groupby(key).first()[["dte", "a"]]
    both = lo.add_suffix("_lo").join(hi.add_suffix("_hi"), how="outer")
    w = ((SURFACE_DTE_TARGET - both["dte_lo"]) / (both["dte_hi"] - both["dte_lo"])).where(
        both["dte_hi"] > both["dte_lo"], 0.0)
    atm = both["a_lo"] * (1 - w) + both["a_hi"] * w
    atm = atm.fillna(both["a_lo"]).fillna(both["a_hi"]).rename("iv_atm")
    first, last = f.groupby(key).first(), f.groupby(key).last()
    span = last["dte"] - first["dte"]
    pend = ((last["a"] - first["a"]) / span * SURFACE_DTE_TARGET).where(span >= 7).rename("pend_plazo")
    near = fits.dropna(subset=["b"]).assign(dist=lambda d: (d["dte"] - SURFACE_DTE_TARGET).abs())
    near = near.sort_values([*key, "dist"]).groupby(key).first()[["b", "c"]].rename(
        columns={"b": "skew", "c": "curv"})

    bid = chain["bid"].to_numpy(float)
    mid = chain["mid"].to_numpy(float)
    liq = chain[key].copy()
    liq["bid0"] = bid <= 0
    with np.errstate(invalid="ignore", divide="ignore"):
        sp = (chain["ask"].to_numpy(float) - bid) / mid
    atm_rows = (bid > 0) & (np.abs(chain["log_moneyness"].to_numpy(float)) <= 0.05) & (mid > 0)
    liq["sp"] = np.where(atm_rows, sp, np.nan)
    g = liq.groupby(key, sort=False)
    lq = pd.DataFrame({"spread_atm": g["sp"].median(), "frac_bid0": g["bid0"].mean(), "n_cadena": g.size()})
    out = lq.join([atm, pend, near], how="left").reset_index()
    return out


def _rolling(df: pd.DataFrame, col: str, days: int, stat: str, min_obs: int) -> np.ndarray:
    # ventana de dias corridos por accion que termina en la fila, df ordenado por accion y fecha
    r = df.groupby("act_symbol", sort=False).rolling(f"{days}D", on="date", min_periods=min_obs)[col]
    out = getattr(r, stat)().to_numpy()
    assert len(out) == len(df)
    return out


def surface_history(surf: pd.DataFrame, rev_days: int = 60, volvol_days: int = 120,
                    min_obs: int = 10) -> pd.DataFrame:
    # agrega reversion de la IV ATM contra su media de rev_days y vol de la vol (desvio de los cambios de log IV ATM)
    # cada valor usa solo fechas hasta la propia, al pegarlo a una cotizacion se toma la fecha anterior
    s = surf.sort_values(["act_symbol", "date"]).reset_index(drop=True)
    s["date"] = s["date"].astype("datetime64[ns]")
    li = np.log(s["iv_atm"])
    dli = li.groupby(s["act_symbol"]).diff()
    tmp = pd.DataFrame({"act_symbol": s["act_symbol"], "date": s["date"], "iv": s["iv_atm"], "dli": dli})
    s["rev_iv"] = li - np.log(_rolling(tmp, "iv", rev_days, "mean", min_obs))
    s["volvol"] = _rolling(tmp, "dli", volvol_days, "std", min_obs)
    # skew contra su p90 de las 250 cotizaciones anteriores de la accion (minimo 60), sin la propia
    if "skew" not in s.columns:
        return s
    g = s.groupby("act_symbol", sort=False)["skew"]
    p90 = g.transform(lambda v: v.rolling(250, min_periods=60).quantile(0.9))
    s["skew_rel"] = s["skew"] - p90.groupby(s["act_symbol"]).shift(1)
    return s


# historia de la accion, saltos con la serie de spot (Yahoo o paridad, la misma fuente para todas las acciones)

def jump_frequency(spot: pd.DataFrame, window_days: int = 365, k: float = 3.0, min_obs: int = 30) -> pd.DataFrame:
    # salto si el retorno normalizado por raiz de dias habiles supera k desvios de la ventana anterior
    # los retornos que parecen un split de manual no cuentan
    s = spot[["act_symbol", "date", "spot"]].dropna().sort_values(["act_symbol", "date"]).reset_index(drop=True)
    s = s[s["spot"] > 0].reset_index(drop=True)
    s["date"] = s["date"].astype("datetime64[ns]")
    lr = np.log(s["spot"]).groupby(s["act_symbol"]).diff()
    bd = np.busday_count(np.datetime64("2000-01-03"), s["date"].to_numpy().astype("datetime64[D]"))
    nb = pd.Series(bd).groupby(s["act_symbol"]).diff().clip(lower=1)
    split_like = tg.is_standard_split(np.exp(-lr.to_numpy())) & (np.abs(lr.to_numpy()) > np.log(1.4))
    z = (lr / np.sqrt(nb)).where(~split_like)
    tmp = pd.DataFrame({"act_symbol": s["act_symbol"], "date": s["date"], "z": z})
    sd_prev = pd.Series(_rolling(tmp, "z", window_days, "std", min_obs)).groupby(s["act_symbol"]).shift(1)
    tmp["salto"] = (z.abs() > k * sd_prev).astype(float).where(sd_prev.notna() & z.notna())
    s["frec_saltos"] = _rolling(tmp, "salto", window_days, "mean", min_obs)
    return s[["act_symbol", "date", "frec_saltos"]]


def short_long_vol(spot: pd.DataFrame, short_days: int = 14, long_days: int = 28, min_obs: int = 5) -> pd.DataFrame:
    # log de la vol realizada de las ultimas 2 semanas sobre la de las ultimas 4, con la serie de spot (hv_vieja)
    s = spot[["act_symbol", "date", "spot"]].dropna().sort_values(["act_symbol", "date"]).reset_index(drop=True)
    s = s[s["spot"] > 0].reset_index(drop=True)
    s["date"] = s["date"].astype("datetime64[ns]")
    lr = np.log(s["spot"]).groupby(s["act_symbol"]).diff()
    bd = np.busday_count(np.datetime64("2000-01-03"), s["date"].to_numpy().astype("datetime64[D]"))
    nb = pd.Series(bd).groupby(s["act_symbol"]).diff().clip(lower=1)
    split_like = tg.is_standard_split(np.exp(-lr.to_numpy())) & (np.abs(lr.to_numpy()) > np.log(1.4))
    tmp = pd.DataFrame({"act_symbol": s["act_symbol"], "date": s["date"], "r2": (lr ** 2).where(~split_like),
                        "nb": nb.where(lr.notna() & ~split_like)})
    var = {}
    for w in (short_days, long_days):
        var[w] = _rolling(tmp, "r2", w, "sum", min_obs) / _rolling(tmp, "nb", w, "sum", min_obs)
    with np.errstate(invalid="ignore", divide="ignore"):
        s["hv_vieja"] = 0.5 * np.log(var[short_days] / var[long_days])
    return s[["act_symbol", "date", "hv_vieja"]]


def expiration_sums(df: pd.DataFrame) -> pd.DataFrame:
    # sumas del universo por accion y vencimiento, precio medio y pago sobre spot, para el encoding de sobreprima
    S = df["spot"].to_numpy(float)
    t = pd.DataFrame({"act_symbol": df["act_symbol"].to_numpy(), "expiration": df["expiration"].to_numpy(),
                      "mid_s": df["mid"].to_numpy(float) / S, "pago_s": df["pago_desc"].to_numpy(float) / S})
    return t.groupby(["act_symbol", "expiration"], as_index=False).agg(
        mid_s=("mid_s", "sum"), pago_s=("pago_s", "sum"))


def premium_encoding(df: pd.DataFrame, sums: pd.DataFrame, window_days: int = 365, alpha: float = 3.0) -> np.ndarray:
    # log(precio total / pago total) de la accion en los vencimientos cumplidos en [date - window, date),
    # encogido hacia el ratio global de la misma ventana con un previo de alpha vencimientos tipicos
    s = sums.copy()
    s["expiration"] = s["expiration"].astype("datetime64[ns]")
    s = s.groupby(["act_symbol", "expiration"], as_index=False)[["mid_s", "pago_s"]].sum()
    s = s.sort_values(["act_symbol", "expiration"])
    s["n"] = 1.0
    cum = s.groupby("act_symbol")[["mid_s", "pago_s", "n"]].cumsum()
    by_sym = pd.concat([s[["act_symbol", "expiration"]], cum], axis=1).rename(columns={"expiration": "date"})
    gl = s.groupby("expiration")[["mid_s", "pago_s", "n"]].sum().sort_index().cumsum().reset_index()
    gl = gl.rename(columns={"expiration": "date"})
    q = pd.DataFrame({"act_symbol": df["act_symbol"].to_numpy(),
                      "date": pd.to_datetime(df["date"]).to_numpy("datetime64[ns]")})
    q0 = q.assign(date=q["date"] - pd.Timedelta(days=window_days))
    cols = ["mid_s", "pago_s", "n"]
    # vencimientos estrictamente anteriores a la fecha, hasta la fecha menos la ventana se resta
    a = asof_join(q, by_sym, cols)[cols].fillna(0).to_numpy()
    b = asof_join(q0, by_sym, cols)[cols].fillna(0).to_numpy()
    ga = asof_join(q, gl, cols, by=None)[cols].fillna(0).to_numpy()
    gb = asof_join(q0, gl, cols, by=None)[cols].fillna(0).to_numpy()
    m, p = a[:, 0] - b[:, 0], a[:, 1] - b[:, 1]
    gm, gp, gn = ga[:, 0] - gb[:, 0], ga[:, 1] - gb[:, 1], ga[:, 2] - gb[:, 2]
    with np.errstate(invalid="ignore", divide="ignore"):
        typical = gp / gn
        out = np.log((m + alpha * typical * gm / gp) / (p + alpha * typical))
    return np.where(gp > 0, out, np.nan)


def dollar_volume(prices: pd.DataFrame, window: int = 60, min_obs: int = 20) -> pd.DataFrame:
    # log del volumen en dolares medio de Yahoo, solo existe para acciones que siguen en Yahoo (sesgo de supervivencia)
    p = prices[["act_symbol", "date", "close", "volume"]].dropna().sort_values(["act_symbol", "date"])
    p["date"] = p["date"].astype("datetime64[ns]")
    dv = (p["close"] * p["volume"]).groupby(p["act_symbol"]).transform(
        lambda v: v.rolling(window, min_periods=min_obs).mean())
    p["log_dolar_vol"] = np.log(dv.where(dv > 0))
    return p[["act_symbol", "date", "log_dolar_vol"]].reset_index(drop=True)


# calendario de reportes inferido de la IV de la accion, solo con el pasado

def earnings_events(vh: pd.DataFrame) -> pd.DataFrame:
    # caida de log IV mayor a 15% entre cotizaciones a menos de 5 dias que no rebota en la cotizacion siguiente
    # el reporte se fecha en la caida y se conoce recien en la cotizacion siguiente (fecha_conocido)
    v = vh[["act_symbol", "date", "iv_current"]].dropna()
    v = v[v["iv_current"] > 0].sort_values(["act_symbol", "date"]).reset_index(drop=True)
    v["date"] = v["date"].astype("datetime64[ns]")
    g = v["act_symbol"]
    d = np.log(v["iv_current"]).groupby(g).diff()
    gap = v["date"].groupby(g).diff().dt.days
    d_prev, gap_prev = d.groupby(g).shift(1), gap.groupby(g).shift(1)
    date_prev = v["date"].groupby(g).shift(1)
    ev = (d_prev < EARNINGS["caida"]) & (gap_prev <= EARNINGS["gap_max"]) & (d < -EARNINGS["rebote_max"] * d_prev)
    out = pd.DataFrame({"act_symbol": g[ev], "fecha_reporte": date_prev[ev], "fecha_conocido": v.loc[ev, "date"]})
    out = out.sort_values(["act_symbol", "fecha_reporte"]).reset_index(drop=True)
    # dos caidas a menos de 30 dias son el mismo reporte, se queda la primera
    keep = np.ones(len(out), bool)
    last_sym, last_date = None, None
    for i, (sym, fd) in enumerate(zip(out["act_symbol"].to_numpy(), out["fecha_reporte"].to_numpy())):
        if sym == last_sym and (fd - last_date) / np.timedelta64(1, "D") <= EARNINGS["sep_min"]:
            keep[i] = False
            continue
        last_sym, last_date = sym, fd
    return out[keep].reset_index(drop=True)


def earnings_features(df: pd.DataFrame, events: pd.DataFrame) -> pd.DataFrame:
    # ultimo reporte conocido antes de la fecha (estricto), dias desde ese reporte, dias hasta el proximo esperado
    # (ultimo mas un ciclo de 91 dias, si ya paso con mas de 10 dias de atraso se suma otro ciclo) y si cae antes del vencimiento
    q = pd.DataFrame({"act_symbol": df["act_symbol"].to_numpy(),
                      "date": pd.to_datetime(df["date"]).to_numpy("datetime64[ns]"), "_i": np.arange(len(df))})
    ev = events.rename(columns={"fecha_conocido": "date"})[["act_symbol", "date", "fecha_reporte"]]
    ev = ev.sort_values("date")
    m = pd.merge_asof(q.sort_values("date"), ev, on="date", by="act_symbol", direction="backward",
                      allow_exact_matches=False).sort_values("_i")
    dias = ((m["date"] - m["fecha_reporte"]).dt.days).to_numpy(float)
    ciclo, tol = EARNINGS["ciclo"], EARNINGS["tolerancia"]
    k = np.maximum(1, np.ceil((dias - tol) / ciclo))
    hasta = k * ciclo - dias
    dte = df["dte"].to_numpy(float)
    en_plazo = np.where(np.isfinite(hasta), ((hasta >= -tol) & (hasta <= dte + 3)).astype(float), np.nan)
    return pd.DataFrame({"dias_desde_reporte_prev": dias, "dias_hasta_reporte_prev": hasta,
                         "reporte_en_plazo_prev": en_plazo}, index=df.index)


# mercado al cierre

def market_by_date(fred: pd.DataFrame) -> pd.DataFrame:
    # log VIX, pendiente log(VXV/VIX) y tasa a 3 meses continua, huecos con el ultimo valor conocido
    f = fred[["date", "vixcls", "vxvcls", "dgs3mo"]].sort_values("date").copy()
    f["date"] = f["date"].astype("datetime64[ns]")
    f[["vixcls", "vxvcls", "dgs3mo"]] = f[["vixcls", "vxvcls", "dgs3mo"]].ffill()
    return pd.DataFrame({"date": f["date"], "vixcls": f["vixcls"], "log_vix": np.log(f["vixcls"]),
                         "pend_vix": np.log(f["vxvcls"] / f["vixcls"]),
                         "tasa_3m": np.log1p(f["dgs3mo"] / 100)}).dropna(subset=["log_vix"])


# pegar tablas por fecha sin mirar el futuro

def asof_join(df: pd.DataFrame, table: pd.DataFrame, cols, by: str | None = "act_symbol", strict: bool = True,
              tol_days: int | None = None, suffix: str = "") -> pd.DataFrame:
    # valor de table en la ultima fecha anterior (strict) o igual a la de df, por accion si by no es None
    q = pd.DataFrame({"date": pd.to_datetime(df["date"]).to_numpy("datetime64[ns]"), "_i": np.arange(len(df))})
    if by:
        q[by] = df[by].to_numpy()
    t = table[[*([by] if by else []), "date", *cols]].copy()
    t["date"] = t["date"].astype("datetime64[ns]")
    t["_fecha_tabla"] = t["date"]
    kw = {"tolerance": pd.Timedelta(days=tol_days)} if tol_days else {}
    m = pd.merge_asof(q.sort_values("date"), t.sort_values("date"), on="date", by=by, direction="backward",
                      allow_exact_matches=not strict, **kw).sort_values("_i")
    out = m[[*cols, "_fecha_tabla"]].set_axis(df.index)
    return out.rename(columns={c: f"{c}{suffix}" for c in cols})


# features por fila

def contract_features(df: pd.DataFrame) -> pd.DataFrame:
    # del contrato y de la accion, df trae las columnas del panel mas la superficie anterior (iv_atm_prev ...)
    S = df["spot"].to_numpy(float)
    T = df["T"].to_numpy(float)
    lm = df["log_moneyness"].to_numpy(float)
    is_call = (df["call_put"] == "Call").to_numpy()
    hv = df["hv"].to_numpy(float)
    hv = np.where((hv > IV_RANGE[0]) & (hv < IV_RANGE[1]), hv, np.nan)
    ivp = df["iv_prev"].to_numpy(float)
    ivp = np.where((ivp > IV_RANGE[0]) & (ivp < IV_RANGE[1]), ivp, np.nan)
    atm = df["iv_atm_prev"].to_numpy(float)
    with np.errstate(invalid="ignore", divide="ignore"):
        out = pd.DataFrame({
            "log_moneyness": lm,
            "otm": np.where(is_call, lm, -lm),
            "mny_hv": lm / (hv * np.sqrt(T)),
            "mny_std_prev": lm / (atm * np.sqrt(T)),
            "T": T,
            "es_call": is_call.astype(float),
            "log_hv": np.log(hv),
            "log_iv_prev": np.log(ivp),
            "log_iv_hv_prev": np.log(ivp / hv),
            "log_iv_atm_prev": np.log(atm),
            "log_ivatm_hv_prev": np.log(atm / hv),
            "sonrisa_prev": np.log(ivp / atm),
            "dias_cot_prev": (pd.to_datetime(df["date"]) - pd.to_datetime(df["date_prev"])).dt.days.to_numpy(float),
            "log_spot": np.log(S),
        }, index=df.index)
    out["otm_x_iv_hv_prev"] = out["otm"] * out["log_iv_hv_prev"]
    if {"bid_prev", "ask_prev", "spot_prev"} <= set(df.columns):
        with np.errstate(invalid="ignore", divide="ignore"):
            mp = (df["bid_prev"].to_numpy(float) + df["ask_prev"].to_numpy(float)) / 2
            out["log_mid_s_prev"] = np.log(np.where(mp > 0, mp, np.nan) / df["spot_prev"].to_numpy(float))
    return out


def rival_columns(df: pd.DataFrame) -> pd.DataFrame:
    # target, rivales y precios del mismo dia sobre spot, nunca features
    S = df["spot"].to_numpy(float)
    mid = df["mid"].to_numpy(float)
    with np.errstate(invalid="ignore", divide="ignore"):
        return pd.DataFrame({
            "y": df["pago_desc"].to_numpy(float) / S,
            "p_bs_hv": df["bs_hv"].to_numpy(float) / S,
            "p_bs_iv_prev": df["bs_iv_prev"].to_numpy(float) / S,
            "p_mid": mid / S,
            "bid_s": df["bid"].to_numpy(float) / S,
            "ask_s": df["ask"].to_numpy(float) / S,
            "spread_rel": (df["ask"].to_numpy(float) - df["bid"].to_numpy(float)) / mid,
        }, index=df.index)


def stale_flag(df: pd.DataFrame) -> np.ndarray:
    # bid y ask identicos a la cotizacion anterior aunque la accion se movio lo suficiente para cambiar el precio
    same = (df["bid"].to_numpy(float) == df["bid_prev"].to_numpy(float)) & (
        df["ask"].to_numpy(float) == df["ask_prev"].to_numpy(float))
    move = np.abs(df["delta"].to_numpy(float) * (df["spot"].to_numpy(float) - df["spot_prev"].to_numpy(float)))
    return same & (move > STALE_MOVE)


# variante de vol efectiva, el modelo predice log(rv / hv) y el precio sale de BS con esa vol (sin drift)

def vol_target(df: pd.DataFrame) -> np.ndarray:
    rv = df["rv_hasta_venc"].to_numpy(float)
    with np.errstate(invalid="ignore", divide="ignore"):
        z = np.log(rv) - df["log_hv"].to_numpy(float)
    return np.where(rv > 0, z, np.nan)


def price_from_vol(df: pd.DataFrame, z) -> np.ndarray:
    # precio sobre spot con BS, sigma = hv * exp(z), q = 0 como en el panel
    sigma = np.exp(df["log_hv"].to_numpy(float) + np.asarray(z, dtype=float))
    with np.errstate(invalid="ignore", divide="ignore"):
        return pricing.bs_price(1.0, df["strike"].to_numpy(float) / df["spot"].to_numpy(float),
                                   df["T"].to_numpy(float), df["r"].to_numpy(float), 0.0, sigma,
                                   df["es_call"].to_numpy(float) > 0.5)
