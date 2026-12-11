# Features extra para el modelo de vol efectiva, busqueda nocturna (agente features)
# Regla, lo que sale de la accion (spot y HV) puede usar el cierre del mismo dia, lo que sale de opciones
# (IV, superficie, reportes inferidos de la IV) se toma de una fecha estrictamente anterior y lo que sale
# del pago (encoding de error de vol) solo de vencimientos estrictamente anteriores a la fecha

from __future__ import annotations

import numpy as np
import pandas as pd

from opciones import data
from opciones import features as ft
from opciones import targets as tg

TOL_DAYS = 14
BD0 = np.datetime64("2000-01-03")
# ventanas en dias corridos que equivalen a 5, 10, 21, 63, 126 y 252 ruedas
RV_WINDOWS = {5: 7, 10: 14, 21: 30, 63: 91, 126: 182, 252: 365}
GARCH_FIT_END = "2021-06-30"
NYSE_HOLIDAYS = [
    "2019-01-01", "2019-01-21", "2019-02-18", "2019-04-19", "2019-05-27", "2019-07-04", "2019-09-02", "2019-11-28",
    "2019-12-25", "2020-01-01", "2020-01-20", "2020-02-17", "2020-04-10", "2020-05-25", "2020-07-03", "2020-09-07",
    "2020-11-26", "2020-12-25", "2021-01-01", "2021-01-18", "2021-02-15", "2021-04-02", "2021-05-31", "2021-07-05",
    "2021-09-06", "2021-11-25", "2021-12-24", "2022-01-17", "2022-02-21", "2022-04-15", "2022-05-30", "2022-06-20",
    "2022-07-04", "2022-09-05", "2022-11-24", "2022-12-26", "2023-01-02", "2023-01-16", "2023-02-20", "2023-04-07",
    "2023-05-29", "2023-06-19", "2023-07-04", "2023-09-04", "2023-11-23", "2023-12-25", "2024-01-01", "2024-01-15",
    "2024-02-19", "2024-03-29", "2024-05-27", "2024-06-19", "2024-07-04", "2024-09-02", "2024-11-28", "2024-12-25",
    "2025-01-01", "2025-01-09", "2025-01-20", "2025-02-17", "2025-04-18", "2025-05-26", "2025-06-19", "2025-07-04",
    "2025-09-01", "2025-11-27", "2025-12-25", "2026-01-01", "2026-01-19", "2026-02-16", "2026-04-03", "2026-05-25",
    "2026-06-19", "2026-07-03", "2026-09-07", "2026-11-26", "2026-12-25"]


def _rolling(df, col, days, stat, min_obs):
    r = df.groupby("act_symbol", sort=False).rolling(f"{days}D", on="date", min_periods=min_obs)[col]
    out = getattr(r, stat)().to_numpy()
    assert len(out) == len(df)
    return out


def returns(spot: pd.DataFrame) -> pd.DataFrame:
    # retorno log normalizado por raiz de ruedas, sin los que parecen split, winsorizado en 40% diario
    s = spot[["act_symbol", "date", "spot"]].dropna()
    s = s[s["spot"] > 0].sort_values(["act_symbol", "date"]).reset_index(drop=True)
    s["date"] = s["date"].astype("datetime64[ns]")
    g = s["act_symbol"]
    lr = np.log(s["spot"]).groupby(g).diff()
    bd = np.busday_count(BD0, s["date"].to_numpy().astype("datetime64[D]"))
    nb = pd.Series(bd).groupby(g).diff().clip(lower=1)
    split_like = tg.is_standard_split(np.exp(-lr.to_numpy())) & (np.abs(lr.to_numpy()) > np.log(1.4))
    lr = lr.where(~split_like)
    s["lr"] = lr.clip(-0.4 * np.sqrt(nb), 0.4 * np.sqrt(nb))
    s["nb"] = nb.where(s["lr"].notna())
    s["z"] = s["lr"] / np.sqrt(s["nb"])
    s["log_s"] = np.log(s["spot"])
    s["bd"] = bd
    return s


def market_return(r: pd.DataFrame, min_stocks: int = 200) -> pd.DataFrame:
    # mediana de los retornos normalizados de todas las acciones en cada fecha
    m = r.groupby("date")["z"].agg(["median", "count"])
    m = m[m["count"] >= min_stocks]["median"].rename("z_mkt")
    return m.reset_index()


def spot_table(spot: pd.DataFrame) -> pd.DataFrame:
    # una fila por accion y fecha con vols realizadas, momentos, drawdown, momentum, beta y GARCH
    r = returns(spot)
    r["r2"] = r["lr"] ** 2
    r["dn2"] = np.where(r["lr"] < 0, r["r2"], 0.0)
    r.loc[r["lr"].isna(), "dn2"] = np.nan
    out = r[["act_symbol", "date"]].copy()
    var = {}
    for n, days in RV_WINDOWS.items():
        mo = max(3, n // 3)
        var[n] = _rolling(r, "r2", days, "sum", mo) / _rolling(r, "nb", days, "sum", mo)
        out[f"log_rv{n}"] = 0.5 * np.log(252 * var[n])
    out["semi_dn63"] = _rolling(r, "dn2", 91, "sum", 20) / _rolling(r, "r2", 91, "sum", 20)
    out["skew126"] = _rolling(r, "z", 182, "skew", 40)
    out["kurt126"] = _rolling(r, "z", 182, "kurt", 40)
    out["max_abs_z21"] = _rolling(r.assign(az=r["z"].abs()), "az", 30, "max", 5) / np.sqrt(var[63])
    out["drawdown63"] = r["log_s"].to_numpy() - _rolling(r, "log_s", 91, "max", 5)
    for n, days in [(1, 1), (5, 7), (21, 30)]:
        lag = pd.merge_asof(r[["date", "act_symbol"]].assign(date=r["date"] - pd.Timedelta(days=days), _i=np.arange(len(r)))
                            .sort_values("date"), r[["act_symbol", "date", "log_s"]].sort_values("date"), on="date",
                            by="act_symbol", direction="backward", tolerance=pd.Timedelta(days=days + 7)
                            ).sort_values("_i")["log_s"].to_numpy()
        out[f"ret{n}"] = r["log_s"].to_numpy() - lag
    # beta a la mediana del mercado, 252 ruedas
    r = r.merge(market_return(r), on="date", how="left")
    r["zm"] = r["z"] * r["z_mkt"]
    r["m2"] = r["z_mkt"] ** 2
    r.loc[r["z"].isna(), ["zm", "m2"]] = np.nan
    cov = _rolling(r, "zm", 365, "mean", 60)
    vm = _rolling(r, "m2", 365, "mean", 60)
    vs = _rolling(r.assign(z2=r["z"] ** 2), "z2", 365, "mean", 60)
    with np.errstate(invalid="ignore", divide="ignore"):
        out["beta"] = cov / vm
        out["r2_mkt"] = np.clip(cov ** 2 / (vm * vs), 0, 1)
    g = garch_states(r)
    out = out.merge(g, on=["act_symbol", "date"], how="left")
    out.attrs["garch"] = g.attrs["garch"]
    return out


def _garch_path(z2: np.ndarray, vlr: np.ndarray, a: float, b: float, init: np.ndarray | None = None):
    # h[t] varianza esperada para el retorno de la fecha t con informacion hasta t - 1, columnas son acciones
    # en fechas sin dato la accion conserva su estado, hn[t] es el estado despues de ver la fecha t
    init = vlr if init is None else init
    w = 1 - a - b
    h = np.full(z2.shape, np.nan)
    hn = np.full(z2.shape, np.nan)
    cur = np.full(z2.shape[1], np.nan)
    for t in range(z2.shape[0]):
        cur = np.where(np.isnan(cur), init[t], cur)
        h[t] = cur
        nxt = a * z2[t] + b * cur
        if w > 0:
            nxt = nxt + w * vlr[t]
        cur = np.where(~np.isnan(nxt), nxt, cur)
        hn[t] = cur
    return h, hn


def garch_states(r: pd.DataFrame, a: float | None = None, b: float | None = None) -> pd.DataFrame:
    # GARCH(1,1) con varianza objetivo igual a la varianza de las ultimas 252 ruedas de la accion (ex ante)
    # alfa y beta comunes a todas las acciones, por maxima verosimilitud con datos hasta GARCH_FIT_END
    r = r[["act_symbol", "date", "z"]].copy()
    r["z2"] = r["z"] ** 2
    r["vlr"] = _rolling(r, "z2", 365, "mean", 40)
    di, dates = pd.factorize(r["date"], sort=True)
    si, syms = pd.factorize(r["act_symbol"], sort=True)
    shape = (len(dates), len(syms))
    zz = np.full(shape, np.nan)
    zz[di, si] = r["z2"].to_numpy(float)
    vl = np.full(shape, np.nan)
    vl[di, si] = r["vlr"].to_numpy(float)
    vl = pd.DataFrame(vl).ffill().to_numpy()
    vlr_prev = np.vstack([np.full((1, shape[1]), np.nan), vl[:-1]])
    if a is None:
        fit = np.asarray(dates <= pd.Timestamp(GARCH_FIT_END))
        best = (-np.inf, None)
        for aa in [0.03, 0.05, 0.08, 0.11, 0.15]:
            for pp in [0.90, 0.95, 0.97, 0.985, 0.995]:
                h, _ = _garch_path(zz[fit], vlr_prev[fit], aa, pp - aa)
                ok = ~np.isnan(zz[fit]) & (h > 0)
                ll = -np.mean(np.log(h[ok]) + zz[fit][ok] / h[ok])
                if ll > best[0]:
                    best = (ll, (aa, pp - aa))
        a, b = best[1]
    _, hn = _garch_path(zz, vlr_prev, a, b)
    lam = 0.94
    _, ew = _garch_path(zz, vlr_prev, 1 - lam, lam)
    st = pd.DataFrame({"act_symbol": r["act_symbol"].to_numpy(), "date": r["date"].to_numpy(),
                       "garch_h1": hn[di, si], "garch_vlr": vl[di, si], "ewma_var": ew[di, si]})
    st.attrs["garch"] = {"alfa": float(a), "beta": float(b)}
    return st


def surface_table() -> pd.DataFrame:
    # cambios de la IV ATM en 1 y 5 cotizaciones y nivel relativo al mercado, todo de la propia fecha de la superficie
    s = data.load_surface()[["act_symbol", "date", "iv_atm", "skew", "pend_plazo"]].copy()
    s["date"] = s["date"].astype("datetime64[ns]")
    s = s.sort_values(["act_symbol", "date"]).reset_index(drop=True)
    li = np.log(s["iv_atm"])
    g = li.groupby(s["act_symbol"])
    out = s[["act_symbol", "date"]].copy()
    out["d1_iv_atm"] = li - g.shift(1)
    out["d5_iv_atm"] = li - g.shift(5)
    out["d1_skew"] = s["skew"] - s["skew"].groupby(s["act_symbol"]).shift(1)
    mk = pd.DataFrame({"date": s["date"], "li": li}).groupby("date")["li"].agg(["median", "count"])
    mk = mk[mk["count"] >= 200]["median"].rename("mkt_log_iv").reset_index()
    out = out.merge(mk, on="date", how="left")
    out["iv_rel_mkt"] = li.to_numpy() - out["mkt_log_iv"].to_numpy()
    mk5 = mk.set_index("date")["mkt_log_iv"]
    out["mkt_d5_iv"] = out["date"].map(mk5 - mk5.shift(5))
    return out


def vol_history_table() -> pd.DataFrame:
    vh = data.load_vol_history(columns=["date", "act_symbol", "hv_current", "hv_week_ago", "hv_year_high",
                                        "hv_year_low", "iv_current", "iv_year_high", "iv_year_low"])
    vh["date"] = vh["date"].astype("datetime64[ns]")
    with np.errstate(invalid="ignore", divide="ignore"):
        out = pd.DataFrame({
            "act_symbol": vh["act_symbol"], "date": vh["date"],
            # HV del mismo dia, permitida
            "hv_rank": (vh["hv_current"] - vh["hv_year_low"]) / (vh["hv_year_high"] - vh["hv_year_low"]),
            "d_hv_sem": np.log(vh["hv_current"] / vh["hv_week_ago"]),
            # IV, se pega con la fecha anterior
            "iv_rank": (vh["iv_current"] - vh["iv_year_low"]) / (vh["iv_year_high"] - vh["iv_year_low"]),
            "log_iv_hi_lo": np.log(vh["iv_year_high"] / vh["iv_year_low"]),
        })
    return out.replace([np.inf, -np.inf], np.nan)


def earnings_jumps(spot: pd.DataFrame, events: pd.DataFrame, n_last: int = 8) -> pd.DataFrame:
    # salto del spot en cada reporte inferido (de la cotizacion previa a la caida de IV a la cotizacion siguiente)
    # salto_rep es la raiz de la media de saltos al cuadrado de los ultimos n_last reportes, conocida en fecha_conocido
    s = spot[["act_symbol", "date", "spot"]].dropna()
    s = s[s["spot"] > 0].copy()
    s["date"] = s["date"].astype("datetime64[ns]")
    e = events.copy()
    e["fecha_reporte"] = e["fecha_reporte"].astype("datetime64[ns]")
    e["fecha_conocido"] = e["fecha_conocido"].astype("datetime64[ns]")
    a = ft.asof_join(e.rename(columns={"fecha_reporte": "date"}), s, ["spot"], strict=False, tol_days=4)["spot"]
    b = ft.asof_join(e.rename(columns={"fecha_conocido": "date"}), s, ["spot"], strict=False, tol_days=4)["spot"]
    j = np.log(b.to_numpy(float) / a.to_numpy(float))
    split_like = tg.is_standard_split(np.exp(-j)) & (np.abs(j) > np.log(1.4))
    e["j2"] = np.where(split_like, np.nan, np.minimum(j ** 2, 0.5 ** 2))
    e = e.sort_values(["act_symbol", "fecha_conocido"]).reset_index(drop=True)
    gm = e.groupby("act_symbol")["j2"]
    e["salto_rep"] = np.sqrt(gm.transform(lambda v: v.rolling(n_last, min_periods=2).mean()))
    e["salto_rep_ult"] = np.sqrt(e["j2"])
    e["n_rep"] = gm.cumcount() + 1
    return e.rename(columns={"fecha_conocido": "date"})[["act_symbol", "date", "salto_rep", "salto_rep_ult", "n_rep"]]


def vol_error_sums() -> pd.DataFrame:
    # error medio de la vol efectiva por accion y vencimiento, contra la IV ATM anterior y contra la HV
    # todos los anios de la tabla, el test llega a 2026 (antes el rango cortaba en 2025 y no cambia nada antes del test)
    years = sorted(pd.to_datetime(data.load_date_expirations()["date"]).dt.year.unique())
    parts = []
    for y in years:
        d = data.load_features(start=f"{y}-01-01", end=f"{y}-12-31",
                               columns=["rv_hasta_venc", "log_iv_atm_prev", "log_hv"])
        lr = np.log(d["rv_hasta_venc"].to_numpy(float))
        with np.errstate(invalid="ignore", divide="ignore"):
            t = pd.DataFrame({"act_symbol": d["act_symbol"].to_numpy(), "expiration": d["expiration"].to_numpy(),
                              "e_iv": lr - d["log_iv_atm_prev"].to_numpy(float), "e_hv": lr - d["log_hv"].to_numpy(float)})
        t = t.replace([np.inf, -np.inf], np.nan)
        parts.append(t.groupby(["act_symbol", "expiration"], as_index=False).agg(
            s_iv=("e_iv", "sum"), n_iv=("e_iv", "count"), s_hv=("e_hv", "sum"), n_hv=("e_hv", "count")))
        del d, t
    s = pd.concat(parts).groupby(["act_symbol", "expiration"], as_index=False).sum()
    return s


def vol_error_encoding(keys: pd.DataFrame, sums: pd.DataFrame, window_days: int = 365, alpha: float = 3.0) -> pd.DataFrame:
    # media por vencimiento del error de la vol efectiva de la accion en los vencimientos con expiration < date
    # y expiration >= date - window, encogida hacia la media global de la misma ventana con alpha vencimientos
    s = sums.copy()
    s["expiration"] = s["expiration"].astype("datetime64[ns]")
    with np.errstate(invalid="ignore", divide="ignore"):
        s["m_iv"] = s["s_iv"] / s["n_iv"]
        s["m_hv"] = s["s_hv"] / s["n_hv"]
    s["c_iv"] = np.isfinite(s["m_iv"]).astype(float)
    s["c_hv"] = np.isfinite(s["m_hv"]).astype(float)
    s[["m_iv", "m_hv"]] = s[["m_iv", "m_hv"]].fillna(0.0)
    cols = ["m_iv", "c_iv", "m_hv", "c_hv"]
    s = s.sort_values(["act_symbol", "expiration"])
    cum = s.groupby("act_symbol")[cols].cumsum()
    by_sym = pd.concat([s[["act_symbol", "expiration"]], cum], axis=1).rename(columns={"expiration": "date"})
    gl = s.groupby("expiration")[cols].sum().sort_index().cumsum().reset_index().rename(columns={"expiration": "date"})
    q = pd.DataFrame({"act_symbol": keys["act_symbol"].to_numpy(),
                      "date": pd.to_datetime(keys["date"]).to_numpy("datetime64[ns]")})
    q0 = q.assign(date=q["date"] - pd.Timedelta(days=window_days))
    a = ft.asof_join(q, by_sym, cols)[cols].fillna(0).to_numpy()
    b = ft.asof_join(q0, by_sym, cols)[cols].fillna(0).to_numpy()
    ga = ft.asof_join(q, gl, cols, by=None)[cols].fillna(0).to_numpy()
    gb = ft.asof_join(q0, gl, cols, by=None)[cols].fillna(0).to_numpy()
    d, gd = a - b, ga - gb
    out = {}
    with np.errstate(invalid="ignore", divide="ignore"):
        for k, (im, ic) in {"iv": (0, 1), "hv": (2, 3)}.items():
            gmean = gd[:, im] / gd[:, ic]
            out[f"enc_err_{k}_12m_prev"] = np.where(gd[:, ic] > 0, (d[:, im] + alpha * gmean) / (d[:, ic] + alpha), np.nan)
        out["n_venc_12m_prev"] = d[:, 1]
    return pd.DataFrame(out, index=keys.index)


def busdays(start, end) -> np.ndarray:
    # ruedas en (start, end] con el calendario de NYSE
    s = pd.to_datetime(start).to_numpy().astype("datetime64[D]") + 1
    e = pd.to_datetime(end).to_numpy().astype("datetime64[D]") + 1
    return np.busday_count(s, e, holidays=np.array(NYSE_HOLIDAYS, dtype="datetime64[D]"))


class Context:
    # tablas por accion y fecha, se arman una vez y se pegan a cualquier conjunto de filas
    def __init__(self):
        spot = data.load_spot()[["act_symbol", "date", "spot"]]
        self.spot_t = spot_table(spot)
        self.garch = self.spot_t.attrs.get("garch")
        self.surf_t = surface_table()
        self.vh_t = vol_history_table()
        events = ft.earnings_events(data.load_vol_history(columns=["date", "act_symbol", "iv_current"]))
        self.jumps = earnings_jumps(spot, events)
        self.err_sums = vol_error_sums()


SPOT_COLS = ["log_rv5", "log_rv10", "log_rv21", "log_rv63", "log_rv126", "log_rv252", "semi_dn63", "skew126", "kurt126",
             "max_abs_z21", "drawdown63", "ret1", "ret5", "ret21", "beta", "r2_mkt", "garch_h1", "garch_vlr", "ewma_var"]
SURF_COLS = ["d1_iv_atm", "d5_iv_atm", "d1_skew", "mkt_log_iv", "iv_rel_mkt", "mkt_d5_iv"]


def build(keys: pd.DataFrame, ctx: Context, lead_days: int = 0) -> pd.DataFrame:
    # keys trae date, act_symbol, expiration, dte, T, log_moneyness, otm, log_hv, log_iv_atm_prev, log_iv_hv_prev,
    # reporte_en_plazo_prev y sonrisa_prev de la cache, devuelve las features nuevas alineadas fila a fila
    # lead_days mayor a cero corre las tablas de la accion hacia el futuro, solo para la prueba de control de fuga
    k = keys
    q = k[["act_symbol", "date"]].copy()
    if lead_days:
        q["date"] = pd.to_datetime(q["date"]) + pd.Timedelta(days=lead_days)
    sp = ft.asof_join(q, ctx.spot_t, SPOT_COLS, strict=False, tol_days=TOL_DAYS)
    su = ft.asof_join(q, ctx.surf_t, SURF_COLS, strict=True, tol_days=TOL_DAYS, suffix="_prev")
    vh_same = ft.asof_join(q, ctx.vh_t, ["hv_rank", "d_hv_sem"], strict=False, tol_days=TOL_DAYS)
    vh_prev = ft.asof_join(q, ctx.vh_t, ["iv_rank", "log_iv_hi_lo"], strict=True, tol_days=TOL_DAYS, suffix="_prev")
    jp = ft.asof_join(q, ctx.jumps, ["salto_rep", "salto_rep_ult", "n_rep"], strict=True, suffix="_prev")
    out = pd.concat([sp.drop(columns="_fecha_tabla"), su.drop(columns="_fecha_tabla"),
                     vh_same.drop(columns="_fecha_tabla"), vh_prev.drop(columns="_fecha_tabla"),
                     jp.drop(columns="_fecha_tabla")], axis=1)
    out = pd.concat([out, vol_error_encoding(q, ctx.err_sums)], axis=1)
    log_hv = k["log_hv"].to_numpy(float)
    T = k["T"].to_numpy(float)
    dte = k["dte"].to_numpy(float)
    hab = busdays(k["date"], k["expiration"]).astype(float)
    out["dte_habil"] = hab
    out["frac_no_habil"] = 1 - hab / np.maximum(dte, 1)
    with np.errstate(invalid="ignore", divide="ignore"):
        # GARCH, varianza media esperada en las ruedas hasta el vencimiento
        a, b = ctx.garch["alfa"], ctx.garch["beta"]
        p = a + b
        n = np.maximum(hab, 1)
        h1, v = out["garch_h1"].to_numpy(float), out["garch_vlr"].to_numpy(float)
        avg = v + (h1 - v) * (1 - p ** n) / ((1 - p) * n)
        out["log_garch_T"] = 0.5 * np.log(252 * avg)
        out["log_ewma"] = 0.5 * np.log(252 * out["ewma_var"].to_numpy(float))
        out["garch_hv"] = out["log_garch_T"] - log_hv
        out["rv21_hv"] = out["log_rv21"] - log_hv
        out["rv5_rv63"] = out["log_rv5"] - out["log_rv63"]
        out["rv21_rv252"] = out["log_rv21"] - out["log_rv252"]
        out["iv_garch_prev"] = k["log_iv_atm_prev"].to_numpy(float) - out["log_garch_T"]
        # vol con el salto del reporte si cae en el plazo, sigma^2 = hv^2 + salto^2 / T
        rep = k["reporte_en_plazo_prev"].to_numpy(float)
        sj = out["salto_rep_prev"].to_numpy(float)
        add = np.where(rep > 0.5, np.nan_to_num(sj) ** 2 / T, 0.0)
        add = np.where(np.isnan(rep), np.nan, add)
        out["hv_rep_hv"] = 0.5 * np.log(1 + add / np.exp(2 * log_hv))
        out["iv_hvrep_prev"] = k["log_iv_atm_prev"].to_numpy(float) - (log_hv + out["hv_rep_hv"].to_numpy(float))
        # cruces con moneyness y plazo
        lm = k["log_moneyness"].to_numpy(float)
        out["mny_garch"] = lm / (np.exp(out["log_garch_T"].to_numpy(float)) * np.sqrt(T))
        out["mny_rv21"] = lm / (np.exp(out["log_rv21"].to_numpy(float)) * np.sqrt(T))
        out["rep_x_raizT"] = rep / np.sqrt(T)
        out["sonrisa_x_T"] = k["sonrisa_prev"].to_numpy(float) * np.sqrt(T)
        out["ivhv_x_T"] = k["log_iv_hv_prev"].to_numpy(float) * np.sqrt(T)
        out["otm_x_garch_hv"] = k["otm"].to_numpy(float) * out["garch_hv"].to_numpy(float)
        out["otm_x_semi"] = k["otm"].to_numpy(float) * out["semi_dn63"].to_numpy(float)
    out = out.replace([np.inf, -np.inf], np.nan)
    for c in out.columns:
        if out[c].dtype == np.float64:
            out[c] = out[c].astype("float32")
    return out.set_axis(k.index)


# grupos de features nuevas para las ablaciones
NEW_GROUPS = {
    "rv_ventanas": ["log_rv5", "log_rv10", "log_rv21", "log_rv63", "log_rv126", "log_rv252", "rv21_hv", "rv5_rv63",
                    "rv21_rv252"],
    "garch": ["log_garch_T", "log_ewma", "garch_hv", "iv_garch_prev", "mny_garch", "otm_x_garch_hv"],
    "momentos": ["semi_dn63", "skew126", "kurt126", "max_abs_z21", "otm_x_semi"],
    "momentum": ["drawdown63", "ret1", "ret5", "ret21"],
    "beta": ["beta", "r2_mkt"],
    "calendario": ["dte_habil", "frac_no_habil"],
    "dinamica_iv": ["d1_iv_atm_prev", "d5_iv_atm_prev", "d1_skew_prev"],
    "mercado_iv": ["mkt_log_iv_prev", "iv_rel_mkt_prev", "mkt_d5_iv_prev"],
    "rango": ["hv_rank", "d_hv_sem", "iv_rank_prev", "log_iv_hi_lo_prev"],
    "saltos_rep": ["salto_rep_prev", "salto_rep_ult_prev", "n_rep_prev", "hv_rep_hv", "iv_hvrep_prev", "rep_x_raizT"],
    "enc_error": ["enc_err_iv_12m_prev", "enc_err_hv_12m_prev", "n_venc_12m_prev"],
    "cruces": ["mny_rv21", "sonrisa_x_T", "ivhv_x_T"],
}
