# Una pasada por el panel completo, mes a mes, que deja en cache
# agregados para los rivales (sumas por vencimiento, fecha y tramo, con y sin filtros)
# carteras por decil de senal para la estrategia ingenua, embudo de filtros de universo
# superficie por accion y fecha y una muestra reproducible de filas con vencimiento cumplido
# Uso .venv/Scripts/python scripts/eda/senal_base.py [--hasta AAAA-MM] [--frac 0.04]

import argparse
import gc
import time

import senal_common as sc
from senal_common import np, pd

from opciones import data, tracking

COLS = ["expiration", "strike", "call_put", "dte", "T", "bid", "ask", "mid", "vol", "delta", "spot", "spot_discrepa",
        "r", "log_moneyness", "moneyness_std", "hv", "iv_mid", "date_prev", "iv_prev", "bs_hv", "bs_iv_prev",
        "S_T", "pago_desc", "rv_hasta_venc", "bid_cero", "cruzada", "foto_intradia", "evento_corporativo",
        "sin_vencer", "date_ef"]
SAMPLE_COLS = ["date", "act_symbol", "expiration", "strike", "call_put", "dte", "T", "bid", "ask", "mid", "vol",
               "delta", "spot", "r", "log_moneyness", "moneyness_std", "hv", "iv_mid", "date_prev", "iv_prev",
               "bs_hv", "bs_iv_prev", "S_T", "pago_desc", "rv_hasta_venc", "bid_cero", "cruzada", "spot_discrepa",
               "foto_intradia", "evento", "limpio", "sector", "size_q", "reporte_en_vida", "reporte_esperado",
               "dias_desde_reporte"]
EXTRA_DIMS = ["sector", "size_q", "spread_bin", "reporte_en_vida", "reporte_esperado"]
SIGNALS = {"iv_hv_prev": ("iv_prev", "hv"), "iv_hv_hoy": ("iv_mid", "hv")}


def sums_frame(df: pd.DataFrame) -> pd.DataFrame:
    # columnas a sumar, conjunto comun con los tres rivales y conjunto mercado contra BS con HV
    y = df["y"].to_numpy(float)
    out = {}
    p = {k: df[f"p_{k}"].to_numpy(float) for k in sc.RIVALS}
    c3 = np.isfinite(y) & np.logical_and.reduce([np.isfinite(v) for v in p.values()])
    c2 = np.isfinite(y) & np.isfinite(p["mid"]) & np.isfinite(p["bs_hv"])
    out["n3"] = c3.astype(float)
    out["y3"] = np.where(c3, y, 0.0)
    out["yy3"] = np.where(c3, y * y, 0.0)
    for k, v in p.items():
        e = v - y
        out[f"p3_{k}"] = np.where(c3, v, 0.0)
        out[f"e2_{k}"] = np.where(c3, e * e, 0.0)
        out[f"ea_{k}"] = np.where(c3, np.abs(e), 0.0)
    out["n2"] = c2.astype(float)
    out["y2"] = np.where(c2, y, 0.0)
    out["yy2"] = np.where(c2, y * y, 0.0)
    for k in ("mid", "bs_hv"):
        e = p[k] - y
        out[f"p2_{k}"] = np.where(c2, p[k], 0.0)
        out[f"e2b_{k}"] = np.where(c2, e * e, 0.0)
    lr = np.log(df["iv_mid"].to_numpy(float) / df["rv_hasta_venc"].to_numpy(float))
    ok = np.isfinite(lr)
    out["n_lr"] = ok.astype(float)
    out["s_lr"] = np.where(ok, lr, 0.0)
    out["s_lr2"] = np.where(ok, lr * lr, 0.0)
    out["n_iv_mayor"] = (ok & (lr > 0)).astype(float)
    return pd.DataFrame(out, index=df.index)


def aggregate(df: pd.DataFrame, sums: pd.DataFrame, variant: str) -> dict:
    base_keys = ["date", "expiration", "call_put", "mny_bin", "dte_bin"]
    work = pd.concat([df[base_keys + EXTRA_DIMS], sums], axis=1)
    res = {"base": work.groupby(base_keys, observed=True)[list(sums.columns)].sum().reset_index()}
    for d in EXTRA_DIMS:
        k = ["date", "expiration", "mny_bin", d]
        res[d] = work.groupby(k, observed=True)[list(sums.columns)].sum().reset_index()
    for v in res.values():
        v["variante"] = variant
    return res


def strategy_cells(df: pd.DataFrame) -> pd.DataFrame:
    # universo operable, deciles de senal dentro de cada fecha y P&L por unidad de spot
    u = df[df["limpio"] & df["dte"].between(7, 60) & (df["otm"].abs() <= 0.30) & (df["mid"] >= 0.10)].copy()
    S = u["spot"].to_numpy(float)
    y = u["y"].to_numpy(float)
    disc_st = u["S_T"].to_numpy(float) * np.exp(-u["r"].to_numpy(float) * u["T"].to_numpy(float))
    h = u["delta"].to_numpy(float) * (disc_st - S) / S
    u["pl_mid"] = y - u["mid"].to_numpy(float) / S
    u["pl_ask"] = y - u["ask"].to_numpy(float) / S
    u["pl_bid"] = u["bid"].to_numpy(float) / S - y
    u["pl_mid_h"] = u["pl_mid"] - h
    u["pl_ask_h"] = u["pl_ask"] - h
    u["pl_bid_h"] = u["pl_bid"] + h
    u["prima"] = u["mid"].to_numpy(float) / S
    pl_cols = ["pl_mid", "pl_ask", "pl_bid", "pl_mid_h", "pl_ask_h", "pl_bid_h", "prima"]
    parts = []
    for name, (a, b) in SIGNALS.items():
        s = np.log(u[a].to_numpy(float) / u[b].to_numpy(float))
        v = u.loc[np.isfinite(s), ["date", "expiration", "call_put", *pl_cols]].copy()
        v["senal"] = name
        pct = pd.Series(s[np.isfinite(s)], index=v.index).groupby(v["date"]).rank(pct=True)
        v["decil"] = np.ceil(pct * 10).clip(1, 10).astype("int8")
        v["n"] = 1.0
        for c in pl_cols:
            v[c + "_2"] = v[c] ** 2
        cols = ["n", *pl_cols, *[c + "_2" for c in pl_cols]]
        parts.append(v.groupby(["senal", "date", "expiration", "call_put", "decil"])[cols].sum().reset_index())
    return pd.concat(parts, ignore_index=True)


def funnel(df: pd.DataFrame, y: int, m: int) -> dict:
    s = {"anio": y, "mes": m, "total": len(df)}
    st = base_mask(df)
    s["vencido_con_pago"] = int(st.sum())
    st &= df["limpio"].to_numpy()
    s["limpio"] = int(st.sum())
    st &= df["dte"].between(7, 60).to_numpy()
    s["dte_7_60"] = int(st.sum())
    st &= (df["otm"].abs() <= 0.30).to_numpy()
    s["mny_30"] = int(st.sum())
    st5 = st & (df["mid"] >= 0.05).to_numpy()
    s["mid_005"] = int(st5.sum())
    st &= (df["mid"] >= 0.10).to_numpy()
    s["mid_010"] = int(st.sum())
    s["iv_prev"] = int((st & np.isfinite(df["bs_iv_prev"].to_numpy(float))).sum())
    s["expiraciones"] = int(df.loc[st, "expiration"].nunique())
    s["acc_venc"] = int(df.loc[st, ["act_symbol", "expiration"]].drop_duplicates().shape[0])
    s["fechas"] = int(df.loc[st, "date"].nunique())
    # sin exigir vencimiento, lo que habria en produccion
    pr = df["limpio"].to_numpy() & df["dte"].between(7, 60).to_numpy() & (df["otm"].abs() <= 0.30).to_numpy() \
        & (df["mid"] >= 0.10).to_numpy()
    s["produccion"] = int(pr.sum())
    return s


def base_mask(df):
    return sc.base_mask(df)


def surface(df: pd.DataFrame) -> pd.DataFrame:
    # superficie de la accion en la fecha, nivel ATM cerca de 30 dias, skew, curvatura, plazo y liquidez
    z = df["moneyness_std"].to_numpy(float)
    iv = df["iv_mid"]
    k3 = ["act_symbol", "date", "expiration"]
    atm = iv.where(np.abs(z) < 0.3).groupby([df[c] for c in k3]).median().rename("atm")
    put = iv.where((z > -1.5) & (z < -0.5) & ~df["es_call"]).groupby([df[c] for c in k3]).median().rename("put_otm")
    call = iv.where((z > 0.5) & (z < 1.5) & df["es_call"]).groupby([df[c] for c in k3]).median().rename("call_otm")
    dte = df.groupby(k3)["dte"].first()
    e = pd.concat([atm, put, call, dte], axis=1).reset_index()
    e["skew"] = (e["put_otm"] - e["call_otm"]) / e["atm"]
    e["curv"] = ((e["put_otm"] + e["call_otm"]) / 2 - e["atm"]) / e["atm"]
    e["dist30"] = (e["dte"] - 30).abs()
    ok = e.dropna(subset=["atm"])
    near = ok.sort_values("dist30").drop_duplicates(["act_symbol", "date"])
    near = near.set_index(["act_symbol", "date"])[["atm", "skew", "curv", "dte"]].rename(
        columns={"atm": "atm_iv", "dte": "dte_atm"})
    lo = ok.sort_values("dte").drop_duplicates(["act_symbol", "date"]).set_index(["act_symbol", "date"])
    hi = ok.sort_values("dte").drop_duplicates(["act_symbol", "date"], keep="last").set_index(["act_symbol", "date"])
    hi = hi.reindex(lo.index)
    term = np.log(hi["atm"] / lo["atm"]).where(hi["dte"] > lo["dte"]).rename("pend_plazo")
    g = df.groupby(["act_symbol", "date"])
    liq = pd.DataFrame({
        "n_contratos": g.size(),
        "frac_bid_cero": g["bid_cero"].mean(),
        "spread_atm": df["spread_rel"].where((np.abs(z) < 0.5) & ~df["bid_cero"]).groupby(
            [df["act_symbol"], df["date"]]).median(),
        "spot": g["spot"].first(),
        "hv": g["hv"].first(),
    })
    out = liq.join(near).join(term).reset_index()
    for c in out.columns:
        if out[c].dtype == "float64":
            out[c] = out[c].astype("float32")
    return out


def load_context():
    vix = sc.vix_table()
    sector = sc.sector_map()
    hist = sc.stock_history()
    events = sc.earnings_events()
    return vix, sector, hist, events


def add_context(df: pd.DataFrame, ctx) -> pd.DataFrame:
    vix, sector, hist, events = ctx
    df["sector"] = df["act_symbol"].map(sector).fillna("sin info").astype("category")
    m = sc.asof(df[["act_symbol", "date"]], hist, by="act_symbol", cols=["log_dolar_vol"], tol_days=10)
    ldv = pd.Series(m["log_dolar_vol"].to_numpy(), index=df.index)
    # quintil de tamano dentro de la fecha, entre las acciones de la fecha
    sym_d = pd.DataFrame({"date": df["date"], "act_symbol": df["act_symbol"], "ldv": ldv}).drop_duplicates(
        ["date", "act_symbol"])
    sym_d["q"] = sym_d.groupby("date")["ldv"].rank(pct=True)
    sym_d["size_q"] = np.where(sym_d["q"].isna(), "sin dato", "Q" + np.ceil(sym_d["q"] * 5).clip(1, 5).fillna(0).astype(
        int).astype(str))
    df = df.merge(sym_d[["date", "act_symbol", "size_q"]], on=["date", "act_symbol"], how="left")
    df = sc.add_earnings(df, events)
    return df


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--hasta", default=None)
    ap.add_argument("--frac", type=float, default=0.04)
    args = ap.parse_args(argv)
    params = {"frac_muestra": args.frac, "semilla": sc.SEED, "hasta": args.hasta,
              "filtros_limpio": sc.FLAGS + ["sin_vencer"], "universo_estrategia": "limpio, DTE 7 a 60, |otm| <= 0.30, mid >= 0.10"}
    with tracking.run("eda_senal_base", params=params) as r:
        with r.step("contexto"):
            ctx = load_context()
        aggs, strat, fun, surf, samp = {}, [], [], [], []
        n_rows = 0
        with r.step("pasada"):
            for y, mth in sc.panel_months():
                if args.hasta and f"{y}-{mth:02d}" > args.hasta:
                    break
                t0 = time.perf_counter()
                start, end = sc.month_bounds(y, mth)
                df = data.load_panel(start=start, end=end, columns=COLS)
                df["date"] = df["date"].astype("datetime64[ns]")
                df["expiration"] = df["expiration"].astype("datetime64[ns]")
                df = sc.derive(df)
                df = add_context(df, ctx)
                n_rows += len(df)
                fun.append(funnel(df, y, mth))
                surf.append(surface(df))
                bm = base_mask(df)
                for variant, mask in (("todo", bm), ("limpio", bm & df["limpio"].to_numpy())):
                    sub = df[mask]
                    for k, v in aggregate(sub, sums_frame(sub), variant).items():
                        aggs.setdefault(k, []).append(v)
                strat.append(strategy_cells(df[bm]))
                rng = np.random.default_rng([sc.SEED, y, mth])
                keep = bm & (rng.random(len(df)) < args.frac)
                samp.append(df.loc[keep, SAMPLE_COLS].reset_index(drop=True))
                print(f"{y}-{mth:02d} {len(df)} filas {time.perf_counter() - t0:.1f} s", flush=True)
                del df
                gc.collect()
        with r.step("guardar"):
            for k, parts in aggs.items():
                pd.concat(parts, ignore_index=True).to_parquet(sc.cache_path(f"agg_{k}"), index=False)
            pd.concat(strat, ignore_index=True).to_parquet(sc.cache_path("estrategia"), index=False)
            pd.DataFrame(fun).to_parquet(sc.cache_path("embudo"), index=False)
            pd.concat(surf, ignore_index=True).to_parquet(sc.cache_path("superficie"), index=False)
            s = pd.concat(samp, ignore_index=True)
            for c in ("sector", "size_q"):
                s[c] = s[c].astype(str)
            s.to_parquet(sc.cache_path("muestra"), index=False)
        r.log_data(filas_panel=n_rows, filas_muestra=len(s), meses=len(fun), cache=str(sc.CACHE))
        r.log_metrics(filas_panel=n_rows, filas_muestra=len(s))


if __name__ == "__main__":
    main()
