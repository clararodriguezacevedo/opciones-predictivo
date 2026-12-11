# Tabla de modelado, aplica el universo decidido y arma features, target y rivales mes a mes
# Etapa superficie, una pasada por el panel que resume la cadena de cada accion y fecha (unos 15 minutos)
# Etapa tabla, por mes pega la superficie y la historia de la fecha anterior y escribe data/processed/features
# Uso
#   .venv/Scripts/python scripts/build_features.py superficie
#   .venv/Scripts/python scripts/build_features.py tabla [--desde 2019-02] [--hasta 2026-12] [--force]

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from opciones import data, tracking  # noqa: E402
from opciones import features as ft  # noqa: E402
from opciones import targets as tg  # noqa: E402

SURFACE_COLS = ["iv_atm", "skew", "curv", "pend_plazo", "spread_atm", "frac_bid0", "n_cadena", "rev_iv", "volvol",
                "skew_rel"]
SUMS_FILE = data.FEATURES_DIR / "_sumas_vencimiento.parquet"
PANEL_COLS = ["expiration", "strike", "call_put", "date_ef", "dte", "T", "bid", "ask", "mid", "delta", "spot", "r",
              "log_moneyness", "hv", "date_prev", "iv_prev", "bs_hv", "bs_iv_prev", "pago_desc", "rv_hasta_venc",
              "bid_cero", "cruzada", "spot_discrepa", "evento_corporativo", "sin_vencer"]
TOL_DAYS = 14
OUT_COLS = ft.KEYS + ft.FEATURES + [ft.TARGET] + ft.RIVALS + ft.EXTRA


def panel_months() -> list[tuple[int, int]]:
    out = []
    for f in sorted(data.PANEL_DIR.glob("year=*/*.parquet")):
        y, m = f.stem.split("-")
        out.append((int(y), int(m)))
    return out


def month_bounds(y: int, m: int):
    start = pd.Timestamp(year=y, month=m, day=1)
    return start, start + pd.offsets.MonthEnd(0)


def is_holiday(df: pd.DataFrame) -> np.ndarray:
    d = pd.to_datetime(df["date"])
    return ((d != pd.to_datetime(df["date_ef"])) & (d.dt.day_of_week < 5)).to_numpy()


def stage_surface(r) -> None:
    cols = ["expiration", "strike", "call_put", "date_ef", "dte", "T", "log_moneyness", "iv_mid", "bid", "ask", "mid",
            "spot", "pago_desc", "bid_cero", "cruzada", "spot_discrepa", "evento_corporativo", "sin_vencer"]
    parts, sums = [], []
    for y, m in panel_months():
        start, end = month_bounds(y, m)
        ch = data.load_panel(start=start, end=end, columns=cols)
        sums.append(ft.expiration_sums(ch[ft.universe_mask(ch)]))
        ch = ch[~is_holiday(ch)]
        parts.append(ft.surface_by_date(ch))
        print(f"superficie {y}-{m:02d} {len(parts[-1])} accion-fecha", flush=True)
    surf = pd.concat(parts, ignore_index=True)
    with r.step("historia"):
        surf = ft.surface_history(surf)
    data.save_surface(surf)
    pd.concat(sums, ignore_index=True).to_parquet(SUMS_FILE, index=False)
    r.log_data(filas=len(surf), acciones=int(surf["act_symbol"].nunique()))
    r.log_metrics(**{f"faltante_{c}": float(surf[c].isna().mean()) for c in SURFACE_COLS})


def context():
    surf = data.load_surface()
    spot = data.load_spot()[["act_symbol", "date", "spot"]]
    jumps = ft.jump_frequency(spot)
    dv = ft.dollar_volume(data.load_raw_external("prices"))
    events = ft.earnings_events(data.load_vol_history(columns=["date", "act_symbol", "iv_current"]))
    market = ft.market_by_date(data.load_raw_external("fred"))
    sums = pd.read_parquet(SUMS_FILE)
    hvv = ft.short_long_vol(spot)
    return surf, jumps, dv, events, market, sums, hvv


def month_table(ch: pd.DataFrame, carry, ctx):
    surf, jumps, dv, events, market, sums, hvv = ctx
    ch = ch.reset_index(drop=True)
    prev, carry = tg.previous_quote(ch, carry, ["bid", "ask", "spot"])
    ch[["bid_prev", "ask_prev", "spot_prev"]] = prev[["bid_prev", "ask_prev", "spot_prev"]].to_numpy()
    flags = ft.clean_flags(ch)
    funnel = ft.funnel(flags)
    d = ch[~flags.any(axis=1).to_numpy()].reset_index(drop=True)
    carry = carry[carry["expiration"] > ch["date"].max()]
    if d.empty:
        # meses sin vencimientos cumplidos todavia
        return None, carry, funnel
    s = ft.asof_join(d, surf, SURFACE_COLS, tol_days=TOL_DAYS, suffix="_prev")
    d = pd.concat([d, s.drop(columns="_fecha_tabla")], axis=1)
    d["log_n_cadena_prev"] = np.log(d["n_cadena_prev"])
    d["frec_saltos_prev"] = ft.asof_join(d, jumps, ["frec_saltos"], tol_days=TOL_DAYS)["frec_saltos"].to_numpy()
    d["hv_vieja_prev"] = ft.asof_join(d, hvv, ["hv_vieja"], tol_days=TOL_DAYS)["hv_vieja"].to_numpy()
    d["enc_mid_12m_prev"] = ft.premium_encoding(d, sums)
    d["log_dolar_vol_prev"] = ft.asof_join(d, dv, ["log_dolar_vol"], tol_days=TOL_DAYS)["log_dolar_vol"].to_numpy()
    mk = ft.asof_join(d, market, ["vixcls", "log_vix", "pend_vix", "tasa_3m"], by=None, strict=False, tol_days=7)
    d = pd.concat([d, mk.drop(columns="_fecha_tabla"), ft.earnings_features(d, events), ft.contract_features(d),
                   ft.rival_columns(d)], axis=1)
    d = d.loc[:, ~d.columns.duplicated(keep="last")]
    d["congelada"] = ft.stale_flag(d)
    d["u"] = ft.sample_u(d)
    out = d[OUT_COLS].copy()
    for c in out.columns:
        if out[c].dtype == np.float64 and c != "u":
            out[c] = out[c].astype("float32")
    carry = carry[carry["expiration"] > ch["date"].max()]
    return out, carry, funnel


def stage_table(r, desde=None, hasta=None, force=False) -> None:
    with r.step("contexto"):
        ctx = context()
    r.log_data(reportes_inferidos=len(ctx[3]), acciones_con_reporte=int(ctx[3]["act_symbol"].nunique()))
    months = panel_months()
    total, carry = {}, None
    for i, (y, m) in enumerate(months):
        start, end = month_bounds(y, m)
        target = data.FEATURES_DIR / f"year={y}" / f"{y}-{m:02d}.parquet"
        out_of_range = (desde is not None and start < pd.Timestamp(desde)) or (
            hasta is not None and start > pd.Timestamp(hasta))
        if out_of_range or (target.exists() and not force):
            carry = None
            continue
        t0 = time.perf_counter()
        if carry is None and i > 0:
            # el mes anterior solo aporta la ultima cotizacion de cada contrato
            ps, pe = month_bounds(*months[i - 1])
            prev = data.load_panel(start=ps, end=pe, columns=PANEL_COLS).reset_index(drop=True)
            _, carry = tg.previous_quote(prev, None, ["bid", "ask", "spot"])
            carry = carry[carry["expiration"] > prev["date"].max()]
        ch = data.load_panel(start=start, end=end, columns=PANEL_COLS)
        out, carry, funnel = month_table(ch, carry, ctx)
        if out is None:
            print(f"tabla {y}-{m:02d} sin filas en el universo", flush=True)
            continue
        data.save_features(out, y, m)
        for k, v in funnel.items():
            total[k] = total.get(k, 0) + v
        print(f"tabla {y}-{m:02d} {len(out)} filas de {funnel['panel']} en {time.perf_counter() - t0:.0f} s",
              flush=True)
    r.log_data(embudo_corrida=total)
    with r.step("fechas_vencimientos"):
        pairs = []
        for f in data.feature_files():
            p = pd.read_parquet(f, columns=["date", "expiration"])
            pairs.append(p.value_counts().rename("filas").reset_index())
        pairs = pd.concat(pairs).groupby(["date", "expiration"], as_index=False)["filas"].sum()
        data.save_date_expirations(pairs)
    r.log_data(filas_tabla=int(pairs["filas"].sum()), fechas=int(pairs["date"].nunique()),
               vencimientos=int(pairs["expiration"].nunique()))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("etapa", choices=["superficie", "tabla"])
    ap.add_argument("--desde")
    ap.add_argument("--hasta")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    params = {"etapa": a.etapa, "desde": a.desde, "hasta": a.hasta, "universo": ft.UNIVERSE,
              "reportes": ft.EARNINGS, "tolerancia_dias_prev": TOL_DAYS}
    with tracking.run(f"build_features_{a.etapa}", params=params, features=ft.FEATURES) as r:
        if a.etapa == "superficie":
            stage_surface(r)
        else:
            stage_table(r, a.desde, a.hasta, a.force)


if __name__ == "__main__":
    main()
