# Arma la capa de target en dos etapas
# spot, precio de la accion por accion y fecha (Yahoo desajustado y paridad put call), queda en panel/_spot.parquet
# panel, una fila por contrato y fecha con spot, tasa, pago al vencimiento, vol realizada, IV recalculada y rivales BS
# Uso .venv/Scripts/python scripts/build_panel.py [spot] [panel] [--desde AAAA-MM] [--hasta AAAA-MM]

import argparse
import gc
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from opciones import data, pricing, targets as tg, tracking  # noqa: E402

PARAMS = {
    "n_strikes_paridad": 3,
    "min_dte_paridad": 1,
    # por encima de esta diferencia relativa entre paridad y Yahoo se marca spot_discrepa
    "umbral_discrepa": 0.05,
    # fechas cuya mediana de |paridad / cierre - 1| pasa este valor (y que se parecen mas al medio del rango)
    # son fotos intradia, casi todas en 2026
    "umbral_foto_intradia": 0.005,
    # hueco maximo en dias corridos para tomar el precio al vencimiento del dia habil anterior
    "max_gap_venc": 4,
    "ventana_dividendos": 365,
}


def chain_months() -> list[tuple[int, int]]:
    out = []
    for f in sorted(data.CHAIN_DIR.glob("year=*/*.parquet")):
        y, m = f.stem.split("-")
        out.append((int(y), int(m)))
    return out


def month_range(y: int, m: int) -> tuple[pd.Timestamp, pd.Timestamp]:
    start = pd.Timestamp(year=y, month=m, day=1)
    return start, start + pd.offsets.MonthEnd(0)


def load_inputs():
    prices = tg.unadjust_splits(data.load_raw_external("prices"))
    prices["date"] = prices["date"].astype("datetime64[ns]")
    prices["q_div"] = tg.trailing_dividend_yield(prices, PARAMS["ventana_dividendos"])
    curve = tg.rate_curve(data.load_raw_external("fred"))
    cal = tg.trading_calendar(prices)
    return prices, curve, cal


def build_spot(r, prices, curve, cal) -> pd.DataFrame:
    parts = []
    for y, m in chain_months():
        start, end = month_range(y, m)
        ch = data.load_chain(start=start, end=end, columns=["expiration", "strike", "call_put", "bid", "ask"])
        keys = ch[["act_symbol", "date"]].drop_duplicates()
        sp = tg.parity_spot(ch, curve, cal, PARAMS["n_strikes_paridad"], PARAMS["min_dte_paridad"])
        sp = keys.merge(sp.drop(columns=["date_ef"]), on=["act_symbol", "date"], how="left")
        parts.append(sp)
        del ch
        gc.collect()
    spot = pd.concat(parts, ignore_index=True)
    spot["date"] = spot["date"].astype("datetime64[ns]")
    spot["date_ef"] = tg.effective_date(spot["date"], cal).to_numpy()
    y = prices[["act_symbol", "date", "close_raw", "close", "high", "low", "factor", "q_div"]].rename(
        columns={"date": "date_ef", "close_raw": "spot_yahoo", "close": "close_adj"})
    spot = spot.merge(y, on=["act_symbol", "date_ef"], how="left")
    spot["err_paridad"] = spot["spot_paridad"] / spot["spot_yahoo"] - 1
    spot["spot_discrepa"] = spot["err_paridad"].abs() > PARAMS["umbral_discrepa"]
    # foto intradia si la paridad se aleja del cierre y se parece mas al medio del rango del dia
    err_medio = spot["spot_paridad"] / ((spot["high"] + spot["low"]) / 2 * spot["factor"]) - 1
    mad_dia = spot["err_paridad"].abs().groupby(spot["date"]).transform("median")
    mad_medio = err_medio.abs().groupby(spot["date"]).transform("median")
    spot["foto_intradia"] = (mad_dia > PARAMS["umbral_foto_intradia"]) & (mad_medio < mad_dia)
    spot = spot.drop(columns=["high", "low"])
    # Yahoo desajustado salvo en fotos intradia, ahi la paridad es la que esta sincronizada con las opciones
    has_y, has_p = spot["spot_yahoo"].notna(), spot["spot_paridad"].notna()
    use_y = has_y & ~(spot["foto_intradia"] & has_p)
    spot["spot"] = np.where(use_y, spot["spot_yahoo"], spot["spot_paridad"])
    spot["spot_fuente"] = np.where(use_y, "yahoo", np.where(has_p, "paridad", "ninguna"))
    r.log_data(filas_spot=len(spot), acciones=spot["act_symbol"].nunique(),
               fechas_foto_intradia=int(spot.loc[spot["foto_intradia"], "date"].nunique()),
               por_fuente=spot["spot_fuente"].value_counts().to_dict())
    return spot.sort_values(["act_symbol", "date"]).reset_index(drop=True)


def corporate_events(prices, spot) -> tuple[pd.DataFrame, pd.DataFrame]:
    # splits de Yahoo para las acciones que tiene (corrigen el pago), saltos sospechosos de la paridad para las demas
    # (solo marcan, no se distinguen bien de una suba o caida fuerte)
    ev_y = tg.yahoo_events(prices)
    sin_y = spot.loc[~spot["act_symbol"].isin(set(prices["act_symbol"])), ["act_symbol", "date_ef", "spot_paridad"]]
    sin_y = sin_y.rename(columns={"date_ef": "date"}).drop_duplicates(["act_symbol", "date"], keep="last")
    ev_d = tg.detect_splits(sin_y)
    return ev_y, pd.concat([ev_y, ev_d[ev_y.columns]], ignore_index=True)


def event_flag(events, sym, start, end) -> np.ndarray:
    flag = np.full(len(sym), "", dtype=object)
    for tipo in ("ajuste", "salto_sospechoso", "split"):
        ratio = tg.split_ratio_between(events[events["tipo"] == tipo], sym, start, end)
        flag = np.where((np.abs(ratio - 1) > 1e-9) & (flag == ""), tipo, flag)
    return flag


PANEL_FLOAT32 = ["vol", "delta", "gamma", "theta", "vega", "rho", "r", "q", "q_div", "hv", "iv_mid", "iv_prev",
                 "vol_prev", "rv_hasta_venc", "log_moneyness", "moneyness_std", "T"]


def panel_month(ch, ctx, carry):
    spot, series, cumvar, events, all_events, hv, curve, cal, data_end = ctx
    ch = ch.reset_index(drop=True)
    ch["date"] = ch["date"].astype("datetime64[ns]")
    ch["expiration"] = ch["expiration"].astype("datetime64[ns]")
    ch["date_ef"] = tg.effective_date(ch["date"], cal).to_numpy()
    ch["dte"] = (ch["expiration"] - ch["date_ef"]).dt.days.astype("int16")
    n_venc = int((ch["dte"] <= 0).sum())
    ch = ch[ch["dte"] > 0].reset_index(drop=True)
    ch["T"] = ch["dte"] / tg.DAYS_YEAR
    ch = ch.merge(spot, on=["act_symbol", "date"], how="left")
    # q cero en todo el panel, el rendimiento de 12 meses sobrecorrige la sonrisa en plazos cortos (ver EDA)
    # q_div queda como dato informativo
    ch["q"] = 0.0
    pairs = ch[["date_ef", "expiration"]].drop_duplicates()
    pairs["r"] = tg.risk_free(curve, pairs["date_ef"], tg.year_fraction(pairs["date_ef"], pairs["expiration"]))
    ch = ch.merge(pairs, on=["date_ef", "expiration"], how="left")
    ch = ch.merge(hv, on=["act_symbol", "date"], how="left")

    is_call = (ch["call_put"] == "Call").to_numpy()
    ch["bid_cero"] = ch["bid"] <= 0
    ch["cruzada"] = ch["bid"] > ch["ask"]
    ch["mid"] = (ch["bid"] + ch["ask"]) / 2
    ok = ~ch["bid_cero"] & ~ch["cruzada"] & ch["spot"].notna()
    iv = np.full(len(ch), np.nan)
    iv[ok.to_numpy()] = pricing.implied_vol(ch.loc[ok, "mid"], ch.loc[ok, "spot"], ch.loc[ok, "strike"],
                                            ch.loc[ok, "T"], ch.loc[ok, "r"], ch.loc[ok, "q"], is_call[ok.to_numpy()])
    ch["iv_mid"] = iv
    S, K, T, r, q = (ch[c].to_numpy(float) for c in ("spot", "strike", "T", "r", "q"))
    ch["log_moneyness"] = np.log(K / S)
    ch["moneyness_std"] = ch["log_moneyness"] / (ch["hv"] * np.sqrt(T))
    ch["bs_hv"] = tg.bs(S, K, T, r, q, ch["hv"].to_numpy(float), is_call)

    prev, carry = tg.previous_quote(ch, carry, ["iv_mid", "vol"])
    ch["date_prev"] = prev["date_prev"].to_numpy()
    ch["iv_prev"] = prev["iv_mid_prev"].to_numpy(float)
    ch["vol_prev"] = prev["vol_prev"].to_numpy(float)
    ch["bs_iv_prev"] = tg.bs(S, K, T, r, q, ch["iv_prev"].to_numpy(float), is_call)

    sym = ch["act_symbol"].to_numpy()
    st = tg.price_on_or_before(series, sym, ch["expiration"], "precio_raw", PARAMS["max_gap_venc"], extra=["fuente"])
    ratio = tg.split_ratio_between(events, sym, ch["date_ef"], ch["expiration"])
    ch["sin_vencer"] = (ch["expiration"] > data_end).to_numpy()
    ch["S_T"] = np.where(ch["sin_vencer"], np.nan, st["precio_raw"].to_numpy() * ratio)
    ch["st_fuente"] = np.where(np.isfinite(ch["S_T"]), st["fuente"], None)
    ch["pago"] = np.where(np.isfinite(ch["S_T"]), tg.payoff(ch["S_T"], K, is_call), np.nan)
    ch["pago_desc"] = ch["pago"] * np.exp(-r * T)
    ch["rv_hasta_venc"] = np.where(ch["sin_vencer"], np.nan,
                                   tg.realized_vol(cumvar, sym, ch["date_ef"], ch["expiration"]))
    flag = event_flag(all_events, sym, ch["date_ef"], ch["expiration"])
    sin_precio = ~ch["sin_vencer"].to_numpy() & ~np.isfinite(ch["S_T"].to_numpy())
    ch["evento_corporativo"] = np.where(sin_precio & (flag == ""), "sin_precio_venc", flag)
    for c in PANEL_FLOAT32:
        ch[c] = ch[c].astype("float32")
    # los contratos ya vencidos no van a volver a cotizar
    carry = carry[carry["expiration"] > ch["date"].max()]
    return ch, carry, n_venc


def build_panel(r, prices, curve, cal, desde=None, hasta=None) -> None:
    spot = data.load_spot()
    events, all_events = corporate_events(prices, spot)
    series = tg.price_series(prices, spot, events)
    cumvar = tg.cumulative_variance(series, "precio_adj")
    data_end = series["date"].max()
    hv = data.load_vol_history(columns=["date", "act_symbol", "hv_current"]).rename(columns={"hv_current": "hv"})
    hv["date"] = hv["date"].astype("datetime64[ns]")
    keep = ["act_symbol", "date", "spot", "spot_fuente", "spot_paridad", "spot_discrepa", "foto_intradia", "q_div"]
    ctx = (spot[keep], series, cumvar, events, all_events, hv, curve, cal, data_end)
    r.log_data(eventos=all_events["tipo"].value_counts().to_dict(), fin_datos=str(data_end.date()),
               filas_serie_precios=len(series))
    carry, totals = None, {"filas": 0, "vencidas_descartadas": 0}
    months = chain_months()
    for y, m in months:
        start, end = month_range(y, m)
        if desde is not None and start < pd.Timestamp(desde):
            if (end + pd.Timedelta(days=1)) >= pd.Timestamp(desde):
                # el mes anterior al pedido solo carga el carry para iv_prev
                ch = data.load_chain(start=start, end=end)
                _, carry, _ = panel_month(ch, ctx, carry)
            continue
        if hasta is not None and start > pd.Timestamp(hasta):
            break
        t0 = time.perf_counter()
        ch = data.load_chain(start=start, end=end)
        out, carry, n_venc = panel_month(ch, ctx, carry)
        data.save_panel(out[PANEL_COLUMNS], y, m)
        totals["filas"] += len(out)
        totals["vencidas_descartadas"] += n_venc
        print(f"{y}-{m:02d} {len(out)} filas {time.perf_counter() - t0:.1f} s", flush=True)
        del ch, out
        gc.collect()
    r.log_metrics(**totals)


PANEL_COLUMNS = [
    "date", "act_symbol", "expiration", "strike", "call_put", "date_ef", "dte", "T",
    "bid", "ask", "mid", "vol", "delta", "gamma", "theta", "vega", "rho",
    "spot", "spot_fuente", "spot_paridad", "spot_discrepa", "r", "q", "q_div", "log_moneyness", "moneyness_std",
    "hv", "iv_mid", "date_prev", "iv_prev", "vol_prev", "bs_hv", "bs_iv_prev",
    "S_T", "st_fuente", "pago", "pago_desc", "rv_hasta_venc",
    "bid_cero", "cruzada", "foto_intradia", "evento_corporativo", "sin_vencer",
]


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("etapas", nargs="*", default=["spot", "panel"])
    ap.add_argument("--desde", default=None)
    ap.add_argument("--hasta", default=None)
    args = ap.parse_args(argv)
    with tracking.run("build_panel", params={**PARAMS, "etapas": args.etapas, "desde": args.desde, "hasta": args.hasta}) as r:
        with r.step("insumos"):
            prices, curve, cal = load_inputs()
        if "spot" in args.etapas:
            with r.step("spot"):
                spot = build_spot(r, prices, curve, cal)
                data.save_spot(spot)
        if "panel" in args.etapas:
            with r.step("panel"):
                build_panel(r, prices, curve, cal, args.desde, args.hasta)


if __name__ == "__main__":
    main()
