# Atipicos y valores imposibles en la cadena, cotas de no arbitraje, monotonia en strike y plazo,
# IV extremas, griegas, vencimientos pasados, cotizaciones congeladas y fechas de fin de semana

import calidad_common as cc
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from opciones import stats, tracking


def spot_mejor(df: pd.DataFrame) -> pd.Series:
    # cierre de Yahoo desajustado cuando existe, si no paridad put-call
    y = cc.yahoo_raw_close(df["act_symbol"].astype(str).unique())
    k = df[["date", "act_symbol"]].assign(act_symbol=lambda x: x["act_symbol"].astype(str))
    s = k.merge(y, on=["date", "act_symbol"], how="left")["close_raw"].to_numpy()
    # si Yahoo y paridad difieren mas de 10% se desconfia de Yahoo (split mal desajustado)
    par = df["spot"].to_numpy()
    use_y = np.isfinite(s) & (~np.isfinite(par) | (np.abs(s / par - 1) < 0.10))
    return pd.Series(np.where(use_y, s, par), index=df.index), use_y


def cotas(df: pd.DataFrame, S: pd.Series) -> dict:
    call = (df["call_put"] == "Call").to_numpy()
    K, bid, ask = df["strike"].to_numpy(), df["bid"].to_numpy(), df["ask"].to_numpy()
    S = S.to_numpy()
    tol = np.maximum(0.05, 0.01 * S)
    ok = np.isfinite(S) & (df["dte"].to_numpy() >= 0)
    flags = {
        "call_bid_mayor_spot": call & (bid > S + tol),
        "call_ask_menor_intrinseco": call & (ask > 0) & (ask < S - K - tol),
        "put_bid_mayor_strike": ~call & (bid > K + tol),
        "put_ask_menor_intrinseco": ~call & (ask > 0) & (ask < K - S - tol),
        "strike_mas_3x_spot": K > 3 * S, "strike_menos_un_tercio_spot": K < S / 3,
    }
    res = {"n_evaluadas": int(ok.sum())}
    for k, f in flags.items():
        f = f & ok
        res[k] = {"n": int(f.sum()), "pct": float(100 * f.sum() / ok.sum())}
    intr = np.where(call, np.maximum(S - K, 0), np.maximum(K - S, 0))
    viol = (flags["call_ask_menor_intrinseco"] | flags["put_ask_menor_intrinseco"]) & ok
    res["ask_menor_intrinseco_por_anio_pct"] = (100 * pd.Series(viol).groupby(df["year"].to_numpy()).mean()).round(3).to_dict()
    res["ask_menor_intrinseco_faltante_mediano_rel"] = float(np.median((intr[viol] - ask[viol]) / S[viol])) \
        if viol.any() else None
    res["ask_menor_intrinseco_por_moneyness_pct"] = (100 * pd.Series(viol[ok]).groupby(
        df.loc[ok, "otm_bin"].to_numpy(), observed=True).mean()).round(3).to_dict()
    res["_viol"] = viol
    return res


def monotonia(df: pd.DataFrame) -> dict:
    res = {}
    d = df[df["dte"] >= 0].sort_values(["date", "act_symbol", "expiration", "call_put", "strike"])
    g = d.groupby(["date", "act_symbol", "expiration", "call_put"], observed=True)
    nb, na_ = g["bid"].shift(-1), g["ask"].shift(-1)
    pb = g["ask"].shift(1)
    call = d["call_put"] == "Call"
    # call de strike mayor con bid por encima del ask del strike menor, put al reves
    v_call = call & (nb > d["ask"] + 1e-9) & (d["ask"] > 0)
    v_put = ~call & (d["bid"] > na_ + 1e-9) & (na_ > 0)
    res["vertical_call_pct"] = float(100 * v_call.sum() / call.sum())
    res["vertical_put_pct"] = float(100 * v_put.sum() / (~call).sum())
    res["vertical_n"] = int(v_call.sum() + v_put.sum())
    # delta monotona en strike (call decrece, put decrece en valor absoluto hacia strikes bajos)
    nd = g["delta"].shift(-1)
    res["delta_no_monotona_pct"] = float(100 * (((nd > d["delta"] + 1e-4)) & nd.notna()).mean())
    # calendario, mismo strike y lado, vencimiento mas largo con ask menor al bid del corto
    c = d[["date", "act_symbol", "strike", "call_put", "expiration", "bid", "ask"]].sort_values(
        ["date", "act_symbol", "call_put", "strike", "expiration"])
    gc = c.groupby(["date", "act_symbol", "call_put", "strike"], observed=True)
    ask_long = gc["ask"].shift(-1)
    v_cal = (ask_long < c["bid"] - 1e-9) & (ask_long > 0)
    res["calendario_pct"] = float(100 * v_cal.sum() / ask_long.notna().sum())
    res["calendario_n"] = int(v_cal.sum())
    res["calendario_por_lado_pct"] = (100 * v_cal.groupby(c["call_put"], observed=True).sum() /
                                      ask_long.notna().groupby(c["call_put"], observed=True).sum()).round(3).to_dict()
    return res


def iv_extremas(df: pd.DataFrame) -> dict:
    v = df.loc[~df["iv_na"], "vol"]
    res = {"cuantiles": v.quantile([.001, .01, .5, .99, .999]).round(4).to_dict(),
           "pct_mayor_2": float(100 * (v > 2).mean()), "pct_mayor_3": float(100 * (v > 3).mean()),
           "pct_tope_6": float(100 * (v >= 5.999).mean()), "pct_menor_005": float(100 * (v < 0.05).mean())}
    hi = df[~df["iv_na"] & (df["vol"] > 3)]
    res["iv_mayor_3_bid0_pct"] = float(100 * hi["bid0"].mean())
    res["iv_mayor_3_dte_mediana"] = float(hi["dte"].median())
    res["iv_mayor_3_abs_otm_mediana"] = float(hi["otm"].abs().median())
    res["iv_mayor_3_por_tramo_plazo_pct"] = (100 * (df.loc[~df["iv_na"], "vol"] > 3).groupby(
        df.loc[~df["iv_na"], "dte_bin"], observed=True).mean()).round(3).to_dict()
    # el valor nunca cambia dentro del vencimiento y lado? cuantos valores distintos
    nu = df[~df["iv_na"]].groupby(["date", "act_symbol", "expiration", "call_put"], observed=True)["vol"].nunique()
    res["grupos_con_una_sola_iv_pct"] = float(100 * (nu == 1).mean())
    res["grupos_con_una_sola_iv_por_anio_pct"] = (100 * (nu == 1).groupby(
        nu.index.get_level_values("date").year).mean()).round(1).to_dict()
    return res


def vencimientos(df: pd.DataFrame) -> dict:
    neg = df[df["dte"] < 0]
    res = {"pct_dte_negativo": float(100 * (df["dte"] < 0).mean()), "pct_dte_cero": float(100 * (df["dte"] == 0).mean()),
           "dte_negativo_valores": neg["dte"].value_counts().to_dict(),
           "dte_negativo_dia_semana": neg["date"].dt.day_name().value_counts().to_dict(),
           "dte_negativo_bid_positivo_pct": float(100 * (neg["bid"] > 0).mean()) if len(neg) else None,
           "fechas_fin_de_semana_filas": int((df["date"].dt.day_of_week >= 5).sum()),
           "fechas_sabado": int(df.loc[df["date"].dt.day_of_week == 5, "date"].nunique())}
    return res


def congeladas(df: pd.DataFrame, S: pd.Series) -> dict:
    # mismo bid y ask que la cotizacion anterior del contrato aunque el precio de la accion se movio
    d = df.assign(S=S)[["date", "act_symbol", "expiration", "strike", "call_put", "bid", "ask", "delta", "S", "year"]]
    d = d[(d["bid"] > 0)].sort_values(["act_symbol", "expiration", "strike", "call_put", "date"])
    g = d.groupby(["act_symbol", "expiration", "strike", "call_put"], observed=True)
    pb, pa, pS, pdt = g["bid"].shift(1), g["ask"].shift(1), g["S"].shift(1), g["date"].shift(1)
    has = pb.notna() & ((d["date"] - pdt).dt.days <= 5)
    same = has & (d["bid"] == pb) & (d["ask"] == pa)
    move = (d["delta"].abs() * (d["S"] - pS).abs())
    # se esperaba que el medio se moviera mas de 2 ticks de 0.05
    stale = same & (move > 0.10)
    res = {"pct_igual_a_anterior": float(100 * same.sum() / has.sum()),
           "pct_congelada_con_movimiento": float(100 * stale.sum() / has.sum()),
           "congelada_por_anio_pct": (100 * stale.groupby(d["year"]).sum() / has.groupby(d["year"]).sum()).round(3).to_dict()}
    # rachas de cotizacion identica
    run_id = (~same).groupby([d["act_symbol"], d["expiration"], d["strike"], d["call_put"]], observed=True).cumsum()
    lens = same.groupby([d["act_symbol"], d["expiration"], d["strike"], d["call_put"], run_id], observed=True).sum()
    lens = lens[lens > 0]
    res["rachas_iguales_largo_cuantiles"] = lens.quantile([.5, .9, .99, 1]).to_dict()
    res["rachas_5_o_mas"] = int((lens >= 5).sum())
    # cadena entera identica a la fecha anterior (foto repetida)
    ch = df[["date", "act_symbol", "expiration", "strike", "call_put", "bid", "ask"]].copy()
    ch["h"] = pd.util.hash_pandas_object(ch[["expiration", "strike", "call_put", "bid", "ask"]], index=False)
    hs = ch.groupby(["act_symbol", "date"], observed=True)["h"].agg(lambda x: int(np.sort(x.to_numpy()).sum() % (2 ** 61)))
    hs = hs.reset_index().sort_values(["act_symbol", "date"])
    hs["prev"] = hs.groupby("act_symbol", observed=True)["h"].shift(1)
    rep = hs["h"] == hs["prev"]
    res["fecha_accion_cadena_identica_a_anterior"] = int(rep.sum())
    res["fecha_accion_cadena_identica_pct"] = float(100 * rep.mean())
    res["cadena_identica_dia_semana"] = hs.loc[rep, "date"].dt.day_name().value_counts().to_dict()
    res["cadena_identica_por_anio_pct"] = (100 * rep.groupby(hs["date"].dt.year).mean()).round(2).to_dict()
    # fechas donde casi todas las acciones repiten la foto anterior, feriados de la bolsa
    fr = rep.groupby(hs["date"]).mean()
    fer = fr[fr > 0.5]
    res["fechas_foto_repetida_mayoria"] = len(fer)
    res["fechas_foto_repetida_lista"] = [f"{d.date()} {d.day_name()}" for d in fer.index]
    res["filas_en_fechas_repetidas_pct"] = float(100 * df["date"].isin(fer.index).mean())
    res["cadena_identica_fuera_de_esas_fechas_pct"] = float(100 * rep[~hs["date"].isin(fer.index)].mean())
    return res


def main() -> None:
    with tracking.run("eda_calidad_atipicos", params={"seed": cc.SEED, "acciones": cc.N_SAMPLE_SYMBOLS,
                                                       "tolerancia_cotas": "max(0.05, 1% del spot)"}) as r:
        with r.step("carga"):
            df = cc.load_sample_chain()
            S, use_y = spot_mejor(df)
            r.log_data(filas=len(df), pct_spot_yahoo=float(100 * use_y.mean()),
                       pct_sin_spot=float(100 * (~np.isfinite(S)).mean()))
        out = {}
        with r.step("cotas"):
            out["cotas"] = cotas(df, S)
            viol = out["cotas"].pop("_viol")
        with r.step("monotonia"):
            out["monotonia"] = monotonia(df)
        with r.step("iv"):
            out["iv_extremas"] = iv_extremas(df)
        with r.step("vencimientos"):
            out["vencimientos"] = vencimientos(df)
        with r.step("congeladas"):
            out["congeladas"] = congeladas(df, S)
        inv = pd.read_parquet(cc.CACHE / "inventario_fecha_accion.parquet")
        wd = inv["date"].dt.day_of_week
        out["base_completa"] = {
            "filas_sabado": int(inv.loc[wd == 5, "n"].sum()), "filas_domingo": int(inv.loc[wd == 6, "n"].sum()),
            "fechas_sabado": int(inv.loc[wd == 5, "date"].nunique()),
            "sabados_por_anio": inv.loc[wd == 5].groupby(inv["date"].dt.year)["date"].nunique().to_dict(),
            "filas_venc_pasado_o_hoy": int(inv["venc_pasado"].sum()),
            "fecha_accion_con_dte_negativo": int((inv["dte_min"] < 0).sum()),
            "filas_cruzadas": int(inv["cruzada"].sum()), "filas_trabadas": int(inv["trabada"].sum()),
            "filas_iv_tope": int(inv["iv_tope"].sum()), "filas_iv_mayor_3": int(inv["iv_gt3"].sum()),
            "filas_total": int(inv["n"].sum())}
        with r.step("figura"):
            fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
            v = df.loc[~df["iv_na"], "vol"]
            axes[0].hist(v.clip(0, 6.2), bins=200, color="tab:red")
            axes[0].set_yscale("log")
            axes[0].axvline(3, color="k", ls="--", lw=0.8)
            axes[0].set_xlabel("IV de la fuente (vol), sin los -1")
            axes[0].set_ylabel("Filas")
            axes[0].set_title("IV de la fuente, cola y tope en 6")
            yy = pd.DataFrame(out["congeladas"]["congelada_por_anio_pct"], index=["congelada"]).T
            yy["ask bajo intrínseco"] = pd.Series(out["cotas"]["ask_menor_intrinseco_por_anio_pct"])
            yy.plot(ax=axes[1], marker="o")
            axes[1].set_ylabel("% de filas")
            axes[1].set_xlabel("Año")
            axes[1].set_title("Cotizaciones congeladas y ask bajo el valor intrínseco")
            out["fig"] = cc.savefig(fig, "atip_iv_congeladas")
        r.log_metrics(**out)
        import json
        print(json.dumps(tracking._jsonable(out), indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
