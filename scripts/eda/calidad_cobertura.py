# Cobertura y ausencias, acciones que entran y salen, las 466 sin Yahoo (supervivencia), strikes que aparecen y
# desaparecen, huecos de FRED y de Yahoo contra las fechas de la cadena, cambios de simbolo

import calidad_common as cc
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from opciones import data, stats, tracking


def snapshot_dates(inv: pd.DataFrame) -> list:
    # una fecha por mes, la de la cadena mas cercana al dia 15
    d = pd.Series(sorted(inv["date"].unique()))
    out = []
    for p, g in d.groupby(d.dt.to_period("M")):
        out.append(g.iloc[np.argmin(np.abs((g - (p.start_time + pd.Timedelta(days=14))).dt.days))])
    return out


def snapshot(dates) -> pd.DataFrame:
    f = cc.CACHE / "snapshot_mensual.parquet"
    if f.exists():
        return pd.read_parquet(f)
    r = cc.rates()
    parts = []
    for d in dates:
        df = data.load_chain(start=d, end=d)
        df = pd.merge_asof(df.sort_values("date"), r, on="date", direction="backward")
        df["T"] = (df["expiration"] - df["date"]).dt.days / 365.0
        sp = cc.parity_spot(df)
        df = df.merge(sp, on=["date", "act_symbol"], how="left")
        parts.append(df)
    out = pd.concat(parts, ignore_index=True)
    out.to_parquet(f, index=False)
    return out


def por_accion(snap: pd.DataFrame, inv: pd.DataFrame, v: pd.DataFrame) -> pd.DataFrame:
    q = snap[snap["bid"] > 0].copy()
    q["otm"] = np.where(q["call_put"] == "Call", 1, -1) * np.log(q["strike"] / q["spot"])
    q["rel_spread"] = (q["ask"] - q["bid"]) / ((q["ask"] + q["bid"]) / 2)
    atm = q[q["otm"].abs() < 0.05]
    s1 = atm.groupby("act_symbol").agg(spread_atm=("rel_spread", "median"), iv_fuente_atm=("vol", lambda x: x[x > 0].median()),
                                       spot_med=("spot", "median"))
    life = inv.groupby("act_symbol").agg(primera=("date", "min"), ultima=("date", "max"), fechas=("date", "nunique"),
                                         filas=("n", "sum"), bid0=("bid0", "sum"), iv_na=("iv_na", "sum"))
    life["frac_bid0"] = life["bid0"] / life["filas"]
    life["frac_iv_na"] = life["iv_na"] / life["filas"]
    life["filas_por_fecha"] = life["filas"] / life["fechas"]
    vv = v.groupby("act_symbol").agg(iv_current_med=("iv_current", "median"), hv_current_med=("hv_current", "median"),
                                     iv_na_vh=("iv_current", lambda x: x.isna().mean()))
    return life.join(s1).join(vv)


def supervivencia(pa: pd.DataFrame, inv: pd.DataFrame, yahoo_syms: set, r) -> dict:
    res = {}
    pa = pa.copy()
    pa["yahoo"] = pa.index.isin(yahoo_syms)
    end = inv["date"].max()
    pa["activa_al_final"] = pa["ultima"] >= end - pd.Timedelta(days=30)
    res["acciones"] = len(pa)
    res["sin_yahoo"] = int((~pa["yahoo"]).sum())
    res["tabla_yahoo_vs_activa"] = pd.crosstab(pa["yahoo"], pa["activa_al_final"]).to_dict()
    res["pct_sin_yahoo_entre_inactivas"] = float(100 * (~pa.loc[~pa["activa_al_final"], "yahoo"]).mean())
    res["pct_sin_yahoo_entre_activas"] = float(100 * (~pa.loc[pa["activa_al_final"], "yahoo"]).mean())
    res["asociacion_yahoo_activa"] = stats.chi2_cramers_v(pd.crosstab(pa["yahoo"], pa["activa_al_final"])).to_dict()
    inv = inv.assign(yahoo=inv["act_symbol"].isin(yahoo_syms), year=inv["date"].dt.year)
    share = inv.groupby("year").apply(lambda g: g.loc[~g["yahoo"], "n"].sum() / g["n"].sum())
    res["pct_filas_sin_yahoo_por_anio"] = (100 * share).round(2).to_dict()
    comp = {}
    for c in ["spread_atm", "iv_fuente_atm", "iv_current_med", "hv_current_med", "frac_bid0", "frac_iv_na",
              "filas_por_fecha", "fechas", "spot_med", "iv_na_vh"]:
        x = pa.loc[pa["yahoo"], c].dropna().to_numpy()
        y = pa.loc[~pa["yahoo"], c].dropna().to_numpy()
        t = stats.two_sample_compare(x, y, n_boot=2000)
        comp[c] = {"mediana_con_yahoo": float(np.median(x)), "mediana_sin_yahoo": float(np.median(y)),
                   "cliffs_delta": t.mann_whitney.effect, "p_mw": t.mann_whitney.p_value,
                   "dif_mediana": t.median_diff.to_dict(), "n_con": len(x), "n_sin": len(y)}
    p = stats.holm([v["p_mw"] for v in comp.values()])
    for (k, v), pp in zip(comp.items(), p):
        v["p_holm"] = float(pp)
    res["comparacion"] = comp
    print(pd.DataFrame(comp).T.drop(columns=["dif_mediana"]).to_string())

    # acciones activas por mes, altas y bajas
    first = pa["primera"].dt.to_period("M").value_counts().sort_index()
    last = pa["ultima"].dt.to_period("M").value_counts().sort_index()
    act = inv.groupby(inv["date"].dt.to_period("M"))["act_symbol"].nunique()
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    ax = axes[0]
    ax.plot(act.index.to_timestamp(), act.values, label="acciones con cadena en el mes")
    act_y = inv[inv["yahoo"]].groupby(inv["date"].dt.to_period("M"))["act_symbol"].nunique()
    ax.plot(act_y.index.to_timestamp(), act_y.values, label="de ellas con precio en Yahoo")
    ax.set_ylabel("Acciones")
    ax.set_xlabel("Mes")
    ax.set_title("Acciones activas por mes")
    ax.legend()
    ax = axes[1]
    data_ = [pa.loc[pa["yahoo"], "iv_current_med"].dropna(), pa.loc[~pa["yahoo"], "iv_current_med"].dropna()]
    ax.hist(data_[0], bins=60, range=(0, 2), alpha=0.6, density=True, label=f"con Yahoo (n={len(data_[0])})")
    ax.hist(data_[1], bins=60, range=(0, 2), alpha=0.6, density=True, label=f"sin Yahoo (n={len(data_[1])})")
    ax.set_xlabel("IV mediana de la acción (iv_current)")
    ax.set_ylabel("Densidad")
    ax.set_title("Las acciones sin Yahoo son más volátiles")
    ax.legend()
    res["fig"] = cc.savefig(fig, "cob_supervivencia")
    res["altas_por_anio"] = first.groupby(first.index.year).sum().to_dict()
    res["bajas_por_anio"] = last.groupby(last.index.year).sum().to_dict()

    # sector, info de Yahoo si ya existe
    try:
        info = data.load_raw_external("info")
        res["info_filas"] = len(info)
    except FileNotFoundError:
        try:
            info = pd.read_csv(cc.ROOT / "data" / "raw" / "external" / "info_parts.csv")
            res["info_parcial_filas"] = len(info)
        except FileNotFoundError:
            info = None
    if info is not None and "sector" in info:
        cov = pa.index.isin(info.loc[info["sector"].notna(), "act_symbol"])
        res["acciones_con_sector"] = int(cov.sum())
        res["acciones_sin_yahoo_con_sector"] = int((cov & ~pa["yahoo"].to_numpy()).sum())
    return res


def contratos(df: pd.DataFrame, r) -> dict:
    # strikes que aparecen y desaparecen en la muestra
    res = {}
    df = df[["date", "act_symbol", "expiration", "strike", "call_put", "otm", "dte", "bid0"]].copy()
    df = df[df["call_put"] == "Call"]
    df = df.sort_values(["act_symbol", "expiration", "strike", "date"])
    g = df.groupby(["act_symbol", "expiration", "strike"], observed=True)
    df["next_date"] = g["date"].shift(-1)
    # fecha siguiente de la serie (accion, vencimiento)
    se = df[["act_symbol", "expiration", "date"]].drop_duplicates().sort_values(["act_symbol", "expiration", "date"])
    se["date_sig_serie"] = se.groupby(["act_symbol", "expiration"], observed=True)["date"].shift(-1)
    df = df.merge(se, on=["act_symbol", "expiration", "date"], how="left")
    hay_sig = df["date_sig_serie"].notna()
    d = df[hay_sig]
    sale = d["next_date"].isna() | (d["next_date"] > d["date_sig_serie"])
    res["pct_contrato_ausente_fecha_siguiente"] = float(100 * sale.mean())
    vuelve = d["next_date"].notna() & (d["next_date"] > d["date_sig_serie"])
    res["pct_salen_y_vuelven"] = float(100 * vuelve.sum() / max(sale.sum(), 1))
    b = pd.cut(d["otm"].abs(), [0, 0.05, 0.1, 0.2, 0.3, 0.5, 5])
    tab = (100 * sale.groupby(b, observed=True).mean()).round(2)
    res["pct_sale_por_abs_moneyness"] = {str(k): float(v) for k, v in tab.items()}
    X = pd.DataFrame({"abs_otm": d["otm"].abs(), "log_dte": np.log1p(d["dte"].clip(lower=0)), "bid0": d["bid0"].astype(float)})
    res["logit_sale"] = cc.logit_effects(X, sale)
    # strikes por fecha, accion y vencimiento
    n_k = df.groupby(["date", "act_symbol", "expiration"], observed=True)["strike"].nunique()
    res["strikes_por_venc_cuantiles"] = n_k.quantile([.05, .25, .5, .75, .95]).to_dict()
    # rango cubierto de moneyness
    rng_ = df.groupby(["date", "act_symbol", "expiration"], observed=True)["otm"].agg(["min", "max"])
    res["moneyness_min_mediana"] = float(rng_["min"].median())
    res["moneyness_max_mediana"] = float(rng_["max"].median())
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(range(len(tab)), tab.values, color="tab:orange")
    ax.set_xticks(range(len(tab)), [str(i) for i in tab.index], rotation=30)
    ax.set_xlabel("|log(K/S)|")
    ax.set_ylabel("% que no aparece en la fecha siguiente")
    ax.set_title("Contratos que desaparecen de la cadena, por distancia al dinero")
    res["fig"] = cc.savefig(fig, "cob_contratos_salen")
    return res


def fred_yahoo(inv: pd.DataFrame, yahoo_syms: set, r) -> dict:
    res = {}
    fr = data.load_raw_external("fred")
    cd = pd.Series(sorted(inv["date"].unique()))
    fd = set(fr["date"])
    res["fred_na_por_columna"] = fr.drop(columns="date").isna().sum().to_dict()
    na_dates = fr.loc[fr["dgs3mo"].isna(), "date"]
    res["fred_fechas_dgs3mo_na"] = len(na_dates)
    res["fechas_cadena_sin_fila_fred"] = int((~cd.isin(fd)).sum())
    res["fechas_cadena_con_dgs3mo_na"] = int(cd.isin(set(na_dates)).sum())
    res["fechas_cadena_con_vix_na"] = int(cd.isin(set(fr.loc[fr["vixcls"].isna(), "date"])).sum())
    miss = cd[~cd.isin(fd) | cd.isin(set(na_dates))]
    res["dias_semana_fechas_cadena_sin_tasa"] = miss.dt.day_name().value_counts().to_dict()
    res["ejemplos_fechas_cadena_sin_tasa"] = [str(x.date()) for x in miss.head(15)]
    # dias hasta el ultimo valor valido de tasa, para merge asof hacia atras
    valid = fr.loc[fr["dgs3mo"].notna(), ["date"]].assign(fd=lambda x: x["date"])
    m = pd.merge_asof(pd.DataFrame({"date": cd.astype("datetime64[ms]")}),
                      valid.astype({"date": "datetime64[ms]", "fd": "datetime64[ms]"}), on="date",
                      direction="backward")
    gap = (m["date"] - m["fd"]).dt.days
    res["dias_al_ultimo_dato_fred_max"] = int(gap.max())
    res["dias_al_ultimo_dato_fred_dist"] = gap.value_counts().sort_index().to_dict()

    # Yahoo contra la cadena, solo acciones con precio
    p = data.load_raw_external("prices")[["date", "act_symbol", "close"]]
    pk = set(zip(p["date"], p["act_symbol"]))
    ii = inv[inv["act_symbol"].isin(yahoo_syms)][["date", "act_symbol"]]
    falta = np.array([(d, s) not in pk for d, s in zip(ii["date"], ii["act_symbol"])])
    res["pct_fecha_accion_cadena_sin_yahoo"] = float(100 * falta.mean())
    res["sin_yahoo_por_dia_semana_pct"] = (100 * pd.Series(falta).groupby(ii["date"].dt.day_name().to_numpy()).mean()
                                           ).round(2).to_dict()
    res["sin_yahoo_por_anio_pct"] = (100 * pd.Series(falta).groupby(ii["date"].dt.year.to_numpy()).mean()).round(2).to_dict()
    # acciones con Yahoo que empieza despues que la cadena (IPO, o ticker reusado)
    py = p.groupby("act_symbol")["date"].agg(["min", "max"])
    cy = inv[inv["act_symbol"].isin(yahoo_syms)].groupby("act_symbol")["date"].agg(["min", "max"])
    j = cy.join(py, rsuffix="_y")
    res["acciones_yahoo_empieza_despues_cadena"] = int((j["min_y"] > j["min"] + pd.Timedelta(days=7)).sum())
    res["acciones_yahoo_termina_antes_cadena"] = int((j["max_y"] < j["max"] - pd.Timedelta(days=7)).sum())
    res["yahoo_close_na"] = int(p["close"].isna().sum())
    res["yahoo_close_no_positivo"] = int((p["close"] <= 0).sum())
    return res


def paridad_vs_yahoo(snap: pd.DataFrame, yahoo_syms: set) -> dict:
    # spot por paridad contra el cierre de Yahoo desajustado, detecta splits mal desajustados y tickers reusados
    sp = snap[["date", "act_symbol", "spot"]].drop_duplicates()
    sp = sp[sp["act_symbol"].isin(yahoo_syms) & sp["spot"].notna()]
    y = cc.yahoo_raw_close(sorted(sp["act_symbol"].unique()))
    m = sp.merge(y, on=["date", "act_symbol"])
    m["err"] = (m["spot"] / m["close_raw"] - 1)
    a = m["err"].abs()
    res = {"n": len(m), "error_rel_cuantiles": a.quantile([.5, .75, .9, .95, .99]).round(4).to_dict(),
           "pct_dentro_1pct": float(100 * (a < 0.01).mean()), "pct_mas_10pct": float(100 * (a > 0.10).mean())}
    bad = m[a > 0.25]
    res["fecha_accion_mas_25pct"] = len(bad)
    ratio = (m["spot"] / m["close_raw"])
    # ratios cercanos a un split (2, 3, 4, 1/2...) indican desajuste de splits
    near = lambda x, k: (np.abs(np.log(x) - np.log(k)) < 0.05)  # noqa: E731
    res["mas_25pct_con_ratio_de_split"] = int(sum(near(ratio[a > 0.25], k).sum()
                                                  for k in [2, 3, 4, 5, 10, 1 / 2, 1 / 3, 1 / 4, 1 / 5, 1 / 10, 1.5, 2 / 3]))
    sym_bad = m.assign(b=a > 0.25).groupby("act_symbol")["b"].mean()
    res["acciones_con_desajuste_persistente"] = int((sym_bad > 0.5).sum())
    res["ejemplos_desajuste"] = sym_bad[sym_bad > 0.5].sort_values(ascending=False).head(15).round(2).to_dict()
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(m["err"].clip(-0.2, 0.2), bins=200, color="tab:blue")
    ax.set_yscale("log")
    ax.set_xlabel("spot por paridad / cierre Yahoo desajustado - 1 (recortado a +-20%)")
    ax.set_ylabel("Fecha y acción")
    ax.set_title("Paridad put-call contra Yahoo, una fecha por mes")
    res["fig"] = cc.savefig(fig, "cob_paridad_vs_yahoo")
    return res


def cambios_simbolo(v: pd.DataFrame, inv: pd.DataFrame) -> dict:
    # una accion termina y otra empieza a los pocos dias con el mismo maximo y minimo anual de hv y la misma fecha
    # del maximo, la historia de la vol viaja con la empresa y no con el ticker
    life = inv.groupby("act_symbol")["date"].agg(["min", "max"])
    end = inv["date"].max()
    fin = life[life["max"] < end - pd.Timedelta(days=30)]
    ini = life[life["min"] > inv["date"].min() + pd.Timedelta(days=30)]
    vv = v.set_index(["act_symbol", "date"])[["hv_year_high", "hv_year_low", "hv_year_high_date"]]
    pares = []
    for s, row in fin.iterrows():
        cand = ini[(ini["min"] > row["max"]) & (ini["min"] <= row["max"] + pd.Timedelta(days=7))]
        if (s, row["max"]) not in vv.index:
            continue
        a = vv.loc[(s, row["max"])]
        hits = []
        for c, rc in cand.iterrows():
            if (c, rc["min"]) not in vv.index:
                continue
            b = vv.loc[(c, rc["min"])]
            if (abs(a["hv_year_high"] / b["hv_year_high"] - 1) < 0.005 and abs(a["hv_year_low"] / b["hv_year_low"] - 1) < 0.005
                    and a["hv_year_high_date"] == b["hv_year_high_date"]):
                hits.append(c)
        if len(hits) == 1:
            pares.append((s, hits[0], str(row["max"].date()), str(life.loc[hits[0], "min"].date())))
    return {"acciones_que_terminan": len(fin), "acciones_que_empiezan_despues_del_primer_mes": len(ini),
            "candidatos_cambio_ticker": len(pares), "ejemplos": pares[:25]}


def main() -> None:
    with tracking.run("eda_calidad_cobertura", params={"seed": cc.SEED, "snapshot": "una fecha por mes"}) as r:
        with r.step("carga"):
            inv = pd.read_parquet(cc.CACHE / "inventario_fecha_accion.parquet")
            v = data.load_vol_history()
            yahoo_syms = set(data.load_raw_external("prices")["act_symbol"].unique())
        with r.step("snapshot"):
            snap = snapshot(snapshot_dates(inv))
            r.log_data(snapshot_filas=len(snap), snapshot_fechas=snap["date"].nunique())
        out = {}
        with r.step("supervivencia"):
            pa = por_accion(snap, inv, v)
            out["supervivencia"] = supervivencia(pa, inv, yahoo_syms, r)
        with r.step("contratos"):
            out["contratos"] = contratos(cc.load_sample_chain(), r)
        with r.step("fred_yahoo"):
            out["fred_yahoo"] = fred_yahoo(inv, yahoo_syms, r)
        with r.step("paridad"):
            out["paridad_vs_yahoo"] = paridad_vs_yahoo(snap, yahoo_syms)
        with r.step("simbolos"):
            out["cambios_simbolo"] = cambios_simbolo(v, inv)
        r.log_metrics(**out)
        import json
        print(json.dumps(tracking._jsonable(out), indent=1, ensure_ascii=False)[:25000])


if __name__ == "__main__":
    main()
