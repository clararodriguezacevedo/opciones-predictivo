# Datos de las figuras de la presentacion, cada bloque deja una tabla chica en reports/figures/presentacion/datos
# Base completa para conteos, lotería por tramos y casos famosos, muestra de 4% (semilla 42, de senal_base) para
# calibración, prima en el tiempo y piso de ruido. Necesita las caches de senal_base.py

import numpy as np
import pandas as pd
import pres_estilo as pe
import senal_common as sc

from opciones import data, pricing, tracking

UNIV = {"dte": (7, 60), "otm": 0.30, "mid": 0.10}
OTM_EDGES = [-0.30, -0.10, -0.03, 0.03, 0.10, 0.20, 0.30]
OTM_LABELS = ["ITM profunda", "ITM", "ATM", "OTM", "OTM lejos", "OTM muy lejos"]
N_BOOT = 1000


def universo(m: pd.DataFrame) -> pd.DataFrame:
    m = m[m["limpio"]]
    m = m[m["dte"].between(*UNIV["dte"]) & (m["mid"] >= UNIV["mid"])]
    S = m["spot"].to_numpy(float)
    m = m.assign(es_call=m["call_put"].eq("Call"), y=m["pago_desc"] / S, p_mid=m["mid"] / S,
                 p_bs=m["bs_hv"] / S)
    m["otm"] = np.where(m["es_call"], 1.0, -1.0) * m["log_moneyness"]
    m = m[(m["otm"].abs() <= UNIV["otm"]) & np.isfinite(m[["y", "p_mid", "p_bs"]]).all(axis=1)]
    return m.reset_index(drop=True)


def cobertura(r) -> None:
    rows = []
    for y in range(2019, 2027):
        c = data.load_chain(start=f"{y}-01-01", end=f"{y}-12-31", columns=["date", "act_symbol"])
        rows.append({"anio": y, "filas": len(c), "acciones": c["act_symbol"].nunique(), "fechas": c["date"].nunique()})
        del c
    cob = pd.DataFrame(rows)
    emb = sc.load_cache("embudo").groupby("anio")[["total", "mid_010"]].sum().reset_index()
    cob = cob.merge(emb.rename(columns={"total": "panel", "mid_010": "universo"}), on="anio", how="left")
    pe.guardar_tabla(cob, "cobertura")
    vh = data.load_vol_history(columns=["date", "act_symbol"])
    pr = data.load_raw_external("prices")
    r.log_metrics(filas_cadena=int(cob["filas"].sum()), filas_panel=int(cob["panel"].sum()),
                  filas_universo=int(cob["universo"].sum()), acciones_vol_history=int(vh["act_symbol"].nunique()),
                  filas_yahoo=len(pr), acciones_yahoo=int(pr["act_symbol"].nunique()),
                  primera_fecha=str(vh["date"].min().date()), ultima_fecha=str(vh["date"].max().date()))


def supervivencia(r) -> None:
    vh = data.load_vol_history(columns=["date", "act_symbol", "iv_current", "hv_current"])
    vh["date"] = vh["date"].astype("datetime64[ns]")
    fin = vh["date"].max()
    yahoo = set(data.load_raw_external("prices")["act_symbol"].unique())
    acc = vh.groupby("act_symbol").agg(primera=("date", "min"), ultima=("date", "max"), fechas=("date", "size"),
                                      iv=("iv_current", "median"), hv=("hv_current", "median")).reset_index()
    acc["desaparece"] = acc["ultima"] < fin - pd.Timedelta(days=30)
    acc["sin_yahoo"] = ~acc["act_symbol"].isin(yahoo)
    pe.guardar_tabla(acc, "supervivencia_acciones")
    vh["mes"] = vh["date"].dt.to_period("M").dt.to_timestamp()
    act = vh.merge(acc[["act_symbol", "desaparece"]], on="act_symbol").groupby(["mes", "desaparece"])["act_symbol"]
    act = act.nunique().unstack(fill_value=0).rename(columns={False: "siguen", True: "desaparecen"}).reset_index()
    pe.guardar_tabla(act, "supervivencia_mensual")
    d, s = acc[acc["desaparece"]], acc[~acc["desaparece"]]
    r.log_metrics(acciones=len(acc), desaparecen=len(d), sin_yahoo=int(acc["sin_yahoo"].sum()),
                  sin_yahoo_y_desaparecen=int((acc["sin_yahoo"] & acc["desaparece"]).sum()),
                  iv_mediana_desaparecen=float(d["iv"].median()), iv_mediana_siguen=float(s["iv"].median()),
                  hv_mediana_desaparecen=float(d["hv"].median()), hv_mediana_siguen=float(s["hv"].median()),
                  fechas_mediana_desaparecen=float(d["fechas"].median()), fechas_mediana_siguen=float(s["fechas"].median()))


def sonrisa(r, sym="AAPL", fecha="2025-09-10", venc="2025-10-10") -> None:
    cols = ["expiration", "strike", "call_put", "dte", "bid", "mid", "spot", "log_moneyness", "hv", "iv_mid",
            "rv_hasta_venc", "S_T"]
    p = data.load_panel(symbols=[sym], start=fecha, end=fecha, columns=cols)
    pe.guardar_tabla(p.sort_values(["expiration", "call_put", "strike"]), "cadena")
    p = p[(p["expiration"] == pd.Timestamp(venc)) & (p["bid"] > 0)]
    # fuera del dinero de cada lado, puts debajo del spot y calls arriba
    otm = np.where(p["call_put"] == "Call", p["log_moneyness"] >= 0, p["log_moneyness"] < 0)
    p = p[otm & p["iv_mid"].notna()].sort_values("strike")
    pe.guardar_tabla(p, "sonrisa")
    r.log_metrics(sonrisa_simbolo=sym, sonrisa_fecha=fecha, sonrisa_venc=venc, sonrisa_strikes=len(p),
                  sonrisa_spot=float(p["spot"].iloc[0]), sonrisa_hv=float(p["hv"].iloc[0]),
                  sonrisa_rv=float(p["rv_hasta_venc"].iloc[0]), sonrisa_iv_min=float(p["iv_mid"].min()),
                  sonrisa_iv_max=float(p["iv_mid"].max()))


def loteria(r) -> None:
    # base completa limpia, precio total sobre pago total por tipo y moneyness neutral (log K/S), IC por vencimiento
    b = sc.load_cache("agg_base")
    b = b[b["variante"] == "limpio"]
    g = b.groupby(["call_put", "mny_bin", "expiration"], observed=True)[["n2", "p2_mid", "p2_bs_hv", "y2"]].sum()
    rows = []
    for (cp, mb), sub in g.groupby(level=[0, 1], observed=True):
        rm = sc.block_boot_ratio(sub["p2_mid"], sub["y2"], N_BOOT)
        rb = sc.block_boot_ratio(sub["p2_bs_hv"], sub["y2"], N_BOOT)
        rows.append({"call_put": cp, "mny_bin": mb, "n": sub["n2"].sum(), "vencimientos": len(sub),
                     "r_mid": rm[0], "r_mid_lo": rm[1], "r_mid_hi": rm[2],
                     "r_bs": rb[0], "r_bs_lo": rb[1], "r_bs_hi": rb[2]})
    t = pd.DataFrame(rows)
    t["orden"] = t["mny_bin"].map({k: i for i, k in enumerate(sc.MNY_LABELS)})
    pe.guardar_tabla(t.sort_values(["call_put", "orden"]), "loteria")
    tot = b.groupby("expiration")[["p2_mid", "p2_bs_hv", "y2"]].sum()
    r.log_metrics(loteria_ratio_mid_total=sc.block_boot_ratio(tot["p2_mid"], tot["y2"], N_BOOT),
                  loteria_ratio_bs_total=sc.block_boot_ratio(tot["p2_bs_hv"], tot["y2"], N_BOOT),
                  loteria_filas=float(b["n2"].sum()))


def calibracion(r, u: pd.DataFrame) -> None:
    # cada rival por deciles de su propia prediccion, y tramos por desvios de HV como en target.md
    rows = []
    for k in ("p_mid", "p_bs"):
        dec = pd.qcut(u[k].rank(method="first"), 10, labels=False) + 1
        g = u.groupby(dec).agg(precio=(k, "sum"), pago=("y", "sum"), n=("y", "size"))
        for d, row in g.iterrows():
            sub = u[dec == d].groupby("expiration")[[k, "y"]].sum()
            ci = sc.block_boot_ratio(sub["y"], sub[k], N_BOOT)
            rows.append({"rival": k, "decil": d, "n": row["n"], "pago_sobre_precio": ci[0], "lo": ci[1], "hi": ci[2]})
    pe.guardar_tabla(pd.DataFrame(rows), "calibracion")
    z = np.where(u["es_call"], 1.0, -1.0) * u["moneyness_std"]
    out = []
    for nombre, mask in (("z_hv mayor a 2", z > 2), ("otm mayor a 0.20", u["otm"] > 0.20)):
        for cp in ("Call", "Put"):
            s = u[mask & (u["call_put"] == cp)]
            out.append({"tramo": nombre, "call_put": cp, "n": len(s), "r_mid": s["p_mid"].sum() / s["y"].sum(),
                        "r_bs": s["p_bs"].sum() / s["y"].sum()})
    pe.guardar_tabla(pd.DataFrame(out), "tramo_segun_binning")


def prima_tiempo(r, m: pd.DataFrame) -> None:
    a = m[m["limpio"] & (m["otm"].abs() <= 0.05) & m["dte"].between(20, 40) & m["iv_mid"].between(0.01, 3)
          & m["rv_hasta_venc"].notna()].copy()
    a["mes"] = a["date"].dt.to_period("M").dt.to_timestamp()
    g = a.groupby("mes").agg(iv=("iv_mid", "median"), rv=("rv_hasta_venc", "median"), n=("iv_mid", "size"))
    vix = sc.vix_table()
    vix["mes"] = vix["date"].dt.to_period("M").dt.to_timestamp()
    g = g.join(vix.groupby("mes")["vixcls"].mean()).reset_index()
    pe.guardar_tabla(g, "prima_mensual")
    f = a.groupby("date").agg(iv=("iv_mid", "median"), rv=("rv_hasta_venc", "median"))
    c = m[m["limpio"] & m["iv_mid"].notna() & m["rv_hasta_venc"].notna()]
    r.log_metrics(prima_frac_fechas_iv_mayor=float((f["iv"] > f["rv"]).mean()), prima_fechas=len(f),
                  prima_dif_mediana_puntos=float((f["iv"] - f["rv"]).median() * 100),
                  prima_frac_contratos_iv_mayor=float((c["iv_mid"] > c["rv_hasta_venc"]).mean()),
                  prima_meses_rv_mayor=int((g["rv"] > g["iv"]).sum()), prima_meses=len(g))


def reportes(r, sym="NFLX") -> None:
    vh = data.load_vol_history(columns=["date", "act_symbol", "iv_current"]).dropna()
    vh = vh[vh["iv_current"] > 0].sort_values(["act_symbol", "date"]).reset_index(drop=True)
    vh["date"] = vh["date"].astype("datetime64[ns]")
    ev = sc.earnings_events()
    caso = vh[(vh["act_symbol"] == sym) & (vh["date"] >= "2025-06-01")]
    pe.guardar_tabla(caso, "reporte_caso")
    pe.guardar_tabla(ev[ev["act_symbol"] == sym], "reporte_caso_eventos")
    # camino medio de log IV alrededor de cada reporte en la parte diaria, relativo a 15 ruedas antes
    d = vh[vh["date"] >= "2025-01-01"].reset_index(drop=True)
    d["li"] = np.log(d["iv_current"])
    d["pos"] = d.groupby("act_symbol").cumcount()
    e = ev[ev["fecha_reporte"] >= "2025-02-01"].merge(d[["act_symbol", "date", "pos"]],
                                                      left_on=["act_symbol", "fecha_reporte"],
                                                      right_on=["act_symbol", "date"])
    key = d.set_index(["act_symbol", "pos"])["li"]
    caminos = {}
    for k in range(-20, 11):
        idx = pd.MultiIndex.from_arrays([e["act_symbol"], e["pos"] + k])
        caminos[k] = key.reindex(idx).to_numpy()
    M = pd.DataFrame(caminos)
    M = M.sub(M[-15], axis=0).dropna()
    path = pd.DataFrame({"k": M.columns, "media": M.mean().to_numpy(), "mediana": M.median().to_numpy(),
                         "p25": M.quantile(0.25).to_numpy(), "p75": M.quantile(0.75).to_numpy()})
    pe.guardar_tabla(path, "reporte_camino")
    r.log_metrics(reportes_eventos_total=len(ev), reportes_eventos_camino=len(M),
                  reportes_suba_previa=float(np.exp(M[-1].mean()) - 1),
                  reportes_caida_dia=float(np.exp((M[0] - M[-1]).mean()) - 1))


def famosos(r) -> None:
    # GME, cadena del 4 de enero de 2021 con vencimiento 29 de enero
    cols = ["expiration", "strike", "call_put", "dte", "bid", "ask", "mid", "spot", "S_T", "pago", "pago_desc"]
    g = data.load_panel(symbols=["GME"], start="2021-01-04", end="2021-01-04", columns=cols)
    g = g[(g["expiration"] == pd.Timestamp("2021-01-29")) & (g["call_put"] == "Call") & (g["bid"] > 0)]
    pe.guardar_tabla(g.sort_values("strike"), "gme_calls")
    r.log_metrics(gme_spot=float(g["spot"].iloc[0]), gme_st=float(g["S_T"].iloc[0]), gme_calls=len(g),
                  gme_costo_total=float(g["mid"].sum()), gme_pago_total=float(g["pago"].sum()))
    # COVID, puts cotizados del 10 al 21 de febrero de 2020 que vencen en marzo, contra el resto de la base
    b = sc.load_cache("agg_base")
    b = b[(b["variante"] == "limpio") & (b["call_put"] == "Put")]
    covid = b[b["date"].between("2020-02-10", "2020-02-21") & (b["expiration"].dt.to_period("M") == "2020-03")]
    resto = b[~b.index.isin(covid.index)]
    rows = []
    for nombre, sub in (("covid", covid), ("resto", resto)):
        for mb, s in sub.groupby("mny_bin", observed=True):
            rows.append({"grupo": nombre, "mny_bin": mb, "n": s["n2"].sum(), "pago_sobre_precio": s["y2"].sum() / s["p2_mid"].sum()})
        rows.append({"grupo": nombre, "mny_bin": "todas", "n": sub["n2"].sum(),
                     "pago_sobre_precio": sub["y2"].sum() / sub["p2_mid"].sum()})
    pe.guardar_tabla(pd.DataFrame(rows), "covid_puts")


def ruido(r, u: pd.DataFrame) -> None:
    rng = np.random.default_rng(pe.SEED)
    y = u["y"].to_numpy()
    vt = ((y - y.mean()) ** 2).sum()
    r2 = lambda p: 1 - ((y - p) ** 2).sum() / vt  # noqa: E731
    S, K, T, rr = (u[c].to_numpy(float) for c in ("spot", "strike", "T", "r"))
    rv = u["rv_hasta_venc"].to_numpy(float)
    ok = np.isfinite(rv) & (rv > 0)
    orac = pricing.bs_price(S, K, T, rr, 0.0, np.where(ok, rv, 0.3), u["es_call"].to_numpy()) / S
    # piso de ruido, varianza del pago simulado con la vol realizada como vol verdadera
    idx = rng.choice(np.flatnonzero(ok), size=min(300_000, ok.sum()), replace=False)
    Z = rng.standard_normal((len(idx), 200))
    sig, tt = rv[idx, None], T[idx, None]
    ST = S[idx, None] * np.exp((rr[idx, None] - 0.5 * sig ** 2) * tt + sig * np.sqrt(tt) * Z)
    call = u["es_call"].to_numpy()[idx, None]
    pay = np.where(call, np.maximum(ST - K[idx, None], 0), np.maximum(K[idx, None] - ST, 0))
    pay = pay * np.exp(-rr[idx, None] * tt) / S[idx, None]
    irreducible = pay.var(axis=1).mean()
    out = pd.DataFrame({"concepto": ["BS con HV", "mercado", "oraculo con vol futura", "techo simulado"],
                        "r2": [r2(u["p_bs"].to_numpy()), r2(u["p_mid"].to_numpy()), r2(np.where(ok, orac, u["p_mid"])),
                               1 - irreducible / y[idx].var()]})
    pe.guardar_tabla(out, "ruido")
    r.log_metrics(ruido_filas=len(u), ruido_sim_contratos=len(idx), **{f"r2_{c}": v for c, v in zip(out["concepto"], out["r2"])},
                  ruido_frac_ceros=float((y == 0).mean()))


def pago_vs_precio(r, u: pd.DataFrame) -> None:
    s = u[u["iv_mid"].notna()].sample(60_000, random_state=pe.SEED)
    bs_iv = pricing.bs_price(s["spot"], s["strike"], s["T"], s["r"], 0.0, s["iv_mid"], s["es_call"]) / s["spot"]
    out = pd.DataFrame({"p_mid": s["p_mid"], "bs_iv_propia": bs_iv, "y": s["y"]})
    pe.guardar_tabla(out, "pago_vs_precio")
    r.log_metrics(bs_iv_propia_error_mediano=float(np.median(np.abs(out["bs_iv_propia"] - out["p_mid"]) / out["p_mid"])))


def main(solo=None) -> None:
    if solo:
        # rehacer solo algunos bloques que no usan la muestra
        with tracking.run("pres_datos", params={"solo": solo, "seed": pe.SEED}) as r:
            for nombre in solo:
                with r.step(nombre):
                    globals()[nombre](r)
            print({k: v for k, v in r.metrics.items()})
        return
    with tracking.run("pres_datos", params={"universo": UNIV, "n_boot": N_BOOT, "seed": pe.SEED},
                      notes="tablas de las figuras de la presentacion, muestra 4% de senal_base y base completa agregada") as r:
        with r.step("cobertura"):
            cobertura(r)
        with r.step("supervivencia"):
            supervivencia(r)
        with r.step("sonrisa"):
            sonrisa(r)
        with r.step("loteria"):
            loteria(r)
        with r.step("muestra"):
            m = sc.load_cache("muestra")
            m["date"] = m["date"].astype("datetime64[ns]")
            m["otm"] = np.where(m["call_put"] == "Call", 1.0, -1.0) * m["log_moneyness"]
            u = universo(m)
            r.log_data(muestra_filas=len(m), universo_muestra=len(u), fingerprint=tracking.fingerprint(u.head(100000)))
        with r.step("calibracion"):
            calibracion(r, u)
        with r.step("prima_tiempo"):
            prima_tiempo(r, m)
        del m
        with r.step("ruido"):
            ruido(r, u)
        with r.step("pago_vs_precio"):
            pago_vs_precio(r, u)
        with r.step("reportes"):
            reportes(r)
        with r.step("famosos"):
            famosos(r)
        for k, v in r.metrics.items():
            print(k, v if not isinstance(v, float) else round(v, 4))


if __name__ == "__main__":
    import sys
    main(sys.argv[1:])
