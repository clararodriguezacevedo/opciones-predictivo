# Precio de la accion, Yahoo desajustado contra paridad put call
# Horario de la foto, sabados y feriados, sesgo por dividendos, splits y regla final

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from opciones import data, paths, stats, targets as tg, tracking  # noqa: E402

FIG = paths.FIGURES / "eda" / "target"
PARAMS = {"umbral_discrepa": 0.05, "n_boot": 2000, "muestra_ic": 20000}


def ci_median_abs(x, seed=0):
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    rng = np.random.default_rng(seed)
    if len(x) > PARAMS["muestra_ic"]:
        x = rng.choice(x, PARAMS["muestra_ic"], replace=False)
    return stats.bootstrap_ci(np.abs(x), np.median, n_boot=PARAMS["n_boot"], method="percentile")


def snapshot_timing(spot, prices):
    p = prices[["act_symbol", "date", "open", "high", "low", "close", "factor"]].copy()
    p["prev"] = p.groupby("act_symbol")["close"].shift(1) * p["factor"]
    p["apertura"] = p["open"] * p["factor"]
    p["medio_rango"] = (p["high"] + p["low"]) / 2 * p["factor"]
    p["cierre"] = p["close"] * p["factor"]
    m = spot.merge(p.rename(columns={"date": "date_ef"}), on=["act_symbol", "date_ef"])
    rows = []
    for y, g in m.groupby(m["date"].dt.year):
        row = {"anio": y}
        for c in ("cierre", "apertura", "medio_rango", "prev"):
            row[c] = float((g["spot_paridad"] / g[c] - 1).abs().median())
        rows.append(row)
    return pd.DataFrame(rows)


def intraday_dates(spot, prices):
    # por fecha, a que precio del dia se parece mas la paridad
    p = prices[["act_symbol", "date", "open", "high", "low", "close", "factor"]].copy()
    p["cierre"] = p["close"] * p["factor"]
    p["apertura"] = p["open"] * p["factor"]
    p["medio_rango"] = (p["high"] + p["low"]) / 2 * p["factor"]
    m = spot.merge(p.rename(columns={"date": "date_ef"}), on=["act_symbol", "date_ef"])
    refs = ["cierre", "apertura", "medio_rango"]
    for c in refs:
        m[c] = (m["spot_paridad"] / m[c] - 1).abs()
    d = m.groupby("date")[refs].median()
    d["mejor"] = d[refs].idxmin(axis=1)
    d["foto_intradia"] = spot.groupby("date")["foto_intradia"].first().reindex(d.index)
    resumen = {"fechas_foto_intradia_por_anio": d[d["foto_intradia"]].groupby(
                   d[d["foto_intradia"]].index.year).size().to_dict(),
               "mejor_referencia_por_anio": d.groupby([d.index.year, "mejor"]).size().unstack(
                   fill_value=0).to_dict("index"),
               "mad_cierre_fechas_normales": float(d.loc[~d["foto_intradia"], "cierre"].median()),
               "mad_cierre_fechas_intradia": float(d.loc[d["foto_intradia"], "cierre"].median()),
               "mad_medio_rango_fechas_intradia": float(d.loc[d["foto_intradia"], "medio_rango"].median())}
    return d, resumen


def weekend_holiday(spot):
    dow = spot["date"].dt.day_of_week
    out = {}
    for name, mask in (("habil", (spot["date"] == spot["date_ef"])),
                       ("sabado_domingo", dow >= 5),
                       ("feriado", (spot["date"] != spot["date_ef"]) & (dow < 5))):
        e = spot.loc[mask, "err_paridad"].dropna()
        out[name] = {"n": int(len(e)), "mad": ci_median_abs(e).to_dict()}
    return out


def dividend_bias(spot, prices):
    # dividendos con fecha ex entre la cotizacion y el vencimiento usado en la paridad
    p = prices[["act_symbol", "date", "dividends"]].sort_values(["act_symbol", "date"]).copy()
    p["cum_div"] = p.groupby("act_symbol")["dividends"].cumsum()
    s = spot.dropna(subset=["err_paridad", "exp_paridad"]).copy()
    a = tg.price_on_or_before(p, s["act_symbol"], s["date_ef"], "cum_div", 10)["cum_div"].to_numpy()
    b = tg.price_on_or_before(p, s["act_symbol"], s["exp_paridad"] - pd.Timedelta(days=1), "cum_div",
                              10)["cum_div"].to_numpy()
    s["div_rel"] = (b - a) / s["close_adj"].to_numpy()
    s = s[np.isfinite(s["div_rel"])]
    con = s["div_rel"] > 0
    res = {"filas_con_dividendo": int(con.sum()), "filas_sin_dividendo": int((~con).sum()),
           "err_mediano_sin_div": stats.bootstrap_ci(s.loc[~con, "err_paridad"].sample(
               min(PARAMS["muestra_ic"], int((~con).sum())), random_state=0), np.median,
               n_boot=PARAMS["n_boot"], method="percentile").to_dict(),
           "err_mediano_con_div": stats.bootstrap_ci(s.loc[con, "err_paridad"].sample(
               min(PARAMS["muestra_ic"], int(con.sum())), random_state=0), np.median,
               n_boot=PARAMS["n_boot"], method="percentile").to_dict(),
           "div_rel_mediano": float(s.loc[con, "div_rel"].median())}
    # pendiente robusta del error contra -D/S en las filas con dividendo y error chico
    c = s[con & (s["err_paridad"].abs() < 0.03)]
    x, y = -c["div_rel"].to_numpy(), c["err_paridad"].to_numpy()
    slope = np.polyfit(x, y, 1)
    res["pendiente_err_vs_menos_div"] = float(slope[0])
    res["corregido_mad_con_div"] = float((c["err_paridad"] + c["div_rel"]).abs().median())
    res["sin_corregir_mad_con_div"] = float(c["err_paridad"].abs().median())
    return res, s


def split_check(spot, prices):
    # en las fechas de split de Yahoo, la paridad tiene que coincidir con close_raw y no con close
    ev = tg.yahoo_events(prices)
    ev = ev[(ev["tipo"] == "split") & (ev["date"] >= spot["date"].min())]
    s = spot.dropna(subset=["spot_paridad", "spot_yahoo"])
    s = s[s["act_symbol"].isin(set(ev["act_symbol"]))].copy()
    first = ev.groupby("act_symbol")["date"].max().rename("ultimo_split")
    s = s.merge(first, left_on="act_symbol", right_index=True)
    antes = s[s["date_ef"] < s["ultimo_split"]]
    e_raw = (antes["spot_paridad"] / antes["spot_yahoo"] - 1).abs()
    e_adj = (antes["spot_paridad"] / antes["close_adj"] - 1).abs()
    return {"splits_estandar": int(len(ev)), "filas_antes_del_ultimo_split": int(len(antes)),
            "mad_contra_close_desajustado": float(e_raw.median()),
            "mad_contra_close_yahoo_tal_cual": float(e_adj.median()),
            "close_yahoo_ajustado_por_split": bool(e_adj.median() > 0.2)}


def detector_eval(spot, prices):
    ev = tg.yahoo_events(prices)
    ev = ev[(ev["tipo"] == "split") & (ev["date"] > spot["date"].min())]
    ysyms = set(prices["act_symbol"])
    ser = spot[spot["act_symbol"].isin(ysyms)][["act_symbol", "date_ef", "spot_paridad"]]
    ser = ser.rename(columns={"date_ef": "date"}).drop_duplicates(["act_symbol", "date"], keep="last")
    ser = ser.sort_values(["act_symbol", "date"])
    ser["prev"] = ser.groupby("act_symbol")["date"].shift(1)
    out = []
    for tol in (0.03, 0.06, 0.10):
        det = tg.detect_splits(ser[["act_symbol", "date", "spot_paridad"]], tol=tol)
        det = det.merge(ser[["act_symbol", "date", "prev"]], on=["act_symbol", "date"])
        m = det.merge(ev[["act_symbol", "date"]].rename(columns={"date": "d_ev"}), on="act_symbol", how="left")
        m["ok"] = (m["d_ev"] > m["prev"]) & (m["d_ev"] <= m["date"])
        tp = m.groupby(["act_symbol", "date"])["ok"].any()
        evs = ev[ev["act_symbol"].isin(set(ser["act_symbol"]))]
        out.append({"tol": tol, "detectados": int(len(tp)), "verdaderos": int(tp.sum()),
                    "precision": float(tp.mean()) if len(tp) else np.nan,
                    "recall": float(tp.sum() / max(len(evs), 1)), "splits_yahoo": int(len(evs))})
    return pd.DataFrame(out)


def figures(spot, timing, sdiv, prices, per_date):
    FIG.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(10, 4.5))
    col = np.where(per_date["foto_intradia"], "#c0392b", "#3b6ea5")
    ax.scatter(per_date.index, per_date["cierre"] * 100, s=6, c=col)
    ax.axhline(0.5, color="grey", ls="--", lw=0.8)
    ax.set_yscale("log")
    ax.set_title("Mediana por fecha de |paridad / cierre - 1|, en rojo las fotos intradia")
    ax.set_xlabel("fecha de cotizacion")
    ax.set_ylabel("% del precio (escala log)")
    fig.tight_layout()
    fig.savefig(FIG / "spot_error_por_fecha.png", dpi=130)
    plt.close(fig)

    e = spot["err_paridad"].dropna()
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
    ax[0].hist(np.clip(e * 100, -5, 5), bins=200, color="#3b6ea5")
    ax[0].set_yscale("log")
    ax[0].set_title("Error del precio por paridad contra Yahoo")
    ax[0].set_xlabel("paridad / Yahoo - 1 (%), recortado en 5%")
    ax[0].set_ylabel("filas (escala log)")
    by = spot.groupby(spot["date"].dt.year)["err_paridad"].apply(lambda x: x.abs().quantile([.5, .9]))
    by = by.unstack()
    ax[1].plot(by.index, by[0.5] * 100, "o-", label="mediana de |error|")
    ax[1].plot(by.index, by[0.9] * 100, "s--", label="percentil 90")
    ax[1].set_title("Error absoluto por anio")
    ax[1].set_xlabel("anio")
    ax[1].set_ylabel("% del precio")
    ax[1].legend()
    fig.tight_layout()
    fig.savefig(FIG / "spot_error_paridad.png", dpi=130)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4.5))
    t = timing.set_index("anio") * 100
    for c, lab in (("cierre", "cierre del dia"), ("medio_rango", "medio del rango del dia"),
                   ("apertura", "apertura"), ("prev", "cierre del dia anterior")):
        ax.plot(t.index, t[c], "o-", label=lab)
    ax.set_title("A que precio del dia se parece la paridad")
    ax.set_xlabel("anio")
    ax.set_ylabel("mediana de |paridad / precio - 1| (%)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIG / "spot_horario_foto.png", dpi=130)
    plt.close(fig)

    c = sdiv[sdiv["div_rel"] > 0].copy()
    c = c[c["err_paridad"].abs() < 0.05]
    c["bin"] = pd.qcut(c["div_rel"], 15, duplicates="drop")
    g = c.groupby("bin", observed=True).agg(x=("div_rel", "median"), y=("err_paridad", "median"))
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(g["x"] * 100, g["y"] * 100, "o-", label="mediana del error por tramo")
    xx = np.linspace(0, g["x"].max() * 100, 10)
    ax.plot(xx, -xx, "k--", label="sesgo teorico -D/S")
    ax.set_title("La paridad sin dividendos da S menos el dividendo")
    ax.set_xlabel("dividendo hasta el vencimiento / precio (%)")
    ax.set_ylabel("paridad / Yahoo - 1 (%)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIG / "spot_sesgo_dividendos.png", dpi=130)
    plt.close(fig)

    a = spot[(spot["act_symbol"] == "AAPL") & (spot["date"] >= "2020-07-15") & (spot["date"] <= "2020-10-15")]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(a["date"], a["spot_paridad"], "o", ms=5, label="paridad put call")
    ax.plot(a["date"], a["spot_yahoo"], "-", label="Yahoo desajustado")
    ax.plot(a["date"], a["close_adj"], "--", label="Yahoo tal cual (ajustado por split)")
    ax.axvline(pd.Timestamp("2020-08-31"), color="grey", lw=0.8)
    ax.set_title("AAPL alrededor del split 4 a 1 del 31/08/2020")
    ax.set_xlabel("fecha")
    ax.set_ylabel("precio de la accion (USD)")
    ax.legend()
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(FIG / "spot_split_aapl.png", dpi=130)
    plt.close(fig)


def main():
    with tracking.run("eda_target_spot", params=PARAMS) as r:
        with r.step("carga"):
            spot = data.load_spot()
            prices = tg.unadjust_splits(data.load_raw_external("prices"))
            prices["date"] = prices["date"].astype("datetime64[ns]")
            r.log_data(filas_spot=len(spot), acciones=spot["act_symbol"].nunique(),
                       fingerprint=tracking.fingerprint(spot[["act_symbol", "date", "spot"]]))
        with r.step("cobertura"):
            sym_y = spot.groupby("act_symbol")["spot_yahoo"].apply(lambda x: x.notna().any())
            cob = {"filas_por_fuente": spot["spot_fuente"].value_counts().to_dict(),
                   "acciones_con_yahoo": int(sym_y.sum()), "acciones_sin_yahoo": int((~sym_y).sum()),
                   "filas_con_ambas": int(spot["err_paridad"].notna().sum()),
                   "paridad_n_pares": spot["n_pares"].value_counts().to_dict()}
        with r.step("error"):
            e = spot["err_paridad"].dropna()
            err = {"mad": ci_median_abs(e).to_dict(), "mediana_con_signo": float(e.median()),
                   "p90_abs": float(e.abs().quantile(0.9)), "p99_abs": float(e.abs().quantile(0.99)),
                   "frac_abs_mayor_1pct": float((e.abs() > 0.01).mean()),
                   "frac_abs_mayor_5pct": float((e.abs() > 0.05).mean()),
                   "acciones_con_discrepancia_persistente": int(
                       (spot.groupby("act_symbol")["spot_discrepa"].mean() > 0.5).sum())}
            s = spot.dropna(subset=["err_paridad"])
            err["mad_por_n_pares"] = s.groupby("n_pares")["err_paridad"].apply(lambda x: x.abs().median()).to_dict()
            err["mad_por_quintil_precio"] = s.groupby(pd.qcut(s["spot_yahoo"], 5))["err_paridad"].apply(
                lambda x: x.abs().median()).rename(index=str).to_dict()
            err["mad_por_dte_paridad"] = s.groupby(pd.cut(s["T_paridad"] * 365, [0, 3, 7, 14, 30, 400]))[
                "err_paridad"].apply(lambda x: x.abs().median()).rename(index=str).to_dict()
        with r.step("horario"):
            timing = snapshot_timing(spot, prices)
            per_date, intradia = intraday_dates(spot, prices)
            wh = weekend_holiday(spot)
        with r.step("dividendos"):
            div, sdiv = dividend_bias(spot, prices)
        with r.step("splits"):
            spl = split_check(spot, prices)
            det = detector_eval(spot, prices)
        with r.step("figuras"):
            figures(spot, timing, sdiv, prices, per_date)
        r.log_metrics(cobertura=cob, error=err, horario=timing.to_dict("records"), intradia=intradia,
                      sabados_feriados=wh,
                      dividendos=div, splits=spl, detector=det.to_dict("records"))
        print(cob, err, timing, intradia, wh, div, spl, det, sep="\n")


if __name__ == "__main__":
    main()
