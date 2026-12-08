# EDA del target, el pago al vencimiento descontado
# Cobertura y perdidas por eventos corporativos (MNAR), distribucion del pago, primer vistazo de
# BS con HV, BS con la IV anterior y el mercado contra el pago, prima de riesgo de volatilidad
# Recorre el panel mes a mes y agrega por vencimiento, los IC son bootstrap por vencimiento (conglomerado)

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
PARAMS = {"frac_muestra": 0.01, "n_boot": 1000, "seed": 0, "atm_z": 0.25, "dte_vrp": [20, 45]}
COLS = ["expiration", "strike", "call_put", "bid", "ask", "mid", "spot", "spot_fuente", "T", "dte", "r",
        "moneyness_std", "log_moneyness", "hv", "iv_mid", "iv_prev", "bs_hv", "bs_iv_prev", "S_T", "pago",
        "pago_desc", "rv_hasta_venc", "bid_cero", "cruzada", "spot_discrepa", "foto_intradia",
        "evento_corporativo", "sin_vencer", "st_fuente"]
Z_BINS = [-np.inf, -2, -1, -0.25, 0.25, 1, 2, np.inf]
Z_LABELS = ["dentro <-2", "dentro -2 a -1", "dentro -1 a -0.25", "en el dinero", "fuera 0.25 a 1", "fuera 1 a 2",
            "fuera >2"]
DTE_BINS = [0, 14, 30, 45, 60, 400]
DTE_LABELS = ["<=14", "15-30", "31-45", "46-60", ">60"]
RIVALES = {"mercado": "mid", "bs_hv": "bs_hv", "bs_iv_prev": "bs_iv_prev"}


def months():
    out = []
    for f in sorted(data.PANEL_DIR.glob("year=*/*.parquet")):
        y, m = f.stem.split("-")
        out.append(pd.Timestamp(year=int(y), month=int(m), day=1))
    return out


def label(p):
    sign = np.where(p["call_put"] == "Call", 1.0, -1.0)
    p["z"] = pd.cut(sign * p["moneyness_std"], Z_BINS, labels=Z_LABELS)
    p["dte_b"] = pd.cut(p["dte"], DTE_BINS, labels=DTE_LABELS)
    p["anio"] = p["date"].dt.year
    return p


def coverage(p):
    # conteo por anio de cada motivo de perdida, en orden de prioridad
    motivo = np.select(
        [p["sin_vencer"], p["evento_corporativo"] == "sin_precio_venc", p["evento_corporativo"] != "",
         p["spot"].isna(), p["spot_discrepa"], p["bid_cero"] | p["cruzada"]],
        ["sin_vencer", "sin_precio_venc", "evento_split_ajuste", "sin_spot", "spot_discrepa", "bid_cero_o_cruzada"],
        default="ok")
    ev = p["evento_corporativo"].replace("", "ninguno")
    a = p.assign(motivo=motivo).groupby(["anio", "motivo"]).size().rename("n").reset_index()
    b = p.assign(ev=ev).groupby(["anio", "ev"]).size().rename("n").reset_index()
    return a, b, motivo


def mnar_stats(p, motivo):
    # perfil de las filas perdidas por falta de precio al vencimiento contra las que quedan
    g = p.assign(grupo=np.where(motivo == "sin_precio_venc", "sin_precio_venc",
                                np.where(motivo == "ok", "ok", "otro")))
    g = g[g["grupo"] != "otro"]
    g["sin_yahoo"] = g["spot_fuente"] != "yahoo"
    g["abs_z"] = g["moneyness_std"].abs()
    return g.groupby("grupo").agg(n=("hv", "size"), hv=("hv", "sum"), iv=("iv_mid", "sum"),
                                  n_iv=("iv_mid", "count"), n_hv=("hv", "count"),
                                  sin_yahoo=("sin_yahoo", "sum")).reset_index()


def evaluation_rows(p, motivo):
    # muestra comun donde los tres rivales existen
    ok = (motivo == "ok") & np.isfinite(p["bs_hv"]) & np.isfinite(p["bs_iv_prev"]) & np.isfinite(p["pago_desc"])
    return p[ok]


def aggregate(e):
    S = e["spot"].to_numpy(float)
    cols = {"n": np.ones(len(e)), "pago": e["pago_desc"].to_numpy(float)}
    for name, c in RIVALES.items():
        pred = e[c].to_numpy(float)
        err = (pred - e["pago_desc"].to_numpy(float)) / S
        cols[f"precio_{name}"] = pred
        cols[f"err_{name}"] = err
        cols[f"err2_{name}"] = err ** 2
    a = pd.DataFrame(cols, index=e.index)
    keys = [e["anio"], e["call_put"], e["z"], e["dte_b"], e["expiration"]]
    return a.groupby(keys, observed=True).sum().reset_index()


def vrp_rows(p):
    lo, hi = PARAMS["dte_vrp"]
    a = p[(p["moneyness_std"].abs() < PARAMS["atm_z"]) & p["dte"].between(lo, hi) & p["iv_mid"].notna()
          & p["rv_hasta_venc"].notna() & ~p["bid_cero"]]
    return a.groupby("date").agg(iv_atm=("iv_mid", "median"), rv=("rv_hasta_venc", "median"),
                                 hv=("hv", "median"), n=("iv_mid", "size")).reset_index()


def cluster_boot(df, num, den=None, n_boot=None, seed=0):
    # IC por bootstrap de conglomerados (cada fila de df es un vencimiento con sumas)
    n_boot = n_boot or PARAMS["n_boot"]
    x = df[num].to_numpy(float)
    y = df[den].to_numpy(float) if den else df["n"].to_numpy(float)
    k = len(x)
    point = x.sum() / y.sum()
    if k < 3:
        return stats.Estimate(point, point, point)
    rng = np.random.default_rng(seed)
    w = rng.multinomial(k, np.full(k, 1 / k), size=n_boot)
    b = (w @ x) / (w @ y)
    return stats.Estimate(float(point), float(np.quantile(b, 0.025)), float(np.quantile(b, 0.975)))


def summarize(agg, by):
    rows = []
    for key, g in agg.groupby(by, observed=True):
        c = g.groupby("expiration").sum(numeric_only=True).reset_index()
        row = dict(zip(by, key if isinstance(key, tuple) else (key,)))
        row["n"] = int(c["n"].sum())
        row["vencimientos"] = int(len(c))
        row["pago_medio"] = float(c["pago"].sum() / c["n"].sum())
        for name in RIVALES:
            ratio = cluster_boot(c, f"precio_{name}", "pago")
            bias = cluster_boot(c, f"err_{name}")
            row[f"ratio_{name}"] = ratio.point
            row[f"ratio_{name}_ic"] = (ratio.low, ratio.high)
            row[f"sesgo_{name}_pb"] = bias.point * 1e4
            row[f"sesgo_{name}_pb_ic"] = (bias.low * 1e4, bias.high * 1e4)
            row[f"rmse_{name}_pb"] = float(np.sqrt(c[f"err2_{name}"].sum() / c["n"].sum()) * 1e4)
        # diferencia de error cuadratico medio contra el mercado, por conglomerados
        for name in ("bs_hv", "bs_iv_prev"):
            c[f"d_{name}"] = c[f"err2_{name}"] - c["err2_mercado"]
            d = cluster_boot(c, f"d_{name}")
            row[f"dmse_{name}_vs_mercado_pb2"] = (d.point * 1e8, d.low * 1e8, d.high * 1e8)
        rows.append(row)
    return pd.DataFrame(rows)


def delisted_profile(rows):
    # ultimo precio conocido antes del vencimiento para las filas sin precio al vencimiento
    prices = tg.unadjust_splits(data.load_raw_external("prices"))
    prices["date"] = prices["date"].astype("datetime64[ns]")
    spot = data.load_spot()
    series = tg.price_series(prices, spot, tg.yahoo_events(prices))
    u = rows.drop_duplicates(["act_symbol", "date", "expiration"]).copy()
    last = tg.price_on_or_before(series, u["act_symbol"], u["expiration"], "precio_raw", 10_000)
    u["ret_hasta_ultimo"] = np.log(last["precio_raw"].to_numpy() / u["spot"].to_numpy())
    u["dias_ultimo_a_venc"] = last["gap_dias"].to_numpy()
    q = u["ret_hasta_ultimo"].dropna()
    return {"contratos_fecha_venc": int(len(u)), "acciones": int(u["act_symbol"].nunique()),
            "ret_log_mediano_hasta_ultimo_precio": float(q.median()),
            "frac_ret_mayor_10pct": float((q > 0.1).mean()), "frac_ret_menor_menos_30pct": float((q < -0.3).mean()),
            "dias_mediana_ultimo_a_venc": float(np.nanmedian(u["dias_ultimo_a_venc"]))}, u


def figures(sample, tz, td, ty, vrp, cov):
    FIG.mkdir(parents=True, exist_ok=True)
    # 1 distribucion del pago
    s = sample[np.isfinite(sample["pago_desc"]) & ~sample["bid_cero"]].copy()
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.8))
    zero = s.groupby(["z", "call_put"], observed=True)["pago"].apply(lambda x: (x == 0).mean()).unstack()
    zero.plot.bar(ax=ax[0], color=["#3b6ea5", "#c0392b"])
    ax[0].set_title("Fraccion de opciones que vencen sin valor")
    ax[0].set_xlabel("moneyness estandarizada (fuera del dinero positiva)")
    ax[0].set_ylabel("fraccion con pago cero")
    ax[0].tick_params(axis="x", rotation=35)
    rel = (s["pago_desc"] / s["mid"]).replace([np.inf, -np.inf], np.nan).dropna()
    for cp, col in (("Call", "#3b6ea5"), ("Put", "#c0392b")):
        x = rel[s.loc[rel.index, "call_put"] == cp]
        x = x[x > 0]
        ax[1].hist(np.log10(x), bins=120, alpha=0.5, color=col, label=f"{cp} con pago positivo")
    ax[1].set_title("Pago descontado sobre precio medio (solo pagos positivos)")
    ax[1].set_xlabel("log10(pago / precio)")
    ax[1].set_ylabel("filas de la muestra")
    ax[1].legend()
    fig.tight_layout()
    fig.savefig(FIG / "pago_distribucion.png", dpi=130)
    plt.close(fig)

    # 2 ratio precio sobre pago por moneyness y por plazo
    colors = {"mercado": "#222222", "bs_hv": "#3b6ea5", "bs_iv_prev": "#e67e22"}
    names = {"mercado": "mercado (medio)", "bs_hv": "BS con HV", "bs_iv_prev": "BS con IV anterior"}
    for tab, key, fname, xlabel in ((tz, "z", "pago_ratio_moneyness.png", "moneyness estandarizada"),
                                    (td, "dte_b", "pago_ratio_plazo.png", "dias al vencimiento")):
        fig, ax = plt.subplots(1, 2, figsize=(13, 4.8), sharey=True)
        for i, cp in enumerate(("Call", "Put")):
            t = tab[tab["call_put"] == cp]
            x = np.arange(len(t))
            for j, (name, col) in enumerate(colors.items()):
                lo = t[f"ratio_{name}"] - t[f"ratio_{name}_ic"].str[0]
                hi = t[f"ratio_{name}_ic"].str[1] - t[f"ratio_{name}"]
                ax[i].errorbar(x + (j - 1) * 0.12, t[f"ratio_{name}"], yerr=[lo, hi], fmt="o", color=col,
                               capsize=3, label=names[name])
            ax[i].axhline(1, color="grey", lw=0.8)
            ax[i].set_xticks(x)
            ax[i].set_xticklabels(t[key].astype(str), rotation=35)
            ax[i].set_yscale("log")
            ax[i].set_title(f"{cp}, precio total sobre pago total")
            ax[i].set_xlabel(xlabel)
        ax[0].set_ylabel("suma de precios / suma de pagos (log, 1 = justo)")
        ax[0].legend()
        fig.tight_layout()
        fig.savefig(FIG / fname, dpi=130)
        plt.close(fig)

    # 3 sesgo por anio
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.8))
    for i, cp in enumerate(("Call", "Put")):
        t = ty[ty["call_put"] == cp]
        for name, col in colors.items():
            lo = t[f"sesgo_{name}_pb"] - t[f"sesgo_{name}_pb_ic"].str[0]
            hi = t[f"sesgo_{name}_pb_ic"].str[1] - t[f"sesgo_{name}_pb"]
            ax[i].errorbar(t["anio"], t[f"sesgo_{name}_pb"], yerr=[lo, hi], fmt="o-", color=col, capsize=3,
                           label=names[name])
        ax[i].axhline(0, color="grey", lw=0.8)
        ax[i].set_title(f"{cp}, sesgo medio (precio - pago) por anio")
        ax[i].set_xlabel("anio de la cotizacion")
        ax[i].set_ylabel("puntos basicos del precio de la accion")
    ax[0].legend()
    fig.tight_layout()
    fig.savefig(FIG / "pago_sesgo_anio.png", dpi=130)
    plt.close(fig)

    # 4 prima de riesgo de volatilidad
    v = vrp.set_index("date").resample("ME").median()
    fig, ax = plt.subplots(figsize=(11, 4.8))
    ax.plot(v.index, v["iv_atm"] * 100, label="IV en el dinero (mediana entre acciones)")
    ax.plot(v.index, v["rv"] * 100, label="volatilidad realizada hasta el vencimiento")
    ax.plot(v.index, v["hv"] * 100, ":", label="HV 30 ruedas (pasada)")
    ax.fill_between(v.index, v["rv"] * 100, v["iv_atm"] * 100, where=v["iv_atm"] > v["rv"], alpha=0.15,
                    color="green", label="IV mayor que la realizada")
    ax.set_title(f"Prima de riesgo de volatilidad, opciones en el dinero de {PARAMS['dte_vrp'][0]} a "
                 f"{PARAMS['dte_vrp'][1]} dias")
    ax.set_xlabel("mes de la cotizacion")
    ax.set_ylabel("volatilidad anual (%)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "vrp_tiempo.png", dpi=130)
    plt.close(fig)

    # 5 perdidas por motivo y anio
    c = cov.pivot_table(index="anio", columns="motivo", values="n", aggfunc="sum").fillna(0)
    c = c.div(c.sum(axis=1), axis=0) * 100
    fig, ax = plt.subplots(figsize=(9, 4.8))
    c.drop(columns=["ok"]).plot.bar(stacked=True, ax=ax)
    ax.set_title("Filas del panel que no entran a la evaluacion, por motivo")
    ax.set_xlabel("anio")
    ax.set_ylabel("% de las filas del anio")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "pago_cobertura.png", dpi=130)
    plt.close(fig)


def main():
    with tracking.run("eda_target_pago", params=PARAMS) as r:
        aggs, covs, evs, mnars, samples, vrps, sinp = [], [], [], [], [], [], []
        n_total = 0
        with r.step("recorrido"):
            for start in months():
                p = data.load_panel(start=start, end=start + pd.offsets.MonthEnd(0), columns=COLS)
                p = label(p)
                n_total += len(p)
                cov, ev, motivo = coverage(p)
                covs.append(cov)
                evs.append(ev)
                mnars.append(mnar_stats(p, motivo))
                sinp.append(p.loc[motivo == "sin_precio_venc", ["act_symbol", "date", "expiration", "spot"]])
                e = evaluation_rows(p, motivo)
                aggs.append(aggregate(e))
                samples.append(p[np.isin(motivo, ["ok", "bid_cero_o_cruzada"])].sample(
                    frac=PARAMS["frac_muestra"], random_state=PARAMS["seed"]))
                vrps.append(vrp_rows(p))
                print(start.date(), len(p), len(e), flush=True)
        agg = pd.concat(aggs, ignore_index=True)
        cov = pd.concat(covs).groupby(["anio", "motivo"], as_index=False)["n"].sum()
        ev = pd.concat(evs).groupby(["anio", "ev"], as_index=False)["n"].sum()
        mn = pd.concat(mnars).groupby("grupo").sum()
        sample = pd.concat(samples, ignore_index=True)
        vrp = pd.concat(vrps, ignore_index=True)
        r.log_data(filas_panel=n_total, filas_evaluacion=int(agg["n"].sum()), filas_muestra=len(sample),
                   vencimientos=int(agg["expiration"].nunique()))
        with r.step("resumen"):
            tz = summarize(agg, ["call_put", "z"])
            td = summarize(agg, ["call_put", "dte_b"])
            ty = summarize(agg, ["call_put", "anio"])
            tall = summarize(agg, ["call_put"])
            mnar = {"hv_medio": (mn["hv"] / mn["n_hv"]).to_dict(), "iv_media": (mn["iv"] / mn["n_iv"]).to_dict(),
                    "frac_sin_yahoo": (mn["sin_yahoo"] / mn["n"]).to_dict(), "n": mn["n"].to_dict()}
            delist, _ = delisted_profile(pd.concat(sinp, ignore_index=True))
            mnar["ultimo_precio"] = delist
            ok = sample.drop_duplicates(["act_symbol", "date", "expiration"])
            ret_ok = np.log(ok["S_T"] / ok["spot"]).replace([np.inf, -np.inf], np.nan).dropna()
            mnar["referencia_con_precio"] = {"ret_log_mediano": float(ret_ok.median()),
                                             "frac_ret_mayor_10pct": float((ret_ok > 0.1).mean()),
                                             "frac_ret_menor_menos_30pct": float((ret_ok < -0.3).mean())}
            s = sample[np.isfinite(sample["pago_desc"])]
            dist = {"frac_pago_cero": s.groupby("call_put")["pago"].apply(lambda x: (x == 0).mean()).to_dict(),
                    "frac_pago_cero_por_z": s.groupby(["call_put", "z"], observed=True)["pago"].apply(
                        lambda x: (x == 0).mean()).rename(index=str).to_dict(),
                    "pago_sobre_precio_cuantiles": (s["pago_desc"] / s["mid"]).replace(
                        [np.inf, -np.inf], np.nan).quantile([0.5, 0.75, 0.9, 0.99, 0.999]).to_dict(),
                    "pago_sobre_spot_cuantiles": (s["pago_desc"] / s["spot"]).quantile(
                        [0.5, 0.9, 0.99, 0.999]).to_dict()}
            v = vrp.assign(d=vrp["iv_atm"] - vrp["rv"])
            vrp_res = {"fechas": int(len(v)), "iv_menos_rv_mediana": stats.bootstrap_ci(
                v["d"], np.median, n_boot=2000, method="percentile").to_dict(),
                "frac_fechas_iv_mayor": float((v["d"] > 0).mean()),
                "por_anio": v.groupby(v["date"].dt.year)["d"].median().to_dict(),
                "spearman_iv_rv": stats.spearman_ci(v["iv_atm"], v["rv"]).to_dict(),
                "spearman_hv_rv": stats.spearman_ci(v["hv"], v["rv"]).to_dict()}
        with r.step("figuras"):
            figures(sample, tz, td, ty, vrp, cov)
        for name, t in (("por_moneyness", tz), ("por_plazo", td), ("por_anio", ty), ("total", tall),
                        ("cobertura", cov), ("eventos", ev)):
            t.to_csv(FIG / f"tabla_{name}.csv", index=False)
        r.log_metrics(total=tall.to_dict("records"), por_anio=ty.to_dict("records"), mnar=mnar, distribucion=dist,
                      vrp=vrp_res, cobertura=cov.to_dict("records"), eventos=ev.to_dict("records"))
        pd.set_option("display.width", 250)
        pd.set_option("display.max_columns", 60)
        print(tall.T, tz.T, td.T, ty.T, cov, ev, mnar, dist, vrp_res, sep="\n")


if __name__ == "__main__":
    main()
