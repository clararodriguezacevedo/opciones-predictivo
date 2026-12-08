# Volatilidades del panel
# Que ventana es hv_current, IV de la fuente contra IV recalculada desde el medio, dividendos en la IV

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from opciones import data, paths, pricing, stats, tracking  # noqa: E402

FIG = paths.FIGURES / "eda" / "target"
PARAMS = {"acciones_hv": 300, "ventanas_hv": [10, 20, 21, 30, 60], "meses_iv": ["03", "09"],
          "frac_muestra_iv": 0.3, "seed": 0}
COLS = ["expiration", "strike", "call_put", "bid", "ask", "mid", "vol", "spot", "spot_fuente", "T", "dte", "r", "q", "q_div",
        "log_moneyness", "moneyness_std", "hv", "iv_mid", "bid_cero", "cruzada", "foto_intradia", "delta"]


def hv_window(r):
    px = data.load_raw_external("prices").sort_values(["act_symbol", "date"])
    rng = np.random.default_rng(PARAMS["seed"])
    syms = rng.choice(px["act_symbol"].unique(), PARAMS["acciones_hv"], replace=False)
    px = px[px["act_symbol"].isin(syms)].copy()
    px["lr"] = np.log(px["close"]).groupby(px["act_symbol"]).diff()
    v = data.load_vol_history(symbols=syms, columns=["date", "act_symbol", "hv_current"])
    rows = []
    for n in PARAMS["ventanas_hv"]:
        for kind in ("desvio", "rms"):
            g = px.groupby("act_symbol")["lr"]
            if kind == "desvio":
                est = g.transform(lambda x: x.rolling(n).std() * np.sqrt(252))
            else:
                est = g.transform(lambda x: np.sqrt((x ** 2).rolling(n).mean() * 252))
            m = v.merge(px[["act_symbol", "date"]].assign(est=est.to_numpy()), on=["act_symbol", "date"])
            ratio = m["hv_current"] / m["est"]
            rows.append({"ventana": n, "estimador": kind, "n": int(len(m)),
                         "ratio_mediano": float(ratio.median()),
                         "frac_dentro_1pct": float((np.abs(ratio - 1) < 0.01).mean())})
    res = pd.DataFrame(rows)
    r.log_data(acciones_hv=int(len(syms)))
    return res


def load_iv_sample():
    parts = []
    for y in range(2019, 2027):
        for m in PARAMS["meses_iv"]:
            start = pd.Timestamp(f"{y}-{m}-01")
            p = data.load_panel(start=start, end=start + pd.offsets.MonthEnd(0), columns=COLS)
            parts.append(p.sample(frac=PARAMS["frac_muestra_iv"], random_state=PARAMS["seed"]))
    return pd.concat(parts, ignore_index=True)


def otm_z(p):
    # moneyness estandarizada con signo, positiva fuera del dinero para calls y puts
    sign = np.where(p["call_put"] == "Call", 1.0, -1.0)
    return sign * p["moneyness_std"]


Z_BINS = [-np.inf, -2, -1, -0.25, 0.25, 1, 2, np.inf]
Z_LABELS = ["dentro <-2", "dentro -2 a -1", "dentro -1 a -0.25", "en el dinero", "fuera 0.25 a 1", "fuera 1 a 2",
            "fuera >2"]
DTE_BINS = [0, 14, 30, 45, 60, 400]


def iv_compare(p):
    ok = p["iv_mid"].notna() & p["vol"].notna() & (p["vol"] > 0)
    d = (p.loc[ok, "iv_mid"] - p.loc[ok, "vol"]).astype(float)
    res = {"filas": int(len(p)), "con_iv_mid": float(p["iv_mid"].notna().mean()),
           "iv_mid_nan_por_bid_cero": float((p["iv_mid"].isna() & p["bid_cero"]).mean()),
           "iv_mid_nan_con_bid": float((p["iv_mid"].isna() & ~p["bid_cero"]).mean()),
           "dif_mediana": stats.bootstrap_ci(d.sample(min(20000, len(d)), random_state=0), np.median,
                                             n_boot=2000, method="percentile").to_dict(),
           "dif_abs_mediana": float(d.abs().median()), "dif_p90_abs": float(d.abs().quantile(0.9)),
           "frac_dif_abs_menor_1pt": float((d.abs() < 0.01).mean()),
           "frac_dif_abs_menor_5pt": float((d.abs() < 0.05).mean()),
           "spearman": stats.spearman_ci(p.loc[ok, "iv_mid"].sample(5000, random_state=0),
                                         p.loc[ok, "vol"].sample(5000, random_state=0)).to_dict()}
    # por que la IV desde el medio falta con bid positivo, precio fuera de las cotas de no arbitraje
    nob = p[p["iv_mid"].isna() & ~p["bid_cero"] & ~p["cruzada"] & p["spot"].notna()]
    S, K, T, r, q = (nob[c].to_numpy(float) for c in ("spot", "strike", "T", "r", "q"))
    low, _ = pricing.no_arbitrage_bounds(S, K, T, r, q, (nob["call_put"] == "Call").to_numpy())
    res["sin_iv_con_bid_debajo_cota"] = float((nob["mid"].to_numpy() <= low).mean()) if len(nob) else np.nan
    res["sin_iv_con_bid_frac_dentro_dinero"] = float((otm_z(nob) < 0).mean()) if len(nob) else np.nan
    q = p.loc[ok].assign(z=pd.cut(otm_z(p.loc[ok]), Z_BINS, labels=Z_LABELS),
                         dte_b=pd.cut(p.loc[ok, "dte"], DTE_BINS), d=d)
    tab_z = q.groupby(["call_put", "z"], observed=True)["d"].agg(
        n="size", mediana="median", mad=lambda x: x.abs().median()).reset_index()
    tab_dte = q.groupby("dte_b", observed=True)["d"].agg(n="size", mediana="median",
                                                       mad=lambda x: x.abs().median()).reset_index()
    tab_dte["dte_b"] = tab_dte["dte_b"].astype(str)
    tab_y = q.groupby([q["date"].dt.year, "spot_fuente"])["d"].agg(
        n="size", mediana="median", mad=lambda x: x.abs().median()).reset_index()
    tab_intr = q.groupby("foto_intradia")["d"].agg(n="size", mediana="median", mad=lambda x: x.abs().median())
    return res, tab_z, tab_dte, tab_y, tab_intr, q


def same_vol_call_put(p):
    # la fuente parece usar una sola IV por strike, la misma para call y put
    k = ["act_symbol", "date", "expiration", "strike"]
    w = p.pivot_table(index=k, columns="call_put", values="vol", aggfunc="first").dropna()
    return float((w["Call"] == w["Put"]).mean()), int(len(w))


def put_call_gap(p):
    # diferencia de IV call menos put en el mismo strike cerca del dinero, con q de 12 meses y con q cero (el del panel)
    k = ["act_symbol", "date", "expiration", "strike"]
    a = p[(p["moneyness_std"].abs() < 0.25) & p["iv_mid"].notna() & (p["spot_fuente"] == "yahoo")]
    w = a.pivot_table(index=k, columns="call_put", values=["iv_mid", "mid", "spot", "T", "r", "q_div"],
                      aggfunc="first").dropna()
    S, K = w[("spot", "Call")].to_numpy(), w.index.get_level_values("strike").to_numpy(float)
    T, r = w[("T", "Call")].to_numpy(float), w[("r", "Call")].to_numpy(float)
    qd = w[("q_div", "Call")].to_numpy(float)
    ivcq = pricing.implied_vol(w[("mid", "Call")], S, K, T, r, qd, True)
    ivpq = pricing.implied_vol(w[("mid", "Put")], S, K, T, r, qd, False)
    gap_q = ivcq - ivpq
    gap0 = (w[("iv_mid", "Call")] - w[("iv_mid", "Put")]).to_numpy(float)
    con_div = qd > 0
    out = {}
    for name, mask in (("con_dividendo", con_div), ("sin_dividendo", ~con_div)):
        out[name] = {"n": int(mask.sum()),
                     "gap_mediano_q_estimado": float(np.nanmedian(gap_q[mask])),
                     "gap_mediano_q_cero": float(np.nanmedian(gap0[mask])),
                     "gap_abs_mediano_q_estimado": float(np.nanmedian(np.abs(gap_q[mask]))),
                     "gap_abs_mediano_q_cero": float(np.nanmedian(np.abs(gap0[mask])))}
    return out


def figures(hvres, tab_z, q):
    FIG.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for kind, mk in (("desvio", "o-"), ("rms", "s--")):
        h = hvres[hvres["estimador"] == kind]
        ax.plot(h["ventana"], h["frac_dentro_1pct"] * 100, mk, label=f"{kind} de retornos log")
    ax.set_title("hv_current coincide con el desvio de 30 ruedas")
    ax.set_xlabel("ventana en ruedas")
    ax.set_ylabel("% de filas a menos de 1% de hv_current")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIG / "vol_ventana_hv.png", dpi=130)
    plt.close(fig)

    fig, ax = plt.subplots(1, 2, figsize=(13, 4.8))
    s = q.sample(min(len(q), 200000), random_state=0)
    ax[0].hexbin(s["vol"].clip(0, 2), s["iv_mid"].clip(0, 2), gridsize=80, bins="log", cmap="Blues")
    ax[0].plot([0, 2], [0, 2], "k--", lw=0.8)
    ax[0].set_title("IV de la fuente contra IV recalculada desde el medio")
    ax[0].set_xlabel("vol de la fuente")
    ax[0].set_ylabel("iv_mid recalculada")
    for cp, mk in (("Call", "o-"), ("Put", "s--")):
        t = tab_z[tab_z["call_put"] == cp]
        ax[1].plot(t["z"].astype(str), t["mediana"] * 100, mk, label=f"{cp}, mediana")
        ax[1].plot(t["z"].astype(str), t["mad"] * 100, mk, alpha=0.4, label=f"{cp}, mediana de |dif|")
    ax[1].axhline(0, color="grey", lw=0.8)
    ax[1].set_title("iv_mid menos vol por moneyness")
    ax[1].set_xlabel("moneyness estandarizada (fuera del dinero positiva)")
    ax[1].set_ylabel("puntos de volatilidad")
    ax[1].tick_params(axis="x", rotation=35)
    ax[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "vol_iv_fuente_vs_mid.png", dpi=130)
    plt.close(fig)


def main():
    with tracking.run("eda_target_vol", params=PARAMS) as r:
        with r.step("hv"):
            hvres = hv_window(r)
        with r.step("carga_iv"):
            p = load_iv_sample()
            r.log_data(filas_muestra_iv=len(p), fechas=int(p["date"].nunique()))
        with r.step("iv"):
            res, tab_z, tab_dte, tab_y, tab_intr, q = iv_compare(p)
            igual, n_pares = same_vol_call_put(p)
            res["frac_misma_vol_call_put"] = igual
            res["pares_call_put"] = n_pares
            gap = put_call_gap(p)
        with r.step("figuras"):
            figures(hvres, tab_z, q)
        r.log_metrics(hv=hvres.to_dict("records"), iv=res, iv_por_moneyness=tab_z.assign(
            z=tab_z["z"].astype(str)).to_dict("records"), iv_por_dte=tab_dte.to_dict("records"),
            iv_por_anio=tab_y.to_dict("records"), iv_intradia=tab_intr.reset_index().to_dict("records"),
            gap_put_call=gap)
        pd.set_option("display.width", 200)
        print(hvres, res, tab_z, tab_dte, tab_y, tab_intr, gap, sep="\n")


if __name__ == "__main__":
    main()
