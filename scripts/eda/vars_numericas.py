# EDA de variables numericas, distribuciones, colas, transformaciones y chequeo de unidades
# Cadena sobre la muestra de 200 acciones (semilla 42), vol_history y FRED completos

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats as st  # noqa: E402
from sklearn.preprocessing import PowerTransformer  # noqa: E402

import vars_common as vc  # noqa: E402
from opciones import data, pricing, tracking  # noqa: E402

N_TRANSFORM = 200_000
N_IV = 100_000

CHAIN_VARS = ["bid", "ask", "mid", "spread", "spread_rel", "vol", "delta", "gamma", "theta", "vega", "rho",
              "strike", "dte", "spot", "log_mk"]
VOL_VARS = ["hv_current", "hv_week_ago", "hv_month_ago", "hv_year_high", "hv_year_low",
            "iv_current", "iv_week_ago", "iv_month_ago", "iv_year_high", "iv_year_low"]
FRED_VARS = ["vixcls", "vxvcls", "dgs1mo", "dgs3mo", "dgs6mo", "dgs1"]


def describe(s: pd.Series) -> dict:
    x = s.to_numpy(dtype=float)
    fin = x[np.isfinite(x)]
    q = np.quantile(fin, [0.001, 0.01, 0.5, 0.99, 0.999])
    return {"n": len(x), "pct_nan": 100 * (1 - len(fin) / len(x)), "pct_cero": 100 * np.mean(fin == 0),
            "pct_neg": 100 * np.mean(fin < 0), "min": fin.min(), "p0.1": q[0], "p1": q[1], "mediana": q[2],
            "p99": q[3], "p99.9": q[4], "max": fin.max(), "media": fin.mean(), "desvio": fin.std(),
            "asimetria": st.skew(fin), "curtosis_exc": st.kurtosis(fin)}


def transforms(x: np.ndarray) -> dict:
    # asimetria y curtosis en exceso con cada transformacion candidata
    x = x[np.isfinite(x)]
    out = {"cruda": (st.skew(x), st.kurtosis(x))}
    if x.min() >= 0:
        out["sqrt"] = (st.skew(np.sqrt(x)), st.kurtosis(np.sqrt(x)))
        out["log1p"] = (st.skew(np.log1p(x)), st.kurtosis(np.log1p(x)))
    if x.min() > 0:
        out["log"] = (st.skew(np.log(x)), st.kurtosis(np.log(x)))
    yj = PowerTransformer(method="yeo-johnson", standardize=False).fit(x.reshape(-1, 1))
    z = yj.transform(x.reshape(-1, 1)).ravel()
    out["yeo_johnson"] = (st.skew(z), st.kurtosis(z))
    out["lambda_yj"] = (float(yj.lambdas_[0]), np.nan)
    return out


def bs_greeks(S, K, T, r, sigma, is_call):
    d1 = (np.log(S / K) + (r + 0.5 * sigma ** 2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)
    pdf = st.norm.pdf(d1)
    disc = K * np.exp(-r * T)
    delta = np.where(is_call, st.norm.cdf(d1), st.norm.cdf(d1) - 1)
    gamma = pdf / (S * sigma * np.sqrt(T))
    vega = S * pdf * np.sqrt(T)
    theta = -S * pdf * sigma / (2 * np.sqrt(T)) + np.where(is_call, -r * disc * st.norm.cdf(d2),
                                                           r * disc * st.norm.cdf(-d2))
    rho = np.where(is_call, disc * T * st.norm.cdf(d2), -disc * T * st.norm.cdf(-d2))
    return {"delta": delta, "gamma": gamma, "vega": vega, "theta": theta, "rho": rho}


def plot_hists(df: pd.DataFrame, cols: list[str], logx: set, name: str, title: str) -> str:
    n = len(cols)
    ncol = 4
    nrow = int(np.ceil(n / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(4 * ncol, 2.8 * nrow))
    for ax, c in zip(axes.ravel(), cols):
        x = df[c].to_numpy(dtype=float)
        x = x[np.isfinite(x)]
        if c in logx:
            x = x[x > 0]
            lo, hi = np.quantile(x, [0.001, 0.999])
            ax.hist(x, bins=np.geomspace(lo, hi, 80), color="#3b6ea5")
            ax.set_xscale("log")
        else:
            lo, hi = np.quantile(x, [0.001, 0.999])
            ax.hist(x, bins=np.linspace(lo, hi, 80), color="#3b6ea5")
        ax.set_title(c + (" (escala log)" if c in logx else ""), fontsize=9)
        ax.set_ylabel("frecuencia")
    for ax in axes.ravel()[n:]:
        ax.axis("off")
    fig.suptitle(title)
    return vc.savefig(fig, name)


def plot_qq(series: dict, name: str) -> str:
    # QQ contra normal de la variable cruda y de su log (normal del log equivale a lognormal)
    fig, axes = plt.subplots(2, len(series), figsize=(3.2 * len(series), 6.2))
    for j, (c, x) in enumerate(series.items()):
        x = x[np.isfinite(x) & (x > 0)]
        for i, (lab, z) in enumerate([("normal", x), ("lognormal", np.log(x))]):
            ax = axes[i, j]
            z = (z - z.mean()) / z.std()
            probs = (np.arange(1, 2001) - 0.5) / 2000
            ax.plot(st.norm.ppf(probs), np.quantile(z, probs), ".", ms=2, color="#3b6ea5")
            ax.plot([-4, 4], [-4, 4], "--", color="grey", lw=1)
            ax.set_xlim(-4, 4)
            ax.set_ylim(-6, 10)
            ax.set_title(f"{c} contra {lab}", fontsize=9)
            ax.set_xlabel("cuantil teorico")
            ax.set_ylabel("cuantil observado (z)")
    fig.suptitle("QQ plots, fila de arriba contra normal, abajo contra lognormal")
    return vc.savefig(fig, name)


def main() -> None:
    params = {"n_symbols": vc.N_SYMBOLS, "seed": vc.SEED, "n_transform": N_TRANSFORM, "n_iv": N_IV}
    with tracking.run("eda_vars_numericas", params=params) as r:
        with r.step("carga"):
            df = vc.load_sample()
            vh = data.load_vol_history()
            fred = vc.rates()
        r.log_data(filas_muestra=len(df), acciones=int(df["act_symbol"].nunique()), filas_vol_history=len(vh),
                   filas_fred=len(fred))

        with r.step("describe"):
            rows = {c: describe(df[c]) for c in CHAIN_VARS}
            rows.update({c: describe(vh[c]) for c in VOL_VARS})
            rows.update({c: describe(fred[c]) for c in FRED_VARS})
            desc = pd.DataFrame(rows).T
            vc.save_table(desc, "num_describe")
            print(desc.round(4).to_string())

        with r.step("transformaciones"):
            rng = np.random.default_rng(vc.SEED)
            ok = df[df["bid"] > 0]
            idx = rng.choice(len(ok), size=N_TRANSFORM, replace=False)
            sub = ok.iloc[idx]
            cands = {c: sub[c].to_numpy(float) for c in ["mid", "spread", "spread_rel", "vol", "gamma", "vega",
                                                          "strike", "spot", "dte"]}
            cands["theta_abs"] = np.abs(sub["theta"].to_numpy(float))
            cands["rho_abs"] = np.abs(sub["rho"].to_numpy(float))
            cands["mid_sobre_spot"] = (sub["mid"] / sub["spot"]).to_numpy(float)
            vsub = vh.sample(N_TRANSFORM, random_state=vc.SEED)
            for c in ["hv_current", "iv_current"]:
                cands[c] = vsub[c].to_numpy(float)
            cands["iv_menos_hv"] = (vsub["iv_current"] - vsub["hv_current"]).to_numpy(float)
            cands["vixcls"] = fred["vixcls"].to_numpy(float)
            trows = []
            for c, x in cands.items():
                x = x[np.isfinite(x)]
                if c in ("vol", "spread_rel", "mid", "gamma", "vega", "theta_abs", "rho_abs", "mid_sobre_spot"):
                    x = x[x > 0]
                for k, (sk, ku) in transforms(x).items():
                    trows.append({"variable": c, "transformacion": k, "asimetria": sk, "curtosis_exc": ku})
            tr = pd.DataFrame(trows)
            vc.save_table(tr, "num_transformaciones", index=False)
            piv = tr.pivot(index="variable", columns="transformacion", values="asimetria")
            print(piv.round(2).to_string())

        with r.step("figuras"):
            ok = df[df["bid"] > 0].sample(2_000_000, random_state=vc.SEED)
            ok = ok.assign(theta_abs=ok["theta"].abs(), mid_sobre_spot=ok["mid"] / ok["spot"])
            plot_hists(ok, ["bid", "ask", "mid", "spread", "spread_rel", "mid_sobre_spot", "vol", "delta", "gamma",
                            "theta_abs", "vega", "rho", "strike", "spot", "dte", "log_mk"],
                       {"bid", "ask", "mid", "spread", "mid_sobre_spot", "gamma", "theta_abs", "vega", "strike",
                        "spot"},
                       "num_hist_cadena", "Distribuciones de la cadena (muestra, solo bid > 0)")
            vh2 = vh.sample(500_000, random_state=vc.SEED)
            vh2 = vh2.assign(iv_menos_hv=vh2["iv_current"] - vh2["hv_current"])
            plot_hists(vh2, VOL_VARS + ["iv_menos_hv"], {"hv_current", "iv_current", "hv_year_high", "iv_year_high"},
                       "num_hist_vol_history", "Distribuciones de vol_history (500 mil filas al azar)")
            plot_hists(fred, FRED_VARS, set(), "num_hist_fred", "VIX y tasas del Tesoro (FRED, diario)")
            plot_qq({"mid": ok["mid"].to_numpy(float), "spread_rel": ok["spread_rel"].to_numpy(float),
                     "vol": ok["vol"].to_numpy(float), "vega": ok["vega"].to_numpy(float),
                     "hv_current": vh2["hv_current"].to_numpy(float), "iv_current": vh2["iv_current"].to_numpy(float),
                     "vix": fred["vixcls"].to_numpy(float)}, "num_qq")

            # serie del VIX y tasas para ubicar regimenes
            fig, ax = plt.subplots(figsize=(11, 3.6))
            ax.plot(fred["date"], fred["vixcls"], lw=0.8, label="VIX")
            ax.plot(fred["date"], fred["vxvcls"], lw=0.8, label="VIX 3 meses", alpha=0.7)
            ax2 = ax.twinx()
            ax2.plot(fred["date"], fred["dgs3mo"], color="#b5442c", lw=1.2, label="Tesoro 3 meses (%)")
            ax.set_ylabel("puntos de VIX")
            ax2.set_ylabel("tasa anual (%)")
            ax.set_title("VIX y tasa del Tesoro a 3 meses")
            ax.legend(loc="upper left")
            ax2.legend(loc="upper right")
            vc.savefig(fig, "num_vix_tasas")

        with r.step("unidades"):
            # griegas de la fuente contra Black Scholes con la vol de la fuente y el spot por paridad
            sel = df[(df["bid"] > 0) & (df["dte"] >= 7) & (df["log_mk"].abs() < 0.15) & (df["vol"] > 0.05)
                     & (df["vol"] < 3)].sample(N_IV, random_state=vc.SEED)
            g = bs_greeks(sel["spot"].to_numpy(float), sel["strike"].to_numpy(float), sel["T"].to_numpy(float),
                          sel["r"].to_numpy(float), sel["vol"].to_numpy(float),
                          (sel["call_put"] == "Call").to_numpy())
            unidades = {}
            for k in ["delta", "gamma", "vega", "theta", "rho"]:
                ratio = sel[k].to_numpy(float) / g[k]
                unidades[k] = {"mediana_fuente_sobre_bs": float(np.nanmedian(ratio)),
                               "p10": float(np.nanquantile(ratio, 0.1)), "p90": float(np.nanquantile(ratio, 0.9))}
            unidades = pd.DataFrame(unidades).T
            vc.save_table(unidades, "num_unidades_griegas")
            print(unidades.to_string())

            # IV recalculada con el medio contra la vol de la fuente (opciones americanas, sin dividendos)
            iv = pricing.implied_vol(sel["mid"].to_numpy(float), sel["spot"].to_numpy(float),
                                     sel["strike"].to_numpy(float), sel["T"].to_numpy(float),
                                     sel["r"].to_numpy(float), 0.0, (sel["call_put"] == "Call").to_numpy())
            d = iv - sel["vol"].to_numpy(float)
            fin = np.isfinite(d)
            iv_cmp = {"n": int(fin.sum()), "pct_iv_nan": float(100 * (1 - fin.mean())),
                      "mediana_dif": float(np.median(d[fin])), "mediana_abs_dif": float(np.median(np.abs(d[fin]))),
                      "p90_abs_dif": float(np.quantile(np.abs(d[fin]), 0.9)),
                      "spearman": float(st.spearmanr(iv[fin], sel["vol"].to_numpy(float)[fin]).statistic)}
            print(iv_cmp)

            # spot por paridad contra Yahoo desajustado por splits
            px = vc.unadjusted_close(vc.sample_symbols())[["date", "act_symbol", "close_raw"]]
            sp = df[["date", "act_symbol", "spot"]].drop_duplicates(["date", "act_symbol"])
            sp["act_symbol"] = sp["act_symbol"].astype(str)
            m = sp.merge(px, on=["date", "act_symbol"])
            lr = np.log(m["spot"] / m["close_raw"])
            spot_cmp = {"n": len(m), "acciones": int(m["act_symbol"].nunique()),
                        "mediana_log_ratio": float(lr.median()), "mediana_abs_log_ratio": float(lr.abs().median()),
                        "pct_abs_mayor_5pct": float(100 * (lr.abs() > 0.05).mean()),
                        "pct_abs_mayor_50pct": float(100 * (lr.abs() > 0.5).mean())}
            print(spot_cmp)

            sentinels = {"pct_vol_no_positiva": float(100 * (df["vol"] <= 0).mean()),
                         "pct_vol_mayor_3": float(100 * (df["vol"] > 3).mean()),
                         "pct_dte_no_positivo": float(100 * (df["dte"] <= 0).mean()),
                         "pct_spread_neg": float(100 * (df["spread"] < 0).mean()),
                         "pct_delta_signo_malo": float(100 * (((df["call_put"] == "Call") & (df["delta"] < 0))
                                                              | ((df["call_put"] == "Put") & (df["delta"] > 0))).mean()),
                         "pct_mid_bajo_valor_intrinseco": float(100 * (
                             df["mid"] < np.where(df["call_put"] == "Call", df["spot"] - df["strike"],
                                                  df["strike"] - df["spot"]) - 0.05).mean())}
            print(sentinels)
            vc.save_table(pd.Series({**iv_cmp, **spot_cmp, **sentinels}).to_frame("valor"), "num_chequeos")

        r.log_metrics(unidades=unidades.to_dict(), iv_recalculada=iv_cmp, spot_paridad=spot_cmp, centinelas=sentinels,
                      asimetria=desc["asimetria"].to_dict(), curtosis=desc["curtosis_exc"].to_dict())


if __name__ == "__main__":
    main()
