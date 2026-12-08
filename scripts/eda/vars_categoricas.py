# EDA de variables categoricas, cardinalidad, concentracion y relacion con IV y spread
# Conteos sobre la cadena completa, asociaciones sobre la muestra de 200 acciones (semilla 42)

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import vars_common as vc  # noqa: E402
from opciones import data, stats, tracking  # noqa: E402

N_ASSOC = 300_000
DELTA_BINS = [0, 0.1, 0.25, 0.4, 0.6, 0.75, 0.9, 1.0001]
DELTA_LABELS = ["<0.10", "0.10-0.25", "0.25-0.40", "0.40-0.60", "0.60-0.75", "0.75-0.90", ">0.90"]
DTE_BINS = [-10, 7, 14, 30, 45, 60, 400]
DTE_LABELS = ["<=7", "8-14", "15-30", "31-45", "46-60", ">60"]


def load_info():
    try:
        return data.load_raw_external("info")
    except FileNotFoundError:
        return None


def full_chain_counts() -> dict:
    # tipo, dia de la semana de la fecha y del vencimiento sobre toda la cadena, anio por anio
    cp, dow, exp_dow, etype, chains = [], [], [], [], []
    for y in vc.YEARS:
        c = data.load_chain(start=f"{y}-01-01", end=f"{y}-12-31", columns=["expiration", "call_put"])
        cp.append(c["call_put"].value_counts().rename(y))
        dow.append(c["date"].dt.dayofweek.value_counts().rename(y))
        exp_dow.append(c["expiration"].dt.dayofweek.value_counts().rename(y))
        etype.append(vc.exp_type(c["expiration"]).value_counts().rename(y))
        per = c.drop_duplicates(["date", "act_symbol", "expiration"]).groupby(["date", "act_symbol"]).size()
        chains.append(per.value_counts().rename(y))
        del c
    return {k: pd.concat(v, axis=1).fillna(0) for k, v in
            {"call_put": cp, "dia_fecha": dow, "dia_vencimiento": exp_dow, "tipo_venc": etype,
             "venc_por_cadena": chains}.items()}


def strike_grid(df: pd.DataFrame) -> pd.DataFrame:
    # paso entre strikes consecutivos dentro de cada cadena, absoluto y relativo al spot
    k = df[df["call_put"] == "Call"][["date", "act_symbol", "expiration", "strike", "spot"]]
    k = k.sort_values(["act_symbol", "date", "expiration", "strike"])
    k["paso"] = k.groupby(["act_symbol", "date", "expiration"], observed=True)["strike"].diff()
    g = k.groupby(["act_symbol", "date", "expiration"], observed=True).agg(
        paso=("paso", "median"), spot=("spot", "first"), n_strikes=("strike", "size"))
    g["paso_rel"] = g["paso"] / g["spot"]
    return g.reset_index()


def main() -> None:
    params = {"n_symbols": vc.N_SYMBOLS, "seed": vc.SEED, "n_assoc": N_ASSOC}
    with tracking.run("eda_vars_categoricas", params=params) as r:
        with r.step("conteos_cadena_completa"):
            counts = full_chain_counts()
            for k, v in counts.items():
                vc.save_table(v, f"cat_{k}")
                print(k, "\n", v.to_string())
            sc = vc.symbol_counts()

        with r.step("concentracion_acciones"):
            tot = sc.groupby("act_symbol")["filas"].sum().sort_values(ascending=False)
            share = tot.cumsum() / tot.sum()
            n = len(tot)
            conc = {"acciones": n, "filas": int(tot.sum()),
                    "share_top1pct": float(share.iloc[int(0.01 * n) - 1]),
                    "share_top10pct": float(share.iloc[int(0.10 * n) - 1]),
                    "share_top20pct": float(share.iloc[int(0.20 * n) - 1]),
                    "acciones_para_50pct": int((share < 0.5).sum() + 1),
                    "acciones_para_80pct": int((share < 0.8).sum() + 1),
                    "mediana_filas_por_accion": float(tot.median()),
                    "p10_filas": float(tot.quantile(0.1)), "p90_filas": float(tot.quantile(0.9)),
                    "max_filas": float(tot.max()), "max_accion": str(tot.index[0])}
            x = np.sort(tot.to_numpy(float))
            conc["gini"] = float(1 - 2 * np.sum(np.cumsum(x)) / (n * x.sum()) + 1 / n)
            anios = sc.groupby("act_symbol")["anio"].nunique()
            conc["pct_acciones_8_anios"] = float(100 * (anios == 8).mean())
            conc["pct_acciones_1_anio"] = float(100 * (anios == 1).mean())
            entran = sc.groupby("act_symbol")["anio"].min().value_counts().sort_index()
            salen = sc.groupby("act_symbol")["anio"].max().value_counts().sort_index()
            print(conc)
            print("entran", entran.to_dict(), "salen", salen.to_dict())

            fig, axes = plt.subplots(1, 2, figsize=(12, 4))
            axes[0].plot(np.arange(1, n + 1) / n * 100, share.to_numpy() * 100, color="#3b6ea5")
            axes[0].plot([0, 100], [0, 100], "--", color="grey", lw=1)
            axes[0].set_xlabel("% de acciones (de mas a menos contratos)")
            axes[0].set_ylabel("% acumulado de filas")
            axes[0].set_title(f"Pareto de filas por accion (Gini {conc['gini']:.2f})")
            axes[1].hist(np.log10(tot.to_numpy()), bins=60, color="#3b6ea5")
            axes[1].set_xlabel("log10 filas por accion (2019 a 2026)")
            axes[1].set_ylabel("acciones")
            axes[1].set_title("Filas por accion")
            vc.savefig(fig, "cat_pareto_acciones")

        with r.step("muestra"):
            df = vc.load_sample()
            df = df[(df["bid"] > 0) & (df["vol"] > 0) & (df["vol"] < 5) & (df["dte"] > 0)]
            df = df.assign(dia=df["date"].dt.day_name(), mes=df["date"].dt.month, anio=df["date"].dt.year,
                           delta_tramo=pd.cut(df["delta"].abs(), DELTA_BINS, labels=DELTA_LABELS, right=False),
                           dte_tramo=pd.cut(df["dte"], DTE_BINS, labels=DTE_LABELS),
                           log_vol=np.log(df["vol"]))
            grid = strike_grid(df)
            grid["paso_tramo"] = pd.cut(grid["paso"], [0, 0.6, 1.1, 2.6, 5.1, 1e9],
                                        labels=["0.5", "1", "2.5", "5", ">5"])
            grid["paso_rel_tramo"] = pd.cut(grid["paso_rel"], [0, 0.01, 0.02, 0.04, 0.08, 10],
                                            labels=["<1%", "1-2%", "2-4%", "4-8%", ">8%"])
            gstats = {"paso_mediano": float(grid["paso"].median()),
                      "paso_rel_mediano": float(grid["paso_rel"].median()),
                      "strikes_por_venc_mediana": float(grid["n_strikes"].median()),
                      "dist_paso": grid["paso_tramo"].value_counts(normalize=True).round(4).to_dict(),
                      "dist_paso_rel": grid["paso_rel_tramo"].value_counts(normalize=True).round(4).to_dict()}
            print(gstats)
            df = df.merge(grid[["act_symbol", "date", "expiration", "paso_tramo", "paso_rel_tramo"]],
                          on=["act_symbol", "date", "expiration"], how="left")
            info = load_info()
            if info is not None:
                info = info.assign(tamano=pd.cut(np.log10(info["marketCap"].astype(float)),
                                                 [0, 9.3, 10, 11, 20], labels=["<2B", "2-10B", "10-100B", ">100B"]))
                df = df.merge(info[["act_symbol", "sector", "exchange", "quoteType", "tamano"]].astype(str),
                              on="act_symbol", how="left")
            sub = df.sample(N_ASSOC, random_state=vc.SEED)
            r.log_data(filas_validas=len(df), filas_asociacion=len(sub))

        with r.step("kruskal"):
            cats = ["call_put", "exp_type", "dia", "mes", "anio", "delta_tramo", "dte_tramo", "paso_tramo",
                    "paso_rel_tramo", "act_symbol"]
            if info is not None:
                cats += ["sector", "exchange", "quoteType", "tamano"]
            rows = []
            for c in cats:
                for tgt in ["log_vol", "spread_rel"]:
                    groups = [g[tgt].to_numpy(float) for _, g in sub.groupby(c, observed=True) if len(g) >= 30]
                    res = stats.kruskal_eps2(*groups)
                    med = sub.groupby(c, observed=True)[tgt].median()
                    rows.append({"categorica": c, "variable": tgt, "k": len(groups), "H": res.statistic,
                                 "p": res.p_value, "eps2": res.effect, "mediana_min": med.min(),
                                 "mediana_max": med.max()})
            kr = pd.DataFrame(rows)
            vc.save_table(kr, "cat_kruskal", index=False)
            print(kr.round(4).to_string())

            # medianas por nivel para las categoricas chicas
            lv = []
            for c in ["call_put", "exp_type", "dia", "mes", "anio", "delta_tramo", "dte_tramo", "paso_tramo"]:
                m = sub.groupby(c, observed=True).agg(n=("vol", "size"), vol_mediana=("vol", "median"),
                                                     spread_rel_mediano=("spread_rel", "median"))
                m.index = [f"{c}={i}" for i in m.index]
                lv.append(m)
            lv = pd.concat(lv)
            vc.save_table(lv, "cat_medianas_por_nivel")

        with r.step("varianza_por_accion"):
            # cuanto de la variabilidad de log IV es nivel de la accion, de la accion y fecha, y del resto
            tot_var = df["log_vol"].var()
            eta_sym = df.groupby("act_symbol", observed=True)["log_vol"].transform("mean").var() / tot_var
            eta_sd = df.groupby(["act_symbol", "date"], observed=True)["log_vol"].transform("mean").var() / tot_var
            eta_sde = df.groupby(["act_symbol", "date", "expiration"], observed=True)["log_vol"].transform(
                "mean").var() / tot_var
            eta = {"eta2_accion": float(eta_sym), "eta2_accion_fecha": float(eta_sd),
                   "eta2_accion_fecha_venc": float(eta_sde)}
            print(eta)

        with r.step("cramer"):
            cc = ["call_put", "exp_type", "dia", "mes", "anio", "delta_tramo", "dte_tramo", "paso_tramo",
                  "paso_rel_tramo"]
            if info is not None:
                cc += ["sector", "exchange", "tamano"]
            cv = pd.DataFrame(np.eye(len(cc)), index=cc, columns=cc)
            for i, a in enumerate(cc):
                for b in cc[i + 1:]:
                    t = pd.crosstab(sub[a], sub[b])
                    v = stats.chi2_cramers_v(t).effect
                    cv.loc[a, b] = cv.loc[b, a] = v
            vc.save_table(cv, "cat_cramer")
            fig, ax = plt.subplots(figsize=(8, 6.5))
            im = ax.imshow(cv.to_numpy(float), cmap="Blues", vmin=0, vmax=1)
            ax.set_xticks(range(len(cc)), cc, rotation=60, ha="right")
            ax.set_yticks(range(len(cc)), cc)
            for i in range(len(cc)):
                for j in range(len(cc)):
                    ax.text(j, i, f"{cv.iloc[i, j]:.2f}", ha="center", va="center", fontsize=7)
            fig.colorbar(im, ax=ax, label="V de Cramer")
            ax.set_title("Asociacion entre categoricas (V de Cramer)")
            vc.savefig(fig, "cat_cramer")

        with r.step("figuras"):
            fig, axes = plt.subplots(2, 3, figsize=(14, 7.5))
            for ax, c in zip(axes.ravel(), ["call_put", "exp_type", "dia", "delta_tramo", "dte_tramo", "paso_tramo"]):
                groups = [(str(k), g["vol"].to_numpy(float)) for k, g in sub.groupby(c, observed=True)]
                ax.boxplot([g for _, g in groups], tick_labels=[k for k, _ in groups], showfliers=False)
                eps = kr[(kr["categorica"] == c) & (kr["variable"] == "log_vol")]["eps2"].iloc[0]
                ax.set_title(f"IV de la fuente por {c} (eps2 {eps:.3f})", fontsize=9)
                ax.set_ylabel("IV (vol)")
                ax.tick_params(axis="x", rotation=30, labelsize=8)
            vc.savefig(fig, "cat_box_iv")

            fig, axes = plt.subplots(1, 3, figsize=(14, 4))
            for ax, c in zip(axes, ["delta_tramo", "dte_tramo", "paso_rel_tramo"]):
                groups = [(str(k), g["spread_rel"].to_numpy(float)) for k, g in sub.groupby(c, observed=True)]
                ax.boxplot([g for _, g in groups], tick_labels=[k for k, _ in groups], showfliers=False)
                ax.set_title(f"Spread relativo por {c}", fontsize=9)
                ax.set_ylabel("(ask - bid) / medio")
                ax.tick_params(axis="x", rotation=30, labelsize=8)
            vc.savefig(fig, "cat_box_spread")

            if info is not None:
                s = sub.groupby("sector")["vol"].median().sort_values()
                fig, ax = plt.subplots(figsize=(9, 4.5))
                ax.barh(s.index, s.values, color="#3b6ea5")
                ax.set_xlabel("IV mediana de la fuente")
                ax.set_title("IV mediana por sector (muestra)")
                vc.savefig(fig, "cat_iv_sector")

        r.log_metrics(concentracion=conc, grilla_strikes=gstats, eta2=eta,
                      kruskal=kr.set_index(["categorica", "variable"])["eps2"].unstack().to_dict(),
                      info_disponible=info is not None)


if __name__ == "__main__":
    main()
