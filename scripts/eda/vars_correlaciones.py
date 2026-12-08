# EDA de correlaciones, Pearson, Spearman, informacion mutua, clustermap, VIF y redundancias
# Nivel contrato sobre la muestra de 200 acciones (semilla 42) cruzada con vol_history y FRED del mismo dia

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.cluster import hierarchy  # noqa: E402
from scipy.spatial.distance import squareform  # noqa: E402
from sklearn.ensemble import HistGradientBoostingRegressor  # noqa: E402
from sklearn.feature_selection import mutual_info_regression  # noqa: E402

import vars_common as vc  # noqa: E402
from opciones import data, stats, tracking  # noqa: E402

N_CORR = 400_000
N_MI = 8_000
N_GBM = 200_000

# version transformada que se usa en Pearson, VIF e informacion mutua
TRANSFORMED = {
    "log_mid": ("mid", np.log), "log_mid_spot": ("mid_sobre_spot", np.log), "spread_rel": ("spread_rel", None),
    "log_vol": ("vol", np.log), "abs_delta": ("abs_delta", None), "log_gamma_s": ("gamma_s", np.log),
    "log_vega": ("vega", np.log), "log_vega_s": ("vega_s", np.log), "log_theta_abs": ("theta_abs", np.log),
    "log_rho_abs": ("rho_abs", np.log), "log_strike": ("strike", np.log), "log_spot": ("spot", np.log),
    "log_mk": ("log_mk", None), "sqrt_T": ("T", np.sqrt), "es_call": ("es_call", None),
    "log_hv": ("hv_current", np.log), "log_hv_week_ago": ("hv_week_ago", np.log),
    "log_hv_month_ago": ("hv_month_ago", np.log), "log_hv_year_high": ("hv_year_high", np.log),
    "log_hv_year_low": ("hv_year_low", np.log), "log_iv": ("iv_current", np.log),
    "log_iv_week_ago": ("iv_week_ago", np.log), "log_iv_month_ago": ("iv_month_ago", np.log),
    "log_iv_year_high": ("iv_year_high", np.log), "log_iv_year_low": ("iv_year_low", np.log),
    "log_vix": ("vixcls", np.log), "log_vxv": ("vxvcls", np.log), "vix_term": ("vix_term", None),
    "dgs1mo": ("dgs1mo", None), "dgs3mo": ("dgs3mo", None), "dgs6mo": ("dgs6mo", None), "dgs1": ("dgs1", None),
}


def build() -> pd.DataFrame:
    df = vc.load_sample()
    df = df[(df["bid"] > 0) & (df["vol"] > 0.01) & (df["vol"] < 5) & (df["dte"] > 0) & df["spot"].notna()
            & (df["gamma"] > 0) & (df["vega"] > 0) & (df["theta"] < 0) & (df["rho"] != 0)]
    df = df.sample(N_CORR, random_state=vc.SEED)
    df["act_symbol"] = df["act_symbol"].astype(str)
    vh = data.load_vol_history(symbols=vc.sample_symbols())
    vh["date"] = vh["date"].astype("datetime64[ms]")
    df = df.merge(vh, on=["date", "act_symbol"], how="left")
    fred = vc.rates()[["date", "dgs1mo", "dgs3mo", "dgs6mo", "dgs1"]]
    df = pd.merge_asof(df.sort_values("date"), fred, on="date", direction="backward")
    df = df.assign(abs_delta=df["delta"].abs(), theta_abs=-df["theta"], rho_abs=df["rho"].abs(),
                   mid_sobre_spot=df["mid"] / df["spot"], gamma_s=df["gamma"] * df["spot"],
                   vega_s=df["vega"] / df["spot"], vix_term=df["vxvcls"] / df["vixcls"],
                   es_call=(df["call_put"] == "Call").astype(float))
    out = pd.DataFrame(index=df.index)
    for k, (src, f) in TRANSFORMED.items():
        x = df[src].astype(float)
        out[k] = f(x.where(x > 0)) if f is not None else x
    out["date"] = df["date"]
    out["act_symbol"] = df["act_symbol"]
    return out.replace([np.inf, -np.inf], np.nan)


def heat(c: pd.DataFrame, title: str, name: str, vmin=-1.0, cmap="RdBu_r", annot=False) -> str:
    fig, ax = plt.subplots(figsize=(12, 10.5))
    im = ax.imshow(c.to_numpy(float), cmap=cmap, vmin=vmin, vmax=1)
    ax.set_xticks(range(len(c)), c.columns, rotation=90, fontsize=7)
    ax.set_yticks(range(len(c)), c.index, fontsize=7)
    if annot:
        for i in range(len(c)):
            for j in range(len(c)):
                ax.text(j, i, f"{c.iloc[i, j]:.1f}", ha="center", va="center", fontsize=5)
    fig.colorbar(im, ax=ax, shrink=0.8)
    ax.set_title(title)
    return vc.savefig(fig, name)


def clustermap(c: pd.DataFrame, name: str) -> list[str]:
    # dendrograma con distancia 1 - |rho| y heatmap reordenado
    dist = 1 - c.abs().to_numpy(float)
    np.fill_diagonal(dist, 0)
    link = hierarchy.linkage(squareform(dist, checks=False), method="average")
    fig = plt.figure(figsize=(14, 11))
    axd = fig.add_axes([0.02, 0.1, 0.15, 0.78])
    dn = hierarchy.dendrogram(link, orientation="left", labels=c.index.tolist(), ax=axd, no_labels=True,
                              color_threshold=0.3)
    axd.axis("off")
    order = dn["leaves"][::-1]
    cc = c.iloc[order, order]
    axh = fig.add_axes([0.2, 0.1, 0.62, 0.78])
    im = axh.imshow(cc.to_numpy(float), cmap="RdBu_r", vmin=-1, vmax=1, aspect="auto")
    axh.set_xticks(range(len(cc)), cc.columns, rotation=90, fontsize=7)
    axh.set_yticks(range(len(cc)), cc.index, fontsize=7)
    axh.yaxis.tick_right()
    fig.colorbar(im, cax=fig.add_axes([0.92, 0.1, 0.015, 0.78]), label="Spearman")
    fig.suptitle("Clustermap de Spearman, distancia 1 - |rho|, enlace promedio")
    fig.savefig(vc.FIG_DIR / f"{name}.png", dpi=120)
    plt.close(fig)
    groups = hierarchy.fcluster(link, t=0.2, criterion="distance")
    return [[c.index[i] for i in range(len(c)) if groups[i] == g] for g in np.unique(groups)]


def main() -> None:
    params = {"n_symbols": vc.N_SYMBOLS, "seed": vc.SEED, "n_corr": N_CORR, "n_mi": N_MI, "n_gbm": N_GBM}
    with tracking.run("eda_vars_correlaciones", params=params, features=list(TRANSFORMED)) as r:
        with r.step("armado"):
            X = build()
            num = X.drop(columns=["date", "act_symbol"])
            r.log_data(filas=len(X), pct_completas=float(100 * num.notna().all(axis=1).mean()))

        with r.step("pearson_spearman"):
            pear = num.corr(method="pearson")
            spear = num.rank().corr(method="pearson")
            vc.save_table(pear, "corr_pearson")
            vc.save_table(spear, "corr_spearman")
            heat(pear, "Pearson entre numericas transformadas (contrato, muestra de 400 mil)", "corr_pearson")
            groups = clustermap(spear, "corr_clustermap")
            print("grupos con |rho| > 0.8", [g for g in groups if len(g) > 1])
            dif = (spear - pear).abs()
            top_dif = dif.where(np.triu(np.ones(dif.shape, bool), 1)).stack().sort_values(ascending=False).head(10)
            print("mayor diferencia Spearman Pearson\n", top_dif)

        with r.step("informacion_mutua"):
            sub = num.dropna(subset=[c for c in num.columns if not c.endswith("month_ago")]).sample(
                N_MI, random_state=vc.SEED).fillna(num.median())
            cols = list(sub.columns)
            mi = pd.DataFrame(np.eye(len(cols)), index=cols, columns=cols)
            Z = sub.to_numpy(float)
            for i, c in enumerate(cols):
                if c == "es_call":
                    continue
                m = mutual_info_regression(Z, Z[:, i], n_neighbors=5, random_state=vc.SEED,
                                           discrete_features=[k == cols.index("es_call") for k in range(len(cols))])
                mi.iloc[i] = m
            mi.loc["es_call"] = mi["es_call"]
            mi = (mi + mi.T) / 2
            # correlacion informacional de Linfoot, misma escala que |rho| si la relacion es gaussiana
            icv = np.sqrt(1 - np.exp(-2 * mi.clip(lower=0).to_numpy(float)))
            np.fill_diagonal(icv, 1.0)
            ic = pd.DataFrame(icv, index=cols, columns=cols)
            vc.save_table(ic, "corr_info_mutua")
            heat(ic, "Informacion mutua como correlacion de Linfoot (8 mil filas)", "corr_info_mutua", vmin=0,
                 cmap="Blues")
            gap = (ic - spear.abs()).where(np.triu(np.ones(ic.shape, bool), 1)).stack()
            print("pares con mas dependencia no monotona (IC - |rho|)\n", gap.sort_values(ascending=False).head(12))

        with r.step("vif"):
            vif_sets = {
                "griegas_y_contrato": ["log_vol", "abs_delta", "log_gamma_s", "log_vega", "log_theta_abs",
                                       "log_rho_abs", "log_mk", "sqrt_T", "log_spot", "log_mid", "log_strike"],
                "griegas_normalizadas": ["log_vol", "abs_delta", "log_gamma_s", "log_vega_s", "log_mk", "sqrt_T",
                                         "log_mid_spot"],
                "vol_history": ["log_hv", "log_hv_week_ago", "log_hv_year_high", "log_hv_year_low", "log_iv",
                                "log_iv_week_ago", "log_iv_year_high", "log_iv_year_low"],
                "mercado": ["log_vix", "log_vxv", "vix_term", "dgs1mo", "dgs3mo", "dgs6mo", "dgs1"],
                "propuesta_sin_redundantes": ["log_mk", "sqrt_T", "es_call", "log_iv", "log_hv", "log_iv_year_high",
                                              "log_iv_year_low", "log_vix", "vix_term", "dgs3mo", "log_spot"],
            }
            vifs = {}
            for k, cols in vif_sets.items():
                v = vc.vif(num[cols].dropna())
                vifs[k] = v.round(2).to_dict()
                print(k, v.round(1).to_dict())
            vtab = pd.DataFrame([(k, c, v) for k, d in vifs.items() for c, v in d.items()],
                                columns=["conjunto", "variable", "vif"])
            vc.save_table(vtab, "corr_vif", index=False)

        with r.step("griegas_redundantes"):
            # cuanto de cada griega se reconstruye con moneyness, plazo, vol, tasa y tipo (holdout por accion)
            base = ["log_mk", "sqrt_T", "log_vol", "es_call", "dgs3mo"]
            sub = num.assign(act_symbol=X["act_symbol"]).dropna(subset=base + ["log_vega_s"]).sample(
                N_GBM, random_state=vc.SEED)
            syms = np.array(sorted(sub["act_symbol"].unique()))
            test_syms = set(np.random.default_rng(vc.SEED).choice(syms, size=len(syms) // 4, replace=False))
            te = sub["act_symbol"].isin(test_syms).to_numpy()
            red = {}
            for tgt in ["abs_delta", "log_gamma_s", "log_vega_s", "log_mid_spot", "spread_rel"]:
                y = sub[tgt].to_numpy(float)
                ok = np.isfinite(y)
                m = HistGradientBoostingRegressor(max_iter=300, random_state=vc.SEED)
                m.fit(sub.loc[~te & ok, base], y[~te & ok])
                red[tgt] = vc.r2(y[te & ok], m.predict(sub.loc[te & ok, base]))
            print("R2 holdout por accion desde (log_mk, sqrt_T, log_vol, es_call, dgs3mo)", red)

        with r.step("vix_iv"):
            vh = data.load_vol_history(columns=["date", "act_symbol", "iv_current", "hv_current"])
            daily = vh.groupby("date").agg(iv_media=("iv_current", "median"), hv_media=("hv_current", "median"),
                                           n=("iv_current", "count"))
            daily = daily[daily["n"] > 500]
            daily.index = daily.index.astype("datetime64[ms]")
            fred = vc.rates().set_index("date")[["vixcls", "vxvcls"]]
            dj = daily.join(fred, how="inner").dropna()
            lvl = stats.spearman_ci(dj["iv_media"], dj["vixcls"], n_boot=2000)
            dd = np.log(dj[["iv_media", "vixcls", "hv_media"]]).diff().dropna()
            chg = stats.spearman_ci(dd["iv_media"], dd["vixcls"], n_boot=2000)
            hv_lvl = stats.spearman_ci(dj["hv_media"], dj["vixcls"], n_boot=2000)
            r2_lvl = float(np.corrcoef(np.log(dj["iv_media"]), np.log(dj["vixcls"]))[0, 1] ** 2)
            vix_iv = {"spearman_nivel": lvl.to_dict(), "spearman_cambios": chg.to_dict(),
                      "spearman_hv_vix": hv_lvl.to_dict(), "r2_log_nivel": r2_lvl, "dias": len(dj)}
            print({k: (v["statistic"] if isinstance(v, dict) else v) for k, v in vix_iv.items()})
            fig, axes = plt.subplots(1, 2, figsize=(14, 4), gridspec_kw={"width_ratios": [2.2, 1]})
            axes[0].plot(dj.index, dj["iv_media"] * 100, lw=0.9, label="IV mediana de las acciones (x100)")
            axes[0].plot(dj.index, dj["hv_media"] * 100, lw=0.9, label="HV mediana de las acciones (x100)")
            axes[0].plot(dj.index, dj["vixcls"], lw=0.9, label="VIX", color="black", alpha=0.7)
            axes[0].set_ylabel("puntos de volatilidad anual")
            axes[0].set_title("IV y HV medianas de las acciones contra el VIX")
            axes[0].legend(fontsize=8)
            axes[1].scatter(dj["vixcls"], dj["iv_media"] * 100, s=4, alpha=0.5)
            axes[1].set_xscale("log")
            axes[1].set_yscale("log")
            axes[1].set_xlabel("VIX")
            axes[1].set_ylabel("IV mediana x100")
            axes[1].set_title(f"Nivel, Spearman {lvl.statistic:.2f}")
            vc.savefig(fig, "corr_vix_iv")

        r.log_metrics(vif=vifs, griegas_r2=red, vix_iv=vix_iv,
                      grupos_redundantes=[g for g in groups if len(g) > 1])


if __name__ == "__main__":
    main()
