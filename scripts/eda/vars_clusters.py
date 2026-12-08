# EDA de patrones por accion, clusters por comportamiento de la volatilidad y liquidez
# Una fila por accion con resumenes de vol_history, VIX y de la cadena completa (pasada anio por anio)

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.cluster import hierarchy  # noqa: E402
from sklearn.cluster import KMeans  # noqa: E402
from sklearn.decomposition import PCA  # noqa: E402
from sklearn.metrics import adjusted_rand_score, silhouette_score  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

import vars_common as vc  # noqa: E402
from opciones import data, stats, tracking  # noqa: E402

MIN_OBS = 250
K_RANGE = range(2, 9)
FEATURES = ["iv_med", "vrp_med", "volvol", "phi_iv", "beta_vix", "corr_vix", "pct_saltos", "log_filas_anio",
            "spread_rel_med", "pct_bid_cero", "log_strike_med"]


def liquidity() -> pd.DataFrame:
    # spread relativo mediano, bid cero y strike mediano por accion sobre toda la cadena
    def build():
        parts = []
        for y in vc.YEARS:
            c = data.load_chain(start=f"{y}-01-01", end=f"{y}-12-31", columns=["bid", "ask", "strike"])
            mid = (c["bid"] + c["ask"]) / 2
            c["spread_rel"] = ((c["ask"] - c["bid"]) / mid.where(c["bid"] > 0)).astype("float32")
            c["bid_cero"] = (c["bid"] <= 0).astype("float32")
            g = c.groupby("act_symbol").agg(spread_rel_med=("spread_rel", "median"),
                                            pct_bid_cero=("bid_cero", "mean"), strike_med=("strike", "median"),
                                            filas=("bid", "size"), fechas=("date", "nunique"))
            g["anio"] = y
            parts.append(g.reset_index())
            del c
        return pd.concat(parts, ignore_index=True)
    liq = vc._cached("liquidez_por_accion_anio", build)
    w = liq["filas"]
    out = liq.assign(sw=liq["spread_rel_med"] * w, bw=liq["pct_bid_cero"] * w, kw=np.log(liq["strike_med"]) * w)
    out = out.groupby("act_symbol").agg(sw=("sw", "sum"), bw=("bw", "sum"), kw=("kw", "sum"), filas=("filas", "sum"),
                                        anios=("anio", "nunique"))
    return pd.DataFrame({"spread_rel_med": out["sw"] / out["filas"], "pct_bid_cero": out["bw"] / out["filas"],
                         "log_strike_med": out["kw"] / out["filas"],
                         "log_filas_anio": np.log(out["filas"] / out["anios"])})


def vol_features() -> pd.DataFrame:
    vh = data.load_vol_history(columns=["date", "act_symbol", "iv_current", "hv_current"])
    vh["date"] = vh["date"].astype("datetime64[ms]")
    vh = vh[(vh["iv_current"] > 0.01) & (vh["hv_current"] > 0.01)].sort_values(["act_symbol", "date"])
    fr = vc.rates()[["date", "vixcls"]]
    vh = vh.merge(fr, on="date", how="left")
    vh["log_iv"] = np.log(vh["iv_current"])
    vh["log_vix"] = np.log(vh["vixcls"])
    g = vh.groupby("act_symbol")
    vh["gap"] = g["date"].diff().dt.days
    vh["d_iv"] = g["log_iv"].diff()
    vh["d_vix"] = g["log_vix"].diff()
    rows = []
    for s, x in vh.groupby("act_symbol"):
        if len(x) < MIN_OBS:
            continue
        ch = x[x["gap"] <= 4].dropna(subset=["d_iv", "d_vix"])
        cov = np.cov(ch["d_iv"], ch["d_vix"])
        rows.append({"act_symbol": s, "obs": len(x), "iv_med": float(x["log_iv"].median()),
                     "vrp_med": float(np.median(np.log(x["iv_current"] / x["hv_current"]))),
                     "volvol": float(ch["d_iv"].std()), "phi_iv": vc.half_life(x["log_iv"].to_numpy())["phi"],
                     "beta_vix": float(cov[0, 1] / cov[1, 1]),
                     "corr_vix": float(np.corrcoef(x["log_iv"], x["log_vix"].ffill().bfill())[0, 1]),
                     "pct_saltos": float((ch["d_iv"].abs() > 0.15).mean())})
    return pd.DataFrame(rows).set_index("act_symbol")


def main() -> None:
    params = {"min_obs": MIN_OBS, "k_range": list(K_RANGE), "features": FEATURES, "seed": vc.SEED}
    with tracking.run("eda_vars_clusters", params=params, features=FEATURES) as r:
        with r.step("features"):
            F = vol_features().join(liquidity(), how="inner").dropna(subset=FEATURES)
            r.log_data(acciones=len(F))
            Z = StandardScaler().fit_transform(F[FEATURES])

        with r.step("kmeans"):
            sil = {}
            fits = {}
            for k in K_RANGE:
                km = KMeans(n_clusters=k, n_init=20, random_state=vc.SEED).fit(Z)
                fits[k] = km
                sil[k] = float(silhouette_score(Z, km.labels_, random_state=vc.SEED))
            # el k con mejor silueta entre 3 y 6, k=2 suele separar solo liquidas contra iliquidas
            k_best = max([k for k in sil if 3 <= k <= 6], key=sil.get)
            F["cluster"] = fits[k_best].labels_
            ward = hierarchy.fcluster(hierarchy.linkage(Z, method="ward"), t=k_best, criterion="maxclust")
            ari = float(adjusted_rand_score(F["cluster"], ward))
            print("silueta", sil, "k elegido", k_best, "ARI con Ward", ari)

        with r.step("descripcion"):
            desc = F.groupby("cluster")[FEATURES].median()
            desc["acciones"] = F.groupby("cluster").size()
            desc["iv_mediana"] = np.exp(desc["iv_med"])
            vc.save_table(desc, "clu_descripcion")
            print(desc.round(3).to_string())
            sep = {}
            for c in FEATURES:
                sep[c] = stats.kruskal_eps2(*[g[c].to_numpy() for _, g in F.groupby("cluster")]).effect
            sep = pd.Series(sep).sort_values(ascending=False)
            print("eps2 de cada feature entre clusters\n", sep.round(3).to_string())
            surf_f = vc.CACHE / "surface_summary.parquet"
            if surf_f.exists():
                ss = pd.read_parquet(surf_f).groupby("act_symbol")[["skew25", "curv25", "term"]].median()
                sk = ss.join(F["cluster"], how="inner").groupby("cluster").median()
                sk["acciones_muestra"] = ss.join(F["cluster"], how="inner").groupby("cluster").size()
                vc.save_table(sk, "clu_superficie")
                print(sk.round(3).to_string())
            try:
                info = data.load_raw_external("info").set_index("act_symbol")
            except FileNotFoundError:
                info = None
            cram = {}
            if info is not None:
                fi = F.join(info[["sector", "marketCap", "quoteType"]], how="left")
                fi["sector"] = fi["sector"].fillna("sin info")
                fi["tamano"] = pd.cut(np.log10(fi["marketCap"].astype(float)), [0, 9.3, 10, 11, 20],
                                      labels=["<2B", "2-10B", "10-100B", ">100B"]).astype(str).replace("nan", "sin info")
                for c in ["sector", "tamano"]:
                    t = pd.crosstab(fi["cluster"], fi[c])
                    cram[c] = stats.chi2_cramers_v(t).to_dict()
                    vc.save_table(t, f"clu_por_{c}")
                    print(t.to_string())
                print({k: v["effect"] for k, v in cram.items()})

        with r.step("figuras"):
            p = PCA(n_components=2, random_state=vc.SEED).fit(Z)
            P = p.transform(Z)
            fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
            for c in sorted(F["cluster"].unique()):
                m = F["cluster"].to_numpy() == c
                axes[0].scatter(P[m, 0], P[m, 1], s=6, alpha=0.6, label=f"cluster {c} ({m.sum()})")
            axes[0].set_xlabel(f"PC1 ({100 * p.explained_variance_ratio_[0]:.0f}%)")
            axes[0].set_ylabel(f"PC2 ({100 * p.explained_variance_ratio_[1]:.0f}%)")
            axes[0].set_title(f"Acciones en el plano de PCA, KMeans k={k_best}")
            axes[0].legend(fontsize=8)
            zc = pd.DataFrame(Z, index=F.index, columns=FEATURES).groupby(F["cluster"]).mean()
            im = axes[1].imshow(zc.to_numpy(), cmap="RdBu_r", vmin=-2, vmax=2, aspect="auto")
            axes[1].set_xticks(range(len(FEATURES)), FEATURES, rotation=60, ha="right", fontsize=8)
            axes[1].set_yticks(range(len(zc)), [f"cluster {c}" for c in zc.index])
            for i in range(zc.shape[0]):
                for j in range(zc.shape[1]):
                    axes[1].text(j, i, f"{zc.iloc[i, j]:.1f}", ha="center", va="center", fontsize=7)
            fig.colorbar(im, ax=axes[1], label="media estandarizada")
            axes[1].set_title("Perfil de cada cluster (z)")
            vc.savefig(fig, "clu_kmeans")

        r.log_metrics(silueta=sil, k=k_best, ari_ward=ari, separacion_eps2=sep.to_dict(),
                      descripcion=desc.to_dict(), cramer=cram)


if __name__ == "__main__":
    main()
