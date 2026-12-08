# EDA de la superficie de volatilidad implicita, sonrisa, plazo, regimenes, asimetria put call,
# R2 de descriptores simples y PCA de la superficie
# Muestra de 200 acciones (semilla 42), opciones fuera del dinero con bid > 0

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.decomposition import PCA  # noqa: E402

import vars_common as vc  # noqa: E402
from opciones import data, stats, tracking  # noqa: E402

GRID_CD = [0.10, 0.25, 0.50, 0.75, 0.90]
TENORS = [30, 45]
VIX_BINS = [0, 15, 20, 30, 100]
VIX_LABELS = ["VIX<15", "15-20", "20-30", ">30"]
PERIODOS = {"pre COVID 2019": ("2019-01-01", "2020-02-19"), "COVID 2020": ("2020-02-20", "2020-06-30"),
            "rebote 2020-21": ("2020-07-01", "2021-12-31"), "suba de tasas 2022": ("2022-01-01", "2022-12-31"),
            "calma 2023-24": ("2023-01-01", "2024-12-31"), "2025-26": ("2025-01-01", "2026-12-31")}
N_R2 = 1_500_000


def periodo(d: pd.Series) -> pd.Series:
    out = pd.Series(pd.NA, index=d.index, dtype="object")
    for k, (a, b) in PERIODOS.items():
        out[(d >= a) & (d <= b)] = k
    return out


def otm(df: pd.DataFrame) -> pd.DataFrame:
    d = df[(df["bid"] > 0) & (df["vol"] > 0.01) & (df["vol"] < 5) & (df["dte"] >= 3) & df["spot"].notna()
           & (df["delta"] != 0)]
    is_call = d["call_put"] == "Call"
    d = d[(is_call & (d["log_mk"] >= 0)) | (~is_call & (d["log_mk"] < 0))].copy()
    # delta equivalente de call, 1 + delta del put
    d["cd"] = np.where(d["call_put"] == "Call", d["delta"], 1 + d["delta"]).astype("float32")
    d["act_symbol"] = d["act_symbol"].astype(str)
    return d


def interp_smile(d: pd.DataFrame) -> pd.DataFrame:
    # IV interpolada en delta equivalente para cada cadena (accion, fecha, vencimiento)
    keys = ["act_symbol", "date", "expiration"]
    d = d.sort_values("cd")
    d["gid"] = d.groupby(keys, sort=False).ngroup()
    meta = d.groupby("gid").agg(act_symbol=("act_symbol", "first"), date=("date", "first"),
                                expiration=("expiration", "first"), dte=("dte", "first"), T=("T", "first"),
                                n=("vol", "size"))
    right = d[["gid", "cd", "vol"]].sort_values("cd")
    rlo = right.assign(cd_lo=right["cd"], vol_lo=right["vol"])[["gid", "cd", "cd_lo", "vol_lo"]]
    rhi = right.assign(cd_hi=right["cd"], vol_hi=right["vol"])[["gid", "cd", "cd_hi", "vol_hi"]]
    out = meta.copy()
    for g in GRID_CD:
        # vecinos a izquierda y derecha en delta, interpolacion lineal, sin extrapolar
        left = pd.DataFrame({"gid": meta.index.to_numpy(), "cd": np.float32(g)})
        lo = pd.merge_asof(left, rlo, on="cd", by="gid", direction="backward").set_index("gid").reindex(meta.index)
        hi = pd.merge_asof(left, rhi, on="cd", by="gid", direction="forward").set_index("gid").reindex(meta.index)
        span = hi["cd_hi"] - lo["cd_lo"]
        w = (g - lo["cd_lo"]) / span.where(span > 1e-6, 1.0)
        v = lo["vol_lo"] + w * (hi["vol_hi"] - lo["vol_lo"])
        out[f"iv_{int(g * 100):02d}"] = v.astype("float32")
    return out.reset_index(drop=True)


def interp_term(sm: pd.DataFrame) -> pd.DataFrame:
    # varianza total lineal en T entre los vencimientos que rodean cada plazo fijo, sin extrapolar
    sm = sm.sort_values(["act_symbol", "date", "dte"])
    sm["k"] = sm.groupby(["act_symbol", "date"]).cumcount()
    sm = sm[sm["k"] < 4]
    cols = [f"iv_{int(g * 100):02d}" for g in GRID_CD]
    wide = sm.pivot_table(index=["act_symbol", "date"], columns="k", values=["dte"] + cols, aggfunc="first")
    dte = wide["dte"].to_numpy(float)
    out = pd.DataFrame(index=wide.index)
    for tau in TENORS:
        for c in cols:
            v = wide[c].to_numpy(float)
            res = np.full(len(wide), np.nan)
            for j in range(dte.shape[1] - 1):
                a, b = dte[:, j], dte[:, j + 1]
                ok = np.isnan(res) & (a <= tau) & (b >= tau) & np.isfinite(v[:, j]) & np.isfinite(v[:, j + 1])
                wa, wb = v[:, j] ** 2 * a, v[:, j + 1] ** 2 * b
                wt = wa + (wb - wa) * (tau - a) / np.where(b > a, b - a, 1)
                res = np.where(ok, np.sqrt(np.maximum(wt, 1e-8) / tau), res)
            out[f"{c}_{tau}d"] = res
    return out.reset_index()


def binned(x, y, bins):
    idx = np.digitize(x, bins)
    rows = []
    for i in range(1, len(bins)):
        yy = y[idx == i]
        if len(yy) > 200:
            rows.append(((bins[i - 1] + bins[i]) / 2, *np.nanquantile(yy, [0.25, 0.5, 0.75])))
    return np.array(rows)


def main() -> None:
    params = {"n_symbols": vc.N_SYMBOLS, "seed": vc.SEED, "grid_cd": GRID_CD, "tenors": TENORS, "n_r2": N_R2,
              "periodos": PERIODOS}
    with tracking.run("eda_vars_superficie", params=params) as r:
        with r.step("carga"):
            raw = vc.load_sample()
            d = otm(raw)
            r.log_data(filas_otm=len(d), acciones=int(d["act_symbol"].nunique()))

        with r.step("interpolacion"):
            sm = interp_smile(d)
            sm["atm"] = sm["iv_50"]
            surf = interp_term(sm)
            cov = {f"cobertura_{c}": float(surf[c].notna().mean()) for c in surf.columns if c.startswith("iv_")}
            print(cov)
            fred = vc.rates()[["date", "vixcls", "vxvcls"]]
            sm = sm.merge(fred, on="date", how="left")
            surf = surf.merge(fred, on="date", how="left")
            r.log_data(cadenas=len(sm), superficies=len(surf), **cov)

        with r.step("sonrisa"):
            d = d.merge(sm[["act_symbol", "date", "expiration", "atm"]], on=["act_symbol", "date", "expiration"],
                        how="left")
            d = d[d["atm"] > 0.01]
            d["ratio"] = d["vol"] / d["atm"]
            d["z"] = d["log_mk"] / (d["atm"] * np.sqrt(d["T"]))
            d["regimen_vix"] = pd.cut(d["vixcls"], VIX_BINS, labels=VIX_LABELS)
            d["dte_tramo"] = pd.cut(d["dte"], [0, 14, 30, 45, 400], labels=["<=14", "15-30", "31-45", ">45"])
            fig, axes = plt.subplots(2, 2, figsize=(13, 9))
            zb = np.linspace(-4, 3, 36)
            for k, g in d.groupby("dte_tramo", observed=True):
                b = binned(g["z"].to_numpy(float), g["ratio"].to_numpy(float), zb)
                axes[0, 0].plot(b[:, 0], b[:, 2], label=f"DTE {k}")
            axes[0, 0].set_xlabel("moneyness estandarizada log(K/S) / (IV ATM raiz(T))")
            axes[0, 0].set_ylabel("IV / IV ATM (mediana)")
            axes[0, 0].set_title("Sonrisa por plazo")
            axes[0, 0].legend()
            for k, g in d.groupby("regimen_vix", observed=True):
                b = binned(g["z"].to_numpy(float), g["ratio"].to_numpy(float), zb)
                axes[0, 1].plot(b[:, 0], b[:, 2], label=str(k))
            axes[0, 1].set_xlabel("moneyness estandarizada")
            axes[0, 1].set_ylabel("IV / IV ATM (mediana)")
            axes[0, 1].set_title("Sonrisa por regimen de VIX")
            axes[0, 1].legend()
            cdb = np.linspace(0.02, 0.98, 25)
            for k, g in d.groupby("regimen_vix", observed=True):
                b = binned(g["cd"].to_numpy(float), g["vol"].to_numpy(float), cdb)
                axes[1, 0].plot(b[:, 0], b[:, 2], label=str(k))
            axes[1, 0].set_xlabel("delta equivalente de call (0 lejos arriba, 1 lejos abajo)")
            axes[1, 0].set_ylabel("IV (mediana)")
            axes[1, 0].set_title("IV en niveles por delta y regimen de VIX")
            axes[1, 0].legend()
            d["periodo"] = periodo(d["date"])
            for k, g in d.groupby("periodo"):
                b = binned(g["z"].to_numpy(float), g["ratio"].to_numpy(float), zb)
                axes[1, 1].plot(b[:, 0], b[:, 2], label=k)
            axes[1, 1].set_xlabel("moneyness estandarizada")
            axes[1, 1].set_ylabel("IV / IV ATM (mediana)")
            axes[1, 1].set_title("Sonrisa por periodo")
            axes[1, 1].legend(fontsize=8)
            vc.savefig(fig, "sup_sonrisa")

        with r.step("resumen_superficie"):
            # nivel, pendiente (skew 25 delta), curvatura y plazo por accion y fecha
            s = surf.copy()
            s["atm30"] = s["iv_50_30d"]
            s["skew25"] = (s["iv_75_30d"] - s["iv_25_30d"]) / s["atm30"]
            s["curv25"] = ((s["iv_75_30d"] + s["iv_25_30d"]) / 2 - s["atm30"]) / s["atm30"]
            s["term"] = np.log(s["iv_50_45d"] / s["atm30"])
            s["regimen_vix"] = pd.cut(s["vixcls"], VIX_BINS, labels=VIX_LABELS)
            s["periodo"] = periodo(s["date"])
            s["vix_term"] = np.log(s["vxvcls"] / s["vixcls"])
            summ_reg = s.groupby("regimen_vix", observed=True)[["atm30", "skew25", "curv25", "term"]].median()
            summ_per = s.groupby("periodo")[["atm30", "skew25", "curv25", "term"]].median()
            # invertida si la IV ATM a 30 dias supera en mas de 5% a la de 45 dias
            inv = s.groupby("periodo")["term"].apply(lambda x: float((x < -0.05).mean())).rename("pct_invertida")
            summ_per = summ_per.join(inv)
            inv_r = s.groupby("regimen_vix", observed=True)["term"].apply(lambda x: float((x < -0.05).mean()))
            summ_reg = summ_reg.join(inv_r.rename("pct_invertida"))
            vc.save_table(summ_reg, "sup_por_regimen_vix")
            vc.save_table(summ_per, "sup_por_periodo")
            print(summ_reg.round(3).to_string())
            print(summ_per.round(3).to_string())
            kr = {}
            for c in ["atm30", "skew25", "term"]:
                groups = [g[c].dropna().sample(min(20000, g[c].notna().sum()), random_state=vc.SEED).to_numpy()
                          for _, g in s.groupby("regimen_vix", observed=True)]
                kr[c] = stats.kruskal_eps2(*groups).to_dict()
            sub = s.dropna(subset=["term", "vix_term", "skew25"]).sample(20000, random_state=vc.SEED)
            term_vix = stats.spearman_ci(sub["term"], sub["vix_term"], n_boot=1000)
            skew_vix = stats.spearman_ci(sub["skew25"], sub["vixcls"], n_boot=1000)
            print("kruskal por regimen", {k: v["effect"] for k, v in kr.items()},
                  "term vs vix_term", term_vix.statistic, "skew vs vix", skew_vix.statistic)

            ts = s.groupby("date")[["atm30", "skew25", "term"]].median().join(fred.set_index("date"))
            fig, axes = plt.subplots(3, 1, figsize=(12, 9), sharex=True)
            axes[0].plot(ts.index, ts["atm30"] * 100, lw=0.8, label="IV ATM 30 dias mediana (x100)")
            axes[0].plot(ts.index, ts["vixcls"], lw=0.8, color="black", alpha=0.6, label="VIX")
            axes[0].legend(fontsize=8)
            axes[0].set_ylabel("puntos")
            axes[0].set_title("Nivel, pendiente y plazo de la superficie (mediana de la muestra por fecha)")
            axes[1].plot(ts.index, ts["skew25"], lw=0.8, color="#b5442c")
            axes[1].set_ylabel("skew 25d (put - call) / ATM")
            axes[2].plot(ts.index, ts["term"], lw=0.8, color="#3b6ea5", label="log(IV 45d / IV 30d) acciones")
            axes[2].plot(ts.index, np.log(ts["vxvcls"] / ts["vixcls"]), lw=0.8, color="black", alpha=0.6,
                         label="log(VIX 3m / VIX)")
            axes[2].axhline(0, color="grey", lw=0.8)
            axes[2].legend(fontsize=8)
            axes[2].set_ylabel("pendiente de plazo")
            for ax in axes:
                for a, b in [("2020-02-20", "2020-06-30"), ("2022-01-01", "2022-12-31")]:
                    ax.axvspan(pd.Timestamp(a), pd.Timestamp(b), color="grey", alpha=0.12)
            vc.savefig(fig, "sup_series")

            fig, axes = plt.subplots(1, 2, figsize=(12, 4))
            for k, g in sm.groupby(pd.cut(sm["vixcls"], VIX_BINS, labels=VIX_LABELS), observed=True):
                b = binned(g["dte"].to_numpy(float), g["atm"].to_numpy(float), np.arange(0, 100, 7))
                axes[0].plot(b[:, 0], b[:, 2], marker="o", ms=3, label=str(k))
            axes[0].set_xlabel("dias al vencimiento")
            axes[0].set_ylabel("IV ATM mediana")
            axes[0].set_title("Estructura de plazo por regimen de VIX")
            axes[0].legend()
            axes[1].hist(s["term"].dropna().clip(-1, 1), bins=100, color="#3b6ea5")
            axes[1].axvline(0, color="black", lw=0.8)
            axes[1].set_xlabel("log(IV ATM 45d / IV ATM 30d)")
            axes[1].set_ylabel("accion y fecha")
            axes[1].set_title(f"Pendiente de plazo, {100 * (s['term'] < -0.05).mean():.0f}% con la de 30d 5% arriba")
            vc.savefig(fig, "sup_plazo")

        with r.step("put_call"):
            keys = ["act_symbol", "date", "expiration", "strike"]
            a = raw[(raw["bid"] > 0) & (raw["vol"] > 0.01) & (raw["vol"] < 5) & (raw["dte"] >= 3)]
            a = a[keys + ["call_put", "vol", "log_mk", "T"]]
            a = a.assign(act_symbol=a["act_symbol"].astype(str), call_put=a["call_put"].astype(str))
            pc = a[a["call_put"] == "Put"].merge(a[a["call_put"] == "Call"][keys + ["vol"]], on=keys,
                                                 suffixes=("_p", "_c"))
            pc["dif"] = pc["vol_p"] - pc["vol_c"]
            pc_res = {"pares": len(pc), "mediana_put_menos_call": float(pc["dif"].median()),
                      "ic_mediana": stats.bootstrap_ci(pc["dif"].sample(20000, random_state=vc.SEED), np.median,
                                                       n_boot=1000, method="percentile").to_dict(),
                      "mediana_abs": float(pc["dif"].abs().median()),
                      "pct_iguales": float(100 * (pc["dif"].abs() < 1e-4).mean()),
                      "pct_iguales_por_anio": (pc["dif"].abs() < 1e-4).groupby(pc["date"].dt.year).mean().round(3)
                      .to_dict(),
                      "pct_put_mayor": float(100 * (pc["dif"] > 0).mean())}
            b = binned(pc["log_mk"].to_numpy(float), pc["dif"].to_numpy(float), np.linspace(-0.4, 0.4, 33))
            fig, ax = plt.subplots(figsize=(8, 4))
            ax.plot(b[:, 0], b[:, 2], color="#3b6ea5", label="mediana")
            ax.fill_between(b[:, 0], b[:, 1], b[:, 3], alpha=0.2, label="rango intercuartil")
            ax.axhline(0, color="black", lw=0.8)
            ax.set_xlabel("log(K/S)")
            ax.set_ylabel("IV put - IV call (mismo strike)")
            ax.set_title("Asimetria put call a igual strike y vencimiento")
            ax.legend()
            vc.savefig(fig, "sup_put_call")
            print(pc_res)

        with r.step("r2_descriptores"):
            # cuanto de log IV de un contrato explican el nivel de la accion y la forma de la sonrisa
            # mismo dia (descriptor) y con la fecha anterior disponible (lo que podria usar un modelo)
            vh = data.load_vol_history(symbols=vc.sample_symbols(), columns=["date", "act_symbol", "iv_current"])
            vh["date"] = vh["date"].astype("datetime64[ms]")
            c = raw[(raw["bid"] > 0) & (raw["vol"] > 0.01) & (raw["vol"] < 5) & (raw["dte"] >= 3)
                    & raw["spot"].notna()][["act_symbol", "date", "expiration", "strike", "call_put", "vol",
                                            "log_mk", "T", "dte"]].copy()
            c["act_symbol"] = c["act_symbol"].astype(str)
            c["call_put"] = c["call_put"].astype(str)
            dates = c[["act_symbol", "date"]].drop_duplicates().sort_values(["act_symbol", "date"])
            dates["prev"] = dates.groupby("act_symbol")["date"].shift()
            c = c.merge(dates, on=["act_symbol", "date"], how="left")
            c = c.merge(vh, on=["act_symbol", "date"], how="left")
            c = c.merge(vh.rename(columns={"date": "prev", "iv_current": "iv_prev"}), on=["act_symbol", "prev"],
                        how="left")
            c = c.merge(sm[["act_symbol", "date", "expiration", "atm"]], on=["act_symbol", "date", "expiration"],
                        how="left")
            c = c.merge(sm[["act_symbol", "date", "expiration", "atm"]].rename(
                columns={"date": "prev", "atm": "atm_prev"}), on=["act_symbol", "prev", "expiration"], how="left")
            own = c[["act_symbol", "date", "expiration", "strike", "call_put", "vol"]].rename(
                columns={"date": "prev", "vol": "vol_prev"})
            c = c.merge(own, on=["act_symbol", "prev", "expiration", "strike", "call_put"], how="left")
            c = c.dropna(subset=["iv_current", "iv_prev", "atm", "atm_prev", "vol_prev"])
            c = c[(c["atm"] > 0.01) & (c["atm_prev"] > 0.01)]
            c = c.sample(min(N_R2, len(c)), random_state=vc.SEED)
            y = np.log(c["vol"].to_numpy(float))
            sq = np.sqrt(c["T"].to_numpy(float))
            k = c["log_mk"].to_numpy(float)
            iscall = (c["call_put"] == "Call").to_numpy(float)

            def shape(atm):
                z = k / (atm * sq)
                return np.column_stack([z, z ** 2, np.clip(z, -6, 6) ** 3, np.abs(z), z * sq, iscall, iscall * z,
                                        sq])

            la = np.log(c["atm"].to_numpy(float))
            lap = np.log(c["atm_prev"].to_numpy(float))
            designs = {
                "iv_accion_mismo_dia": np.log(c["iv_current"].to_numpy(float))[:, None],
                "atm_venc_mismo_dia": la[:, None],
                "atm_venc_mas_sonrisa_mismo_dia": np.column_stack([la, shape(c["atm"].to_numpy(float))]),
                "iv_accion_fecha_anterior": np.log(c["iv_prev"].to_numpy(float))[:, None],
                "atm_venc_fecha_anterior": lap[:, None],
                "atm_anterior_mas_sonrisa": np.column_stack([lap, shape(c["atm_prev"].to_numpy(float))]),
                "vol_propia_fecha_anterior": np.log(c["vol_prev"].to_numpy(float))[:, None],
                "vol_propia_anterior_mas_sonrisa": np.column_stack([np.log(c["vol_prev"].to_numpy(float)), lap,
                                                                    shape(c["atm_prev"].to_numpy(float))]),
            }
            syms = np.array(sorted(c["act_symbol"].unique()))
            test_syms = set(np.random.default_rng(vc.SEED).choice(syms, size=len(syms) // 4, replace=False))
            te = c["act_symbol"].isin(test_syms).to_numpy()
            r2s = {}
            for name, X in designs.items():
                beta = vc.ols_fit(X[~te], y[~te])
                r2s[name] = {"r2_train": vc.r2(y[~te], vc.ols_predict(beta, X[~te])),
                             "r2_test_acciones_nuevas": vc.r2(y[te], vc.ols_predict(beta, X[te]))}
            # cuanto de la forma (log IV - log ATM) explica la sonrisa parametrica
            yr = y - la
            Xs = shape(c["atm"].to_numpy(float))
            beta = vc.ols_fit(Xs[~te], yr[~te])
            r2s["forma_sobre_atm_mismo_dia"] = {"r2_train": vc.r2(yr[~te], vc.ols_predict(beta, Xs[~te])),
                                                "r2_test_acciones_nuevas": vc.r2(yr[te], vc.ols_predict(beta, Xs[te]))}
            r2t = pd.DataFrame(r2s).T
            vc.save_table(r2t, "sup_r2_descriptores")
            print(r2t.round(4).to_string())
            r.log_data(filas_r2=len(c))

        with r.step("pca"):
            # 25, 50 y 75 delta en los dos plazos, las alas de 10 y 90 tienen poca cobertura
            pca_cd = [0.25, 0.50, 0.75]
            cols = [f"iv_{int(g * 100):02d}_{t}d" for t in TENORS for g in pca_cd]
            P = surf.dropna(subset=cols).copy()
            L = np.log(P[cols].to_numpy(float))
            res = {}
            # a) niveles, b) forma (menos ATM 30d), c) cambios entre fechas consecutivas de cada accion
            shape_m = L - L[:, [1]]
            P = P.sort_values(["act_symbol", "date"])
            Ls = pd.DataFrame(np.log(P[cols].to_numpy(float)), index=P.index, columns=cols)
            dL = Ls.groupby(P["act_symbol"]).diff().dropna()
            variants = {"niveles": L, "forma": np.delete(shape_m, 1, axis=1), "cambios": dL.to_numpy()}
            labels = {"niveles": cols, "forma": [c for i, c in enumerate(cols) if i != 1], "cambios": cols}
            fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
            for ax, (k, M) in zip(axes, variants.items()):
                p = PCA(n_components=4, random_state=vc.SEED).fit(M - M.mean(axis=0))
                res[k] = {"var_explicada": p.explained_variance_ratio_.round(4).tolist(), "n": len(M),
                          "cargas_pc1": dict(zip(labels[k], p.components_[0].round(3))),
                          "cargas_pc2": dict(zip(labels[k], p.components_[1].round(3))),
                          "cargas_pc3": dict(zip(labels[k], p.components_[2].round(3)))}
                for j in range(3):
                    ax.plot(range(len(labels[k])), p.components_[j], marker="o",
                            label=f"PC{j + 1} ({100 * p.explained_variance_ratio_[j]:.0f}%)")
                ax.set_xticks(range(len(labels[k])), [lab.replace("iv_", "") for lab in labels[k]], rotation=60,
                              fontsize=7)
                ax.axhline(0, color="grey", lw=0.8)
                ax.set_title(f"PCA de log IV, {k}")
                ax.set_ylabel("carga")
                ax.legend(fontsize=8)
            fig.suptitle("Cargas de las 3 primeras componentes (delta equivalente 25, 50 y 75, plazos 30 y 45 dias)")
            vc.savefig(fig, "sup_pca")
            for k, v in res.items():
                print(k, v["var_explicada"])
                print("  pc1", v["cargas_pc1"])
                print("  pc2", v["cargas_pc2"])
                print("  pc3", v["cargas_pc3"])

        with r.step("sector_tamano"):
            sec = {}
            try:
                info = data.load_raw_external("info")
            except FileNotFoundError:
                info = None
            if info is not None:
                info = info.assign(tamano=pd.cut(np.log10(info["marketCap"].astype(float)), [0, 9.3, 10, 11, 20],
                                                 labels=["<2B", "2-10B", "10-100B", ">100B"]).astype(str))
                si = s.merge(info[["act_symbol", "sector", "tamano"]], on="act_symbol", how="left")
                for cat in ["sector", "tamano"]:
                    tab = si.groupby(cat)[["atm30", "skew25", "curv25", "term"]].median()
                    tab["acciones"] = si.groupby(cat)["act_symbol"].nunique()
                    vc.save_table(tab, f"sup_por_{cat}")
                    print(tab.round(3).to_string())
                    # una fila por accion (mediana en el tiempo) para no inflar n con fechas
                    per = si.groupby(["act_symbol", cat])[["atm30", "skew25", "term"]].median().reset_index()
                    sec[cat] = {c: stats.kruskal_eps2(*[g[c].dropna().to_numpy() for _, g in per.groupby(cat)
                                                        if g[c].notna().sum() >= 3]).to_dict()
                                for c in ["atm30", "skew25", "term"]}
                    print(cat, {c: (v["effect"], v["p_value"]) for c, v in sec[cat].items()})

        # resumen por accion y fecha para los clusters
        s[["act_symbol", "date", "atm30", "skew25", "curv25", "term"]].to_parquet(vc.CACHE / "surface_summary.parquet")
        r.log_metrics(por_regimen=summ_reg.to_dict(), por_periodo=summ_per.to_dict(), kruskal_regimen=kr,
                      term_vs_vix_term=term_vix.to_dict(), skew_vs_vix=skew_vix.to_dict(), put_call=pc_res,
                      r2=r2s, pca=res, sector_tamano=sec)


if __name__ == "__main__":
    main()
