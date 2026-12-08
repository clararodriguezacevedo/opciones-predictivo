# Senales candidatas contra el residuo del mercado (pago - medio) y el de BS con HV (pago - bs_hv), ambos sobre spot
# Spearman con IC por bloques de vencimiento, estabilidad del signo entre anios, informacion mutua, curvas por deciles
# Benchmark contra sombras (permutadas, desplazadas en el tiempo, ruido gaussiano por fila y por fecha)
# Sondeo con HistGradientBoosting y permutation importance en una muestra, es EDA y no el modelo
# Muestra 4% de senal_base (semilla 42), universo limpio, DTE 7 a 60, |otm| <= 0.30, mid >= 0.10

import senal_common as sc
from senal_common import np, pd, plt
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.feature_selection import mutual_info_regression
from sklearn.inspection import permutation_importance

from opciones import tracking

N_BOOT = 500
N_MI = 60_000
N_TRAIN = 700_000
N_PI = 150_000
RESIDUALS = {"res_mercado": ("y", "p_mid"), "res_bs_hv": ("y", "p_bs_hv")}
EX_ANTE = ["otm", "raiz_T", "es_call", "z_prev", "log_iv_hv_prev", "iv_vs_atm_prev", "dias_desde_cot",
           "log_atm_prev", "log_atm_hv_prev", "skew_prev", "curv_prev", "pend_plazo_prev", "cambio_atm_prev",
           "atm_vs_media60", "spread_atm_prev", "frac_bid_cero_prev", "log_n_contratos_prev", "dias_desde_fecha_ant",
           "log_hv", "log_vix", "pend_vix", "log_dolar_vol", "frec_saltos", "ret_20", "dias_desde_reporte",
           "reporte_esperado", "sector_cod"]
MISMO_DIA = ["log_iv_hv_hoy", "spread_rel", "log_prima"]


def surface_features() -> pd.DataFrame:
    s = sc.load_cache("superficie").sort_values(["act_symbol", "date"]).reset_index(drop=True)
    g = s.groupby("act_symbol", sort=False)
    out = s[["act_symbol", "date"]].copy()
    for c in ("atm_iv", "skew", "curv", "pend_plazo", "spread_atm", "frac_bid_cero", "n_contratos", "hv"):
        out[f"{c}_prev"] = g[c].shift(1).to_numpy()
    out["atm_iv_prev2"] = g["atm_iv"].shift(2).to_numpy()
    out["fecha_ant"] = g["date"].shift(1).to_numpy()
    ma = s.set_index("date").groupby("act_symbol")["atm_iv"].rolling("60D", min_periods=5).mean()
    out["atm_ma60"] = ma.groupby(level=0).shift(1).to_numpy()
    return out


def build_features(samp: pd.DataFrame) -> pd.DataFrame:
    u = sc.derive(samp.assign(evento_corporativo=np.where(samp["evento"], "x", "")))
    u = u[u["limpio"] & u["dte"].between(7, 60) & (u["otm"].abs() <= 0.30) & (u["mid"] >= 0.10)].reset_index(drop=True)
    u = u.merge(surface_features(), on=["act_symbol", "date"], how="left")
    hist = sc.stock_history()
    m = sc.asof(u[["act_symbol", "date"]], hist, by="act_symbol", cols=["log_dolar_vol", "frec_saltos", "ret_20"],
                tol_days=10)
    for c in ("log_dolar_vol", "frec_saltos", "ret_20"):
        u[c] = m[c].to_numpy()
    v = sc.asof(u[["date"]], sc.vix_table(), cols=["log_vix", "pend_vix"])
    u["log_vix"], u["pend_vix"] = v["log_vix"].to_numpy(), v["pend_vix"].to_numpy()
    sq = np.sqrt(u["T"].to_numpy(float))
    f = pd.DataFrame(index=u.index)
    f["otm"] = u["otm"]
    f["raiz_T"] = sq
    f["es_call"] = u["es_call"].astype(float)
    f["z_prev"] = u["log_moneyness"] / (u["atm_iv_prev"] * sq)
    f["log_iv_hv_prev"] = np.log(u["iv_prev"] / u["hv"])
    f["iv_vs_atm_prev"] = np.log(u["iv_prev"] / u["atm_iv_prev"])
    f["dias_desde_cot"] = (u["date"] - u["date_prev"]).dt.days
    f["log_atm_prev"] = np.log(u["atm_iv_prev"])
    f["log_atm_hv_prev"] = np.log(u["atm_iv_prev"] / u["hv_prev"])
    f["skew_prev"] = u["skew_prev"]
    f["curv_prev"] = u["curv_prev"]
    f["pend_plazo_prev"] = u["pend_plazo_prev"]
    f["cambio_atm_prev"] = np.log(u["atm_iv_prev"] / u["atm_iv_prev2"])
    f["atm_vs_media60"] = np.log(u["atm_iv_prev"] / u["atm_ma60"])
    f["spread_atm_prev"] = u["spread_atm_prev"]
    f["frac_bid_cero_prev"] = u["frac_bid_cero_prev"]
    f["log_n_contratos_prev"] = np.log(u["n_contratos_prev"])
    f["dias_desde_fecha_ant"] = (u["date"] - u["fecha_ant"]).dt.days
    f["log_hv"] = np.log(u["hv"])
    for c in ("log_vix", "pend_vix", "log_dolar_vol", "frec_saltos", "ret_20", "dias_desde_reporte"):
        f[c] = u[c]
    f["reporte_esperado"] = u["reporte_esperado"].astype(float)
    f["sector_cod"] = u["sector"].astype("category").cat.codes.astype(float)
    f["log_iv_hv_hoy"] = np.log(u["iv_mid"] / u["hv"])
    f["spread_rel"] = u["spread_rel"]
    f["log_prima"] = np.log(u["mid"] / u["spot"])
    f = f.replace([np.inf, -np.inf], np.nan).astype("float32")
    for name, (a, b) in RESIDUALS.items():
        f[name] = (u[a] - u[b]).astype("float32")
    f["expiration"] = u["expiration"].to_numpy()
    f["date"] = u["date"].to_numpy()
    f["anio"] = u["anio"].to_numpy()
    f["sector"] = u["sector"].astype(str).to_numpy()
    return f


def add_shadows(f: pd.DataFrame, feats: list[str], rng) -> list[str]:
    sh = []
    order = np.argsort(f["date"].to_numpy(), kind="stable")
    n = len(f)
    for c in feats:
        f[f"perm_{c}"] = rng.permutation(f[c].to_numpy())
        x = f[c].to_numpy()[order]
        rolled = np.empty(n, dtype=x.dtype)
        rolled[order] = np.roll(x, n // 2)
        f[f"despl_{c}"] = rolled
        sh += [f"perm_{c}", f"despl_{c}"]
    for i in range(3):
        f[f"ruido_{i}"] = rng.standard_normal(n).astype("float32")
        d = pd.Series(f["date"].unique())
        mp = dict(zip(d, rng.standard_normal(len(d))))
        f[f"ruido_fecha_{i}"] = f["date"].map(mp).astype("float32")
        sh += [f"ruido_{i}", f"ruido_fecha_{i}"]
    return sh


def spearman_block(f: pd.DataFrame, cols: list[str], res: str, W: np.ndarray, blocks: np.ndarray, nb: int) -> pd.DataFrame:
    rows = []
    ry_all = f[res].rank().to_numpy()
    for c in cols:
        x = f[c].to_numpy(float)
        ok = np.isfinite(x) & np.isfinite(ry_all)
        if ok.sum() < 1000:
            continue
        rx = pd.Series(x[ok]).rank().to_numpy()
        ry = pd.Series(ry_all[ok]).rank().to_numpy()
        b = blocks[ok]
        sums = np.vstack([np.bincount(b, weights=w, minlength=nb) for w in
                          (np.ones_like(rx), rx, ry, rx * rx, ry * ry, rx * ry)])
        def corr(S):  # noqa: E306
            n, sx, sy, sxx, syy, sxy = S
            return (sxy - sx * sy / n) / np.sqrt((sxx - sx ** 2 / n) * (syy - sy ** 2 / n))
        point = float(corr(sums.sum(axis=1)))
        boots = corr((W @ sums.T).T)
        lo, hi = np.nanquantile(boots, [0.025, 0.975])
        rows.append({"senal": c, "residuo": res, "rho": point, "lo": float(lo), "hi": float(hi), "n": int(ok.sum())})
    return pd.DataFrame(rows)


def yearly(f: pd.DataFrame, cols: list[str], res: str) -> pd.DataFrame:
    rows = []
    for c in cols:
        for a, sub in f.groupby("anio"):
            ok = sub[[c, res]].dropna()
            if len(ok) < 500:
                continue
            rows.append({"senal": c, "residuo": res, "anio": a, "rho": ok[c].rank().corr(ok[res].rank())})
    return pd.DataFrame(rows)


def decile_curves(f: pd.DataFrame, cols: list[str], res: str) -> pd.DataFrame:
    rows = []
    for c in cols:
        d = f[[c, res, "expiration"]].dropna()
        try:
            q = pd.qcut(d[c], 10, labels=False, duplicates="drop")
        except ValueError:
            continue
        d = d.assign(q=q, n=1.0)
        for qq, sub in d.groupby("q"):
            bs = sub.groupby("expiration")[[res, "n"]].sum()
            p, lo, hi = sc.boot_stat(bs, lambda t: t[res] / t["n"], 300)
            rows.append({"senal": c, "residuo": res, "decil": int(qq) + 1, "x_mediana": float(sub[c].median()),
                         "media": p * 100, "lo": lo * 100, "hi": hi * 100})
    return pd.DataFrame(rows)


def probe(f: pd.DataFrame, feats: list[str], shadows: list[str], res: str, rng) -> tuple[pd.DataFrame, dict]:
    X = f[feats + shadows]
    y = f[res].to_numpy(float)
    yr = f["anio"].to_numpy()
    tr = np.flatnonzero((yr <= 2023) & np.isfinite(y))
    te = np.flatnonzero((yr >= 2025) & np.isfinite(y))
    if len(te) == 0:
        tr = np.flatnonzero((yr < yr.max()) & np.isfinite(y))
        te = np.flatnonzero((yr == yr.max()) & np.isfinite(y))
    tr = rng.choice(tr, size=min(N_TRAIN, len(tr)), replace=False)
    # columnas sin variacion en train rompen el binning
    X = X[[c for c in X.columns if X[c].iloc[tr].nunique() > 1]]
    te_pi = rng.choice(te, size=min(N_PI, len(te)), replace=False)
    cat = [i for i, c in enumerate(X.columns) if c == "sector_cod"]
    m = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=500,
                                      l2_regularization=1.0, categorical_features=cat or None, random_state=sc.SEED)
    m.fit(X.iloc[tr], y[tr])
    p = m.predict(X.iloc[te])
    r2 = 1 - np.mean((y[te] - p) ** 2) / np.var(y[te])
    r2_0 = 1 - np.mean(y[te] ** 2) / np.var(y[te])
    pi = permutation_importance(m, X.iloc[te_pi], y[te_pi], scoring="neg_mean_squared_error", n_repeats=3,
                                random_state=sc.SEED, n_jobs=1)
    imp = pd.DataFrame({"senal": X.columns, "importancia": pi.importances_mean, "sd": pi.importances_std,
                        "residuo": res})
    mse0 = np.mean((y[te_pi] - m.predict(X.iloc[te_pi])) ** 2)
    imp["importancia_rel"] = imp["importancia"] / mse0
    return imp, {"r2_test": float(r2), "r2_predecir_cero": float(r2_0), "n_train": len(tr), "n_test": len(te)}


def main():
    params = {"muestra": "4% de filas con vencimiento cumplido, semilla 42", "n_boot": N_BOOT, "bloque": "vencimiento",
              "n_mi": N_MI, "n_train_sondeo": N_TRAIN, "n_permutation": N_PI,
              "sondeo": "HGB, train anios <= 2023, test >= 2025, sombras permutadas, desplazadas y ruido"}
    rng = np.random.default_rng(sc.SEED)
    with tracking.run("eda_senal_senales", params=params, features=EX_ANTE + MISMO_DIA) as r:
        with r.step("features"):
            f = build_features(sc.load_cache("muestra"))
            feats = EX_ANTE + MISMO_DIA
            shadows = add_shadows(f, feats, rng)
            cov = f[feats].notna().mean().round(3).to_dict()
            r.log_data(filas=len(f), cobertura=cov)
            print(len(f), cov)
        blocks, uniq = pd.factorize(f["expiration"])
        nb = len(uniq)
        W = sc.boot_weights(nb, N_BOOT)
        sp, yy, mi_rows, curves = [], [], [], []
        with r.step("spearman"):
            for res in RESIDUALS:
                sp.append(spearman_block(f, feats + shadows, res, W, blocks, nb))
                yy.append(yearly(f, feats, res))
            sp = pd.concat(sp, ignore_index=True)
            yy = pd.concat(yy, ignore_index=True)
        with r.step("info_mutua"):
            sub = f.sample(n=min(N_MI, len(f)), random_state=sc.SEED)
            mi_cols = feats + [c for c in shadows if c.startswith(("perm_log_iv", "ruido"))]
            for res in RESIDUALS:
                sr = sub[np.isfinite(sub[res])]
                X = sr[mi_cols].fillna(sr[mi_cols].median())
                mi = mutual_info_regression(X.to_numpy(), sr[res].to_numpy(), n_neighbors=5, random_state=sc.SEED)
                mi_rows += [{"senal": c, "residuo": res, "mi": float(v)} for c, v in zip(mi_cols, mi)]
            mi = pd.DataFrame(mi_rows)
        with r.step("resumen"):
            summ = []
            for res in RESIDUALS:
                s = sp[sp["residuo"] == res].set_index("senal")
                sh = s.loc[[c for c in s.index if c in shadows]]
                umbral = float(sh[["lo", "hi"]].abs().max(axis=1).max())
                umbral_rho = float(sh["rho"].abs().max())
                y_ = yy[yy["residuo"] == res]
                for c in feats:
                    if c not in s.index:
                        continue
                    yrs = y_[y_["senal"] == c]
                    sign = np.sign(s.loc[c, "rho"])
                    m_ = mi[(mi["residuo"] == res) & (mi["senal"] == c)]["mi"]
                    summ.append({"senal": c, "residuo": res, "rho": s.loc[c, "rho"], "lo": s.loc[c, "lo"],
                                 "hi": s.loc[c, "hi"], "supera_sombras": bool(min(abs(s.loc[c, "lo"]), abs(s.loc[c, "hi"]))
                                                                            > umbral_rho and s.loc[c, "lo"] * s.loc[c, "hi"] > 0),
                                 "anios_mismo_signo": int((np.sign(yrs["rho"]) == sign).sum()), "anios": len(yrs),
                                 "rho_anual_min": float(yrs["rho"].min()) if len(yrs) else np.nan,
                                 "rho_anual_max": float(yrs["rho"].max()) if len(yrs) else np.nan,
                                 "mi": float(m_.iloc[0]) if len(m_) else np.nan,
                                 "mismo_dia": c in MISMO_DIA, "umbral_sombra": umbral_rho, "umbral_ic_sombra": umbral})
            summ = pd.DataFrame(summ)
            mi_sh = mi[mi["senal"].str.startswith(("perm_", "ruido"))].groupby("residuo")["mi"].max()
            summ["supera_mi_sombra"] = summ["mi"] > summ["residuo"].map(mi_sh)
            summ["abs_rho"] = summ["rho"].abs()
            summ = summ.sort_values(["residuo", "abs_rho"], ascending=[True, False])
            sc.save_table(summ, "sen_spearman_resumen")
            sc.save_table(sp, "sen_spearman_todas")
            sc.save_table(yy, "sen_spearman_anual")
            sc.save_table(mi, "sen_info_mutua")
            print(summ.to_string())
        with r.step("curvas"):
            top = {res: summ[(summ["residuo"] == res) & ~summ["senal"].isin(["sector_cod"])].head(8)["senal"].tolist()
                   for res in RESIDUALS}
            for res, cols in top.items():
                curves.append(decile_curves(f, cols, res))
            curves = pd.concat(curves, ignore_index=True)
            sc.save_table(curves, "sen_curvas_deciles")
        with r.step("sondeo_hgb"):
            imps, probes = [], {}
            sh_probe = [c for c in shadows if c.startswith(("perm_", "ruido"))]
            for res in RESIDUALS:
                for nombre, fs in (("ex_ante", EX_ANTE), ("con_mismo_dia", EX_ANTE + MISMO_DIA),
                                   ("ex_ante_sin_vix", [c for c in EX_ANTE if c not in ("log_vix", "pend_vix")])):
                    shp = [c for c in sh_probe if c.startswith("ruido") or c.replace("perm_", "") in fs]
                    imp, info = probe(f, fs, shp, res, rng)
                    imp["conjunto"] = nombre
                    imps.append(imp)
                    probes[f"{res}_{nombre}"] = info
                    print(res, nombre, info)
            imps = pd.concat(imps, ignore_index=True)
            sc.save_table(imps, "sen_importancia_hgb")
            r.log_metrics(sondeo=probes)
        with r.step("figuras"):
            figs = []
            for res in RESIDUALS:
                s = summ[summ["residuo"] == res].sort_values("rho")
                fig, ax = plt.subplots(figsize=(9, 9))
                col = np.where(s["supera_sombras"], np.where(s["mismo_dia"], "#ff7f0e", "#1f77b4"), "#bbbbbb")
                ax.barh(s["senal"], s["rho"], xerr=[s["rho"] - s["lo"], s["hi"] - s["rho"]], color=col, capsize=2)
                um = s["umbral_sombra"].iloc[0]
                ax.axvspan(-um, um, color="red", alpha=0.12, label=f"rango de las sombras (|rho| <= {um:.3f})")
                ax.set_xlabel("Spearman con IC 95% por bloques de vencimiento")
                ax.set_title(f"Senales contra {res} (azul ex ante, naranja del mismo dia, gris no supera sombras)")
                ax.legend(loc="lower right", fontsize=8)
                figs.append(sc.savefig(fig, f"sen_spearman_{res}"))
            fig, axes = plt.subplots(2, 1, figsize=(12, 9))
            for ax, res in zip(axes, RESIDUALS):
                pv = yy[yy["residuo"] == res].pivot(index="senal", columns="anio", values="rho")
                order = summ[summ["residuo"] == res]["senal"].tolist()
                pv = pv.reindex([o for o in order if o in pv.index][:20])
                v = np.nanmax(np.abs(pv.to_numpy()))
                im = ax.imshow(pv.to_numpy(), cmap="RdBu_r", vmin=-v, vmax=v, aspect="auto")
                ax.set_yticks(range(len(pv)))
                ax.set_yticklabels(pv.index, fontsize=8)
                ax.set_xticks(range(pv.shape[1]))
                ax.set_xticklabels(pv.columns)
                ax.set_title(f"Spearman por anio contra {res} (20 senales mas fuertes)")
                ax.grid(False)
                fig.colorbar(im, ax=ax)
            figs.append(sc.savefig(fig, "sen_estabilidad_anual"))
            for res in RESIDUALS:
                c = curves[curves["residuo"] == res]
                cols = c["senal"].unique()
                fig, axes = plt.subplots(2, 4, figsize=(17, 7.5))
                for ax, s in zip(axes.ravel(), cols):
                    d = c[c["senal"] == s]
                    ax.errorbar(d["decil"], d["media"], yerr=[d["media"] - d["lo"], d["hi"] - d["media"]], fmt="o-",
                                capsize=2)
                    ax.axhline(0, color="k", lw=0.8)
                    ax.set_title(s, fontsize=9)
                    ax.set_xlabel("decil de la senal")
                    ax.set_ylabel(f"{res} medio (% del spot)", fontsize=8)
                fig.suptitle(f"{res} por deciles de las senales mas fuertes (IC 95% por bloques)")
                figs.append(sc.savefig(fig, f"sen_curvas_{res}"))
            fig, axes = plt.subplots(1, 2, figsize=(15, 9))
            for ax, res in zip(axes, RESIDUALS):
                d = imps[(imps["residuo"] == res) & (imps["conjunto"] == "con_mismo_dia")]
                d = d.sort_values("importancia_rel", ascending=False).head(30).iloc[::-1]
                col = np.where(d["senal"].str.startswith(("perm_", "ruido")), "#bbbbbb",
                               np.where(d["senal"].isin(MISMO_DIA), "#ff7f0e", "#1f77b4"))
                ax.barh(d["senal"], d["importancia_rel"] * 100, xerr=d["sd"] / (d["importancia"] /
                        d["importancia_rel"]).replace(0, np.nan) * 100, color=col)
                ax.set_xlabel("aumento del ECM al permutar (% del ECM)")
                ax.set_title(f"Sondeo HGB, {res} (gris sombras)")
            figs.append(sc.savefig(fig, "sen_importancia_hgb"))
        r.log_data(figuras=figs)
        r.log_metrics(ranking={res: summ[(summ["residuo"] == res) & summ["supera_sombras"]][
            ["senal", "rho", "anios_mismo_signo"]].to_dict("records") for res in RESIDUALS})


if __name__ == "__main__":
    main()
