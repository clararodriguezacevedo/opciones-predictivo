# Diseno del target, candidatos comparados en ruido, colas, ceros y estabilidad entre anios
# Piso de ruido simulando pagos bajo BS con la vol realizada (normal y t de Student) y R2 maximo razonable
# Sondeo de funciones de perdida con HistGradientBoosting (EDA, no es el modelo)
# Muestra 4% de senal_base (semilla 42), universo limpio, DTE 7 a 60, |otm| <= 0.30, mid >= 0.10

import senal_common as sc
from senal_common import np, pd, plt
from scipy import stats as st
from sklearn.ensemble import HistGradientBoostingRegressor

from opciones import pricing, tracking

N_SIM = 200
N_NOISE = 300_000
DF_T = 4


def universe(s: pd.DataFrame) -> pd.DataFrame:
    s = sc.derive(s.assign(evento_corporativo=np.where(s["evento"], "x", "")))
    u = s[s["limpio"] & s["dte"].between(7, 60) & (s["otm"].abs() <= 0.30) & (s["mid"] >= 0.10)]
    return u.reset_index(drop=True)


def candidates(u: pd.DataFrame) -> dict:
    S, mid, pago = (u[c].to_numpy(float) for c in ("spot", "mid", "pago_desc"))
    sq = np.sqrt(u["T"].to_numpy(float))
    with np.errstate(divide="ignore", invalid="ignore"):
        return {
            "pago/S": pago / S,
            "(pago - mid)/S": (pago - mid) / S,
            "(pago - mid)/(S raiz T)": (pago - mid) / (S * sq),
            "pago/mid": pago / mid,
            "log(rv/iv)": np.log(u["rv_hasta_venc"].to_numpy(float) / u["iv_mid"].to_numpy(float)),
        }


def describe(name: str, x: np.ndarray, years: np.ndarray) -> dict:
    ok = np.isfinite(x)
    x, yr = x[ok], years[ok]
    dev2 = (x - x.mean()) ** 2
    top = np.sort(dev2)[::-1][: max(1, len(x) // 100)].sum() / dev2.sum()
    by = pd.DataFrame({"x": x, "a": yr}).groupby("a")["x"].agg(["mean", "std"])
    return {"target": name, "n": len(x), "frac_cero": float(np.mean(x == 0)), "media": float(x.mean()),
            "mediana": float(np.median(x)), "desvio": float(x.std()), "asimetria": float(st.skew(x)),
            "curtosis_exc": float(st.kurtosis(x)), "p01": float(np.quantile(x, 0.01)),
            "p99": float(np.quantile(x, 0.99)), "var_top1pct": float(top),
            "cv_desvio_anual": float(by["std"].std() / by["std"].mean()),
            "rango_media_anual_en_desvios": float((by["mean"].max() - by["mean"].min()) / x.std()),
            "anios_media_positiva": int((by["mean"] > 0).sum()), "anios": int(len(by))}


def noise_floor(u: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    # varianza condicional del target dado el contrato si la vol verdadera fuera la realizada (o la IV)
    v = u.sample(n=min(N_NOISE, len(u)), random_state=sc.SEED).reset_index(drop=True)
    S, K, T, r = (v[c].to_numpy(float) for c in ("spot", "strike", "T", "r"))
    is_call = v["es_call"].to_numpy()
    mid = v["mid"].to_numpy(float)
    y_obs = {k: x for k, x in candidates(v).items()}
    rows = []
    for sig_name in ("rv_hasta_venc", "iv_mid"):
        sig = v[sig_name].to_numpy(float)
        ok = np.isfinite(sig) & (sig > 0)
        for dist in ("normal", f"t{DF_T}"):
            var_p = np.zeros(len(v))
            mean_p = np.zeros(len(v))
            for _ in range(4):
                m = N_SIM // 4
                if dist == "normal":
                    z = rng.standard_normal((len(v), m))
                else:
                    z = rng.standard_t(DF_T, (len(v), m)) / np.sqrt(DF_T / (DF_T - 2))
                # drift tal que E[S_T] = S e^{rT} tambien con colas pesadas (correccion empirica por fila)
                g = np.exp(sig[:, None] * np.sqrt(T)[:, None] * z)
                g = g / g.mean(axis=1, keepdims=True)
                ST = S[:, None] * np.exp(r * T)[:, None] * g
                pay = np.where(is_call[:, None], np.maximum(ST - K[:, None], 0), np.maximum(K[:, None] - ST, 0))
                pay = pay * np.exp(-r * T)[:, None] / S[:, None]
                mean_p += pay.mean(axis=1) / 4
                var_p += pay.var(axis=1) / 4
            e_var = {"pago/S": var_p, "(pago - mid)/S": var_p, "(pago - mid)/(S raiz T)": var_p / T,
                     "pago/mid": var_p / (mid / S) ** 2}
            for tname, ev in e_var.items():
                yo = y_obs[tname]
                okk = ok & np.isfinite(yo)
                rows.append({"vol_supuesta": sig_name, "dist": dist, "target": tname,
                             "var_irreducible": float(np.mean(ev[okk])), "var_total_obs": float(np.var(yo[okk])),
                             "r2_max": float(1 - np.mean(ev[okk]) / np.var(yo[okk]))})
            # log(rv/iv), ruido de estimar la vol con n retornos diarios aunque la vol verdadera se conozca
            n = np.maximum(np.round(v["dte"].to_numpy(float) * 252 / 365), 2).astype(int)
            nmax = int(n.max())
            zz = rng.standard_normal((len(v), nmax)) if dist == "normal" else \
                rng.standard_t(DF_T, (len(v), nmax)) / np.sqrt(DF_T / (DF_T - 2))
            mask = np.arange(nmax)[None, :] < n[:, None]
            rv_hat2 = (np.where(mask, zz, 0) ** 2).sum(axis=1) / n
            # var de log(rv_hat) por fila aproximada por la var entre filas con el mismo n
            lr = 0.5 * np.log(rv_hat2)
            var_lr = pd.Series(lr).groupby(n).transform("var").to_numpy()
            yo = y_obs["log(rv/iv)"]
            okk = ok & np.isfinite(yo) & np.isfinite(var_lr)
            rows.append({"vol_supuesta": sig_name, "dist": dist, "target": "log(rv/iv)",
                         "var_irreducible": float(np.mean(var_lr[okk])), "var_total_obs": float(np.var(yo[okk])),
                         "r2_max": float(1 - np.mean(var_lr[okk]) / np.var(yo[okk]))})
    return pd.DataFrame(rows)


def empirical_r2(u: pd.DataFrame) -> pd.DataFrame:
    y = u["y"].to_numpy(float)
    S, K, T, r = (u[c].to_numpy(float) for c in ("spot", "strike", "T", "r"))
    orc = pricing.bs_price(S, K, T, r, 0.0, u["rv_hasta_venc"].to_numpy(float), u["es_call"].to_numpy()) / S
    preds = {"mercado (medio)": u["p_mid"].to_numpy(float), "BS con HV": u["p_bs_hv"].to_numpy(float),
             "BS con IV anterior": u["p_bs_iv_prev"].to_numpy(float),
             "oraculo BS con vol realizada (mira el futuro)": orc}
    rows = []
    ok_all = np.isfinite(y) & np.logical_and.reduce([np.isfinite(p) for p in preds.values()])
    res = y - u["p_mid"].to_numpy(float)
    for name, p in preds.items():
        sst = np.var(y[ok_all])
        rows.append({"predictor": name, "r2_pago_S": float(1 - np.mean((y[ok_all] - p[ok_all]) ** 2) / sst),
                     "r2_residuo_mercado": float(1 - np.mean((res[ok_all] - (p[ok_all] - u["p_mid"].to_numpy(float)[ok_all])) ** 2)
                                                 / np.var(res[ok_all])),
                     "n": int(ok_all.sum())})
    return pd.DataFrame(rows)


def loss_probe(u: pd.DataFrame) -> pd.DataFrame:
    # misma informacion ex ante, distintas perdidas, train hasta 2023, test desde 2025
    f = pd.DataFrame({
        "otm": u["otm"], "log_m": u["log_moneyness"], "raiz_T": np.sqrt(u["T"]), "es_call": u["es_call"].astype(float),
        "log_hv": np.log(u["hv"]), "log_iv_prev": np.log(u["iv_prev"]),
        "z_prev": u["log_moneyness"] / (u["iv_prev"] * np.sqrt(u["T"])),
    }).astype("float32")
    y = u["y"].to_numpy(float)
    yr = u["anio"].to_numpy()
    tr, te = (yr <= 2023) & np.isfinite(y), (yr >= 2025) & np.isfinite(y)
    if te.sum() == 0:
        te = (yr == yr.max()) & np.isfinite(y)
        tr = (yr < yr.max()) & np.isfinite(y)
    rng = np.random.default_rng(sc.SEED)
    tr_idx = np.flatnonzero(tr)
    tr_idx = rng.choice(tr_idx, size=min(800_000, len(tr_idx)), replace=False)
    rows = []
    ref = u["p_bs_hv"].to_numpy(float)[te]
    mkt = u["p_mid"].to_numpy(float)[te]
    yte = y[te]
    okr = np.isfinite(ref) & np.isfinite(mkt)
    mse_ref = np.mean((yte[okr] - ref[okr]) ** 2)
    mse_mkt = np.mean((yte[okr] - mkt[okr]) ** 2)
    for loss in ("squared_error", "poisson", "absolute_error"):
        m = HistGradientBoostingRegressor(loss=loss, max_iter=300, learning_rate=0.08, max_leaf_nodes=63,
                                          min_samples_leaf=200, random_state=sc.SEED)
        m.fit(f.iloc[tr_idx], y[tr_idx])
        p = m.predict(f[te])
        mse = np.mean((yte[okr] - p[okr]) ** 2)
        rows.append({"perdida": loss, "ecm_x1e4": mse * 1e4, "skill_vs_bs_hv": 1 - mse / mse_ref,
                     "skill_vs_mercado": 1 - mse / mse_mkt, "sesgo_suma_pred_sobre_pago": p[okr].sum() / yte[okr].sum(),
                     "mae_pct_spot": float(np.mean(np.abs(yte[okr] - p[okr])) * 100)})
    rows.append({"perdida": "referencia BS con HV", "ecm_x1e4": mse_ref * 1e4, "skill_vs_bs_hv": 0.0,
                 "skill_vs_mercado": 1 - mse_ref / mse_mkt, "sesgo_suma_pred_sobre_pago": ref[okr].sum() / yte[okr].sum(),
                 "mae_pct_spot": float(np.mean(np.abs(yte[okr] - ref[okr])) * 100)})
    rows.append({"perdida": "referencia mercado", "ecm_x1e4": mse_mkt * 1e4, "skill_vs_bs_hv": 1 - mse_mkt / mse_ref,
                 "skill_vs_mercado": 0.0, "sesgo_suma_pred_sobre_pago": mkt[okr].sum() / yte[okr].sum(),
                 "mae_pct_spot": float(np.mean(np.abs(yte[okr] - mkt[okr])) * 100)})
    out = pd.DataFrame(rows)
    out["n_train"], out["n_test"] = len(tr_idx), int(okr.sum())
    return out


def main():
    params = {"muestra": "4% de filas con vencimiento cumplido, semilla 42", "n_sim": N_SIM, "n_ruido": N_NOISE,
              "t_df": DF_T, "universo": "limpio, DTE 7 a 60, |otm| <= 0.30, mid >= 0.10"}
    with tracking.run("eda_senal_target", params=params) as r:
        with r.step("cargar"):
            u = universe(sc.load_cache("muestra"))
            r.log_data(filas_universo_muestra=len(u))
        with r.step("candidatos"):
            cand = candidates(u)
            desc = pd.DataFrame([describe(k, v, u["anio"].to_numpy()) for k, v in cand.items()])
            sc.save_table(desc, "tgt_candidatos")
            print(desc.T.to_string())
            # contribucion de cada tramo a la varianza total de pago/S y fraccion de ceros
            y = cand["pago/S"]
            dev2 = (y - np.nanmean(y)) ** 2
            con = pd.DataFrame({"mny": u["mny_bin"].astype(str), "d": dev2, "cero": y == 0, "y": y}).groupby("mny").agg(
                filas=("d", "size"), var_share=("d", "sum"), frac_cero=("cero", "mean"), mediana=("y", "median"),
                media=("y", "mean"))
            con["var_share"] /= con["var_share"].sum()
            con["filas"] /= con["filas"].sum()
            con = con.reindex(sc.MNY_LABELS).dropna(how="all").reset_index()
            sc.save_table(con, "tgt_contribucion_tramos")
            print(con.to_string())
        with r.step("piso_ruido"):
            nf = noise_floor(u, np.random.default_rng(sc.SEED))
            sc.save_table(nf, "tgt_piso_ruido")
            emp = empirical_r2(u)
            sc.save_table(emp, "tgt_r2_empirico")
            print(nf.to_string())
            print(emp.to_string())
        with r.step("perdidas"):
            lp = loss_probe(u)
            sc.save_table(lp, "tgt_perdidas")
            print(lp.to_string())
        with r.step("figuras"):
            fig, axes = plt.subplots(1, 5, figsize=(20, 4))
            for ax, (k, v) in zip(axes, cand.items()):
                x = v[np.isfinite(v)]
                lo, hi = np.quantile(x, [0.001, 0.999])
                ax.hist(np.clip(x, lo, hi), bins=120, color="#4c72b0", log=True)
                ax.set_title(k)
                ax.set_xlabel("valor (recortado a p0.1 y p99.9)")
                ax.set_ylabel("filas (escala log)")
            fig.suptitle("Candidatos a target, distribucion en la muestra del universo propuesto")
            f1 = sc.savefig(fig, "tgt_distribuciones")
            fig, ax = plt.subplots(figsize=(9, 4.5))
            pv = nf[nf["vol_supuesta"] == "rv_hasta_venc"].pivot(index="target", columns="dist", values="r2_max")
            pv.plot.barh(ax=ax)
            ax.set_xlabel("R2 maximo alcanzable (1 - var irreducible / var total)")
            ax.set_title("Piso de ruido, pagos simulados con la vol realizada como vol verdadera")
            f2 = sc.savefig(fig, "tgt_piso_ruido")
        r.log_metrics(r2_max=nf.to_dict("records"), r2_empirico=emp.to_dict("records"),
                      perdidas=lp.to_dict("records"))
        r.log_data(figuras=[f1, f2])


if __name__ == "__main__":
    main()
