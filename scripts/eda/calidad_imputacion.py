# Experimentos de imputacion, se enmascaran valores conocidos con el mismo patron que los faltantes reales
# y se compara el error de cada metodo, siempre con informacion del pasado o del mismo dia, nunca del futuro

import calidad_common as cc
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.special import ndtri
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import IterativeImputer, KNNImputer

from opciones import data, pricing, stats, tracking

FEATS_VH = ["hv_current", "hv_week_ago", "hv_year_high", "hv_year_low", "iv_current", "iv_week_ago",
            "iv_year_high", "iv_year_low"]


def score(truth, preds: dict, label: str) -> pd.DataFrame:
    rows = []
    for k, p in preds.items():
        p = np.asarray(p, dtype=float)
        ok = np.isfinite(p) & np.isfinite(truth)
        e = np.abs(p[ok] - truth[ok])
        ci = stats.bootstrap_ci(e, np.mean, n_boot=1000, method="percentile") if ok.sum() > 2 else None
        rows.append({"variable": label, "metodo": k, "cobertura_pct": 100 * ok.mean(), "mae": e.mean() if len(e) else np.nan,
                     "mae_low": ci.low if ci else np.nan, "mae_high": ci.high if ci else np.nan,
                     "mediana_ae": np.median(e) if len(e) else np.nan,
                     "mape_mediano": np.median(e / np.abs(truth[ok])) if len(e) else np.nan})
    return pd.DataFrame(rows)


def paired_vs_best(truth, preds: dict, tab: pd.DataFrame) -> dict:
    # comparacion pareada de errores absolutos contra el mejor metodo, en las filas donde ambos dan valor
    best = tab.sort_values("mae").iloc[0]["metodo"]
    out = {"mejor": best}
    pb = np.asarray(preds[best], float)
    rng = np.random.default_rng(cc.SEED)
    for k, v in preds.items():
        v = np.asarray(v, float)
        if k == best:
            continue
        idx = np.flatnonzero(np.isfinite(truth) & np.isfinite(pb) & np.isfinite(v))
        if len(idx) < 30:
            continue
        idx = rng.choice(idx, min(len(idx), 5000), replace=False)
        pc = stats.paired_compare(np.abs(pb[idx] - truth[idx]), np.abs(v[idx] - truth[idx]), n_boot=1000, n_perm=5000)
        out[k] = {"dif_mae": pc.mean_diff.to_dict(), "p_wilcoxon": pc.wilcoxon.p_value,
                  "rank_biserial": pc.wilcoxon.effect, "n": pc.n}
    return out


def past_lag(v: pd.DataFrame, col: str, lag: int, tol: int = 5) -> np.ndarray:
    # valor de col de la misma accion hace lag dias (la fecha disponible mas cercana hacia atras)
    q = v[["date", "act_symbol"]].copy()
    q["k"] = np.arange(len(q))
    q["d"] = (q["date"] - pd.Timedelta(days=lag)).astype("datetime64[ns]")
    src = v.loc[v[col].notna(), ["date", "act_symbol", col]].rename(columns={"date": "d"})
    src = src.assign(d=src["d"].astype("datetime64[ns]")).sort_values("d")
    m = pd.merge_asof(q.sort_values("d"), src, on="d", by="act_symbol", direction="backward",
                      tolerance=pd.Timedelta(days=tol))
    return m.sort_values("k")[col].to_numpy()


def locf(v: pd.DataFrame, col: str, masked: np.ndarray) -> np.ndarray:
    # ultimo valor observado anterior de la misma accion, sin mirar la fila
    x = v[col].where(~masked)
    sh = x.groupby(v["act_symbol"]).shift(1)
    return sh.groupby(v["act_symbol"]).ffill().to_numpy()


def exp_month_ago(v: pd.DataFrame, col: str, src: str, r) -> tuple[pd.DataFrame, dict]:
    # el faltante real es estructural, todo despues de una fecha, se simula enmascarando 2022 entero
    train = v[(v["date"] >= "2019-06-01") & (v["date"] < "2022-01-01")]
    test_mask = (v["date"] >= "2022-01-01") & (v["date"] < "2023-01-01") & v[col].notna()
    truth = v.loc[test_mask, col].to_numpy()
    lag30 = past_lag(v, src, 30)[test_mask.to_numpy()]
    lag28 = past_lag(v, src, 28)[test_mask.to_numpy()]
    med_sym = train.groupby("act_symbol")[col].median()
    last_known = train.sort_values("date").groupby("act_symbol")[col].last()
    te = v.loc[test_mask]
    feats = [c for c in FEATS_VH if c != col]
    knn_cols = ["hv_current", "hv_week_ago", "iv_current", "iv_week_ago"]
    tr_s = train.sample(30_000, random_state=cc.SEED)
    mu, sd = tr_s[feats + [col]].mean(), tr_s[feats + [col]].std()
    it = IterativeImputer(max_iter=10, random_state=cc.SEED).fit(((tr_s[feats + [col]] - mu) / sd).to_numpy())
    Z = ((te[feats + [col]] - mu) / sd).to_numpy().copy()
    Z[:, -1] = np.nan
    p_it = it.transform(Z)[:, -1] * sd[col] + mu[col]
    kc = knn_cols + [col]
    mu_k, sd_k = tr_s[kc].mean(), tr_s[kc].std()
    knn = KNNImputer(n_neighbors=15).fit(((tr_s[kc] - mu_k) / sd_k).to_numpy())
    rng = np.random.default_rng(cc.SEED)
    sub = rng.choice(len(te), min(len(te), 40_000), replace=False)
    Zk = ((te[kc] - mu_k) / sd_k).to_numpy()[sub].copy()
    Zk[:, -1] = np.nan
    p_knn = np.full(len(te), np.nan)
    p_knn[sub] = knn.transform(Zk)[:, -1] * sd_k[col] + mu_k[col]
    preds = {"mediana_global": np.full(len(te), train[col].median()),
             "mediana_por_accion": te["act_symbol"].map(med_sym).to_numpy(),
             "ultimo_conocido_locf": te["act_symbol"].map(last_known).to_numpy(),
             f"{src}_hace_30d": lag30, f"{src}_hace_28d": lag28,
             f"{src}_mismo_dia": te[src].to_numpy(),
             "knn_15": p_knn, "iterative_imputer": p_it}
    tab = score(truth, preds, col)
    return tab, paired_vs_best(truth, preds, tab)


def exp_iv_current(v: pd.DataFrame, chain_iv: pd.DataFrame, r) -> tuple[pd.DataFrame, dict]:
    # mascara con el patron real desplazado en el tiempo dentro de cada accion, conserva rachas y tasa
    v = v.sort_values(["act_symbol", "date"]).reset_index(drop=True)
    rng = np.random.default_rng(cc.SEED)
    real = v[["iv_current", "iv_week_ago"]].isna().to_numpy()
    shifted = np.zeros_like(real)
    for _, idx in v.groupby("act_symbol").indices.items():
        k = rng.integers(1, len(idx)) if len(idx) > 1 else 0
        shifted[idx] = np.roll(real[idx], k, axis=0)
    mask = shifted[:, 0] & ~real[:, 0]
    vm = v.copy()
    vm.loc[mask, "iv_current"] = np.nan
    vm.loc[shifted[:, 1] & ~real[:, 1], "iv_week_ago"] = np.nan
    truth = v.loc[mask, "iv_current"].to_numpy()
    te = vm.loc[mask]
    roll = vm.groupby("act_symbol")["iv_current"].transform(lambda s: s.shift(1).rolling(60, min_periods=5).median())
    pre = vm[vm["date"] < "2023-01-01"]
    feats = ["hv_current", "hv_week_ago", "iv_week_ago", "iv_year_high", "iv_year_low", "iv_current"]
    tr_s = vm[~mask].sample(40_000, random_state=cc.SEED)
    mu, sd = tr_s[feats].mean(), tr_s[feats].std()
    it = IterativeImputer(max_iter=10, random_state=cc.SEED).fit(((tr_s[feats] - mu) / sd).to_numpy())
    p_it = it.transform(((te[feats] - mu) / sd).to_numpy())[:, -1] * sd["iv_current"] + mu["iv_current"]
    knn = KNNImputer(n_neighbors=15).fit(((tr_s[feats] - mu) / sd).to_numpy())
    p_knn = knn.transform(((te[feats] - mu) / sd).to_numpy())[:, -1] * sd["iv_current"] + mu["iv_current"]
    ci = te[["date", "act_symbol"]].merge(chain_iv, on=["date", "act_symbol"], how="left")["iv_cadena_atm"].to_numpy()
    preds = {"mediana_global": np.full(len(te), pre["iv_current"].median()),
             "mediana_movil_60_pasado": roll[mask].to_numpy(), "locf": locf(vm, "iv_current", np.zeros(len(vm), bool))[mask],
             "iv_week_ago_misma_fila": te["iv_week_ago"].to_numpy(), "knn_15": p_knn, "iterative_imputer": p_it,
             "iv_atm_cadena_mismo_dia": ci}
    tab = score(truth, preds, "iv_current")
    return tab, {"filas_enmascaradas": int(mask.sum()), **paired_vs_best(truth, preds, tab)}


def chain_atm_iv(df: pd.DataFrame) -> pd.DataFrame:
    # IV de la fuente cerca del dinero en el vencimiento mas cercano a 30 dias, por fecha y accion
    d = df[(df["vol"] > 0) & (df["otm"].abs() < 0.05)].copy()
    d["dd"] = (d["dte"] - 30).abs()
    d = d[d["dd"] == d.groupby(["date", "act_symbol"], observed=True)["dd"].transform("min")]
    out = d.groupby(["date", "act_symbol"], observed=True)["vol"].median().rename("iv_cadena_atm").reset_index()
    out["act_symbol"] = out["act_symbol"].astype(str)
    return out


def gamma_inversion(d: pd.DataFrame) -> np.ndarray:
    # d1 sale del delta, sigma de gamma = phi(d1) / (S sigma sqrt(T))
    call = (d["call_put"] == "Call").to_numpy()
    delta = d["delta"].to_numpy()
    p = np.where(call, delta, delta + 1)
    p = np.clip(p, 1e-4, 1 - 1e-4)
    d1 = ndtri(p)
    phi = np.exp(-0.5 * d1 ** 2) / np.sqrt(2 * np.pi)
    T = d["T"].to_numpy()
    with np.errstate(divide="ignore", invalid="ignore"):
        s = phi / (d["spot"].to_numpy() * d["gamma"].to_numpy() * np.sqrt(T))
    return np.where((d["gamma"].to_numpy() > 0) & (np.abs(delta) > 0.02) & (np.abs(delta) < 0.98), s, np.nan)


def exp_chain_vol(df: pd.DataFrame, vh: pd.DataFrame, r) -> tuple[pd.DataFrame, dict]:
    # el faltante real es casi siempre la fecha y accion entera, se enmascara el 1% de fechas-accion observadas
    rng = np.random.default_rng(cc.SEED)
    df = df[df["spot"].notna()].reset_index(drop=True)
    gkey = ["date", "act_symbol"]
    gid = df.groupby(gkey, observed=True).ngroup().to_numpy()
    g_obs = df.groupby(gid)["iv_na"].mean().to_numpy() == 0
    chosen = np.flatnonzero(g_obs)
    chosen = rng.choice(chosen, int(0.01 * len(chosen)), replace=False)
    mask = np.isin(gid, chosen) & ~df["bid0"].to_numpy()
    truth = df.loc[mask, "vol"].to_numpy()
    te = df.loc[mask].copy()
    vol_obs = df["vol"].where(~df["iv_na"] & ~np.isin(gid, chosen))
    # otro lado, mismo strike
    other = df.assign(v=vol_obs)[["date", "act_symbol", "expiration", "strike", "call_put", "v"]].copy()
    other["call_put"] = np.where(other["call_put"] == "Call", "Put", "Call")
    other["call_put"] = other["call_put"].astype(df["call_put"].dtype)
    p_other = te[cc.KEY].merge(other, on=cc.KEY, how="left")["v"].to_numpy()
    # mismo contrato en la fecha anterior
    s = df.assign(v=vol_obs).sort_values(["act_symbol", "expiration", "strike", "call_put", "date"])
    ck = ["act_symbol", "expiration", "strike", "call_put"]
    s["v_prev"] = s.groupby(ck, observed=True)["v"].shift(1)
    prev = s.groupby(ck, observed=True)["v_prev"].ffill()
    p_prev = prev.reindex(te.index).to_numpy()
    # mediana de la IV del mismo dia y accion, otros vencimientos
    med_day = df.assign(v=vol_obs).groupby(["date", "act_symbol"], observed=True)["v"].transform("median")
    p_med = med_day[mask].to_numpy()
    # vol_history del mismo dia
    vv = vh[["date", "act_symbol", "iv_current"]]
    p_vh = te[["date", "act_symbol"]].assign(act_symbol=lambda x: x["act_symbol"].astype(str)).merge(
        vv, on=["date", "act_symbol"], how="left")["iv_current"].to_numpy()
    # recalcular desde el medio con el spot por paridad
    ok = te["bid"] > 0
    p_iv = np.full(len(te), np.nan)
    p_iv[ok.to_numpy()] = pricing.implied_vol(te.loc[ok, "mid"], te.loc[ok, "spot"], te.loc[ok, "strike"],
                                              te.loc[ok, "T"], te.loc[ok, "r"], 0.0, te.loc[ok, "call_put"] == "Call")
    p_gam = gamma_inversion(te)
    # imputador iterativo con griegas y moneyness
    F = pd.DataFrame({"otm": df["otm"], "log_dte": np.log1p(df["dte"].clip(lower=0)), "delta": df["delta"], "gamma": df["gamma"],
                      "vega_rel": df["vega"] / df["spot"], "theta_rel": df["theta"] / df["spot"],
                      "log_mid": np.log(df["mid"].clip(lower=0.01) / df["spot"]),
                      "call": (df["call_put"] == "Call").astype(float), "vol": vol_obs})
    tr = F[~mask & F["vol"].notna()].sample(50_000, random_state=cc.SEED)
    mu, sd = tr.mean(), tr.std()
    it = IterativeImputer(max_iter=10, random_state=cc.SEED).fit(((tr - mu) / sd).to_numpy())
    Zt = ((F[mask] - mu) / sd).to_numpy()
    p_it = it.transform(Zt)[:, -1] * sd["vol"] + mu["vol"]
    knn = KNNImputer(n_neighbors=15).fit(((tr - mu) / sd).to_numpy()[:20_000])
    sub = rng.choice(len(Zt), min(len(Zt), 10_000), replace=False)
    p_knn = np.full(len(Zt), np.nan)
    p_knn[sub] = knn.transform(Zt[sub])[:, -1] * sd["vol"] + mu["vol"]
    preds = {"otro_lado_mismo_strike": p_other, "mismo_contrato_fecha_anterior": p_prev,
             "mediana_mismo_dia_accion": p_med, "iv_current_vol_history": p_vh, "recalculo_desde_medio": p_iv,
             "inversion_delta_gamma": p_gam, "iterative_imputer": p_it, "knn_15": p_knn}
    tab = score(truth, preds, "vol cadena")
    # la cobertura de cada metodo cuando la IV falta de verdad, donde importa
    real = df[df["iv_na"]]
    cov = {}
    if len(real):
        cov["griegas_utiles_pct"] = float(100 * np.isfinite(gamma_inversion(real)).mean())
        okr = real["bid"] > 0
        cov["recalculo_desde_medio_pct"] = float(100 * np.isfinite(pricing.implied_vol(
            real.loc[okr, "mid"], real.loc[okr, "spot"], real.loc[okr, "strike"], real.loc[okr, "T"],
            real.loc[okr, "r"], 0.0, real.loc[okr, "call_put"] == "Call")).sum() / len(real))
        cov["bid_positivo_pct"] = float(100 * okr.mean())
        ok_vol = df["vol"].where(~df["iv_na"])
        oth = df.assign(v=ok_vol)[cc.KEY + ["v"]].copy()
        oth["call_put"] = np.where(oth["call_put"] == "Call", "Put", "Call")
        oth["call_put"] = oth["call_put"].astype(df["call_put"].dtype)
        cov["otro_lado_pct"] = float(100 * real[cc.KEY].merge(oth, on=cc.KEY, how="left")["v"].notna().mean())
        vr = real[["date", "act_symbol"]].assign(act_symbol=lambda x: x["act_symbol"].astype(str)).merge(
            vh[["date", "act_symbol", "iv_current"]], on=["date", "act_symbol"], how="left")
        cov["iv_current_vol_history_pct"] = float(100 * vr["iv_current"].notna().mean())
    return tab, {"filas_enmascaradas": int(mask.sum()), "cobertura_en_faltantes_reales": cov,
                 **paired_vs_best(truth, preds, tab)}


def exp_fred(r) -> tuple[pd.DataFrame, dict]:
    # tasas, el hueco real es de un dia (feriado), se enmascaran dias sueltos y se compara LOCF con interpolacion
    fr = data.load_raw_external("fred").sort_values("date").reset_index(drop=True)
    rng = np.random.default_rng(cc.SEED)
    rows = []
    for c in ["dgs3mo", "dgs1mo", "vixcls"]:
        obs = np.flatnonzero(fr[c].notna().to_numpy())
        pick = rng.choice(obs[1:-1], 300, replace=False)
        x = fr[c].copy()
        x.iloc[pick] = np.nan
        truth = fr[c].iloc[pick].to_numpy()
        preds = {"locf_hacia_atras": x.ffill().iloc[pick].to_numpy(),
                 "interpolacion_lineal_usa_futuro": x.interpolate().iloc[pick].to_numpy()}
        rows.append(score(truth, preds, c))
    tab = pd.concat(rows)
    return tab, {}


def figura(tabs: dict) -> str:
    fig, axes = plt.subplots(1, len(tabs), figsize=(5 * len(tabs), 4.8))
    for ax, (name, t) in zip(axes, tabs.items()):
        t = t.sort_values("mae", ascending=False)
        y = np.arange(len(t))
        ax.barh(y, t["mae"], xerr=[t["mae"] - t["mae_low"], t["mae_high"] - t["mae"]], color="tab:blue")
        ax.set_yticks(y, [f"{m} ({c:.0f}%)" for m, c in zip(t["metodo"], t["cobertura_pct"])], fontsize=7)
        ax.set_xlabel("Error absoluto medio (puntos de vol)")
        ax.set_title(name)
    fig.suptitle("Imputación, error al enmascarar valores conocidos (entre paréntesis la cobertura)")
    return cc.savefig(fig, "imp_comparacion")


def main() -> None:
    with tracking.run("eda_calidad_imputacion", params={"seed": cc.SEED, "knn_k": 15,
                                                         "mascara_month_ago": "2022 entero",
                                                         "mascara_iv_current": "patron real rotado por accion",
                                                         "mascara_vol_cadena": "1% de grupos venc-lado"}) as r:
        with r.step("carga"):
            v = data.load_vol_history()
            df = cc.load_sample_chain()
            # la IV faltante de la cadena esta casi toda antes de 2024
            df = df[df["date"] < "2024-01-01"].reset_index(drop=True)
            syms = df["act_symbol"].astype(str).unique()
            v_s = v[v["act_symbol"].isin(syms)].copy()
            r.log_data(vol_filas=len(v), muestra_vol_filas=len(v_s), muestra_cadena_filas=len(df))
        tabs, extra = {}, {}
        with r.step("hv_month_ago"):
            tabs["hv_month_ago"], extra["hv_month_ago"] = exp_month_ago(v, "hv_month_ago", "hv_current", r)
            print(tabs["hv_month_ago"].round(4).to_string(), flush=True)
        with r.step("iv_month_ago"):
            tabs["iv_month_ago"], extra["iv_month_ago"] = exp_month_ago(v, "iv_month_ago", "iv_current", r)
            print(tabs["iv_month_ago"].round(4).to_string(), flush=True)
        with r.step("iv_current"):
            civ = chain_atm_iv(df)
            tabs["iv_current"], extra["iv_current"] = exp_iv_current(v_s, civ, r)
            print(tabs["iv_current"].round(4).to_string(), flush=True)
        with r.step("vol_cadena"):
            tabs["vol cadena"], extra["vol_cadena"] = exp_chain_vol(df, v, r)
            print(tabs["vol cadena"].round(4).to_string(), flush=True)
        with r.step("fred"):
            tf, _ = exp_fred(r)
            print(tf.round(4).to_string())
        fig = figura(tabs)
        allt = pd.concat([*tabs.values(), tf])
        r.log_metrics(tabla=allt.round(5).to_dict(orient="records"), pareadas=extra, fig=fig)
        import json
        print(json.dumps(tracking._jsonable(extra), indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
