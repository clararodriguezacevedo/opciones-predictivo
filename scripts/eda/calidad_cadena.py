# Faltantes de la cadena sobre la muestra de 200 acciones, IV nula (-1), griegas en cero y bid cero como censura
# Tambien el efecto del tick en bid y ask con la base completa

import calidad_common as cc
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from opciones import stats, tracking


def heat(ax, tab: pd.DataFrame, title: str, fmt="{:.0f}", vmax=None, cmap="magma_r"):
    vmax = vmax if vmax is not None else float(np.nanmax(tab.to_numpy(dtype=float)))
    im = ax.imshow(tab.to_numpy(dtype=float), aspect="auto", cmap=cmap, vmin=0, vmax=vmax)
    ax.set_xticks(range(tab.shape[1]), tab.columns, rotation=45)
    ax.set_yticks(range(tab.shape[0]), tab.index)
    for i in range(tab.shape[0]):
        for j in range(tab.shape[1]):
            val = tab.iat[i, j]
            if np.isfinite(val):
                ax.text(j, i, fmt.format(val), ha="center", va="center", fontsize=7,
                        color="w" if val > 0.6 * vmax else "k")
    ax.set_title(title)
    ax.grid(False)
    return im


def features(df: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame({
        "otm": df["otm"], "abs_otm": df["otm"].abs(), "log_dte": np.log1p(df["dte"].clip(lower=0)),
        "log_ask": np.log(df["ask"].clip(lower=0.01)), "log_spot": np.log(df["spot"]),
        "call": (df["call_put"] == "Call").astype(float), "t_anios": df["year"] - 2019.0,
    })


def iv_faltante(df: pd.DataFrame, r) -> dict:
    res = {"pct_iv_na": float(100 * df["iv_na"].mean()), "n": len(df)}
    grp = df.groupby(["date", "act_symbol", "expiration", "call_put"], observed=True)["iv_na"]
    frac = grp.transform("mean")
    res["pct_de_iv_na_en_grupo_entero"] = float(100 * (frac[df["iv_na"]] == 1).mean())
    res["pct_grupos_venc_lado_todo_na"] = float(100 * (grp.mean() == 1).mean())
    ds = df.groupby(["date", "act_symbol"], observed=True)["iv_na"].mean()
    res["pct_fecha_accion_todo_na"] = float(100 * (ds == 1).mean())
    res["pct_de_iv_na_en_fecha_accion_entera"] = float(
        100 * df.loc[df["iv_na"]].set_index(["date", "act_symbol"]).index.map(ds).to_series().eq(1).mean())
    res["por_anio"] = (100 * df.groupby("year")["iv_na"].mean()).round(3).to_dict()
    res["por_tramo_plazo"] = (100 * df.groupby("dte_bin", observed=True)["iv_na"].mean()).round(3).to_dict()
    res["por_tramo_moneyness"] = (100 * df.groupby("otm_bin", observed=True)["iv_na"].mean()).round(3).to_dict()
    res["por_bid0"] = (100 * df.groupby("bid0")["iv_na"].mean()).round(3).to_dict()

    # mismo dia, vol_history tiene iv_current para esa accion?
    # griegas cuando la IV falta
    na = df[df["iv_na"]]
    res["griegas_presentes_con_iv_na_pct"] = float(100 * (na["delta"].abs() + na["vega"] > 0).mean())

    # logistica con variables observadas, AUC fuera de muestra como tamano de efecto
    X = features(df)
    X["rel_spread"] = ((df["ask"] - df["bid"]) / df["ask"].clip(lower=0.01)).clip(0, 2)
    X["bid0"] = df["bid0"].astype(float)
    res["logit"] = cc.logit_effects(X, df["iv_na"])
    # la parte por accion y fecha, que explica casi todo, logit a nivel grupo
    g = df.groupby(["date", "act_symbol"], observed=True).agg(
        iv_na=("iv_na", "mean"), n=("iv_na", "size"), bid0=("bid0", "mean"), spot=("spot", "first"),
        ask=("ask", "median")).reset_index()
    g["todo_na"] = g["iv_na"] == 1
    G = pd.DataFrame({"log_n": np.log(g["n"]), "frac_bid0": g["bid0"], "log_spot": np.log(g["spot"]),
                      "log_ask_med": np.log(g["ask"].clip(lower=0.01)),
                      "t_anios": (g["date"] - pd.Timestamp("2019-01-01")).dt.days / 365})
    res["logit_fecha_accion_todo_na"] = cc.logit_effects(G, g["todo_na"])

    # Little sobre la muestra con vol como faltante
    s = df.sample(20_000, random_state=cc.SEED)
    M = pd.DataFrame({"vol": s["vol"].where(~s["iv_na"]), "otm": s["otm"], "log_dte": np.log1p(s["dte"].clip(lower=0)),
                      "log_mid": np.log(s["mid"].clip(lower=0.01)), "delta": s["delta"]})
    res["little"] = cc.little_mcar(M.dropna(subset=["otm"]).to_numpy())

    # rachas por accion, la secuencia de fechas con alguna IV nula
    rows = []
    seq = df.groupby(["act_symbol", "date"], observed=True)["iv_na"].any().reset_index().sort_values("date")
    for sym, gg in seq.groupby("act_symbol", observed=True):
        x = gg["iv_na"].to_numpy()
        if 0 < x.sum() < len(x) and len(x) >= 30:
            rows.append(cc.runs_test(x))
    rt = pd.DataFrame(rows)
    res["rachas_por_accion"] = {"acciones": len(rt), "ratio_mediano": float(rt["ratio"].median()),
                                "ic": stats.bootstrap_ci(rt["ratio"], np.median, n_boot=2000).to_dict(),
                                "pct_holm_005": float(100 * (stats.holm(rt["p"]) < 0.05).mean())}

    # griegas todas en cero, efecto del redondeo a 4 decimales en opciones muy dentro o fuera del dinero
    gz = (df["delta"] == 0) & (df["gamma"] == 0) & (df["vega"] == 0) & (df["theta"] == 0) & (df["rho"] == 0)
    res["griegas_cero_pct"] = float(100 * gz.mean())
    res["griegas_cero_por_moneyness"] = (100 * gz.groupby(df["otm_bin"], observed=True).mean()).round(2).to_dict()
    res["delta_cero_put_itm_profundo_pct"] = float(100 * ((df["call_put"] == "Put") & (df["otm"] < -0.3)
                                                          & (df["delta"] == 0)).sum() /
                                                   max(((df["call_put"] == "Put") & (df["otm"] < -0.3)).sum(), 1))

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    t1 = 100 * df.pivot_table(index="dte_bin", columns="otm_bin", values="iv_na", aggfunc="mean", observed=True)
    im = heat(axes[0], t1, "IV faltante (vol = -1), % por plazo y moneyness", fmt="{:.1f}")
    axes[0].set_xlabel("Moneyness log(K/S) con signo, positivo = fuera del dinero")
    axes[0].set_ylabel("Días al vencimiento")
    fig.colorbar(im, ax=axes[0])
    t2 =100 * df.assign(gz=gz).pivot_table(index="dte_bin", columns="otm_bin", values="gz", aggfunc="mean",
                                             observed=True)
    im = heat(axes[1], t2, "Griegas todas en cero, % por plazo y moneyness", fmt="{:.0f}", vmax=100)
    axes[1].set_xlabel("Moneyness con signo")
    fig.colorbar(im, ax=axes[1])
    res["fig"] = cc.savefig(fig, "cad_iv_na_griegas_cero")
    return res


def bid_cero(df: pd.DataFrame, yahoo: pd.DataFrame, r) -> dict:
    res = {"pct_bid0": float(100 * df["bid0"].mean())}
    res["por_anio"] = (100 * df.groupby("year")["bid0"].mean()).round(2).to_dict()
    res["por_moneyness"] = (100 * df.groupby("otm_bin", observed=True)["bid0"].mean()).round(2).to_dict()
    res["por_plazo"] = (100 * df.groupby("dte_bin", observed=True)["bid0"].mean()).round(2).to_dict()
    z = df[df["bid0"]]
    res["ask_de_bid0_cuantiles"] = z["ask"].quantile([.1, .25, .5, .75, .9, .99]).round(3).to_dict()
    res["bid0_ask_hasta_005_pct"] = float(100 * (z["ask"] <= 0.05 + 1e-9).mean())
    res["bid0_ask_hasta_010_pct"] = float(100 * (z["ask"] <= 0.10 + 1e-9).mean())
    res["bid0_ask_mayor_1_pct"] = float(100 * (z["ask"] > 1).mean())
    res["bid0_en_itm_pct"] = float(100 * (z["otm"] < 0).mean())
    res["bid0_y_ask0_pct"] = float(100 * (z["ask"] <= 0).mean())
    X = features(df)
    res["logit"] = cc.logit_effects(X.drop(columns=["log_ask"]), df["bid0"])
    res["logit_con_ask"] = cc.logit_effects(X, df["bid0"])

    # pago al vencimiento con el cierre de Yahoo desajustado, solo acciones con precio
    e = df[["date", "act_symbol", "expiration", "strike", "call_put", "bid", "ask", "bid0", "otm", "r", "T"]].copy()
    e = e[e["expiration"] <= yahoo["date"].max()]
    e["act_symbol"] = e["act_symbol"].astype(str)
    y = yahoo.rename(columns={"date": "expiration", "close_raw": "s_T"}).sort_values("expiration")
    e = pd.merge_asof(e.sort_values("expiration"), y, on="expiration", by="act_symbol", direction="backward",
                      tolerance=pd.Timedelta(days=3))
    e = e[e["s_T"].notna()]
    call = e["call_put"] == "Call"
    e["pago"] = np.where(call, np.maximum(e["s_T"] - e["strike"], 0), np.maximum(e["strike"] - e["s_T"], 0))
    e["pago_desc"] = e["pago"] * np.exp(-e["r"] * e["T"])
    e["itm_T"] = e["pago"] > 0
    zb = e[e["bid0"]]
    res["vencimiento_n_bid0"] = len(zb)
    res["bid0_terminan_itm_pct"] = float(100 * zb["itm_T"].mean())
    res["bid0_pago_medio"] = float(zb["pago_desc"].mean())
    res["bid0_ask_medio"] = float(zb["ask"].mean())
    res["bid0_pago_medio_ic"] = stats.bootstrap_ci(zb["pago_desc"].to_numpy(), np.mean, n_boot=2000,
                                                   method="percentile").to_dict()
    # comparacion con opciones de ask parecido pero con bid positivo, mismo tramo de ask
    rows = []
    for lo, hi in [(0, 0.05), (0.05, 0.10), (0.10, 0.25), (0.25, 0.5), (0.5, 1), (1, 5)]:
        a = e[(e["ask"] > lo + 1e-9) & (e["ask"] <= hi + 1e-9)]
        for b0, g in a.groupby("bid0"):
            rows.append({"ask_desde": lo, "ask_hasta": hi, "bid0": bool(b0), "n": len(g),
                         "pct_itm_T": 100 * g["itm_T"].mean(), "pago_medio": g["pago_desc"].mean(),
                         "ask_medio": g["ask"].mean(), "pago_sobre_ask": g["pago_desc"].mean() / g["ask"].mean()})
    tab = pd.DataFrame(rows)
    res["pago_por_tramo_ask"] = tab.round(4).to_dict(orient="records")
    print(tab.round(4).to_string())
    a = e[(e["ask"] > 0.05) & (e["ask"] <= 0.25)]
    rng = np.random.default_rng(cc.SEED)
    x = a.loc[~a["bid0"], "pago_desc"].to_numpy()
    yb = a.loc[a["bid0"], "pago_desc"].to_numpy()
    res["pago_bid0_vs_bidpos_ask_005_025"] = stats.two_sample_compare(
        rng.choice(x, min(len(x), 30000), replace=False), rng.choice(yb, min(len(yb), 30000), replace=False),
        n_boot=1000).to_dict()

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    t = 100 * df.pivot_table(index="dte_bin", columns="otm_bin", values="bid0", aggfunc="mean", observed=True)
    im = heat(axes[0], t, "Bid cero, % por plazo y moneyness", vmax=100)
    axes[0].set_xlabel("Moneyness log(K/S) con signo, positivo = fuera del dinero")
    axes[0].set_ylabel("Días al vencimiento")
    fig.colorbar(im, ax=axes[0])
    ax = axes[1]
    for b0, lab in [(True, "bid cero"), (False, "bid positivo")]:
        tt = tab[tab["bid0"] == b0]
        ax.plot(range(len(tt)), tt["pago_sobre_ask"], marker="o", label=lab)
    ax.set_xticks(range(6), ["0-0.05", "0.05-0.10", "0.10-0.25", "0.25-0.5", "0.5-1", "1-5"])
    ax.axhline(1, color="k", ls="--", lw=0.8)
    ax.set_xlabel("Tramo de ask (USD)")
    ax.set_ylabel("Pago medio descontado / ask medio")
    ax.set_title("Lo que terminaron pagando, bid cero contra bid positivo")
    ax.legend()
    res["fig"] = cc.savefig(fig, "cad_bid0")
    return res


def ticks(r) -> dict:
    dig = pd.read_parquet(cc.CACHE / "digitos_centavos.parquet")
    res = {}
    rows = []
    for (anio, lado, tramo), g in dig.groupby(["anio", "lado", "tramo"]):
        n = g.set_index("digito")["n"].reindex(range(10), fill_value=0)
        rows.append({"anio": anio, "lado": lado, "tramo": tramo, "n": int(n.sum()),
                     "pct_multiplo_5c": float(100 * (n[0] + n[5]) / n.sum()),
                     "pct_digito_0": float(100 * n[0] / n.sum())})
    t = pd.DataFrame(rows)
    res["tabla"] = t.round(2).to_dict(orient="records")
    tot = dig.groupby(["tramo", "digito"])["n"].sum().unstack(0)
    for tramo in tot.columns:
        n = tot[tramo].to_numpy()
        from scipy.stats import chisquare
        ch = chisquare(n)
        res[f"chi2_uniforme_{tramo}"] = {"chi2": float(ch.statistic), "p": float(ch.pvalue),
                                          "cramers_v_aprox": float(np.sqrt(ch.statistic / (n.sum() * 9))),
                                          "pct_multiplo_5c": float(100 * (n[0] + n[5]) / n.sum())}
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for ax, tramo in zip(axes, ["<3", ">=3"]):
        ax.bar(range(10), 100 * tot[tramo] / tot[tramo].sum(), color="tab:green")
        ax.axhline(10, color="k", ls="--", lw=0.8, label="uniforme")
        ax.set_xticks(range(10))
        ax.set_xlabel("Último dígito de los centavos (bid y ask positivos)")
        ax.set_ylabel("% de cotizaciones")
        ax.set_title(f"Precio {tramo} USD, base completa")
        ax.legend()
    res["fig_digitos"] = cc.savefig(fig, "cad_tick_digitos")
    fig, ax = plt.subplots(figsize=(9, 4))
    for (lado, tramo), g in t.groupby(["lado", "tramo"]):
        ax.plot(g["anio"], g["pct_multiplo_5c"], marker="o", label=f"{lado} {tramo}")
    ax.set_ylabel("% en múltiplos de 5 centavos")
    ax.set_xlabel("Año")
    ax.set_title("Grilla de precios, % de cotizaciones en múltiplos de 0.05")
    ax.legend()
    res["fig_anio"] = cc.savefig(fig, "cad_tick_anio")
    return res


def ruido_tick(df: pd.DataFrame) -> dict:
    # error relativo maximo del medio por redondeo a la grilla, medio tick sobre el medio
    d = df[~df["bid0"]]
    tick = np.where(d["mid"] < 3, 0.05, 0.10)
    rel = (tick / 2) / d["mid"]
    return {"error_rel_medio_tick_cuantiles": pd.Series(rel).quantile([.1, .25, .5, .75, .9]).round(4).to_dict(),
            "pct_mid_con_error_tick_mayor_5pct": float(100 * (rel > 0.05).mean())}


def main() -> None:
    with tracking.run("eda_calidad_cadena", params={"seed": cc.SEED, "acciones": cc.N_SAMPLE_SYMBOLS}) as r:
        with r.step("carga"):
            df = cc.load_sample_chain()
            df = df[df["spot"].notna()]
            yahoo = cc.yahoo_raw_close(df["act_symbol"].astype(str).unique())
            r.log_data(filas=len(df), acciones=df["act_symbol"].nunique(),
                       pct_sin_spot=None, acciones_con_yahoo=yahoo["act_symbol"].nunique())
        out = {}
        with r.step("iv_faltante"):
            out["iv_faltante"] = iv_faltante(df, r)
        with r.step("bid_cero"):
            out["bid_cero"] = bid_cero(df, yahoo, r)
        with r.step("ticks"):
            out["ticks"] = ticks(r)
            out["ruido_tick"] = ruido_tick(df)
        r.log_metrics(**out)
        import json
        print(json.dumps(tracking._jsonable(out), indent=1, ensure_ascii=False)[:25000])


if __name__ == "__main__":
    main()
