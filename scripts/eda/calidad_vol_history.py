# Faltantes, consistencia y saltos en volatility_history
# Inventario por columna, anio, dia de la semana y accion, mecanismo (Little, logisticas, rachas) y cruces con la cadena

import calidad_common as cc
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from opciones import data, stats, tracking

NUM = cc.VOL_NUM
MAIN = ["hv_current", "hv_week_ago", "hv_month_ago", "hv_year_high", "iv_current", "iv_week_ago",
        "iv_month_ago", "iv_year_high"]


def inventario(v: pd.DataFrame, r) -> dict:
    na = v[NUM].isna()
    res = {"pct_total": (100 * na.mean()).round(3).to_dict()}
    by_year = 100 * na.groupby(v["date"].dt.year).mean()
    dias = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
    by_wd = (100 * na.groupby(v["date"].dt.day_name()).mean()).reindex(dias)
    res["pct_por_anio"] = by_year.round(2).to_dict()
    res["pct_por_dia"] = by_wd.round(2).to_dict()
    print(by_year.round(2).T.to_string())
    print(by_wd.round(2).T.to_string())

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5), gridspec_kw={"width_ratios": [8, 7]})
    for ax, tab, tit in [(axes[0], by_year, "por año"), (axes[1], by_wd, "por día de la semana")]:
        im = ax.imshow(tab[NUM].T.to_numpy(), aspect="auto", cmap="magma_r", vmin=0, vmax=100)
        ax.set_yticks(range(len(NUM)), NUM)
        ax.set_xticks(range(len(tab)), tab.index, rotation=45)
        for i, c in enumerate(NUM):
            for j, k in enumerate(tab.index):
                val = tab.loc[k, c]
                ax.text(j, i, f"{val:.0f}" if val >= 1 else f"{val:.1f}", ha="center", va="center", fontsize=7,
                        color="w" if val > 50 else "k")
        ax.set_title(f"vol_history, % faltante {tit}")
        ax.grid(False)
    fig.colorbar(im, ax=axes[1], label="% faltante", shrink=0.8, pad=0.02)
    res["fig_heatmap"] = cc.savefig(fig, "vh_faltantes_anio_dia")

    # serie mensual, muestra el corte estructural de hv_month_ago e iv_month_ago
    mon = 100 * na.groupby(v["date"].dt.to_period("M")).mean()
    fig, ax = plt.subplots(figsize=(11, 4))
    for c in ["hv_month_ago", "iv_month_ago", "iv_current", "iv_week_ago", "iv_year_high", "hv_current"]:
        ax.plot(mon.index.to_timestamp(), mon[c], label=c, lw=1.2)
    ax.set_ylabel("% faltante en el mes")
    ax.set_xlabel("Mes")
    ax.set_title("vol_history, % faltante por mes")
    ax.legend(ncol=3, fontsize=8)
    res["fig_mensual"] = cc.savefig(fig, "vh_faltantes_mensual")
    for c in ["hv_month_ago", "iv_month_ago"]:
        last = v.loc[v[c].notna(), "date"].max()
        nn = v.loc[v["date"] > last - pd.Timedelta(days=180)].groupby(v["date"].dt.to_period("M"))[c].apply(
            lambda s: s.notna().mean())
        res[f"{c}_ultima_fecha"] = str(last.date())
        res[f"{c}_tasa_presente_ultimos_meses"] = nn.round(3).astype(float).to_dict()

    # por accion
    sym = na.groupby(v["act_symbol"]).mean()
    res["acciones_iv_current_100pct_na"] = int((sym["iv_current"] == 1).sum())
    res["acciones_iv_current_mas_50pct_na"] = int((sym["iv_current"] > 0.5).sum())
    res["iv_current_na_por_accion_cuantiles"] = sym["iv_current"].quantile([.5, .75, .9, .95, .99]).round(3).to_dict()
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(100 * sym["iv_current"], bins=50, color="tab:blue")
    ax.set_yscale("log")
    ax.set_xlabel("% de fechas con iv_current faltante")
    ax.set_ylabel("Acciones")
    ax.set_title("Faltante de iv_current por acción")
    res["fig_por_accion"] = cc.savefig(fig, "vh_iv_current_por_accion")
    return res


def patrones(v: pd.DataFrame, r) -> dict:
    # patrones de faltantes y co-ocurrencia entre columnas, solo hasta 2022 para no mezclar con el corte estructural
    na = v[NUM].isna()
    pat = na.astype(int).astype(str).agg("".join, axis=1)
    top = pat.value_counts().head(10)
    res = {"patrones_top": {k: int(n) for k, n in top.items()}, "orden_columnas": NUM,
           "n_patrones": int(pat.nunique())}
    phi = na.astype(float).corr().fillna(0)
    cond = pd.DataFrame({a: [na.loc[na[a], b].mean() if na[a].any() else np.nan for b in NUM] for a in NUM},
                        index=NUM).T
    res["p_b_dado_a_iv_current"] = cond.loc["iv_current"].round(3).to_dict()
    res["p_b_dado_a_iv_week_ago"] = cond.loc["iv_week_ago"].round(3).to_dict()
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
    for ax, m, tit, cmap, lim in [(axes[0], phi, "correlación phi entre indicadores", "RdBu_r", (-1, 1)),
                                  (axes[1], cond, "P(columna faltante | fila faltante)", "magma_r", (0, 1))]:
        im = ax.imshow(m.to_numpy(), cmap=cmap, vmin=lim[0], vmax=lim[1])
        ax.set_xticks(range(len(NUM)), NUM, rotation=90)
        ax.set_yticks(range(len(NUM)), NUM)
        for i in range(len(NUM)):
            for j in range(len(NUM)):
                ax.text(j, i, f"{m.iat[i, j]:.2f}", ha="center", va="center", fontsize=6,
                        color="w" if abs(m.iat[i, j]) > 0.7 else "k")
        ax.set_title(tit)
        ax.grid(False)
        fig.colorbar(im, ax=ax, shrink=0.7)
    fig.suptitle("vol_history, co-ocurrencia de faltantes (todas las fechas)")
    res["fig_coocurrencia"] = cc.savefig(fig, "vh_coocurrencia")

    # mapa de faltantes, muestra de filas ordenadas por fecha
    s = v.sample(4000, random_state=cc.SEED).sort_values("date")
    fig, ax = plt.subplots(figsize=(9, 6))
    ax.imshow(s[NUM].isna().to_numpy(), aspect="auto", cmap="Greys", interpolation="nearest")
    ax.set_xticks(range(len(NUM)), NUM, rotation=90)
    yt = np.linspace(0, len(s) - 1, 9).astype(int)
    ax.set_yticks(yt, s["date"].dt.strftime("%Y-%m").iloc[yt])
    ax.set_ylabel("Fila (ordenadas por fecha)")
    ax.set_title("Mapa de faltantes de vol_history (negro = faltante, 4000 filas al azar)")
    ax.grid(False)
    res["fig_mapa"] = cc.savefig(fig, "vh_mapa_faltantes")

    fig, ax = plt.subplots(figsize=(9, 4))
    lab = [p if len(p) < 12 else p for p in top.index]
    ax.barh(range(len(top)), 100 * top.values / len(v), color="tab:gray")
    ax.set_yticks(range(len(top)), lab, fontfamily="monospace", fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel("% de filas")
    ax.set_title("Patrones de faltantes más frecuentes (1 = falta, orden " + ", ".join(c[:6] for c in NUM) + ")",
                 fontsize=8)
    res["fig_patrones"] = cc.savefig(fig, "vh_patrones")
    return res


def mecanismo(v: pd.DataFrame, inv: pd.DataFrame, r) -> dict:
    res = {}
    # Little sobre 2019 a 2022 (antes del corte estructural), muestra de 20 mil filas
    pre = v[v["date"] < "2023-01-01"]
    s = pre.sample(20_000, random_state=cc.SEED)
    res["little_2019_2022"] = cc.little_mcar(s[NUM].to_numpy())
    post = v[v["date"] >= "2024-01-01"]
    cols_post = [c for c in NUM if c not in ("hv_month_ago", "iv_month_ago")]
    res["little_2024_2026_sin_month_ago"] = cc.little_mcar(
        post.sample(20_000, random_state=cc.SEED)[cols_post].to_numpy())
    print(res)

    # iv_current contra la presencia de la accion en la cadena ese dia
    m = v.merge(inv[["date", "act_symbol", "n", "bid0", "iv_na"]], on=["date", "act_symbol"], how="left")
    m["en_cadena"] = m["n"].notna()
    t = pd.crosstab(m["en_cadena"], m["iv_current"].isna())
    res["iv_current_na_segun_cadena"] = {
        "p_na_si_hay_cadena": float(t.loc[True, True] / t.loc[True].sum()),
        "p_na_sin_cadena": float(t.loc[False, True] / t.loc[False].sum()) if False in t.index else None,
        "chi2": stats.chi2_cramers_v(t.to_numpy()).to_dict()}
    # logistica del faltante de iv_current, solo filas con cadena ese dia
    mm = m[m["en_cadena"]].copy()
    mm["log_n_cadena"] = np.log(mm["n"])
    mm["frac_bid0"] = mm["bid0"] / mm["n"]
    mm["frac_iv_na_cadena"] = mm["iv_na"] / mm["n"]
    mm["log_hv"] = np.log(mm["hv_current"].clip(lower=1e-3))
    mm["t_anios"] = (mm["date"] - pd.Timestamp("2019-01-01")).dt.days / 365
    mm["sabado"] = (mm["date"].dt.day_of_week >= 5).astype(float)
    feats = ["log_hv", "log_n_cadena", "frac_bid0", "frac_iv_na_cadena", "t_anios", "sabado"]
    res["logit_iv_current_na"] = cc.logit_effects(mm[feats], mm["iv_current"].isna())
    mm2 = mm[mm["iv_current"].notna()]
    res["logit_iv_week_ago_na"] = cc.logit_effects(mm2[feats + ["iv_current"]], mm2["iv_week_ago"].isna())
    # hv_month_ago antes del corte, pocas filas faltantes
    pre_m = mm[mm["date"] < "2023-01-01"]
    if pre_m["hv_month_ago"].isna().sum() >= 50:
        res["logit_hv_month_ago_na_pre2023"] = cc.logit_effects(pre_m[feats], pre_m["hv_month_ago"].isna())
    # iv_current faltante, iv del dia en la cadena distinto (la cadena tiene IV y vol_history no)
    print({k: (v_["auc_test"], v_["tasa"]) for k, v_ in res.items() if k.startswith("logit")})

    # efecto en tamano, comparar acciones con iv_current faltante contra el resto
    a = mm.loc[mm["iv_current"].isna(), "frac_bid0"]
    b = mm.loc[mm["iv_current"].notna(), "frac_bid0"]
    rng = np.random.default_rng(cc.SEED)
    res["frac_bid0_na_vs_ok"] = stats.two_sample_compare(rng.choice(b, min(len(b), 20000), replace=False),
                                                         rng.choice(a, min(len(a), 20000), replace=False),
                                                         n_boot=2000).to_dict()
    a = mm.loc[mm["iv_current"].isna(), "log_n_cadena"]
    b = mm.loc[mm["iv_current"].notna(), "log_n_cadena"]
    res["log_n_cadena_na_vs_ok"] = stats.two_sample_compare(rng.choice(b, min(len(b), 20000), replace=False),
                                                            rng.choice(a, min(len(a), 20000), replace=False),
                                                            n_boot=2000).to_dict()

    # rachas, secuencia de iv_current faltante por accion en el tiempo
    rows = []
    for sym, g in v.sort_values("date").groupby("act_symbol"):
        x = g["iv_current"].isna().to_numpy()
        if 0 < x.sum() < len(x) and len(x) >= 30:
            rows.append({"act_symbol": sym, **cc.runs_test(x)})
    rt = pd.DataFrame(rows)
    padj = stats.holm(rt["p"].to_numpy())
    res["rachas_iv_current_por_accion"] = {
        "acciones_testeadas": len(rt), "ratio_rachas_mediana": float(rt["ratio"].median()),
        "ratio_rachas_ic": stats.bootstrap_ci(rt["ratio"], np.median, n_boot=2000).to_dict(),
        "pct_holm_005": float(100 * (padj < 0.05).mean()), "z_mediana": float(rt["z"].median())}
    # rachas en la tasa diaria de faltante (sobre o bajo la mediana)
    daily = v.groupby("date")["iv_current"].apply(lambda s: s.isna().mean())
    res["rachas_tasa_diaria_iv_current"] = cc.runs_test(daily.to_numpy() > daily.median())
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(rt["ratio"], bins=50, color="tab:purple")
    ax.axvline(1, color="k", ls="--", label="esperado si fuera al azar")
    ax.set_xlabel("Rachas observadas / esperadas")
    ax.set_ylabel("Acciones")
    ax.set_title("Test de rachas del faltante de iv_current por acción")
    ax.legend()
    res["fig_rachas"] = cc.savefig(fig, "vh_rachas_iv_current")
    return res


def consistencia(v: pd.DataFrame, inv: pd.DataFrame, r) -> dict:
    res = {}
    res["duplicadas_fecha_accion"] = int(v.duplicated(["date", "act_symbol"]).sum())
    wd = v["date"].dt.day_of_week
    res["filas_sabado"] = int((wd == 5).sum())
    res["filas_domingo"] = int((wd == 6).sum())
    res["fechas_sabado"] = int(v.loc[wd == 5, "date"].nunique())
    # el sabado repite el viernes?
    sat = v[wd == 5].copy()
    sat["fri"] = sat["date"] - pd.Timedelta(days=1)
    fri = v[wd == 4].rename(columns={"date": "fri"})
    j = sat.merge(fri, on=["fri", "act_symbol"], suffixes=("", "_v"))
    res["sabado_con_viernes"] = len(j)
    res["sabado_igual_viernes_pct"] = {c: float(100 * np.isclose(j[c], j[c + "_v"], equal_nan=True).mean())
                                       for c in ["hv_current", "iv_current"]}
    res["sabado_sin_viernes_pct"] = float(100 * (1 - len(j) / max(len(sat), 1)))
    # fechas de sabado por anio
    res["sabados_por_anio"] = v.loc[wd == 5].groupby(v["date"].dt.year).size().to_dict()

    # cruce con la cadena por fecha y accion
    a = set(zip(v["date"], v["act_symbol"]))
    b = set(zip(inv["date"], inv["act_symbol"]))
    res["fecha_accion_vol_sin_cadena"] = len(a - b)
    res["fecha_accion_cadena_sin_vol"] = len(b - a)
    res["pct_vol_sin_cadena"] = 100 * len(a - b) / len(a)
    res["pct_cadena_sin_vol"] = 100 * len(b - a) / len(b)
    da, db = set(v["date"]), set(inv["date"])
    res["fechas_vol_sin_cadena"] = len(da - db)
    res["fechas_cadena_sin_vol"] = len(db - da)
    res["dias_semana_fechas_vol_sin_cadena"] = pd.Series(sorted(da - db)).dt.day_name().value_counts().to_dict() \
        if da - db else {}
    res["acciones_vol_no_cadena"] = sorted(set(v["act_symbol"]) - set(inv["act_symbol"]))
    res["acciones_cadena_no_vol"] = sorted(set(inv["act_symbol"]) - set(v["act_symbol"]))

    # reconstruccion de los rezagos con el propio pasado, mismo valor hace 7 y 30 dias
    s = v.sort_values("date")[["date", "act_symbol", "hv_current", "iv_current", "hv_week_ago", "iv_week_ago",
                               "hv_month_ago", "iv_month_ago"]]
    for lag, cols in [(7, ("hv_week_ago", "iv_week_ago")), (30, ("hv_month_ago", "iv_month_ago")),
                      (28, ("hv_month_ago", "iv_month_ago"))]:
        past = s[["date", "act_symbol", "hv_current", "iv_current"]].copy()
        past["date_obj"] = past["date"].astype("datetime64[ns]")
        q = s[["date", "act_symbol", *cols]].copy()
        q["date_obj"] = (q["date"] - pd.Timedelta(days=lag)).astype("datetime64[ns]")
        mg = pd.merge_asof(q.sort_values("date_obj"), past.drop(columns="date").sort_values("date_obj"),
                           on="date_obj", by="act_symbol", direction="backward", tolerance=pd.Timedelta(days=4))
        for c, src in zip(cols, ("hv_current", "iv_current")):
            ok = mg[c].notna() & mg[src].notna()
            if ok.sum() == 0:
                continue
            rel = (mg.loc[ok, c] / mg.loc[ok, src] - 1).abs()
            res[f"{c}_vs_{src}_hace_{lag}d"] = {"n": int(ok.sum()), "pct_igual_1e3": float(100 * (rel < 1e-3).mean()),
                                                 "pct_dentro_5pct": float(100 * (rel < 0.05).mean()),
                                                 "error_rel_mediano": float(rel.median())}
    # cotas internas
    res["hv_current_fuera_rango_anual_pct"] = float(100 * ((v["hv_current"] > v["hv_year_high"] + 1e-9) |
                                                          (v["hv_current"] < v["hv_year_low"] - 1e-9)).mean())
    res["iv_current_fuera_rango_anual_pct"] = float(100 * ((v["iv_current"] > v["iv_year_high"] + 1e-9) |
                                                          (v["iv_current"] < v["iv_year_low"] - 1e-9)).mean())
    for c in ["hv_year_high_date", "iv_year_high_date", "hv_year_low_date", "iv_year_low_date"]:
        dd = (v["date"] - v[c]).dt.days
        res[f"{c}_futura_pct"] = float(100 * (dd < 0).mean())
        res[f"{c}_mas_de_un_anio_pct"] = float(100 * (dd > 372).mean())
    return res


def saltos(v: pd.DataFrame, r) -> dict:
    res = {}
    s = v.sort_values(["act_symbol", "date"])
    for c in ["hv_current", "iv_current"]:
        x = s[c]
        res[f"{c}_cuantiles"] = x.quantile([0, .001, .01, .5, .99, .999, 1]).round(4).to_dict()
        res[f"{c}_cero"] = int((x == 0).sum())
        res[f"{c}_mayor_3"] = int((x > 3).sum())
        prev = x.groupby(s["act_symbol"]).shift(1)
        gap = s["date"].groupby(s["act_symbol"]).diff().dt.days
        lr = np.log(x.where(x > 0) / prev.where(prev > 0))
        lr = lr[gap <= 4]
        res[f"{c}_salto_log_cuantiles"] = lr.abs().quantile([.5, .9, .99, .999]).round(4).to_dict()
        res[f"{c}_saltos_mayor_x2_pct"] = float(100 * (lr.abs() > np.log(2)).mean())
        res[f"{c}_saltos_mayor_x2_n"] = int((lr.abs() > np.log(2)).sum())
        # un salto que se revierte al dia siguiente es error puntual, no cambio de regimen
        nxt = np.log(x.groupby(s["act_symbol"]).shift(-1) / x)
        rev = (lr.abs() > np.log(2)) & (np.sign(nxt.reindex(lr.index)) == -np.sign(lr)) & \
              (nxt.reindex(lr.index).abs() > np.log(1.6))
        res[f"{c}_saltos_x2_que_revierten_pct"] = float(100 * rev.sum() / max((lr.abs() > np.log(2)).sum(), 1))
        res[f"_lr_{c}"] = lr
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for ax, c in zip(axes, ["hv_current", "iv_current"]):
        lr = res.pop(f"_lr_{c}")
        ax.hist(lr.clip(-2, 2), bins=200, color="tab:blue")
        ax.set_yscale("log")
        ax.axvline(np.log(2), color="r", ls="--")
        ax.axvline(-np.log(2), color="r", ls="--", label="x2 o /2")
        ax.set_xlabel(f"log({c} hoy / fecha anterior), recortado a +-2")
        ax.set_ylabel("Filas")
        ax.set_title(f"Saltos de {c} entre fechas consecutivas")
        ax.legend()
    res["fig_saltos"] = cc.savefig(fig, "vh_saltos")
    return res


def main() -> None:
    with tracking.run("eda_calidad_vol_history", params={"seed": cc.SEED, "little_filas": 20000}) as r:
        with r.step("carga"):
            v = data.load_vol_history()
            inv = pd.read_parquet(cc.CACHE / "inventario_fecha_accion.parquet")
            r.log_data(filas=len(v), acciones=v["act_symbol"].nunique(), desde=str(v["date"].min().date()),
                       hasta=str(v["date"].max().date()))
        out = {}
        with r.step("inventario"):
            out["inventario"] = inventario(v, r)
        with r.step("patrones"):
            out["patrones"] = patrones(v, r)
        with r.step("mecanismo"):
            out["mecanismo"] = mecanismo(v, inv, r)
        with r.step("consistencia"):
            out["consistencia"] = consistencia(v, inv, r)
        with r.step("saltos"):
            out["saltos"] = saltos(v, r)
        r.log_metrics(**out)
        import json
        print(json.dumps(tracking._jsonable(out), indent=1, ensure_ascii=False)[:20000])


if __name__ == "__main__":
    main()
