# Rivales contra el pago real, sesgo, error cuadratico y absoluto normalizados por spot, por tramos
# Base completa con vencimiento cumplido (agregados de senal_base), calibracion sobre la muestra
# IC por bootstrap de bloques de vencimiento, comparaciones pareadas por vencimiento con stats.paired_compare

import senal_common as sc
from senal_common import np, pd, plt

from opciones import stats, tracking

N_BOOT = 1000
SUMS3 = ["n3", "y3", "yy3"] + [f"{p}_{k}" for k in sc.RIVALS for p in ("p3", "e2", "ea")]


def fns3():
    out = {"n": lambda s: s["n3"]}
    for k in sc.RIVALS:
        out[f"sesgo_{k}"] = (lambda k: lambda s: s[f"p3_{k}"] / s["y3"])(k)
        out[f"rmse_{k}"] = (lambda k: lambda s: 100 * np.sqrt(s[f"e2_{k}"] / s["n3"]))(k)
        out[f"mae_{k}"] = (lambda k: lambda s: 100 * s[f"ea_{k}"] / s["n3"])(k)
        out[f"r2_{k}"] = (lambda k: lambda s: 1 - s[f"e2_{k}"] / (s["yy3"] - s["y3"] ** 2 / s["n3"]))(k)
        if k != "bs_hv":
            out[f"skill_{k}"] = (lambda k: lambda s: 1 - s[f"e2_{k}"] / s["e2_bs_hv"])(k)
    out["skill_mid_vs_ivprev"] = lambda s: 1 - s["e2_mid"] / s["e2_bs_iv_prev"]
    return out


def group_table(cells: pd.DataFrame, group: str | None, block: str = "expiration") -> pd.DataFrame:
    rows = []
    it = [("total", cells)] if group is None else cells.groupby(group, observed=True)
    fns = fns3()
    for g, sub in it:
        bs = sub.groupby(block)[SUMS3].sum()
        bs = bs[bs["n3"] > 0]
        if bs["n3"].sum() < 100:
            continue
        row = {"grupo": g if group else "total"}
        for name, fn in fns.items():
            p, lo, hi = sc.boot_stat(bs, fn, N_BOOT)
            row[name], row[name + "_lo"], row[name + "_hi"] = p, lo, hi
        row["bloques"] = len(bs)
        rows.append(row)
    return pd.DataFrame(rows)


def paired_by_block(cells: pd.DataFrame, block: str = "expiration") -> dict:
    bs = cells.groupby(block)[SUMS3].sum()
    bs = bs[bs["n3"] >= 50]
    mse = {k: bs[f"e2_{k}"] / bs["n3"] for k in sc.RIVALS}
    out = {}
    for a, b in (("bs_hv", "bs_iv_prev"), ("bs_hv", "mid"), ("bs_iv_prev", "mid")):
        pc = stats.paired_compare(mse[a].to_numpy(), mse[b].to_numpy(), n_boot=2000, n_perm=20000)
        out[f"{b}_vs_{a}"] = {"n_bloques": pc.n, "mse_a": pc.mean_a, "mse_b": pc.mean_b,
                              "dif_media": pc.mean_diff.to_dict(), "dif_mediana": pc.median_diff.to_dict(),
                              "gana_b": pc.wins_b, "pierde_b": pc.losses_b,
                              "wilcoxon_p": pc.wilcoxon.p_value, "rank_biserial": pc.wilcoxon.effect,
                              "dz": pc.paired_t.effect}
    return out


def calibration(s: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for k in sc.RIVALS:
        p = s[f"p_{k}"].to_numpy(float)
        q = pd.qcut(p, 10, labels=False, duplicates="drop")
        d = pd.DataFrame({"q": q, "p": p, "y": s["y"].to_numpy(float), "b": s["expiration"].to_numpy(),
                          "n": 1.0})
        for qq, sub in d.groupby("q"):
            bs = sub.groupby("b")[["p", "y", "n"]].sum()
            yp, ylo, yhi = sc.boot_stat(bs, lambda t: t["y"] / t["n"], N_BOOT)
            rows.append({"rival": k, "decil": int(qq) + 1, "precio_medio": bs["p"].sum() / bs["n"].sum(),
                         "pago_medio": yp, "pago_lo": ylo, "pago_hi": yhi, "n": int(bs["n"].sum())})
        # pendiente de calibracion, MCO de y sobre p con IC por bloques
        bs = d.assign(pp=d["p"] ** 2, py=d["p"] * d["y"]).groupby("b")[["n", "p", "y", "pp", "py"]].sum()
        slope = lambda t: (t["py"] - t["p"] * t["y"] / t["n"]) / (t["pp"] - t["p"] ** 2 / t["n"])  # noqa: E731
        sp, slo, shi = sc.boot_stat(bs, slope, N_BOOT)
        rows.append({"rival": k, "decil": 0, "precio_medio": np.nan, "pago_medio": sp, "pago_lo": slo,
                     "pago_hi": shi, "n": len(d)})
    return pd.DataFrame(rows)


def plot_groups(tabs: dict, stat: str, ylabel: str, title: str, name: str, ref: float, rivals) -> str:
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    for ax, (gname, t) in zip(axes.ravel(), tabs.items()):
        x = np.arange(len(t))
        w = 0.8 / len(rivals)
        for i, k in enumerate(rivals):
            col = f"{stat}_{k}"
            if col not in t:
                continue
            err = np.vstack([t[col] - t[col + "_lo"], t[col + "_hi"] - t[col]])
            ax.bar(x + (i - (len(rivals) - 1) / 2) * w, t[col], w, yerr=np.nan_to_num(err), capsize=2,
                   color=sc.COLORS[k], label=sc.RIVAL_NAMES[k])
        ax.axhline(ref, color="k", lw=0.8)
        ax.set_xticks(x)
        ax.set_xticklabels(t["grupo"].astype(str), rotation=30, ha="right", fontsize=8)
        ax.set_title(gname)
        ax.set_ylabel(ylabel)
    axes.ravel()[0].legend(fontsize=8)
    fig.suptitle(title)
    return sc.savefig(fig, name)


def main():
    params = {"bloque": "vencimiento", "n_boot": N_BOOT, "conjunto": "filas con los tres rivales definidos",
              "variantes": ["limpio", "todo"]}
    params["antes_test"] = sc.ANTES_TEST
    with tracking.run("eda_senal_rivales" + ("_antes_test" if sc.ANTES_TEST else ""), params=params) as r:
        with r.step("cargar"):
            base = sc.load_cache("agg_base")
            sect = sc.load_cache("agg_sector")
            vix = sc.vix_table()
            base = sc.add_vix_regime(base, vix)
            base["anio"] = base["date"].dt.year
            samp = sc.load_cache("muestra")
        out = {}
        with r.step("global"):
            glob = []
            for v in ("limpio", "todo"):
                t = group_table(base[base["variante"] == v], None)
                t["variante"] = v
                glob.append(t)
            glob = pd.concat(glob, ignore_index=True)
            sc.save_table(glob, "riv_global")
            out["global"] = glob
            r.log_metrics(**{f"{c}_{v}": float(glob.loc[glob["variante"] == v, c].iloc[0])
                             for v in ("limpio", "todo") for c in glob.columns
                             if c.startswith(("sesgo_", "rmse_", "skill_", "r2_")) and not c.endswith(("_lo", "_hi"))})
        with r.step("tramos"):
            lim = base[base["variante"] == "limpio"]
            tabs = {}
            for g, gname in (("mny_bin", "moneyness (OTM positivo)"), ("dte_bin", "dias al vencimiento"),
                             ("call_put", "tipo"), ("anio", "anio de la cotizacion"), ("vix_reg", "regimen de VIX")):
                t = group_table(lim, g)
                if g == "vix_reg":
                    t["_o"] = t["grupo"].map({l: i for i, l in enumerate(sc.VIX_LABELS)})
                    t = t.sort_values("_o").drop(columns="_o")
                tabs[gname] = t.reset_index(drop=True)
                sc.save_table(t, f"riv_por_{g}")
            ts = group_table(sect[sect["variante"] == "limpio"], "sector")
            ts = ts.sort_values("sesgo_mid")
            tabs["sector"] = ts.reset_index(drop=True)
            sc.save_table(ts, "riv_por_sector")
            # sensibilidad, todo contra limpio por moneyness
            tt = group_table(base[base["variante"] == "todo"], "mny_bin")
            sc.save_table(tt, "riv_por_mny_bin_todo")
        with r.step("pareadas"):
            pares = {v: paired_by_block(base[base["variante"] == v]) for v in ("limpio", "todo")}
            pares_fecha = paired_by_block(lim, "date")
            r.log_metrics(pareadas=pares, pareadas_por_fecha=pares_fecha)
        with r.step("calibracion"):
            s = sc.derive(samp.assign(evento_corporativo=np.where(samp["evento"], "x", "")))
            s = s[s["limpio"]]
            s = s[np.isfinite(s[["y", *[f"p_{k}" for k in sc.RIVALS]]]).all(axis=1)]
            cal = calibration(s)
            sc.save_table(cal, "riv_calibracion")
        with r.step("figuras"):
            f1 = plot_groups(tabs, "sesgo", "precio total / pago total", "Sesgo de cada rival contra el pago real "
                             "(1 es insesgado, mayor a 1 cobra de mas)", "riv_sesgo_tramos", 1.0, sc.RIVALS)
            f2 = plot_groups(tabs, "skill", "1 - ECM / ECM de BS con HV",
                             "Mejora en error cuadratico sobre BS con HV (positivo es mejor)", "riv_skill_tramos", 0.0,
                             ["mid", "bs_iv_prev"])
            fig, axes = plt.subplots(1, 3, figsize=(15, 4.8))
            for ax, k in zip(axes, sc.RIVALS):
                c = cal[(cal["rival"] == k) & (cal["decil"] > 0)]
                ax.errorbar(c["precio_medio"] * 100, c["pago_medio"] * 100,
                            yerr=[(c["pago_medio"] - c["pago_lo"]) * 100, (c["pago_hi"] - c["pago_medio"]) * 100],
                            fmt="o-", color=sc.COLORS[k], capsize=3)
                lim_ = [c["precio_medio"].min() * 80, c["precio_medio"].max() * 120]
                ax.plot(lim_, lim_, "k--", lw=0.8)
                ax.set_xscale("log")
                ax.set_yscale("log")
                sl = cal[(cal["rival"] == k) & (cal["decil"] == 0)].iloc[0]
                ax.set_title(f"{sc.RIVAL_NAMES[k]}, pendiente {sl['pago_medio']:.2f}")
                ax.set_xlabel("precio predicho medio (% del spot)")
                ax.set_ylabel("pago real medio (% del spot)")
            fig.suptitle("Calibracion por deciles del precio, muestra 4% limpia (IC 95% por bloques de vencimiento)")
            f3 = sc.savefig(fig, "riv_calibracion")
        r.log_data(filas_comunes_limpio=float(glob.loc[glob["variante"] == "limpio", "n"].iloc[0]),
                   filas_comunes_todo=float(glob.loc[glob["variante"] == "todo", "n"].iloc[0]),
                   filas_calibracion=len(s), figuras=[f1, f2, f3])
        print(glob.T.to_string())
        for g, t in tabs.items():
            print(g)
            print(t[["grupo", "n", "sesgo_mid", "sesgo_bs_hv", "sesgo_bs_iv_prev", "rmse_mid", "rmse_bs_hv",
                     "rmse_bs_iv_prev", "skill_mid", "skill_bs_iv_prev", "skill_mid_vs_ivprev"]].to_string())
        print(tt[["grupo", "n", "sesgo_mid", "sesgo_bs_hv", "sesgo_bs_iv_prev", "skill_mid", "skill_bs_iv_prev"]])
        print(cal.to_string())
        import json
        print(json.dumps(pares, indent=1, default=str)[:4000])
        print(json.dumps(pares_fecha, indent=1, default=str)[:2000])


if __name__ == "__main__":
    main()
