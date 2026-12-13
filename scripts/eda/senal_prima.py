# Prima de volatilidad por contrato, IV del medio contra la vol realizada hasta el vencimiento y precio contra pago
# Donde estan caras y donde baratas, por moneyness, plazo, sector, tamano, VIX, reportes y liquidez, y en el tiempo
# Base completa limpia con vencimiento cumplido (agregados de senal_base), IC por bloques de vencimiento

import senal_common as sc
from senal_common import np, pd, plt

from opciones import tracking

N_BOOT = 1000
SUMS = ["n2", "y2", "p2_mid", "p2_bs_hv", "n_lr", "s_lr", "s_lr2", "n_iv_mayor"]
FNS = {
    "n": lambda s: s["n2"],
    "caro_mid": lambda s: s["p2_mid"] / s["y2"],
    "caro_bs_hv": lambda s: s["p2_bs_hv"] / s["y2"],
    "log_iv_rv": lambda s: s["s_lr"] / s["n_lr"],
    "frac_iv_mayor": lambda s: s["n_iv_mayor"] / s["n_lr"],
    "sd_log_iv_rv": lambda s: np.sqrt(s["s_lr2"] / s["n_lr"] - (s["s_lr"] / s["n_lr"]) ** 2),
}
DIMS = [("mny_bin", "base", "moneyness (OTM positivo)"), ("dte_bin", "base", "dias al vencimiento"),
        ("call_put", "base", "tipo"), ("vix_reg", "base", "regimen de VIX"), ("anio", "base", "anio"),
        ("sector", "sector", "sector"), ("size_q", "size_q", "tamano (quintil de volumen en dolares)"),
        ("spread_bin", "spread_bin", "spread relativo del contrato"),
        ("reporte_en_vida", "reporte_en_vida", "reporte inferido antes del vencimiento (ex post)"),
        ("reporte_esperado", "reporte_esperado", "reporte esperado por calendario (ex ante)")]
ORDER = {"vix_reg": sc.VIX_LABELS}


def table(cells: pd.DataFrame, group, block: str = "expiration") -> pd.DataFrame:
    rows = []
    for g, sub in cells.groupby(group, observed=True):
        bs = sub.groupby(block)[SUMS].sum()
        bs = bs[bs["n2"] > 0]
        if bs["n2"].sum() < 200:
            continue
        row = dict(zip(group, g)) if isinstance(group, list) else {"grupo": g}
        for name, fn in FNS.items():
            p, lo, hi = sc.boot_stat(bs, fn, N_BOOT)
            row[name], row[name + "_lo"], row[name + "_hi"] = p, lo, hi
        rows.append(row)
    t = pd.DataFrame(rows)
    if not isinstance(group, list) and group in ORDER:
        t = t.set_index("grupo").reindex(ORDER[group]).dropna(how="all").reset_index()
    return t


def bars(tabs: dict, stat: str, ref: float, ylabel: str, title: str, name: str) -> str:
    fig, axes = plt.subplots(2, 5, figsize=(20, 8))
    for ax, (gname, t) in zip(axes.ravel(), tabs.items()):
        x = np.arange(len(t))
        err = np.vstack([t[stat] - t[stat + "_lo"], t[stat + "_hi"] - t[stat]])
        col = np.where(t[stat] > ref, "#d62728", "#1f77b4")
        ax.bar(x, t[stat] - ref, bottom=ref, yerr=np.nan_to_num(err), color=col, capsize=2)
        ax.axhline(ref, color="k", lw=0.8)
        ax.set_xticks(x)
        ax.set_xticklabels(t["grupo"].astype(str), rotation=35, ha="right", fontsize=7)
        ax.set_title(gname, fontsize=9)
        ax.set_ylabel(ylabel, fontsize=8)
    fig.suptitle(title)
    return sc.savefig(fig, name)


def main():
    params = {"bloque": "vencimiento", "n_boot": N_BOOT, "variante": "limpio",
              "caro": "precio medio total / pago descontado total, mayor a 1 es caro",
              "prima_vol": "media de log(iv_mid / rv_hasta_venc)"}
    params["antes_test"] = sc.ANTES_TEST
    with tracking.run("eda_senal_prima" + ("_antes_test" if sc.ANTES_TEST else ""), params=params) as r:
        vix = sc.vix_table()
        with r.step("tramos"):
            tabs, cache = {}, {}
            for g, src, gname in DIMS:
                if src not in cache:
                    c = sc.load_cache(f"agg_{src}")
                    c = c[c["variante"] == "limpio"]
                    if src == "base":
                        c = sc.add_vix_regime(c, vix)
                        c["anio"] = c["date"].dt.year
                    cache[src] = c
                t = table(cache[src], g)
                sc.save_table(t, f"prima_por_{g}")
                tabs[gname] = t
                print(gname)
                print(t[["grupo", "n", "caro_mid", "caro_mid_lo", "caro_mid_hi", "caro_bs_hv", "log_iv_rv",
                         "frac_iv_mayor"]].to_string())
            base = cache["base"]
        with r.step("cruces"):
            hm = table(base, ["mny_bin", "dte_bin"])
            sc.save_table(hm, "prima_mny_dte")
            rep = table(cache["reporte_en_vida"], ["reporte_en_vida", "mny_bin"])
            sc.save_table(rep, "prima_reporte_mny")
            cp = table(base, ["call_put", "mny_bin"])
            sc.save_table(cp, "prima_tipo_mny")
            print(rep.to_string())
            print(cp[["call_put", "mny_bin", "n", "caro_mid", "caro_mid_lo", "caro_mid_hi", "log_iv_rv"]].to_string())
        with r.step("tiempo"):
            b = base.assign(mes=base["date"].dt.to_period("M").dt.to_timestamp())
            tm = table(b, "mes")
            tm = tm.rename(columns={"grupo": "mes"})
            vm = vix.assign(mes=vix["date"].dt.to_period("M").dt.to_timestamp()).groupby("mes")["vixcls"].mean()
            tm["vix"] = tm["mes"].map(vm)
            sc.save_table(tm, "prima_mensual")
            tma = tm.dropna(subset=["caro_mid"])
            rho_v = float(pd.Series(tma["caro_mid"]).corr(tma["vix"], method="spearman"))
            rho_l = float(pd.Series(tma["log_iv_rv"]).corr(tma["vix"], method="spearman"))
            frac_caro = float((tma["caro_mid_lo"] > 1).mean())
            frac_barato = float((tma["caro_mid_hi"] < 1).mean())
            r.log_metrics(spearman_mensual_caro_vix=rho_v, spearman_mensual_logivrv_vix=rho_l,
                          frac_meses_caro_significativo=frac_caro, frac_meses_barato_significativo=frac_barato)
        with r.step("figuras"):
            f1 = bars(tabs, "caro_mid", 1.0, "precio / pago", "Precio de mercado sobre pago real "
                      "(rojo es cara, azul barata, IC 95% por bloques de vencimiento)", "prima_precio_pago_tramos")
            f2 = bars(tabs, "log_iv_rv", 0.0, "media de log(IV / vol realizada)",
                      "Prima de volatilidad, IV del medio contra vol realizada hasta el vencimiento",
                      "prima_vol_tramos")
            fig, axes = plt.subplots(1, 2, figsize=(14, 4.8))
            for ax, st, ttl, ref in ((axes[0], "caro_mid", "precio / pago (mercado), color en log", 1.0),
                                     (axes[1], "log_iv_rv", "media de log(IV / vol realizada)", 0.0)):
                pv = hm.pivot(index="mny_bin", columns="dte_bin", values=st).reindex(
                    index=sc.MNY_LABELS, columns=sc.DTE_LABELS).dropna(how="all").dropna(axis=1, how="all")
                # el cociente se colorea en log para que un extremo no apague el resto
                col = np.log(pv.to_numpy()) if ref == 1.0 else pv.to_numpy()
                v = min(np.nanmax(np.abs(col)), 1.0)
                im = ax.imshow(col, cmap="RdBu_r", vmin=-v, vmax=v, aspect="auto")
                for i in range(pv.shape[0]):
                    for j in range(pv.shape[1]):
                        val = pv.to_numpy()[i, j]
                        if np.isfinite(val):
                            ax.text(j, i, f"{val:.2f}", ha="center", va="center", fontsize=8)
                ax.set_xticks(range(pv.shape[1]))
                ax.set_xticklabels(pv.columns, rotation=30)
                ax.set_yticks(range(pv.shape[0]))
                ax.set_yticklabels(pv.index)
                ax.set_xlabel("dias al vencimiento")
                ax.set_title(ttl)
                ax.grid(False)
                fig.colorbar(im, ax=ax)
            fig.suptitle("Donde estan caras (rojo) y baratas (azul), moneyness por plazo")
            f3 = sc.savefig(fig, "prima_mapa")
            fig, ax = plt.subplots(2, 1, figsize=(13, 7), sharex=True)
            ax[0].fill_between(tm["mes"], tm["caro_mid_lo"], tm["caro_mid_hi"], alpha=0.3)
            ax[0].plot(tm["mes"], tm["caro_mid"], label="precio / pago")
            ax[0].axhline(1, color="k", lw=0.8)
            ax[0].set_ylabel("precio / pago")
            ax[0].set_yscale("log")
            a2 = ax[0].twinx()
            a2.plot(tm["mes"], tm["vix"], color="gray", lw=0.8, label="VIX")
            a2.set_ylabel("VIX medio del mes")
            ax[0].set_title("Precio de mercado sobre pago real por mes de cotizacion (IC 95%)")
            ax[1].fill_between(tm["mes"], tm["log_iv_rv_lo"], tm["log_iv_rv_hi"], alpha=0.3, color="C2")
            ax[1].plot(tm["mes"], tm["log_iv_rv"], color="C2")
            ax[1].axhline(0, color="k", lw=0.8)
            ax[1].set_ylabel("media de log(IV / vol realizada)")
            ax[1].set_title("Prima de volatilidad por mes")
            ax[1].set_xlabel("mes de la cotizacion")
            f4 = sc.savefig(fig, "prima_tiempo")
        r.log_data(figuras=[f1, f2, f3, f4], meses=len(tm))
        print(tm[["mes", "n", "caro_mid", "caro_mid_lo", "caro_mid_hi", "log_iv_rv", "vix"]].to_string())
        print(rho_v, rho_l, frac_caro, frac_barato)


if __name__ == "__main__":
    main()
