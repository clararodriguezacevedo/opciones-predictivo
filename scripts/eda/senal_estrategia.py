# Estrategia ingenua como motivacion, vender las opciones con IV alta respecto de la HV y comprar las de IV baja
# P&L contra el pago real descontado, por unidad de spot, con y sin costo de cruzar el spread, con y sin cobertura
# estatica en delta (delta de la fuente al abrir), por decil de la senal dentro de cada fecha y por anio
# Base completa limpia, DTE 7 a 60, |otm| <= 0.30, mid >= 0.10 (carteras de senal_base), IC por bloques de vencimiento

import senal_common as sc
from senal_common import np, pd, plt

from opciones import tracking

N_BOOT = 1000
SIGNAL_NAMES = {"iv_hv_prev": "log(IV anterior / HV)", "iv_hv_hoy": "log(IV de hoy / HV)"}


def decile_table(c: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    rows = []
    for key, sub in c.groupby(by, observed=True):
        bs = sub.groupby("expiration")[["n", "pl_mid", "pl_ask", "pl_bid", "pl_mid_h", "pl_ask_h", "pl_bid_h",
                                         "prima"]].sum()
        row = dict(zip(by, key if isinstance(key, tuple) else (key,)))
        row["n"] = bs["n"].sum()
        for col in ("pl_mid", "pl_ask", "pl_bid", "pl_mid_h"):
            p, lo, hi = sc.boot_stat(bs, lambda t, col=col: 100 * t[col] / t["n"], N_BOOT)
            row[col], row[col + "_lo"], row[col + "_hi"] = p, lo, hi
        row["pl_mid_sobre_prima"] = bs["pl_mid"].sum() / bs["prima"].sum()
        rows.append(row)
    return pd.DataFrame(rows)


def long_short(c: pd.DataFrame, by: list[str] | None) -> pd.DataFrame:
    # compra el decil 1 y vende el 10, promedio por contrato de cada pata, en % del spot
    rows = []
    it = [(("total",), c)] if not by else c.groupby(by, observed=True)
    for key, sub in it:
        piv = sub[sub["decil"].isin([1, 10])].groupby(["expiration", "decil"])[
            ["n", "pl_mid", "pl_ask", "pl_bid", "pl_mid_h", "pl_ask_h", "pl_bid_h"]].sum().unstack("decil").fillna(0)
        piv.columns = [f"{a}_{b}" for a, b in piv.columns]
        if "n_1" not in piv or "n_10" not in piv:
            continue
        row = dict(zip(by or ["grupo"], key if isinstance(key, tuple) else (key,)))
        fns = {
            "ls_medio": lambda t: 100 * (t["pl_mid_1"] / t["n_1"] - t["pl_mid_10"] / t["n_10"]),
            "ls_spread": lambda t: 100 * (t["pl_ask_1"] / t["n_1"] + t["pl_bid_10"] / t["n_10"]),
            "ls_medio_cubierto": lambda t: 100 * (t["pl_mid_h_1"] / t["n_1"] - t["pl_mid_h_10"] / t["n_10"]),
            "ls_spread_cubierto": lambda t: 100 * (t["pl_ask_h_1"] / t["n_1"] + t["pl_bid_h_10"] / t["n_10"]),
            "solo_venta_d10_medio": lambda t: -100 * t["pl_mid_10"] / t["n_10"],
            "solo_venta_d10_bid_cubierto": lambda t: 100 * t["pl_bid_h_10"] / t["n_10"],
        }
        for name, fn in fns.items():
            p, lo, hi = sc.boot_stat(piv, fn, N_BOOT)
            row[name], row[name + "_lo"], row[name + "_hi"] = p, lo, hi
        row["contratos"] = piv["n_1"].sum() + piv["n_10"].sum()
        rows.append(row)
    return pd.DataFrame(rows)


def main():
    params = {"universo": "limpio, DTE 7 a 60, |otm| <= 0.30, mid >= 0.10", "deciles": "dentro de cada fecha",
              "cobertura": "estatica, delta de la fuente al abrir, hasta el vencimiento", "n_boot": N_BOOT,
              "bloque": "vencimiento"}
    params["antes_test"] = sc.ANTES_TEST
    with tracking.run("eda_senal_estrategia" + ("_antes_test" if sc.ANTES_TEST else ""), params=params) as r:
        c = sc.load_cache("estrategia")
        c["anio"] = c["date"].dt.year
        with r.step("deciles"):
            dec = decile_table(c, ["senal", "decil"])
            dec_cp = decile_table(c, ["senal", "call_put", "decil"])
            sc.save_table(dec, "est_deciles")
            sc.save_table(dec_cp, "est_deciles_tipo")
            print(dec.to_string())
        with r.step("largo_corto"):
            ls = long_short(c, ["senal"])
            ls_y = long_short(c, ["senal", "anio"])
            ls_cp = long_short(c, ["senal", "call_put"])
            sc.save_table(ls, "est_largo_corto")
            sc.save_table(ls_y, "est_largo_corto_anual")
            sc.save_table(ls_cp, "est_largo_corto_tipo")
            print(ls.T.to_string())
            print(ls_y[["senal", "anio", "ls_medio", "ls_medio_lo", "ls_medio_hi", "ls_spread", "ls_medio_cubierto",
                        "ls_medio_cubierto_lo", "ls_medio_cubierto_hi", "ls_spread_cubierto"]].to_string())
            print(ls_cp.T.to_string())
        with r.step("serie"):
            # retorno por fecha de apertura, cartera larga D1 y corta D10 con igual peso por contrato
            g = c[c["decil"].isin([1, 10])].groupby(["senal", "date", "decil"])[["n", "pl_mid_h", "pl_ask_h",
                                                                                  "pl_bid_h"]].sum()
            g = g.unstack("decil")
            ser = pd.DataFrame({
                "ls_medio_cubierto": 100 * (g[("pl_mid_h", 1)] / g[("n", 1)] - g[("pl_mid_h", 10)] / g[("n", 10)]),
                "ls_spread_cubierto": 100 * (g[("pl_ask_h", 1)] / g[("n", 1)] + g[("pl_bid_h", 10)] / g[("n", 10)]),
            }).reset_index()
            ratio = ser.groupby("senal")[["ls_medio_cubierto", "ls_spread_cubierto"]].agg(
                lambda x: x.mean() / x.std())
            r.log_metrics(media_sobre_desvio_por_fecha=ratio.to_dict(),
                          largo_corto=ls.set_index("senal").to_dict("index"))
        with r.step("figuras"):
            figs = []
            fig, axes = plt.subplots(1, 2, figsize=(14, 4.8))
            for ax, sname in zip(axes, SIGNAL_NAMES):
                d = dec[dec["senal"] == sname]
                for col, lab in (("pl_mid", "comprar al medio"), ("pl_mid_h", "comprar al medio, con cobertura delta"),
                                 ("pl_ask", "comprar al ask")):
                    ax.errorbar(d["decil"], d[col], yerr=[d[col] - d[col + "_lo"], d[col + "_hi"] - d[col]],
                                fmt="o-", capsize=2, label=lab)
                ax.axhline(0, color="k", lw=0.8)
                ax.set_xlabel(f"decil de {SIGNAL_NAMES[sname]} dentro de la fecha")
                ax.set_ylabel("P&L medio de comprar la opcion (% del spot)")
                ax.set_title(SIGNAL_NAMES[sname])
            axes[0].legend(fontsize=8)
            fig.suptitle("Pago real menos precio por decil de la senal (positivo, la opcion estaba barata)")
            figs.append(sc.savefig(fig, "est_deciles"))
            fig, axes = plt.subplots(1, 2, figsize=(14, 4.8), sharey=True)
            for ax, sname in zip(axes, SIGNAL_NAMES):
                d = ls_y[ls_y["senal"] == sname]
                x = np.arange(len(d))
                for i, (col, lab) in enumerate((("ls_medio", "al medio"), ("ls_spread", "cruzando el spread"),
                                                ("ls_medio_cubierto", "al medio, cubierto"),
                                                ("ls_spread_cubierto", "spread, cubierto"))):
                    ax.bar(x + (i - 1.5) * 0.2, d[col], 0.2, yerr=[d[col] - d[col + "_lo"], d[col + "_hi"] - d[col]],
                           capsize=1.5, label=lab)
                ax.set_xticks(x)
                ax.set_xticklabels(d["anio"])
                ax.axhline(0, color="k", lw=0.8)
                ax.set_title(f"compra D1 y vende D10 de {SIGNAL_NAMES[sname]}")
                ax.set_ylabel("P&L por par de contratos (% del spot)")
            axes[0].legend(fontsize=8)
            fig.suptitle("Estrategia ingenua por anio, IC 95% por bloques de vencimiento")
            figs.append(sc.savefig(fig, "est_anual"))
            fig, ax = plt.subplots(figsize=(13, 4.5))
            for sname in SIGNAL_NAMES:
                d = ser[ser["senal"] == sname].set_index("date")
                ax.plot(d.index, d["ls_spread_cubierto"].rolling(20, min_periods=5).mean(),
                        label=f"{SIGNAL_NAMES[sname]}, cruzando el spread y cubierto")
            ax.axhline(0, color="k", lw=0.8)
            ax.set_ylabel("media movil de 20 fechas (% del spot)")
            ax.set_xlabel("fecha de apertura")
            ax.set_title("P&L largo D1 corto D10 por fecha de apertura")
            ax.legend(fontsize=8)
            figs.append(sc.savefig(fig, "est_serie"))
        r.log_data(filas=float(c["n"].sum() / 2), figuras=figs)


if __name__ == "__main__":
    main()
