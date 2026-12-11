# Insights 6, 7 y 8, estructura de plazo invertida y skew extremo, microestructura, calls contra puts y paridad
# Muestra de 4% en el universo, vencimientos hasta 2025-06-30 (feat_muestra de ins_features)

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

import ins_common as ic  # noqa: E402
import senal_common as sc  # noqa: E402
from ins_common import np, pd, plt  # noqa: E402

from opciones import tracking  # noqa: E402

SENALES = ["log_iv_hv_prev", "log_atm_prev", "log_hv", "log_atm_hv_prev", "pos_sonrisa_prev", "raiz_T", "otm",
           "skew_prev", "pend_plazo_prev", "spread_atm_prev", "frac_bid_cero_prev", "log_dolar_vol", "frec_saltos",
           "reporte_esperado", "atm_vs_media60", "paridad_prev", "enc_otm_12m", "enc_mid_12m", "frac_nh"]


def grupo(g: pd.DataFrame) -> dict:
    bl = g.assign(n=1.0, e_m=(g["p_mid"] - g["y"]) ** 2, e_b=(g["p_bs_hv"] - g["y"]) ** 2).groupby("expiration")[
        ["p_mid", "p_bs_hv", "p_bid", "p_ask", "y", "e_m", "e_b", "n"]].sum()
    out = {"filas": len(g), "vencimientos": len(bl)}
    for k, c in (("mercado", "p_mid"), ("bs_hv", "p_bs_hv"), ("bid", "p_bid"), ("ask", "p_ask")):
        p, lo, hi = sc.boot_stat(bl, lambda t, c=c: t[c] / t["y"], n_boot=400)
        out[k], out[k + "_lo"], out[k + "_hi"] = p, lo, hi
    p, lo, hi = sc.boot_stat(bl, lambda t: 1 - t["e_m"] / t["e_b"], n_boot=400)
    out["mejora_mercado"], out["mj_lo"], out["mj_hi"] = p, lo, hi
    return out


def por_grupos(df, col, etiqueta, tipo=True) -> pd.DataFrame:
    rows = []
    for k, g in df.dropna(subset=[col]).groupby(col, observed=True):
        rows.append({"senal": etiqueta, "valor": str(k), "tipo": "todas", **grupo(g)})
        if tipo:
            for t, gg in g.groupby("es_call"):
                rows.append({"senal": etiqueta, "valor": str(k), "tipo": "call" if t else "put", **grupo(gg)})
    return pd.DataFrame(rows)


def estabilidad(df, col) -> str:
    # anios donde el grupo 1 es mas caro (mercado) que el grupo 0
    n, tot = 0, 0
    for _, g in df.dropna(subset=[col]).groupby("anio"):
        a, b = g[g[col] == 1], g[g[col] == 0]
        if len(a) < 2000:
            continue
        tot += 1
        n += int(a["p_mid"].sum() / a["y"].sum() > b["p_mid"].sum() / b["y"].sum())
    return f"{n} de {tot}"


def main():
    with tracking.run("eda_ins_senales", params={"muestra": "4% semilla 42", "corte": str(ic.CORTE.date())}) as r:
        df = pd.read_parquet(ic.cache_path("feat_muestra"))
        r.log_data(filas=len(df))
        with r.step("superficie"):
            t6 = pd.concat([por_grupos(df, "invertida", "plazo invertido"), por_grupos(df, "skew_extremo", "skew sobre p90"),
                            por_grupos(df, "skew_bajo", "skew bajo p10")])
            # interaccion con moneyness, OTM puts
            d2 = df[(df["otm"] > 0.03)]
            t6b = pd.concat([por_grupos(d2, "invertida", "plazo invertido, OTM"), por_grupos(d2, "skew_extremo", "skew sobre p90, OTM")])
            t6 = pd.concat([t6, t6b])
            ic.save_table(t6, "sup_grupos")
            est = {c: estabilidad(df, c) for c in ("invertida", "skew_extremo", "skew_bajo")}
            print(t6[["senal", "valor", "tipo", "filas", "mercado", "mercado_lo", "mercado_hi", "bs_hv", "mejora_mercado",
                      "mj_lo", "mj_hi"]].round(3).to_string(index=False))
            print("estabilidad", est, "frac invertida", round(df["invertida"].mean(), 3), "frac skew p90",
                  round(df["skew_extremo"].mean(), 3))
            rho = {}
            for c in ("pend_plazo_prev", "skew_prev"):
                for obj in ("res_m", "res_bs"):
                    rho[f"{c}_{obj}"] = ic.spearman_block(df[c], df[obj], df["expiration"])[:3]
            # skew relativo a la propia historia, continuo
            df["skew_rel_hist"] = df["skew_prev"] - df["skew_p90_hist"]
            for obj in ("res_m", "res_bs"):
                rho[f"skew_rel_hist_{obj}"] = ic.spearman_block(df["skew_rel_hist"], df[obj], df["expiration"])[:3]
            print({k: np.round(v, 4) for k, v in rho.items()})
            r.log_metrics(**{f"rho_{k}": float(v[0]) for k, v in rho.items()}, **{f"estab_{k}": v for k, v in est.items()})
        with r.step("microestructura"):
            df["precio_bin"] = pd.cut(df["mid"], [0, 0.5, 1, 3, 10, np.inf], labels=["0.10 a 0.50", "0.50 a 1", "1 a 3", "3 a 10", "mas de 10"])
            df["spread_bin"] = pd.cut(df["spread_rel"], sc.SPREAD_EDGES, labels=sc.SPREAD_LABELS)
            t7 = pd.concat([pd.DataFrame([{"senal": "todo", "valor": "todo", "tipo": "todas", **grupo(df)}]),
                            por_grupos(df, "spread_bin", "spread", tipo=False),
                            por_grupos(df, "precio_bin", "precio del medio", tipo=False),
                            por_grupos(df, "mny_bin", "moneyness", tipo=False)])
            # parte de la sobreprima que es medio spread
            t7["sobreprima_mid"] = t7["mercado"] - 1
            t7["medio_spread_sobre_pago"] = (t7["ask"] - t7["bid"]) / 2
            ic.save_table(t7, "micro_grupos")
            print(t7[["senal", "valor", "filas", "mercado", "bid", "bid_lo", "bid_hi", "ask", "bs_hv", "medio_spread_sobre_pago"]]
                  .round(3).to_string(index=False))
            # dentro de cada tramo de moneyness, quitando spread mayor a 15%
            liq = df[df["spread_rel"] <= 0.15]
            t7b = por_grupos(liq, "mny_bin", "moneyness, spread hasta 15%", tipo=False)
            ic.save_table(t7b, "micro_liquidas")
            print(t7b[["valor", "filas", "mercado", "bid", "ask", "bs_hv"]].round(3).to_string(index=False))
            fig, ax = plt.subplots(1, 2, figsize=(12, 4))
            for a, (s, tit) in zip(ax, (("spread", "por spread relativo"), ("moneyness", "por moneyness"))):
                t = t7[t7["senal"] == s]
                x = np.arange(len(t))
                for k, c, lab in (("ask", "#d62728", "ask (paga un comprador)"), ("mercado", "#1f77b4", "medio"),
                                  ("bid", "#2ca02c", "bid (cobra un vendedor)"), ("bs_hv", "#555555", "BS con HV")):
                    a.plot(x, t[k], marker="o", color=c, label=lab)
                a.axhline(1, color="k", lw=0.8)
                a.set_xticks(x, t["valor"], rotation=20)
                a.set_yscale("log")
                a.set_ylabel("precio total / pago total (log)")
                a.set_title(f"Comprador y vendedor reales, {tit}")
            ax[0].legend(fontsize=8)
            ic.savefig(fig, "micro_bid_ask")
            tot = t7.iloc[0]
            r.log_metrics(ratio_mid=tot["mercado"], ratio_bid=tot["bid"], ratio_ask=tot["ask"])
        with r.step("call_put"):
            rows = []
            for c in SENALES:
                for t, g in df.groupby("es_call"):
                    for obj in ("res_m", "res_bs"):
                        p, lo, hi, n = ic.spearman_block(g[c], g[obj], g["expiration"], n_boot=200)
                        rows.append({"senal": c, "tipo": "call" if t else "put", "objetivo": obj, "rho": p, "lo": lo, "hi": hi, "n": n})
            t8 = pd.DataFrame(rows)
            ic.save_table(t8, "callput_spearman")
            pv = t8.pivot_table(index="senal", columns=["objetivo", "tipo"], values="rho")
            print(pv.round(3).to_string())
            # suma de |rho| como medida gruesa de cuanta senal tiene cada tipo
            print(t8.assign(a=t8["rho"].abs()).groupby(["objetivo", "tipo"])["a"].agg(["sum", "max"]).round(3))
            # paridad por quintiles y tipo
            q = df.groupby("date")["paridad_prev"].rank(pct=True).pipe(lambda s: np.ceil(s * 5))
            par = por_grupos(df.assign(q_paridad=q), "q_paridad", "quintil de IV call menos IV put anterior")
            ic.save_table(par, "paridad_contrato")
            print(par[["valor", "tipo", "filas", "mercado", "mercado_lo", "mercado_hi", "bs_hv", "mejora_mercado"]].round(3).to_string(index=False))
            fig, ax = plt.subplots(figsize=(6, 4))
            for t, c in (("call", "#1f77b4"), ("put", "#d62728")):
                p = par[par["tipo"] == t]
                ax.errorbar(p["valor"].astype(float), p["mercado"], yerr=[p["mercado"] - p["mercado_lo"], p["mercado_hi"] - p["mercado"]],
                            marker="o", capsize=3, color=c, label=t)
            ax.axhline(1, color="k", lw=0.8)
            ax.set_xlabel("quintil de IV call menos IV put (cotizacion anterior)")
            ax.set_ylabel("precio de mercado / pago")
            ax.set_title("La paridad anterior separa calls y puts caros")
            ax.legend()
            ic.savefig(fig, "paridad_quintiles")


if __name__ == "__main__":
    main()
