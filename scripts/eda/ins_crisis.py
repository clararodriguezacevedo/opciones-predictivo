# Insight 5, crisis y cambios de regimen (marzo 2020, 2022, abril 2025)
# Base completa del universo (celdas de ins_base) y superficie de senal_base, vencimientos hasta 2025-06-30

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

import ins_common as ic  # noqa: E402
import senal_common as sc  # noqa: E402
from ins_common import np, pd, plt  # noqa: E402

from opciones import tracking  # noqa: E402

EPISODIOS = {
    "COVID 2020": ("2020-02-20", "2020-03-23"),
    "bajista 2022": ("2022-01-03", "2022-10-12"),
    "aranceles 2025": ("2025-04-02", "2025-04-21"),
}
FASES = [("antes", -60, 0), ("durante", 0, None), ("despues 0 a 30", None, 30), ("despues 30 a 90", None, 90)]


def fase_mask(d: pd.Series, ini, fin, fase) -> np.ndarray:
    ini, fin = pd.Timestamp(ini), pd.Timestamp(fin)
    if fase == "antes":
        return ((d >= ini - pd.Timedelta(days=60)) & (d < ini)).to_numpy()
    if fase == "durante":
        return ((d >= ini) & (d <= fin)).to_numpy()
    if fase == "despues 0 a 30":
        return ((d > fin) & (d <= fin + pd.Timedelta(days=30))).to_numpy()
    return ((d > fin + pd.Timedelta(days=30)) & (d <= fin + pd.Timedelta(days=90))).to_numpy()


def resumen(g: pd.DataFrame) -> dict:
    bl = g.groupby("expiration")[["mid", "bs", "y", "e2_mid", "e2_bs", "n"]].sum()
    rm = sc.boot_stat(bl, lambda t: t["mid"] / t["y"], n_boot=500)
    rb = sc.boot_stat(bl, lambda t: t["bs"] / t["y"], n_boot=500)
    mj = sc.boot_stat(bl, lambda t: 1 - t["e2_mid"] / t["e2_bs"], n_boot=500)
    return {"filas": float(g["n"].sum()), "vencimientos": len(bl), "mercado": rm[0], "m_lo": rm[1], "m_hi": rm[2],
            "bs_hv": rb[0], "b_lo": rb[1], "b_hi": rb[2], "mejora_mercado": mj[0], "mj_lo": mj[1], "mj_hi": mj[2]}


def main():
    params = {"episodios": EPISODIOS, "corte_vencimiento": str(ic.CORTE.date())}
    with tracking.run("eda_ins_crisis", params=params) as r:
        with r.step("cargar"):
            C = ic.load_cache("celdas")
            C["date"] = C["date"].astype("datetime64[ns]")
            C["expiration"] = C["expiration"].astype("datetime64[ns]")
            C = C[C["expiration"] <= ic.CORTE]
            sup = sc.load_cache("superficie")[["date", "hv", "atm_iv"]]
            sup["date"] = sup["date"].astype("datetime64[ns]")
            vix = sc.vix_table()
        rows = []
        with r.step("fases"):
            for ep, (ini, fin) in EPISODIOS.items():
                for fase, *_ in FASES:
                    for tipo in ("todas", "Call", "Put"):
                        g = C if tipo == "todas" else C[C["call_put"] == tipo]
                        g = g[fase_mask(g["date"], ini, fin, fase)]
                        if len(g) == 0:
                            continue
                        rows.append({"episodio": ep, "fase": fase, "tipo": tipo, **resumen(g)})
            T = pd.DataFrame(rows)
            ic.save_table(T, "crisis_fases")
            print(T[T["tipo"] != "x"].round(3).drop(columns=["m_lo", "m_hi", "b_lo", "b_hi"]).to_string(index=False))
        with r.step("rezago_hv"):
            # dias entre el pico del VIX, el de la IV ATM mediana y el de la HV mediana
            med = sup.groupby("date")[["hv", "atm_iv"]].median()
            med = med.join(vix.set_index("date")["vixcls"], how="left")
            lag = []
            for ep, (ini, fin) in EPISODIOS.items():
                w = med.loc[pd.Timestamp(ini) - pd.Timedelta(days=30): pd.Timestamp(fin) + pd.Timedelta(days=120)]
                pv, pi, ph = w["vixcls"].idxmax(), w["atm_iv"].idxmax(), w["hv"].idxmax()
                # dias hasta que la IV vuelve a menos de la mitad de su suba y lo mismo la HV
                base_iv = med.loc[:pd.Timestamp(ini)].tail(20)["atm_iv"].median()
                base_hv = med.loc[:pd.Timestamp(ini)].tail(20)["hv"].median()
                ww = w.loc[pi:]
                iv_half = ww.index[(ww["atm_iv"] < base_iv + (w["atm_iv"].max() - base_iv) / 2)]
                ww = w.loc[ph:]
                hv_half = ww.index[(ww["hv"] < base_hv + (w["hv"].max() - base_hv) / 2)]
                lag.append({"episodio": ep, "pico_vix": pv.date(), "pico_iv_atm": pi.date(), "pico_hv": ph.date(),
                            "dias_iv_tras_vix": (pi - pv).days, "dias_hv_tras_vix": (ph - pv).days,
                            "iv_media_vida_dias": (iv_half[0] - pi).days if len(iv_half) else np.nan,
                            "hv_media_vida_dias": (hv_half[0] - ph).days if len(hv_half) else np.nan,
                            "iv_pico": w["atm_iv"].max(), "hv_pico": w["hv"].max(), "iv_base": base_iv, "hv_base": base_hv})
            L = pd.DataFrame(lag)
            ic.save_table(L, "crisis_rezago_hv")
            print(L.to_string(index=False))
        with r.step("figura"):
            fig, axes = plt.subplots(2, 3, figsize=(15, 7), sharey="row")
            for j, (ep, (ini, fin)) in enumerate(EPISODIOS.items()):
                a, b = pd.Timestamp(ini) - pd.Timedelta(days=60), pd.Timestamp(fin) + pd.Timedelta(days=90)
                g = C[(C["date"] >= a) & (C["date"] <= b)]
                wk = g.groupby(g["date"].dt.to_period("W").dt.start_time)[["mid", "bs", "y", "e2_mid", "e2_bs"]].sum()
                ax = axes[0, j]
                ax.plot(wk.index, wk["mid"] / wk["y"], color=ic.COLORS["mid"], label="mercado")
                ax.plot(wk.index, wk["bs"] / wk["y"], color=ic.COLORS["bs_hv"], label="BS con HV")
                ax.axhline(1, color="k", lw=0.8)
                ax.axvspan(pd.Timestamp(ini), pd.Timestamp(fin), color="#999999", alpha=0.25)
                ax.set_yscale("log")
                ax.set_title(f"{ep}, precio sobre pago por semana de cotizacion", fontsize=9)
                ax.tick_params(axis="x", labelrotation=30, labelsize=8)
                if j == 0:
                    ax.legend(fontsize=8)
                    ax.set_ylabel("precio total / pago total (log)")
                ax = axes[1, j]
                m = med.loc[a:b]
                ax.plot(m.index, m["atm_iv"], color=ic.COLORS["mid"], label="IV ATM mediana")
                ax.plot(m.index, m["hv"], color=ic.COLORS["bs_hv"], label="HV mediana")
                ax.axvspan(pd.Timestamp(ini), pd.Timestamp(fin), color="#999999", alpha=0.25)
                ax.tick_params(axis="x", labelrotation=30, labelsize=8)
                if j == 0:
                    ax.legend(fontsize=8)
                    ax.set_ylabel("volatilidad anualizada")
            ic.savefig(fig, "crisis_episodios")
        tt = T[(T["tipo"] == "todas")]
        r.log_metrics(**{f"{e}_{f}_mejora": float(v) for e, f, v in zip(tt["episodio"], tt["fase"], tt["mejora_mercado"])})


if __name__ == "__main__":
    main()
