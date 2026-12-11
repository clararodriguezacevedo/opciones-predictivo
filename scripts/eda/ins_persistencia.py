# Insights 1, 2 y 8 (paridad), persistencia de la sobreprima por accion y por grupo como target encoding temporal
# Base completa del universo (celdas de ins_base), vencimientos hasta 2025-06-30
# El ratio historico usa solo vencimientos cumplidos antes de la fecha de cotizacion

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

import ins_common as ic  # noqa: E402
import senal_common as sc  # noqa: E402
from ins_common import np, pd, plt  # noqa: E402

from opciones import tracking  # noqa: E402

VENTANAS = {"6m": 182, "12m": 365}
ALFAS = [0, 1, 3, 10]  # fuerza del previo en vencimientos tipicos de una accion
SUMAS = ["n", "y", "mid", "bs", "n_otm", "y_otm", "mid_otm"]


def rolling_by_group(E: pd.DataFrame, key: str, Q: pd.DataFrame, dias: int) -> pd.DataFrame:
    # E tiene sumas por grupo y vencimiento, Q tiene grupo y fecha, devuelve sumas sobre vencimientos en [fecha - dias, fecha)
    out = np.full((len(Q), len(SUMAS)), np.nan)
    Eg = {k: g.sort_values("expiration") for k, g in E.groupby(key, observed=True)}
    for k, idx in Q.groupby(key, observed=True).indices.items():
        g = Eg.get(k)
        if g is None:
            continue
        ex = g["expiration"].to_numpy()
        cum = np.vstack([np.zeros(len(SUMAS)), np.cumsum(g[SUMAS].to_numpy(float), axis=0)])
        d = Q["date"].to_numpy()[idx]
        hi = np.searchsorted(ex, d, side="left")
        lo = np.searchsorted(ex, d - np.timedelta64(dias, "D"), side="left")
        out[idx] = cum[hi] - cum[lo]
    return pd.DataFrame(out, columns=SUMAS, index=Q.index)


def encode(h: pd.DataFrame, glob: pd.DataFrame, alfa_y: float, alfa_y_otm: float) -> pd.DataFrame:
    # log del ratio precio sobre pago encogido hacia el ratio global de la misma ventana
    mu = glob["mid"] / glob["y"]
    mu_bs = glob["bs"] / glob["y"]
    mu_otm = glob["mid_otm"] / glob["y_otm"]
    return pd.DataFrame({
        "enc_mid": np.log((h["mid"] + alfa_y * mu) / (h["y"] + alfa_y)),
        "enc_bs": np.log((h["bs"] + alfa_y * mu_bs) / (h["y"] + alfa_y)),
        "enc_otm": np.log((h["mid_otm"] + alfa_y_otm * mu_otm) / (h["y_otm"] + alfa_y_otm)),
        "n_hist": h["n"],
    })


def quintiles(df: pd.DataFrame, feat: str, num: str, den: str) -> pd.DataFrame:
    q = df.groupby("date")[feat].rank(pct=True)
    df = df.assign(q=np.ceil(q * 5).clip(1, 5))
    rows = []
    for k, g in df.dropna(subset=["q"]).groupby("q"):
        p, lo, hi = ic.ratio_ci(g, num, den, n_boot=500)
        rows.append({"quintil": int(k), "filas": float(g["n"].sum()), "ratio": p, "lo": lo, "hi": hi})
    return pd.DataFrame(rows)


def evaluar(C: pd.DataFrame, feat: str, nombre: str, objetivo: str = "mercado") -> dict:
    res = "res_m" if objetivo == "mercado" else "res_bs"
    num, den = ("mid", "y") if objetivo == "mercado" else ("bs", "y")
    ok = C[feat].notna()
    g = C[ok]
    p, lo, hi, n = ic.spearman_block(g[feat], g[res], g["expiration"], n_boot=300)
    qt = quintiles(g, feat, num, den)
    # estabilidad, ratio Q5 sobre Q1 por anio
    anual = []
    for y, gy in g.groupby(g["date"].dt.year):
        qy = quintiles(gy.assign(), feat, num, den) if len(gy) > 5000 else None
        if qy is not None and len(qy) == 5:
            anual.append(qy["ratio"].iloc[4] / qy["ratio"].iloc[0])
    return {"feature": nombre, "objetivo": objetivo, "celdas": n, "rho": p, "lo": lo, "hi": hi,
            "q1": qt["ratio"].iloc[0], "q5": qt["ratio"].iloc[-1], "q5_sobre_q1": qt["ratio"].iloc[-1] / qt["ratio"].iloc[0],
            "anios_q5_mayor_q1": int(np.sum(np.array(anual) > 1)), "anios": len(anual), "_qt": qt}


def main():
    params = {"ventanas_dias": VENTANAS, "alfas": ALFAS, "corte_vencimiento": str(ic.CORTE.date()),
              "unidad": "celda accion fecha vencimiento tipo"}
    with tracking.run("eda_ins_persistencia", params=params) as r:
        with r.step("cargar"):
            C = ic.load_cache("celdas")
            C["date"] = C["date"].astype("datetime64[ns]")
            C["expiration"] = C["expiration"].astype("datetime64[ns]")
            C = C[C["expiration"] <= ic.CORTE].reset_index(drop=True)
            C["res_m"] = (C["y"] - C["mid"]) / C["n"]
            C["res_bs"] = (C["y"] - C["bs"]) / C["n"]
            r.log_data(celdas=len(C), filas=float(C["n"].sum()))
        with r.step("contexto"):
            sd = C[["act_symbol", "date"]].drop_duplicates().reset_index(drop=True)
            hist = sc.stock_history()
            m = sc.asof(sd, hist, by="act_symbol", cols=["log_dolar_vol", "frec_saltos"], tol_days=10)
            sd["size_q"] = m["log_dolar_vol"].groupby(sd["date"]).rank(pct=True).pipe(lambda s: np.ceil(s * 5)).astype("float")
            sd["saltos_q"] = m["frec_saltos"].groupby(sd["date"]).rank(pct=True).pipe(lambda s: np.ceil(s * 5)).astype("float")
            sup = sc.load_cache("superficie")[["act_symbol", "date", "spread_atm", "atm_iv"]]
            sup["date"] = sup["date"].astype("datetime64[ns]")
            sup = sup.sort_values(["act_symbol", "date"])
            # superficie de la cotizacion anterior de la accion
            for c in ("spread_atm", "atm_iv"):
                sup[c + "_prev"] = sup.groupby("act_symbol")[c].shift(1)
            sd = sd.merge(sup[["act_symbol", "date", "spread_atm_prev", "atm_iv_prev"]], on=["act_symbol", "date"], how="left")
            sd["spread_q"] = sd.groupby("date")["spread_atm_prev"].rank(pct=True).pipe(lambda s: np.ceil(s * 5))
            sd["sector"] = sd["act_symbol"].map(sc.sector_map()).fillna("sin info")
            C = C.merge(sd, on=["act_symbol", "date"], how="left")
        tabla, quint = [], {}
        with r.step("accion"):
            E = C.groupby(["act_symbol", "expiration"])[SUMAS].sum().reset_index()
            G = C.assign(_t="todo").groupby(["_t", "expiration"])[SUMAS].sum().reset_index()
            y_tip = E["y"].median()
            yotm_tip = E["y_otm"].median()
            Q = C[["act_symbol", "date"]].drop_duplicates().reset_index(drop=True)
            Qg = Q.assign(_t="todo")
            for vn, dias in VENTANAS.items():
                h = rolling_by_group(E, "act_symbol", Q, dias)
                gl = rolling_by_group(G, "_t", Qg, dias)
                for a in ALFAS:
                    enc = encode(h, gl, a * y_tip, a * yotm_tip)
                    enc.columns = [f"{c}_{vn}_a{a}" for c in enc.columns]
                    Q = pd.concat([Q, enc], axis=1)
            C = C.merge(Q, on=["act_symbol", "date"], how="left")
            for vn in VENTANAS:
                for a in ALFAS:
                    for f, obj in ((f"enc_mid_{vn}_a{a}", "mercado"), (f"enc_otm_{vn}_a{a}", "mercado"),
                                   (f"enc_bs_{vn}_a{a}", "bs")):
                        e = evaluar(C, f, f, obj)
                        quint[f] = e.pop("_qt")
                        tabla.append(e)
                        print(f, obj, round(e["rho"], 4), round(e["lo"], 4), round(e["hi"], 4),
                              round(e["q5_sobre_q1"], 3), e["anios_q5_mayor_q1"], "/", e["anios"], flush=True)
        with r.step("control_iv"):
            # la persistencia sobrevive al nivel de IV de la accion, Spearman dentro de quintiles de IV ATM anterior
            best = max([t for t in tabla if t["objetivo"] == "mercado" and t["feature"].startswith("enc_mid")],
                       key=lambda t: abs(t["rho"]))["feature"]
            qiv = C.groupby("date")["atm_iv_prev"].rank(pct=True).pipe(lambda s: np.ceil(s * 5))
            parc = []
            for k, g in C.groupby(qiv):
                p, lo, hi, n = ic.spearman_block(g[best], g["res_m"], g["expiration"], n_boot=200)
                parc.append({"quintil_iv": int(k), "rho": p, "lo": lo, "hi": hi, "celdas": n})
            parc = pd.DataFrame(parc)
            ic.save_table(parc, "pers_control_iv")
            print(parc.round(4).to_string(index=False))
        with r.step("grupos"):
            for key in ("sector", "size_q", "saltos_q", "spread_q"):
                Eg = C.dropna(subset=[key]).groupby([key, "expiration"])[SUMAS].sum().reset_index()
                Qk = C[[key, "date"]].dropna().drop_duplicates().reset_index(drop=True)
                gl = rolling_by_group(G, "_t", Qk.assign(_t="todo"), 365)
                h = rolling_by_group(Eg, key, Qk, 365)
                enc = encode(h, gl, 3 * y_tip, 3 * yotm_tip)[["enc_mid", "enc_otm"]]
                enc.columns = [f"grp_{key}_mid", f"grp_{key}_otm"]
                Qk = pd.concat([Qk, enc], axis=1)
                C = C.merge(Qk, on=[key, "date"], how="left")
                for f in enc.columns:
                    e = evaluar(C, f, f, "mercado")
                    quint[f] = e.pop("_qt")
                    tabla.append(e)
                    print(f, round(e["rho"], 4), round(e["lo"], 4), round(e["hi"], 4), round(e["q5_sobre_q1"], 3),
                          e["anios_q5_mayor_q1"], "/", e["anios"], flush=True)
                # el grupo como categoria, ratio por nivel
        with r.step("paridad"):
            P = ic.load_cache("paridad")
            P["date"] = P["date"].astype("datetime64[ns]")
            P["expiration"] = P["expiration"].astype("datetime64[ns]")
            P = P.sort_values(["act_symbol", "expiration", "date"])
            P["dif_prev"] = P.groupby(["act_symbol", "expiration"])["dif"].shift(1)
            P["dif_rel_prev"] = P.groupby(["act_symbol", "expiration"])["dif_rel"].shift(1)
            # la de la fecha anterior de la accion, cualquier vencimiento, mediana
            pa = P.groupby(["act_symbol", "date"])["dif_rel"].median().rename("dif_rel_acc").reset_index()
            pa = pa.sort_values(["act_symbol", "date"])
            pa["dif_rel_acc_prev"] = pa.groupby("act_symbol")["dif_rel_acc"].shift(1)
            C = C.merge(P[["act_symbol", "date", "expiration", "dif_rel_prev"]], on=["act_symbol", "date", "expiration"], how="left")
            C = C.merge(pa[["act_symbol", "date", "dif_rel_acc_prev"]], on=["act_symbol", "date"], how="left")
            par = []
            for f in ("dif_rel_prev", "dif_rel_acc_prev"):
                for tipo, g in C.groupby("call_put"):
                    for obj, res in (("mercado", "res_m"), ("bs", "res_bs")):
                        p, lo, hi, n = ic.spearman_block(g[f], g[res], g["expiration"], n_boot=300)
                        par.append({"feature": f, "tipo": tipo, "objetivo": obj, "rho": p, "lo": lo, "hi": hi, "celdas": n})
                e = evaluar(C, f, f, "mercado")
                quint[f] = e.pop("_qt")
                tabla.append(e)
            par = pd.DataFrame(par)
            ic.save_table(par, "paridad_spearman")
            print(par.round(4).to_string(index=False))
            # quintiles de la desviacion por tipo
            pq_rows = []
            for tipo, g in C.dropna(subset=["dif_rel_prev"]).groupby("call_put"):
                qt = quintiles(g, "dif_rel_prev", "mid", "y")
                qt["tipo"] = tipo
                pq_rows.append(qt)
            pq_t = pd.concat(pq_rows)
            ic.save_table(pq_t, "paridad_quintiles")
            print(pq_t.round(3).to_string(index=False))
        with r.step("guardar"):
            T = pd.DataFrame(tabla)
            ic.save_table(T, "pers_resumen")
            qq = pd.concat([v.assign(feature=k) for k, v in quint.items()])
            ic.save_table(qq, "pers_quintiles")
            # figura, quintiles del encoding por accion y del de grupos
            fig, ax = plt.subplots(1, 2, figsize=(11, 4))
            sel = [("enc_mid_12m_a3", "accion, 12 meses"), ("enc_mid_6m_a3", "accion, 6 meses"),
                   ("grp_size_q_mid", "tamano"), ("grp_sector_mid", "sector"), ("grp_spread_q_mid", "spread ATM")]
            for f, lab in sel:
                if f in quint:
                    q = quint[f]
                    ax[0].errorbar(q["quintil"], q["ratio"], yerr=[q["ratio"] - q["lo"], q["hi"] - q["ratio"]],
                                   marker="o", capsize=3, label=lab)
            ax[0].axhline(1, color="k", lw=0.8)
            ax[0].set_xlabel("quintil del ratio historico (precio sobre pago, vencimientos pasados)")
            ax[0].set_ylabel("precio sobre pago en el futuro")
            ax[0].set_title("La sobreprima de una accion persiste")
            ax[0].legend(fontsize=8)
            q = quint.get("enc_otm_12m_a3")
            if q is not None:
                ax[1].errorbar(q["quintil"], q["ratio"], yerr=[q["ratio"] - q["lo"], q["hi"] - q["ratio"]],
                               marker="o", capsize=3, color="#d62728")
            ax[1].axhline(1, color="k", lw=0.8)
            ax[1].set_xlabel("quintil del ratio historico en OTM")
            ax[1].set_ylabel("precio sobre pago, todas las opciones")
            ax[1].set_title("Version OTM, 12 meses")
            ic.savefig(fig, "pers_quintiles")
            best_row = max(tabla, key=lambda t: abs(t["rho"]) if t["objetivo"] == "mercado" else 0)
            r.log_metrics(mejor_feature=best_row["feature"], mejor_rho=best_row["rho"],
                          mejor_q5_q1=best_row["q5_sobre_q1"])


if __name__ == "__main__":
    main()
