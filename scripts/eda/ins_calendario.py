# Insights 3 y 4, efecto fin de semana (cuanto cobra el mercado por un dia sin rueda) y plazo corto
# Muestra de 4% de senal_base, vencimientos hasta 2025-06-30

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

import ins_common as ic  # noqa: E402
import senal_common as sc  # noqa: E402
from ins_common import np, pd, plt  # noqa: E402

from opciones import data, pricing, targets, tracking  # noqa: E402

W_GRID = np.round(np.arange(0.0, 1.01, 0.02), 2)


def dias_habiles(cal: np.ndarray, a, b) -> np.ndarray:
    # ruedas en (a, b]
    a = np.asarray(a, "datetime64[ns]")
    b = np.asarray(b, "datetime64[ns]")
    return (np.searchsorted(cal, b, side="right") - np.searchsorted(cal, a, side="right")).astype(float)


def peso_fin_de_semana(d: pd.DataFrame, r) -> dict:
    # par de cotizaciones del mismo contrato, la caida de varianza implicita total revela cuanto vale un dia sin rueda
    T_prev = d["T"] + d["gap_cal"] / 365.0
    r_obs = np.log(d["iv_prev"] ** 2 * T_prev / (d["iv_mid"] ** 2 * d["T"]))
    lo, hi = np.nanquantile(r_obs, [0.01, 0.99])
    d = d.assign(r_obs=np.clip(r_obs, lo, hi))
    fds = (d["gap_nh"] == 2) & (d["gap_h"] == 1)
    sem = (d["gap_nh"] == 0)
    rows = []
    blocks = {}
    for w in W_GRID:
        tau_prev = d["hab_prev"] + w * d["nh_prev"]
        tau_now = d["hab"] + w * d["nh"]
        e = d["r_obs"] - np.log(tau_prev / tau_now)
        rows.append({"w": w, "e_fds": e[fds].mean(), "e_sem": e[sem].mean()})
        blocks[w] = pd.DataFrame({"a": np.where(fds, e, 0), "na": fds.astype(float), "b": np.where(sem, e, 0),
                                  "nb": sem.astype(float)}).groupby(d["expiration"].to_numpy()).sum()
    curva = pd.DataFrame(rows)
    curva["dif"] = curva["e_fds"] - curva["e_sem"]
    ic.save_table(curva, "cal_peso_curva")

    def w_star(dif):
        # raiz por interpolacion lineal de la diferencia en la grilla
        s = np.sign(dif)
        k = np.where(np.diff(s) != 0)[0]
        if len(k) == 0:
            return np.nan
        k = k[0]
        return W_GRID[k] - dif[k] * (W_GRID[k + 1] - W_GRID[k]) / (dif[k + 1] - dif[k])

    point = w_star(curva["dif"].to_numpy())
    nb = len(blocks[W_GRID[0]])
    Wb = sc.boot_weights(nb, 500)
    difs = []
    for w in W_GRID:
        b = blocks[w]
        difs.append((Wb @ b["a"].to_numpy()) / (Wb @ b["na"].to_numpy()) - (Wb @ b["b"].to_numpy()) / (Wb @ b["nb"].to_numpy()))
    difs = np.array(difs).T
    ws = np.array([w_star(x) for x in difs])
    lo_w, hi_w = np.nanquantile(ws, [0.025, 0.975])
    # por anio
    anual = []
    for y, g in d.groupby("anio"):
        f = (g["gap_nh"] == 2) & (g["gap_h"] == 1)
        s = g["gap_nh"] == 0
        if f.sum() < 2000 or s.sum() < 2000:
            continue
        dd = []
        for w in W_GRID:
            e = g["r_obs"] - np.log((g["hab_prev"] + w * g["nh_prev"]) / (g["hab"] + w * g["nh"]))
            dd.append(e[f].mean() - e[s].mean())
        anual.append({"anio": y, "w": w_star(np.array(dd)), "n_fds": int(f.sum()), "n_sem": int(s.sum())})
    anual = pd.DataFrame(anual)
    ic.save_table(anual, "cal_peso_anual")
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].plot(curva["w"], curva["e_fds"], label="viernes a lunes", color="#d62728")
    ax[0].plot(curva["w"], curva["e_sem"], label="entre semana", color="#1f77b4")
    ax[0].axvline(point, color="k", ls="--", lw=1)
    ax[0].set_xlabel("peso de un dia sin rueda (1 = igual que un dia habil)")
    ax[0].set_ylabel("caida de varianza implicita no explicada (log)")
    ax[0].set_title(f"El mercado cuenta un dia sin rueda como {point:.2f} de uno habil")
    ax[0].legend()
    ax[1].bar(anual["anio"].astype(str), anual["w"], color="#555555")
    ax[1].axhline(point, color="k", ls="--", lw=1)
    ax[1].set_title("Peso estimado por anio")
    ax[1].set_ylabel("peso del dia sin rueda")
    ic.savefig(fig, "cal_peso_fin_de_semana")
    r.log_metrics(peso_fds=float(point), peso_fds_lo=float(lo_w), peso_fds_hi=float(hi_w),
                  n_fds=int(fds.sum()), n_sem=int(sem.sum()))
    return {"w": point, "lo": lo_w, "hi": hi_w, "n_fds": int(fds.sum()), "n_sem": int(sem.sum())}


def bs_habil(u: pd.DataFrame) -> pd.DataFrame:
    # BS con HV en tiempo calendario (el del panel) contra tiempo habil (ruedas / 252)
    T_h = u["hab"].to_numpy(float) / 252.0
    p = pricing.bs_price(u["spot"], u["strike"], T_h, u["r"], 0.0, u["hv"], u["es_call"]) / u["spot"].to_numpy(float)
    u = u.assign(p_bs_hab=p)
    out = []
    for nombre, g in [("todas", u), *[(f"cotiza {k}", g) for k, g in u.groupby("dia")]]:
        e_cal = (g["p_bs_hv"] - g["y"]) ** 2
        e_hab = (g["p_bs_hab"] - g["y"]) ** 2
        bl = pd.DataFrame({"c": e_cal, "h": e_hab, "n": 1.0}).groupby(g["expiration"].to_numpy()).sum()
        mej = sc.boot_stat(bl, lambda t: 1 - t["h"] / t["c"], n_boot=500)
        rc = ic.ratio_ci(g, "p_bs_hv", "y")
        rh = ic.ratio_ci(g, "p_bs_hab", "y")
        rm = ic.ratio_ci(g, "p_mid", "y")
        out.append({"grupo": nombre, "filas": len(g), "mejora_ecm_habil": mej[0], "lo": mej[1], "hi": mej[2],
                    "sesgo_bs_cal": rc[0], "sesgo_bs_hab": rh[0], "sesgo_mercado": rm[0]})
    t = pd.DataFrame(out)
    ic.save_table(t, "cal_bs_habil")
    # mismo DTE habil, viernes contra lunes, precio sobre pago
    g = u[u["dia"].isin(["lunes", "viernes"]) & u["hab"].between(5, 40)]
    rows = []
    for (h, dia), gg in g.groupby([pd.cut(g["hab"], [4, 10, 20, 40]), "dia"], observed=True):
        rm = ic.ratio_ci(gg, "p_mid", "y")
        rows.append({"habiles": str(h), "dia": dia, "filas": len(gg), "mercado": rm[0], "lo": rm[1], "hi": rm[2],
                     "bs_cal": ic.ratio_ci(gg, "p_bs_hv", "y")[0], "bs_hab": ic.ratio_ci(gg, "p_bs_hab", "y")[0],
                     "iv_med": float(gg["iv_mid"].median())})
    vl = pd.DataFrame(rows)
    ic.save_table(vl, "cal_viernes_lunes")
    return t, vl


def plazo_corto(r, cal) -> pd.DataFrame:
    df = ic.muestra(solo_universo=False)
    m = df["limpio"] & df["dte"].between(1, 60) & (df["otm"].abs() <= 0.30) & (df["mid"] >= 0.10)
    d = df[m].copy()
    del df
    d["dte_b"] = pd.cut(d["dte"], [0, 3, 7, 14, 30, 60], labels=["1 a 3", "4 a 7", "8 a 14", "15 a 30", "31 a 60"])
    d["e_mid"] = (d["p_mid"] - d["y"]) ** 2
    d["e_bs"] = (d["p_bs_hv"] - d["y"]) ** 2
    d["e_bid"] = (d["p_bid"] - d["y"]) ** 2
    d["e_ask"] = (d["p_ask"] - d["y"]) ** 2
    d["lr"] = np.log(d["iv_mid"] / d["hv"])
    d["lr_rv"] = np.log(d["iv_mid"] / d["rv_hasta_venc"])
    d["mny_c"] = np.where(d["otm"].abs() <= 0.03, "ATM", np.where(d["otm"] > 0, "OTM", "ITM"))

    def resumen(g, nombre):
        bl = g.groupby("expiration")[["e_mid", "e_bs"]].sum()
        mej = sc.boot_stat(bl, lambda t: 1 - t["e_mid"] / t["e_bs"], n_boot=500)
        return {"grupo": nombre, "filas": len(g), "mejora_mercado_sobre_bs": mej[0], "lo": mej[1], "hi": mej[2],
                "sesgo_mercado": ic.ratio_ci(g, "p_mid", "y", n_boot=300)[0],
                "sesgo_bs": ic.ratio_ci(g, "p_bs_hv", "y", n_boot=300)[0],
                "log_iv_hv_med": float(g["lr"].median()), "log_iv_rv_med": float(g["lr_rv"].median()),
                "spread_med": float(g["spread_rel"].median()), "prima_med_pct": float(100 * g["p_mid"].median())}

    rows = [resumen(g, f"DTE {k}") for k, g in d.groupby("dte_b", observed=True)]
    c = d[d["dte"] <= 7]
    for k, g in c.groupby("mny_c"):
        rows.append(resumen(g, f"DTE 1 a 7, {k}"))
    for k, g in c.groupby("reporte_en_vida"):
        rows.append(resumen(g, f"DTE 1 a 7, reporte en vida {bool(k)}"))
    for k, g in c.groupby(pd.cut(c["spread_rel"], sc.SPREAD_EDGES, labels=sc.SPREAD_LABELS), observed=True):
        rows.append(resumen(g, f"DTE 1 a 7, spread {k}"))
    for k, g in c.groupby("es_call"):
        rows.append(resumen(g, f"DTE 1 a 7, {'call' if k else 'put'}"))
    t = pd.DataFrame(rows)
    ic.save_table(t, "corto_tramos")
    # contribucion de cada celda a la perdida extra del mercado en DTE 1 a 7
    cc = c.groupby(["mny_c", "reporte_en_vida"])[["e_mid", "e_bs"]].sum()
    cc["extra"] = cc["e_mid"] - cc["e_bs"]
    cc["parte_del_extra"] = cc["extra"] / cc["extra"].sum()
    cc["filas"] = c.groupby(["mny_c", "reporte_en_vida"]).size()
    cc = cc.reset_index()
    ic.save_table(cc, "corto_contribucion")
    # la senal log(IV/HV) contra el residuo de BS, mismo signo en corto y en el universo
    sig = []
    for k, g in d.groupby(d["dte"] <= 7):
        p, lo, hi, n = ic.spearman_block(g["lr"], g["y"] - g["p_bs_hv"], g["expiration"])
        p2, lo2, hi2, _ = ic.spearman_block(g["lr"], g["y"] - g["p_mid"], g["expiration"])
        sig.append({"tramo": "DTE 1 a 7" if k else "DTE 8 a 60", "filas": n, "rho_res_bs": p, "lo": lo, "hi": hi,
                    "rho_res_mercado": p2, "lo_m": lo2, "hi_m": hi2})
    sig = pd.DataFrame(sig)
    ic.save_table(sig, "corto_senal")
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    tt = t[t["grupo"].str.match(r"DTE \d+ a \d+$")]
    x = np.arange(len(tt))
    ax[0].bar(x, 100 * tt["mejora_mercado_sobre_bs"], color=["#d62728" if v < 0 else "#1f77b4" for v in tt["mejora_mercado_sobre_bs"]])
    ax[0].errorbar(x, 100 * tt["mejora_mercado_sobre_bs"], yerr=[100 * (tt["mejora_mercado_sobre_bs"] - tt["lo"]),
                   100 * (tt["hi"] - tt["mejora_mercado_sobre_bs"])], fmt="none", color="k")
    ax[0].set_xticks(x, tt["grupo"].str.replace("DTE ", ""))
    ax[0].set_xlabel("dias al vencimiento")
    ax[0].set_ylabel("mejora del ECM del mercado sobre BS con HV (%)")
    ax[0].set_title("El mercado pierde contra BS solo en la ultima semana")
    ax[1].plot(x, tt["log_iv_rv_med"], marker="o", label="log(IV / vol realizada)")
    ax[1].plot(x, tt["log_iv_hv_med"], marker="o", label="log(IV / HV)")
    ax[1].set_xticks(x, tt["grupo"].str.replace("DTE ", ""))
    ax[1].set_xlabel("dias al vencimiento")
    ax[1].set_title("La IV de la ultima semana esta inflada")
    ax[1].legend()
    ic.savefig(fig, "corto_tramos")
    r.log_metrics(corto_filas=int(len(c)))
    return t, cc, sig


def main():
    params = {"muestra": "4% semilla 42", "corte_vencimiento": str(ic.CORTE.date()), "grilla_peso": [0, 1, 0.02]}
    with tracking.run("eda_ins_calendario", params=params) as r:
        cal = targets.trading_calendar(data.load_raw_external("prices")[["date"]])
        with r.step("pares"):
            df = ic.muestra()
            d = df[df["moneyness_std"].abs().lt(0.5) & df["iv_prev"].between(0.05, 3) & df["iv_mid"].between(0.05, 3)
                   & df["date_prev"].notna() & ~df["foto_intradia"]].copy()
            d["date_prev"] = d["date_prev"].astype("datetime64[ns]")
            d["gap_cal"] = (d["date"] - d["date_prev"]).dt.days
            d = d[d["gap_cal"].between(1, 4)]
            d["hab"] = dias_habiles(cal, d["date"], d["expiration"])
            d["hab_prev"] = dias_habiles(cal, d["date_prev"], d["expiration"])
            d["nh"] = d["dte"] - d["hab"]
            d["nh_prev"] = d["dte"] + d["gap_cal"] - d["hab_prev"]
            d["gap_h"] = d["hab_prev"] - d["hab"]
            d["gap_nh"] = d["gap_cal"] - d["gap_h"]
            d = d[(d["hab"] > 0)]
            r.log_data(pares=len(d))
        with r.step("peso"):
            w = peso_fin_de_semana(d, r)
            print("peso fin de semana", {k: round(v, 3) if isinstance(v, float) else v for k, v in w.items()})
        with r.step("bs_habil"):
            u = df.copy()
            u["hab"] = dias_habiles(cal, u["date"], u["expiration"])
            u["dia"] = u["date"].dt.day_of_week.map({0: "lunes", 1: "martes", 2: "miercoles", 3: "jueves", 4: "viernes"})
            u = u[u["hab"] > 0]
            t, vl = bs_habil(u)
            print(t.round(4).to_string(index=False))
            print(vl.round(3).to_string(index=False))
            # la feature T habil contra T calendario, Spearman con el residuo de BS
            u["frac_nh"] = 1 - u["hab"] / u["dte"]
            p = ic.spearman_block(u["frac_nh"], u["y"] - u["p_bs_hv"], u["expiration"])
            pm = ic.spearman_block(u["frac_nh"], u["y"] - u["p_mid"], u["expiration"])
            print("frac dias sin rueda contra res bs", np.round(p[:3], 4), "contra mercado", np.round(pm[:3], 4))
            r.log_metrics(rho_fracnh_bs=p[0], rho_fracnh_mercado=pm[0])
            del df, u
        with r.step("plazo_corto"):
            t, cc, sig = plazo_corto(r, cal)
            print(t.round(3).to_string(index=False))
            print(cc.round(3).to_string(index=False))
            print(sig.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
