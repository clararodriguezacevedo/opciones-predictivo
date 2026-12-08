# Diseno de la evaluacion, plazo maximo y hueco, embudo de filtros de universo, ventanas de test y walk forward
# Tamano efectivo de muestra por la correlacion entre contratos (bootstrap por bloques contra iid)
# Poder estadistico con stats.mde_paired sobre diferencias de ECM por vencimiento entre rivales

import senal_common as sc
from senal_common import np, pd, plt

from opciones import stats, tracking

N_BOOT = 1000
GAP_DAYS = 63
TEST_STARTS = ["2025-01-01", "2025-07-01", "2026-01-01"]
UNIV_DTE = ["8 a 14", "15 a 30", "31 a 45", "46 a 60"]
UNIV_MNY = ["ITM profunda", "ITM", "ATM", "OTM", "OTM lejos"]


def universe_sample(s: pd.DataFrame) -> pd.DataFrame:
    u = sc.derive(s.assign(evento_corporativo=np.where(s["evento"], "x", "")))
    u = u[u["limpio"] & u["dte"].between(7, 60) & (u["otm"].abs() <= 0.30) & (u["mid"] >= 0.10)]
    u = u[np.isfinite(u[["y", "p_mid", "p_bs_hv", "p_bs_iv_prev"]]).all(axis=1)].reset_index(drop=True)
    for k in sc.RIVALS:
        u[f"e2_{k}"] = (u[f"p_{k}"] - u["y"]) ** 2
    return u


def design_effect(u: pd.DataFrame) -> pd.DataFrame:
    # varianza de la media del ECM con bloques contra la iid, en la muestra
    rows = []
    u = u.assign(mes_venc=u["expiration"].dt.to_period("M").astype(str),
                 acc_venc=u["act_symbol"] + "_" + u["expiration"].astype(str), n=1.0)
    for k in ("bs_hv", "mid"):
        col = f"e2_{k}"
        var_iid = u[col].var() / len(u)
        for blk in ("acc_venc", "date", "expiration", "mes_venc"):
            bs = u.groupby(blk)[[col, "n"]].sum()
            W = sc.boot_weights(len(bs), N_BOOT)
            b = (W @ bs[col].to_numpy()) / (W @ bs["n"].to_numpy())
            deff = b.var() / var_iid
            rows.append({"rival": k, "bloque": blk, "bloques": len(bs), "efecto_diseno": deff,
                         "n_efectivo_muestra": len(u) / deff, "filas_muestra": len(u)})
    return pd.DataFrame(rows)


def block_losses(base: pd.DataFrame) -> pd.DataFrame:
    b = base[(base["variante"] == "limpio") & base["dte_bin"].isin(UNIV_DTE) & base["mny_bin"].isin(UNIV_MNY)]
    cols = ["n3", "y3", "yy3"] + [f"e2_{k}" for k in sc.RIVALS]
    g = b.groupby("expiration")[cols].sum()
    g = g[g["n3"] >= 50]
    for k in sc.RIVALS:
        g[f"mse_{k}"] = g[f"e2_{k}"] / g["n3"]
    return g.reset_index()


def power(bl: pd.DataFrame, windows: dict) -> pd.DataFrame:
    rows = []
    for per, sub in (("todo", bl), ("desde 2025", bl[bl["expiration"] >= "2025-01-01"])):
        for a, b in (("bs_hv", "bs_iv_prev"), ("bs_hv", "mid"), ("bs_iv_prev", "mid")):
            d = (sub[f"mse_{b}"] - sub[f"mse_{a}"]).to_numpy()
            # tambien en escala relativa, log del cociente de ECM por vencimiento
            dl = np.log(sub[f"mse_{b}"] / sub[f"mse_{a}"]).to_numpy()
            sd, sdl = float(np.std(d, ddof=1)), float(np.std(dl, ddof=1))
            mean_a = float(sub[f"mse_{a}"].mean())
            for wname, nb in windows.items():
                mde = stats.mde_paired(sd, nb)
                rows.append({"periodo_ruido": per, "referencia": a, "candidato": b, "ventana_test": wname,
                             "vencimientos_test": nb, "sd_dif": sd, "mde_abs": mde, "mde_pct_ecm_ref": 100 * mde / mean_a,
                             "mde_pct_log": 100 * (np.exp(stats.mde_paired(sdl, nb)) - 1),
                             "dif_observada_pct": 100 * float(d.mean()) / mean_a})
    return pd.DataFrame(rows)


def main():
    params = {"gap_dias": GAP_DAYS, "test_start_candidatos": TEST_STARTS, "universo": "limpio, DTE 7 a 60, "
              "|otm| <= 0.30, mid >= 0.10", "poder": "alfa 0.05, potencia 0.8, pareado por vencimiento",
              "universo_por_tramos": "DTE 8 a 60 y otm <= 0.20 en los agregados de la base completa"}
    with tracking.run("eda_senal_evaluacion", params=params) as r:
        with r.step("cargar"):
            samp = sc.load_cache("muestra")
            fun = sc.load_cache("embudo")
            base = sc.load_cache("agg_base")
            vix = sc.vix_table()
        with r.step("plazo"):
            d = samp.assign(anio=samp["date"].dt.year)
            q = d.groupby("anio")["dte"].quantile([0.5, 0.9, 0.99, 1.0]).unstack()
            q.columns = ["p50", "p90", "p99", "max"]
            q["frac_mayor_60"] = d.groupby("anio")["dte"].apply(lambda x: (x > 60).mean())
            q["frac_menor_7"] = d.groupby("anio")["dte"].apply(lambda x: (x < 7).mean())
            q = q.reset_index()
            sc.save_table(q, "eva_dte")
            print(q.to_string())
        with r.step("embudo"):
            fy = fun.groupby("anio").sum(numeric_only=True).drop(columns="mes")
            cols = ["total", "vencido_con_pago", "limpio", "dte_7_60", "mny_30", "mid_005", "mid_010", "iv_prev"]
            emb = fy[cols + ["produccion"]].copy()
            emb.loc["total"] = emb.sum()
            emb = emb.reset_index()
            sc.save_table(emb, "eva_embudo")
            print(emb.to_string())
        with r.step("ventanas"):
            fun["mes"] = pd.to_datetime(dict(year=fun["anio"], month=fun["mes"], day=1))
            bl = block_losses(base)
            vx = vix.set_index("date")["vixcls"]
            win, nwin = [], {}
            for ts in TEST_STARTS:
                t0 = pd.Timestamp(ts)
                tr_end = t0 - pd.Timedelta(days=GAP_DAYS)
                te = fun[fun["mes"] >= t0]
                tr = fun[fun["mes"] < tr_end.to_period("M").to_timestamp()]
                nb = int((bl["expiration"] >= t0 + pd.Timedelta(days=7)).sum())
                nwin[f"test desde {ts}"] = nb
                vte = vx[vx.index >= t0]
                win.append({"test_start": ts, "fin_train_aprox": str(tr_end.date()),
                            "filas_train": int(tr["mid_010"].sum()), "filas_test": int(te["mid_010"].sum()),
                            "meses_test": len(te), "vencimientos_test": nb,
                            "dias_vix_mayor_30_test": int((vte > 30).sum()), "dias_vix_20_30_test": int(((vte > 20) & (vte <= 30)).sum()),
                            "dias_vix_menor_15_test": int((vte < 15).sum())})
            for m in (6, 12):
                nwin[f"{m} meses diarios"] = int(round(m * 52 / 12 * 1.0))
            win = pd.DataFrame(win)
            sc.save_table(win, "eva_ventanas")
            print(win.to_string())
            # walk forward sobre train con el test_start propuesto
            folds = []
            starts = pd.date_range("2022-01-01", "2024-07-01", freq="6MS")
            for i, vs in enumerate(starts):
                ve = vs + pd.DateOffset(months=6) - pd.Timedelta(days=1)
                te_ = fun[(fun["mes"] >= vs) & (fun["mes"] <= ve)]
                tr_ = fun[fun["mes"] < (vs - pd.Timedelta(days=GAP_DAYS)).to_period("M").to_timestamp()]
                folds.append({"fold": i + 1, "train_hasta": str((vs - pd.Timedelta(days=GAP_DAYS)).date()),
                              "valida_desde": str(vs.date()), "valida_hasta": str(ve.date()),
                              "filas_train": int(tr_["mid_010"].sum()), "filas_valida": int(te_["mid_010"].sum()),
                              "vencimientos_valida": int(((bl["expiration"] >= vs + pd.Timedelta(days=7))
                                                          & (bl["expiration"] <= ve + pd.Timedelta(days=60))).sum())})
            folds = pd.DataFrame(folds)
            sc.save_table(folds, "eva_walk_forward")
            print(folds.to_string())
        with r.step("n_efectivo"):
            u = universe_sample(samp)
            de = design_effect(u)
            # varianza por fila de la muestra, efecto de diseno en la base completa por vencimiento
            full = []
            for k in ("bs_hv", "mid"):
                var_row = u[f"e2_{k}"].var()
                n_full = bl["n3"].sum()
                bs = bl[["n3", f"e2_{k}"]]
                W = sc.boot_weights(len(bs), N_BOOT)
                b = (W @ bs[f"e2_{k}"].to_numpy()) / (W @ bs["n3"].to_numpy())
                deff = b.var() / (var_row / n_full)
                full.append({"rival": k, "bloque": "expiration (base completa)", "bloques": len(bs),
                             "efecto_diseno": deff, "n_efectivo_muestra": n_full / deff, "filas_muestra": n_full})
            de = pd.concat([de, pd.DataFrame(full)], ignore_index=True)
            sc.save_table(de, "eva_n_efectivo")
            print(de.to_string())
        with r.step("poder"):
            pw = power(bl, nwin)
            sc.save_table(pw, "eva_poder")
            print(pw.to_string())
            r.log_metrics(poder=pw.to_dict("records"), n_efectivo=de.to_dict("records"),
                          ventanas=win.to_dict("records"))
        with r.step("figuras"):
            figs = []
            fig, ax = plt.subplots(figsize=(12, 4.5))
            m = fun.set_index("mes")
            for c_, lab in (("total", "panel completo"), ("limpio", "limpio con pago"), ("mid_010", "universo propuesto"),
                            ("iv_prev", "universo con IV anterior")):
                ax.plot(m.index, m[c_] / 1e6, label=lab)
            for ts in TEST_STARTS[1:2]:
                t0 = pd.Timestamp(ts)
                ax.axvspan(t0 - pd.Timedelta(days=GAP_DAYS), t0, color="red", alpha=0.2, label="hueco")
                ax.axvline(t0, color="red", lw=1)
            ax.set_ylabel("millones de filas por mes")
            ax.set_xlabel("mes de la cotizacion")
            ax.set_title("Filas por mes en cada etapa del embudo y corte temporal propuesto")
            ax.legend(fontsize=8)
            figs.append(sc.savefig(fig, "eva_embudo"))
            fig, ax = plt.subplots(figsize=(9, 4.5))
            p = pw[(pw["periodo_ruido"] == "desde 2025")]
            for (a, b), sub in p.groupby(["referencia", "candidato"]):
                ax.plot(sub["ventana_test"], sub["mde_pct_ecm_ref"], "o-", label=f"{b} contra {a}")
            ax.set_ylabel("mejora minima detectable (% del ECM de la referencia)")
            ax.set_title("Poder, potencia 0.8 y alfa 0.05, pareado por vencimiento")
            ax.legend(fontsize=8)
            plt.setp(ax.get_xticklabels(), rotation=15)
            figs.append(sc.savefig(fig, "eva_poder"))
        r.log_data(figuras=figs, filas_universo_muestra=len(u))


if __name__ == "__main__":
    main()
