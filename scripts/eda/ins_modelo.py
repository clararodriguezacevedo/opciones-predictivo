# Insights 9 y 10, interacciones (lineal contra aditivo contra arboles, arbol poco profundo, tablas de doble entrada)
# e importancia por grupos con permutacion por bloques de vencimiento contra grupos sombra
# Sondeo, no es el modelo. Train vencimientos hasta 2023-12-31, validacion cotizaciones desde 2024-01-01 con vencimiento hasta 2025-06-30

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

import ins_common as ic  # noqa: E402
import senal_common as sc  # noqa: E402
from ins_common import np, pd, plt  # noqa: E402
from sklearn.ensemble import HistGradientBoostingRegressor  # noqa: E402
from sklearn.linear_model import Ridge  # noqa: E402
from sklearn.tree import DecisionTreeRegressor, export_text  # noqa: E402

from opciones import tracking  # noqa: E402

GRUPOS = {
    "vol relativa (IV/HV)": ["log_iv_hv_prev", "log_atm_hv_prev", "atm_vs_media60"],
    "nivel de vol": ["log_atm_prev", "log_hv"],
    "contrato": ["otm", "raiz_T", "es_call", "pos_sonrisa_prev"],
    "forma de la superficie": ["skew_prev", "curv_prev", "pend_plazo_prev", "skew_extremo"],
    "liquidez": ["spread_atm_prev", "frac_bid_cero_prev", "log_n_contratos_prev"],
    "accion": ["log_dolar_vol", "frec_saltos", "ret_20"],
    "reportes": ["reporte_esperado", "dias_desde_reporte"],
    "persistencia por accion": ["enc_otm_12m", "enc_mid_12m", "enc_bs_12m"],
    "paridad anterior": ["paridad_prev"],
    "calendario": ["frac_nh"],
}
SOMBRAS = ["sombra permutada", "sombra ruido fila", "sombra ruido fecha"]
TRAIN_FIN = pd.Timestamp("2023-12-31")
VAL_INI = pd.Timestamp("2024-01-01")
N_TRAIN = 700_000
REPS = 3


def preparar(df: pd.DataFrame) -> pd.DataFrame:
    rng = np.random.default_rng(ic.SEED)
    df = df[np.isfinite(df["res_bs"]) & np.isfinite(df["res_m"])].copy()
    num = df.select_dtypes("number").columns
    df[num] = df[num].replace([np.inf, -np.inf], np.nan)
    df["es_call"] = df["es_call"].astype(float)
    # sombras, del tamano de un grupo tipico
    perm = rng.permutation(len(df))
    df["sh_p1"] = df["log_iv_hv_prev"].to_numpy()[perm]
    df["sh_p2"] = df["otm"].to_numpy()[rng.permutation(len(df))]
    df["sh_f1"] = rng.normal(size=len(df))
    df["sh_f2"] = rng.normal(size=len(df))
    fechas = df["date"].unique()
    for k in (1, 2):
        m = pd.Series(rng.normal(size=len(fechas)), index=fechas)
        df[f"sh_d{k}"] = df["date"].map(m).to_numpy()
    return df


def grupos_con_sombras() -> dict:
    g = dict(GRUPOS)
    g["sombra permutada"] = ["sh_p1", "sh_p2"]
    g["sombra ruido fila"] = ["sh_f1", "sh_f2"]
    g["sombra ruido fecha"] = ["sh_d1", "sh_d2"]
    return g


def hgb(**kw):
    return HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, min_samples_leaf=500, l2_regularization=1.0,
                                         early_stopping=False, random_state=ic.SEED, **kw)


def r2(y, p):
    return 1 - np.mean((y - p) ** 2) / np.mean((y - np.mean(y)) ** 2)


def mejora_por_bloques(y, p_base, p_mod, block):
    # 1 - ECM(mod)/ECM(base) con IC por bloques de vencimiento
    bl = pd.DataFrame({"a": (y - p_mod) ** 2, "b": (y - p_base) ** 2}).groupby(np.asarray(block)).sum()
    return sc.boot_stat(bl, lambda t: 1 - t["a"] / t["b"], n_boot=500)


def interacciones(tr, va, feats, obj, r) -> list[dict]:
    Xtr, Xva = tr[feats], va[feats]
    ytr, yva = tr[obj].to_numpy(), va[obj].to_numpy()
    med = Xtr.median()
    mu, sd = Xtr.fillna(med).mean(), Xtr.fillna(med).std().replace(0, 1)
    Ztr = ((Xtr.fillna(med) - mu) / sd).assign(**{f"na_{c}": Xtr[c].isna().astype(float) for c in feats})
    Zva = ((Xva.fillna(med) - mu) / sd).assign(**{f"na_{c}": Xva[c].isna().astype(float) for c in feats})
    preds = {"cero (media de train)": np.full(len(yva), ytr.mean())}
    preds["lineal (ridge)"] = Ridge(alpha=10.0).fit(Ztr, ytr).predict(Zva)
    # aditivo, cada feature en su propio grupo de interaccion, igual que un GAM con arboles
    preds["aditivo (HGB sin interacciones)"] = hgb(interaction_cst=[[i] for i in range(len(feats))]).fit(Xtr, ytr).predict(Xva)
    preds["HGB profundidad 3"] = hgb(max_depth=3).fit(Xtr, ytr).predict(Xva)
    full = hgb().fit(Xtr, ytr)
    preds["HGB completo"] = full.predict(Xva)
    rows = []
    for k, p in preds.items():
        m = mejora_por_bloques(yva, preds["cero (media de train)"], p, va["expiration"])
        rows.append({"objetivo": obj, "modelo": k, "r2_val": r2(yva, p), "mejora_ecm": m[0], "lo": m[1], "hi": m[2]})
    # el salto de aditivo a completo es lo que aportan las interacciones
    m = mejora_por_bloques(yva, preds["aditivo (HGB sin interacciones)"], preds["HGB completo"], va["expiration"])
    rows.append({"objetivo": obj, "modelo": "completo sobre aditivo", "r2_val": np.nan, "mejora_ecm": m[0], "lo": m[1], "hi": m[2]})
    return rows, full


def importancia(model, va, feats, obj, grupos) -> pd.DataFrame:
    rng = np.random.default_rng(ic.SEED)
    X = va[feats].copy()
    y = va[obj].to_numpy()
    base = (y - model.predict(X)) ** 2
    ex = va["expiration"].to_numpy()
    orden = np.argsort(ex, kind="stable")
    bloques = np.split(orden, np.flatnonzero(np.diff(ex[orden])) + 1)
    rows = []
    for gname, cols in grupos.items():
        deltas = []
        for rep in range(REPS):
            # permutacion por bloques de vencimiento, cada bloque recibe las features de otro vencimiento
            perm = np.concatenate([bloques[i] for i in rng.permutation(len(bloques))])
            Xp = X.copy()
            Xp.iloc[orden, [X.columns.get_loc(c) for c in cols]] = X.iloc[perm][cols].to_numpy()
            deltas.append((y - model.predict(Xp)) ** 2 - base)
        d = np.mean(deltas, axis=0)
        bl = pd.DataFrame({"d": d, "b": base}).groupby(ex).sum()
        p, lo, hi = sc.boot_stat(bl, lambda t: t["d"] / t["b"], n_boot=500)
        rows.append({"objetivo": obj, "grupo": gname, "aumento_ecm": p, "lo": lo, "hi": hi, "n_feats": len(cols)})
    return pd.DataFrame(rows)


def doble_entrada(df) -> pd.DataFrame:
    d = df.copy()
    d["iv_hv_q"] = d.groupby("date")["log_iv_hv_prev"].rank(pct=True).pipe(lambda s: np.ceil(s * 5))
    d["size_q5"] = d.groupby("date")["log_dolar_vol"].rank(pct=True).pipe(lambda s: np.ceil(s * 5))
    d["spread_q5"] = d.groupby("date")["spread_atm_prev"].rank(pct=True).pipe(lambda s: np.ceil(s * 5))
    d["dte_b"] = pd.cut(d["dte"], [6, 14, 30, 60], labels=["7 a 14", "15 a 30", "31 a 60"])
    d["mny3"] = np.where(d["otm"] > 0.03, "OTM", np.where(d["otm"] < -0.03, "ITM", "ATM"))
    pares = [("mny3", "iv_hv_q"), ("dte_b", "reporte_esperado"), ("spread_q5", "size_q5"), ("mny3", "es_call")]
    rows = []
    for a, b in pares:
        for (va, vb), g in d.dropna(subset=[a, b]).groupby([a, b], observed=True):
            bl = g.groupby("expiration")[["p_mid", "p_bs_hv", "y"]].sum()
            rm = sc.boot_stat(bl, lambda t: t["p_mid"] / t["y"], n_boot=300)
            rb = sc.boot_stat(bl, lambda t: t["p_bs_hv"] / t["y"], n_boot=300)
            rows.append({"a": a, "va": str(va), "b": b, "vb": str(vb), "filas": len(g), "mercado": rm[0], "m_lo": rm[1],
                         "m_hi": rm[2], "bs_hv": rb[0], "b_lo": rb[1], "b_hi": rb[2]})
    return pd.DataFrame(rows)


def main():
    params = {"grupos": GRUPOS, "train_hasta_venc": str(TRAIN_FIN.date()), "val_desde": str(VAL_INI.date()),
              "n_train": N_TRAIN, "reps_perm": REPS, "hgb": "300 iter, lr 0.05, hoja 500, l2 1"}
    with tracking.run("eda_ins_modelo", params=params) as r:
        df = preparar(pd.read_parquet(ic.cache_path("feat_muestra")))
        grupos = grupos_con_sombras()
        feats = [c for cols in grupos.values() for c in cols]
        tr = df[df["expiration"] <= TRAIN_FIN]
        tr = tr.sample(min(N_TRAIN, len(tr)), random_state=ic.SEED)
        va = df[(df["date"] >= VAL_INI) & (df["expiration"] <= ic.CORTE)].reset_index(drop=True)
        r.log_data(filas_train=len(tr), filas_val=len(va), venc_val=int(va["expiration"].nunique()), features=feats)
        inter, imps, arboles = [], [], []
        for obj in ("res_bs", "res_m"):
            with r.step(f"interacciones_{obj}"):
                rows, full = interacciones(tr, va, feats, obj, r)
                inter += rows
                print(pd.DataFrame(rows).round(4).to_string(index=False), flush=True)
            with r.step(f"importancia_{obj}"):
                imp = importancia(full, va, feats, obj, grupos)
                imps.append(imp)
                print(imp.round(4).to_string(index=False), flush=True)
            with r.step(f"arbol_{obj}"):
                base = [c for c in feats if not c.startswith("sh_")]
                X = tr[base].fillna(tr[base].median())
                t = DecisionTreeRegressor(max_depth=3, min_samples_leaf=20_000, random_state=ic.SEED).fit(X, tr[obj])
                txt = export_text(t, feature_names=base, decimals=4)
                arboles.append(f"### {obj}\n\n```\n{txt}```\n")
                print(txt)
        I = pd.DataFrame(inter)
        ic.save_table(I, "mod_interacciones")
        P = pd.concat(imps)
        ic.save_table(P, "mod_importancia_grupos")
        (ic.FIG_DIR / "mod_arboles.txt").write_text("\n".join(arboles), encoding="utf-8")
        with r.step("doble_entrada"):
            D = doble_entrada(df[df["expiration"] <= ic.CORTE])
            ic.save_table(D, "mod_doble_entrada")
        with r.step("figuras"):
            fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
            for a, obj, tit in ((ax[0], "res_bs", "contra el residuo de BS con HV"), (ax[1], "res_m", "contra el residuo del mercado")):
                p = P[P["objetivo"] == obj].sort_values("aumento_ecm")
                col = ["#999999" if g.startswith("sombra") else "#1f77b4" for g in p["grupo"]]
                a.barh(p["grupo"], 100 * p["aumento_ecm"], color=col,
                       xerr=[100 * (p["aumento_ecm"] - p["lo"]), 100 * (p["hi"] - p["aumento_ecm"])])
                a.axvline(0, color="k", lw=0.8)
                a.set_xlabel("aumento del ECM en validacion al permutar el grupo (%)")
                a.set_title(f"Importancia por grupos, {tit}", fontsize=10)
            ic.savefig(fig, "mod_importancia_grupos")
            # heatmap moneyness por IV/HV
            fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
            t = D[(D["a"] == "mny3") & (D["b"] == "iv_hv_q")]
            for a, k, tit in ((ax[0], "mercado", "mercado"), (ax[1], "bs_hv", "BS con HV")):
                pv = t.pivot(index="va", columns="vb", values=k).loc[["ITM", "ATM", "OTM"]]
                im = a.imshow(np.log(pv.to_numpy()), cmap="RdBu_r", vmin=-0.6, vmax=0.6, aspect="auto")
                for i in range(pv.shape[0]):
                    for j in range(pv.shape[1]):
                        a.text(j, i, f"{pv.iloc[i, j]:.2f}", ha="center", va="center", fontsize=9)
                a.set_xticks(range(pv.shape[1]), [str(int(float(c))) for c in pv.columns])
                a.set_yticks(range(pv.shape[0]), pv.index)
                a.set_xlabel("quintil de log(IV/HV) anterior")
                a.set_title(f"Precio sobre pago, {tit}")
                a.grid(False)
            fig.colorbar(im, ax=ax, label="log(precio / pago)")
            FIGN = "mod_mny_por_ivhv"
            ic.FIG_DIR.mkdir(parents=True, exist_ok=True)
            fig.savefig(ic.FIG_DIR / f"{FIGN}.png")
            plt.close(fig)
        g = I[I["modelo"] == "completo sobre aditivo"]
        r.log_metrics(**{f"interaccion_{o}": float(v) for o, v in zip(g["objetivo"], g["mejora_ecm"])})


if __name__ == "__main__":
    main()
