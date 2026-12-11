# Ensambles entre familias y comparacion pareada por vencimiento contra el punto de partida HGB
# ensambles  promedios simples y pesados (pesos en f1 a f6, aplicados en f7) en el espacio del precio y del log de la vol
# pareado    ECM sumado por (fold, vencimiento) de cada modelo confirmado contra hgb_ref, stats.paired_compare
# Uso
#   .venv/Scripts/python scripts/sel_familias_ens.py ensambles --modelos hgb_ref gam mlp et
#   .venv/Scripts/python scripts/sel_familias_ens.py pareado --modelos gam mlp et ens_precio_pesado

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.optimize import minimize  # noqa: E402

import seleccion as sel  # noqa: E402
import sel_familias as sf  # noqa: E402
from opciones import stats, tracking  # noqa: E402

TMP, OUT, FOLDS, TUNE = sf.TMP, sf.OUT, sf.FOLDS, sf.TUNE


def load_fold(f, models):
    _, ava = sf.load_valid(f, sub=False)
    atr = pd.read_parquet(TMP / f"{f}_tr_aux.parquet")
    P, S, St = [], [], []
    for m in models:
        d = pd.read_parquet(TMP / f"pred_{m}_{f}.parquet", columns=["pred", "pred_logvol"])
        P.append(d["pred"].to_numpy(float))
        S.append(d["pred_logvol"].to_numpy(float))
        St.append(np.load(TMP / f"trlogvol_{m}_{f}.npy").astype(float))
    return ava, atr, np.array(P), np.array(S), np.array(St)


def combine(space, w, ava, atr, P, S, St):
    w = np.asarray(w, float)
    if space == "precio":
        return w @ P
    fac = sf.cola_factors(atr, w @ St)
    return sf.apply_cola(ava, sf.bs(ava, w @ S), fac)


def gain(ava, p):
    # mejora sobre BS con HV en las filas comunes
    y, r = ava["y"].to_numpy(float), ava["p_bs_hv"].to_numpy(float)
    ok = np.isfinite(y) & np.isfinite(r) & np.isfinite(p)
    return 1 - np.sum((p[ok] - y[ok]) ** 2) / np.sum((r[ok] - y[ok]) ** 2)


def fit_weights(space, data, k):
    # pesos en el simplex que maximizan la mejora media sobre BS con HV en f1 a f6, en la submuestra u < 0.25
    def neg(theta):
        w = np.exp(theta - theta.max())
        w /= w.sum()
        return -np.mean([gain(d[0], combine(space, w, *d)) for d in data])

    if space == "precio":
        # en el espacio del precio el ECM es cuadratico en los pesos, se arma la matriz de residuos una vez
        mats = []
        for ava, _, P, _, _ in data:
            y, rv = ava["y"].to_numpy(float), ava["p_bs_hv"].to_numpy(float)
            ok = np.isfinite(y) & np.isfinite(rv) & np.isfinite(P).all(axis=0)
            E = P[:, ok] - y[ok]
            mats.append((E @ E.T) / np.sum((rv[ok] - y[ok]) ** 2))
        M = np.mean(mats, axis=0)

        def neg(theta):
            w = np.exp(theta - theta.max())
            w /= w.sum()
            return float(w @ M @ w)
    best = minimize(neg, np.zeros(k), method="Nelder-Mead", options={"maxiter": 40 * k, "xatol": 1e-3, "fatol": 1e-7})
    w = np.exp(best.x - best.x.max())
    return w / w.sum()


def subset(ava, P, S):
    m = (ava["u"] < 0.25).to_numpy()
    return ava[m].reset_index(drop=True), P[:, m], S[:, m]


def ensembles(r, models) -> None:
    k = len(models)
    combos = {}
    # el primero es el punto de partida, pares con el, el conjunto sin el y todos juntos
    sets = [(0, i) for i in range(1, k)] + [tuple(range(1, k)), tuple(range(k))]
    for c in dict.fromkeys(c for c in sets if len(c) >= 2):
        combos["+".join(models[i] for i in c)] = c
    # pesos con la submuestra de f1 a f6, un fold en memoria a la vez no alcanza para Nelder Mead, se guardan las sub
    data = []
    for f in TUNE:
        ava, atr, P, S, St = load_fold(f, models)
        a2, P2, S2 = subset(ava, P, S)
        idx = np.sort(np.random.default_rng(sf.SEED).choice(len(atr), 300_000, replace=False))
        data.append((a2, atr.iloc[idx].reset_index(drop=True), P2, S2, St[:, idx]))
        del ava, P, S, St
    weights = {}
    for name, c in combos.items():
        for space in ("precio", "logvol"):
            sub = [(d[0], d[1], d[2][list(c)], d[3][list(c)], d[4][list(c)]) for d in data]
            weights[(name, space, "simple")] = np.full(len(c), 1 / len(c))
            weights[(name, space, "pesado")] = fit_weights(space, sub, len(c))
            print(name, space, np.round(weights[(name, space, "pesado")], 3), flush=True)
    del data
    rows, per = [], []
    for f in FOLDS:
        ava, atr, P, S, St = load_fold(f, models)
        for (name, space, kind), w in weights.items():
            c = list(combos[name])
            p = combine(space, w, ava, atr, P[c], S[c], St[c])
            m, pe = sel.fold_metrics(ava, p)
            tag = f"ens_{space}_{kind}_{name}"
            rows.append({"modelo": tag, "fold": f, "pesos": " ".join(f"{x:.3f}" for x in w), **m})
            pe.columns = ["_".join(x) for x in pe.columns]
            per.append(pe.reset_index().assign(fold=f, modelo=tag))
        print(f"{f} listo", flush=True)
        del ava, atr, P, S, St
    res = pd.DataFrame(rows)
    res.to_csv(OUT / "familias_ensambles.csv", index=False, float_format="%.6g")
    pd.concat(per).to_parquet(TMP / "por_vencimiento_ensambles.parquet", index=False)
    summ = resumen(res)
    summ.to_csv(OUT / "familias_ensambles_resumen.csv", float_format="%.6g")
    r.log_metrics(resumen=summ.reset_index().to_dict("records"))
    print(summ.head(12).to_string(float_format=lambda x: f"{x:.4f}"))


def resumen(res):
    g6 = res[res["fold"] != "f7"].groupby("modelo")
    f7 = res[res["fold"] == "f7"].set_index("modelo")
    g = res.groupby("modelo")
    out = pd.DataFrame({"media_f1_f6": g6["mejora_p_bs_hv"].mean(), "min_f1_f6": g6["mejora_p_bs_hv"].min(),
                        "f7": f7["mejora_p_bs_hv"], "mediana_7": g["mejora_p_bs_hv"].median(),
                        "folds_bs_hv": g["mejora_p_bs_hv"].apply(lambda s: int((s > 0).sum())),
                        "mediana_mid": g["mejora_p_mid"].median(),
                        "folds_mid": g["mejora_p_mid"].apply(lambda s: int((s > 0).sum())),
                        "mediana_iv_prev": g["mejora_p_bs_iv_prev"].median(), "f7_mid": f7["mejora_p_mid"],
                        "sesgo": g["sesgo"].median(), "otm_lejos": g["sesgo_OTM lejos"].median(),
                        "otm_muy_lejos": g["sesgo_OTM muy lejos"].median()})
    return out.sort_values("media_f1_f6", ascending=False)


def paired(r, models) -> None:
    ref = pd.read_parquet(TMP / "por_vencimiento_hgb_ref.parquet")
    ens = TMP / "por_vencimiento_ensambles.parquet"
    pool = [pd.read_parquet(ens)] if ens.exists() else []
    for m in models:
        p = TMP / f"por_vencimiento_{m}.parquet"
        if p.exists():
            pool.append(pd.read_parquet(p))
    pool = pd.concat(pool)
    a = ref.set_index(["fold", "expiration"])["sse_modelo_sum"]
    rows = []
    for m in models:
        d = pool[pool["modelo"] == m]
        if d.empty:
            continue
        b = d.set_index(["fold", "expiration"])["sse_modelo_sum"]
        j = pd.concat([a, b], axis=1, keys=["a", "b"]).dropna()
        pc = stats.paired_compare(j["a"].to_numpy() * 1e4, j["b"].to_numpy() * 1e4, n_perm=20_000)
        tot = 1 - j["b"].sum() / j["a"].sum()
        rows.append({"modelo": m, "vencimientos": pc.n, "mejora_total_vs_hgb": tot, "venc_peor_que_hgb": pc.wins_b,
                     "venc_mejor_que_hgb": pc.losses_b, "dif_media_x1e4": pc.mean_diff.point, "ic_bajo": pc.mean_diff.low,
                     "ic_alto": pc.mean_diff.high, "p_signflip": pc.sign_flip.p_value, "p_wilcoxon": pc.wilcoxon.p_value,
                     "cohen_dz": pc.paired_t.effect})
        r.log_metrics(**{f"pareado_{m}": pc.to_dict()})
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "familias_pareado.csv", index=False, float_format="%.6g")
    print(out.to_string(float_format=lambda x: f"{x:.4g}"))


def table(models) -> None:
    # tabla markdown de los modelos confirmados y los ensambles, en porcentaje
    parts = [pd.read_csv(OUT / f"familias_confirmacion_{m}.csv") for m in models
             if (OUT / f"familias_confirmacion_{m}.csv").exists()]
    if (OUT / "familias_ensambles.csv").exists():
        parts.append(pd.read_csv(OUT / "familias_ensambles.csv"))
    res = pd.concat(parts)
    res = res[res["modelo"].isin(models)]
    summ = resumen(res)
    piv = res.pivot(index="modelo", columns="fold", values="mejora_p_bs_hv") * 100
    lines = ["| Modelo | " + " | ".join(FOLDS[:6]) + " | media f1 a f6 | f7 | mediana mid | folds mid | mediana iv_prev | sesgo "
             "| OTM lejos | OTM muy lejos |", "|" + "---|" * 15]
    for m in summ.index:
        s = summ.loc[m]
        lines.append(f"| {m} | " + " | ".join(f"{piv.loc[m, f]:.2f}" for f in FOLDS[:6]) +
                     f" | {s['media_f1_f6'] * 100:.2f} | {s['f7'] * 100:.2f} | {s['mediana_mid'] * 100:.2f} | "
                     f"{s['folds_mid']} | {s['mediana_iv_prev'] * 100:.2f} | {s['sesgo']:.3f} | {s['otm_lejos']:.2f} | "
                     f"{s['otm_muy_lejos']:.2f} |")
    print(chr(10).join(lines))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("etapa", choices=["ensambles", "pareado", "tabla"])
    ap.add_argument("--modelos", nargs="+", required=True)
    a = ap.parse_args()
    if a.etapa == "tabla":
        table(a.modelos)
        return
    with tracking.run(f"familias_{a.etapa}", params={"modelos": a.modelos}) as r:
        if a.etapa == "ensambles":
            ensembles(r, a.modelos)
        else:
            paired(r, a.modelos)


if __name__ == "__main__":
    main()
