# Baseline y escala, rivales y dos modelos triviales de ML evaluados en los folds walk forward
# curva   curva de aprendizaje de un HistGradientBoosting de sondeo en un fold, define el tamano de la muestra
# folds   BS con HV, BS con IV anterior, mercado, regresion lineal y HistGradientBoosting con defaults en cada fold
# Uso
#   .venv/Scripts/python scripts/baseline.py curva [--fold f1]
#   .venv/Scripts/python scripts/baseline.py folds --muestra 2000000

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.ensemble import HistGradientBoostingRegressor  # noqa: E402
from sklearn.impute import SimpleImputer  # noqa: E402
from sklearn.linear_model import LinearRegression  # noqa: E402
from sklearn.pipeline import make_pipeline  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

from opciones import data, evaluation, paths, tracking  # noqa: E402
from opciones import features as ft  # noqa: E402

SEED = 42
OUT_DIR = paths.ROOT / "reports" / "modelos"
LINEAR_FEATURES = ["otm", "T", "log_hv", "log_iv_hv_prev"]
EVAL_COLS = ["y", "p_bs_hv", "p_bs_iv_prev", "p_mid", "congelada", "otm", "es_call", "dte", "vixcls", "spread_rel",
             "bid_s", "ask_s"]
# columnas para la variante de vol efectiva (target log(rv / hv) y precio con BS)
VOL_COLS = ["rv_hasta_venc", "log_hv", "strike", "spot", "T", "r", "es_call"]
PROBE = {"max_iter": 300, "learning_rate": 0.1, "max_leaf_nodes": 31, "min_samples_leaf": 500,
         "early_stopping": False, "random_state": SEED}
CURVE_SIZES = [50_000, 200_000, 1_000_000, 3_000_000, 8_000_000]


# constantes dentro de cada fecha, el EDA mostro que el arbol las usa para recordar fechas de train
MARKET_FEATURES = ["log_vix", "pend_vix", "tasa_3m"]


def feature_list(sin_mercado: bool = False) -> list[str]:
    feats = data.load_feature_config().features
    return [f for f in feats if f not in MARKET_FEATURES] if sin_mercado else feats


def fold_rows(fold: str, part: str, columns, sample: float | None = None, u_from: float = 0.0) -> pd.DataFrame:
    # filas de train o valida de un fold, sample se queda con u en [u_from, u_from + sample)
    split = data.load_split()
    f = {x.name: x for x in split.folds}.get(fold)
    if fold == "final":
        start, end = split.test_start, None
    else:
        start, end = f.valid_start, f.valid_end
    filters = None
    if sample is not None:
        filters = [("u", ">=", u_from), ("u", "<", u_from + sample)]
    if part == "train":
        df = data.load_features(end=split.train_end(start), columns=[*columns, "u"], filters=filters)
    else:
        df = data.load_features(start=start, end=end, columns=[*columns, "u"], filters=filters)
    masks = data.fold_masks(df["date"], df["expiration"], split)
    tr, va = masks[fold]
    return df[tr if part == "train" else va].reset_index(drop=True)


def n_train_rows(fold: str) -> int:
    pairs = data.load_date_expirations()
    tr, _ = data.fold_masks(pairs["date"], pairs["expiration"])[fold]
    return int(pairs.loc[tr, "filas"].sum())


def cols_for(feats) -> list[str]:
    return list(dict.fromkeys([*feats, "y", *VOL_COLS]))


def fit_predict(model, cols, tr, va, objetivo: str = "directo") -> tuple[np.ndarray, float]:
    # directo aprende pago/S, vol aprende log(rv / hv) y valua con BS, devuelve la prediccion de pago/S
    t0 = time.perf_counter()
    if objetivo == "directo":
        model.fit(tr[cols], tr["y"])
        return model.predict(va[cols]), time.perf_counter() - t0
    z = ft.vol_target(tr)
    ok = np.isfinite(z)
    model.fit(tr.loc[ok, cols], z[ok])
    secs = time.perf_counter() - t0
    return ft.price_from_vol(va, model.predict(va[cols])), secs


def curve(r, fold: str, objetivo: str, sin_mercado: bool) -> None:
    feats = feature_list(sin_mercado)
    n_total = n_train_rows(fold)
    with r.step("valida"):
        va = fold_rows(fold, "valida", list(dict.fromkeys([*feats, *EVAL_COLS, *VOL_COLS])))
    r.log_data(fold=fold, filas_train_total=n_total, filas_valida=len(va),
               vencimientos_valida=int(va["expiration"].nunique()))
    rows = []
    # tope de 8 M filas por memoria (HGB pasa X a float64), el train completo del fold 1 son 17 M
    sizes = [s for s in CURVE_SIZES if s <= n_total]
    for size in sizes:
        frac = min(1.0, size / n_total)
        # dos replicas disjuntas de u para los tamanos chicos, una sola si no entran dos
        reps = [0.0, 0.5] if frac <= 0.5 and size <= 1_000_000 else [0.0]
        for u0 in reps:
            tr = fold_rows(fold, "train", cols_for(feats), sample=frac, u_from=u0)
            model = HistGradientBoostingRegressor(**PROBE)
            va["pred"], secs = fit_predict(model, feats, tr, va, objetivo)
            e = evaluation.evaluate(va, tramos={}, n_boot=500)
            row = {"filas": len(tr), "replica": u0, "segundos_fit": round(secs, 1), "ecm_x1e4": e.ecm["modelo"].point * 1e4,
                   "ecm_bajo": e.ecm["modelo"].low * 1e4, "ecm_alto": e.ecm["modelo"].high * 1e4,
                   "r2": e.r2["modelo"].point, "sesgo": e.sesgo["modelo"].point}
            for k in [*evaluation.RIVALS, "p_mid_liquido"]:
                row[f"mejora_{k}"] = e.mejora[k].point
                row[f"mejora_{k}_bajo"] = e.mejora[k].low
                row[f"mejora_{k}_alto"] = e.mejora[k].high
            rows.append(row)
            print(f"curva {len(tr)} filas {secs:.0f} s ecm {row['ecm_x1e4']:.3f} mejora bs_hv {row['mejora_p_bs_hv']:.4f}",
                  flush=True)
            del tr
    out = pd.DataFrame(rows)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tag = "_sin_mercado" if sin_mercado else ""
    out.to_csv(OUT_DIR / f"curva_aprendizaje_{fold}_{objetivo}{tag}.csv", index=False, float_format="%.6g")
    r.log_metrics(curva=out.to_dict(orient="records"))


def models(feats):
    # nombre: (modelo, features, objetivo)
    lin = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LinearRegression())
    return {"lineal": (lin, LINEAR_FEATURES, "directo"),
            "hgb_defaults": (HistGradientBoostingRegressor(random_state=SEED), feats, "directo"),
            "hgb_vol": (HistGradientBoostingRegressor(random_state=SEED), feats, "vol")}


def folds(r, n_sample: int, sin_mercado: bool) -> None:
    feats = feature_list(sin_mercado)
    split = data.load_split()
    summary, tramos = [], []
    for f in split.folds:
        n_total = n_train_rows(f.name)
        frac = min(1.0, n_sample / n_total)
        with r.step(f"{f.name}_carga"):
            tr = fold_rows(f.name, "train", cols_for(feats), sample=frac)
            va = fold_rows(f.name, "valida", list(dict.fromkeys([*feats, *EVAL_COLS, *VOL_COLS])))
        preds = {"p_bs_hv": va["p_bs_hv"], "p_bs_iv_prev": va["p_bs_iv_prev"], "p_mid": va["p_mid"]}
        for name, (model, cols, objetivo) in models(feats).items():
            with r.step(f"{f.name}_{name}"):
                preds[name], secs = fit_predict(model, cols, tr, va, objetivo)
            r.log_metrics(**{f"{f.name}_{name}_segundos_fit": round(secs, 1)})
        for name, p in preds.items():
            d = va.assign(pred=np.asarray(p, float))
            if name == "p_mid":
                d = d[~d["congelada"]]
            rivals = [k for k in evaluation.RIVALS if k != name]
            e = evaluation.evaluate(d, rivals=rivals, n_boot=1000)
            row = {"fold": f.name, "modelo": name, "filas_train": len(tr), "filas_valida": e.n_filas,
                   "vencimientos": e.n_vencimientos, "ecm_x1e4": e.ecm["modelo"].point * 1e4,
                   "r2": e.r2["modelo"].point, "sesgo": e.sesgo["modelo"].point,
                   "sesgo_bajo": e.sesgo["modelo"].low, "sesgo_alto": e.sesgo["modelo"].high}
            for k in e.mejora:
                row[f"mejora_{k}"] = e.mejora[k].point
                row[f"mejora_{k}_bajo"] = e.mejora[k].low
                row[f"mejora_{k}_alto"] = e.mejora[k].high
                p_ = e.pareado.get(k)
                row[f"venc_gana_{k}"] = f"{p_.losses_b}/{p_.n}" if p_ else ""
                row[f"wilcoxon_p_{k}"] = p_.wilcoxon.p_value if p_ else np.nan
            for _, cb in e.cara_barata.iterrows():
                row[f"{cb['lectura']}_frac"] = cb["fraccion"]
                row[f"{cb['lectura']}_pago_precio"] = cb["pago_sobre_precio"]
            summary.append(row)
            tramos.append(e.tramos.assign(fold=f.name, modelo=name))
            r.log_metrics(**{f"{f.name}_{name}": {k: v for k, v in row.items() if k not in ("fold", "modelo")}})
        print(f"{f.name} listo, train {len(tr)} valida {len(va)}", flush=True)
        del tr, va
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tag = "_sin_mercado" if sin_mercado else ""
    pd.DataFrame(summary).to_csv(OUT_DIR / f"baseline_folds{tag}.csv", index=False, float_format="%.6g")
    pd.concat(tramos).to_csv(OUT_DIR / f"baseline_tramos{tag}.csv", index=False, float_format="%.6g")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("etapa", choices=["curva", "folds"])
    ap.add_argument("--fold", default="f1")
    ap.add_argument("--muestra", type=int, default=2_000_000)
    ap.add_argument("--objetivo", choices=["directo", "vol"], default="directo")
    ap.add_argument("--sin-mercado", action="store_true")
    a = ap.parse_args()
    feats = feature_list()
    if a.etapa == "curva":
        with tracking.run("curva_aprendizaje", params={"fold": a.fold, "objetivo": a.objetivo, "sondeo": PROBE,
                                                       "sin_mercado": a.sin_mercado,
                                                       "tamanos": CURVE_SIZES}, features=feats) as r:
            curve(r, a.fold, a.objetivo, a.sin_mercado)
    else:
        with tracking.run("baseline", params={"muestra": a.muestra, "lineal": LINEAR_FEATURES, "sin_mercado": a.sin_mercado,
                                              "hgb": "defaults de sklearn"}, features=feature_list(a.sin_mercado)) as r:
            folds(r, a.muestra, a.sin_mercado)


if __name__ == "__main__":
    main()
