# Busqueda de las familias que no son boosting sobre la vol efectiva, base iv y cola pooled, valuando con BS
# prep       arma arrays compactos por fold en %TEMP%/opciones_familias a partir del cache de seleccion
# ref        punto de partida HGB(max_iter=100) en los 7 folds con validacion completa
# estudio    Optuna sobre f1 a f6 en la submuestra u < 0.25 de la validacion
# confirmar  mejor configuracion de una familia en los 7 folds con validacion completa, guarda predicciones
# Uso
#   .venv/Scripts/python scripts/sel_familias.py prep
#   .venv/Scripts/python scripts/sel_familias.py estudio gam --minutos 120
#   .venv/Scripts/python scripts/sel_familias.py confirmar gam

import argparse
import json
import os
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
import optuna  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.ensemble import HistGradientBoostingRegressor  # noqa: E402

import baseline as bl  # noqa: E402
import seleccion as sel  # noqa: E402
import sel_familias_modelos as fm  # noqa: E402
from opciones import pricing, tracking  # noqa: E402

SEED = 42
TMP = Path(tempfile.gettempdir()) / "opciones_familias"
# sqlalchemy queda bloqueado por la politica de Windows, el estudio se guarda en un journal de Optuna (retomable)
DB = Path(tempfile.gettempdir()) / "opciones_optuna" / "familias.journal"
OUT = sel.OUT_DIR
FEATS = bl.feature_list(sin_mercado=True)
BINARY = ["es_call", "reporte_en_plazo_prev"]
FOLDS = [f"f{i}" for i in range(1, 8)]
TUNE = FOLDS[:6]
KEYS = ["date", "act_symbol", "expiration", "strike", "es_call"]
AUX_VA = ["base", "y", "p_bs_hv", "p_bs_iv_prev", "p_mid", "congelada", "k", "T", "r", "es_call", "otm", "expiration",
          "u"]
PAIRS = {"mny_T": ("log_moneyness", "T"), "ivhv_otm": ("log_iv_hv_prev", "otm"),
         "rep_T": ("reporte_en_plazo_prev", "T"), "call_mny": ("es_call", "log_moneyness"),
         "hv_T": ("log_hv", "T")}
POLY = ["log_moneyness", "T", "log_iv_hv_prev", "log_hv", "otm", "log_ivatm_hv_prev"]
KNN_SETS = {"base4": ["log_moneyness", "T", "log_iv_hv_prev", "log_hv"],
            "base5": ["log_moneyness", "T", "log_iv_hv_prev", "log_hv", "es_call"],
            "vol6": ["log_moneyness", "T", "log_iv_hv_prev", "log_hv", "log_ivatm_hv_prev", "es_call"]}


# datos
def prep(r) -> None:
    TMP.mkdir(parents=True, exist_ok=True)
    for f in FOLDS:
        with r.step(f"{f}_prep"):
            tr = pd.read_parquet(sel.cache_path(f, "train"), columns=[*FEATS, "date", "y", "rv_hasta_venc", "strike",
                                                                      "spot", "r"])
            np.save(TMP / f"{f}_tr_X.npy", tr[FEATS].to_numpy(np.float32))
            aux = pd.DataFrame({"z": sel.vol_target(tr, "iv"), "base": sel.vol_base(tr, "iv"), "y": tr["y"],
                                "k": tr["strike"] / tr["spot"], "T": tr["T"], "r": tr["r"], "es_call": tr["es_call"],
                                "otm": tr["otm"], "date": tr["date"]})
            aux.to_parquet(TMP / f"{f}_tr_aux.parquet", index=False)
            n_tr = len(tr)
            del tr, aux
            va = pd.read_parquet(sel.cache_path(f, "valida"), columns=list(dict.fromkeys(
                [*FEATS, *KEYS, "y", "p_bs_hv", "p_bs_iv_prev", "p_mid", "congelada", "spot", "r", "u"])))
            X = va[FEATS].to_numpy(np.float32)
            aux = pd.DataFrame({"base": sel.vol_base(va, "iv"), "y": va["y"], "p_bs_hv": va["p_bs_hv"],
                                "p_bs_iv_prev": va["p_bs_iv_prev"], "p_mid": va["p_mid"],
                                "congelada": va["congelada"].fillna(False).astype(bool), "k": va["strike"] / va["spot"],
                                "T": va["T"], "r": va["r"], "es_call": va["es_call"], "otm": va["otm"],
                                "expiration": va["expiration"], "u": va["u"]})
            va[KEYS].to_parquet(TMP / f"{f}_va_keys.parquet", index=False)
            del va
            np.save(TMP / f"{f}_va_X.npy", X)
            aux.to_parquet(TMP / f"{f}_va_aux.parquet", index=False)
            m = (aux["u"] < 0.25).to_numpy()
            np.save(TMP / f"{f}_vs_X.npy", X[m])
            aux[m].reset_index(drop=True).to_parquet(TMP / f"{f}_vs_aux.parquet", index=False)
            r.log_data(**{f"{f}_train": n_tr, f"{f}_valida": len(aux), f"{f}_valida_sub": int(m.sum())})
            print(f"{f} train {n_tr} valida {len(aux)} sub {int(m.sum())}", flush=True)
            del X, aux


def load_train(f):
    return np.load(TMP / f"{f}_tr_X.npy"), pd.read_parquet(TMP / f"{f}_tr_aux.parquet")


def load_valid(f, sub=True):
    tag = "vs" if sub else "va"
    return np.load(TMP / f"{f}_{tag}_X.npy"), pd.read_parquet(TMP / f"{f}_{tag}_aux.parquet")


def bs(aux, log_sigma):
    with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
        return pricing.bs_price(1.0, aux["k"].to_numpy(float), aux["T"].to_numpy(float), aux["r"].to_numpy(float),
                                0.0, np.exp(np.clip(np.asarray(log_sigma, float), -5, 2)),
                                aux["es_call"].to_numpy(float) > 0.5)


def cola_factors(atr, s_tr):
    # factor por tramo de moneyness, calls y puts juntos, igual que VolModel(cola="pooled")
    g = pd.DataFrame({"b": sel.otm_bins(atr), "y": atr["y"].to_numpy(float), "p": bs(atr, s_tr)})
    s = g.dropna().groupby("b")[["y", "p"]].sum()
    return (s["y"] / s["p"]).clip(0.3, 3.0)


def apply_cola(aux, p, factors):
    f = factors.reindex(pd.Index(sel.otm_bins(aux))).to_numpy(float)
    return p * np.where(np.isfinite(f), f, 1.0)


def fit_eval(model, f, sub=True):
    # entrena en el train del fold, devuelve metricas, precio y log sigma de validacion, log sigma de train y segundos
    Xtr, atr = load_train(f)
    z = atr["z"].to_numpy(float)
    ok = np.isfinite(z)
    if isinstance(model, fm.Mlp):
        model.dates = atr["date"].to_numpy()[ok]
    t0 = time.perf_counter()
    model.fit(Xtr[ok], z[ok])
    secs = time.perf_counter() - t0
    if sub:
        # en los trials la cola se estima con 300 mil filas del train para ahorrar tiempo
        idx = np.sort(np.random.default_rng(SEED).choice(len(Xtr), min(len(Xtr), 300_000), replace=False))
        Xtr, atr = Xtr[idx], atr.iloc[idx].reset_index(drop=True)
    s_tr = atr["base"].to_numpy(float) + model.predict(Xtr)
    fac = cola_factors(atr, s_tr)
    del Xtr
    Xva, ava = load_valid(f, sub)
    s_va = ava["base"].to_numpy(float) + model.predict(Xva)
    del Xva
    p = apply_cola(ava, bs(ava, s_va), fac)
    m, pe = sel.fold_metrics(ava, p)
    m["segundos_fit"] = round(secs, 1)
    return m, pe, p, s_va, s_tr


# familias
def build(fam: str, p: dict, final: bool = False):
    if fam in ("gamh", "mlph"):
        fam = fam[:-1]
    if fam == "gam":
        pairs = [PAIRS[k] for k in PAIRS if p.get(f"par_{k}")]
        return fm.Gam(FEATS, transform=p["transform"], knots=p["knots"], n_knots=p["n_knots"], degree=p["degree"],
                      alpha=p["alpha"], penal=p["penal"], pairs=pairs, n_knots_int=p.get("n_knots_int", 5),
                      poly=POLY if p.get("poly") else (), extrapolation=p["extrapolation"], binary=BINARY,
                      loss=p.get("loss", "ls"), epsilon=p.get("epsilon", 1.35))
    if fam == "mlp":
        seeds = tuple(range(SEED, SEED + p.get("n_seeds", 3))) if final else (SEED,)
        return fm.Mlp(FEATS, hidden=tuple(json.loads(p["hidden"])), activation=p["activation"], alpha=p["alpha"],
                      lr=p["lr"], batch=p["batch"], transform=p["transform"], n_rows=p["n_rows"],
                      max_epochs=40 if final else 25, patience=4 if final else 3, max_secs=900 if final else 240,
                      seeds=seeds, binary=BINARY, clip_q=p.get("clip_q", 0.0))
    if fam in ("rf", "et"):
        n_est = p.get("n_estimators_final", 150) if final else p["n_estimators"]
        return fm.Forest(FEATS, kind=fam, n_estimators=n_est, max_features=p["max_features"],
                         min_samples_leaf=p["min_samples_leaf"], max_samples=p.get("max_samples"),
                         bootstrap=p.get("bootstrap", True), n_jobs=int(os.environ.get("OMP_NUM_THREADS", 4)),
                         binary=BINARY)
    if fam == "lin":
        return fm.Linear(FEATS, kind=p["kind"], transform=p["transform"], alpha=p["alpha"],
                         l1_ratio=p.get("l1_ratio", 0.5), epsilon=p.get("epsilon", 1.35),
                         poly=POLY if p.get("poly") else (), n_fit=p.get("n_fit", 1_000_000), binary=BINARY)
    if fam == "knn":
        cols = KNN_SETS[p["cols"]]
        w = [p.get("w_mny", 1.0), p.get("w_T", 1.0)] + [1.0] * (len(cols) - 2)
        return fm.Knn(FEATS, cols=cols, weights=w, k=p["k"], weighting=p["weighting"], n_fit=p["n_fit"],
                      n_jobs=int(os.environ.get("OMP_NUM_THREADS", 4)))
    raise ValueError(fam)


# segunda ronda, la estructura del mejor de la primera con perdida robusta (Huber por IRLS en el GAM, recorte en el MLP)
GAM_R1 = {"transform": "none", "knots": "uniform", "n_knots": 12, "degree": 1, "alpha": 64395.92122964823, "penal": "diff2",
          "par_mny_T": True, "par_ivhv_otm": False, "par_rep_T": True, "par_call_mny": True, "par_hv_T": False,
          "n_knots_int": 7, "poly": True, "extrapolation": "constant"}
MLP_R1 = {"hidden": "[128, 64]", "activation": "relu", "alpha": 1.1713547020666404e-05, "lr": 0.000500603594985837,
          "batch": 256, "transform": "std", "n_rows": 600_000}


def suggest(fam: str, t: optuna.Trial) -> dict:
    if fam == "gamh":
        return {**GAM_R1, "loss": "huber", "epsilon": t.suggest_float("epsilon", 0.8, 3.0, log=True),
                "alpha": t.suggest_float("alpha", 1e3, 1e6, log=True), "n_knots": t.suggest_int("n_knots", 8, 16),
                "degree": t.suggest_int("degree", 1, 2)}
    if fam == "mlph":
        return {**MLP_R1, "clip_q": t.suggest_float("clip_q", 0.002, 0.05, log=True),
                "alpha": t.suggest_float("alpha", 1e-6, 1e-2, log=True), "lr": t.suggest_float("lr", 2e-4, 1.5e-3, log=True)}
    if fam == "gam":
        p = {"transform": t.suggest_categorical("transform", ["quantile", "yeo", "none"])}
        p["knots"] = "uniform" if p["transform"] == "quantile" else t.suggest_categorical("knots", ["quantile", "uniform"])
        p["n_knots"] = t.suggest_int("n_knots", 4, 20)
        p["degree"] = t.suggest_int("degree", 1, 3)
        p["alpha"] = t.suggest_float("alpha", 1e-4, 1e5, log=True)
        p["penal"] = t.suggest_categorical("penal", ["ridge", "diff2"])
        for k in PAIRS:
            p[f"par_{k}"] = t.suggest_categorical(f"par_{k}", [False, True])
        if any(p[f"par_{k}"] for k in PAIRS):
            p["n_knots_int"] = t.suggest_int("n_knots_int", 3, 7)
        p["poly"] = t.suggest_categorical("poly", [False, True])
        p["extrapolation"] = t.suggest_categorical("extrapolation", ["constant", "linear"])
        return p
    if fam == "mlp":
        return {"hidden": t.suggest_categorical("hidden", ["[32]", "[64]", "[128]", "[64, 32]", "[128, 64]",
                                                           "[256, 128]", "[128, 64, 32]", "[256, 128, 64]"]),
                "activation": t.suggest_categorical("activation", ["relu", "tanh"]),
                "alpha": t.suggest_float("alpha", 1e-6, 1e-1, log=True),
                "lr": t.suggest_float("lr", 1e-4, 3e-3, log=True),
                "batch": t.suggest_categorical("batch", [256, 512, 1024, 2048, 4096]),
                "transform": t.suggest_categorical("transform", ["normal", "yeo", "std"]),
                "n_rows": t.suggest_categorical("n_rows", [300_000, 600_000, 1_000_000])}
    if fam == "rf":
        return {"n_estimators": 60, "max_features": t.suggest_float("max_features", 0.1, 1.0),
                "min_samples_leaf": t.suggest_int("min_samples_leaf", 20, 3000, log=True),
                "max_samples": t.suggest_float("max_samples", 0.05, 0.5, log=True)}
    if fam == "et":
        # sin bootstrap cada arbol ve el millon de filas y no entra en tiempo, se submuestrea como en rf
        return {"n_estimators": 60, "max_features": t.suggest_float("max_features", 0.1, 1.0),
                "min_samples_leaf": t.suggest_int("min_samples_leaf", 20, 3000, log=True),
                "max_samples": t.suggest_float("max_samples", 0.05, 0.5, log=True), "bootstrap": True}
    if fam == "lin":
        p = {"kind": t.suggest_categorical("kind", ["ridge", "lasso", "enet", "huber"]),
             "transform": t.suggest_categorical("transform", ["std", "yeo", "normal", "quantile"]),
             "poly": t.suggest_categorical("poly", [False, True])}
        if p["kind"] == "ridge":
            p["alpha"] = t.suggest_float("alpha_ridge", 1e-2, 1e7, log=True)
        elif p["kind"] == "huber":
            p["alpha"] = t.suggest_float("alpha_huber", 1e-6, 1e1, log=True)
            p["epsilon"] = t.suggest_float("epsilon", 1.05, 3.0)
            p["n_fit"] = 200_000
        else:
            p["alpha"] = t.suggest_float("alpha_l1", 1e-6, 1e-1, log=True)
            p["n_fit"] = 300_000
            if p["kind"] == "enet":
                p["l1_ratio"] = t.suggest_float("l1_ratio", 0.05, 0.95)
        return p
    if fam == "knn":
        return {"cols": t.suggest_categorical("cols", list(KNN_SETS)), "k": t.suggest_int("k", 20, 2000, log=True),
                "weighting": t.suggest_categorical("weighting", ["uniform", "distance"]),
                "n_fit": t.suggest_categorical("n_fit", [100_000, 300_000, 1_000_000]),
                "w_mny": t.suggest_float("w_mny", 0.3, 3.0, log=True), "w_T": t.suggest_float("w_T", 0.3, 3.0, log=True)}
    raise ValueError(fam)


def objective_value(vals) -> float:
    v = np.asarray(vals)
    return float(v.mean() + 2.0 * np.minimum(v, 0).sum())


def write_row(log, row):
    with open(log, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(row, default=str) + chr(10))


def storage():
    from optuna.storages import JournalStorage
    from optuna.storages.journal import JournalFileBackend, JournalFileOpenLock
    DB.parent.mkdir(parents=True, exist_ok=True)
    return JournalStorage(JournalFileBackend(str(DB), lock_obj=JournalFileOpenLock(str(DB))))


def study(r, fam: str, minutos: float, n_trials: int) -> None:
    DB.parent.mkdir(parents=True, exist_ok=True)
    st = optuna.create_study(study_name=f"familias_{fam}", storage=storage(), direction="maximize",
                             load_if_exists=True, sampler=optuna.samplers.TPESampler(seed=SEED),
                             pruner=optuna.pruners.MedianPruner(n_startup_trials=6, n_warmup_steps=1))
    log = OUT / f"familias_trials_{fam}.jsonl"

    def obj(t):
        p = suggest(fam, t)
        vals, row = [], {"trial": t.number, **{k: str(v) for k, v in p.items()}}
        t0 = time.perf_counter()
        for i, f in enumerate(TUNE):
            m, _, _, _, _ = fit_eval(build(fam, p), f, sub=True)
            vals.append(m["mejora_p_bs_hv"])
            row.update({f"{f}_bs_hv": m["mejora_p_bs_hv"], f"{f}_mid": m["mejora_p_mid"],
                        f"{f}_iv_prev": m["mejora_p_bs_iv_prev"], f"{f}_seg": m["segundos_fit"]})
            t.set_user_attr(f, {k: m[k] for k in ("mejora_p_bs_hv", "mejora_p_mid", "mejora_p_bs_iv_prev", "sesgo")})
            t.report(float(np.mean(vals)), i)
            if t.should_prune():
                row.update(estado="podado", valor=float(np.mean(vals)), segundos=round(time.perf_counter() - t0))
                write_row(log, row)
                raise optuna.TrialPruned()
        v = objective_value(vals)
        row.update(estado="ok", valor=v, media=float(np.mean(vals)), segundos=round(time.perf_counter() - t0))
        write_row(log, row)
        print(f"{fam} trial {t.number} {v:+.5f} {round(time.perf_counter() - t0)}s {p}", flush=True)
        return v

    st.optimize(obj, timeout=minutos * 60, n_trials=n_trials, gc_after_trial=True, catch=(MemoryError, ValueError))
    done = [t for t in st.trials if t.state == optuna.trial.TrialState.COMPLETE]
    r.log_metrics(trials=len(st.trials), completos=len(done), mejor=st.best_value if done else None,
                  mejor_params=st.best_params if done else None)
    if done:
        print(f"{fam} mejor {st.best_value:+.5f} {st.best_params}", flush=True)


def best_params(fam: str) -> dict:
    over = OUT / f"familias_params_{fam}.json"
    if over.exists():
        return json.loads(over.read_text(encoding="utf-8"))
    st = optuna.load_study(study_name=f"familias_{fam}", storage=storage())
    t = st.best_trial
    p = dict(t.params)
    if fam == "gamh":
        p = {**GAM_R1, "loss": "huber", **p}
    if fam == "mlph":
        p = {**MLP_R1, **p}
    for k in ("alpha_ridge", "alpha_huber", "alpha_l1"):
        if k in p:
            p["alpha"] = p.pop(k)
    if fam == "gam" and p.get("transform") == "quantile":
        p["knots"] = "uniform"
    if fam == "lin" and p["kind"] != "ridge":
        p["n_fit"] = 200_000 if p["kind"] == "huber" else 300_000
    return p


def save_preds(name, f, p, s_va, s_tr):
    keys = pd.read_parquet(TMP / f"{f}_va_keys.parquet")
    keys.assign(pred=p.astype(np.float32), pred_logvol=s_va.astype(np.float32)).to_parquet(
        TMP / f"pred_{name}_{f}.parquet", index=False)
    np.save(TMP / f"trlogvol_{name}_{f}.npy", s_tr.astype(np.float32))


def confirm(r, name: str, fam: str, p: dict) -> None:
    rows, per = [], []
    for f in FOLDS:
        model = HistGradientBoostingRegressor(max_iter=100, random_state=SEED, early_stopping=False) \
            if fam == "hgb" else build(fam, p, final=True)
        with r.step(f"{f}_{name}"):
            m, pe, pr, s_va, s_tr = fit_eval(model, f, sub=False)
        save_preds(name, f, pr, s_va, s_tr)
        if fam == "mlp":
            m["epocas"] = str(model.epochs)
        rows.append({"modelo": name, "fold": f, **m})
        pe.columns = ["_".join(c) for c in pe.columns]
        per.append(pe.reset_index().assign(fold=f, modelo=name))
        print(f"{name} {f} bs_hv {m['mejora_p_bs_hv']:+.4f} mid {m['mejora_p_mid']:+.4f} iv_prev "
              f"{m['mejora_p_bs_iv_prev']:+.4f} sesgo {m['sesgo']:.3f} {m['segundos_fit']}s", flush=True)
    res = pd.DataFrame(rows)
    res.to_csv(OUT / f"familias_confirmacion_{name}.csv", index=False, float_format="%.6g")
    pd.concat(per).to_parquet(TMP / f"por_vencimiento_{name}.parquet", index=False)
    s = res[res["fold"] != "f7"]
    r.log_metrics(params=p, media_f1_f6=float(s["mejora_p_bs_hv"].mean()), mediana_7=float(res["mejora_p_bs_hv"].median()),
                  f7=float(res.loc[res["fold"] == "f7", "mejora_p_bs_hv"].iloc[0]),
                  folds=res[["fold", "mejora_p_bs_hv", "mejora_p_mid", "mejora_p_bs_iv_prev", "sesgo"]].to_dict("records"))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("etapa", choices=["prep", "ref", "estudio", "confirmar"])
    ap.add_argument("fam", nargs="?", default="gam")
    ap.add_argument("--minutos", type=float, default=60)
    ap.add_argument("--trials", type=int, default=1000)
    ap.add_argument("--nombre", default=None)
    a = ap.parse_args()
    if a.etapa == "prep":
        with tracking.run("familias_prep", params={"tmp": str(TMP)}, features=FEATS) as r:
            prep(r)
    elif a.etapa == "ref":
        with tracking.run("familias_ref_hgb", params={"max_iter": 100, "base": "iv", "cola": "pooled"},
                          features=FEATS) as r:
            confirm(r, "hgb_ref", "hgb", {})
    elif a.etapa == "estudio":
        with tracking.run(f"familias_estudio_{a.fam}", params={"fam": a.fam, "minutos": a.minutos, "folds": TUNE,
                                                               "valida": "u < 0.25", "base": "iv", "cola": "pooled"},
                          features=FEATS) as r:
            study(r, a.fam, a.minutos, a.trials)
    else:
        p = best_params(a.fam)
        name = a.nombre or a.fam
        with tracking.run(f"familias_confirmar_{name}", params={"fam": a.fam, **p}, features=FEATS) as r:
            confirm(r, name, a.fam, p)


if __name__ == "__main__":
    main()
