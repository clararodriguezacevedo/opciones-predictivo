# Busqueda de hiperparametros de arboles (HGB de sklearn y XGBoost) para la vol efectiva
# optuna     estudio TPE en f1 a f6 con la validacion submuestreada (u < 0.25), pruner por fold
# confirmar  configuraciones elegidas en los 7 folds con la validacion completa, por vencimiento para el pareado
# tamano     el mejor con 1, 2 y 4 M filas de train
# Uso
#   .venv/Scripts/python scripts/sel_arboles.py optuna --familia hgb --trials 200 --hasta 03:00
#   .venv/Scripts/python scripts/sel_arboles.py confirmar --configs reports/modelos/arboles_confirmar.json

import argparse
import json
import os
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "4")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
import optuna  # noqa: E402
import pandas as pd  # noqa: E402
from optuna.storages import JournalStorage  # noqa: E402
from optuna.storages.journal import JournalFileBackend, JournalFileOpenLock  # noqa: E402

from opciones import arboles as ab  # noqa: E402
from opciones import paths, tracking  # noqa: E402

OUT = paths.ROOT / "reports" / "modelos"
# sqlite no sirve, la politica de Windows bloquea la DLL de sqlalchemy, se usa el journal de archivo de optuna
DB = Path(ab.tempfile.gettempdir()) / "opciones_optuna" / "arboles.journal"
FOLDS_TUNE = ["f1", "f2", "f3", "f4", "f5", "f6"]
FOLDS_ALL = [*FOLDS_TUNE, "f7"]
MAX_FIT_S = float(os.environ.get("ARBOLES_MAX_FIT_S", 300))
START = {"familia": "hgb", "learning_rate": 0.1, "max_iter": 100, "w": 1.0, "cola": "6", "es": "ninguno"}


def objective_value(m: list[float]) -> float:
    # media de la mejora sobre BS con HV con penalidad por fold negativo
    m = np.asarray(m)
    return float(m.mean() - 2.0 * np.clip(-m, 0, None).sum())


def suggest_hgb2(trial: optuna.Trial) -> dict:
    # segunda ronda de hgb, acotada a la region buena de la primera (perdida mediana, poco profundo, cola encogida)
    c = {"familia": "hgb"}
    c["w"] = trial.suggest_float("w", 0.6, 1.0)
    c["cola"] = trial.suggest_categorical("cola", ["6", "9"])
    c["alpha"] = trial.suggest_float("alpha", 0.1, 0.9)
    c["learning_rate"] = trial.suggest_float("learning_rate", 0.02, 0.2, log=True)
    c["es"] = trial.suggest_categorical("es", ["perdida", "perdida_refit"])
    c["max_iter"] = trial.suggest_int("max_iter", 100, 1500, log=True)
    c["mono"] = trial.suggest_categorical("mono", list(ab.MONO))
    c["inter"] = trial.suggest_categorical("inter", ["ninguna", "contrato_vs_accion", "contrato_vol",
                                                     "accion_sin_sup"])
    c["loss"] = trial.suggest_categorical("loss", ["absolute_error", "quantile"])
    if c["loss"] == "quantile":
        c["quantile"] = trial.suggest_float("quantile", 0.4, 0.6)
    c["max_leaf_nodes"] = trial.suggest_int("max_leaf_nodes", 7, 63, log=True)
    c["max_depth"] = trial.suggest_int("max_depth", 2, 6)
    c["min_samples_leaf"] = trial.suggest_int("min_samples_leaf", 100, 20000, log=True)
    c["l2_regularization"] = trial.suggest_float("l2_regularization", 0.0, 50.0)
    c["max_features"] = trial.suggest_float("max_features", 0.15, 0.6)
    c["max_bins"] = trial.suggest_categorical("max_bins", [31, 63, 127])
    return c


def suggest_xgb2(trial: optuna.Trial) -> dict:
    # segunda ronda de xgb, arboles chicos con early stopping (la primera ronda era demasiado lenta)
    c = {"familia": "xgb"}
    c["w"] = trial.suggest_float("w", 0.0, 1.0)
    c["cola"] = trial.suggest_categorical("cola", ["6", "9"])
    c["alpha"] = trial.suggest_float("alpha", 0.1, 0.9)
    c["learning_rate"] = trial.suggest_float("learning_rate", 0.02, 0.3, log=True)
    c["es"] = trial.suggest_categorical("es", ["perdida", "perdida_refit"])
    c["max_iter"] = trial.suggest_int("max_iter", 100, 1500, log=True)
    c["mono"] = trial.suggest_categorical("mono", list(ab.MONO))
    c["inter"] = trial.suggest_categorical("inter", ["ninguna", "contrato_vs_accion", "contrato_vol",
                                                     "accion_sin_sup"])
    c["objective"] = trial.suggest_categorical("objective", ["reg:squarederror", "reg:pseudohubererror",
                                                             "reg:absoluteerror"])
    if c["objective"] == "reg:pseudohubererror":
        c["huber_slope"] = trial.suggest_float("huber_slope", 0.05, 1.0, log=True)
    c["grow_policy"] = trial.suggest_categorical("grow_policy", ["depthwise", "lossguide"])
    c["max_depth"] = trial.suggest_int("max_depth", 2, 6)
    if c["grow_policy"] == "lossguide":
        c["max_leaves"] = trial.suggest_int("max_leaves", 7, 63, log=True)
    c["min_child_weight"] = trial.suggest_float("min_child_weight", 1.0, 5000.0, log=True)
    c["subsample"] = trial.suggest_float("subsample", 0.4, 1.0)
    c["colsample_bytree"] = trial.suggest_float("colsample_bytree", 0.2, 1.0)
    c["colsample_bylevel"] = trial.suggest_float("colsample_bylevel", 0.3, 1.0)
    c["lambda"] = trial.suggest_float("lambda", 1e-2, 100.0, log=True)
    c["alpha_l1"] = trial.suggest_float("alpha_l1", 1e-4, 10.0, log=True)
    c["gamma"] = trial.suggest_float("gamma", 1e-6, 1.0, log=True)
    c["max_bins"] = trial.suggest_categorical("max_bins", [64, 128, 256])
    return c


def suggest(trial: optuna.Trial, familia: str) -> dict:
    if familia == "hgb2":
        return suggest_hgb2(trial)
    if familia == "xgb2":
        return suggest_xgb2(trial)
    c = {"familia": familia}
    base = trial.suggest_categorical("base", ["iv", "hv", "blend"])
    c["w"] = {"iv": 1.0, "hv": 0.0}.get(base) if base != "blend" else trial.suggest_float("w", 0.1, 0.9)
    c["cola"] = trial.suggest_categorical("cola", ["ninguna", "4", "6", "9"])
    if c["cola"] != "ninguna":
        c["alpha"] = trial.suggest_float("alpha", 0.3, 1.0)
    c["learning_rate"] = trial.suggest_float("learning_rate", 0.01, 0.3, log=True)
    c["es"] = trial.suggest_categorical("es", ["ninguno", "perdida", "perdida_refit"])
    c["max_iter"] = trial.suggest_int("max_iter", 30, 2000, log=True)
    c["mono"] = trial.suggest_categorical("mono", list(ab.MONO))
    c["inter"] = trial.suggest_categorical("inter", list(ab.INTER))
    if familia == "hgb":
        c["loss"] = trial.suggest_categorical("loss", ["squared_error", "absolute_error", "quantile"])
        c["max_leaf_nodes"] = trial.suggest_int("max_leaf_nodes", 7, 255, log=True)
        d = trial.suggest_int("max_depth", 2, 16)
        c["max_depth"] = None if d >= 16 else d
        c["min_samples_leaf"] = trial.suggest_int("min_samples_leaf", 20, 50000, log=True)
        c["l2_regularization"] = trial.suggest_float("l2_regularization", 0.0, 50.0)
        c["max_features"] = trial.suggest_float("max_features", 0.3, 1.0)
        c["max_bins"] = trial.suggest_categorical("max_bins", [63, 127, 255])
    else:
        c["objective"] = trial.suggest_categorical("objective", ["reg:squarederror", "reg:pseudohubererror",
                                                                 "reg:absoluteerror"])
        if c["objective"] == "reg:pseudohubererror":
            c["huber_slope"] = trial.suggest_float("huber_slope", 0.05, 1.0, log=True)
        c["grow_policy"] = trial.suggest_categorical("grow_policy", ["depthwise", "lossguide"])
        if c["grow_policy"] == "lossguide":
            c["max_leaves"] = trial.suggest_int("max_leaves", 7, 255, log=True)
            c["max_depth"] = trial.suggest_int("max_depth_lg", 0, 12)
        else:
            c["max_depth"] = trial.suggest_int("max_depth", 2, 12)
        c["min_child_weight"] = trial.suggest_float("min_child_weight", 1.0, 5000.0, log=True)
        c["subsample"] = trial.suggest_float("subsample", 0.4, 1.0)
        c["colsample_bytree"] = trial.suggest_float("colsample_bytree", 0.3, 1.0)
        c["colsample_bylevel"] = trial.suggest_float("colsample_bylevel", 0.3, 1.0)
        c["lambda"] = trial.suggest_float("lambda", 1e-3, 100.0, log=True)
        c["alpha_l1"] = trial.suggest_float("alpha_l1", 1e-4, 10.0, log=True)
        c["gamma"] = trial.suggest_float("gamma", 1e-6, 1.0, log=True)
        c["max_bins"] = trial.suggest_categorical("max_bins", [64, 128, 256])
    return c


def fit_model(cfg: dict, tr: dict, refit: bool = False):
    return ab.TreeVol(cfg).fit(tr, refit=refit)


def load_tune() -> dict:
    data = {}
    for f in FOLDS_TUNE:
        data[f] = (ab.load_fold(f, "train"), ab.load_fold(f, "valida", sub_u=0.25))
        print(f"{f} cargado train {len(data[f][0]['y'])} valida {len(data[f][1]['y'])}", flush=True)
    return data


def until(hhmm: str) -> float:
    # segundos hasta la hora pedida (hoy o manana)
    now = datetime.now()
    h, m = map(int, hhmm.split(":"))
    t = now.replace(hour=h, minute=m, second=0, microsecond=0)
    if t <= now:
        t += timedelta(days=1)
    return (t - now).total_seconds()


def run_optuna(r, familia: str, n_trials: int, hasta: str, estudio: str, enqueue: list[dict]) -> None:
    data = load_tune()
    DB.parent.mkdir(parents=True, exist_ok=True)
    storage = JournalStorage(JournalFileBackend(str(DB), lock_obj=JournalFileOpenLock(str(DB))))
    study = optuna.create_study(study_name=estudio, storage=storage, direction="maximize",
                                sampler=optuna.samplers.TPESampler(seed=42, multivariate=True, n_startup_trials=20),
                                pruner=optuna.pruners.MedianPruner(n_startup_trials=12, n_warmup_steps=1),
                                load_if_exists=True)
    for p in enqueue:
        study.enqueue_trial(p, skip_if_exists=True)
    csv = OUT / f"arboles_trials_{estudio}.csv"

    def obj(trial):
        cfg = suggest(trial, familia)
        mej, row, t0 = [], {"trial": trial.number}, time.perf_counter()
        for i, f in enumerate(FOLDS_TUNE):
            tr, va = data[f]
            model = fit_model(cfg, tr)
            m = ab.fold_metrics(va, model.predict(va))
            mej.append(m["mejora_p_bs_hv"])
            row.update({f"{f}_bs_hv": m["mejora_p_bs_hv"], f"{f}_mid": m["mejora_p_mid"],
                        f"{f}_iv_prev": m["mejora_p_bs_iv_prev"], f"{f}_sesgo": m["sesgo"],
                        f"{f}_n": int(np.mean(model.n_best)), f"{f}_s": round(model.fit_secs, 1),
                        f"{f}_otm_muy_lejos": m.get("sesgo_OTM muy lejos", np.nan)})
            trial.report(float(np.mean(mej)), i)
            # tope de tiempo por fold, un fit mas largo no entra en la noche
            if trial.should_prune() or model.fit_secs > MAX_FIT_S:
                row.update(estado="podado", valor=np.nan)
                _append(csv, row, cfg, time.perf_counter() - t0)
                raise optuna.TrialPruned()
        val = objective_value(mej)
        row.update(estado="ok", valor=val, media_bs_hv=float(np.mean(mej)), min_bs_hv=float(np.min(mej)),
                   media_mid=float(np.mean([row[f"{f}_mid"] for f in FOLDS_TUNE])),
                   media_iv_prev=float(np.mean([row[f"{f}_iv_prev"] for f in FOLDS_TUNE])))
        _append(csv, row, cfg, time.perf_counter() - t0)
        secs = time.perf_counter() - t0
        print(f"trial {trial.number} {val:+.5f} mid {row['media_mid']:+.5f} {secs:.0f}s", flush=True)
        return val

    study.optimize(obj, n_trials=n_trials, timeout=until(hasta), gc_after_trial=True)
    done = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
    best = study.best_trial
    r.log_metrics(trials=len(study.trials), completos=len(done), mejor_valor=best.value, mejor_params=best.params)
    print(f"mejor trial {best.number} {best.value:+.5f} {best.params}", flush=True)


def _append(csv: Path, row: dict, cfg: dict, secs: float) -> None:
    # columnas fijas, los trials podados no tienen todos los folds
    cols = ["trial", *[f"{f}_{k}" for f in FOLDS_TUNE for k in ["bs_hv", "mid", "iv_prev", "sesgo", "n", "s",
                                                                 "otm_muy_lejos"]],
            "estado", "valor", "media_bs_hv", "min_bs_hv", "media_mid", "media_iv_prev", "segundos", "cfg"]
    rec = {**row, "segundos": round(secs, 1), "cfg": json.dumps(cfg)}
    pd.DataFrame([rec]).reindex(columns=cols).to_csv(csv, mode="a", header=not csv.exists(), index=False,
                                                     float_format="%.6g")


def confirm(r, configs: dict, tag: str, folds: list[str], refit: bool) -> None:
    rows, pes = [], []
    for f in folds:
        tr = ab.load_fold(f, "train")
        va = ab.load_fold(f, "valida")
        for name, cfg in configs.items():
            with r.step(f"{f}_{name}"):
                trn = big_train(f, cfg["n_train"]) if cfg.get("n_train") else tr
                model = fit_model(cfg, trn, refit=refit)
                del trn
                m, pe = ab.fold_metrics(va, model.predict(va), per_exp=True)
            rows.append({"modelo": name, "fold": f, "n_arboles": int(np.mean(model.n_best)),
                         "segundos_fit": round(model.fit_secs, 1), **m})
            pes.append(pe.groupby("expiration").sum(min_count=1).reset_index().assign(fold=f, modelo=name))
            print(f"{f} {name} bs_hv {m['mejora_p_bs_hv']:+.4f} mid {m['mejora_p_mid']:+.4f} "
                  f"sesgo {m['sesgo']:.3f} {model.fit_secs:.0f}s", flush=True)
        del tr, va
    res = pd.DataFrame(rows)
    res.to_csv(OUT / f"arboles_confirmar_{tag}.csv", index=False, float_format="%.6g")
    pd.concat(pes).to_parquet(ab.CACHE / f"por_vencimiento_{tag}.parquet", index=False)
    r.log_metrics(resultados=res.to_dict(orient="records"))


def big_train(fold: str, n: int) -> dict:
    # train mas grande que el cache, muestra anidada por u desde la tabla de features
    import baseline as bl
    frac = min(1.0, n / bl.n_train_rows(fold))
    cols = list(dict.fromkeys([*ab.FEATS, *ab.AUX]))
    cols = [c for c in cols if c not in ("u", "date", "expiration")]
    return ab.arrays(bl.fold_rows(fold, "train", cols, sample=frac), False)


def paired(tags: list[str], ref: str) -> pd.DataFrame:
    # pareado por vencimiento juntando los 7 folds, ecm sumado por (fold, vencimiento), b menos a
    from opciones import stats
    pe = pd.concat([pd.read_parquet(ab.CACHE / f"por_vencimiento_{t}.parquet") for t in tags])
    pe = pe.drop_duplicates(["fold", "expiration", "modelo"])
    piv = pe.pivot_table(index=["fold", "expiration"], columns="modelo", values="sse_modelo", aggfunc="sum")
    riv = pe[pe["modelo"] == ref].set_index(["fold", "expiration"])
    rows = []
    for k in [c for c in piv.columns if c != ref]:
        for a_name, a in [(ref, piv[ref]), ("p_bs_hv", riv["sse_p_bs_hv"]), ("p_mid", riv["sse_p_mid"])]:
            pc = stats.paired_compare(a.to_numpy(float), piv[k].reindex(a.index).to_numpy(float), n_perm=20_000)
            rows.append({"candidato": k, "referencia": a_name, "n": pc.n, "gana_cand": pc.losses_b,
                         "pierde_cand": pc.wins_b, "dif_media": pc.mean_diff.point, "dif_bajo": pc.mean_diff.low,
                         "dif_alto": pc.mean_diff.high, "dif_rel": pc.mean_diff.point / pc.mean_a,
                         "p_wilcoxon": pc.wilcoxon.p_value, "p_signflip": pc.sign_flip.p_value,
                         "rank_biserial": pc.wilcoxon.effect})
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "arboles_pareado.csv", index=False, float_format="%.6g")
    print(out[["candidato", "referencia", "n", "gana_cand", "dif_rel", "p_wilcoxon"]].to_string())
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("etapa", choices=["optuna", "confirmar", "pareado"])
    ap.add_argument("--ref", default="punto_partida")
    ap.add_argument("--familia", choices=["hgb", "xgb", "hgb2", "xgb2"], default="hgb")
    ap.add_argument("--trials", type=int, default=1000)
    ap.add_argument("--hasta", default="06:30")
    ap.add_argument("--estudio", default=None)
    ap.add_argument("--enqueue", default=None)
    ap.add_argument("--configs", default=None)
    ap.add_argument("--tag", default="final")
    ap.add_argument("--folds", default=",".join(FOLDS_ALL))
    ap.add_argument("--refit", action="store_true")
    a = ap.parse_args()
    ab.CACHE.mkdir(parents=True, exist_ok=True)
    if a.etapa == "optuna":
        estudio = a.estudio or a.familia
        enq = json.loads(Path(a.enqueue).read_text(encoding="utf-8")) if a.enqueue else []
        with tracking.run(f"arboles_optuna_{estudio}", params={"familia": a.familia, "trials": a.trials,
                                                               "hasta": a.hasta, "valida_sub_u": 0.25},
                          features=ab.FEATS) as r:
            run_optuna(r, a.familia, a.trials, a.hasta, estudio, enq)
    elif a.etapa == "pareado":
        with tracking.run("arboles_pareado", params={"tags": a.tag, "ref": a.ref}, features=ab.FEATS) as r:
            r.log_metrics(pareado=paired(a.tag.split(","), a.ref).to_dict(orient="records"))
    else:
        raw = json.loads(Path(a.configs).read_text(encoding="utf-8"))
        configs = {k: v for k, v in raw.items() if isinstance(v, dict)}
        with tracking.run(f"arboles_confirmar_{a.tag}", params={"configs": configs, "refit": a.refit},
                          features=ab.FEATS) as r:
            confirm(r, configs, a.tag, a.folds.split(","), a.refit)


if __name__ == "__main__":
    main()
