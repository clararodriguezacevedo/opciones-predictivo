# Agente colas, experimentos con la capa de precio sobre las predicciones guardadas por sel_colas_cache.py
# grilla   lista de configuraciones evaluadas en f1 a f6 sobre la submuestra u < 0.25 de la validacion
# optuna   estudio con TPE y pruner por fold, objetivo media de la mejora sobre BS con HV en f1 a f6
# final    configuracion en json evaluada con la validacion completa en los 7 folds, por tramo y pareado
# Uso
#   .venv/Scripts/python scripts/sel_colas.py grilla --grupo convexidad
#   .venv/Scripts/python scripts/sel_colas.py optuna --estudio colas --trials 200
#   .venv/Scripts/python scripts/sel_colas.py final --config reports/modelos/colas_mejor.json

import argparse
import json
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import seleccion as sel  # noqa: E402
from opciones import colas, paths, stats, tracking  # noqa: E402

CACHE = Path(tempfile.gettempdir()) / "opciones_colas"
OPTUNA_DIR = Path(tempfile.gettempdir()) / "opciones_optuna"
OUT_DIR = paths.ROOT / "reports" / "modelos"
TUNE = [f"f{i}" for i in range(1, 7)]
ALL = [*TUNE, "f7"]
N_LAYER = 500_000
DTE_EDGES = [6, 10, 14, 21, 30, 45, 61]
BASE_COLS = ["date", "expiration", "y", "p_bs_hv", "p_bs_iv_prev", "p_mid", "congelada", "otm", "es_call", "dte",
             "T", "r", "strike", "spot", "reporte_en_plazo_prev", "u"]

_DATA: dict = {}


def load(fold: str, sub: float | None, modelos) -> tuple[pd.DataFrame, pd.DataFrame]:
    key = (fold, sub, tuple(sorted(modelos)))
    if key in _DATA:
        return _DATA[key]
    disp = ["s2", "q10", "q90"]
    if "dif" in modelos:
        disp += ["p_salto", "d2_salto"]
    cols_tr = [*BASE_COLS, *[f"ls_{m}_{s}" for m in modelos for s in (("ins",) if m == "dif" else ("oof", "ins"))],
               *disp]
    cols_va = [*BASE_COLS, *[f"ls_{m}" for m in modelos], *disp]
    tr, va = _read(fold, cols_tr, cols_va, sub)
    # memoria acotada, a lo sumo 7 folds y modelos en memoria
    while len(_DATA) >= 7:
        _DATA.pop(next(iter(_DATA)))
    _DATA[key] = (tr, va)
    return tr, va


def _read(fold, cols_tr, cols_va, sub):
    # el cache puede estar reescribiendose, se reintenta
    for i in range(30):
        try:
            return _read_once(fold, cols_tr, cols_va, sub)
        except (OSError, ValueError):
            if i == 29:
                raise
            time.sleep(20)


def _read_once(fold, cols_tr, cols_va, sub):
    tr = pd.read_parquet(CACHE / f"{fold}_train.parquet", columns=cols_tr)
    if len(tr) > N_LAYER:
        tr = tr.sample(N_LAYER, random_state=sel.SEED).reset_index(drop=True)
    filters = [("u", "<", sub)] if sub else None
    va = pd.read_parquet(CACHE / f"{fold}_valida.parquet", columns=cols_va, filters=filters)
    return tr, va


def dispersion(df: pd.DataFrame, cfg: dict) -> np.ndarray | None:
    src = cfg.get("disp", "s2")
    if src == "q":
        return ((df["q90"].to_numpy(float) - df["q10"].to_numpy(float)) / 2.5631) ** 2
    return df["s2"].to_numpy(float)


def layer_from(cfg: dict) -> colas.PriceLayer:
    return colas.PriceLayer(**cfg.get("layer", {}))


def run_config(cfg: dict, fold: str, sub: float | None, layer=None):
    m = cfg.get("modelo", "ref")
    tr, va = load(fold, sub, [m])
    ls_tr = tr[f"ls_{m}_{cfg.get('src', 'oof')}"].to_numpy(float)
    layer = layer or layer_from(cfg)
    layer.fit(tr, ls_tr, dispersion(tr, cfg))
    pred = layer.predict(va, va[f"ls_{m}"].to_numpy(float), dispersion(va, cfg))
    return layer, pred, va


def metrics(va, pred) -> tuple[dict, pd.DataFrame]:
    m, pe = sel.fold_metrics(va, pred)
    y = va["y"].to_numpy(float)
    ok = np.isfinite(y) & np.isfinite(pred)
    g = pd.DataFrame({"b": pd.cut(va["dte"].to_numpy(float)[ok], DTE_EDGES, labels=False), "p": pred[ok], "y": y[ok],
                      "e": (pred[ok] - y[ok]) ** 2, "h": (va["p_bs_hv"].to_numpy(float)[ok] - y[ok]) ** 2})
    s = g.groupby("b")[["p", "y", "e", "h"]].sum()
    o = pd.DataFrame({"b": sel.otm_bins(va)[ok], "e": g["e"].to_numpy(), "h": g["h"].to_numpy()}).groupby("b").sum()
    for b, row in o.iterrows():
        m[f"mejora_hv_{sel.OTM_LABELS[int(b)]}"] = float(1 - row["e"] / row["h"])
    for b, row in s.iterrows():
        lab = f"dte{DTE_EDGES[int(b)] + 1}_{DTE_EDGES[int(b) + 1]}"
        m[f"sesgo_{lab}"] = float(row["p"] / row["y"])
        m[f"mejora_hv_{lab}"] = float(1 - row["e"] / row["h"])
    return m, pe


def evaluate(cfg: dict, folds, sub: float | None, trial=None) -> list[dict]:
    rows, acc = [], []
    for i, f in enumerate(folds):
        t0 = time.perf_counter()
        layer, pred, va = run_config(cfg, f, sub)
        m, _ = metrics(va, pred)
        rows.append({"fold": f, "segundos": round(time.perf_counter() - t0, 1), **m})
        acc.append(m["mejora_p_bs_hv"])
        if trial is not None:
            import optuna
            trial.report(float(np.mean(acc)), i)
            if trial.should_prune():
                raise optuna.TrialPruned()
    return rows


def objective_value(rows) -> float:
    v = np.array([r["mejora_p_bs_hv"] for r in rows])
    return float(v.mean() + 2 * np.minimum(v, 0).sum())


def summarize(rows: pd.DataFrame, by="nombre") -> pd.DataFrame:
    g = rows.groupby(by)
    cols = {"media_bs_hv": ("mejora_p_bs_hv", "mean"), "mediana_bs_hv": ("mejora_p_bs_hv", "median"),
            "min_bs_hv": ("mejora_p_bs_hv", "min"), "mediana_mid": ("mejora_p_mid", "median"),
            "mediana_iv_prev": ("mejora_p_bs_iv_prev", "median"), "sesgo": ("sesgo", "median"),
            "sesgo_otm_lejos": ("sesgo_OTM lejos", "median"), "sesgo_otm_muy_lejos": ("sesgo_OTM muy lejos", "median")}
    out = g.agg(**cols)
    out["folds_bs_hv"] = g["mejora_p_bs_hv"].apply(lambda s: int((s > 0).sum()))
    out["folds_mid"] = g["mejora_p_mid"].apply(lambda s: int((s > 0).sum()))
    return out.sort_values("media_bs_hv", ascending=False)


# configuraciones de la grilla de exploracion

POOLED = colas.POOLED
FINE = {"var": "otm", "kind": "bins", "edges": [-np.inf, -0.2, -0.1, -0.05, -0.02, 0.02, 0.05, 0.1, 0.15, 0.2, 0.25,
                                                np.inf]}


def grupo(nombre: str) -> dict:
    base = {"modelo": "ref", "src": "oof"}
    g = {}
    if nombre == "convexidad":
        g["bs"] = {**base}
        g["bs_pooled"] = {**base, "layer": {"factor": POOLED, "factor_fit": "ratio"}}
        g["bs_pooled_ins"] = {**base, "src": "ins", "layer": {"factor": POOLED, "factor_fit": "ratio"}}
        for sc in (0.5, 1.0, 1.5):
            g[f"gh_s2_{sc}"] = {**base, "layer": {"dist": "gh", "s_scale": sc}}
        g["gh_q_1.0"] = {**base, "disp": "q", "layer": {"dist": "gh", "s_scale": 1.0}}
        g["gh_s2_1.0_pooled"] = {**base, "layer": {"dist": "gh", "s_scale": 1.0, "factor": POOLED, "factor_fit": "ratio"}}
        g["gh_const_0.3"] = {**base, "layer": {"dist": "gh", "s_const": 0.3}}
    elif nombre == "colas":
        g["bs_pooled"] = {**base, "layer": {"factor": POOLED, "factor_fit": "ratio"}}
        g["bs_pooled_ls"] = {**base, "layer": {"factor": POOLED}}
        g["bs_fine_ls"] = {**base, "layer": {"factor": FINE}}
        g["bs_spline_otm6"] = {**base, "layer": {"factor": {"var": "otm", "kind": "spline", "n": 6}}}
        g["bs_spline_z6"] = {**base, "layer": {"factor": {"var": "z", "kind": "spline", "n": 6}}}
        g["bs_spline_otm6_T3"] = {**base, "layer": {"factor": {"var": "otm", "kind": "spline", "n": 6, "plazo": 3}}}
        g["bs_shift_z4"] = {**base, "layer": {"shift": {"var": "z", "kind": "spline", "n": 4}}}
        g["bs_shift_otm4_T2"] = {**base, "layer": {"shift": {"var": "otm", "kind": "spline", "n": 4, "plazo": 2}}}
        g["t_nu5"] = {**base, "layer": {"dist": "t", "nu": 5}}
        g["t_nu5_pooled"] = {**base, "layer": {"dist": "t", "nu": 5, "factor": POOLED, "factor_fit": "ratio"}}
        g["mix_0.1_2.5"] = {**base, "layer": {"dist": "mix", "mix_p": 0.1, "mix_ratio": 2.5}}
        g["merton_1_0.1"] = {**base, "layer": {"dist": "merton", "lam": 1.0, "delta": 0.1}}
        g["merton_rep"] = {**base, "layer": {"dist": "merton", "lam": 0.5, "delta": 0.08, "rep_n": 1.0, "rep_delta": 0.07}}
        g["bs_iso"] = {**base, "layer": {"recal": "iso"}}
        g["bs_decil"] = {**base, "layer": {"recal": "decil"}}
        g["bs_pooled_iso"] = {**base, "layer": {"factor": POOLED, "recal": "iso"}}
        g["bs_bd_pooled"] = {**base, "layer": {"tiempo": "bd", "factor": POOLED, "factor_fit": "ratio"}}
    elif nombre == "sonrisa":
        for var in ("otm", "z"):
            for nb, nt in ((6, 0), (10, 0), (8, 3)):
                g[f"match_{var}_{nb}_T{nt}"] = {**base, "layer": {"shift": {"var": var, "kind": "bins", "cuantiles": True,
                                                                             "n": nb, "plazo": nt, "fit": "match"}}}
        g["match_pooled_edges"] = {**base, "layer": {"shift": {**POOLED, "fit": "match"}}}
        g["gh_match_z8"] = {**base, "layer": {"dist": "gh", "shift": {"var": "z", "kind": "bins", "cuantiles": True,
                                                                     "n": 8, "fit": "match"}}}
    elif nombre == "saltos":
        dif = {"modelo": "dif", "src": "ins"}
        g["ref_ins_bs"] = {**base, "src": "ins"}
        g["ref_ins_bd"] = {**base, "src": "ins", "layer": {"tiempo": "bd"}}
        for esc in (0.5, 1.0, 1.5):
            g[f"salto_{esc}"] = {**dif, "layer": {"dist": "salto", "salto_escala": esc}}
        g["salto_1.0_pooled"] = {**dif, "layer": {"dist": "salto", "factor": POOLED, "factor_fit": "ratio"}}
    elif nombre == "targets":
        for m in ("ref", "hv", "blend", "var", "lin", "bd", "bd02", "wvega", "wvega2", "start"):
            g[f"{m}_pooled"] = {"modelo": m, "src": "oof", "layer": {"factor": POOLED, "factor_fit": "ratio"}}
            g[f"{m}_bs"] = {"modelo": m, "src": "oof"}
    else:
        raise ValueError(nombre)
    return g


def grilla(r, nombre: str, sub: float, folds) -> None:
    rows = []
    out = OUT_DIR / f"colas_grilla_{nombre}.csv"
    for name, cfg in grupo(nombre).items():
        with r.step(name):
            for row in evaluate(cfg, folds, sub):
                rows.append({"nombre": name, **row})
        print(name, f"{np.mean([x['mejora_p_bs_hv'] for x in rows if x['nombre'] == name]):+.5f}", flush=True)
        pd.DataFrame(rows).to_csv(out, index=False, float_format="%.6g")
    s = summarize(pd.DataFrame(rows))
    s.to_csv(OUT_DIR / f"colas_grilla_{nombre}_resumen.csv", float_format="%.6g")
    r.log_metrics(resumen=s.reset_index().to_dict(orient="records"))
    print(s[["media_bs_hv", "min_bs_hv", "mediana_mid", "sesgo_otm_lejos", "sesgo_otm_muy_lejos"]].to_string(
        float_format=lambda x: f"{x:.4f}"))


# espacios de Optuna

def basis_space(trial, pre: str, kinds=("none", "pooled", "bins", "spline"), vars_=("otm", "z")) -> dict | None:
    kind = trial.suggest_categorical(f"{pre}_kind", list(kinds))
    if kind == "none":
        return None
    if kind == "pooled":
        spec = dict(POOLED)
    else:
        var = trial.suggest_categorical(f"{pre}_var", list(vars_))
        if kind == "bins":
            spec = {"var": var, "kind": "bins", "cuantiles": True, "n": trial.suggest_int(f"{pre}_nb", 3, 24)}
        else:
            spec = {"var": var, "kind": "spline", "n": trial.suggest_int(f"{pre}_nk", 1, 8)}
    spec["plazo"] = trial.suggest_int(f"{pre}_plazo", 0, 3)
    if pre == "factor":
        if trial.suggest_categorical("solo_cola", [False, True]):
            spec["min_otm"] = trial.suggest_float("min_otm", -0.05, 0.15)
        spec["shrink"] = trial.suggest_float("shrink", 0.3, 1.0)
    return spec


def dist_space(trial, dists) -> dict:
    d = trial.suggest_categorical("dist", dists)
    lay = {"dist": d}
    if d == "gh":
        if trial.suggest_categorical("gh_const", [False, True]):
            lay["s_const"] = trial.suggest_float("s_const", 0.02, 0.8)
        else:
            lay["s_scale"] = trial.suggest_float("s_scale", 0.0, 2.5)
    elif d == "t":
        lay["nu"] = trial.suggest_float("nu", 2.2, 40, log=True)
    elif d == "mix":
        lay["mix_p"] = trial.suggest_float("mix_p", 0.01, 0.5, log=True)
        lay["mix_ratio"] = trial.suggest_float("mix_ratio", 1.2, 5.0)
    elif d == "merton":
        lay["lam"] = trial.suggest_float("lam", 0.01, 20, log=True)
        lay["delta"] = trial.suggest_float("delta", 0.01, 0.4, log=True)
        if trial.suggest_categorical("merton_mu", [False, True]):
            lay["mu"] = trial.suggest_float("mu", -0.15, 0.05)
        lay["rep_n"] = trial.suggest_float("rep_n", 0.0, 1.0)
        lay["rep_delta"] = trial.suggest_float("rep_delta", 0.01, 0.3, log=True)
    return lay


def space(trial, estudio: str, modelos) -> dict:
    cfg = {"modelo": "ref", "src": "oof"}
    if estudio.startswith("todo") or estudio == "targets":
        cfg["modelo"] = trial.suggest_categorical("modelo", modelos)
        cfg["src"] = trial.suggest_categorical("src", ["oof", "ins"])
    if estudio == "convexidad":
        lay = dist_space(trial, ["bs", "gh"])
        cfg["disp"] = trial.suggest_categorical("disp", ["s2", "q"])
        if trial.suggest_categorical("pooled", [False, True]):
            lay.update(factor=POOLED, factor_fit="ratio")
        cfg["layer"] = lay
        return cfg
    dists = ["bs", "gh"] if estudio in ("sonrisa", "targets") else ["bs", "gh", "t", "mix", "merton"]
    lay = dist_space(trial, dists)
    if lay["dist"] == "gh":
        cfg["disp"] = trial.suggest_categorical("disp", ["s2", "q"])
    lay["tiempo"] = trial.suggest_categorical("tiempo", ["cal", "bd"])
    if cfg["modelo"] in ("bd", "bd02"):
        lay["tiempo"] = "cal"
    if estudio == "sonrisa":
        sk = trial.suggest_categorical("shift_kind", ["none", "spline", "match"])
        if sk == "spline":
            lay["shift"] = {"var": trial.suggest_categorical("shift_var", ["otm", "z", "T"]), "kind": "spline",
                            "n": trial.suggest_int("shift_nk", 1, 5), "plazo": trial.suggest_int("shift_plazo", 0, 2)}
        elif sk == "match":
            lay["shift"] = {"var": trial.suggest_categorical("match_var", ["otm", "z"]), "kind": "bins",
                            "cuantiles": True, "n": trial.suggest_int("match_nb", 3, 20),
                            "plazo": trial.suggest_int("match_plazo", 0, 4), "fit": "match",
                            "shrink": trial.suggest_float("match_shrink", 0.2, 1.0)}
    lay["factor"] = basis_space(trial, "factor")
    if lay["factor"] is not None:
        lay["factor_fit"] = "ratio"
    cfg["layer"] = lay
    return cfg


def optuna_study(r, estudio: str, n_trials: int, sub: float, modelos, folds=TUNE) -> None:
    import optuna
    OPTUNA_DIR.mkdir(parents=True, exist_ok=True)
    # sqlite pide una DLL de sqlalchemy que la politica de Windows bloquea, el journal en archivo tambien se retoma
    from optuna.storages import JournalStorage
    from optuna.storages.journal import JournalFileBackend, JournalFileOpenLock
    storage = JournalStorage(JournalFileBackend(str(OPTUNA_DIR / "colas.journal"), lock_obj=JournalFileOpenLock(str(OPTUNA_DIR / "colas.journal"))))
    study = optuna.create_study(study_name=f"colas_{estudio}" + ("" if list(folds) == TUNE else "_" + "".join(folds)), storage=storage, load_if_exists=True,
                                direction="maximize", sampler=optuna.samplers.TPESampler(seed=sel.SEED),
                                pruner=optuna.pruners.MedianPruner(n_startup_trials=12, n_warmup_steps=1))
    log = OUT_DIR / f"colas_optuna_{study.study_name[6:]}.csv"

    def obj(trial):
        cfg = space(trial, estudio, modelos)
        trial.set_user_attr("cfg", json.dumps(cfg, default=float))
        rows = evaluate(cfg, folds, sub, trial)
        val = objective_value(rows)
        s = summarize(pd.DataFrame(rows).assign(nombre="x")).iloc[0].to_dict()
        for k, v in s.items():
            trial.set_user_attr(k, float(v))
        return val

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study.optimize(obj, n_trials=n_trials, catch=(ValueError, np.linalg.LinAlgError, FloatingPointError))
    df = study.trials_dataframe(attrs=("number", "value", "state", "duration", "params", "user_attrs"))
    df.to_csv(log, index=False, float_format="%.6g")
    best = study.best_trial
    r.log_metrics(mejor_valor=best.value, mejor_cfg=best.user_attrs["cfg"], n_trials=len(study.trials))
    print(f"{estudio} trials {len(study.trials)} mejor {best.value:+.5f} {best.user_attrs['cfg']}", flush=True)


# evaluacion final con la validacion completa

def final(r, cfgs: dict, ref_name: str, tag: str = "") -> None:
    rows, per_exp, layers = [], {}, {}
    for f in ALL:
        for name, cfg in cfgs.items():
            with r.step(f"{f}_{name}"):
                layer, pred, va = run_config(cfg, f, None)
            m, pe = metrics(va, pred)
            rows.append({"nombre": name, "fold": f, **m})
            pe.columns = ["_".join(c) for c in pe.columns]
            per_exp.setdefault(name, []).append(pe.reset_index().assign(fold=f))
            layers.setdefault(name, {})[f] = layer.state()
            print(f"{f} {name} bs_hv {m['mejora_p_bs_hv']:+.4f} mid {m['mejora_p_mid']:+.4f} "
                  f"muy_lejos {m.get('sesgo_OTM muy lejos', np.nan):.3f}", flush=True)
            _DATA.clear()
            del layer, pred, va
    res = pd.DataFrame(rows)
    res.to_csv(OUT_DIR / f"colas_final{tag}_folds.csv", index=False, float_format="%.6g")
    tune = summarize(res[res["fold"].isin(TUNE)])
    tune.to_csv(OUT_DIR / f"colas_final{tag}_resumen.csv", float_format="%.6g")
    print(tune.to_string(float_format=lambda x: f"{x:.4f}"))
    comp = {}
    a = pd.concat(per_exp[ref_name])
    for name in cfgs:
        if name == ref_name:
            continue
        b = pd.concat(per_exp[name])
        j = a.merge(b, on=["fold", "expiration"], suffixes=("_a", "_b"))
        pc = stats.paired_compare(j["sse_modelo_sum_a"].to_numpy(), j["sse_modelo_sum_b"].to_numpy())
        comp[name] = {"vencimientos": len(j), "dif_rel": float(1 - j["sse_modelo_sum_b"].sum()
                                                                / j["sse_modelo_sum_a"].sum()), **pc.to_dict()}
        print(name, "vs", ref_name, json.dumps(comp[name], default=str)[:300], flush=True)
    (OUT_DIR / f"colas_final{tag}_pareado.json").write_text(json.dumps(comp, indent=1, default=str), encoding="utf-8")
    (OUT_DIR / f"colas_final{tag}_capas.json").write_text(json.dumps(layers, indent=1, default=str), encoding="utf-8")
    r.log_metrics(resumen=tune.reset_index().to_dict(orient="records"), pareado=comp)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("etapa", choices=["grilla", "optuna", "final"])
    ap.add_argument("--grupo", default="convexidad")
    ap.add_argument("--estudio", default="colas")
    ap.add_argument("--trials", type=int, default=100)
    ap.add_argument("--sub", type=float, default=0.25)
    ap.add_argument("--folds", nargs="*", default=TUNE)
    ap.add_argument("--modelos", nargs="*", default=["ref"])
    ap.add_argument("--config", default=None)
    ap.add_argument("--ref", default="punto_partida")
    ap.add_argument("--tag", default="")
    ap.add_argument("--clave", default="comparar")
    a = ap.parse_args()
    if a.etapa == "grilla":
        with tracking.run(f"colas_grilla_{a.grupo}", params={"grupo": a.grupo, "sub": a.sub, "folds": a.folds}) as r:
            grilla(r, a.grupo, a.sub, a.folds)
    elif a.etapa == "optuna":
        with tracking.run(f"colas_optuna_{a.estudio}", params={"estudio": a.estudio, "trials": a.trials,
                                                                "sub": a.sub, "modelos": a.modelos}) as r:
            optuna_study(r, a.estudio, a.trials, a.sub, a.modelos, a.folds)
    else:
        cfgs = json.loads(Path(a.config).read_text(encoding="utf-8"))[a.clave]
        with tracking.run("colas_final", params={"configs": cfgs, "ref": a.ref}) as r:
            final(r, cfgs, a.ref, a.tag)


if __name__ == "__main__":
    main()
