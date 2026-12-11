# Agente integrador, combina features C2, pesos por vega, perdida robusta y capa de colas y elige el modelo final
# ajustar   entrena modelos de vol por fold y guarda el log de la vol (train fuera de muestra, en muestra y validacion)
# evaluar   valua candidatos (modelo de vol mas capa de precio) y mide contra los rivales
# ensamble  pesos de un ensamble en el log de la vol elegidos en f1 a f6 y aplicados en f7
# optuna    hiperparametros del HGB en la combinacion ganadora
# confirmar evaluation.evaluate en los 7 folds con validacion completa y pareado por vencimiento contra A
# tamano    misma configuracion con 2 a 4 M filas de train
# Uso
#   .venv/Scripts/python scripts/sel_integrador.py ajustar --modelos start colas_c2_w3
#   .venv/Scripts/python scripts/sel_integrador.py evaluar --cands A B C --tag base

import argparse
import copy
import itertools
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
from optuna.storages import JournalStorage  # noqa: E402
from optuna.storages.journal import JournalFileBackend, JournalFileOpenLock  # noqa: E402
from sklearn.ensemble import HistGradientBoostingRegressor  # noqa: E402
from sklearn.linear_model import HuberRegressor  # noqa: E402
from sklearn.neural_network import MLPRegressor  # noqa: E402

import baseline as bl  # noqa: E402
import sel_familias_modelos as fm  # noqa: E402
import seleccion as sel  # noqa: E402
from opciones import colas, data, evaluation, stats, tracking  # noqa: E402
from opciones import features_extra as fx  # noqa: E402

SEED = 42
N_OOF = 3
N_LAYER = 500_000
THREADS = int(os.environ.get("OMP_NUM_THREADS", 14))
TMP = Path(tempfile.gettempdir()) / "opciones_integrador"
EXTRA = Path(tempfile.gettempdir()) / "opciones_features"
DB = Path(tempfile.gettempdir()) / "opciones_optuna" / "integrador.journal"
OUT = sel.OUT_DIR
FOLDS = [f"f{i}" for i in range(1, 8)]
TUNE = FOLDS[:6]
KEYS = ["date", "act_symbol", "expiration", "strike", "es_call"]
EVAL = ["date", "act_symbol", "expiration", "y", "p_bs_hv", "p_bs_iv_prev", "p_mid", "congelada", "otm", "es_call",
        "dte", "T", "r", "strike", "spot", "log_hv", "log_iv_atm_prev", "rv_hasta_venc", "u", "spread_rel", "vixcls",
        "bid_s", "ask_s"]
BUILD_COLS = ["dte", "T", "log_moneyness", "otm", "log_hv", "log_iv_atm_prev", "log_iv_hv_prev", "reporte_en_plazo_prev",
              "sonrisa_prev"]

FEATS = {"base30": bl.feature_list(sin_mercado=True),
         "c2": json.loads((OUT / "features_extra_mejor.json").read_text(encoding="utf-8"))["features"]}
NEW_C2 = [f for f in FEATS["c2"] if f not in FEATS["base30"]]

# grupos de la restriccion de interaccion contrato contra accion de arboles.py, extendidos a C2
_CONTRATO = ["log_moneyness", "otm", "mny_hv", "mny_std_prev", "T", "es_call", "dias_cot_prev", "sonrisa_prev",
             "otm_x_iv_hv_prev", "log_mid_s_prev", "dte_habil", "frac_no_habil"]
_VOL = ["log_hv", "log_iv_prev", "log_iv_hv_prev", "log_iv_atm_prev", "log_ivatm_hv_prev", "rev_iv_prev", "volvol_prev",
        "log_rv5", "log_rv10", "log_rv21", "log_rv63", "log_rv126", "log_rv252", "rv21_hv", "rv5_rv63", "rv21_rv252"]
_SUP = ["skew_prev", "curv_prev", "pend_plazo_prev", "skew_rel_prev"]
_RESTO = ["spread_atm_prev", "frac_bid0_prev", "log_n_cadena_prev", "frec_saltos_prev", "log_spot",
          "dias_desde_reporte_prev", "dias_hasta_reporte_prev", "reporte_en_plazo_prev", "enc_mid_12m_prev",
          "enc_err_iv_12m_prev", "enc_err_hv_12m_prev", "n_venc_12m_prev", "beta", "r2_mkt"]
INTER = [[*_CONTRATO, *_VOL, *_SUP], [*_VOL, *_SUP, *_RESTO]]

HGB_COLAS = {"max_iter": 200, "learning_rate": 0.05, "max_leaf_nodes": 31, "min_samples_leaf": 1000}
HGB_ARB = {"loss": "quantile", "quantile": 0.5, "learning_rate": 0.0566, "max_iter": 252, "max_leaf_nodes": 22,
           "max_depth": 2, "min_samples_leaf": 2012, "l2_regularization": 11.7863, "max_features": 0.3463,
           "max_bins": 63}
XGB_ARB = {"eta": 0.06, "max_depth": 3, "min_child_weight": 10.0, "subsample": 0.8, "colsample_bytree": 0.35,
           "lambda": 10.0, "alpha": 1e-4, "max_bin": 64, "objective": "reg:pseudohubererror", "huber_slope": 0.15}
LIN = {"kind": "huber", "transform": "std", "poly": True, "alpha": 4.175111131108475, "epsilon": 1.1325237688086296,
       "n_fit": 200_000}
MLP = {"hidden": (128, 64), "activation": "relu", "alpha": 1.1713547020666404e-05, "lr": 0.000500603594985837,
       "batch": 256, "transform": "std", "n_rows": 600_000}

# modelos de vol, estimador, hiperparametros, features, pesos y si se ajusta fuera de muestra en train
MODELOS = {
    "start": {"est": "hgb", "params": {"max_iter": 100}, "feats": "base30", "pesos": None, "oof": False},
    "colas_30_w3": {"est": "hgb", "params": HGB_COLAS, "feats": "base30", "pesos": "vega3"},
    "colas_c2": {"est": "hgb", "params": HGB_COLAS, "feats": "c2", "pesos": None},
    "colas_c2_w3": {"est": "hgb", "params": HGB_COLAS, "feats": "c2", "pesos": "vega3"},
    "arb_c2": {"est": "hgb", "params": HGB_ARB, "feats": "c2", "pesos": None, "inter": True},
    "arb_c2_w3": {"est": "hgb", "params": HGB_ARB, "feats": "c2", "pesos": "vega3", "inter": True},
    "arbsq_c2_w3": {"est": "hgb", "params": {**HGB_ARB, "loss": "squared_error"}, "feats": "c2", "pesos": "vega3",
                    "inter": True},
    "arbni_c2_w3": {"est": "hgb", "params": HGB_ARB, "feats": "c2", "pesos": "vega3"},
    "xgb_c2_w3": {"est": "xgb", "params": XGB_ARB, "rounds": 380, "feats": "c2", "pesos": "vega3", "inter": True},
    "lin_c2_w3": {"est": "lin", "params": LIN, "feats": "c2", "pesos": "vega3"},
    "lin_c2": {"est": "lin", "params": LIN, "feats": "c2", "pesos": None},
    "mlp_c2_w3": {"est": "mlp", "params": MLP, "feats": "c2", "pesos": "vega3"},
}

POOLED = {"factor": colas.POOLED, "factor_fit": "ratio"}
CAPAS = {
    "pooled": (POOLED, "ins"),
    "colas": ({"dist": "t", "nu": 15.65, "tiempo": "bd", "factor_fit": "ratio",
               "factor": {"var": "z", "kind": "spline", "n": 5, "plazo": 2, "shrink": 0.625}}, "oof"),
    "bd": ({"tiempo": "bd"}, "oof"),
    "bs": ({}, "oof"),
    "pooled_oof": (POOLED, "oof"),
}

# candidatos, modelo de vol y capa
CANDS = {
    "A": ("start", "pooled"),
    "B": ("colas_c2_w3", "colas"),
    "C": ("arb_c2_w3", "colas"),
    "D": ("xgb_c2_w3", "colas"),
    "E_lin": ("lin_c2_w3", "colas"),
    "E_mlp": ("mlp_c2_w3", "colas"),
    "B_sin_pesos": ("colas_c2", "colas"),
    "B_sin_c2": ("colas_30_w3", "colas"),
    "B_capa_bd": ("colas_c2_w3", "bd"),
    "B_capa_pooled": ("colas_c2_w3", "pooled_oof"),
    "C_sin_pesos": ("arb_c2", "colas"),
    "C_cuadratica": ("arbsq_c2_w3", "colas"),
    "C_sin_inter": ("arbni_c2_w3", "colas"),
    "C_capa_bd": ("arb_c2_w3", "bd"),
    "C_capa_pooled": ("arb_c2_w3", "pooled_oof"),
    "C_capa_bs": ("arb_c2_w3", "bs"),
    "E_lin_sin_pesos": ("lin_c2", "colas"),
}


# ---------- datos ----------

def load_fold(fold, part, feats, sub=None):
    # cache de seleccion mas las features nuevas de C2, verificando las claves fila a fila
    cache_cols = [c for c in dict.fromkeys([*feats, *EVAL]) if c not in NEW_C2]
    d = pd.read_parquet(sel.cache_path(fold, part), columns=list(dict.fromkeys([*KEYS, *cache_cols])))
    new = [c for c in feats if c in NEW_C2]
    if new:
        e = pd.read_parquet(EXTRA / f"{fold}_{part}.parquet", columns=[*KEYS, *new])
        for c in KEYS:
            assert (d[c].to_numpy() == e[c].to_numpy()).all(), f"claves desalineadas {fold} {part} {c}"
        d = pd.concat([d, e[new]], axis=1)
    if sub is not None:
        d = d[d["u"] < sub].reset_index(drop=True)
    return d


def oof_groups(tr):
    ex = tr["expiration"].astype("int64").to_numpy()
    uniq = np.unique(ex)
    rng = np.random.default_rng(SEED)
    return pd.Series(rng.integers(0, N_OOF, len(uniq)), index=uniq).reindex(ex).to_numpy()


# ---------- estimadores con pesos ----------

class LinW(fm.Linear):
    # Huber lineal de familias con pesos por fila
    def fit(self, X, z, sample_weight=None):
        self.prep = fm.Prep(self.transform, True, self.binary).fit(X)
        self.poly_idx = [self.feats.index(p) for p in self.poly]
        if self.poly_idx:
            zs, _ = self.prep.transform_(X[:200_000])
            self.poly_mu = zs[:, self.poly_idx].mean(axis=0)
            self.poly_sd = zs[:, self.poly_idx].std(axis=0) + 1e-12
        rng = np.random.default_rng(SEED)
        idx = np.sort(rng.choice(len(X), min(len(X), self.n_fit), replace=False))
        d = self._design(X[idx])
        self.mu, self.sd = d.mean(axis=0), d.std(axis=0) + 1e-9
        d = (d - self.mu) / self.sd
        w = None if sample_weight is None else sample_weight[idx]
        m = HuberRegressor(epsilon=self.epsilon, alpha=self.alpha, max_iter=300).fit(d, z[idx].astype(float), w)
        self.intercept, self.coef = float(m.intercept_), m.coef_
        return self


class MlpW(fm.Mlp):
    # MLP de familias con pesos por fila en el ajuste y en el corte temprano
    def fit(self, X, z, sample_weight=None):
        w = np.ones(len(z)) if sample_weight is None else sample_weight
        di = self.dates.astype("int64")
        is_val = di > np.quantile(di, 1 - self.frac_val)
        tr_idx, va_idx = np.where(~is_val)[0], np.where(is_val)[0]
        rng = np.random.default_rng(SEED)
        if len(tr_idx) > self.n_rows:
            tr_idx = np.sort(rng.choice(tr_idx, self.n_rows, replace=False))
        if len(va_idx) > 100_000:
            va_idx = np.sort(rng.choice(va_idx, 100_000, replace=False))
        self.prep = fm.Prep(self.transform, True, self.binary).fit(X[tr_idx])
        dt, dv = self._design(X[tr_idx]), self._design(X[va_idx])
        self.zmu, self.zsd = float(z[tr_idx].mean()), float(z[tr_idx].std())
        zt, zv = (z[tr_idx] - self.zmu) / self.zsd, (z[va_idx] - self.zmu) / self.zsd
        wt, wv = w[tr_idx], w[va_idx]
        self.nets, self.epochs = [], []
        for seed in self.seeds:
            net = MLPRegressor(hidden_layer_sizes=self.hidden, activation=self.activation, alpha=self.alpha,
                               learning_rate_init=self.lr, batch_size=self.batch, random_state=seed, shuffle=True)
            best, best_net, bad, best_ep, t0 = np.inf, None, 0, 0, time.perf_counter()
            r2 = np.random.default_rng(seed)
            for ep in range(self.max_epochs):
                perm = r2.permutation(len(dt))
                net.partial_fit(dt[perm], zt[perm], sample_weight=wt[perm])
                v = float(np.average((net.predict(dv) - zv) ** 2, weights=wv))
                if v < best - 1e-5:
                    best, best_net, bad, best_ep = v, copy.deepcopy(net), 0, ep + 1
                else:
                    bad += 1
                if bad >= self.patience or time.perf_counter() - t0 > self.max_secs:
                    break
            self.nets.append(best_net)
            self.epochs.append(best_ep)
        return self


class Xgb:
    def __init__(self, params, rounds, cst=None):
        self.params = {"tree_method": "hist", "nthread": THREADS, "seed": SEED, "verbosity": 0, **params}
        if cst:
            self.params["interaction_constraints"] = str(cst)
        self.rounds = rounds

    def fit(self, X, z, sample_weight=None):
        import xgboost as xgb
        d = xgb.QuantileDMatrix(X, z, weight=sample_weight, max_bin=self.params.get("max_bin", 256), nthread=THREADS)
        self.bst = xgb.train(self.params, d, num_boost_round=self.rounds)
        return self

    def predict(self, X):
        return self.bst.inplace_predict(X)


def make_est(spec, oof=False):
    feats = FEATS[spec["feats"]]
    cst = [[feats.index(f) for f in g if f in feats] for g in INTER] if spec.get("inter") else None
    p = spec["params"]
    if spec["est"] == "hgb":
        kw = {"random_state": SEED, "early_stopping": False, **p}
        if cst:
            kw["interaction_cst"] = cst
        return HistGradientBoostingRegressor(**kw)
    if spec["est"] == "xgb":
        return Xgb(p, spec["rounds"], cst)
    if spec["est"] == "lin":
        return LinW(feats, kind=p["kind"], transform=p["transform"], alpha=p["alpha"], epsilon=p["epsilon"],
                    poly=fm_poly() if p["poly"] else (), n_fit=p["n_fit"], binary=["es_call", "reporte_en_plazo_prev"])
    if spec["est"] == "mlp":
        seeds = (SEED,) if oof else (SEED, SEED + 1, SEED + 2)
        return MlpW(feats, hidden=p["hidden"], activation=p["activation"], alpha=p["alpha"], lr=p["lr"],
                    batch=p["batch"], transform=p["transform"], n_rows=p["n_rows"], max_epochs=40, patience=4,
                    max_secs=900, seeds=seeds, binary=["es_call", "reporte_en_plazo_prev"])
    raise ValueError(spec["est"])


def fm_poly():
    return ["log_moneyness", "T", "log_iv_hv_prev", "log_hv", "otm", "log_ivatm_hv_prev"]


def predict_chunks(est, X, size=1_000_000):
    return np.concatenate([np.asarray(est.predict(X[i:i + size]), float) for i in range(0, len(X), size)])


def fit_vol(spec, tr, va, groups):
    # log de la vol en train fuera de muestra (3 grupos por vencimiento), en muestra y en validacion
    feats = FEATS[spec["feats"]]
    xtr = tr[feats].to_numpy(np.float32)
    z = colas.vol_target(tr, "iv")
    ok = np.isfinite(z)
    base_tr = colas.vol_base(tr, "iv")
    w = colas.sample_weights(tr, base_tr, spec.get("pesos"))
    dates = tr["date"].to_numpy()

    def fit(mask, oof):
        est = make_est(spec, oof)
        if spec["est"] == "mlp":
            est.dates = dates[mask]
        return est.fit(xtr[mask], z[mask], sample_weight=None if w is None else w[mask])

    out_oof = np.full(len(tr), np.nan)
    if spec.get("oof", True):
        for g in range(N_OOF):
            est = fit(ok & (groups != g), True)
            m = groups == g
            out_oof[m] = predict_chunks(est, xtr[m])
    est = fit(ok, False)
    ins = predict_chunks(est, xtr)
    if not spec.get("oof", True):
        out_oof = ins
    val = predict_chunks(est, va[feats].to_numpy(np.float32))
    return base_tr + out_oof, base_tr + ins, colas.vol_base(va, "iv") + val, est


def pred_path(modelo, fold):
    return TMP / f"ls_{modelo}_{fold}.npz"


def ajustar(r, modelos, folds, extra_specs=None):
    TMP.mkdir(parents=True, exist_ok=True)
    specs = {**MODELOS, **(extra_specs or {})}
    feats = list(dict.fromkeys(FEATS["base30"] + FEATS["c2"]))
    for f in folds:
        todo = [m for m in modelos if not pred_path(m, f).exists()]
        if not todo:
            continue
        tr, va = load_fold(f, "train", feats), load_fold(f, "valida", feats)
        groups = oof_groups(tr)
        for m in todo:
            t0 = time.perf_counter()
            with r.step(f"{f}_{m}"):
                oof, ins, val, _ = fit_vol(specs[m], tr, va, groups)
            np.savez(pred_path(m, f), oof=oof.astype(np.float32), ins=ins.astype(np.float32),
                     va=val.astype(np.float32))
            print(f"{f} {m} {time.perf_counter() - t0:.0f}s", flush=True)
        del tr, va


# ---------- capa y metricas ----------

def layer_fit_predict(capa, tr, ls_tr, va, ls_va):
    kw, _ = CAPAS[capa] if isinstance(capa, str) else capa
    idx = np.random.default_rng(SEED).permutation(len(tr))[:N_LAYER]
    layer = colas.PriceLayer(**copy.deepcopy(kw)).fit(tr.iloc[idx].reset_index(drop=True), ls_tr[idx])
    return layer, layer.predict(va, ls_va)


def metrics(va, pred):
    m, pe = sel.fold_metrics(va, pred)
    y = va["y"].to_numpy(float)
    ok = np.isfinite(y) & np.isfinite(pred)
    liq = ok & np.isfinite(va["p_mid"].to_numpy(float)) & ~va["congelada"].fillna(False).to_numpy(bool) \
        & (va["spread_rel"].to_numpy(float) <= evaluation.LIQUID_SPREAD)
    pm = va["p_mid"].to_numpy(float)
    m["mejora_p_mid_liquido"] = float(1 - np.sum((pred[liq] - y[liq]) ** 2) / np.sum((pm[liq] - y[liq]) ** 2))
    dte = va["dte"].to_numpy(float)
    h = va["p_bs_hv"].to_numpy(float)
    corto = ok & (dte <= 10) & np.isfinite(h)
    m["mejora_hv_dte7_10"] = float(1 - np.sum((pred[corto] - y[corto]) ** 2) / np.sum((h[corto] - y[corto]) ** 2))
    return m, pe


def cand_ls(cand, part_tr, f):
    # log de la vol de un candidato, modelo simple o ensamble {"pesos": {modelo: w}}
    mod, capa = cand
    src = (CAPAS[capa] if isinstance(capa, str) else capa)[1]
    if isinstance(mod, dict):
        tr_ls, va_ls = 0.0, 0.0
        for k, w in mod["pesos"].items():
            z = np.load(pred_path(k, f))
            tr_ls, va_ls = tr_ls + w * z[src].astype(float), va_ls + w * z["va"].astype(float)
        return tr_ls, va_ls
    z = np.load(pred_path(mod, f))
    return z[src].astype(float), z["va"].astype(float)


def eval_fold(cands, f, sub=None, keep_pred=False):
    tr = load_fold(f, "train", [])
    va = load_fold(f, "valida", [])
    mask = None if sub is None else (va["u"] < sub).to_numpy()
    vv = va if mask is None else va[mask].reset_index(drop=True)
    out = {}
    for name, cand in cands.items():
        t0 = time.perf_counter()
        ls_tr, ls_va = cand_ls(cand, None, f)
        if mask is not None:
            ls_va = ls_va[mask]
        layer, pred = layer_fit_predict(cand[1], tr, ls_tr, vv, ls_va)
        m, pe = metrics(vv, pred)
        out[name] = (m, pe, layer.state(), pred if keep_pred else None, time.perf_counter() - t0)
    return out, vv


def summarize(res):
    g = res.groupby("cand")
    t = res[res["fold"].isin(TUNE)].groupby("cand")
    f7 = res[res["fold"] == "f7"].set_index("cand")

    def wins(k):
        return g[f"mejora_{k}"].apply(lambda s: int((s > 0).sum()))

    out = pd.DataFrame({
        "media_bs_hv": t["mejora_p_bs_hv"].mean(), "mediana_bs_hv": t["mejora_p_bs_hv"].median(),
        "min_bs_hv": t["mejora_p_bs_hv"].min(), "f7_bs_hv": f7.get("mejora_p_bs_hv"),
        "media_mid": t["mejora_p_mid"].mean(), "f7_mid": f7.get("mejora_p_mid"),
        "media_mid_liq": t["mejora_p_mid_liquido"].mean(), "f7_mid_liq": f7.get("mejora_p_mid_liquido"),
        "media_iv_prev": t["mejora_p_bs_iv_prev"].mean(), "f7_iv_prev": f7.get("mejora_p_bs_iv_prev"),
        "folds_hv": wins("p_bs_hv"), "folds_mid": wins("p_mid"), "folds_iv": wins("p_bs_iv_prev"),
        "sesgo": t["sesgo"].median(), "otm_lejos": t["sesgo_OTM lejos"].median(),
        "otm_muy_lejos": t["sesgo_OTM muy lejos"].median(), "f7_muy_lejos": f7.get("sesgo_OTM muy lejos"),
        "dte7_10": t["mejora_hv_dte7_10"].mean(),
    })
    return out.sort_values("media_bs_hv", ascending=False)


def paired_vs(per_exp, ref):
    a = per_exp[ref]
    comp = {}
    for name, b in per_exp.items():
        if name == ref:
            continue
        j = a.merge(b, on=["fold", "expiration"], suffixes=("_a", "_b"))
        sa, sb = j["sse_modelo_sum_a"].to_numpy(), j["sse_modelo_sum_b"].to_numpy()
        pc = stats.paired_compare(sb, sa, n_perm=20_000)
        comp[name] = {"vencimientos": len(j), "baja_ecm": float(1 - sb.sum() / sa.sum()), "gana": int((sb < sa).sum()),
                      "t_p": pc.paired_t.p_value, "wilcoxon_p": pc.wilcoxon.p_value, "d": pc.paired_t.effect,
                      "sign_flip_p": pc.sign_flip.p_value, "dif_media": pc.mean_diff.point,
                      "ic_bajo": pc.mean_diff.low, "ic_alto": pc.mean_diff.high}
    return comp


def evaluar(r, cands, folds, sub, tag, ref="A"):
    rows, per_exp, layers = [], {}, {}
    for f in folds:
        res, _ = eval_fold(cands, f, sub)
        for name, (m, pe, st, _, secs) in res.items():
            rows.append({"cand": name, "fold": f, "segundos_capa": round(secs, 1), **m})
            pe.columns = ["_".join(c) for c in pe.columns]
            per_exp.setdefault(name, []).append(pe.reset_index().assign(fold=f))
            layers.setdefault(name, {})[f] = st
        print(f"{f} " + " ".join(f"{n} {res[n][0]['mejora_p_bs_hv']:+.4f}" for n in res), flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / f"integrador_{tag}_folds.csv", index=False, float_format="%.6g")
    s = summarize(df)
    s.to_csv(OUT / f"integrador_{tag}_resumen.csv", float_format="%.6g")
    per_exp = {k: pd.concat(v) for k, v in per_exp.items()}
    comp = {}
    if ref in per_exp and len(folds) == 7 and sub is None:
        comp = paired_vs(per_exp, ref)
        pd.DataFrame(comp).T.to_csv(OUT / f"integrador_{tag}_pareado.csv", float_format="%.6g")
    (TMP / f"capas_{tag}.json").write_text(json.dumps(layers, default=str), encoding="utf-8")
    r.log_metrics(resumen=s.reset_index().to_dict(orient="records"), pareado=comp)
    cols = ["media_bs_hv", "min_bs_hv", "f7_bs_hv", "media_mid", "f7_mid", "otm_muy_lejos"]
    print(s[cols].to_string(float_format=lambda x: f"{x:.4f}"))
    for k, v in comp.items():
        print(f"{k} vs {ref} baja {v['baja_ecm']:+.5f} gana {v['gana']}/{v['vencimientos']} t_p {v['t_p']:.3g} "
              f"wil_p {v['wilcoxon_p']:.3g}")
    return s, comp


# ---------- ensamble ----------

def ensamble(r, modelos, capa, paso, sub):
    # pesos en el simplex con paso fijo elegidos por la media de la mejora sobre BS con HV en f1 a f6
    grid = [w for w in itertools.product(np.arange(0, 1 + 1e-9, paso), repeat=len(modelos)) if abs(sum(w) - 1) < 1e-6]
    cands = {"w_" + "_".join(f"{x:.2f}" for x in w): ({"pesos": dict(zip(modelos, map(float, w)))}, capa)
             for w in grid}
    rows = []
    for f in TUNE:
        res, _ = eval_fold(cands, f, sub)
        for name, (m, *_rest) in res.items():
            rows.append({"cand": name, "fold": f, "mejora_p_bs_hv": m["mejora_p_bs_hv"], "mejora_p_mid": m["mejora_p_mid"]})
        print(f"{f} listo", flush=True)
    df = pd.DataFrame(rows)
    s = df.groupby("cand").agg(media=("mejora_p_bs_hv", "mean"), minimo=("mejora_p_bs_hv", "min"),
                               mid=("mejora_p_mid", "mean")).sort_values("media", ascending=False)
    tag = "_".join(modelos)
    s.to_csv(OUT / f"integrador_ens_{tag}.csv", float_format="%.6g")
    best = s.index[0]
    pesos = cands[best][0]["pesos"]
    r.log_metrics(mejor=best, pesos=pesos, tabla=s.head(10).reset_index().to_dict(orient="records"))
    print(s.head(8).to_string(float_format=lambda x: f"{x:.5f}"))
    print("pesos", json.dumps(pesos))
    return pesos


# ---------- optuna ----------

def space(t):
    loss = t.suggest_categorical("loss", ["squared_error", "absolute_error", "quantile"])
    p = {"loss": loss, "learning_rate": t.suggest_float("learning_rate", 0.02, 0.15, log=True),
         "max_iter": t.suggest_int("max_iter", 80, 500, step=20),
         "max_leaf_nodes": t.suggest_int("max_leaf_nodes", 7, 63, log=True),
         "max_depth": t.suggest_categorical("max_depth", [2, 3, 4, 6, 0]),
         "min_samples_leaf": t.suggest_int("min_samples_leaf", 200, 10000, log=True),
         "l2_regularization": t.suggest_float("l2_regularization", 1e-3, 50, log=True),
         "max_features": t.suggest_float("max_features", 0.2, 1.0),
         "max_bins": t.suggest_categorical("max_bins", [63, 127, 255])}
    if loss == "quantile":
        p["quantile"] = 0.5
    if p["max_depth"] == 0:
        p["max_depth"] = None
    inter = t.suggest_categorical("inter", [True, False])
    pesos = t.suggest_categorical("pesos", ["vega2", "vega3", "vega4"])
    # la capa se reajusta en nu y shrink, el resto de su estructura queda fija
    kw = copy.deepcopy(CAPAS["colas"][0])
    kw["nu"] = t.suggest_float("nu", 4.0, 40.0, log=True)
    kw["factor"]["shrink"] = t.suggest_float("shrink", 0.4, 1.0)
    return {"est": "hgb", "params": p, "feats": "c2", "pesos": pesos, "inter": inter, "oof": False}, (kw, "ins")


def optuna_study(r, n_trials, sub, minutos):
    DB.parent.mkdir(parents=True, exist_ok=True)
    storage = JournalStorage(JournalFileBackend(str(DB), lock_obj=JournalFileOpenLock(str(DB))))
    st = optuna.create_study(study_name="integrador_hgb", storage=storage, direction="maximize", load_if_exists=True,
                             sampler=optuna.samplers.TPESampler(seed=SEED, multivariate=True),
                             pruner=optuna.pruners.MedianPruner(n_startup_trials=6, n_warmup_steps=1))
    if len(st.trials) == 0:
        # el mejor de arboles con pesos vega3 y el de colas como puntos iniciales
        st.enqueue_trial({"loss": "quantile", "learning_rate": 0.0566, "max_iter": 260, "max_leaf_nodes": 22,
                          "max_depth": 2, "min_samples_leaf": 2012, "l2_regularization": 11.79, "max_features": 0.3463,
                          "max_bins": 63, "inter": True, "pesos": "vega3", "nu": 15.65, "shrink": 0.625})
        st.enqueue_trial({"loss": "squared_error", "learning_rate": 0.05, "max_iter": 200, "max_leaf_nodes": 31,
                          "max_depth": 0, "min_samples_leaf": 1000, "l2_regularization": 1e-3, "max_features": 1.0,
                          "max_bins": 255, "inter": False, "pesos": "vega3", "nu": 15.65, "shrink": 0.625})
    data_cache = {}
    feats = list(dict.fromkeys(FEATS["c2"]))
    log = OUT / "integrador_optuna.csv"

    def obj(t):
        spec, capa_t = space(t)
        vals, t0 = [], time.perf_counter()
        for i, f in enumerate(TUNE):
            if f not in data_cache:
                data_cache[f] = (load_fold(f, "train", feats), load_fold(f, "valida", feats, sub))
            tr, va = data_cache[f]
            _, ins, val, _ = fit_vol(spec, tr, va, None)
            _, pred = layer_fit_predict(capa_t, tr, ins, va, val)
            m, _ = metrics(va, pred)
            vals.append(m["mejora_p_bs_hv"])
            t.report(float(np.mean(vals)), i)
            if t.should_prune():
                write_trial(log, t.number, spec, vals, "podado", time.perf_counter() - t0, capa_t[0])
                raise optuna.TrialPruned()
        v = np.array(vals)
        write_trial(log, t.number, spec, vals, "completo", time.perf_counter() - t0, capa_t[0])
        return float(v.mean() + 2 * np.minimum(v, 0).sum())

    st.optimize(obj, n_trials=n_trials, timeout=minutos * 60)
    best = st.best_trial
    r.log_metrics(mejor=best.value, params=best.params, n_trials=len(st.trials))
    print("mejor", best.number, round(best.value, 5), json.dumps(best.params))


def write_trial(log, n, spec, vals, estado, secs, capa=None):
    row = {**({"nu": capa["nu"], "shrink": capa["factor"]["shrink"]} if capa else {}),"trial": n, "estado": estado, "segundos": round(secs), "media": float(np.mean(vals)),
           **{f"f{i + 1}": v for i, v in enumerate(vals)}, "pesos": spec["pesos"], "inter": spec["inter"],
           **spec["params"]}
    pd.DataFrame([row]).to_csv(log, mode="a", header=not log.exists(), index=False, float_format="%.6g")


# ---------- confirmacion final ----------

def confirmar(r, cands, tag, ref="A"):
    resumen, tramos, per_exp = [], [], {}
    for f in FOLDS:
        res, vv = eval_fold(cands, f, None, keep_pred=True)
        for name, (m, pe, _, pred, _) in res.items():
            d = vv.assign(pred=pred)
            ev = evaluation.evaluate(d, n_boot=300)
            s = ev.resumen().assign(cand=name, fold=f)
            resumen.append(s)
            tr_ = ev.tramos
            if len(tr_):
                tramos.append(tr_.assign(cand=name, fold=f))
            pe.columns = ["_".join(c) for c in pe.columns]
            per_exp.setdefault(name, []).append(pe.reset_index().assign(fold=f))
        print(f"{f} " + " ".join(f"{n} {res[n][0]['mejora_p_bs_hv']:+.4f}" for n in res), flush=True)
        del vv, res
    rs = pd.concat(resumen)
    rs.to_csv(OUT / f"integrador_{tag}_evaluate.csv", index=False, float_format="%.6g")
    if tramos:
        pd.concat(tramos).to_csv(OUT / f"integrador_{tag}_tramos.csv", index=False, float_format="%.6g")
    per_exp = {k: pd.concat(v) for k, v in per_exp.items()}
    comp = paired_vs(per_exp, ref)
    pd.DataFrame(comp).T.to_csv(OUT / f"integrador_{tag}_pareado.csv", float_format="%.6g")
    # tambien todos contra todos, para elegir entre candidatos cercanos
    todos = {f"{b}_vs_{a}": v for a in per_exp for b, v in paired_vs(per_exp, a).items()}
    pd.DataFrame(todos).T.to_csv(OUT / f"integrador_{tag}_pareado_todos.csv", float_format="%.6g")
    r.log_metrics(pareado=comp, pareado_todos=todos)
    piv = rs.pivot_table(index=["cand", "rival"], columns="fold", values="mejora")
    print(piv.to_string(float_format=lambda x: f"{x:.4f}"))
    for k, v in comp.items():
        print(f"{k} vs {ref} baja {v['baja_ecm']:+.5f} gana {v['gana']}/{v['vencimientos']} t_p {v['t_p']:.3g} "
              f"wil_p {v['wilcoxon_p']:.3g}")


# ---------- tamano de train ----------

def tamano(r, cand_name, cand, n_rows, folds):
    # el candidato (modelo o ensamble) entrenado con n_rows filas de train, features de C2 construidas al vuelo
    TMP.mkdir(parents=True, exist_ok=True)
    mod, capa = cand
    pesos = mod["pesos"] if isinstance(mod, dict) else {mod: 1.0}
    feats = list(dict.fromkeys(f for m in pesos for f in FEATS[MODELOS[m]["feats"]]))
    cache_feats = [c for c in feats if c not in NEW_C2]
    with r.step("contexto"):
        ctx = fx.Context()
    rows = []
    for f in folds:
        n_total = bl.n_train_rows(f)
        cols = [c for c in dict.fromkeys([*KEYS, *cache_feats, *EVAL, *BUILD_COLS]) if c != "u"]
        with r.step(f"{f}_datos"):
            tr = bl.fold_rows(f, "train", cols, sample=min(1.0, n_rows / n_total))
            new = fx.build(tr[list(dict.fromkeys([*KEYS, *BUILD_COLS]))], ctx)
            tr = pd.concat([tr, new[NEW_C2].reset_index(drop=True)], axis=1)
            va = load_fold(f, "valida", feats)
        t0 = time.perf_counter()
        with r.step(f"{f}_ajuste"):
            groups = oof_groups(tr)
            src = CAPAS[capa][1]
            ls_tr, ls_va = 0.0, 0.0
            for m, w in pesos.items():
                oof, ins, val, _ = fit_vol(MODELOS[m], tr, va, groups)
                ls_tr, ls_va = ls_tr + w * (oof if src == "oof" else ins), ls_va + w * val
            _, pred = layer_fit_predict(capa, tr, ls_tr, va, ls_va)
        m_, _ = metrics(va, pred)
        rows.append({"cand": cand_name, "fold": f, "filas": len(tr), "segundos": round(time.perf_counter() - t0), **m_})
        print(f"{f} {len(tr)} filas bs_hv {m_['mejora_p_bs_hv']:+.4f} mid {m_['mejora_p_mid']:+.4f}", flush=True)
        pd.DataFrame(rows).to_csv(OUT / f"integrador_tamano_{cand_name}_{n_rows}.csv", index=False,
                                  float_format="%.6g")
        del tr, va, new
    r.log_metrics(filas=n_rows, folds=rows)


def parse_cands(names, extra):
    out = {}
    for n in names:
        if n in CANDS:
            out[n] = CANDS[n]
        elif n in extra:
            out[n] = extra[n]
        else:
            raise ValueError(n)
    return out


def ens_cands():
    # ensambles y modelos del optuna guardados en artifacts temporales
    p = TMP / "extra_cands.json"
    if not p.exists():
        return {}
    raw = json.loads(p.read_text(encoding="utf-8"))
    return {k: (v[0], v[1]) for k, v in raw.items()}


def extra_specs():
    p = TMP / "extra_specs.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("etapa", choices=["ajustar", "evaluar", "ensamble", "optuna", "confirmar", "tamano"])
    ap.add_argument("--modelos", nargs="*", default=[])
    ap.add_argument("--cands", nargs="*", default=[])
    ap.add_argument("--folds", nargs="*", default=FOLDS)
    ap.add_argument("--sub", type=float, default=None)
    ap.add_argument("--tag", default="base")
    ap.add_argument("--capa", default="colas")
    ap.add_argument("--paso", type=float, default=0.25)
    ap.add_argument("--trials", type=int, default=40)
    ap.add_argument("--minutos", type=float, default=120)
    ap.add_argument("--filas", type=int, default=4_000_000)
    a = ap.parse_args()
    specs = {**MODELOS, **extra_specs()}
    MODELOS.update(specs)
    params = {k: v for k, v in vars(a).items()}
    feats = FEATS["c2"]
    with tracking.run(f"integrador_{a.etapa}_{a.tag}", params=params, features=feats) as r:
        if a.etapa == "ajustar":
            ajustar(r, a.modelos, a.folds)
        elif a.etapa == "evaluar":
            evaluar(r, parse_cands(a.cands, ens_cands()), a.folds, a.sub, a.tag)
        elif a.etapa == "ensamble":
            ensamble(r, a.modelos, a.capa, a.paso, a.sub)
        elif a.etapa == "optuna":
            optuna_study(r, a.trials, a.sub, a.minutos)
        elif a.etapa == "confirmar":
            confirmar(r, parse_cands(a.cands, ens_cands()), a.tag)
        else:
            name = a.cands[0]
            tamano(r, name, parse_cands([name], ens_cands())[name], a.filas, a.folds)


if __name__ == "__main__":
    main()
