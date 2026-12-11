# Modelos de arboles para la vol efectiva, busqueda nocturna del agente arboles
# target log(rv_hasta_venc / base) con base w * log_iv_atm_prev + (1 - w) * log_hv, valua con BS
# early stopping con corte temporal interno del train (purgado) midiendo el ECM del precio, no el split al azar
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from opciones import pricing

SEED = 42
CACHE_SEL = Path(tempfile.gettempdir()) / "opciones_seleccion"
CACHE = Path(tempfile.gettempdir()) / "opciones_arboles"
RIVALS = ["p_bs_hv", "p_bs_iv_prev", "p_mid"]
FEATS = ['log_moneyness', 'otm', 'mny_hv', 'mny_std_prev', 'T', 'es_call', 'log_hv', 'log_iv_prev', 'log_iv_hv_prev',
         'log_iv_atm_prev', 'log_ivatm_hv_prev', 'sonrisa_prev', 'skew_prev', 'curv_prev', 'pend_plazo_prev',
         'dias_cot_prev', 'spread_atm_prev', 'frac_bid0_prev', 'log_n_cadena_prev', 'frec_saltos_prev', 'volvol_prev',
         'rev_iv_prev', 'log_spot', 'dias_desde_reporte_prev', 'dias_hasta_reporte_prev', 'reporte_en_plazo_prev',
         'enc_mid_12m_prev', 'skew_rel_prev', 'log_mid_s_prev', 'otm_x_iv_hv_prev']
AUX = ["date", "expiration", "y", "rv_hasta_venc", "strike", "spot", "T", "r", "es_call", "otm", "log_hv",
       "log_iv_atm_prev", "u"]
EVAL = [*RIVALS, "congelada"]

# tramos de moneyness para la correccion de colas (siempre juntando calls y puts)
EDGES = {
    "6": [-np.inf, -0.10, -0.03, 0.03, 0.10, 0.20, np.inf],
    "4": [-np.inf, -0.03, 0.03, 0.15, np.inf],
    "9": [-np.inf, -0.15, -0.08, -0.03, 0.03, 0.08, 0.13, 0.20, 0.25, np.inf],
}
OTM_EDGES = EDGES["6"]
OTM_LABELS = ["ITM profunda", "ITM", "ATM", "OTM", "OTM lejos", "OTM muy lejos"]

# restricciones monotonas opcionales sobre el target log(rv / base)
MONO = {
    "ninguna": {},
    "saltos": {"frec_saltos_prev": 1},
    "saltos_reporte": {"frec_saltos_prev": 1, "reporte_en_plazo_prev": 1, "volvol_prev": 1},
}
_CONTRATO = ["log_moneyness", "otm", "mny_hv", "mny_std_prev", "T", "es_call", "dias_cot_prev", "sonrisa_prev",
             "otm_x_iv_hv_prev", "log_mid_s_prev"]
_VOL = ["log_hv", "log_iv_prev", "log_iv_hv_prev", "log_iv_atm_prev", "log_ivatm_hv_prev", "rev_iv_prev",
        "volvol_prev"]
_SUP = ["skew_prev", "curv_prev", "pend_plazo_prev", "skew_rel_prev"]
_RESTO = ["spread_atm_prev", "frac_bid0_prev", "log_n_cadena_prev", "frec_saltos_prev", "log_spot",
          "dias_desde_reporte_prev", "dias_hasta_reporte_prev", "reporte_en_plazo_prev", "enc_mid_12m_prev"]
# el contrato interactua con vol y superficie, las caracteristicas de la accion interactuan con la vol
INTER = {
    "ninguna": None,
    "contrato_vs_accion": [[*_CONTRATO, *_VOL, *_SUP], [*_VOL, *_SUP, *_RESTO]],
    "contrato_vol": [[*_CONTRATO, *_VOL], [*_VOL, *_SUP, *_RESTO]],
    "accion_sin_sup": [[*_CONTRATO, *_VOL, *_SUP], [*_VOL, *_RESTO]],
}


# ---------- datos ----------

def load_fold(fold: str, part: str, sub_u: float | None = None) -> dict:
    # arrays compactos de un fold, features en float32
    path = CACHE_SEL / f"{fold}_{part}.parquet"
    filters = [("u", "<", sub_u)] if sub_u is not None else None
    cols = list(dict.fromkeys([*FEATS, *AUX, *(EVAL if part == "valida" else [])]))
    df = pd.read_parquet(path, columns=cols, filters=filters)
    return arrays(df, part == "valida")


def arrays(df: pd.DataFrame, with_eval: bool) -> dict:
    d = {"X": df[FEATS].to_numpy(np.float32)}
    for c in ["y", "rv_hasta_venc", "T", "r", "otm", "log_hv", "log_iv_atm_prev"]:
        d[c] = df[c].to_numpy(float)
    d["ks"] = df["strike"].to_numpy(float) / df["spot"].to_numpy(float)
    d["call"] = df["es_call"].to_numpy(float) > 0.5
    d["date"] = pd.to_datetime(df["date"]).to_numpy("datetime64[D]")
    d["expiration"] = pd.to_datetime(df["expiration"]).to_numpy("datetime64[D]")
    if with_eval:
        for c in RIVALS:
            d[c] = df[c].to_numpy(float)
        d["congelada"] = df["congelada"].fillna(False).to_numpy(bool)
    return d


def take(d: dict, idx) -> dict:
    return {k: v[idx] for k, v in d.items()}


def base_of(d: dict, w: float) -> np.ndarray:
    hv = d["log_hv"]
    iv = np.where(np.isfinite(d["log_iv_atm_prev"]), d["log_iv_atm_prev"], hv)
    return w * iv + (1.0 - w) * hv


def target(d: dict, w: float) -> np.ndarray:
    rv = d["rv_hasta_venc"]
    with np.errstate(invalid="ignore", divide="ignore"):
        z = np.log(rv) - base_of(d, w)
    return np.where(rv > 0, z, np.nan)


def price(d: dict, log_sigma) -> np.ndarray:
    with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
        return pricing.bs_price(1.0, d["ks"], d["T"], d["r"], 0.0, np.exp(log_sigma), d["call"])


def mse(p, y) -> float:
    ok = np.isfinite(p) & np.isfinite(y)
    return float(np.mean((p[ok] - y[ok]) ** 2))


def inner_split(tr: dict, frac_val: float = 0.10, max_val: int = 150_000) -> tuple[np.ndarray, np.ndarray]:
    # validacion interna, ultimas fechas del train, el train interno solo con vencimientos antes del corte (purga)
    dates = np.unique(tr["date"])
    cut = dates[int(len(dates) * (1 - frac_val))]
    itr = np.flatnonzero(tr["expiration"] < cut)
    iva = np.flatnonzero((tr["date"] >= cut) & np.isfinite(tr["y"]))
    if len(iva) > max_val:
        iva = np.sort(np.random.default_rng(SEED).choice(iva, max_val, replace=False))
    return itr, iva


# ---------- modelo ----------

class TreeVol:
    # cfg con familia (hgb o xgb), w de la base, hiperparametros, cola y semillas
    def __init__(self, cfg: dict, n_threads: int = 4):
        self.cfg, self.n_threads = dict(cfg), n_threads

    def fit(self, tr: dict, refit: bool = False):
        c = self.cfg
        w = c.get("w", 1.0)
        z = target(tr, w)
        ok = np.isfinite(z)
        itr, iva = inner_split(tr)
        itr = itr[ok[itr]]
        t0 = time.perf_counter()
        seeds = c.get("seeds", [SEED])
        self.models, self.n_best = [], []
        es = c.get("es", "perdida")
        for s in seeds:
            if es == "ninguno":
                m, n = self._fit_fixed(tr, z, np.flatnonzero(ok), s, c["max_iter"]), c["max_iter"]
            else:
                m, n = self._fit_es(tr, z, itr, iva, s, w)
                if refit or es.endswith("refit"):
                    m = self._fit_fixed(tr, z, np.flatnonzero(ok), s, n)
            self.models.append(m)
            self.n_best.append(n)
        self.fit_secs = time.perf_counter() - t0
        self.factors = None
        if c.get("cola", "ninguna") != "ninguna":
            p = self._raw(tr)
            b = pd.cut(tr["otm"], EDGES[c["cola"]], labels=False)
            g = pd.DataFrame({"b": b, "y": tr["y"], "p": p}).dropna().groupby("b")[["y", "p"]].sum()
            self.factors = (g["y"] / g["p"]).clip(0.3, 3.0) ** c.get("alpha", 1.0)
        return self

    # --- hgb ---
    def _hgb(self, seed, max_iter, warm=False):
        c = self.cfg
        mono = MONO[c.get("mono", "ninguna")]
        cst = INTER[c.get("inter", "ninguna")]
        kw = dict(loss=c.get("loss", "squared_error"), learning_rate=c["learning_rate"], max_iter=max_iter,
                  max_leaf_nodes=c.get("max_leaf_nodes", 31), max_depth=c.get("max_depth"),
                  min_samples_leaf=c.get("min_samples_leaf", 20), l2_regularization=c.get("l2_regularization", 0.0),
                  max_features=c.get("max_features", 1.0), max_bins=c.get("max_bins", 255), early_stopping=False,
                  random_state=seed, warm_start=warm)
        if kw["loss"] == "quantile":
            kw["quantile"] = c.get("quantile", 0.5)
        if mono:
            kw["monotonic_cst"] = [mono.get(f, 0) for f in FEATS]
        if cst:
            kw["interaction_cst"] = [[FEATS.index(f) for f in g] for g in cst]
        return HistGradientBoostingRegressor(**kw)

    # --- xgb ---
    def _xgb_params(self, seed):
        c = self.cfg
        p = {"tree_method": "hist", "nthread": self.n_threads, "seed": seed, "eta": c["learning_rate"],
             "max_depth": c.get("max_depth", 6), "min_child_weight": c.get("min_child_weight", 1.0),
             "subsample": c.get("subsample", 1.0), "colsample_bytree": c.get("colsample_bytree", 1.0),
             "colsample_bylevel": c.get("colsample_bylevel", 1.0), "lambda": c.get("lambda", 1.0),
             "alpha": c.get("alpha_l1", 0.0), "gamma": c.get("gamma", 0.0), "max_bin": c.get("max_bins", 256),
             "objective": c.get("objective", "reg:squarederror"), "grow_policy": c.get("grow_policy", "depthwise"),
             "verbosity": 0}
        if p["grow_policy"] == "lossguide":
            p["max_leaves"] = c.get("max_leaves", 63)
            p["max_depth"] = c.get("max_depth", 0)
        if p["objective"] == "reg:pseudohubererror":
            p["huber_slope"] = c.get("huber_slope", 0.3)
        mono = MONO[c.get("mono", "ninguna")]
        if mono:
            p["monotone_constraints"] = "(" + ",".join(str(mono.get(f, 0)) for f in FEATS) + ")"
        cst = INTER[c.get("inter", "ninguna")]
        if cst:
            p["interaction_constraints"] = str([[FEATS.index(f) for f in g] for g in cst])
        return p

    def _fit_es(self, tr, z, itr, iva, seed, w):
        # early stopping con la perdida del modelo en la validacion interna (paciencia en iteraciones)
        # despues elige la cantidad de arboles por ECM del precio en la misma validacion, recorriendo las etapas
        c = self.cfg
        max_iter, patience = c.get("max_iter", 1000), c.get("patience", 50)
        vd = take(tr, iva)
        base_v, yv, zv = base_of(vd, w), vd["y"], target(vd, w)
        okv = np.isfinite(zv)
        if c["familia"] == "hgb":
            m = self._hgb(seed, max_iter)
            m.set_params(early_stopping=True, n_iter_no_change=patience, tol=1e-7, scoring="loss")
            m.fit(tr["X"][itr], z[itr], X_val=vd["X"][okv], y_val=zv[okv])
            n_tot = len(m._predictors)
            if c.get("es", "perdida") != "precio":
                n_best = max(1, n_tot - patience) if n_tot < max_iter else n_tot
                m._predictors = m._predictors[:n_best]
                return m, n_best
            step = max(1, n_tot // 60)
            ks, errs = [], []
            for k, pz in enumerate(m.staged_predict(vd["X"]), start=1):
                if k % step == 0 or k == n_tot:
                    ks.append(k)
                    errs.append(mse(price(vd, base_v + pz), yv))
            n_best = ks[int(np.argmin(errs))]
            m._predictors = m._predictors[:n_best]
            return m, n_best
        import xgboost as xgb
        dtr = xgb.QuantileDMatrix(tr["X"][itr], z[itr], max_bin=c.get("max_bins", 256), nthread=self.n_threads)
        dval = xgb.DMatrix(vd["X"][okv], zv[okv], nthread=self.n_threads)
        bst = xgb.train(self._xgb_params(seed), dtr, num_boost_round=max_iter, evals=[(dval, "v")],
                        early_stopping_rounds=patience, verbose_eval=False)
        n_tot = bst.num_boosted_rounds()
        if c.get("es", "perdida") != "precio":
            n_best = bst.best_iteration + 1
            return bst[:n_best], n_best
        dv = xgb.DMatrix(vd["X"], nthread=self.n_threads)
        step = max(1, n_tot // 60)
        grid = sorted(set([*range(step, n_tot + 1, step), n_tot]))
        errs = [mse(price(vd, base_v + bst.predict(dv, iteration_range=(0, k))), yv) for k in grid]
        n_best = grid[int(np.argmin(errs))]
        return bst[:n_best], n_best

    def _fit_fixed(self, tr, z, idx, seed, n):
        if self.cfg["familia"] == "hgb":
            m = self._hgb(seed, n)
            return m.fit(tr["X"][idx], z[idx])
        import xgboost as xgb
        d = xgb.QuantileDMatrix(tr["X"][idx], z[idx], max_bin=self.cfg.get("max_bins", 256), nthread=self.n_threads)
        return xgb.train(self._xgb_params(seed), d, num_boost_round=n)

    def predict_z(self, d: dict) -> np.ndarray:
        out = np.zeros(len(d["y"]))
        for m in self.models:
            if self.cfg["familia"] == "hgb":
                out += m.predict(d["X"])
            else:
                import xgboost as xgb
                out += m.predict(xgb.DMatrix(d["X"], nthread=self.n_threads))
        return out / len(self.models)

    def _raw(self, d):
        return price(d, base_of(d, self.cfg.get("w", 1.0)) + self.predict_z(d))

    def predict(self, d: dict) -> np.ndarray:
        p = self._raw(d)
        if self.factors is None:
            return p
        b = pd.cut(d["otm"], EDGES[self.cfg["cola"]], labels=False)
        f = self.factors.reindex(pd.Index(b)).to_numpy(float)
        return p * np.where(np.isfinite(f), f, 1.0)


# ---------- metricas ----------

def fold_metrics(va: dict, pred: np.ndarray, per_exp: bool = False):
    # mejora 1 - ecm modelo / ecm rival en filas comunes, misma formula que scripts/seleccion.py
    y = va["y"]
    ok = np.isfinite(y) & np.isfinite(pred)
    out = {"filas": int(ok.sum()), "ecm_x1e4": float(np.mean((pred[ok] - y[ok]) ** 2) * 1e4),
           "sesgo": float(pred[ok].sum() / y[ok].sum())}
    pe = {"expiration": va["expiration"][ok], "sse_modelo": (pred[ok] - y[ok]) ** 2}
    for k in RIVALS:
        r = va[k]
        m = ok & np.isfinite(r)
        if k == "p_mid":
            m &= ~va["congelada"]
        out[f"mejora_{k}"] = float(1 - np.sum((pred[m] - y[m]) ** 2) / np.sum((r[m] - y[m]) ** 2))
        if per_exp:
            s = np.full(ok.sum(), np.nan)
            s[m[ok]] = (r[m] - y[m]) ** 2
            pe[f"sse_{k}"] = s
    b = pd.cut(va["otm"][ok], OTM_EDGES, labels=False)
    g = pd.DataFrame({"b": b, "p": pred[ok], "y": y[ok]}).groupby("b")[["p", "y"]].sum()
    for i, row in g.iterrows():
        out[f"sesgo_{OTM_LABELS[int(i)]}"] = float(row["p"] / row["y"])
    if per_exp:
        return out, pd.DataFrame(pe)
    return out
