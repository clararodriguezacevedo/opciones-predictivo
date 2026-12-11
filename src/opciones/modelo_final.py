# Modelo final F igual, ensamble de HGB, XGB pseudohuber y Huber lineal en el log de la vol efectiva
# valuado con la capa de colas, configuracion en config/modelo_final.json y codigo de origen en scripts/sel_integrador.py
# Lo importan scripts/train_final.py y scripts/predict.py

from __future__ import annotations

import copy
import os

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import HuberRegressor

from opciones import colas, data
from opciones import features_extra as fx

SEED = 42
N_OOF = 3
N_LAYER = 500_000
CHUNK = 100_000
THREADS = int(os.environ.get("OMP_NUM_THREADS", 14))
KEYS = ["date", "act_symbol", "expiration", "strike", "es_call"]
# columnas que usa features_extra.build ademas de las claves
BUILD_COLS = ["dte", "T", "log_moneyness", "otm", "log_hv", "log_iv_atm_prev", "log_iv_hv_prev", "reporte_en_plazo_prev",
              "sonrisa_prev"]
# columnas para el target, la base, los pesos y la capa
FIT_COLS = ["y", "rv_hasta_venc", "strike", "spot", "T", "r", "es_call", "otm", "log_hv", "log_iv_atm_prev"]
MODELS = ("hgb", "xgb", "lineal")


# ---------- estimadores ----------

class Prep:
    # winsoriza en p0.1 y p99.9 del train, imputa la mediana, indicadores por patron de faltante y estandariza
    # misma cuenta que sel_familias_modelos.Prep con transform std
    def __init__(self, binary=()):
        self.binary = set(binary)

    def fit(self, X):
        rng = np.random.default_rng(SEED)
        idx = rng.choice(len(X), min(len(X), 200_000), replace=False)
        s = X[idx].astype(float)
        self.lo = np.nanpercentile(s, 0.1, axis=0)
        self.hi = np.nanpercentile(s, 99.9, axis=0)
        self.med = np.nanmedian(s, axis=0)
        nan_rate = np.isnan(s).mean(axis=0)
        cols = np.where(nan_rate > 0.005)[0]
        pats, keep = [], []
        for c in cols:
            m = np.isnan(s[:, c])
            if not any(np.array_equal(m, p) for p in pats):
                pats.append(m)
                keep.append(c)
        self.ind_cols = np.array(keep, int)
        self.cont = np.array([j for j in range(X.shape[1]) if j not in self.binary], int)
        base = self._fill(s)
        self.mu = base[:, self.cont].mean(axis=0)
        self.sd = base[:, self.cont].std(axis=0) + 1e-12
        return self

    def _fill(self, X):
        X = np.clip(X, self.lo, self.hi)
        return np.where(np.isnan(X), self.med, X)

    def transform(self, X):
        Xf = X.astype(float)
        ind = np.isnan(Xf[:, self.ind_cols]).astype(float)
        Z = self._fill(Xf)
        Z[:, self.cont] = np.clip((Z[:, self.cont] - self.mu) / self.sd, -6, 6)
        return Z, ind


class LinW:
    # Huber lineal con cuadrados y productos de unas pocas features y pesos por fila (sel_integrador.LinW)
    def __init__(self, feats, epsilon, alpha, max_iter, n_fit, poly, binary):
        self.feats, self.epsilon, self.alpha, self.max_iter, self.n_fit = feats, epsilon, alpha, max_iter, n_fit
        self.poly = list(poly)
        self.binary = [feats.index(b) for b in binary if b in feats]

    def _design(self, X):
        Z, ind = self.prep.transform(X)
        blocks = [Z, ind]
        if len(self.poly_idx):
            P = (Z[:, self.poly_idx] - self.poly_mu) / self.poly_sd
            blocks.append(np.column_stack([P[:, i] * P[:, j] for i in range(P.shape[1])
                                           for j in range(i, P.shape[1])]))
        D = np.hstack(blocks)
        return (D - self.mu) / self.sd if hasattr(self, "mu") else D

    def fit(self, X, z, sample_weight=None):
        self.prep = Prep(self.binary).fit(X)
        self.poly_idx = [self.feats.index(p) for p in self.poly]
        if self.poly_idx:
            zs, _ = self.prep.transform(X[:200_000])
            self.poly_mu = zs[:, self.poly_idx].mean(axis=0)
            self.poly_sd = zs[:, self.poly_idx].std(axis=0) + 1e-12
        rng = np.random.default_rng(SEED)
        idx = np.sort(rng.choice(len(X), min(len(X), self.n_fit), replace=False))
        d = self._design(X[idx])
        self.mu, self.sd = d.mean(axis=0), d.std(axis=0) + 1e-9
        d = (d - self.mu) / self.sd
        w = None if sample_weight is None else sample_weight[idx]
        m = HuberRegressor(epsilon=self.epsilon, alpha=self.alpha, max_iter=self.max_iter)
        m.fit(d, z[idx].astype(float), w)
        self.intercept, self.coef = float(m.intercept_), m.coef_
        return self

    def predict(self, X):
        out = np.empty(len(X))
        for s in range(0, len(X), CHUNK):
            out[s:s + CHUNK] = self._design(X[s:s + CHUNK]) @ self.coef + self.intercept
        return out


class Xgb:
    # xgboost.train con QuantileDMatrix, el booster se guarda aparte con save_model
    def __init__(self, params, rounds, cst=None):
        self.params = {"nthread": THREADS, "verbosity": 0, **params}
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


def make_estimators(cfg: dict) -> dict:
    # los tres estimadores del ensamble, en el orden en que se suman
    feats = cfg["features"]
    m = cfg["ensamble"]["modelos"]
    x = m["xgb"]
    cst = [[feats.index(f) for f in g if f in feats] for g in x["interaction_constraints_nombres"]]
    lin = m["lineal"]["params"]
    return {"hgb": HistGradientBoostingRegressor(**m["hgb"]["params"]),
            "xgb": Xgb(x["params"], x["num_boost_round"], cst),
            "lineal": LinW(feats, lin["epsilon"], lin["alpha"], lin["max_iter"], lin["n_fit"], lin["poly"],
                           lin["binarias"])}


def predict_chunks(est, X, size=1_000_000) -> np.ndarray:
    return np.concatenate([np.asarray(est.predict(X[i:i + size]), float) for i in range(0, len(X), size)])


# ---------- datos ----------

def input_columns(cfg: dict, extra=()) -> list[str]:
    # columnas de la tabla de modelado, sin las features que arma features_extra
    new = set(cfg["features_origen"]["features_extra"])
    cols = [*KEYS, *[f for f in cfg["features"] if f not in new], *BUILD_COLS, *extra]
    return [c for c in dict.fromkeys(cols) if c != "u"]


def add_features(df: pd.DataFrame, cfg: dict, ctx: fx.Context) -> pd.DataFrame:
    # pega las features de features_extra alineadas fila a fila
    new = cfg["features_origen"]["features_extra"]
    built = fx.build(df[list(dict.fromkeys([*KEYS, *BUILD_COLS]))], ctx)
    return pd.concat([df, built[new].reset_index(drop=True)], axis=1)


def train_rows(fold: str, cfg: dict, ctx: fx.Context) -> pd.DataFrame:
    # muestra u en [0, filas / filas de train) del train del fold ("final" es todo lo anterior al test con el hueco)
    n_rows = cfg["train_final"]["filas_sugeridas"]
    n_total = data.n_train_rows(fold)
    tr = data.fold_rows(fold, "train", input_columns(cfg, FIT_COLS), sample=min(1.0, n_rows / n_total))
    return add_features(tr, cfg, ctx)


def month_ranges(start, end) -> list[tuple[pd.Timestamp, pd.Timestamp]]:
    # tramos de un mes calendario entre start y end, para aplicar el modelo por partes
    start = pd.Timestamp(start)
    m0 = pd.date_range(start.to_period("M").to_timestamp(), end, freq="MS")
    return [(max(a, start), a + pd.offsets.MonthEnd(0)) for a in m0]


def oof_groups(df: pd.DataFrame) -> np.ndarray:
    # grupo fuera de muestra por vencimiento, sorteo sobre los vencimientos unicos ordenados
    ex = df["expiration"].astype("int64").to_numpy()
    uniq = np.unique(ex)
    rng = np.random.default_rng(SEED)
    return pd.Series(rng.integers(0, N_OOF, len(uniq)), index=uniq).reindex(ex).to_numpy()


# ---------- modelo ----------

class FinalModel:
    # models permite la alternativa B (solo hgb con la misma capa), los pesos se renormalizan
    def __init__(self, cfg: dict, models=MODELS):
        self.cfg = cfg
        self.feats = list(cfg["features"])
        w = {k: float(cfg["ensamble"]["modelos"][k]["peso"]) for k in models}
        self.weights = w if len(w) == len(MODELS) else {k: v / sum(w.values()) for k, v in w.items()}

    def fit(self, tr: pd.DataFrame):
        X = tr[self.feats].to_numpy(np.float32)
        z = colas.vol_target(tr, "iv")
        ok = np.isfinite(z)
        base = colas.vol_base(tr, "iv")
        w = colas.sample_weights(tr, base, "vega3")
        groups = oof_groups(tr)
        # log de la vol del ensamble fuera de muestra en train, para ajustar la capa
        ls_oof = 0.0
        self.est = {}
        for k in self.weights:
            oof = np.full(len(tr), np.nan)
            for g in range(N_OOF):
                m = ok & (groups != g)
                est = make_estimators(self.cfg)[k].fit(X[m], z[m], sample_weight=w[m])
                sel = groups == g
                oof[sel] = predict_chunks(est, X[sel])
            ls_oof = ls_oof + self.weights[k] * (base + oof)
            self.est[k] = make_estimators(self.cfg)[k].fit(X[ok], z[ok], sample_weight=w[ok])
        cp = self.cfg["capa_precio"]["params"]
        idx = np.random.default_rng(SEED).permutation(len(tr))[:N_LAYER]
        self.layer = colas.PriceLayer(**copy.deepcopy(cp)).fit(tr.iloc[idx].reset_index(drop=True), ls_oof[idx])
        return self

    def log_sigma(self, df: pd.DataFrame) -> np.ndarray:
        X = df[self.feats].to_numpy(np.float32)
        base = colas.vol_base(df, "iv")
        ls = 0.0
        for k in self.weights:
            ls = ls + self.weights[k] * (base + predict_chunks(self.est[k], X))
        return np.asarray(ls, float)

    def predict(self, df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        # precio sobre spot y log de la vol efectiva del ensamble
        ls = self.log_sigma(df)
        return self.layer.predict(df, ls), ls

    def save(self, meta: dict, model_dir=None) -> None:
        # el booster va en json con save_model, el resto en joblib
        def put(name, obj):
            data.save_model_part(name, obj, model_dir)
        for k, est in self.est.items():
            if k == "xgb":
                put("xgb", est.bst)
                bst, est.bst = est.bst, None
                put("xgb_params", est)
                est.bst = bst
            else:
                put(k, est)
        put("capa", self.layer)
        put("meta", {**meta, "modelos": list(self.weights), "config": self.cfg})

    @classmethod
    def load(cls, model_dir=None) -> "FinalModel":
        def get(name):
            return data.load_model_part(name, model_dir)
        meta = get("meta")
        m = cls(meta["config"], meta.get("modelos", MODELS))
        m.meta = meta
        m.est = {}
        for k in m.weights:
            m.est[k] = get("xgb_params" if k == "xgb" else k)
            if k == "xgb":
                m.est[k].bst = get("xgb")
        m.layer = get("capa")
        return m
