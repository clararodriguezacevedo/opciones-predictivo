# Seleccion de modelos en los 7 folds walk forward
# cache   guarda train (muestra de 1 M filas) y validacion completa de cada fold en %TEMP%
# grilla  entrena cada candidato en cada fold y mide la mejora contra los rivales, resultados en reports/modelos
# Uso
#   .venv/Scripts/python scripts/seleccion.py cache
#   .venv/Scripts/python scripts/seleccion.py grilla --grupo familias

import argparse
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.ensemble import HistGradientBoostingRegressor  # noqa: E402
from sklearn.impute import SimpleImputer  # noqa: E402
from sklearn.linear_model import Ridge  # noqa: E402
from sklearn.neural_network import MLPRegressor  # noqa: E402
from sklearn.pipeline import make_pipeline  # noqa: E402
from sklearn.preprocessing import QuantileTransformer, SplineTransformer  # noqa: E402

from opciones import data, paths, pricing, tracking  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import baseline as bl  # noqa: E402

SEED = 42
N_TRAIN = 1_000_000
CACHE = Path(tempfile.gettempdir()) / "opciones_seleccion"
OUT_DIR = paths.ROOT / "reports" / "modelos"
RIVALS = ["p_bs_hv", "p_bs_iv_prev", "p_mid"]
OTM_EDGES = [-np.inf, -0.10, -0.03, 0.03, 0.10, 0.20, np.inf]
OTM_LABELS = ["ITM profunda", "ITM", "ATM", "OTM", "OTM lejos", "OTM muy lejos"]

# grupos de features para las ablaciones
GROUPS = {
    "contrato": ["log_moneyness", "otm", "mny_hv", "mny_std_prev", "T", "es_call", "dias_cot_prev"],
    "volatilidad": ["log_hv", "log_iv_prev", "log_iv_hv_prev", "log_iv_atm_prev", "log_ivatm_hv_prev", "sonrisa_prev",
                    "otm_x_iv_hv_prev"],
    "superficie": ["skew_prev", "curv_prev", "pend_plazo_prev", "skew_rel_prev"],
    "dinamica": ["rev_iv_prev", "volvol_prev"],
    "liquidez": ["spread_atm_prev", "frac_bid0_prev", "log_n_cadena_prev", "log_mid_s_prev", "log_spot"],
    "saltos": ["frec_saltos_prev"],
    "reportes": ["dias_desde_reporte_prev", "dias_hasta_reporte_prev", "reporte_en_plazo_prev"],
    "sobreprima": ["enc_mid_12m_prev"],
}


def all_columns() -> list[str]:
    feats = bl.feature_list(sin_mercado=False)
    extra = ["hv_vieja_prev"]
    return list(dict.fromkeys([*feats, *extra, *bl.EVAL_COLS, *bl.VOL_COLS, "y", "p_mid"]))


def cache_path(fold: str, part: str) -> Path:
    return CACHE / f"{fold}_{part}.parquet"


def build_cache(r) -> None:
    CACHE.mkdir(parents=True, exist_ok=True)
    cols = all_columns()
    for f in data.load_split().folds:
        n_total = bl.n_train_rows(f.name)
        with r.step(f"{f.name}_cache"):
            tr = bl.fold_rows(f.name, "train", cols, sample=min(1.0, N_TRAIN / n_total))
            tr.to_parquet(cache_path(f.name, "train"), index=False)
            va = bl.fold_rows(f.name, "valida", cols)
            va.to_parquet(cache_path(f.name, "valida"), index=False)
        r.log_data(**{f"{f.name}_train": len(tr), f"{f.name}_valida": len(va)})
        print(f"{f.name} train {len(tr)} valida {len(va)}", flush=True)


# targets de vol efectiva, base hv o iv atm anterior (si falta la iv atm se usa hv)
def vol_base(df: pd.DataFrame, base: str) -> np.ndarray:
    hv = df["log_hv"].to_numpy(float)
    if base == "hv":
        return hv
    iv = df["log_iv_atm_prev"].to_numpy(float)
    return np.where(np.isfinite(iv), iv, hv)


def vol_target(df: pd.DataFrame, base: str) -> np.ndarray:
    rv = df["rv_hasta_venc"].to_numpy(float)
    with np.errstate(invalid="ignore", divide="ignore"):
        z = np.log(rv) - vol_base(df, base)
    return np.where(rv > 0, z, np.nan)


def price(df: pd.DataFrame, log_sigma) -> np.ndarray:
    sigma = np.exp(np.asarray(log_sigma, float))
    with np.errstate(invalid="ignore", divide="ignore"):
        return pricing.bs_price(1.0, df["strike"].to_numpy(float) / df["spot"].to_numpy(float), df["T"].to_numpy(float),
                                df["r"].to_numpy(float), 0.0, sigma, df["es_call"].to_numpy(float) > 0.5)


def otm_bins(df: pd.DataFrame) -> np.ndarray:
    return pd.cut(df["otm"].to_numpy(float), OTM_EDGES, labels=False)


class VolModel:
    # aprende log(rv / base) con un regresor de sklearn y valua con BS
    # cola, factor por tramo de moneyness ajustado en train juntando calls y puts para no copiar el drift
    def __init__(self, est, feats, base="hv", cola=None, n_fit=None):
        self.est, self.feats, self.base, self.cola, self.n_fit = est, feats, base, cola, n_fit

    def fit(self, tr: pd.DataFrame):
        z = vol_target(tr, self.base)
        ok = np.isfinite(z)
        d = tr.loc[ok]
        if self.n_fit and len(d) > self.n_fit:
            d = d.sample(self.n_fit, random_state=SEED)
        self.est.fit(d[self.feats], vol_target(d, self.base))
        self.factors = None
        if self.cola:
            p = self._raw(tr)
            g = pd.DataFrame({"b": otm_bins(tr), "y": tr["y"].to_numpy(float), "p": p})
            if self.cola == "tipo":
                g["t"] = tr["es_call"].to_numpy(float)
                s = g.dropna().groupby(["b", "t"])[["y", "p"]].sum()
            else:
                s = g.dropna().groupby("b")[["y", "p"]].sum()
            self.factors = (s["y"] / s["p"]).clip(0.3, 3.0)
        return self

    def _raw(self, df):
        return price(df, vol_base(df, self.base) + self.est.predict(df[self.feats]))

    def predict(self, df):
        p = self._raw(df)
        if self.factors is None:
            return p
        b = otm_bins(df)
        if self.cola == "tipo":
            key = pd.MultiIndex.from_arrays([b, df["es_call"].to_numpy(float)])
        else:
            key = pd.Index(b)
        f = self.factors.reindex(key).to_numpy(float)
        return p * np.where(np.isfinite(f), f, 1.0)


def hgb(**kw):
    base = {"random_state": SEED, "early_stopping": False}
    return HistGradientBoostingRegressor(**{**base, **kw})


def gam(n_knots=8, alpha=1.0):
    return make_pipeline(SimpleImputer(strategy="median"), QuantileTransformer(n_quantiles=200, subsample=200_000,
                                                                               random_state=SEED),
                         SplineTransformer(n_knots=n_knots, degree=3), Ridge(alpha=alpha))


def mlp(hidden=(64, 32), alpha=1e-4):
    return make_pipeline(SimpleImputer(strategy="median"),
                         QuantileTransformer(output_distribution="normal", n_quantiles=200, subsample=200_000,
                                             random_state=SEED),
                         MLPRegressor(hidden_layer_sizes=hidden, alpha=alpha, early_stopping=True, max_iter=60,
                                      batch_size=1024, random_state=SEED))


def candidates(grupo: str) -> dict:
    feats = bl.feature_list(sin_mercado=True)
    if grupo == "familias":
        return {
            "hgb_vol_defaults": VolModel(hgb(max_iter=100), feats),
            "hgb_vol_base_iv": VolModel(hgb(max_iter=100), feats, base="iv"),
            "hgb_vol_cola": VolModel(hgb(max_iter=100), feats, cola="pooled"),
            "hgb_vol_cola_tipo": VolModel(hgb(max_iter=100), feats, cola="tipo"),
            "gam_vol": VolModel(gam(), feats),
            "gam_vol_cola": VolModel(gam(), feats, cola="pooled"),
            "mlp_vol": VolModel(mlp(), feats, n_fit=300_000),
            "hv_constante": VolModel(make_pipeline(SimpleImputer(), Ridge(alpha=1e9)), feats),
        }
    if grupo == "hiper":
        rng = np.random.default_rng(SEED)
        out = {"hgb_iv_cola_defaults": VolModel(hgb(max_iter=100), feats, base="iv", cola="pooled")}
        for i in range(16):
            kw = {"learning_rate": float(rng.choice([0.03, 0.05, 0.1])),
                  "max_leaf_nodes": int(rng.choice([7, 15, 31, 63])),
                  "min_samples_leaf": int(rng.choice([200, 1000, 5000, 20000])),
                  "l2_regularization": float(rng.choice([0.0, 1.0, 10.0])),
                  "max_iter": int(rng.choice([100, 300, 600]))}
            out["hgb_" + "_".join(f"{k[:3]}{v}" for k, v in kw.items())] = VolModel(hgb(**kw), feats, base="iv", cola="pooled")
        return out
    if grupo == "ablacion":
        best = best_params()
        out = {"completo": VolModel(hgb(**best), feats, base="iv", cola="pooled")}
        for g, cols in GROUPS.items():
            out[f"sin_{g}"] = VolModel(hgb(**best), [f for f in feats if f not in cols], base="iv", cola="pooled")
        out["con_hv_vieja"] = VolModel(hgb(**best), [*feats, "hv_vieja_prev"], base="iv", cola="pooled")
        out["con_mercado"] = VolModel(hgb(**best), bl.feature_list(sin_mercado=False), base="iv", cola="pooled")
        return out
    raise ValueError(grupo)


def best_params() -> dict:
    p = OUT_DIR / "seleccion_mejor.json"
    import json
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {"max_iter": 100}


def fold_metrics(va: pd.DataFrame, pred: np.ndarray) -> tuple[dict, pd.DataFrame]:
    # mejora 1 - ecm modelo / ecm rival en las filas donde ambos existen, mas errores por vencimiento
    y = va["y"].to_numpy(float)
    ok = np.isfinite(y) & np.isfinite(pred)
    out = {"filas": int(ok.sum()), "ecm_x1e4": float(np.mean((pred[ok] - y[ok]) ** 2) * 1e4),
           "sesgo": float(pred[ok].sum() / y[ok].sum())}
    exp = va["expiration"].to_numpy()
    per_exp = {"expiration": exp[ok], "sse_modelo": (pred[ok] - y[ok]) ** 2}
    for k in RIVALS:
        r = va[k].to_numpy(float)
        m = ok & np.isfinite(r)
        if k == "p_mid":
            m &= ~va["congelada"].fillna(False).to_numpy(bool)
        e_mod = np.sum((pred[m] - y[m]) ** 2)
        e_riv = np.sum((r[m] - y[m]) ** 2)
        out[f"mejora_{k}"] = float(1 - e_mod / e_riv)
        e = pd.DataFrame({"x": exp[m], "a": (pred[m] - y[m]) ** 2, "b": (r[m] - y[m]) ** 2}).groupby("x").sum()
        out[f"venc_gana_{k}"] = f"{int((e['a'] < e['b']).sum())}/{len(e)}"
        sse_r = np.full(ok.sum(), np.nan)
        sse_r[m[ok]] = (r[m] - y[m]) ** 2
        per_exp[f"sse_{k}"] = sse_r
    by_otm = pd.DataFrame({"b": otm_bins(va)[ok], "p": pred[ok], "y": y[ok]}).groupby("b")[["p", "y"]].sum()
    for b, row in by_otm.iterrows():
        out[f"sesgo_{OTM_LABELS[int(b)]}"] = float(row["p"] / row["y"])
    pe = pd.DataFrame(per_exp).groupby("expiration").agg(["sum", "count"])
    return out, pe


def grid(r, grupo: str) -> None:
    rows, per_exp = [], []
    for f in data.load_split().folds:
        tr = pd.read_parquet(cache_path(f.name, "train"))
        va = pd.read_parquet(cache_path(f.name, "valida"))
        for name, model in candidates(grupo).items():
            t0 = time.perf_counter()
            with r.step(f"{f.name}_{name}"):
                model.fit(tr)
                secs = time.perf_counter() - t0
                pred = model.predict(va)
            m, pe = fold_metrics(va, pred)
            rows.append({"grupo": grupo, "modelo": name, "fold": f.name, "segundos_fit": round(secs, 1), **m})
            pe.columns = ["_".join(c) for c in pe.columns]
            per_exp.append(pe.reset_index().assign(fold=f.name, modelo=name))
            print(f"{f.name} {name} {secs:.0f}s bs_hv {m['mejora_p_bs_hv']:+.4f} mid {m['mejora_p_mid']:+.4f} "
                  f"sesgo {m['sesgo']:.3f}", flush=True)
        del tr, va
    res = pd.DataFrame(rows)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    res.to_csv(OUT_DIR / f"seleccion_{grupo}.csv", index=False, float_format="%.6g")
    pd.concat(per_exp).to_parquet(CACHE / f"por_vencimiento_{grupo}.parquet", index=False)
    summ = summary(res)
    summ.to_csv(OUT_DIR / f"seleccion_{grupo}_resumen.csv", float_format="%.6g")
    r.log_metrics(resumen=summ.reset_index().to_dict(orient="records"))
    print(summ.to_string(float_format=lambda x: f"{x:.4f}"))


def summary(res: pd.DataFrame) -> pd.DataFrame:
    g = res.groupby("modelo")
    out = pd.DataFrame({
        "mediana_bs_hv": g["mejora_p_bs_hv"].median(),
        "folds_bs_hv": g["mejora_p_bs_hv"].apply(lambda s: int((s > 0).sum())),
        "min_bs_hv": g["mejora_p_bs_hv"].min(),
        "mediana_mid": g["mejora_p_mid"].median(),
        "folds_mid": g["mejora_p_mid"].apply(lambda s: int((s > 0).sum())),
        "mediana_iv_prev": g["mejora_p_bs_iv_prev"].median(),
        "sesgo": g["sesgo"].median(),
        "segundos": g["segundos_fit"].median(),
    })
    return out.sort_values("mediana_bs_hv", ascending=False)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("etapa", choices=["cache", "grilla"])
    ap.add_argument("--grupo", default="familias", choices=["familias", "hiper", "ablacion"])
    a = ap.parse_args()
    feats = bl.feature_list(sin_mercado=True)
    if a.etapa == "cache":
        with tracking.run("seleccion_cache", params={"n_train": N_TRAIN, "cache": str(CACHE)}, features=feats) as r:
            build_cache(r)
    else:
        with tracking.run(f"seleccion_{a.grupo}", params={"grupo": a.grupo, "n_train": N_TRAIN,
                                                          "mejor": best_params()}, features=feats) as r:
            grid(r, a.grupo)


if __name__ == "__main__":
    main()
