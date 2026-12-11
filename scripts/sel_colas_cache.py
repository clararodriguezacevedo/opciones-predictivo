# Agente colas, predicciones de vol de cada fold guardadas para experimentar con la capa de precio
# entrena el modelo de vol fijo y sus variantes de target y de pesos, con predicciones fuera de muestra en train
# (3 grupos por vencimiento), en muestra y en validacion, mas modelos de dispersion del log de la vol
# Uso
#   .venv/Scripts/python scripts/sel_colas_cache.py [--folds f1 f2] [--modelos ref hv]

import argparse
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import baseline as bl  # noqa: E402
import seleccion as sel  # noqa: E402
from opciones import colas, tracking  # noqa: E402

OUT = Path(tempfile.gettempdir()) / "opciones_colas"
HGB = {"max_iter": 200, "learning_rate": 0.05, "max_leaf_nodes": 31, "min_samples_leaf": 1000}
N_OOF = 3
KEEP = ["date", "expiration", "y", "p_bs_hv", "p_bs_iv_prev", "p_mid", "congelada", "otm", "es_call", "dte", "T", "r",
        "strike", "spot", "log_hv", "log_iv_atm_prev", "mny_std_prev", "mny_hv", "reporte_en_plazo_prev",
        "dias_hasta_reporte_prev", "frec_saltos_prev", "rv_hasta_venc", "u"]

# variantes del modelo de vol, (base, target, pesos)
MODELOS = {
    "ref": ("iv", "log", None),
    "hv": ("hv", "log", None),
    "blend": ("blend", "log", None),
    "var": ("iv", "var", None),
    "lin": ("iv", "lin", None),
    "bd": ("iv", "bd", None),
    "bd02": ("iv", "bd02", None),
    "wvega": ("iv", "log", "vega"),
    "wvega2": ("iv", "log", "vega2"),
    "start": ("iv", "log", None),
    "wvega3": ("iv", "log", "vega3"),
    "wvega2bd": ("iv", "bd", "vega2"),
    "wvega4": ("iv", "log", "vega4"),
}
# el punto de partida de la seleccion usa hgb(max_iter=100) con el resto por defecto
HGB_MODELO = {"start": {"max_iter": 100}}


def fit_predict(target_kind, base_kind, weights, tr, va, feats, groups, hgb_kw=None):
    hgb_kw = hgb_kw or HGB
    base_tr = colas.vol_base(tr, base_kind)
    z = colas.vol_target(tr, base_kind, target_kind)
    ok = np.isfinite(z)
    w = colas.sample_weights(tr, base_tr, weights)
    out_oof = np.full(len(tr), np.nan)
    for g in range(N_OOF):
        m_fit = ok & (groups != g)
        est = sel.hgb(**hgb_kw).fit(tr.loc[m_fit, feats], z[m_fit], sample_weight=None if w is None else w[m_fit])
        m_pred = groups == g
        out_oof[m_pred] = colas.to_log_sigma(colas.predict_chunks(est, tr.loc[m_pred, feats]), target_kind)
    est = sel.hgb(**hgb_kw).fit(tr.loc[ok, feats], z[ok], sample_weight=None if w is None else w[ok])
    ins = colas.to_log_sigma(colas.predict_chunks(est, tr[feats]), target_kind)
    val = colas.to_log_sigma(colas.predict_chunks(est, va[feats]), target_kind)
    base_va = colas.vol_base(va, base_kind)
    # para targets por dia efectivo se suma el ajuste a vol de calendario
    adj_tr, adj_va = colas.time_adj(tr, target_kind), colas.time_adj(va, target_kind)
    return base_tr + out_oof + adj_tr, base_tr + ins + adj_tr, base_va + val + adj_va


def dispersion(tr, va, feats, ls_oof):
    # varianza del residuo del log de la vol (poisson sobre el residuo al cuadrado) y cuantiles 0.1 y 0.9
    z = np.log(tr["rv_hasta_venc"].to_numpy(float))
    e2 = (z - ls_oof) ** 2
    ok = np.isfinite(e2)
    est = sel.hgb(**{**HGB, "loss": "poisson"}).fit(tr.loc[ok, feats], e2[ok])
    out = {"s2": (colas.predict_chunks(est, tr[feats]), colas.predict_chunks(est, va[feats]))}
    zt = colas.vol_target(tr, "iv", "log")
    okq = np.isfinite(zt)
    for q in (0.1, 0.9):
        est = sel.hgb(**{**HGB, "loss": "quantile", "quantile": q}).fit(tr.loc[okq, feats], zt[okq])
        out[f"q{int(q * 100)}"] = (colas.vol_base(tr, "iv") + colas.predict_chunks(est, tr[feats]),
                                   colas.vol_base(va, "iv") + colas.predict_chunks(est, va[feats]))
    return out


def run_fold(r, fold, modelos, feats):
    cols = list(dict.fromkeys([*feats, *KEEP]))
    tr = pd.read_parquet(sel.cache_path(fold, "train"), columns=cols)
    va = pd.read_parquet(sel.cache_path(fold, "valida"), columns=cols)
    ex = tr["expiration"].astype("int64").to_numpy()
    rng = np.random.default_rng(sel.SEED)
    uniq = np.unique(ex)
    groups = pd.Series(rng.integers(0, N_OOF, len(uniq)), index=uniq).reindex(ex).to_numpy()
    p_tr, p_va = OUT / f"{fold}_train.parquet", OUT / f"{fold}_valida.parquet"
    if p_tr.exists():
        otr, ova = pd.read_parquet(p_tr), pd.read_parquet(p_va)
    else:
        otr = tr[KEEP].copy()
        ova = va[KEEP].copy()
        otr["grupo_oof"] = groups.astype(np.int8)
    for name in modelos:
        if f"ls_{name}" in ova.columns:
            continue
        base_kind, target_kind, weights = MODELOS[name]
        t0 = time.perf_counter()
        with r.step(f"{fold}_{name}"):
            oof, ins, val = fit_predict(target_kind, base_kind, weights, tr, va, feats, groups, HGB_MODELO.get(name))
        otr[f"ls_{name}_oof"] = oof.astype(np.float32)
        otr[f"ls_{name}_ins"] = ins.astype(np.float32)
        ova[f"ls_{name}"] = val.astype(np.float32)
        print(f"{fold} {name} {time.perf_counter() - t0:.0f}s", flush=True)
        otr.to_parquet(p_tr, index=False)
        ova.to_parquet(p_va, index=False)
    if "s2" not in ova.columns and "ref" in modelos:
        t0 = time.perf_counter()
        with r.step(f"{fold}_dispersion"):
            d = dispersion(tr, va, feats, otr["ls_ref_oof"].to_numpy(float))
        for k, (a, b) in d.items():
            otr[k] = a.astype(np.float32)
            ova[k] = b.astype(np.float32)
        print(f"{fold} dispersion {time.perf_counter() - t0:.0f}s", flush=True)
        otr.to_parquet(p_tr, index=False)
        ova.to_parquet(p_va, index=False)
    del tr, va, otr, ova


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", nargs="*", default=[f"f{i}" for i in range(1, 8)])
    ap.add_argument("--modelos", nargs="*", default=list(MODELOS))
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    feats = bl.feature_list(sin_mercado=True)
    with tracking.run("colas_cache", params={"hgb": HGB, "n_oof": N_OOF, "modelos": {k: MODELOS[k] for k in a.modelos},
                                             "folds": a.folds}, features=feats) as r:
        for fold in a.folds:
            run_fold(r, fold, a.modelos, feats)


if __name__ == "__main__":
    main()
