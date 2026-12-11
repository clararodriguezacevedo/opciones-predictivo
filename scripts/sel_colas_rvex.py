# Agente colas, vol realizada sin el dia de reporte y salto de reporte realizado, como targets alternativos
# el dia de salto es el retorno al cuadrado maximo entre la fecha del reporte y la fecha en que se conoce
# agrega a las predicciones guardadas rv_ex, j2 (salto al cuadrado realizado) y nj (saltos en el plazo)
# y entrena el modelo de difusion sobre rv_ex y dos modelos de salto (probabilidad y tamanio)
# Uso
#   .venv/Scripts/python scripts/sel_colas_rvex.py

import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import baseline as bl  # noqa: E402
import build_panel as bp  # noqa: E402
import seleccion as sel  # noqa: E402
from opciones import colas, data, tracking  # noqa: E402
from opciones import features as ft  # noqa: E402
from opciones import targets as tg  # noqa: E402

OUT = Path(tempfile.gettempdir()) / "opciones_colas"
HGB = {"max_iter": 200, "learning_rate": 0.05, "max_leaf_nodes": 31, "min_samples_leaf": 1000}


def daily_jumps():
    # serie diaria con retorno al cuadrado acumulado sin saltos de reporte, saltos acumulados y dias habiles
    prices, _, _ = bp.load_inputs()
    spot = data.load_spot()
    events, _ = bp.corporate_events(prices, spot)
    s = tg.price_series(prices, spot, events)[["act_symbol", "date", "precio_adj"]].dropna()
    s = s.sort_values(["act_symbol", "date"]).reset_index(drop=True)
    s["r2"] = (np.log(s["precio_adj"]).groupby(s["act_symbol"]).diff() ** 2).fillna(0.0)
    vh = data.load_vol_history(columns=["date", "act_symbol", "iv_current"])
    ev = ft.earnings_events(vh)
    # cada dia de la serie se asocia al reporte cuya ventana (fecha_reporte, fecha_conocido] lo contiene
    q = s[["act_symbol", "date"]].assign(_i=np.arange(len(s)))
    e = ev.rename(columns={"fecha_reporte": "date"})[["act_symbol", "date", "fecha_conocido"]]
    e["date"] = e["date"].astype("datetime64[ns]")
    e["fecha_conocido"] = e["fecha_conocido"].astype("datetime64[ns]")
    m = pd.merge_asof(q.sort_values("date"), e.sort_values("date"), on="date", by="act_symbol",
                      direction="backward", allow_exact_matches=False).sort_values("_i")
    inwin = (m["fecha_conocido"].notna() & (q["date"].to_numpy() <= m["fecha_conocido"].to_numpy())).to_numpy()
    key = np.where(inwin, m["fecha_conocido"].astype("int64").to_numpy(), -1)
    s["_k"] = key
    w = s[inwin].copy()
    jidx = w.groupby(["act_symbol", "_k"])["r2"].idxmax()
    s["salto"] = 0.0
    s.loc[jidx.to_numpy(), "salto"] = 1.0
    s["j2"] = s["r2"] * s["salto"]
    g = s["act_symbol"]
    s["c_ex"] = (s["r2"] - s["j2"]).groupby(g).cumsum()
    s["c_j2"] = s["j2"].groupby(g).cumsum()
    s["c_nj"] = s["salto"].groupby(g).cumsum()
    s["bd"] = np.busday_count(np.datetime64("2000-01-03"), s["date"].to_numpy().astype("datetime64[D]"))
    return s[["act_symbol", "date", "c_ex", "c_j2", "c_nj", "bd"]]


def realized(s, sym, start, end):
    out = {}
    for c in ("c_ex", "c_j2", "c_nj", "bd"):
        va = tg.price_on_or_before(s, sym, start, c, 4)[c].to_numpy(float)
        vb = tg.price_on_or_before(s, sym, end, c, 4)[c].to_numpy(float)
        out[c] = vb - va
    n = out["bd"] - out["c_nj"]
    with np.errstate(invalid="ignore", divide="ignore"):
        rv_ex = np.sqrt(tg.TRADING_DAYS * out["c_ex"] / n)
    return np.where(n > 0, rv_ex, np.nan), out["c_j2"], out["c_nj"]


def main():
    feats = bl.feature_list(sin_mercado=True)
    with tracking.run("colas_rvex", params={"hgb": HGB}, features=feats) as r:
        with r.step("serie"):
            s = daily_jumps()
        print("serie", len(s), flush=True)
        for fold in [f"f{i}" for i in range(1, 8)]:
            t0 = time.perf_counter()
            cols = list(dict.fromkeys([*feats, "act_symbol", "date", "expiration", "log_hv", "log_iv_atm_prev"]))
            tr = pd.read_parquet(sel.cache_path(fold, "train"), columns=cols)
            va = pd.read_parquet(sel.cache_path(fold, "valida"), columns=cols)
            otr = pd.read_parquet(OUT / f"{fold}_train.parquet")
            ova = pd.read_parquet(OUT / f"{fold}_valida.parquet")
            if "ls_dif" in ova.columns:
                continue
            assert len(otr) == len(tr) and (otr["expiration"].to_numpy() == tr["expiration"].to_numpy()).all()
            for d, o in ((tr, otr), (va, ova)):
                rv_ex, j2, nj = realized(s, d["act_symbol"], d["date"], d["expiration"])
                o["rv_ex"], o["j2"], o["nj"] = rv_ex.astype(np.float32), j2.astype(np.float32), nj.astype(np.float32)
            # difusion
            base_tr, base_va = colas.vol_base(tr, "iv"), colas.vol_base(va, "iv")
            z = np.log(otr["rv_ex"].to_numpy(float)) - base_tr
            ok = np.isfinite(z)
            est = sel.hgb(**HGB).fit(tr.loc[ok, feats], z[ok])
            otr["ls_dif_ins"] = (base_tr + colas.predict_chunks(est, tr[feats])).astype(np.float32)
            ova["ls_dif"] = (base_va + colas.predict_chunks(est, va[feats])).astype(np.float32)
            # salto, probabilidad de al menos un salto de reporte y su tamanio al cuadrado medio
            nj = otr["nj"].to_numpy(float)
            okj = np.isfinite(nj)
            est = sel.hgb(**HGB).fit(tr.loc[okj, feats], (nj[okj] > 0).astype(float))
            otr["p_salto"] = np.clip(colas.predict_chunks(est, tr[feats]), 0, 1).astype(np.float32)
            ova["p_salto"] = np.clip(colas.predict_chunks(est, va[feats]), 0, 1).astype(np.float32)
            j2 = otr["j2"].to_numpy(float)
            oks = okj & (nj > 0) & np.isfinite(j2)
            est = sel.hgb(**{**HGB, "loss": "poisson"}).fit(tr.loc[oks, feats], j2[oks] / np.maximum(nj[oks], 1))
            otr["d2_salto"] = colas.predict_chunks(est, tr[feats]).astype(np.float32)
            ova["d2_salto"] = colas.predict_chunks(est, va[feats]).astype(np.float32)
            otr.to_parquet(OUT / f"{fold}_train.parquet", index=False)
            ova.to_parquet(OUT / f"{fold}_valida.parquet", index=False)
            frac = float(np.nanmean(nj > 0))
            r.log_metrics(**{f"{fold}_frac_salto": frac})
            print(fold, f"{time.perf_counter() - t0:.0f}s frac_salto {frac:.3f}", flush=True)
            del tr, va, otr, ova


if __name__ == "__main__":
    main()
