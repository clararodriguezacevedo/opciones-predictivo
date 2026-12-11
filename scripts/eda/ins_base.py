# Pasada completa por el panel para los insights que no salen de la muestra
# celdas por accion, fecha, vencimiento y tipo (sumas en el universo) y paridad put-call por accion, fecha y vencimiento
# Uso .venv/Scripts/python scripts/eda/ins_base.py, unos 12 minutos

import gc
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

import ins_common as ic  # noqa: E402
import senal_common as sc  # noqa: E402
from ins_common import np, pd  # noqa: E402

from opciones import data, tracking  # noqa: E402

COLS = ["expiration", "strike", "call_put", "dte", "bid", "ask", "mid", "spot", "spot_discrepa", "log_moneyness",
        "moneyness_std", "iv_mid", "bs_hv", "bs_iv_prev", "pago_desc", "bid_cero", "cruzada", "evento_corporativo", "sin_vencer"]


def cells(df: pd.DataFrame) -> pd.DataFrame:
    u = df[sc.base_mask(df) & ic.universo(df)]
    S = u["spot"].to_numpy(float)
    y = u["y"].to_numpy(float)
    mid = u["mid"].to_numpy(float) / S
    bs = u["bs_hv"].to_numpy(float) / S
    otm = (u["otm"].to_numpy() > 0.03)
    w = pd.DataFrame({
        "n": 1.0, "y": y, "mid": mid, "bs": bs,
        "bid": u["bid"].to_numpy(float) / S, "ask": u["ask"].to_numpy(float) / S,
        "e2_mid": (mid - y) ** 2, "e2_bs": (bs - y) ** 2,
        "n_otm": otm.astype(float), "y_otm": np.where(otm, y, 0.0), "mid_otm": np.where(otm, mid, 0.0),
    }, index=u.index)
    keys = [u["act_symbol"], u["date"], u["expiration"], u["call_put"]]
    g = w.groupby(keys, observed=True).sum().reset_index()
    for c in w.columns:
        g[c] = g[c].astype("float32")
    return g


def parity(df: pd.DataFrame) -> pd.DataFrame:
    # IV call menos IV put del mismo strike, cerca del dinero y con bid positivo
    ok = ~df["bid_cero"] & ~df["cruzada"] & (df["moneyness_std"].abs() < 0.5) & df["iv_mid"].notna()
    d = df.loc[ok, ["act_symbol", "date", "expiration", "strike", "call_put", "iv_mid"]]
    p = d.pivot_table(index=["act_symbol", "date", "expiration", "strike"], columns="call_put", values="iv_mid",
                      aggfunc="first", observed=True)
    if "Call" not in p or "Put" not in p:
        return pd.DataFrame()
    p = p.dropna()
    p["dif"] = p["Call"] - p["Put"]
    p["dif_rel"] = p["dif"] / ((p["Call"] + p["Put"]) / 2)
    out = p.groupby(level=[0, 1, 2])[["dif", "dif_rel"]].median()
    out["n_pares"] = p.groupby(level=[0, 1, 2]).size()
    out = out.reset_index()
    for c in ("dif", "dif_rel"):
        out[c] = out[c].astype("float32")
    return out


def main():
    with tracking.run("eda_ins_base", params={"universo": "limpio, DTE 7 a 60, |otm| <= 0.30, mid >= 0.10"}) as r:
        cs, ps = [], []
        n = 0
        with r.step("pasada"):
            for y, m in sc.panel_months():
                t0 = time.perf_counter()
                start, end = sc.month_bounds(y, m)
                df = data.load_panel(start=start, end=end, columns=COLS)
                df["date"] = df["date"].astype("datetime64[ns]")
                df["expiration"] = df["expiration"].astype("datetime64[ns]")
                df = sc.derive(df)
                n += len(df)
                cs.append(cells(df))
                ps.append(parity(df))
                print(f"{y}-{m:02d} {len(df)} {time.perf_counter() - t0:.0f}s", flush=True)
                del df
                gc.collect()
        with r.step("guardar"):
            c = pd.concat(cs, ignore_index=True)
            c["call_put"] = c["call_put"].astype(str)
            c.to_parquet(ic.cache_path("celdas"), index=False)
            p = pd.concat(ps, ignore_index=True)
            p.to_parquet(ic.cache_path("paridad"), index=False)
        r.log_data(filas_panel=n, celdas=len(c), paridad=len(p), cache=str(ic.CACHE))
        r.log_metrics(filas_panel=n, celdas=len(c), filas_universo=float(c["n"].sum()))


if __name__ == "__main__":
    main()
