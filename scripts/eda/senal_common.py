# Helpers del EDA de juez, senales y diseno de la evaluacion
# Los intermedios (agregados de la base completa, muestra de filas, superficie por accion y fecha) quedan
# cacheados en el temporal del sistema, los arma senal_base.py

import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from opciones import data, paths  # noqa: E402

SEED = 42
# con SENAL_ANTES_TEST=1 las caches se cortan en vencimientos anteriores al inicio del test y las salidas van aparte
ANTES_TEST = os.environ.get("SENAL_ANTES_TEST") == "1"
FIG_DIR = paths.FIGURES / "eda" / ("senal_antes_test" if ANTES_TEST else "senal")
REPORT = paths.ROOT / "reports" / "eda" / "senal.md"
CACHE = Path(tempfile.gettempdir()) / "opciones_eda_senal"
YEARS = list(range(2019, 2027))
RIVALS = ["mid", "bs_hv", "bs_iv_prev"]
RIVAL_NAMES = {"mid": "mercado (medio)", "bs_hv": "BS con HV", "bs_iv_prev": "BS con IV anterior"}
FLAGS = ["bid_cero", "cruzada", "spot_discrepa", "evento"]

# tramos, moneyness con signo de fuera del dinero (positivo es OTM para calls y puts)
MNY_EDGES = [-np.inf, -0.10, -0.03, 0.03, 0.10, 0.20, np.inf]
MNY_LABELS = ["ITM profunda", "ITM", "ATM", "OTM", "OTM lejos", "OTM muy lejos"]
DTE_EDGES = [0, 7, 14, 30, 45, 60, np.inf]
DTE_LABELS = ["1 a 7", "8 a 14", "15 a 30", "31 a 45", "46 a 60", "mas de 60"]
VIX_EDGES = [0, 15, 20, 30, np.inf]
VIX_LABELS = ["menor a 15", "15 a 20", "20 a 30", "mayor a 30"]
SPREAD_EDGES = [-np.inf, 0.05, 0.15, 0.40, np.inf]
SPREAD_LABELS = ["menor a 5%", "5 a 15%", "15 a 40%", "mas de 40%"]

plt.rcParams.update({"figure.dpi": 110, "savefig.dpi": 120, "font.size": 10, "axes.grid": True,
                     "grid.alpha": 0.3, "axes.spines.top": False, "axes.spines.right": False})
COLORS = {"mid": "#1f77b4", "bs_hv": "#d62728", "bs_iv_prev": "#2ca02c", "pago": "#555555"}


def savefig(fig, name: str) -> str:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(FIG_DIR / f"{name}.png")
    plt.close(fig)
    return f"../figures/eda/{FIG_DIR.name}/{name}.png"


def save_table(df: pd.DataFrame, name: str) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(FIG_DIR / f"{name}.csv", index=False, float_format="%.6g")


def cache_path(name: str) -> Path:
    CACHE.mkdir(parents=True, exist_ok=True)
    return CACHE / f"{name}.parquet"


def load_cache(name: str) -> pd.DataFrame:
    f = cache_path(name)
    if not f.exists():
        raise FileNotFoundError(f"falta {f}, correr antes scripts/eda/senal_base.py")
    df = pd.read_parquet(f)
    if ANTES_TEST and "expiration" in df.columns:
        df = df[pd.to_datetime(df["expiration"]) < pd.Timestamp(data.load_split().test_start)]
    return df


def panel_months() -> list[tuple[int, int]]:
    out = []
    for f in sorted(data.PANEL_DIR.glob("year=*/*.parquet")):
        y, m = f.stem.split("-")
        out.append((int(y), int(m)))
    return out


def month_bounds(y: int, m: int) -> tuple[pd.Timestamp, pd.Timestamp]:
    start = pd.Timestamp(year=y, month=m, day=1)
    return start, start + pd.offsets.MonthEnd(0)


# contexto externo, VIX por fecha, sector, tamano con historia, reportes inferidos y saltos

def vix_table() -> pd.DataFrame:
    f = data.load_raw_external("fred").sort_values("date")
    f["date"] = f["date"].astype("datetime64[ns]")
    f[["vixcls", "vxvcls"]] = f[["vixcls", "vxvcls"]].ffill()
    f["log_vix"] = np.log(f["vixcls"])
    f["pend_vix"] = np.log(f["vxvcls"] / f["vixcls"])
    return f[["date", "vixcls", "log_vix", "pend_vix"]].dropna()


def asof(left: pd.DataFrame, right: pd.DataFrame, by=None, on="date", cols=None, tol_days=None) -> pd.DataFrame:
    # merge hacia atras sin mirar el futuro, conserva el orden de left
    left = left.assign(_i=np.arange(len(left)))
    left[on] = left[on].astype("datetime64[ns]")
    right = right.copy()
    right[on] = right[on].astype("datetime64[ns]")
    if cols is not None:
        right = right[[on, *([by] if by else []), *cols]]
    kw = {"tolerance": pd.Timedelta(days=tol_days)} if tol_days else {}
    m = pd.merge_asof(left.sort_values(on), right.sort_values(on), on=on, by=by, direction="backward", **kw)
    return m.sort_values("_i").drop(columns="_i").reset_index(drop=True)


def sector_map() -> pd.Series:
    info = data.load_raw_external("info")
    return info.set_index("act_symbol")["sector"].fillna("sin info")


def stock_history() -> pd.DataFrame:
    # por accion y dia de Yahoo, volumen en dolares medio de 60 ruedas y frecuencia de saltos en 252, ambos rezagados un dia
    p = data.load_raw_external("prices")[["act_symbol", "date", "close", "volume"]].dropna()
    p = p.sort_values(["act_symbol", "date"]).reset_index(drop=True)
    p["date"] = p["date"].astype("datetime64[ns]")
    s = p["act_symbol"]
    roll = lambda x, w, mp: x.groupby(s).transform(lambda v: v.rolling(w, min_periods=mp).mean())  # noqa: E731
    dv = roll(p["close"] * p["volume"], 60, 20)
    p["log_dolar_vol"] = np.log(dv.where(dv > 0))
    lr = np.log(p["close"]).groupby(s).diff()
    sd_prev = lr.groupby(s).transform(lambda v: v.rolling(252, min_periods=60).std()).groupby(s).shift(1)
    jump = (lr.abs() > 3 * sd_prev).astype(float).where(sd_prev.notna())
    p["frec_saltos"] = roll(jump, 252, 60)
    p["ret_20"] = np.log(p["close"]).groupby(s).diff(20)
    # rezago de un dia, el valor de la fecha usa solo ruedas anteriores
    for c in ("log_dolar_vol", "frec_saltos", "ret_20"):
        p[c] = p[c].groupby(s).shift(1)
    return p[["act_symbol", "date", "log_dolar_vol", "frec_saltos", "ret_20"]]


def earnings_events() -> pd.DataFrame:
    # reporte inferido, caida de log IV de la accion mayor a 15% entre cotizaciones a menos de 5 dias que no rebota
    vh = data.load_vol_history(columns=["date", "act_symbol", "iv_current"]).dropna()
    vh = vh[vh["iv_current"] > 0].sort_values(["act_symbol", "date"]).reset_index(drop=True)
    vh["date"] = vh["date"].astype("datetime64[ns]")
    li = np.log(vh["iv_current"])
    g = vh["act_symbol"]
    d = li.groupby(g).diff()
    d_next = li.groupby(g).shift(-1) - li
    gap = vh["date"].groupby(g).diff().dt.days
    ev = (d < np.log(0.85)) & (gap <= 4) & (d_next < -0.5 * d)
    out = vh.loc[ev, ["act_symbol", "date"]].rename(columns={"date": "fecha_reporte"})
    # dos caidas a menos de 30 dias son el mismo reporte
    out = out.sort_values(["act_symbol", "fecha_reporte"])
    sep = out.groupby("act_symbol")["fecha_reporte"].diff().dt.days
    return out[(sep.isna()) | (sep > 30)].reset_index(drop=True)


def add_earnings(df: pd.DataFrame, events: pd.DataFrame) -> pd.DataFrame:
    # ex ante, dias desde el ultimo reporte conocido y si el proximo estimado (91 dias despues) cae antes del vencimiento
    # ex post (solo descriptivo), si hubo un reporte inferido entre la fecha y el vencimiento
    ev = events.rename(columns={"fecha_reporte": "date"}).assign(ult_reporte=lambda e: e["date"])
    m = asof(df[["act_symbol", "date"]], ev, by="act_symbol", cols=["ult_reporte"])
    dias = (df["date"].to_numpy() - m["ult_reporte"].to_numpy()) / np.timedelta64(1, "D")
    out = df.copy()
    out["dias_desde_reporte"] = dias
    a_prox = 91 - dias
    out["reporte_esperado"] = (a_prox >= -10) & (a_prox <= out["dte"].to_numpy() + 3)
    q = pd.DataFrame({"act_symbol": df["act_symbol"].to_numpy(), "date": df["expiration"].to_numpy()})
    m2 = asof(q, ev, by="act_symbol", cols=["ult_reporte"])
    out["reporte_en_vida"] = (m2["ult_reporte"].to_numpy() > df["date"].to_numpy())
    return out


# derivadas por fila

def derive(df: pd.DataFrame) -> pd.DataFrame:
    S = df["spot"].to_numpy(float)
    is_call = (df["call_put"] == "Call").to_numpy()
    df["es_call"] = is_call
    df["otm"] = np.where(is_call, 1.0, -1.0) * df["log_moneyness"].to_numpy(float)
    df["y"] = df["pago_desc"].to_numpy(float) / S
    for k in RIVALS:
        df[f"p_{k}"] = df[k].to_numpy(float) / S
    df["spread_rel"] = (df["ask"] - df["bid"]) / df["mid"].where(df["mid"] > 0)
    df["evento"] = df["evento_corporativo"].fillna("") != ""
    df["limpio"] = ~(df["bid_cero"] | df["cruzada"] | df["spot_discrepa"].fillna(False).astype(bool) | df["evento"])
    df["mny_bin"] = pd.cut(df["otm"], MNY_EDGES, labels=MNY_LABELS)
    df["dte_bin"] = pd.cut(df["dte"], DTE_EDGES, labels=DTE_LABELS)
    df["spread_bin"] = pd.cut(df["spread_rel"], SPREAD_EDGES, labels=SPREAD_LABELS)
    df["anio"] = df["date"].dt.year.astype("int16")
    return df


def base_mask(df: pd.DataFrame) -> np.ndarray:
    # vencimiento cumplido con pago y spot
    return np.array(~df["sin_vencer"] & np.isfinite(df["pago_desc"]) & (df["spot"] > 0), dtype=bool)


# bootstrap por bloques sobre sumas agregadas

def block_boot_ratio(num: np.ndarray, den: np.ndarray, n_boot: int = 2000, seed: int = SEED,
                     alpha: float = 0.05) -> tuple[float, float, float]:
    # num y den son sumas por bloque, devuelve sum(num)/sum(den) con IC de percentiles
    num, den = np.asarray(num, float), np.asarray(den, float)
    nb = len(num)
    if nb < 3 or den.sum() == 0:
        r = num.sum() / den.sum() if den.sum() else np.nan
        return r, np.nan, np.nan
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, nb, size=(n_boot, nb))
    w = np.apply_along_axis(np.bincount, 1, idx, minlength=nb)
    b = (w @ num) / (w @ den)
    lo, hi = np.quantile(b, [alpha / 2, 1 - alpha / 2])
    return float(num.sum() / den.sum()), float(lo), float(hi)


def boot_weights(nb: int, n_boot: int = 2000, seed: int = SEED) -> np.ndarray:
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, nb, size=(n_boot, nb))
    return np.apply_along_axis(np.bincount, 1, idx, minlength=nb).astype(float)


def boot_stat(block_sums: pd.DataFrame, fn, n_boot: int = 2000, seed: int = SEED,
              alpha: float = 0.05) -> tuple[float, float, float]:
    # block_sums tiene una fila por bloque y columnas de sumas, fn recibe un dict de sumas (escalares o vectores)
    nb = len(block_sums)
    tot = {c: float(block_sums[c].sum()) for c in block_sums.columns}
    with np.errstate(invalid="ignore", divide="ignore"):
        point = float(fn(tot))
        if nb < 5:
            return point, np.nan, np.nan
        W = boot_weights(nb, n_boot, seed)
        bs = {c: W @ block_sums[c].to_numpy(float) for c in block_sums.columns}
        b = np.asarray(fn(bs), float)
    b = b[np.isfinite(b)]
    if len(b) < 10:
        return point, np.nan, np.nan
    lo, hi = np.quantile(b, [alpha / 2, 1 - alpha / 2])
    return point, float(lo), float(hi)


def add_vix_regime(df: pd.DataFrame, vix: pd.DataFrame, on: str = "date") -> pd.DataFrame:
    d = pd.DataFrame({on: np.sort(df[on].unique())})
    m = asof(d, vix, cols=["vixcls"])
    m["vix_reg"] = pd.cut(m["vixcls"], VIX_EDGES, labels=VIX_LABELS).astype(str)
    return df.merge(m[[on, "vixcls", "vix_reg"]], on=on, how="left")


def fmt_ci(p, lo, hi, d: int = 3) -> str:
    if not np.isfinite(lo):
        return f"{p:.{d}f}"
    return f"{p:.{d}f} [{lo:.{d}f}, {hi:.{d}f}]"


def md_table(df: pd.DataFrame, floatfmt: str = "{:.3f}") -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(map(str, cols)) + " |", "|" + "---|" * len(cols)]
    for _, row in df.iterrows():
        vals = []
        for v in row:
            if isinstance(v, (float, np.floating)):
                vals.append("" if not np.isfinite(v) else floatfmt.format(v))
            else:
                vals.append(str(v))
        lines.append("| " + " | ".join(vals) + " |")
    return "\n".join(lines)
