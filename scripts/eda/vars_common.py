# Helpers del EDA de variables, muestra de acciones, columnas derivadas, tests de series y figuras
# La muestra queda cacheada en el temporal del sistema para no releer la cadena en cada script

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
from scipy import stats as st  # noqa: E402

from opciones import data, paths  # noqa: E402

SEED = 42
N_SYMBOLS = 200
FIG_DIR = paths.FIGURES / "eda" / "vars"
REPORT = paths.ROOT / "reports" / "eda" / "variables.md"
CACHE = Path(tempfile.gettempdir()) / "opciones_eda_vars"
YEARS = list(range(2019, 2027))
GREEKS = ["delta", "gamma", "theta", "vega", "rho"]

plt.rcParams.update({"figure.dpi": 110, "savefig.dpi": 120, "font.size": 10, "axes.grid": True,
                     "grid.alpha": 0.3, "axes.spines.top": False, "axes.spines.right": False})


def savefig(fig, name: str) -> str:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(FIG_DIR / f"{name}.png")
    plt.close(fig)
    return f"../figures/eda/vars/{name}.png"


def _cached(name: str, build):
    CACHE.mkdir(parents=True, exist_ok=True)
    f = CACHE / f"{name}.parquet"
    if f.exists():
        return pd.read_parquet(f)
    df = build()
    df.to_parquet(f, index=False)
    return df


def symbol_counts() -> pd.DataFrame:
    # contratos por accion y anio en toda la cadena
    def build():
        parts = []
        for y in YEARS:
            c = data.load_chain(start=f"{y}-01-01", end=f"{y}-12-31", columns=["act_symbol"])
            vc = c["act_symbol"].value_counts().rename("filas").rename_axis("act_symbol").reset_index()
            vc["anio"] = y
            parts.append(vc)
        return pd.concat(parts, ignore_index=True)
    return _cached("symbol_counts", build)


def sample_symbols(n: int = N_SYMBOLS) -> list[str]:
    syms = sorted(symbol_counts()["act_symbol"].unique())
    rng = np.random.default_rng(SEED)
    return sorted(rng.choice(syms, size=n, replace=False).tolist())


def rates() -> pd.DataFrame:
    f = data.load_raw_external("fred").sort_values("date")
    f["date"] = f["date"].astype("datetime64[ms]")
    f = f.ffill()
    # tasa continua a 3 meses, para T de 2 semanas a 2 meses alcanza
    f["r"] = np.log1p(f["dgs3mo"] / 100)
    return f


def third_friday(ts: pd.Series) -> pd.Series:
    first = ts.dt.to_period("M").dt.to_timestamp()
    offset = (4 - first.dt.weekday) % 7
    return first + pd.to_timedelta(offset + 14, unit="D")


def exp_type(exp: pd.Series) -> pd.Series:
    # mensual si vence el tercer viernes o el jueves anterior cuando el viernes es feriado
    tf = third_friday(exp)
    monthly = (exp == tf) | (exp == tf - pd.Timedelta(days=1))
    return pd.Series(np.where(monthly, "mensual", "semanal"), index=exp.index)


def parity_spot(df: pd.DataFrame) -> pd.DataFrame:
    # S = C - P + K exp(-rT) en los 3 strikes con C y P mas parecidos, mediana por vencimiento y despues por fecha
    # ignora dividendos, sesga un poco hacia abajo en acciones que pagan
    keys = ["date", "act_symbol", "expiration", "strike"]
    ok = df[(df["bid"] > 0) & (df["ask"] >= df["bid"])]
    c = ok[ok["call_put"] == "Call"][keys + ["mid", "T", "r"]]
    p = ok[ok["call_put"] == "Put"][keys + ["mid"]]
    m = c.merge(p, on=keys, suffixes=("_c", "_p"))
    m["gap"] = (m["mid_c"] - m["mid_p"]).abs()
    m["s"] = m["mid_c"] - m["mid_p"] + m["strike"] * np.exp(-m["r"] * m["T"])
    m = m.sort_values(["date", "act_symbol", "expiration", "gap"])
    m = m[m.groupby(["date", "act_symbol", "expiration"]).cumcount() < 3]
    s = m.groupby(["date", "act_symbol", "expiration"])["s"].median()
    return s.groupby(level=[0, 1]).median().rename("spot").reset_index()


def load_sample() -> pd.DataFrame:
    # cadena de la muestra de acciones con columnas derivadas
    def build():
        syms = sample_symbols()
        parts = [data.load_chain(symbols=syms, start=f"{y}-01-01", end=f"{y}-12-31") for y in YEARS]
        df = pd.concat(parts, ignore_index=True)
        df["mid"] = (df["bid"] + df["ask"]) / 2
        df["spread"] = df["ask"] - df["bid"]
        df["spread_rel"] = df["spread"] / df["mid"].where(df["mid"] > 0)
        df["dte"] = (df["expiration"] - df["date"]).dt.days
        df["T"] = df["dte"] / 365.0
        r = rates()[["date", "r", "vixcls", "vxvcls"]]
        df = df.sort_values("date")
        df = pd.merge_asof(df, r, on="date", direction="backward")
        spot = parity_spot(df)
        df = df.merge(spot, on=["date", "act_symbol"], how="left")
        df["log_mk"] = np.log(df["strike"] / df["spot"])
        df["exp_type"] = exp_type(df["expiration"])
        for col in ["mid", "spread", "spread_rel", "vol", "T", "r", "spot", "log_mk", *GREEKS]:
            df[col] = df[col].astype("float32")
        return df
    df = _cached("sample_chain", build)
    for col in ["act_symbol", "call_put", "exp_type"]:
        df[col] = df[col].astype("category")
    return df


def unadjusted_close(symbols=None) -> pd.DataFrame:
    # Yahoo viene ajustado por splits posteriores, se deshace multiplicando por los splits que vienen despues
    px = data.load_raw_external("prices")
    if symbols is not None:
        px = px[px["act_symbol"].isin(symbols)]
    px = px.sort_values(["act_symbol", "date"]).copy()
    ratio = px["stock_splits"].where(px["stock_splits"] > 0, 1.0).fillna(1.0)
    # producto de los splits estrictamente posteriores a cada fecha
    logr = np.log(ratio)
    after = logr.groupby(px["act_symbol"]).transform(lambda s: s[::-1].cumsum()[::-1]) - logr
    px["close_raw"] = px["close"] * np.exp(after)
    px["date"] = px["date"].astype("datetime64[ms]")
    return px


# tests de series de tiempo, statsmodels no esta instalado

def acf(x, nlags: int) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)] - np.nanmean(x)
    d = np.sum(x * x)
    return np.array([1.0] + [np.sum(x[k:] * x[:-k]) / d for k in range(1, nlags + 1)])


def ljung_box(x, lags: int = 10) -> tuple[float, float]:
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    n = len(x)
    rho = acf(x, lags)[1:]
    q = n * (n + 2) * np.sum(rho ** 2 / (n - np.arange(1, lags + 1)))
    return float(q), float(st.chi2.sf(q, lags))


def adf(x, lags: int | None = None) -> dict:
    # Dickey Fuller aumentado con constante, p valor aproximado de MacKinnon (1994)
    y = np.asarray(x, dtype=float)
    y = y[np.isfinite(y)]
    n = len(y)
    if lags is None:
        lags = int(np.floor(12 * (n / 100) ** 0.25))
    dy = np.diff(y)
    rows = len(dy) - lags
    X = [np.ones(rows), y[lags:-1]]
    for k in range(1, lags + 1):
        X.append(dy[lags - k:len(dy) - k])
    X = np.column_stack(X)
    Y = dy[lags:]
    beta, *_ = np.linalg.lstsq(X, Y, rcond=None)
    resid = Y - X @ beta
    s2 = resid @ resid / (rows - X.shape[1])
    se = np.sqrt(s2 * np.linalg.inv(X.T @ X)[1, 1])
    tau = beta[1] / se
    small = np.array([2.1659, 1.4412, 0.038269])
    large = np.array([1.7339, 0.93202, -0.12745, -0.010368]) * np.array([1, 1e-1, 1e-1, 1e-2])
    if tau > 2.74:
        p = 1.0
    elif tau < -18.83:
        p = 0.0
    else:
        coef = small if tau <= -1.61 else large
        p = float(st.norm.cdf(np.polyval(coef[::-1], tau)))
    return {"stat": float(tau), "p": p, "lags": lags, "n": n, "crit_5": -2.86}


def kpss(x, lags: int | None = None) -> dict:
    # KPSS de estacionariedad en nivel, p interpolado en la tabla (acotado a 0.01 y 0.10)
    y = np.asarray(x, dtype=float)
    y = y[np.isfinite(y)]
    n = len(y)
    e = y - y.mean()
    if lags is None:
        lags = int(np.ceil(12 * (n / 100) ** 0.25))
    s = np.cumsum(e)
    lrv = e @ e / n
    for k in range(1, lags + 1):
        lrv += 2 * (1 - k / (lags + 1)) * (e[k:] @ e[:-k]) / n
    stat = float(s @ s / (n ** 2 * lrv))
    crit = np.array([0.347, 0.463, 0.574, 0.739])
    pv = np.array([0.10, 0.05, 0.025, 0.01])
    p = float(np.interp(stat, crit, pv))
    return {"stat": stat, "p": p, "lags": lags, "n": n, "crit_5": 0.463}


def variance_ratio(r, q: int) -> dict:
    # Lo y MacKinlay con z robusta a heterocedasticidad
    r = np.asarray(r, dtype=float)
    r = r[np.isfinite(r)]
    n = len(r)
    mu = r.mean()
    e = r - mu
    var1 = e @ e / (n - 1)
    rq = np.convolve(r, np.ones(q), mode="valid") - q * mu
    m = q * (n - q + 1) * (1 - q / n)
    varq = rq @ rq / m
    vr = varq / var1
    theta = 0.0
    e2 = e ** 2
    denom = (e2.sum()) ** 2
    for j in range(1, q):
        delta = n * np.sum(e2[j:] * e2[:-j]) / denom
        # theta queda en escala de n, z lleva raiz de n
        theta += (2 * (q - j) / q) ** 2 * delta
    z = np.sqrt(n) * (vr - 1) / np.sqrt(theta) if theta > 0 else np.nan
    return {"vr": float(vr), "z": float(z), "p": float(2 * st.norm.sf(abs(z))), "n": n}


def runs_test(x) -> dict:
    # Wald Wolfowitz sobre el signo, descarta ceros
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x) & (x != 0)]
    s = x > 0
    n1, n2 = s.sum(), (~s).sum()
    n = n1 + n2
    runs = 1 + np.sum(s[1:] != s[:-1])
    mu = 2 * n1 * n2 / n + 1
    var = 2 * n1 * n2 * (2 * n1 * n2 - n) / (n ** 2 * (n - 1))
    z = (runs - mu) / np.sqrt(var)
    return {"runs": int(runs), "esperadas": float(mu), "z": float(z), "p": float(2 * st.norm.sf(abs(z))), "n": int(n)}


def half_life(x) -> dict:
    # AR(1) sobre el nivel, vida media en observaciones
    y = np.asarray(x, dtype=float)
    y = y[np.isfinite(y)]
    if len(y) < 30:
        return {"phi": np.nan, "half_life": np.nan}
    a, b = y[:-1], y[1:]
    phi = np.cov(a, b)[0, 1] / np.var(a, ddof=1)
    hl = -np.log(2) / np.log(phi) if 0 < phi < 1 else np.nan
    return {"phi": float(phi), "half_life": float(hl)}


def vif(X: pd.DataFrame) -> pd.Series:
    # diagonal de la inversa de la matriz de correlacion
    c = np.corrcoef(X.to_numpy(dtype=float), rowvar=False)
    inv = np.linalg.pinv(c)
    return pd.Series(np.diag(inv), index=X.columns, name="vif")


def ols_r2(X: np.ndarray, y: np.ndarray) -> float:
    X = np.column_stack([np.ones(len(y)), X])
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    res = y - X @ beta
    return float(1 - res @ res / np.sum((y - y.mean()) ** 2))


def ols_fit(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    X = np.column_stack([np.ones(len(y)), X])
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    return beta


def ols_predict(beta: np.ndarray, X: np.ndarray) -> np.ndarray:
    return np.column_stack([np.ones(len(X)), X]) @ beta


def r2(y, yhat) -> float:
    y, yhat = np.asarray(y, float), np.asarray(yhat, float)
    return float(1 - np.sum((y - yhat) ** 2) / np.sum((y - y.mean()) ** 2))


def fmt(x, nd: int = 3) -> str:
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return "s/d"
    return f"{x:,.{nd}f}".replace(",", " ")


def md_table(df: pd.DataFrame, nd: int = 3, index: bool = True) -> str:
    d = df.copy()
    if index:
        d = d.reset_index()
    cols = [str(c) for c in d.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, row in d.iterrows():
        cells = []
        for v in row:
            if isinstance(v, (float, np.floating)):
                cells.append(fmt(float(v), nd))
            else:
                cells.append(str(v))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def save_table(df: pd.DataFrame, name: str, index: bool = True) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(FIG_DIR / f"{name}.csv", index=index)
