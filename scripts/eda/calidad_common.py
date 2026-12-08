# Helpers compartidos por los scripts de calidad de datos del EDA
# Muestra reproducible de acciones, precio de la accion por paridad put-call, tests de MCAR y rachas

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats as sps  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from opciones import data, paths  # noqa: E402

FIG = paths.FIGURES / "eda" / "calidad"
FIG.mkdir(parents=True, exist_ok=True)
# cache de intermedios fuera del repo, se recalcula si no existe
CACHE = Path(tempfile.gettempdir()) / "opciones_eda_calidad_cache"
CACHE.mkdir(parents=True, exist_ok=True)

SEED = 42
N_SAMPLE_SYMBOLS = 200
YEARS = list(range(2019, 2027))
KEY = ["date", "act_symbol", "expiration", "strike", "call_put"]
VOL_NUM = ["hv_current", "hv_week_ago", "hv_month_ago", "hv_year_high", "hv_year_low",
           "iv_current", "iv_week_ago", "iv_month_ago", "iv_year_high", "iv_year_low"]
DTE_BINS = [0, 7, 14, 21, 30, 45, 60, 1000]
DTE_LABELS = ["0-7", "8-14", "15-21", "22-30", "31-45", "46-60", "60+"]
MNY_BINS = [-np.inf, -0.30, -0.15, -0.07, -0.02, 0.02, 0.07, 0.15, 0.30, np.inf]
MNY_LABELS = ["<-30%", "-30/-15", "-15/-7", "-7/-2", "ATM", "2/7", "7/15", "15/30", ">30%"]

plt.rcParams.update({"figure.dpi": 110, "savefig.dpi": 130, "font.size": 10, "axes.grid": True,
                     "grid.alpha": 0.3, "axes.spines.top": False, "axes.spines.right": False})


def savefig(fig, name: str) -> str:
    out = FIG / f"{name}.png"
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return f"../figures/eda/calidad/{name}.png"


def chain_symbols() -> list[str]:
    f = CACHE / "chain_symbols.parquet"
    if f.exists():
        return pd.read_parquet(f)["act_symbol"].tolist()
    syms = set()
    for y in YEARS:
        df = data.load_chain(start=f"{y}-01-01", end=f"{y}-12-31", columns=["act_symbol"])
        syms |= set(df["act_symbol"].unique())
    out = pd.DataFrame({"act_symbol": sorted(syms)})
    out.to_parquet(f, index=False)
    return out["act_symbol"].tolist()


def sample_symbols(n: int = N_SAMPLE_SYMBOLS, seed: int = SEED) -> list[str]:
    syms = np.array(chain_symbols())
    rng = np.random.default_rng(seed)
    return sorted(rng.choice(syms, size=n, replace=False).tolist())


def rates() -> pd.DataFrame:
    # tasa continua a 3 meses, solo valores pasados por merge_asof hacia atras
    fr = data.load_raw_external("fred")[["date", "dgs3mo"]].dropna().sort_values("date")
    fr["r"] = np.log1p(fr["dgs3mo"] / 100)
    fr["date"] = fr["date"].astype("datetime64[ms]")
    return fr[["date", "r"]]


def parity_spot(df: pd.DataFrame) -> pd.DataFrame:
    # precio de la accion por paridad put-call S = C - P + K exp(-rT), sin dividendos
    # se usan los 3 strikes con menor |C - P| y bid positivo en ambos lados, mediana entre vencimientos
    ok = df[df["bid"] > 0]
    mid = (ok["bid"] + ok["ask"]) / 2
    ok = ok.assign(mid=mid)
    k = ["date", "act_symbol", "expiration", "strike"]
    c = ok[ok["call_put"] == "Call"][k + ["mid", "r", "T"]]
    p = ok[ok["call_put"] == "Put"][k + ["mid"]]
    m = c.merge(p, on=k, suffixes=("_c", "_p"))
    m["gap"] = (m["mid_c"] - m["mid_p"]).abs()
    m["s"] = m["mid_c"] - m["mid_p"] + m["strike"] * np.exp(-m["r"] * m["T"])
    m = m.sort_values("gap").groupby(["date", "act_symbol", "expiration"]).head(3)
    s = m.groupby(["date", "act_symbol", "expiration"])["s"].median()
    return s.groupby(["date", "act_symbol"]).median().rename("spot").reset_index()


def yahoo_raw_close(symbols=None) -> pd.DataFrame:
    # close de Yahoo desajustado por splits posteriores para comparar con strikes sin ajustar
    p = data.load_raw_external("prices")[["date", "act_symbol", "close", "stock_splits"]]
    if symbols is not None:
        p = p[p["act_symbol"].isin(symbols)]
    p = p.sort_values(["act_symbol", "date"]).copy()
    sp = p["stock_splits"].where(p["stock_splits"] > 0, 1.0)
    # factor = producto de splits con fecha estrictamente posterior
    logf = np.log(sp)
    after = logf.groupby(p["act_symbol"]).transform(lambda s: s[::-1].cumsum()[::-1]) - logf
    p["close_raw"] = p["close"] * np.exp(after)
    p["date"] = p["date"].astype("datetime64[ms]")
    return p[["date", "act_symbol", "close_raw"]]


def load_sample_chain(symbols=None) -> pd.DataFrame:
    # cadena de la muestra de acciones con spot por paridad, moneyness, plazo y flags, cacheada
    f = CACHE / "sample_chain.parquet"
    if symbols is None and f.exists():
        return pd.read_parquet(f)
    syms = symbols or sample_symbols()
    parts = []
    r = rates()
    for y in YEARS:
        df = data.load_chain(symbols=syms, start=f"{y}-01-01", end=f"{y}-12-31")
        df = df.sort_values("date")
        df = pd.merge_asof(df, r, on="date", direction="backward")
        df["T"] = (df["expiration"] - df["date"]).dt.days / 365.0
        sp = parity_spot(df)
        df = df.merge(sp, on=["date", "act_symbol"], how="left")
        parts.append(df)
        print("muestra", y, len(df), flush=True)
    df = pd.concat(parts, ignore_index=True)
    df["act_symbol"] = df["act_symbol"].astype("category")
    df["call_put"] = df["call_put"].astype("category")
    df["dte"] = (df["expiration"] - df["date"]).dt.days
    df["mny"] = np.log(df["strike"] / df["spot"])
    # moneyness con signo de la opcion, positivo = fuera del dinero
    df["otm"] = np.where(df["call_put"] == "Call", df["mny"], -df["mny"])
    df["mid"] = (df["bid"] + df["ask"]) / 2
    df["iv_na"] = df["vol"] < 0
    df["bid0"] = df["bid"] <= 0
    df["dte_bin"] = pd.cut(df["dte"], DTE_BINS, labels=DTE_LABELS, include_lowest=True)
    df["otm_bin"] = pd.cut(df["otm"], MNY_BINS, labels=MNY_LABELS)
    df["year"] = df["date"].dt.year
    if symbols is None:
        df.to_parquet(f, index=False)
    return df


# tests

def runs_test(x) -> dict:
    # Wald-Wolfowitz sobre una secuencia binaria, ratio < 1 indica rachas (agrupamiento)
    x = np.asarray(x, dtype=bool)
    n1, n0 = int(x.sum()), int((~x).sum())
    n = n1 + n0
    if n1 == 0 or n0 == 0:
        return {"n": n, "n1": n1, "runs": 1, "expected": np.nan, "z": np.nan, "p": np.nan, "ratio": np.nan}
    runs = 1 + int(np.sum(x[1:] != x[:-1]))
    mu = 2 * n1 * n0 / n + 1
    var = 2 * n1 * n0 * (2 * n1 * n0 - n) / (n ** 2 * (n - 1))
    z = (runs - mu) / np.sqrt(var) if var > 0 else np.nan
    p = float(2 * sps.norm.sf(abs(z))) if np.isfinite(z) else np.nan
    return {"n": n, "n1": n1, "runs": runs, "expected": float(mu), "z": float(z), "p": p,
            "ratio": float(runs / mu)}


def _em_mvn(X: np.ndarray, max_iter: int = 200, tol: float = 1e-6):
    # EM para media y covarianza de una normal multivariada con faltantes
    n, p = X.shape
    obs = ~np.isnan(X)
    mu = np.nanmean(X, axis=0)
    S = np.diag(np.nanvar(X, axis=0))
    for _ in range(max_iter):
        Xh = np.where(obs, X, 0.0)
        C = np.zeros((p, p))
        for pat in np.unique(obs, axis=0):
            rows = np.all(obs == pat, axis=1)
            o, m = pat, ~pat
            if m.sum() == 0:
                continue
            if o.sum() == 0:
                Xh[np.ix_(rows, m)] = mu[m]
                C[np.ix_(m, m)] += rows.sum() * S[np.ix_(m, m)]
                continue
            Soo_inv = np.linalg.pinv(S[np.ix_(o, o)])
            B = S[np.ix_(m, o)] @ Soo_inv
            Xh[np.ix_(rows, m)] = mu[m] + (X[np.ix_(rows, o)] - mu[o]) @ B.T
            C[np.ix_(m, m)] += rows.sum() * (S[np.ix_(m, m)] - B @ S[np.ix_(o, m)])
        mu_new = Xh.mean(axis=0)
        D = Xh - mu_new
        S_new = (D.T @ D + C) / n
        done = np.max(np.abs(mu_new - mu)) < tol and np.max(np.abs(S_new - S)) < tol
        mu, S = mu_new, S_new
        if done:
            break
    return mu, S


def little_mcar(X: np.ndarray) -> dict:
    # test de Little, d2 suma sobre patrones de faltantes, chi2 con sum(p_j) - p grados
    X = np.asarray(X, dtype=float)
    X = np.where(np.isfinite(X), X, np.nan)
    X = (X - np.nanmean(X, axis=0)) / np.nanstd(X, axis=0)
    n, p = X.shape
    mu, S = _em_mvn(X)
    obs = ~np.isnan(X)
    d2, df, n_pat = 0.0, 0, 0
    for pat in np.unique(obs, axis=0):
        rows = np.all(obs == pat, axis=1)
        if pat.sum() == 0:
            continue
        n_pat += 1
        xbar = X[np.ix_(rows, pat)].mean(axis=0)
        diff = xbar - mu[pat]
        d2 += rows.sum() * float(diff @ np.linalg.pinv(S[np.ix_(pat, pat)]) @ diff)
        df += int(pat.sum())
    df -= p
    pval = float(sps.chi2.sf(d2, df)) if df > 0 else np.nan
    # tamano de efecto, d2 por grado de libertad y por fila (con n grande todo rechaza)
    return {"test": "little_mcar", "d2": d2, "df": df, "p_value": pval, "n": n, "patrones": n_pat,
            "d2_por_df": d2 / df if df > 0 else np.nan, "d2_por_df_por_1000_filas": 1000 * d2 / df / n
            if df > 0 else np.nan}


def logit_effects(X: pd.DataFrame, y, names=None, max_rows: int = 200_000, seed: int = SEED) -> dict:
    # logistica del indicador de faltante, odds ratio por desvio con IC de Wald y AUC fuera de muestra
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import train_test_split

    X = X.copy()
    y = np.asarray(y, dtype=int)
    ok = np.isfinite(X.to_numpy(dtype=float)).all(axis=1)
    X, y = X[ok], y[ok]
    if len(y) > max_rows:
        idx = np.random.default_rng(seed).choice(len(y), max_rows, replace=False)
        X, y = X.iloc[idx], y[idx]
    Z = ((X - X.mean()) / X.std().replace(0, 1)).to_numpy(dtype=float)
    Ztr, Zte, ytr, yte = train_test_split(Z, y, test_size=0.3, random_state=seed, stratify=y)
    m = LogisticRegression(C=1e6, max_iter=2000).fit(Ztr, ytr)
    auc = float(roc_auc_score(yte, m.predict_proba(Zte)[:, 1]))
    full = LogisticRegression(C=1e6, max_iter=2000).fit(Z, y)
    pr = full.predict_proba(Z)[:, 1]
    A = np.column_stack([np.ones(len(Z)), Z])
    H = A.T @ (A * (pr * (1 - pr))[:, None])
    se = np.sqrt(np.diag(np.linalg.pinv(H)))[1:]
    coef = full.coef_[0]
    rows = {}
    for i, c in enumerate(names or X.columns):
        rows[c] = {"or_por_sd": float(np.exp(coef[i])), "ic_low": float(np.exp(coef[i] - 1.96 * se[i])),
                   "ic_high": float(np.exp(coef[i] + 1.96 * se[i])), "z": float(coef[i] / se[i])}
    return {"n": int(len(y)), "tasa": float(y.mean()), "auc_test": auc, "coef": rows}


def wilson(k, n, z: float = 1.96):
    k, n = np.asarray(k, float), np.asarray(n, float)
    p = np.where(n > 0, k / np.maximum(n, 1), np.nan)
    den = 1 + z ** 2 / n
    c = (p + z ** 2 / (2 * n)) / den
    h = z * np.sqrt(p * (1 - p) / n + z ** 2 / (4 * n ** 2)) / den
    return c - h, c + h


def fmt_pct(x, d: int = 1) -> str:
    return f"{100 * x:.{d}f}%"
