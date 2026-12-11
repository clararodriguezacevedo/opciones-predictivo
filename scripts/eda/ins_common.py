# Helpers del EDA de insights (fase 3), reusa senal_common y deja su cache en el temporal del sistema
# Todo lo que sirve para elegir features mira solo vencimientos hasta CORTE, el test empieza 2025-07-01

import tempfile
from pathlib import Path

import senal_common as sc
from senal_common import np, pd, plt  # noqa: F401

from opciones import paths

SEED = 42
CORTE = pd.Timestamp("2025-06-30")
FIG_DIR = paths.FIGURES / "eda" / "insights"
CACHE = Path(tempfile.gettempdir()) / "opciones_eda_insights"
COLORS = sc.COLORS


def savefig(fig, name: str) -> str:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(FIG_DIR / f"{name}.png")
    plt.close(fig)
    return f"../figures/eda/insights/{name}.png"


def save_table(df: pd.DataFrame, name: str) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(FIG_DIR / f"{name}.csv", index=False, float_format="%.6g")


def cache_path(name: str) -> Path:
    CACHE.mkdir(parents=True, exist_ok=True)
    return CACHE / f"{name}.parquet"


def load_cache(name: str) -> pd.DataFrame:
    f = cache_path(name)
    if not f.exists():
        raise FileNotFoundError(f"falta {f}, correr antes scripts/eda/ins_base.py")
    return pd.read_parquet(f)


def universo(df: pd.DataFrame) -> np.ndarray:
    # universo decidido sobre filas derivadas con sc.derive
    return np.asarray(df["limpio"] & df["dte"].between(7, 60) & (df["otm"].abs() <= 0.30) & (df["mid"] >= 0.10), bool)


def muestra(hasta_corte: bool = True, solo_universo: bool = True) -> pd.DataFrame:
    # muestra de 4% de senal_base (semilla 42 por mes), con derivadas
    df = sc.load_cache("muestra")
    df["date"] = df["date"].astype("datetime64[ns]")
    df["expiration"] = df["expiration"].astype("datetime64[ns]")
    S = df["spot"].to_numpy(float)
    is_call = (df["call_put"] == "Call").to_numpy()
    df["es_call"] = is_call
    df["otm"] = np.where(is_call, 1.0, -1.0) * df["log_moneyness"].to_numpy(float)
    df["y"] = df["pago_desc"].to_numpy(float) / S
    for k in sc.RIVALS:
        df[f"p_{k}"] = df[k].to_numpy(float) / S
    df["p_bid"] = df["bid"].to_numpy(float) / S
    df["p_ask"] = df["ask"].to_numpy(float) / S
    df["spread_rel"] = (df["ask"] - df["bid"]) / df["mid"].where(df["mid"] > 0)
    df["mny_bin"] = pd.cut(df["otm"], sc.MNY_EDGES, labels=sc.MNY_LABELS)
    df["anio"] = df["date"].dt.year.astype("int16")
    m = np.ones(len(df), bool)
    if hasta_corte:
        m &= (df["expiration"] <= CORTE).to_numpy()
    if solo_universo:
        m &= universo(df)
    return df[m].reset_index(drop=True)


def ratio_ci(df: pd.DataFrame, num: str, den: str, block: str = "expiration", n_boot: int = 1000):
    # sum(num)/sum(den) con IC por bloques
    g = df.groupby(block, observed=True)[[num, den]].sum()
    return sc.block_boot_ratio(g[num].to_numpy(), g[den].to_numpy(), n_boot=n_boot)


def spearman_block(x, y, block, n_boot: int = 300, seed: int = SEED):
    # Spearman con IC por bootstrap de bloques sobre sumas de rangos centrados
    x = pd.Series(np.asarray(x, float))
    y = pd.Series(np.asarray(y, float))
    ok = (x.notna() & y.notna()).to_numpy()
    rx = x[ok].rank().to_numpy(copy=True)
    ry = y[ok].rank().to_numpy(copy=True)
    rx -= rx.mean()
    ry -= ry.mean()
    b = pd.Series(np.asarray(block)[ok])
    s = pd.DataFrame({"xy": rx * ry, "xx": rx * rx, "yy": ry * ry}).groupby(b.to_numpy()).sum()
    fn = lambda t: t["xy"] / np.sqrt(t["xx"] * t["yy"])  # noqa: E731
    p, lo, hi = sc.boot_stat(s, fn, n_boot=n_boot, seed=seed)
    return p, lo, hi, int(ok.sum())


def por_anio_signo(df: pd.DataFrame, x: str, y: str) -> tuple[int, int]:
    # cuantos anios tienen el mismo signo que el Spearman global
    from scipy.stats import spearmanr
    vals = []
    for _, g in df.groupby("anio"):
        g = g[[x, y]].dropna()
        if len(g) > 500:
            vals.append(spearmanr(g[x], g[y]).statistic)
    tot = spearmanr(df[x], df[y], nan_policy="omit").statistic
    return int(np.sum(np.sign(vals) == np.sign(tot))), len(vals)


fmt_ci = sc.fmt_ci
md_table = sc.md_table
