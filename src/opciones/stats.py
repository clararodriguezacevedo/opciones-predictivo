# Tests estadisticos para documentar decisiones y comparar runs
# La prioridad es la sensibilidad a cambios chicos, por eso casi todo es pareado
# (misma cuenca evaluada con dos modelos) y con intervalos por bootstrap

from __future__ import annotations

import warnings
from dataclasses import asdict, dataclass, field
from itertools import product

import numpy as np
import pandas as pd
from scipy import stats

DEFAULT_SEED = 42


@dataclass
class Estimate:
    # estimacion puntual con su intervalo de confianza
    point: float
    low: float
    high: float

    def to_dict(self) -> dict:
        return asdict(self)

    def excludes_zero(self) -> bool:
        return bool(self.low > 0 or self.high < 0)


@dataclass
class StatResult:
    test: str
    statistic: float
    p_value: float
    n: int
    effect: float | None = None
    effect_name: str | None = None
    ci_low: float | None = None
    ci_high: float | None = None
    extra: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)

    def significant(self, alpha: float = 0.05) -> bool:
        return bool(self.p_value < alpha)


def _clean(x) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    return x[np.isfinite(x)]


def _clean_pairs(a, b) -> tuple[np.ndarray, np.ndarray]:
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    if a.shape != b.shape:
        raise ValueError("a y b tienen que tener la misma forma para un test pareado")
    ok = np.isfinite(a) & np.isfinite(b)
    return a[ok], b[ok]


# intervalos de confianza

def bootstrap_ci(x, statistic=np.median, n_boot: int = 10_000, alpha: float = 0.05,
                 seed: int = DEFAULT_SEED, method: str = "BCa") -> Estimate:
    x = _clean(x)
    point = float(statistic(x))
    if len(x) < 3 or np.allclose(x, x[0]):
        return Estimate(point, point, point)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = stats.bootstrap((x,), lambda s, axis: statistic(s, axis=axis), n_resamples=n_boot,
                              confidence_level=1 - alpha, method=method,
                              rng=np.random.default_rng(seed), vectorized=True)
    lo, hi = float(res.confidence_interval.low), float(res.confidence_interval.high)
    if method == "BCa" and not (np.isfinite(lo) and np.isfinite(hi)):
        # BCa falla con distribuciones degeneradas, ahi cae a percentiles
        return bootstrap_ci(x, statistic, n_boot, alpha, seed, method="percentile")
    return Estimate(point, lo, hi)


def bootstrap_ci_diff_unpaired(x, y, statistic=np.median, n_boot: int = 10_000,
                               alpha: float = 0.05, seed: int = DEFAULT_SEED) -> Estimate:
    x, y = _clean(x), _clean(y)
    rng = np.random.default_rng(seed)
    bx = rng.choice(x, size=(n_boot, len(x)), replace=True)
    by = rng.choice(y, size=(n_boot, len(y)), replace=True)
    diffs = statistic(by, axis=1) - statistic(bx, axis=1)
    point = float(statistic(y) - statistic(x))
    return Estimate(point, float(np.quantile(diffs, alpha / 2)), float(np.quantile(diffs, 1 - alpha / 2)))


# comparaciones pareadas, la herramienta principal para comparar runs cuenca por cuenca
# convencion d = b - a, con a la referencia y b el candidato

def sign_flip_test(d, n_perm: int = 100_000, seed: int = DEFAULT_SEED,
                   statistic: str = "mean") -> StatResult:
    d = _clean(d)
    n = len(d)
    stat_fn = np.mean if statistic == "mean" else np.median
    observed = float(stat_fn(d))
    if n == 0:
        return StatResult("sign_flip", np.nan, 1.0, 0)
    if n <= 16:
        signs = np.array(list(product([-1.0, 1.0], repeat=n)))
        null = stat_fn(signs * d, axis=1)
        p = float(np.mean(np.abs(null) >= abs(observed) - 1e-12))
        return StatResult("sign_flip_exact", observed, p, n, extra={"statistic": statistic})
    rng = np.random.default_rng(seed)
    # en bloques para no armar una matriz n_perm x n entera en memoria
    chunk = max(1, 2_000_000 // n)
    hits, done = 0, 0
    while done < n_perm:
        m = min(chunk, n_perm - done)
        signs = rng.choice([-1.0, 1.0], size=(m, n))
        null = stat_fn(signs * d, axis=1)
        hits += int(np.sum(np.abs(null) >= abs(observed) - 1e-12))
        done += m
    p = (hits + 1) / (n_perm + 1)
    return StatResult("sign_flip_mc", observed, float(p), n,
                      extra={"statistic": statistic, "n_perm": n_perm})


@dataclass
class PairedComparison:
    # resultado de comparar candidato b contra referencia a sobre las mismas unidades
    # todas las diferencias son b - a
    n: int
    mean_a: float
    mean_b: float
    median_a: float
    median_b: float
    wins_b: int
    losses_b: int
    ties: int
    mean_diff: Estimate
    median_diff: Estimate
    paired_t: StatResult
    wilcoxon: StatResult
    sign_test: StatResult
    sign_flip: StatResult
    # minima diferencia media detectable con potencia 0.8 dado el ruido observado
    mde: float

    def to_dict(self) -> dict:
        return asdict(self)


def paired_compare(a, b, n_boot: int = 10_000, n_perm: int = 100_000,
                   seed: int = DEFAULT_SEED, alpha: float = 0.05) -> PairedComparison:
    a, b = _clean_pairs(a, b)
    d = b - a
    n = len(d)
    wins, losses = int(np.sum(d > 0)), int(np.sum(d < 0))

    sd = float(np.std(d, ddof=1)) if n > 1 else np.nan
    mean_diff = bootstrap_ci(d, np.mean, n_boot, alpha, seed)
    dz = mean_diff.point / sd if np.isfinite(sd) and sd > 0 else np.nan
    t = stats.ttest_rel(b, a) if n > 1 else None
    paired_t = StatResult("paired_t", float(t.statistic) if t else np.nan, float(t.pvalue) if t else 1.0, n,
                          effect=dz, effect_name="cohen_dz")

    if np.any(d != 0):
        w = stats.wilcoxon(d, zero_method="zsplit")
        r = stats.rankdata(np.abs(d))
        rank_biserial = float((np.sum(r[d > 0]) - np.sum(r[d < 0])) / np.sum(r))
        wilcoxon = StatResult("wilcoxon_signed_rank", float(w.statistic), float(w.pvalue), n,
                              effect=rank_biserial, effect_name="rank_biserial")
    else:
        wilcoxon = StatResult("wilcoxon_signed_rank", 0.0, 1.0, n, effect=0.0, effect_name="rank_biserial")

    decided = wins + losses
    sign_p = float(stats.binomtest(wins, decided, 0.5).pvalue) if decided else 1.0
    sign_test = StatResult("sign_test", float(wins), sign_p, decided,
                           effect=wins / decided if decided else np.nan, effect_name="prop_wins_b")

    return PairedComparison(
        n=n, mean_a=float(np.mean(a)), mean_b=float(np.mean(b)),
        median_a=float(np.median(a)), median_b=float(np.median(b)),
        wins_b=wins, losses_b=losses, ties=n - decided,
        mean_diff=mean_diff, median_diff=bootstrap_ci(d, np.median, n_boot, alpha, seed),
        paired_t=paired_t, wilcoxon=wilcoxon, sign_test=sign_test,
        sign_flip=sign_flip_test(d, n_perm=n_perm, seed=seed),
        mde=mde_paired(sd, n, alpha=alpha),
    )


def tost_paired(a, b, margin: float, alpha: float = 0.05) -> StatResult:
    # equivalencia, para afirmar que dos runs NO difieren en mas de margin
    a, b = _clean_pairs(a, b)
    d = b - a
    n = len(d)
    se = np.std(d, ddof=1) / np.sqrt(n)
    t_low = (np.mean(d) + margin) / se
    t_high = (np.mean(d) - margin) / se
    p_low = 1 - stats.t.cdf(t_low, n - 1)
    p_high = stats.t.cdf(t_high, n - 1)
    p = float(max(p_low, p_high))
    tcrit = stats.t.ppf(1 - alpha, n - 1)
    return StatResult("tost_paired", float(np.mean(d)), p, n,
                      ci_low=float(np.mean(d) - tcrit * se), ci_high=float(np.mean(d) + tcrit * se),
                      extra={"margin": margin, "equivalent": p < alpha})


def mde_paired(sd_diff: float, n: int, alpha: float = 0.05, power: float = 0.8) -> float:
    # minima diferencia media detectable con un test pareado bilateral
    if n < 2 or not np.isfinite(sd_diff):
        return np.nan
    z = stats.norm.ppf(1 - alpha / 2) + stats.norm.ppf(power)
    return float(z * sd_diff / np.sqrt(n))


# dos muestras independientes, por ejemplo comparar distribuciones entre splits

def cliffs_delta(x, y) -> float:
    x, y = _clean(x), _clean(y)
    u = stats.mannwhitneyu(y, x, alternative="two-sided").statistic
    return float(2 * u / (len(x) * len(y)) - 1)


@dataclass
class TwoSampleComparison:
    # muestras independientes, todas las diferencias son y - x
    n_x: int
    n_y: int
    mann_whitney: StatResult
    ks: StatResult
    anderson_darling: StatResult
    welch_t: StatResult
    median_diff: Estimate

    def to_dict(self) -> dict:
        return asdict(self)


def two_sample_compare(x, y, n_boot: int = 10_000, seed: int = DEFAULT_SEED) -> TwoSampleComparison:
    x, y = _clean(x), _clean(y)
    n = len(x) + len(y)
    mw = stats.mannwhitneyu(y, x, alternative="two-sided")
    ks = stats.ks_2samp(x, y)
    ad = stats.anderson_ksamp([x, y], variant="midrank",
                              method=stats.PermutationMethod(n_resamples=999, rng=np.random.default_rng(seed)))
    welch = stats.ttest_ind(y, x, equal_var=False)
    return TwoSampleComparison(
        n_x=len(x), n_y=len(y),
        mann_whitney=StatResult("mann_whitney", float(mw.statistic), float(mw.pvalue), n,
                                effect=cliffs_delta(x, y), effect_name="cliffs_delta"),
        ks=StatResult("ks_2samp", float(ks.statistic), float(ks.pvalue), n),
        anderson_darling=StatResult("anderson_ksamp", float(ad.statistic), float(ad.pvalue), n),
        welch_t=StatResult("welch_t", float(welch.statistic), float(welch.pvalue), n),
        median_diff=bootstrap_ci_diff_unpaired(x, y, np.median, n_boot, seed=seed),
    )


# asociacion entre variables

def spearman_ci(x, y, n_boot: int = 5_000, alpha: float = 0.05, seed: int = DEFAULT_SEED) -> StatResult:
    x, y = _clean_pairs(x, y)
    n = len(x)
    rho, p = stats.spearmanr(x, y)
    rng = np.random.default_rng(seed)
    rx, ry = stats.rankdata(x), stats.rankdata(y)
    idx = rng.integers(0, n, size=(n_boot, n))
    bx = np.apply_along_axis(stats.rankdata, 1, rx[idx])
    by = np.apply_along_axis(stats.rankdata, 1, ry[idx])
    bx = bx - bx.mean(axis=1, keepdims=True)
    by = by - by.mean(axis=1, keepdims=True)
    denom = np.sqrt((bx ** 2).sum(axis=1) * (by ** 2).sum(axis=1))
    boots = np.where(denom > 0, (bx * by).sum(axis=1) / np.where(denom > 0, denom, 1), np.nan)
    lo, hi = np.nanquantile(boots, [alpha / 2, 1 - alpha / 2])
    return StatResult("spearman", float(rho), float(p), n, effect=float(rho), effect_name="rho",
                      ci_low=float(lo), ci_high=float(hi))


def kruskal_eps2(*groups) -> StatResult:
    groups = [_clean(g) for g in groups]
    n = sum(len(g) for g in groups)
    h, p = stats.kruskal(*groups)
    eps2 = float(h * (n + 1) / (n ** 2 - 1))
    return StatResult("kruskal_wallis", float(h), float(p), n, effect=eps2, effect_name="epsilon2",
                      extra={"k": len(groups)})


def chi2_cramers_v(table) -> StatResult:
    table = np.asarray(pd.DataFrame(table), dtype=float)
    chi2, p, dof, _ = stats.chi2_contingency(table)
    n = table.sum()
    k = min(table.shape) - 1
    v = float(np.sqrt(chi2 / (n * k))) if k > 0 else np.nan
    return StatResult("chi2_contingency", float(chi2), float(p), int(n), effect=v,
                      effect_name="cramers_v", extra={"dof": int(dof)})


# comparaciones multiples

def holm(pvalues) -> np.ndarray:
    p = np.asarray(pvalues, dtype=float)
    m = len(p)
    order = np.argsort(p)
    adj = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * p[i])
        adj[i] = min(1.0, running)
    return adj
