# Controles de leakage
# Cada check devuelve una lista de Issue, vacia si esta todo bien
# severity error frena el commit, warning se reporta pero no frena

from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.base import clone

# salen de la misma cotizacion que se quiere predecir, solo valen rezagadas
# la volatilidad historica (hv, rv) y el precio de la accion son legitimos
QUOTE_COLUMNS = ("bid", "ask", "mid", "vol", "iv", "delta", "gamma", "theta", "vega", "rho",
                 "spread", "price", "iv_current")
ID_COLUMNS = ("act_symbol", "symbol")
QUOTE_NAME_PATTERN = re.compile(
    r"(^|_)(bid|ask|mid|iv|implied|delta|gamma|theta|vega|rho|spread|premium)($|_)",
    re.IGNORECASE,
)
# sufijo que marca un valor de una fecha anterior a la de la cotizacion
LAG_SUFFIX = re.compile(r"_(prev|lag\d+)$")


@dataclass
class Issue:
    check: str
    severity: str
    message: str

    def __str__(self) -> str:
        return f"[{self.severity}] {self.check} {self.message}"


class LeakageError(AssertionError):
    pass


def assert_clean(issues: list[Issue]) -> None:
    errors = [i for i in issues if i.severity == "error"]
    if errors:
        raise LeakageError("\n".join(str(e) for e in errors))


# 1 nombres de features

def check_forbidden_features(features, target: str | None = None, allow=()) -> list[Issue]:
    issues = []
    allow = set(allow)
    for f in features:
        if f in allow:
            continue
        if target is not None and f == target:
            issues.append(Issue("forbidden_features", "error", f"el target {f} esta entre las features"))
        elif f in ID_COLUMNS:
            issues.append(Issue("forbidden_features", "error", f"{f} es un identificador"))
        elif LAG_SUFFIX.search(f):
            continue
        elif f in QUOTE_COLUMNS:
            issues.append(Issue("forbidden_features", "error", f"{f} sale de la cotizacion del mismo dia"))
        elif QUOTE_NAME_PATTERN.search(f):
            issues.append(Issue("forbidden_features", "error",
                                f"{f} parece salir de la cotizacion del dia, rezagala con _prev o agregala a allow"))
    dup = pd.Index(features)[pd.Index(features).duplicated()].tolist()
    if dup:
        issues.append(Issue("forbidden_features", "warning", f"features duplicadas {dup}"))
    return issues


# 2 particion por accion y por tiempo

def check_group_disjoint(train_groups, test_groups, label: str = "train/test") -> list[Issue]:
    shared = set(pd.unique(np.asarray(train_groups))) & set(pd.unique(np.asarray(test_groups)))
    if shared:
        ejemplos = sorted(map(str, shared))[:5]
        return [Issue("group_disjoint", "error",
                      f"{len(shared)} grupos en ambos lados de {label}, por ejemplo {ejemplos}")]
    return []


def check_folds_disjoint(groups, folds) -> list[Issue]:
    # cada grupo tiene que caer en un unico fold
    df = pd.DataFrame({"g": np.asarray(groups), "f": np.asarray(folds)})
    n_folds = df.groupby("g")["f"].nunique()
    bad = n_folds[n_folds > 1]
    if len(bad):
        return [Issue("folds_disjoint", "error",
                      f"{len(bad)} grupos repartidos en mas de un fold, por ejemplo {bad.index[:5].tolist()}")]
    return []


def check_row_overlap(train: pd.DataFrame, test: pd.DataFrame, cols=None) -> list[Issue]:
    cols = list(cols) if cols is not None else [c for c in train.columns if c in test.columns]
    h_train = set(pd.util.hash_pandas_object(train[cols], index=False).to_numpy())
    h_test = pd.util.hash_pandas_object(test[cols], index=False).to_numpy()
    n = int(np.sum([h in h_train for h in h_test]))
    if n:
        return [Issue("row_overlap", "error", f"{n} filas de test identicas a filas de train")]
    return []


def check_temporal_split(train_dates, test_dates, gap_days: int = 0) -> list[Issue]:
    train_max = pd.to_datetime(pd.Series(train_dates)).max()
    test_min = pd.to_datetime(pd.Series(test_dates)).min()
    if test_min <= train_max + pd.Timedelta(days=gap_days):
        return [Issue("temporal_split", "error",
                      f"test arranca {test_min.date()} y train termina {train_max.date()} (gap {gap_days} dias)")]
    return []


def check_fold_masks(dates, expirations, masks: dict, starts: dict, gap_days: int,
                     test_start=None) -> list[Issue]:
    # masks {fold: (train, evalua)} y starts {fold: inicio de evalua}
    # el pago de train no puede mirar el periodo evaluado, ningun vencimiento de train en o despues del inicio
    # y entre la ultima cotizacion de train y el inicio tiene que haber gap_days
    d = pd.to_datetime(pd.Series(dates)).to_numpy("datetime64[ns]")
    e = pd.to_datetime(pd.Series(expirations)).to_numpy("datetime64[ns]")
    issues = []
    for name, (tr, ev) in masks.items():
        tr, ev = np.asarray(tr, dtype=bool), np.asarray(ev, dtype=bool)
        start = np.datetime64(pd.Timestamp(starts[name]), "ns")
        if (tr & ev).any():
            issues.append(Issue("temporal_folds", "error", f"{name} tiene {int((tr & ev).sum())} filas en train y evaluacion"))
        if not tr.any() or not ev.any():
            issues.append(Issue("temporal_folds", "warning", f"{name} tiene train o evaluacion vacio"))
            continue
        late = tr & (e >= start)
        if late.any():
            issues.append(Issue("temporal_folds", "error",
                                f"{name} tiene {int(late.sum())} vencimientos de train en o despues de {str(start)[:10]}"))
        limit = start - np.timedelta64(gap_days, "D")
        if d[tr].max() > limit:
            issues.append(Issue("temporal_folds", "error",
                                f"{name} train llega a {str(d[tr].max())[:10]}, el limite con gap es {str(limit)[:10]}"))
        if d[ev].min() < start:
            issues.append(Issue("temporal_folds", "error", f"{name} evalua cotizaciones anteriores a su inicio"))
        if test_start is not None and name != "final":
            ts = np.datetime64(pd.Timestamp(test_start), "ns")
            peek = ev & (e >= ts)
            if peek.any():
                issues.append(Issue("temporal_folds", "error",
                                    f"{name} valida con {int(peek.sum())} vencimientos dentro del test"))
    return issues


# 3 features que son proxies del target

def _spearman_columns(X: pd.DataFrame, y) -> pd.Series:
    y = pd.Series(np.asarray(y, dtype=float), index=X.index)
    num = X.select_dtypes(include=[np.number, "bool"]).astype(float)
    return num.rank().corrwith(y.rank())


def check_target_proxies(X: pd.DataFrame, y, max_abs_spearman: float = 0.995) -> list[Issue]:
    # el umbral es alto porque la IV de ayer es legitima y muy parecida a la de hoy
    rho = _spearman_columns(X, y).abs().dropna()
    flagged = rho[rho >= max_abs_spearman].sort_values(ascending=False)
    return [Issue("target_proxy", "error", f"{c} tiene |spearman| {v:.4f} con el target")
            for c, v in flagged.items()]


def check_lagged_target(df: pd.DataFrame, target: str, features, group, date: str,
                        max_lag: int = 5, tol: float = 1e-9, min_share: float = 0.99) -> list[Issue]:
    # detecta features que son el target del mismo contrato corrido k fechas
    # lag 0 o negativo es leakage, positivo es el valor de una fecha anterior y se permite
    issues = []
    group = [group] if isinstance(group, str) else list(group)
    d = df.sort_values([*group, date])
    for lag in range(-max_lag, 1):
        shifted = d.groupby(group)[target].shift(lag).astype(float)
        for f in features:
            x = pd.to_numeric(d[f], errors="coerce").astype(float)
            ok = x.notna() & shifted.notna()
            if ok.sum() == 0:
                continue
            share = float(np.mean(np.abs(x[ok] - shifted[ok]) <= tol * (1 + np.abs(shifted[ok]))))
            if share >= min_share:
                tipo = "futuro" if lag < 0 else "mismo dia"
                issues.append(Issue("lagged_target", "error",
                                    f"{f} coincide con {target} desplazado {lag} fechas ({tipo}) en {share:.1%} de filas"))
    return issues


def check_single_feature_power(X: pd.DataFrame, y, groups, threshold: float = 0.98,
                               n_splits: int = 5, max_rows: int = 200_000,
                               seed: int = 42) -> list[Issue]:
    # arbol chico con una sola feature evaluado por grupo, capta proxies no monotonas
    from sklearn.model_selection import GroupKFold, cross_val_score
    from sklearn.tree import DecisionTreeRegressor

    y = np.asarray(y, dtype=float)
    groups = np.asarray(groups)
    idx = np.arange(len(y))
    if len(idx) > max_rows:
        idx = np.random.default_rng(seed).choice(idx, max_rows, replace=False)
    n_groups = len(np.unique(groups[idx]))
    if n_groups < 2:
        return []
    cv = GroupKFold(n_splits=min(n_splits, n_groups))
    issues = []
    for c in X.select_dtypes(include=[np.number, "bool"]).columns:
        x = X[c].to_numpy(dtype=float)[idx].reshape(-1, 1)
        ok = np.isfinite(x[:, 0]) & np.isfinite(y[idx])
        if ok.sum() < 10:
            continue
        model = DecisionTreeRegressor(max_depth=6, min_samples_leaf=20, random_state=seed)
        r2 = cross_val_score(model, x[ok], y[idx][ok], groups=groups[idx][ok], cv=cv, scoring="r2").mean()
        if r2 >= threshold:
            issues.append(Issue("single_feature_power", "error",
                                f"{c} sola explica R2 {r2:.3f} del target en CV por grupo"))
    return issues


# 4 preprocesamiento ajustado solo con train

def check_fitted_on(transformer, X_train, y_train=None, rtol: float = 1e-7, atol: float = 1e-10) -> list[Issue]:
    # reajusta un clon sobre X_train y compara todos los atributos aprendidos
    ref = clone(transformer)
    ref.fit(X_train, y_train) if y_train is not None else ref.fit(X_train)
    learned = [a for a in vars(transformer) if a.endswith("_") and not a.startswith("_")]
    issues = []
    for attr in learned:
        got, exp = getattr(transformer, attr), getattr(ref, attr, None)
        if exp is None:
            continue
        try:
            same = np.allclose(np.asarray(got, dtype=float), np.asarray(exp, dtype=float),
                               rtol=rtol, atol=atol, equal_nan=True)
        except (TypeError, ValueError):
            same = np.array_equal(np.asarray(got, dtype=object), np.asarray(exp, dtype=object))
        if not same:
            issues.append(Issue("fitted_on_train", "error",
                                f"{type(transformer).__name__}.{attr} no coincide con un ajuste solo sobre train"))
    return issues


# 5 canario, con el target permutado el pipeline no puede aprender nada

def permutation_canary(fit_score, X, y, groups, n_rep: int = 3, max_score: float = 0.05,
                       seed: int = 42) -> tuple[list[Issue], list[float]]:
    # fit_score(X, y_permutado, groups) tiene que devolver un score tipo R2 en validacion
    rng = np.random.default_rng(seed)
    y = np.asarray(y)
    scores = [float(fit_score(X, rng.permutation(y), groups)) for _ in range(n_rep)]
    if np.mean(scores) > max_score:
        return [Issue("permutation_canary", "error",
                      f"score medio {np.mean(scores):.4f} con target permutado, deberia ser cercano a 0")], scores
    return [], scores
