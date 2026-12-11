# Unico modulo que conoce el formato de los archivos del proyecto
# La cadena de opciones queda en parquet particionado por anio, el resto en un parquet por tabla
# El resto del codigo lee y escribe solo a traves de estas funciones

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field

import numpy as np
import pandas as pd

from opciones import paths

CHAIN_DIR = paths.PROCESSED / "option_chain"
VOL_FILE = paths.PROCESSED / "volatility_history.parquet"
EXTERNAL_DIR = paths.RAW / "external"


def _require(p):
    if not p.exists():
        raise FileNotFoundError(f"falta {p}, ver docs/datos.md para regenerarlo")
    return p


def load_chain(symbols=None, start=None, end=None, columns=None) -> pd.DataFrame:
    # una fila por fecha, accion, vencimiento, strike y tipo, filtra al leer
    filters = []
    if symbols is not None:
        filters.append(("act_symbol", "in", list(symbols)))
    if start is not None:
        filters.append(("date", ">=", pd.Timestamp(start)))
    if end is not None:
        filters.append(("date", "<=", pd.Timestamp(end)))
    if columns is not None:
        columns = list(dict.fromkeys(["date", "act_symbol", *columns]))
    df = pd.read_parquet(_require(CHAIN_DIR), columns=columns, filters=filters or None)
    return df.drop(columns=["year"], errors="ignore")


def load_vol_history(symbols=None, columns=None) -> pd.DataFrame:
    filters = [("act_symbol", "in", list(symbols))] if symbols is not None else None
    return pd.read_parquet(_require(VOL_FILE), columns=columns, filters=filters)


def load_symbols() -> list[str]:
    return sorted(load_vol_history(columns=["act_symbol"])["act_symbol"].unique())


def save_raw_external(name: str, df: pd.DataFrame) -> None:
    EXTERNAL_DIR.mkdir(parents=True, exist_ok=True)
    df.to_parquet(EXTERNAL_DIR / f"{name}.parquet", index=False)


def load_raw_external(name: str) -> pd.DataFrame:
    return pd.read_parquet(_require(EXTERNAL_DIR / f"{name}.parquet"))


@dataclass
class FeatureConfig:
    target: str
    features: list[str]
    # features cuyo nombre parece salir de la cotizacion pero se revisaron y son legitimas
    allow: list[str] = field(default_factory=list)


def load_feature_config() -> FeatureConfig | None:
    if not paths.FEATURES_FILE.exists():
        return None
    raw = json.loads(paths.FEATURES_FILE.read_text(encoding="utf-8"))
    return FeatureConfig(target=raw["target"], features=list(raw["features"]), allow=list(raw.get("allow", [])))


def save_feature_config(cfg: FeatureConfig) -> None:
    paths.FEATURES_FILE.parent.mkdir(parents=True, exist_ok=True)
    paths.FEATURES_FILE.write_text(json.dumps(asdict(cfg), indent=2, ensure_ascii=False), encoding="utf-8")


# particion temporal, config/split.json con test_start, gap_days y los folds de validacion walk forward
# cada fold entrena con las cotizaciones hasta valid_start - gap_days cuyo vencimiento es anterior a valid_start
# y valida con las cotizaciones entre valid_start y valid_end cuyo vencimiento es anterior a test_start

SPLIT_CONFIG = paths.CONFIG / "split.json"
# pares fecha y vencimiento del universo con su cantidad de filas, lo escribe build_features y lo lee la auditoria
DATE_EXP_FILE = paths.ARTIFACTS / "fechas_vencimientos.csv"


@dataclass
class Fold:
    name: str
    valid_start: str
    valid_end: str


@dataclass
class TemporalSplit:
    test_start: str
    gap_days: int
    folds: list[Fold]

    def to_dict(self) -> dict:
        return asdict(self)

    def train_end(self, start) -> pd.Timestamp:
        return pd.Timestamp(start) - pd.Timedelta(days=self.gap_days)


def load_split() -> TemporalSplit | None:
    if not SPLIT_CONFIG.exists():
        return None
    raw = json.loads(SPLIT_CONFIG.read_text(encoding="utf-8"))
    missing = {"test_start", "gap_days", "folds"} - set(raw)
    if missing:
        raise ValueError(f"a config/split.json le faltan {sorted(missing)}")
    return TemporalSplit(raw["test_start"], int(raw["gap_days"]), [Fold(**f) for f in raw["folds"]])


def save_split(split: TemporalSplit) -> None:
    SPLIT_CONFIG.parent.mkdir(parents=True, exist_ok=True)
    SPLIT_CONFIG.write_text(json.dumps(split.to_dict(), indent=2), encoding="utf-8")


def fold_masks(dates, expirations, split: TemporalSplit | None = None,
               include_final: bool = True) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    # {fold: (train, valida)} y "final": (train, test), mascaras booleanas sobre las filas
    split = split or load_split()
    if split is None:
        raise FileNotFoundError("falta config/split.json")
    d = pd.to_datetime(pd.Series(dates)).to_numpy("datetime64[ns]")
    e = pd.to_datetime(pd.Series(expirations)).to_numpy("datetime64[ns]")
    test = np.datetime64(pd.Timestamp(split.test_start), "ns")
    out = {}
    for f in split.folds:
        start = np.datetime64(pd.Timestamp(f.valid_start), "ns")
        end = np.datetime64(pd.Timestamp(f.valid_end), "ns")
        train = (d <= np.datetime64(split.train_end(start), "ns")) & (e < start)
        valid = (d >= start) & (d <= end) & (e < test)
        out[f.name] = (train, valid)
    if include_final:
        out["final"] = ((d <= np.datetime64(split.train_end(test), "ns")) & (e < test), d >= test)
    return out


def save_date_expirations(df: pd.DataFrame) -> None:
    paths.ARTIFACTS.mkdir(parents=True, exist_ok=True)
    df.to_csv(DATE_EXP_FILE, index=False)


def load_date_expirations() -> pd.DataFrame | None:
    if not DATE_EXP_FILE.exists():
        return None
    return pd.read_csv(DATE_EXP_FILE, parse_dates=["date", "expiration"])


# panel con el target, una fila por contrato y fecha, particionado por anio y un archivo por mes
# _spot.parquet tiene el precio de la accion por accion y fecha (el guion bajo lo saca de load_panel)

PANEL_DIR = paths.PROCESSED / "panel"
SPOT_FILE = PANEL_DIR / "_spot.parquet"


def save_panel(df: pd.DataFrame, year: int, month: int) -> None:
    out = PANEL_DIR / f"year={year}"
    out.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out / f"{year}-{month:02d}.parquet", index=False, compression="zstd")


def load_panel(symbols=None, start=None, end=None, columns=None, filters=None) -> pd.DataFrame:
    # mismos filtros que load_chain, filters agrega condiciones de pyarrow, por ejemplo [("bid", ">", 0)]
    f = list(filters or [])
    if symbols is not None:
        f.append(("act_symbol", "in", list(symbols)))
    if start is not None:
        f.append(("date", ">=", pd.Timestamp(start)))
    if end is not None:
        f.append(("date", "<=", pd.Timestamp(end)))
    if columns is not None:
        columns = list(dict.fromkeys(["date", "act_symbol", *columns]))
    df = pd.read_parquet(_require(PANEL_DIR), columns=columns, filters=f or None)
    return df.drop(columns=["year"], errors="ignore")


def save_spot(df: pd.DataFrame) -> None:
    PANEL_DIR.mkdir(parents=True, exist_ok=True)
    df.to_parquet(SPOT_FILE, index=False, compression="zstd")


def load_spot(symbols=None) -> pd.DataFrame:
    filters = [("act_symbol", "in", list(symbols))] if symbols is not None else None
    return pd.read_parquet(_require(SPOT_FILE), filters=filters)


# tabla de modelado, una fila por contrato y fecha del universo con features, target y rivales
# mismo esquema de carpetas que el panel, los archivos con guion bajo (superficie, muestra) no entran en load_features

FEATURES_DIR = paths.PROCESSED / "features"
SURFACE_FILE = FEATURES_DIR / "_superficie.parquet"


def save_features(df: pd.DataFrame, year: int, month: int) -> None:
    out = FEATURES_DIR / f"year={year}"
    out.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out / f"{year}-{month:02d}.parquet", index=False, compression="zstd")


def feature_files() -> list:
    return sorted(FEATURES_DIR.glob("year=*/*.parquet"))


def load_features(start=None, end=None, columns=None, filters=None, sample: float | None = None) -> pd.DataFrame:
    # sample f se queda con u < f, la muestra reproducible y anidada de features.sample_u
    f = list(filters or [])
    if start is not None:
        f.append(("date", ">=", pd.Timestamp(start)))
    if end is not None:
        f.append(("date", "<=", pd.Timestamp(end)))
    if sample is not None:
        f.append(("u", "<", float(sample)))
    if columns is not None:
        columns = list(dict.fromkeys(["date", "act_symbol", "expiration", *columns]))
    _require(FEATURES_DIR)
    df = pd.read_parquet(FEATURES_DIR, columns=columns, filters=f or None)
    return df.drop(columns=["year"], errors="ignore")


def save_surface(df: pd.DataFrame) -> None:
    FEATURES_DIR.mkdir(parents=True, exist_ok=True)
    df.to_parquet(SURFACE_FILE, index=False, compression="zstd")


def load_surface() -> pd.DataFrame:
    return pd.read_parquet(_require(SURFACE_FILE))


def fold_rows(fold: str, part: str, columns, sample: float | None = None, u_from: float = 0.0) -> pd.DataFrame:
    # filas de train o valida (test en "final") de un fold, sample se queda con u en [u_from, u_from + sample)
    split = load_split()
    f = {x.name: x for x in split.folds}.get(fold)
    if fold == "final":
        start, end = split.test_start, None
    else:
        start, end = f.valid_start, f.valid_end
    filters = None
    if sample is not None:
        filters = [("u", ">=", u_from), ("u", "<", u_from + sample)]
    if part == "train":
        df = load_features(end=split.train_end(start), columns=[*columns, "u"], filters=filters)
    else:
        df = load_features(start=start, end=end, columns=[*columns, "u"], filters=filters)
    tr, va = fold_masks(df["date"], df["expiration"], split)[fold]
    return df[tr if part == "train" else va].reset_index(drop=True)


def n_train_rows(fold: str) -> int:
    pairs = load_date_expirations()
    tr, _ = fold_masks(pairs["date"], pairs["expiration"])[fold]
    return int(pairs.loc[tr, "filas"].sum())


# modelo final, config en config/modelo_final.json y partes en artifacts/modelo_final
# xgb es un booster de xgboost (save_model en json), meta un dict en json, el resto objetos en joblib

FINAL_CONFIG = paths.CONFIG / "modelo_final.json"
MODEL_DIR = paths.ARTIFACTS / "modelo_final"
PREDICTIONS_FILE = paths.ARTIFACTS / "predicciones_test.parquet"


def load_final_config() -> dict:
    return json.loads(_require(FINAL_CONFIG).read_text(encoding="utf-8"))


def save_model_part(name: str, obj, model_dir=None) -> None:
    d = MODEL_DIR if model_dir is None else model_dir
    d.mkdir(parents=True, exist_ok=True)
    if name == "xgb":
        obj.save_model(str(d / "xgb.json"))
    elif name == "meta":
        (d / "meta.json").write_text(json.dumps(obj, indent=1, ensure_ascii=False, default=str), encoding="utf-8")
    else:
        import joblib
        joblib.dump(obj, d / f"{name}.joblib")


def load_model_part(name: str, model_dir=None):
    d = MODEL_DIR if model_dir is None else model_dir
    if name == "xgb":
        import xgboost as xgb
        bst = xgb.Booster()
        bst.load_model(str(_require(d / "xgb.json")))
        return bst
    if name == "meta":
        return json.loads(_require(d / "meta.json").read_text(encoding="utf-8"))
    import joblib
    return joblib.load(_require(d / f"{name}.joblib"))


def save_predictions(df: pd.DataFrame) -> None:
    paths.ARTIFACTS.mkdir(parents=True, exist_ok=True)
    df.to_parquet(PREDICTIONS_FILE, index=False, compression="zstd")


def load_predictions(columns=None) -> pd.DataFrame:
    return pd.read_parquet(_require(PREDICTIONS_FILE), columns=columns)
