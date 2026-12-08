# Unico modulo que conoce el formato de los archivos del proyecto
# La cadena de opciones queda en parquet particionado por anio, el resto en un parquet por tabla
# El resto del codigo lee y escribe solo a traves de estas funciones

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field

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


# particion, una fila por accion con split train o test y fold opcional
# el corte temporal va aparte en config/split.json con la fecha de inicio de test

SPLIT_COLUMNS = ("act_symbol", "split")
SPLIT_VALUES = ("train", "test")
SPLIT_DATES_FILE = paths.CONFIG / "split.json"


def _validate_split(df: pd.DataFrame) -> pd.DataFrame:
    missing = set(SPLIT_COLUMNS) - set(df.columns)
    if missing:
        raise ValueError(f"al split le faltan columnas {sorted(missing)}")
    bad = set(df["split"]) - set(SPLIT_VALUES)
    if bad:
        raise ValueError(f"valores de split invalidos {sorted(bad)}")
    return df


def load_split() -> pd.DataFrame | None:
    if not paths.SPLIT_FILE.exists():
        return None
    return _validate_split(pd.read_csv(paths.SPLIT_FILE, keep_default_na=False))


def save_split(df: pd.DataFrame, test_start: str, gap_days: int) -> None:
    _validate_split(df)
    paths.SPLIT_FILE.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(paths.SPLIT_FILE, index=False)
    SPLIT_DATES_FILE.write_text(json.dumps({"test_start": test_start, "gap_days": gap_days}, indent=2),
                                encoding="utf-8")


def load_split_dates() -> dict | None:
    if not SPLIT_DATES_FILE.exists():
        return None
    return json.loads(SPLIT_DATES_FILE.read_text(encoding="utf-8"))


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
