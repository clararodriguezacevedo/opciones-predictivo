# Perfil de la base exportada, cobertura por anio y calidad de las cotizaciones
# Deja la tabla en reports/perfil_datos.csv y los numeros en el run, alimenta docs/datos.md

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from opciones import data, paths, tracking  # noqa: E402

COLS = ["expiration", "strike", "call_put", "bid", "ask", "vol"]


def profile_year(df: pd.DataFrame) -> dict:
    dte = (df["expiration"] - df["date"]).dt.days
    mid = (df["bid"] + df["ask"]) / 2
    rel_spread = (df["ask"] - df["bid"]) / mid.where(mid > 0)
    per_day = df.groupby(["date", "act_symbol"])["expiration"].nunique()
    return {
        "filas": len(df), "acciones": df["act_symbol"].nunique(), "fechas": df["date"].nunique(),
        "filas_por_accion_fecha": round(len(df) / len(per_day), 1),
        "vencimientos_por_accion_fecha": round(per_day.mean(), 2),
        "dte_mediana": float(dte.median()), "dte_max": int(dte.max()),
        "pct_bid_cero": round(100 * (df["bid"] <= 0).mean(), 2),
        "pct_ask_nulo": round(100 * df["ask"].isna().mean(), 2),
        "pct_cruzadas": round(100 * (df["bid"] > df["ask"]).mean(), 3),
        "pct_iv_nula": round(100 * (df["vol"].isna() | (df["vol"] <= 0)).mean(), 2),
        "spread_rel_mediano": round(float(rel_spread.median()), 4),
        "pct_mid_menor_10c": round(100 * (mid < 0.10).mean(), 2),
        "pct_duplicadas": round(100 * df.duplicated(["date", "act_symbol", "expiration", "strike", "call_put"]).mean(), 3),
    }


def main() -> None:
    with tracking.run("profile_data", params={"columnas": COLS}) as r:
        rows = {}
        for y in sorted(p.name.split("=")[1] for p in data.CHAIN_DIR.glob("year=*")):
            with r.step(f"anio_{y}"):
                df = data.load_chain(start=f"{y}-01-01", end=f"{y}-12-31", columns=COLS)
                rows[int(y)] = profile_year(df)
            print(y, rows[int(y)], flush=True)
        tabla = pd.DataFrame(rows).T.rename_axis("anio")
        out = paths.ROOT / "reports" / "perfil_datos.csv"
        out.parent.mkdir(parents=True, exist_ok=True)
        tabla.to_csv(out)
        weekdays = data.load_vol_history(columns=["date"])["date"].dt.day_name().value_counts()
        r.log_data(filas=int(tabla["filas"].sum()), dias_semana=weekdays.to_dict())
        r.log_metrics(**{f"{k}_{y}": v for y, row in rows.items() for k, v in row.items()
                         if isinstance(v, (int, float, np.number))})
        print(tabla.to_string())
        print(weekdays.to_string())


if __name__ == "__main__":
    main()
