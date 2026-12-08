# Pasa la base dolt clonada a parquet con tipos limpios
# option_chain se exporta mes a mes y queda particionada por anio en data/processed/option_chain
# volatility_history entra entera en un solo archivo
# Saltea los meses ya exportados, salvo el ultimo que puede estar incompleto

import argparse
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from opciones import data, paths, tracking  # noqa: E402

CHAIN_FLOATS = ("strike", "bid", "ask", "vol", "delta", "gamma", "theta", "vega", "rho")
DATE_COLS = ("date", "expiration", "hv_year_high_date", "hv_year_low_date", "iv_year_high_date", "iv_year_low_date")


def dolt_query(sql: str, out: Path) -> None:
    env = {**os.environ, "DOLT_ROOT_PATH": str(paths.DOLT_HOME)}
    with open(out, "wb") as f:
        subprocess.run([str(paths.DOLT_EXE), "sql", "-r", "parquet", "-q", sql], cwd=paths.DOLT_REPO,
                       stdout=f, check=True, env=env)


def _clean_types(t: pa.Table) -> pa.Table:
    cols = {}
    for name in t.column_names:
        col = t[name]
        # dolt exporta fechas como timestamp y numeros como decimal
        if name in DATE_COLS:
            col = pc.cast(col, pa.timestamp("ms"))
        elif name in ("act_symbol", "call_put"):
            col = pc.cast(col, pa.string())
        else:
            col = pc.cast(col, pa.float64())
        cols[name] = col
    return pa.table(cols)


def months(con_start: str, con_end: str) -> list[pd.Period]:
    return list(pd.period_range(con_start, con_end, freq="M"))


def export_chain(tmp: Path, first: str, last: str, force_last: bool = True) -> int:
    data.CHAIN_DIR.mkdir(parents=True, exist_ok=True)
    total = 0
    periods = months(first, last)
    for i, m in enumerate(periods):
        out_dir = data.CHAIN_DIR / f"year={m.year}"
        out = out_dir / f"{m}.parquet"
        if out.exists() and not (force_last and i == len(periods) - 1):
            continue
        a, b = m.start_time.date(), (m + 1).start_time.date()
        dolt_query(f"select * from option_chain where date >= '{a}' and date < '{b}'", tmp)
        t = _clean_types(pq.read_table(tmp))
        out_dir.mkdir(parents=True, exist_ok=True)
        pq.write_table(t, out, compression="zstd")
        total += t.num_rows
        print(f"{m} {t.num_rows:,} filas", flush=True)
    return total


def export_vol(tmp: Path) -> int:
    dolt_query("select * from volatility_history", tmp)
    t = _clean_types(pq.read_table(tmp))
    data.VOL_FILE.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(t, data.VOL_FILE, compression="zstd")
    return t.num_rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--first", default="2019-02")
    ap.add_argument("--last", default=pd.Timestamp.today().strftime("%Y-%m"))
    args = ap.parse_args()
    with tracking.run("export_data", params=vars(args)) as r, tempfile.TemporaryDirectory() as td:
        tmp = Path(td) / "q.parquet"
        with r.step("volatility_history"):
            n_vol = export_vol(tmp)
        with r.step("option_chain"):
            n_new = export_chain(tmp, args.first, args.last)
        files = sorted(data.CHAIN_DIR.rglob("*.parquet"))
        r.log_data(vol_filas=n_vol, chain_filas_nuevas=n_new, chain_archivos=len(files),
                   chain_mb=round(sum(f.stat().st_size for f in files) / 1e6, 1))


if __name__ == "__main__":
    main()
