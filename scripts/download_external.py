# Variables externas a la base de opciones
# fred      tasas del Tesoro y VIX desde FRED, una serie por pedido
# prices    precios diarios, dividendos y splits de cada accion desde Yahoo (yfinance)
# info      sector, industria y capitalizacion de cada accion desde Yahoo
# Todo queda en data/raw/external, se puede cortar y retomar porque saltea lo que ya existe

import argparse
import io
import sys
import time
from pathlib import Path

import pandas as pd
import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from opciones import data, paths, tracking  # noqa: E402

FRED_SERIES = {
    "VIXCLS": "VIX, volatilidad implicita a 30 dias del S&P 500",
    "VXVCLS": "VIX a 3 meses",
    "DGS1MO": "Tesoro a 1 mes",
    "DGS3MO": "Tesoro a 3 meses",
    "DGS6MO": "Tesoro a 6 meses",
    "DGS1": "Tesoro a 1 anio",
}
START = "2018-01-01"
OUT = paths.RAW / "external"


def download_fred() -> pd.DataFrame:
    frames = []
    for sid in FRED_SERIES:
        url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={sid}&cosd={START}"
        r = requests.get(url, timeout=60)
        r.raise_for_status()
        s = pd.read_csv(io.StringIO(r.text), parse_dates=["observation_date"], na_values=".")
        frames.append(s.set_index("observation_date")[sid])
    df = pd.concat(frames, axis=1).rename_axis("date").reset_index()
    df.columns = ["date", *[c.lower() for c in df.columns[1:]]]
    data.save_raw_external("fred", df)
    return df


def _yahoo(symbol: str) -> str:
    # la base escribe las clases de acciones con punto (BRK.B) y yahoo con guion (BRK-B)
    return symbol.replace(".", "-")


def _tidy_prices(raw: pd.DataFrame, to_base: dict[str, str]) -> pd.DataFrame:
    # de columnas (campo, ticker) a una fila por accion y fecha, con el simbolo de la base
    long = raw.stack(level=1, future_stack=True).rename_axis(["date", "act_symbol"]).reset_index()
    long.columns = [str(c).lower().replace(" ", "_") for c in long.columns]
    long["act_symbol"] = long["act_symbol"].map(lambda s: to_base.get(s, s))
    return long.dropna(subset=["close"])


def _have_prices(part_dir: Path) -> set[str]:
    return {s for p in part_dir.glob("*.parquet") for s in pd.read_parquet(p, columns=["act_symbol"])["act_symbol"]}


def download_prices(symbols, passes=((100, 2.0), (25, 10.0), (10, 30.0))) -> list[str]:
    # yahoo corta por exceso de pedidos, cada pasada reintenta lo que falta con lotes mas chicos
    # las acciones dadas de baja no estan en yahoo y quedan afuera, se devuelven
    import yfinance as yf

    part_dir = OUT / "prices_parts"
    part_dir.mkdir(parents=True, exist_ok=True)
    # cada corrida escribe con su sello para no pisar lo que bajaron corridas anteriores
    stamp = time.strftime("%Y%m%d%H%M%S")
    for n_pass, (batch, pause_s) in enumerate(passes):
        missing = sorted(set(symbols) - _have_prices(part_dir))
        print(f"pasada {n_pass} faltan {len(missing)}", flush=True)
        for i in range(0, len(missing), batch):
            out = part_dir / f"{stamp}_pass{n_pass}_{i // batch:04d}.parquet"
            to_base = {_yahoo(s): s for s in missing[i:i + batch]}
            raw = yf.download(list(to_base), start=START, auto_adjust=False, actions=True, progress=False,
                              threads=True, group_by="column")
            if len(raw):
                _tidy_prices(raw, to_base).to_parquet(out, index=False)
            time.sleep(pause_s)
    parts = [pd.read_parquet(p) for p in sorted(part_dir.glob("*.parquet"))]
    data.save_raw_external("prices", pd.concat(parts, ignore_index=True).drop_duplicates(["act_symbol", "date"]))
    return sorted(set(symbols) - _have_prices(part_dir))


INFO_FIELDS = ("quoteType", "sector", "industry", "marketCap", "exchange", "longName", "beta")


def download_info(symbols, pause_s: float = 0.3) -> None:
    import yfinance as yf

    part = OUT / "info_parts.csv"
    done = set(pd.read_csv(part)["act_symbol"]) if part.exists() else set()
    for n, s in enumerate(symbols):
        if s in done:
            continue
        try:
            info = yf.Ticker(_yahoo(s)).info or {}
        except Exception as e:  # yahoo no conoce algunos simbolos dados de baja
            info = {"error": type(e).__name__}
        row = {"act_symbol": s, **{k: info.get(k) for k in INFO_FIELDS}, "error": info.get("error")}
        pd.DataFrame([row]).to_csv(part, mode="a", header=not part.exists(), index=False)
        if n % 100 == 0:
            print(f"info {n}/{len(symbols)}", flush=True)
        time.sleep(pause_s)
    data.save_raw_external("info", pd.read_csv(part))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("what", nargs="+", choices=["fred", "prices", "info"])
    # para no esperar al export completo, una lista de simbolos de a uno por linea
    ap.add_argument("--symbols-file")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    with tracking.run("download_external", params={"what": args.what, "start": START,
                                                   "fred": list(FRED_SERIES)}) as r:
        if "fred" in args.what:
            with r.step("fred"):
                fred = download_fred()
            r.log_data(fred_filas=len(fred), fred_desde=str(fred["date"].min().date()))
        symbols = []
        if {"prices", "info"} & set(args.what):
            symbols = (Path(args.symbols_file).read_text().split() if args.symbols_file
                       else data.load_symbols())
        if "prices" in args.what:
            with r.step("prices"):
                sin_precio = download_prices(symbols)
            p = data.load_raw_external("prices")
            r.log_data(precios_filas=len(p), precios_acciones=p["act_symbol"].nunique(),
                       acciones_pedidas=len(symbols), sin_precio=sin_precio)
        if "info" in args.what:
            with r.step("info"):
                download_info(symbols)


if __name__ == "__main__":
    main()
