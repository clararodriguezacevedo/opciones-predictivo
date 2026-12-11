# Aplica el modelo final guardado a las cotizaciones de test (desde test_start de config/split.json)
# y escribe artifacts/predicciones_test.parquet con claves, precio sobre spot, vol predicha y rivales
# Uso
#   .venv/Scripts/python scripts/predict.py

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from opciones import data, tracking  # noqa: E402
from opciones import features_extra as fx  # noqa: E402
from opciones import modelo_final as mf  # noqa: E402

RIVALES = ["p_bs_hv", "p_bs_iv_prev", "p_mid", "congelada", "spread_rel", "bid_s", "ask_s"]
# la capa usa estas columnas del contrato
CAPA = ["strike", "spot", "T", "r", "es_call", "otm"]


def main() -> None:
    model = mf.FinalModel.load()
    cfg = model.cfg
    split = data.load_split()
    last = data.load_date_expirations()["date"].max()
    cols = mf.input_columns(cfg, [*CAPA, *RIVALES])
    with tracking.run("predict_test", params={"test_start": split.test_start, "modelo": str(data.MODEL_DIR),
                                              "hash_train": model.meta["datos"]["hash"]},
                      features=cfg["features"]) as r:
        with r.step("contexto"):
            ctx = fx.Context()
        out = []
        for a, b in mf.month_ranges(split.test_start, last):
            with r.step(f"{a:%Y-%m}"):
                d = mf.add_features(data.load_features(start=a, end=b, columns=cols), cfg, ctx)
                precio, ls = model.predict(d)
                out.append(d[[*mf.KEYS, *RIVALES]].assign(precio_s=precio.astype(np.float32),
                                                          vol_pred=np.exp(ls).astype(np.float32)))
            print(f"{a:%Y-%m} {len(d)} filas", flush=True)
        pred = pd.concat(out, ignore_index=True)
        data.save_predictions(pred)
        r.log_data(filas=len(pred), fecha_min=str(pred["date"].min().date()), fecha_max=str(pred["date"].max().date()),
                   sin_precio=int((~np.isfinite(pred["precio_s"])).sum()), hash=tracking.fingerprint(pred))
        print(f"{len(pred)} predicciones en {data.PREDICTIONS_FILE}", flush=True)


if __name__ == "__main__":
    main()
