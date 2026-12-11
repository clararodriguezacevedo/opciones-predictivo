# Verifica que el codigo del modelo final reproduce la validacion, entrena con el train de un fold (f7 por defecto)
# usando modelo_final.train_rows y FinalModel, valua la validacion completa y compara con integrador_tamano
# Tambien guarda y recarga el modelo en una carpeta temporal y exige predicciones identicas
# Uso
#   .venv/Scripts/python scripts/verificar_final.py --fold f7

import argparse
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402

from opciones import data, evaluation, tracking  # noqa: E402
from opciones import features_extra as fx  # noqa: E402
from opciones import modelo_final as mf  # noqa: E402

EVAL = ["y", "p_bs_hv", "p_bs_iv_prev", "p_mid", "congelada", "spread_rel", "dte", "r", "spot"]
# mejora sobre BS con HV del mismo ensamble en sel_integrador (tamano con 2 M filas y confirmar con 1 M)
REFERENCIA = {"f7": {"tamano_2M": 0.0164985, "confirmar_1M": 0.0162}, "f1": {"tamano_2M": 0.00964711},
              "f4": {"tamano_2M": 0.0160446}}


def mejoras(va, pred) -> dict:
    # 1 - ECM modelo / ECM rival en las filas donde ambos existen, como seleccion.fold_metrics
    y = va["y"].to_numpy(float)
    ok = np.isfinite(y) & np.isfinite(pred)
    out = {"filas": int(ok.sum()), "sesgo": float(pred[ok].sum() / y[ok].sum())}
    for k in evaluation.RIVALS:
        r = va[k].to_numpy(float)
        m = ok & np.isfinite(r)
        if k == "p_mid":
            m &= ~va["congelada"].fillna(False).to_numpy(bool)
        out[f"mejora_{k}"] = float(1 - np.sum((pred[m] - y[m]) ** 2) / np.sum((r[m] - y[m]) ** 2))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", default="f7")
    a = ap.parse_args()
    cfg = data.load_final_config()
    with tracking.run(f"verificar_final_{a.fold}", params={"fold": a.fold, "filas": cfg["train_final"]["filas_sugeridas"],
                                                           "referencia": REFERENCIA.get(a.fold)},
                      features=cfg["features"]) as r:
        with r.step("contexto"):
            ctx = fx.Context()
        with r.step("datos"):
            tr = mf.train_rows(a.fold, cfg, ctx)
            va = mf.add_features(data.fold_rows(a.fold, "valida", mf.input_columns(cfg, EVAL)), cfg, ctx)
        r.log_data(filas_train=len(tr), filas_valida=len(va),
                   hash_train=tracking.fingerprint(tr[[*mf.KEYS, *cfg["features"], *mf.FIT_COLS]]))
        with r.step("ajuste"):
            model = mf.FinalModel(cfg).fit(tr)
        with r.step("prediccion"):
            pred, _ = model.predict(va)
        m = mejoras(va, pred)
        with r.step("guardar_recargar"), tempfile.TemporaryDirectory() as d:
            model.save({"verificacion": a.fold}, Path(d))
            pred2, _ = mf.FinalModel.load(Path(d)).predict(va)
        m["recarga_identica"] = bool(np.array_equal(pred, pred2, equal_nan=True))
        r.log_metrics(**m, capa=model.layer.state())
        print({k: (round(v, 6) if isinstance(v, float) else v) for k, v in m.items()})
        print("referencia", REFERENCIA.get(a.fold))


if __name__ == "__main__":
    main()
