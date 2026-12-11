# Entrena el modelo final (config/modelo_final.json) con todo el train anterior al test y lo guarda en artifacts/modelo_final
# Uso
#   .venv/Scripts/python scripts/train_final.py

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from opciones import data, tracking  # noqa: E402
from opciones import features_extra as fx  # noqa: E402
from opciones import modelo_final as mf  # noqa: E402


def main() -> None:
    cfg = data.load_final_config()
    params = {"filas": cfg["train_final"]["filas_sugeridas"], "ensamble": cfg["ensamble"],
              "capa": cfg["capa_precio"]["params"], "hilos": mf.THREADS, "semilla": mf.SEED}
    with tracking.run("train_final", params=params, features=cfg["features"]) as r:
        with r.step("contexto"):
            ctx = fx.Context()
        with r.step("datos"):
            tr = mf.train_rows("final", cfg, ctx)
        info = {"filas": len(tr), "fecha_min": str(tr["date"].min().date()), "fecha_max": str(tr["date"].max().date()),
                "venc_max": str(tr["expiration"].max().date()), "acciones": int(tr["act_symbol"].nunique()),
                "vencimientos": int(tr["expiration"].nunique()),
                "hash": tracking.fingerprint(tr[[*mf.KEYS, *cfg["features"], *mf.FIT_COLS]]), "garch": ctx.garch}
        r.log_data(**info)
        with r.step("ajuste"):
            model = mf.FinalModel(cfg).fit(tr)
        model.save({"datos": info, "entorno": tracking.env_info(), "git": tracking.git_info(),
                    "capa": model.layer.state()})
        r.log_metrics(capa=model.layer.state())
        print(f"modelo final guardado en {data.MODEL_DIR}, {len(tr)} filas de train", flush=True)


if __name__ == "__main__":
    main()
