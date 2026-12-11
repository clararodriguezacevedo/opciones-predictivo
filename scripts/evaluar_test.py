# Evaluacion unica en test del modelo final congelado (artifacts/predicciones_test.parquet) contra los rivales
# con evaluation.evaluate como en la validacion, pareado por vencimiento, calibracion por tramo y por semestre
# La alternativa B (solo el HGB con la misma capa) se entrena igual que el final y se mide solo como referencia
# Uso
#   .venv/Scripts/python scripts/evaluar_test.py

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from opciones import data, evaluation, paths, stats, tracking  # noqa: E402
from opciones import features_extra as fx  # noqa: E402
from opciones import modelo_final as mf  # noqa: E402

OUT = paths.ROOT / "reports" / "modelos"
N_BOOT = 1000
EVAL = ["y", "p_bs_hv", "p_bs_iv_prev", "p_mid", "congelada", "otm", "es_call", "dte", "vixcls", "spread_rel", "bid_s",
        "ask_s"]


def pareado(ev) -> pd.DataFrame:
    rows = []
    for k, p in ev.pareado.items():
        if p is None:
            continue
        rows.append({"rival": k, "venc": p.n, "venc_gana_modelo": p.losses_b, "dif_media": p.mean_diff.point,
                     "ic_bajo": p.mean_diff.low, "ic_alto": p.mean_diff.high, "t_p": p.paired_t.p_value,
                     "wilcoxon_p": p.wilcoxon.p_value, "signo_p": p.sign_test.p_value, "sign_flip_p": p.sign_flip.p_value})
    return pd.DataFrame(rows)


def per_exp_mse(d: pd.DataFrame, col: str) -> pd.Series:
    return ((d[col] - d["y"]) ** 2).groupby(d["expiration"]).mean()


def b_predictions(cfg, te) -> np.ndarray:
    # B entrenado con las mismas filas, semillas y capa que el final, sin mirar el test
    ctx = fx.Context()
    model = mf.FinalModel(cfg, ("hgb",)).fit(mf.train_rows("final", cfg, ctx))
    cols = mf.input_columns(cfg, ["strike", "spot", "T", "r", "es_call", "otm"])
    out = []
    for a, b in mf.month_ranges(te["date"].min(), te["date"].max()):
        d = mf.add_features(data.load_features(start=a, end=b, columns=cols), cfg, ctx)
        out.append(d[mf.KEYS].assign(p=model.predict(d)[0]))
    out = pd.concat(out, ignore_index=True)
    for c in mf.KEYS:
        assert (out[c].to_numpy() == te[c].to_numpy()).all(), f"claves desalineadas en {c}"
    return out["p"].to_numpy(float)


def main() -> None:
    cfg = data.load_final_config()
    with tracking.run("evaluar_test", params={"n_boot": N_BOOT, "liquido": evaluation.LIQUID_SPREAD,
                                              "rivales": evaluation.RIVALS}, features=cfg["features"]) as r:
        with r.step("datos"):
            pr = data.load_predictions()
            te = data.fold_rows("final", "test", [*mf.KEYS, *EVAL]).drop(columns="u")
            for c in mf.KEYS:
                assert (pr[c].to_numpy() == te[c].to_numpy()).all(), f"claves desalineadas en {c}"
            d = te.assign(pred=pr["precio_s"].to_numpy(float))
        r.log_data(filas=len(d), filas_con_pago=int(np.isfinite(d["y"]).sum()),
                   vencimientos=int(d.loc[np.isfinite(d["y"]), "expiration"].nunique()),
                   fecha_min=str(d["date"].min().date()), fecha_max=str(d["date"].max().date()))
        with r.step("evaluar_F"):
            ev = evaluation.evaluate(d, n_boot=N_BOOT)
        res = ev.resumen().assign(modelo="F igual")
        pa = pareado(ev).assign(modelo="F igual")
        tramos = ev.tramos.assign(modelo="F igual")
        ev.calibracion.to_csv(OUT / "test_calibracion.csv", index=False, float_format="%.6g")
        ev.cara_barata.to_csv(OUT / "test_cara_barata.csv", index=False, float_format="%.6g")

        # estabilidad, por semestre calendario del test
        sem = []
        d["semestre"] = d["date"].dt.year.astype(str) + "S" + np.where(d["date"].dt.month <= 6, "1", "2")
        for s, g in d.groupby("semestre"):
            e = evaluation.evaluate(g, tramos={}, n_boot=300)
            sem.append(e.resumen().assign(semestre=s, filas=e.n_filas, venc=e.n_vencimientos))
        with r.step("referencia_B"):
            d["pred_b"] = b_predictions(cfg, te)
            evb = evaluation.evaluate(d.assign(pred=d["pred_b"]), n_boot=N_BOOT)
        res = pd.concat([res, evb.resumen().assign(modelo="B referencia")])
        pa = pd.concat([pa, pareado(evb).assign(modelo="B referencia")])
        tramos = pd.concat([tramos, evb.tramos.assign(modelo="B referencia")])
        ok = np.isfinite(d["y"]) & np.isfinite(d["pred"]) & np.isfinite(d["pred_b"])
        f_mse, b_mse = per_exp_mse(d[ok], "pred"), per_exp_mse(d[ok], "pred_b")
        fb = stats.paired_compare(b_mse.to_numpy(), f_mse.to_numpy(), n_perm=20_000)
        f_vs_b = {"venc": fb.n, "venc_gana_F": fb.losses_b, "baja_ecm": float(
            1 - ((d.loc[ok, "pred"] - d.loc[ok, "y"]) ** 2).sum() / ((d.loc[ok, "pred_b"] - d.loc[ok, "y"]) ** 2).sum()),
                  "dif_media": fb.mean_diff.point, "ic_bajo": fb.mean_diff.low, "ic_alto": fb.mean_diff.high,
                  "t_p": fb.paired_t.p_value, "wilcoxon_p": fb.wilcoxon.p_value}

        res.to_csv(OUT / "test_resumen.csv", index=False, float_format="%.6g")
        pa.to_csv(OUT / "test_pareado.csv", index=False, float_format="%.6g")
        tramos.to_csv(OUT / "test_tramos.csv", index=False, float_format="%.6g")
        pd.concat(sem).to_csv(OUT / "test_semestres.csv", index=False, float_format="%.6g")
        pd.DataFrame([f_vs_b]).to_csv(OUT / "test_f_vs_b.csv", index=False, float_format="%.6g")
        r.log_metrics(resumen=res.to_dict(orient="records"), pareado=pa.to_dict(orient="records"), f_vs_b=f_vs_b,
                      sesgo_F=ev.sesgo["modelo"].to_dict(), r2_F=ev.r2["modelo"].to_dict(),
                      tramos_moneyness=tramos[tramos["tramo"] == "moneyness"].to_dict(orient="records"))
        pd.set_option("display.width", 250)
        print(res.to_string(float_format=lambda x: f"{x:.5f}"))
        print(pa.to_string(float_format=lambda x: f"{x:.4g}"))
        print(tramos[tramos["tramo"] == "moneyness"][["modelo", "nivel", "n", "sesgo_modelo", "sesgo_p_bs_hv",
                                                       "sesgo_p_mid", "mejora_p_bs_hv"]].to_string())
        print(pd.concat(sem)[["semestre", "rival", "mejora", "ic_bajo", "ic_alto", "venc"]].to_string())
        print("F contra B", f_vs_b)


if __name__ == "__main__":
    main()
