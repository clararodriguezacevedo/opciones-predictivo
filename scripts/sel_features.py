# Busqueda de features para el modelo de vol efectiva, agente features
# build    arma las features nuevas alineadas fila a fila con la cache de seleccion, una tabla por fold y parte
# eval     mide configuraciones de features con un modelo fijo en f1 a f7, resultados en reports/modelos
# perm     importancia por permutacion de grupos en validacion
# Uso
#   .venv/Scripts/python scripts/sel_features.py build
#   .venv/Scripts/python scripts/sel_features.py eval --ronda r1 --sub 0.25

import argparse
import json
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

from opciones import data, features_extra as fx, tracking  # noqa: E402
import baseline as bl  # noqa: E402
import seleccion as sel  # noqa: E402

OUT = Path(tempfile.gettempdir()) / "opciones_features"
REP = sel.OUT_DIR
KEYS = ["date", "act_symbol", "expiration", "strike", "es_call"]
BUILD_COLS = ["dte", "T", "log_moneyness", "otm", "log_hv", "log_iv_atm_prev", "log_iv_hv_prev",
              "reporte_en_plazo_prev", "sonrisa_prev"]
EVAL_COLS = ["y", "p_bs_hv", "p_bs_iv_prev", "p_mid", "congelada", "otm", "es_call", "strike", "spot", "T", "r",
             "rv_hasta_venc", "log_hv", "log_iv_atm_prev", "expiration", "u"]
BASE = bl.feature_list(sin_mercado=True)
FOLDS = [f.name for f in data.load_split().folds]
PARAMS = {"max_iter": 200, "learning_rate": 0.05, "max_leaf_nodes": 31, "min_samples_leaf": 1000}
PARAMS_RONDA = {"robustez": {"max_iter": 100}}
PRED_CHUNK = 1_000_000


def extra_path(fold, part, tag=""):
    return OUT / f"{fold}_{part}{tag}.parquet"


def build(r, lead_days=0, tag=""):
    OUT.mkdir(parents=True, exist_ok=True)
    with r.step("contexto"):
        ctx = fx.Context()
    r.log_metrics(garch=ctx.garch)
    for f in FOLDS:
        for part in ["train", "valida"]:
            with r.step(f"{f}_{part}"):
                k = pd.read_parquet(sel.cache_path(f, part), columns=[*KEYS, *BUILD_COLS])
                new = fx.build(k, ctx, lead_days=lead_days)
                out = pd.concat([k[KEYS], new], axis=1)
                out.to_parquet(extra_path(f, part, tag), index=False)
            r.log_data(**{f"{f}_{part}": len(out)})
            print(f"{f} {part} {len(out)} filas, faltante medio {new.isna().mean().mean():.3f}", flush=True)
            del k, new, out


def load_fold(fold, part, feats, sub=None, tag=""):
    # cache mas features nuevas, verifica que las claves coincidan fila a fila
    have = set(pq.ParquetFile(sel.cache_path(fold, part)).schema_arrow.names)
    base_cols = [c for c in dict.fromkeys([*feats, *EVAL_COLS]) if c in have]
    new_cols = [c for c in feats if c not in base_cols]
    d = pd.read_parquet(sel.cache_path(fold, part), columns=list(dict.fromkeys([*KEYS, *base_cols])))
    if new_cols:
        e = pd.read_parquet(extra_path(fold, part, tag), columns=[*KEYS, *new_cols])
        for c in KEYS:
            assert (d[c].to_numpy() == e[c].to_numpy()).all(), f"claves desalineadas en {fold} {part} {c}"
        d = pd.concat([d, e[new_cols]], axis=1)
    if sub is not None:
        d = d[d["u"] < sub].reset_index(drop=True)
    return d


def add_derived(d, feats):
    # cruces que se arman al vuelo sobre columnas ya cargadas
    for f in feats:
        if f in d.columns:
            continue
        if f.startswith("ruido_fila"):
            # sombra por fila, uniforme derivada de u para que sea reproducible
            d[f] = np.modf(d["u"].to_numpy() * 1e6 * (int(f[-1]) + 1.37))[0].astype("float32")
            continue
        if f.startswith("ruido_fecha"):
            # sombra constante en cada fecha
            dn = d["date"].to_numpy("datetime64[D]").astype(np.int64)
            d[f] = np.modf(np.sin(dn * (int(f[-1]) + 1.37)) * 1e4)[0].astype("float32")
            continue
        a, _, b = f.partition("__x__")
        if b:
            d[f] = (d[a].to_numpy(float) * d[b].to_numpy(float)).astype("float32")
    return d


def predict(model, va):
    parts = [model.predict(va.iloc[i:i + PRED_CHUNK]) for i in range(0, len(va), PRED_CHUNK)]
    return np.concatenate(parts)


def model_for(feats, params=None):
    return sel.VolModel(sel.hgb(**(params or PARAMS)), feats, base="iv", cola="pooled")


def raw_cols(feats):
    out = []
    for f in feats:
        if f.startswith("ruido"):
            continue
        a, _, b = f.partition("__x__")
        out += [a, b] if b else [f]
    return list(dict.fromkeys(out))


def evaluate(r, configs, folds, sub, ronda, tag=""):
    res_file = REP / f"features_extra_{ronda}.csv"
    done = set()
    if res_file.exists():
        prev = pd.read_csv(res_file)
        done = set(zip(prev["config"], prev["fold"]))
    pe_dir = OUT / f"por_venc_{ronda}"
    pe_dir.mkdir(parents=True, exist_ok=True)
    for f in folds:
        todo = {n: c for n, c in configs.items() if (n, f) not in done}
        if not todo:
            continue
        cols = list(dict.fromkeys(c for feats in todo.values() for c in raw_cols(feats)))
        tr = load_fold(f, "train", cols, tag=tag)
        va = load_fold(f, "valida", cols, sub=sub, tag=tag)
        for name, feats in todo.items():
            add_derived(tr, feats)
            add_derived(va, feats)
            t0 = time.perf_counter()
            with r.step(f"{f}_{name}"):
                m = model_for(feats, PARAMS_RONDA.get(ronda)).fit(tr)
                secs = time.perf_counter() - t0
                pred = predict(m, va)
            met, pe = sel.fold_metrics(va, pred)
            row = {"ronda": ronda, "config": name, "fold": f, "n_feats": len(feats), "segundos": round(secs, 1),
                   "sub": sub, **met}
            pd.DataFrame([row]).to_csv(res_file, mode="a", header=not res_file.exists(), index=False,
                                       float_format="%.6g")
            pe.columns = ["_".join(c) for c in pe.columns]
            pe.reset_index().assign(fold=f, config=name).to_parquet(pe_dir / f"{name}_{f}.parquet", index=False)
            print(f"{f} {name} {secs:.0f}s bs_hv {met['mejora_p_bs_hv']:+.5f} mid {met['mejora_p_mid']:+.5f} "
                  f"ivp {met['mejora_p_bs_iv_prev']:+.5f}", flush=True)
        del tr, va


def permutation(r, feats, folds, sub, nombre):
    # aumento relativo del ECM al permutar juntas las columnas de cada grupo, misma permutacion en el grupo
    groups = {**sel.GROUPS, **fx.NEW_GROUPS}
    groups = {g: [c for c in cols if c in feats] for g, cols in groups.items()}
    groups = {g: c for g, c in groups.items() if c}
    rows = []
    rng = np.random.default_rng(sel.SEED)
    for f in folds:
        tr = add_derived(load_fold(f, "train", raw_cols(feats)), feats)
        va = add_derived(load_fold(f, "valida", raw_cols(feats), sub=sub), feats)
        with r.step(f"{f}_fit"):
            m = model_for(feats).fit(tr)
        y = va["y"].to_numpy(float)
        p0 = predict(m, va)
        ok = np.isfinite(y) & np.isfinite(p0)
        e0 = np.mean((p0[ok] - y[ok]) ** 2)
        for g, cols in groups.items():
            idx = rng.permutation(len(va))
            vp = va.copy()
            vp[cols] = va[cols].to_numpy()[idx]
            p1 = predict(m, vp)
            ok1 = ok & np.isfinite(p1)
            rows.append({"fold": f, "grupo": g, "aumento_ecm": float(np.mean((p1[ok1] - y[ok1]) ** 2) / e0 - 1)})
            del vp
        print(f"{f} permutacion lista", flush=True)
        del tr, va
    out = pd.DataFrame(rows)
    out.to_csv(REP / f"features_extra_perm_{nombre}.csv", index=False, float_format="%.6g")
    piv = out.pivot_table(index="grupo", columns="fold", values="aumento_ecm")
    piv["media"] = piv.mean(1)
    print((piv.sort_values("media", ascending=False) * 1e4).round(1).to_string())


def paired(ronda, ref, cand):
    # ECM sumado por vencimiento juntando los folds, candidato contra referencia
    from opciones import stats
    d = OUT / f"por_venc_{ronda}"
    load = lambda n: pd.concat([pd.read_parquet(x) for x in sorted(d.glob(f"{n}_f*.parquet"))])  # noqa: E731
    a, b = load(cand), load(ref)
    m = a.merge(b, on=["fold", "expiration"], suffixes=("_c", "_r"))
    out = {}
    for sub, folds in {"f1_f7": FOLDS, "f1_f6": FOLDS[:6], "f7": FOLDS[6:]}.items():
        x = m[m["fold"].isin(folds)]
        pc = stats.paired_compare(x["sse_modelo_sum_c"].to_numpy(), x["sse_modelo_sum_r"].to_numpy())
        out[sub] = {"vencimientos": int(len(x)), "gana_candidato": pc.wins_b, "pierde_candidato": pc.losses_b,
                    "mejora_ecm_rel": float(1 - x["sse_modelo_sum_c"].sum() / x["sse_modelo_sum_r"].sum()),
                    "dif_media_ic": pc.to_dict()["mean_diff"], "wilcoxon_p": pc.wilcoxon.p_value if len(x) else None}
    return out


def resumen(ronda, ref="base"):
    d = pd.read_csv(REP / f"features_extra_{ronda}.csv")
    d = d[d["fold"].isin(FOLDS[:6])]
    p = d.pivot_table(index="config", columns="fold", values="mejora_p_bs_hv")
    out = pd.DataFrame({"media_f1f6": p.mean(1), "min": p.min(1), "folds_pos": (p > 0).sum(1),
                        "mid": d.groupby("config")["mejora_p_mid"].mean(),
                        "ivp": d.groupby("config")["mejora_p_bs_iv_prev"].mean()})
    if ref in p.index:
        dif = p.sub(p.loc[ref], axis=1)
        out["dif_ref"] = dif.mean(1)
        out["folds_mejor_ref"] = (dif > 0).sum(1)
    return out.sort_values("media_f1f6", ascending=False)


def configs_for(ronda):
    G = fx.NEW_GROUPS
    allnew = [c for g in G.values() for c in g]
    if ronda == "r1":
        out = {"base": BASE, "todas": [*BASE, *allnew]}
        for g, cols in G.items():
            out[f"mas_{g}"] = [*BASE, *cols]
        for g, cols in G.items():
            out[f"todas_sin_{g}"] = [*BASE, *[c for c in allnew if c not in cols]]
        return out
    p = REP / f"features_extra_{ronda}.json"
    return json.loads(p.read_text(encoding="utf-8"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("etapa", choices=["build", "eval", "resumen", "perm", "pareado"])
    ap.add_argument("--config", default=None)
    ap.add_argument("--ronda", default="r1")
    ap.add_argument("--sub", type=float, default=None)
    ap.add_argument("--folds", default=",".join(FOLDS[:6]))
    ap.add_argument("--lead", type=int, default=0)
    ap.add_argument("--tag", default="")
    ap.add_argument("--ref", default="base")
    a = ap.parse_args()
    if a.etapa == "build":
        with tracking.run("features_extra_build", params={"lead_days": a.lead, "tag": a.tag}) as r:
            build(r, a.lead, a.tag)
    elif a.etapa == "pareado":
        res = paired(a.ronda, a.ref, a.config)
        (REP / f"features_extra_pareado_{a.ronda}.json").write_text(json.dumps(res, indent=1, default=str),
                                                                   encoding="utf-8")
        print(json.dumps(res, default=str))
        return
    elif a.etapa == "perm":
        feats = configs_for(a.ronda)[a.config]
        with tracking.run(f"features_extra_perm_{a.config}", params={"modelo": PARAMS, "sub": a.sub,
                                                                     "features": feats}) as r:
            permutation(r, feats, a.folds.split(","), a.sub, a.config)
        return
    elif a.etapa == "eval":
        cf = configs_for(a.ronda)
        with tracking.run(f"features_extra_eval_{a.ronda}", params={"modelo": PARAMS, "sub": a.sub, "folds": a.folds,
                                                                     "configs": cf, "tag": a.tag}) as r:
            evaluate(r, cf, a.folds.split(","), a.sub, a.ronda, a.tag)
            r.log_metrics(resumen=resumen(a.ronda, a.ref).reset_index().to_dict(orient="records"))
    print(resumen(a.ronda, a.ref).to_string(float_format=lambda x: f"{x:.5f}"))


if __name__ == "__main__":
    main()
