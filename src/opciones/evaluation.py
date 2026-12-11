# Evaluacion de un modelo de valuacion contra el pago real y contra los rivales en las mismas filas
# Unidad de inferencia el vencimiento, los IC salen de un bootstrap de bloques de vencimiento sobre sumas por bloque
# y la comparacion pareada usa el ECM por vencimiento con stats.paired_compare

from __future__ import annotations

import json
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from opciones import stats
from opciones.stats import Estimate, PairedComparison

RIVALS = ["p_bs_hv", "p_bs_iv_prev", "p_mid"]
# filas que no cuentan para un rival, el mercado no vale con cotizaciones congeladas
RIVAL_EXCLUDE = {"p_mid": "congelada"}
MIN_ROWS_PAIRED = 50
# mercado liquido, el medio solo donde el spread relativo es de a lo sumo 15% (la sobreprima esta en las iliquidas)
LIQUID_SPREAD = 0.15

# tramos, moneyness con signo de fuera del dinero (positivo es OTM para calls y puts)
TRAMOS = {
    "moneyness": ("otm", [-np.inf, -0.10, -0.03, 0.03, 0.10, 0.20, np.inf],
                  ["ITM profunda", "ITM", "ATM", "OTM", "OTM lejos", "OTM muy lejos"]),
    "tipo": ("es_call", [-np.inf, 0.5, np.inf], ["put", "call"]),
    "plazo": ("dte", [0, 14, 30, 45, np.inf], ["7 a 14", "15 a 30", "31 a 45", "46 a 60"]),
    "vix": ("vixcls", [0, 15, 20, 30, np.inf], ["menor a 15", "15 a 20", "20 a 30", "mayor a 30"]),
    "spread": ("spread_rel", [-np.inf, 0.05, 0.15, 0.40, np.inf], ["menor a 5%", "5 a 15%", "15 a 40%", "mas de 40%"]),
}


def boot_weights(nb: int, n_boot: int, seed: int) -> np.ndarray:
    # cuantas veces entra cada bloque en cada remuestreo
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, nb, size=(n_boot, nb))
    W = np.zeros((n_boot, nb))
    np.add.at(W, (np.repeat(np.arange(n_boot), nb), idx.ravel()), 1.0)
    return W


def _ratio(num: np.ndarray, den: np.ndarray, W: np.ndarray | None, alpha: float = 0.05,
           transform=lambda r: r) -> Estimate:
    # estadistico sum(num) / sum(den) por bloques, transform se aplica al cociente (por ejemplo 1 - r)
    with np.errstate(invalid="ignore", divide="ignore"):
        point = float(transform(num.sum() / den.sum()))
        if W is None or len(num) < 5:
            return Estimate(point, np.nan, np.nan)
        b = transform((W @ num) / (W @ den))
    b = b[np.isfinite(b)]
    if len(b) < 10:
        return Estimate(point, np.nan, np.nan)
    lo, hi = np.quantile(b, [alpha / 2, 1 - alpha / 2])
    return Estimate(point, float(lo), float(hi))


def _r2(sse: np.ndarray, n: np.ndarray, sy: np.ndarray, syy: np.ndarray, W: np.ndarray | None,
        alpha: float = 0.05) -> Estimate:
    def f(sse, n, sy, syy):
        return 1 - sse / (syy - sy ** 2 / n)
    with np.errstate(invalid="ignore", divide="ignore"):
        point = float(f(sse.sum(), n.sum(), sy.sum(), syy.sum()))
        if W is None or len(n) < 5:
            return Estimate(point, np.nan, np.nan)
        b = f(W @ sse, W @ n, W @ sy, W @ syy)
    b = b[np.isfinite(b)]
    if len(b) < 10:
        return Estimate(point, np.nan, np.nan)
    lo, hi = np.quantile(b, [alpha / 2, 1 - alpha / 2])
    return Estimate(point, float(lo), float(hi))


def _bincount(codes, nb, w=None) -> np.ndarray:
    return np.bincount(codes, weights=w, minlength=nb).astype(float)


@dataclass
class Evaluation:
    n_filas: int
    n_vencimientos: int
    ecm: dict
    r2: dict
    mejora: dict
    sesgo: dict
    pareado: dict
    calibracion: pd.DataFrame
    tramos: pd.DataFrame = field(default_factory=pd.DataFrame)
    cara_barata: pd.DataFrame = field(default_factory=pd.DataFrame)

    def to_dict(self) -> dict:
        def conv(v):
            if isinstance(v, (Estimate, PairedComparison)):
                return v.to_dict()
            if isinstance(v, pd.DataFrame):
                return json.loads(v.to_json(orient="records"))
            if isinstance(v, dict):
                return {k: conv(x) for k, x in v.items()}
            return v
        return {k: conv(v) for k, v in self.__dict__.items()}

    def resumen(self) -> pd.DataFrame:
        # una fila por rival con la mejora del modelo, su IC y el pareado por vencimiento
        rows = []
        for k, m in self.mejora.items():
            p = self.pareado.get(k)
            rows.append({"rival": k, "mejora": m.point, "ic_bajo": m.low, "ic_alto": m.high,
                         "ecm_modelo": self.ecm[f"modelo|{k}"].point, "ecm_rival": self.ecm[k].point,
                         "venc_gana_modelo": p.losses_b if p else np.nan, "venc": p.n if p else np.nan,
                         "wilcoxon_p": p.wilcoxon.p_value if p else np.nan,
                         "sesgo_modelo": self.sesgo["modelo"].point, "sesgo_rival": self.sesgo[k].point})
        return pd.DataFrame(rows)


def _pair_by_block(codes, nb, err_model, err_rival, n_boot, seed) -> PairedComparison | None:
    n = _bincount(codes, nb)
    ok = n >= MIN_ROWS_PAIRED
    if ok.sum() < 3:
        return None
    a = _bincount(codes, nb, err_rival)[ok] / n[ok]
    b = _bincount(codes, nb, err_model)[ok] / n[ok]
    # diferencias b - a, negativas si el modelo tiene menos error
    return stats.paired_compare(a, b, n_boot=n_boot, n_perm=20_000, seed=seed)


def calibration(pred, y, codes, nb, W, n_bins: int = 10) -> pd.DataFrame:
    # deciles de la prediccion, prediccion media y pago medio con IC por bloques
    q = np.unique(np.quantile(pred, np.linspace(0, 1, n_bins + 1)))
    b = np.clip(np.searchsorted(q, pred, side="right") - 1, 0, len(q) - 2)
    rows = []
    for k in range(len(q) - 1):
        m = b == k
        n = _bincount(codes[m], nb)
        sy = _bincount(codes[m], nb, y[m])
        sp = _bincount(codes[m], nb, pred[m])
        e = _ratio(sy, n, W)
        rows.append({"decil": k + 1, "n": int(m.sum()), "pred_media": float(sp.sum() / n.sum()),
                     "pago_medio": e.point, "pago_ic_bajo": e.low, "pago_ic_alto": e.high})
    return pd.DataFrame(rows)


def cheap_rich(pred, y, bid, ask, codes, nb, W) -> pd.DataFrame:
    # lectura operable, cara si el bid supera al valor del modelo (conviene vender al bid), barata si el ask
    # queda debajo (conviene comprar al ask). Pago sobre precio operado con IC, menor a 1 es que la lectura acerto
    rows = []
    for name, m, price in (("cara", bid > pred, bid), ("barata", ask < pred, ask)):
        n = int(m.sum())
        e = _ratio(_bincount(codes[m], nb, y[m]), _bincount(codes[m], nb, price[m]), W) if n else Estimate(
            np.nan, np.nan, np.nan)
        rows.append({"lectura": name, "n": n, "fraccion": n / len(pred), "pago_sobre_precio": e.point,
                     "ic_bajo": e.low, "ic_alto": e.high})
    return pd.DataFrame(rows)


def _core(y, pred, rivals: dict, codes, nb, W, n_boot, seed, paired: bool = True):
    # rivals {nombre: (prediccion, mascara valida)}, todo en las filas donde y y pred son finitos
    ecm, r2, mejora, sesgo, pareado = {}, {}, {}, {}, {}
    n = _bincount(codes, nb)
    sy, syy = _bincount(codes, nb, y), _bincount(codes, nb, y * y)
    e_m = (pred - y) ** 2
    sse_m = _bincount(codes, nb, e_m)
    ecm["modelo"] = _ratio(sse_m, n, W)
    r2["modelo"] = _r2(sse_m, n, sy, syy, W)
    sesgo["modelo"] = _ratio(_bincount(codes, nb, pred), sy, W)
    for k, (p, ok) in rivals.items():
        c = codes[ok]
        e_r = (p[ok] - y[ok]) ** 2
        n_k = _bincount(c, nb)
        sse_r = _bincount(c, nb, e_r)
        sse_mk = _bincount(c, nb, e_m[ok])
        sy_k = _bincount(c, nb, y[ok])
        ecm[k] = _ratio(sse_r, n_k, W)
        ecm[f"modelo|{k}"] = _ratio(sse_mk, n_k, W)
        r2[k] = _r2(sse_r, n_k, sy_k, _bincount(c, nb, y[ok] ** 2), W)
        mejora[k] = _ratio(sse_mk, sse_r, W, transform=lambda r: 1 - r)
        sesgo[k] = _ratio(_bincount(c, nb, p[ok]), sy_k, W)
        if paired:
            pareado[k] = _pair_by_block(c, nb, e_m[ok], e_r, n_boot, seed)
    return ecm, r2, mejora, sesgo, pareado


def evaluate(df: pd.DataFrame, pred: str = "pred", target: str = "y", rivals=RIVALS, block: str = "expiration",
             tramos: dict | None = None, n_boot: int = 1000, seed: int = stats.DEFAULT_SEED,
             rival_exclude: dict | None = None) -> Evaluation:
    # df con target, prediccion, rivales y columnas de tramo, devuelve un Evaluation con to_dict
    tramos = TRAMOS if tramos is None else tramos
    rival_exclude = RIVAL_EXCLUDE if rival_exclude is None else rival_exclude
    y_all = df[target].to_numpy(float)
    p_all = df[pred].to_numpy(float)
    keep = np.isfinite(y_all) & np.isfinite(p_all)
    d = df.loc[keep]
    y, p = y_all[keep], p_all[keep]
    codes, uniq = pd.factorize(d[block], sort=True)
    nb = len(uniq)
    W = boot_weights(nb, n_boot, seed) if nb >= 5 else None
    rivals = list(rivals)
    if "p_mid" in rivals and "spread_rel" in d.columns:
        d = d.assign(p_mid_liquido=d["p_mid"].where(d["spread_rel"] <= LIQUID_SPREAD))
        rivals.append("p_mid_liquido")
    rv = {}
    for k in rivals:
        if k not in d.columns:
            continue
        r = d[k].to_numpy(float)
        ok = np.isfinite(r)
        ex = rival_exclude.get(k.replace("_liquido", ""))
        if ex is not None and ex in d.columns:
            ok &= ~d[ex].fillna(False).to_numpy(bool)
        rv[k] = (r, ok)
    ecm, r2, mejora, sesgo, pareado = _core(y, p, rv, codes, nb, W, n_boot, seed)
    cal = calibration(p, y, codes, nb, W)
    cb = pd.DataFrame()
    if {"bid_s", "ask_s"} <= set(d.columns):
        cb = cheap_rich(p, y, d["bid_s"].to_numpy(float), d["ask_s"].to_numpy(float), codes, nb, W)

    rows = []
    for name, (col, edges, labels) in tramos.items():
        if col not in d.columns:
            continue
        lv = pd.cut(d[col].to_numpy(float), edges, labels=labels)
        for lab in labels:
            m = np.asarray(lv == lab)
            if m.sum() < MIN_ROWS_PAIRED:
                continue
            sub = {k: (r[m], ok[m]) for k, (r, ok) in rv.items() if ok[m].sum() >= MIN_ROWS_PAIRED}
            e, r2_t, mj, sg, _ = _core(y[m], p[m], sub, codes[m], nb, W, n_boot, seed, paired=False)
            row = {"tramo": name, "nivel": lab, "n": int(m.sum()), "ecm_modelo": e["modelo"].point,
                   "sesgo_modelo": sg["modelo"].point}
            for k in sub:
                row[f"mejora_{k}"] = mj[k].point
                row[f"mejora_{k}_bajo"] = mj[k].low
                row[f"mejora_{k}_alto"] = mj[k].high
                row[f"sesgo_{k}"] = sg[k].point
            rows.append(row)
    return Evaluation(n_filas=int(keep.sum()), n_vencimientos=nb, ecm=ecm, r2=r2, mejora=mejora, sesgo=sesgo,
                      pareado=pareado, calibracion=cal, tramos=pd.DataFrame(rows), cara_barata=cb)
