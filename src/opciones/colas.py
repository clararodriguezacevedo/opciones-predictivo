# Capa de precio entre la vol predicha y el precio sobre spot, con colas y convexidad
# recibe el log de la vol efectiva (y opcionalmente su dispersion) y las columnas del contrato
# columnas que usa, strike, spot, T, r, es_call, otm, date, expiration, reporte_en_plazo_prev, y (solo en fit)
# Calls y puts siempre juntos en lo que se ajusta en train, separar por tipo copia el drift

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.interpolate import BSpline
from scipy.optimize import least_squares
from scipy.special import ndtr, roots_hermitenorm
from scipy.stats import gamma as gamma_dist
from sklearn.isotonic import IsotonicRegression

from opciones import pricing

TRADING_DAYS = 252
DAYS_YEAR = 365.0


# targets y bases del modelo de vol

def vol_base(df: pd.DataFrame, base: str) -> np.ndarray:
    hv = df["log_hv"].to_numpy(float)
    iv = df["log_iv_atm_prev"].to_numpy(float)
    iv = np.where(np.isfinite(iv), iv, hv)
    return {"hv": hv, "iv": iv, "blend": 0.5 * (iv + hv)}[base]


def business_days(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    # dias habiles y no habiles en (date, expiration], sin feriados
    d = df["date"].to_numpy().astype("datetime64[D]")
    e = df["expiration"].to_numpy().astype("datetime64[D]")
    n_bd = np.busday_count(d + 1, e + 1).astype(float)
    n_cal = (e - d).astype(float)
    return n_bd, n_cal - n_bd


def eff_days(df: pd.DataFrame, kind: str) -> np.ndarray | None:
    n_bd, n_nb = business_days(df)
    if kind == "bd":
        return n_bd
    if kind == "bd02":
        return n_bd + 0.2 * n_nb
    return None


def time_adj(df: pd.DataFrame, kind: str) -> np.ndarray:
    # termino en log que lleva la vol por dia efectivo a vol de calendario para BS con T de 365
    n_eff = eff_days(df, kind)
    if n_eff is None:
        return np.zeros(len(df))
    with np.errstate(divide="ignore", invalid="ignore"):
        return 0.5 * np.log(np.maximum(n_eff, 1.0) / (TRADING_DAYS * df["T"].to_numpy(float)))


def vol_target(df: pd.DataFrame, base: str, kind: str = "log") -> np.ndarray:
    # log rv sobre base, o su cuadrado (var), o sin log (lin), o por dia efectivo (bd, bd02)
    rv = df["rv_hasta_venc"].to_numpy(float)
    with np.errstate(invalid="ignore", divide="ignore"):
        lz = np.log(rv) - vol_base(df, base)
        if kind in ("bd", "bd02"):
            n_bd, _ = business_days(df)
            lz = lz + 0.5 * np.log(n_bd / eff_days(df, kind))
    lz = np.where(rv > 0, lz, np.nan)
    if kind == "var":
        return np.exp(2 * lz)
    if kind == "lin":
        return np.exp(lz)
    return lz


def to_log_sigma(pred: np.ndarray, kind: str = "log") -> np.ndarray:
    # prediccion del modelo a log de la vol relativa a la base
    pred = np.asarray(pred, float)
    if kind == "var":
        return 0.5 * np.log(np.maximum(pred, 1e-4))
    if kind == "lin":
        return np.log(np.maximum(pred, 1e-2))
    return pred


def sample_weights(df: pd.DataFrame, log_base: np.ndarray, kind: str | None) -> np.ndarray | None:
    # pesos por sensibilidad del precio al log de la vol (vega por sigma), o su cuadrado
    if kind is None:
        return None
    s = np.exp(log_base)
    k, T = moneyness_k(df), df["T"].to_numpy(float)
    w = pricing.bs_vega(1.0, k, T, df["r"].to_numpy(float), 0.0, s) * s
    if kind.startswith("vega") and kind != "vega":
        w = w ** float(kind[4:].replace("_", "."))
    w = np.where(np.isfinite(w), w, 0.0)
    w = np.maximum(w, 1e-3 * np.mean(w))
    return w / w.mean()


def predict_chunks(est, X: pd.DataFrame, size: int = 1_000_000) -> np.ndarray:
    return np.concatenate([est.predict(X.iloc[i:i + size]) for i in range(0, len(X), size)]) if len(X) else np.array([])


# valuacion

def moneyness_k(df: pd.DataFrame) -> np.ndarray:
    return df["strike"].to_numpy(float) / df["spot"].to_numpy(float)


def contract(df: pd.DataFrame) -> dict:
    return {"k": moneyness_k(df), "T": df["T"].to_numpy(float), "r": df["r"].to_numpy(float),
            "call": df["es_call"].to_numpy(float) > 0.5}


def bs(c: dict, sigma, r=None) -> np.ndarray:
    # BS sobre spot, r opcional para la compensacion de saltos
    k, T = c["k"], c["T"]
    r = c["r"] if r is None else r
    sigma = np.maximum(np.asarray(sigma, float), 1e-4)
    vt = sigma * np.sqrt(T)
    with np.errstate(divide="ignore", invalid="ignore"):
        d1 = (-np.log(k) + (r + 0.5 * sigma ** 2) * T) / vt
    d2 = d1 - vt
    dk = k * np.exp(-c["r"] * T)
    fwd = np.exp((r - c["r"]) * T)
    call = fwd * ndtr(d1) - dk * ndtr(d2)
    put = dk * ndtr(-d2) - fwd * ndtr(-d1)
    return np.where(c["call"], call, put)


def price_lognormal_vol(c: dict, ls, s, n: int = 9) -> np.ndarray:
    # E[BS(sigma)] con log sigma normal de media ls y desvio s, cuadratura de Gauss Hermite
    x, w = roots_hermitenorm(n)
    w = w / w.sum()
    s = np.broadcast_to(np.asarray(s, float), np.shape(ls))
    return sum(wi * bs(c, np.exp(ls + s * xi)) for xi, wi in zip(x, w))


def price_student(c: dict, ls, nu, n: int = 24) -> np.ndarray:
    # retornos t de Student de varianza sigma^2 como mezcla de normales, V inversa gamma con media 1
    nu = max(float(nu), 2.05)
    q = (np.arange(n) + 0.5) / n
    g = gamma_dist.ppf(q, nu / 2, scale=2 / nu)
    v = (nu - 2) / nu / g
    v = v / v.mean()
    sig = np.exp(np.asarray(ls, float))
    return sum(bs(c, sig * np.sqrt(vi)) for vi in v) / n


def price_two_regimes(c: dict, ls, p, ratio) -> np.ndarray:
    # mezcla de dos lognormales con la misma varianza total, prob p de regimen de vol alta (ratio veces la baja)
    p = np.clip(np.asarray(p, float), 0.0, 0.999)
    lo2 = 1.0 / (1 - p + p * ratio ** 2)
    sig = np.exp(np.asarray(ls, float))
    return (1 - p) * bs(c, sig * np.sqrt(lo2)) + p * bs(c, sig * ratio * np.sqrt(lo2))


def price_merton(c: dict, ls, lam, delta, mu=0.0, rep=None, rep_n=0.0, rep_delta=None, n_max: int = 6):
    # Merton con varianza total fija, intensidad lam por anio mas rep_n saltos esperados si hay reporte en plazo
    # el reporte tiene su propio desvio rep_delta, la difusion se queda con el resto de la varianza
    T = c["T"]
    sig2 = np.exp(2 * np.asarray(ls, float))
    m = lam * T
    rep_delta = delta if rep_delta is None else rep_delta
    if rep is not None:
        rep = np.nan_to_num(np.asarray(rep, float))
        m_rep = rep_n * rep
    else:
        m_rep = np.zeros_like(T)
    m_tot = m + m_rep
    with np.errstate(divide="ignore", invalid="ignore"):
        dj2 = np.where(m_tot > 0, (m * delta ** 2 + m_rep * rep_delta ** 2) / np.maximum(m_tot, 1e-12), delta ** 2)
    jump_var = m_tot * (mu ** 2 + dj2) / T
    sd2 = np.maximum(sig2 - jump_var, 0.05 * sig2)
    kappa = np.exp(mu + 0.5 * dj2) - 1
    out = np.zeros_like(T)
    # bs descuenta con r y deriva con rj, entonces los pesos son Poisson de media m_tot
    pois = np.exp(-m_tot)
    lt = m_tot
    for j in range(n_max + 1):
        if j > 0:
            pois = pois * lt / j
        sj = np.sqrt(sd2 + j * dj2 / T)
        rj = c["r"] - m_tot * kappa / T + j * np.log1p(kappa) / T
        out = out + pois * bs(c, sj, rj)
    return out


def spline_basis(x, knots_q, lo=None, hi=None, degree: int = 3) -> tuple[np.ndarray, dict]:
    # base de B splines con nodos en los cuantiles dados (o fijos), x fuera de rango se recorta
    x = np.asarray(x, float)
    if isinstance(knots_q, dict):
        spec = knots_q
    else:
        fin = x[np.isfinite(x)]
        inner = np.quantile(fin, knots_q)
        spec = {"inner": inner, "lo": float(np.min(fin)) if lo is None else lo,
                "hi": float(np.max(fin)) if hi is None else hi, "degree": degree}
    t = np.r_[[spec["lo"]] * (spec["degree"] + 1), spec["inner"], [spec["hi"]] * (spec["degree"] + 1)]
    xc = np.clip(np.nan_to_num(x, nan=float(np.median(spec["inner"]))), spec["lo"], spec["hi"] - 1e-9)
    b = BSpline.design_matrix(xc, t, spec["degree"]).toarray()
    return b, spec


def bin_basis(x, edges) -> np.ndarray:
    idx = np.digitize(np.nan_to_num(np.asarray(x, float)), edges[1:-1])
    out = np.zeros((len(idx), len(edges) - 1))
    out[np.arange(len(idx)), idx] = 1.0
    return out


class PriceLayer:
    # distribucion (bs, gh, t, mix, merton), tiempo (cal o bd), corrimiento de vol suave, factor suave, isotonica
    def __init__(self, dist="bs", tiempo="cal", s_scale=1.0, s_const=None, nu=8.0, mix_p=0.1, mix_ratio=2.0,
                 lam=0.0, delta=0.1, mu=0.0, rep_n=0.0, rep_delta=0.08, salto_escala=1.0, shift=None, factor=None, recal=None,
                 factor_fit="ls", ridge=1e-3, n_shift_fit=300_000, seed=42):
        self.__dict__.update(locals())
        del self.__dict__["self"]

    # variables de los tramos
    def _x(self, df, ls, var):
        otm = df["otm"].to_numpy(float)
        if var == "otm":
            return otm
        if var == "z":
            return otm / (np.exp(ls) * np.sqrt(df["T"].to_numpy(float)))
        if var == "T":
            return df["T"].to_numpy(float)
        raise ValueError(var)

    def _mask(self, df, spec):
        # el factor solo actua desde min_otm hacia afuera, el resto queda en 1
        m = spec.get("min_otm")
        return None if m is None else df["otm"].to_numpy(float) >= m

    def _basis(self, df, ls, spec, state=None):
        # spec, {"var": "otm"|"z", "kind": "bins"|"spline", "n": nodos o tramos, "plazo": 0|n tramos de T}
        x = self._x(df, ls, spec["var"])
        if spec["kind"] == "bins":
            if state is None:
                q = np.quantile(x[np.isfinite(x)], np.linspace(0, 1, spec["n"] + 1)[1:-1]) if spec.get("cuantiles") \
                    else np.asarray(spec["edges"], float)[1:-1]
                state = {"edges": np.r_[-np.inf, q, np.inf]}
            b = bin_basis(x, state["edges"])
        else:
            if state is None:
                state = {}
                b, state["sp"] = spline_basis(x, np.linspace(0, 1, spec["n"] + 2)[1:-1])
            else:
                b, _ = spline_basis(x, state["sp"])
        nt = spec.get("plazo", 0)
        if nt and spec.get("fit") == "match":
            T = df["T"].to_numpy(float)
            if "tq" not in state:
                state["tq"] = np.r_[-np.inf, np.quantile(T, np.linspace(0, 1, nt + 1)[1:-1]), np.inf]
            bt = bin_basis(T, state["tq"])
            b = (b[:, :, None] * bt[:, None, :]).reshape(len(b), -1)
        elif nt:
            T = df["T"].to_numpy(float)
            if "tsp" not in state:
                bt, state["tsp"] = spline_basis(T, np.linspace(0, 1, nt + 1)[1:-1], degree=1)
            else:
                bt, _ = spline_basis(T, state["tsp"])
            b = (b[:, :, None] * bt[:, None, :]).reshape(len(b), -1)
        return b, state

    def _sigma_ls(self, df, ls):
        ls = np.asarray(ls, float)
        if self.dist == "salto":
            # ls es la vol de difusion por dia habil sin el dia de reporte, se suma el salto esperado
            n_bd, _ = business_days(df)
            p, d2 = self._salto(df)
            var = np.exp(2 * ls) * np.maximum(n_bd - p, 1.0) / TRADING_DAYS + p * d2
            return 0.5 * np.log(var / df["T"].to_numpy(float))
        if self.tiempo != "cal":
            ls = ls + time_adj(df, self.tiempo)
        return ls

    def _dist_price(self, df, ls, s2=None):
        c = contract(df)
        if self.dist == "bs":
            return bs(c, np.exp(ls))
        if self.dist == "gh":
            s = np.sqrt(np.maximum(np.asarray(s2, float), 0.0)) * self.s_scale if self.s_const is None \
                else self.s_const
            return price_lognormal_vol(c, ls, s)
        if self.dist == "t":
            return price_student(c, ls, self.nu)
        if self.dist == "mix":
            return price_two_regimes(c, ls, self.mix_p, self.mix_ratio)
        if self.dist == "salto":
            p, d2 = self._salto(df)
            return price_merton(c, ls, 0.0, 0.1, 0.0, np.ones(len(df)), p, np.sqrt(np.maximum(d2, 1e-8)))
        if self.dist == "merton":
            rep = df["reporte_en_plazo_prev"].to_numpy(float) if self.rep_n else None
            return price_merton(c, ls, self.lam, self.delta, self.mu, rep, self.rep_n, self.rep_delta)
        raise ValueError(self.dist)

    def _salto(self, df):
        # probabilidad de salto de reporte en el plazo y su tamanio al cuadrado esperado, escalado por salto_escala
        p = np.clip(np.nan_to_num(df["p_salto"].to_numpy(float)), 0.0, 0.999)
        d2 = np.nan_to_num(df["d2_salto"].to_numpy(float)) * self.salto_escala
        return p, d2

    def _shifted(self, df, ls, beta):
        if self.shift is None or beta is None:
            return ls
        b, _ = self._basis(df, ls, self.shift, self.shift_state)
        return ls + b @ beta

    def _raw(self, df, ls, s2=None):
        ls = self._sigma_ls(df, ls)
        ls = self._shifted(df, ls, getattr(self, "beta_shift", None))
        return self._dist_price(df, ls, s2), ls

    def fit(self, df, ls, s2=None):
        y = df["y"].to_numpy(float)
        ok = np.isfinite(y) & np.isfinite(np.asarray(ls, float))
        df, ls, y = df.loc[ok].reset_index(drop=True), np.asarray(ls, float)[ok], y[ok]
        s2 = None if s2 is None else np.asarray(s2, float)[ok]
        self.beta_shift = None
        if self.shift is not None:
            self._fit_shift(df, ls, s2, y)
        p, ls_eff = self._raw(df, ls, s2)
        self.beta_factor = None
        if self.factor is not None:
            mk = self._mask(df, self.factor)
            sub = slice(None) if mk is None else mk
            b, self.factor_state = self._basis(df.loc[sub] if mk is not None else df, ls_eff[sub], self.factor)
            yb, pb = y[sub], p[sub]
            if self.factor_fit == "ratio":
                num, den = b.T @ yb, b.T @ pb
                ratio = np.where(den > 0, num / np.maximum(den, 1e-12), 1.0)
                self.beta_factor = np.clip(1 + self.factor.get("shrink", 1.0) * (ratio - 1), 0.3, 3.0)
            else:
                xp = b * pb[:, None]
                a = xp.T @ xp
                lam = self.ridge * np.trace(a) / len(a)
                # ridge hacia factor 1, no hacia 0
                target = xp.T @ yb + lam * np.ones(len(a))
                self.beta_factor = np.clip(np.linalg.solve(a + lam * np.eye(len(a)), target), 0.2, 5.0)
            p = self._apply_factor(df, ls_eff, p)
        self.iso = None
        if self.recal == "iso":
            self.iso = IsotonicRegression(out_of_bounds="clip", y_min=0.0).fit(p, y)
        elif self.recal == "decil":
            self.dec_edges = np.r_[-np.inf, np.quantile(p, np.linspace(0, 1, 11)[1:-1]), np.inf]
            b = bin_basis(p, self.dec_edges)
            self.dec_beta = np.clip((b.T @ (p * y)) / np.maximum(b.T @ (p * p), 1e-12), 0.3, 3.0)
        return self

    def _fit_shift(self, df, ls, s2, y):
        rng = np.random.default_rng(self.seed)
        idx = rng.choice(len(df), min(self.n_shift_fit, len(df)), replace=False)
        d, l0, yy = df.iloc[idx].reset_index(drop=True), self._sigma_ls(df.iloc[idx], ls[idx]), y[idx]
        s = None if s2 is None else s2[idx]
        b, self.shift_state = self._basis(d, l0, self.shift)
        if self.shift.get("fit") == "match":
            self.beta_shift = self._match_shift(d, l0, s, yy, b)
            return
        scale = np.sqrt(np.mean(yy ** 2))

        def resid(beta):
            return (self._dist_price(d, l0 + b @ beta, s) - yy) / scale

        sol = least_squares(resid, np.zeros(b.shape[1]), bounds=(-1.5, 1.5), method="trf", x_scale=0.1,
                            max_nfev=60)
        self.beta_shift = sol.x

    def _apply_factor(self, df, ls_eff, p):
        b, _ = self._basis(df, ls_eff, self.factor, self.factor_state)
        f = b @ self.beta_factor
        mk = self._mask(df, self.factor)
        return p * (f if mk is None else np.where(mk, f, 1.0))

    def _match_shift(self, d, l0, s, yy, b):
        # vol efectiva por celda, corrimiento del log de la vol que iguala la suma de precios con la de pagos
        # es una sonrisa aprendida, celdas con pocas filas quedan en 0
        cell, nc = b.argmax(1), b.shape[1]
        cnt = np.bincount(cell, minlength=nc)
        sy = np.bincount(cell, yy, nc)
        lo, hi = np.full(nc, -1.5), np.full(nc, 1.5)
        for _ in range(22):
            mid = 0.5 * (lo + hi)
            sp = np.bincount(cell, np.nan_to_num(self._dist_price(d, l0 + mid[cell], s)), nc)
            up = sp > sy
            hi, lo = np.where(up, mid, hi), np.where(up, lo, mid)
        beta = 0.5 * (lo + hi) * self.shift.get("shrink", 1.0)
        return np.where(cnt >= self.shift.get("min_n", 500), beta, 0.0)

    def predict(self, df, ls, s2=None) -> np.ndarray:
        p, ls_eff = self._raw(df, ls, s2)
        if self.beta_factor is not None:
            p = self._apply_factor(df, ls_eff, p)
        if self.iso is not None:
            p = np.where(np.isfinite(p), self.iso.predict(np.nan_to_num(p)), np.nan)
        elif self.recal == "decil":
            p = p * (bin_basis(p, self.dec_edges) @ self.dec_beta)
        return p

    def state(self) -> dict:
        out = {k: v for k, v in self.__dict__.items() if k in (
            "dist", "tiempo", "s_scale", "s_const", "nu", "mix_p", "mix_ratio", "lam", "delta", "mu", "rep_n",
            "rep_delta", "salto_escala", "shift", "factor", "recal", "factor_fit", "ridge")}
        for k in ("beta_shift", "beta_factor"):
            v = getattr(self, k, None)
            out[k] = None if v is None else np.round(v, 4).tolist()
        return out


OTM_EDGES = [-np.inf, -0.10, -0.03, 0.03, 0.10, 0.20, np.inf]
POOLED = {"var": "otm", "kind": "bins", "edges": OTM_EDGES}


def pooled_layer() -> PriceLayer:
    # la correccion pooled por tramo de moneyness del punto de partida (ratio de sumas)
    return PriceLayer(factor=POOLED, factor_fit="ratio")
