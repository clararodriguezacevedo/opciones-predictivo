# Estimadores de las familias que no son boosting, todos con fit(X, z) y predict(X) sobre arrays float32 con NaN
# z es log(rv / base), la valuacion con BS y la cola van en sel_familias.py

import copy
import time

import numpy as np
from scipy import linalg
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor
from sklearn.linear_model import ElasticNet, HuberRegressor, Lasso
from sklearn.neighbors import KNeighborsRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import PowerTransformer, QuantileTransformer, SplineTransformer

SEED = 42
CHUNK = 100_000


class Prep:
    # winsoriza en p0.1 y p99.9 del train, imputa la mediana, agrega indicadores de faltante y transforma
    # transform en quantile (uniforme), normal (cuantiles a normal), yeo, std o ninguna
    def __init__(self, transform="std", indicators=True, binary=()):
        self.transform, self.indicators, self.binary = transform, indicators, set(binary)

    def fit(self, X):
        rng = np.random.default_rng(SEED)
        idx = rng.choice(len(X), min(len(X), 200_000), replace=False)
        s = X[idx].astype(float)
        self.lo = np.nanpercentile(s, 0.1, axis=0)
        self.hi = np.nanpercentile(s, 99.9, axis=0)
        self.med = np.nanmedian(s, axis=0)
        nan_rate = np.isnan(s).mean(axis=0)
        self.ind_cols = np.where(nan_rate > 0.005)[0] if self.indicators else np.array([], int)
        # un indicador por patron de faltante distinto, las iv anteriores faltan juntas
        if len(self.ind_cols):
            pats, keep = [], []
            for c in self.ind_cols:
                m = np.isnan(s[:, c])
                if not any(np.array_equal(m, p) for p in pats):
                    pats.append(m)
                    keep.append(c)
            self.ind_cols = np.array(keep, int)
        self.cont = np.array([j for j in range(X.shape[1]) if j not in self.binary], int)
        base = self._fill(s)
        self.tr = None
        if self.transform == "quantile":
            self.tr = QuantileTransformer(n_quantiles=400, subsample=200_000, random_state=SEED)
        elif self.transform == "normal":
            self.tr = QuantileTransformer(n_quantiles=400, output_distribution="normal", subsample=200_000,
                                          random_state=SEED)
        elif self.transform == "yeo":
            self.tr = PowerTransformer(method="yeo-johnson", standardize=True)
        if self.tr is not None:
            self.tr.fit(base[:, self.cont])
        else:
            self.mu = base[:, self.cont].mean(axis=0)
            self.sd = base[:, self.cont].std(axis=0) + 1e-12
        return self

    def _fill(self, X):
        X = np.clip(X, self.lo, self.hi)
        return np.where(np.isnan(X), self.med, X)

    def transform_(self, X):
        Xf = X.astype(float)
        ind = np.isnan(Xf[:, self.ind_cols]).astype(float)
        Z = self._fill(Xf)
        C = Z[:, self.cont]
        if self.tr is not None:
            C = self.tr.transform(C)
            if self.transform in ("yeo", "normal"):
                C = np.clip(C, -5, 5)
        elif self.transform == "std":
            C = np.clip((C - self.mu) / self.sd, -6, 6)
        Z[:, self.cont] = C
        return Z, ind

    def n_out(self):
        return None


def _penalty_diff2(k):
    d = np.diff(np.eye(k), n=2, axis=0)
    return d.T @ d + 1e-3 * np.eye(k)


class Gam:
    # splines por feature mas interacciones tensoriales y polinomio de grado 2, ridge por ecuaciones normales en bloques
    def __init__(self, feats, transform="quantile", knots="uniform", n_knots=8, degree=3, alpha=1.0, penal="ridge",
                 pairs=(), n_knots_int=5, poly=(), extrapolation="constant", binary=(), loss="ls", epsilon=1.35,
                 irls=3):
        self.loss, self.epsilon, self.irls = loss, epsilon, irls
        self.feats, self.transform, self.knots, self.n_knots, self.degree = feats, transform, knots, n_knots, degree
        self.alpha, self.penal, self.pairs, self.n_knots_int, self.poly = alpha, penal, pairs, n_knots_int, poly
        self.extrapolation, self.binary = extrapolation, [feats.index(b) for b in binary if b in feats]

    def _design(self, X):
        Z, ind = self.prep.transform_(X)
        blocks = [np.ones((len(Z), 1))]
        if len(self.spl_cols):
            blocks.append(self.spl.transform(Z[:, self.spl_cols]))
        blocks.append(Z[:, self.binary])
        blocks.append(ind)
        for (a, b), (sa, sb) in zip(self.pair_idx, self.pair_spl):
            ba = sa.transform(Z[:, [a]]) if sa is not None else Z[:, [a]]
            bb = sb.transform(Z[:, [b]]) if sb is not None else Z[:, [b]]
            blocks.append((ba[:, :, None] * bb[:, None, :]).reshape(len(Z), -1))
        if len(self.poly_idx):
            P = (Z[:, self.poly_idx] - self.poly_mu) / self.poly_sd
            cols = [P[:, i] * P[:, j] for i in range(P.shape[1]) for j in range(i, P.shape[1])]
            blocks.append(np.column_stack(cols))
        return np.hstack(blocks)

    def fit(self, X, z):
        self.prep = Prep(self.transform, True, self.binary).fit(X)
        rng = np.random.default_rng(SEED)
        sub = X[rng.choice(len(X), min(len(X), 200_000), replace=False)]
        Zs, _ = self.prep.transform_(sub)
        self.spl_cols = [j for j in range(X.shape[1]) if j not in self.binary]
        self.spl = SplineTransformer(n_knots=self.n_knots, degree=self.degree, knots=self.knots,
                                     extrapolation=self.extrapolation, include_bias=False).fit(Zs[:, self.spl_cols])
        self.pair_idx, self.pair_spl = [], []
        for a, b in self.pairs:
            ia, ib = self.feats.index(a), self.feats.index(b)
            self.pair_idx.append((ia, ib))
            sp = []
            for i in (ia, ib):
                if i in self.binary:
                    sp.append(None)
                else:
                    sp.append(SplineTransformer(n_knots=self.n_knots_int, degree=3, knots=self.knots,
                                                extrapolation="constant", include_bias=True).fit(Zs[:, [i]]))
            self.pair_spl.append(tuple(sp))
        self.poly_idx = [self.feats.index(p) for p in self.poly]
        if self.poly_idx:
            self.poly_mu = Zs[:, self.poly_idx].mean(axis=0)
            self.poly_sd = Zs[:, self.poly_idx].std(axis=0) + 1e-12
        P = None
        w = None
        for it in range(1 + (self.irls if self.loss == "huber" else 0)):
            G, bvec = self._accumulate(X, z, w)
            if P is None:
                P = self._penalty(G.shape[0])
            A = G + self.alpha * P
            try:
                self.coef = linalg.solve(A, bvec, assume_a="pos")
            except (linalg.LinAlgError, ValueError):
                self.coef = linalg.lstsq(A, bvec)[0]
            if self.loss == "huber":
                # IRLS de Huber, escala robusta con el MAD de los residuos
                res = z - self.predict(X)
                scale = 1.4826 * np.median(np.abs(res - np.median(res)))
                w = np.minimum(1.0, self.epsilon * scale / np.maximum(np.abs(res), 1e-12))
        return self

    def _accumulate(self, X, z, w):
        G, bvec = None, None
        for s in range(0, len(X), CHUNK):
            B = self._design(X[s:s + CHUNK])
            zz = z[s:s + CHUNK].astype(float)
            Bw = B if w is None else B * w[s:s + CHUNK, None]
            if G is None:
                G, bvec = np.zeros((B.shape[1], B.shape[1])), np.zeros(B.shape[1])
            G += Bw.T @ B
            bvec += Bw.T @ zz
        return G, bvec

    def _penalty(self, p):
        P = np.eye(p)
        P[0, 0] = 0.0
        if self.penal == "diff2" and len(self.spl_cols):
            k = self.spl.n_features_out_ // len(self.spl_cols)
            for j in range(len(self.spl_cols)):
                s0 = 1 + j * k
                P[s0:s0 + k, s0:s0 + k] = _penalty_diff2(k)
        return P

    def predict(self, X):
        out = np.empty(len(X))
        for s in range(0, len(X), CHUNK):
            out[s:s + CHUNK] = self._design(X[s:s + CHUNK]) @ self.coef
        return out


class Linear:
    # ridge, lasso, elasticnet o huber sobre features transformadas, con cuadrados y productos opcionales
    def __init__(self, feats, kind="ridge", transform="std", alpha=1.0, l1_ratio=0.5, epsilon=1.35, poly=(),
                 n_fit=1_000_000, binary=()):
        self.feats, self.kind, self.transform, self.alpha, self.l1_ratio = feats, kind, transform, alpha, l1_ratio
        self.epsilon, self.poly, self.n_fit = epsilon, poly, n_fit
        self.binary = [feats.index(b) for b in binary if b in feats]

    def _design(self, X):
        Z, ind = self.prep.transform_(X)
        blocks = [Z, ind]
        if len(self.poly_idx):
            P = (Z[:, self.poly_idx] - self.poly_mu) / self.poly_sd
            blocks.append(np.column_stack([P[:, i] * P[:, j] for i in range(P.shape[1])
                                           for j in range(i, P.shape[1])]))
        D = np.hstack(blocks)
        return (D - self.mu) / self.sd if hasattr(self, "mu") else D

    def fit(self, X, z):
        self.prep = Prep(self.transform, True, self.binary).fit(X)
        self.poly_idx = [self.feats.index(p) for p in self.poly]
        if self.poly_idx:
            Zs, _ = self.prep.transform_(X[:200_000])
            self.poly_mu = Zs[:, self.poly_idx].mean(axis=0)
            self.poly_sd = Zs[:, self.poly_idx].std(axis=0) + 1e-12
        rng = np.random.default_rng(SEED)
        idx = np.sort(rng.choice(len(X), min(len(X), self.n_fit), replace=False))
        D = self._design(X[idx])
        self.mu, self.sd = D.mean(axis=0), D.std(axis=0) + 1e-9
        D = (D - self.mu) / self.sd
        zz = z[idx].astype(float)
        if self.kind == "ridge":
            Dc = np.hstack([np.ones((len(D), 1)), D])
            A = Dc.T @ Dc + self.alpha * np.diag([0.0] + [1.0] * D.shape[1])
            w = linalg.solve(A, Dc.T @ zz, assume_a="pos")
            self.intercept, self.coef = w[0], w[1:]
        else:
            if self.kind == "lasso":
                m = Lasso(alpha=self.alpha, max_iter=2000, random_state=SEED)
            elif self.kind == "enet":
                m = ElasticNet(alpha=self.alpha, l1_ratio=self.l1_ratio, max_iter=2000, random_state=SEED)
            else:
                m = HuberRegressor(epsilon=self.epsilon, alpha=self.alpha, max_iter=300)
            m.fit(D, zz)
            self.intercept, self.coef = float(m.intercept_), m.coef_
        return self

    def predict(self, X):
        out = np.empty(len(X))
        for s in range(0, len(X), CHUNK):
            out[s:s + CHUNK] = self._design(X[s:s + CHUNK]) @ self.coef + self.intercept
        return out


class Mlp:
    # MLP de sklearn con partial_fit y corte temprano temporal, valida con las ultimas fechas del train
    # dates ordena el train, frac_val es la fraccion de fechas finales que se separa
    def __init__(self, feats, hidden=(64, 32), activation="relu", alpha=1e-4, lr=1e-3, batch=1024,
                 transform="normal", n_rows=300_000, max_epochs=30, patience=4, frac_val=0.1, seeds=(SEED,),
                 max_secs=600, binary=(), clip_q=0.0):
        self.clip_q = clip_q
        self.feats, self.hidden, self.activation, self.alpha, self.lr = feats, hidden, activation, alpha, lr
        self.batch, self.transform, self.n_rows, self.max_epochs = batch, transform, n_rows, max_epochs
        self.patience, self.frac_val, self.seeds, self.max_secs = patience, frac_val, seeds, max_secs
        self.binary = [feats.index(b) for b in binary if b in feats]
        self.dates = None

    def _design(self, X):
        Z, ind = self.prep.transform_(X)
        return np.hstack([Z, ind])

    def fit(self, X, z):
        dates = self.dates
        cut = np.quantile(dates.astype("int64"), 1 - self.frac_val)
        is_val = dates.astype("int64") > cut
        tr_idx, va_idx = np.where(~is_val)[0], np.where(is_val)[0]
        rng = np.random.default_rng(SEED)
        if len(tr_idx) > self.n_rows:
            tr_idx = np.sort(rng.choice(tr_idx, self.n_rows, replace=False))
        if len(va_idx) > 100_000:
            va_idx = np.sort(rng.choice(va_idx, 100_000, replace=False))
        self.prep = Prep(self.transform, True, self.binary).fit(X[tr_idx])
        Dt, Dv = self._design(X[tr_idx]), self._design(X[va_idx])
        if self.clip_q > 0:
            # recorte del target en cuantiles del train, version barata de una perdida robusta
            lo, hi = np.quantile(z[tr_idx], [self.clip_q, 1 - self.clip_q])
            z = np.clip(z, lo, hi)
        self.zmu, self.zsd = float(z[tr_idx].mean()), float(z[tr_idx].std())
        zt, zv = (z[tr_idx] - self.zmu) / self.zsd, (z[va_idx] - self.zmu) / self.zsd
        self.nets, self.epochs = [], []
        for seed in self.seeds:
            net = MLPRegressor(hidden_layer_sizes=self.hidden, activation=self.activation, alpha=self.alpha,
                               learning_rate_init=self.lr, batch_size=self.batch, random_state=seed, shuffle=True)
            best, best_net, bad, t0 = np.inf, None, 0, time.perf_counter()
            r2 = np.random.default_rng(seed)
            for ep in range(self.max_epochs):
                perm = r2.permutation(len(Dt))
                net.partial_fit(Dt[perm], zt[perm])
                v = float(np.mean((net.predict(Dv) - zv) ** 2))
                if v < best - 1e-5:
                    best, best_net, bad, best_ep = v, copy.deepcopy(net), 0, ep + 1
                else:
                    bad += 1
                if bad >= self.patience or time.perf_counter() - t0 > self.max_secs:
                    break
            self.nets.append(best_net)
            self.epochs.append(best_ep)
        return self

    def predict(self, X):
        out = np.empty(len(X))
        for s in range(0, len(X), CHUNK):
            D = self._design(X[s:s + CHUNK])
            out[s:s + CHUNK] = np.mean([n.predict(D) for n in self.nets], axis=0) * self.zsd + self.zmu
        return out


class Forest:
    # random forest o extra trees sobre features imputadas con indicadores
    def __init__(self, feats, kind="rf", n_estimators=100, max_features=0.5, min_samples_leaf=200, max_samples=0.2,
                 bootstrap=True, n_jobs=4, binary=()):
        self.feats, self.kind, self.n_estimators, self.max_features = feats, kind, n_estimators, max_features
        self.min_samples_leaf, self.max_samples, self.bootstrap, self.n_jobs = min_samples_leaf, max_samples, bootstrap, n_jobs
        self.binary = [feats.index(b) for b in binary if b in feats]

    def _design(self, X):
        Z, ind = self.prep.transform_(X)
        return np.hstack([Z, ind]).astype(np.float32)

    def fit(self, X, z):
        self.prep = Prep("none", True, self.binary).fit(X)
        cls = RandomForestRegressor if self.kind == "rf" else ExtraTreesRegressor
        boot = True if self.kind == "rf" else self.bootstrap
        self.m = cls(n_estimators=self.n_estimators, max_features=self.max_features,
                     min_samples_leaf=self.min_samples_leaf, max_samples=self.max_samples if boot else None,
                     bootstrap=boot, n_jobs=self.n_jobs, random_state=SEED)
        self.m.fit(self._design(X), z)
        return self

    def predict(self, X):
        out = np.empty(len(X))
        for s in range(0, len(X), 4 * CHUNK):
            out[s:s + 4 * CHUNK] = self.m.predict(self._design(X[s:s + 4 * CHUNK]))
        return out


class Knn:
    # vecinos sobre pocas features estandarizadas con pesos por feature
    def __init__(self, feats, cols=(), weights=None, k=100, weighting="uniform", n_fit=300_000, n_jobs=4):
        self.feats, self.cols, self.k, self.weighting, self.n_fit, self.n_jobs = feats, cols, k, weighting, n_fit, n_jobs
        self.w = np.asarray(weights if weights is not None else [1.0] * len(cols), float)

    def _design(self, X):
        Z = X[:, self.idx].astype(float)
        Z = np.where(np.isnan(Z), self.med, Z)
        return np.clip((Z - self.mu) / self.sd, -5, 5) * self.w

    def fit(self, X, z):
        self.idx = [self.feats.index(c) for c in self.cols]
        rng = np.random.default_rng(SEED)
        sel = np.sort(rng.choice(len(X), min(len(X), self.n_fit), replace=False))
        Z = X[sel][:, self.idx].astype(float)
        self.med = np.nanmedian(Z, axis=0)
        Z = np.where(np.isnan(Z), self.med, Z)
        self.mu, self.sd = Z.mean(axis=0), Z.std(axis=0) + 1e-12
        self.m = KNeighborsRegressor(n_neighbors=self.k, weights=self.weighting, algorithm="kd_tree", leaf_size=60,
                                     n_jobs=self.n_jobs)
        self.m.fit(self._design(X[sel]), z[sel])
        return self

    def predict(self, X):
        out = np.empty(len(X))
        for s in range(0, len(X), 2 * CHUNK):
            out[s:s + 2 * CHUNK] = self.m.predict(self._design(X[s:s + 2 * CHUNK]))
        return out
