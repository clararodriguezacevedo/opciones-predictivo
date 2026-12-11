# Figuras del reporte de familias, curvas parciales del mejor GAM y resultados por fold
# Uso
#   .venv/Scripts/python scripts/sel_familias_fig.py gam --fold f7
#   .venv/Scripts/python scripts/sel_familias_fig.py folds --modelos hgb_ref gam mlp et

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import sel_familias as sf  # noqa: E402
from opciones import paths, tracking  # noqa: E402

FIG = paths.ROOT / "reports" / "figures" / "modelos"
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
LABELS = {"log_moneyness": "log K/S", "T": "plazo (años)", "log_iv_hv_prev": "log IV/HV anterior",
          "log_hv": "log HV", "otm": "fuera del dinero", "log_ivatm_hv_prev": "log IV ATM/HV anterior",
          "mny_hv": "log K/S sobre HV raíz T", "sonrisa_prev": "sonrisa anterior", "rev_iv_prev": "reversión IV",
          "enc_mid_12m_prev": "sobreprima 12 meses", "frec_saltos_prev": "frecuencia de saltos",
          "volvol_prev": "vol de la vol", "log_spot": "log spot", "skew_prev": "skew anterior",
          "dias_hasta_reporte_prev": "días hasta reporte", "spread_atm_prev": "spread ATM"}


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(INK2)
    ax.tick_params(colors=INK2, labelsize=8)
    ax.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def gam_curves(r, fold: str, fam: str) -> None:
    p = sf.best_params(fam)
    X, atr = sf.load_train(fold)
    z = atr["z"].to_numpy(float)
    ok = np.isfinite(z)
    model = sf.build(fam, p, final=True).fit(X[ok], z[ok])
    med = np.nanmedian(X[:200_000], axis=0)
    feats = sf.FEATS
    effects = {}
    for j, name in enumerate(feats):
        if name in sf.BINARY:
            continue
        lo, hi = np.nanpercentile(X[:200_000, j], [2, 98])
        grid = np.linspace(lo, hi, 60)
        B = np.tile(med, (len(grid), 1)).astype(np.float32)
        B[:, j] = grid
        # las features que se derivan de otras se mueven juntas para que la curva tenga sentido
        if name == "log_moneyness":
            B[:, feats.index("otm")] = np.abs(grid)
        pred = model.predict(B)
        effects[name] = (grid, pred - pred.mean())
    rng = {k: v[1].max() - v[1].min() for k, v in effects.items()}
    top = sorted(rng, key=rng.get, reverse=True)[:9]
    fig, axes = plt.subplots(3, 3, figsize=(10, 8), sharey=True)
    for ax, name in zip(axes.ravel(), top):
        g, e = effects[name]
        ax.plot(g, e, color=SERIES[0], linewidth=2)
        ax.axhline(0, color=INK2, linewidth=0.8)
        ax.set_title(LABELS.get(name, name), fontsize=9, color=INK)
        style(ax)
    for ax in axes[:, 0]:
        ax.set_ylabel("efecto en log(rv / base)", fontsize=8, color=INK2)
    fig.suptitle(f"GAM, efecto parcial de las 9 features con más rango (resto en la mediana, train de {fold})",
                 fontsize=10, color=INK)
    fig.tight_layout()
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / "familias_gam_parciales.png", dpi=150)
    plt.close(fig)
    # interaccion moneyness por plazo, puts y calls
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    jm, jt, jc = feats.index("log_moneyness"), feats.index("T"), feats.index("es_call")
    grid = np.linspace(-0.3, 0.3, 61)
    for ax, call, title in zip(axes, (0.0, 1.0), ("puts", "calls")):
        for i, dias in enumerate((10, 30, 55)):
            B = np.tile(med, (len(grid), 1)).astype(np.float32)
            B[:, jm], B[:, feats.index("otm")], B[:, jt], B[:, jc] = grid, np.abs(grid), dias / 365, call
            ax.plot(grid, model.predict(B), color=SERIES[i], linewidth=2, label=f"{dias} días")
            ax.annotate(f"{dias} d", (grid[-1], model.predict(B[-1:])[0]), fontsize=8, color=INK2,
                        xytext=(3, 0), textcoords="offset points", va="center")
        ax.set_title(title, fontsize=10, color=INK)
        ax.set_xlabel("log K/S", fontsize=9, color=INK2)
        style(ax)
    axes[0].set_ylabel("log(rv / base) predicho", fontsize=9, color=INK2)
    axes[1].legend(frameon=False, fontsize=8)
    fig.suptitle("GAM, sonrisa de la vol efectiva por plazo (resto en la mediana)", fontsize=10, color=INK)
    fig.tight_layout()
    fig.savefig(FIG / "familias_gam_mny_T.png", dpi=150)
    plt.close(fig)
    r.log_metrics(params=p, top=top, rango={k: float(rng[k]) for k in top})
    print("top", top)


def folds_fig(r, models) -> None:
    rows = []
    for m in models:
        f = sf.OUT / f"familias_confirmacion_{m}.csv"
        if f.exists():
            rows.append(pd.read_csv(f))
    ens = sf.OUT / "familias_ensambles.csv"
    if ens.exists():
        e = pd.read_csv(ens)
        rows.append(e[e["modelo"].isin(models)])
    d = pd.concat(rows)
    d = d[d["modelo"].isin(models)]
    fig, ax = plt.subplots(figsize=(10, 4.5))
    n = len(models)
    for i, m in enumerate(models):
        s = d[d["modelo"] == m].set_index("fold").reindex(sf.FOLDS)
        x = np.arange(7) + (i - (n - 1) / 2) * 0.8 / n
        ax.bar(x, s["mejora_p_bs_hv"] * 100, width=0.8 / n * 0.9, color=SERIES[i % len(SERIES)], label=m)
    ax.set_xticks(np.arange(7), [f + (" (confirmación)" if f == "f7" else "") for f in sf.FOLDS])
    ax.set_ylabel("mejora sobre BS con HV (%)", fontsize=9, color=INK2)
    ax.axhline(0, color=INK2, linewidth=0.8)
    style(ax)
    ax.legend(frameon=False, fontsize=8, ncol=min(n, 4))
    ax.set_title("Mejora en ECM de pago/S sobre BS con HV por fold, validación completa", fontsize=10, color=INK)
    fig.tight_layout()
    fig.savefig(FIG / "familias_folds.png", dpi=150)
    plt.close(fig)
    r.log_metrics(modelos=models)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("etapa", choices=["gam", "folds"])
    ap.add_argument("--fold", default="f7")
    ap.add_argument("--fam", default="gamh")
    ap.add_argument("--modelos", nargs="+", default=["hgb_ref", "gam", "mlp", "et"])
    a = ap.parse_args()
    with tracking.run(f"familias_fig_{a.etapa}", params=vars(a)) as r:
        if a.etapa == "gam":
            gam_curves(r, a.fold, a.fam)
        else:
            folds_fig(r, a.modelos)


if __name__ == "__main__":
    main()
