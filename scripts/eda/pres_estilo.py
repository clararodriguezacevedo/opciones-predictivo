# Estilo de las figuras de la presentacion, paleta sobria, 16:9, PNG a 200 dpi y SVG
# Colores por concepto, iguales en todas las figuras (mercado azul, BS terracota, pago real carbon)

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from opciones import paths  # noqa: E402

FIG_DIR = paths.ROOT / "reports" / "figures" / "presentacion"
DATA_DIR = FIG_DIR / "datos"
SEED = 42

# paleta
TINTA = "#1F2933"
GRIS = "#7B8794"
GRIS_CLARO = "#D9DEE5"
FONDO_SUAVE = "#F3F5F8"
MERCADO = "#2F5D8A"
BS = "#C8553D"
PAGO = "#33373D"
REALIZADA = "#33373D"
ACENTO = "#E0A100"
VERDE = "#3F8F6B"
TRAIN = "#A9BCD0"
VALIDA = "#2F5D8A"
TEST = "#C8553D"

ANCHO, ALTO = 13.333, 7.5

plt.rcParams.update({
    "font.family": "Segoe UI",
    "font.size": 17,
    "axes.titlesize": 22,
    "axes.titleweight": "bold",
    "axes.titlelocation": "left",
    "axes.titlepad": 14,
    "axes.labelsize": 17,
    "axes.labelcolor": TINTA,
    "axes.edgecolor": GRIS,
    "axes.linewidth": 1.0,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": False,
    "xtick.color": GRIS,
    "ytick.color": GRIS,
    "xtick.labelcolor": TINTA,
    "ytick.labelcolor": TINTA,
    "xtick.labelsize": 15,
    "ytick.labelsize": 15,
    "legend.frameon": False,
    "legend.fontsize": 15,
    "text.color": TINTA,
    "figure.facecolor": "white",
    "savefig.facecolor": "white",
    "svg.fonttype": "none",
})


def figura(nrows: int = 1, ncols: int = 1, **kw):
    return plt.subplots(nrows, ncols, figsize=(ANCHO, ALTO), **kw)


def titulo(fig, texto: str, sub: str | None = None) -> None:
    # titular de la figura arriba a la izquierda, el mensaje en pocas palabras
    fig.text(0.035, 0.955, texto, fontsize=26, fontweight="bold", color=TINTA, va="top", ha="left")
    if sub:
        fig.text(0.035, 0.885, sub, fontsize=16, color=GRIS, va="top", ha="left")


def fuente(fig, texto: str) -> None:
    fig.text(0.035, 0.02, texto, fontsize=11, color=GRIS, va="bottom", ha="left")


def guardar(fig, nombre: str, rect=(0.035, 0.06, 0.975, 0.83)) -> Path:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    if rect is not None:
        fig.tight_layout(rect=rect)
    png = FIG_DIR / f"{nombre}.png"
    fig.savefig(png, dpi=200)
    fig.savefig(FIG_DIR / f"{nombre}.svg")
    plt.close(fig)
    return png


def tabla(nombre: str):
    import pandas as pd
    return pd.read_csv(DATA_DIR / f"{nombre}.csv")


def guardar_tabla(df, nombre: str) -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(DATA_DIR / f"{nombre}.csv", index=False, float_format="%.6g")
