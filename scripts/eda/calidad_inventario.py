# Pasada por la base completa de la cadena, flags de calidad agregados por fecha y accion
# Deja la tabla fecha-accion en el cache (la usan los otros scripts de calidad) y figuras de resumen

import calidad_common as cc
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from opciones import data, tracking

COLS = ["expiration", "strike", "call_put", "bid", "ask", "vol", "delta", "gamma", "theta", "vega", "rho"]
FLAGS = ["bid0", "ask0", "ambos0", "iv_na", "cruzada", "trabada", "iv_gt3", "iv_tope", "delta_fuera",
         "delta_signo", "gamma_neg", "vega_neg", "theta_pos", "rho_signo", "griegas_cero", "venc_pasado",
         "strike_no_pos", "duplicada", "bid_no_tick5", "ask_no_tick5", "bid_no_centavo"]


def months():
    for y in cc.YEARS:
        for m in range(1, 13):
            yield pd.Timestamp(y, m, 1)


def flags(df: pd.DataFrame) -> pd.DataFrame:
    call = (df["call_put"] == "Call").to_numpy()
    bid, ask, vol = df["bid"].to_numpy(), df["ask"].to_numpy(), df["vol"].to_numpy()
    d = df["delta"].to_numpy()
    cents_b = np.round(bid * 100, 4)
    cents_a = np.round(ask * 100, 4)
    g = df[["gamma", "theta", "vega", "rho"]].to_numpy()
    f = pd.DataFrame({
        "date": df["date"].to_numpy(), "act_symbol": df["act_symbol"].to_numpy(),
        "bid0": bid <= 0, "ask0": ask <= 0, "ambos0": (bid <= 0) & (ask <= 0), "iv_na": vol < 0,
        "cruzada": bid > ask, "trabada": (bid == ask) & (bid > 0), "iv_gt3": vol > 3, "iv_tope": vol >= 5.999,
        "delta_fuera": np.abs(d) > 1, "delta_signo": np.where(call, d < 0, d > 0),
        "gamma_neg": g[:, 0] < 0, "vega_neg": g[:, 2] < 0, "theta_pos": g[:, 1] > 0,
        "rho_signo": np.where(call, g[:, 3] < 0, g[:, 3] > 0),
        "griegas_cero": (d == 0) & (np.abs(g).sum(axis=1) == 0),
        "venc_pasado": (df["expiration"] <= df["date"]).to_numpy(), "strike_no_pos": df["strike"].to_numpy() <= 0,
        "duplicada": df.duplicated(cc.KEY).to_numpy(),
        "bid_no_tick5": (bid > 0) & (np.mod(cents_b, 5) != 0), "ask_no_tick5": (ask > 0) & (np.mod(cents_a, 5) != 0),
        "bid_no_centavo": (bid > 0) & (np.abs(cents_b - np.round(cents_b)) > 1e-6),
        "dte": (df["expiration"] - df["date"]).dt.days.to_numpy(),
    })
    return f


def main() -> None:
    with tracking.run("eda_calidad_inventario", params={"columnas": COLS, "flags": FLAGS}) as r:
        out = cc.CACHE / "inventario_fecha_accion.parquet"
        parts, digits = [], []
        total = 0
        with r.step("pasada_completa"):
            for m0 in months():
                m1 = m0 + pd.offsets.MonthEnd(0)
                df = data.load_chain(start=m0, end=m1, columns=COLS)
                if df.empty:
                    continue
                total += len(df)
                f = flags(df)
                agg = f.groupby(["date", "act_symbol"]).agg(
                    n=("bid0", "size"), dte_min=("dte", "min"), dte_max=("dte", "max"),
                    **{k: (k, "sum") for k in FLAGS})
                agg["n_venc"] = df.groupby(["date", "act_symbol"])["expiration"].nunique()
                parts.append(agg.reset_index())
                # ultimo digito de centavos por tramo de precio, para el efecto del tick
                for side in ("bid", "ask"):
                    x = df[side].to_numpy()
                    x = x[x > 0]
                    c = np.round(x * 100).astype(np.int64) % 10
                    tramo = np.where(x < 3, "<3", ">=3")
                    t = pd.crosstab(tramo, c)
                    t = t.stack().rename("n").reset_index()
                    t.columns = ["tramo", "digito", "n"]
                    t["lado"], t["anio"] = side, m0.year
                    digits.append(t)
                print(m0.date(), len(df), flush=True)
                del df, f
        inv = pd.concat(parts, ignore_index=True)
        inv["act_symbol"] = inv["act_symbol"].astype(str)
        inv.to_parquet(out, index=False)
        dig = pd.concat(digits).groupby(["anio", "lado", "tramo", "digito"])["n"].sum().reset_index()
        dig.to_parquet(cc.CACHE / "digitos_centavos.parquet", index=False)

        with r.step("resumen"):
            inv["year"] = inv["date"].dt.year
            by_year = inv.groupby("year")[["n", *FLAGS]].sum()
            pct = by_year[FLAGS].div(by_year["n"], axis=0) * 100
            tot = inv[["n", *FLAGS]].sum()
            print(pct.round(3).T.to_string())
            pct.round(4).to_csv(cc.CACHE / "flags_por_anio.csv")
            r.log_data(filas=int(total), fecha_accion=len(inv), acciones=inv["act_symbol"].nunique(),
                       fechas=inv["date"].nunique())
            r.log_metrics(**{f"n_{k}": int(tot[k]) for k in FLAGS},
                          **{f"pct_{k}": float(100 * tot[k] / tot["n"]) for k in FLAGS})

            # dias de la semana de la cadena
            wd = inv.groupby(inv["date"].dt.day_name())["n"].sum()
            r.log_metrics(filas_por_dia_semana=wd.to_dict(),
                          fechas_por_dia_semana=inv.drop_duplicates("date")["date"].dt.day_name()
                          .value_counts().to_dict())

        with r.step("figuras"):
            show = ["bid0", "iv_na", "griegas_cero", "cruzada", "trabada", "delta_signo", "theta_pos",
                    "rho_signo", "iv_gt3", "bid_no_tick5", "ask_no_tick5"]
            fig, ax = plt.subplots(figsize=(10, 5))
            lv = np.log10(pct[show].T.to_numpy() + 1e-4)
            im = ax.imshow(lv, aspect="auto", cmap="viridis")
            ax.set_xticks(range(len(pct)), pct.index)
            ax.set_yticks(range(len(show)), show)
            for i, k in enumerate(show):
                for j, y in enumerate(pct.index):
                    ax.text(j, i, f"{pct.loc[y, k]:.2g}", ha="center", va="center", fontsize=7,
                            color="k" if lv[i, j] > -0.5 else "w")
            fig.colorbar(im, ax=ax, label="log10(% de filas)")
            ax.set_title("Cadena completa, % de filas con cada problema por año")
            ax.set_xlabel("Año")
            ax.grid(False)
            cc.savefig(fig, "inv_flags_por_anio")

            daily = inv.groupby("date")[["n", "bid0", "iv_na", "griegas_cero"]].sum()
            fig, ax = plt.subplots(figsize=(11, 4))
            for k, lab in [("bid0", "bid cero"), ("iv_na", "IV faltante (-1)"), ("griegas_cero", "griegas todas cero")]:
                ax.plot(daily.index, 100 * daily[k] / daily["n"], lw=0.7, label=lab)
            ax.set_yscale("log")
            ax.set_ylabel("% de filas de la fecha")
            ax.set_xlabel("Fecha")
            ax.set_title("Cadena completa, faltantes y bid cero por fecha")
            ax.legend()
            cc.savefig(fig, "inv_flags_por_fecha")


if __name__ == "__main__":
    main()
