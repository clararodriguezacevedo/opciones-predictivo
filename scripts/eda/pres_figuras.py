# Figuras de la presentacion, secciones 1 a 4 y anexo, leen las tablas de pres_datos.py
# Una idea por figura, 16:9, PNG a 200 dpi y SVG en reports/figures/presentacion

import sys

import matplotlib.dates as mdates
import matplotlib.patches as mpatches
import numpy as np
import pandas as pd
import pres_estilo as pe
from pres_estilo import plt

from opciones import tracking

MNY = ["ITM profunda", "ITM", "ATM", "OTM", "OTM lejos", "OTM muy lejos"]
MNY_CORTO = ["muy dentro", "dentro", "en el\ndinero", "fuera", "lejos", "muy lejos"]


def _ejes_limpios(ax, y=True):
    ax.tick_params(length=0)
    if y:
        ax.yaxis.grid(True, color=pe.GRIS_CLARO, lw=0.8)
        ax.set_axisbelow(True)


# 1. que es una opcion

def f_opcion():
    fig, axs = pe.figura(1, 2)
    K, prima = 100, 4
    s = np.linspace(70, 130, 400)
    for ax, tipo in zip(axs, ("call", "put")):
        pago = np.maximum(s - K, 0) if tipo == "call" else np.maximum(K - s, 0)
        ax.fill_between(s, 0, pago, color=pe.VERDE, alpha=0.12, lw=0)
        ax.plot(s, pago, color=pe.PAGO, lw=4)
        ax.axhline(prima, color=pe.MERCADO, lw=2.5, ls="--")
        ax.axvline(K, color=pe.GRIS, lw=1, ls=":")
        ax.set_ylim(-2, 32)
        ax.set_xlim(70, 130)
        ax.set_xticks([K])
        ax.set_xticklabels(["strike"])
        ax.set_yticks([])
        ax.spines["left"].set_visible(False)
        ax.set_xlabel("precio de la acción al vencimiento")
        nombre = "Call, derecho a comprar a 100" if tipo == "call" else "Put, derecho a vender a 100"
        ax.set_title(nombre, fontsize=21)
        lado = 0.05 if tipo == "call" else 0.95
        ha = "left" if tipo == "call" else "right"
        ax.text(lado, 0.62, "paga si la acción\nsube" if tipo == "call" else "paga si la acción\ncae",
                transform=ax.transAxes, ha=ha, fontsize=17, color=pe.PAGO, fontweight="bold")
        xt = 73 if tipo == "call" else 127
        ax.text(xt, prima + 1.2, "prima, lo que cuesta hoy", color=pe.MERCADO, fontsize=15,
                ha="left" if tipo == "call" else "right")
        ax.text(xt, 1.0, "vence en cero" if tipo == "call" else "vence en cero", color=pe.GRIS, fontsize=14,
                ha="left" if tipo == "call" else "right")
    pe.titulo(fig, "Una opción es un derecho que paga solo si la acción se mueve a favor",
              "El pago al vencimiento se observa, el valor justo de hoy es su promedio")
    return pe.guardar(fig, "p01_que_es_una_opcion")


def f_cadena():
    c = pe.tabla("cadena")
    fig, ax = pe.figura()
    S = c["spot"].iloc[0]
    v = sorted(c["expiration"].unique())[1]
    d = c[c["expiration"] == v]
    for cp, col, mk in (("Call", pe.MERCADO, "o"), ("Put", pe.ACENTO, "s")):
        x = d[d["call_put"] == cp].sort_values("strike")
        ax.plot(x["strike"], x["mid"], marker=mk, color=col, lw=2, ms=8)
        fila = x.iloc[1] if cp == "Call" else x.iloc[-2]
        ax.text(fila["strike"] + (4 if cp == "Call" else -4), fila["mid"] + 2,
                "calls, derecho a comprar" if cp == "Call" else "puts, derecho a vender", color=col, fontsize=18,
                fontweight="bold", ha="left" if cp == "Call" else "right")
    ax.axvline(S, color=pe.GRIS, lw=1.2, ls=":")
    ax.text(S + 1.5, 35, f"acción hoy, {S:.0f} USD", color=pe.GRIS, fontsize=15)
    ax.set_xlabel("strike (USD)")
    ax.set_ylabel("precio de la opción (USD)")
    _ejes_limpios(ax)
    n = len(c)
    nv = c["expiration"].nunique()
    pe.titulo(fig, f"La cadena, todas las opciones de una acción en un día",
              f"AAPL el 10/09/2025, vencimiento {pd.Timestamp(v):%d/%m/%Y}. Ese día la cadena tiene {n} contratos en {nv} vencimientos")
    pe.fuente(fig, "Fuente DoltHub post-no-preference/options, precio medio entre bid y ask")
    return pe.guardar(fig, "p02_cadena")


# 2. dataset

def f_dataset():
    c = pe.tabla("cobertura")
    fig = plt.figure(figsize=(pe.ANCHO, pe.ALTO))
    kpis = [(f"{2348:,}".replace(",", "."), "acciones de EE.UU."), (f"{c['filas'].sum() / 1e6:.0f} M", "cotizaciones de opciones"),
            ("2019 a 2026", "casi 8 años, " + f"{c['fechas'].sum():,}".replace(",", ".") + " fechas"), ("4 fuentes", "cadena, volatilidades,\nprecios y tasas")]
    for i, (num, txt) in enumerate(kpis):
        x = [0.05, 0.27, 0.49, 0.77][i]
        fig.text(x, 0.80, num, fontsize=34, fontweight="bold", color=pe.MERCADO, va="center")
        fig.text(x, 0.71, txt, fontsize=16, color=pe.GRIS, va="top")
    ax = fig.add_axes([0.07, 0.10, 0.88, 0.45])
    ax.bar(c["anio"], c["filas"] / 1e6, color=pe.TRAIN, width=0.7, label="cotizaciones")
    ax.bar(c["anio"], c["universo"] / 1e6, color=pe.MERCADO, width=0.7, label="universo de modelado")
    for _, r in c.iterrows():
        ax.text(r["anio"], r["filas"] / 1e6 + 0.4, f"{r['acciones']:,}".replace(",", "."), ha="center", fontsize=13, color=pe.GRIS)
    ax.set_ylabel("millones de filas")
    ax.set_xticks(c["anio"])
    ax.set_xticklabels([str(a) for a in c["anio"]])
    ax.legend(loc="upper left", ncol=2, bbox_to_anchor=(0, 1.1))
    _ejes_limpios(ax)
    fig.text(0.035, 0.955, "El dataset en un vistazo", fontsize=26, fontweight="bold", va="top")
    pe.fuente(fig, "Sobre cada barra, acciones con opciones ese año. 2026 hasta el 4/12. Universo, vencidas, sin bid cero, 7 a 60 días, |log K/S| hasta 0.30, precio desde 0.10")
    return pe.guardar(fig, "p03_dataset", rect=None)


def _caja(ax, x, y, w, h, titulo, texto, color, fs=15):
    ax.add_patch(mpatches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.01,rounding_size=0.02",
                                         fc=pe.FONDO_SUAVE, ec=color, lw=2.5))
    ax.text(x + w / 2, y + h - 0.02, titulo, ha="center", va="top", fontsize=fs + 2, fontweight="bold", color=color)
    ax.text(x + w / 2, y + (h - 0.06) / 2 + 0.005, texto, ha="center", va="center", fontsize=fs - 1, color=pe.TINTA, linespacing=1.4)


def _flecha(ax, a, b, texto=None):
    ax.annotate("", xy=b, xytext=a, arrowprops=dict(arrowstyle="-|>", color=pe.GRIS, lw=2, mutation_scale=22))
    if texto:
        ax.text((a[0] + b[0]) / 2, (a[1] + b[1]) / 2 + 0.03, texto, ha="center", fontsize=12, color=pe.GRIS)


def f_fuentes():
    fig, ax = pe.figura()
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    fuentes = [("Cadena de opciones", "DoltHub, 124 M filas\nbid, ask, IV, griegas", pe.MERCADO),
               ("Historia de volatilidad", "DoltHub, 2.0 M filas\nHV e IV por acción", pe.MERCADO),
               ("Precios de las acciones", "Yahoo, 3.9 M filas\ncierre, splits, dividendos", pe.PAGO),
               ("Tasas y VIX", "FRED, 2328 días\nTesoro y VIX", pe.PAGO)]
    ys = [0.74, 0.53, 0.32, 0.11]
    for (t, tx, col), y in zip(fuentes, ys):
        _caja(ax, 0.02, y, 0.27, 0.17, t, tx, col)
    _caja(ax, 0.40, 0.33, 0.25, 0.36, "Panel",
          "122.9 M filas\ncontrato y fecha\n\nprecio de la acción\npago al vencimiento\nBS con HV", pe.TINTA, fs=16)
    _caja(ax, 0.76, 0.40, 0.22, 0.22, "Universo", "83.7 M filas\nlimpio, 7 a 60 días\nprecio de 0.10 o más", pe.BS, fs=16)
    for y in ys:
        _flecha(ax, (0.295, y + 0.085), (0.398, 0.51))
    _flecha(ax, (0.655, 0.51), (0.758, 0.51), "filtros")
    ax.text(0.345, 0.93, "se unen por acción y fecha", fontsize=13, color=pe.GRIS, ha="center")
    ax.text(0.525, 0.25, "precio sin Yahoo, por paridad put call\nsplits desajustados, sin feriados copiados",
            ha="center", va="top", fontsize=13, color=pe.GRIS)
    pe.titulo(fig, "Cuatro fuentes públicas que se actualizan a diario", "El precio de la acción y el pago no vienen en la cadena, se construyen")
    return pe.guardar(fig, "p04_fuentes")


# 3. EDA

def f_sonrisa():
    s = pe.tabla("sonrisa")
    fig, ax = pe.figura()
    S, hv, rv = s["spot"].iloc[0], s["hv"].iloc[0], s["rv_hasta_venc"].iloc[0]
    x = s["strike"] / S * 100
    for cp, col, lab in (("Put", pe.MERCADO, "mercado, puts"), ("Call", pe.MERCADO, "mercado, calls")):
        m = s["call_put"] == cp
        ax.plot(x[m], s.loc[m, "iv_mid"] * 100, "o-", color=col, ms=9, lw=2,
                mfc=col if cp == "Put" else "white", mew=2, label=lab)
    ax.axhline(hv * 100, color=pe.BS, lw=3.5)
    ax.text(101, hv * 100 + 0.8, f"Black-Scholes, {hv * 100:.0f}% para todos", color=pe.BS, ha="left", fontsize=17, fontweight="bold")
    ax.axhline(rv * 100, color=pe.PAGO, lw=2, ls="--")
    ax.text(x.min(), rv * 100 - 2.0, f"lo que la acción se movió después, {rv * 100:.0f}%", color=pe.PAGO, ha="left", fontsize=15)
    ax.axvline(100, color=pe.GRIS, lw=1, ls=":")
    ax.text(100.5, ax.get_ylim()[1] * 0.97, "precio de hoy", color=pe.GRIS, fontsize=14, va="top")
    ax.set_xlabel("strike en % del precio de la acción")
    ax.set_ylabel("volatilidad implícita (%)")
    ax.legend(loc="upper right", bbox_to_anchor=(1, 0.88))
    _ejes_limpios(ax)
    pe.titulo(fig, "El mercado no usa una sola volatilidad, Black-Scholes sí",
              f"AAPL el 10/09/2025, opciones fuera del dinero que vencen el 10/10/2025")
    pe.fuente(fig, "Volatilidad implícita recalculada desde el precio medio. HV de 30 ruedas. Volatilidad realizada hasta el vencimiento")
    return pe.guardar(fig, "p05_sonrisa")


def f_loteria():
    t = pe.tabla("loteria")
    fig, axs = pe.figura(1, 2, sharey=True)
    w = 0.38
    for ax, cp in zip(axs, ("Put", "Call")):
        d = t[t["call_put"] == cp].set_index("mny_bin").reindex(MNY)
        x = np.arange(len(MNY))
        for off, k, col, lab in ((-w / 2, "r_mid", pe.MERCADO, "precio de mercado"), (w / 2, "r_bs", pe.BS, "Black-Scholes con HV")):
            y = d[k].to_numpy()
            err = np.vstack([y - d[f"{k}_lo"], d[f"{k}_hi"] - y])
            ax.bar(x + off, y, w, color=col, label=lab)
            ax.errorbar(x + off, y, yerr=err, fmt="none", ecolor=pe.TINTA, elinewidth=1.2, capsize=3, alpha=0.6)
        ax.axhline(1, color=pe.PAGO, lw=2)
        ax.set_xticks(x)
        ax.set_xticklabels(MNY_CORTO, fontsize=14)
        ax.set_title("Puts, el seguro" if cp == "Put" else "Calls, el billete de lotería", fontsize=21)
        last = d.iloc[-1]
        ax.text(x[-1] - w / 2, last["r_mid_hi"] + 0.12, f"{last['r_mid']:.1f}x", ha="center", fontsize=20,
                fontweight="bold", color=pe.MERCADO)
        _ejes_limpios(ax)
    axs[0].set_ylabel("precio total / pago total")
    axs[0].text(-0.4, 1.06, "precio justo", color=pe.PAGO, fontsize=14, va="bottom")
    axs[1].legend(loc="upper left")
    axs[0].set_xlabel("← dentro del dinero        fuera del dinero →", color=pe.GRIS)
    axs[1].set_xlabel("← dentro del dinero        fuera del dinero →", color=pe.GRIS)
    pe.titulo(fig, "Las opciones lejanas cuestan mucho más de lo que pagan",
              "Cuánto se cobró por cada dólar que terminaron pagando, 99 M de cotizaciones 2019 a 2026")
    pe.fuente(fig, "Base completa limpia. Tramos por |log K/S|, ATM hasta 3%, fuera 3 a 10%, lejos 10 a 20%, muy lejos más de 20%. IC 95% bootstrap por vencimiento")
    return pe.guardar(fig, "p06_loteria")


def f_calibracion():
    c = pe.tabla("calibracion")
    fig, ax = pe.figura()
    for k, col, lab in (("p_mid", pe.MERCADO, "precio de mercado"), ("p_bs", pe.BS, "Black-Scholes con HV")):
        d = c[c["rival"] == k]
        ax.fill_between(d["decil"], d["lo"], d["hi"], color=col, alpha=0.15, lw=0)
        ax.plot(d["decil"], d["pago_sobre_precio"], "o-", color=col, lw=3, ms=10, label=lab)
    ax.axhline(1, color=pe.PAGO, lw=2)
    ax.set_yscale("log")
    ax.set_yticks([0.5, 1, 2, 4, 6])
    ax.set_yticklabels(["0.5", "1", "2", "4", "6"])
    ax.yaxis.set_minor_formatter(plt.NullFormatter())
    ax.set_ylim(0.5, 7)
    ax.set_xticks(range(1, 11))
    ax.set_xlabel("decil de lo que cada uno dice que vale (1 = las más baratas)")
    ax.set_ylabel("pago real / precio")
    d1 = c[(c["rival"] == "p_bs") & (c["decil"] == 1)].iloc[0]
    ax.annotate(f"BS paga {d1['pago_sobre_precio']:.1f} veces\nlo que dice", (1, d1["pago_sobre_precio"]), (2.3, 4.2),
                color=pe.BS, fontsize=17, fontweight="bold", arrowprops=dict(arrowstyle="-", color=pe.BS))
    m1 = c[(c["rival"] == "p_mid") & (c["decil"] == 1)].iloc[0]
    ax.annotate(f"el mercado cobra {1 / m1['pago_sobre_precio']:.1f} veces\nlo que paga", (1, m1["pago_sobre_precio"]), (2.3, 0.56),
                color=pe.MERCADO, fontsize=17, fontweight="bold", arrowprops=dict(arrowstyle="-", color=pe.MERCADO))
    ax.legend(loc="upper right")
    _ejes_limpios(ax)
    pe.titulo(fig, "Cuando Black-Scholes dice que no vale nada, se equivoca",
              "Pago real sobre precio por decil de la propia predicción, cada rival ordenado por su precio")
    pe.fuente(fig, "Muestra de 4% (semilla 42), universo de modelado, 3.3 M contratos. IC 95% bootstrap por vencimiento")
    return pe.guardar(fig, "p07_calibracion")


def f_prima():
    p = pe.tabla("prima_mensual")
    p["mes"] = pd.to_datetime(p["mes"])
    fig, ax = pe.figura()
    iv, rv = p["iv"] * 100, p["rv"] * 100
    ax.fill_between(p["mes"], rv, iv, where=iv >= rv, color=pe.MERCADO, alpha=0.18, lw=0, interpolate=True)
    ax.fill_between(p["mes"], rv, iv, where=iv < rv, color=pe.BS, alpha=0.35, lw=0, interpolate=True)
    ax.plot(p["mes"], iv, color=pe.MERCADO, lw=3, label="volatilidad que cobra el mercado (IV)")
    ax.plot(p["mes"], rv, color=pe.PAGO, lw=2, ls="--", label="volatilidad que pasó después")
    ev = [("2020-03-01", "COVID"), ("2022-06-01", "2022, suba de tasas"), ("2025-04-01", "aranceles")]
    for f, txt in ev:
        f = pd.Timestamp(f)
        y = max(iv[p["mes"] == f].max(), rv[p["mes"] == f].max())
        ax.annotate(txt, (f, y), (f, y + 9), ha="center", fontsize=16, color=pe.TINTA,
                    arrowprops=dict(arrowstyle="-", color=pe.GRIS))
    ax.set_ylabel("volatilidad anual (%)")
    ax.set_ylim(15, max(iv.max(), rv.max()) + 16)
    ax.xaxis.set_major_locator(mdates.YearLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.legend(loc="upper right")
    _ejes_limpios(ax)
    pe.titulo(fig, "El mercado cobra más volatilidad de la que después ocurre",
              "Mediana mensual de opciones en el dinero a 20 a 40 días. Azul, prima cobrada. Rojo, el shock que la justifica")
    pe.fuente(fig, "Muestra de 4% (semilla 42). IV recalculada desde el precio medio, volatilidad realizada desde la cotización hasta el vencimiento")
    return pe.guardar(fig, "p08_prima_tiempo")


def f_reporte():
    c = pe.tabla("reporte_caso")
    e = pe.tabla("reporte_caso_eventos")
    cam = pe.tabla("reporte_camino")
    c["date"] = pd.to_datetime(c["date"])
    e["fecha_reporte"] = pd.to_datetime(e["fecha_reporte"])
    c = c[c["date"].between("2025-06-01", "2026-11-30")]
    e = e[e["fecha_reporte"].between("2025-06-01", "2026-11-01")]
    fig = plt.figure(figsize=(pe.ANCHO, pe.ALTO))
    ax = fig.add_axes([0.07, 0.12, 0.56, 0.68])
    ax.plot(c["date"], c["iv_current"] * 100, color=pe.MERCADO, lw=2.5)
    for f in e["fecha_reporte"]:
        ax.axvline(f, color=pe.ACENTO, lw=2, alpha=0.8)
    ymax = c["iv_current"].max() * 100
    ax.text(e["fecha_reporte"].iloc[0], ymax * 1.03, "día después de cada reporte", color=pe.ACENTO, fontsize=15, fontweight="bold", bbox=dict(fc="white", ec="none", pad=2))
    ax.set_ylim(top=ymax * 1.12)
    ax.set_ylabel("volatilidad implícita (%)")
    ax.xaxis.set_major_locator(mdates.MonthLocator(bymonth=[1, 4, 7, 10]))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%m/%Y"))
    ax.set_title("Netflix, junio 2025 a noviembre 2026", fontsize=19)
    _ejes_limpios(ax)
    ax2 = fig.add_axes([0.71, 0.12, 0.26, 0.68])
    y = (np.exp(cam["mediana"]) - 1) * 100
    ax2.plot(cam["k"], y, color=pe.MERCADO, lw=3)
    ax2.axvline(0, color=pe.ACENTO, lw=2)
    ax2.axhline(0, color=pe.GRIS, lw=1)
    pre = y[cam["k"] == -1].iloc[0]
    post = y[cam["k"] == 0].iloc[0]
    ax2.text(-19.5, pre - 2, f"+{pre:.0f}% antes" + chr(10) + "del reporte", color=pe.MERCADO, fontsize=16, fontweight="bold", va="top")
    caida = (1 + post / 100) / (1 + pre / 100) * 100 - 100
    ax2.text(-19.5, post + 3, f"{caida:.0f}% al día" + chr(10) + "siguiente", color=pe.BS, fontsize=16, fontweight="bold", va="bottom")
    ax2.set_xlabel("ruedas desde el reporte")
    ax2.set_ylabel("cambio de IV (%)")
    ax2.set_title("Todas las acciones, mediana", fontsize=19)
    _ejes_limpios(ax2)
    pe.titulo(fig, "Antes de un reporte la IV sube, y al día siguiente se desploma", None)
    pe.fuente(fig, "Reportes inferidos como caídas de IV mayores a 15% que no rebotan, parte diaria desde 2025. La HV no ve el evento, Black-Scholes con HV queda barato")
    return pe.guardar(fig, "p09_reportes", rect=None)


def f_famosos():
    g = pe.tabla("gme_calls")
    cv = pe.tabla("covid_puts")
    fig = plt.figure(figsize=(pe.ANCHO, pe.ALTO))
    ax = fig.add_axes([0.09, 0.13, 0.35, 0.60])
    k = g.sort_values("strike").iloc[-1]
    S, ST = g["spot"].iloc[0], g["S_T"].iloc[0]
    ax.bar([0, 1], [k["mid"], k["pago"]], 0.6, color=[pe.MERCADO, pe.PAGO])
    ax.set_yscale("log")
    ax.set_ylim(0.5, 3000)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["costaba el 4/01", "pagó el 29/01"])
    ax.set_yticks([1, 10, 100, 1000])
    ax.set_yticklabels(["1", "10", "100", "1000"])
    ax.yaxis.set_minor_formatter(plt.NullFormatter())
    ax.set_ylabel("USD por acción (escala log)")
    ax.text(0, k["mid"] * 1.3, f"{k['mid']:.2f}", ha="center", fontsize=20, fontweight="bold", color=pe.MERCADO)
    ax.text(1, k["pago"] * 1.3, f"{k['pago']:.0f}", ha="center", fontsize=20, fontweight="bold", color=pe.PAGO)
    tot = g["pago"].sum() / g["mid"].sum()
    ax.set_title(f"GameStop, call con strike {k['strike']:.0f}\nla acción pasó de {S:.0f} a {ST:.0f} USD", fontsize=19)
    ax.text(0.03, 0.93, f"{k['pago'] / k['mid']:.0f} veces lo que costó\ntoda la cadena, {tot:.0f} veces", transform=ax.transAxes,
            ha="left", va="top", fontsize=16, color=pe.TINTA)
    _ejes_limpios(ax)
    ax2 = fig.add_axes([0.56, 0.13, 0.41, 0.60])
    orden = ["ATM", "OTM", "OTM lejos", "todas"]
    et = ["en el dinero", "fuera", "lejos", "todas"]
    xx = np.arange(len(orden))
    for off, grupo, col, lab in ((-0.2, "resto", pe.GRIS, "resto de 2019 a 2026"), (0.2, "covid", pe.BS, "febrero 2020")):
        d = cv[cv["grupo"] == grupo].set_index("mny_bin").reindex(orden)
        ax2.bar(xx + off, d["pago_sobre_precio"], 0.4, color=col, label=lab)
        for xi, v in zip(xx, d["pago_sobre_precio"]):
            ax2.text(xi + off, v + 0.5, f"{v:.0f}x" if v >= 2 else f"{v:.1f}x", ha="center", fontsize=15,
                     fontweight="bold", color=col)
    ax2.axhline(1, color=pe.PAGO, lw=1.5)
    ax2.set_ylim(0, 31)
    ax2.set_xticks(xx)
    ax2.set_xticklabels(et)
    ax2.set_ylabel("pago / precio")
    ax2.set_title("Puts comprados en febrero 2020\nque vencían en marzo", fontsize=19)
    ax2.legend(loc="upper left")
    _ejes_limpios(ax2)
    fig.text(0.035, 0.955, "Por eso son caras, a veces pagan una fortuna", fontsize=26, fontweight="bold", va="top")
    pe.fuente(fig, "GME, calls con bid positivo del 4/01/2021 que vencen el 29/01/2021, precio medio. Puts, base completa limpia cotizada del 10 al 21/02/2020 (57 mil contratos)")
    return pe.guardar(fig, "p10_casos_famosos", rect=None)


# 4. evaluacion

def f_evaluacion():
    wf = pd.read_csv(pe.paths.FIGURES / "eda" / "senal" / "eva_walk_forward.csv", parse_dates=["train_hasta", "valida_desde", "valida_hasta"])
    extra = pd.DataFrame({"fold": [7], "train_hasta": [pd.Timestamp("2024-10-30")], "valida_desde": [pd.Timestamp("2025-01-01")],
                          "valida_hasta": [pd.Timestamp("2025-04-30")]})
    wf = pd.concat([wf, extra], ignore_index=True)
    ini, fin = pd.Timestamp("2019-02-01"), pd.Timestamp("2026-12-04")
    test0, gap = pd.Timestamp("2025-07-01"), pd.Timedelta(days=63)
    fig, ax = pe.figura()
    filas = list(wf.itertuples()) + ["test"]
    h = 0.6
    for i, f in enumerate(filas):
        y = len(filas) - i
        if f == "test":
            tr_fin, va_ini, va_fin, col, lab = test0 - gap, test0, fin, pe.TEST, "test"
        else:
            tr_fin, va_ini, va_fin, col, lab = f.train_hasta, f.valida_desde, f.valida_hasta, pe.VALIDA, f"fold {f.fold}"
        ax.barh(y, (tr_fin - ini).days, left=mdates.date2num(ini), height=h, color=pe.TRAIN)
        ax.barh(y, (va_ini - tr_fin).days, left=mdates.date2num(tr_fin), height=h, color="white", edgecolor=pe.GRIS, hatch="///", lw=0.8)
        ax.barh(y, (va_fin - va_ini).days, left=mdates.date2num(va_ini), height=h, color=col)
        ax.text(mdates.date2num(ini) - 25, y, lab, ha="right", va="center", fontsize=15,
                fontweight="bold" if f == "test" else "normal", color=pe.TEST if f == "test" else pe.TINTA)
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.xaxis_date()
    ax.xaxis.set_major_locator(mdates.YearLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.set_xlim(mdates.date2num(ini) - 260, mdates.date2num(fin) + 20)
    hand = [mpatches.Patch(color=pe.TRAIN, label="entrenamiento"),
            mpatches.Patch(fc="white", ec=pe.GRIS, hatch="///", label="hueco de 63 días"),
            mpatches.Patch(color=pe.VALIDA, label="validación"), mpatches.Patch(color=pe.TEST, label="test, desde 07/2025")]
    ax.legend(handles=hand, loc="upper center", bbox_to_anchor=(0.5, -0.08), ncol=4)
    pe.titulo(fig, "Se evalúa siempre hacia adelante, con un hueco entre train y test",
              "El pago tarda hasta 60 días en conocerse, el hueco evita que train vea el período de test")
    pe.fuente(fig, "Walk forward con 6 folds semestrales 2022 a 2024 y un fold de enero a abril 2025. Test con 144 vencimientos")
    return pe.guardar(fig, "p11_evaluacion")


def f_ruido():
    r = pe.tabla("ruido").set_index("concepto")["r2"]
    fig = plt.figure(figsize=(pe.ANCHO, pe.ALTO))
    ax = fig.add_axes([0.06, 0.55, 0.90, 0.17])
    techo = r["techo simulado"]
    ax.barh(0, techo, color=pe.MERCADO, height=0.8)
    ax.barh(0, 1 - techo, left=techo, color=pe.GRIS_CLARO, height=0.8)
    ax.text(techo / 2, 0, f"{techo:.0%} predecible con lo que se sabe hoy", ha="center", va="center", color="white", fontsize=19, fontweight="bold")
    ax.text(techo + (1 - techo) / 2, 0, f"{1 - techo:.0%} azar del camino de la acción", ha="center", va="center", color=pe.TINTA, fontsize=19)
    ax.set_xlim(0, 1)
    ax.axis("off")
    ax.set_title("Varianza del pago de una opción (en % del precio de la acción)", fontsize=18, loc="left", fontweight="normal", color=pe.GRIS)
    ax2 = fig.add_axes([0.06, 0.14, 0.90, 0.25])
    lo, hi = 0.455, 0.53
    ax2.set_xlim(lo, hi)
    ax2.set_ylim(-1, 2.0)
    ax2.axhline(0, color=pe.GRIS, lw=2)
    # techo como banda, simulado aca (muestra) y en el EDA (tgt_piso_ruido, 0.52), el oraculo cae adentro
    t_lo, t_hi = min(techo, r["oraculo con vol futura"]), 0.52
    ax2.axvspan(t_lo, t_hi, ymin=0.2, ymax=0.55, color=pe.GRIS_CLARO, lw=0)
    ax2.text((t_lo + t_hi) / 2, -0.35, f"techo estimado\n{t_lo:.2f} a {t_hi:.2f}", ha="center", va="top", fontsize=16,
             color=pe.GRIS, fontweight="bold")
    pts = [("BS con HV", r["BS con HV"], pe.BS, 1), ("mercado", r["mercado"], pe.MERCADO, -1),
           ("oráculo que conoce\nla vol futura", r["oraculo con vol futura"], pe.PAGO, 1)]
    for name, v, col, side in pts:
        ax2.plot(v, 0, "o", color=col, ms=18, zorder=3)
        ax2.text(v, 0.35 * side if side > 0 else -0.35, f"{name}\nR² {v:.3f}", ha="center", va="bottom" if side > 0 else "top",
                 fontsize=16, color=col, fontweight="bold")
    ax2.annotate("", xy=(t_hi, 1.6), xytext=(r["BS con HV"], 1.6),
                 arrowprops=dict(arrowstyle="<->", color=pe.ACENTO, lw=2.5))
    ax2.text((t_hi + r["BS con HV"]) / 2, 1.67, f"todo lo que se puede ganar, de {100 * (t_lo - r['BS con HV']):.0f} a {100 * (t_hi - r['BS con HV']):.0f} puntos de R²",
             ha="center", va="bottom", fontsize=16, color=pe.ACENTO, fontweight="bold")
    ax2.axis("off")
    pe.titulo(fig, "La mitad del pago es azar, la cancha es de pocos puntos", "R² contra el pago real, abajo zoom de 0.46 a 0.53")
    pe.fuente(fig, "Muestra de 4% (semilla 42), universo de modelado. Techo simulando 200 caminos por contrato con la vol realizada como verdadera (0.50 aca, 0.52 en el EDA)")
    return pe.guardar(fig, "p12_ruido", rect=None)


# anexo

def f_supervivencia():
    m = pe.tabla("supervivencia_mensual")
    a = pe.tabla("supervivencia_acciones")
    m["mes"] = pd.to_datetime(m["mes"])
    fig = plt.figure(figsize=(pe.ANCHO, pe.ALTO))
    ax = fig.add_axes([0.07, 0.12, 0.55, 0.66])
    ax.stackplot(m["mes"], m["siguen"], m["desaparecen"], colors=[pe.TRAIN, pe.BS], labels=["siguen hoy", "dejaron de cotizar"])
    ax.set_ylim(0, 1950)
    ax.set_ylabel("acciones con opciones por mes")
    ax.xaxis.set_major_locator(mdates.YearLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.legend(loc="upper left", ncol=2)
    _ejes_limpios(ax)
    d, s = a[a["desaparece"]], a[~a["desaparece"]]
    ax2 = fig.add_axes([0.72, 0.12, 0.25, 0.56])
    met = [("IV mediana", d["iv"].median(), s["iv"].median()), ("HV mediana", d["hv"].median(), s["hv"].median())]
    for i, (n, vd, vs) in enumerate(met):
        ax2.bar(i - 0.2, vs * 100, 0.4, color=pe.TRAIN)
        ax2.bar(i + 0.2, vd * 100, 0.4, color=pe.BS)
        ax2.text(i + 0.2, vd * 100 + 1, f"{vd * 100:.0f}", ha="center", fontsize=15, color=pe.BS, fontweight="bold")
        ax2.text(i - 0.2, vs * 100 + 1, f"{vs * 100:.0f}", ha="center", fontsize=15, color=pe.GRIS)
    ax2.set_xticks([0, 1])
    ax2.set_xticklabels([m_[0] for m_ in met])
    ax2.set_ylabel("%")
    ax2.set_title("Las que se fueron eran\nmás volátiles", fontsize=18)
    _ejes_limpios(ax2)
    n_d = len(d)
    sy = int((a["sin_yahoo"] & a["desaparece"]).sum())
    fig.text(0.035, 0.955, f"{n_d} de {len(a)} acciones desaparecen en el período, se quedan en el dataset", fontsize=25, fontweight="bold", va="top")
    fig.text(0.035, 0.885, f"{sy} de ellas no tienen precio en Yahoo, su precio sale de la paridad put call de la propia cadena", fontsize=16, color=pe.GRIS, va="top")
    pe.fuente(fig, "Historia de volatilidad de DoltHub. Desaparece, última cotización más de 30 días antes del fin de la base")
    return pe.guardar(fig, "a1_supervivencia", rect=None)


def f_pago_vs_precio():
    t = pe.tabla("pago_vs_precio")
    fig, axs = pe.figura(1, 2)
    s = t.sample(8000, random_state=pe.SEED)
    axs[0].scatter(s["p_mid"] * 100, s["bs_iv_propia"] * 100, s=8, color=pe.MERCADO, alpha=0.4, lw=0)
    lim = [0, 30]
    axs[0].plot(lim, lim, color=pe.PAGO, lw=1.5)
    axs[0].set_title("BS con la IV de la propia opción\ncopia al mercado", fontsize=19)
    axs[0].set_xlabel("precio de mercado (% de la acción)")
    axs[0].set_ylabel("BS con IV propia (%)")
    axs[1].scatter(s["p_mid"] * 100, s["y"] * 100, s=8, color=pe.GRIS, alpha=0.25, lw=0)
    bins = np.quantile(t["p_mid"], np.linspace(0, 1, 21))
    g = t.groupby(pd.cut(t["p_mid"], bins, include_lowest=True), observed=True).agg(x=("p_mid", "mean"), y=("y", "mean"))
    axs[1].plot(g["x"] * 100, g["y"] * 100, "o-", color=pe.PAGO, lw=3, ms=8, label="pago promedio")
    axs[1].plot(lim, lim, color=pe.MERCADO, lw=1.5, ls="--", label="precio = pago")
    axs[1].set_title("Contra el pago real hay error,\nese es el juez", fontsize=19)
    axs[1].set_xlabel("precio de mercado (% de la acción)")
    axs[1].set_ylabel("pago real (%)")
    axs[1].legend(loc="upper left")
    for ax in axs:
        ax.set_xlim(*lim)
        ax.set_ylim(*lim) if ax is axs[0] else ax.set_ylim(0, 60)
        _ejes_limpios(ax)
    pe.titulo(fig, "Por qué el juez es el pago y no el precio de mercado", None)
    pe.fuente(fig, "Muestra de 4% (semilla 42), 8 mil contratos al azar del universo. Comparar contra el precio sería circular")
    return pe.guardar(fig, "a2_pago_vs_precio")


def f_leakage():
    fig, ax = pe.figura()
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 10)
    ax.axis("off")
    ax.plot([5, 95], [6, 6], color=pe.GRIS, lw=3)
    ax.add_patch(mpatches.Rectangle((5, 5.5), 35, 1, color=pe.MERCADO, alpha=0.25, lw=0))
    ax.text(22.5, 7.2, "features, solo hasta el cierre de hoy\n(superficie e IV anterior, HV, reportes pasados)", ha="center", fontsize=16, color=pe.MERCADO)
    ax.plot(40, 6, "o", color=pe.MERCADO, ms=18)
    ax.text(40, 4.6, "hoy\nse cotiza la opción", ha="center", va="top", fontsize=16, fontweight="bold")
    ax.add_patch(mpatches.Rectangle((40, 5.5), 40, 1, fc="white", ec=pe.GRIS, hatch="///", lw=0))
    ax.text(60, 7.2, "de 7 a 60 días\nla acción se mueve", ha="center", fontsize=16, color=pe.GRIS)
    ax.plot(80, 6, "o", color=pe.PAGO, ms=18)
    ax.text(80, 4.6, "vencimiento\nrecién ahí se conoce el pago", ha="center", va="top", fontsize=16, fontweight="bold", color=pe.PAGO)
    ax.text(50, 1.6, "Si el último día de train está a menos de 60 días del test, su pago ya mira el test\n"
            "Por eso train termina 63 días antes, y la auditoría de leakage rechaza toda feature del mismo día sin sufijo _prev",
            ha="center", fontsize=16, color=pe.TINTA, linespacing=1.6)
    pe.titulo(fig, "El target mira el futuro, las features no pueden", None)
    return pe.guardar(fig, "a3_leakage")


FIGURAS = [f_opcion, f_cadena, f_dataset, f_fuentes, f_sonrisa, f_loteria, f_calibracion, f_prima, f_reporte,
           f_famosos, f_evaluacion, f_ruido, f_supervivencia, f_pago_vs_precio, f_leakage]


def main(solo=None) -> None:
    sel = [f for f in FIGURAS if not solo or f.__name__ in solo]
    with tracking.run("pres_figuras", params={"figuras": [f.__name__ for f in sel], "dpi": 200, "tamano": [pe.ANCHO, pe.ALTO]},
                      notes="figuras de la presentacion, leen reports/figures/presentacion/datos") as r:
        out = []
        for f in sel:
            with r.step(f.__name__):
                out.append(f().name)
        r.log_data(archivos=out)
        print("\n".join(out))


if __name__ == "__main__":
    main(sys.argv[1:])
