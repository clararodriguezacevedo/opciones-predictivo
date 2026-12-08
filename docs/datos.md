# Datos

Tres fuentes, todas públicas y gratuitas. Se reconstruye todo con

```
.venv/Scripts/python scripts/clone_data.py                # baja dolt v2.8.0 y clona la base, 3.8 GB, unos 11 minutos
.venv/Scripts/python scripts/export_data.py               # parquet mes a mes, unos 45 minutos
.venv/Scripts/python scripts/download_external.py fred prices info
.venv/Scripts/python scripts/profile_data.py              # tabla de cobertura y calidad
```

Nada de `data/` ni `tools/` se versiona. Para actualizar, volver a correr los mismos scripts. `clone_data.py` hace `dolt pull` si la base ya existe y `export_data.py` rehace solo el último mes

## Qué usar

| Loader | Archivo | Una fila es | Columnas |
|---|---|---|---|
| `load_chain()` | `processed/option_chain/year=AAAA/AAAA-MM.parquet` | fecha, acción, vencimiento, strike y tipo | `bid`, `ask`, `vol` (IV de la fuente), `delta`, `gamma`, `theta`, `vega`, `rho` |
| `load_vol_history()` | `processed/volatility_history.parquet` | acción y fecha | volatilidad histórica e implícita actual, de hace una semana, de hace un mes, máximo y mínimo del año |
| `load_raw_external("fred")` | `raw/external/fred.parquet` | fecha | `vixcls`, `vxvcls`, `dgs1mo`, `dgs3mo`, `dgs6mo`, `dgs1` (en %) |
| `load_raw_external("prices")` | `raw/external/prices.parquet` | acción y fecha | `open`, `high`, `low`, `close`, `adj_close`, `volume`, `dividends`, `stock_splits` |

`load_chain` filtra al leer por `symbols`, `start`, `end` y `columns`. Un año entero con pocas columnas entra en memoria, la base completa no

## Cadenas de opciones

Fuente [post-no-preference/options](https://www.dolthub.com/repositories/post-no-preference/options) en DoltHub. Se clona solo el último commit (`--depth 1`), la historia de ediciones no hace falta y es la mayor parte de los 9.1 GB que muestra la página

**124.4 millones de filas, 2348 acciones, de febrero de 2019 a diciembre de 2026**

| Año | Filas | Acciones | Fechas | Contratos por acción y fecha | Vencimientos | DTE mediana | Bid cero | Spread relativo mediano |
|---|---|---|---|---|---|---|---|---|
| 2019 | 1.7 M | 1683 | 48 | 36 | 2.4 | 27 | 12% | 0.19 |
| 2020 | 12.8 M | 1723 | 155 | 52 | 2.4 | 28 | 17% | 0.31 |
| 2021 | 14.7 M | 1597 | 156 | 63 | 2.4 | 28 | 19% | 0.29 |
| 2022 | 14.1 M | 1605 | 151 | 61 | 2.3 | 28 | 17% | 0.26 |
| 2023 | 14.4 M | 1635 | 155 | 62 | 2.4 | 28 | 19% | 0.25 |
| 2024 | 16.2 M | 1612 | 183 | 58 | 2.3 | 29 | 15% | 0.31 |
| 2025 | 23.7 M | 1599 | 259 | 60 | 2.4 | 30 | 15% | 0.32 |
| 2026 | 27.0 M | 1643 | 238 | 75 | 2.6 | 31 | 13% | 0.33 |

Tabla completa en `reports/perfil_datos.csv`, sale de `profile_data.py`

## Cosas a saber antes de analizar

1. **Frecuencia.** Hasta 2024 hay unas 3 fechas por semana (lunes, miércoles y viernes). Desde 2025 casi todos los días hábiles. 2019 arranca en febrero y tiene solo 48 fechas. Para features "de la fecha anterior" usar la última fecha disponible, no el día hábil anterior
2. **Hay fechas en sábado** (unas 47 mil filas de volatilidad). Probablemente fotos tomadas después del cierre del viernes. Revisar antes de cruzar con precios
3. **Solo vencimientos cortos.** 2 o 3 vencimientos por acción y fecha, mediana 28 días, casi nunca más de 100. El modelo vale para opciones cortas, que son las más operadas, no para LEAPS
4. **Bid cero en 12% a 19% de las filas.** Son opciones muy fuera del dinero sin comprador. El medio (bid+ask)/2 ahí no es un precio, hay que filtrarlas o tratarlas aparte
5. **Spread relativo alto** (mediana 0.25 a 0.33 del medio). Está dominado por opciones baratas. Es justamente lo que hace útil un modelo, pero la métrica de "dentro del spread" va a ser fácil en esas opciones y hay que reportarla por tramo de precio
6. **Cotizaciones cruzadas** (bid mayor que ask) son menos de 0.02%, no hay duplicados y el ask nunca falta
7. **`vol` es la IV calculada por la fuente** con un modelo que no está documentado. No usarla como target sin compararla con la IV recalculada desde el medio con `pricing.implied_vol`
8. **No trae el precio de la acción** ni volumen ni open interest. El precio sale de Yahoo o de la paridad put-call de la propia cadena

## Precios de las acciones (Yahoo)

- 1882 de las 2348 acciones de la cadena tienen precio. Las otras 466 ya no cotizan (fusiones, quiebras, cambios de ticker) y Yahoo no guarda su historia. Usar solo las que tienen precio sería sesgo de supervivencia, por eso el precio se va a estimar también con la paridad put-call para todas
- `close` está ajustado por splits posteriores y los strikes de la cadena no. Para comparar hay que desajustar con `stock_splits` (334 splits en la ventana)
- La base escribe las clases de acciones con punto (BRK.B) y Yahoo con guion (BRK-B), `download_external.py` lo traduce
- Yahoo corta por exceso de pedidos, el script reintenta con lotes más chicos y saltea lo ya bajado

## Tasas y VIX (FRED)

Una serie por pedido desde `fredgraph.csv`, sin clave. Días hábiles desde 2018, con huecos en feriados. Las tasas vienen en porcentaje anual

## Problemas conocidos de la descarga

- Un clon completo tardó casi 3 horas y falló al final por un error de DNS, y dolt borra lo bajado. Con `--depth 1` tarda 11 minutos, igual el script reintenta hasta 5 veces
- Stooq pide verificación anti bot, no se usa

## Panel para modelar

`scripts/build_panel.py` arma `data/processed/panel/` (`data.load_panel`), una fila por contrato y fecha con el precio de la acción, la tasa, la IV recalculada, los rivales Black-Scholes y el pago al vencimiento. Unos 35 minutos. Reglas y números en [reports/eda/target.md](../reports/eda/target.md)

- Precio de la acción, Yahoo desajustado por splits o paridad put-call (sin Yahoo o foto intradía), error mediano 0.22%
- 518 acciones sin Yahoo (casi todas deslistadas) quedan cubiertas por la paridad
- Los contratos que vencen después de la última fecha de la base quedan con `sin_vencer`
