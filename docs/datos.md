# Datos

Los datos no están en el repo porque ocupan 17 GB. Son todos públicos y gratuitos, y se bajan con los scripts de esta página.

## Fuentes

| Fuente | Qué trae | Dónde |
|---|---|---|
| DoltHub | Cadenas de opciones (bid, ask, implícita, griegas) y volatilidad histórica por acción | [post-no-preference/options](https://www.dolthub.com/repositories/post-no-preference/options) |
| Yahoo Finance | Precio de cada acción, dividendos y splits | con la librería yfinance |
| FRED | Tasas del Tesoro | [fred.stlouisfed.org](https://fred.stlouisfed.org) |

## Pasos

Correr en orden desde la carpeta del repo, con el entorno ya instalado. Cada paso se puede cortar y retomar.

**1. Clonar la base de opciones.** Unos 11 minutos y 3.8 GB. También baja el programa dolt.

    .venv\Scripts\python scripts\clone_data.py

**2. Pasarla a parquet.** Unos 45 minutos.

    .venv\Scripts\python scripts\export_data.py

**3. Bajar precios y tasas.** Si Yahoo corta por exceso de pedidos, volver a correrlo.

    .venv\Scripts\python scripts\download_external.py fred prices

**4. Armar el panel.** Unos 35 minutos. Calcula el precio de la acción, el pago al vencimiento y los rivales.

    .venv\Scripts\python scripts\build_panel.py

**5. Armar las features.** La primera parte tarda unos 15 minutos.

    .venv\Scripts\python scripts\build_features.py superficie
    .venv\Scripts\python scripts\build_features.py tabla

Al final queda todo en la carpeta data/processed/features, con unos 80 millones de filas.

## Cómo saber si los datos son los mismos

La base de DoltHub y Yahoo se actualizan todos los días. Para replicar el modelo alcanza con que no cambien las fechas viejas.

El entrenamiento usa cotizaciones hasta el 29 de abril de 2025. El script train_final.py guarda una huella de esas filas en artifacts/modelo_final/meta.json. Si la huella es d8b04216d19ca8ad, los datos son los mismos.

## Lo que hay que saber de la base

- Tiene 124 millones de cotizaciones de 2.348 acciones, de febrero de 2019 a hoy
- Trae solo 2 o 3 vencimientos por acción y fecha, de 2 semanas a 2 meses
- Hasta 2024 hay unas 3 fechas por semana. Desde 2025, casi todos los días hábiles
- No trae el precio de la acción, ni volumen, ni interés abierto
- Los precios de Yahoo vienen ajustados por splits y los strikes no. El panel los desajusta
- Unas 500 acciones ya no cotizan y Yahoo no las tiene. Para esas, el precio sale de la paridad put call
