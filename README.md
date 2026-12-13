# Valuación de opciones sobre acciones con aprendizaje automático

Trabajo final de Análisis Predictivo (ITBA). Individual

## Problema

¿Un modelo de aprendizaje automático estima el valor de una opción mejor que Black-Scholes? Y con ese valor, ¿se puede saber si una opción cotiza cara o barata?

Black-Scholes es la referencia del mercado pero supone volatilidad constante y que la acción no da saltos. Cada candidato (BS con volatilidad histórica, BS con la IV de la fecha anterior, el precio de mercado y el modelo) se juzga contra lo que la opción terminó pagando al vencimiento. Si el mercado pide más de lo que el modelo espera que pague, la opción está cara. Detalle en [docs/planteo.md](docs/planteo.md)

Estado, datos descargados y documentados (124 millones de cotizaciones de 2348 acciones, 2019 a 2026), planteo definido y EDA terminado ([docs/eda.md](docs/eda.md)). Partición, features, evaluación y baselines listos ([reports/modelos/baseline.md](reports/modelos/baseline.md)). Selección de modelos terminada ([reports/modelos/integrador.md](reports/modelos/integrador.md)), modelo final entrenado y evaluado una vez en test ([reports/modelos/test.md](reports/modelos/test.md))

## Datos

- **Cadenas de opciones.** Base pública [post-no-preference/options](https://www.dolthub.com/repositories/post-no-preference/options) en DoltHub. 2355 acciones de EE.UU. desde febrero de 2019, con bid, ask, volatilidad implícita y griegas por contrato, y una tabla de volatilidad histórica e implícita por acción. Se actualiza a diario
- **Precios de las acciones, dividendos y splits.** Yahoo Finance con `yfinance`
- **Tasas y volatilidad de mercado.** FRED, tasas del Tesoro de 1 mes a 1 año, VIX y VIX a 3 meses

Detalle, números y problemas conocidos en [docs/datos.md](docs/datos.md)

## Cómo reproducir

```
python -m venv .venv
.venv/Scripts/python -m pip install -r requirements.txt
.venv/Scripts/python scripts/clone_data.py              # baja dolt y clona la base (3.8 GB)
.venv/Scripts/python scripts/export_data.py             # pasa la base a parquet
.venv/Scripts/python scripts/download_external.py fred prices info
.venv/Scripts/python scripts/build_panel.py            # spot, pago al vencimiento y rivales por contrato
.venv/Scripts/python scripts/build_features.py         # universo de modelado con features ex ante
.venv/Scripts/python scripts/baseline.py folds         # rivales y baselines en los folds walk forward
```

Modelo final (configuración en `config/modelo_final.json`, código en `src/opciones/modelo_final.py`)

```
set OMP_NUM_THREADS=14
.venv/Scripts/python scripts/train_final.py            # entrena con todo el train anterior al test y guarda en artifacts/modelo_final
.venv/Scripts/python scripts/predict.py                # aplica el modelo al test, artifacts/predicciones_test.parquet
.venv/Scripts/python scripts/evaluar_test.py           # evaluación única en test, reports/modelos/test.md y test_*.csv
.venv/Scripts/python scripts/verificar_final.py --fold f7   # el mismo código entrenado en un fold reproduce la validación
```

Nada de `data/` ni `tools/` se versiona

## Estructura

```
src/opciones/   data (único acceso a archivos), targets (spot, tasas, pago), features, features_extra, colas (capa de precio),
                modelo_final (ensamble final), evaluation, pricing (Black-Scholes e IV), metrics, leakage, stats (tests pareados),
                tracking (runs y decisiones)
scripts/        pipeline de datos, panel, auditoría de leakage y control de estilo
scripts/eda/    análisis exploratorio (calidad, vars, target, senal)
reports/eda/    reportes del EDA, figuras en reports/figures/eda/ y reports/figures/presentacion/
reports/modelos/ baseline, selección de modelos (integrador.md) y evaluación en test (test.md)
tests/          tests de cada módulo
docs/           planteo, datos, EDA y decisiones
runs/           un json por corrida y un índice
```

## Reglas del repo

- Cada commit pasa por un hook que revisa estilo, corre la auditoría de leakage y los tests
- Cada decisión queda en `docs/decisiones.md` con su test estadístico y el commit
- Cada corrida queda en `runs/` con tiempos, parámetros, datos y métricas
- La auditoría rechaza como feature cualquier dato de la cotización del mismo día (bid, ask, IV, griegas). Los valores de una fecha anterior llevan sufijo `_prev` o `_lagN`
- La auditoría revisa las features del baseline (`config/features.json`) y las 45 del modelo final (`config/modelo_final.json`)
- Las cifras de prima y estrategia del EDA están recalculadas sin el período de test en [reports/eda/senal.md](reports/eda/senal.md), sección Sin el período de test
