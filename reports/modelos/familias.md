# Familias que no son boosting (búsqueda nocturna, agente familias)

## Protocolo

- Target vol efectiva `log(rv_hasta_venc / base)` con base IV ATM anterior (HV si falta), valuación con BS y cola pooled, igual que `VolModel(..., base="iv", cola="pooled")`
- 30 features de `bl.feature_list(sin_mercado=True)`, el mismo train de 1 M filas por fold del cache de selección
- Preproceso común (`Prep` en `scripts/sel_familias_modelos.py`), winsorizado en p0.1 y p99.9 del train, mediana para faltantes, un indicador por patrón de faltante distinto, transformación según la familia
- Optuna TPE (semilla 42) con MedianPruner fold a fold. Objetivo, media de la mejora sobre `p_bs_hv` en f1 a f6 más 2 veces la suma de los folds negativos (ninguno quedó negativo), en la submuestra `u < 0.25` de la validación. En los trials la cola se estima con 300 mil filas del train
- El storage sqlite de Optuna no carga (la política de Windows bloquea la DLL de sqlalchemy). Los estudios quedan en un journal de Optuna, `%TEMP%/opciones_optuna/familias.journal`, retomable igual. Trials también en `familias_trials_*.jsonl` (los `.csv` de gam y mlp tienen columnas corridas, usar el journal)
- Confirmación en los 7 folds con la validación completa, f7 aparte, y pareado por (fold, vencimiento) contra el punto de partida
- Punto de partida recalculado (`hgb_ref`, HGB `max_iter=100` sobre el mismo train), en la submuestra de tuning vale 1.768% de objetivo

La noche se cortó dos veces por límite de uso y una cadena murió por un error de sintaxis mío en el logueo, así que la búsqueda quedó más corta de lo planeado, ET y GAM Huber quedaron confirmados a medias y los ensambles no llegaron a correr

## Resultados confirmados (validación completa, mejora en % sobre BS con HV)

| Modelo | f1 | f2 | f3 | f4 | f5 | f6 | media f1 a f6 | f7 | mediana mid | folds mid | mediana iv_prev | sesgo | OTM lejos | OTM muy lejos |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| lin (Huber) | 0.80 | 1.61 | 1.44 | 1.54 | 2.36 | 3.06 | 1.80 | **1.58** | 0.81 | 7 | 0.84 | 1.010 | 1.14 | 0.99 |
| hgb_ref | 0.81 | 1.62 | 1.40 | 1.51 | 2.46 | 2.97 | 1.80 | 1.42 | 0.77 | 7 | 0.78 | 1.005 | 1.06 | 1.01 |
| mlp (3 semillas) | 0.77 | 1.70 | 1.42 | 1.50 | 2.44 | 2.92 | 1.79 | 1.27 | 0.79 | 7 | 0.87 | 1.002 | 1.05 | 1.01 |
| gam | 0.71 | 1.58 | 1.25 | 1.62 | 2.36 | 2.96 | 1.74 | 1.52 | 0.62 | 7 | 0.67 | 1.011 | 1.18 | 1.08 |

Confirmación parcial (la corrida se cortó)

| Modelo | f1 | f2 | f3 | resto |
|---|---|---|---|---|
| et (150 árboles) | 0.82 | 1.64 | 1.40 | sin confirmar |
| gamh (GAM con Huber) | 0.81 | | | sin confirmar |

Todos los confirmados ganan a BS con HV, al mercado y a BS con IV anterior en los 7 folds. Sesgo total cerca de 1, el GAM sobrevalúa las OTM lejos (1.18)

Pareado por (fold, vencimiento) contra `hgb_ref`, 510 vencimientos, ECM sumado por vencimiento (`familias_pareado.csv`)

| Modelo | mejora total vs hgb | vencimientos donde es mejor | donde es peor | p sign flip (media) | p Wilcoxon |
|---|---|---|---|---|---|
| lin | +0.03% | 157 | 353 | 0.36 | 1.6e-8 |
| gam | -0.02% | 156 | 354 | 0.62 | 5.2e-10 |
| mlp | -0.03% | 269 | 241 | 0.23 | 0.32 |

Lectura, en el total ninguno se distingue del HGB (diferencias de 0.03 puntos, p de la media lejos de 0.05). El lineal y el GAM pierden en la mayoría de los vencimientos chicos y compensan en pocos grandes, el MLP empata vencimiento a vencimiento

## Por familia (tuning en la submuestra, objetivo en %)

| Familia | trials completos (podados) | mejor objetivo | mejor configuración |
|---|---|---|---|
| hgb_ref (referencia) | | 1.768 | |
| MLP | 27 (23) | **1.781** | (128, 64) relu, alpha 1.2e-5, lr 5e-4, batch 256, entradas estandarizadas, 600 mil filas, corte temprano temporal con el 10% final de fechas del train |
| Lineal | 11 (3) | 1.773 | HuberRegressor epsilon 1.13, alpha 4.18, estandarizado, con cuadrados y productos de 6 features clave, 200 mil filas |
| GAM con Huber | 7 (0) | 1.766 | estructura del mejor GAM, IRLS de Huber epsilon 1.20, alpha 3.75e4, 11 nudos |
| ExtraTrees | 6 (0) | 1.763 | max_features 0.74, min_samples_leaf 22, max_samples 0.47, 60 árboles en tuning |
| RandomForest | 4 (0) | 1.743 | mismos hiperparámetros que ET |
| GAM | 18 (27) | 1.715 | splines de grado 1, 12 nudos uniformes sin transformar, P-splines (diferencias de orden 2) alpha 6.4e4, interacciones moneyness por plazo, reporte por plazo y call por moneyness (7 nudos), polinomio de grado 2 |
| kNN | 1 (0) | 1.483 | 5 features (log K/S, T, log IV/HV, log HV, es_call), k 312, 300 mil filas, muy lento al predecir |

Dentro de los lineales, Huber 1.773, ridge 1.718, elastic net 1.716, lasso 1.673

### Qué aprendimos

- **La pérdida robusta es lo que más mueve.** Huber sobre el log de la vol le gana a ridge por 0.055 puntos y el GAM con Huber sube de 1.715 a 1.766. El log de rv tiene colas pesadas (saltos, reportes) y el ECM en log persigue esos casos. Probarla en el boosting (`loss="absolute_error"` o cuantil en HGB, `reg:pseudohubererror` en xgboost) es la recomendación más concreta
- Un lineal robusto con 21 términos cuadráticos empata al HGB en f1 a f6 y le gana en f7. Casi toda la señal es suave en pocas variables (moneyness, plazo, IV/HV, HV)
- El GAM prefiere splines lineales muy penalizados, más interacciones no sumaron. IV/HV por otm y HV por plazo no entraron en los mejores trials
- El MLP necesita lr bajo y batch chico, el corte temprano temporal frena en pocas épocas. Gana al HGB en f2 y f3 y pierde en f7
- Los bosques necesitan hojas chicas y muchas features por corte, en f1 a f3 empatan al HGB pero cuestan unas 25 veces más (6 minutos por fold con 150 árboles)
- kNN queda 0.3 puntos abajo, descartado

## Figuras

No llegaron a generarse. `scripts/sel_familias_fig.py gam --fam gamh` arma las curvas parciales del GAM (`reports/figures/modelos/familias_gam_parciales.png` y `familias_gam_mny_T.png`) en un par de minutos

## Ensambles

No llegaron a correr. `scripts/sel_familias_ens.py ensambles --modelos hgb_ref gam mlp lin` está listo (promedio simple y pesado, pesos en f1 a f6 sobre la submuestra, aplicados en f7, en espacio del precio y del log de la vol con la cola recalculada) y corre con las predicciones ya guardadas

## Predicciones guardadas

`C:\Users\Asus\AppData\Local\Temp\opciones_familias\pred_{modelo}_{fold}.parquet` con claves date, act_symbol, expiration, strike, es_call más `pred` (precio sobre spot con cola) y `pred_logvol` (log sigma antes de la cola), validación completa

- Los 7 folds de hgb_ref, gam, mlp y lin
- f1 a f3 de et, f1 de gamh (parciales)
- `trlogvol_{modelo}_{fold}.npy` con el log sigma del train (para recalcular la cola de un ensamble en el espacio de la vol) y `por_vencimiento_{modelo}.parquet` con el ECM por vencimiento

## Reproducir

```
.venv/Scripts/python scripts/sel_familias.py prep
.venv/Scripts/python scripts/sel_familias.py ref
.venv/Scripts/python scripts/sel_familias.py estudio lin --minutos 25
.venv/Scripts/python scripts/sel_familias.py confirmar lin
.venv/Scripts/python scripts/sel_familias_ens.py pareado --modelos gam mlp lin
```

`confirmar` toma el mejor trial del journal, o `reports/modelos/familias_params_{fam}.json` si existe. Correr con `OMP_NUM_THREADS=2` o 4. Ajuste por fold, lin 10 a 24 s, HGB 13 s, GAM 18 s, GAM Huber 80 s, MLP de 3 semillas 90 a 140 s, ET 330 a 380 s

## Propuestas para el integrador

- Sumar el lineal Huber (o el GAM Huber) al stacking, rinde igual al HGB y su error difiere en f7
- Probar pérdida robusta en el boosting
- Correr los ensambles con las predicciones ya guardadas antes de entrenar nada nuevo
