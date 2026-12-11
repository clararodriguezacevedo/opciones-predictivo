# Guía para la selección de modelos

Punto de partida para entrenar y comparar modelos. Todo lo de acá está construido y corre, los números salen de los runs `build_features_*`, `curva_aprendizaje` y `baseline` en `runs/`. El test (cotizaciones desde 2025-07-01) no se miró, solo se contaron sus filas

## Qué hay listo

| Pieza | Dónde | Qué hace |
|---|---|---|
| Partición | `config/split.json`, `data.load_split`, `data.fold_masks` | test desde 2025-07-01, hueco de 63 días, 7 folds walk forward (6 semestrales 2022 a 2024 y enero a abril 2025). Cada fold entrena con las cotizaciones hasta el inicio menos 63 días **y** vencimiento anterior al inicio, y valida con vencimientos anteriores al test |
| Auditoría | `scripts/check_leakage.py`, `leakage.check_fold_masks` | aplica las máscaras a los pares fecha y vencimiento del universo (`artifacts/fechas_vencimientos.csv`) y verifica que ningún pago de train mire el período evaluado ni la validación mire el test |
| Features | `src/opciones/features.py`, `config/features.json` | 33 features con información hasta la cotización anterior (más spot, HV, plazo, VIX y tasa del cierre) |
| Tabla | `data/processed/features/`, `data.load_features` | 80.2 M filas del universo con claves, features, target `y = pago_desc / spot`, rivales y columnas de tramo. Columna `u` para muestras reproducibles y anidadas |
| Evaluación | `src/opciones/evaluation.py` | ECM, R², mejora contra cada rival en las mismas filas, sesgo precio sobre pago, calibración por deciles, lectura cara o barata contra bid y ask, desgloses por tramo. IC por bootstrap de bloques de vencimiento, pareado por vencimiento con `stats.paired_compare` |
| Baseline | `scripts/baseline.py`, [baseline.md](baseline.md) | rivales, lineal, HGB directo y HGB de vol efectiva en los 7 folds |

## Universo y tabla

Embudo sobre el panel completo (`embudo_universo.csv`)

| Etapa | Filas |
|---|---|
| panel | 122.9 M |
| con pago y spot | 119.5 M |
| limpio (sin bid cero, cruzadas, spot discrepante, eventos) | 99.9 M |
| sin feriados con cadena copiada | 95.8 M |
| sin ask debajo del intrínseco (tolerancia 0.5% del spot) | 95.7 M |
| DTE 7 a 60 | 86.6 M |
| abs(log K/S) hasta 0.30 | 81.4 M |
| **mid de al menos 0.10** | **80.2 M** |

- Son 3.5 M filas menos que los 83.7 M del EDA porque acá se aplican además los dos filtros de calidad que el EDA decidió pero `senal` no usaba (feriados con la cadena del día anterior copiada, 4.2 M, y ask bajo el intrínseco, 30 mil). Los sábados quedan (son el cierre del viernes)
- Filas por fold, train 17.0 M (f1) a 44.8 M (f7), validación 4.2 M a 6.0 M. Train final (hasta 2025-04-29) 51.8 M, test 25.7 M (solo contadas)
- Las cotizaciones congeladas (bid y ask iguales a la anterior con la acción moviéndose) quedan en la tabla con la columna `congelada`, la evaluación las saca del rival mercado

## Features

`config/features.json`, 33 features. Todo lo que sale de opciones o de la historia de la acción se toma de la fecha anterior de la acción (`asof_join` estricto, tolerancia 14 días). Del mismo día solo spot, HV, plazo, strike, VIX y tasa

| Grupo | Features |
|---|---|
| contrato | `log_moneyness`, `otm`, `mny_hv` (log K/S sobre HV raíz T), `mny_std_prev` (con IV ATM anterior), `T`, `es_call`, `dias_cot_prev` |
| volatilidad | `log_hv`, `log_iv_prev`, `log_iv_hv_prev`, `log_iv_atm_prev`, `log_ivatm_hv_prev`, `sonrisa_prev` (log IV propia sobre ATM), `otm_x_iv_hv_prev` |
| superficie anterior | `skew_prev`, `curv_prev` (cuadrática en log K/S sobre raíz T con las OTM del vencimiento más cercano a 30 días), `pend_plazo_prev` (por 30 días), `skew_rel_prev` (skew menos su p90 de 250 cotizaciones) |
| dinámica de la IV | `rev_iv_prev` (IV ATM contra su media de 60 días), `volvol_prev` (desvío de los cambios de log IV ATM en 120 días) |
| liquidez y tamaño | `spread_atm_prev`, `frac_bid0_prev`, `log_n_cadena_prev`, `log_mid_s_prev` (medio anterior del contrato sobre spot), `log_spot` |
| saltos | `frec_saltos_prev` (retornos mayores a 3 desvíos en 365 días, sin splits) |
| reportes | `dias_desde_reporte_prev`, `dias_hasta_reporte_prev`, `reporte_en_plazo_prev` (caída de IV de más de 15% que no rebota, conocida recién en la cotización siguiente, próximo con ciclo de 91 días) |
| sobreprima histórica | `enc_mid_12m_prev` (log precio sobre pago de la acción en los vencimientos cumplidos de los últimos 12 meses, encogido con previo de 3 vencimientos) |
| mercado | `log_vix`, `pend_vix`, `tasa_3m` (constantes por fecha, ver advertencia) |

Columnas que no son features, `y`, rivales `p_bs_hv`, `p_bs_iv_prev`, `p_mid`, `bid_s`, `ask_s`, `spread_rel`, `congelada`, `rv_hasta_venc` (para la vol efectiva), `vixcls`, `dte`, `spot`, `r`, `u` y dos opcionales

- `log_dolar_vol_prev` (volumen en dólares de Yahoo) **no está en las features**. Falta justo en las 518 acciones sin Yahoo, que son casi todas las que dejaron de cotizar, así que su faltante anticipa la desaparición de la acción (supervivencia). El tamaño entra por `log_spot`, `log_n_cadena_prev` y `spread_atm_prev`, que existen para todas
- `hv_vieja_prev` (log vol realizada de 2 semanas sobre 4, con la serie de spot) está en la tabla para probarla, no en las features
- La paridad put call anterior no se agregó (insights.md, no aporta)

## Curva de aprendizaje (cuántas filas hacen falta)

HGB de sondeo (300 iteraciones, learning rate 0.1, 31 hojas, hoja mínima 500, sin early stopping) entrenado con muestras anidadas de `u` y evaluado en la validación completa del fold. Dos réplicas disjuntas hasta 1 M filas. `curva_aprendizaje_*.csv`

| Filas de train | f1 vol sin mercado | f4 vol sin mercado | f4 directo sin mercado | f1 vol con mercado | f1 directo con mercado | Segundos de fit (vol, directo) |
|---|---|---|---|---|---|---|
| 50 mil | +0.65% / +0.64% | +1.21% / +1.25% | -3.7% / -3.3% | -3.4% / -8.0% | -24% / -13% | 2 / 22 |
| 200 mil | +0.69% / +0.66% | +1.22% / +1.25% | -1.2% / -2.0% | -6.8% / -3.6% | -13% / -16% | 3 / 17 |
| 1 M | +0.73% / +0.70% | +1.24% / +1.24% | -0.7% / -1.2% | -2.8% / -3.4% | -13% / -21% | 12 / 23 |
| 3 M | +0.71% | +1.24% | -1.0% | -5.4% | -35% | 35 / 41 |
| 8 M | +0.75% | +1.25% | -1.6% | -2.1% | -18% | 105 / 110 |

(mejora sobre BS con HV, las dos cifras son las dos réplicas)

- **La vol efectiva está en meseta desde 50 mil filas.** De 50 mil a 8 M la mejora cambia 0.1 punto y las réplicas difieren en 0.04. El techo lo pone la cantidad de vencimientos y no la de filas (efecto de diseño de 86 a 89 en el EDA)
- **El target directo no converge con más filas**, oscila entre réplicas varios puntos porque lo domina el drift del período. Más filas no lo arreglan
- **Con VIX y tasa el modelo empeora y se vuelve inestable** en las dos variantes
- **Tamaño propuesto para la selección, 1 M filas por fold.** Sobra para la vol efectiva y deja el fit de un HGB en 5 a 25 segundos, así una grilla de 30 configuraciones por 7 folds entra en una hora. Para el modelo final alcanza con 2 M a 4 M (no hay ganancia medible arriba de 1 M). Si una familia nueva (red, modelos con interacciones profundas) muestra pendiente, repetir la curva con `baseline.py curva --objetivo ...`

## Baseline

Detalle en [baseline.md](baseline.md). Mejora sobre BS con HV, mediana de los 7 folds

| Candidato | Mediana | Folds que gana |
|---|---|---|
| BS con IV anterior | +0.9% | 6 de 7 |
| mercado al medio | +1.1% | 6 de 7 |
| lineal (4 features) | -11.1% | 0 de 7 |
| HGB directo, defaults | +0.1% | 4 de 7, -16% en 2022 S1 |
| **HGB vol efectiva, defaults** | **+1.3%** | **7 de 7**, y 6 de 7 contra el mercado |

## Qué probar y por qué

La evidencia cambia el orden que sugería el EDA. **La familia principal es "pronosticar la vol efectiva y valuar con un modelo de precio sin drift"**, el pago directo queda como comparación y solo si se lo hace neutral al drift

1. **Vol efectiva con HGB (principal).** Target log(rv/HV) o log(rv/IV ATM anterior) (probar las dos bases). Pérdida cuadrática en log, después calibrar el nivel, E[pago] con BS no es BS con E[vol] (convexidad), ajustar un factor por tramo de moneyness o usar como target la vol implícita del pago agregado. Hiperparámetros `learning_rate` 0.03 a 0.1, `max_leaf_nodes` 7 a 63, `min_samples_leaf` 200 a 5000, `l2_regularization` 0 a 10, `max_iter` 200 a 1000 con early stopping en un fold interno temporal (no el split aleatorio por defecto de sklearn, que mezcla fechas)
2. **Colas, el punto débil.** La vol efectiva subvalúa las OTM (0.70 a 0.90) porque una vol lognormal no tiene colas. Opciones, (a) vol efectiva por contrato (target la vol que hace que BS iguale el pago esperado del tramo, aprendida con moneyness como feature), (b) mezcla de dos lognormales o Student t con un parámetro de cola predicho, (c) corrección multiplicativa por tramo de moneyness aprendida en train
3. **Pago directo neutral al drift (comparación).** Restar el drift del train antes de aprender, por ejemplo usar como target el pago con S_T reescalado para que el retorno medio de cada vencimiento sea el libre de riesgo, o entrenar solo con OTM y derivar ITM por paridad put call. Pérdidas cuadrática, Poisson y Tweedie (potencia 1.2 a 1.8), nunca absoluta
4. **Lineal regularizado y GAM sobre la base BS.** Ridge o Lasso sobre log(rv/HV) con splines (`SplineTransformer`, 5 a 10 nodos) de log HV, log(IV/HV), moneyness, T y las interacciones con `otm` (`otm_x_iv_hv_prev`). Es el candidato interpretable para la presentación. Alpha de 1e-4 a 10 en escala log
5. **Red MLP de sklearn** sobre el mismo target de vol, con Yeo-Johnson o cuantiles en las features (variables.md), capas (64, 32) a (128, 64, 32), `alpha` 1e-5 a 1e-2, early stopping temporal. Solo si el HGB muestra que hay interacciones que el GAM no capta
6. **VIX y tasa.** Solo como ablación, con `l2_regularization` alta o en interacción con features del contrato, y validado en los 7 folds. La ablación por defecto los saca (`--sin-mercado`)
7. **Ablaciones de features** por grupo (tabla de arriba) con el HGB de vol, quitando un grupo por vez. Probar también `hv_vieja_prev`, `log_dolar_vol_prev` (sabiendo el problema de supervivencia) y DTE hábil
8. **Pesos.** Con pago/S las ITM profundas dominan el ECM (59% de la varianza). Si la lectura de cara o barata importa en OTM, reportar también la mejora por tramo y probar pesos por tramo de moneyness

## Cómo comparar

- Siempre los 7 folds de `data.fold_masks`, entrenando con la muestra de 1 M filas (`baseline.fold_rows(fold, "train", cols, sample=1e6 / n_train_rows(fold))`) y evaluando en la validación completa con `evaluation.evaluate`
- Métrica principal la mejora sobre BS con HV, reportada por fold y como mediana entre folds (el fold 1 con 2022 bajista y el que incluya crisis dominan el promedio). Secundarias mejora sobre el mercado y el mercado líquido, sesgo precio sobre pago y calibración por deciles
- Comparación entre dos candidatos, pareada por vencimiento, juntar los vencimientos de los 7 folds en `stats.paired_compare` sobre el ECM por vencimiento (unos 290 vencimientos, MDE cercano a 0.5% según senal.md). Un vencimiento puede tener cotizaciones en dos folds consecutivos, sumar el error por vencimiento antes de comparar
- Elegir con la mediana entre folds y la cantidad de folds ganados, no con el mejor fold. El fold 7 (enero a abril 2025) es la última validación antes del test
- Cada corrida con `tracking.run`, parámetros y features en el run. Una decisión por familia con `tracking.log_decision`

## Tiempos medidos

- `build_features.py superficie` 1.5 minutos, `tabla` 15 minutos (7 a 10 segundos por mes), 4.9 GB en disco
- Carga de un fold (1 M de train más 4 a 6 M de validación con 45 columnas) 30 a 60 segundos
- Fit con 1 M filas, lineal 1 segundo, HGB defaults 9 a 11 segundos (directo) y 5.5 (vol), HGB de sondeo con 300 iteraciones 12 a 23 segundos. Con 8 M filas 100 a 110 segundos
- `evaluation.evaluate` con tramos y 1000 remuestreos sobre 5 M filas, unos 20 segundos por candidato
- `baseline.py folds` completo (7 folds, 6 candidatos) 12.5 minutos

## Comandos

```
.venv/Scripts/python scripts/build_features.py superficie           # superficie y sumas por vencimiento, 1.5 min
.venv/Scripts/python scripts/build_features.py tabla                # tabla mes a mes, 15 min, --force para rehacer, --desde/--hasta
.venv/Scripts/python scripts/baseline.py curva --fold f1 --objetivo vol --sin-mercado
.venv/Scripts/python scripts/baseline.py folds --muestra 1000000 --sin-mercado
.venv/Scripts/python scripts/check_leakage.py
.venv/Scripts/python -m pytest -q
```

En código

```python
from opciones import data, evaluation, features as ft
split = data.load_split()
df = data.load_features(start="2019-01-01", end="2021-12-31", columns=[...], sample=0.06)   # u < 0.06
tr, va = data.fold_masks(df["date"], df["expiration"], split)["f1"]
res = evaluation.evaluate(valid.assign(pred=p), n_boot=1000)   # res.to_dict(), res.resumen(), res.tramos, res.cara_barata
```

## Pendientes

- Estrategia en test (cara o barata, cruzando el spread, con y sin cobertura delta) va con el modelo final, `evaluation.cheap_rich` ya da la lectura por bid y ask
- Anexo de estrés con test desde 2025-01-01, cambiar `test_start` en una copia de la config y reconstruir solo las máscaras (la tabla no cambia)
- `dte_habil` y `plazo_invertido` de insights.md no se construyeron (prioridad baja)
- El encoding `enc_mid_12m_prev` usa la sobreprima al medio, falta la variante sobre OTM (redundante según insights.md)
