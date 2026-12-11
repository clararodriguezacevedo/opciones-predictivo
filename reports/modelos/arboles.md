# Busqueda de arboles para la vol efectiva (agente arboles)

Resumen, los arboles estan en un techo. La busqueda (125 trials en 4 estudios) encontro configuraciones que mejoran el objetivo en f1 a f6 de 1.69% a 1.77% sobre BS con HV, pero contra el punto de partida la ganancia es 0.07% del ECM, apenas significativa pareando por vencimiento, y no se sostiene en f7 salvo con la correccion de colas completa. Los hiperparametros de los arboles casi no importan, lo que mueve la aguja es la perdida mediana y cuanto se encoge la correccion de colas

## Como se busco
- Target `log(rv_hasta_venc / base)` con base `w * log_iv_atm_prev + (1 - w) * log_hv` (w = 1 IV ATM anterior, w = 0 HV, intermedio blend), precio con BS, correccion de colas por tramo de moneyness juntando calls y puts, factor encogido `f ** alpha` y tramos 4, 6 o 9
- Codigo `src/opciones/arboles.py` (modelo `TreeVol`, metricas) y `scripts/sel_arboles.py` (optuna, confirmar, pareado)
- Optuna TPE multivariado semilla 42, MedianPruner por fold (valor intermedio la media acumulada), objetivo media de la mejora sobre `p_bs_hv` en f1 a f6 menos 2 veces la suma de folds negativos, validacion `u < 0.25`, train cache de 1 M filas, 30 features `sin_mercado`
- Storage journal de archivo `%TEMP%/opciones_optuna/arboles.journal` con `JournalFileOpenLock`. Sqlite no se pudo usar (la politica de Windows bloquea la DLL de sqlalchemy) y el lock por symlink pide privilegios
- Early stopping con corte temporal interno, ultimo 10% de fechas del train como validacion y train interno solo con vencimientos anteriores al corte (purga). Modos como hiperparametro `ninguno` (iteraciones fijas), `perdida` (para con la perdida del modelo en la validacion interna, paciencia 50) y `perdida_refit` (igual y reentrena con todo el train)
- Tope de tiempo por fold (300 s en la primera ronda, 120 a 150 s en las acotadas), los trials que lo pasan se podan

## Estudios (objetivo en f1 a f6 con validacion submuestreada, punto de partida 0.01657)
| Estudio | Espacio | Trials | Completos | Podados | Mejor | Mejora mid media |
|---|---|---|---|---|---|---|
| hgb | amplio, todas las opciones del pedido | 56 | 34 | 21 | 0.01746 (trial 36) | 0.00945 |
| xgb | amplio | 7 | 6 | 0 | 0.01684 | 0.00881 |
| xgb2 | acotado a arboles chicos con early stopping | 38 | 26 | 12 | 0.01743 (trial 1) | 0.00942 |
| hgb2 | acotado a la region buena de hgb, quantile 0.4 a 0.6, mas restricciones de interaccion | 24 | 15 | 8 | 0.01744 (trial 0, el mejor de hgb reencolado) | 0.00943 |

Trials de 1 a 4 minutos (6 folds), por eso fueron 125 y no cientos. El xgb amplio se corto a los 6 trials por lento (un trial de 17 minutos). Trials en `arboles_trials_<estudio>.csv` (en `arboles_trials_hgb.csv` las filas podadas quedaron desalineadas por un bug de columnas ya corregido, las completas estan bien y el journal tiene todo)

Lo que eligio la busqueda, consistente en los dos estudios de cada familia
- Perdida mediana (quantile 0.5 o absolute_error en HGB, absoluteerror o pseudohuber con pendiente chica en XGB) por sobre squared_error
- Arboles poco profundos (profundidad 2 a 4), mucha regularizacion L2, `max_features` o `colsample_bytree` 0.3 a 0.4
- Restriccion de interaccion `contrato_vs_accion` (contrato con vol y superficie por un lado, caracteristicas de la accion con vol por el otro)
- Base IV (w de 0.85 a 1), la HV pura queda ultima (0.0158). Cola de 6 tramos con alpha 0.45 a 0.55
- Early stopping `perdida` sin refit, monotonas `ninguna`, max_bins 63

## Mejor HGB (`arboles_mejor.json`, clave `hgb`)
`loss=quantile 0.5, learning_rate=0.0566, max_iter=252 (es perdida, no llega a frenar), max_leaf_nodes=22, max_depth=2, min_samples_leaf=2012, l2_regularization=11.79, max_features=0.346, max_bins=63, interaction_cst contrato_vs_accion`, base IV, cola 6 tramos alpha 0.475

## Mejor XGB (clave `xgb`)
`objective=reg:absoluteerror, eta=0.06, max_iter=400 con early stopping (381 arboles mediana), depthwise max_depth=3, min_child_weight=100, subsample=0.8, colsample_bytree=0.35, lambda=10, alpha=1e-4, gamma=0, max_bin=64, interaction_constraints contrato_vs_accion`, base IV, cola 6 tramos alpha 0.5. Es la configuracion del mejor HGB traducida a mano y encolada, ningun trial de TPE la supero

## Confirmacion en 7 folds con validacion completa (train 1 M filas)
Mejora sobre BS con HV en %

| Modelo | f1 | f2 | f3 | f4 | f5 | f6 | media f1-f6 | mediana f1-f6 | **f7** | mid mediana f1-f6 | mid f7 | precio/pago OTM lejos | OTM muy lejos |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| punto_partida | 0.82 | 1.63 | 1.20 | 1.49 | 2.13 | 2.84 | 1.69 | 1.56 | 1.41 | 0.82 | 0.37 | 1.06 | 1.01 |
| hgb_mejor | 0.83 | 1.79 | 1.25 | 1.53 | 2.16 | 3.06 | 1.77 | 1.66 | 1.36 | 0.95 | 0.31 | 0.91 | 0.79 |
| xgb_mejor | 0.84 | 1.79 | 1.26 | 1.52 | 2.17 | 3.06 | 1.77 | 1.65 | 1.38 | 0.95 | 0.33 | 0.90 | 0.79 |
| hgb_mejor alpha 0.75 | 0.83 | 1.76 | 1.20 | 1.61 | 2.14 | 3.02 | 1.76 | 1.69 | 1.45 | 0.91 | 0.41 | 1.00 | 0.88 |
| xgb_mejor alpha 0.75 | 0.84 | 1.77 | 1.21 | 1.59 | 2.15 | 3.02 | 1.76 | 1.68 | 1.45 | 0.92 | 0.40 | 0.98 | 0.87 |
| hgb_mejor alpha 1 | 0.77 | 1.67 | 1.12 | 1.67 | 2.08 | 2.95 | 1.71 | 1.67 | 1.51 | 0.83 | 0.46 | 1.09 | 0.97 |
| xgb_mejor alpha 1 | 0.80 | 1.69 | 1.14 | 1.65 | 2.11 | 2.94 | 1.72 | 1.67 | 1.49 | 0.84 | 0.44 | 1.07 | 0.96 |
| hgb_mejor refit | 0.88 | 1.74 | 1.30 | 1.48 | 2.18 | 3.06 | 1.77 | 1.62 | 1.33 | 0.98 | 0.28 | 0.91 | 0.79 |
| partida con alpha 0.5 | 0.84 | 1.70 | 1.27 | 1.39 | 2.17 | 2.93 | 1.72 | 1.49 | 1.32 | 0.89 | 0.27 | 0.93 | 0.85 |
| partida con perdida mediana | 0.86 | 1.56 | 1.22 | 1.53 | 2.14 | 2.94 | 1.71 | 1.55 | 1.42 | 0.88 | 0.38 | 1.04 | 0.96 |

Todos ganan los 7 folds a BS con HV y al mercado. Sesgo total entre 0.995 y 1.01 en todos. Mejora sobre BS con IV anterior 0.7 a 0.9% en todos. Precio/pago en OTM es la mediana de los 7 folds. Detalle en `arboles_confirmar_{base,variantes,alpha075,tamano}.csv`

### Pareado por vencimiento contra el punto de partida (507 pares fold y vencimiento, ECM sumado, `stats.paired_compare`, `arboles_pareado.csv`)
| Candidato | Vencimientos que gana | Cambio del ECM medio | IC 95% | p sign flip | rank biserial (positivo, el candidato pierde el vencimiento tipico) |
|---|---|---|---|---|---|
| hgb_mejor | 282 | -0.066% | -0.15% a -0.01% | 0.064 | 0.03 |
| xgb_mejor | 283 | -0.072% | -0.15% a -0.02% | 0.026 | 0.02 |
| hgb_mejor alpha 0.75 | 189 | -0.074% | | 0.008 | 0.17 |
| xgb_mejor alpha 0.75 | 213 | -0.076% | | 0.002 | 0.11 |
| hgb_mejor alpha 1 | 169 | -0.040% | -0.11% a +0.02% | 0.20 | 0.22 |
| partida con perdida mediana | 196 | -0.021% | | 0.14 | 0.12 |

Contra BS con HV todos bajan el ECM 1.7% y contra el mercado 0.5% con p de Wilcoxon menor a 1e-7

### Tamano de train y semillas
- 2 M y 4 M filas no mejoran (hgb_mejor 4 M f1-f6 identico a 1 M, f7 1.34 contra 1.36, alpha 1 con 2 M y 4 M igual que con 1 M). La curva sigue plana tambien con estos arboles, 1 M alcanza
- Bagging de 5 semillas (42 a 46) no cambia nada (hgb 1.77 y f7 1.36, xgb f7 1.39), la aleatoriedad de `max_features` y `subsample` no aporta varianza que promediar. Cuesta 5 veces el tiempo

## Que no funciono
- Elegir la cantidad de arboles por el ECM del precio en la validacion interna, elegia 2 a 4 arboles (un semestre reciente es una sola realizacion de vol, demasiado ruido). Se usa la perdida del modelo
- Base HV pura y blends con w bajo, peores que la IV en todos los estudios
- Arboles profundos y muchas iteraciones sin early stopping, peores y lentos
- Restricciones monotonas (saltos, reporte, volvol), neutras o peores
- `perdida_refit` igual que sin refit
- Mas filas y mas semillas, nada
- XGB no supera a HGB, mismo techo con el doble de tiempo

## Recomendacion para el integrador
- La ganancia de tunear los arboles es del orden de 0.07% del ECM y el f7 no la confirma con alpha menor a 1. No vale la pena complejizar por eso
- El encogimiento de la cola (alpha 0.5) gana ECM subvaluando OTM muy lejos (precio/pago 0.79), pierde la calibracion que tenia el punto de partida (1.01). Si se quiere un arbol tuneado, la opcion equilibrada es `hgb_alpha075` del json, mejor ECM pareado (-0.074%, p 0.008), f7 1.45 contra 1.41, mid f7 0.41 contra 0.37, OTM lejos 1.00 y muy lejos 0.88, aunque pierde el vencimiento tipico (gana 189 de 507), su ganancia viene de pocos vencimientos grandes
- Si se prioriza simplicidad y calibracion de colas, el punto de partida sigue siendo competitivo
- Tiempo de fit del mejor HGB 12 s por fold con 1 M filas, XGB 21 s

## Reproducir
- Busqueda `.venv/Scripts/python scripts/sel_arboles.py optuna --familia hgb2 --estudio hgb2 --hasta 06:00` (familias hgb, xgb, hgb2, xgb2)
- Confirmacion `.venv/Scripts/python scripts/sel_arboles.py confirmar --configs reports/modelos/arboles_mejor.json --tag mejor` y `... pareado --tag base,variantes,alpha075`
- Una config con `"n_train": 4000000` entrena con mas filas leidas de la tabla, `"seeds": [...]` hace bagging
