# Búsqueda de features para el modelo de vol efectiva (agente features)

## Resumen

- **Conjunto recomendado C2, 45 features**, las 30 de la cache sin `dias_cot_prev` más 16 nuevas, vols realizadas de 5 a 252 ruedas y sus ratios (9), plazo en ruedas hábiles (2), error histórico de la vol efectiva de la acción (3) y beta al mercado (2). Lista exacta en `features_extra_mejor.json`
- Con el modelo fijo y la validación completa, mejora sobre BS con HV de 1.790% a 1.858% en la media de f1 a f6 (+6.8 bp) y de 1.368% a 1.528% en f7 (+16 bp). Sobre el mercado de 0.908% a 0.978% y de 0.319% a 0.480% en f7. Pareado por vencimiento en los 7 folds, gana 309 de 510, IC de la diferencia media excluye cero, Wilcoxon p 0.013
- G (60 features, C2 más momentos, momentum, dinámica de la IV, salto de reporte e IV relativa al mercado) da +8.1 bp en f1 a f6 y +13.6 en f7, empate práctico con C2 (1.3 bp, debajo del piso de ruido de 2 bp) y pareado menos consistente (Wilcoxon p 0.21). Se prefiere C2 por parsimonia
- La ganancia es chica, del orden de 4% de la mejora de la base, y se concentra en 2023 S2, 2024 S2 y 2025. 2024 S1 (f5) es el único fold donde todas las variantes con features nuevas pierden 5 a 7 bp
- Lo que empeora, variables constantes en la fecha (IV del mercado, rango anual de HV e IV) como el VIX, y el grupo de saltos de reporte completo. La prueba con una semana de futuro multiplica la ganancia por 8 a 15 en todos los folds, las versiones correctas no se comportan así

## Protocolo

- Modelo fijo en todas las comparaciones, `VolModel(hgb(max_iter=200, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=1000), feats, base="iv", cola="pooled")` de `scripts/seleccion.py`
- Train, la cache de 1 M filas por fold. Rondas de búsqueda con la validación submuestreada (`u < 0.25`) en f1 a f6, f7 solo de confirmación. Números finales con la validación completa
- Métrica, mejora del ECM sobre `p_bs_hv` (1 - ECM modelo / ECM rival en filas comunes), en las tablas como diferencia contra la base de 30 features en puntos básicos (1 bp = 0.0001 de mejora)
- Código, `src/opciones/features_extra.py` (construcción) y `scripts/sel_features.py` (build, eval, perm, pareado). Resultados por ronda en `reports/modelos/features_extra_r{1..4}.csv` y las configuraciones en `features_extra_r{2..4}.json`

## Variables nuevas y por qué son ex ante

| Grupo | Variables | Fuente y regla de fecha |
|---|---|---|
| rv_ventanas | `log_rv5`, `log_rv10`, `log_rv21`, `log_rv63`, `log_rv126`, `log_rv252`, `rv21_hv`, `rv5_rv63`, `rv21_rv252` | serie de spot (`data.load_spot`), retornos log por raíz de ruedas, sin retornos que parecen split, ventanas de 7 a 365 días corridos que terminan en la fecha. Usa el spot del mismo día, permitido como la HV |
| garch | `log_garch_T`, `log_ewma`, `garch_hv`, `iv_garch_prev`, `mny_garch`, `otm_x_garch_hv` | GARCH(1,1) con varianza objetivo igual a la varianza de las últimas 252 ruedas de la acción, alfa y beta comunes (0.15 y 0.82) por máxima verosimilitud con datos hasta 2021-06-30 (antes del fin de train de f1). Varianza media esperada hasta el vencimiento en ruedas hábiles. EWMA 0.94 |
| momentos | `semi_dn63`, `skew126`, `kurt126`, `max_abs_z21`, `otm_x_semi` | serie de spot hasta la fecha, fracción de varianza a la baja, asimetría y curtosis de retornos, máximo retorno absoluto de 21 ruedas en desvíos de 63 |
| momentum | `drawdown63`, `ret1`, `ret5`, `ret21` | serie de spot hasta la fecha |
| beta | `beta`, `r2_mkt` | covarianza de 252 ruedas con la mediana de los retornos de todas las acciones en cada fecha, solo pasado |
| calendario | `dte_habil`, `frac_no_habil` | calendario de NYSE (feriados fijos, se conocen de antemano) |
| dinamica_iv | `d1_iv_atm_prev`, `d5_iv_atm_prev`, `d1_skew_prev` | superficie (`_superficie.parquet`) pegada con la fecha estrictamente anterior |
| mercado_iv | `mkt_log_iv_prev`, `iv_rel_mkt_prev`, `mkt_d5_iv_prev` | mediana de log IV ATM de todas las acciones, fecha estrictamente anterior |
| rango | `hv_rank`, `d_hv_sem`, `iv_rank_prev`, `log_iv_hi_lo_prev` | `volatility_history`, HV del mismo día, IV de la fecha anterior |
| saltos_rep | `salto_rep_prev`, `salto_rep_ult_prev`, `n_rep_prev`, `hv_rep_hv`, `iv_hvrep_prev`, `rep_x_raizT` | reportes inferidos de la caída de IV (`features.earnings_events`), salto del spot en cada reporte, raíz de la media de saltos al cuadrado de los últimos 8, conocido recién en la cotización posterior a la caída (asof estricto). `hv_rep_hv` = 0.5 log(1 + salto² / (T hv²)) si hay reporte en el plazo |
| enc_error | `enc_err_iv_12m_prev`, `enc_err_hv_12m_prev`, `n_venc_12m_prev` | error medio log(rv / IV ATM anterior) y log(rv / HV) de la acción por vencimiento, solo vencimientos con `expiration < date` y de los últimos 365 días, encogido con 3 vencimientos hacia la media global de la misma ventana. Mismo esquema que `enc_mid_12m_prev` |
| cruces | `mny_rv21`, `sonrisa_x_T`, `ivhv_x_T` | productos de columnas ya ex ante |

Ninguna variable usa el pago ni la vol realizada de un vencimiento no cumplido. Lo único del mismo día es el spot (y lo que se deriva de él) y la HV, como en la cache

## Ronda 1, agregar y quitar grupos (f1 a f6, validación al 25%)

Diferencia de la mejora sobre BS con HV contra la base de 30 features, en bp. La base da 0.81%, 1.61%, 1.34%, 1.50%, 2.34% y 2.98% en f1 a f6 (media 1.76%)

| Config | f1 | f2 | f3 | f4 | f5 | f6 | media |
|---|---|---|---|---|---|---|---|
| base más rv_ventanas | -3.5 | -1.2 | 7.8 | -2.5 | -1.5 | 18.0 | 2.9 |
| base más calendario | -0.5 | 2.8 | 1.9 | 0.8 | -1.1 | 5.0 | 1.5 |
| base más enc_error | 5.4 | -5.1 | 0.5 | -3.5 | 0.1 | 7.5 | 0.8 |
| base más dinamica_iv | -0.3 | 1.1 | -0.6 | 2.0 | -0.7 | 2.8 | 0.7 |
| base más momentum | -4.4 | 3.0 | -1.4 | 6.1 | -2.4 | 0.7 | 0.3 |
| base más beta | 4.7 | 2.0 | -2.3 | 2.7 | -3.8 | -3.1 | 0.0 |
| base más garch | -5.8 | -3.5 | -1.9 | -0.7 | 1.4 | 3.1 | -1.2 |
| base más cruces | -0.5 | -0.5 | -1.6 | -1.4 | -0.2 | -3.2 | -1.2 |
| base más momentos | -7.7 | -3.6 | -0.9 | 2.2 | -4.7 | 2.7 | -2.0 |
| base más saltos_rep | 2.9 | -25.3 | 0.2 | -4.4 | -3.0 | 11.9 | -2.9 |
| base más mercado_iv | -16.7 | 8.4 | -54.9 | -33.3 | -29.8 | 12.4 | -19.0 |
| base más rango | -89.4 | -66.9 | -0.3 | 3.3 | -3.4 | 4.2 | -25.4 |
| todas las nuevas | -4.8 | -20.7 | -14.3 | 8.7 | -12.4 | 30.7 | -2.1 |

- Las de nivel de mercado (`mercado_iv`, constantes en la fecha) empeoran como el VIX, memorizan la fecha. `rango` rompe f1 y f2 (2022), la posición en el rango anual de HV e IV cambia de régimen con el mercado bajista
- Todas juntas pierden, demasiadas variables de fecha y de régimen juntas. La ablación "todas menos un grupo" marca a calendario y rv_ventanas como las que más aportan dentro del conjunto (sacarlas cuesta 3.6 y 2.8 bp contra todas), sacar rango mejora 5 bp

## Ronda 2, selección hacia adelante y sombras

| Config | f1 | f2 | f3 | f4 | f5 | f6 | media | folds mejor |
|---|---|---|---|---|---|---|---|---|
| base más ruido por fila (5 sombras) | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0 |
| base más ruido por fecha (3 sombras) | -8.1 | -2.0 | -1.2 | -5.5 | -2.4 | 5.9 | -2.2 | 1 |
| base más rv y calendario | -5.8 | 3.7 | 8.8 | 1.6 | -0.4 | 22.4 | 5.0 | 4 |
| más enc_error | -0.2 | -1.3 | 8.5 | -1.6 | 2.0 | 26.7 | 5.7 | 3 |
| más dinamica_iv | -1.3 | -1.5 | 8.8 | 0.7 | 1.5 | 27.1 | 5.9 | 4 |
| más beta | 1.7 | -1.1 | 9.6 | 9.1 | -5.1 | 21.4 | 5.9 | 4 |
| más momentum (X) | 0.1 | 1.2 | 5.8 | 12.7 | -5.0 | 23.1 | 6.3 | 5 |
| base sin grupo volatilidad | -21.4 | -27.8 | -13.0 | -6.6 | -10.0 | -12.3 | -15.2 | 0 |
| base sin liquidez | -7.4 | -2.2 | 0.5 | -10.4 | -14.4 | 17.5 | -2.7 | 2 |
| base sin saltos | 2.4 | 2.9 | 0.0 | -5.2 | -2.6 | -12.7 | -2.5 | 2 |
| base sin contrato | 1.7 | 4.6 | 1.2 | 3.1 | 3.1 | 8.5 | 3.7 | 6 |
| base sin sobreprima | 2.7 | -0.3 | -0.2 | -0.2 | 0.1 | -0.7 | 0.2 | 2 |

- Piso de ruido. Una variable por fila sin señal no cambia nada (el árbol no la usa con hoja mínima de 1000), una constante por fecha cuesta 2 bp en promedio y hasta 8 en un fold. Diferencias de grupo menores a 2 o 3 bp son ruido
- Sorpresa en la base, el grupo contrato (moneyness, plazo, tipo, días desde la cotización anterior) no ayuda al modelo de vol, sacarlo mejora 3.7 bp en 6 de 6 folds. La vol efectiva casi no depende del contrato, el precio lo pone BS

## Ronda 3 y 4, ajuste fino sobre X

| Config | f1 | f2 | f3 | f4 | f5 | f6 | media |
|---|---|---|---|---|---|---|---|
| X | 0.1 | 1.2 | 5.8 | 12.7 | -5.0 | 23.1 | 6.3 |
| X sin `dias_cot_prev` | 0.4 | 0.1 | 6.1 | 12.9 | -4.9 | 30.3 | 7.5 |
| X sin contrato | 0.2 | 2.0 | 5.4 | 11.3 | -4.3 | 28.8 | 7.2 |
| X más momentos | 3.0 | 1.5 | 7.5 | 12.9 | -6.0 | 24.4 | 7.2 |
| X más garch | -2.3 | 1.6 | 6.3 | 12.3 | -4.2 | 26.0 | 6.6 |
| X más cruces | 1.0 | 1.4 | 4.6 | 12.7 | -5.3 | 22.8 | 6.2 |
| X más saltos_rep | 1.2 | -10.9 | 3.4 | 10.4 | -5.3 | 24.7 | 3.9 |
| **F1** = X sin `dias_cot_prev` más momentos | 2.4 | 0.9 | 7.6 | 12.1 | -6.4 | 29.2 | **7.6** |
| F2 = X sin contrato más momentos | 2.7 | 0.8 | 7.3 | 12.1 | -7.5 | 30.0 | 7.6 |
| F3 = F1 más garch | -1.7 | 0.5 | 9.3 | 11.7 | -5.5 | 31.9 | 7.7 |
| F4 = F1 sin `mny_hv`, `log_moneyness`, `es_call` | 2.8 | 0.9 | 7.9 | 12.1 | -6.4 | 29.9 | 7.9 |

- Sacar `log_moneyness`, `es_call` o `mny_hv` de X no cambia nada (0.0 bp), el modelo no las usa. F1 a F4 están en meseta (7.6 a 7.9 bp, diferencias dentro del ruido). Se elige F1 por ser la que menos toca la lista de la cache (solo saca `dias_cot_prev`), F4 queda como equivalente más corta
- f5 (2024 S1) es el único fold donde las nuevas pierden (-5 a -7 bp) en todas las variantes. La ganancia se concentra en f6 (2024 S2, +29 bp) y f4 y f3

## Auditoría de fuga, control con las tablas corridas 7 días al futuro

Se reconstruyeron todas las variables nuevas con la fecha de consulta corrida 7 días hacia adelante (`build --lead 7`, retornos, superficie y reportes de la semana siguiente), mismo modelo y misma validación

| Config | f1 | f2 | f3 | f4 | f5 | f6 | media |
|---|---|---|---|---|---|---|---|
| base más rv_ventanas, correcta | -3.5 | -1.2 | 7.8 | -2.5 | -1.5 | 18.0 | 2.9 |
| base más rv_ventanas, con futuro | 34.2 | 35.3 | 60.5 | 37.8 | 42.8 | 63.3 | 45.7 |
| base más garch, correcta | -5.8 | -3.5 | -1.9 | -0.7 | 1.4 | 3.1 | -1.2 |
| base más garch, con futuro | 10.4 | 27.5 | 36.8 | 23.3 | 33.8 | 40.9 | 28.8 |
| X, correcta | 0.1 | 1.2 | 5.8 | 12.7 | -5.0 | 23.1 | 6.3 |
| X, con futuro | 36.9 | 38.9 | 66.1 | 43.6 | 52.4 | 77.1 | 52.5 |

- Con una semana de futuro la mejora salta 8 a 15 veces y en todos los folds, con las versiones correctas la ganancia es chica y despareja. El protocolo detecta la fuga y las variables correctas no se comportan como una con fuga
- Chequeos de construcción, todas las uniones con `merge_asof` hacia atrás. Spot y HV con la misma fecha (permitido), superficie, IV y reportes con fecha estrictamente anterior, encoding con `expiration < date`. El GARCH ajusta alfa y beta solo con datos hasta 2021-06-30 y la varianza objetivo es una media móvil pasada

## Ronda 5, variables sueltas sobre F1 (f1 a f6, validación al 25%)

| Config | f1 | f2 | f3 | f4 | f5 | f6 | media |
|---|---|---|---|---|---|---|---|
| F1 | 2.4 | 0.9 | 7.6 | 12.1 | -6.4 | 29.2 | 7.6 |
| F1 más `hv_rep_hv`, `salto_rep_prev` | 3.8 | 1.6 | 8.6 | 12.6 | -4.8 | 30.8 | 8.8 |
| F1 más `iv_rel_mkt_prev` | 3.7 | 0.9 | 9.0 | 11.9 | -5.2 | 31.4 | 8.6 |
| F1 más `mny_rv21` | 2.4 | 0.5 | 8.4 | 12.4 | -6.4 | 29.0 | 7.7 |
| F1 más `hv_rank`, `d_hv_sem` | 1.2 | -2.1 | 9.3 | 12.2 | -5.4 | 30.2 | 7.6 |
| F1 más `iv_rank_prev` | -2.5 | -7.2 | 8.5 | 12.1 | -5.8 | 30.6 | 6.0 |

- El salto de reporte como corrección explícita de la vol (`hv_rep_hv`, sigma² = hv² + salto² / T) sí suma 1 bp en 6 de 6 folds, a diferencia del grupo saltos_rep entero (que rompía f2). La IV relativa a la mediana del mercado (no constante en la fecha) también suma, el nivel del mercado no

## Validación completa, 7 folds, F1 contra la base de 30

Mejora del ECM en % (validación completa, sin submuestra)

| Rival | Config | f1 | f2 | f3 | f4 | f5 | f6 | f7 |
|---|---|---|---|---|---|---|---|---|
| BS con HV | base | 0.806 | 1.627 | 1.388 | 1.511 | 2.466 | 2.946 | 1.368 |
| BS con HV | F1 | 0.827 | 1.626 | 1.462 | 1.625 | 2.397 | 3.224 | 1.458 |
| mercado | base | 1.095 | 0.344 | 0.762 | 0.327 | 2.058 | 0.863 | 0.319 |
| mercado | F1 | 1.116 | 0.344 | 0.836 | 0.445 | 1.989 | 1.149 | 0.407 |
| BS con IV anterior | base | 1.004 | 0.378 | 0.769 | 0.284 | 1.898 | 0.906 | 0.503 |
| BS con IV anterior | F1 | 1.041 | 0.374 | 0.852 | 0.410 | 1.844 | 1.222 | 0.598 |

- Media f1 a f6 sobre BS con HV, base 1.790%, F1 1.860% (+7.0 bp, 4% relativo). Mejor en 4 de 6 folds, empate en f2, peor en f5. f7 de confirmación +9 bp (1.368% a 1.458%)
- Sobre el mercado media f1 a f6 de 0.908% a 0.980% y f7 de 0.32% a 0.41%. Gana los 7 folds a los dos rivales igual que la base
- Sesgo total parecido (0.96 a 1.02). Precio sobre pago en OTM muy lejos, F1 0.97, 1.41, 1.02, 0.59, 1.11, 1.17 y 0.68 contra base 0.89, 1.32, 1.06, 0.58, 1.01, 1.20 y 0.82, las colas siguen mal calibradas en los dos y F1 no lo arregla (en f7 empeora)
- Pareado por vencimiento juntando los 7 folds (`stats.paired_compare` sobre el ECM sumado por vencimiento), F1 gana 294 de 510 vencimientos, diferencia media del SSE positiva con IC bootstrap [0.09, 0.64] (en unidades de SSE por vencimiento, excluye cero), pero Wilcoxon p 0.55. La mejora viene de pocos vencimientos con mucho error (los de mayor volatilidad), no de un corrimiento parejo. En f7 sola 29 de 54, IC que cruza cero
- Lectura, la mejora es real en media pero chica, del orden del ruido de fecha en un fold aislado. Es consistente con el piso que deja la base (la vol futura es poco predecible más allá de IV y HV)

## Importancia por permutación (F1, f1 a f6, validación al 25%)

Aumento del ECM en bp al permutar juntas las columnas del grupo

| Grupo | media | rango por fold |
|---|---|---|
| volatilidad (cache) | 331 | 233 a 438 |
| enc_error | 9.2 | 4.8 a 21.9 |
| rv_ventanas | 7.1 | -5.1 a 20.2 |
| superficie | 4.8 | 2.1 a 7.2 |
| dinamica (cache) | 4.7 | 0.5 a 9.3 |
| liquidez | 4.7 | -0.1 a 9.7 |
| calendario | 4.6 | -1.9 a 13.2 |
| momentos | 2.0 | -0.9 a 7.1 |
| dinamica_iv | 1.4 | -0.8 a 4.6 |
| beta | 0.5 | -4.4 a 8.9 |
| reportes, sobreprima, saltos (cache) | -0.3 a 0.3 | |

- El grupo contrato da 21600 bp pero no es interpretable, permuta `T` y `otm` que también usa la valuación con BS y la corrección de colas. Lo mismo pasa en parte con volatilidad (`log_iv_atm_prev` y `log_hv` son la base del target). La importancia de las demás es limpia
- Las tres familias nuevas que más pesan, error histórico de la vol de la acción, vols realizadas de varias ventanas y calendario hábil. Reportes, sobreprima y saltos de la cache casi no se usan

## Modelo elegido, G = F1 más `hv_rep_hv`, `salto_rep_prev` e `iv_rel_mkt_prev` (validación completa, 7 folds)

| Rival | Config | f1 | f2 | f3 | f4 | f5 | f6 | media f1 a f6 | f7 |
|---|---|---|---|---|---|---|---|---|---|
| BS con HV | base | 0.806 | 1.627 | 1.388 | 1.511 | 2.466 | 2.946 | 1.790 | 1.368 |
| BS con HV | F1 | 0.827 | 1.626 | 1.462 | 1.625 | 2.397 | 3.224 | 1.860 | 1.458 |
| BS con HV | **G** | 0.837 | 1.621 | 1.477 | 1.629 | 2.405 | 3.254 | **1.871** | **1.504** |
| mercado | base | 1.095 | 0.344 | 0.762 | 0.327 | 2.058 | 0.863 | 0.908 | 0.319 |
| mercado | **G** | 1.125 | 0.339 | 0.852 | 0.446 | 1.997 | 1.180 | **0.990** | **0.454** |
| BS con IV anterior | base | 1.004 | 0.378 | 0.769 | 0.284 | 1.898 | 0.906 | 0.873 | 0.503 |
| BS con IV anterior | **G** | 1.048 | 0.366 | 0.869 | 0.412 | 1.851 | 1.255 | **0.967** | **0.647** |

- G contra la base, +8.1 bp de media en f1 a f6 sobre BS con HV (4.5% relativo) y +13.6 bp en f7. Sobre el mercado +8.2 bp en f1 a f6 y +13.5 bp en f7. Mejor en f1, f3, f4, f6 y f7, empate en f2 (-0.6 bp) y peor en f5 (-6 bp). Sigue ganando los 7 folds a los tres rivales
- Pareado por vencimiento, 7 folds juntos, G gana 298 de 510 vencimientos, ECM total 0.10% menor, diferencia media del SSE por vencimiento con IC bootstrap [0.16, 0.70] (excluye cero), Wilcoxon p 0.21. Solo f1 a f6, 270 de 456 e IC [0.11, 0.65]. Solo f7, 28 de 54 e IC [0.08, 3.0]
- Vencimientos ganados a BS con HV por fold, 53/87, 51/77, 37/62, 45/71, 38/77, 54/79 y 39/54. Al mercado 68/87, 35/77, 32/62, 46/74, 63/77, 39/79 y 30/54
- Precio sobre pago en OTM muy lejos 0.96, 1.42, 1.01, 0.58, 1.09, 1.16 y 0.70, igual de descalibrado que la base, las features no arreglan las colas

## Auditoría, chequeos adicionales

- `leakage.check_forbidden_features` sobre las 60 features de G, sin problemas
- `leakage.check_target_proxies` contra el target log(rv / IV ATM) en 4% de la validación de f6, sin problemas. La variable nueva más correlacionada con el target es `iv_rel_mkt_prev` con Spearman 0.16, nada parecido a un proxy
- Por qué cada grupo elegido es ex ante. rv_ventanas, momentos y momentum, retornos del spot hasta el cierre del día de la cotización (el mismo dato que ya usa la HV del día). calendario, feriados de NYSE que se publican con años de anticipación. dinamica_iv e `iv_rel_mkt_prev`, superficie de la fecha estrictamente anterior. beta, retornos pasados de la acción y de la mediana del mercado. enc_error, solo vencimientos ya cumplidos antes de la fecha (la vol realizada de un vencimiento se conoce a su cierre). `salto_rep_prev` y `hv_rep_hv`, saltos de reportes ya conocidos (asof estricto sobre la fecha en que la caída de IV se observa) y la marca de reporte en plazo de la cache

## Robustez, mismo conjunto con el modelo de partida (`hgb(max_iter=100)`, validación completa)

| Config | f1 | f2 | f3 | f4 | f5 | f6 | media f1 a f6 | f7 |
|---|---|---|---|---|---|---|---|---|
| base, BS con HV | 0.810 | 1.622 | 1.401 | 1.509 | 2.464 | 2.967 | 1.795 | 1.417 |
| G, BS con HV | 0.828 | 1.646 | 1.464 | 1.618 | 2.348 | 3.247 | 1.859 | 1.479 |
| base, mercado | 1.099 | 0.340 | 0.775 | 0.323 | 2.056 | 0.886 | 0.913 | 0.370 |
| G, mercado | 1.117 | 0.364 | 0.839 | 0.449 | 1.940 | 1.173 | 0.980 | 0.429 |

- La ganancia se mantiene con el otro modelo (+6.4 bp en f1 a f6 y +6 bp en f7 sobre BS con HV), mejor en 6 de 7 folds, f5 vuelve a ser el único que pierde

## Ronda 6, eliminación hacia atrás sobre G (f1 a f6, validación al 25%, bp contra G)

| Config | f1 | f2 | f3 | f4 | f5 | f6 | media |
|---|---|---|---|---|---|---|---|
| base de 30 | -3.1 | -0.7 | -9.1 | -12.1 | 5.8 | -32.4 | -8.6 |
| G sin rv_ventanas | -0.2 | -3.4 | -5.8 | -0.4 | -1.5 | -4.8 | -2.7 |
| G sin calendario | -1.0 | -2.7 | -2.8 | -1.5 | 0.6 | -4.8 | -2.0 |
| G sin beta | -3.5 | 3.5 | -1.6 | -7.2 | 4.3 | 0.7 | -0.6 |
| G sin enc_error | -4.9 | 6.5 | 1.3 | 0.8 | -0.8 | -2.9 | 0.0 |
| G sin momentos | -1.4 | 2.4 | -3.0 | -0.1 | 3.3 | -0.9 | 0.0 |
| G sin dinamica_iv | 2.0 | 0.0 | -0.1 | -2.9 | 1.7 | -0.9 | 0.0 |
| G sin salto_rep | 0.5 | 0.3 | -0.2 | -0.2 | 0.5 | -1.0 | 0.0 |
| G sin momentum | 0.8 | -1.5 | -0.4 | 0.3 | 1.7 | -0.7 | 0.0 |
| G sin `iv_rel_mkt_prev` | 0.7 | 0.9 | -0.5 | 0.6 | 1.0 | -1.6 | 0.2 |

- Solo dos grupos son imprescindibles dentro de G, las vols realizadas de varias ventanas (-2.7 bp, 6 de 6 folds) y el plazo en ruedas hábiles (-2.0 bp, 5 de 6). El resto es intercambiable entre sí (sacar uno cualquiera cuesta 0 bp, la información se solapa), aunque juntos sí suman sobre rv más calendario (ronda 2, 5.0 contra 6.3 a 8.8 bp)

## Validación completa de los conjuntos compactos

| Config | f1 | f2 | f3 | f4 | f5 | f6 | media f1 a f6 | f7 |
|---|---|---|---|---|---|---|---|---|
| base, BS con HV | 0.806 | 1.627 | 1.388 | 1.511 | 2.466 | 2.946 | 1.790 | 1.368 |
| C = base sin `dias_cot_prev` más rv_ventanas y calendario | 0.751 | 1.656 | 1.488 | 1.530 | 2.450 | 3.228 | 1.851 | 1.443 |
| **C2** = C más enc_error y beta | 0.837 | 1.611 | 1.473 | 1.576 | 2.419 | 3.233 | **1.858** | **1.528** |
| G | 0.837 | 1.621 | 1.477 | 1.629 | 2.405 | 3.254 | 1.871 | 1.504 |
| C2, mercado | 1.126 | 0.328 | 0.847 | 0.396 | 2.011 | 1.161 | 0.978 | 0.480 |

Pareado por vencimiento contra la base (ECM sumado por vencimiento, IC bootstrap de la diferencia media)

| Config | tramo | gana | IC dif media | Wilcoxon p | mejora del ECM total |
|---|---|---|---|---|---|
| C | f1 a f7 | 309 de 510 | [0.05, 0.57] | 0.045 | 0.07% |
| C2 | f1 a f7 | 309 de 510 | [0.13, 0.67] | 0.013 | 0.09% |
| C2 | f1 a f6 | 275 de 456 | [0.08, 0.60] | 0.033 | 0.08% |
| C2 | f7 | 34 de 54 | [-0.03, 2.88] | 0.18 | 0.16% |
| G | f1 a f7 | 298 de 510 | [0.16, 0.70] | 0.21 | 0.10% |

## Para el integrador

- Parquet alineado fila a fila con la cache, `C:\Users\Asus\AppData\Local\Temp\opciones_features\{f1..f7}_{train,valida}.parquet`, con las claves `date`, `act_symbol`, `expiration`, `strike`, `es_call` para verificar (mismo orden que `opciones_seleccion`). Trae las 57 variables nuevas, no solo las elegidas. `load_fold` de `scripts/sel_features.py` muestra cómo pegarlas y verificar claves
- Para filas nuevas (más train o el test) `ctx = features_extra.Context()` una vez (unos 3 minutos) y `features_extra.build(keys, ctx)`, donde keys necesita `date`, `act_symbol`, `expiration`, `dte`, `T`, `log_moneyness`, `otm`, `log_hv`, `log_iv_atm_prev`, `log_iv_hv_prev`, `reporte_en_plazo_prev` y `sonrisa_prev`
- Las features no arreglan la calibración de colas (precio sobre pago en OTM muy lejos sigue entre 0.6 y 1.4 según el fold), eso queda para la corrección de colas

## Reproducir y tiempos

```
.venv/Scripts/python scripts/sel_features.py build                       # 10 min, contexto y 14 parquets
.venv/Scripts/python scripts/sel_features.py build --lead 7 --tag _lead7 # control de fuga
.venv/Scripts/python scripts/sel_features.py eval --ronda r1 --sub 0.25  # rondas r1 a r6 y control (--tag _lead7)
.venv/Scripts/python scripts/sel_features.py eval --ronda final --folds f1,f2,f3,f4,f5,f6,f7
.venv/Scripts/python scripts/sel_features.py pareado --ronda final --config C2
.venv/Scripts/python scripts/sel_features.py perm --ronda final --config F1 --sub 0.25
```

- Con 4 hilos cada ajuste de 1 M filas tarda 20 a 50 s según la cantidad de features. Ronda 1 (26 configs por 6 folds) 1.5 h, validación completa de una config en 7 folds unos 7 minutos
- Corridas registradas en `runs/` con prefijo `features_extra_`

## Qué no funcionó

- Nivel de IV del mercado y su cambio, posición de HV e IV en su rango anual. Empeoran hasta 90 bp en 2022, memorizan el régimen
- GARCH(1,1) y EWMA, redundantes con las vols realizadas (0 a -1 bp sobre X)
- Saltos de reporte como grupo completo, rompe f2 (-25 bp). Solo la corrección explícita `hv_rep_hv` suma algo (1 bp)
- Cruces con moneyness y plazo (`sonrisa_x_T`, `ivhv_x_T`, `mny_rv21`), el árbol ya los arma
- Todas las nuevas juntas, peor que la base (-2 bp)

## Decisiones propuestas

- Agregar a la tabla de features las 16 de C2 y sacar `dias_cot_prev`. Evidencia, validación completa 7 folds +6.8 bp en f1 a f6 y +16 bp en f7 sobre BS con HV, pareado por vencimiento Wilcoxon p 0.013
- Mantener fuera las features constantes en la fecha. Evidencia, ronda 1 y sombra de ruido por fecha (-2.2 bp)
