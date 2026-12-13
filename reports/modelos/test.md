# Evaluación final en test, modelo F igual congelado

Una sola corrida sobre el test, con el modelo entrenado y guardado antes de mirarlo. Nada del modelo se cambió después

## Protocolo

- Modelo F igual tal cual `config/modelo_final.json` (ensamble a tercios en el log de la vol efectiva de HGB cuadrático, XGB pseudohuber y Huber lineal, con la capa de colas), código en `src/opciones/modelo_final.py`
- Train, partición `final` de `data.fold_masks`, cotizaciones hasta 2025-04-29 (test_start menos 63 días) con vencimiento anterior a 2025-07-01. Muestra `u` en [0, 2 M / 51.8 M), 1 999 560 filas, 2151 acciones, 729 vencimientos, hash `d8b04216d19ca8ad`. Los tres modelos fuera de muestra en 3 grupos por vencimiento para la capa (500 mil filas), después reajustados sobre todo el train
- Test, todas las cotizaciones desde 2025-07-01 hasta 2026-11-23, 25 738 900 filas, 253 vencimientos (161 con al menos 50 filas entran en el pareado). Todas tienen pago observado, 579 quedan sin precio del modelo y `evaluate` las deja afuera
- `evaluation.evaluate` igual que en la validación, ECM del pago descontado sobre spot, IC por bootstrap de bloques de vencimiento (1000 remuestreos), rivales `p_bs_hv`, `p_bs_iv_prev`, `p_mid` (sin cotizaciones congeladas) y mercado líquido (spread relativo hasta 15%)
- Runs `train_final`, `predict_test` y `evaluar_test` en `runs/` (20261211_015346, 015830 y 020416)
- La alternativa B (solo el HGB con la misma capa) se entrenó con las mismas filas y semillas y se evaluó en test **solo como referencia**. La elección de F igual ya estaba hecha en `integrador.md` y no se revisa con este resultado

Archivos, `test_resumen.csv` (mejora por rival con IC), `test_pareado.csv` (pareado por vencimiento), `test_tramos.csv` (moneyness, tipo, plazo, VIX y spread), `test_semestres.csv`, `test_calibracion.csv` (deciles), `test_cara_barata.csv` y `test_f_vs_b.csv`

## Resultado principal

| Rival | Mejora del ECM | IC 95% | Vencimientos donde gana | Wilcoxon p | t pareado p |
|---|---|---|---|---|---|
| BS con HV (baseline) | **1.83%** | 1.58% a 2.15% | 132 de 161 | 2e-19 | 4e-18 |
| BS con IV anterior | **0.70%** | 0.42% a 0.98% | 100 de 143 | 1e-7 | 0.018 |
| Mercado (mid) | **0.47%** | 0.25% a 0.68% | 108 de 161 | 2e-5 | 0.0004 |
| Mercado líquido (spread hasta 15%) | 0.04% | -0.17% a 0.28% | 83 de 154 | 0.40 | 0.79 |

- Sesgo total precio sobre pago 0.996 (IC 0.980 a 1.011), R2 del pago 0.477
- Comparado con la validación (media f1 a f6, f7), contra BS con HV 1.94% y 1.62% y en test 1.83%, contra BS con IV anterior 1.01% y 0.76% y en test 0.70%, contra el mercado 1.04% y 0.57% y en test 0.47%. El test queda entre la media de validación y f7, sin caída que sugiera sobreajuste
- Contra el mercado líquido no hay ventaja, igual que en validación (media 0.12%, f7 -0.51%)

Por semestre del test (`test_semestres.csv`)

| Semestre | Vencimientos | BS con HV | BS con IV anterior | Mercado | Mercado líquido |
|---|---|---|---|---|---|
| 2025 S2 | 86 | 1.93% | 0.98% | 0.70% | 0.13% |
| 2026 S1 | 101 | 1.53% | 0.46% | 0.26% | -0.17% |
| 2026 S2 | 79 | 2.29% | 0.85% | 0.59% | 0.34% |

Gana los tres semestres a los tres rivales con IC que excluye cero (2026 S1 contra el mercado por poco, 0.03% a 0.57%). Contra el mercado líquido el signo cambia entre semestres

## Calibración en colas, por tramo de moneyness (precio sobre pago)

| Tramo | Filas | F igual | BS con HV | BS con IV anterior | Mercado | Mejora sobre BS con HV |
|---|---|---|---|---|---|---|
| ITM profunda | 8.2 M | 1.00 | 1.00 | 1.02 | 1.02 | 0.8% |
| ITM | 4.2 M | 1.00 | 0.99 | 1.03 | 1.03 | 2.0% |
| ATM | 4.4 M | 1.00 | 0.97 | 1.05 | 1.05 | 3.2% |
| OTM | 4.0 M | 0.97 | 0.93 | 1.11 | 1.11 | 3.9% |
| OTM lejos | 3.6 M | 0.90 | 0.91 | 1.27 | 1.30 | 3.9% |
| OTM muy lejos | 1.3 M | **0.77** | 0.86 | 1.52 | 1.60 | 3.5% |

- Del dinero hacia adentro el modelo queda calibrado (0.999 a 1.000), BS con HV subvalúa las ATM y OTM y el mercado y la IV anterior sobrevalúan en todos los tramos, cada vez más hacia las colas
- En las OTM muy lejos el modelo subvalúa (0.77), como en los folds de vol que sorprende al alza (f4 0.50, f7 0.64). El mercado cobra 1.60 veces lo que esas opciones pagaron, la sobreprima de las colas sigue en el test
- Por tipo, puts 1.02 y calls 0.96 (BS con HV 1.02 y 0.96), el sesgo por tipo es del período (BS con HV tiene el mismo) y la capa junta calls y puts a propósito para no copiar el drift. La mejora viene sobre todo de los puts (3.5% contra 0.7% en calls)
- Por deciles de precio (`test_calibracion.csv`) el pago medio cae dentro del IC en los deciles 2 a 10, en el primero (opciones de menos de 0.2% del spot) el modelo subvalúa de 0.0015 a 0.0019

## Cara o barata contra bid y ask (`test_cara_barata.csv`)

- Cara (el bid supera al valor del modelo), 18% de las filas, pago sobre bid 1.02 (IC 0.98 a 1.07). Vender al bid esas opciones no dio ganancia
- Barata (el ask queda debajo del valor del modelo), 5.4% de las filas, pago sobre ask 0.95 (IC 0.89 a 1.01). Comprarlas al ask tampoco
- La ventaja del modelo es de valuación (ECM contra el pago), no alcanza para cruzar el spread con esta regla simple, coherente con que contra el mercado líquido empata

## Alternativa B, solo como referencia

| Rival | F igual | B (HGB solo) |
|---|---|---|
| BS con HV | 1.83% | 1.83% |
| BS con IV anterior | 0.70% | 0.70% |
| Mercado | 0.47% | 0.46% |
| Mercado líquido | 0.04% | 0.04% |
| Sesgo OTM muy lejos | 0.77 | 0.84 |

- F contra B pareado por vencimiento (253 vencimientos, ECM medio por vencimiento), F baja el ECM 0.004%, gana 113 de 253, t p 0.10, Wilcoxon p 0.81. En test F y B empatan, la ventaja de F en validación (0.043%, t p 1e-5) no se repite
- B calibra mejor las colas (0.84 contra 0.77 en OTM muy lejos, 0.94 contra 0.90 en OTM lejos), como ya se veía en la validación. Se reporta para la discusión de limitaciones, la elección no cambia

## Verificación de que el código replica la selección

- `scripts/verificar_final.py --fold f7` entrena con el mismo código del modelo final sobre el train de f7 (2 M filas) y valúa la validación completa de f7, mejora sobre BS con HV 1.6559%, sobre BS con IV anterior 0.8054%, sobre el mercado 0.6077%, sesgo 0.969282 (run `20261211_014043_verificar_final_f7`)
- `sel_integrador.py tamano` corrido de nuevo en f7 con 2 M filas y 14 hilos da exactamente los mismos números (1.65587%, 0.805399%, 0.607678%, sesgo 0.969282). El 1.6499% guardado en `integrador_tamano_F_igual_2000000.csv` viene de la corrida original, en otro estado de la máquina (hilos o carga), la diferencia es 0.6 bp, debajo del piso de ruido. Con 1 M filas (`integrador.md`) f7 da 1.62%
- Las features de validación de f7 armadas al vuelo con `features_extra.build` son idénticas fila a fila a la cache de selección
- Guardar y recargar el modelo (joblib y `save_model` de xgboost) da predicciones idénticas, también en el test de `tests/test_modelo_final.py`

## Notas de implementación

- `features_extra.vol_error_sums` recorría los años 2019 a 2025 fijos. Para el test hacen falta los vencimientos de 2026, ahora recorre todos los años de la tabla. No cambia ninguna fila de train ni de validación (el encoding solo usa vencimientos anteriores a la fecha, todos de 2025 o antes), se corrigió antes de mirar el test
- `fold_rows` y `n_train_rows` pasaron de `scripts/baseline.py` a `opciones.data` (baseline los reexporta), y la config, las partes del modelo y las predicciones se leen y escriben con `data.load_final_config`, `save/load_model_part` y `save/load_predictions`
- Las clases de `sel_integrador` y `sel_familias_modelos` que usa el final (LinW, Prep con estandarización, Xgb) se copiaron a `src/opciones/modelo_final.py` con la misma cuenta, el entrenamiento y la predicción no dependen de los scripts de selección
- El determinismo depende de los hilos, correr con `OMP_NUM_THREADS=14` (XGB usa 14 hilos fijos)
- Tiempos, train_final 4.6 minutos (contexto 34 s, ajuste 3.8 minutos), predict 5.6 minutos para 25.7 M filas, evaluación 7.4 minutos (6.4 de ellos para entrenar y aplicar B)

## Decisiones propuestas para loguear

1. Evaluación final en test del modelo F igual, mejora del ECM 1.83% sobre BS con HV (IC 1.58% a 2.15%, gana 132 de 161 vencimientos, Wilcoxon p 2e-19), 0.70% sobre BS con IV anterior y 0.47% sobre el mercado, empate con el mercado líquido, runs `train_final`, `predict_test`, `evaluar_test`
2. Train del modelo final con 2 M filas de la partición final y `OMP_NUM_THREADS=14`, verificado contra la selección en f7 (bit a bit con `sel_integrador tamano` corrido de nuevo), run `verificar_final_f7`
3. Corrección de `vol_error_sums` para cubrir todos los años de la tabla, sin efecto en train ni validación
4. B en test como referencia, F y B empatan (t p 0.10, Wilcoxon p 0.81), B calibra mejor las colas, la elección no se revisa por haber mirado el test

## Para la presentación

- El modelo final le gana a Black-Scholes con volatilidad histórica por 1.83% de ECM en un test de 17 meses que nunca se usó (julio 2025 a noviembre 2026, 25.7 M cotizaciones), con IC de 1.6% a 2.2% y ganando en 132 de 161 vencimientos
- También le gana al precio de mercado (0.47%) y a BS con la IV de ayer (0.70%), en los tres semestres del test. El resultado queda entre la media de validación y el último fold, no hubo sobreajuste en la selección
- Donde el mercado es líquido (spread hasta 15%) empata, el valor del modelo está en las opciones ilíquidas y en ordenar mejor el riesgo, no en ganarle al mercado donde ya es eficiente
- Del dinero hacia adentro el modelo está calibrado casi perfecto (precio sobre pago 1.00), el mercado cobra de más en todas partes y mucho en las colas, las opciones muy fuera del dinero (calls y puts juntos) cotizan 1.6 veces lo que pagaron
- La limitación más clara son las colas lejanas, el modelo las subvalúa (0.77) cuando la vol sorprende al alza, igual que en 2022 y en 2025 en validación. El HGB solo las calibra mejor (0.84) y en test empata con el ensamble
- Usar el modelo como señal de cara o barata cruzando el spread no deja ganancia con una regla simple (pago sobre bid 1.02, sobre ask 0.95), la ventaja es de valuación
- Todo es reproducible, `train_final.py` entrena y guarda, `predict.py` aplica al test y el mismo código reentrenado en f7 replica bit a bit la validación
