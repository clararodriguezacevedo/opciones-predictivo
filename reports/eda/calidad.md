# EDA, calidad de datos y valores faltantes

Scripts en `scripts/eda/calidad_*.py`, figuras en `reports/figures/eda/calidad/`, cada corrida con su run en `runs/` (`eda_calidad_inventario`, `eda_calidad_vol_history`, `eda_calidad_cadena`, `eda_calidad_cobertura`, `eda_calidad_atipicos`, `eda_calidad_imputacion`)

Base completa para conteos baratos (124.4 M filas de cadena, 2.02 M de vol_history). Para lo pesado, muestra reproducible de 200 acciones (semilla 42, 11.3 M filas de cadena, 162 con Yahoo) con el precio de la acción estimado por paridad put-call (mediana de 3 strikes con menor |C - P|, sin dividendos). Ese spot coincide con el cierre de Yahoo desajustado con error mediano de 0.21% (86% de las fecha-acción dentro de 1%), así que sirve para moneyness

Orden de lectura. Resumen y decisiones propuestas al principio, después el detalle por tabla

## Resumen

| Problema | Tamaño | Mecanismo | Qué hacer |
|---|---|---|---|
| `hv_month_ago`, `iv_month_ago` | 53% de vol_history, 100% desde 2023-11-14 | estructural, la fuente dejó de publicarlos | no usar la columna, reconstruirla con `hv_current` / `iv_current` de hace 30 días (exacto en la mayoría) |
| `iv_current` (y con ella `iv_year_high/low`) | 6.8% | MAR por liquidez, AUC 0.85 | rezago de la propia serie o la IV ATM de la cadena del mismo día, más indicador |
| `vol = -1` en la cadena | 0.39% de filas, casi todo antes de 2024 | MAR, fecha-acción entera, acciones ilíquidas, AUC 0.97 | descartar o recalcular la IV desde el medio, no imputar |
| bid cero | 16.0% de filas | censura, MNAR por construcción | tratarlas aparte, no usar el medio como precio |
| Acciones sin Yahoo | 466 de 2348, 15% de las filas de 2019 | MNAR por supervivencia, Cramér V 0.68 con "dejó de cotizar" | spot por paridad para todas |
| Fechas en sábado | 47 fechas, 1.7 M filas (casi todo 2019) | son el cierre del viernes | mover al viernes |
| Feriados con cadena copiada | 42 fechas, 3.1% de las filas | foto del día anterior repetida | descartar |
| Vencimiento pasado o del día | 1.26% de filas (0.08% con DTE negativo) | contratos vencidos que siguen en la foto | descartar DTE < 1 |
| Cotizaciones congeladas | 2.5% de las cotizaciones con bid repiten bid y ask aunque la acción se movió | stale | flag, descartar del target de precio |
| IV de la fuente > 3 | 0.63%, tope en 6.0 | opciones de 0 a 7 días y bid cero | recortar o descartar |

## 1. vol_history

### Inventario

![faltantes por año y día](../figures/eda/calidad/vh_faltantes_anio_dia.png)

![faltantes por mes](../figures/eda/calidad/vh_faltantes_mensual.png)

| Columna | % faltante total | 2019 a 2022 | 2024 a 2026 |
|---|---|---|---|
| hv_current, hv_week_ago, hv_year_high/low | 0.02 a 0.04 | menos de 0.15 | 0 |
| hv_month_ago | 52.7 | 0.04 a 0.14 | 100 |
| iv_current | 6.8 | 1.8 a 5.6 | 8.2 a 8.7 |
| iv_week_ago | 2.1 | 0.7 a 1.7 | 2.7 a 3.3 |
| iv_month_ago | 53.2 | 0.8 a 1.7 | 100 |
| iv_year_high/low | 8.5 | 3.0 a 12.8 | 8.4 a 8.9 |

- El 53% de `hv_month_ago` que ya se conocía no es aleatorio en nada. Está completa hasta octubre 2023, al 85% en noviembre y la última fecha con valor es 2023-11-13. Desde ahí, 0%. `iv_month_ago` igual, misma fecha de corte
- Por día de la semana parece que martes y jueves tienen 99% de faltante, pero es confusión con el período, esos días solo existen desde 2025 (antes la base es lunes, miércoles y viernes)
- Por acción, `iv_current` falta en una mediana de 2% de las fechas, pero 91 acciones tienen más de la mitad y 13 la tienen siempre vacía ([histograma](../figures/eda/calidad/vh_iv_current_por_accion.png))
- Sin duplicados por fecha y acción. 9 acciones están en vol_history y nunca en la cadena (CABO, GHC, MLAB, NPK, NVR, RUSHB, STEL, VRTS, WINA, casi todas de precio muy alto), 2 al revés (MSGR, VYLR)

### Patrones y co-ocurrencia

![patrones](../figures/eda/calidad/vh_patrones.png)

![co-ocurrencia](../figures/eda/calidad/vh_coocurrencia.png)

![mapa de faltantes](../figures/eda/calidad/vh_mapa_faltantes.png)

- 51 patrones distintos, pero dos explican el 91% de las filas, completo (43%) y "solo faltan los de hace un mes" (48%)
- Cuando falta `iv_current` faltan siempre `iv_year_high` e `iv_year_low` (P = 1.00), son derivadas. Lo inverso no, hay 1.5% de filas con IV actual y sin máximo y mínimo anual
- Cuando falta `iv_week_ago`, en 87% de los casos falta también `iv_current`. Los faltantes de IV vienen en bloque por acción y período (la acción no tenía cadena utilizable)
- Los de hv y los de iv no co-ocurren (phi cerca de 0), son dos procesos distintos

### Mecanismo

- **Test de Little** (implementado con EM, 20 mil filas). 2019 a 2022, d2 = 1505 con 134 gl, p < 1e-200. 2024 a 2026 sin las columnas de hace un mes, d2 = 247 con 22 gl, p < 1e-39. Se rechaza MCAR. Como con n grande todo rechaza, el tamaño de efecto es d2/gl = 11 en ambos períodos, lejos de 1, así que no es solo potencia
- **Presencia en la cadena.** Si la acción no tiene cadena ese día, `iv_current` falta en 65%. Si tiene, en 6.5% (Cramér V 0.17). La IV sale de la cadena
- **Logística de `iv_current` faltante** contra variables observadas de ese día (filas con cadena), AUC fuera de muestra 0.85. Odds ratio por desvío estándar, fracción de bid cero en la cadena 2.44 (IC 2.38 a 2.50), log de filas de la cadena 0.53 (0.52 a 0.54), fracción de IV nula en la cadena 1.69, tiempo 1.79, hv 0.89. Las acciones con IV faltante tienen 20 puntos más de bid cero (Cliff's delta 0.61) y cadenas más cortas (delta -0.49). **MAR por liquidez**, falta cuando la cadena es pobre
- `iv_week_ago` igual (AUC 0.91, bid cero OR 2.98)
- `hv_month_ago` antes de 2023 casi no falta (0.04%), y lo poco que falta no se predice bien (AUC 0.76 con efectos chicos). Desde noviembre 2023 es **faltante por diseño de la fuente**, no depende del valor, solo de la fecha. Para el modelo es una columna que existe en train y no en test, inutilizable tal cual
- **Rachas.** Dentro de cada acción la secuencia de `iv_current` faltante tiene rachas cerca de lo esperado al azar (ratio observadas/esperadas mediana 1.01, IC 1.010 a 1.015), aunque 33% de las acciones rechaza con Holm. En el agregado diario sí hay agrupamiento fuerte (ratio 0.25, z = -27), la tasa cambia por períodos (sube en 2020 y desde 2024) ([figura](../figures/eda/calidad/vh_rachas_iv_current.png))

### Consistencia interna

- `hv_week_ago` es exactamente `hv_current` de 7 días antes en 96.9% de las filas (99.4% dentro de 5%). `iv_week_ago` 94.1%
- `hv_month_ago` es `hv_current` de 30 días antes (fecha disponible más cercana hacia atrás, tolerancia 4 días) en 58% exacto y 92% dentro de 5%. `iv_month_ago` 88% exacto. Con 28 días baja mucho, el rezago de la fuente es 30 días calendario. **Esto permite reconstruir la columna faltante con el pasado sin leakage**
- Fechas de máximos y mínimos anuales nunca en el futuro ni más de un año atrás
- `hv_current` fuera de [mínimo, máximo] anual en 2.6% de las filas, `iv_current` casi nunca. El máximo anual de hv no incluye el día, es un desfase de un día de la fuente, no un error del dato
- **Sábados.** 47 fechas (46 en 2019, 1 en 2020) con 47 mil filas. En 98.6% de esos casos no hay fila del viernes, y cuando la hay `hv_current` coincide 100%. Son la foto del cierre del viernes fechada al día siguiente. El precio por paridad del sábado coincide con el cierre de Yahoo del viernes con error mediano de 0.09%
- Cruce con la cadena por fecha y acción. 0.51% de vol_history sin cadena y 0.56% de la cadena sin vol_history, 7 fechas de la cadena no están en vol_history

### Saltos

![saltos](../figures/eda/calidad/vh_saltos.png)

- `hv_current` va de 0 a 8.74, con 745 filas por encima de 3 y una en 0. Salto entre fechas consecutivas mediano de 1.4%, p99 32%. Saltos de x2 o /2 en 0.17%, y casi nunca se revierten (0.18%), son cambios reales (ventana de hv que pierde o gana un día de gran movimiento)
- `iv_current` va de 0.01 a 6.0 (tope). Saltos x2 en 0.20% y un tercio de ellos se revierte al día siguiente (33%), esos son errores puntuales de la fuente

## 2. Cadena de opciones

### Inventario en la base completa

![flags por año](../figures/eda/calidad/inv_flags_por_anio.png)

![flags por fecha](../figures/eda/calidad/inv_flags_por_fecha.png)

| Flag | Filas | % |
|---|---|---|
| bid cero | 19.9 M | 15.99 |
| IV faltante (`vol = -1`, no hay NaN en ninguna columna, el faltante es un centinela) | 480 mil | 0.39 |
| griegas todas en cero | 3.3 M | 2.68 |
| vencimiento hoy o pasado | 1.57 M | 1.26 |
| IV mayor a 3 | 781 mil | 0.63 |
| IV en el tope de 6.0 | 108 mil | 0.09 |
| bid y ask en cero | 95 mil | 0.08 |
| trabadas (bid = ask > 0) | 57 mil | 0.05 |
| cruzadas (bid > ask) | 9.5 mil | 0.008 |
| delta fuera de [-1, 1], signo de delta, gamma o vega negativos, theta positivo | 0 a 14 | 0 |
| strike no positivo, duplicados | 0 | 0 |

- Las griegas no tienen errores de signo. Lo que tienen es redondeo a 4 decimales, por eso 2.7% de filas con todas en cero (opciones muy fuera del dinero o vencidas)
- La IV nula baja de 0.7% a 1.2% en 2019 a 2023 a 0.02% desde 2024. La IV mayor a 3 hace lo contrario, sube de 0.003% a 1.2% en 2025 (más fechas y más vencimientos de 0 a 7 días)
- Fechas por día de la semana. 353 a 355 lunes, miércoles y viernes, 116 a 119 martes y jueves (desde 2025), 47 sábados y 1 domingo

### IV faltante (`vol = -1`), muestra

![IV faltante y griegas en cero](../figures/eda/calidad/cad_iv_na_griegas_cero.png)

- 0.20% de las filas de la muestra. El 93% de los faltantes cae en fecha-acción donde **toda** la cadena tiene IV nula y el 96% en vencimiento-lado entero. No es un problema de strikes sueltos, la fuente no pudo calcular la IV de la acción ese día
- Más frecuente en vencimientos de 0 a 7 días y en los extremos de moneyness (0.5% contra 0.14% ATM), y con bid cero (0.53% contra 0.14%)
- Logística por fila, AUC 0.94. A nivel fecha-acción (cadena entera nula), AUC 0.97 con odds ratio por desvío de 4.0 para la fracción de bid cero, 5.4 para el ask mediano, 0.38 para el tamaño de la cadena, 0.33 para el precio de la acción y 0.48 para el tiempo. **MAR**, ilíquidas, baratas y de los primeros años
- Little con 20 mil filas (vol, moneyness, plazo, medio, delta) da d2 = 12.9 con 4 gl, p = 0.012, d2/gl = 3.2. El efecto es chico por fila porque el mecanismo está a nivel acción y fecha, la logística lo muestra mucho mejor
- Rachas por acción (fechas con alguna IV nula), ratio mediano 0.80 (IC 0.68 a 0.88), 61% de 54 acciones rechaza con Holm. Hay agrupamiento en el tiempo, la acción pasa por períodos sin IV
- En el 70% de las filas con IV nula las griegas igual vienen (calculadas con otra volatilidad), en el resto también son cero

### Bid cero como censura

![bid cero](../figures/eda/calidad/cad_bid0.png)

- 15.4% de la muestra, entre 12% y 19% por año. Es casi todo fuera del dinero, 0.03% en opciones con más de 30% dentro del dinero y 72% con más de 30% fuera. Por plazo, 38% en 0 a 7 días y 7% en más de 60
- Logística, AUC 0.95. Con moneyness, plazo y precio de la acción el bid cero queda prácticamente determinado
- El ask de esas opciones **no es chico**. Mediana 1.00 USD, 50% con ask mayor a 1 y solo 12% con ask hasta 0.10. Son cotizaciones de relleno del market maker con spread enorme (casos típicos de ask 5.00 con bid 0), el medio ahí es la mitad de un número arbitrario
- **Censura, MNAR por construcción.** El precio verdadero está entre 0 y el ask y no se observa. Lo que pagaron al vencimiento (cierre de Yahoo desajustado, 1.55 M opciones de la muestra)
  - Terminaron dentro del dinero 2.3%. Pago medio descontado 0.27 USD (IC 0.24 a 0.30) contra ask medio 1.85
  - A igual ask, las de bid cero pagan mucho menos que las de bid positivo. Con ask de 0.10 a 0.25, 0.047 contra 0.197. Con ask de 1 a 5, 0.18 contra 2.06. Pago sobre ask de 0.06 a 0.65 con bid cero, 0.71 a 2.37 con bid positivo. El bid cero es información, no ruido, el mercado sabe que valen casi nada
  - Mann-Whitney del pago con ask 0.05 a 0.25, Cliff's delta -0.06 (la mayoría paga cero en ambos grupos, la diferencia está en la cola)

### Efecto del tick

![dígitos](../figures/eda/calidad/cad_tick_digitos.png)

![grilla por año](../figures/eda/calidad/cad_tick_anio.png)

- Todos los precios están en centavos enteros (0 casos con fracción de centavo)
- Precio de 3 USD o más, 98.3% en múltiplos de 0.05. Menos de 3 USD, 78.3% (el resto son acciones del programa de centavo). Chi cuadrado contra uniforme en el último dígito, V aprox 0.87 y 0.49, la grilla domina
- 2019 tiene más precios fuera de la grilla de 0.05 (16% contra 8% a 9% en 2020 a 2025, 11% en 2026)
- Ruido de redondeo del medio, medio tick sobre el medio. Mediana 0.9%, p90 5.6%, en 10.9% de las cotizaciones con bid el error por redondeo supera 5%. En opciones baratas el medio tiene un piso de ruido que ningún modelo puede bajar

## 3. Ausencias, cobertura y supervivencia

### Acciones sin Yahoo

![supervivencia](../figures/eda/calidad/cob_supervivencia.png)

- De las 466 acciones sin precio en Yahoo, 464 ya no cotizan al final de la base. Entre las que dejaron de cotizar, 57% no tiene Yahoo, entre las activas 0.13% (Cramér V 0.68, p < 1e-200). Es **MNAR por supervivencia**, Yahoo falta justamente para las que desaparecieron
- Pesan 15% de las filas de 2019 y 2020, 10% en 2022, 3% en 2025 y 0.6% en 2026. Un modelo entrenado solo con acciones con Yahoo sobre-representa sobrevivientes en los años de train
- Comparadas con las que tienen Yahoo (Mann-Whitney, Holm, Cliff's delta)

| Métrica por acción | Con Yahoo | Sin Yahoo | Cliff's delta | p Holm |
|---|---|---|---|---|
| fechas en la base | 1292 | 372 | -0.63 | < 1e-10 |
| filas por fecha | 51 | 27 | -0.37 | < 1e-10 |
| precio mediano de la acción | 61 | 33 | -0.32 | < 1e-10 |
| fracción de IV nula | 0.000 | 0.002 | 0.30 | < 1e-10 |
| fracción de bid cero | 0.18 | 0.25 | 0.29 | < 1e-10 |
| IV mediana (vol_history) | 0.38 | 0.45 | 0.20 | < 1e-10 |
| HV mediana | 0.33 | 0.37 | 0.17 | < 1e-10 |
| spread relativo ATM | 0.32 | 0.41 | 0.12 | 0.0003 |
| IV de la fuente ATM | 0.39 | 0.42 | 0.09 | 0.009 |

- Son más chicas, más volátiles, menos líquidas y vivieron menos. El sector no se puede comparar, el archivo de info de Yahoo (parcial, 1182 filas al momento de correr) tiene sector para 925 acciones y solo 1 de las sin Yahoo. La info de Yahoo hereda el mismo sesgo

### Universo cambiante

- Acciones activas por mes, unas 530 en febrero 2019, 1060 en abril, 1640 desde noviembre 2019 y 1520 desde 2021. Altas y bajas de 74 a 120 por año
- Cambios de ticker. Detectados por continuidad de la historia de volatilidad (misma hv máxima y mínima anual y misma fecha del máximo, a menos de 7 días) son AAXN a AXON, MLHR a MLKN, RCII a UPBD, AMEH a ASTH, KAR a OPLN, MSGS a MSGK. La base los trata como acciones distintas
- 86 acciones con Yahoo cuya historia en Yahoo empieza más de una semana después que en la cadena, son IPO posteriores o tickers reusados. La paridad contra Yahoo marca 9 acciones con desajuste persistente mayor a 25% (EDU, VIVO, SPWR, B, RGR, PARA, SUPN, SITC, DOC), splits mal desajustados o ticker de otra empresa ([figura](../figures/eda/calidad/cob_paridad_vs_yahoo.png))

### Strikes que aparecen y desaparecen

![contratos](../figures/eda/calidad/cob_contratos_salen.png)

- Mediana de 13 strikes por vencimiento y lado (p5 4, p95 26), cubriendo de -35% a +26% de moneyness
- El 15% de los contratos no está en la fecha siguiente de su serie, y el 64% de esos vuelve más adelante. La salida casi no depende de moneyness, plazo ni bid cero (logística AUC 0.56, OR por desvío 0.92 a 1.05). La fuente toma un subconjunto de strikes que varía de foto a foto, casi al azar. Para el target por contrato no hay que exigir series continuas, cada fila se evalúa sola

### FRED y Yahoo contra las fechas de la cadena

- FRED tiene 98 días hábiles sin tasa (feriados federales) y 51 sin VIX. 49 fechas de la cadena no están en FRED (los 47 sábados, un domingo y un feriado) y 64 caen en días con tasa nula. Con merge hacia atrás el dato más viejo usado tiene 3 días
- Imputación de tasas enmascarando 300 días conocidos. LOCF hacia atrás MAE 0.018 puntos porcentuales para la tasa a 3 meses, interpolación lineal (que usa el futuro) 0.014. Para VIX 1.19 contra 0.85. La diferencia es despreciable para valuar opciones de 30 días y la interpolación filtra el futuro, **usar LOCF**
- 9.1% de las fecha-acción de la cadena (acciones con Yahoo) no tienen fila de Yahoo. Es 98.6% en 2019 (todo sábado), 100% en sábados y domingos, 11.9% de los lunes (feriados) y 2% a 8% el resto
- El spot por paridad coincide mejor con el cierre de Yahoo del mismo día que con el del día anterior (82% a 85% de las fecha-acción hasta 2025, 69% en 2026). Las cotizaciones son de cierre, salvo los sábados

## 4. Atípicos y valores imposibles

![IV y congeladas](../figures/eda/calidad/atip_iv_congeladas.png)

Muestra de 200 acciones, spot de Yahoo desajustado cuando existe y coincide con la paridad a menos de 10% (86% de filas), si no paridad. Tolerancia max(0.05, 1% del spot)

- **Cotas de no arbitraje.** Call con bid mayor al spot 1 caso, put con bid mayor al strike 0. Ask por debajo del valor intrínseco 0.04% en calls y 0.06% en puts, concentrado en opciones muy dentro del dinero (0.23% a 0.27% con más de 7% ITM) y creciendo en 2025 y 2026 (0.11% y 0.33%). Faltante mediano 1.8% del spot, es más error de sincronía con el precio de la acción que arbitraje real
- **Monotonía.** Call de strike mayor con bid sobre el ask del strike menor 0.056%, en puts 0.050%. Calendario (vencimiento largo con ask menor al bid del corto) 0.028%. Delta no monótona en el strike 7.1%, consecuencia de que la IV de la fuente cambia por strike y de redondeo, no se usa como regla
- **Strikes.** 0.11% de strikes debajo de un tercio del spot (casi todos después de caídas fuertes), 46 casos por encima de 3 veces. No hay strikes absurdos
- **IV de la fuente.** Mediana 0.42, p99 2.30, p99.9 5.32, tope exacto en 6.0 en 0.07%. Las IV mayores a 3 tienen mediana de 2 días al vencimiento, 55% con bid cero y 24% de distancia al dinero, 7.1% de las opciones de 0 a 7 días. Hay IV de 0 (p0.1). En 2019 a 2023, 12% a 19% de los grupos vencimiento-lado tienen una única IV para todos los strikes (sin sonrisa), desde 2024 0.4%. La IV de la fuente cambió de método en 2024
- **Vencimientos.** 0.98% con DTE 0 y 0.08% con DTE negativo (-1 sábados y viernes con vencimiento jueves feriado, -3 lunes con vencimiento viernes), 49% de ellos con bid positivo. Son contratos vencidos que la foto sigue mostrando
- **Cotizaciones congeladas.** 6.4% de las cotizaciones con bid repiten bid y ask de la fecha anterior, y 2.5% lo hacen aunque delta por movimiento de la acción predecía más de 0.10 de cambio. Era 22.5% en 2019 (foto semanal), 1.1% a 3.5% después, creciendo. Rachas de 5 o más fechas idénticas 1443, la más larga 52
- **Fotos repetidas.** 3.1% de las fecha-acción tienen la cadena entera idéntica a la fecha anterior. Casi todo son 42 fechas donde más de la mitad de las acciones repite la foto, y son feriados de la bolsa (MLK, Presidents Day, Viernes Santo, Memorial Day, Juneteenth, 4 de julio, Labor Day, Thanksgiving, Navidad, Año Nuevo, el duelo nacional del 2025-01-09) más un sábado de 2019. Esas fechas tienen 3.1% de las filas de la muestra. Fuera de ellas la cadena idéntica baja a 0.12%. La lista completa está en el run `eda_calidad_atipicos`
- **Cruzadas y trabadas** 9.5 mil y 57 mil filas en toda la base, crecen desde 2022

## 5. Imputar o no

![imputación](../figures/eda/calidad/imp_comparacion.png)

Cada experimento enmascara valores conocidos con el patrón real y mide el error absoluto contra el valor verdadero, con IC por bootstrap. Todos los métodos usan solo el pasado o el mismo día. Las comparaciones pareadas son contra el mejor método en las filas donde ambos dan valor (diferencia de MAE con IC y rank biserial de Wilcoxon). Errores en unidades de volatilidad (0.05 = 5 puntos)

### `hv_month_ago` e `iv_month_ago`

Patrón real, todo faltante desde una fecha. Se enmascaró 2022 entero, entrenando con junio 2019 a 2021

| Método | MAE hv | MAE iv | Cobertura |
|---|---|---|---|
| valor actual de hace 30 días (pasado) | **0.005** | **0.005** | 99% |
| valor actual de hace 28 días | 0.015 | 0.033 | 99% |
| IterativeImputer | 0.072 | 0.059 | 100% |
| KNN 15 | 0.077 | 0.067 | submuestra |
| valor actual del mismo día | 0.088 | 0.075 | 100% |
| mediana por acción | 0.097 | 0.074 | 97% |
| último conocido (LOCF) | 0.110 | 0.078 | 97% |
| mediana global | 0.128 | 0.124 | 100% |

El rezago de 30 días gana a todos con diferencias de MAE de 0.07 a 0.12 y rank biserial 0.94 a 0.99, contra el de 28 días por 0.009 (hv, IC 0.009 a 0.010) y 0.028 (iv). **Recomendación, no usar la columna original y construir la feature desde `hv_current`/`iv_current` rezagados 30 días (merge hacia atrás, tolerancia 5 días)**, idéntica en train y test

### `iv_current`

Patrón real rotado en el tiempo dentro de cada acción (conserva tasa y rachas), muestra de 200 acciones, 7099 valores enmascarados

| Método | MAE | Cobertura |
|---|---|---|
| IV ATM de la cadena del mismo día (vencimiento cerca de 30 días) | **0.046** | 44% |
| `iv_week_ago` de la misma fila | 0.056 | 80% |
| KNN 15 | 0.061 | 100% |
| IterativeImputer | 0.062 | 100% |
| LOCF | 0.062 | 99% |
| mediana móvil de 60 fechas pasadas | 0.077 | 87% |
| mediana global | 0.141 | 100% |

La IV ATM de la cadena gana por 0.014 a 0.021 contra KNN, IterativeImputer y LOCF (IC excluyen 0, rank biserial 0.44 a 0.48) pero solo existe en 44% (cuando falta iv_current la cadena suele ser pobre). **Recomendación, en cascada IV ATM de la cadena, si no LOCF, más el indicador de faltante**. LOCF empata con KNN e IterativeImputer y es trivial de reproducir sin riesgo. El indicador es necesario porque el faltante es MAR por liquidez y dice algo de la acción

### `vol` de la cadena

Patrón real, fecha-acción entera. Se enmascaró 1% de las fecha-acción observadas (41 mil filas con bid positivo, 2019 a 2023)

| Método | MAE | Cobertura en el experimento | Cobertura en los faltantes reales |
|---|---|---|---|
| inversión de delta y gamma (d1 del delta, sigma de gamma = phi(d1) / (S sigma raíz T)) | **0.011** | 80% | 46% |
| KNN 15 sobre griegas y moneyness | 0.055 | submuestra | |
| mismo contrato fecha anterior | 0.061 | 84% | |
| `iv_current` de vol_history | 0.073 | 98% | **1.3%** |
| recálculo desde el medio con `pricing.implied_vol` | 0.086 (mediana 0.016) | 92% | 44% |
| IterativeImputer | 0.130 | 100% | |
| otro lado mismo strike, mediana del día | | 0% | 0.4% |

Cuando la IV falta de verdad no queda casi nada del mismo día (vol_history también falta, el otro lado también). La inversión de griegas reproduce la IV de la fuente pero hereda su método. **Recomendación, no imputar la IV de la fuente. Recalcular la IV desde el medio para todo (lo hace el agente de IV) y descartar las filas sin medio válido, que son 0.39% de la base y casi todas anteriores a 2024**

## 6. Reglas de limpieza propuestas

1. Sábados y domingos, reasignar la fecha al viernes anterior (son su cierre). Si después hay duplicados con el viernes, quedarse con la fila original del viernes
2. Descartar fechas que sean feriado de la bolsa o donde más de la mitad de las acciones repiten la cadena anterior (42 fechas, 3.1% de las filas). Marcar con flag la fecha-acción con cadena idéntica a la anterior fuera de esas fechas (0.12%) y excluirla del rival de mercado
3. Descartar DTE menor a 1 (contratos vencidos o del día, 1.26%)
4. `vol = -1` a NaN. `vol` mayor a 3 o igual a 6 a NaN para cualquier uso como feature
5. Bid cero, no usar el medio como precio de mercado ni como rival. Para el juez (pago al vencimiento) se pueden mantener porque el pago se observa, pero el rival "precio de mercado" queda indefinido, reportar aparte o usar el ask como cota superior
6. Bid mayor que ask y ask bajo el intrínseco, descartar (menos de 0.1%)
7. Cotizaciones congeladas con la acción en movimiento, flag `stale` y excluir del rival de mercado
8. Spot, paridad put-call para todas las acciones. Yahoo solo como control, y descartar la comparación en las 9 acciones con desajuste persistente
9. `hv_month_ago`, `iv_month_ago`, no usar. Reemplazar por el propio rezago de 30 días
10. Tasas y VIX con merge hacia atrás (LOCF), nunca interpolación
11. No usar `iv_year_high/low` sin `iv_current`, faltan juntas

## 7. Implicancias para el modelo

- **Cambios de régimen de la fuente en 2023 y 2024.** Las columnas de hace un mes desaparecen en noviembre 2023, la IV de la fuente cambia de método en 2024 (sonrisa plana en 15% de los grupos antes, 0.4% después, IV nula casi desaparece, IV mayor a 3 crece), y desde 2025 hay fechas diarias. Con partición temporal, train (antes) y test (después) ven fuentes distintas. Cualquier feature tomada de la fuente tiene que construirse igual en los dos lados, mejor recalcular IV y rezagos a partir de datos crudos
- **Supervivencia.** 15% de las filas de 2019 y 2020 son de acciones que dejaron de cotizar y no tienen Yahoo, más volátiles e ilíquidas. Usar el spot por paridad mantiene esas filas. Si se filtran, el modelo aprende sobre un universo más sano que el de producción en esos años
- **Bid cero es selección por moneyness y plazo, no ruido.** Descartarlas recorta casi toda la cola fuera del dinero de corto plazo. El pago real de esas opciones es chico pero no cero (2.3% terminan dentro), conviene reportar métricas con y sin ellas
- **Piso de ruido en opciones baratas.** El medio tiene hasta 5% de error solo por la grilla de 0.05 en 11% de las cotizaciones, y el spread es grande. Las métricas relativas en opciones de menos de 0.50 van a ser ruidosas por construcción
- **Faltantes informativos.** El faltante de IV es MAR por liquidez, el indicador debe entrar como feature cuando se imputa
- **Strikes intermitentes.** Las series por contrato están cortadas en 15% de las transiciones. Features de "la misma opción en la fecha anterior" tendrán 15% a 20% de faltante, mejor tomar la superficie de la acción (IV ATM, pendiente de la sonrisa) de la fecha anterior

## Reproducir

```
.venv/Scripts/python scripts/eda/calidad_inventario.py     # pasada completa, unos 3 minutos, deja cache en %TEMP%
.venv/Scripts/python scripts/eda/calidad_vol_history.py
.venv/Scripts/python scripts/eda/calidad_cadena.py
.venv/Scripts/python scripts/eda/calidad_cobertura.py
.venv/Scripts/python scripts/eda/calidad_atipicos.py
.venv/Scripts/python scripts/eda/calidad_imputacion.py
```

Los intermedios (muestra de 200 acciones con spot, inventario fecha-acción, una fecha por mes) se cachean en `%TEMP%/opciones_eda_calidad_cache` y se regeneran solos si no están
