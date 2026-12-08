# EDA de variables, distribuciones, correlaciones y estructura

Parte del EDA que mira cada variable, cómo se relacionan entre sí y qué estructura tiene la volatilidad implícita. Las otras partes (calidad y faltantes, target) están en sus propios reportes

## Muestra y alcance

- **Cadena.** Muestra reproducible de 200 acciones elegidas al azar con semilla 42 entre las 2348 de la cadena, todos los años. Son 11.3 M filas (9.1% de la base). Spot estimado por paridad put-call en los 3 strikes con call y put más parecidos (sin dividendos), cubre el 99.5% de las filas
- **Conteos de categóricas** (tipo, días, vencimientos, concentración por acción, liquidez por acción) sobre la cadena completa, año por año
- **vol_history y FRED** completos (2.0 M filas y 2328 días)
- **Yahoo** solo para retornos de las 158 acciones de la muestra que tienen precio y para validar el spot
- Con millones de filas todo da significativo, por eso se reportan tamaños de efecto (épsilon², V de Cramér, Spearman con IC por bootstrap) y no p valores sueltos
- Scripts en `scripts/eda/vars_*.py`, runs `eda_vars_*` en `runs/`, tablas y figuras en `reports/figures/eda/vars/`

## Lo más importante

1. **La IV de un contrato se explica en 75% (R² fuera de muestra, acciones nuevas) con su propia IV de la fecha anterior.** Con la IV ATM del día anterior más una sonrisa paramétrica se llega a 64%. Es el piso que tiene que superar cualquier feature nueva y confirma que "BS con IV anterior" va a ser un rival duro
2. **Las griegas no aportan información nueva.** Se reconstruyen con R² de 0.94 a 0.99 desde moneyness, plazo, IV, tasa y tipo. Son funciones de Black-Scholes de la IV de la fuente (vega por punto de vol, theta por día corrido, rho por punto de tasa, verificado contra BS)
3. **La IV implícita predice la volatilidad realizada futura mejor que la HV** (R² 0.61 contra 0.54 para la HV de 30 días después, 0.66 con ambas). La IV está por encima de la HV futura 67% de las veces, prima de volatilidad mediana de 11% en log. Es justo lo que el modelo puede explotar para decir "cara"
4. **Los cambios diarios de IV no son random walk, revierten.** Autocorrelación de primer orden -0.29, ratio de varianzas 0.71 a 2 días y 0.44 a 10 días, vida media de la IV de 4 a 6 días hábiles. Los retornos de la acción sí son casi random walk (ratio 0.97, solo 0.6% de las acciones rechaza con Holm) pero con agrupamiento de volatilidad (90% rechaza Ljung-Box en cuadrados)
5. **Los reportes de ganancias dejan una huella clara.** La IV sube 10% en los 15 días previos y cae 14% en un día, con caídas separadas cada 91 días (pico nítido en el histograma). El calendario de reportes es una variable externa que vale la pena traer
6. **Hay columnas que desaparecen o cambian de significado.** `hv_month_ago` e `iv_month_ago` faltan en 100% de las filas desde 2024. La frecuencia pasa de semanal (2019, sábados) a lunes, miércoles y viernes (2020 a 2023) y a diaria (2025). Un "rezago" no es el mismo horizonte en todo el período
7. **El nivel de la acción domina.** La acción sola explica 32% de la varianza de log IV, acción y fecha 58%, acción, fecha y vencimiento 69%. El 31% restante es la sonrisa dentro de cada cadena

## 1. Variables numéricas

Tabla completa en `num_describe.csv`, transformaciones en `num_transformaciones.csv`

![Distribuciones de la cadena](../figures/eda/vars/num_hist_cadena.png)

| Variable | Mediana | p99 | Asimetría | Curtosis exc. | Transformación recomendada | Asimetría después |
|---|---|---|---|---|---|---|
| mid | 3.35 | 191 | 12.4 | 208 | log | -0.23 |
| mid / spot | 0.04 | 0.30 | 1.2 | 2.5 | log o Yeo-Johnson | -0.86 / 0.24 |
| spread | 1.50 | 13.8 | 4.4 | 54 | Yeo-Johnson | 0.06 |
| spread relativo | 0.29 | 2.0 | 0.9 | -0.9 | log (solo bid > 0) | 0.05 |
| vol (IV fuente) | 0.42 | 2.30 | 5.7 | 62 | log | 0.64 (Yeo-Johnson 0.07) |
| gamma | 0.016 | 0.23 | 7.5 | 302 | log de gamma por spot | -0.76 |
| vega | 0.045 | 1.66 | 10.6 | 148 | log de vega sobre spot | -0.48 |
| theta | -0.037 | 0 | -9.8 | 139 | log del valor absoluto | -0.38 |
| strike, spot | 90, 92 | 2920, 3112 | 7.5 | 60 | log, y usar K/S en lugar de K | 0.40 |
| DTE | 29 | 67 | 0.3 | -1.0 | raíz de T | sin cambio relevante |
| log(K/S) | -0.007 | 0.28 | -1.3 | 9.7 | ninguna | |
| hv_current | 0.32 | 1.28 | 4.1 | 45 | log | 0.06 con Yeo-Johnson |
| iv_current | 0.37 | 1.06 | 2.7 | 22 | log | 0.13 |
| IV - HV | 0.03 | | -2.6 | 47 | usar log(IV/HV) | colas pesadas igual |
| VIX | 17.8 | 45.4 | 2.7 | 14 | log | 0.91 |
| tasas (dgs) | 2.4 a 2.8 | 5.6 | 0 | -1.4 | ninguna, bimodal (cero 2020-21 y 4 a 5% desde 2023) | |

![QQ plots](../figures/eda/vars/num_qq.png)

- **Colas.** Todo lo que es precio o griega en dólares tiene curtosis de 50 a 300 y es casi exactamente lognormal (QQ del log sobre la diagonal). Las volatilidades (IV, HV, VIX) son más pesadas que la lognormal en la cola derecha, hay episodios de volatilidad extrema (COVID, abril 2025) que el log no domestica del todo. Yeo-Johnson las deja simétricas (asimetría menor a 0.1) pero la curtosis del log ya es razonable (1 a 2) y el log es interpretable, se recomienda log
- **Escalas.** Los strikes van de 0.5 a 7600 y los precios de 0 a 2670. Cualquier variable en dólares mezcla el tamaño de la acción con la opción. Recomendación, trabajar con cantidades adimensionales, mid/S, K/S o log(K/S), gamma por S, vega/S, theta/S
- **La cadena es una ventana angosta alrededor del dinero.** log(K/S) entre -0.39 y 0.28 (p1 y p99), mid/S nunca pasa de 0.3. No hay alas lejanas ni opciones profundas en el dinero
- **Unidades verificadas contra Black-Scholes** con la vol de la fuente y el spot por paridad (100 mil contratos cerca del dinero, `num_unidades_griegas.csv`). Delta y gamma coinciden (cociente 1.00), vega viene por punto de vol (0.0100 de la de BS), theta por día corrido (0.00275 = 1/365) y rho por punto de tasa (0.0097). IV en decimales, VIX en puntos (dividir por 100 para comparar), tasas FRED en porcentaje
- **IV de la fuente contra IV recalculada desde el medio** con `pricing.implied_vol` (spot por paridad, sin dividendos, en la misma muestra cerca del dinero). Diferencia mediana 0.15 puntos de vol, mediana absoluta 0.75 puntos, p90 7 puntos, Spearman 0.91, 2.4% sin solución. Coinciden en lo central, se separan en las opciones caras donde pesan dividendos y ejercicio anticipado
- **Spot por paridad contra Yahoo desajustado por splits.** Error mediano 0.22%, 1.0% de las fechas con más de 5% y 0.35% con más de 50% (splits mal desajustados o tickers reutilizados). La paridad sirve como spot de respaldo
- **Centinelas e inconsistencias.** vol = -1 o no positiva en 0.48% de las filas, vol mayor a 3 en 0.53%. DTE cero o negativo en 1.06% (fechas de sábado con vencimiento del viernes, y foto del mismo día del vencimiento). Spread negativo en 0.007%. 6% de las filas tiene el medio por debajo del valor intrínseco con el spot por paridad, son casi todas profundas en el dinero donde el error del spot pesa. Las griegas valen exactamente 0 en 5% de las filas (delta 0 en 2.6%), coinciden con vol inválida o bid cero. 15.6% de bid cero, ahí el spread relativo vale exactamente 2 por construcción (acumulación visible en el histograma)

![vol_history](../figures/eda/vars/num_hist_vol_history.png)

![VIX y tasas](../figures/eda/vars/num_vix_tasas.png)

## 2. Variables categóricas

### Cardinalidad y concentración

![Pareto de acciones](../figures/eda/vars/cat_pareto_acciones.png)

- **act_symbol.** 2348 acciones, mediana de 35.9 mil filas por acción (p10 3.9 mil, p90 136 mil). Concentración moderada, Gini 0.51, el 20% de las acciones tiene el 52% de las filas, hacen falta 448 acciones para la mitad y 993 para el 80%. Solo 45% de las acciones está los 8 años, 7.9% aparece un solo año. Entran de 74 a 121 acciones por año y salen de 77 a 202 (202 en 2020)
- **call_put.** Balance perfecto, 50.0% cada uno en todos los años (cada strike trae call y put)
- **Tipo de vencimiento.** 67% mensual (tercer viernes o jueves anterior si es feriado) y 33% semanal, los semanales suben a 38% en 2026. Los vencimientos caen en viernes 95%, jueves 4% (feriados) y casi nada otro día
- **Vencimientos por cadena.** 2 (64%) o 3 (35%), desde 2025 aparecen cadenas con 4
- **Día de la semana de la fecha.** 2019 son sábados (fotos del viernes), 2020 a 2023 lunes, miércoles y viernes, 2024 mixto y desde 2025 todos los días hábiles. La V de Cramér entre día y año es 0.44, el día es casi un proxy del año
- **Granularidad de strikes.** Paso mediano 5 dólares (45% de las cadenas), 2.5 (26%), 1 (12%), más de 5 (11%), 0.5 (5%). Relativo al spot el paso mediano es 4.2%, 26% de las cadenas tiene pasos mayores a 8% (acciones baratas con pocos strikes). 11 strikes por vencimiento en la mediana

### Relación con IV y spread

Kruskal-Wallis sobre 300 mil contratos al azar de la muestra (bid > 0, vol válida), efecto épsilon². Tabla en `cat_kruskal.csv`

| Categórica | ε² sobre log IV | ε² sobre spread relativo | Lectura |
|---|---|---|---|
| act_symbol (187 con datos) | **0.34** | **0.21** | la acción es la categórica que más pesa |
| tramo de delta | 0.008 | **0.28** | la IV casi no cambia con delta en mediana, el spread sí (1.0 en delta < 0.1, 0.11 en delta > 0.9) |
| tamaño por capitalización (`info`, 4 tramos más sin info) | **0.116** | **0.098** | menos de 2B IV mediana 0.50, más de 100B 0.28 |
| sector (`info`, 11 más sin info) | 0.059 | 0.019 | Energy y Tech altos, Utilities y Real Estate bajos |
| exchange (`info`) | 0.057 | 0.033 | proxy de tamaño |
| quoteType (`info`) | 0.035 | 0.028 | casi todo EQUITY, el resto son ETF o tickers sin info |
| año | 0.066 | 0.017 | régimen de mercado |
| paso relativo de strikes | 0.066 | 0.031 | proxy de precio y liquidez |
| paso absoluto | 0.042 | 0.030 | |
| tramo de DTE | 0.032 | 0.008 | IV 0.66 a 7 días o menos contra 0.39 a más de 45 |
| día | 0.021 | 0.004 | confundido con el año |
| mes | 0.010 | 0.002 | ver estacionalidad, no es estable entre años |
| call_put | 0.001 | 0.002 | despreciable |
| tipo de vencimiento | 0.001 | 0.002 | despreciable una vez que se conoce el DTE |

![IV por categórica](../figures/eda/vars/cat_box_iv.png)

![Spread por categórica](../figures/eda/vars/cat_box_spread.png)

![IV por sector](../figures/eda/vars/cat_iv_sector.png)

### Asociación entre categóricas

![Cramér](../figures/eda/vars/cat_cramer.png)

Con `info`, sector, tamaño y exchange se asocian entre sí (V 0.22 a 0.31) y el tamaño con el tipo de vencimiento (0.38, las grandes tienen semanales) y con el paso relativo (0.33). Además tipo de vencimiento con paso relativo (V 0.48), con tramo de DTE (0.39) y con paso absoluto (0.34), es decir los semanales existen sobre todo en acciones líquidas con strikes finos. Día con año (0.44) por el cambio de frecuencia. call_put con tramo de delta (0.11) porque los puts tienen deltas negativas y se tomó el valor absoluto

### Codificación recomendada

| Variable | Codificación | Por qué |
|---|---|---|
| call_put | binaria (es_call) | 2 niveles, efecto marginal casi nulo pero interactúa con moneyness |
| act_symbol | **no** como one hot. Reemplazar por atributos numéricos de la acción (IV y HV propias con rezago, liquidez, sector y tamaño si llega `info`). Si se usa target encoding, calcularlo solo con fechas de train anteriores y con suavizado, nunca con el pago | 2348 niveles, 8% aparece un año, alta rotación, y el split puede tener acciones nuevas |
| tipo de vencimiento | binaria, opcional | aporta poco más allá de DTE, puede marcar reportes en semanales |
| día de la semana | no usar como feature, usar en cambio "días desde la cotización anterior" | confundido con el año y la frecuencia |
| mes | no usar como one hot. Si se quiere estacionalidad de reportes, usar días al próximo reporte estimado | el patrón mensual no se repite entre años (Spearman medio 0.35) |
| año o período | no como feature, sirve para validar estabilidad | no extrapola al futuro |
| paso de strikes | numérica (paso / spot) | proxy de liquidez y precio, ordinal natural |
| tramo de delta o DTE | no discretizar, usar las continuas | los cortes pierden información |
| sector (`info`) | one hot con 12 niveles (11 más "sin info") | efecto moderado (ε² 0.06 sobre IV), V de Cramér 0.31 con tamaño |
| industria (`info`) | agrupar a sector o target encoding temporal con suavizado | más de 100 niveles |
| tamaño (`info`) | log de capitalización numérica más indicador de faltante | la categórica de `info` con más efecto (ε² 0.12 sobre IV y 0.10 sobre spread) |
| exchange, quoteType (`info`) | no usar | redundantes con tamaño y con la falta de info |

## 3. Correlaciones y redundancias

Nivel contrato, 400 mil filas de la muestra (bid > 0, griegas válidas) cruzadas con vol_history y FRED del mismo día, variables transformadas (log donde corresponde). Matrices en `corr_pearson.csv`, `corr_spearman.csv`, `corr_info_mutua.csv`

![Clustermap](../figures/eda/vars/corr_clustermap.png)

Grupos con |Spearman| mayor a 0.8 (enlace promedio, corte en 0.2)

- **Tasas.** dgs1mo, dgs3mo, dgs6mo, dgs1 (0.89 a 0.99). Alcanza con una (dgs3mo, el plazo más cercano al de las opciones)
- **VIX.** log VIX y log VIX 3 meses. Dejar log VIX y la pendiente log(VXV/VIX)
- **IV de la acción.** iv_current, iv_week_ago, iv_month_ago (0.94 entre current y week_ago)
- **HV de la acción.** hv_current y hv_week_ago (0.95)
- **Extremos anuales.** iv_year_high con hv_year_high (0.87), iv_year_low con hv_year_low
- **Precio.** log strike y log spot (casi 1, la cadena está centrada en el spot)
- **Delta y precio relativo.** |delta| y log(mid/S) (0.91)

VIF por bloque (`corr_vif.csv`)

| Bloque | VIF máximos | Lectura |
|---|---|---|
| griegas en dólares con contrato | vega 81, gamma por S 33, rho 31, mid 23, vol 19 | redundancia total |
| griegas normalizadas | vega/S 21, gamma por S 20, mid/S 13, delta 13 | sigue alta |
| vol_history | hv 12.8, iv_week_ago 11.3, iv 10.3 | current y week_ago se pisan |
| mercado | log VIX 3676, dgs6mo 1227, dgs3mo 1026 | colinealidad exacta |
| **propuesta sin redundantes** | todos menores a 5.4 | log(K/S), raíz de T, es_call, log iv, log hv, log iv_year_high, log iv_year_low, log VIX, log(VXV/VIX), dgs3mo, log spot |

- **Las griegas sobran como features.** Con un boosting de sklearn y holdout por acción, |delta| se reconstruye con R² 0.993, log(gamma por S) 0.969, log(vega/S) 0.945 y log(mid/S) 0.945 a partir de log(K/S), raíz de T, log IV, es_call y tasa. Además salen de la IV del mismo día, son leakage en la misma medida que `vol`
- **El spread relativo no se reconstruye** con esas variables (R² 0.34). Depende sobre todo del precio absoluto, por el tick mínimo, la información mutua entre log mid y spread relativo es 0.88 en escala de correlación contra un Spearman de -0.55
- **Información mutua contra Spearman.** Las dependencias no monótonas fuertes son log(mid/S) con log(K/S) (forma de V, calls y puts mezclados) y |delta| con log(K/S). Entre variables de mercado (VIX, tasas, plazo) la información mutua aparece inflada porque todas identifican la fecha, no es dependencia real
- **IV de la acción contra VIX.** A nivel contrato Spearman 0.31 (domina la diferencia entre acciones). Agregado por día, la IV mediana de las acciones y el VIX tienen Spearman 0.78 en niveles y 0.74 en cambios diarios, R² 0.73 en logs. La HV mediana sigue al VIX con 0.60. El VIX resume el régimen pero no la acción

![VIX e IV](../figures/eda/vars/corr_vix_iv.png)

- **Qué explica la IV del contrato (Spearman con log vol).** log iv_current 0.67, iv_month_ago 0.67, iv_week_ago 0.64, hv_month_ago 0.60, hv 0.53, extremos anuales 0.45 a 0.52, gamma por S -0.52 (mecánico). La IV del contrato está más cerca de la IV de la acción que de la HV

## 4. Estructura de la volatilidad implícita

Opciones fuera del dinero con bid > 0 (calls arriba del spot, puts abajo), IV interpolada en delta equivalente de call (0.10, 0.25, 0.50, 0.75, 0.90) para cada cadena y después en plazo fijo de 30 y 45 días con varianza total lineal, sin extrapolar. Cobertura de la ATM a 30 días 77%, de 25 y 75 delta 61% y 70%, de las alas de 10 y 90 delta solo 23% y 41%

![Sonrisa](../figures/eda/vars/sup_sonrisa.png)

- **Sonrisa con sesgo a la baja.** Con moneyness estandarizada log(K/S)/(IV ATM raíz(T)), la IV relativa sube a 1.8 a 2.0 veces la ATM a -4 desvíos (puts lejanos) y a 1.4 a 1.5 a +3 (calls lejanos), con mínimo levemente a la derecha del dinero. Es una sonrisa asimétrica típica de acciones, mucho más curva que la del índice
- **Por plazo** la forma en escala estandarizada es casi la misma, lo que justifica estandarizar por IV ATM raíz(T)
- **Por VIX.** En niveles toda la curva sube con el VIX. En términos relativos la sonrisa se aplana cuando el VIX es alto (las alas suben menos que la ATM), pero el skew de 25 delta medido en delta crece, 0.07 con VIX menor a 15 contra 0.16 con VIX mayor a 30 (ε² 0.08)
- **Por sector y tamaño** (mediana por acción en el tiempo, Kruskal con una fila por acción de la muestra, `sup_por_sector.csv` y `sup_por_tamano.csv`). El tamaño separa el nivel (IV ATM 0.50 en menos de 2B contra 0.28 en más de 100B, ε² 0.30) y la pendiente de plazo (ε² 0.25, las chicas con plazo más invertido). El skew es más empinado en las grandes (0.113 contra 0.086, ε² 0.07). Por sector el efecto es moderado (ε² 0.12 en nivel y 0.13 en skew, p 0.04 y 0.03 con 10 a 25 acciones por sector), Real Estate y Communication Services con el skew más empinado (0.15 y 0.13), Energy con el más plano (0.06) y la IV más alta (0.48)
- **Por período.** COVID 2020 tiene la ATM más alta (0.53) y el skew más empinado (0.19). 2019 y 2022 también con skew alto (0.14). 2025 y 2026 tienen las alas relativas más altas de toda la serie

| Régimen VIX | IV ATM 30d | Skew 25d | Curvatura | Pendiente de plazo | % con 30d 5% arriba de 45d |
|---|---|---|---|---|---|
| menor a 15 | 0.31 | 0.068 | 0.029 | 0.001 | 15% |
| 15 a 20 | 0.36 | 0.079 | 0.028 | -0.008 | 17% |
| 20 a 30 | 0.39 | 0.118 | 0.027 | -0.006 | 12% |
| mayor a 30 | 0.51 | 0.160 | 0.028 | -0.028 | 19% |

![Series de la superficie](../figures/eda/vars/sup_series.png)

![Plazo](../figures/eda/vars/sup_plazo.png)

- **Estructura de plazo casi plana** en la ventana disponible (2 semanas a 2 meses), mediana de log(IV 45d / IV 30d) cerca de 0. Se invierte con VIX alto (-0.028) y en COVID, pero el efecto es chico (ε² 0.017). Spearman entre la pendiente de las acciones y la del VIX 0.20. La IV ATM por DTE sube fuerte en los vencimientos de menos de 7 días (efecto de eventos concentrados en poco tiempo)
- **Asimetría put call a igual strike.** Diferencia mediana exactamente 0, 21% de los pares con la misma IV (la fuente parece unificar la vol por strike en una parte de los datos, 13% a 28% según el año), 34% con put más alta. Diferencia absoluta mediana 1 punto de vol. La mediana es 0 en casi todo el rango y apenas negativa cerca del dinero (-0.2 puntos), la dispersión se abre en strikes bajos (p75 de +3 puntos con log(K/S) menor a -0.2), consistente con dividendos y ejercicio anticipado de las americanas. Para el modelo alcanza con es_call y su interacción con moneyness

![Put call](../figures/eda/vars/sup_put_call.png)

### Cuánto de la IV de un contrato explican descriptores simples

Regresión lineal sobre log IV de 1.5 M contratos, entrenada con el 75% de las acciones y evaluada en el 25% restante (acciones nuevas). La sonrisa paramétrica usa z, z², z³, |z|, z raíz(T), es_call, es_call por z y raíz(T), con z la moneyness estandarizada. Es un descriptor, no un modelo

| Descriptor | R² train | R² acciones nuevas |
|---|---|---|
| IV de la acción (vol_history) del mismo día | 0.46 | 0.41 |
| IV ATM de su vencimiento, mismo día | 0.55 | 0.51 |
| IV ATM de su vencimiento más sonrisa, mismo día | 0.73 | 0.68 |
| IV de la acción de la fecha anterior | 0.45 | 0.39 |
| IV ATM de la fecha anterior | 0.50 | 0.46 |
| IV ATM anterior más sonrisa | 0.69 | 0.64 |
| **IV propia del contrato en la fecha anterior** | 0.79 | **0.75** |
| IV propia anterior más ATM anterior más sonrisa | 0.81 | 0.77 |
| solo la forma (log IV - log ATM) con la sonrisa | 0.45 | 0.37 |

Lectura. El nivel explica alrededor de la mitad y la forma de la sonrisa suma 17 puntos. Lo que queda (23% a 32%) es ruido de cotización de opciones baratas y particularidades del contrato. Pasar del mismo día a la fecha anterior cuesta solo 4 a 5 puntos de R², la superficie es muy persistente de una cotización a la siguiente

## 5. Dinámica temporal

![Persistencia](../figures/eda/vars/din_persistencia.png)

- **Frecuencia.** Separación entre cotizaciones de vol_history, 2019 cada 7 días (92%), 2020 a 2023 cada 2 días (63%) o 3 (31%), 2024 mixto, 2025 y 2026 cada día hábil (77% de 1 día y 19% de 3 por los fines de semana). El desvío del cambio de log IV crece con la separación (0.11 a 1 día, 0.13 a 2, 0.18 a 4 o 5, `din_desvio_por_gap.csv`). Un feature `_prev` en 2021 mira 2 a 3 días atrás y en 2025 mira 1. Conviene agregar la separación en días como feature o usar rezagos en días corridos
- **Persistencia y vida media** (parte diaria desde 2025, 1494 acciones con al menos 200 observaciones). AR(1) sobre log IV, phi mediano 0.89 y vida media 5.8 días hábiles (rango intercuartil 2.4 a 10). Panel con efecto fijo por acción phi 0.85, vida media 4.2 días. La HV es mucho más lenta (phi 0.97, vida media 27 días) porque es una ventana móvil. log(IV/HV) tiene vida media 9.5 días
- **Prima de volatilidad (IV - HV).** Positiva en 58% (2020) a 74% (2021) de las filas, mediana de 1.7 a 4.7 puntos de vol según el año. Contra la HV observada 30 días después, la IV es mayor 67% de las veces (mediana 11% en log). Spearman de log IV con log HV futura 0.78 contra 0.73 de la HV actual, error absoluto en log 0.246 contra 0.260. **La IV pronostica la volatilidad realizada mejor que la HV, con sesgo hacia arriba.** Esto anticipa que BS con HV subvalúa y que el mercado cobra una prima que el modelo puede medir

![Prima de volatilidad](../figures/eda/vars/din_prima_vol.png)

- **Estacionariedad** de series agregadas (mediana entre acciones por día, ADF con constante y KPSS en nivel, `din_estacionariedad.csv`)

| Serie | ADF (p) | KPSS (p) | Lectura |
|---|---|---|---|
| log IV mediana | -4.17 (0.001) | 0.33 (mayor a 0.10) | estacionaria con reversión |
| log HV mediana | -4.77 (menor a 0.001) | 0.23 (mayor a 0.10) | estacionaria |
| log(IV/HV) | -6.75 (menor a 0.001) | 0.06 (mayor a 0.10) | estacionaria, la más limpia |
| log VIX | -3.68 (0.004) | 1.25 (menor a 0.01) | conflicto, memoria larga |
| tasa a 3 meses | -0.77 (0.95) | 4.65 (menor a 0.01) | raíz unitaria, régimen |

Por acción, 79% rechaza raíz unitaria en log IV diaria. Las volatilidades se pueden usar en niveles (en log), la tasa no extrapola fuera de su régimen y conviene tratarla como contexto, no como señal

- **Estacionalidad semanal.** El cambio medio de log IV es +1.4% los lunes y -0.6% los viernes (ε² 0.012). Es el fin de semana, la IV se mide en días corridos y el mercado descuenta el fin de semana antes de que pase
- **Estacionalidad anual.** Desvío de log IV respecto de la media de acción y año, abril +13.6%, marzo +8.9%, octubre +7.8%, agosto -9.2%, diciembre -7.7% (ε² 0.13). Pero los perfiles mensuales de distintos años se parecen poco (Spearman medio 0.35), marzo y abril están dominados por COVID 2020 y abril 2025. No es una estacionalidad confiable, salvo lo que aporta el ciclo trimestral de reportes

![Estacionalidad](../figures/eda/vars/din_estacionalidad.png)

- **Reportes de ganancias.** Con la parte diaria se buscaron caídas de log IV de más de 15% en un día que no se revierten al día siguiente (el 35% de las caídas grandes rebotan al otro día, son picos de un día de la fuente). Quedan 9438 eventos, 2.9 por acción y año, con separación mediana 84 días y pico en 91 días. Camino medio, la IV sube 10% en los 15 días previos y cae 14% el día del evento, después queda estable

![Reportes](../figures/eda/vars/din_reportes.png)

## 6. ¿Ruido o señal? Random walk y predictibilidad

Por acción, tests sobre retornos diarios (Yahoo ajustado, 155 acciones de la muestra) y sobre cambios diarios de log IV (parte diaria, 1465 acciones)

| Estadístico | Cambios de log IV | Retornos |
|---|---|---|
| autocorrelación de orden 1 (mediana) | **-0.29** | -0.03 |
| ratio de varianzas q=2, 5, 10 (mediana) | **0.71, 0.52, 0.44** | 0.97, 0.96, 0.93 |
| % acciones que rechaza VR(2), con Holm | 82%, 44% | 15%, 0.6% |
| % que rechaza Ljung-Box(10), con Holm | 84%, 62% | 71%, 52% |
| % que rechaza Ljung-Box en cuadrados | 72% | **90%** |
| % que rechaza runs test | 89% (z mediano +4.1, más rachas que el azar) | 12% |

![Random walk](../figures/eda/vars/din_random_walk.png)

- **Retornos.** Compatibles con random walk en la media (ratio cerca de 1, el Ljung-Box rechaza por heterocedasticidad, el VR robusto no). La señal está en la varianza, que se agrupa
- **Cambios de IV.** Lejos del random walk, revierten con fuerza. Parte es reversión real a la media y parte es ruido de medición de un día que se corrige
- **Predictibilidad del cambio de IV de hoy con variables de ayer** (Spearman sobre 20 mil observaciones con IC 95%, `din_predictibilidad.csv`)

| Variable de ayer | Spearman con el cambio de log IV de hoy |
|---|---|
| cambio de log IV de ayer | -0.285 [-0.299, -0.270] |
| log IV menos su media móvil de 60 días | -0.188 [-0.201, -0.175] |
| posición de la IV en su rango anual | -0.173 [-0.186, -0.159] |
| log(IV/HV) | -0.088 [-0.102, -0.075] |
| retorno de la acción | +0.069 [0.055, 0.083] |
| cambio de log VIX | -0.021 [-0.035, -0.007] |
| contemporáneas (no disponibles al cierre anterior), retorno de hoy y cambio de VIX de hoy | -0.21 y +0.28 |

Una regresión lineal con los 6 rezagos explica 12.8% de la varianza del cambio diario de log IV. Hay señal de reversión útil para proyectar la IV al vencimiento. El efecto palanca (retorno de hoy -0.21) existe pero es contemporáneo, no se puede usar

## 7. Patrones subyacentes

### PCA de la superficie

Log IV en 25, 50 y 75 delta a 30 y 45 días (6 puntos), sobre las acciones y fechas con superficie completa

![PCA](../figures/eda/vars/sup_pca.png)

| Variante | PC1 | PC2 | PC3 |
|---|---|---|---|
| niveles | 95.8% nivel (cargas iguales) | 1.8% skew (call contra put) | 1.2% plazo y curvatura |
| forma (log IV - log ATM 30d) | 53% curvatura más plazo | 24% skew | 15% plazo |
| cambios entre cotizaciones | 61% nivel | 18% skew | 8% curvatura (ATM contra alas) |

La superficie tiene 3 grados de libertad, nivel, pendiente y curvatura, como en la literatura. El nivel es casi todo en niveles y la mayor parte en cambios. Un modelo que tenga nivel ATM, skew 25d y pendiente de plazo de la fecha anterior ya resume la superficie

### Clusters de acciones

Una fila por acción (1884 acciones con al menos 250 observaciones), 11 resúmenes estandarizados, nivel de IV, prima IV/HV, vol de la vol, phi del AR(1), beta y correlación con el VIX, frecuencia de saltos de IV, filas por año, spread relativo, % de bid cero y log del strike mediano. KMeans con k de 2 a 8, silueta máxima en k=2 (0.35, líquidas contra ilíquidas) y entre 3 y 6 el mejor es k=3 (0.23). Coincidencia con Ward ARI 0.60

![Clusters](../figures/eda/vars/clu_kmeans.png)

| Cluster | Acciones | IV mediana | Prima log(IV/HV) | Vol de la vol | Beta con VIX | Saltos de IV | Spread rel. | Bid cero | Skew 25d (muestra) | Perfil |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 727 | 0.30 | 0.09 | 0.078 | 0.38 | 5.5% | 0.19 | 17% | **0.118** | grandes y líquidas, siguen al VIX (corr 0.70), skew empinado como el índice |
| 0 | 548 | 0.49 | 0.10 | 0.092 | 0.28 | 8.3% | 0.26 | 13% | 0.068 | volátiles de precio bajo, skew más plano |
| 2 | 609 | 0.40 | **0.19** | **0.180** | 0.29 | **26.6%** | **0.53** | **30%** | 0.088 | ilíquidas, IV ruidosa (phi 0.76), prima alta, plazo invertido |

Cruce con `info` (`clu_por_sector.csv`, `clu_por_tamano.csv`). El tamaño se asocia fuerte con el cluster (V de Cramér 0.48), el cluster 1 junta 110 de las 117 acciones de más de 100B y el 2 tiene 232 de las 363 de menos de 2B y 142 de las 328 sin info (tickers que ya no cotizan). El sector se asocia menos (0.27), el cluster 2 concentra Financial Services y Real Estate (bancos regionales y REITs con opciones poco operadas) y el 0 Technology y Consumer Cyclical

Las variables que más separan son la frecuencia de saltos (ε² 0.63), la vol de la vol (0.62), el spread relativo (0.58) y la persistencia (0.56). La silueta baja indica un continuo más que grupos nítidos, el eje principal es liquidez y calidad de la cotización. Para el modelo no conviene usar el cluster como categórica sino estas variables continuas por acción (calculadas solo con historia previa)

## Implicancias para el modelo

**Features que prometen** (todas con la cotización anterior, sufijo `_prev` o `_lagN`)

- Moneyness, log(K/S) o estandarizada por IV ATM raíz(T), y raíz de T. Son la base de la sonrisa
- IV propia del contrato en la fecha anterior (R² 0.75 sola) y la superficie anterior resumida en nivel ATM, skew 25d, curvatura y pendiente de plazo (los 3 componentes del PCA)
- log(IV/HV) y HV de la acción. La IV pronostica la vol realizada mejor que la HV pero con sesgo, la combinación da R² 0.66 contra 0.61. Esa prima es la "cara o barata"
- Variables de reversión, cambio de IV de la fecha anterior, IV contra su media de 60 días, posición en el rango anual (iv_year_high e iv_year_low)
- Separación en días desde la cotización anterior, por el cambio de frecuencia
- Contexto de mercado, log VIX y pendiente log(VXV/VIX). Una tasa (dgs3mo) alcanza
- Por acción, liquidez (spread relativo mediano, % bid cero, paso de strikes relativo), vol de la vol y frecuencia de saltos, calculadas con historia previa
- Externas que valen la pena, calendario de reportes de ganancias (la huella es clara y trimestral), sector (de `info`) y tamaño medido con historia, no la capitalización actual

**Lo que sobra o es peligroso**

- Griegas como features, se reconstruyen con R² 0.94 a 0.99 y además vienen de la IV del mismo día
- hv_week_ago e iv_week_ago junto con current (VIF mayor a 10), quedarse con current y un cambio si hace falta
- hv_month_ago e iv_month_ago, faltan desde 2024
- dgs1mo, dgs6mo, dgs1 y log VXV en nivel, colineales
- strike y spot en dólares, reemplazar por K/S y log spot
- act_symbol one hot, día de la semana, mes y año como categóricas
- `vol`, bid, ask, mid y griegas del mismo día, la auditoría de leakage ya las prohíbe. Si se decide permitir el precio de mercado del mismo día, la IV del mismo día explica casi todo y el modelo pasa a ser "mercado más corrección"

**Transformaciones**

- log para precios, volatilidades, VIX, spread y griegas que se usen como descriptores. Para modelos lineales o redes, Yeo-Johnson deja todo con asimetría menor a 0.8. Para árboles no hace falta
- Filtrar o marcar bid cero (15.6%), vol no positiva o mayor a 3 (1%) y DTE no positivo (1.1%) antes de calcular cualquier estadístico
- Trabajar en unidades adimensionales (dividir por S) para que acciones de 5 y de 3000 dólares sean comparables

## Decisiones propuestas

1. Features de volatilidad en log y de precio relativas al spot (mid/S, K/S), sin griegas como inputs
2. Superficie de la fecha anterior resumida en nivel ATM a 30 días, skew 25d, curvatura y pendiente 30 a 45 días, más la IV propia del contrato de la fecha anterior
3. act_symbol fuera como categórica, reemplazada por atributos de la acción calculados con historia previa
4. Una sola tasa (dgs3mo) y log VIX más log(VXV/VIX)
5. Descartar hv_month_ago e iv_month_ago, y hv_week_ago e iv_week_ago en favor de current más cambios
6. Sector one hot desde `info` y tamaño con historia de Yahoo, sin usar el indicador de "sin info" como feature
7. Agregar la separación en días desde la cotización anterior y, como mejora, el calendario de reportes
8. No usar día, mes ni año como features, el año sirve para validar estabilidad por régimen
9. Reportar resultados por régimen de VIX (menor a 15, 15 a 20, 20 a 30, mayor a 30) y por período, la sonrisa y el skew cambian con el régimen

## Nota sobre `info`

`info` llegó durante el EDA y está incorporado en categóricas, superficie y clusters. Dos cuidados. Es una foto de hoy (capitalización, sector y beta actuales), usarla como feature histórica es anacrónico, el tamaño de 2020 no es el de hoy, conviene reemplazar la capitalización por una medida con historia (precio por acciones o volumen en dólares de Yahoo con rezago) y dejar sector como atributo estable. Y falta en 22% de las acciones (520 sin sector), casi todas las que dejaron de cotizar, así que "sin info" es en sí una señal de supervivencia y no debe usarse como feature sin pensarlo (anticipa que la acción va a desaparecer)

## Reproducir

```
.venv/Scripts/python scripts/eda/vars_numericas.py
.venv/Scripts/python scripts/eda/vars_categoricas.py
.venv/Scripts/python scripts/eda/vars_correlaciones.py
.venv/Scripts/python scripts/eda/vars_superficie.py
.venv/Scripts/python scripts/eda/vars_dinamica.py
.venv/Scripts/python scripts/eda/vars_clusters.py      # despues de vars_superficie, usa su resumen
```

La muestra y los resúmenes intermedios se cachean en el temporal del sistema (`opciones_eda_vars`), la primera corrida los arma
