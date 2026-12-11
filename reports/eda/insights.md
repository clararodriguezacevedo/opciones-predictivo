# EDA fase 3, insights para el modelo y la presentación

Preguntas nuevas sobre el juez (`pago_desc / S`) que no estaban en [senal.md](senal.md). Cada sección tiene el número, el IC por bloques de vencimiento, la estabilidad entre años y qué implica para el modelo. Al final, la tabla de features nuevas y los 5 insights para la presentación

## Datos y alcance

- **Universo decidido**, limpio, DTE 7 a 60, abs(log K/S) hasta 0.30, mid de al menos 0.10. Las excepciones se aclaran (plazo corto usa DTE 1 a 60)
- **Solo vencimientos hasta 2025-06-30.** Nada de lo que sigue mira el test (desde 2025-07-01)
- **Base completa** para persistencia por acción, grupos, paridad y crisis. Una pasada por el panel (`ins_base.py`, 2 minutos) deja sumas por acción, fecha, vencimiento y tipo (8.0 M celdas, 83.7 M filas del universo) y la paridad put-call por acción, fecha y vencimiento (4.1 M)
- **Muestra de 4%** de `senal_base` (semilla 42 por mes) para calendario, plazo corto, superficie, microestructura, calls y puts, interacciones e importancia. En el universo y hasta el corte son 2.23 M filas (`ins_features.py` les agrega la superficie anterior, historia de la acción, paridad anterior y la persistencia)
- "Precio sobre pago" es precio total sobre pago total del grupo (mayor a 1 es caro). IC 95% por bootstrap de bloques de vencimiento (300 a 1000 remuestreos). Residuos `res_m = (pago - mid)/S` y `res_bs = (pago - bs_hv)/S`
- Scripts `scripts/eda/ins_*.py`, runs `eda_ins_*` en `runs/`, tablas y figuras en `reports/figures/eda/insights/`

## 1. ¿La sobreprima es persistente por acción?

Target encoding temporal. Para cada acción y fecha, precio sobre pago de la acción en los vencimientos **cumplidos antes de la fecha** (ventanas de 6 y 12 meses por fecha de vencimiento), encogido hacia el ratio global de la misma ventana con un previo de α vencimientos típicos de una acción (α 0, 1, 3, 10). Se mide contra el precio sobre pago futuro de las celdas de esa acción (`pers_resumen.csv`, `pers_quintiles.csv`)

![Persistencia](../figures/eda/insights/pers_quintiles.png)

| Encoding (12 meses, α 3) | Q1 | Q5 | Q5/Q1 | Años con Q5 > Q1 | Spearman celda contra res |
|---|---|---|---|---|---|
| mercado, todas las opciones | 1.025 [1.007, 1.039] | 1.056 [1.032, 1.071] | 1.030 | 6 de 7 | -0.002 [-0.016, 0.013] |
| mercado, solo OTM | 1.025 | 1.048 | 1.023 | 5 de 7 | +0.021 [0.011, 0.033] |
| BS con HV (contra res de BS) | 1.017 | 0.995 | 0.978 | **0 de 7** | +0.043 [0.020, 0.069] |

- **Sí persiste, pero poco.** Los quintiles del ratio histórico ordenan el futuro de forma monótona (1.025, 1.029, 1.030, 1.042, 1.056), 3 puntos de sobreprima entre extremos. Sin encoger y con 12 meses el salto es algo mayor (1.026 a 1.062). 12 meses le gana a 6 meses en todas las α, el encogimiento casi no cambia nada (las acciones tienen muchos vencimientos)
- El Spearman por celda queda en cero porque el residuo en unidades de spot lo dominan las ITM, donde no hay sobreprima. La persistencia es de nivel de precio, se ve en el ratio y no en el error cuadrático
- Dentro de quintiles de IV ATM anterior el Spearman sigue entre -0.003 y +0.012 (`pers_control_iv.csv`), no es solo "acciones volátiles son caras"
- **El sesgo de BS con HV revierte** en vez de persistir. Las acciones donde BS cobró de más el año anterior quedan baratas para BS al siguiente, los 7 años. Es la memoria de la HV, después de un salto la HV queda alta y luego baja (ver sección 5)

**Implica.** `enc_mid_12m` entra como feature de prioridad media para la lectura de cara o barata (importancia contra el mercado 0.32% del ECM [0.12, 0.56], sobre las sombras, sección 10). No reemplaza a `act_symbol`, que se descartó, sino que es su versión sin leakage. Para el residuo de BS su aporte es chico (0.12%, IC toca cero)

## 2. ¿Y por grupos? (sector, tamaño, saltos, spread)

Igual que la 1, con el ratio histórico de 12 meses del grupo de la acción en la fecha (tamaño, saltos y spread ATM en quintiles dentro de la fecha con datos previos)

| Encoding de grupo | Q1 | Q5 | Q5/Q1 | Años con Q5 > Q1 |
|---|---|---|---|---|
| spread ATM anterior | 1.020 [1.005, 1.031] | **1.080** [1.057, 1.097] | **1.059** | **7 de 7** |
| tamaño (volumen en dólares) | 1.021 | 1.067 | 1.045 | 6 de 7 |
| sector | 1.026 | 1.046 | 1.020 | 7 de 7 |
| frecuencia de saltos | 1.028 | 1.032 | 1.004 | 4 de 7 |
| acción (sección 1) | 1.025 | 1.056 | 1.030 | 6 de 7 |

- **La liquidez ordena mejor que la propia acción.** El quintil de spread ATM separa 6 puntos de sobreprima, todos los años. El tamaño viene segundo. El sector suma poco (2 puntos) y los saltos nada
- Los clusters de variables.md se calcularon con toda la historia y no tienen asignación ex ante, se usaron sus variables definitorias (saltos y spread) en su lugar. Coincide con lo que decía variables.md, el eje es liquidez

**Implica.** Spread ATM anterior y tamaño como continuas, alcanza (el encoding por grupo no agrega sobre la variable misma). Sector solo si se quiere, con encoding temporal y no one hot

## 3. Fin de semana y calendario

**¿El mercado cobra los días sin rueda?** Se tomaron pares de cotizaciones del mismo contrato cerca del dinero (la actual y la anterior, `iv_prev`). La caída de la varianza implícita total (IV² por plazo) entre viernes y lunes se compara con la de dos ruedas entre semana. Si un día sin rueda vale w de uno hábil, el tiempo efectivo es ruedas + w por días sin rueda, y w es el que iguala la caída no explicada en los dos tipos de par (`cal_peso_curva.csv`, 112 mil pares viernes a lunes y 240 mil entre semana)

![Peso del fin de semana](../figures/eda/insights/cal_peso_fin_de_semana.png)

- **Un día de fin de semana o feriado vale 0.20 de un día hábil** (IC 0.13 a 0.26). El mercado cobra el theta del fin de semana casi todo antes del viernes. Por año, 0.02 a 0.25 salvo 2020 (0.55, fines de semana con noticias del COVID). 2019 no tiene pares (la fuente era semanal)
- Consistente con eso, a igual cantidad de ruedas hasta el vencimiento la IV de los lunes es mayor que la de los viernes (0.486 contra 0.468 con 5 a 10 ruedas), es el artefacto de anualizar con días corridos
- **Pero contra el pago no cambia nada.** BS con HV en tiempo hábil (ruedas / 252) en vez de corrido tiene ECM 0.08% peor (IC -0.15% a -0.01%), y viernes contra lunes con igual DTE hábil el mercado cobra lo mismo (1.022 contra 1.024 con 5 a 10 ruedas, IC superpuestos). La fracción de días sin rueda en la vida de la opción tiene Spearman -0.033 [-0.045, -0.021] con el residuo de BS y -0.014 con el del mercado
- No hay efecto día de la semana en la sobreprima (1.031 a 1.037 entre días)

**Implica.** Usar el DTE hábil (o tiempo efectivo ruedas + 0.2 por días sin rueda) como feature de plazo es más fiel a cómo cotiza el mercado y es gratis, pero la ganancia esperada contra el pago es nula. Prioridad baja. Para la presentación es un buen dato de comprensión del mercado

## 4. Plazo corto, por qué el mercado pierde en la última semana

Muestra con DTE 1 a 60 (fuera del universo para DTE menor a 7), `corto_tramos.csv`

![Plazo corto](../figures/eda/insights/corto_tramos.png)

| Tramo | Mejora del ECM del mercado sobre BS con HV | Precio sobre pago, mercado | log(IV/vol realizada) mediano | Spread mediano |
|---|---|---|---|---|
| DTE 1 a 3 | **-14.6%** [-20.3, -10.1] | 1.027 | 1.48 | 31% |
| DTE 4 a 7 | -3.8% [-5.6, -2.3] | 1.027 | 0.83 | 31% |
| DTE 8 a 14 | 0.3% [-0.8, 1.2] | 1.024 | 0.40 | 19% |
| DTE 31 a 60 | 2.1% [0.6, 3.8] | 1.043 | 0.20 | 20% |

- **No es sobreprima, es ruido del medio.** En DTE 1 a 7 el mercado está casi justo en total (1.027) pero su error cuadrático es mayor. El 72% de la pérdida extra del mercado viene de las ITM sin reporte (`corto_contribucion.csv`), donde el precio es casi todo intrínseco y el medio de un spread de 22% agrega ruido que BS no tiene. Con spread mayor a 40% el mercado pierde 14.5%, con spread menor a 15% pierde 1.5% a 4.7% con IC que tocan cero
- **No son eventos.** Con un reporte en la vida de la opción el mercado gana (+1.4%, IC -2.4 a 4.2), sin reporte pierde 6.9%
- La IV de la última semana está inflada (log IV/vol realizada 1.48 en DTE 1 a 3), parte por la gamma (la vol realizada de 2 o 3 retornos es muy ruidosa) y parte por el piso de precio en ticks
- La señal log(IV/HV) contra el residuo de BS tiene el mismo signo en corto y en el universo (0.10 contra 0.19), pero contra el mercado cambia de signo (-0.08 contra 0.00)

**Implica.** No hace falta un modelo aparte. El universo ya deja afuera DTE menor a 7 y está bien, ahí el rival mercado no es un precio confiable. Si se extiende el universo, alcanza con DTE y spread como features, pero el rival mercado debería evaluarse ahí solo con spread chico

## 5. Crisis y cambios de régimen

Base completa del universo por fase (fecha de cotización), `crisis_fases.csv`, `crisis_rezago_hv.csv`

![Crisis](../figures/eda/insights/crisis_episodios.png)

| Episodio y fase | Vencimientos | Precio sobre pago, mercado | BS con HV | Mejora del ECM del mercado sobre BS |
|---|---|---|---|---|
| COVID, 60 días antes | 32 | 0.63 | 0.57 | 2.8% [1.6, 3.0] |
| COVID, durante (20-02 a 23-03) | 24 | 0.74 | 0.66 | 2.0% [0.3, 2.9] |
| COVID, 0 a 30 días después | 22 | 1.17 | **1.56** | **24.5%** [17.2, 29.0] |
| COVID, 30 a 90 días después | 33 | 1.10 | 1.23 | 9.5% [3.7, 13.3] |
| bajista 2022, durante | 134 | 1.03 | 1.00 | 0.0% [-0.5, 0.6] |
| aranceles 2025, durante | 11 | 1.01 | 0.97 | 0.8% [-1.0, 2.3] |
| aranceles 2025, 0 a 30 días después | 18 | 1.05 | **1.15** | 5.2% [1.8, 8.6] |

- **En el shock fallan los dos por igual.** Antes y durante el COVID los puts pagaron 2 a 3 veces lo que costaban y los dos rivales quedan en 0.57 a 0.74. Ningún modelo con información al cierre anticipa la caída
- **Después del shock falla BS con HV, y por un mes.** La HV pico llega 32 días después del VIX en 2020 y 36 en 2025 (la IV llega en 0 a 2 días). En ese mes BS con HV cobra 56% de más y el mercado 17%, sobre todo en puts (2.63 contra 2.00). La HV de 20 ruedas cae de golpe cuando el shock sale de la ventana (se ve como un escalón en mayo 2025)
- **El mercado se adapta en días.** La IV ATM mediana pierde la mitad de su suba en 19 días en 2020 y en 1 día en 2025, la HV tarda 28 y 8 días desde su pico, que ya viene un mes tarde
- **2022 no es crisis para este problema.** Una baja lenta, sin salto, con IV y HV juntas. Ninguno de los rivales se separa
- La sobreprima del mercado no sube en crisis, lo que sube es el error de BS

**Implica.** Para el modelo, las features que le dicen a BS "la HV está vieja" valen sobre todo después de un shock, log(IV ATM / HV) ya está y conviene agregar la diferencia entre HV corta y larga o el retorno absoluto máximo de los últimos 20 días (sale de la ventana de HV). Para la validación, el fold walk forward que contiene marzo a mayo de 2020 va a dominar la mejora sobre BS. Reportar la mejora por fold y la mediana de folds, no solo el pool, y mirar el anexo de estrés con test desde 2025-01-01 que incluye abril 2025. El test desde 2025-07-01 no tiene shock, así que la ventaja del modelo sobre BS en test va a ser la de régimen calmo

## 6. Estructura de plazo invertida y skew extremo

Superficie de la cotización anterior de la acción. Invertida es pendiente log(IV ATM larga / IV ATM corta) menor a cero (49% de las filas, la estructura es casi plana). Skew extremo es skew por encima del p90 de las 250 cotizaciones anteriores de la propia acción (11%). `sup_grupos.csv`

| Señal | Filas | Precio sobre pago, mercado | BS con HV | Mejora del mercado sobre BS |
|---|---|---|---|---|
| plazo normal | 991 mil | 1.029 [1.017, 1.038] | 1.009 | 1.6% [1.0, 2.4] |
| plazo invertido | 933 mil | 1.037 [1.014, 1.054] | 1.025 | 3.4% [2.1, 5.2] |
| plazo invertido, puts | 486 mil | 1.086 | 1.068 | 5.8% [2.8, 9.5] |
| skew normal | 1.76 M | 1.038 [1.029, 1.046] | 0.998 | 0.8% [-0.3, 1.8] |
| skew sobre su p90 | 213 mil | 1.031 [1.015, 1.046] | **1.079** | **4.7%** [2.9, 7.3] |
| skew sobre su p90, puts | 112 mil | 1.081 | **1.117** | **9.8%** [5.2, 15.2] |
| skew sobre su p90, OTM | 74 mil | 1.229 | **1.558** | 7.6% [-0.1, 14.3] |

- **Son señales contra BS, no contra el mercado.** Con skew extremo el mercado sigue cobrando lo mismo (1.031 contra 1.038) pero BS con HV pasa a cobrar 8% de más, 12% en puts. El skew extremo aparece después de una caída de la acción, cuando la HV recogió el salto y el mercado ya lo descuenta. Mismo mecanismo que la sección 5 a escala de una acción
- Plazo invertido, BS 1.025 contra 1.009 y el mercado gana el doble. El mercado es más caro con plazo invertido en 6 de 7 años, la diferencia es chica (1.037 contra 1.029)
- Continuas, skew relativo a su historia tiene Spearman -0.039 [-0.051, -0.029] con el residuo de BS y +0.007 con el del mercado. Pendiente de plazo +0.026 y +0.032

**Implica.** Agregar `skew_rel_hist` (skew anterior menos su p90 de 250 cotizaciones) y el indicador de plazo invertido. Ayudan a corregir a BS en los momentos donde la HV miente, no a ganarle al mercado

## 7. Microestructura, ¿cuánto de la sobreprima es que el medio no es un precio operable?

`micro_grupos.csv`, `micro_liquidas.csv`

![Bid y ask contra el pago](../figures/eda/insights/micro_bid_ask.png)

| Grupo | Ask (paga un comprador) | Medio | Bid (cobra un vendedor) | BS con HV |
|---|---|---|---|---|
| todo el universo | 1.156 | 1.034 | **0.912** [0.894, 0.924] | 1.003 |
| spread menor a 5% | 1.029 | 1.012 | 0.995 | 0.989 |
| spread 5 a 15% | 1.062 | 1.015 | 0.967 | 0.996 |
| spread 15 a 40% | 1.154 | 1.028 | 0.903 | 1.006 |
| spread mayor a 40% | 1.580 | 1.130 | 0.679 | 1.034 |
| medio de 0.10 a 0.50 dólares | 1.429 | 1.083 | 0.737 | 1.020 |
| medio mayor a 10 dólares | 1.088 | 1.019 | 0.951 | 1.001 |

- **La sobreprima de 3.4% del medio es la cuarta parte del medio spread** (12.2% del pago). Un vendedor real cobra el bid y recibe 91% de lo que la opción termina pagando, pierde. Un comprador real paga 116%. Las opciones "están caras" al medio pero nadie opera al medio
- **La sobreprima está casi toda en las ilíquidas.** Con spread hasta 15% el mercado cobra 0.96 a 1.02 en OTM y OTM lejos (contra 1.10 y 1.38 en todo el universo) y la ATM queda en 0.98. Solo las OTM muy lejos siguen caras (1.30) y ahí sí el bid supera al pago (1.24), vender las alas lejanas líquidas gana aun cruzando el spread
- El precio bajo es caro por el mismo canal, opciones de 0.10 a 3 dólares cobran 8% a 10% al medio. El tick mínimo hace que el medio de una opción barata esté sesgado hacia arriba

**Implica.** (a) Para la lectura de cara o barata, la comparación honesta es contra bid y ask, no contra el medio, y la estrategia en test tiene que reportarse cruzando el spread (ya decidido). (b) El modelo debería ver spread ATM anterior y el precio anterior del contrato (o su log relativo al spot), las dos explican la sobreprima mejor que cualquier variable de volatilidad. (c) Un rival "mercado líquido" (spread hasta 15%) es una referencia más justa para la presentación

## 8. Calls contra puts y paridad put-call

Spearman con IC por bloques por tipo, `callput_spearman.csv`

| Señal | res BS, calls | res BS, puts | res mercado, calls | res mercado, puts |
|---|---|---|---|---|
| log(IV/HV) anterior | 0.155 | **0.187** | -0.003 | 0.040 |
| log HV | -0.135 | -0.197 | -0.057 | -0.122 |
| log IV ATM anterior | -0.052 | -0.150 | -0.068 | **-0.162** |
| frecuencia de saltos | 0.024 | -0.161 | 0.058 | -0.128 |
| posición en la sonrisa | 0.054 | 0.127 | 0.011 | 0.088 |
| persistencia (`enc_otm_12m`) | -0.003 | 0.129 | -0.044 | 0.089 |
| suma de abs(rho) de 19 señales | 0.90 | **1.55** | 0.64 | **1.16** |

- **Hay más señal en los puts**, 1.7 a 1.8 veces la de los calls con los dos residuos. Varias señales cambian de signo entre tipos (frecuencia de saltos, posición en la sonrisa contra el mercado, persistencia), así que el tipo no es un desplazamiento sino una interacción. Confirma la sección 9, el árbol contra el mercado parte primero por tipo
- **Paridad put-call anterior** (IV call menos IV put del mismo strike, relativa, en la fecha anterior). Spearman por celda entre -0.034 y +0.013 y los quintiles no ordenan (calls 1.015, 0.992, 0.983, 0.981, 1.022 y puts 1.063 a 1.076 planos). Con q=0 la desviación de paridad mide sobre todo dividendos y costo de préstamo, no precio equivocado
- En la tabla de doble entrada, los puts están caros en todas las moneyness (ATM 1.075, OTM 1.475) y los calls justos (0.987 a 1.056)

**Implica.** `es_call` tiene que poder interactuar con las demás (árboles, o un modelo por tipo si se usa lineal). La paridad anterior no entra

## 9. Interacciones

Sondeo con HistGradientBoosting de sklearn (300 árboles, hoja mínima 500), 33 features ex ante más 6 sombras. Train 700 mil filas con vencimiento hasta 2023-12-31, validación 705 mil filas (145 vencimientos) cotizadas desde 2024-01-01 con vencimiento hasta 2025-06-30. Mejora del ECM sobre predecir la media de train, IC por bloques de vencimiento (`mod_interacciones.csv`)

| Modelo | Mejora sobre res de BS | Mejora sobre res del mercado |
|---|---|---|
| lineal (ridge, estandarizado, con indicadores de faltante) | 0.7% [-0.6, 1.9] | -0.4% [-1.6, 0.8] |
| aditivo (HGB con `interaction_cst` de a una feature) | **1.5%** [0.4, 2.6] | -0.5% [-1.6, 0.7] |
| HGB profundidad 3 | **1.7%** [0.4, 3.1] | -0.6% [-2.0, 0.8] |
| HGB completo | 1.0% [-0.7, 3.0] | -2.1% [-4.2, -0.4] |

- **Lo que importa es la no linealidad, no las interacciones.** Pasar de lineal a aditivo duplica la mejora, agregar interacciones libres empeora (completo sobre aditivo -0.5% contra BS, -1.6% contra el mercado), se sobreajusta a fechas de train. Interacciones de orden bajo (profundidad 3) empatan con el aditivo
- Árbol de profundidad 3 contra el residuo de BS (`mod_arboles.txt`). Primero log HV (más de 0.83 de HV, BS cobra de más), después log(IV ATM/HV) y el tipo. Contra el mercado parte por tipo, después frecuencia de saltos y nivel de IV, los puts de acciones con saltos e IV alta son los más caros (-5% del spot de residuo medio en la hoja)
- **En escala de precio la interacción moneyness por IV/HV es enorme** (`mod_doble_entrada.csv`, figura). En OTM el mercado pasa de 1.05 a 1.85 del quintil 1 al 5 de IV/HV y BS con HV de 1.72 a 0.48. En ITM los dos son planos (1.01 a 1.05). En pérdida cuadrática sobre pago/S no se nota porque las OTM pesan poco, pero para la lectura de cara o barata, que se hace en precio relativo, es la interacción central
- Plazo por reporte esperado, el reporte baja a BS de 1.01 a 0.98 en todos los plazos y sube al mercado (1.027 a 1.041), aditivo. Spread por tamaño, el spread domina en todos los tamaños (Q5 de spread 1.05 a 1.08), aditivo

![Moneyness por IV/HV](../figures/eda/insights/mod_mny_por_ivhv.png)

**Implica.** Un modelo aditivo no lineal (árboles poco profundos, o GAM, o boosting con `max_depth` 2 a 3 y regularización fuerte) es el punto de partida. El lineal no alcanza. Agregar explícita `otm * log_iv_hv_prev` y dejar que `es_call` interactúe. Si se pondera por tramo para valuar mejor las OTM (sugerido en senal.md), la interacción moneyness por IV/HV pasa a ser la más importante del modelo

## 10. Importancia por grupos

Mismo HGB completo, permutación conjunta de las features de cada grupo **por bloques de vencimiento** (cada vencimiento de validación recibe las features de otro vencimiento entero, así se prueban también las features que son constantes en la fecha), 3 repeticiones, aumento del ECM en validación con IC por bloques. Tres grupos sombra, dos features permutadas, dos ruidos por fila y dos ruidos por fecha (`mod_importancia_grupos.csv`)

![Importancia por grupos](../figures/eda/insights/mod_importancia_grupos.png)

| Grupo | Contra res de BS | Contra res del mercado |
|---|---|---|
| contrato (otm, raíz T, tipo, posición en la sonrisa) | **3.8%** [2.2, 5.5] | **3.3%** [1.7, 5.1] |
| vol relativa (IV/HV, IV ATM/HV, IV contra su media de 60 días) | **3.4%** [2.6, 4.4] | 0.55% [0.38, 0.74] |
| nivel de vol (IV ATM, HV) | 2.6% [1.7, 3.7] | 0.7% [-0.3, 1.6] |
| acción (tamaño, saltos, retorno de 20 días) | 1.4% [-0.0, 2.7] | 1.5% [-0.1, 2.9] |
| liquidez (spread ATM, bid cero, contratos) | 0.39% [0.02, 0.79] | 0.40% [-0.03, 0.88] |
| forma de la superficie (skew, curvatura, plazo) | 0.27% [0.18, 0.37] | 0.36% [0.24, 0.49] |
| persistencia por acción | 0.12% [-0.04, 0.29] | **0.32%** [0.12, 0.56] |
| reportes | 0.19% [0.01, 0.42] | 0.21% [-0.03, 0.51] |
| calendario (fracción de días sin rueda) | 0.19% [-0.43, 0.81] | 0.32% [-0.57, 1.23] |
| paridad anterior | 0.02% | 0.02% |
| sombra, ruido por fecha | 0.35% [-0.13, 0.77] | 0.31% [-0.30, 0.86] |
| sombra, permutada y ruido por fila | 0.00% a 0.01% | 0.00% |

- El piso de ruido de una feature de fecha es 0.3%, más alto que el de una de fila (0.01%). Calendario no le gana a la sombra de fecha, la paridad a ninguna
- Orden de familias contra BS, contrato, vol relativa, nivel de vol, acción, después liquidez, superficie y reportes. Contra el mercado, contrato y acción, después vol relativa y nivel, y en el fondo superficie, persistencia y liquidez. Ojo que el modelo completo no le gana a cero contra el mercado, la importancia dice qué usa, no que sirva

**Implica.** Priorizar las familias de contrato y volatilidad para ganarle a BS. Para ganarle al mercado lo único que pasa con IC fuera de cero y sobre las sombras es vol relativa, superficie y persistencia, todas chicas. Validar siempre con bloques de fecha, las features de fecha tienen un piso de sobreajuste 30 veces mayor

## Features nuevas recomendadas

Todas con información hasta la cotización anterior de la acción o vencimientos ya cumplidos. "Fuerza" es la mejor medida de su sección

| Feature | Definición exacta | Leakage | Fuerza de la señal | Estabilidad | Prioridad |
|---|---|---|---|---|---|
| `enc_mid_12m` | log del precio medio total sobre pago total de la acción en los vencimientos con `expiration < date` y `expiration >= date - 365`, sumas en el universo, encogido con previo de 3 vencimientos típicos hacia el ratio global de la misma ventana | solo vencimientos cumplidos antes de la fecha, con el hueco de 63 días el train nunca ve pagos del test | Q1 1.025 a Q5 1.056, importancia contra el mercado 0.32% [0.12, 0.56] | 6 de 7 años | media |
| `enc_otm_12m` | igual sobre las OTM (otm mayor a 0.03) | igual | Q5/Q1 1.023, rho en puts 0.13 | 5 de 7 | baja, redundante con la anterior |
| `skew_rel_hist` | skew anterior menos el p90 del skew de las 250 cotizaciones anteriores de la acción (mínimo 60) | rolling con `shift(1)` | BS 1.079 contra 0.998 con skew sobre p90, rho -0.039 con res BS | signo contra BS estable, contra el mercado 3 de 6 | media para BS |
| `plazo_invertido` | 1 si log(IV ATM del vencimiento más largo / IV ATM del más corto) de la cotización anterior es menor a 0 | anterior | mercado 3.4% mejor que BS contra 1.6% | 6 de 7 | baja |
| `otm_x_iv_hv` | `otm * log(iv_prev / hv)` | anterior | en OTM el precio sobre pago del mercado va de 1.05 a 1.85 por quintil de IV/HV | ver senal.md, log(IV/HV) 8 de 8 | alta si se usa un modelo aditivo o lineal |
| `log_mid_prev_s` | log del medio de la cotización anterior del contrato sobre el spot (o reconstruido con BS e `iv_prev`) | anterior, sufijo `_prev` | opciones de 0.10 a 3 dólares cobran 8% a 10% contra 2% las de más de 10 | todos los grupos | media |
| `spread_atm_prev` (ya candidata) | mediana del spread relativo con abs(moneyness_std) < 0.5 y bid positivo, cotización anterior | anterior | Q1 1.020 a Q5 1.080, la que más ordena la sobreprima | 7 de 7 | alta, confirmada |
| `log_dolar_vol` (ya candidata) | log del volumen en dólares medio de 60 ruedas de Yahoo, rezagado un día | rezagado | Q1 1.021 a Q5 1.067 | 6 de 7 | alta, confirmada |
| `hv_vieja` | log(HV de 10 ruedas / HV de 20 ruedas) o máximo retorno absoluto de las últimas 20 ruedas, rezagados un día | rezagado | no medida, sugerida por la sección 5 (BS cobra 56% de más el mes posterior al shock) | sin medir | media, probar |
| `dte_habil` | ruedas en (fecha, vencimiento] con el calendario de Yahoo, o tiempo efectivo ruedas + 0.2 por días sin rueda | conocida | rho -0.033 con res BS, ECM de BS sin cambio | peso del fin de semana menor a 0.6 todos los años | baja |

**No recomendadas.** Paridad put-call anterior (abs(rho) a lo sumo 0.034, quintiles planos, importancia en la sombra). Encoding de sector o de frecuencia de saltos (no agregan sobre la variable continua). Modelo aparte para DTE menor a 7 (el problema ahí es el rival, no el modelo)

## Decisiones propuestas

1. Familia de modelo, aditivo no lineal o boosting poco profundo con regularización fuerte. Evidencia, sección 9 (aditivo 1.5% y profundidad 3 1.7% contra 0.7% del lineal y 1.0% del completo sobre el residuo de BS)
2. Reportar el rival mercado también con spread hasta 15% y la lectura de cara o barata contra bid y ask. Evidencia, sección 7 (bid/pago 0.912, la sobreprima OTM desaparece en las líquidas)
3. Reportar la mejora sobre BS por fold y en el anexo de estrés, el fold de 2020 la va a dominar. Evidencia, sección 5 (24.5% en el mes posterior al COVID)
4. Mantener DTE menor a 7 fuera del universo. Evidencia, sección 4 (72% de la pérdida del mercado es ruido del medio en ITM)
5. Agregar `enc_mid_12m`, `skew_rel_hist`, `log_mid_prev_s`, `otm_x_iv_hv` y probar `hv_vieja`. Descartar la paridad

## Los 5 insights para la presentación

1. **Nadie opera al medio.** El mercado cobra 3.4% de más al medio, pero un vendedor real cobra el bid y recibe 91% de lo que la opción termina pagando, y un comprador paga 116%. La sobreprima es la cuarta parte del spread y casi desaparece en las opciones líquidas (OTM con spread hasta 15%, 0.96)
2. **BS con HV recuerda la crisis un mes de más.** La HV llega a su pico 32 a 36 días después del VIX. En el mes posterior al COVID BS cobró 56% de más y el mercado 17% (24.5% menos de error cuadrático para el mercado). Durante el shock fallan los dos por igual
3. **Un fin de semana vale 0.2 días.** Comparando viernes a lunes contra dos días de semana, el mercado descuenta un día sin rueda como 0.20 de uno hábil (IC 0.13 a 0.26). La IV de los lunes parece más alta solo porque se anualiza con días corridos
4. **Lo que el mercado ve y BS no, en un cuadro.** En opciones fuera del dinero, del quintil más bajo al más alto de IV/HV, BS pasa de cobrar 72% de más a cobrar la mitad (0.48), y el mercado de 1.05 a 1.85. En las ITM los dos son planos
5. **La sobreprima tiene memoria, pero la liquidez explica más.** Las acciones con opciones caras el último año siguen caras (1.025 a 1.056 entre quintiles, 6 de 7 años), pero el quintil de spread ATM separa el doble (1.020 a 1.080, 7 de 7 años)

## Reproducir

```
.venv/Scripts/python scripts/eda/senal_base.py         # si no está la cache de senal
.venv/Scripts/python scripts/eda/ins_base.py           # 2 minutos, celdas y paridad
.venv/Scripts/python scripts/eda/ins_calendario.py     # secciones 3 y 4
.venv/Scripts/python scripts/eda/ins_persistencia.py   # secciones 1, 2 y 8 (paridad), unos 15 minutos
.venv/Scripts/python scripts/eda/ins_crisis.py         # sección 5
.venv/Scripts/python scripts/eda/ins_features.py       # tabla de features de la muestra
.venv/Scripts/python scripts/eda/ins_senales.py        # secciones 6, 7 y 8
.venv/Scripts/python scripts/eda/ins_modelo.py         # secciones 9 y 10, unos 15 minutos
```
