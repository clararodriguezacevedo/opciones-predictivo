# EDA fase 2, juez, señales y diseño de la evaluación

Parte del EDA que mira el problema desde el juez (el pago real al vencimiento descontado). Cómo les va a los rivales, dónde están caras y baratas las opciones, qué target y pérdida usar, qué señales le ganan al ruido y cómo diseñar la partición y las métricas. Las reglas de limpieza y las features candidatas vienen de [calidad.md](calidad.md) y [variables.md](variables.md) y se respetan

## Datos y alcance

- **Base completa** del panel reconstruido (122.9 M filas, febrero 2019 a diciembre 2026), mes a mes, con vencimiento cumplido (119.5 M con pago). Todo lo de rivales, prima y estrategia sale de sumas agregadas sobre la base completa, no de una muestra
- **Filtro limpio** excluye bid cero, cruzadas, spot_discrepa, evento_corporativo y sin_vencer (99.9 M filas). La variante "todo" solo exige pago y spot y sirve de sensibilidad
- **Muestra reproducible** de 4% de las filas con pago (semilla 42 por mes, 4.6 M filas, 3.35 M en el universo propuesto) para calibración, target, señales y piso de ruido
- **Normalización.** Todo error y pago va dividido por el spot de la fecha (`y = pago_desc / S`), así una acción de 5 y una de 3000 dólares pesan igual. RMSE y MAE en % del spot
- **IC por bootstrap de bloques de vencimiento** (780 vencimientos en la base limpia, 1000 remuestreos). Todas las opciones que vencen el mismo día comparten el movimiento del mercado hasta ese día, el iid subestima mucho la incertidumbre. Sensibilidad con bloques por fecha de cotización
- Comparaciones pareadas con `stats.paired_compare` sobre el ECM por vencimiento (una unidad por vencimiento con al menos 50 contratos)
- Scripts `scripts/eda/senal_*.py` (`senal_base.py` arma la cache, después `rivales`, `prima`, `target`, `senales`, `estrategia`, `evaluacion`), runs `eda_senal_*` en `runs/`, tablas y figuras en `reports/figures/eda/senal/`

## Sin el período de test

Todo lo de este reporte usa la base completa, febrero 2019 a diciembre 2026, que incluye el test (vencimientos desde julio 2025). Para que las conclusiones de prima y estrategia no dependan del test se recalcularon con las mismas caches cortadas en vencimientos anteriores a 2025-07-01 (627 de 780 vencimientos, `SENAL_ANTES_TEST=1`, runs `eda_senal_*_antes_test`, tablas y figuras en `reports/figures/eda/senal_antes_test/`). Las conclusiones se sostienen

| Cifra | Base completa | Antes del test |
|---|---|---|
| Mercado contra BS con HV, mejora del ECM | 1.7% [1.1, 2.4] | 2.1% [1.1, 3.2] |
| Precio medio sobre pago, total | 1.031 [1.018, 1.041] | 1.030 [1.011, 1.043] |
| Puts OTM muy lejos, precio medio sobre pago | 3.70 [2.93, 4.65] | 4.27 [3.24, 5.50] |
| Largo y corto por deciles de IV de hoy sobre HV, al medio y cubierto | +1.18 [1.08, 1.28] | +1.12 [1.01, 1.23] |
| Ídem cruzando el spread, cubierto | -1.93 [-2.02, -1.82] | -1.92 [-2.04, -1.79] |
| Años con la estrategia al medio y cubierta positiva | 8 de 8 | 7 de 7 (2025 solo enero a junio) |

Son cifras descriptivas sobre el pago al medio. No hay backtest con capital, Sharpe ni drawdown, y cruzando el spread la estrategia pierde en todos los años

## Lo más importante

1. **El mercado le gana a BS con HV, pero por poco y no en todos lados.** Con los tres rivales en las mismas 80.6 M filas, el ECM del medio es 1.7% menor que el de BS con HV (IC 1.1% a 2.4%) y gana en 364 de 493 vencimientos (Wilcoxon p 8e-32, rank biserial -0.61). BS con IV anterior empata con el mercado (diferencia 0.02%, IC -0.01% a 0.06%). El R² de los tres contra el pago es 0.53 a 0.54
2. **BS con HV es insesgado en el agregado y el mercado cobra 3% de más.** Precio total sobre pago total 1.000 (IC 0.984 a 1.014) para BS con HV, 1.031 (1.018 a 1.041) para el medio. La sobreprima se concentra en los puts y en las opciones fuera del dinero (1.33 en OTM lejos, 2.07 en las más lejanas), los calls dentro y en el dinero están justos
3. **El residuo contra el mercado es casi todo ruido irreducible.** Simulando pagos con la vol realizada como vol verdadera, la varianza que ningún modelo puede bajar es 96% de la varianza de `(pago - mid)/S`. Ni un oráculo que conoce la vol realizada futura explica más de 4.3% de ese residuo. Para `pago/S` el R² máximo razonable es 0.52 y el mercado ya está en 0.48
4. **La volatilidad es un target mucho más limpio que el pago.** `log(rv/iv)` tiene R² máximo de 0.84 (ruido de estimar la vol con 20 retornos) contra 0.52 de `pago/S`. Sugiere un modelo que pronostique la vol efectiva y valúe con BS como alternativa o complemento
5. **Hay señal sobre el residuo de BS con HV, mucho menos sobre el del mercado.** Contra BS con HV, log(IV/HV) tiene Spearman 0.17 a 0.18, estable los 8 años. Contra el mercado, la señal más fuerte es el nivel de IV de la acción (-0.12, más vol implícita más cara) seguida de HV, plazo, tamaño y spread. Un HistGradientBoosting de sondeo llega a R² fuera de muestra de 1.7% sobre el residuo de BS y no le gana a predecir cero sobre el del mercado
6. **El VIX es una trampa.** Es la feature que más usa el sondeo, pero sacarla mejora el R² fuera de muestra (de -2.5% a -0.6% contra el mercado y de 1.4% a 1.7% contra BS). Identifica la fecha y el modelo memoriza el movimiento del mercado de esas fechas en train
7. **La estrategia ingenua tiene señal pero no paga el spread.** Comprar el decil de IV/HV más bajo y vender el más alto gana 0.93% del spot por par al medio (1.18% con cobertura delta, positivo los 8 años), pero cruzando el spread pierde 2.2%. Todos los deciles pierden si se compra, las opciones están caras en general y más cuanto más alta la IV relativa
8. **La evaluación tiene poder de sobra para BS, justo para el mercado.** Con test desde 2025-07-01 (144 vencimientos) se detecta una mejora de 0.7% a 1.9% del ECM de BS con HV y de 0.2% a 0.4% del ECM del mercado. La distancia observada entre BS con HV y el mercado es 1.6% a 1.8%

## 1. Rivales contra el pago real

### Global

`riv_global.csv`. Filas con los tres rivales definidos (BS con IV anterior exige cotización anterior del mismo contrato, por eso 80.6 M y no 99.9 M)

| Métrica | Mercado (medio) | BS con HV | BS con IV anterior |
|---|---|---|---|
| sesgo, precio total / pago total | 1.031 [1.018, 1.041] | **1.000** [0.984, 1.014] | 1.032 [1.019, 1.042] |
| RMSE (% del spot) | **8.60** [8.18, 9.14] | 8.68 [8.24, 9.22] | 8.61 [8.18, 9.14] |
| MAE (% del spot) | 5.22 | **5.14** | 5.21 |
| R² contra pago/S | 0.541 | 0.533 | 0.541 |
| mejora de ECM sobre BS con HV | 1.71% [1.15, 2.43] | 0 | 1.68% [1.12, 2.41] |
| pendiente de calibración | 0.989 [0.983, 0.994] | 0.979 [0.972, 0.985] | 0.986 [0.980, 0.991] |

- **Pareadas por vencimiento** (493 vencimientos). Mercado contra BS con HV, diferencia de ECM -1.06e-4 (IC -1.43e-4 a -0.78e-4), gana el mercado en 364 y pierde en 129. BS con IV anterior contra BS con HV casi idéntico (372 contra 121). Mercado contra BS con IV anterior, -0.03e-4 (IC -0.10e-4 a 0.05e-4), 277 contra 216, Wilcoxon p 0.004 pero con la diferencia media sin signo claro. Con bloques por fecha (1328) la conclusión es la misma y mercado contra IV anterior da p 0.2
- **El MAE ordena distinto que el ECM.** BS con HV tiene menor error absoluto porque acierta mejor la mediana (muchas opciones pagan cero y HV las valúa más baratas), pero el valor justo es una media, la métrica que importa es la cuadrática (ver sección 3)
- **Sensibilidad sin filtros.** Con todas las filas el medio de las opciones con bid cero es la mitad de un ask de relleno, el RMSE del mercado sube a 9.76 y su mejora sobre BS con HV pasa a -25% (IC -63% a 0%). En OTM muy lejos el mercado pierde 29% contra BS. Confirma que bid cero no se puede usar como precio del rival

![Sesgo por tramos](../figures/eda/senal/riv_sesgo_tramos.png)

![Mejora sobre BS con HV por tramos](../figures/eda/senal/riv_skill_tramos.png)

### Por tramos (base limpia)

| Tramo | Filas | Sesgo mercado | Sesgo BS HV | Mejora del mercado sobre BS HV |
|---|---|---|---|---|
| ITM profunda | 27.3 M | 1.016 | 1.000 | 0.7% [0.2, 1.2] |
| ITM | 13.1 M | 1.028 | 1.001 | 2.4% [1.8, 3.1] |
| ATM | 12.3 M | 1.043 | 0.985 | 3.7% [3.0, 4.5] |
| OTM | 12.2 M | 1.110 | 0.984 | 4.2% [3.2, 5.5] |
| OTM lejos | 10.7 M | 1.332 | 1.019 | 3.2% [1.9, 5.0] |
| OTM muy lejos | 5.0 M | 2.073 | 1.221 | 1.0% [-1.5, 4.3] |
| DTE 1 a 7 | 3.5 M | 1.033 | 1.001 | **-6.4%** [-7.5, -5.4] |
| DTE 8 a 14 | 11.0 M | 1.027 | 1.001 | 0.3% [-0.3, 0.9] |
| DTE 15 a 30 | 27.4 M | 1.026 | 0.997 | 1.5% [0.9, 2.3] |
| DTE 31 a 60 | 34.9 M | 1.03 a 1.04 | 1.00 | 1.8% a 2.2% |
| Call | 39.4 M | 0.993 | 0.968 | 0.8% [0.2, 1.5] |
| Put | 41.1 M | 1.073 | 1.036 | 3.0% [1.4, 4.9] |
| VIX menor a 15 | 13.0 M | 1.017 | 0.991 | 1.4% |
| VIX mayor a 30 | 5.2 M | 1.028 | 1.048 | 7.0% |
| 2020 | 7.8 M | 0.980 | 0.996 | 5.3% |
| 2021 | 9.0 M | 1.046 | 1.005 | 0.0% |
| 2025 y 2026 | 34.4 M | 1.031 a 1.033 | 0.986 a 1.003 | 1.1% a 1.2% |

- El mercado aporta sobre BS con HV donde la sonrisa importa (OTM y puts) y en crisis (VIX alto, 2020), cuando la HV llega tarde. En opciones de menos de una semana el mercado es peor que BS con HV, la IV de esos plazos está inflada (eventos, curvatura del tiempo) y el pago casi no se mueve
- Sector (`riv_por_sector.csv`), el mercado cobra de 0% (Technology, 1.003) a 5% (Real Estate 1.049, Utilities 1.047). BS con HV queda entre 0.985 y 1.017 en todos

### Calibración

![Calibración](../figures/eda/senal/riv_calibracion.png)

- Los tres rivales están calibrados en las opciones caras (deciles 5 a 10 sobre la diagonal). La diferencia está en las baratas. El decil más bajo del mercado cuesta 0.29% del spot y paga 0.20% (cobra 45% de más). El de BS con HV cuesta 0.045% y paga 0.25%, **subvalúa cinco veces** las opciones que la HV ve muy fuera del dinero, porque no tiene sonrisa ni colas
- Pendientes de calibración 0.98 a 0.99, los tres comprimen apenas el rango

## 2. Prima de volatilidad, dónde están caras y dónde baratas

"Caro" es precio medio total sobre pago total mayor a 1 (`prima_por_*.csv`). La prima de vol es la media de log(IV del medio / vol realizada hasta el vencimiento)

![Mapa](../figures/eda/senal/prima_mapa.png)

![Por tramos](../figures/eda/senal/prima_precio_pago_tramos.png)

| Dimensión | Más caras | Más justas o baratas |
|---|---|---|
| moneyness | OTM muy lejos 2.25 [2.02, 2.54], OTM lejos 1.35 | ITM profunda 1.013 [1.009, 1.017] |
| tipo y moneyness | puts OTM muy lejos 3.70 (4.27 antes del test), puts OTM lejos 1.71, puts OTM 1.28 | calls ITM, ATM y OTM 0.985 a 0.994 (IC incluyen 1) |
| plazo | todos 1.02 a 1.04, menos de 7 días con OTM a 2.4 y OTM muy lejos a 24 | |
| liquidez | spread mayor a 40% 1.117 [1.098, 1.134] | spread menor a 5% 1.005 [0.996, 1.013] |
| tamaño (volumen en dólares) | Q1 chicas 1.046 [1.030, 1.060] | Q5 grandes 1.018 [1.009, 1.026] |
| sector | Real Estate 1.044, Utilities 1.041, Financial 1.040 | Technology 0.999 [0.980, 1.017] |
| VIX | 15 a 30, 1.03 | menor a 15, 1.014 (IC incluye 1) |
| año | 2019, 2021, 2022, 2024 1.04 | 2020 0.98 (el COVID hizo pagar a los puts) |

- **Prima de vol.** La IV supera a la vol realizada hasta el vencimiento en 77% de los contratos, media de log(IV/rv) 0.33. Crece hacia las alas (0.46 en OTM muy lejos, 0.55 en ITM profunda) y explota en menos de 7 días (1.20, en parte porque la vol realizada de pocos días es ruidosa y en parte por el piso de IV cerca del vencimiento)
- **Prima de vol y precio no son lo mismo.** En ITM profunda log(IV/rv) es 0.55 pero el precio es casi justo, la IV de esas opciones está mal identificada (vega chica, dividendos, ejercicio anticipado) y casi no mueve el precio. La lectura de "cara o barata" tiene que hacerse en precio, no en IV
- **Reportes de ganancias.** Con un reporte inferido dentro de la vida de la opción el mercado cobra lo mismo (1.025 contra 1.029), lo anticipa bien. BS con HV en cambio queda barato (0.957 contra 1.019) y peor en OTM (0.72 a 0.76), la HV no ve el evento. El calendario estimado ex ante reproduce el mismo patrón para BS (0.974 contra 1.011). Es una señal para corregir BS, no para ganarle al mercado
- **En el tiempo.** El mercado está caro en 63% de los meses con IC que excluye 1 y barato en 5% (enero y febrero 2020, noviembre 2023, abril 2026). Spearman mensual de la sobreprima con el VIX -0.02, la prima no depende del nivel de miedo sino de que después pase algo. La prima de vol solo se vuelve negativa cuando llega el shock (febrero 2020, marzo 2025)

![Tiempo](../figures/eda/senal/prima_tiempo.png)

![Prima de vol por tramos](../figures/eda/senal/prima_vol_tramos.png)

## 3. Diseño del target

Universo propuesto en la muestra (3.35 M filas), `tgt_candidatos.csv`

| Candidato | Ceros | Asimetría | Curtosis exc. | Varianza en el 1% extremo | CV del desvío entre años | Comentario |
|---|---|---|---|---|---|---|
| pago/S | 42% | 7.0 | 872 | 22% | 0.17 | estable, ceros reales, cola por saltos |
| (pago - mid)/S | 0% | 16.3 | 3302 | 34% | 0.25 | media -0.003, signo negativo los 8 años |
| (pago - mid)/(S raíz T) | 0% | 13.3 | 2122 | 33% | 0.23 | igual que el anterior |
| pago/mid | 42% | 28.0 | 2005 | **80%** | 0.37 | dominado por opciones baratas que pagan mucho, descartado |
| log(rv/iv) | 0% | -0.5 | 2.6 | 15% | **0.08** | casi gaussiano y el más estable |

- pago/S tiene 42% de ceros y la mediana es cero en OTM (76% a 95% de ceros). Una pérdida que estima la mediana (MAE) aprende a predecir cero para todas las OTM, que es justo donde está la sobreprima. El ITM profunda aporta 59% de la varianza con 34% de las filas

### Piso de ruido

Para 300 mil contratos se simularon 200 precios al vencimiento con BS usando como vol verdadera la vol realizada hasta el vencimiento (o la IV del medio), con shocks normales o t de Student con 4 grados (`tgt_piso_ruido.csv`). La varianza condicional promedio es la parte que ningún modelo con información al cierre puede explicar

| Target | Var irreducible / var total (normal, vol realizada) | R² máximo | Con t4 | Con la IV como vol |
|---|---|---|---|---|
| pago/S | 0.48 | **0.52** | 0.23 | 0.32 |
| (pago - mid)/S | 0.96 | **0.04** | negativo | negativo |
| log(rv/iv) | 0.16 | **0.84** | 0.62 | 0.84 |

| Predictor | R² sobre pago/S | R² sobre (pago - mid)/S |
|---|---|---|
| mercado (medio) | 0.480 | 0 por construcción (-0.001) |
| BS con HV | 0.469 | -0.022 |
| BS con IV anterior | 0.479 | -0.002 |
| oráculo BS con la vol realizada futura | 0.502 | 0.043 |

- El oráculo que conoce la vol realizada llega a 0.50, muy cerca del techo simulado de 0.52, la simulación está bien calibrada. Los R² con colas t4 son un escenario pesimista, la vol realizada ya incorpora parte de las colas
- **Lectura.** Un modelo perfecto podría pasar de 0.48 (mercado) a 0.50 o 0.52 sobre pago/S. Medido en el residuo del mercado, lo explicable es a lo sumo 4%. Ganarle al mercado es posible pero chico, y hay que medirlo con muchas unidades (sección 6)

### Pérdida

Sondeo con HistGradientBoosting de sklearn y features ex ante simples (moneyness, plazo, tipo, log HV, log IV anterior, moneyness estandarizada con la IV anterior), train hasta 2023 (800 mil filas de la muestra), test desde 2025 (1.38 M), `tgt_perdidas.csv`. Es EDA, no el modelo

| Pérdida | ECM x 1e4 | Mejora sobre BS HV | Mejora sobre mercado | Precio total / pago total |
|---|---|---|---|---|
| cuadrática | 73.04 | 1.1% | 0.3% | 0.996 |
| Poisson | 73.08 | 1.1% | 0.3% | 0.996 |
| absoluta | 78.44 | -6.2% | -7.0% | **0.812** |
| BS con HV | 73.87 | 0 | -0.8% | 0.997 |
| mercado | 73.28 | 0.8% | 0 | 1.034 |

- Las pérdidas que estiman la media (cuadrática, Poisson, Tweedie) quedan insesgadas, la absoluta subvalúa 19% el total. Con siete features ex ante el sondeo ya queda 0.3% por encima del mercado en ECM, sin el 3% de sobreprima

## 4. Señales

Features candidatas de calidad.md y variables.md, todas con información de la fecha anterior salvo las de mercado (VIX del cierre) y las marcadas "mismo día". Residuos `res_mercado = (pago - mid)/S` y `res_bs_hv = (pago - bs_hv)/S`. Spearman con IC 95% por bloques de vencimiento (500 remuestreos sobre sumas de rangos por bloque), por año, información mutua (60 mil filas) y curvas por deciles. Sombras, cada feature permutada y desplazada media muestra en el tiempo, más 3 ruidos gaussianos por fila y 3 por fecha. El máximo |rho| de las sombras es 0.009 y el máximo extremo de sus IC 0.017, una señal "supera a las sombras" si todo su IC queda fuera de ese rango

![Spearman contra el mercado](../figures/eda/senal/sen_spearman_res_mercado.png)

![Spearman contra BS](../figures/eda/senal/sen_spearman_res_bs_hv.png)

### Contra el residuo del mercado (`sen_spearman_resumen.csv`)

| Señal | Spearman [IC 95%] | Años con el mismo signo | Lectura |
|---|---|---|---|
| log IV ATM de la fecha anterior | -0.117 [-0.123, -0.111] | 8 de 8 | más IV, más cara |
| log HV | -0.089 [-0.097, -0.083] | 8 de 8 | acciones volátiles más caras |
| log(mid/S), mismo día | -0.079 [-0.085, -0.073] | 8 de 8 | primas altas más caras |
| raíz de T | -0.073 [-0.079, -0.068] | 8 de 8 | plazo largo, más prima total |
| log volumen en dólares (tamaño) | +0.051 [0.045, 0.056] | 8 de 8 | grandes más justas |
| spread ATM anterior | -0.046 [-0.051, -0.042] | 8 de 8 | ilíquidas más caras |
| log(IV propia / IV ATM) anterior | +0.046 [0.037, 0.056] | 8 de 8 | no monótona, caras en los dos extremos |
| log VIX | -0.042 [-0.051, -0.033] | 8 de 8 | ver advertencia abajo |
| log contratos de la cadena | +0.035 [0.028, 0.042] | 8 de 8 | liquidez |
| skew anterior | +0.030 [0.025, 0.035] | 7 de 8 | |
| pendiente de plazo anterior | +0.030 [0.024, 0.036] | 8 de 8 | |
| reporte esperado (ex ante) | -0.030 [-0.034, -0.026] | 7 de 8 | |
| frecuencia de saltos | -0.030 [-0.037, -0.023] | 6 de 8 | |
| fracción de bid cero anterior | +0.029 [0.023, 0.034] | 8 de 8 | |
| IV ATM contra su media de 60 días | -0.028 [-0.034, -0.020] | 8 de 8 | reversión |
| pendiente del VIX | +0.023 | 8 de 8 | |
| días desde la cotización anterior | +0.022 | 8 de 8 | |
| spread del contrato, mismo día | +0.019 | 8 de 8 | |

No superan a las sombras o cambian de signo entre años es_call, moneyness estandarizada, log(IV/HV) anterior (0.014, 5 de 8), log(IV ATM / HV), retorno de 20 días, días desde el último reporte, curvatura, cambio de IV, sector y log(IV de hoy / HV) (0.000). Contra el mercado la prima IV/HV ya está en el precio

![Curvas contra el mercado](../figures/eda/senal/sen_curvas_res_mercado.png)

### Contra el residuo de BS con HV

| Señal | Spearman [IC 95%] | Años con el mismo signo |
|---|---|---|
| log(IV de hoy / HV), mismo día | +0.184 [0.171, 0.198] | 8 de 8 |
| log(IV anterior / HV) | +0.169 [0.155, 0.183] | 8 de 8 |
| log HV | -0.162 [-0.174, -0.150] | 8 de 8 |
| log(IV ATM anterior / HV) | +0.125 [0.113, 0.137] | 8 de 8 |
| log IV ATM anterior | -0.097 [-0.108, -0.086] | 8 de 8 |
| log(IV propia / IV ATM) anterior | +0.090 [0.079, 0.101] | 8 de 8 |
| raíz de T | -0.060 | 8 de 8 |
| frecuencia de saltos | -0.057 | 8 de 8 |
| curvatura anterior | -0.053 | 8 de 8 |
| spread del contrato, mismo día | +0.047 | 8 de 8 |
| log VIX | -0.042 | 6 de 8 |
| IV ATM contra su media de 60 días | +0.040 | 8 de 8 |
| fracción de bid cero anterior | +0.040 | 8 de 8 |
| moneyness con signo (otm) | +0.029 | 8 de 8 |
| días desde el último reporte | +0.025 | 7 de 7 |

- Contra BS la señal es la que se esperaba, la IV sabe algo que la HV no (Spearman 0.17 estable). Es lo que hace que BS con IV anterior le gane a BS con HV por 1.7%

![Estabilidad anual](../figures/eda/senal/sen_estabilidad_anual.png)

### Sondeo con HistGradientBoosting

Train con 700 mil filas de 2019 a 2023, test todas las filas de la muestra desde 2025 (1.38 M), 300 árboles, hoja mínima 500. Permutation importance en 150 mil filas del test, con las sombras dentro del modelo (`sen_importancia_hgb.csv`)

| Residuo | Conjunto | R² en test |
|---|---|---|
| mercado | ex ante | -0.025 |
| mercado | ex ante sin VIX | -0.006 |
| mercado | ex ante más mismo día | -0.002 |
| BS con HV | ex ante | 0.014 |
| BS con HV | ex ante sin VIX | **0.017** |
| BS con HV | ex ante más mismo día | 0.015 |

(predecir cero da -0.001 contra el mercado y 0.000 contra BS)

- Sin VIX las features con importancia sobre la máxima sombra (0.0004 contra BS, 0.0015 contra el mercado) son log HV, es_call, frecuencia de saltos, fracción de bid cero, log IV ATM, log(IV/HV), plazo, log(IV ATM / HV), tamaño de la cadena, pendiente de plazo y skew. Contra el mercado, es_call, frecuencia de saltos, fracción de bid cero, skew, log IV ATM, plazo, tamaño de la cadena, log HV y spread ATM
- **El VIX y su pendiente son las de mayor importancia por permutación (14% a 19% del ECM) y a la vez empeoran el test.** Son constantes dentro de cada fecha, el árbol las usa para recordar el resultado de cada fecha de train (el mercado subió o bajó). Cualquier feature de mercado tiene que entrar con regularización fuerte o como interacción con features del contrato, y validarse con bloques temporales
- El techo de la sección 3 (4% sobre el residuo del mercado) y estos números cuentan la misma historia. Un modelo de pago/S con MSE va a ganarle a BS con HV con margen y al mercado por décimas

![Importancia](../figures/eda/senal/sen_importancia_hgb.png)

## 5. Estrategia ingenua

Universo limpio, DTE 7 a 60, |otm| hasta 0.30, mid de al menos 0.10. Dentro de cada fecha se ordenan los contratos por log(IV/HV) (de hoy, conocida al operar al cierre, o de la cotización anterior). P&L por contrato en % del spot, comprar al medio o al ask, vender al medio o al bid, y cobertura estática con la delta de la fuente al abrir (`est_*.csv`)

![Deciles](../figures/eda/senal/est_deciles.png)

- **Comprar pierde en todos los deciles.** Con IV de hoy, del decil 1 (IV baja respecto de HV) al 10, el P&L de comprar al medio va de -0.14% a -1.07% del spot, o de -2.0% a -6.9% de la prima. La curva es monótona, la señal ordena bien
- **Largo D1 corto D10**

| Variante | IV de hoy / HV | IV anterior / HV |
|---|---|---|
| al medio | +0.93 [0.79, 1.08] | +0.45 [0.28, 0.62] |
| al medio, cubierto en delta | +1.18 [1.08, 1.28] | +0.66 [0.57, 0.75] |
| cruzando el spread | -2.17 [-2.33, -2.01] | -2.61 [-2.79, -2.42] |
| cruzando el spread, cubierto | -1.93 [-2.02, -1.82] | -2.40 [-2.50, -2.30] |
| solo vender D10 al medio | +1.07 [0.98, 1.15] | +0.72 [0.61, 0.81] |
| solo vender D10 al bid, cubierto | -1.10 [-1.20, -1.02] | -1.37 [-1.49, -1.30] |

- Al medio y cubierta es positiva los 8 años (de +0.53 en 2019 a +1.44 en 2025 con IV de hoy), y los 7 años anteriores al test si se corta en junio 2025. La de IV anterior pierde fuerza y en 2020 su IC incluye cero
- **El spread se come todo.** El medio spread de estas opciones vale más que la sobreprima. Para la pregunta "cara o barata" esto significa que el valor del modelo está en el ordenamiento y en los tramos de spread chico, y que el backtest tiene que reportarse siempre al medio y cruzando el spread

![Por año](../figures/eda/senal/est_anual.png)

## 6. Diseño de la evaluación

### Plazo y hueco

`eva_dte.csv`. DTE mediana 28 a 30, p90 56 a 58, p99 67 a 70 en todos los años. Máximo 98 a 182 (raros). Más de 60 días es 5% a 7% de las filas y menos de 7 días 4% a 5% desde 2020

- Con el universo DTE de 7 a 60, **`gap_days` = 63** (60 más un margen de fines de semana). Ningún pago de train termina dentro del período de test

### Embudo de filtros (`eva_embudo.csv`)

| Etapa | Filas | % del panel |
|---|---|---|
| panel | 122.9 M | 100 |
| con pago al vencimiento | 119.5 M | 97.3 |
| limpio | 99.9 M | 81.3 |
| DTE 7 a 60 | 90.3 M | 73.5 |
| abs(otm) hasta 0.30 | 84.9 M | 69.1 |
| mid de al menos 0.05 | 84.5 M | 68.8 |
| **mid de al menos 0.10 (universo propuesto)** | **83.7 M** | **68.1** |
| con IV anterior (para el rival BS con IV anterior) | 70.2 M | 57.1 |

El corte de moneyness casi no saca filas (la cadena ya es angosta) y el de precio mínimo tampoco, una vez que se excluye bid cero

![Embudo](../figures/eda/senal/eva_embudo.png)

### Ventanas de test

| test_start | Fin de train (con hueco de 63 días) | Filas train | Filas test | Vencimientos en test | Días con VIX mayor a 30 en test |
|---|---|---|---|---|---|
| 2025-01-01 | 2024-10-30 | 45.6 M | 34.4 M | 173 | 15 |
| **2025-07-01** | 2025-04-29 | 53.0 M | 26.6 M | 144 | 3 |
| 2026-01-01 | 2025-10-30 | 61.2 M | 17.6 M | 115 | 3 |

- Propuesta **`test_start` = 2025-07-01**. Deja 16 meses de test con vencimiento cumplido hasta noviembre 2026, el train ve la crisis de abril 2025 y empieza a ver la frecuencia diaria (la fuente pasa de lunes, miércoles y viernes a diaria en 2025). Contra, el test casi no tiene VIX mayor a 30, reportar aparte el anexo con test desde 2025-01-01 como prueba de estrés
- **Walk forward** para selección de modelos, 6 folds de validación semestrales de 2022-01 a 2024-12, cada uno entrenando con todo lo anterior al inicio menos 63 días (17 M a 41 M filas de train, 4.5 M a 6.2 M de validación, 33 a 38 vencimientos por fold, `eva_walk_forward.csv`). Un séptimo fold de enero a abril 2025 sirve de validación final antes del test

### Tamaño efectivo de muestra

`eva_n_efectivo.csv`. Efecto de diseño de la media del ECM (varianza con bloques sobre varianza iid)

| Bloque | Bloques | Efecto de diseño (muestra 4%) |
|---|---|---|
| acción y vencimiento | 224 mil | 2.6 |
| fecha de cotización | 1328 | 1.9 |
| vencimiento | 583 | 4.0 |
| mes de vencimiento | 94 | 5.6 |

En la base completa por vencimiento el efecto de diseño es 86 a 89, los 68.7 M de filas del universo equivalen a unas **780 mil observaciones independientes**. Cada contrato extra de la misma acción y vencimiento aporta poco, la unidad de inferencia es el vencimiento

### Poder estadístico

`stats.mde_paired` sobre la diferencia de ECM por vencimiento entre rivales, alfa 0.05 y potencia 0.8, con el ruido de 2025 en adelante (`eva_poder.csv`)

| Comparación | Diferencia observada | MDE con test desde 2025-07 (144 venc.) | MDE en escala log | MDE con 52 vencimientos |
|---|---|---|---|---|
| BS con IV anterior contra BS con HV | -1.5% | 0.66% | 1.9% | 1.1% / 3.2% |
| mercado contra BS con HV | -1.6% | 0.65% | 2.0% | 1.1% / 3.4% |
| mercado contra BS con IV anterior | -0.1% | 0.17% | 0.39% | 0.28% / 0.64% |

- Con el test propuesto alcanza para detectar mejoras de 2% sobre BS con HV con holgura, y de 0.4% sobre el mercado. El sondeo de la sección 3 da 0.3% sobre el mercado, en el borde. Para afirmar que el modelo le gana al mercado hay que juntar el test con la validación walk forward o reportar la comparación por tramos donde la sobreprima es mayor (puts, OTM, ilíquidas)

## Decisiones propuestas

1. **Juez y rival principal.** Pago descontado sobre spot. Rivales en las mismas filas, BS con HV (baseline), BS con IV anterior y mercado (solo con bid positivo, nunca el medio de bid cero)
2. **Target** `pago_desc / spot` con **pérdida cuadrática** (o Poisson o Tweedie, que también estiman la media y respetan que el pago no es negativo). Nunca MAE, subvalúa 19%. Como variante, modelar `log(rv/iv)` o una vol efectiva y valuar con BS, el target es 4 veces menos ruidoso. El residuo `(pago - mid)/S` no conviene como target, 96% de su varianza es irreducible, pero es la métrica para comparar contra el mercado
3. **Universo** limpio, DTE 7 a 60, abs(log K/S) hasta 0.30, mid de al menos 0.10 (83.7 M filas, 68% del panel). Bid cero y DTE menor a 7 fuera del entrenamiento y reportados aparte
4. **Partición** `test_start` 2025-07-01, `gap_days` 63, walk forward con 6 folds semestrales 2022 a 2024 más un fold enero a abril 2025. Anexo de estrés con test desde 2025-01-01
5. **Métricas** ECM de pago/S (y RMSE en % del spot) con mejora relativa sobre cada rival, sesgo precio total sobre pago total, calibración por deciles, todo con IC por bloques de vencimiento y comparación pareada por vencimiento (`stats.paired_compare`). Reportar por moneyness, tipo, plazo, VIX y spread. El MAE solo como descriptivo
6. **Estrategia en test** al medio y cruzando el spread, con y sin cobertura delta, por deciles de (precio de mercado menos predicción)
7. **Features** en orden de evidencia, log(IV/HV) y nivel de IV de la superficie anterior, log HV, moneyness con signo y plazo, posición en la sonrisa (IV propia sobre ATM), frecuencia de saltos, liquidez (spread ATM, fracción de bid cero, tamaño de la cadena), tamaño de la acción, skew y pendiente de plazo, reversión de la IV (contra su media de 60 días), calendario de reportes. Sector no aporta. VIX solo con regularización o en interacción y validado en bloques temporales
8. **Mismo día.** log(IV de hoy / HV) suma poco sobre su versión anterior contra BS (0.184 contra 0.169) y nada contra el mercado. No vale la pena abrir la auditoría de leakage para el precio del mismo día salvo para la estrategia, donde el precio al que se opera se conoce

## Implicancias para el modelo

- La meta realista, en el universo propuesto, es pasar de R² 0.47 (BS con HV) hacia el techo simulado de 0.50 a 0.52 (el mercado está en 0.48), es decir capturar casi todo lo que captura el mercado sin la sobreprima. Ganarle a BS con HV en ECM por 2% o más es alcanzable y detectable. Ganarle al mercado es posible solo por décimas de punto y exige reportar el resultado con su IC
- Lo que el mercado hace mejor que BS con HV es la sonrisa (puts y OTM), los eventos (reportes) y las crisis. Lo que hace peor es cobrar 3% de más, sobre todo en opciones baratas, ilíquidas y de acciones chicas. El modelo puede ganar por los dos lados
- Pesos. Con pago/S el ITM profunda domina la pérdida (59% de la varianza). Si interesa la valuación de OTM conviene ponderar por tramo o agregar una pérdida relativa al precio como métrica secundaria
- Validar siempre con bloques temporales, las señales de fecha se sobreajustan

## Reproducir

```
.venv/Scripts/python scripts/eda/senal_base.py         # pasada completa por el panel, unos 11 minutos, cache en %TEMP%/opciones_eda_senal
.venv/Scripts/python scripts/eda/senal_rivales.py
.venv/Scripts/python scripts/eda/senal_prima.py
.venv/Scripts/python scripts/eda/senal_estrategia.py
.venv/Scripts/python scripts/eda/senal_evaluacion.py
.venv/Scripts/python scripts/eda/senal_target.py
.venv/Scripts/python scripts/eda/senal_senales.py      # unos 13 minutos
```
