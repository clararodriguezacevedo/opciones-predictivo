# Análisis exploratorio

Síntesis del EDA. El detalle, con todas las figuras, tests y tablas, está en cuatro reportes

| Reporte | Qué cubre |
|---|---|
| [calidad.md](../reports/eda/calidad.md) | faltantes (MCAR, MAR, MNAR), imputación, atípicos, supervivencia, reglas de limpieza |
| [variables.md](../reports/eda/variables.md) | distribuciones, categóricas, correlaciones, sonrisa, dinámica temporal, random walk, PCA y clusters |
| [target.md](../reports/eda/target.md) | precio de la acción, pago al vencimiento, panel, primera comparación de rivales |
| [senal.md](../reports/eda/senal.md) | rivales contra el pago, prima de volatilidad, target y pérdida, señales contra ruido, estrategia, diseño de la evaluación |

Pregunta y glosario en [planteo.md](planteo.md). Decisiones con su evidencia en [decisiones.md](decisiones.md)

## La respuesta corta

1. **Black-Scholes con volatilidad histórica es insesgado en el total pero se equivoca por tramos.** Precio total sobre pago total 1.000 (IC 0.984 a 1.014). En opciones muy fuera del dinero las valúa al 10% a 16% de lo que terminan pagando, porque ignora los saltos
2. **El mercado le gana a BS con HV por poco y cobra de más.** Su error cuadrático contra el pago es 1.7% menor (IC 1.1% a 2.4%, gana en 364 de 493 vencimientos), pero cobra 3.1% más de lo que las opciones pagan (IC 1.8% a 4.1%), concentrado en puts y opciones fuera del dinero (2.4 a 3.2 veces el pago en las más lejanas)
3. **Las opciones están caras en general.** La IV supera a la volatilidad realizada en 77% de los contratos y en 83% de las fechas (4.4 puntos de mediana). Comprar pierde en todos los deciles de IV/HV
4. **Hay señal para ganarle a BS, poca para ganarle al mercado.** log(IV/HV) se asocia con el error de BS (Spearman 0.17, mismo signo los 8 años) y ninguna feature aleatoria supera |0.009|. Contra el mercado la señal es débil (nivel de IV -0.12) y 96% de su residuo es ruido irreducible
5. **Meta realista.** Pasar de R² 0.47 (BS con HV) hacia el techo simulado de 0.50 a 0.52 contra el pago (el mercado está en 0.48). Una mejora de 2% del ECM sobre BS es alcanzable y detectable con el test propuesto

## Datos y calidad

- El panel tiene 122.9 M filas (contrato y fecha). Con pago cumplido y limpias quedan 99.9 M, y el universo propuesto deja 83.7 M (68%)
- **Precio de la acción.** Yahoo desajustado por splits y, donde no hay Yahoo o la foto es intradía, paridad put-call (error mediano 0.22% contra Yahoo). Las 518 acciones sin Yahoo, casi todas deslistadas, quedan cubiertas, así se evita el sesgo de supervivencia
- **Faltantes y mecanismo**

| Faltante | Mecanismo | Evidencia | Tratamiento |
|---|---|---|---|
| `hv_month_ago`, `iv_month_ago` (53%) | estructural, la fuente dejó de publicarlos el 2023-11-13 | 100% faltante desde esa fecha | reconstruir con `*_current` rezagado 30 días (MAE 0.005 contra 0.07 de IterativeImputer) o descartar |
| `iv_current` (6.8%) | MAR por liquidez | logística AUC 0.85, Little rechaza MCAR | IV ATM de la cadena, si no último valor conocido, más indicador |
| `vol` de la cadena (`-1`, 0.4% a 0.8%) | MAR, fecha y acción enteras de acciones ilíquidas | AUC 0.97 | no imputar, recalcular `iv_mid` desde el medio |
| bid cero (16%) | MNAR por censura | AUC 0.95 con moneyness y plazo, pagan 0.27 contra ask 1.85 | fuera del rival mercado y del entrenamiento, reportar aparte |
| acciones sin Yahoo (518) | MNAR por supervivencia | 464 de 466 deslistadas, más chicas y volátiles (Cliff 0.20 en IV) | spot por paridad |
| sin precio al vencimiento (0.4%) | MNAR leve | 3.4% caía más de 30% contra 1.6% | excluir y reportar |
| huecos de FRED | feriados | máximo 3 días | último valor conocido, nunca interpolar |

- **Limpieza.** Los sábados pasan al viernes. Se descartan los 42 feriados con la cadena del día anterior copiada y las filas con DTE menor a 1. `vol` mayor a 3 o en el tope 6 pasa a NaN, y se descartan las cruzadas y las de ask debajo del intrínseco. Las cotizaciones congeladas (2.5%) se marcan
- **La fuente cambió en 2024.** Antes, entre 12% y 19% de las cadenas tenían la IV plana, sin sonrisa. También cambió la frecuencia, de semanal en 2019 a lunes, miércoles y viernes hasta 2024, y diaria desde 2025. Por eso las features se construyen desde datos crudos y los rezagos se miden en días

## Variables

- **Distribuciones.** Precios y volatilidades muy asimétricos, se usan en log y los precios relativos al spot
- **Redundancias.** Las griegas se reconstruyen con moneyness, plazo, IV y tasa (R² 0.94 a 0.99), así que no entran. Las 4 tasas son redundantes (VIF hasta 1227), alcanza con una (3 meses). VIX y VIX a 3 meses también (VIF 3676), quedan log VIX y la pendiente. `*_week_ago` y `*_month_ago` sobran
- **Categóricas.** `act_symbol` explica 32% de la varianza de log IV (ε² 0.34) pero es de alta cardinalidad. Se reemplaza por atributos de la acción calculados con historia previa. call_put, tipo de vencimiento y día de la semana tienen efecto casi nulo. El sector aporta poco. La capitalización de Yahoo es una foto de hoy, no se usa
- **Sonrisa.** Asimétrica hacia los puts (1.8 a 2 veces la ATM a -4 desvíos), más empinada con VIX alto (skew 0.07 a 0.16). La estructura de plazo es casi plana entre 2 semanas y 2 meses. El PCA da 3 factores, nivel (96%), skew y curvatura
- **Dinámica.** Los retornos de las acciones son casi random walk (0.6% de rechazos con Holm) con agrupamiento de volatilidad en el 90%. Los cambios de IV no son ruido, revierten con vida media de 4 a 6 días (autocorrelación -0.29). Los reportes de ganancias suben la IV 10% en 15 días y la bajan 14% en un día
- **Clusters.** El universo es un continuo más que grupos, con tres perfiles: grandes y líquidas que siguen al VIX, volátiles baratas, e ilíquidas con IV ruidosa. El tamaño explica más que el sector

## Dónde están caras y baratas

| Grupo | Precio de mercado sobre pago |
|---|---|
| fuera del dinero lejos | 2.25 |
| puts fuera del dinero | 1.28 a 3.70 |
| spread mayor a 40% | 1.12 |
| acciones chicas | 1.046 |
| dentro del dinero profundo | 1.013 |
| calls en y dentro del dinero | 0.99 |

- El mercado está significativamente caro en 63% de los meses y barato en 5%. La sobreprima no sigue al VIX (Spearman mensual -0.02)
- Con un reporte de ganancias antes del vencimiento el mercado acierta y BS con HV queda barato (0.72 a 0.76 en opciones fuera del dinero)
- El sesgo cambia con el régimen. En 2020 los calls pagaron mucho más de lo que costaban y en 2022 al revés, así que hay que evaluar por período

## Señales contra ruido

- Se compararon contra features sombra (permutadas, corridas en el tiempo, ruido por fila y por fecha), que quedan en |Spearman| ≤ 0.009
- **Contra el error de BS con HV.** log(IV/HV) 0.17 a 0.18, log HV -0.16, log(IV ATM/HV) 0.125, todas estables los 8 años
- **Contra el error del mercado.** Nivel de IV -0.12, HV, tamaño de la prima, plazo, tamaño de la acción (+0.05), spread ATM y posición en la sonrisa, todas con el mismo signo 8 de 8 años
- Un sondeo con HistGradientBoosting (no es el modelo) logra R² fuera de muestra de 1.7% sobre el residuo de BS y no le gana a cero sobre el del mercado
- **El VIX es una trampa.** Es la feature más usada pero sacarla mejora el test, porque identifica la fecha y el modelo memoriza el movimiento del mercado de cada fecha de train
- **Estrategia ingenua.** Comprar el decil de IV/HV más bajo y vender el más alto gana 0.93% del spot al medio (1.18% con cobertura delta, positivo los 8 años). Cruzando el spread pierde 2.2%

## Implicancias para el modelo

- **Target** `pago_desc / spot` con pérdida cuadrática, Poisson o Tweedie. Nunca MAE, que subvalúa 19%. Variante a probar, pronosticar la vol efectiva (`log(rv/iv)`, R² máximo 0.84) y valuar con BS
- **Universo.** Limpio, DTE 7 a 60, |log(K/S)| ≤ 0.30, mid de al menos 0.10
- **Partición temporal**, test desde 2025-07-01 con hueco de 63 días. Walk forward con 6 folds semestrales de 2022 a 2024, más un fold de enero a abril de 2025. Anexo de estrés con test desde 2025-01-01
- **Unidad de inferencia, el vencimiento.** Los contratos que vencen el mismo día están correlacionados (efecto de diseño 86 a 89, unas 780 mil observaciones efectivas). IC por bloques y comparaciones pareadas por vencimiento
- **Poder.** Con el test propuesto se detecta una mejora de 0.7% a 1.9% del ECM de BS y de 0.2% a 0.4% del ECM del mercado
- **Features prometedoras.** IV/HV y la superficie de la fecha anterior, HV, moneyness y plazo, posición en la sonrisa, frecuencia de saltos, liquidez, tamaño, skew, pendiente de plazo, reversión de la IV y calendario de reportes. El VIX solo con regularización o en interacciones. Sin griegas, sin `act_symbol` en one hot, sin sector, sin día, mes ni año
- **Reportar por tramos** (moneyness, tipo, plazo, VIX, spread), porque el error total esconde dónde gana cada rival
