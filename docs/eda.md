# Análisis exploratorio

Síntesis del EDA. El detalle, con todas las figuras, tests y tablas, está en seis reportes

| Reporte | Qué cubre |
|---|---|
| [calidad.md](../reports/eda/calidad.md) | faltantes (MCAR, MAR, MNAR), imputación, atípicos, supervivencia, reglas de limpieza |
| [variables.md](../reports/eda/variables.md) | distribuciones, categóricas, correlaciones, sonrisa, dinámica temporal, random walk, PCA y clusters |
| [target.md](../reports/eda/target.md) | precio de la acción, pago al vencimiento, panel, primera comparación de rivales |
| [senal.md](../reports/eda/senal.md) | rivales contra el pago, prima de volatilidad, target y pérdida, señales contra ruido, estrategia, diseño de la evaluación |
| [insights.md](../reports/eda/insights.md) | persistencia por acción, calendario, plazo corto, crisis, microestructura, interacciones, features nuevas |
| [presentacion.md](../reports/eda/presentacion.md) | narrativa y figuras de diapositivas para caso de negocio, dataset, EDA y evaluación, insights verificados |

Pregunta y glosario en [planteo.md](planteo.md). Decisiones con su evidencia en [decisiones.md](decisiones.md)

## La respuesta corta

1. **Black-Scholes con volatilidad histórica es insesgado en el total pero está mal calibrado.** Precio total sobre pago total 1.000 (IC 0.984 a 1.014). Cuando BS dice que una opción casi no vale nada, termina pagando 5 veces su precio (IC 3.8 a 6.8). Ojo, la cifra anterior de "BS al 10% a 16% en las lejanas" era un artefacto de cortar la moneyness en desvíos de HV, el mismo input de BS. Con un corte neutral por log(K/S) BS queda entre 0.75 y 1.45 (verificado en 2021, 2023 y 2024)
2. **El mercado le gana a BS con HV por poco y cobra de más.** Su error cuadrático contra el pago es 1.7% menor (IC 1.1% a 2.4%, gana en 364 de 493 vencimientos), pero cobra 3.1% más de lo que las opciones pagan (IC 1.8% a 4.1%). La sobreprima está en los puts lejos del dinero, **los puts a más de 20% fuera del dinero cuestan 3.7 veces lo que pagan** (IC 2.9 a 4.7, corte neutral, entre 3.0 y 4.8 según el año). En calls es 1.4
3. **Las opciones están caras en general.** La IV supera a la volatilidad realizada en 77% de los contratos y en 83% de las fechas (4.4 puntos de mediana). Comprar pierde en todos los deciles de IV/HV
4. **Hay señal para ganarle a BS, poca para ganarle al mercado.** log(IV/HV) se asocia con el error de BS (Spearman 0.17, mismo signo los 8 años) y ninguna feature aleatoria supera |0.009|. Contra el mercado la señal es débil (nivel de IV -0.12) y 96% de su residuo es ruido irreducible
5. **Meta realista.** Pasar de R² 0.47 a 0.48 (BS con HV) hacia el techo simulado de 0.50 a 0.52 contra el pago (el mercado está en 0.48 a 0.49). Una mejora de 2% del ECM sobre BS es alcanzable y detectable con el test propuesto
6. **Buena parte de lo "caro" es el spread.** Contra el pago el bid vale 0.91 y el ask 1.16. La sobreprima del medio es la cuarta parte del medio spread, y con spread de hasta 15% las opciones fuera del dinero quedan casi justas (0.96 a 1.02), salvo los puts muy lejanos

Figuras y narrativa para las diapositivas en [presentacion.md](../reports/eda/presentacion.md). Preguntas de profundización (persistencia por acción, fin de semana, plazo corto, crisis, microestructura, interacciones) en [insights.md](../reports/eda/insights.md)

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

## Profundización (fase 3)

- **Persistencia.** Una acción con opciones caras en los últimos 12 meses lo sigue siendo, pero poco (ratio futuro de 1.025 en el quintil más barato a 1.056 en el más caro, 6 de 7 años). El spread ATM anterior ordena más (1.020 a 1.080, 7 de 7 años) y después el tamaño
- **Fin de semana.** El mercado cuenta un día sin rueda como 0.20 de un día hábil (IC 0.13 a 0.26). Contra el pago no cambia nada usar tiempo hábil
- **Plazo corto.** Con 1 a 3 días el mercado pierde 14.6% contra BS, sobre todo por el ruido del medio en opciones dentro del dinero con spreads de 22%. Se mantienen afuera del universo
- **Crisis.** En el shock del COVID fallan los dos rivales. La HV llega a su pico 32 a 36 días después que el VIX, y en el mes siguiente BS cobra 56% de más contra 17% del mercado. El fold que incluye 2020 va a dominar las comparaciones, se reporta la mediana entre folds
- **Superficie.** Skew alto e inversión de plazo son señales contra BS, no contra el mercado
- **Calls y puts.** Los puts tienen 1.7 a 1.8 veces más señal y algunas señales cambian de signo entre tipos, así que el tipo tiene que interactuar con todo
- **Interacciones.** Contra el residuo de BS, lineal 0.7%, aditivo no lineal 1.5%, árboles de profundidad 3 1.7%, el modelo completo sin regularizar 1.0% (sobreajusta). En OTM, del quintil más bajo al más alto de IV/HV el mercado pasa de 1.05 a 1.85 y BS de 1.72 a 0.48
- **Casos para contar.** Un call de GME con strike 22 costó 1.23 USD y pagó 303. Los puts comprados en febrero de 2020 pagaron 5.6 veces su precio. En Netflix la IV cae entre 24% y 37% al día siguiente de cada reporte

## Implicancias para el modelo

- **Juez** `pago_desc / spot` con ECM. Nunca MAE, que subvalúa 19%
- **Target de entrenamiento, la vol efectiva.** El modelo predice log(rv hasta el vencimiento / HV) y el precio sale de BS. Aprender `pago/S` directo copia la tendencia del período de train (en 2019 a 2021 los calls pagaron 1.13 veces lo que decía BS) y en 2022 S1 pierde 16% contra BS. La vol efectiva no ve si la acción subió o bajó, solo cuánto se movió, y en el baseline gana a BS con HV en los 7 folds (mediana +1.3%) y al mercado en 6 de 7 (+0.8%). Detalle en [baseline.md](../reports/modelos/baseline.md)
- **Universo.** Limpio, DTE 7 a 60, |log(K/S)| ≤ 0.30, mid de al menos 0.10
- **Partición temporal**, test desde 2025-07-01 con hueco de 63 días. Walk forward con 6 folds semestrales de 2022 a 2024, más un fold de enero a abril de 2025. Anexo de estrés con test desde 2025-01-01
- **Unidad de inferencia, el vencimiento.** Los contratos que vencen el mismo día están correlacionados (efecto de diseño 86 a 89, unas 780 mil observaciones efectivas). IC por bloques y comparaciones pareadas por vencimiento
- **Poder.** Con el test propuesto se detecta una mejora de 0.7% a 1.9% del ECM de BS y de 0.2% a 0.4% del ECM del mercado
- **Familia de modelos.** Aditivo no lineal o boosting poco profundo con regularización fuerte, con el tipo interactuando con todo
- **Rivales extra.** Mercado con spread hasta 15%, y la lectura de cara o barata contra bid y ask además del medio
- **Features prometedoras.** IV/HV y la superficie de la fecha anterior, HV, moneyness y plazo, posición en la sonrisa, frecuencia de saltos, liquidez, tamaño, skew, pendiente de plazo, reversión de la IV, calendario de reportes, y de la fase 3 el ratio histórico de la acción (`enc_mid_12m`), el skew relativo a su historia, el precio anterior relativo al spot y la interacción moneyness por IV/HV. El VIX solo con regularización o en interacciones. Sin griegas, sin `act_symbol` en one hot, sin sector, sin día, mes ni año
- **Reportar por tramos** (moneyness, tipo, plazo, VIX, spread), porque el error total esconde dónde gana cada rival
