# Presentación, secciones 1 a 4 y anexo

Narrativa, figuras y notas orales para caso de negocio, dataset, EDA y evaluación, más 3 diapositivas de anexo para preguntas esperables. Pensado para unos 6 a 7 minutos de los 15, dejando el resto para baseline, selección, modelo final, limitaciones y conclusiones

Figuras en `reports/figures/presentacion/` (PNG a 200 dpi y SVG, 16:9). Las rehacen `scripts/eda/pres_datos.py` (tablas chicas en `reports/figures/presentacion/datos/`, run `pres_datos`) y `scripts/eda/pres_figuras.py` (run `pres_figuras`), con el estilo de `scripts/eda/pres_estilo.py`

```
.venv/Scripts/python scripts/eda/pres_datos.py      # unos 6 minutos, necesita las caches de senal_base.py
.venv/Scripts/python scripts/eda/pres_figuras.py    # segundos, acepta nombres de funciones para rehacer solo algunas
```

Paleta fija, mercado azul, Black-Scholes terracota, pago real carbón, acento dorado para eventos, train celeste grisáceo, validación azul, test terracota. Base completa salvo donde la figura dice "muestra de 4% (semilla 42)", que es la muestra reproducible de `senal_base.py`

## El hilo en una frase

Las opciones se venden caras porque a veces pagan una fortuna, Black-Scholes no ve ni la sonrisa ni los eventos, y la mitad del pago es azar, así que el modelo compite por pocos puntos y hay que medirlo con cuidado

## Diapositivas principales

### 1. Caso de negocio, qué es una opción

![](../figures/presentacion/p01_que_es_una_opcion.png)

- **Mensaje.** Una opción es un derecho que paga solo si la acción se mueve a favor, y su valor justo hoy es el promedio de lo que va a pagar
- **Oral.** Un call es el derecho a comprar a un precio fijo, gana si la acción sube. Un put es el derecho a vender, gana si cae, funciona como un seguro. Lo que se paga hoy es la prima. Un fondo o un trader necesita saber si esa prima es justa. La referencia del mercado es Black-Scholes, una fórmula de 1973 que supone que la acción no da saltos y que la volatilidad es una sola. La pregunta del trabajo es si un modelo predictivo estima ese valor mejor que Black-Scholes y, con eso, si una opción está cara o barata. En producción corre cada día al cierre con la cadena publicada
- Opcional, si hace falta mostrar qué es la cadena, [p02_cadena](../figures/presentacion/p02_cadena.png) (AAPL, 140 contratos en 3 vencimientos ese día)

### 2. El defecto de Black-Scholes

![](../figures/presentacion/p05_sonrisa.png)

- **Mensaje.** El mercado no usa una sola volatilidad, Black-Scholes sí
- **Oral.** AAPL el 10 de septiembre de 2025, opciones a un mes. Black-Scholes con la volatilidad histórica usa 30% para todos los strikes. El mercado cobra 51% en los puts 30% abajo y 22% cerca del precio, la "sonrisa". Y lo que la acción se movió después fue 25%. Ni la línea plana ni la sonrisa aciertan del todo, ahí está el lugar para un modelo

### 3. Dataset

![](../figures/presentacion/p03_dataset.png)

![](../figures/presentacion/p04_fuentes.png)

- **Mensaje.** 124 M cotizaciones de 2348 acciones de 2019 a 2026, de cuatro fuentes públicas que se actualizan a diario
- **Oral.** La cadena de DoltHub trae bid, ask, IV y griegas, pero no el precio de la acción ni lo que la opción pagó. Eso se construye con Yahoo (desajustando splits) y, donde Yahoo no existe, con la paridad put call de la propia cadena. FRED aporta tasas y VIX. Cada fila es un contrato en una fecha. Después de limpiar y quedarse con plazos de 7 a 60 días quedan 83.7 M filas. Se puede actualizar todos los días, que es justo lo que haría en producción
- Si el tiempo aprieta, usar solo p03 y dejar p04 en el anexo

### 4. EDA, el billete de lotería

![](../figures/presentacion/p06_loteria.png)

- **Mensaje.** Las opciones lejanas cuestan mucho más de lo que pagan, los puts muy fuera del dinero 3.7 veces
- **Oral.** Sumando lo que se cobró y lo que terminaron pagando 99 M de cotizaciones, las opciones cerca del dinero están casi justas. A medida que se alejan, el mercado cobra más, 1.4 veces en calls y 3.7 veces en puts más de 20% fuera del dinero. Son billetes de lotería y seguros contra caídas, y la gente paga de más por eso. Black-Scholes, sin sonrisa, queda mucho más cerca de 1 en esos tramos

### 5. EDA, por qué son caras

![](../figures/presentacion/p10_casos_famosos.png)

- **Mensaje.** Son caras porque a veces pagan una fortuna
- **Oral.** El 4 de enero de 2021 un call de GameStop con strike 22 costaba 1.23 dólares. El 29 de enero pagó 303, 247 veces. Toda esa cadena pagó 102 veces lo que costó. Y los puts comprados en febrero de 2020, antes del COVID, pagaron 6 veces su costo en total y 16 a 24 veces los que estaban fuera del dinero, cuando el resto del período pagan 0.6 a 0.9. El mercado cobra la prima del seguro porque cada tanto el seguro se usa

### 6. EDA, la prima en el tiempo

![](../figures/presentacion/p08_prima_tiempo.png)

- **Mensaje.** El mercado cobra más volatilidad de la que después ocurre, salvo cuando llega el shock
- **Oral.** Línea azul, la volatilidad que cobra el mercado. Línea punteada, la que pasó después. En 82 de 94 meses la azul está arriba, una prima de 4 puntos de volatilidad en la mediana. Los meses en rojo son febrero y marzo de 2020 y marzo de 2025, cuando el shock llegó antes que el miedo. Esto dice dos cosas para el modelo, que "caro" es lo normal y que el sesgo cambia con el régimen, por eso la partición tiene que ser temporal

### 7. EDA, una señal que Black-Scholes no ve

![](../figures/presentacion/p09_reportes.png)

- **Mensaje.** Antes de un reporte de ganancias la IV sube, y al día siguiente se desploma
- **Oral.** Netflix, cada trimestre la IV sube durante semanas y al día siguiente del reporte cae entre 24% y 37%. En todas las acciones, la mediana sube 16% y cae 23%. La volatilidad histórica no ve el evento, por eso Black-Scholes con HV subvalúa las opciones que vencen después de un reporte. El calendario de reportes es una variable externa que el modelo puede usar

### 8. Evaluación, la partición

![](../figures/presentacion/p11_evaluacion.png)

- **Mensaje.** Se evalúa siempre hacia adelante, con un hueco de 63 días entre train y test
- **Oral.** El juez es el pago real al vencimiento, descontado y dividido por el precio de la acción, con error cuadrático, porque el valor justo es una media. El pago tarda hasta 60 días en conocerse, si train termina el día antes del test sus pagos ya miran el test, por eso el hueco. La selección de modelos usa walk forward con 7 folds, el test arranca en julio de 2025 con 144 vencimientos. Los intervalos de confianza se hacen por bloques de vencimiento, porque todas las opciones que vencen el mismo día comparten el mismo movimiento del mercado

### 9. Evaluación, el ruido del juez

![](../figures/presentacion/p12_ruido.png)

- **Mensaje.** La mitad del pago es azar, la cancha es de 2 a 4 puntos de R²
- **Oral.** Aun conociendo el valor justo perfecto, la mitad de la varianza del pago depende del camino que haga la acción. Black-Scholes con HV explica 0.480 del pago, el mercado 0.489 y el techo está entre 0.50 y 0.52. Por eso las mejoras se miden en porcentaje del error y con intervalos, y por eso una mejora de 1% a 2% sobre Black-Scholes ya es un resultado real

## Anexo, preguntas esperables

### A1. ¿Por qué no Kaggle?

Sin figura nueva, reusar [p04_fuentes](../figures/presentacion/p04_fuentes.png)

- Los datasets de opciones de Kaggle son fotos de un período corto, sin el precio al vencimiento y sin actualización. Este dataset se arma de fuentes públicas vivas (DoltHub se actualiza a diario), cruza cuatro fuentes y construye el target. Cumple con la consigna de incorporar variables externas (Yahoo, FRED, calendario de reportes inferido)

### A2. Sesgo de supervivencia

![](../figures/presentacion/a1_supervivencia.png)

- 814 de las 2355 acciones de la historia de volatilidad dejan de cotizar antes del fin de la base, y las 465 sin precio en Yahoo son todas de ese grupo. Eran más volátiles (IV mediana 46% contra 36%, HV 39% contra 32%) y vivieron menos (385 fechas contra 1293). Si se usara solo Yahoo, train tendría un universo más sano que el real. Con la paridad put call se conservan

### A3. Leakage

![](../figures/presentacion/a3_leakage.png)

- El target mira hasta 60 días adelante, las features solo hasta el cierre del día. Hueco de 63 días, auditoría que rechaza bid, ask, IV y griegas del mismo día sin sufijo `_prev`, VIX solo con cuidado porque identifica la fecha y el modelo memoriza el mercado de cada día de train

### A4. ¿Por qué el pago y no el precio de mercado?

![](../figures/presentacion/a2_pago_vs_precio.png)

- Black-Scholes con la IV de la propia opción reproduce el precio de mercado exacto (error mediano 0 en la muestra), así que medir contra el precio es circular. Contra el pago real el mercado tiene error y se puede comparar con cualquier candidato

### A5. Calibración (si preguntan por Black-Scholes)

![](../figures/presentacion/p07_calibracion.png)

- Ordenando cada rival por su propio precio, el decil que Black-Scholes con HV considera casi sin valor termina pagando 5.0 veces lo que dice (IC 3.8 a 6.8). El decil más barato del mercado cobra 1.4 veces lo que paga (pago sobre precio 0.72, IC 0.59 a 0.94). Del decil 5 en adelante los dos están calibrados

## Insights verificados

| # | Frase | Número | Fuente |
|---|---|---|---|
| 1 | Los puts muy fuera del dinero cuestan casi 4 veces lo que pagan | 3.70 (IC 2.93 a 4.65), calls 1.40 (1.17 a 1.72) | `datos/loteria.csv`, base completa limpia, 99.4 M filas, run `pres_datos` |
| 2 | En el total el mercado cobra 3% de más y Black-Scholes con HV acierta el promedio | 1.028 (1.018 a 1.037) contra 1.001 (0.988 a 1.014) | run `pres_datos`, `loteria_ratio_*`, coincide con senal.md (1.031 y 1.000) |
| 3 | Cuando Black-Scholes dice que una opción casi no vale nada, paga 5 veces más | 4.98 (3.82 a 6.83) | `datos/calibracion.csv`, muestra 4%, 3.33 M contratos |
| 4 | En el 83% de los días el mercado cobra más volatilidad de la que después ocurre | 83.1% de 1326 fechas, 4.2 puntos de mediana, 77.6% de los contratos | run `pres_datos`, `prima_*`, muestra 4% (senal.md 83%, 4.4 y 77% en base completa) |
| 5 | Solo 12 de 94 meses la volatilidad real superó a la cobrada | 12, los grandes son feb y mar 2020 y mar 2025 | `datos/prima_mensual.csv` |
| 6 | Un call de GameStop de 1.23 dólares pagó 303 | 247 veces, la cadena entera 102 veces (54 contra 5555 USD) | `datos/gme_calls.csv`, panel |
| 7 | Los puts comprados antes del COVID pagaron 6 veces lo que costaron | 5.6 en total, 16 y 24 fuera y lejos del dinero, contra 0.93 el resto del período | `datos/covid_puts.csv`, base completa, 57 mil contratos |
| 8 | Netflix pierde un cuarto a un tercio de su IV al día siguiente de cada reporte | caídas de 24% a 37% en 6 reportes de 2025 y 2026 | `datos/reporte_caso.csv`, vol_history |
| 9 | La mitad del pago de una opción es azar | techo de R² 0.50 a 0.52, mercado 0.489, BS con HV 0.480 | `datos/ruido.csv` y `tgt_piso_ruido.csv` del EDA |
| 10 | Un tercio de las acciones desaparece en 8 años y eran las más volátiles | 814 de 2355, IV mediana 46% contra 36% | `datos/supervivencia_acciones.csv` |
| 11 | Black-Scholes usa una volatilidad, el mercado de 22% a 51% en la misma cadena | AAPL 10/09/2025, HV 29.5%, IV 22.5% a 51.1%, realizada 25.2% | `datos/sonrisa.csv` |
| 12 | El dataset tiene 124 M cotizaciones y se actualiza cada día | 124.4 M filas de cadena, 2348 acciones en la cadena, 122.9 M en el panel, 83.7 M en el universo | `datos/cobertura.csv` |

## Lo que no se sostiene tal cual en los reportes

1. **"BS con HV las valúa al 10% a 16% de lo que pagan" (target.md, docs/eda.md punto 1).** Es cierto solo con tramos definidos por desvíos de HV (`moneyness_std`), que usan el mismo input que Black-Scholes. Ahí se reproduce (0.13 en calls y 0.08 en puts, `datos/tramo_segun_binning.csv`), pero es un efecto de condicionar en la predicción. Con tramos neutrales por log(K/S), más de 20% fuera del dinero, BS con HV da 0.97 en calls y 1.57 en puts, es decir no subvalúa en promedio. La lectura correcta es la de calibración, "cuando BS dice que vale casi nada, paga 5 veces más". Para la presentación se usa el corte neutral (p06) y la calibración (p07)
2. **"El mercado cobra 2.4 a 3.2 veces en las más lejanas".** Mismo origen. Con corte neutral es 1.2 a 1.4 en calls y 3.5 a 3.7 en puts, por eso la frase de la presentación separa puts y calls
3. **Reportes, "sube 10% y cae 14%" (variables.md).** Depende de cómo se detecta el reporte. Con el detector de `senal_common.earnings_events` en la parte diaria la mediana da +16% y -23%. Además la caída está condicionada por la definición (se buscan caídas de más de 15%), así que el tamaño medio no es una estimación independiente. El caso de Netflix es más honesto para contar
4. **Techo de R² 0.52.** Recalculado en la muestra da 0.503, y el oráculo con la volatilidad futura llega a 0.513, por encima del techo simulado. El techo es aproximado, conviene decir "entre 0.50 y 0.52"
5. **Conteos.** La cadena tiene 2348 acciones y la historia de volatilidad 2355. Sin Yahoo son 465 (calidad.md dice 466, otra versión del archivo de precios). Son diferencias menores

## Decisiones propuestas

- Usar en la presentación el corte por log(K/S) para el hallazgo de la lotería y la calibración para el defecto de Black-Scholes, y corregir docs/eda.md punto 1 en ese sentido
- Presentar el techo de R² como rango 0.50 a 0.52
- Contar el efecto de los reportes con el caso Netflix y la mediana como ilustración, sin presentar la caída promedio como estimación
