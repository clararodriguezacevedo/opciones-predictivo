# EDA del target, pago al vencimiento

Panel en `data/processed/panel/` (`data.load_panel`), una fila por contrato y fecha, unos 122 M filas. Lo arma `scripts/build_panel.py` con `src/opciones/targets.py`. Análisis en `scripts/eda/target_spot.py`, `target_vol.py` y `target_pago.py`, runs `eda_target_*`. Figuras y tablas en `reports/figures/eda/target/`

Unidades. Sesgo y error en puntos básicos del spot (pb, 1 pb = 0.01% del precio de la acción). Ratio = suma de precios sobre suma de pagos (1 = insesgado, mayor a 1 = el precio paga de más). IC 95% con bootstrap por vencimiento, porque todos los pagos de una misma fecha de vencimiento están correlacionados

## Columnas del panel

Claves, `date_ef` (fecha efectiva, sábados y feriados pasan al último hábil), `dte`, `T`, `bid`, `ask`, `mid`, `vol` y griegas de la fuente, `spot`, `spot_fuente`, `spot_paridad`, `spot_discrepa`, `r`, `q` (=0), `q_div` (informativo), `log_moneyness`, `moneyness_std` (log(K/S) sobre hv raíz de T), `hv`, `iv_mid`, `date_prev`, `iv_prev`, `vol_prev`, `bs_hv`, `bs_iv_prev`, `S_T`, `st_fuente`, `pago`, `pago_desc`, `rv_hasta_venc`, y flags `bid_cero`, `cruzada`, `foto_intradia`, `evento_corporativo`, `sin_vencer`. Se descartan 1.6 M filas con dte <= 0

## Precio de la acción

- La foto de la base es al cierre. Contra el cierre de Yahoo la paridad put-call tiene error mediano de 0.08% a 0.4% según el año, contra la apertura 1% y contra el cierre anterior 1.2% ([spot_horario_foto](../figures/eda/target/spot_horario_foto.png))
- Sábados y feriados son fotos del último hábil (error mediano 0.075% y 0.20%)
- 94 fechas (80 de 2026, 12 de 2025) son **fotos intradía**, el error contra el cierre sube a 1% y contra el medio del rango baja a 0.55%. Quedan marcadas `foto_intradia` y ahí se usa la paridad, que está sincronizada con las opciones
- El close de Yahoo viene ajustado por split. Antes de un split el error contra el strike llega a 100%, desajustado baja a 0.13% ([spot_split_aapl](../figures/eda/target/spot_split_aapl.png))
- Error de la paridad contra Yahoo, mediana 0.216% (IC 0.210 a 0.222), p90 1.6%, 1.4% de filas arriba de 5%. Mejora con más pares de strikes (0.15% con 3 contra 0.77% con 1) y empeora en acciones baratas ([spot_error_paridad](../figures/eda/target/spot_error_paridad.png))
- **Sesgo por dividendo.** Con dividendo antes del vencimiento la paridad da -0.43% (es S menos el valor presente del dividendo), sin dividendo +0.014% ([spot_sesgo_dividendos](../figures/eda/target/spot_sesgo_dividendos.png)). El ejercicio anticipado americano solo pesa con dividendo
- **Regla final**, Yahoo desajustado si existe, paridad si no existe o si la foto es intradía. 1.62 M acción y fecha con Yahoo, 388 mil con paridad, 12 mil sin spot. Son 518 las acciones sin Yahoo, todas cubiertas por paridad
- `spot_discrepa` marca |error| > 5% (contratos con entregable ajustado o datos raros, como SUPN o CTKB)

## Volatilidades

- `hv` de la fuente es el desvío de 30 ruedas con ddof 1, anualizado con 252 e incluye el cierre del día. Se replica a menos de 1% en el 98.5% de las filas ([vol_ventana_hv](../figures/eda/target/vol_ventana_hv.png))
- `iv_mid` (recalculada desde el medio) existe en 78.5% de las filas. Falta por bid cero (15.8%) y por medio debajo del intrínseco (5.7%, 99% dentro del dinero)
- Contra la `vol` de la fuente, diferencia mediana +0.23 puntos, 43% de filas a menos de 1 punto, 72% a menos de 5, Spearman 0.84. Las diferencias grandes están dentro del dinero (mediana de |dif| 9 puntos), fuera del dinero y en el dinero es menos de 1 punto ([vol_iv_fuente_vs_mid](../figures/eda/target/vol_iv_fuente_vs_mid.png)). La fuente usa la misma vol para call y put en 31% de los pares
- **q = 0.** Con un dividendo estimado de 12 meses la diferencia de IV call menos put cerca del dinero en acciones con dividendo es +0.83 puntos (|gap| 2.16), con q=0 es -0.32 (|gap| 1.72). En acciones sin dividendo da igual. Se usa q=0

## Cobertura y eventos corporativos ([tabla_cobertura](../figures/eda/target/tabla_cobertura.csv), [tabla_eventos](../figures/eda/target/tabla_eventos.csv))

- Con vencimiento cumplido y sin flags quedan **unos 100 M filas** (80.6 M en la tabla de evaluación entre calls y puts, con 768 y 779 vencimientos)
- Por año, entre 15% y 20% se va por bid cero o cruzada, 0.3% a 0.6% sin precio al vencimiento, 0.2% a 1% con split o ajuste, 0.5% a 0.9% por spot discrepante. En 2026 hay 2.8 M filas que todavía no vencieron
- Splits de Yahoo corrigen S_T con el ratio. Para acciones sin Yahoo un detector de saltos de la paridad tiene precisión 12% a 18% y recall 37% a 53% contra Yahoo, solo marca `salto_sospechoso`
- **MNAR de los sin precio al vencimiento.** Son 430 mil filas (0.4%), 99.9% de acciones sin Yahoo, con IV media 0.54 contra 0.50 del resto y HV 0.31 contra 0.37. Su último precio conocido está a 21 días del vencimiento (mediana), con retorno mediano 0 hasta ahí, pero 3.4% había caído más de 30% contra 1.6% en las que sí tienen precio. Sesgo chico y acotado, se excluyen y se reporta

## Distribución del pago ([pago_distribucion](../figures/eda/target/pago_distribucion.png))

- 47% de los calls y 53% de los puts vencen en cero. Fuera del dinero a más de 2 desvíos vencen en cero el 99%, dentro del dinero a más de 2 desvíos el 1%
- Pago sobre precio, mediana 0.002, p75 1.07, p90 1.75, p99 6.9, p99.9 26. Pago sobre spot, p90 0.27, p99 0.48
- Es un target muy ruidoso, con masa en cero y cola larga. Para comparar candidatos conviene normalizar por spot y agregar sobre muchos contratos

## Rivales contra el pago, primera mirada (sin modelos)

Base completa con vencimiento cumplido, excluyendo bid cero, cruzadas, spot discrepante y eventos ([tabla_total](../figures/eda/target/tabla_total.csv))

| | Calls | Puts |
|---|---|---|
| Contratos | 39.4 M | 41.1 M |
| Ratio mercado | 1.004 (0.96 a 1.05) | 1.044 (0.99 a 1.09) |
| Ratio BS con HV | 0.988 (0.95 a 1.03) | 1.016 (0.97 a 1.07) |
| Ratio BS con IV anterior | 1.003 | 1.043 |
| RMSE mercado (pb) | 954 | 760 |
| RMSE BS con HV (pb) | 958 | 771 |
| RMSE BS con IV anterior (pb) | 954 | 760 |

- En el agregado el mercado casi no tiene sesgo en calls y paga de más un 4% en puts. El error cuadrático de BS con HV es mayor que el del mercado, y la diferencia es significativa (IC del ΔMSE positivo en calls y puts). BS con la IV anterior es prácticamente igual al mercado
- El RMSE está dominado por el ruido del pago, las diferencias entre rivales son de 1% del RMSE. **El margen a ganar no se ve en el error total, se ve por tramos**

### Por moneyness ([pago_ratio_moneyness](../figures/eda/target/pago_ratio_moneyness.png), [tabla_por_moneyness](../figures/eda/target/tabla_por_moneyness.csv))

| Tramo | Ratio mercado call | Ratio BS-HV call | Ratio mercado put | Ratio BS-HV put |
|---|---|---|---|---|
| dentro, más de 2 desvíos | 1.00 | 0.99 | 1.03 | 1.01 |
| en el dinero | 1.00 | 1.05 | 1.08 | 1.13 |
| fuera, 0.25 a 1 | 1.00 | 1.06 | 1.17 | 1.04 |
| fuera, 1 a 2 | 1.25 | 0.73 | 1.56 | 0.59 |
| fuera, más de 2 | **2.38** | **0.16** | **3.22** | **0.10** |

- **Corrección posterior.** Esta tabla corta la moneyness en desvíos de HV, que es el mismo input de BS, y eso exagera los dos extremos (condiciona en la predicción). Con un corte neutral por log(K/S) a más de 20% fuera del dinero, BS con HV queda entre 0.75 y 1.45 y el mercado en 1.1 a 2.0 para calls y **3.0 a 4.8 para puts** (2021, 2023 y 2024). El hallazgo robusto es la sobreprima de los puts lejanos y la mala calibración de BS cuando predice casi cero, ver [presentacion.md](presentacion.md)
- **Lectura original (sesgada por el corte).** En las opciones muy fuera del dinero el mercado cobra 2.4 veces (calls) y 3.2 veces (puts) lo que en promedio terminan pagando, y BS con HV las valúa a un 10% o 16% de lo que pagan. La verdad está en el medio. BS subestima las colas porque supone que la acción no salta, el mercado las sobrevalúa (son "billetes de lotería" y seguros contra caídas). Ahí hay espacio para un modelo que le gane a los dos
- Los puts cerca del dinero y algo fuera del dinero son caros (ratio 1.08 a 1.17), consistente con la prima por protección

### Por plazo y por año ([pago_ratio_plazo](../figures/eda/target/pago_ratio_plazo.png), [pago_sesgo_anio](../figures/eda/target/pago_sesgo_anio.png))

- Los puts se vuelven más caros con el plazo (ratio 1.02 a 14 días, 1.08 a 46 a 60 días). Los calls son neutros
- Por año el sesgo cambia de signo con el mercado. En 2020 los calls pagaron mucho más de lo que costaban (ratio 0.86, la suba posterior al COVID) y los puts mucho menos (1.21). En 2022, con mercado bajista, se invierte en parte (calls 1.12, puts 0.95). **La señal de cara o barata depende del régimen**, la partición temporal tiene que dejar años distintos en test o reportar por régimen

## Prima de volatilidad ([vrp_tiempo](../figures/eda/target/vrp_tiempo.png))

- Por fecha, la IV en el dinero supera a la volatilidad realizada hasta el vencimiento en 83% de las 1319 fechas, con diferencia mediana de 4.4 puntos (IC 4.0 a 4.6)
- Positiva todos los años, de 3.1 (2022, 2024) a 6.1 puntos (2020)
- La IV predice la vol realizada mucho mejor que la HV (Spearman 0.79, IC 0.76 a 0.81, contra 0.45, IC 0.41 a 0.49)

## Decisiones propuestas

1. Regla de spot, Yahoo desajustado y paridad sin Yahoo o con foto intradía
2. Marcar fotos intradía (la mayoría de 2026) y tratarlas en sensibilidad
3. q = 0 en todo el panel
4. Evaluar excluyendo bid cero, cruzadas, spot discrepante y eventos corporativos, con sensibilidad incluyéndolos
5. IC con bootstrap por vencimiento
6. `iv_mid` propia antes que la `vol` de la fuente, sobre todo dentro del dinero
7. Reportar siempre por tramo de moneyness, plazo y año, porque el error total esconde la diferencia entre rivales
