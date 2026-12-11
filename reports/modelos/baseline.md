# Baseline en los folds walk forward

Punto de partida para la selección de modelos, no la selección. Rivales (BS con HV, BS con IV anterior, mercado al medio) y tres modelos triviales de ML evaluados contra el pago real en los 7 folds de validación (`config/split.json`). Run `baseline` en `runs/`, tablas completas en `baseline_folds_sin_mercado.csv`, `baseline_folds.csv` (con VIX y tasa) y `baseline_tramos*.csv`

## Cómo se mide

- **Validación**, base completa de cada fold (4.2 M a 6.0 M filas, 24 a 73 vencimientos con al menos 50 contratos). **Train**, muestra reproducible de 1 M filas del train del fold (`u` menor a 1 M sobre el total, ver la curva de aprendizaje en [plan.md](plan.md))
- `mejora` es 1 menos ECM del modelo sobre ECM del rival en las mismas filas (positiva es que el modelo gana). IC 95% por bootstrap de 1000 remuestreos de vencimientos. "Venc." es en cuántos vencimientos el modelo tiene menos ECM que el rival (pareado con `stats.paired_compare`)
- El mercado excluye cotizaciones congeladas. `p_mid_liquido` es el mercado solo con spread hasta 15%
- Modelos de ML
  - `lineal`, regresión lineal sobre otm, T, log HV y log(IV/HV) anterior (imputación por mediana y escalado)
  - `hgb_defaults`, HistGradientBoostingRegressor con defaults de sklearn sobre las 30 features sin VIX ni tasa, target `y = pago/S`
  - `hgb_vol`, el mismo HGB con defaults pero con target log(rv hasta el vencimiento / HV), el precio sale de BS con sigma = HV por exp(predicción) (variante de vol efectiva de senal.md)

## Resultado principal (sin VIX ni tasa como features)

Mejora sobre BS con HV, por fold y mediana entre folds (el fold 1 valida en el primer semestre de 2022, bajista, con train 2019 a 2021)

| Fold | Validación | BS con IV anterior | Mercado | Lineal | HGB directo | HGB vol efectiva |
|---|---|---|---|---|---|---|
| f1 | 2022 S1 | -0.2% | -0.3% | -22.1% | **-16.3%** | +0.7% [0.0, 1.7] 44/73 |
| f2 | 2022 S2 | +1.3% | +1.3% | -8.6% | +1.2% | +1.7% [0.9, 2.9] 46/67 |
| f3 | 2023 S1 | +0.6% | +0.7% | -13.1% | -2.8% | +1.3% [0.8, 1.8] 29/29 |
| f4 | 2023 S2 | +1.4% | +1.3% | -11.1% | +0.1% | +1.2% [0.8, 1.8] 28/31 |
| f5 | 2024 S1 | +0.6% | +0.4% | -15.1% | -1.9% | +2.1% [1.7, 2.6] 30/34 |
| f6 | 2024 S2 | +2.0% | +2.1% | -7.8% | +1.0% | +2.9% [2.2, 3.9] 33/35 |
| f7 | 2025 ene a abr | +0.9% | +1.1% | -5.3% | +1.4% | +1.2% [0.3, 2.1] 20/24 |
| **mediana** | | **+0.9%** | **+1.1%** | **-11.1%** | **+0.1%** | **+1.3%** |

Mejora de HGB vol efectiva sobre el mercado al medio, por fold, +1.0%, +0.4%, +0.8%, 0.0%, +2.0%, +0.9%, +0.1% (mediana +0.8%, gana 6 de 7 folds, IC excluye cero en f1, f5 y f6). Contra el mercado líquido (spread hasta 15%) queda en -1.0% a +0.4%, mediana -0.3%

ECM x 1e4 de BS con HV por fold 63.9, 63.9, 51.5, 55.2, 44.1, 48.3, 68.3. R² contra el pago 0.41 a 0.65 según fold, el mismo rango para todos los candidatos

### Sesgo, precio total sobre pago total (mediana entre folds)

| BS con HV | BS con IV anterior | Mercado | HGB directo | HGB vol efectiva |
|---|---|---|---|---|
| 1.004 | 1.043 | 1.041 | 1.014 | **0.992** |

HGB vol efectiva subvalúa las OTM (0.90 en OTM, 0.82 en OTM lejos, 0.70 en las más lejanas) porque BS lognormal con una sola vol no tiene colas, mientras el mercado las sobrevalúa (1.19, 1.63, 2.55). La ganancia de la vol efectiva sobre BS crece hacia las alas (mediana +3.1% ATM, +4.4% OTM, +8.1% OTM muy lejos, +0.5% ITM profunda)

## Lo que dicen los datos

1. **Aprender `pago/S` directo aprende el drift del período de train.** En train 2019 a 2021 los calls pagaron 1.13 veces lo que decía BS y los puts 0.85 (mercado alcista). El HGB directo lo copia y en 2022 S1, bajista, valúa los calls 43% por encima del pago y pierde 16% contra BS. El residuo sobre BS como target tiene el mismo problema (-17% en el sondeo). No es tamaño de muestra, con 8 M filas sigue perdiendo (curva en plan.md). Es la razón de que el sondeo del EDA (train hasta 2023, test 2025, dos períodos alcistas) diera +1.1% y acá la mediana sea +0.1%
2. **La vol efectiva es neutral al drift y gana en los 7 folds.** El target log(rv/HV) no ve si la acción subió o bajó, solo cuánto se movió, y BS pone el precio sin drift. Gana a BS con HV en todos los folds (mediana +1.3%) y al mercado en 6 de 7 (mediana +0.8%). No es solo un ajuste de nivel de la HV, escalar la HV por una constante (la mediana de rv/HV del train) da +0.2% y 0.0% en f1 y f4 contra +0.7% y +1.2% del HGB
3. **El VIX y la tasa empeoran todo.** Con ellas la vol efectiva pierde contra BS en el fold 1 (sección siguiente y curva de aprendizaje). Son constantes dentro de cada fecha y el árbol las usa para recordar el nivel de vol de cada período de train. Confirma senal.md, quedan fuera de la config por defecto de los sondeos y solo entran regularizadas o en interacciones
4. **El lineal no sirve ni de escala.** El pago es muy no lineal en moneyness (codo en el strike) y una recta sobre 4 features pierde 5% a 22%. Cualquier modelo lineal tiene que trabajar sobre una base que ya sea un precio (BS) o con splines
5. **BS con IV anterior y el mercado empatan entre sí** (diferencia menor a 0.2% en todos los folds) y le ganan a BS con HV por 1% en mediana, como en el EDA

## Con VIX y tasa como features

Mismo baseline con `log_vix`, `pend_vix` y `tasa_3m` como features (`baseline_folds.csv`). Mejora sobre BS con HV

| Modelo | f1 | f2 | f3 | f4 | f5 | f6 | f7 | Mediana |
|---|---|---|---|---|---|---|---|---|
| HGB directo | -18.9% | **-64.5%** | -10.1% | -22.1% | +0.3% | +2.6% | +0.7% | -10.1% |
| HGB vol efectiva | -4.1% | +0.3% | +1.2% | +1.2% | +2.2% | +2.8% | -1.6% | +1.2% |

- Con las features de mercado la vol efectiva pasa de ganar los 7 folds a perder 2 (f1 y f7) y contra el mercado su mediana cae de +0.8% a -0.1%. El directo se rompe en 2022 S2 (-64%)
- Las features de mercado solo ayudan en los folds donde el período de validación se parece al de train (f5 y f6). Es memorización de fecha, se descartan de la configuración por defecto

## Lectura cara o barata (HGB vol efectiva)

Con la vol efectiva el bid supera al valor del modelo en 37% a 50% de las filas ("cara", conviene vender) y el ask queda por debajo solo en 1% a 5% ("barata"). El pago sobre el bid de las caras es 0.98 a 1.10 (mediana 1.01, venderlas al bid pierde apenas) y el pago sobre el ask de las baratas 0.88 a 1.03 (mediana 0.91, comprarlas al ask pierde). Ninguna de las dos lecturas es rentable de forma estable todavía, el sesgo bajo en las OTM infla las "caras". Es lo primero que tiene que mejorar un modelo de colas (ver plan.md)

## Reproducir

```
.venv/Scripts/python scripts/baseline.py folds --muestra 1000000 --sin-mercado   # unos 30 minutos
.venv/Scripts/python scripts/baseline.py folds --muestra 1000000                 # con VIX y tasa
```
