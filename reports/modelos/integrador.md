# Integración de la búsqueda y elección del modelo final (agente integrador)

Reporte incremental, se completa a medida que terminan las corridas

## Protocolo

- Cache de selección por fold (1 M filas de train, validación completa) más las 16 features nuevas de C2 pegadas desde `%TEMP%/opciones_features` con verificación de claves fila a fila
- Target siempre la vol efectiva `log(rv_hasta_venc / base)` con base IV ATM anterior (HV si falta), valuación con la capa de precio
- Capa ajustada en 500 mil filas de train con el log de la vol fuera de muestra (3 grupos por vencimiento, semilla 42), como en `colas.py`. El punto de partida A usa la corrección pooled en muestra, igual que `VolModel`
- Comparación con la mejora del ECM sobre `p_bs_hv` (media f1 a f6, f7 aparte), también sobre `p_bs_iv_prev`, `p_mid` y `p_mid` líquido (spread relativo hasta 15%), sesgo precio sobre pago total y por tramo de moneyness
- Código `scripts/sel_integrador.py` (ajustar, evaluar, ensamble, optuna, confirmar, tamano), predicciones del log de la vol en `%TEMP%/opciones_integrador`
- 14 hilos, sin commits ni decisiones logueadas, el test no se miró

## Modelos de vol y capas que se combinan

| Nombre | Estimador | Features | Pesos |
|---|---|---|---|
| `start` | HGB `max_iter=100`, resto por defecto | 30 de la cache | no |
| `colas_c2_w3` | HGB de colas (200 iteraciones, lr 0.05, 31 hojas, hoja mínima 1000) | C2 (45) | (vega por sigma)^3 |
| `arb_c2_w3` | HGB de arboles (cuantil 0.5, lr 0.0566, 252 iteraciones, profundidad 2, 22 hojas, hoja mínima 2012, L2 11.8, max_features 0.35, max_bins 63, interacción contrato contra acción extendida a C2) | C2 | vega^3 |
| `xgb_c2_w3` | XGB pseudohuber (pendiente 0.15), profundidad 3, eta 0.06, 380 árboles, colsample 0.35, lambda 10, misma interacción | C2 | vega^3 |
| `lin_c2_w3` | Huber lineal de familias (epsilon 1.13, alpha 4.18, cuadrados y productos de 6 features, 200 mil filas) | C2 | vega^3 |
| `mlp_c2_w3` | MLP de familias (128, 64), 3 semillas, corte temprano temporal | C2 | vega^3 |

Capas, `pooled` (factor por tramo de moneyness, el punto de partida), `colas` (t de Student nu 15.65, días hábiles, factor spline en z por 2 plazos, shrink 0.625), `bd` (BS en días hábiles sin factor), `bs` (BS sin nada)

## Ronda 1, candidatos de árboles y ablaciones (7 folds, validación completa)

Mejora en % sobre BS con HV por fold (`integrador_hgb_folds.csv`, `integrador_hgb_resumen.csv`)

| Candidato | f1 | f2 | f3 | f4 | f5 | f6 | media f1 a f6 | **f7** | mid media | mid f7 | OTM lejos | OTM muy lejos |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| A punto de partida | 0.83 | 1.62 | 1.40 | 1.51 | 2.46 | 2.96 | 1.80 | 1.41 | 0.91 | 0.36 | 1.09 | 1.04 |
| B, C2 más vega^3 más capa (HGB de colas) | 0.90 | 1.68 | 1.55 | 1.54 | 2.52 | 3.23 | 1.90 | **1.55** | 1.01 | **0.50** | 1.01 | 0.96 |
| C, ídem con el HGB robusto de arboles | 0.99 | 1.72 | 1.52 | 1.49 | 2.58 | 3.19 | **1.92** | 1.43 | 1.03 | 0.38 | 0.91 | 0.85 |
| C sin restricción de interacción | 1.00 | 1.72 | 1.53 | 1.50 | 2.58 | 3.21 | 1.92 | 1.45 | 1.04 | 0.40 | 0.92 | 0.86 |
| C con pérdida cuadrática | 0.92 | 1.70 | 1.49 | 1.49 | 2.57 | 3.17 | 1.89 | 1.49 | 1.00 | 0.44 | 0.97 | 0.91 |
| C sin pesos | 0.97 | 1.65 | 1.48 | 1.56 | 2.45 | 3.26 | 1.89 | 1.45 | 1.01 | 0.40 | 0.97 | 0.93 |
| B sin pesos | 0.96 | 1.64 | 1.52 | 1.57 | 2.44 | 3.30 | 1.90 | 1.49 | 1.02 | 0.44 | 1.02 | 0.99 |
| B sin C2 (30 features, es el mejor de colas) | 0.94 | 1.73 | 1.54 | 1.53 | 2.57 | 3.15 | 1.91 | 1.49 | 1.02 | 0.44 | 1.00 | 0.91 |
| B con capa bd (sin factor ni t) | 0.85 | 1.72 | 1.56 | 1.43 | 2.56 | 3.23 | 1.89 | 1.42 | 0.99 | 0.37 | 0.93 | 0.82 |
| B con capa pooled | 0.81 | 1.63 | 1.50 | 1.61 | 2.41 | 3.10 | 1.84 | 1.59 | 0.95 | 0.54 | 1.13 | 1.09 |
| C con capa bd | 0.81 | 1.77 | 1.52 | 1.30 | 2.56 | 3.14 | 1.85 | 1.20 | 0.97 | 0.14 | 0.79 | 0.67 |
| C con capa pooled | 0.81 | 1.62 | 1.42 | 1.59 | 2.48 | 3.09 | 1.84 | 1.52 | 0.96 | 0.47 | 1.11 | 0.96 |
| C con BS sin nada | 0.71 | 1.75 | 1.50 | 1.18 | 2.51 | 3.07 | 1.79 | 1.03 | 0.90 | -0.03 | 0.72 | 0.60 |

Sesgo precio sobre pago como mediana de f1 a f6. Todos ganan los 7 folds a BS con HV, todos menos "C con BS sin nada" ganan los 7 al mercado y a BS con IV anterior. Sesgo total entre 0.98 y 1.01

Pareado por vencimiento contra A, 7 folds juntos (510 vencimientos, ECM sumado por vencimiento, `integrador_hgb_pareado.csv`)

| Candidato | baja del ECM | vencimientos donde gana | t pareado p | Wilcoxon p |
|---|---|---|---|---|
| B | 0.105% | 301 | 0.010 | 0.030 |
| C | 0.107% | 296 | 0.007 | 0.080 |
| C sin interacción | 0.118% | 305 | 0.004 | 0.009 |
| C cuadrática | 0.091% | 300 | 0.017 | 0.039 |
| C sin pesos | 0.097% | 289 | 0.008 | 0.64 |
| B sin pesos | 0.112% | **328** | 0.008 | **0.0004** |
| B sin C2 | 0.103% | 295 | 0.001 | 0.001 |
| B capa bd | 0.071% | 299 | 0.14 | 0.24 |
| B capa pooled | 0.065% | 201 | 0.045 | 0.007 (pierde el típico) |
| C capa bd | 0.009% | 281 | 0.87 | 0.77 |
| C capa pooled | 0.057% | 161 | 0.13 | 2e-6 (pierde el típico) |
| C BS sin nada | -0.076% | 274 | 0.26 | 0.13 |

### Lectura

- **Las piezas no se suman.** Cada una por separado (C2 sola, pesos solos, pérdida robusta sola) lleva la media de 1.80% a 1.89 a 1.91%, y juntas quedan en 1.90 a 1.92%. Todas atacan lo mismo, los vencimientos de vol alta donde el error en precio es grande (C2 trae vols realizadas recientes, los pesos ponen el foco en las filas con vega alta, la pérdida robusta deja de perseguir los saltos). Las diferencias entre B, C y sus variantes son de 1 a 3 bp, dentro del piso de ruido (2 a 3 bp)
- **La pérdida robusta necesita la capa.** Con la mediana el modelo predice la mediana del log de la vol, que está por debajo de su media, y BS sin corrección subvalúa (C con BS sin nada, 0.60 en OTM muy lejos y f7 1.03%, peor que A). El factor de la capa repone el nivel. Con pérdida cuadrática la capa suma menos (B con capa bd ya da 1.89)
- **La restricción de interacción no aporta** (C sin ella empata o mejora 0.2 bp). Se descarta por simplicidad
- **La capa de colas suma sobre pooled 5 a 8 bp** en f1 a f6 con los modelos nuevos, el pooled gana en f7 pero sobrevalúa las OTM lejanas (1.09 a 1.13)
- Las OTM muy lejos quedan entre 0.85 (C) y 0.99 (B sin pesos) en la mediana, en f7 todos subvalúan (0.59 a 0.67), el régimen de 2025 sorprende al alza
- Contra el mercado líquido (spread hasta 15%) la mejora es casi nula en f1 a f6 (0.1%) y negativa en f7 (-0.6 a -0.7%) para todos, A incluido. Donde el mercado es líquido su precio ya es tan bueno como el modelo, la ventaja está en las cotizaciones ilíquidas

## Ronda 2, otras familias con C2, pesos y capa (7 folds, validación completa)

`integrador_otros_*.csv`

| Candidato | f1 | f2 | f3 | f4 | f5 | f6 | media f1 a f6 | **f7** | mid media | mid f7 | OTM lejos | OTM muy lejos | baja ECM vs A | gana | t p |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| D, XGB pseudohuber | 0.96 | 1.71 | 1.50 | 1.60 | 2.52 | 3.25 | **1.92** | 1.54 | 1.03 | 0.49 | 1.00 | 0.91 | **0.128%** | 302 | 0.001 |
| E lin, Huber lineal con pesos | 0.90 | 1.74 | 1.54 | 1.50 | 2.40 | 3.18 | 1.88 | **1.66** | 0.96 | **0.62** | 1.00 | 0.92 | 0.088% | 234 | 0.08 |
| E lin sin pesos | 0.77 | 1.62 | 1.49 | 1.52 | 2.24 | 3.19 | 1.80 | 1.55 | 0.91 | 0.49 | 1.03 | 0.99 | 0.025% | 271 | 0.53 |

- D confirma que la pérdida robusta funciona igual en XGB, empata con C (1.92) y mejora f7 (1.54 contra 1.43). Es el de mayor baja del ECM pareado contra A, pero la diferencia con B y C es de 2 bp
- Los pesos por vega son lo que más le sirve al lineal (+8 bp en f1 a f6, +11 en f7). El lineal pierde contra BS con IV anterior en un fold (6 de 7) y le gana a A en menos de la mitad de los vencimientos (234 de 510), su ganancia viene de pocos vencimientos grandes. Tiene el mejor f7 de todos (1.66), candidato para ensamble
| E mlp, MLP (128, 64) 3 semillas con pesos | 0.70 | 1.69 | 1.48 | 1.69 | 2.45 | 3.16 | 1.86 | 1.39 | 0.98 | 0.34 | | 1.03 | 0.052% | 288 | 0.23 |

- El MLP con pesos y C2 queda abajo de los árboles (1.86, f7 1.39 igual que A) y pierde f1 contra A. Es caro (4 a 5 minutos por fold con los ajustes fuera de muestra) y no se distingue de A en el pareado

## Ronda 3, ensambles en el log de la vol (F)

El log de la vol de cada modelo se promedia con pesos (en train fuera de muestra y en validación) y la capa de colas se reajusta sobre el promedio. Pesos elegidos en una grilla del simplex con paso 0.1 sobre colas_c2_w3 (HGB cuadrático), xgb_c2_w3 (XGB pseudohuber) y lin_c2_w3 (Huber lineal), con la media de la mejora sobre BS con HV en f1 a f6 en la submuestra `u < 0.25` (`integrador_ens_colas_c2_w3_xgb_c2_w3_lin_c2_w3.csv`)

- La superficie es plana, el mejor (0.3, 0.4, 0.3) da 1.924% y decenas de combinaciones quedan a menos de 0.02 bp. Los modelos solos dan 1.885% (HGB), 1.905% (XGB) y 1.856% (lineal), el promedio de árboles solo 1.911%. Lo que suma es meter al lineal, cuyos errores difieren por fold

Validación completa, 7 folds (`integrador_ens_*.csv`)

| Candidato | f1 | f2 | f3 | f4 | f5 | f6 | media f1 a f6 | **f7** | mid media | mid f7 | OTM lejos | OTM muy lejos | baja ECM vs A | gana | t p | Wilcoxon p |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| A | 0.83 | 1.62 | 1.40 | 1.51 | 2.46 | 2.96 | 1.80 | 1.41 | 0.91 | 0.36 | 1.09 | 1.04 | | | | |
| F, pesos 0.3 HGB, 0.4 XGB, 0.3 lineal | 0.97 | 1.75 | 1.56 | 1.58 | 2.53 | 3.27 | 1.94 | **1.62** | 1.04 | 0.57 | 1.00 | 0.90 | 0.148% | 300 | 0.0006 | 0.011 |
| F igual, un tercio cada uno | 0.97 | 1.75 | 1.56 | 1.58 | 2.53 | 3.27 | 1.94 | **1.62** | 1.04 | 0.57 | 1.00 | 0.90 | 0.148% | 299 | 0.0007 | 0.012 |
| F con MLP (0.25 MLP, el resto como F) | 0.95 | 1.75 | 1.55 | 1.62 | 2.54 | 3.27 | **1.95** | 1.59 | 1.05 | 0.54 | 1.02 | 0.93 | 0.151% | 300 | 0.0003 | 0.004 |
| F solo árboles (HGB y XGB a medias) | 0.95 | 1.71 | 1.54 | 1.58 | 2.54 | 3.26 | 1.93 | 1.56 | 1.04 | 0.51 | 1.00 | 0.93 | 0.133% | 301 | 0.001 | 0.016 |

- El ensamble de tres familias es el primer candidato que se separa del resto en f7 (1.62 contra 1.43 a 1.55 de B, C y D) y mejora todos los folds contra A. Con pesos iguales da lo mismo que con los pesos elegidos en f1 a f6, la ganancia no viene de ajustar pesos (no hay sobreajuste de la grilla)
- Sumar el MLP no cambia nada (1 bp en f1 a f6, -3 bp en f7) y cuesta el doble de tiempo, se descarta

## Optuna sobre el HGB con C2, pesos y capa (`integrador_optuna.csv`)

35 trials (14 completos, 21 podados por fold), TPE multivariado semilla 42, MedianPruner, journal `%TEMP%/opciones_optuna/integrador.journal` (sqlite bloqueado por la política de Windows). Espacio, pérdida (cuadrática, absoluta, cuantil 0.5), lr, iteraciones, hojas, profundidad, hoja mínima, L2, max_features, max_bins, restricción de interacción, potencia de los pesos (vega^2 a vega^4) y la capa reajustada en nu y shrink. Objetivo media de la mejora sobre BS con HV en f1 a f6 (submuestra `u < 0.25`) más 2 veces la suma de folds negativos. Para que un trial entre en 3 a 6 minutos la capa se ajusta con el log de la vol en muestra (con hojas de cientos de filas la diferencia con fuera de muestra es chica, la confirmación usa fuera de muestra). Arrancó con las configuraciones de arboles y de colas encoladas

- Mejor trial 31, **pérdida absoluta**, lr 0.0875, 360 iteraciones, 34 hojas, profundidad 4, hoja mínima 353, L2 0.058, max_features 0.65, max_bins 255, interacción contrato contra acción, vega^3, capa con nu 10.3 y shrink 0.62. Objetivo 1.920% contra 1.892% de la configuración de arboles encolada y 1.883% de la de colas, +2.8 bp en la submuestra
- Los 8 mejores trials tienen pérdida absoluta, profundidad 4, vega^3 y shrink 0.54 a 0.71. Cuantil 0.5 queda en 1.898% y la cuadrática en 1.883%. nu entre 5 y 17 da lo mismo (meseta ancha, como encontró colas)
- Comparado con arboles el óptimo se movió a árboles algo más profundos y menos regularizados, los pesos y C2 permiten más detalle sin sobreajustar

## Tamaño de train (ensamble F con pesos iguales, `integrador_tamano_F_igual_{2000000,4000000}.csv`)

| Fold | 1 M filas | 2 M filas | 4 M filas |
|---|---|---|---|
| f1 | 0.97 | 0.96 | 1.05 |
| f4 | 1.58 | 1.60 | 1.59 |
| f7 | 1.62 | 1.65 | 1.61 |

Mejora en % sobre BS con HV con la validación completa, las features de C2 se construyen al vuelo para las filas nuevas con `features_extra.build`. No hay tendencia, los cambios van de -1 a +8 bp sin orden (f1 baja con 2 M y sube con 4 M), es la variación de qué filas entran en la muestra. La curva sigue plana desde 1 M como encontraron plan.md y arboles. Para el modelo final se sugieren 2 M filas, el doble de lo validado, con costo moderado (unos 4 minutos de ajuste del ensamble) y sin riesgo de cambiar el comportamiento

## Ronda 4, el HGB de Optuna solo y en ensamble (7 folds, validación completa, `integrador_opt_*.csv`)

| Candidato | f1 | f2 | f3 | f4 | f5 | f6 | media f1 a f6 | **f7** | mid media | mid f7 | OTM lejos | OTM muy lejos | baja ECM vs A | gana | t p | Wilcoxon p |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| O, HGB de Optuna con su capa (nu 10.3, shrink 0.62) | 1.01 | 1.70 | 1.53 | 1.58 | 2.59 | 3.24 | 1.94 | 1.48 | 1.05 | 0.42 | 0.98 | 0.93 | 0.130% | 301 | 0.002 | 0.047 |
| O con la capa de colas | 1.01 | 1.69 | 1.53 | 1.59 | 2.58 | 3.24 | 1.94 | 1.50 | 1.05 | 0.44 | 0.97 | 0.89 | 0.132% | 297 | 0.001 | 0.085 |
| F opt, O más XGB más lineal a tercios | 1.00 | 1.75 | 1.55 | 1.59 | 2.54 | 3.26 | **1.95** | 1.60 | 1.05 | 0.55 | 0.99 | 0.89 | 0.150% | 298 | 0.0005 | 0.005 |
| F opt HGB más lineal a medias | 0.99 | 1.75 | 1.56 | 1.58 | 2.54 | 3.25 | 1.94 | **1.61** | 1.04 | 0.56 | 0.98 | 0.89 | 0.144% | 275 | 0.001 | 0.13 |

- El HGB de Optuna solo sube a 1.94 en f1 a f6 (+4 bp sobre B y +2 sobre C), es el mejor modelo individual, pero en f7 queda en 1.48 (B 1.55). La mejora en f1 a f6 es parcialmente sobreajuste a esos folds, como se esperaba de 35 trials sobre los mismos 6 folds
- En el ensamble el HGB de Optuna y el de colas son intercambiables (F opt 1.95 y 1.60 contra F igual 1.94 y 1.62). Lo que sostiene a f7 es el lineal

## Confirmación final con `evaluation.evaluate` (7 folds, validación completa, IC por bloques de vencimiento, 300 remuestreos)

`integrador_confirmar_evaluate.csv` (mejora por rival y fold con IC), `integrador_confirmar_tramos.csv`, `integrador_confirmar_pareado.csv` y `integrador_confirmar_pareado_todos.csv`

Mejora en % por rival

| Candidato | rival | f1 | f2 | f3 | f4 | f5 | f6 | media f1 a f6 | **f7** |
|---|---|---|---|---|---|---|---|---|---|
| A | BS con HV | 0.83 | 1.62 | 1.40 | 1.51 | 2.46 | 2.96 | 1.80 | 1.41 |
| A | BS con IV anterior | 1.02 | 0.37 | 0.78 | 0.28 | 1.89 | 0.92 | 0.88 | 0.55 |
| A | mercado | 1.12 | 0.34 | 0.78 | 0.32 | 2.05 | 0.88 | 0.91 | 0.36 |
| A | mercado líquido | 0.33 | -0.40 | 0.03 | -0.14 | 0.52 | -0.20 | 0.02 | -0.68 |
| B | BS con HV | 0.90 | 1.68 | 1.55 | 1.54 | 2.52 | 3.23 | 1.90 | 1.55 |
| B | BS con IV anterior | 1.10 | 0.45 | 0.94 | 0.21 | 1.96 | 1.23 | 0.98 | 0.70 |
| B | mercado | 1.19 | 0.40 | 0.92 | 0.26 | 2.12 | 1.15 | 1.01 | 0.50 |
| B | mercado líquido | 0.38 | -0.42 | 0.18 | -0.19 | 0.56 | 0.04 | 0.09 | -0.59 |
| O | BS con HV | 1.01 | 1.70 | 1.53 | 1.58 | 2.59 | 3.24 | 1.94 | 1.48 |
| O | mercado | 1.30 | 0.41 | 0.91 | 0.34 | 2.18 | 1.17 | 1.05 | 0.42 |
| **F igual** | BS con HV | 0.97 | 1.75 | 1.56 | 1.58 | 2.53 | 3.27 | **1.94** | **1.62** |
| **F igual** | BS con IV anterior | 1.17 | 0.52 | 0.95 | 0.19 | 1.98 | 1.28 | 1.01 | 0.76 |
| **F igual** | mercado | 1.26 | 0.47 | 0.93 | 0.26 | 2.13 | 1.20 | 1.04 | 0.57 |
| **F igual** | mercado líquido | 0.46 | -0.33 | 0.19 | -0.20 | 0.56 | 0.07 | 0.12 | -0.51 |
| F opt HGB más lineal | BS con HV | 0.99 | 1.75 | 1.56 | 1.58 | 2.54 | 3.25 | 1.94 | 1.61 |

- Todos ganan los 7 folds a BS con HV, a BS con IV anterior y al mercado. Contra el mercado líquido nadie gana de forma sistemática, ganan 3 o 4 folds de 7 y pierden f7 (en f7 F igual -0.51% con IC -1.29% a +0.06%, A -0.68% con IC que excluye cero)
- En f7 hay 24 vencimientos, el IC de la mejora sobre BS con HV de F igual es 0.71% a 2.57% (A 0.58% a 2.21%). Sobre el mercado los IC de f7 cruzan cero para todos
- Sesgo total precio sobre pago 0.97 a 1.02 por fold en todos, f1, f4 y f7 subvalúan (0.97) porque en esos semestres la vol sorprendió al alza

Sesgo por tramo de moneyness (precio sobre pago)

| Candidato | tramo | f1 | f2 | f3 | f4 | f5 | f6 | f7 |
|---|---|---|---|---|---|---|---|---|
| A | OTM lejos | 0.95 | 1.21 | 1.10 | 0.67 | 1.07 | 1.16 | 0.90 |
| A | OTM muy lejos | 0.86 | 1.32 | 1.04 | 0.55 | 1.04 | 1.18 | 0.81 |
| B | OTM lejos | 0.86 | 1.09 | 1.01 | 0.63 | 1.07 | 1.02 | 0.75 |
| B | OTM muy lejos | 0.86 | 1.19 | 0.91 | 0.53 | 1.00 | 1.02 | 0.63 |
| F igual | OTM lejos | 0.88 | 1.09 | 1.00 | 0.63 | 1.03 | 1.00 | 0.76 |
| F igual | OTM muy lejos | 0.87 | 1.19 | 0.87 | 0.50 | 0.94 | 0.97 | 0.64 |

B y F calibran las colas casi igual, más cerca de 1 que A en los folds de vol normal (f2, f3, f5, f6) y algo peor en los de sorpresa al alza (f4, f7). ATM, ITM e ITM profunda quedan entre 0.86 y 1.03 en todos

Pareado por vencimiento, 7 folds juntos (510 pares fold y vencimiento, ECM sumado por vencimiento)

| Comparación | baja del ECM | vencimientos donde gana | IC 95% de la diferencia media | t p | Wilcoxon p | sign flip p |
|---|---|---|---|---|---|---|
| B contra A | 0.105% | 301 | 0.13 a 0.72 | 0.010 | 0.030 | 0.005 |
| O contra A | 0.130% | 301 | 0.23 a 0.85 | 0.002 | 0.047 | 0.0003 |
| **F igual contra A** | **0.148%** | 299 | 0.26 a 0.91 | 0.0007 | 0.012 | 0.0002 |
| F opt HGB más lineal contra A | 0.144% | 275 | 0.25 a 0.90 | 0.001 | 0.13 | 0.0004 |
| **F igual contra B** | 0.043% | 243 | 0.10 a 0.24 | 1e-5 | 0.052 | 5e-5 |
| F igual contra O | 0.018% | 263 | -0.08 a 0.20 | 0.35 | 0.30 | 0.37 |
| F opt HGB más lineal contra F igual | -0.004% | 206 | -0.05 a 0.02 | 0.52 | 0.003 | 0.53 |

(diferencia media del SSE por vencimiento, positiva cuando el candidato tiene menos error)

## Modelo elegido, F igual

**Ensamble de tres familias con pesos iguales en el log de la vol efectiva, valuado con la capa de colas**, configuración exacta en `config/modelo_final.json`

- Target `log(rv_hasta_venc / base)`, base IV ATM anterior (HV si falta), pesos de train (vega por sigma)^3, las 45 features de C2
- HGB cuadrático de colas (200 iteraciones, lr 0.05, 31 hojas, hoja mínima 1000), XGB pseudohuber (pendiente 0.15, profundidad 3, eta 0.06, 380 árboles, colsample 0.35, lambda 10, restricción contrato contra acción) y Huber lineal con cuadrados y productos de 6 features (epsilon 1.13, alpha 4.18), los tres con semilla 42
- Promedio simple de los tres log de la vol, capa t de Student nu 15.65 en días hábiles con factor spline en z por 2 plazos encogido 0.625, ajustada con el log de la vol fuera de muestra en train
- Train sugerido 2 M filas

Por qué

- Es el único candidato que mejora a B (el mejor modelo simple) con evidencia, -0.043% de ECM en el pareado con IC que excluye cero y t p 1e-5, +4 bp en f1 a f6 y +7 bp en f7, por encima del piso de ruido de 2 a 3 bp. Contra A, el punto de partida, es el de mayor baja del ECM (0.148%) y gana los 7 folds a los tres rivales
- No depende de pesos ajustados, con los pesos elegidos en f1 a f6 (0.3, 0.4, 0.3) da lo mismo que a tercios, y su ventaja aparece en f7, que no se usó para tunear pero sí para desempatar contra O (1.62 contra 1.55 de B y 1.48 de O, en f1 a f6 F y O empatan con p 0.35). La elección sobre B se sostiene sin f7 por el pareado en f1 a f6. El HGB de Optuna es mejor solo en f1 a f6 y peor en f7, señal de sobreajuste a los folds de tuning
- Las colas quedan calibradas como B (diferencias de 0.01 a 0.04 en el sesgo por tramo, en ambos sentidos)
- Contra él, gana a B en el promedio pero no en el vencimiento típico (243 de 510, Wilcoxon p 0.05), su ventaja está en los vencimientos de vol alta, que son los que más pesan en el ECM del pago. Si se prioriza la simplicidad, B (un solo HGB con la misma capa) es la alternativa con 4 a 7 bp menos y Wilcoxon a favor contra A
- Costo, ajustar los tres modelos con 1 M filas lleva unos 3 minutos (HGB 40 s, XGB 40 s, lineal 2 minutos con los ajustes fuera de muestra para la capa)

## Qué no funcionó o no sumó

- Sumar las piezas, C2, pesos y pérdida robusta, una sobre otra no acumula ganancia (cada una sola da casi lo mismo que todas juntas)
- La pérdida robusta sin la capa de colas (mediana del log de la vol valuada con BS) subvalúa y queda peor que el punto de partida
- La restricción de interacción contrato contra acción, neutra
- El MLP (solo y en el ensamble), costoso y sin ganancia, f1 y f7 peores que A
- El tuning de Optuna del HGB, +2 a +4 bp en f1 a f6 que no se ven en f7
- Más filas de train (2 M y 4 M), sin tendencia

## Para la presentación

- El modelo final no predice el precio sino la **volatilidad efectiva** hasta el vencimiento (cuánto se va a mover la acción relativo a la IV ATM de ayer) y la convierte en precio con Black-Scholes más una capa de colas. Aprender el precio directo copia el drift del período
- Selección en dos etapas, cuatro búsquedas en paralelo (features, árboles, otras familias, colas) y una integración que las combinó con ablaciones de a una pieza, todo en 7 folds walk forward con f7 reservado para confirmar
- Lo que más movió el resultado no fue el algoritmo sino **qué le pedimos al modelo**, pesar cada fila por cuánto pesa su error en el precio (vega^3), una pérdida que no persiga los saltos, días hábiles y colas gruesas en la valuación. Los hiperparámetros casi no importan (meseta ancha)
- Las mejoras no se suman, todas atacan los mismos vencimientos de vol alta. Por eso el paso final fue un **ensamble de tres familias distintas** (dos árboles y un lineal robusto), cuyo valor está en que se equivocan en folds distintos
- Resultado contra el punto de partida (HGB simple), media f1 a f6 de 1.80% a 1.94% sobre BS con HV y f7 de 1.41% a 1.62%. Contra el precio de mercado de 0.91% a 1.04% y f7 de 0.36% a 0.57%. Gana los 7 folds a los tres rivales, pareado por vencimiento ECM 0.15% menor con p 0.0007
- La ganancia es chica en ECM porque el pago de una opción es muy ruidoso (lo domina el azar del precio final), pero es consistente, y el mismo modelo con pesos iguales la repite en f7, que no se usó para tunear (sí para desempatar contra O)
- Límites, contra el mercado líquido (spread hasta 15%) no hay ventaja, el valor del modelo está en las opciones ilíquidas. Las OTM lejanas quedan bien calibradas en regímenes normales y se subvalúan cuando la vol sorprende al alza (2022 S2 y 2025, 0.50 a 0.64), nada ajustado en el pasado lo puede anticipar

## Decisiones propuestas para loguear

1. Modelo final F igual (`config/modelo_final.json`), test pareado por vencimiento contra A y contra B (`stats.paired_compare`, tabla de arriba), parámetros del json, run `integrador_confirmar_confirmar`
2. Features C2 (45) para el modelo final, ablación B contra B sin C2 y features_extra.md
3. Pesos (vega por sigma)^3 en el ajuste del modelo de vol, ablaciones B sin pesos, C sin pesos y E lin sin pesos (los pesos importan sobre todo para el lineal, +8 bp)
4. Capa de colas (t nu 15.65, días hábiles, spline en z encogido 0.625) ajustada fuera de muestra, ablaciones de capa bd, pooled y BS, en especial que la pérdida robusta la necesita
5. Pesos iguales en el ensamble, la grilla en f1 a f6 es plana y los pesos elegidos dan lo mismo que a tercios
6. Train del modelo final con 2 M filas, curva plana de 1 M a 4 M (`integrador_tamano_*`)
7. Descartar MLP, restricción de interacción y el HGB de Optuna (sobreajusta a f1 a f6)

## Reproducir

```
set OMP_NUM_THREADS=14
.venv/Scripts/python scripts/sel_integrador.py ajustar --modelos start colas_c2_w3 xgb_c2_w3 lin_c2_w3        # 2 a 4 min por fold
.venv/Scripts/python scripts/sel_integrador.py evaluar --cands A B C D E_lin --tag base                     # ablaciones con los nombres de CANDS
.venv/Scripts/python scripts/sel_integrador.py ensamble --modelos colas_c2_w3 xgb_c2_w3 lin_c2_w3 --paso 0.1 --sub 0.25
.venv/Scripts/python scripts/sel_integrador.py optuna --sub 0.25 --trials 40 --minutos 130
.venv/Scripts/python scripts/sel_integrador.py confirmar --cands A B O F_igual F_opt_hgb_lin --tag confirmar
.venv/Scripts/python scripts/sel_integrador.py tamano --cands F_igual --filas 2000000 --folds f1 f4 f7
```

Los ensambles y el HGB de Optuna se definen en `%TEMP%/opciones_integrador/extra_cands.json` y `extra_specs.json` (F igual es `{"pesos": {"colas_c2_w3": 1/3, "xgb_c2_w3": 1/3, "lin_c2_w3": 1/3}}` con la capa `colas`)

## Tiempos

- Ajuste con 1 M filas y 3 ajustes fuera de muestra más el completo, por fold, HGB 30 a 40 s, HGB robusto 40 s, HGB de Optuna 125 s, XGB 40 s, lineal 100 a 130 s, MLP 4 a 5 minutos
- Evaluación de un candidato con la capa de colas en la validación completa, unos 20 s por fold
- Optuna, 35 trials en 130 minutos (3 a 7 minutos por trial con 6 folds). Grilla del ensamble, 66 combinaciones en una hora. Confirmación con `evaluate`, 4 minutos por fold para 5 candidatos
- Total de la integración unas 4 horas y media
