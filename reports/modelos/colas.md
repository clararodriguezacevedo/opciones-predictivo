# Agente colas, capa de precio, target y pesos (búsqueda nocturna fase 4)

## Resumen

- Mejor configuración, modelo de vol fijo entrenado con **pesos (vega por sigma)^3** y capa **t de Student nu 15.65, tiempo en días hábiles, factor suave en z por plazo** (`colas_mejor.json`, clave `mejor`)
- Mejora sobre BS con HV, media f1 a f6 **1.91%** (punto de partida 1.80%), mediana 1.64% (1.56%), **f7 1.49%** (1.42%). Sobre el mercado media 1.02% (0.91%), f7 0.44% (0.38%). Gana los 7 folds a los tres rivales
- Pareado por vencimiento contra el punto de partida (510 vencimientos, 7 folds), ECM 0.10% menor, gana en 298 vencimientos, t pareado p = 0.001, sign flip p = 0.0003, Wilcoxon p = 0.001, d de Cohen 0.15
- Sesgo precio sobre pago, total 1.00, OTM lejos 1.00 y OTM muy lejos 0.90 (mediana f1 a f6), sin corrección el modelo de vol da 0.86 y 0.74
- La capa de precio sola aporta poco al ECM (+0.03 a +0.06 puntos), lo que más suma son los pesos por vega (+0.07 a +0.10) y el tiempo en días hábiles (+0.03). El sesgo de las colas depende del régimen de cada fold (0.5 a 1.3), ninguna corrección ajustada en train lo elimina

Todo lo que pasa entre la vol predicha y el precio, con el modelo de vol fijo `hgb(max_iter=200, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=1000)`, 30 features de `bl.feature_list(sin_mercado=True)` y base "iv". Sin commits, sin decisiones logueadas, las propuestas van al final

## Piezas

| Archivo | Qué hace |
|---|---|
| `src/opciones/colas.py` | capa de precio reutilizable (`PriceLayer`), targets y pesos del modelo de vol (`vol_target`, `sample_weights`, `time_adj`) |
| `scripts/sel_colas_cache.py` | entrena el modelo de vol y sus variantes por fold, guarda log de la vol fuera de muestra en train (3 grupos por vencimiento), en muestra y en validación, más dispersión (poisson sobre el residuo al cuadrado y cuantiles 0.1 y 0.9) en `%TEMP%/opciones_colas` |
| `scripts/sel_colas_rvex.py` | vol realizada sin el día de reporte, salto de reporte realizado y modelos de difusión, probabilidad y tamaño del salto |
| `scripts/sel_colas.py` | grillas, estudios de Optuna y evaluación final pareada |

Protocolo, tuning con la media de la mejora sobre `p_bs_hv` en f1 a f6 (submuestra fija `u < 0.25` de la validación) con penalidad 2 veces la suma de folds negativos, f7 solo de confirmación. Optuna con TPE semilla 42 y MedianPruner por fold. El storage sqlite no funciona (la política de Windows bloquea la DLL `_util_cy` de sqlalchemy), se usó `JournalStorage` con archivo en `%TEMP%/opciones_optuna/colas.journal`, que también se retoma

## Resultados de exploración (f1 a f6, submuestra 0.25)

Media de la mejora sobre BS con HV, mínimo entre folds, mediana sobre el mercado, sesgo precio sobre pago en OTM lejos (0.10 a 0.20) y muy lejos (más de 0.20)

| Configuración | media bs_hv | mín | mediana mid | OTM lejos | OTM muy lejos |
|---|---|---|---|---|---|
| ref, BS sin corrección | 0.0177 | 0.0077 | 0.0090 | 0.85 | 0.74 |
| ref, pooled actual (ratio por tramo) | 0.0176 | 0.0083 | 0.0079 | 1.12 | 0.99 |
| ref, Gauss Hermite con s2 predicho | 0.0170 | 0.0094 | 0.0075 | 1.15 | 1.22 |
| ref, Gauss Hermite s constante 0.25 (Optuna) | 0.0180 | 0.0093 | 0.0088 | 1.04 | 1.04 |
| ref, t de Student nu 5 más pooled | 0.0178 | 0.0088 | 0.0082 | 1.18 | 1.10 |
| ref, Merton con salto de reporte | 0.0175 | 0.0078 | 0.0088 | 0.90 | 0.78 |
| ref, sonrisa por match en celdas z por plazo | 0.0179 | 0.0086 | 0.0084 | 1.22 | 1.23 |
| ref, isotónica del precio | 0.0130 | -0.0171 | 0.0047 | 1.22 | 1.26 |
| ref, factor por decil de precio | 0.0154 | -0.0049 | 0.0054 | 1.17 | 1.10 |
| ref, tiempo en días hábiles (bd) | 0.0180 | 0.0087 | 0.0090 | 0.93 | 0.82 |
| ref, mejor Optuna colas (t nu 5, bd, spline en z con plazo, shrink 0.78) | 0.0183 | 0.0092 | 0.0089 | 1.03 | 0.99 |
| pesos vega, BS | 0.0178 | 0.0078 | 0.0093 | 0.84 | 0.72 |
| pesos vega al cuadrado, BS | 0.0180 | 0.0077 | 0.0095 | 0.84 | 0.71 |
| pesos vega al cuadrado, bd, BS (mejor Optuna targets) | 0.0185 | 0.0087 | 0.0098 | 0.92 | 0.79 |
| base hv | 0.0161 | 0.0069 | 0.0085 | 0.85 | 0.73 |
| base blend | 0.0163 | 0.0074 | 0.0087 | 0.85 | 0.73 |
| target sin log (rv/base) | 0.0162 | 0.0077 | 0.0055 | 1.00 | 0.93 |
| target de varianza (rv/base)^2 | 0.0041 | -0.0027 | -0.0018 | 1.24 | 1.29 |
| target por día hábil (bd) | 0.0180 | 0.0087 | 0.0090 | 0.93 | 0.82 |
| target por día efectivo, fin de semana 0.2 (bd02) | 0.0180 | 0.0087 | 0.0090 | 0.92 | 0.82 |
| difusión sin reporte más salto de reporte predicho | 0.0180 | 0.0088 | 0.0090 | 0.93 | 0.82 |

Tablas completas en `colas_grilla_*_resumen.csv` y `colas_optuna_*.csv`

## Evaluación final

Validación completa, `scripts/sel_colas.py final --config reports/modelos/colas_mejor.json`, salidas `colas_final_folds.csv`, `colas_final_resumen.csv` (f1 a f6), `colas_final_pareado.json` y `colas_final_capas.json` (factores ajustados en cada fold)

Mejora sobre BS con HV por fold

| Configuración | f1 | f2 | f3 | f4 | f5 | f6 | media f1 a f6 | **f7** |
|---|---|---|---|---|---|---|---|---|
| punto de partida (hgb 100 iter, pooled) | 0.0083 | 0.0162 | 0.0141 | 0.0150 | 0.0246 | 0.0296 | 0.0180 | 0.0142 |
| ref, BS sin corrección | 0.0076 | 0.0170 | 0.0148 | 0.0128 | 0.0250 | 0.0307 | 0.0180 | 0.0113 |
| ref, días hábiles | 0.0086 | 0.0169 | 0.0146 | 0.0139 | 0.0252 | 0.0308 | 0.0183 | 0.0126 |
| ref, t nu 5, bd, spline en z | 0.0092 | 0.0168 | 0.0147 | 0.0148 | 0.0252 | 0.0306 | 0.0186 | 0.0134 |
| vega al cuadrado, bd | 0.0087 | 0.0174 | 0.0153 | 0.0141 | 0.0256 | 0.0313 | 0.0187 | 0.0139 |
| vega al cubo, bd | 0.0086 | 0.0177 | 0.0155 | 0.0143 | 0.0258 | 0.0315 | 0.0189 | 0.0138 |
| **vega al cuadrado, t nu 5.45, spline en z** | 0.0092 | 0.0174 | 0.0154 | 0.0146 | 0.0256 | 0.0313 | **0.0189** | **0.0142** |

Mejor configuración contra el mercado (`p_mid`) por fold 0.0121, 0.0046, 0.0091, 0.0021, 0.0216, 0.0105 y f7 0.0037 (punto de partida 0.0112, 0.0034, 0.0079, 0.0031, 0.0205, 0.0088, f7 0.0038). Contra BS con la IV anterior mediana 0.0101 (punto de partida 0.0086). Gana los 7 folds a los tres rivales

Sesgo precio sobre pago, mediana f1 a f6 (rango en los 7 folds)

| Configuración | total | OTM lejos | OTM muy lejos |
|---|---|---|---|
| punto de partida | 1.005 | 1.08 (0.66 a 1.20) | 1.00 (0.58 a 1.30) |
| ref, BS sin corrección | 0.992 | 0.86 (0.54 a 0.93) | 0.74 (0.41 a 0.96) |
| vega al cuadrado, bd | 0.996 | 0.92 (0.56 a 0.98) | 0.79 (0.43 a 1.00) |
| mejor | 1.002 | 1.07 (0.67 a 1.10) | 1.09 (0.62 a 1.29) |

Pareado por vencimiento contra el punto de partida (7 folds juntos, 510 vencimientos, ECM sumado por vencimiento)

| Configuración | baja relativa del ECM | vencimientos donde gana | t pareado p | Wilcoxon p | sign flip p |
|---|---|---|---|---|---|
| ref, BS sin corrección | -0.05% | 298 | 0.24 | 0.76 | 0.25 |
| ref, t, bd, spline en z | +0.034% | 340 | 0.06 | 2e-9 | 0.06 |
| vega al cuadrado, bd | +0.047% | 312 | 0.22 | 0.016 | 0.22 |
| vega al cubo, bd | +0.060% | 304 | 0.15 | 0.023 | 0.15 |
| **mejor** | **+0.072%** | **312** | **0.013** | **0.0005** | **0.011** |

El ECM está dominado por el ruido del pago, una baja de 0.07% del ECM equivale a +0.09 puntos de mejora sobre BS con HV (1.80% a 1.89% en f1 a f6), en f7 empata con el punto de partida (1.42%). El efecto es chico (d de Cohen 0.11) pero consistente

### Segunda ronda, pesos vega al cubo y a la cuarta (`colas_final2_*`)

| Configuración | f1 | f2 | f3 | f4 | f5 | f6 | media f1 a f6 | **f7** | mid media f1 a f6 | **mid f7** |
|---|---|---|---|---|---|---|---|---|---|---|
| punto de partida | 0.0083 | 0.0162 | 0.0141 | 0.0150 | 0.0246 | 0.0296 | 0.0180 | 0.0142 | 0.0091 | 0.0038 |
| vega^2, t nu 5.45, spline z | 0.0092 | 0.0174 | 0.0154 | 0.0146 | 0.0256 | 0.0313 | 0.0189 | 0.0142 | 0.0100 | 0.0037 |
| **vega^3, t nu 15.65, bd, spline z por 2 plazos** | 0.0095 | 0.0174 | 0.0154 | 0.0153 | 0.0257 | 0.0315 | **0.0191** | **0.0149** | 0.0102 | **0.0044** |
| vega^4, bd, BS | 0.0085 | 0.0180 | 0.0154 | 0.0145 | 0.0256 | 0.0317 | 0.0190 | 0.0139 | 0.0099 | 0.0034 |
| vega^4, misma capa que el mejor | 0.0095 | 0.0176 | 0.0152 | 0.0156 | 0.0255 | 0.0317 | 0.0192 | 0.0152 | 0.0102 | 0.0047 |

Pareado contra el punto de partida

| Configuración | baja del ECM | vencimientos donde gana | t p | Wilcoxon p | sign flip p | d |
|---|---|---|---|---|---|---|
| vega^3, t, bd, spline z | 0.102% | 298 | 0.001 | 0.001 | 0.0003 | 0.15 |
| vega^4, bd, BS | 0.062% | 297 | 0.18 | 0.08 | 0.18 | 0.06 |
| vega^4, t, bd, spline z | 0.106% | 288 | 0.003 | 0.012 | 0.001 | 0.13 |

El mejor del estudio todo3 (vega^4 con capa en muestra, mezcla de dos lognormales p 0.034 y ratio 2.8, bd, spline z por 3 plazos, `colas_final3_*`) da media f1 a f6 0.0192 y f7 0.0148, baja del ECM 0.099% (t p 0.008, sign flip p 0.005), empata con el elegido

Sesgo OTM lejos y muy lejos (mediana f1 a f6) del mejor 1.00 y 0.90, rango en los 7 folds 0.62 a 1.06 y 0.51 a 1.13. Vega^4 con la misma capa empata (la capa se ajustó con Optuna sobre vega^3), se elige vega^3 por tener mejores p y sesgo de colas más cerca de 1

## DTE 7 a 10

En esos plazos el modelo pierde contra BS con HV en f1 (-0.7% a -1.0% según la capa) y en f7 el punto de partida pierde -1.0%. La mejor configuración (vega^3) queda en -0.48% (f1), +1.15% (f2), +0.45%, +0.22%, +0.95%, +0.41% y f7 -0.01%, contra -0.82%, +1.13%, +0.43%, +0.05%, +0.90%, +0.42% y f7 -0.99% del punto de partida. El sesgo en esos plazos es 0.96 a 1.02, sin problema sistemático de nivel. Lo que mejora los plazos cortos es el tiempo en días hábiles (una opción de 8 días puede tener 5 o 6 ruedas) y los pesos por vega, no una corrección específica. Son 4% de las filas, la ganancia posible es chica

## Qué funcionó y qué no

- **Pesos por vega en el modelo de vol** es lo que más aporta. El juez es el ECM del pago y el error de log vol se traduce a precio por vega por sigma, pesar las filas de train por (vega por sigma de la base) a la potencia 2 o 3 sube la media de f1 a f6 de 1.80% a 1.87% a 1.89% sin tocar la capa. Con vega a la 1 casi no cambia
- **Tiempo en días hábiles** (`tiempo="bd"`, la varianza total es la vol por rueda por las ruedas hasta el vencimiento sobre 252 en lugar de T de calendario) suma +0.03 puntos y arregla parte del sesgo de las colas (0.74 a 0.82 en OTM muy lejos). Entrenar el target por día hábil o por día efectivo con fin de semana a 0.2 da lo mismo que ajustar en la valuación (bd y bd02 empatan a 4 decimales)
- **Convexidad (Jensen).** Gauss Hermite sobre el log de la vol con el desvío predicho (poisson sobre el residuo al cuadrado o cuantiles 0.1 y 0.9) sobrecorrige, sube las OTM a 1.2 y pierde (-0.07 puntos). Con un desvío constante chico (0.25, Optuna) gana +0.03 puntos sobre BS y deja las colas en 1.04, igual que el pooled pero sin ajustar factores en train
- **Colas.** t de Student (nu 5 a 16) más un factor suave en la moneyness estandarizada z = otm / (sigma raíz de T) con un spline de 5 a 8 nodos por 1 o 2 tramos de plazo, ajustado como cociente de sumas juntando calls y puts y achicado hacia 1 (shrink 0.6 a 0.8). Es lo mejor de la capa pura (+0.06 puntos sobre ref sin corrección en f1 a f6), pero su ganancia sobre BS en días hábiles es de 0.03 puntos
- Mezcla de dos lognormales y Merton (con o sin salto de reporte) quedan entre BS y el pooled, sin ganancia
- Vol efectiva por tramo (match del corrimiento del log de la vol por celda de moneyness y plazo) empata con el pooled (0.0178 a 0.0179) y deja las colas en 1.2, sobrecorrige
- Difusión sin el día de reporte más salto de reporte predicho (probabilidad y tamaño con HGB) empata con el modelo de vol total en días hábiles (0.0180). El salto de reporte pesa poco en la varianza (1.2% mediana por acción), 26% de las filas tienen reporte en el plazo
- **No funcionó.** Isotónica del precio y factor por decil de precio (copian el nivel del train, pierden 4 a 5 puntos en f1), factores ajustados por mínimos cuadrados (pesan las ITM caras, pierden en f1), target de varianza (rv/base)^2 (-1.4 puntos, la cola del cuadrado domina), target sin log (-0.15), base hv o blend (-0.15)
- **Lo que no se puede arreglar en la capa.** El sesgo de las OTM lejanas cambia con el régimen (0.41 en f4 a 1.30 en f2 según el fold), viene de la sorpresa de vol del período, no de la forma de la distribución. Cualquier corrección ajustada en train es un promedio, por eso todas las variantes quedan a menos de 0.1 punto entre sí
- Lo que se aprende en train siempre junta calls y puts, separar por tipo copia el drift

## Cómo combinar la capa con cualquier modelo de vol

```python
from opciones import colas
# 1. pesos por vega del modelo de vol (la base es la del modelo, el exponente 3)
w = colas.sample_weights(tr, colas.vol_base(tr, "iv"), "vega3")
est.fit(tr[feats], colas.vol_target(tr, "iv"), sample_weight=w)
# 2. log de la vol en train fuera de muestra (3 grupos por vencimiento) para ajustar la capa sin sobreajuste
ls_tr = colas.vol_base(tr, "iv") + pred_oof
# 3. capa, con la configuracion de colas_mejor.json
capa = colas.PriceLayer(dist="t", nu=15.65, tiempo="bd", factor_fit="ratio",
                        factor={"var": "z", "kind": "spline", "n": 5, "plazo": 2, "shrink": 0.625}).fit(tr, ls_tr)
p = capa.predict(va, colas.vol_base(va, "iv") + est.predict(va[feats]))
```

- Columnas que usa la capa, `strike`, `spot`, `T`, `r`, `es_call`, `otm`, `date`, `expiration` (para las ruedas hasta el vencimiento) e `y` en el ajuste
- La capa no depende del modelo de vol, recibe cualquier log de vol. Si el modelo predice otra cosa (varianza, vol sin log) pasar por `colas.to_log_sigma`. Si el target ya es por día hábil (`colas.vol_target(..., kind="bd")`) usar `tiempo="cal"` y sumar `colas.time_adj` al log
- `capa.state()` devuelve los parámetros y los coeficientes ajustados para loguear
- El ajuste de la capa con predicciones en muestra en lugar de fuera de muestra da casi lo mismo con este HGB (min_samples_leaf 1000), pero fuera de muestra es lo correcto para modelos que sobreajustan más

## Estudios de Optuna

| Estudio | Espacio | Trials | Mejor (media f1 a f6, submuestra) |
|---|---|---|---|
| colas | distribución (BS, Gauss Hermite, t, mezcla, Merton), tiempo, factor (pooled, tramos por cuantil, spline en otm o z, plazo, solo cola, shrink) | 150 | 0.01825, t nu 5, bd, spline z |
| sonrisa | lo anterior más corrimiento de la vol (spline por mínimos cuadrados o match por celda) | 80 | 0.01814 |
| convexidad | BS o Gauss Hermite (desvío predicho escalado o constante), pooled | 40 | 0.01802, s constante 0.25 |
| targets | modelo de vol (ref, start, hv, blend, var, lin, bd, bd02, vega, vega^2), BS o GH, tiempo, factor | 100 | 0.01845, vega^2 con bd |
| todo, todo2, todo3 | modelo vega^2 a vega^4 por la capa completa | 70, 60, 50 | 0.01870, 0.01891, 0.01899 |

Trials en `colas_optuna_*.csv`, journal en `%TEMP%/opciones_optuna/colas.journal`. Todos convergen a lo mismo, t o mezcla con colas moderadas (nu 5 a 16), días hábiles y factor suave en z con shrink 0.6 a 0.8. La meseta es ancha, decenas de configuraciones a menos de 0.0001 del mejor

## Reproducir

```
.venv/Scripts/python scripts/seleccion.py cache                          # cache de los folds (ya existe)
.venv/Scripts/python scripts/sel_colas_cache.py --modelos start wvega3   # modelo de vol con pesos, 2 min por fold
.venv/Scripts/python scripts/sel_colas.py final --config reports/modelos/colas_mejor.json --clave comparar2 --tag 2
```

El resto de las variantes con `--modelos ref hv blend var lin bd bd02 wvega wvega2 wvega4` y `scripts/sel_colas_rvex.py` (vol sin reporte, después de `ref`). Grillas con `sel_colas.py grilla --grupo {convexidad,colas,sonrisa,targets,saltos}` y estudios con `sel_colas.py optuna --estudio {colas,sonrisa,convexidad,targets,todo}`

## Tiempos

- Modelo de vol con 3 ajustes fuera de muestra más el completo y la predicción, 70 a 130 s por fold con 2 a 3 hilos. Dispersión (poisson y dos cuantiles) 150 s por fold. Vol sin reporte 3 min por fold
- Capa, ajuste en 500 mil filas de train más predicción en la validación completa, 2 s (BS) a 40 s (t con 24 nodos) por fold
- Trial de Optuna 10 s a 4 min (los corrimientos por mínimos cuadrados son los lentos), unas 550 trials en total

## Propuestas para el integrador

1. Entrenar el modelo de vol final con `sample_weight = colas.sample_weights(tr, base, "vega3")`, es la ganancia más grande de esta línea y no depende de la capa
2. Valuar con la capa `mejor` de `colas_mejor.json` ajustada con el log de la vol de train fuera de muestra
3. Si el modelo de vol cambia mucho (otros hiperparámetros o features), reajustar solo `nu` y `shrink` (la meseta es ancha), el resto de la estructura se mantiene
4. Reportar las colas como limitación, el sesgo de las OTM lejanas depende del régimen de vol del período y no se corrige con la forma de la distribución
