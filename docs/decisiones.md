# Decisiones

Cada entrada sale de `tracking.log_decision`, con el commit en que se tomó. La versión completa en `docs/decisiones.jsonl`. El planteo explicado está en [planteo.md](planteo.md)

## 2026-12-07 Pregunta y caso de negocio
Decision Estimar el valor de cada opcion mejor que Black-Scholes y con eso marcar opciones caras o baratas. Usuarios fondos, traders y brokers que operan opciones de acciones de EE.UU.
Alternativas descartadas valuar solo contra el precio de mercado (BS con la IV propia lo copia exacto), pronostico de volatilidad por accion sin bajar a contrato, seguir con CAMELS
Parametros `{"unidad": "contrato (accion, fecha, vencimiento, strike, tipo)", "frecuencia": "diaria al cierre"}`
Commit None (dirty True)

## 2026-12-07 Juez de los modelos
Decision Pago real al vencimiento descontado con la tasa del Tesoro. El valor justo es el pago esperado. Evaluacion sobre muchos contratos y por tramos de plazo, moneyness y precio
Alternativas descartadas precio medio de mercado como target
Parametros `{"call": "max(S_T - K, 0)", "put": "max(K - S_T, 0)", "descuento": "tasa FRED del plazo mas cercano"}`
Commit None (dirty True)

## 2026-12-07 Baselines
Decision Escalera de rivales, BS con volatilidad historica (baseline principal), BS con la IV de la fecha anterior y el precio de mercado. Ganarle a BS es superar al primero contra el pago real, cara o barata es comparar modelo contra mercado y validarlo con una estrategia simulada en test
Parametros `{"rivales": ["bs_hv", "bs_iv_prev", "mercado_medio"]}`
Commit None (dirty True)

## 2026-12-07 Particion
Decision Temporal con un hueco entre train y test de al menos el plazo maximo de las opciones, porque el target mira hasta el vencimiento. Sin features posteriores a la fecha de la cotizacion
Alternativas descartadas random por contrato (fuga temporal), solo por accion
Commit None (dirty True)

## 2026-12-07 Precio de la accion
Decision Yahoo desajustado por splits si existe, paridad put-call si no existe o si la foto es intradia. q=0
Alternativas descartadas solo Yahoo (sesgo de supervivencia), dividendo estimado de 12 meses
Evidencia

```json
{
  "error_paridad_vs_yahoo_mediana": 0.00216,
  "ic95": [
    0.0021,
    0.00222
  ],
  "p90": 0.016,
  "acciones_sin_yahoo": 518,
  "fotos_intradia": 94,
  "gap_iv_call_put_con_dividendo": {
    "q12m": 0.0083,
    "q0": -0.0032
  },
  "run": "eda_target_spot, eda_target_vol"
}
```
Commit None (dirty True)

## 2026-12-07 Faltantes e imputacion
Decision month_ago reconstruido con current rezagado 30 dias, iv_current con IV ATM de la cadena o ultimo valor conocido mas indicador, vol de la fuente no se imputa (se recalcula iv_mid), FRED con ultimo valor conocido, bid cero fuera del rival mercado
Alternativas descartadas IterativeImputer, KNN, mediana, interpolacion temporal (usa el futuro)
Evidencia

```json
{
  "month_ago_faltante_desde": "2023-11-13",
  "mae_rezago": 0.005,
  "mae_iterative_imputer": 0.07,
  "iv_current_mar_auc": 0.85,
  "little_mcar_d2_gl": 11,
  "bid_cero_auc_moneyness_plazo": 0.95,
  "bid_cero_pago_medio": 0.27,
  "bid_cero_ask_medio": 1.85,
  "run": "eda_calidad_*"
}
```
Commit None (dirty True)

## 2026-12-07 Limpieza
Decision Sabados al viernes, fuera 42 feriados con cadena copiada, dte menor a 1, cruzadas, ask bajo el intrinseco, vol mayor a 3 a NaN, marcar cotizaciones congeladas, excluir eventos corporativos y spot discrepante
Evidencia

```json
{
  "error_sabado_vs_viernes": 0.0009,
  "filas_feriado_copiado": 0.031,
  "congeladas": 0.025,
  "run": "eda_calidad_atipicos"
}
```
Commit None (dirty True)

## 2026-12-07 Target y perdida
Decision pago_desc / spot con perdida cuadratica (o Poisson o Tweedie). Variante a probar, vol efectiva log(rv/iv) valuada con BS. El residuo contra el mercado es metrica, no target
Alternativas descartadas MAE (subvalua 19%), (pago - mid)/S como target, pago/mid
Evidencia

```json
{
  "r2_techo_pago_s": 0.52,
  "r2_mercado": 0.48,
  "r2_bs_hv": 0.47,
  "r2_techo_log_rv_iv": 0.84,
  "ruido_irreducible_residuo_mercado": 0.96,
  "sesgo_mae": -0.19,
  "run": "eda_senal_target"
}
```
Commit None (dirty True)

## 2026-12-07 Universo
Decision Filas limpias con DTE 7 a 60, abs(log K/S) hasta 0.30 y mid de al menos 0.10. Bid cero y DTE menor a 7 se reportan aparte
Parametros `{"dte": [7, 60], "abs_log_moneyness_max": 0.3, "mid_min": 0.1}`
Evidencia

```json
{
  "filas": 83700000.0,
  "frac_panel": 0.681,
  "run": "eda_senal_evaluacion"
}
```
Commit None (dirty True)

## 2026-12-07 Particion y evaluacion
Decision Temporal, test desde 2025-07-01, gap 63 dias, walk forward con 6 folds semestrales 2022 a 2024 mas fold enero a abril 2025, anexo de estres con test desde 2025-01-01. Metrica ECM de pago/S con mejora relativa sobre cada rival, sesgo precio total sobre pago total y calibracion, IC por bloques de vencimiento y comparacion pareada por vencimiento
Alternativas descartadas test desde 2026-01-01 (menos vencimientos), particion por accion (no imita produccion)
Parametros `{"test_start": "2025-07-01", "gap_days": 63}`
Evidencia

```json
{
  "dte_p99": [
    67,
    70
  ],
  "efecto_diseno_vencimiento": [
    86,
    89
  ],
  "n_efectivo": 780000,
  "vencimientos_test": 144,
  "mde_vs_bs_hv": [
    0.0066,
    0.019
  ],
  "mde_vs_mercado": [
    0.0017,
    0.0039
  ],
  "mercado_vs_bs_hv_dmse": -0.017,
  "ic": [
    -0.024,
    -0.011
  ],
  "wilcoxon_p": 8e-32,
  "vencimientos_gana_mercado": "364/493",
  "run": "eda_senal_rivales, eda_senal_evaluacion"
}
```
Commit None (dirty True)

## 2026-12-07 Features
Decision Usar IV/HV y superficie de la fecha anterior, HV, moneyness y plazo, posicion en la sonrisa, saltos, liquidez, tamano con historia, skew, pendiente de plazo, reversion de IV, reportes. Sin griegas, sin act_symbol one hot, sin sector, sin dia mes o anio, sin marketCap de Yahoo. VIX solo regularizado o en interacciones. Una sola tasa (3 meses), log VIX y pendiente VIX
Alternativas descartadas griegas como features, VIX sin restriccion, act_symbol one hot
Evidencia

```json
{
  "spearman_log_iv_hv_vs_residuo_bs": [
    0.17,
    0.18
  ],
  "anios_mismo_signo": 8,
  "sombras_max_abs": 0.009,
  "griegas_r2_reconstruccion": [
    0.94,
    0.99
  ],
  "vif_tasas_max": 1227,
  "vif_vix": 3676,
  "sondeo_hgb_r2_residuo_bs": 0.017,
  "sondeo_vix_r2_con_sin": [
    0.014,
    0.017
  ],
  "run": "eda_senal_senales, eda_vars_*"
}
```
Commit None (dirty True)

## 2026-12-08 Correccion del hallazgo de moneyness
Decision El BS con HV al 10 a 16 por ciento en las opciones lejanas era un artefacto de cortar la moneyness en desvios de HV (el input de BS). Con corte neutral por log(K/S) BS queda entre 0.75 y 1.45. Se reporta la sobreprima de los puts lejanos (3.7 veces, IC 2.9 a 4.7) y la mala calibracion de BS (el decil que BS ve casi sin valor paga 5 veces, IC 3.8 a 6.8)
Evidencia

```json
{
  "puts_otm_20_ratio_mercado_por_anio": {
    "2021": 3.0,
    "2023": 4.55,
    "2024": 4.75
  },
  "bs_hv_ratio_corte_neutral": [
    0.75,
    1.45
  ],
  "run": "pres_datos, verificacion manual 2021 2023 2024"
}
```
Commit fcef52a (dirty True)

## 2026-12-08 Target de entrenamiento, vol efectiva
Decision El modelo aprende log(rv hasta el vencimiento / HV) y el precio sale de BS con sigma = HV por exp(prediccion). El juez sigue siendo pago_desc / spot. Aprender pago/S directo copia el drift del periodo de train y falla cuando cambia el regimen
Alternativas descartadas pago/S directo (aprende el drift), residuo sobre BS (-17 por ciento en f1), HV escalada por una constante
Evidencia

```json
{
  "hgb_vol_vs_bs_hv_mediana": 0.013,
  "folds_ganados_vs_bs_hv": "7/7",
  "ic_excluye_cero": "6/7",
  "hgb_vol_vs_mercado_mediana": 0.008,
  "folds_ganados_vs_mercado": "6/7",
  "hgb_directo_vs_bs_hv_mediana": 0.001,
  "hgb_directo_f1": -0.163,
  "escalar_hv_constante_f1_f4": [
    0.002,
    0.0
  ],
  "ratio_pago_bs_train_2019_2021": {
    "calls": 1.13,
    "puts": 0.85
  },
  "run": "baseline"
}
```
Commit fcef52a (dirty True)

## 2026-12-08 VIX y tasa fuera de las features
Decision Sin log_vix, pend_vix ni tasa_3m por defecto, solo como ablacion regularizada. Son constantes dentro de la fecha y el modelo memoriza el periodo de train
Evidencia

```json
{
  "hgb_vol_con_mercado_f1": -0.041,
  "hgb_vol_sin_mercado_f1": 0.007,
  "hgb_directo_con_mercado_f2": -0.645,
  "run": "baseline"
}
```
Commit fcef52a (dirty True)

## 2026-12-08 Tamano de muestra y particion implementada
Decision 1 M filas por fold para seleccion y 2 a 4 M para el modelo final, con la columna u (hash) para muestras reproducibles y anidadas. Particion en config/split.json con folds f1 a f7 y data.fold_masks, train de cada fold con vencimiento anterior al inicio de su validacion. Universo final 80.2 M filas al sumar los filtros de feriados copiados y ask bajo el intrinseco
Parametros `{"filas_seleccion": 1000000, "filas_final": [2000000, 4000000]}`
Evidencia

```json
{
  "curva_vol_efectiva_variacion_50k_a_8M": 0.001,
  "universo": 80200000.0,
  "train_final": 51800000.0,
  "test": 25700000.0,
  "run": "curva_aprendizaje, build_features"
}
```
Commit fcef52a (dirty True)

## 2026-12-08 Sin volumen en dolares como feature
Decision log_dolar_vol_prev no entra, falta en las 518 acciones sin Yahoo (casi todas deslistadas) y su faltante anticipa la desaparicion. Tamano por log_spot, tamano de la cadena y spread
Evidencia

```json
{
  "acciones_sin_yahoo": 518
}
```
Commit fcef52a (dirty True)

## 2026-12-11 Modelo final F igual
Decision Ensamble a tercios de HGB cuadratico, XGB pseudohuber y Huber lineal sobre el log de la vol efectiva, valuado con la capa de colas. Supera al punto de partida por encima del piso de ruido y repite en f7, que no se uso para elegir
Alternativas descartadas B un solo HGB con la capa (-4 bp f1 a f6, -7 bp f7), HGB de Optuna, MLP
Parametros `{"config": "config/modelo_final.json"}`
Evidencia

```json
{
  "media_f1_f6_vs_bs_hv": 0.0194,
  "f7_vs_bs_hv": 0.0162,
  "pareado_vs_A_baja_ecm": 0.00148,
  "gana": "299 de 510",
  "t_p": 0.00075,
  "wilcoxon_p": 0.012,
  "test": "stats.paired_compare por vencimiento",
  "run": "integrador_confirmar_confirmar"
}
```
Commit de5e783 (dirty True)

## 2026-12-11 Features C2 para el modelo final
Decision 45 features, las 30 base sin dias_cot_prev mas vols realizadas, ratios, dias habiles, encodings de error y beta
Alternativas descartadas features constantes en la fecha
Evidencia

```json
{
  "aporte_bp": 7,
  "control_leakage": "leads de 7 dias",
  "reporte": "reports/modelos/features_extra.md"
}
```
Commit de5e783 (dirty True)

## 2026-12-11 Pesos vega3
Decision Pesos (vega por sigma)^3 en el ajuste del modelo de vol, importan sobre todo para el lineal
Alternativas descartadas sin pesos
Parametros `{"pesos": "vega3"}`
Evidencia

```json
{
  "lineal_bp": 8,
  "reporte": "reports/modelos/integrador.md"
}
```
Commit de5e783 (dirty True)

## 2026-12-11 Capa de colas
Decision PriceLayer t con nu 15.65, dias habiles, spline en z por 2 plazos y shrink 0.625, ajustada con predicciones fuera de muestra. La perdida robusta la necesita (sin capa OTM muy lejos 0.60 y f7 1.03%)
Alternativas descartadas BS directo, cola pooled por tramo
Parametros `{"dist": "t", "nu": 15.65, "tiempo": "bd", "shrink": 0.625}`
Evidencia

```json
{
  "colas_media": 0.0191,
  "colas_f7": 0.0149,
  "pareado_p": 0.001,
  "gana": "298 de 510",
  "reporte": "reports/modelos/colas.md"
}
```
Commit de5e783 (dirty True)

## 2026-12-11 Pesos iguales en el ensamble
Decision Tercios, la grilla en f1 a f6 es plana y los pesos optimos (0.3, 0.4, 0.3) dan lo mismo
Alternativas descartadas pesos optimizados
Parametros `{"pesos": [0.3333333333333333, 0.3333333333333333, 0.3333333333333333]}`
Evidencia

```json
{
  "run": "integrador_ensamble_ens3"
}
```
Commit de5e783 (dirty True)

## 2026-12-11 Train final con 2 M filas
Decision 2 M filas del train final con 14 hilos, curva plana de 1 a 4 M filas, train_final reproduce bit a bit sel_integrador en f7 (1.656%)
Alternativas descartadas 1 M, 4 M
Parametros `{"filas": 2000000, "OMP_NUM_THREADS": 14}`
Evidencia

```json
{
  "runs": [
    "integrador_tamano_F_igual_2M",
    "verificar_final_f7"
  ]
}
```
Commit de5e783 (dirty True)

## 2026-12-11 Descartes de la integracion
Decision Fuera MLP, restriccion de interaccion en HGB y HGB de Optuna, que suma 2 a 4 bp en f1 a f6 pero no en f7
Evidencia

```json
{
  "run": "integrador_evaluar_opt"
}
```
Commit de5e783 (dirty True)

## 2026-12-11 Arreglo de vol_error_sums
Decision Recorre todos los anios de la tabla en vez de 2019 a 2025 fijos. Se corrigio antes de mirar test y no cambia filas de train ni validacion
Parametros `{"modulo": "features_extra.vol_error_sums"}`
Commit de5e783 (dirty True)

## 2026-12-11 Resultado en test
Decision F igual evaluado una sola vez con todo congelado, 25.7 M filas y 161 vencimientos en el pareado. Gana a BS-HV, BS-IV anterior y mercado en los tres semestres, empata con el mercado liquido. Subvalua las colas muy lejanas (0.77)
Evidencia

```json
{
  "bs_hv": [
    0.0183,
    0.0158,
    0.0215,
    "132 de 161"
  ],
  "bs_iv_prev": [
    0.007,
    0.0042,
    0.0098,
    "100 de 143"
  ],
  "mid": [
    0.0047,
    0.0025,
    0.0068,
    "108 de 161"
  ],
  "mid_liquido": [
    0.0004,
    -0.0017,
    0.0028,
    "83 de 154"
  ],
  "sesgo": 0.996,
  "test": "evaluation.evaluate pareado por vencimiento",
  "run": "evaluar_test"
}
```
Commit de5e783 (dirty True)

## 2026-12-11 B solo como referencia en test
Decision B empata con F en test (pareado t p 0.10, Wilcoxon 0.81) y calibra mejor las colas (0.84 contra 0.77). La eleccion ya estaba hecha y no se revisa
Evidencia

```json
{
  "run": "evaluar_test",
  "csv": "reports/modelos/test_f_vs_b.csv"
}
```
Commit de5e783 (dirty True)

## 2026-12-13 Correccion sobre f7 y el EDA del edge
Decision f7 no se uso para tunear pero si para desempatar F igual contra O (en f1 a f6 empatan, pareado p 0.35). La eleccion de F sobre B se sostiene en f1 a f6 (pareado t p 1e-5). El unico holdout limpio es el test. Las cifras de prima y estrategia de senal.md se recalcularon con vencimientos anteriores a 2025-07-01 y se sostienen (puts OTM muy lejos 4.27, estrategia al medio cubierta positiva 7 de 7 anios, cruzando el spread pierde)
Parametros `{"corte": "expiration < 2025-07-01"}`
Evidencia

```json
{
  "f_vs_o_p": 0.35,
  "f_vs_b_t_p": 1e-05,
  "runs": [
    "eda_senal_prima_antes_test",
    "eda_senal_estrategia_antes_test",
    "eda_senal_rivales_antes_test"
  ],
  "vencimientos_antes_test": 627
}
```
Commit b9689ff (dirty True)

## 2026-12-13 Auditoria de leakage sobre las features del modelo final
Decision check_leakage revisa tambien las 45 features de config/modelo_final.json, ademas de config/features.json que queda como config del baseline
Alternativas descartadas reemplazar features.json, cambiaria el baseline
Evidencia

```json
{
  "errores": 0,
  "test": "tests/test_leakage.py::test_features_modelo_final_limpias"
}
```
Commit b9689ff (dirty True)
