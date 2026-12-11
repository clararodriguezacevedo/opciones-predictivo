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
