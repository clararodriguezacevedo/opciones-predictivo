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
