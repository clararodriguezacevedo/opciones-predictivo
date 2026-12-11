# Familias que no son boosting (búsqueda nocturna, agente familias)

Reporte en construcción, se completa a medida que terminan las corridas

## Protocolo

- Target vol efectiva `log(rv_hasta_venc / base)` con base IV ATM anterior (HV si falta), valuación con BS y cola pooled (factor por tramo de moneyness ajustado en train, calls y puts juntos), igual que `VolModel(..., base="iv", cola="pooled")`
- 30 features de `bl.feature_list(sin_mercado=True)`, el mismo train de 1 M filas por fold del cache de selección
- Preproceso común (`Prep` en `scripts/sel_familias_modelos.py`), winsorizado en p0.1 y p99.9 del train, mediana para faltantes, un indicador por patrón de faltante distinto, transformación según la familia
- Optuna TPE (semilla 42) con MedianPruner fold a fold, objetivo media de la mejora sobre `p_bs_hv` en f1 a f6 más 2 veces la suma de los folds negativos, evaluado en la submuestra `u < 0.25` de la validación. En los trials la cola se estima con 300 mil filas del train
- El storage sqlite de Optuna no carga (la política de Windows bloquea la DLL de sqlalchemy), los estudios quedan en un journal de Optuna `%TEMP%/opciones_optuna/familias.journal`, retomable igual
- Confirmación en los 7 folds con la validación completa, f7 aparte. Pareado por (fold, vencimiento) contra el punto de partida

Punto de partida recalculado (`hgb_ref`, HGB `max_iter=100`), en la submuestra de tuning vale 1.768% de objetivo

## Resultados confirmados (validación completa, mejora sobre BS con HV)

| Modelo | f1 | f2 | f3 | f4 | f5 | f6 | media f1 a f6 | f7 | mediana mid | sesgo | OTM lejos | OTM muy lejos |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| hgb_ref | 0.81 | 1.62 | 1.40 | 1.51 | 2.46 | 2.97 | 1.80 | 1.42 | 0.77 | 1.005 | 1.06 | 1.01 |
| gam | 0.71 | 1.58 | 1.25 | 1.62 | 2.36 | 2.96 | 1.75 | 1.52 | 0.62 | 1.011 | 1.18 | 1.08 |

## GAM

18 trials completos de 20 en 150 minutos (unos 4 minutos por trial). Mejor trial 19, objetivo 1.715% en la submuestra

- Splines lineales (grado 1) con 12 nudos uniformes sobre las features winsorizadas sin transformar, penalidad de diferencias de segundo orden (P-splines) con alpha 6.4e4 sobre sumas, extrapolación constante
- Interacciones tensoriales moneyness por plazo, reporte por plazo y call por moneyness (7 nudos), polinomio de grado 2 entre log K/S, T, log IV/HV, log HV, otm y log IV ATM/HV
- La interacción log IV/HV por otm y HV por plazo no entraron en los mejores trials
