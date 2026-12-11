# Busqueda de arboles para la vol efectiva (agente arboles)

Estado provisorio, se actualiza durante la noche

## Como se busco
- Target `log(rv_hasta_venc / base)` con base `w * log_iv_atm_prev + (1 - w) * log_hv` (w = 1 es la IV ATM anterior, w = 0 la HV), precio con BS, correccion de colas por tramo de moneyness juntando calls y puts con factor encogido `f ** alpha`
- Codigo en `src/opciones/arboles.py` (modelo `TreeVol`) y `scripts/sel_arboles.py`
- Optuna TPE semilla 42, MedianPruner por fold, objetivo media de la mejora sobre `p_bs_hv` en f1 a f6 menos 2 veces la suma de folds negativos, validacion submuestreada `u < 0.25`, train cache de 1 M filas
- Storage, journal de archivo en `%TEMP%/opciones_optuna/arboles.journal` (sqlite no anda, la politica de Windows bloquea la DLL de sqlalchemy)
- Early stopping con corte temporal interno, ultimo 10% de fechas del train como validacion y train interno solo con vencimientos antes del corte (purga). Tres modos como hiperparametro, `ninguno` (iteraciones fijas), `perdida` (para con la perdida del modelo en la validacion interna) y `perdida_refit` (lo mismo y reentrena con todo el train). Elegir las iteraciones por ECM del precio en la validacion interna quedo descartado, elegia 2 a 4 arboles (un solo semestre reciente es muy ruidoso)

## Rondas (valor del objetivo, punto de partida 0.01657)
| Estudio | Trials | Mejor | Mejora mid media |
|---|---|---|---|
| hgb, espacio amplio | 55 | 0.01746 | 0.00945 |
| xgb, espacio amplio | 6 (muy lento, cortado) | 0.01684 | 0.00881 |
| xgb2, acotado a arboles chicos | 36 | 0.01743 | 0.00942 |
