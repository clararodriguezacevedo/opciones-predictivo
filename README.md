# ¿Está cara esta opción?

Trabajo final de Análisis Predictivo, ITBA. Clara Rodriguez Acevedo

La presentación está en [presentacion.pdf](presentacion.pdf)

## De qué se trata

Un modelo que estima cuánto vale cada opción sobre acciones de Estados Unidos.

El modelo predice cuánto se va a mover la acción hasta el vencimiento. Black-Scholes pasa esa volatilidad a un precio.

Se compara con tres rivales.

- Black-Scholes con la volatilidad histórica
- Black-Scholes con la volatilidad implícita del día anterior
- El precio de mercado

El juez es lo que la opción pagó de verdad al vencer.

## Resultado en test

El test va de julio de 2025 a noviembre de 2026 y se miró una sola vez.

| Rival | Menos error que el rival |
|---|---|
| Black-Scholes con histórica | 1.83% |
| Black-Scholes con implícita de ayer | 0.70% |
| Precio de mercado | 0.47% |
| Mercado en opciones líquidas | empate |

## Cómo correrlo

Hace falta Python 3.12 en Windows.

**1. Instalar**

    python -m venv .venv
    .venv\Scripts\python -m pip install -r requirements.txt

**2. Bajar y preparar los datos.** Los pasos están en [docs/datos.md](docs/datos.md). Llevan varias horas y ocupan 17 GB.

**3. Entrenar el modelo final.** Lo guarda en la carpeta artifacts/modelo_final.

    set OMP_NUM_THREADS=14
    .venv\Scripts\python scripts\train_final.py

El modelo ya entrenado está en el repo. Este paso solo hace falta para replicarlo.

**4. Aplicarlo al test.** Escribe artifacts/predicciones_test.parquet.

    .venv\Scripts\python scripts\predict.py

**5. Opcional**

    .venv\Scripts\python scripts\evaluar_test.py
    .venv\Scripts\python scripts\verificar_final.py --fold f7

El primero compara las predicciones con los rivales. El segundo comprueba que el entrenamiento da siempre el mismo resultado.

Con OMP_NUM_THREADS=14 el resultado es idéntico en cada corrida.

## Qué hay en cada carpeta

| Carpeta | Contenido |
|---|---|
| scripts | Bajar datos, armar las features, entrenar, predecir y evaluar |
| src/opciones | El código que usan los scripts |
| config | Las 45 features y los parámetros del modelo final, y la partición |
| artifacts/modelo_final | El modelo entrenado |
| tests | Tests de cada módulo |
| docs | Cómo conseguir los datos |
