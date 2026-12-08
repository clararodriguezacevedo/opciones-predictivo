# Planteo

## La pregunta

¿Un modelo de aprendizaje automático estima el valor de una opción mejor que Black-Scholes? Y con ese valor, ¿se puede saber si una opción cotiza cara o barata?

## Caso de negocio

Un fondo, un trader o un broker que opera opciones sobre acciones de EE.UU. necesita saber cuánto vale de verdad cada contrato. Black-Scholes es la referencia del mercado pero supone que la volatilidad es constante y que la acción no da saltos, y eso no se cumple. Un modelo que estime mejor el valor sirve para

- Valuar la cartera con un precio más realista
- Detectar opciones caras (conviene venderlas) y baratas (conviene comprarlas)

En producción corre cada día al cierre sobre la cadena publicada, con los datos de ese día y de días anteriores

## El juez, lo que la opción terminó pagando

Comparar contra el precio de mercado no sirve, porque Black-Scholes con la IV de la propia opción lo reproduce exacto por construcción. Cada candidato se juzga contra **el pago real al vencimiento**, que se conoce porque sabemos dónde terminó la acción

- Call, pago = max(S al vencimiento - strike, 0)
- Put, pago = max(strike - S al vencimiento, 0)
- Descontado a la fecha de la cotización con la tasa del Tesoro

El valor justo de hoy es el pago esperado. El pago de una sola opción es muy ruidoso (muchas vencen en cero), así que se evalúa sobre muchos contratos y por tramos de plazo, moneyness y precio

## Candidatos, una escalera de rivales

| Candidato | Qué es |
|---|---|
| BS con volatilidad histórica | Black-Scholes de libro, baseline principal |
| BS con la IV de la fecha anterior | rival intermedio, ya incorpora la sonrisa |
| Precio de mercado (medio entre bid y ask) | lo que el mercado cree que vale |
| Modelo | estimación del pago esperado con features disponibles al cierre |

Dos lecturas del resultado

1. **Ganarle a Black-Scholes.** El modelo anticipa el pago real mejor que BS
2. **Cara o barata.** Si el mercado pide más de lo que el modelo espera que pague, está cara. Se valida con una estrategia simulada en test que compra las baratas y vende las caras

Si el modelo le gana a BS pero no al mercado, la conclusión es que el mercado ya incorpora lo que BS ignora, y también es un resultado

## Qué puede aprender el modelo que BS no

- La sonrisa de volatilidad y los saltos (colas pesadas)
- Que la volatilidad cambia y se agrupa (HV de distintos plazos, IV, VIX)
- Eventos y características de la empresa (reportes de ganancias, sector, tamaño)

## Cuidados

- **Leakage.** El target mira el futuro hasta el vencimiento. Partición temporal con un hueco entre train y test de al menos el plazo máximo de las opciones. Nada posterior a la fecha de la cotización entra como feature
- **Sesgo de supervivencia.** 466 acciones no tienen precio en Yahoo. Su precio se despeja con la paridad put-call de la propia cadena
- **Precios no confiables.** Las opciones con bid cero no tienen un medio que sea precio. Se filtran o se tratan aparte
- **Ventana.** Solo vencimientos cortos (mediana 28 días). El resultado vale para opciones cortas

## Abierto

- Si el precio de mercado del mismo día puede ser feature. En un uso de trading se conoce al decidir, pero hace que el modelo sea "mercado más corrección". Se decide después del EDA
- Métrica exacta de error contra el pago y forma del backtest de cara o barata

## Glosario

- **Opción.** Derecho, no obligación, de comprar (call) o vender (put) una acción a un precio fijo (strike) hasta una fecha (vencimiento). Lo que se paga por ella es la prima. Comprar un put no requiere tener la acción
- **Cadena de opciones.** Todas las opciones de una acción en un día, todos los strikes y vencimientos, calls y puts
- **Bid, ask, medio, spread.** Mejor precio de compra, mejor precio de venta, su promedio y su diferencia
- **Moneyness.** Qué tan dentro o fuera del dinero está la opción, relación entre strike y precio de la acción
- **Volatilidad histórica (HV).** Cuánto se movió la acción, desvío anualizado de los retornos pasados
- **Volatilidad implícita (IV).** La que hay que ponerle a Black-Scholes para que dé el precio de mercado, lo que el mercado espera
- **Sonrisa de volatilidad.** La IV cambia con el strike y el vencimiento, cosa que Black-Scholes no prevé
- **Griegas.** Sensibilidades del precio de la opción. Delta (a la acción), gamma (cambio de delta), theta (al tiempo), vega (a la volatilidad), rho (a la tasa)
- **Paridad put-call.** Relación exacta entre call y put del mismo strike y vencimiento, permite despejar el precio de la acción
- **Tasa libre de riesgo.** Tasa del Tesoro de EE.UU. (FRED), lo que rinde la plata sin riesgo
- **VIX.** IV del S&P 500. Sube cuando el mercado cae porque todos compran puts para protegerse, por eso le dicen índice del miedo
