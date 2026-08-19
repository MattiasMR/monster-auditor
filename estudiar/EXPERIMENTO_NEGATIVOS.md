# Experimento: negativos difíciles contra falsos positivos fuera de dominio

Un experimento completo, con hipótesis, medición, resultado y conclusión.
Fecha: 18 de agosto de 2026.

---

## 1. Hallazgo

Al probar el Modelo A con **17 fotos reales que no contienen ninguna Monster**
(sacadas con el teléfono y descargadas de internet: latas de otras marcas,
objetos, escenas), el modelo **aceptó las 17**, con una probabilidad promedio de
**0,9985** y mínima de **0,9774**.

En validation, en cambio, el mismo modelo tenía precision 0,93. La diferencia
entre esos dos números es el problema.

## 2. Diagnóstico: es el dato, no el umbral

Revisé la composición de las clases del dataset:

| Clase | Qué son realmente |
|---|---|
| `monster` (700) | Fotos de catálogo: la lata centrada sobre fondo blanco, y góndolas |
| `no_monster` (1.395) | Escenas genéricas: interiores, objetos decorativos, animales |

**En los 1.395 negativos no hay ni una sola lata, botella o envase de otra
marca.**

El modelo nunca tuvo la oportunidad de aprender "esto es una Monster". Aprendió
un atajo mucho más fácil y perfectamente consistente con sus datos:
**"producto en primer plano = Monster"**. En el mundo que se le mostró, todo
producto en primer plano *era* una Monster.

Que el umbral fuera bajo (0,162) amplifica el efecto, pero no es la causa: para
rechazar las 17 fotos haría falta un umbral **mayor que 1,0000**, que no existe.
Eso descarta la calibración como solución.

## 3. Intervención

Agregar **negativos difíciles**: latas y envases de otras marcas etiquetados
como `no_monster`. Se añadieron en dos tandas y se reentrenó solo el Modelo A,
sin tocar el split de test.

## 4. Resultado sobre las 17 fotos fuera de dominio

| Negativos difíciles añadidos | 0 | 33 | 79 |
|---|---:|---:|---:|
| Aceptadas por A | 17/17 | 17/17 | 17/17 |
| P(monster) promedio | 0,9985 | 0,9666 | **0,9455** |
| P(monster) mínima | 0,9774 | 0,7472 | **0,6600** |

**La señal se mueve de forma consistente y monótona en la dirección correcta.**
El modelo pasa de estar absolutamente convencido a dudar de varios casos. Pero
la tasa de aceptación **no cambió: sigue en 100 %**.

## 5. Resultado en validation, comparado correctamente

Este es el punto metodológico del experimento. Al reentrenar cambiaron **dos**
variables: el modelo *y* el conjunto de validation (que ahora incluye negativos
difíciles y es más exigente). Comparar las métricas de cada entrenamiento sería
comparar exámenes distintos.

Por eso se evaluaron **ambos modelos sobre las mismas 388 imágenes**:

| Sobre las mismas 388 imágenes | Baseline | +79 negativos |
|---|---:|---:|
| **PR-AUC** (no depende del umbral) | **0,8580** | 0,8333 |
| precision | **0,8643** | 0,7945 |
| recall | **0,9758** | 0,9355 |
| F2 | **0,9513** | 0,9034 |
| falsos positivos | **19** | 30 |
| falsos negativos | **3** | 8 |

Y el dato que justifica todo el ejercicio:

```
PR-AUC del baseline sobre SU validation original :  0,9636
PR-AUC del baseline sobre la validation actual   :  0,8580
```

**De la caída aparente de 0,13 puntos, 0,106 eran el examen y solo 0,025 el
modelo.** Sin la comparación controlada habría concluido que el modelo se
degradó cuatro veces más de lo que realmente ocurrió.

## 6. Conclusión

**La dirección es correcta y la dosis es insuficiente.** 79 negativos difíciles
son el 11 % de los 700 positivos: alcanzan para que el modelo dude, no para que
aprenda que existen otras latas. Y al hacer la tarea más difícil sin darle datos
suficientes para resolverla, la frontera de decisión se desestabilizó y perdió
precisión también sobre los negativos originales.

**Decisión tomada: se conserva el modelo con negativos difíciles (v3)**, y se
asume el costo explícitamente.

Es una decisión de producto, no de métrica, y por eso hay que justificarla:
validation proviene del mismo dominio que train, así que sobrestima a ambos
modelos por igual. Fuera de dominio, v3 **duda** donde el baseline estaba
absolutamente convencido: la probabilidad mínima cayó de 0,9774 a 0,6600. Esa
capacidad de dudar es la que la siguiente versión necesita desarrollar, y
entrenar sobre un dataset que contiene contraejemplos es el camino hacia ella.

**El costo está medido y se declara: −0,025 de PR-AUC y −7 puntos de precision
sobre el mismo conjunto de validation.** El baseline seguía siendo mejor
clasificador dentro del dominio del dataset; esto no se disimula.

> Lo que **no** se puede afirmar es que v3 mida mejor. No lo hace, y la tabla de
> la sección 5 lo demuestra. La decisión se defiende por su dirección, no por
> sus números.

**Siguiente versión, con criterio de aprobación declarado:** recolectar entre
300 y 700 imágenes de latas que no sean Monster —un orden de magnitud más, no
decenas— cubriendo el mismo nicho visual que los positivos: producto centrado,
fondo limpio, y también fotos de teléfono. Se aprobaría si la tasa de aceptación
sobre el conjunto fuera de dominio baja por debajo del 20 % **sin** que el
PR-AUC en validation caiga más de 0,02 respecto del baseline.

## 7. Límite que queda declarado

El Modelo A **no distingue Monster de otras latas**. Distingue "producto en
primer plano" de "escena cualquiera". Sobre una góndola de Monsters funciona;
sobre una góndola mixta, no. Esto está medido, no supuesto: 17 de 17 falsos
positivos con probabilidad promedio 0,95.
