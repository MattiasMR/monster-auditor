# Estado del proyecto y guion de defensa

Una página. Reemplaza al anexo anterior, que describía la versión vieja.

---

## Qué tiene el proyecto

| Componente | Estado |
|---|---|
| Preparación del dataset con agrupación por pHash | ✅ 2.585 imágenes, 1.993 grupos, 0 grupos cruzando splits |
| Modelo A — presencia (1 logit, sigmoid, umbral) | ✅ entrenado, 23.649 parámetros |
| Modelo B — sabor (3 logits, softmax) | ✅ entrenado, 23.779 parámetros |
| Métricas calculadas a mano con NumPy | ✅ `metrics.py`, sin scikit-learn |
| Pipeline A → B con contador de llamadas | ✅ `pipeline.py` |
| Prueba que demuestra que B no corre si A rechaza | ✅ `test_pipeline.py`, 4/4 |
| Consumo con OpenCV: imagen, video, cámara | ✅ `predict.py` |
| Export a ONNX + verificación de equivalencia | ✅ error máx. 4,8e-07 y 6,0e-07, acuerdo 1,00 |
| App Ionic consumiendo los ONNX en el navegador | ✅ `ready: true`, SHA verificados |
| Test protegido | ✅ abierto **una sola vez** el 19-08-2026; nada se reentrenó después |

## Qué NO tiene, y cómo responderlo

**Grad-CAM** — no implementado.
> "No lo implementé. Sé qué hace: toma los gradientes de la clase respecto a la
> última capa convolucional, pondera los mapas y produce un mapa de calor de
> las regiones influyentes. Sirve para detectar atajos —que el modelo mire el
> fondo o la mano en vez de la lata— pero no prueba causalidad ni es detección.
> Sería mi siguiente diagnóstico para entender por qué los errores del Modelo B
> se van todos hacia ultra_white."

**MobileNetV3 / transfer learning** — no implementado.
> "Entrené dos CNN propias desde cero de ~23.600 parámetros. Sé qué es
> MobileNetV3: una arquitectura eficiente preentrenada en ImageNet, con
> convoluciones separables, que se usa congelando el backbone y entrenando una
> cabeza nueva, y después haciendo fine-tuning con learning rate reducido
> cuidando las capas de BatchNormalization. Ayudaría con mis 355 imágenes de
> sabor porque las capas de abajo ya aprendieron bordes y texturas con
> millones de fotos. Lo compararía con el mismo split, la misma semilla y las
> mismas métricas, decidiendo por evidencia de validation, tamaño y latencia."

**Optuna** — no ejecutado.
> "No corrí el estudio. Sé qué hace: un trial es una combinación concreta de
> hiperparámetros entrenada y evaluada; el study los colecciona; el sampler
> decide qué probar después aprendiendo de los previos; el pruner mata los
> trials que van mal, para lo cual necesita la métrica época por época. Y nunca
> mira test, porque elegiría la configuración que mejor le va al examen final:
> eso es sesgo de selección."

**Capacitor / Android** — no generado.
> "La app es web funcional y la probé en el navegador del teléfono con cámara
> real. Lo que no puedo demostrar es un APK instalado: permisos nativos,
> lifecycle del WebView, assets en modo avión y memoria sostenida. Está
> declarado como límite, no escondido."

## Los números para memorizar

```
DATASET
  Base: 2.585 imágenes agrupadas por pHash. 0 grupos cruzan splits.
  Más 79 NEGATIVOS DIFÍCILES añadidos (latas de otras marcas) como no_monster.
  presence  train 1.468 · validation 388 · test 298
  flavor    train   341 · validation  99 · test  30
  El val de Kaggle se reservó completo como test local; los negativos
  difíciles se añadieron solo a train y validation, nunca a test.

MODELOS
  CNN desde cero. Rescaling(1/255) DENTRO del modelo.
  Conv 16 -> pool -> Conv 32 -> pool -> Conv 64 -> GAP -> Dropout 0.2 -> Dense
  presencia 23.649 parámetros (1 logit)   sabor 23.779 (3 logits)
  Adam lr 1e-3, batch 32
  presencia: paró sola en la época 15, mejor la 10.
  sabor:     paró sola en la época 30, mejor la 24.

UMBRAL
  0.306490  elegido en VALIDATION maximizando F2 (beta=2, prioriza recall)

VALIDATION (modelo entregado, con negativos difíciles)
  A: 388 ej · acc 0,9021 · prec 0,7945 · rec 0,9355 · F2 0,9034 · PR-AUC 0,8333
     baseline de clase mayoritaria 0,6804
     matriz [no_monster, monster] = [[234, 30], [8, 116]]
  B: 99 ej · acc 0,9596 · macro-F1 0,9614 · baseline 0,4545
     matriz [mango, original, white] = [[19,0,1], [0,42,3], [0,0,34]]

COMPARACIÓN CONTROLADA (los dos modelos sobre las MISMAS 388 imágenes)
                      baseline    entregado
  PR-AUC                0,8580      0,8333
  precision             0,8643      0,7945
  recall                0,9758      0,9355
  falsos positivos          19          30
  -> el baseline gana; se eligió el otro por dirección, no por métrica.

TEST — abierto UNA vez, el 19-08-2026. Nada se reentrenó después.
  A: 298 ej · acc 0,9128 · prec 0,8491 · rec 0,9000 · F1 0,8738 · PR-AUC 0,9374
     baseline de clase mayoritaria 0,6644 · umbral APLICADO 0,306490
     matriz [no_monster, monster] = [[182, 16], [10, 90]]
  B: 30 ej · acc 0,8667 · macro-F1 0,8624 · baseline 0,3333
     matriz [mango, original, white] = [[10,0,0], [0,9,1], [1,2,7]]
  PIPELINE completo sobre los 30 sabores de test:
     aceptación de A            0,8000   (24 de 30 Monsters reales pasaron)
     accuracy de sabor si pasa  0,9167
     accuracy punta a punta     0,7333   = 0,8000 x 0,9167
     llamadas al Modelo B          24

ONNX
  NHWC [1,224,224,3], opset 18, inputs presence_image / flavor_image,
  output Identity:0 en ambos.
  Reexportado después del reentrenamiento: el umbral del contrato debe
  decir 0.306490, no 0.162436.
```

## El límite del Modelo A que hay que declarar

Medido, no supuesto: sobre **17 fotos reales sin ninguna Monster** (latas de
otras marcas, objetos, escenas de teléfono), el modelo acepta **17 de 17**, con
probabilidad promedio 0,9455.

**El Modelo A no distingue Monster de otras latas.** Distingue "producto en
primer plano" de "escena cualquiera", porque los 1.395 negativos originales del
dataset no contienen ni una sola lata. Sobre una góndola de puras Monster
funciona; sobre una góndola mixta, no. El detalle completo está en
`EXPERIMENTO_NEGATIVOS.md`.

## Tres cosas del test que hay que saber explicar

### 1. El PR-AUC de test (0,9374) es MEJOR que el de validation (0,8333)

Suena imposible y tiene una explicación exacta: **los negativos difíciles se
añadieron solo a train y validation, nunca a test** — porque test estaba
protegido y tocarlo habría sido hacer trampa.

Consecuencia: mi validation es hoy **más difícil** que mi test. Los dos números
no son comparables entre sí. El test mide sobre negativos "fáciles" (escenas,
objetos), y por eso sale mejor. Es un efecto de haber hecho lo correcto, no una
mejora del modelo.

### 2. La propagación de errores, demostrada

```
aceptación de A            0,8000     24 de 30 Monsters reales pasaron el filtro
accuracy de sabor si pasa  0,9167
                           ------
accuracy punta a punta     0,7333  =  0,8000 x 0,9167
```

**Dos modelos con 0,91 y 0,87 de accuracy forman un producto de 0,73.** El
Modelo A rechazó 6 Monsters reales —4 de ellas Mango Loco— y esos errores son
irrecuperables: el Modelo B nunca las vio. **El recall de A es el techo del
sistema completo**, y el umbral alto de 0,306 es lo que lo está bajando.

### 3. El patrón de `ultra_white` NO se sostuvo

En validation los 4 errores del Modelo B iban **todos hacia** `ultra_white`, y
parecía un sesgo claro. En test ocurre casi lo contrario:

```
validation  [[19,0,1],[0,42,3],[0,0,34]]   4 errores, los 4 HACIA white
test        [[10,0,0],[0,9,1],[1,2,7]]     4 errores, solo 1 hacia white
```

**La hipótesis no se confirmó.** Y esa es la lección: con 30 imágenes de test y
99 de validation, un solo error mueve más de 3 puntos. Lo que parecía un sesgo
direccional era ruido de muestra pequeña.

> "En validation observé que todos los errores del Modelo B se iban hacia Ultra
> White y formulé la hipótesis de que al perder saturación las otras latas se
> acercan a la clase clara. **El test no la confirmó**: ahí los errores van en
> ambas direcciones. Con 30 imágenes de test, un error mueve 3,3 puntos, así que
> no tengo potencia estadística para afirmar un sesgo. Lo dejo como hipótesis
> abierta y la primera acción sería ampliar el test de sabor antes de intentar
> explicarlo."

Decir esto vale más que haber tenido razón. Es reconocer los límites de tu
propia evidencia.

## Por qué pHash y no solo SHA (lo medí)

```
398 grupos con más de una imagen, detectados por pHash
393 de esos 398 los habría detectado el SHA-256 solo
  5 los detectó únicamente el pHash
```

Los 393 son archivos byte a byte idénticos que aparecen en las dos ramas del
dataset (la misma foto listada bajo `binary_data/Monster/` y bajo
`data/Monster Energy/`). Los 5 restantes son **fotos distintas de la misma
escena**, tomadas con minutos de diferencia — el caso que el SHA no puede ver.

> "Elegí pHash y medí la diferencia: el SHA habría capturado 393 de los 398
> grupos. El pHash agregó 5, y son precisamente los interesantes: fotos
> distintas de la misma escena. Uno de esos casos hizo fallar la preparación de
> mi versión anterior, y esa falla era correcta."

## El protocolo de dos minutos

| Tramo | Qué dices |
|---|---|
| 0–20 s · **Problema** | Qué tarea es, qué clase importa y cuánto cuesta el error |
| 20–50 s · **Evidencia** | Curva, matriz, métrica y comparación con el baseline |
| 50–80 s · **Diagnóstico** | Cuatro capas: **dato · umbral · modelo · despliegue** |
| 80–110 s · **Acción** | Una intervención medible, en validation, sin mirar test |
| 110–120 s · **Criterio** | Cómo sabrás si mejoró y qué limitación queda |

## Frase de cierre

> "Monster Auditor clasifica una ROI en dos etapas. El Modelo A decide si hay
> una Monster con un logit, sigmoid y un umbral de 0,306 elegido en validation
> maximizando F2; si acepta, el Modelo B clasifica el sabor con tres logits y
> softmax. Los dos son CNN pequeñas de unos 23.600 parámetros, entrenadas desde
> cero, con el split hecho por grupos de pHash para evitar fuga. Los exporté a
> ONNX y verifiqué que Keras y ONNX Runtime dan los mismos números con acuerdo
> de decisión 1,0. La app Ionic los carga una sola vez y corre la inferencia en
> el cliente, por escalabilidad y privacidad.
>
> El hallazgo principal del proyecto es un límite, no una métrica: probé el
> Modelo A con 17 fotos reales sin ninguna Monster y las aceptó todas.
> Diagnostiqué la causa en el dato —mis negativos no contienen ni una sola
> lata, así que el modelo aprendió 'producto en primer plano' en vez de
> 'Monster'—, intervine agregando 79 negativos difíciles y volví a medir: la
> probabilidad promedio bajó de 0,9985 a 0,9455 y la mínima de 0,977 a 0,660,
> pero la tasa de aceptación siguió en 100 %. La dirección es correcta y la
> dosis insuficiente: harían falta cientos, no decenas.
>
> Entrego ese modelo asumiendo su costo: perdí 0,025 de PR-AUC frente al
> baseline en una comparación sobre el mismo conjunto.
>
> Abrí test una sola vez, con todo congelado. El Modelo A dio accuracy 0,9128 y
> recall 0,9000; el Modelo B, macro-F1 0,8624 sobre 30 imágenes. Y el número que
> le importa al negocio es el del pipeline completo: **0,7333 punta a punta**,
> que es exactamente 0,80 de aceptación por 0,9167 de acierto de sabor. Dos
> modelos buenos hacen un producto mediocre, y el cuello de botella es el
> recall del Modelo A.
>
> Los demás límites están declarados: no es detección, el Modelo B fuerza
> cualquier variedad no soportada a una de tres clases, el test de sabor tiene
> 30 imágenes porque el dataset solo trae 10 por sabor, y no hay APK todavía."
