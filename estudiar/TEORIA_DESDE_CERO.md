# Teoría desde cero

Este documento no asume que sepas nada de machine learning. Empieza por lo más
básico y llega hasta ONNX, Ionic y Optuna. Cada concepto se explica con los
números **de tu propio proyecto**.

Si algo ya lo sabes, sáltatelo. Pero no te saltes la Parte 2: todo lo demás
cuelga de ahí.

**Contenido**

- Parte 1 — Huellas y agrupación (SHA, pHash, y por qué agrupamos)
- Parte 2 — Qué significa "entrenar"
- Parte 3 — Por qué una CNN y no una red normal
- Parte 4 — De un número a una decisión
- Parte 5 — Los tres conjuntos
- Parte 6 — Qué problema resuelve cada herramienta (ONNX, Ionic, Optuna)
- Parte 7 — Tus resultados, leídos

---

# PARTE 1 — Huellas y agrupación

## 1.1 Qué es un hash (SHA-256)

Un **hash** es una función que toma un archivo de cualquier tamaño y devuelve
un número de tamaño fijo. Ese número funciona como una **huella digital** del
archivo.

```
foto.jpg  (400 KB)   ->   SHA-256   ->   16a2c00b37fc4d783dd7d4b5c7d7188c...
```

Tres propiedades que lo hacen útil:

1. **El mismo archivo siempre da el mismo hash.** Siempre, en cualquier
   computador.
2. **Cambia un solo bit del archivo y el hash cambia por completo.** No
   "un poquito": el resultado es completamente distinto.
3. **Es corto.** 64 caracteres, sin importar si el archivo pesa 1 KB o 10 GB.

**Para qué sirve en tu proyecto:**

- Saber si dos archivos son **exactamente iguales** sin compararlos byte a byte.
- Detectar si un archivo se corrompió durante una descarga.
- Poder decir en la defensa "estos son *exactamente* los datos y *exactamente*
  los pesos que produjeron estas cifras", mostrando el hash.

**Lo que un hash NO hace:** no te dice si dos fotos *se parecen*. Toma la misma
foto y guárdala con 1 % menos de compresión JPEG: los bytes cambian, el hash
cambia por completo, y a simple vista son idénticas.

Y ese es exactamente el problema que hay que resolver.

## 1.2 Qué es un pHash

Un **pHash** (*perceptual hash*, huella perceptual) no describe los bytes.
Describe **cómo se ve** la imagen.

El procedimiento, simplificado:

```
1. Reducir la imagen a una miniatura de 32x32 en escala de grises
   -> se pierde el color, el detalle fino y el ruido de compresión
2. Aplicar una transformada de coseno (DCT) y quedarse con las
   frecuencias bajas
   -> se conserva la ESTRUCTURA general: dónde hay claro, dónde oscuro
3. Comparar cada valor con la mediana: mayor = 1, menor = 0
   -> 64 bits
```

Resultado: un número de 64 bits que responde a "¿cómo está distribuida la luz
en esta imagen?".

**La diferencia clave:**

| | SHA-256 | pHash |
|---|---|---|
| Describe | los **bytes** | cómo **se ve** |
| Misma foto recomprimida | hash **distinto** | hash **igual** |
| Misma foto redimensionada | hash **distinto** | hash **igual o casi** |
| Dos fotos distintas del mismo objeto | distinto | **parecido** |
| Sirve para | verificar integridad | detectar duplicados visuales |

## 1.3 Por qué agrupamos: el leakage

Ahora la parte que importa.

Imagina que tienes 30 fotos de **la misma lata**, sobre **la misma mesa**, con
**la misma luz**, tomadas en la misma sesión. Son 30 archivos distintos, con 30
SHA distintos.

Si 25 caen en el conjunto de entrenamiento y 5 en el de prueba, pasa esto:

> El modelo no necesita aprender qué es un Monster Mango. Le basta con aprender
> **"esta mesa con esta luz = Mango"**. Y como esa misma mesa está en el
> conjunto de prueba, acierta. Tu métrica dice 98 % y el modelo no sabe nada.

Eso se llama **leakage** (fuga): información del conjunto de prueba se filtró
al entrenamiento.

**La solución** es agrupar las imágenes visualmente equivalentes y mandar
**el grupo entero** a un solo lado. Si la mesa está en entrenamiento, está
*toda* en entrenamiento y el conjunto de prueba nunca la vio.

En `prepare.py`, eso son cuatro líneas:

```python
grupos = defaultdict(list)
for r in registros:
    grupos[r["phash"]].append(r)     # mismo pHash = mismo grupo
```

**Y en TU dataset esto no es teórico.** Los números de tu `manifest.csv`:

```
2.585 imágenes
1.993 grupos
  398 grupos contienen MÁS de una imagen
```

**592 de tus imágenes tienen un gemelo visual** — casi un cuarto del dataset.
Sin agrupar, muchas de esas parejas habrían quedado repartidas entre
entrenamiento y prueba, y tus métricas estarían infladas.

Y la verificación final del script dice:

```
grupos que cruzan splits: 0
```

Eso es lo que puedes afirmar en la defensa, con el archivo en la mano.

---

# PARTE 2 — Qué significa "entrenar"

## 2.1 La unidad mínima

Todo empieza con una operación de secundaria:

```
y = w · x + b
```

- `x` es la entrada (un número)
- `w` es el **peso**: cuánto importa esa entrada
- `b` es el **sesgo**: un desplazamiento
- `y` es la salida

Una red neuronal es esta operación repetida **millones de veces** y conectada
en capas. Tu modelo tiene **23.649** de esos números (`w` y `b`) que se ajustan
durante el entrenamiento. Se llaman **parámetros**.

**Entrenar = encontrar los valores de esos 23.649 números.**

## 2.2 La loss: un número que mide el error

Al principio los 23.649 parámetros son **aleatorios**. Le pasas una foto de un
Monster y el modelo responde cualquier cosa.

La **loss** (pérdida) es una función que convierte "qué tan mal estuvo" en un
solo número:

```
loss alta  = el modelo se equivocó mucho
loss baja  = el modelo acertó
loss = 0   = perfecto (nunca pasa)
```

En tu corrida de presencia, la loss empezó en **0,6787** y terminó en
**0,2144**. Eso es literalmente el modelo aprendiendo.

**Entrenar = hacer que la loss baje.**

## 2.3 El gradiente: hacia dónde mover cada peso

Aquí está la idea central de todo el deep learning.

Imagina que estás en una montaña, con niebla, y quieres bajar. No ves el valle,
pero sí puedes sentir **la pendiente bajo tus pies**: si el suelo baja hacia la
izquierda, das un paso a la izquierda.

El **gradiente** es exactamente eso: para cada uno de los 23.649 parámetros,
la derivada de la loss respecto a ese parámetro. Responde a la pregunta:

> "Si subo un poquito este peso, ¿la loss sube o baja?"

Con esa respuesta, mueves cada peso en la dirección que baja la loss. Eso es
**descenso de gradiente**.

TensorFlow calcula los 23.649 gradientes automáticamente. El mecanismo se llama
**GradientTape**: graba todas las operaciones que ocurrieron al pasar la imagen
por la red, y después las recorre hacia atrás aplicando la regla de la cadena.

```python
with tf.GradientTape() as tape:        # empieza a grabar
    logits = modelo(imagen)            #   estas operaciones
    loss = loss_fn(etiqueta, logits)   #   quedan grabadas
grads = tape.gradient(loss, pesos)     # recorre la cinta hacia atrás
optimizer.apply_gradients(...)         # mueve los pesos
```

Lo que ocurra **fuera** del `with` no queda grabado y no tiene gradiente. Esa
es la respuesta exacta a "¿qué registra GradientTape?".

## 2.4 El learning rate: el tamaño del paso

El gradiente dice **hacia dónde**. El **learning rate** dice **cuánto**.

```
learning rate muy grande  ->  das saltos enormes, pasas de largo el valle,
                              la loss oscila o explota
learning rate muy chico   ->  avanzas un milímetro por paso, tardas
                              una eternidad
```

Tu valor es `0.001`, que es el default razonable de **Adam** (el optimizador).
Adam es más listo que el descenso simple: adapta el tamaño del paso para cada
parámetro por separado, según cómo se ha estado moviendo.

## 2.5 Batch y época — de dónde salen los "46/46"

No se le pasa una imagen a la vez (demasiado lento y ruidoso) ni todas juntas
(no caben en memoria). Se pasan en **lotes**.

- **Batch** = cuántas imágenes se procesan antes de **una** actualización de
  los pesos. El tuyo es 32.
- **Época** = una pasada completa por todo el conjunto de entrenamiento.

Tus números:

```
PRESENCIA:  1.468 imágenes / 32 =  46 lotes  ->  46 actualizaciones por época
SABOR:        341 imágenes / 32 =  11 lotes  ->  11 actualizaciones por época
```

**Por eso tu pantalla mostraba `46/46` en presencia y `11/11` en sabor.** Es la
barra de progreso contando lotes dentro de una época.

## 2.6 Por qué 25 épocas en uno y 35 en el otro

Primero, lo importante: **no hay una fórmula, y ese número es un MÁXIMO, no un
objetivo.** El que decide de verdad es el `EarlyStopping`.

Dicho eso, la razón de poner más en sabor:

```
PRESENCIA:  25 épocas × 46 lotes = 1.150 actualizaciones de pesos
SABOR:      35 épocas × 11 lotes =   385 actualizaciones de pesos
```

Sabor tiene **cuatro veces menos datos**, así que cada época le "enseña" mucho
menos. Aun con 35 épocas hace un tercio de las actualizaciones que presencia
con 25. Por eso se le dan más.

## 2.7 Qué pasó realmente en TU corrida (esto es oro para la defensa)

**Presencia: se detuvo sola en la época 15 de 25.** Mira tus propios números:

```
época 10:  val_loss 0.4201   <- el mejor
época 11:  0.4235
época 12:  0.4466
época 13:  0.4396
época 14:  0.4224      (mejor que la 11, pero PEOR que 0.4201)
época 15:  0.4250      <- 5 épocas sin mejorar, paciencia = 5  -> STOP
```

Cinco épocas seguidas sin superar el 0,4201 de la época 10, y la paciencia era
exactamente 5. **El modelo que quedó guardado es el de la época 10**, no el de
la 15, gracias a `restore_best_weights=True`.

**Sabor: se detuvo solo en la época 30 de 35.** Cuéntalo tú mismo:

```
época 24:  val_loss 0.2018   <- el mejor
época 25:  0.2289
época 26:  0.2031      (mejor que 25, pero PEOR que 0.2018)
época 27:  0.2091
época 28:  0.2623
época 29:  0.2705
época 30:  0.2780      <- 6 épocas sin mejorar, paciencia = 6  -> STOP
```

Seis épocas seguidas sin superar el 0,2018 de la época 24, y la paciencia era
exactamente 6. **El `EarlyStopping` hizo justo lo que debía** en los dos casos.

Si te preguntan "¿cómo elegiste el número de épocas?", esta es la respuesta
completa:

> "No lo elegí: puse un máximo generoso y dejé que el early stopping decidiera.
> Los dos se detuvieron solos —presencia en la época 15 de 25 y sabor en la 30
> de 35— porque llevaban 5 y 6 épocas sin mejorar la loss de validation. Los
> modelos guardados son los de las épocas 10 y 24, no los últimos."

---

# PARTE 3 — Por qué una CNN y no una red normal

## 3.1 El problema

Tu imagen es de 224 × 224 píxeles en color:

```
224 × 224 × 3 = 150.528 números de entrada
```

Si conectaras eso a una capa densa normal de solo 128 neuronas:

```
150.528 × 128 = 19.267.584 parámetros
```

**Diecinueve millones de parámetros en la primera capa**, para 1.468 imágenes
de entrenamiento. El modelo memorizaría el dataset completo y no generalizaría
nada.

Y hay un problema peor: esa red tendría que aprender **por separado** qué es
una lata arriba a la izquierda, qué es una lata en el centro y qué es una lata
abajo a la derecha. Para ella son 150.528 entradas independientes; no sabe que
los píxeles vecinos están relacionados.

## 3.2 La convolución: la idea que lo resuelve

Una **convolución** usa una ventanita pequeña —el **kernel**, típicamente de
3×3— y la **desliza por toda la imagen**. En cada posición multiplica y suma.

Ejemplo con un kernel que detecta bordes verticales:

```
kernel:              parche de imagen        parche uniforme
[-1  0  +1]          [ 10  10  200]          [ 50  50  50]
[-1  0  +1]          [ 10  10  200]          [ 50  50  50]
[-1  0  +1]          [ 10  10  200]          [ 50  50  50]
                     (oscuro | claro)        (todo igual)

resultado: (-10 + 0 + 200) × 3 = 570        (-50 + 0 + 50) × 3 = 0
           "AQUÍ HAY UN BORDE"               "aquí no pasa nada"
```

Dos consecuencias enormes:

1. **Poquísimos parámetros.** Tu primera Conv2D tiene **448** en total, no 19
   millones. La fórmula: `(3 × 3 × 3 canales + 1) × 16 filtros = 448`.
2. **El mismo kernel se usa en toda la imagen.** Si aprende a detectar el borde
   de una lata, lo detecta esté donde esté. La red no tiene que aprender cada
   posición por separado.

**Y lo más importante: los kernels no se programan, se aprenden.** Ese
`[-1 0 +1]` es un ejemplo didáctico. En tu modelo, los 16 kernels de la primera
capa son 16 detectores que el entrenamiento fue ajustando solo.

## 3.3 Filtros y mapas de características

Un **filtro** es un kernel. Tener **16 filtros** significa tener 16 detectores
distintos buscando 16 cosas distintas en paralelo.

Cada filtro produce un **mapa de características**: una imagen nueva donde cada
píxel dice "cuánto apareció mi patrón aquí".

```
entrada:  [224, 224, 3]     3 canales: rojo, verde, azul
salida:   [224, 224, 16]    16 mapas, uno por filtro
```

Y luego se apilan. Tu red tiene tres bloques:

- **Conv 1 (16 filtros)** — aprende bordes y cambios de color
- **Conv 2 (32 filtros)** — combina bordes en esquinas y texturas
- **Conv 3 (64 filtros)** — combina texturas en partes reconocibles: la garra,
  el bloque de color, el borde metálico de la lata

Cada capa ve un trozo más grande de la imagen porque trabaja sobre el resumen
de la anterior.

## 3.4 Pooling: encoger sin perder lo importante

**MaxPooling2D** toma ventanas de 2×2 y se queda **solo con el máximo**:

```
[ 12  40 ]
[  8  15 ]    ->    40
```

Alto y ancho se parten a la mitad. En tu modelo:

```
[224, 224, 16]  -> pool ->  [112, 112, 16]
[112, 112, 32]  -> pool ->  [ 56,  56, 32]
```

Tres beneficios:

1. **Menos cómputo** en las capas siguientes.
2. **Campo receptivo mayor**: después del pooling, un kernel de 3×3 abarca una
   zona el doble de grande de la imagen original.
3. **Invariancia a desplazamientos pequeños**: si la lata se mueve tres
   píxeles, el máximo de la ventana sigue siendo prácticamente el mismo.

**Por qué el máximo y no el promedio:** interesa saber **si el patrón apareció**
en algún lugar de la ventana, no cuánto apareció en promedio. Un borde fuerte
en una esquina no debe diluirse con tres píxeles vacíos.

## 3.5 ReLU: la no linealidad

```
ReLU(x) = max(0, x)      los negativos se vuelven cero, los positivos pasan
```

**Por qué es imprescindible:** sin ella, apilar capas sería inútil. La
composición de funciones lineales es otra función lineal, así que tus tres
convoluciones colapsarían matemáticamente en una sola. Con ReLU en medio, cada
capa puede aprender algo genuinamente nuevo.

## 3.6 Flatten vs GAP — la pregunta que hiciste

Después de la tercera convolución tienes un tensor de:

```
[56, 56, 64]  =  200.704 números
```

Y necesitas llegar a **1 número** (presencia) o **3** (sabor). Hay dos formas.

### Opción A: `Flatten`

**Flatten** significa "aplanar": convierte el tensor 3D en una lista larga.

```
[56, 56, 64]  ->  [200.704]      (una fila de 200.704 números)
```

Y después conectas eso a una capa densa. Si la capa tuviera 64 neuronas:

```
200.704 × 64 + 64 = 12.845.120 parámetros
```

**Casi 13 millones de parámetros**, en una sola capa. Tu modelo completo tiene
23.649. Sería **543 veces más grande** — para 1.468 imágenes de entrenamiento.

### Opción B: `GlobalAveragePooling2D` (GAP)

**GAP** significa "promedio global": toma cada uno de los 64 mapas y lo reduce
a **un solo número**, su promedio.

```
mapa 1  (56×56 = 3.136 valores)  ->  promedio  ->  1 número
mapa 2  (56×56 = 3.136 valores)  ->  promedio  ->  1 número
...
mapa 64                          ->  promedio  ->  1 número

[56, 56, 64]  ->  [64]           0 parámetros
```

### La comparación

| | Flatten + Dense(64) | GAP |
|---|---:|---|
| Parámetros | **12.845.120** | **0** |
| Qué conserva | dónde estaba cada activación | cuánto apareció cada patrón |
| Con 1.468 imágenes | memoriza el dataset | generaliza |

Y hay una segunda razón, conceptual: **`Flatten` conserva la posición**. Le
importa que la lata estuviera en la esquina superior izquierda. **GAP no**:
solo pregunta "¿apareció el patrón 'garra de Monster' en algún lugar de la
imagen?". Para clasificar un recorte, eso es exactamente lo que quieres.

Por eso en tu `model.summary()` la línea de GAP dice `0` parámetros. No es un
error: GAP no tiene nada que aprender, solo promedia.

## 3.7 Dropout

Durante el entrenamiento, apaga al azar el 20 % de las activaciones:

```
[0.8, 0.3, 0.9, 0.1, 0.5]  ->  [0.8, 0.0, 0.9, 0.0, 0.5]
```

**Por qué ayuda:** obliga a la red a no depender de unas pocas neuronas. Si en
cada paso puede desaparecer cualquiera, tiene que distribuir la información.

**En inferencia no apaga nada** (`training=False`). Y no tiene parámetros: por
eso también aparece con `0` en el summary.

Efecto secundario que hay que saber explicar: como el dropout **dificulta el
entrenamiento pero no la validación**, es normal que la loss de validation se
vea a veces mejor que la de train. Eso no es un error.

## 3.8 La última capa

```python
logits = tf.keras.layers.Dense(units)(x)
```

Toma los 64 números de GAP y produce la salida final:

- **Presencia:** `Dense(1)` → `64 × 1 + 1 = 65 parámetros`
- **Sabor:** `Dense(3)` → `64 × 3 + 3 = 195 parámetros`

Esos 130 de diferencia son la **única** diferencia estructural entre tus dos
modelos: 23.649 contra 23.779.

---

# PARTE 4 — De un número a una decisión

## 4.1 Qué es un logit

La última capa devuelve un número cualquiera: −7,3 o +4,1 o 0,02. Eso es un
**logit**. **No es una probabilidad.** Es "evidencia cruda" a favor de la clase.

## 4.2 Sigmoid: un logit → una probabilidad

```
P = 1 / (1 + e^-z)

sigmoid(-5) = 0.0067      sigmoid(0) = 0.500      sigmoid(+5) = 0.993
```

Aplasta cualquier número real al intervalo (0, 1). Se usa cuando hay **una
sola** pregunta de sí/no. Tu Modelo A.

## 4.3 Softmax: varios logits → una distribución

```
P_i = e^z_i / suma de todos los e^z

softmax([1, 5, 1]) = [0.0177, 0.9647, 0.0177]      suma = 1.0
```

Se usa cuando hay que **elegir una entre varias**. Tu Modelo B.

**La consecuencia conceptual:** softmax reparte obligatoriamente el 100 % entre
las clases que existen. Por eso **el Modelo B no puede decir "esto no es un
Monster"** — no tiene una salida para eso. Le muestras una Coca-Cola y te dirá
"87 % original". Por eso existe el Modelo A.

## 4.4 Por qué los modelos NO llevan sigmoid ni softmax

Porque la loss se configura con `from_logits=True` y la aplica ella misma, de
forma **numéricamente estable**. Calcularlo en dos pasos separados desborda:
`e^1000` es infinito, y `log(0)` es menos infinito.

**Es un contrato de dos partes.** Si algún día le agregas softmax al modelo,
tienes que cambiar la loss a `from_logits=False`. Tener las dos cosas aplica la
transformación dos veces y el modelo no aprende.

## 4.5 El umbral

Sigmoid te da `P(monster) = 0.34`. ¿Eso es un Monster o no?

**El modelo no decide. Tú decides**, comparando contra un **umbral**.

Y el 0,5 no tiene nada de sagrado. Tu umbral es **0,306490**, elegido en
validation maximizando F2. Es bajo a propósito: acepta más, prioriza no perder
latas reales. Ese es el dial más importante del sistema, y se puede mover en
producción sin reentrenar nada.

---

# PARTE 5 — Los tres conjuntos

| Conjunto | Para qué | Cuántas veces se mira |
|---|---|---|
| **train** | Calcular la loss, los gradientes y actualizar los pesos | siempre |
| **validation** | Decidir arquitectura, learning rate, épocas, class weights y **umbral** | todas las que quieras |
| **test** | Estimar cómo generaliza la versión final | **UNA vez** |

**La regla de oro:**

> Si miras test, cambias algo y vuelves a medir test, ese conjunto **se
> convirtió en validation** y tu métrica final dejó de ser imparcial.

**Por qué no basta con train y validation:** porque tomas decenas de decisiones
mirando validation (épocas, umbral, arquitectura). Después de tantas
decisiones, algo de suerte se coló en ese número. Test es el único conjunto que
no participó en ninguna, y por eso es la única estimación honesta.

En tu proyecto: el split `val` que venía de Kaggle se reservó **completo** como
test local y nunca se tocó. Por eso el `metadata.json` guarda
`"uso_test": false`.

---

# PARTE 6 — Qué problema resuelve cada herramienta

Cada una de estas tres existe por una razón concreta. Si sabes **qué problema
resuelve**, no necesitas memorizar nada más.

## 6.1 ONNX

### El problema

Entrenaste en Python con TensorFlow. Ahora quieres que el modelo corra **en el
navegador de un teléfono**.

TensorFlow no existe ahí. No puedes instalar Python en un celular y pedirle al
usuario que ejecute `pip install tensorflow` (son cientos de megabytes). El
`.keras` es un formato que solo Keras entiende.

### La solución

**ONNX** (*Open Neural Network Exchange*) es un formato **abierto y neutral**
para describir un modelo. Es el "PDF" de los modelos: lo genera un programa y
lo lee cualquier otro.

```
TensorFlow  ->  modelo.keras  ->  conversión  ->  modelo.onnx
                                                       |
                                                       +-> ONNX Runtime Python
                                                       +-> ONNX Runtime Web (navegador)
                                                       +-> ONNX Runtime móvil
                                                       +-> C++, Java, C#...
```

### Qué hay dentro de un .onnx

Un modelo entrenado son dos cosas: **qué operaciones hacer** y **con qué
números**. ONNX guarda las dos como un **grafo**:

| Componente | Qué es | En tu modelo |
|---|---|---|
| **Grafo** | El flujo: por dónde entran los datos, en qué orden se opera, por dónde salen | Input → Rescaling → Conv → Pool → … → Dense |
| **Nodos** | Cada operación individual | `Conv`, `Relu`, `MaxPool`, `GlobalAveragePool`, `Gemm` |
| **Initializers** | Los tensores constantes: **los pesos y sesgos ya aprendidos** | tus 23.649 números |

### El opset

El **opset** es la **versión del diccionario de operaciones**. Define qué
significa exactamente `Conv` y qué atributos acepta. Tu proyecto usa el 18.

> **Un opset más alto NO es automáticamente mejor.** El conversor puede no
> saber emitir esos operadores, y el runtime destino —ONNX Runtime Web sobre
> WebAssembly, por ejemplo— puede no implementarlos. Se elige el opset común
> más bajo que esté **probado en toda la cadena**.

### Los tres niveles de éxito

```
Nivel 1: el archivo .onnx se creó                 <- no significa nada
Nivel 2: onnx.checker.check_model() pasa          <- valida ESTRUCTURA
Nivel 3: Keras y ONNX dan los MISMOS NÚMEROS      <- solo este permite desplegar
```

**`onnx.checker` no demuestra equivalencia numérica.** Comprueba que el archivo
esté bien formado y que los operadores existan en ese opset. **No compara
ninguna salida contra Keras.** Un modelo con los canales de color invertidos
pasa el checker sin problemas.

Por eso `export_onnx.py` pasa el mismo lote de imágenes por los dos caminos y
compara. **Tus resultados:**

```
presence:  error máximo 4.768e-07   acuerdo de decisión 1.00   OK
flavor:    error máximo 5.960e-07   acuerdo de decisión 1.00   OK
```

Cuatro diezmillonésimas de diferencia. Eso es ruido de punto flotante —
distinto orden de sumas entre TensorFlow y ONNX Runtime—, no un error de
conversión.

**Por qué también se compara la DECISIÓN y no solo el número:** si Keras dice
`p = 0.4999` y ONNX dice `0.5001`, la diferencia numérica es despreciable pero
la respuesta se invierte. Por eso el reporte incluye `acuerdo_de_decision`.

### Lo que ONNX NO es

- No es un framework de entrenamiento (solo inferencia).
- No garantiza compatibilidad universal (depende del opset y del runtime).
- No garantiza equivalencia numérica (por eso hay que verificarla).
- **No es cifrado ni protección de propiedad intelectual.** Quien recibe un
  `.onnx` puede abrir el grafo con Netron y extraer los pesos con dos líneas de
  Python. Si te preguntan cómo proteger el modelo, la respuesta es
  **arquitectura híbrida**: dejar la parte sensible en el servidor.

## 6.2 Ionic

### El problema

Tienes dos modelos. Necesitas una **aplicación** que abra la cámara, capture un
frame y muestre el resultado. ¿Dónde corre la inferencia?

**Opción A: en el servidor.** El teléfono manda la foto, el servidor responde.
Problema: tu capacidad de atender usuarios queda limitada por tu hardware.

```
 100 usuarios simultáneos  ->   160 GB de RAM
1000 usuarios simultáneos  ->  1600 GB de RAM
```

El costo crece linealmente con los usuarios y lo pagas tú.

**Opción B: en el cliente.** El modelo se descarga al teléfono y la inferencia
corre ahí. Ese cómputo **no es tuyo**: es del usuario. Puedes atender a miles
sin escalar nada. Además funciona sin conexión y la imagen nunca sale del
dispositivo (privacidad).

El costo: gasta batería y calienta el teléfono, y expones el modelo a quien
quiera inspeccionarlo.

Tu proyecto eligió **B**, y esa es *la* decisión de arquitectura que hay que
saber defender.

### Qué es Ionic

**Ionic** es un framework para construir aplicaciones móviles usando tecnología
web: HTML, CSS y TypeScript. Por dentro es una aplicación **Angular** con
componentes que se ven como los nativos de un teléfono.

La aplicación corre en un navegador. Con **Capacitor** se puede empaquetar en
un APK de Android, pero eso es un paso posterior.

### Qué hace la app (y qué no)

**Ionic no entrena nada.** La app solo:

1. pide la cámara con `getUserMedia`
2. dibuja los frames en un `<canvas>`
3. prepara los píxeles: descarta el canal alfa (el canvas entrega **RGBA**),
   ajusta el rango, arma un `Float32Array`
4. llama a **ONNX Runtime Web** para ejecutar el Modelo A
5. aplica sigmoid, compara con el umbral, y **solo si acepta** ejecuta el B
6. muestra el estado, el resultado y los errores

### Dos conceptos web que sí entran

**WASM (WebAssembly)** es un formato binario que el navegador ejecuta a
velocidad casi nativa. ONNX Runtime Web y OpenCV.js están compilados a WASM: por
eso pueden correr una red neuronal dentro de una pestaña.

**Backpressure.** La cámara entrega 30 frames por segundo; una inferencia tarda
más que eso. Si lanzas una inferencia por frame, encolas trabajos más rápido de
lo que se resuelven y la app se ahoga. La solución es un **candado**: si ya hay
una inferencia corriendo, se descarta el frame nuevo.

Y un detalle que se pregunta mucho: los objetos de OpenCV.js viven en la
memoria de WASM, **que el recolector de basura de JavaScript no administra**.
Si creas un `cv.Mat` por frame y no llamas `.delete()`, la memoria crece 30
veces por segundo hasta que la aplicación se cierra. El GC de JS funciona
perfectamente y aun así te quedas sin memoria, porque no es memoria de JS.

## 6.3 Optuna

### El problema

Hay dos tipos de números en tu modelo:

| | **Parámetros** | **Hiperparámetros** |
|---|---|---|
| Qué son | los pesos y sesgos | la configuración |
| Cuántos | 23.649 | unos pocos |
| Quién los elige | **el entrenamiento**, por gradiente | **tú**, antes de entrenar |
| Ejemplos | `w`, `b` | learning rate, dropout, filtros, batch size |

Los parámetros se aprenden solos. **Los hiperparámetros no tienen gradiente**:
no hay forma de derivar la loss respecto al learning rate. La única manera de
saber si `dropout=0.2` es mejor que `0.3` es **entrenar dos veces y comparar**.

Y las combinaciones explotan: 3 valores de filtros × 5 de dropout × varios de
learning rate son decenas de entrenamientos.

### La solución

**Optuna** automatiza esa búsqueda de forma inteligente.

| Término | Qué es |
|---|---|
| **Trial** | Un intento: una combinación concreta, entrenada y evaluada |
| **Objective** | La función que Optuna optimiza. Devuelve una métrica de **validation** |
| **Study** | La colección de trials, guardada en una base SQLite para poder pausar y reanudar |
| **Sampler** | Decide qué combinación probar después. El TPE aprende de los trials previos en vez de probar al azar |
| **Pruner** | **Mata** un trial a mitad de camino si va claramente peor que los anteriores |

El **pruner** necesita que el trial le reporte la métrica **época por época**
(`trial.report(...)` + `should_prune()`). Sin eso no tiene con qué decidir.

Y cada trial **construye un modelo nuevo desde cero**. Si reutilizaras el
anterior, medirías el efecto acumulado de los trials previos, no el de los
hiperparámetros.

### Por qué Optuna JAMÁS mira test

Si el objective usara test, Optuna elegiría —entre decenas de combinaciones— la
que da la puntuación más alta **en ese examen específico**. Eso se llama
**sesgo de selección**: test dejaría de ser una estimación imparcial y se
convertiría en otro conjunto de entrenamiento.

Y el corolario: **la mejor validation que encuentre Optuna todavía necesita un
test final**, precisamente porque de tantos intentos algo de suerte se coló en
ese número.

### El costo real

Un entrenamiento productivo puede tomar **un mes 7×24 en GPU** (100 épocas ×
100 trials). Tu caso es mucho más chico: cada época de presencia te tomó unos
10 segundos, así que 2 trials de 2 épocas son minutos. Optuna es opcional y va
**después** de tener un baseline que carga, entrena, guarda y recarga.

**Optuna no arregla un dataset malo.**

---

# PARTE 7 — Tus resultados, leídos

Para ver estos números como gráficos:

```powershell
.\.venv\Scripts\python.exe graficos.py --test
```

La explicación de cada métrica y de cada curva está en `METRICAS_EXPLICADAS.md`.

## 7.1 Modelo A — presencia

```
                          VALIDATION (388)      TEST (298)
accuracy                      0,9021              0,9128
precision                     0,7945              0,8491
recall                        0,9355              0,9000
F2                            0,9034              0,8893
PR-AUC                        0,8333              0,9374
baseline de clase mayoritaria 0,6804              0,6644
umbral                        0,306490  (elegido)  0,306490  (aplicado)

matriz de TEST [no_monster, monster]:
                pred no_monster   pred monster
real no_monster      182               16        <- 16 falsas alarmas
real monster          10               90        <- 10 Monsters perdidas
```

**Cómo leerlo:**

- Le ganas al baseline por 25 puntos (0,913 vs 0,664). El modelo aprendió algo.
- **Recall 0,900**: de 100 Monster, encontraste 90. Las 10 que se escaparon son
  las peores, porque el Modelo B nunca las vio.
- **Precision 0,849**: de 106 veces que dijiste "Monster", 16 no lo eran. Esas
  16 llegan al Modelo B, que **no tiene clase "otro"** y les inventa un sabor.
- El umbral se eligió **en validation** y en test solo **se aplicó**.
  Recalibrarlo mirando test sería ajustar una decisión al examen final.

### La sorpresa: el PR-AUC de test es MEJOR que el de validation

`0,9374` contra `0,8333`. Suena imposible y tiene una explicación exacta: los
**negativos difíciles se agregaron solo a train y validation, nunca a test**,
porque test estaba protegido. Tu validation es hoy **más exigente** que tu test.

**Los dos números no son comparables entre sí.** Es la consecuencia de haber
hecho lo correcto, no una mejora del modelo.

## 7.2 Modelo B — sabor

```
                     VALIDATION (99)     TEST (30)
accuracy                 0,9596           0,8667
macro-F1                 0,9614           0,8624
baseline                 0,4545           0,3333

matriz de VALIDATION            matriz de TEST
      mango orig white                mango orig white
mango    19    0     1          mango    10    0     0
orig      0   42     3          orig      0    9     1
white     0    0    34          white     1    2     7
```

**El hallazgo, y su corrección.** En validation los 4 errores iban **todos
hacia `ultra_white`**, y parecía un sesgo claro: la clase clara atraía los
errores. La explicación era plausible —al perder saturación por desenfoque o
sobreexposición, las otras latas se acercan visualmente a la pálida.

**El test no lo confirmó.** Ahí hay 4 errores y solo 1 va hacia `ultra_white`;
los otros 3 salen de ella.

Con 30 imágenes de test y 99 de validation, **un solo error mueve más de 3
puntos**. Lo que parecía un patrón era ruido de muestra pequeña.

> "Observé el patrón en validation, formulé una hipótesis causal y el test no la
> confirmó. Con 30 imágenes no tengo potencia estadística para afirmar un sesgo
> direccional, así que lo dejo como hipótesis abierta y la primera acción sería
> ampliar el test de sabor antes de intentar explicarlo."

Decir eso vale más que haber tenido razón.

## 7.3 El pipeline completo: la propagación de errores

Evaluar A y B por separado no basta. Lo que le importa al negocio es la
composición:

```
aceptación de A            0,8000     24 de 30 Monsters reales pasaron el filtro
accuracy de sabor si pasa  0,9167
                           ------
accuracy punta a punta     0,7333  =  0,8000 × 0,9167
```

**Dos modelos de 0,91 y 0,87 forman un producto de 0,73.**

El Modelo A rechazó 6 Monsters reales —4 de ellas Mango Loco— y esos errores
son **irrecuperables**: el Modelo B nunca las vio. **El recall de A es el techo
del sistema completo**, y el umbral de 0,306 es lo que lo está bajando.

## 7.4 El límite que ninguna de estas métricas muestra

Todos los números de arriba se midieron con imágenes **del mismo dataset**. Con
fotos reales el comportamiento es otro:

```
17 fotos reales sin ninguna Monster (latas de otras marcas, objetos, escenas)
aceptadas por el Modelo A:  17 de 17     P(monster) promedio 0,9455
```

**El Modelo A no distingue Monster de otras latas.** Distingue "producto en
primer plano" de "escena cualquiera", porque los negativos del dataset no
contienen ni una sola lata. El experimento completo, con la curva
dosis-respuesta de los negativos difíciles, está en `EXPERIMENTO_NEGATIVOS.md`.

Esa es la diferencia entre "funciona donde lo medí" y "funciona". Y es el
hallazgo más valioso del proyecto, porque está **medido**, no supuesto.

---

*Fin.*
