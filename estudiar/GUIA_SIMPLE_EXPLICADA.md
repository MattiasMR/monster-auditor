# Monster Auditor (versión simple) — explicación completa

Este documento explica **todo el código** de `simple/`, línea por línea, y la
teoría que hay detrás de cada decisión. Está escrito para que puedas responder
las tres cosas que entran al examen: **métricas, teoría e implementación**.

> **Nota:** este documento explica los ocho archivos del núcleo. Después se
> agregaron cinco más, documentados en el `README.md` y en
> `METRICAS_EXPLICADAS.md`:
>
> | Archivo | Qué hace |
> |---|---|
> | `download_dataset.py` | Baja el subconjunto exacto desde Kaggle, guiado por `data/manifest_fuente.jsonl` |
> | `graficos.py` | Genera ROC, PR, curva de umbral, matrices y curvas de entrenamiento |
> | `agregar_negativos.py` | Añade negativos difíciles a train y validation (nunca a test) |
> | `comparar.py` | Evalúa dos modelos sobre el **mismo** conjunto |
> | `probar_carpeta.py` | Mide el modelo sobre una carpeta de fotos propias (fuera de dominio) |

Orden sugerido de lectura: §1 y §2 (el mapa), después §6 (métricas, lo más
evaluable), después el resto en orden.

**Índice**

1. El producto en un minuto
2. El recorrido de una imagen, de principio a fin
3. `config.py` — el contrato
4. `prepare.py` — de la descarga al dataset entrenable
5. `model.py` — la CNN, capa por capa
6. `metrics.py` — todas las fórmulas, con ejemplos numéricos
7. `train.py` — el ciclo de entrenamiento
8. `pipeline.py` — la regla A → B
9. `predict.py` — OpenCV, BGR/RGB y ROI
10. `evaluate.py` — el test protegido
11. `export_onnx.py` — portabilidad y equivalencia
12. `test_pipeline.py` — por qué un mock demuestra algo
13. Cómo leer tus propios resultados
14. Las preguntas que te van a hacer
15. Glosario

---

# 1. El producto en un minuto

```
imagen / video / cámara
        |
        v
   ROI  (recorte elegido por una REGLA o una PERSONA)
        |
        v
   BGR -> RGB   +   resize 224x224      (float32, rango 0..255, layout NHWC)
        |
        v
   MODELO A — ¿hay una Monster?
   1 logit  ->  sigmoid  ->  P(monster)
        |
   P < umbral  ------------------------->  "no_monster"    B NO se ejecuta
        |
   P >= umbral
        v
   MODELO B — ¿qué sabor?
   3 logits  ->  softmax  ->  mango_loco | original | ultra_white
        |
        v
   salida:  P(monster)  +  P(sabor | monster)  +  latencia  +  limitaciones
```

## Lo que el sistema NO hace

**Esto es clasificación, no detección.** Una clasificación recibe una imagen y
devuelve **una etiqueta global**. Un detector devuelve **posiciones**:

```
clasificación:  una ROI            ->  "original"
detección:      una góndola entera ->  caja1+clase, caja2+clase, caja3+clase...
```

Este proyecto nunca aprendió cajas delimitadoras, ni coordenadas, ni máscaras.
La ROI la eligió alguien. Redimensionar un recorte y clasificarlo **no lo
convierte en detección**.

Por eso la frase honesta es:

> "El prototipo audita una región elegida y devuelve presencia y sabor."

Y la frase que **no** corresponde decir:

> "Encuentra automáticamente todas las latas de una estantería."

Esa segunda necesitaría otro dataset (con cajas anotadas) y un detector como
tercer componente. Es un proyecto distinto, no una modificación cosmética.

## Por qué dos modelos y no uno de cuatro clases

Podrías hacer un solo modelo con cuatro salidas: `no_monster`, `mango_loco`,
`original`, `ultra_white`. Es la pregunta que más se cae en las defensas.
Cuatro razones:

1. **Los dos errores cuestan distinto.** Confundir Mango con Original es un
   error de inventario. Aceptar una Coca-Cola como Monster es un error de
   *validez del dato*: contamina todo el reporte. Separarlos permite poner un
   umbral independiente sobre la decisión cara.
2. **El umbral es un dial ajustable en producción.** Lo mueves sin reentrenar
   nada.
3. **Se reportan probabilidades separadas.** `P(monster)` y
   `P(sabor | monster)` son dos preguntas distintas. Un softmax de cuatro
   clases las mezcla y ya no puedes distinguir "no estoy seguro de que sea
   Monster" de "sé que es Monster pero no sé el sabor".
4. **B se reentrena solo** cuando aparece un sabor nuevo, sin tocar A.

El costo de la cascada: **los errores se propagan**. Si A rechaza mal, B nunca
ve el caso y ese error es irrecuperable. **El recall de A es el techo del
sistema completo.**

---

# 2. El recorrido de una imagen, de principio a fin

Este es el hilo que conecta todos los archivos. Si puedes contarlo de memoria,
entiendes el proyecto.

| # | Dónde | Qué le pasa a la imagen |
|---|---|---|
| 1 | `prepare.py` | Se abre el original, se corrige la orientación EXIF y se convierte a RGB |
| 2 | `prepare.py` | Se calcula su **pHash** y se agrupa con sus visualmente idénticas |
| 3 | `prepare.py` | El grupo entero recibe un split: `train`, `validation` o `test` |
| 4 | `prepare.py` | Se redimensiona a 224×224 y se guarda como JPEG en su carpeta de clase |
| 5 | `train.py` | Keras la carga en lotes de 32 → tensor `[32, 224, 224, 3]` en 0..255 |
| 6 | `model.py` | `Rescaling(1/255)` la lleva a 0..1 **dentro** del modelo |
| 7 | `model.py` | Tres bloques Conv+Pool → GAP → Dropout → Dense → **logits** |
| 8 | `train.py` | La loss compara logits contra la etiqueta y calcula gradientes |
| 9 | `train.py` | Adam ajusta los pesos. Repetir hasta que validation deje de mejorar |
| 10 | `predict.py` | En producción: OpenCV lee BGR → se convierte a RGB → se recorta la ROI |
| 11 | `pipeline.py` | `preparar()` la deja en `[1, 224, 224, 3]` float32, **sin dividir por 255** |
| 12 | `pipeline.py` | Modelo A → sigmoid → comparar con umbral → (quizá) Modelo B → softmax |
| 13 | `export_onnx.py` | El mismo grafo, incluido el `Rescaling`, se exporta a `.onnx` |

**El punto 6 y el punto 11 son el mismo contrato visto desde los dos lados.**
El modelo espera píxeles 0..255 porque él mismo los normaliza. Si el
consumidor dividiera por 255, la división ocurriría dos veces:
`255 / 255 / 255 = 0.0039`, y el modelo recibiría una imagen casi negra. No
lanzaría ningún error: solo predeciría mal.

---

# 3. `config.py` — el contrato

31 líneas, ninguna lógica. Solo decisiones.

```python
IMAGE_SIZE = (224, 224)          # (alto, ancho)
INPUT_SHAPE = (224, 224, 3)      # alto, ancho, canales RGB
SEED = 42
BATCH_SIZE = 32

PRESENCE_CLASSES = ["no_monster", "monster"]
FLAVOR_CLASSES = ["mango_loco", "original", "ultra_white"]

VALIDATION_FRACTION = 0.20
```

## Por qué existe este archivo

Sin un contrato central, un archivo podría creer que `monster` es la clase 0 y
otro que es la 1. **El orden de las clases define el índice del logit**, así
que invertirlo da vuelta todas las métricas sin producir ningún error.

`PRESENCE_CLASSES = ["no_monster", "monster"]` significa exactamente esto: en
la matriz de confusión, la fila 0 es `no_monster` y la fila 1 es `monster`; y
el único logit del Modelo A representa la evidencia a favor de **`monster`**,
que es la clase positiva.

`FLAVOR_CLASSES` fija que el logit 0 es Mango Loco, el 1 es Original y el 2 es
Ultra White. `image_dataset_from_directory` recibe esta lista explícitamente
(`class_names=...`) en vez de descubrir el orden ordenando alfabéticamente las
carpetas — así el orden no depende del sistema de archivos.

## Qué es una semilla y qué no garantiza

`SEED = 42` fija el generador de números aleatorios de Python, NumPy y
TensorFlow. Controla la inicialización de pesos, el barajado del dataset y el
dropout.

**Lo que una semilla no garantiza:** resultados idénticos entre máquinas.
El paralelismo de la CPU, las versiones de las librerías y la GPU cambian el
orden de las sumas en punto flotante, y eso cambia el último decimal. Por eso
además se guardan las versiones y la configuración en `metadata.json`.

---

# 4. `prepare.py` — de la descarga al dataset entrenable

Lee `../data/raw` y produce `simple/data/` con la estructura que Keras
entiende:

```
simple/data/
├── manifest.csv
├── presence/
│   ├── train/{no_monster,monster}/
│   ├── validation/{no_monster,monster}/
│   └── test/{no_monster,monster}/
└── flavor/
    ├── train/{mango_loco,original,ultra_white}/
    ├── validation/{mango_loco,original,ultra_white}/
    └── test/{mango_loco,original,ultra_white}/
```

## 4.1 Por qué descargar, preparar y entrenar son tres cosas distintas

- **Descargar** obtiene los originales tal cual. `data/raw` es **inmutable**.
- **Preparar** valida, normaliza, agrupa, divide y convierte.
- **Entrenar** ajusta pesos usando **únicamente** datos ya preparados.

Se separan porque cada etapa es reproducible y depurable por sí sola. Si
mezclaras descarga con entrenamiento, cada experimento volvería a bajar gigas y
no podrías saber si un resultado raro vino del dato o del modelo.

## 4.2 `abrir_rgb` — dos líneas que evitan dos bugs

```python
imagen = Image.open(ruta)
imagen = ImageOps.exif_transpose(imagen)
return imagen.convert("RGB")
```

- **`exif_transpose`**: las cámaras de teléfono guardan la foto siempre en la
  misma orientación física y anotan en los metadatos EXIF cuánto hay que
  rotarla. Sin esta línea, entrenarías con fotos de lado.
- **`convert("RGB")`**: un PNG con transparencia llega con 4 canales (RGBA) y
  un blanco y negro con 1. El modelo declara 3. Esta línea uniforma todo.

## 4.3 pHash — la clave del proyecto

```python
r["phash"] = str(imagehash.phash(imagen))
```

Un **hash criptográfico** como SHA-256 describe los **bytes**: cambia un solo
bit y el hash es completamente distinto. Sirve para detectar copias exactas y
corrupción.

Un **pHash** (*perceptual hash*) describe **cómo se ve** la imagen. El
procedimiento es: reducir a una miniatura en escala de grises, aplicarle una
transformada de coseno discreta (DCT) para quedarse con las frecuencias bajas
—que son la estructura general, no el detalle—, y comparar cada valor contra
la mediana. Resultado: 64 bits.

**Consecuencia:** dos archivos con SHA-256 completamente distinto pueden tener
el mismo pHash, si son la misma foto recomprimida, redimensionada, o la misma
escena fotografiada con segundos de diferencia.

Y ese es exactamente el caso que apareció en este proyecto:

```
00_26_36.566884.jpg   418.500 bytes   (split remoto val)
00_48_47.529136.jpg   407.478 bytes   (split remoto train)
00_50_11.895858.jpg   406.120 bytes   (split remoto train)
```

Tres archivos distintos, tres SHA-256 distintos, tres tamaños distintos. Pero
son la misma escena vacía fotografiada el mismo día con veinte minutos de
diferencia. El SHA no las agrupa. **El pHash sí.**

## 4.4 `asignar_splits` — la regla más importante del dataset

```python
grupos = defaultdict(list)
for r in registros:
    grupos[r["phash"]].append(r)
```

Un diccionario. Eso es todo. Todos los registros con el mismo pHash forman un
**grupo**, y el grupo entero va a un solo split. Nunca se parte.

> **Simplificación respecto al proyecto anterior:** aquel usaba Union-Find
> sobre cuatro claves (basename, SHA fuente, SHA del JPEG 224 y pHash). Una
> sola clave las subsume: dos archivos idénticos tienen el mismo pHash, y dos
> recompresiones de la misma foto también. El grafo desaparece.

Las tres reglas:

```python
if origenes == {"train", "val"}:      # el grupo mezcla ambos orígenes
    descartados.extend(miembros)      #   -> se descarta entero
    continue

if "val" in origenes:                 # viene del val remoto
    split = "test"                    #   -> test protegido
else:                                 # viene solo del train remoto
    rng = random.Random(f"{SEED}:{phash}")
    split = "validation" if rng.random() < VALIDATION_FRACTION else "train"
```

**Por qué el `val` de Kaggle se llama `test` acá.** El nombre `val` viene del
dataset publicado. Este proyecto decide reservarlo y no usarlo para
seleccionar nada. Desde ese momento su función metodológica es **test**, aunque
la carpeta original diga otra cosa.

```
Kaggle train  ->  train local + validation local
Kaggle val    ->  test local protegido
```

**Por qué el split train/validation es determinista.** La semilla se deriva del
pHash del grupo: `random.Random(f"{SEED}:{phash}")`. La misma huella siempre
cae del mismo lado, sin importar el orden en que se recorran los archivos ni
cuántas veces corras el script. No es un `random.shuffle` sobre una lista.

> El 20 % es una **probabilidad por grupo**, no una promesa de que cada clase
> tenga exactamente 20 %. Con muchos grupos se acerca; con pocos, no.

**Por qué se descarta el grupo que mezcla train y val.** No hay forma honesta
de resolverlo: si lo mandas a train, esa imagen también está en test y lo
contaminas; si lo mandas a test, entrenaste con ella. Perder unas pocas
imágenes de miles es preferible a un test sucio. El script te dice cuáles
descartó y por qué.

## 4.5 Qué es leakage y por qué esto lo evita

**Leakage** es que información de validation o de test se filtre al
entrenamiento.

La forma obvia: copiar el mismo archivo a dos carpetas. La forma **sutil**, y
la que de verdad ocurre: la misma lata física fotografiada treinta veces en la
misma sesión, mismo fondo, misma luz. Si unas tomas caen en train y otras en
test, el modelo puede reconocer **la sesión, el fondo o esa lata específica**
en vez de aprender qué es un Monster Mango. Aunque los archivos sean distintos,
**el caso no es independiente** y tus métricas quedan infladas.

Por eso el split es **por grupo, no por imagen**.

La misma regla, generalizada: **cualquier resampling, oversampling, SMOTE o
augmentation se aplica solo a train, y después del split.** SMOTE antes del
split crea puntos sintéticos interpolando entre vecinos: un punto sintético del
train puede haberse construido usando —o quedar como casi-copia de— un punto
que después cae en test.

## 4.6 La verificación final

```python
por_grupo = defaultdict(set)
for r in registros:
    por_grupo[r["group_id"]].add(r["split"])
cruzados = [g for g, s in por_grupo.items() if len(s) > 1]
print(f"grupos que cruzan splits: {len(cruzados)}  (debe ser 0)")
```

Tres líneas. El proyecto anterior tenía un `validate_dataset.py` de 414 líneas
con trece comprobaciones; la única que realmente importa es esta, y se hace en
el momento en que se construye el dataset.

---

# 5. `model.py` — la CNN, capa por capa

Una sola función construye los dos modelos. **Lo único que cambia es el número
de unidades de la última capa.**

```
Input                       [N, 224, 224,  3]
Rescaling(1/255)            [N, 224, 224,  3]
Conv2D 16, 3x3, same, ReLU  [N, 224, 224, 16]
MaxPooling2D 2              [N, 112, 112, 16]
Conv2D 32, 3x3, same, ReLU  [N, 112, 112, 32]
MaxPooling2D 2              [N,  56,  56, 32]
Conv2D 64, 3x3, same, ReLU  [N,  56,  56, 64]
GlobalAveragePooling2D      [N,  64]
Dropout 0.2                 [N,  64]
Dense(units)                [N,  units]      <- LOGITS
```

`N` es el batch: 1 para una foto suelta, 32 en entrenamiento.

## 5.1 `Input` y el layout NHWC

```python
entrada = tf.keras.Input(shape=INPUT_SHAPE, name=f"{name}_image")
```

Declara el contrato; todavía no contiene ninguna imagen.

**NHWC** = `(batch, alto, ancho, canales)`. Es el layout `channels_last`, el
default de Keras. Históricamente favorece a la CPU porque deja los tres canales
de un mismo píxel contiguos en memoria.

**ONNX y PyTorch usan NCHW** = `(batch, canales, alto, ancho)`. Cambiar uno por
otro **no cambia la cantidad de valores** (3·224·224 = 150.528 en ambos), pero
sí su significado y su orden. Por eso una transposición faltante no lanza
error: el runtime acepta el tensor e interpreta los datos en un orden falso.

> En este proyecto el ONNX conserva **NHWC**, así que no hay transposición. Es
> importante que lo digas así: documentar el layout real vale más que repetir
> el `[1,3,224,224]` de un ejemplo ajeno.

## 5.2 `Rescaling(1/255)` — la decisión de diseño más consecuente

```python
x = tf.keras.layers.Rescaling(1.0 / 255.0)(entrada)
```

Los píxeles llegan como enteros 0..255. Las redes entrenan mejor con entradas
pequeñas y centradas, así que hay que normalizar. **La pregunta es dónde.**

Poniéndolo **dentro del modelo**:

- `train.py` no divide por 255
- `pipeline.py` no divide por 255
- una app web no divide por 255
- **y el `.onnx` exportado contiene la misma operación**, así que la regla viaja
  con el artefacto

Si estuviera fuera, cada consumidor tendría que recordarlo, y el día que uno se
olvide (o lo haga dos veces) el modelo predice mal en silencio.

## 5.3 `Conv2D` — qué aprende realmente

Una convolución desliza un **kernel** de 3×3 sobre la imagen y, en cada
posición, multiplica y suma. Cada kernel es un detector de patrón que **se
aprende**: la primera capa termina detectando bordes y cambios de color; la
segunda combina bordes en esquinas y texturas; la tercera combina texturas en
partes reconocibles (la garra, el bloque de color, el borde de la lata).

- `padding="same"` conserva alto y ancho (rellena el borde con ceros).
- `activation="relu"` reemplaza los negativos por cero. **Sin una activación no
  lineal, apilar capas es inútil**: la composición de funciones lineales es
  otra función lineal, así que tres convoluciones colapsarían en una sola.

**Parámetros de una Conv2D:**

```
(k · k · canales_entrada + 1) · filtros        el +1 es el sesgo

Conv 1: (3·3·3  + 1) · 16 =    448
Conv 2: (3·3·16 + 1) · 32 =  4.640
Conv 3: (3·3·32 + 1) · 64 = 18.496
```

## 5.4 `MaxPooling2D` — reducir sin perder lo importante

Se queda con el **máximo** de cada ventana de 2×2. Alto y ancho se parten a la
mitad. Tres efectos: menos cómputo, un campo receptivo mayor en las capas
siguientes, e **invariancia a pequeños desplazamientos** — si la lata se mueve
tres píxeles, la activación máxima de la ventana sigue siendo la misma.

## 5.5 `GlobalAveragePooling2D` — por qué no `Flatten`

`GAP` promedia **cada mapa completo**: `(56, 56, 64)` → `(64,)`. Un número por
canal, que responde a "¿cuánto apareció este patrón en la imagen?".

La alternativa clásica es `Flatten` + `Dense`, y las cuentas explican por qué
no se usa:

```
Flatten:  56 · 56 · 64 = 200.704 valores
          conectarlos a una Dense de 64 -> 12.845.056 parámetros

GAP:      64 valores  ->  0 parámetros
```

Doce millones de parámetros contra cero. Con 1.400 imágenes de entrenamiento,
esa red memorizaría el dataset entero. Y hay un segundo beneficio: al promediar
sobre toda la imagen, el modelo **no memoriza dónde** estaba la lata dentro del
recorte.

## 5.6 `Dropout`

Apaga al azar el 20 % de las activaciones **solo durante el entrenamiento**.
Impide que la red dependa de unas pocas neuronas y la obliga a distribuir la
representación. En inferencia (`training=False`) no apaga nada y no aporta
parámetros.

Efecto secundario que hay que saber explicar: como el dropout **dificulta el
entrenamiento pero no la validación**, es normal que la loss de validation se
vea *mejor* que la de train en las primeras épocas. Eso **no** es un error.

## 5.7 `Dense` — la única diferencia entre A y B

```python
logits = tf.keras.layers.Dense(units, name="logits")(x)
```

- **Modelo A: `units = 1`** → forma `[N, 1]`. Ese número es un **logit**, no un
  porcentaje: puede ser −7,3 o +4,1. `sigmoid` lo convierte en probabilidad.
  **No se usa softmax sobre un solo valor**: siempre daría 1.
- **Modelo B: `units = 3`** → forma `[N, 3]`, en el orden fijo de `config.py`.
  `softmax` los convierte en tres probabilidades que suman 1.

**Sin activación final**, porque la loss se configura con `from_logits=True` y
la aplica ella misma de forma numéricamente estable (§7.3).

Con `base_filters=16` los dos modelos rondan los **23.600 parámetros**. La
diferencia entre ellos son las dos salidas extra de la Dense de sabor.

---

# 6. `metrics.py` — todas las fórmulas, con ejemplos numéricos

Esta es la sección más importante del documento. Todo está calculado con NumPy
a mano, sin scikit-learn, **a propósito**: si vas a defender estas métricas,
tienes que poder escribir las fórmulas.

Vamos a usar **un solo ejemplo** para todo, para que puedas seguir las cuentas:

```
10 ejemplos.  y_real  = [0, 0, 0, 0, 1, 1, 1, 1, 1, 1]     (4 negativos, 6 positivos)
              P(monster)= [.10, .20, .35, .60, .40, .55, .70, .80, .90, .95]
```

## 6.1 De logit a probabilidad

### `sigmoid` — un logit

```
P = 1 / (1 + e^-z)
```

Aplasta cualquier número real al intervalo (0, 1).

```
sigmoid(-5) = 0.0067        sigmoid(0) = 0.500        sigmoid(+5) = 0.993
```

**Por qué el código la escribe en dos ramas:** para `z` muy negativo, `e^-z`
desborda (`e^1000` = infinito). Se reescribe algebraicamente como
`e^z / (1 + e^z)`, que para `z` negativo usa `e^z` (número pequeño, seguro).
Mismo resultado, sin desbordamiento.

### `softmax` — varios logits

```
P_i = e^z_i / suma_j( e^z_j )
```

```
softmax([1, 5, 1]) = [0.0177, 0.9647, 0.0177]      suma = 1.0
```

**Por qué se resta el máximo antes de exponenciar:** dividir numerador y
denominador por `e^max` no cambia el resultado, pero evita que `e^z` desborde.
Es la misma idea que en sigmoid.

**La consecuencia conceptual del softmax:** obliga a repartir el 100 % entre
las clases que existen. Por eso **el Modelo B nunca puede decir "esto no es un
Monster"** — no tiene una salida para eso. Por eso existe el Modelo A.

## 6.2 La matriz de confusión

```python
matriz[real][predicho] += 1
```

Filas = clase real. Columnas = clase predicha. **La diagonal son los aciertos;
todo lo de afuera dice con qué se confunde cada clase.**

Con nuestro ejemplo y umbral 0,5, las predicciones son
`[0, 0, 0, 1, 0, 1, 1, 1, 1, 1]`:

```
                    pred no_monster   pred monster
real no_monster           3                1        <- TN=3, FP=1
real monster              1                5        <- FN=1, TP=5
```

Los cuatro nombres:

| | Qué significa | En este producto |
|---|---|---|
| **TP** | era positiva y dije positiva | encontré una Monster real |
| **TN** | era negativa y dije negativa | descarté bien un no-Monster |
| **FP** | era negativa y dije positiva | **falsa alarma**: una Coca-Cola entra al conteo y B le inventa un sabor |
| **FN** | era positiva y dije negativa | **se me escapó**: una Monster real no se cuenta, y B nunca la ve |

> **Antes de interpretar cualquier matriz, confirma el orden de filas y
> columnas.** Una matriz permutada se lee perfectamente y dice mentiras. Es el
> error más silencioso de todo el proyecto.

## 6.3 Precision, recall, F1 y F2

```
precision   = TP / (TP + FP)      de lo que dije "sí", cuánto acerté
recall      = TP / (TP + FN)      de los "sí" reales, cuántos encontré
accuracy    = (TP + TN) / total
specificity = TN / (TN + FP)      de los negativos reales, cuántos rechacé bien
```

Con nuestros números:

```
precision = 5 / (5 + 1) = 0.8333
recall    = 5 / (5 + 1) = 0.8333
accuracy  = (5 + 3) / 10 = 0.80
```

### F-beta

```
F_beta = (1 + b²) · P · R / (b² · P + R)
```

- **F1** (`b = 1`): media armónica. Precision y recall pesan igual. La media
  *armónica* y no la aritmética porque castiga los desequilibrios: con P=1,0 y
  R=0,0 la media aritmética daría 0,5 y F1 da 0.
- **F2** (`b = 2`): el recall pesa **cuatro veces** más que la precision.

En nuestro ejemplo P = R, así que F1 = F2 = 0,8333.

**Por qué este proyecto usa F2 para elegir el umbral:** perder una lata real
(falso negativo) impide que el Modelo B se ejecute, y ese error es
**irrecuperable**. Un falso positivo solo cuesta una llamada de más a B. Los
dos errores no valen lo mismo, así que la métrica que los pondera no puede
tratarlos igual. Esa es una decisión de producto incorporada al código.

## 6.4 El baseline de clase mayoritaria

```python
def baseline_mayoritaria(y_true):
    _, cuentas = np.unique(y_true, return_counts=True)
    return cuentas.max() / len(y_true)
```

Es la accuracy de **predecir siempre la clase más frecuente**. En nuestro
ejemplo: 6 positivos de 10 → **0,60**.

**Si tu modelo no le gana a ese número, no aprendió nada.** Por eso el reporte
lo incluye siempre.

### El ejemplo canónico de accuracy engañosa

95 imágenes `no_monster` y 5 `monster`. Un modelo que responde siempre
`no_monster`:

```
accuracy         = 95 / 100 = 95 %
recall de monster = 0 / 5   =  0 %
```

El 95 % se ve estupendo y **el producto nunca detecta una Monster**. Esta es la
razón de existir de todo lo que sigue.

## 6.5 PR-AUC, paso a paso

Una métrica de un solo umbral (como accuracy) mide una decisión. **PR-AUC mide
la calidad del modelo a lo largo de todos los umbrales posibles**, que es lo
que te interesa cuando todavía no elegiste el umbral.

El algoritmo: ordenar de mayor a menor probabilidad y bajar el umbral de a un
ejemplo. En cada paso se recalculan precision y recall, y se suma el área del
rectángulo `(recall_nuevo − recall_anterior) · precision_nueva`.

Con nuestro ejemplo (6 positivos en total):

| p | y | TP | FP | precision | recall | ΔR | área sumada |
|---|---|---:|---:|---:|---:|---:|---:|
| 0.95 | 1 | 1 | 0 | 1.0000 | 0.1667 | 0.1667 | 0.1667 |
| 0.90 | 1 | 2 | 0 | 1.0000 | 0.3333 | 0.1667 | 0.1667 |
| 0.80 | 1 | 3 | 0 | 1.0000 | 0.5000 | 0.1667 | 0.1667 |
| 0.70 | 1 | 4 | 0 | 1.0000 | 0.6667 | 0.1667 | 0.1667 |
| 0.60 | **0** | 4 | 1 | 0.8000 | 0.6667 | 0.0000 | 0.0000 |
| 0.55 | 1 | 5 | 1 | 0.8333 | 0.8333 | 0.1667 | 0.1389 |
| 0.40 | 1 | 6 | 1 | 0.8571 | 1.0000 | 0.1667 | 0.1429 |
| 0.35 | 0 | 6 | 2 | 0.7500 | 1.0000 | 0.0000 | 0.0000 |
| 0.20 | 0 | 6 | 3 | 0.6667 | 1.0000 | 0.0000 | 0.0000 |
| 0.10 | 0 | 6 | 4 | 0.6000 | 1.0000 | 0.0000 | 0.0000 |

**PR-AUC = 0,9484**

Fíjate en dos cosas: cuando aparece un **negativo** (la fila de 0,60), el
recall no sube, así que **ese paso no aporta área** — solo baja la precision de
los pasos siguientes. Y los negativos del final, una vez alcanzado recall 1,0,
no aportan nada.

### PR-AUC vs. ROC-AUC

- **ROC** compara TPR contra FPR. El FPR tiene `TN` en el denominador, así que
  **con muchísimos negativos fáciles el ROC-AUC se infla**: acertar los 10.000
  negativos obvios hace que la curva se vea preciosa.
- **PR** solo mira `TP`, `FP` y `FN`. **No usa `TN` en ninguna fórmula.** Por
  eso no se deja engañar por el desbalance y es la métrica correcta para la
  clase positiva del Modelo A.

> **Un AUC alto no garantiza una matriz operativa buena.** El AUC resume la
> capacidad de **ordenar** los casos; no dice que *tu* umbral actual tenga un
> equilibrio útil. Son dos preguntas distintas.

## 6.6 Macro-F1

```python
for clase in range(n_clases):
    real     = (y_true == clase)     # "esta clase contra el resto"
    predicho = (y_pred == clase)
    f1_por_clase.append(binary_scores(real, predicho)["f1"])
return np.mean(f1_por_clase)
```

Se convierte el problema multiclase en tres problemas binarios (*one-vs-rest*),
se calcula el F1 de cada uno y se **promedian con el mismo peso**.

**Por qué importa aquí:** si Original y Ultra White son abundantes y Mango Loco
es raro, la accuracy global puede verse excelente mientras Mango Loco tiene
recall 0. Macro-F1 lo delata de inmediato, porque un F1 de 0 arrastra el
promedio de tres.

**Macro vs. weighted:** el *weighted*-F1 pondera por cantidad de ejemplos, así
que una clase rara casi no influye — justo lo contrario de lo que necesitas.

### Ejemplo de matriz de sabores

```
                 pred mango  pred original  pred white
real mango             8            2            0
real original          1           18            1
real white             0            3            7
```

Para Mango Loco: `TP=8`, `FN=2` (los que se fueron a Original), `FP=1`.

```
precision = 8 / 9  = 0.889
recall    = 8 / 10 = 0.800
F1        ≈ 0.842
```

**La lectura que sirve no es el cálculo, es esto:**

> Dos Mango Loco se confunden con Original. Voy a abrir esas dos imágenes y
> buscar una causa común: ángulo, fondo, iluminación cálida, reflejo o
> parecido visual real. Son latas del mismo formato y la misma marca; se
> distinguen sobre todo por color y por un bloque de texto pequeño, así que con
> baja resolución o desenfoque la señal cromática se degrada y el modelo cae en
> la clase más frecuente del entrenamiento.

Eso es explicar una confusión. "El modelo se equivocó" no lo es.

## 6.7 `choose_threshold` — elegir el umbral

```python
candidatos = np.unique(np.concatenate(([0.0, 0.5, 1.0], p)))
for umbral in candidatos:
    s = binary_scores(y_true, (p >= umbral).astype(int))
    score = fbeta(s["precision"], s["recall"], beta)
```

Se prueban **todas las probabilidades observadas** como umbral (más 0, 0,5 y 1),
se calcula F2 en cada una y se elige la mejor. Ante empate, se prefiere el
umbral más cercano a 0,5.

Con nuestro ejemplo, el ganador es **0,40**:

```
predicciones (p >= 0.40) = [0, 0, 0, 1, 1, 1, 1, 1, 1, 1]
TP=6, FP=1, FN=0, TN=3
precision = 6/7 = 0.8571      recall = 6/6 = 1.0
F2 = 5 · 0.8571 · 1.0 / (4 · 0.8571 + 1.0) = 0.9677
```

Bajar el umbral de 0,5 a 0,4 **recuperó el positivo que se escapaba** (el de
p = 0,40) a costa de nada. F2 sube de 0,8333 a 0,9677.

### La regla de oro del umbral

> **Se elige en VALIDATION. Nunca en test.** Elegir el umbral mirando test es
> ajustar una decisión al examen final, y la métrica deja de ser imparcial.

### Cómo el umbral afecta al Modelo B

| Umbral | Efecto |
|---|---|
| **Bajo** (0,3) | ↑ recall · ↑ falsos positivos · **↑ llamadas a B** · ↓ precision |
| **Alto** (0,8) | ↑ precision · ↓ recall · ↓ llamadas a B · más Monster perdidas |

Traducido a costo: un umbral bajo hace que más no-Monster lleguen a B, y B
—que no tiene clase "otro"— **les asigna obedientemente un sabor**. Resultado:
avisos falsos, reportes contaminados y cómputo desperdiciado. Un umbral alto
pierde latas reales y subestima el quiebre de stock.

### Ejercicio numérico que te pueden pedir

> El Modelo A procesa 1.000 frames. Acepta 300, pero solo 120 contienen
> Monster. De las 700 rechazadas, 10 sí contenían Monster.

```
TP = 120    FP = 180    FN = 10    TN = 690

precision = 120 / 300 = 0.400
recall    = 120 / 130 = 0.923
```

**Interpretación:** conserva un recall alto, pero **llama al Modelo B 180 veces
de forma innecesaria**. Eso es latencia, batería y 180 oportunidades de generar
un aviso falso.


---

# 7. `train.py` — el ciclo de entrenamiento

## 7.0 La teoría, antes del código

Un modelo aprende repitiendo este ciclo:

```
entrada
 -> FORWARD        pasar la imagen por la red hasta producir logits
 -> LOSS           un número que mide cuán mal estuvo esa salida
 -> GRADIENTES     la derivada de la loss respecto a CADA peso
 -> OPTIMIZER      mueve cada peso en la dirección que baja la loss
 -> repetir
```

**Vocabulario que te van a preguntar:**

| Término | Qué es |
|---|---|
| **Tensor** | Arreglo n-dimensional con `shape` y `dtype`. El **rango** es cuántas dimensiones tiene |
| **Peso / sesgo** | `y = w·x + b`. El peso multiplica, el sesgo desplaza. Son las variables entrenables |
| **Forward** | Pasar la entrada por la red hasta la salida |
| **Loss** | Cuán mal estuvo la salida frente a la etiqueta |
| **Gradiente** | Derivada de la loss respecto a un peso: en qué dirección moverlo |
| **Optimizer** | La regla que aplica el gradiente. Adam adapta el paso por parámetro |
| **Learning rate** | El tamaño del paso. Muy grande: no converge. Muy chico: tarda una eternidad |
| **Batch** | Cuántos ejemplos se procesan antes de **una** actualización de pesos |
| **Época** | Una pasada completa por todo el set de entrenamiento |

Con 1.468 imágenes de train y `batch = 32`: `1468 / 32 ≈ 46` actualizaciones
por época.

### `GradientTape`

TensorFlow calcula los gradientes con **diferenciación automática**.
`GradientTape` **registra las operaciones ejecutadas dentro de su contexto** que
conectan las variables entrenables con la pérdida. Con esa "cinta" grabada,
recorre hacia atrás aplicando la regla de la cadena y produce los gradientes.
Lo que ocurra **fuera** del contexto no queda grabado y no tiene gradiente.

```python
with tf.GradientTape() as tape:
    y_pred = modelo(x, training=True)
    loss = loss_fn(y_true, y_pred)
grads = tape.gradient(loss, modelo.trainable_variables)
optimizer.apply_gradients(zip(grads, modelo.trainable_variables))
```

`model.fit()` hace exactamente esto por dentro. Vale la pena saberlo aunque el
código use `fit`.

## 7.1 Fijar la semilla

```python
random.seed(SEED); np.random.seed(SEED); tf.keras.utils.set_random_seed(SEED)
```

Tres librerías, tres generadores. Si solo fijas uno, el barajado o la
inicialización siguen siendo aleatorios.

## 7.2 `cargar` — de carpetas a tensores

```python
tf.keras.utils.image_dataset_from_directory(
    DATA_DIR / task / split,
    class_names=info["classes"],          # el ORDEN lo manda config.py
    label_mode="binary" if info["units"] == 1 else "int",
    image_size=IMAGE_SIZE, batch_size=BATCH_SIZE,
    shuffle=barajar, seed=SEED,
).prefetch(tf.data.AUTOTUNE)
```

Decisiones que importan:

- **`class_names` explícito.** Sin él, Keras ordena las carpetas
  alfabéticamente: `monster` quedaría antes que `no_monster` y la clase
  positiva se invertiría en silencio.
- **`label_mode`**:
  - `"binary"` → etiqueta `0.0` / `1.0`, forma `(batch, 1)` → **Modelo A**
  - `"int"` → etiqueta `0` / `1` / `2`, forma `(batch,)` → **Modelo B**
- **`shuffle=True` solo en train.** Validation y test se cargan en orden fijo,
  porque después hay que emparejar predicciones con etiquetas.
- **`prefetch(AUTOTUNE)`** prepara el lote siguiente mientras la GPU/CPU
  procesa el actual. Solo es velocidad, no cambia el resultado.

## 7.3 `from_logits=True` — el contrato de dos partes

```python
loss = tf.keras.losses.BinaryCrossentropy(from_logits=True)          # Modelo A
loss = tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True)  # Modelo B
```

**Qué significa.** La loss recibe **logits crudos** y aplica ella misma la
sigmoid o el softmax, usando una formulación numéricamente estable (el truco
*log-sum-exp*). Calcular `log(softmax(x))` en dos pasos separados desborda con
exponenciales grandes y produce `log(0) = -infinito` con las pequeñas.

**Por qué es un contrato de DOS partes.** El modelo **no lleva activación
final**. Si algún día le agregas un softmax a la última capa, tienes que
cambiar la loss a `from_logits=False`. Tener las dos cosas aplica la
transformación dos veces, aplasta los gradientes y el modelo no aprende.

**"Sparse"** significa que las etiquetas son enteros (`0, 1, 2`) en vez de
vectores one-hot (`[0,1,0]`). Misma matemática, menos memoria.

## 7.4 `pesos_de_clase` — compensar el desbalance

```python
peso_clase = total / (n_clases · ejemplos_de_esa_clase)
```

Con 1.012 `no_monster` y 456 `monster` (total 1.468):

```
peso(no_monster) = 1468 / (2 · 1012) = 0.725
peso(monster)    = 1468 / (2 ·  456) = 1.610
```

Cada error sobre un `monster` pesa el doble en la pérdida. **No duplica fotos
ni borra negativos**: solo cambia cuánto cuesta equivocarse.

Solo se aplica al Modelo A, que es el desbalanceado. `flavor` devuelve `None`.

### Cuándo class weights y cuándo más datos

| Usa **class weights** cuando… | Recolecta **más datos** cuando… |
|---|---|
| La frecuencia es desigual **pero los datos son representativos** | Falta **variedad**: pocos fondos, ángulos, cámaras, luces |
| Solo necesitas que el optimizer preste atención a la clase rara | Faltan productos distintos o ejemplos reales del dominio |

Los class weights **no inventan información**. Si tienes 12 fotos de Mango,
todas de la misma lata sobre la misma mesa, ningún peso te salva.

## 7.5 Callbacks

```python
tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=..., 
                                 restore_best_weights=True)
tf.keras.callbacks.ModelCheckpoint(destino/"model.keras", save_best_only=True)
```

- **`EarlyStopping`** detiene cuando `val_loss` no mejora durante `patience`
  épocas seguidas, y **devuelve los mejores pesos**, no los últimos. Sin él,
  seguirías entrenando hacia el sobreajuste.
- **`ModelCheckpoint(save_best_only=True)`** guarda en disco solo el mejor
  checkpoint. El modelo que queda en `model.keras` **no es necesariamente el de
  la última época**.

`--epochs` es un **máximo**, no una promesa. Que termine antes es normal y
esperado; que llegue al máximo significa que todavía estaba mejorando.

## 7.6 `recolectar` — de vuelta a NumPy

```python
for lote_x, lote_y in dataset:
    logits.append(modelo(lote_x, training=False).numpy())
    etiquetas.append(lote_y.numpy())
```

`training=False` es imprescindible: apaga el dropout. Si lo dejaras en `True`,
la misma imagen daría un resultado distinto cada vez.

Con las etiquetas y los logits en NumPy, `metrics.py` hace el resto.

## 7.7 Umbral y metadata

Después de recargar el mejor checkpoint, para el Modelo A:

```python
probabilidades = sigmoid(logits)
umbral, f2 = choose_threshold(y, probabilidades, beta=2.0)
```

**Sobre datos de validation.** El umbral es una decisión de diseño, igual que
la arquitectura o el learning rate, y las decisiones se toman en validation.

Y finalmente se escribe `metadata.json`, que es **el contrato que el consumidor
necesita** para usar el modelo sin conocer su interior:

| Campo | Para qué |
|---|---|
| `shape`, `layout`, `dtype` | Qué tensor construir |
| `color`, `range`, `normalizacion` | RGB o BGR, 0..255 o 0..1, quién divide |
| `classes` y su **orden** | Qué significa cada índice del logit |
| `output.kind` | **logits** o probabilidades: si aplicar sigmoid/softmax o no |
| `output.threshold` | El corte de A |
| `training.uso_test` | La prueba de que test no participó |
| `versions` | Con qué se produjo |

Un `.keras` por sí solo no dice nada de esto. **Por eso la metadata viaja
siempre con el modelo.**

---

# 8. `pipeline.py` — la regla A → B

Este archivo es **el producto**, no el entrenamiento.

## 8.1 `preparar`

```python
redimensionada = cv2.resize(imagen, (224, 224), interpolation=cv2.INTER_LINEAR)
return redimensionada.astype(np.float32)[None, ...]
```

`[None, ...]` agrega la dimensión de batch: `(224,224,3)` → `(1,224,224,3)`.

**No divide por 255.** Ya sabes por qué: el `Rescaling` vive dentro del modelo.

## 8.2 Cargar una sola vez y validar el contrato

```python
if meta_a["input"] != meta_b["input"]:
    raise ValueError("Los dos modelos declaran contratos de entrada distintos.")
if meta_a["classes"] != ["no_monster", "monster"]:
    raise ValueError("El orden de clases de presencia no es el esperado.")
```

Dos ideas:

1. **Los modelos se cargan una vez**, en el constructor. Cargar un modelo
   construye el grafo y reserva memoria; hacerlo por frame destruiría la
   latencia.
2. **La metadata incompatible falla ruidosamente al arrancar.** Si A fue
   entrenado con normalización `[0,1]` y B con `[-1,1]`, sin esta validación el
   sistema funcionaría y entregaría basura. Un error al arrancar es
   infinitamente mejor que predicciones silenciosamente malas.

Además, el umbral **se lee de la metadata**, no está escrito en el código. Si
reentrenas y cambia, el pipeline lo toma solo.

## 8.3 `predecir` — cuatro líneas de lógica

```python
p_monster = float(sigmoid(logit)[0])

if p_monster < self.umbral:
    return {... "modelo_b_ejecutado": False}      # <- B se ahorra

self.llamadas_a_b += 1
probabilidades = softmax(self.modelo_b(lote).numpy())[0]
```

El contador `llamadas_a_b` no es decorativo: es lo que permite **demostrar** la
regla (§12).

También se valida la forma de las salidas:

```python
if logit.size != 1:  raise ValueError("El Modelo A debe devolver un logit.")
if logits.shape != (1, len(self.clases_sabor)):  raise ValueError(...)
```

Preferimos fallar antes que interpretar una salida incompatible.

## 8.4 Dos probabilidades, no una

```
P(monster)                  lo que dice A
P(sabor | A aceptó monster) lo que dice B, condicionado
```

La confianza final **no es un único softmax de cinco clases**. Son dos
afirmaciones encadenadas, y hay que reportarlas por separado. Mezclarlas es el
error conceptual más frecuente en este tipo de sistemas.

---

# 9. `predict.py` — OpenCV, BGR/RGB y ROI

## 9.1 El bug que no lanza error

```python
recorte_rgb = cv2.cvtColor(recorte_bgr, cv2.COLOR_BGR2RGB)
```

**OpenCV lee imágenes y frames en BGR.** Los modelos esperan RGB. Omitir esa
línea intercambia el canal rojo con el azul: una lata verde de Mango se vuelve
otra cosa. **No hay excepción, no hay warning.** Solo predice mal.

Es el ejemplo perfecto de por qué existe el contrato: `metadata.json` dice
`"color": "RGB"`, y el consumidor es responsable de cumplirlo.

En la web el problema cambia de forma pero es el mismo: un `<canvas>` entrega
**RGBA** y hay que descartar el canal alfa.

## 9.2 ROI

```python
def recortar(frame, roi):     # roi = (x, y, ancho, alto)
    if x + ancho > ancho_frame or y + alto > alto_frame:
        raise ValueError(...)
    return frame[y:y+alto, x:x+ancho]
```

Sin `--roi`, la ROI es el frame completo. **Que la ROI sea el frame entero no
cambia la naturaleza del sistema**: sigue siendo clasificación, porque nadie
propuso ese recorte a partir del contenido.

## 9.3 La anotación no entra al modelo

```python
copia = frame.copy()
cv2.rectangle(copia, ...); cv2.putText(copia, ...)
```

El rectángulo y el texto se dibujan sobre una **copia**, después de inferir.
Si dibujaras sobre el frame original antes, el modelo terminaría viendo su
propia interfaz.

## 9.4 Liberar la cámara

```python
finally:
    captura.release()
    cv2.destroyAllWindows()
```

En un `finally`, para que se ejecute aunque haya una excepción. Si no, el
dispositivo queda tomado por el proceso y la próxima ejecución falla.

## 9.5 Modo headless

```powershell
python predict.py --video clip.mp4 --no-gui --max-frames 100
```

`--no-gui` evita `cv2.imshow`, que requiere un servidor gráfico. **Un servidor
remoto (EC2) es headless: no tiene pantalla ni cámara.** Ahí se prueba
descarga, preparación, entrenamiento, evaluación, recarga e inferencia sobre
imagen y video. **La cámara se prueba siempre en local.**

---

# 10. `evaluate.py` — el test protegido

## 10.1 La barrera

```python
if not args.confirm_test:
    raise SystemExit("Test es un recurso de un solo uso. Agrega --confirm-test.")
if salida.exists():
    raise SystemExit("Ya existe. Test ya fue abierto; no lo repitas.")
```

Es una **barrera operacional**, no un sistema criptográfico: borrar el archivo
permitiría reabrir test. La disciplina sigue siendo responsabilidad tuya. Pero
obliga a que abrir test sea un **acto deliberado**, no un accidente.

### La regla de oro

> Si miras test, cambias algo y vuelves a medir test, **ese conjunto se
> convirtió en validation** y la métrica final dejó de ser imparcial.

Los tres splits, resumidos:

| Split | Para qué | Cuántas veces se mira |
|---|---|---|
| **train** | Calcular loss, gradientes y actualizar pesos | siempre |
| **validation** | Decidir arquitectura, LR, épocas, class weights y **umbral** | todas las que quieras |
| **test** | Estimar la generalización de la versión elegida | **una** |

## 10.2 El umbral se aplica, no se recalcula

```python
umbral = float(meta["output"]["threshold"])     # viene de validation
r = binary_scores(y, (p >= umbral).astype(int))
```

Recalcular el umbral sobre test sería optimizar contra el examen final.

## 10.3 La identidad del experimento

```python
"identidad": {
    "manifest_procesado": sha256(DATA_DIR / "manifest.csv"),
    "modelo_presence":    sha256(.../"model.keras"),
    "modelo_flavor":      sha256(.../"model.keras"),
}
```

Un **SHA-256** es la huella exacta de los bytes de un archivo: cambia un bit y
el hash es otro. Con estos tres puedes demostrar **qué datos y qué pesos**
produjeron estas cifras.

> **Lo que un hash NO prueba: reproducibilidad.** El hash dice "esto fue lo que
> usé", no "puedes volver a generarlo". La reproducibilidad la da tener el
> código commiteado. Es una distinción que vale la pena tener clara.

## 10.4 La evaluación del pipeline: propagación de errores

Evaluar A y B por separado no basta. `evaluar_pipeline()` recorre las imágenes
de test de los tres sabores y mide el sistema **completo**:

```
aceptacion_de_A                  cuántas dejó pasar A
accuracy_punta_a_punta           cuántas terminaron con el sabor correcto
accuracy_sabor_entre_aceptadas   de las que A aceptó, cuántas acertó B
llamadas_al_modelo_B             el costo de cómputo
```

**Por qué importa:** el desempeño del producto es la **composición**, no la
métrica de B.

```
Si A tiene recall 0.90 y B accuracy 0.92:
0.90 × 0.92 = 0.83 de sabor correcto sobre latas reales
```

Tres modelos razonables forman un producto mediocre:
`0.90 × 0.80 × 0.85 = 0.612`. Eso es lo que le importa al negocio.

---

# 11. `export_onnx.py` — portabilidad y equivalencia

## 11.1 Qué es ONNX

Un **formato abierto** que representa un modelo como un **grafo computacional**.
Permite entrenar en un framework y ejecutar la inferencia en otro runtime.

```
Keras/TensorFlow -> .keras -> conversión -> .onnx -> ONNX Runtime (Python o Web)
```

Su anatomía:

| Componente | Qué contiene |
|---|---|
| **Grafo** | El flujo: entradas, salidas y el orden de las operaciones |
| **Nodos** | Las operaciones: Conv, Relu, MaxPool, Gemm, Sigmoid… |
| **Initializers** | Los tensores constantes: **los pesos y sesgos ya aprendidos** |

### `.keras` vs `.onnx`

| `.keras` | `.onnx` |
|---|---|
| **Artefacto canónico** de entrenamiento | **Conversión portable** para inferencia |
| Arquitectura + pesos + estado para seguir entrenando | Grafo de inferencia, sin optimizador |
| Es **la referencia**: si difieren, el `.onnx` está mal | Debe compararse numéricamente antes de desplegarse |

### Lo que ONNX **no** es

- un framework de entrenamiento
- una garantía de compatibilidad universal
- una garantía de equivalencia numérica
- **cifrado ni protección de propiedad intelectual**

> Quien recibe un `.onnx` puede abrir el grafo (con Netron, por ejemplo) y
> extraer los pesos con dos líneas de Python. Si te preguntan por proteger el
> modelo, la respuesta correcta es **arquitectura híbrida**: dejar la parte
> sensible en el servidor.

## 11.2 Opset

```python
OPSET = 18
```

El **opset** es la versión del conjunto de operadores: define qué significa
exactamente cada operación y qué atributos acepta.

> **Un opset más alto no es automáticamente mejor.** El conversor puede no
> saber emitir esos operadores y el runtime destino puede no implementarlos. Se
> elige el **opset común más bajo que esté probado en toda la cadena**.

## 11.3 Los tres niveles de éxito

```
Nivel 1: el archivo .onnx se creó              <- no significa nada
Nivel 2: onnx.checker.check_model() pasa       <- estructura y operadores
Nivel 3: Keras y ONNX dan los mismos números   <- SOLO ESTE habilita desplegar
```

**`onnx.checker` no demuestra equivalencia numérica.** Valida que el archivo
esté bien formado, que los operadores existan en ese opset y que los shapes
sean consistentes. **No compara ninguna salida contra Keras.** Un modelo con los
canales invertidos pasa el checker sin problema.

## 11.4 La verificación real

```python
logits_keras = modelo_keras(lote, training=False).numpy()
logits_onnx  = sesion.run([nombre_salida], {nombre_entrada: lote})[0]
error_max = np.max(np.abs(logits_keras - logits_onnx))
```

El **mismo lote** por los dos caminos. Y dos criterios, no uno:

```python
acuerdo = np.mean(dec_k == dec_o)                     # ¿misma DECISIÓN?
equivalente = error_max <= ATOL and acuerdo == 1.0
```

**Por qué también se compara la decisión.** Si `p = 0.499` en Keras y `0.501`
en ONNX, la diferencia numérica es despreciable pero **la decisión se
invierte**. Un error absoluto pequeño no garantiza la misma respuesta cerca del
umbral.

**Por qué hay tolerancia y no igualdad exacta.** Distinto orden de operaciones
en punto flotante y distintas librerías de álgebra producen diferencias
mínimas. Del orden de `1e-5` es normal; `1e-1` es un bug.

Y una regla del código que vale la pena decir en voz alta: **si no hay
equivalencia, lanza error y no se sincroniza nada.** No se afloja la tolerancia
para hacer pasar el modelo.

## 11.5 Los errores típicos de conversión

- `NHWC` frente a `NCHW`
- `RGB` frente a `BGR` o `RGBA`
- rango `0..255` frente a `0..1`
- normalización duplicada o ausente
- **logits tratados como probabilidades**
- orden de clases distinto
- opset no soportado por el runtime destino

**Cómo cazar una confusión NHWC/NCHW:** inspeccionar shapes y metadata, y sobre
todo usar una **imagen de colores conocidos** (por ejemplo 2×2 con píxeles
rojo/verde/azul/blanco). Sabes exactamente qué valores deben aparecer en cada
posición del tensor; si el orden está mal, salta a la vista. Una transposición
ausente produce un tensor con el **mismo número de elementos** pero en un orden
falso, así que el runtime lo acepta sin quejarse.

---

# 12. `test_pipeline.py` — por qué un mock demuestra algo

```python
class ModeloFalso:
    def __init__(self, logits):
        self.logits = np.array(logits, dtype=np.float32)
        self.llamadas = 0
    def __call__(self, lote, training=False):
        self.llamadas += 1
        return self
    def numpy(self):
        return self.logits
```

Un **doble** (o *mock*) sustituye al modelo real por algo que devuelve siempre
lo mismo y **cuenta cuántas veces lo llamaron**. No necesita datos, ni pesos, ni
entrenamiento: corre en un segundo.

**Por qué esto es más fuerte que mirar el resultado.** Que el pipeline devuelva
`"no_monster"` no prueba que el Modelo B se haya saltado — podría haberlo
ejecutado y descartado la respuesta. La única prueba real es:

```python
assert b.llamadas == 0
```

Las cuatro pruebas y qué demuestra cada una:

| Prueba | Qué demuestra |
|---|---|
| `test_preprocesamiento_conserva_el_contrato` | La salida es `(1,224,224,3)`, `float32`, y **sigue en rango 0..255** |
| `test_B_no_se_ejecuta_cuando_A_rechaza` | `b.llamadas == 0`. La cascada funciona |
| `test_B_se_ejecuta_una_vez_cuando_A_acepta` | `b.llamadas == 1` y el softmax suma 1 |
| `test_el_umbral_manda_no_el_0_punto_5` | Con la **misma** `p = 0.6`: umbral 0,5 acepta, umbral 0,7 rechaza |

La cuarta es la más elegante para una defensa: demuestra que la decisión **no
vive en el modelo**, vive en el umbral.


---

# 13. Cómo leer tus propios resultados

## 13.1 Las curvas de `history.json`

No busques "el número más alto". Lee **relaciones**.

| Evidencia | Diagnóstico probable | Primera revisión |
|---|---|---|
| Train loss baja y validation loss también | Aprendizaje saludable | Continuar y vigilar estabilidad |
| Train loss baja, validation loss empieza a **subir** | **Sobreajuste** | Duplicados y leakage primero; luego variedad, augmentation, regularización, early stopping |
| Ambas altas y casi **planas** | **Subajuste**: LR, etiquetas, preprocesamiento o capacidad | Auditar datos y probar un baseline simple |
| Accuracy cerca del **azar** en ambas | **Pipeline roto** o señal inexistente | Etiquetas, orden de clases, normalización, loss |
| Curvas muy **ruidosas** | Validation pequeña, batch pequeño o LR alto | Repetir con split fijo y revisar LR |
| Accuracy alta pero **recall de una clase en cero** | Desbalance o umbral mal puesto | Matriz, F1 por clase, class weights |
| Validation algo **mejor** que train | **Puede ser normal**: dropout y augmentation dificultan train | Comparar modos `training=True/False` antes de concluir |
| Accuracy estable pero la **loss empeora** | El modelo se vuelve más **confiado en sus errores** | Accuracy cuenta aciertos; la loss también mide confianza |

### Dos precisiones que conviene tener claras

**"Validation por encima de train es un problema gigante" — no necesariamente.**
Con dropout activo y augmentations difíciles en train, mientras validation corre
en modo evaluación, es un patrón esperable. Es una señal a investigar, no un
diagnóstico.

**Congelar capas no reduce memoria.** Marcar capas como `trainable = False`
evita actualizar sus pesos, pero los parámetros **siguen existiendo y se siguen
usando en inferencia**. Congelar es una técnica de *entrenamiento*. Para reducir
tamaño de verdad hacen falta una arquitectura menor, poda o cuantización.

## 13.2 El primer diagnóstico cuando algo no aprende

**Overfit intencional de un batch pequeño.** Toma 8 imágenes, desactiva
augmentation y regularización, entrena muchas épocas.

- Si llega a ~100 %: la tubería (etiquetas, preprocesamiento, loss, salida)
  está bien conectada y el problema es de datos o capacidad.
- Si **no** llega: hay un bug. Es un test de la **tubería**, no del modelo.

## 13.3 El orden correcto de investigación

Cuando algo falla, **no subas épocas por reflejo**:

1. reproduce el error
2. ubica en qué clase y en qué etapa ocurre
3. inspecciona imágenes y etiquetas
4. compara el preprocesamiento de train contra el de la app
5. decide si falta variedad o si falta capacidad
6. mide el cambio **en validation**
7. mantén test cerrado

## 13.4 Domain shift

Tu dataset **define el mundo que conoce el modelo**. Si train solo tiene fotos
limpias y frontales, el modelo no aprendió: luz baja, desenfoque de movimiento,
reflejos, inclinación, oclusión parcial, cámaras distintas, fondos reales.

**El domain shift** es que la distribución real difiera de la de entrenamiento.
La prueba que lo revela en dos minutos: **sacar una foto con tu propio teléfono
y pasarla por `predict.py`**. Modelos que reportan 95–98 % se caen con esa
única prueba. Hazla tú antes de que te la hagan.

Y el recordatorio operativo: en producción no hay un usuario subiendo imagen
por imagen; hay **una cámara de video**. En visión computacional las
condiciones de luz mandan.

---

# 14. Las preguntas que te van a hacer

## 14.1 Métricas

**¿Por qué la accuracy puede engañar?**
Porque una clase mayoritaria puede dominar el total. Con 95 negativos y 5
positivos, responder siempre "negativo" da 95 % de accuracy y recall 0 de la
clase que importa. Por eso el reporte incluye siempre el **baseline de clase
mayoritaria**: si el modelo no le gana, no aprendió.

**¿Diferencia entre precision y recall?**
Precision = `TP/(TP+FP)`: de lo que afirmé, cuánto acerté. Recall =
`TP/(TP+FN)`: de lo que había, cuánto encontré. Precision castiga las falsas
alarmas; recall castiga lo que se escapa.

**¿Por qué PR-AUC además de accuracy en el Modelo A?**
Porque con muchos negativos la accuracy puede ser alta ignorando la clase
positiva. PR-AUC estudia el compromiso precision-recall **de la clase positiva
a lo largo de todos los umbrales**, y no usa `TN` en ninguna fórmula, así que
el desbalance no la infla.

**¿Por qué macro-F1 y no accuracy en el Modelo B?**
Porque promedia el F1 de las tres clases dándoles **el mismo peso**. Evita que
Original y Ultra White oculten que Mango Loco tiene recall cero. El
*weighted*-F1 haría justo lo contrario.

**¿Por qué F2 para elegir el umbral?**
Porque un falso negativo de A impide que B se ejecute y ese error es
irrecuperable, mientras que un falso positivo solo cuesta una llamada de más.
F2 pesa el recall cuatro veces más que la precision. Es una decisión de
producto, y se toma en validation.

**¿Cómo afecta el umbral de A a las llamadas y errores de B?**
Umbral bajo: más recall, más falsos positivos, **más llamadas a B** — y B, que
no tiene clase "otro", les inventa un sabor. Umbral alto: lo contrario, y se
pierden latas reales.

**ROC-AUC alta pero matriz operativa mala. ¿Qué pasa?**
El AUC resume la capacidad de **ordenar** casos a través de muchos umbrales; no
garantiza que *el* umbral actual tenga un equilibrio útil. Se elige el umbral en
validation según el costo de FP y FN, y recién después se reporta la matriz.

**Accuracy estable pero la loss sube. ¿Cómo se explica?**
La cantidad de aciertos se mantiene mientras el modelo se vuelve **más confiado
en sus errores**. Accuracy cuenta correcto/incorrecto; la loss también refleja
la confianza.

## 14.2 Teoría

**¿Por qué NHWC?**
`(batch, alto, ancho, canales)` es el layout `channels_last`, el default de
Keras, históricamente favorable a CPU. ONNX y PyTorch usan NCHW. Cambiar uno
por otro no cambia la cantidad de valores, pero sí su orden y su significado.

**¿Qué registra `GradientTape`?**
Las operaciones ejecutadas **dentro de su contexto** que conectan las variables
entrenables con la pérdida, necesarias para la diferenciación automática.

**¿Por qué una loss con `from_logits=True` no necesita softmax en el modelo?**
Porque la pérdida aplica internamente la transformación de forma numéricamente
estable. Si el modelo agregara softmax, el contrato debe cambiar a
`from_logits=False`.

**¿Por qué el mismo producto no debe aparecer en train y test?**
Porque el modelo podría reconocer la sesión, el fondo o esa lata específica, y
el test dejaría de representar un caso realmente nuevo.

**¿Por qué SMOTE antes del split contamina test?**
Porque crea puntos sintéticos interpolando entre vecinos **antes** de aislar
test, así que test deja de ser independiente. Cualquier resampling va solo a
train, después del split.

**¿Cuándo class weights y cuándo más datos?**
Class weights cuando hay frecuencia desigual **pero los datos son
representativos**; más datos cuando falta variedad, productos, fondos o
ejemplos reales.

**¿Por qué una ROI no equivale a detección de objetos?**
Porque la ROI fue seleccionada por una regla o una persona. Un detector aprende
a **proponer coordenadas y clases** automáticamente.

**¿Qué es GAP y por qué no `Flatten`?**
Global Average Pooling resume cada canal en un valor: `(56,56,64) → (64,)`.
`Flatten` + `Dense(64)` costaría 12,8 millones de parámetros; GAP cuesta cero.
Con 1.400 imágenes, la primera memorizaría el dataset.

**¿Por qué el Modelo B no puede decir "no es Monster"?**
Porque `softmax` reparte el 100 % entre las clases que existen y no hay una
clase "otro". Por eso existe el Modelo A.

**¿Qué es domain shift?**
Que la distribución real difiera de la de entrenamiento. Se detecta probando
con una foto real del teléfono.

## 14.3 Implementación

**¿Por qué el código vive en scripts?**
Porque debe existir **una versión clonable, revisable y reproducible**. Un
notebook dentro de una máquina remota convierte a esa máquina en la única copia
del proyecto.

**¿Qué diferencia hay entre descargar, preparar y entrenar?**
Descargar obtiene los originales; preparar valida, agrupa, divide y convierte;
entrenar ajusta pesos usando únicamente datos ya preparados.

**¿Cómo demuestras que B no corre cuando A rechaza?**
Con un doble que cuenta llamadas: `assert b.llamadas == 0`. Mirar el resultado
`"no_monster"` no lo demuestra.

**¿Qué metadatos necesita el consumidor?**
Shape y layout, dtype, orden de color, rango y normalización, clases **y su
orden**, tipo de salida (logits o probabilidades), umbral de A, nombres de
entrada/salida, y versión + hash.

**¿Qué diferencia hay entre `.keras` y `.onnx`?**
`.keras` es el artefacto canónico de entrenamiento; `.onnx` es una conversión
portable para inferencia que debe compararse numéricamente contra el original.

**¿Por qué `onnx.checker` no basta?**
Porque valida estructura y operadores, no compara las salidas contra Keras.

**¿Por qué un opset más alto no es mejor?**
Porque el conversor y el runtime destino pueden no soportar igual sus
operadores. Se elige el opset común probado, no el número máximo.

**¿Qué archivos nunca deberían entrar a Git?**
Credenciales, el dataset, cachés, entornos virtuales, `node_modules`, builds,
artefactos binarios grandes sin gestionar y evidencia con datos sensibles.

**¿Qué debe probarse en un servidor remoto si allí no hay cámara?**
Descarga, preparación, entrenamiento, evaluación headless, recarga del modelo,
inferencia con imagen y video, hashes y empaquetado. **La cámara se prueba
local.**

**¿Qué resultado comercial produce el pipeline?**
Para una ROI elegida: un rechazo `no_monster`, o la presencia de Monster con su
sabor, acompañado de confianza, latencia, versión y limitaciones declaradas.

**¿Qué acción tomarías si Mango Loco tiene recall cero?**
Inspeccionar matriz y errores concretos, verificar etiquetas, contar cantidad y
**variedad** de ejemplos, buscar leakage por grupo. Si los datos son
representativos, probar class weights; si falta variedad, recolectar más.
Medir macro-F1 y recall de Mango **en validation**, con test cerrado.

## 14.4 El protocolo para un caso oral de dos minutos

No recites definiciones. Cinco tramos, siempre en este orden:

| Tramo | Qué dices |
|---|---|
| **0–20 s · Problema** | Qué tarea es, qué clase importa y **cuánto cuesta el error** |
| **20–50 s · Evidencia** | Curva, matriz, métrica pertinente y **comparación con el baseline** |
| **50–80 s · Diagnóstico** | Separa las cuatro capas: **dato · umbral · modelo · despliegue** |
| **80–110 s · Acción** | Una intervención **medible**, en validation, sin mirar test |
| **110–120 s · Criterio** | Cómo sabrás si mejoró **y qué limitación queda** |

Las cuatro capas del diagnóstico son tu red de seguridad ante cualquier caso:

1. **Dato** — ¿pocas imágenes, poca variedad, etiquetas malas, leakage, dominio distinto?
2. **Umbral** — ¿el modelo distingue bien pero estamos decidiendo mal?
3. **Modelo** — ¿capacidad insuficiente, sobreajuste, arquitectura inadecuada?
4. **Despliegue** — ¿BGR/RGB, HWC/CHW, normalización distinta, opset, latencia?

### Ejemplo completo

> "El Modelo A tiene recall alto pero precision baja. No concluiría que está
> listo, porque muchas no-Monster llegan al Modelo B, que no tiene clase 'otro'
> y les asigna un sabor: eso contamina el reporte y gasta cómputo. La evidencia
> es la matriz: los falsos positivos superan a los verdaderos, y la accuracy no
> lo muestra porque los negativos dominan. Antes de tocar el modelo revisaría
> los negativos difíciles buscando un patrón común, y calibraría el umbral en
> validation, manteniendo test cerrado. Aprobaría la acción si la precision
> sube sin bajar del recall mínimo comercial y si el pipeline reduce las
> llamadas innecesarias a B. Queda como limitación que mi test es pequeño y que
> no probé con cámaras distintas."

---

# 15. Glosario

**Artefacto** — archivo persistente producido por el flujo: `.keras`, `.onnx`,
metadata o reporte.

**Backpressure** — no producir inferencias más rápido de lo que se pueden
procesar.

**Batch** — subconjunto de ejemplos usado para una actualización de pesos.

**BGR** — el orden de color que entrega OpenCV en Python. Los modelos esperan RGB.

**Class weight** — multiplicador de la pérdida por clase. No duplica imágenes.

**CNN** — red que aprende filtros espaciales sobre imágenes.

**Contrato** — acuerdo explícito sobre shape, layout, color, rango, clases,
tipo de salida y umbral, que productor y consumidor deben compartir.

**Época** — una pasada completa por el set de entrenamiento.

**Early stopping** — detener cuando validation no mejora durante cierta paciencia.

**F2** — F-beta con beta 2; da cuatro veces más peso al recall que a la precision.

**GAP** — Global Average Pooling: resume cada canal en un valor.

**GradientTape** — el mecanismo de TensorFlow que graba operaciones para
calcular gradientes.

**Grupo** — conjunto de imágenes visualmente equivalentes (mismo pHash). Debe
permanecer en un solo split.

**Leakage** — información de validation o test que se filtra al entrenamiento.

**Logit** — la puntuación cruda del modelo, antes de sigmoid o softmax.

**Macro-F1** — promedio de F1 dando el mismo peso a cada clase.

**Manifest** — inventario que conecta origen, decisiones y archivo local.

**Metadata** — el contrato, en un archivo legible por otros programas.

**NHWC / NCHW** — `(batch, alto, ancho, canales)` vs `(batch, canales, alto,
ancho)`. Keras usa el primero; ONNX y PyTorch el segundo.

**ONNX** — formato de grafo portable para inferencia. No es cifrado.

**Opset** — versión del conjunto de operadores ONNX.

**Overfitting** — buen desempeño en train y malo en datos no vistos.

**pHash** — huella **perceptual**: describe cómo se ve la imagen, no sus bytes.

**Pipeline** — el código que coordina preprocesamiento, Modelo A y Modelo B.

**PR-AUC** — área bajo la curva precision-recall. Útil con clases
desbalanceadas porque no usa `TN`.

**Rescaling** — la capa que transforma el rango 0..255 a 0..1, dentro del modelo.

**ROI** — región suministrada al clasificador. **No implica** que un modelo la
haya detectado.

**SHA-256** — huella exacta de los bytes de un archivo. Prueba identidad, no
reproducibilidad.

**Sigmoid** — convierte un logit binario en una probabilidad entre 0 y 1.

**Softmax** — convierte varios logits en probabilidades que suman 1.

**Test protegido** — conjunto reservado que no participa en ninguna decisión y
se abre una sola vez.

**Umbral** — el corte que convierte `P(monster)` en una decisión. Se elige en
validation.

**Underfitting** — el patrón útil no se aprende ni siquiera en train.

**Validation** — conjunto usado para elegir arquitectura, hiperparámetros y
umbral.

---

*Fin de la guía.*
