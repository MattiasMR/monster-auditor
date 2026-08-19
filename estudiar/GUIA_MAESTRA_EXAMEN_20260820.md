# GUÍA MAESTRA — Examen Framework de IA · jueves 20 de agosto de 2026

**Proyecto:** Monster Auditor — pipeline de clasificación encadenada sobre una ROI.
**Fuentes fusionadas:** temario de 16 sesiones + Parte XX (30 preguntas) · guía de estudio del examen · transcripción de la clase de cierre del 14 de agosto de 2026.

---

## 0. Cómo usar este documento

Está ordenado por **flujo del proyecto**, no por orden de clases. Si tienes poco tiempo, el orden de rescate es:

1. **§1** (la tesis: modelo ≠ producto) — es el marco con el que el profesor evalúa todo.
2. **§4 y §5** (curvas, métricas y matriz) — es donde el profesor dijo explícitamente que se nota quién entendió.
3. **§21** (protocolo oral) — la forma de responder importa tanto como el contenido.
4. **§27** (hoja de emergencia) — si te quedan diez minutos.

**Índice:** 1 tesis · 2 TensorFlow · 3 datos y splits · 4 curvas · 5 métricas · 6 Modelo A · 7 Modelo B · 8 pipeline y contratos · 9 generalización · 10 augmentation y Grad-CAM · 11 transfer learning · 12 Optuna · 13 evaluación final · 14 OpenCV y EC2 · 15 cliente vs servidor · 16 ONNX · 17 equivalencia y MLOps · 18 Ionic y móvil · 19 versiones · 20 qué evalúa el profesor · 21 protocolo oral · 22 casos resueltos · 23 ejercicios · 24 las 30 preguntas · 25 simulacro de 20 · 26 flashcards · 27 hoja de emergencia · 28 proyecto en 5 minutos · 29 plan de estudio · 30 anexo.

Las secciones marcadas con 🔴 son las que la clase del 14 de agosto enfatizó como criterio de evaluación.

---

## 1. 🔴 La tesis de todo el ramo: de modelo a producto

Cinco frases que resumen la clase de cierre:

1. **Deep Learning es una herramienta, no el producto.** Era el medio, nunca el foco.
2. El valor está en **resolver una necesidad real dentro de un contexto**.
3. Las **métricas sirven para diagnosticar y decidir**, no para decorar un informe.
4. Una **arquitectura modular** permite reemplazar modelos sin rehacer la aplicación.
5. El trabajo termina cuando el flujo funciona con datos reales y **sus límites están declarados**, no cuando aparece una accuracy bonita.

### Modelo vs. producto

```text
MODELO:
imagen 224x224x3  ->  CNN  ->  logits

PRODUCTO:
cámara
  -> validación de calidad (nitidez, luz)
  -> recorte / ROI
  -> preprocessing (resize, color, normalización)
  -> Modelo A: ¿hay Monster?
  -> router (umbral)
  -> Modelo B: ¿qué sabor?
  -> postprocesamiento (sigmoid/softmax, argmax, labels)
  -> interfaz y explicación al usuario
  -> métricas, manejo de errores y versión del artefacto
```

**Respuesta oral corta y memorizable:**

> Un ingeniero de IA no entrega solamente un modelo. Define una necesidad, prepara datos representativos, entrena y evalúa sin contaminar test, integra modelos mediante contratos, despliega el flujo y mide el comportamiento del producto en su contexto real.

### Valor comercial ≠ venderlo

"Valor comercial" significa que la solución **puede usarse en un contexto real**: retail, logística, seguridad, salud. Una demo técnica sin usuario, sin decisión y sin proceso beneficiado todavía no prueba valor. Ejemplos que dio el profesor: detectar si un perro está en actitud agresiva (seguridad perimetral); reconocer expresiones faciales (salud, psicología, seguridad).

**El tuyo:** auditar el surtido de una góndola sobre una región elegida — inventario y quiebre de stock en retail.

### Investigador vs. ingeniero de IA 🔴

| Investigador | Ingeniero de IA |
|---|---|
| Parte de una **pregunta de investigación** | Parte de una **necesidad organizacional** |
| Propone un método o algoritmo | Integra datos, modelo, software e infraestructura |
| Busca conocimiento o mejora metodológica | Busca un producto **operable y mantenible** |
| Entrega paper, modelo o pseudocódigo | Entrega un **flujo reproducible con límites y monitoreo** |

No son enemigos y comparten fundamentos; lo que cambia es el **criterio de éxito**.

### Eficacia vs. eficiencia 🔴

- **Eficacia:** lograr el resultado (el modelo acierta).
- **Eficiencia:** lograrlo con recursos y tiempo razonables (latencia, memoria, batería, costo de servidor).

Frase del profesor: *"todos estos trabajos tienen que ser eficientes, no solamente eficaces"*. Un modelo que acierta pero no cabe en el teléfono no sirve.

### Prototipo vs. arquitectura (N8N)

Herramientas no-code como **N8N** sirven para montar pipelines rápidos y validar una idea: son excelentes a nivel de prueba de concepto. No fueron hechas para escala industrial con **autoescalamiento** (crecer y decrecer según uso). La función del ingeniero de IA es tomar esa prueba de concepto y convertirla en un producto sobre infraestructura escalable.

### No existe el clasificador universal 🔴

Al 14 de agosto de 2026 no existe un clasificador universal ni una IA universal práctica: la capacidad de cómputo requerida es brutal y los datos necesarios la hacen aún mayor. Lo que hoy existe son **componentes especializados** orquestados (por ejemplo, un LLM que invoca modelos especializados). Por eso la respuesta correcta a "¿por qué no un solo modelo gigante?" es **modularidad**, no falta de ganas.

---

## 2. Fundamentos de TensorFlow

### Tensor, shape, dtype, rango

Un **tensor** es un arreglo n-dimensional con `shape`, `dtype` y dispositivo. El **rango** es cuántas dimensiones tiene.

```text
escalar:            []                          rango 0
vector:             [features]                  rango 1
imagen RGB:         [alto, ancho, 3]            rango 3
batch Keras/NHWC:   [batch, alto, ancho, canales]   rango 4
batch ONNX/NCHW:    [batch, canales, alto, ancho]   rango 4
```

**Por qué NHWC en TensorFlow:** `N,H,W,C` = batch, alto, ancho, canales. Es el layout `channels_last`, el default de Keras, históricamente favorable para CPU porque deja los canales de un píxel contiguos en memoria. cuDNN, PyTorch y **ONNX usan NCHW**.

> ⚠️ Cambiar NHWC por NCHW **no cambia la cantidad de valores** (3·224·224 = 150 528 en ambos), pero sí su **significado y orden**. Por eso una transposición faltante no lanza error: solo predice mal.

### Peso, sesgo, forward, loss, gradiente, optimizer

- **Peso** multiplica la entrada; **sesgo** la desplaza: `y = w·x + b`. Son las variables entrenables.
- **Forward:** pasar la entrada por la red hasta producir logits.
- **Loss:** número que mide cuán mal estuvo esa salida frente a la etiqueta.
- **Gradiente:** derivada de la loss respecto a cada peso; indica hacia dónde moverlo.
- **Optimizer** (Adam, SGD): aplica el gradiente con un *learning rate* que fija el tamaño del paso.
- **Batch:** cuántos ejemplos se procesan antes de una actualización de pesos.
- **Época:** una pasada completa por todo el set de entrenamiento. 800 imágenes con batch 8 → 100 actualizaciones por época.

### El ciclo completo

```text
entrada
 -> forward
 -> logits
 -> loss contra la etiqueta
 -> gradientes por regla de la cadena
 -> el optimizador actualiza pesos
 -> repetir
```

### GradientTape

**Registra las operaciones ejecutadas dentro de su contexto** que conectan las variables entrenables con la pérdida. Con esa cinta grabada recorre hacia atrás aplicando la regla de la cadena y produce los gradientes. Lo que ocurre fuera del contexto no queda grabado y no tiene gradiente.

```python
with tf.GradientTape() as tape:
    y_pred = model(x, training=True)
    loss = loss_fn(y_true, y_pred)
grads = tape.gradient(loss, model.trainable_variables)
optimizer.apply_gradients(zip(grads, model.trainable_variables))
```

**Equivalente en PyTorch** (por si lo preguntan comparativamente): `requires_grad=True` marca la variable a seguir, `.backward()` calcula gradientes, y como **los gradientes se acumulan** hay que llamar `optimizer.zero_grad()` antes del siguiente backward.

**Ejercicio mínimo para demostrar el mecanismo:**

```text
f(x) = 2x² - 3x + 1
f'(x) = 4x - 3
en x = 2  ->  gradiente = 5
```

Poder verificar ese 5 con `GradientTape` demuestra que entiendes el mecanismo antes de tocar una CNN.

### Logits, sigmoid, softmax y `from_logits=True`

Un **logit** es la salida cruda de la última capa Dense, sin activación: cualquier real de −∞ a +∞.

```text
Modelo A (binario):     1 logit  -> sigmoid -> P(monster) -> comparar con umbral
Modelo B (multiclase):  3 logits -> softmax -> probabilidades que suman 1 -> argmax
```

Con `from_logits=True` la loss aplica internamente la transformación de forma **numéricamente estable** (log-sum-exp), evitando el desbordamiento de `exp()` grandes y el `log(0)`.

> **Es un contrato de dos partes:** si algún día agregas softmax/sigmoid al modelo, tienes que cambiar la loss a `from_logits=False`. Tener ambas cosas aplica la activación dos veces y aplasta los gradientes.

- Etiquetas enteras (`0,1,2`) → `SparseCategoricalCrossentropy`.
- Etiquetas one-hot (`[0,1,0]`) → `CategoricalCrossentropy`.
- Un solo logit → `BinaryCrossentropy`.

### Capas de una CNN

| Capa | Qué hace | Por qué está |
|---|---|---|
| `Conv2D(16, 3)` | Desliza 16 kernels de 3×3 y crea mapas de características | Aprende patrones locales: bordes, texturas, luego formas y logos |
| `ReLU` | Reemplaza negativos por cero | Introduce no linealidad; sin ella la red entera colapsa a una función lineal |
| `MaxPooling2D(2)` | Máximo de cada ventana 2×2 | Reduce alto/ancho a la mitad, da invariancia a desplazamientos pequeños, abarata cómputo |
| `GlobalAveragePooling2D` | Promedia cada mapa: `(H,W,C) → (C,)` | Reemplaza `Flatten`+`Dense` gigante: muchísimos menos parámetros y no memoriza *dónde* estaba la cosa |
| `Dropout(0.3)` | Apaga 30 % de activaciones al azar **solo en train** | Regularización: impide depender de pocas neuronas |
| `Dense(1)` / `Dense(3)` | Combinación lineal final → logits | Es la capa que decide. Sin activación por `from_logits=True` |

**Ejemplo de formas:**

```text
[224,224,3]
 -> Conv2D 16, same     [224,224,16]
 -> MaxPool 2           [112,112,16]
 -> Conv2D 32, same     [112,112,32]
 -> MaxPool 2           [56,56,32]
 -> Conv2D 64, same     [56,56,64]
 -> GlobalAveragePool   [64]
 -> Dense sabores       [3]
```

**Parámetros de una Conv2D** = `(k·k·C_in + 1) · filtros`. El `+1` es el sesgo.

### Qué cambia si tocas cada cosa (prueba de la Sesión 2)

| Cambio | Efecto |
|---|---|
| Batch 2 → 8 | Solo cambia la primera dimensión: `(2,224,224,3)→(8,224,224,3)`. **Cero parámetros cambian**: el batch no es parte del modelo |
| Kernel 3 → 5 (C_in=3, 16 filtros) | `(3·3·3+1)·16 = 448` → `(5·5·3+1)·16 = 1216`. La forma de salida cambia solo con padding `valid` |
| Filtros 16 → 8 | Se parten a la mitad los parámetros de esa capa **y arrastra los de la capa siguiente**, porque su `C_in` bajó |

---

## 3. Datos: descarga, manifiesto, splits y leakage

### Las tres etapas están separadas a propósito

1. **Descargar** (`download_dataset.py`): trae los originales tal cual a `data/raw/`. Kaggle solo versiona y entrega datos; no valida nada. `raw/` se trata como **inmutable**.
2. **Preparar** (`prepare_dataset.py`): valida, normaliza, redimensiona, divide en splits y escribe `data/processed/` + **manifiesto**.
3. **Entrenar**: ajusta pesos usando **únicamente** datos ya preparados.

**Por qué separarlas:** cada una es reproducible y depurable por separado. Si mezclas descarga con entrenamiento, cada experimento vuelve a bajar gigas y no puedes saber si un resultado raro vino del dato o del modelo.

### Manifiesto y hash

Un CSV/JSON con, por cada imagen: ruta, clase, `product_id`, `session_id`, split asignado y **hash SHA-256** del contenido.

El hash da tres cosas: detecta **duplicados exactos**, detecta **corrupción** en la transferencia, y te permite afirmar en la defensa "estos son exactamente los mismos datos".

### Train / validation / test

| Split | Para qué | Regla |
|---|---|---|
| **Train** | Calcular loss, gradientes y actualizar pesos | Todo el resampling y augmentation va solo aquí |
| **Validation** | Tomar **decisiones de diseño**: arquitectura, LR, épocas, augmentations, class weights y **umbral** | Se puede mirar todas las veces que quieras |
| **Test** | Estimar generalización de la versión elegida | **Se abre una sola vez**, con todas las decisiones cerradas |

> **Regla de oro:** si miras test, cambias algo y vuelves a medir test, ese conjunto **se convirtió en validation** y la métrica final dejó de ser imparcial.

### Leakage y split por grupos

**Leakage** = información de validation/test influye en el entrenamiento.

La forma sutil aquí: la misma lata física fotografiada 30 veces en la misma sesión, mismo fondo, misma luz. Si unas tomas caen en train y otras en test, el modelo puede reconocer **la sesión, el fondo o esa lata específica** en lugar de aprender qué es un Monster Mango. Aunque los archivos sean distintos, **el caso no es independiente**. Por eso el split es **por grupo** (`product_id` / `session_id`), no por imagen.

### SMOTE y resampling

SMOTE crea puntos sintéticos interpolando entre vecinos cercanos. Si lo corres **antes** del split, un punto sintético del train puede haberse construido usando —o quedar como casi-copia de— un punto que después cae en test. Test deja de ser independiente.

> **Regla:** cualquier resampling, oversampling, SMOTE o augmentation se aplica **solo a train, después del split**.

**Criterio de salida real:** puedes borrar `data/processed/` completo, volver a correr `prepare` y obtener **los mismos conteos, los mismos grupos y las mismas asignaciones de split**. Eso exige semilla fija.

---

## 4. 🔴 Curvas: convergencia, overfitting y underfitting

- **Convergencia:** la optimización se estabiliza alrededor de una solución útil. No significa perfección.
- **Overfitting:** mucho mejor en train que en datos no vistos; memorizó detalles o atajos.
- **Underfitting:** ni train ni validation alcanzan desempeño útil; no captura el patrón, o el entrenamiento/dataset tiene problemas.

### Tabla de diagnóstico

| Evidencia | Diagnóstico probable | Primera revisión |
|---|---|---|
| Train loss baja y validation loss también | Aprendizaje saludable | Continuar y vigilar estabilidad |
| Train loss baja, validation loss empieza a subir | **Overfitting** | Más variedad, regularización, early stopping, revisar duplicados |
| Train y validation altas y casi planas | **Underfitting**: LR, etiquetas, preprocessing o capacidad | Auditar datos y probar un baseline simple |
| Accuracy cerca del azar en ambos | **Pipeline roto**, datos insuficientes o señal débil | Labels, clases, normalización, salida y loss |
| Curvas muy ruidosas | Validation pequeña, batch pequeño o LR alto | Repetir con split fijo y revisar LR |
| Accuracy alta, recall de una clase en cero | Desbalance o decisión sesgada | Matriz, F1 por clase, muestreo, umbral |
| Validation algo mejor que train | Puede ser **normal** con dropout/augmentation | Comparar modos train/eval antes de concluir |
| Accuracy estable pero loss empeora | El modelo se vuelve **más confiado en sus errores** | Accuracy cuenta aciertos; la loss también mide confianza |

### ⚠️ Dos correcciones a la grabación

**1. "Validation por sobre train es un problema gigante" — no necesariamente.**
Puede ocurrir simplemente porque durante train hay **dropout activo y augmentations difíciles**, mientras validation corre en modo evaluación, sin ellos. Antes de concluir hay que mirar la loss, las métricas por clase, el tamaño del split de validation y si el modelo estaba en modo `eval`. **Es una señal a investigar, no un diagnóstico.**

**2. "Deshabilitar capas ocupa la misma memoria" — matiz importante.**
Marcar capas como **no entrenables** (`trainable = False`) evita actualizar sus pesos, pero **los parámetros siguen existiendo y se siguen usando en inferencia**: no reduces memoria ni cómputo de inferencia. Congelar es una técnica de *entrenamiento*, no de *optimización de tamaño*. Para reducir memoria de verdad necesitas: una arquitectura más pequeña, **poda (pruning)**, **cuantización** o destilación — y validarla.

Cuando tienes muy pocos datos y una red muy grande, las opciones reales son **reducir la arquitectura** o **conseguir más datos**.

### El diagnóstico del profesor por la forma de la curva

Entrenar deliberadamente con imágenes borrosas y luego con imágenes sobreexpuestas produce **curvas con formas características**. Reconocer esas formas te permite sospechar el problema del dataset sin volver a correr nada. La idea de fondo: **el 90 % de las veces el problema es el dataset**, y una época rápida con sus curvas te ahorra horas de entrenamiento inútil. *La métrica sirve para no perder tiempo.*

---

## 5. 🔴 Métricas y matriz de confusión

```text
TP: era positiva y predije positiva
TN: era negativa y predije negativa
FP: era negativa y predije positiva   (falsa alarma)
FN: era positiva y predije negativa   (se me escapó)
```

### Fórmulas

```text
accuracy          = (TP + TN) / total
precision         = TP / (TP + FP)
recall            = TP / (TP + FN)
specificity       = TN / (TN + FP)
FPR               = FP / (FP + TN) = 1 - specificity
F1                = 2 · precision · recall / (precision + recall)
balanced accuracy = (recall + specificity) / 2
```

### Traducción al lenguaje del producto

- **Precision:** cuando el sistema afirma "Monster", ¿cuántas veces tiene razón?
- **Recall:** de todas las Monster reales, ¿cuántas encuentra?
- **F1:** equilibrio entre ambas (media armónica).
- **Specificity:** de todos los negativos reales, ¿cuántos rechazo bien?
- **Accuracy:** proporción total de aciertos; **puede ocultar una clase débil**.

### Accuracy engañosa — el ejemplo canónico

95 imágenes `no_monster`, 5 `monster`. Un modelo que siempre responde `no_monster`:

```text
accuracy = 95 / 100 = 95 %
recall de monster = 0 / 5 = 0 %
```

El 95 % se ve bien y **el producto nunca detecta una Monster**. Ese es el **baseline de clase mayoritaria**, y por eso tu reporte debe incluirlo: si tu modelo no le gana, no aprendió nada.

### Macro-F1 vs. weighted-F1

- **Macro-F1:** calcula F1 por clase y promedia dando **igual peso a cada clase**.
- **Weighted-F1:** pondera por cantidad de ejemplos y **puede ocultar una clase rara**.

Para los tres sabores, si todas las clases importan comercialmente, **macro-F1 es la métrica principal**: evita que Original y Ultra White escondan que Mango Loco tiene recall cero.

### ROC vs. Precision-Recall

- **ROC** compara TPR contra FPR a distintos umbrales.
- **PR** muestra el compromiso entre encontrar positivos y generar falsas alarmas.
- Con **fuerte desbalance**, PR-AUC es más informativa para la clase positiva, porque ROC-AUC se infla con la enorme cantidad de negativos fáciles.

> **AUC alta no garantiza una matriz operativa buena.** AUC resume la capacidad de **ordenar** casos a lo largo de muchos umbrales; no dice que **tu** umbral actual tenga un equilibrio útil.

### Cómo leer una matriz de confusión

```text
                 pred mango  pred original  pred white
real mango             8            2            0
real original          1           18            1
real white             0            3            7
```

Para Mango Loco: `TP=8`, `FN=2`, `FP=1` → `precision = 8/9 = 0.889`, `recall = 8/10 = 0.800`, `F1 ≈ 0.842`.

La lectura útil no es el cálculo, es esto:

> Dos Mango Loco se confunden con Original. Voy a inspeccionar esas dos imágenes y buscar una causa común: ángulo, fondo, color, iluminación, etiqueta o parecido visual real.

**Antes de interpretar cualquier matriz, confirma el orden de clases en filas y columnas.** Es el error silencioso más común: una matriz permutada se lee perfectamente y dice mentiras.

### Cruzar evidencias 🔴

El profesor lo puso como prueba de fuego: **comparar la curva ROC contra la matriz de confusión y contra el dataset** te permite detectar en segundos un resultado incoherente o directamente inventado. Si el dataset declarado tiene imágenes borrosas y sobreexpuestas, es **virtualmente imposible** obtener las métricas que alguien afirma. La incoherencia entre las tres evidencias es la señal.

### El umbral es parte del producto

No existe un `0.5` universal. Se elige **en validation** según el costo real de cada error.

| Umbral | Efecto |
|---|---|
| **Bajo** (0.3) | ↑ recall · ↑ falsos positivos · ↑ llamadas a B · ↓ precision |
| **Alto** (0.8) | ↑ precision · ↓ recall · ↓ llamadas a B · más Monster perdidas |

**Costo traducido:** un **falso positivo** mete una Coca-Cola al conteo de Monster (dato sucio, aviso falso, cómputo desperdiciado en B). Un **falso negativo** pierde un Monster real (subestimas el quiebre de stock).

---

## 6. Modelo A — presencia

**Tarea:** clasificación **binaria** con **un solo logit**. `sigmoid(logit) → p ∈ [0,1]` = P(es Monster).

**La clase positiva es `monster`**, y hay que dejarlo documentado en la metadata: si alguien invierte la convención, todas las métricas se leen al revés.

**Por qué necesita PR-AUC además de accuracy:** en la ROI real la mayoría de los recortes no son Monster. Con ese desbalance, accuracy alta es compatible con ignorar por completo la clase positiva. PR-AUC estudia el compromiso precision-recall **de la clase positiva a lo largo de todos los umbrales**, así que no se deja engañar por los negativos fáciles.

**Qué entrega el reporte de validation de A:**

- PR-AUC y ROC-AUC
- Curva de umbral (precision, recall y F1 contra el umbral)
- Baseline de clase mayoritaria
- Matriz de confusión al umbral elegido
- El umbral elegido **y su justificación en costo**

**Guardado y recarga:** el criterio de salida exige comparar la predicción **antes y después de recargar** el `.keras`. Si difieren, algo del preprocesamiento o de la arquitectura no se serializó. Y confirmar que **un rechazo no invoca lógica de sabor**.

---

## 7. Modelo B — sabor

**Tarea:** multiclase con **tres logits** → `softmax` → tres probabilidades que **suman 1** → `argmax`.

> El softmax **obliga** a repartir el 100 % entre los tres sabores. B **nunca puede decir "esto no es un Monster"**. Por eso existe A. Esta frase, dicha en la defensa, demuestra que entiendes la arquitectura.

**Loss:** `SparseCategoricalCrossentropy(from_logits=True)` con etiquetas enteras.

**Métricas:** matriz de confusión (filas = real, columnas = predicho), F1 por clase y **macro-F1** como métrica principal.

### La confusión Mango → Original, explicada causalmente

No basta con decir "el modelo se confundió". La explicación que debes dar:

> Son latas del mismo formato, la misma marca y la misma garra frontal; se distinguen sobre todo por **color** y por un bloque de **texto pequeño**. Con baja resolución, desenfoque de movimiento, reflejo o luz cálida, la señal cromática se degrada y el texto deja de ser legible, así que el modelo cae en la clase **más frecuente** del entrenamiento.

### Overfit intencional de un batch pequeño

Toma 8 imágenes, desactiva augmentation y regularización, entrena muchas épocas.

- **Si llega a ~100 %:** la tubería (labels, preprocesamiento, loss, salida) está bien conectada.
- **Si NO llega:** hay un bug. Es un test del **pipeline de entrenamiento**, no de la capacidad del modelo.

Este es el primer diagnóstico cuando train y validation se quedan cerca del azar.

---

## 8. 🔴 Pipeline, router, modularidad y contratos

### Por qué dividir en modelos pequeños en vez de uno universal

Un modelo único que hiciera todo el trabajo es posible, **pero**:

- exige **muchos más requerimientos de cómputo** → muchos clientes no podrían ejecutarlo → pierdes audiencia;
- necesita más datos;
- es más difícil de depurar: no sabes en qué parte falla;
- convertirlo a ONNX se demora una barbaridad si es muy grande.

Varios modelos pequeños conectados por un **router** (que es "programación nivel 1": un `if` sobre un umbral) permiten:

- responsabilidades específicas y métricas por etapa;
- **reemplazar una etapa sin rehacer la aplicación**;
- evitar ejecutar pasos innecesarios;
- localizar dónde falla el flujo;
- correr en dispositivos con menos recursos.

Ejemplos de la clase: el grupo que segmenta la imagen, detecta la zona de interés y le pasa **solo esa sección** al clasificador de expresión facial; el sistema biométrico de ojos donde un **sensor con afrontamiento** garantiza que los ojos siempre estén en las mismas coordenadas, **eliminando la necesidad de detectar y segmentar**. Esa es exactamente la lógica de tu ROI: **controlar la entrada simplifica el problema**.

### El pipeline Monster

```text
Modelo A: presencia
  entrada: ROI RGB, 224x224, float32 [0,1]
  salida:  1 logit -> sigmoid -> P(monster)
  router:  if P(monster) >= umbral

si A acepta:
  Modelo B: sabor
    salida: 3 logits -> softmax -> mango_loco / original / ultra_white

si A rechaza:
  salida: no_monster   (B NUNCA se ejecuta)
```

`pipeline.py` **carga los modelos una sola vez**, **valida la metadata de ambos al arrancar**, ejecuta A, aplica el umbral y llama a B solo cuando corresponde.

### 🔴 El contrato de un modelo reemplazable

Lo que la aplicación necesita saber para usar un modelo **sin conocer su interior**:

| Campo | Ejemplo |
|---|---|
| `shape` | `[1, 224, 224, 3]` |
| `layout` | `NHWC` o `NCHW` |
| `dtype` | `float32` |
| `color` | `RGB` / `BGR` / `RGBA` |
| `rango y normalización` | `[0,1]`, `[-1,1]`, `0..255` |
| `input_name` / `output_name` | `input_1`, `dense_out` |
| `tipo de salida` | **logits** o probabilidades |
| `labels y su orden` | `["mango_loco","original","ultra_white"]` |
| `umbral` | `0.62` (solo A) |
| `versión y hash` | `v1.3`, `sha256:...` |

> **Mientras el contrato público se mantenga, el modelo interno se puede reemplazar a piacere.** Esta es literalmente la tesis de arquitectura del ramo: *"la aplicación se mantiene, lo que cambia es el modelo"*.

**Metadata incompatible debe fallar ruidosamente al arrancar**, no producir predicciones silenciosamente malas. Ejemplo: A entrenado con normalización `[0,1]` y B con `[-1,1]`; sin validación el sistema funciona y entrega basura.

### Cómo se prueba que B no corre

Reemplazas B por un **doble (mock)** que solo cuenta llamadas. Pasas una ROI que A rechaza y afirmas:

```python
assert mock_b.llamadas == 0
```

Eso es una **demostración**, no una promesa. Los cuatro casos a cubrir: rechazo, aceptación, metadata incompatible y ROI vacía.

### 🔴 Diagnóstico por etapa: no culpes al último modelo

Si el tercer modelo funciona bien aislado pero falla dentro del producto:

1. valida si el **primer** modelo deja pasar el caso;
2. valida la salida del **segundo**;
3. **guarda en disco la ROI que realmente recibe el tercero**;
4. compara esa ROI con el dataset con el que se entrenó el tercero;
5. mide cada etapa por separado **y** el pipeline completo.

Casi siempre el error está **aguas arriba**.

### Propagación de errores

```text
0.90 × 0.80 × 0.85 = 0.612 = 61.2 %
```

**Tres modelos razonables forman un producto mediocre.** En tu caso: si A tiene recall 0.90 y B accuracy 0.92, el sabor correcto sobre latas reales sale ≈ 0.83. Eso es lo que le importa al negocio, no la métrica aislada de B.

### Secuencial antes que paralelo

Primero construye un flujo **correcto y medible**. Paralelizar antes de conocer dependencias y latencias aumenta la complejidad, dificulta depurar y produce "productos monstruosos". **Solo se paralelizan pasos independientes cuando una medición demuestra que vale la pena.**

### La salida comercial del pipeline

> Para una ROI elegida, el sistema entrega o un rechazo `no_monster`, o la confirmación de que hay un Monster y de qué sabor es — con su confianza, la latencia, la versión del artefacto y sus limitaciones declaradas.

**Nunca reportes una sola probabilidad mezclada.** Reporta **P(monster)** y **P(sabor | monster)** por separado: son dos preguntas distintas y dos modelos distintos.

---

## 9. Generalización, dataset y domain shift 🔴

### El dataset define el mundo que conoce el modelo

Si train tiene solo fotos limpias y frontales, el modelo **no** aprendió: iluminación baja, desenfoque por movimiento, reflejos, inclinación, oclusión parcial, cámaras distintas, fondos reales, latas dañadas o lejanas.

### Domain shift

Ocurre cuando la distribución real difiere de la de entrenamiento. **La prueba del profesor:** usar una foto real sacada con el teléfono. *"Esa simple prueba mataba a todos los modelos"* — modelos que reportaban 95–98 % caían al enfrentar 100 imágenes de celular.

Y el recordatorio operativo: **en producción no hay un usuario subiendo imagen por imagen; hay una cámara de video**. Las condiciones de luz mandan en visión computacional.

### Accuracy alta + fallo real: causas posibles

1. leakage entre train y test
2. test demasiado parecido a train
3. clases desbalanceadas
4. fondos correlacionados con las labels
5. **preprocessing distinto entre entrenamiento y app**
6. labels incorrectas
7. imágenes reales fuera del dominio

### Qué hacer primero (no subir épocas por reflejo)

1. reproduce el error
2. ubica en qué clase y en qué etapa ocurre
3. inspecciona imágenes y etiquetas
4. compara el preprocessing de train vs. el de la app
5. decide si falta variedad o si falta capacidad
6. mide el cambio **en validation**
7. mantén test cerrado

### Casos borde

El profesor dio un ejemplo memorable: ante un sistema de reconocimiento facial, maquillarse los pómulos para volverse "invisible" a la cámara. Los casos borde son problemas **no resueltos**, no fallas del modelo — y hay que **declararlos como limitación**, no esconderlos.

---

## 10. Mejora: augmentation, class weights y Grad-CAM

### Augmentation

Transformaciones aleatorias **solo en train** (rotación leve, brillo, zoom, flip horizontal) para que el modelo vea variedad que no tienes.

> **Regla:** la lata debe seguir siendo reconocible **y el sabor debe seguir siendo el mismo**. Un cambio de tono agresivo puede convertir visualmente un Mango en algo parecido a un Original — estarías enseñando etiquetas incorrectas. Por eso el criterio de salida exige **visualizar** las augmentations.

### Class weights vs. recolectar más datos

| Usa **class weights** cuando… | Recolecta **más datos** cuando… |
|---|---|
| La frecuencia es desigual **pero los datos son representativos** | Falta **variedad**: pocos fondos, ángulos, cámaras, luces |
| Solo necesitas que el optimizer preste atención a la clase rara | Faltan productos distintos o ejemplos reales del dominio |

Los class weights **no inventan información**. Si tienes 12 fotos de Mango, todas de la misma lata sobre la misma mesa, ningún peso te salva.

**Orden recomendado ante desbalance:**

1. diagnosticar matriz y distribución
2. comprobar que los datos sean representativos
3. recopilar variedad si falta
4. probar class weights, sampling, augmentation o focal loss **en train**
5. medir en validation con el mismo protocolo

### Grad-CAM

**Cómo funciona:** toma los gradientes de la puntuación de una clase respecto a los mapas de activación de la última capa convolucional, los promedia para obtener un peso por mapa, combina los mapas con esos pesos y aplica ReLU. Resultado: un mapa de calor de **qué regiones influyeron** en esa clase.

**Qué SÍ revela:** atajos. Calor sobre el fondo, sobre la mano que sostiene la lata, sobre una marca de agua o sobre el borde de la mesa = el modelo aprendió una correlación del dataset, no el producto.

**Qué NO demuestra:** causalidad, detección de objetos, ni que el modelo "razona bien". Es un **instrumento de diagnóstico**, no una prueba.

### Diseño experimental

**Cambia una sola variable respecto al baseline.** Si cambias augmentation y learning rate a la vez y mejora, no sabes cuál fue. El entregable es una tabla comparable y al menos seis mapas de Grad-CAM (aciertos y errores) con **hipótesis, riesgo y acción siguiente** para cada uno.

---

## 11. Transfer learning y MobileNetV3

### Idea

**MobileNetV3 Small** es una arquitectura eficiente pensada para dispositivos. Con transfer learning reutilizas pesos aprendidos sobre un dataset enorme (ImageNet) y adaptas la salida a tu problema.

- **Desde cero:** el modelo debe aprender características **y** clases con tus datos; exige muchos más ejemplos y cómputo.
- **Preentrenado:** ya contiene representaciones visuales útiles (bordes, texturas, formas); entrenas una cabeza nueva y luego, si corresponde, haces fine-tuning.

> **Advertencia del profesor:** MobileNetV3 sacada de su contexto —usando tus propias imágenes, pocas— **cae ~20 % de rendimiento de inmediato**, porque necesita muchas imágenes. Que los modelos del curso llegaran a ~70 % y no a 90 % era **esperado y parte del diseño del ramo**. No prometas 90 %.

### Las dos fases

```text
fase 1: backbone CONGELADO + cabeza entrenable, LR normal
fase 2: descongelar parte del backbone + LR 10-100x más pequeño
```

**Por qué congelar primero:** una cabeza inicializada al azar produce gradientes enormes en las primeras iteraciones que destruirían los pesos buenos de la base.

**Guarda el checkpoint congelado antes de descongelar.** El fine-tuning puede empeorar y necesitas poder volver.

**BatchNormalization:** mantiene medias y varianzas móviles. Al descongelar, esas estadísticas se actualizan con tus batches pequeños y pueden arruinarse; por eso las capas BN se dejan en **modo inferencia** (`training=False`) durante el fine-tuning. Es el error clásico: *"descongelé todo y la validation se cayó a pique"*.

> Fine-tuning **no** es descongelar todo con el mismo learning rate. Eso destruye representaciones útiles.

### Comparación honesta CNN vs. MobileNet

Misma semilla, mismo split, mismas métricas, mismo preprocesamiento. Y eliges **por evidencia**: validation, **tamaño del artefacto** y **latencia en el dispositivo destino**.

> Una MobileNet que gana 2 puntos de macro-F1 pero pesa 10× y corre a 4 FPS en el teléfono **no gana**. "Es un modelo famoso" no es un criterio de ingeniería.

---

## 12. Optuna e hiperparámetros

### Parámetro vs. hiperparámetro

- **Parámetros:** los **pesos** que aprende la red por gradiente.
- **Hiperparámetros:** lo que **tú** configuras antes de entrenar — learning rate, batch size, dropout, cantidad de filtros, épocas.

### Vocabulario

| Término | Qué es |
|---|---|
| **Trial** | Una ejecución con **una** combinación concreta de hiperparámetros |
| **Objective** | La función que Optuna optimiza; devuelve una métrica de **validation** |
| **Study** | La colección de trials, persistida en **SQLite** para detener y reanudar |
| **Sampler** (TPE) | Decide qué combinación probar después, aprendiendo de los trials previos |
| **Pruner** | Mata trials que van mal a mitad de camino |

**El pruner necesita métricas por época**: el trial debe llamar `trial.report(metrica, epoca)` y consultar `trial.should_prune()`. Sin eso, el pruner no tiene con qué decidir.

**Cada trial crea un modelo nuevo desde cero.** Si reutilizas el anterior, mides el efecto acumulado de trials previos, no el de los hiperparámetros.

### Orden correcto

```text
split fijo
 -> baseline reproducible
 -> espacio de búsqueda PEQUEÑO
 -> trials evaluados con VALIDATION
 -> seleccionar configuración
 -> reentrenar según protocolo
 -> abrir test UNA vez
```

### Por qué Optuna nunca mira test 🔴

Si el objective usara test, Optuna elegiría —entre decenas o cientos de combinaciones— la que da la puntuación más alta **en ese examen específico**. Eso es **sesgo de selección**: test dejó de ser una estimación imparcial y se convirtió en otro conjunto de entrenamiento.

Y el corolario que debes decir: **la mejor validation de Optuna todavía necesita un test final**, precisamente porque de tantos intentos algo de suerte se coló en ese número.

**Optuna no arregla un dataset malo.**

### El costo real 🔴

El profesor fue explícito: correr Optuna deja la máquina "pidiendo jubilación". Un entrenamiento **productivo** toma al menos **un mes 7×24 en GPU**: 100 épocas × 100 trials. Por eso el foco del ramo **no era** llegar a alta eficiencia, sino **armar el flujo de trabajo y presentarlo como producto**. Si te preguntan por qué tu accuracy no es 95 %, esta es la respuesta correcta — no una excusa.

---

## 13. Evaluación final protegida

**Congelas** la configuración y el **SHA de Git**, corres test **una sola vez**, y **no vuelves a entrenar después de ver los resultados**. Si lo haces, contaminaste el test.

**Entregables:**

- matrices de confusión de A y B
- curvas PR y de umbral
- ejemplos concretos de error (imágenes, no solo números)
- latencia **por etapa** del pipeline
- métrica extremo a extremo (la propagación de errores)

**Verificación obligatoria:** reconstruir las métricas **desde las predicciones guardadas** y **verificar el orden de clases**. El error más silencioso del proyecto es que el `class_names` del reporte no coincida con el orden real de los logits: toda la matriz queda permutada y se lee como si tuviera sentido.


---

## 14. OpenCV y EC2

### OpenCV

- **OpenCV lee en BGR**, no RGB. Si entrenaste con RGB y consumes con BGR sin convertir, el modelo ve otro planeta. **No lanza excepción**: solo predice mal.
- **Frame** = un fotograma del video.
- **ROI** = `frame[y1:y2, x1:x2]`.
- **Resize** a la resolución de entrenamiento (224×224).
- **Batch** = `np.expand_dims(img, 0)` para pasar de `(224,224,3)` a `(1,224,224,3)`.
- **Loop de cámara**: `cap.read()` en bucle; hay que liberar el dispositivo al salir.

### EC2 es cómputo remoto, no una cámara 🔴

EC2 es **headless**: no hay pantalla ni webcam. Por eso `consume.py` necesita `--no-gui`.

**Qué se prueba en EC2:** descarga, preparación, entrenamiento, evaluación headless, recarga del modelo, inferencia sobre imagen y sobre video, hashes y empaquetado de artefactos.
**Qué se prueba local:** la cámara. Siempre.

### Por qué el código vive en scripts aunque entrenes en EC2

Porque EC2 debe ejecutar **exactamente una versión clonable, revisable y reproducible**. Si el código vive solo en un notebook dentro de la instancia, esa máquina se convierte en la **única copia** del proyecto — y las instancias se apagan, se pierden y no se revisan por PR. Scripts + Git SHA es lo que hace que el experimento sea repetible por otra persona.

### Qué nunca entra a Git

Credenciales y llaves (`kaggle.json`, `.env`, `.pem`), el dataset, cachés, entornos virtuales, `node_modules`, builds, artefactos binarios grandes sin gestionar (usa LFS, S3 o releases) y evidencia con datos sensibles.

### El criterio de salida

> La cámara local consume **exactamente** el modelo entrenado en EC2 —verificado por hash— sin necesitar nada del código de entrenamiento. El consumidor solo necesita el artefacto y su metadata.

---

## 15. 🔴 Inferencia en cliente vs. servidor — por qué Ionic

Esta fue **la decisión de arquitectura central del ramo**, y el profesor la explicó con números.

### El argumento de escalabilidad

Si la inferencia corre en el servidor, tu capacidad de atender clientes queda limitada por el hardware físico del servidor:

```text
100 clientes  ->  160 GB de RAM
1000 clientes -> 1600 GB de RAM
```

Los órdenes de magnitud crecen linealmente con los usuarios. **Al traspasar el cómputo al cliente**, con modelos pequeños que la plataforma personal puede ejecutar, esa capacidad de cómputo **no es tuya** — y puedes atender a muchos más usuarios con el mismo servicio.

### Tabla comparativa

| Cliente / dispositivo | Servidor |
|---|---|
| Menor costo de servidor por frame | Control central del modelo |
| Puede funcionar **offline** | Actualización inmediata para todos |
| Menor latencia de red | Hardware homogéneo y más potente |
| Mejor privacidad si la imagen no sale del equipo | El modelo **no** queda expuesto al usuario |
| Consume batería, RAM y GPU **del usuario** | Requiere red, capacidad y escalamiento |
| Depende de la heterogeneidad de dispositivos | Costo de infraestructura por demanda |

### Estrategia híbrida

Se puede ejecutar una etapa pequeña en cliente y reservar la etapa **sensible o pesada** para el servidor. El profesor citó sistemas que mandan **solo la parte no secreta** de la arquitectura al cliente, que conversa con la parte servidora para entregar el resultado — así el cliente nunca tiene acceso total al modelo.

No hay una única respuesta: depende de latencia, privacidad, costo, conectividad, compatibilidad y propiedad intelectual.

### El costo local

Usar CPU/GPU del teléfono **consume batería y lo calienta**. Desde ~2018 los celulares de gama media traen GPU y se puede aprovechar, pero esos recursos son del usuario: una batería de 8 horas puede caer a 1–2 bajo carga sostenida. Por eso la solución debe medir **latencia, FPS, memoria y ejecución sostenida**, no solo accuracy.

### Lo que Ionic hace (y lo que no)

Ionic **no entrena** nada. La app:

1. obtiene la cámara
2. dibuja frames en un canvas
3. prepara los píxeles (color, resize, normalización, layout)
4. llama a ONNX Runtime Web
5. coordina A → B según el umbral
6. muestra estado, resultado y errores

---

## 16. ONNX

### Definición correcta

**ONNX** es un formato abierto que representa un modelo como un **grafo computacional** con operaciones, conexiones y pesos. Permite entrenar en un framework y ejecutar inferencia en otro runtime.

```text
Keras/TensorFlow -> .keras -> conversión -> .onnx -> ONNX Runtime Web
```

### Anatomía

| Componente | Qué contiene |
|---|---|
| **Grafo** | Define el **flujo**: entradas, salidas y el orden de las operaciones |
| **Nodos** | Las **operaciones**: Conv, Relu, MaxPool, Gemm, Sigmoid, Transpose… |
| **Initializers** | Los tensores constantes = **los pesos y sesgos ya aprendidos** |

### Opset

Es la **versión del conjunto de operadores**: define qué significa exactamente cada operación y qué atributos acepta.

> **Un opset más alto NO es automáticamente mejor.** El conversor puede no saber emitir esos operadores, y el runtime destino (ONNX Runtime **Web sobre WASM**, por ejemplo) puede no implementarlos. Se elige el **opset común más bajo que esté probado en toda la cadena**, no el número máximo.

### `.keras` vs `.onnx`

| `.keras` | `.onnx` |
|---|---|
| **Artefacto canónico** de entrenamiento | **Conversión portable** para inferencia |
| Contiene arquitectura, pesos y estado para seguir entrenando | Grafo de inferencia optimizado, sin optimizador |
| Es la **referencia**: si difieren, el `.onnx` está mal | Debe **compararse numéricamente** contra el canónico antes de desplegarse |

### `[1, 3, 224, 224]` — explica cada dimensión

```text
1    -> batch: una imagen por inferencia
3    -> canales: R, G, B
224  -> alto en píxeles
224  -> ancho en píxeles
```

Es **NCHW**, la convención de ONNX. Como Keras entrega NHWC, en algún punto del preprocesamiento web hay una **transposición**. Si falta, no hay error: el tensor tiene el mismo número de elementos (150 528) y el runtime lo acepta, interpretando los datos en un orden completamente falso.

### ⚠️ ONNX NO es

- un framework de entrenamiento;
- una garantía de compatibilidad universal;
- una garantía de **equivalencia numérica**;
- una forma de incluir mágicamente el preprocessing externo;
- **cifrado ni protección real de propiedad intelectual**.

> **Corrección importante a la grabación.** En clase se describió ONNX como una "segunda capa de protección" que "enmascara el funcionamiento interno". Eso es informal y puede jugarte en contra si lo repites tal cual. La verdad técnica: **quien recibe un `.onnx` puede abrir el grafo en Netron y extraer los pesos con dos líneas de Python.** ONNX puede dificultar marginalmente el análisis según cómo se empaquete, pero **no debe venderse como seguridad**. Si te preguntan por protección de propiedad intelectual, la respuesta correcta es **arquitectura híbrida**: dejar la parte sensible en el servidor.

### Errores típicos de conversión

- `NHWC` frente a `NCHW`
- `RGB` frente a `BGR` o `RGBA`
- rango `0..255` frente a `0..1`
- normalización duplicada o ausente
- **logits tratados como probabilidades**
- orden de clases distinto
- opset no soportado
- operadores que funcionan en Python pero no en web

### Los tres niveles de éxito 🔴

```text
Nivel 1: el archivo .onnx fue creado.              <- no significa nada
Nivel 2: el grafo pasa validación estructural.     <- onnx.checker
Nivel 3: ONNX y Keras producen resultados
         equivalentes en ejemplos congelados.      <- SOLO ESTE habilita despliegue
```

**`onnx.checker` no demuestra equivalencia numérica**: valida que el archivo esté bien formado, que los operadores existan en ese opset y que los shapes sean consistentes. **No compara ninguna salida contra Keras.** Un modelo con los canales invertidos pasa el checker sin problema.

---

## 17. Equivalencia numérica y MLOps

### El procedimiento

Con las **mismas imágenes congeladas**:

1. ejecuta Keras
2. ejecuta ONNX Runtime
3. compara **logits** con una tolerancia razonable
4. compara **argmax** (la clase final)
5. compara **decisiones alrededor del umbral**
6. registra versiones y hashes

### Por qué hay tolerancia y no igualdad exacta

Distinto orden de operaciones en punto flotante y distintas librerías de álgebra producen diferencias mínimas. **Del orden de `1e-5` es normal; `1e-1` es un bug.**

### Casos con logits cercanos 🔴

Si `p = 0.499` en Keras y `0.501` en ONNX, la diferencia numérica es despreciable pero **la decisión se invierte**. Por eso el reporte compara logits **y** clase final, e incluye deliberadamente casos cerca del umbral.

### Pruebas negativas obligatorias

Metes **RGB/BGR intercambiado** a propósito y quitas la **transposición** a propósito. Si tu verificador los aprueba, tu verificador no sirve.

**Cómo detectar una confusión NHWC/NCHW:** inspeccionas shapes y metadata (Netron dibuja el grafo con las dimensiones) y sobre todo usas una **imagen de colores conocidos** — por ejemplo 2×2 con píxeles rojo/verde/azul/blanco. Sabes exactamente qué valores deben aparecer en cada posición; si el orden está mal, salta a la vista.

### Qué contiene `equivalence_report.json`

```text
- versiones (Python, TF/Keras, tf2onnx, onnx, onnxruntime, opset)
- descripción de las entradas y de las imágenes usadas (con hash)
- tolerancia declarada (ej. atol=1e-4)
- error máximo y error medio entre logits
- los logits de ambos lados
- las clases y su orden
- el umbral de A y las decisiones cerca de él
- las discrepancias encontradas
- una DECISIÓN EXPLÍCITA de aprobación
```

### El paquete de despliegue

Vincula: **versión del dataset/manifiesto · Git SHA · `.keras` · `.onnx` · metadata · checksums de todo**.

Eso es la parte de MLOps y responde a la pregunta que importa en producción: *"¿qué exactamente está corriendo en ese teléfono?"*

---

## 18. Ionic, OpenCV.js, ONNX Runtime Web y Capacitor

### Angular / Ionic

- **Componente** = vista + su lógica.
- **Servicio** = lógica compartida sin vista (aquí: cargar modelos, ejecutar inferencia).
- **Lifecycle**: al salir de la página hay que **detener el stream de cámara y liberar recursos**, o sigue vivo consumiendo batería.
- **WebRTC / `getUserMedia`** pide la cámara; los frames se dibujan en un `<canvas>` del que extraes los píxeles.
- **OpenCV.js** es OpenCV compilado a **WASM**, corriendo dentro del navegador.

### 🔴 `cv.Mat` y `delete()`

Los objetos de OpenCV.js viven en el **heap de WASM**, que el **garbage collector de JavaScript no administra**.

> Si creas un `cv.Mat` por frame y no llamas `.delete()`, la memoria WASM crece **30 veces por segundo**, de forma monótona, hasta degradar el rendimiento y cerrar la aplicación. El GC de JS funciona perfectamente y aun así te quedas sin memoria, **porque no es memoria de JS**.

### 🔴 `InferenceSession` se crea una sola vez

Crear una sesión **carga y compila el grafo y reserva memoria**. Por eso se crea **una vez** al iniciar el servicio, no por frame. Repetirlo por frame destruye la latencia y puede agotar los recursos del dispositivo.

### Construir el tensor de entrada

El canvas entrega **RGBA en HWC** con valores 0–255 (`Uint8ClampedArray`). Hay que:

1. descartar el canal **alfa**
2. normalizar al rango que espera el modelo
3. **transponer de HWC a CHW**
4. construir un `Float32Array` con el shape declarado

Cuatro oportunidades de equivocarse — de ahí la prueba de la **imagen 2×2 de colores conocidos**.

**Provider WASM:** el motor de ejecución de ONNX Runtime Web sobre CPU del navegador. Ahí aplicas `sigmoid` a la salida de A y `softmax` a la de B **en JavaScript**, porque los modelos entregan logits.

### 🔴 Backpressure

La inferencia es más lenta que el frame loop. Si lanzas una inferencia por frame, encolas promesas más rápido de lo que se resuelven y la app se ahoga.

**Solución:** un **candado** (`if (procesando) return;`) o una política de **"solo el frame más reciente"** — descartas los intermedios y procesas el último cuando quedas libre. **Nunca acumulas.**

### Nitidez: varianza del Laplaciano

El Laplaciano resalta bordes; una imagen enfocada tiene alta varianza, una borrosa la tiene baja. **Pero el valor absoluto depende de cámara, resolución, iluminación, tamaño de la ROI y compresión.** Un umbral copiado de un tutorial rechazará capturas válidas o aceptará imágenes inservibles. **Se calibra con capturas del dispositivo real.**

### Capacitor

Empaqueta la app web en un proyecto nativo Android. `npx cap sync` copia el build web y las dependencias nativas al proyecto nativo.

### 🔴 Qué demuestra un teléfono real que `ionic serve` no

- **Permisos reales** del sistema operativo, y el flujo cuando el usuario los **deniega**
- **Cámara trasera** y su selección
- **Lifecycle del WebView**: qué pasa al minimizar y volver
- **Orientación** y rotación
- **Assets offline** (modo avión): los `.onnx` y OpenCV.js deben estar **empaquetados**, no descargados de un CDN
- **Memoria sostenida** durante diez minutos
- **Rendimiento táctil** y controles accesibles
- Que el **build de Capacitor** efectivamente instala y corre

En el escritorio tienes CPU de sobra, permisos ya concedidos y red siempre disponible: es un entorno mentiroso.

### Cuatro cosas que NO hay que mezclar

| Dimensión | Métrica |
|---|---|
| **Calidad de entrada** | Nitidez (varianza del Laplaciano), luz |
| **Calidad del modelo** | macro-F1, PR-AUC, matriz |
| **Rendimiento** | FPS, latencia por etapa, memoria |
| **Resultado de producto** | Tasa de aciertos extremo a extremo, avisos falsos |

---

## 19. Versiones y reproducibilidad 🔴

### Por qué fijar el stack tecnológico

Python, TensorFlow, Keras, conversores y runtimes evolucionan. **Un proyecto puede dejar de ejecutar aunque el código no cambie.** El profesor: hay sistemas inteligentes en producción corriendo sobre Ubuntu 18 que no se pueden mover porque las librerías cambiaron o dejaron de tener mantención. Trabajar en frontera te deja **amarrado a versiones específicas** que después se deprecan.

**Qué registrar:**

```text
versión de Python
dependencias exactas (requirements.txt con versiones fijas)
versión del dataset o manifiesto
seed
arquitectura e hiperparámetros
hash del modelo
contrato de entrada/salida
Git SHA
```

### Migración escalonada

El caso que contó: una aplicación que funcionaba en Ubuntu 20 dejó de funcionar al saltar a Ubuntu 24. La solución no fue reescribir nada: **compilar la versión de Python original (3.9) para la nueva plataforma**, lo que rehabilitó las librerías del proyecto.

**El procedimiento correcto:**

1. reproduce primero el **entorno original**
2. agrega **pruebas que describan el comportamiento actual**
3. migra por **versiones intermedias**, no de la más vieja a la más nueva
4. corrige deprecaciones **en grupos pequeños**
5. compara resultados **en cada paso**

Saltar directo a la última versión mezcla demasiadas causas de fallo y no puedes aislar ninguna.

---

## 20. 🔴 Qué evalúa el profesor en la demo

De la clase del 14 de agosto, textual en intención:

1. **No es una presentación, es un demo.** Un video para mostrar a los compañeros lo que hicieron.
2. **Va a revisar que funcione en tu teléfono.** Dispositivo real.
3. **Va a mirar algo de código** para verificar que integraste los modelos de verdad y **no estás hardcodeando resultados**.
4. **No espera alta eficiencia.** En tres meses no se entrena un modelo de alta eficiencia — un modelo productivo toma un mes 7×24 en GPU. El foco es **el flujo de trabajo presentado como producto**.

### Qué evidencia demuestra una integración real y no hardcodeada

- cámara o imagen **real**, no una imagen del dataset
- inferencia con los modelos **efectivamente cargados** (sesión creada, tiempo de carga visible)
- **resultado variable** al cambiar la entrada
- **trazas separadas de A y B**: P(monster), umbral, decisión, y solo entonces P(sabor)
- ausencia de valores fijos en el código
- versión y hash del artefacto mostrados en pantalla


---

## 21. 🔴 Protocolo para responder un caso oral (2 minutos)

**No recites definiciones aisladas.** Responde siempre en este orden:

| Tramo | Qué dices |
|---|---|
| **0–20 s · Problema** | Qué tarea es, qué clase importa y **cuánto cuesta el error** |
| **20–50 s · Evidencia** | Cita la curva, la matriz, la métrica pertinente y la **comparación con el baseline** |
| **50–80 s · Diagnóstico** | Separa las cuatro capas: **dato · umbral · modelo · despliegue** |
| **80–110 s · Acción** | Una intervención **medible**, usando validation, sin mirar test |
| **110–120 s · Criterio** | Cómo sabrás si mejoró **y qué limitación queda** |

### Plantilla verbal

```text
Observo...
Esto significa para el producto...
Las causas probables son...
Primero comprobaría...
Después probaría...
Lo evaluaría en validation con...
Mantendría test cerrado porque...
```

### Las cuatro capas del diagnóstico

Ante cualquier caso mañoso, recórrelas en voz alta:

1. **Dato** — ¿pocas imágenes, poca variedad, etiquetas malas, leakage, dominio distinto?
2. **Umbral** — ¿el modelo distingue bien pero estamos decidiendo mal?
3. **Modelo** — ¿capacidad insuficiente, sobreajuste, arquitectura inadecuada?
4. **Despliegue** — ¿BGR/RGB, HWC/CHW, normalización distinta, opset, latencia?

### Ejemplo modelo

> "El Modelo A tiene recall alto pero precision baja. No concluiría que está listo, porque muchas no-Monster llegan al Modelo B y aumentan los falsos avisos y el costo de cómputo. Revisaría los negativos difíciles y calibraría el umbral en validation, manteniendo test cerrado. Aprobaría la acción si la precision sube sin bajar del recall mínimo comercial y si el pipeline reduce las llamadas innecesarias a B."

---

## 22. Casos resueltos

### Caso 1 — accuracy 95 %, recall de Monster 0 %
**Diagnóstico:** el modelo aprovecha el desbalance y siempre predice la clase mayoritaria; no le gana al baseline.
**Riesgo:** el producto nunca detecta el objeto importante.
**Acción:** revisar matriz, labels y diversidad; evaluar PR-AUC y F1 por clase; probar class weights o más datos representativos **solo en train**; elegir umbral en validation.

### Caso 2 — Modelo A con recall 0.95 y precision 0.40
**Lectura:** encuentra casi todas las Monster, pero **muchos negativos pasan a B**.
**Riesgo:** mayor latencia, cómputo desperdiciado y falsas alarmas; el reporte comercial se contamina.
**Acción:** inspeccionar los falsos positivos buscando un patrón común, agregar **negativos difíciles** al train y probar otro umbral en validation. No tocar test.

### Caso 3 — train mejora y validation empeora
**Diagnóstico:** overfitting probable.
**Acción:** revisar duplicados y leakage **primero**, luego aumentar variedad, augmentation, regularización, early stopping o reducir capacidad. **No asumir que más épocas ayudarán.**

### Caso 4 — train y validation se quedan cerca del azar
**Diagnóstico:** NO es el patrón de overfitting. Puede haber labels malas, preprocessing incorrecto, loss/salida incompatible, LR absurdo, datos sin señal o modelo insuficiente.
**Acción:** **overfit intencional de un batch pequeño**. Si ni siquiera memoriza 8 imágenes, el pipeline de entrenamiento está roto.

### Caso 5 — Python acierta y Ionic falla
**Diagnóstico probable:** **contrato distinto**, no un modelo malo.
**Comprobar:** RGB/RGBA, HWC/CHW, resize e interpolación, normalización, logits vs. softmax, orden de labels, nombres de input/output y umbral.

### Caso 6 — el tercer modelo funciona aislado pero no en la app
**Diagnóstico:** error **aguas arriba**.
**Acción:** guardar y revisar la ROI real que entrega el paso anterior; medir tasa de paso y calidad por etapa.

### Caso 7 — 98 % en test y falla con una foto del celular
**Diagnóstico:** test no representativo, leakage o **domain shift**.
**Acción:** crear un conjunto independiente con dispositivos, fondos y luces reales. **No** mezclar esas imágenes retrospectivamente y seguir llamando "final" al mismo test.

### Caso 8 — ROC-AUC alta pero matriz operativa mala
**Diagnóstico:** el AUC resume la capacidad de **ordenar** casos a través de muchos umbrales; no garantiza que el umbral actual tenga un equilibrio útil.
**Acción:** elegir el umbral en validation según el costo de FP y FN; después reportar la matriz final en test.

### Caso 9 — accuracy estable pero la loss empeora
**Lectura:** los aciertos se mantienen mientras el modelo se vuelve **más confiado en sus errores**. Accuracy cuenta correcto/incorrecto; la loss también refleja la **confianza**.

### Caso 10 — errores acumulados en el pipeline
`0.90 × 0.80 × 0.85 = 61.2 %`. Tres modelos razonables → producto mediocre. **Medir cada etapa y el flujo completo.**

### Caso 11 — Mango Loco con recall cero
**Acción completa:** inspeccionar matriz y los errores concretos; verificar **etiquetas**; contar cantidad y **variedad** de ejemplos de Mango; buscar **leakage** por producto; si los datos son representativos probar class weights, si falta variedad recolectar más. Medir **macro-F1 y recall de Mango en validation**, con test cerrado. Aprobar solo si Mango sube sin que Original y Ultra White caigan.

---

## 23. Ejercicios de cálculo

### Ejercicio 1

```text
Monster:  TP=36, FP=9, FN=4, TN=51

accuracy  = (36 + 51) / 100 = 0.87
precision = 36 / (36 + 9)   = 0.80
recall    = 36 / (36 + 4)   = 0.90
F1        = 2 · 0.80 · 0.90 / 1.70 ≈ 0.847
```

**Lectura:** encuentra el 90 % de las Monster, pero **una de cada cinco alertas es falsa**.

### Ejercicio 2 — el efecto del umbral de A sobre B

```text
Modelo A procesa 1.000 frames. Acepta 300, pero solo 120 contienen Monster.
De las 700 rechazadas, 10 sí contenían Monster.

TP=120, FP=180, FN=10, TN=690

precision = 120 / 300 = 0.40
recall    = 120 / 130 ≈ 0.923
```

**Interpretación:** conserva un recall alto, pero **llama al Modelo B 180 veces innecesariamente**. Eso es latencia, batería y 180 oportunidades de generar un aviso falso.

### Ejercicio 3 — matriz de sabores

```text
                 pred mango  pred original  pred white
real mango             8            2            0
real original          1           18            1
real white             0            3            7

Mango:    P=8/9=0.889   R=8/10=0.800   F1≈0.842
Original: P=18/23≈0.783 R=18/20=0.900  F1≈0.837
White:    P=7/8=0.875   R=7/10=0.700   F1≈0.778

macro-F1 ≈ (0.842 + 0.837 + 0.778) / 3 ≈ 0.819
accuracy = (8+18+7)/40 = 0.825
```

---

## 24. 🔴 Las 30 preguntas del temario, respondidas

**1. ¿Por qué el código debe vivir en scripts aunque entrenes en EC2?**
Porque EC2 debe ejecutar exactamente una versión clonable, revisable y reproducible; la máquina remota no puede convertirse en la única copia del proyecto.

**2. ¿Qué diferencia hay entre descargar, preparar y entrenar?**
Descargar obtiene los originales; preparar valida, normaliza y divide; entrenar ajusta pesos usando únicamente datos ya preparados.

**3. ¿Por qué TensorFlow usa normalmente N×H×W×C?**
N,H,W,C = batch, alto, ancho y canales; es el layout `channels_last` habitual de Keras (históricamente favorable a CPU), aunque otros runtimes —ONNX, PyTorch— usan NCHW.

**4. ¿Qué registra GradientTape?**
Las operaciones ejecutadas dentro de su contexto que conectan las variables entrenables con la pérdida, necesarias para la diferenciación automática.

**5. ¿Por qué una loss con `from_logits=True` no necesita softmax en el modelo?**
Porque la pérdida aplica internamente la transformación numéricamente estable desde logits. Si el modelo agregara softmax, el contrato debe cambiar a `from_logits=False`.

**6. ¿Por qué el mismo producto no debe aparecer en train y test?**
Porque el modelo podría reconocer la sesión, el fondo o esa lata específica, y el test dejaría de representar un caso realmente nuevo.

**7. ¿Por qué el Modelo A necesita PR-AUC además de accuracy?**
Porque con muchos negativos la accuracy puede ser alta ignorando por completo la clase Monster; PR-AUC estudia el compromiso precision-recall de la clase positiva a distintos umbrales.

**8. ¿Cómo afecta el umbral de A a las llamadas y errores de B?**
Un umbral bajo acepta más ROI: aumenta recall y llamadas a B, pero suele aumentar los falsos positivos que B convertirá en un sabor inventado. Uno alto hace lo contrario y pierde Monster reales.

**9. ¿Por qué macro-F1 importa en el clasificador de sabores?**
Porque promedia el F1 dando el mismo peso a los tres sabores y evita que Original o Ultra White oculten el fracaso de Mango Loco.

**10. ¿Cuándo usarías class weights y cuándo recopilarías más datos?**
Class weights cuando hay frecuencia desigual **pero los datos son representativos**; más datos cuando falta variedad, productos, fondos, cámaras o ejemplos reales.

**11. ¿Por qué SMOTE antes del split contamina test?**
Porque crea puntos sintéticos usando información antes de aislar test, así que test deja de ser independiente. Cualquier resampling se aplica solo a train, después del split.

**12. ¿Por qué Optuna nunca debe mirar test?**
Porque seleccionaría configuraciones adaptadas al examen final (sesgo de selección) y su métrica dejaría de ser una estimación imparcial.

**13. ¿Qué puede revelar Grad-CAM?**
Regiones influyentes para una clase y posibles atajos como fondos, manos o marcas de agua; no prueba causalidad ni constituye detección.

**14. ¿Qué metadatos necesita el consumidor para usar ambos modelos?**
Shape y layout, dtype, orden de color, rango/normalización, clases y su orden, tipo de salida (logits o probabilidades), umbral de A, nombres de entradas/salidas, y versión + hash.

**15. ¿Por qué una ROI no equivale a detección de objetos?**
Porque una ROI fue seleccionada por una regla o una persona; un detector aprende a **proponer coordenadas y clases** automáticamente.

**16. ¿Qué debe probarse en EC2 si allí no hay cámara?**
Descarga, preparación, entrenamiento, evaluación headless, recarga del modelo, inferencia con imagen y video, hashes y empaquetado. La cámara se prueba local.

**17. ¿Qué diferencia existe entre un artefacto `.keras` y uno `.onnx`?**
`.keras` es el artefacto canónico de entrenamiento; `.onnx` es una conversión portable para inferencia que debe compararse numéricamente contra el original.

**18. ¿Qué archivos nunca deberían entrar a Git?**
Credenciales, dataset, cachés, entornos virtuales, `node_modules`, builds, artefactos grandes no gestionados y evidencia con datos sensibles.

**19. ¿Qué resultado comercial produce el pipeline?**
Para una ROI elegida: un rechazo `no_monster`, o la presencia de Monster con su sabor, acompañado de confianza, latencia, versión y limitaciones.

**20. ¿Qué acción tomarías si Mango Loco tiene recall cero?**
Inspeccionar matriz y errores, etiquetas, cantidad y variedad, y posible leakage; recolectar datos o corregir el problema y medir en validation, sin abrir test.

**21. ¿Qué contienen el grafo, los nodos y los initializers de ONNX?**
El grafo define el flujo; los nodos son las operaciones; los initializers contienen los pesos y sesgos ya aprendidos.

**22. ¿Por qué un opset más alto no es automáticamente mejor?**
Porque el conversor y los runtimes pueden no soportar igual sus operadores; se elige el opset común probado, no el número máximo.

**23. ¿Cómo detectarías una confusión NHWC/NCHW?**
Inspeccionando shape, metadata y el grafo en Netron, y usando una imagen de colores conocidos; una transpose ausente produce tensores con el mismo total de elementos pero orden falso.

**24. ¿Qué debe contener un reporte de equivalencia Keras/ONNX?**
Versiones, inputs, imágenes usadas, tolerancias, error máximo y medio, logits, clases, umbral, discrepancias y una decisión explícita de aprobación.

**25. ¿Por qué `onnx.checker` no demuestra equivalencia numérica?**
Porque valida estructura y operadores, no compara las salidas contra Keras.

**26. ¿Por qué las sesiones ONNX se cargan una sola vez en Ionic?**
Porque crearlas carga y compila el grafo y reserva memoria; repetirlo por frame destruye la latencia y puede agotar los recursos.

**27. ¿Qué ocurre si creas `cv.Mat` por frame y no ejecutas `delete()`?**
La memoria WASM crece en cada frame aunque el garbage collector de JavaScript funcione, hasta degradar o cerrar la aplicación.

**28. ¿Cómo evitas acumular inferencias más rápido que los frames procesables?**
Con backpressure: un candado o una política de "solo el frame más reciente" que evita iniciar otra inferencia mientras la anterior sigue activa.

**29. ¿Por qué los umbrales de nitidez del ejemplo deben calibrarse?**
Porque la varianza del Laplaciano cambia con la cámara, la resolución, la luz y el tamaño de la ROI; un número copiado puede rechazar casos válidos o aceptar imágenes inútiles.

**30. ¿Qué demostrarías en un teléfono real que no demuestra `ionic serve`?**
Permisos reales, cámara trasera, lifecycle del WebView, orientación, assets offline, memoria sostenida, rendimiento táctil y el build de Capacitor instalado y corriendo.

---

## 25. Simulacro de la guía (20 preguntas)

Intenta responder sin mirar; las respuestas van después.

1. ¿Por qué accuracy puede engañar?
2. ¿Qué diferencia hay entre precision y recall?
3. ¿Qué indica que train loss baje y validation loss suba?
4. ¿Por qué validation puede rendir un poco mejor que train?
5. ¿Por qué test se abre una sola vez?
6. ¿Qué ventaja tiene dividir un problema en modelos especializados?
7. ¿Qué contrato debe mantener un modelo reemplazable?
8. ¿Qué costo tiene ejecutar inferencia en el cliente?
9. ¿ONNX protege de verdad los pesos?
10. ¿Por qué `onnx.checker` no basta?
11. ¿Qué diferencia hay entre `.keras` y `.onnx`?
12. ¿Por qué MobileNetV3 preentrenada ayuda con pocos datos?
13. ¿Qué hace un trial de Optuna?
14. ¿Por qué Optuna no usa test?
15. ¿Qué revisarías si una foto real falla y las del dataset funcionan?
16. ¿Qué métrica usarías para sabores desbalanceados?
17. ¿Cómo afecta el umbral de A al Modelo B?
18. ¿Por qué construir primero el pipeline secuencial?
19. ¿Qué evidencia demuestra una integración real y no hardcodeada?
20. ¿Qué diferencia hay entre eficacia y eficiencia?

### Respuestas cortas

1. Porque una clase mayoritaria puede dominar el total y ocultar un recall cero en una clase importante.
2. Precision mide cuántas predicciones positivas son correctas; recall mide cuántos positivos reales fueron encontrados.
3. Overfitting probable.
4. Dropout y augmentation dificultan train; validation corre sin ellos, en modo evaluación.
5. Para no adaptar decisiones al conjunto que debe estimar la generalización final.
6. Menor complejidad por tarea, diagnóstico por etapa, reemplazo independiente y menor exigencia de cómputo en el cliente.
7. Shape/layout, dtype, preprocessing, tipo de salida, labels y orden, umbral, nombres de I/O, versión y hash.
8. Batería, calor, RAM, heterogeneidad de dispositivos y exposición del modelo.
9. **No.** Es portable e inspeccionable; no es cifrado.
10. Solo valida estructura, no equivalencia de predicciones.
11. `.keras` es el artefacto canónico de entrenamiento; `.onnx` es un artefacto portable de inferencia.
12. Reutiliza representaciones visuales aprendidas con muchísimos datos, así solo tienes que entrenar la cabeza.
13. Evalúa una combinación concreta de hiperparámetros contra validation.
14. Porque contaminaría la estimación final (sesgo de selección).
15. Dominio, cámara, luz, preprocessing, leakage y representatividad del test.
16. Macro-F1 y métricas por clase, además de la matriz de confusión.
17. Umbral bajo → más llamadas a B, más recall y más FP; umbral alto → lo contrario.
18. Para validar la lógica y medir antes de agregar concurrencia.
19. Cámara o imagen real, modelos efectivamente cargados, resultado variable, trazas de A y B y ausencia de valores fijos.
20. Eficacia es lograr el resultado; eficiencia es lograrlo con recursos y tiempo razonables.

---

## 26. Flashcards

| # | Pregunta | Respuesta |
|---|---|---|
| 1 | ¿Qué aprende la red? | Pesos que reducen una loss, según los datos y el diseño |
| 2 | ¿Qué es un logit? | Salida numérica sin normalizar, antes de sigmoid/softmax |
| 3 | ¿Qué es una época? | Una pasada completa por train |
| 4 | ¿Qué es un batch? | Subconjunto usado para una actualización de pesos |
| 5 | ¿Qué es generalizar? | Rendir en casos nuevos del dominio objetivo |
| 6 | ¿Qué es leakage? | Información de validation/test influye en el entrenamiento |
| 7 | ¿Qué es overfitting? | Buen train y mal desempeño en datos no vistos |
| 8 | ¿Qué es underfitting? | El patrón útil no se aprende ni en train |
| 9 | ¿Qué mide precision? | Confiabilidad de una predicción positiva |
| 10 | ¿Qué mide recall? | Cobertura de los positivos reales |
| 11 | ¿Qué equilibra F1? | Precision y recall (media armónica) |
| 12 | ¿Por qué macro-F1? | Cada clase pesa igual |
| 13 | ¿Qué cambia un umbral? | El compromiso FN/FP y el comportamiento del pipeline |
| 14 | ¿Qué es un pipeline? | Secuencia orquestada de pasos y modelos |
| 15 | ¿Qué es una ROI? | Región seleccionada para analizar; **no es un detector** |
| 16 | ¿Qué es transfer learning? | Reutilizar representaciones aprendidas |
| 17 | ¿Qué es fine-tuning? | Ajustar parte de una red preentrenada con LR pequeño |
| 18 | ¿Qué es ONNX? | Formato de grafo portable para inferencia |
| 19 | ¿Qué es un opset? | Versión del conjunto de operadores ONNX |
| 20 | ¿Qué es equivalencia? | Resultados Keras/ONNX suficientemente iguales dentro de una tolerancia |
| 21 | ¿Qué es un trial? | Una combinación de hiperparámetros evaluada |
| 22 | ¿Qué es domain shift? | Datos reales distintos de la distribución de train |
| 23 | ¿Qué es backpressure? | No producir inferencias más rápido de lo procesable |
| 24 | ¿Qué es reproducibilidad? | Reconstruir el resultado con versiones y datos declarados |
| 25 | ¿Qué es un contrato de modelo? | Acuerdo explícito de entrada, salida y procesamiento |
| 26 | ¿Qué son los initializers de ONNX? | Los pesos y sesgos ya aprendidos |
| 27 | ¿Qué es GAP? | Global Average Pooling: resume cada canal en un valor |
| 28 | ¿Qué es el router? | El `if` sobre el umbral que decide si corre B |
| 29 | ¿Qué es el baseline de clase mayoritaria? | Predecir siempre la clase más frecuente; el piso que hay que superar |
| 30 | ¿Qué es la propagación de errores? | El éxito extremo a extremo es el producto de los éxitos por etapa |

---

## 27. 🔴 Hoja de emergencia (10 minutos)

```text
 1. Accuracy sola no basta; siempre compárala con el baseline de clase mayoritaria.
 2. precision = TP/(TP+FP)      recall = TP/(TP+FN)      F1 = 2PR/(P+R)
 3. Train decide pesos; validation decide diseño y umbral; test estima al final, UNA vez.
 4. Train mejora y validation empeora -> overfitting probable.
 5. Ambos cerca del azar -> revisar datos, pipeline y optimización (overfit de un batch).
 6. Primero auditar el dataset; el 90 % de las veces el problema está ahí.
 7. Modelos pequeños + router = modularidad, diagnóstico por etapa y cómputo en cliente.
 8. Umbral bajo -> más recall, más FP, más llamadas a B. Alto -> al revés.
 9. ONNX = portabilidad. NO es seguridad NI garantía de equivalencia numérica.
10. .keras es canónico; .onnx es portable y debe verificarse contra el canónico.
11. Una ROI no es detección: alguien eligió el recorte.
12. B nunca puede decir "no es Monster": el softmax reparte el 100 % entre los 3 sabores.
13. Sesión ONNX una sola vez; cv.Mat con delete(); backpressure en el frame loop.
14. Toda respuesta termina con una acción medible y un criterio de éxito.
```

---

## 28. Explicación del proyecto en cinco minutos

**Minuto 1 — necesidad.** El producto analiza una región de la cámara y decide si contiene una Monster; si la contiene, clasifica uno de tres sabores. Es **clasificación encadenada sobre una ROI**, no detección completa de estanterías. Uso comercial: auditar surtido y quiebre de stock en góndola.

**Minuto 2 — datos.** El subconjunto se genera por código, con seed, manifiestos con hash y splits separados **por producto/sesión** para evitar leakage. Validation sirve para decisiones; test se protege para la evaluación final.

**Minuto 3 — modelos.** Modelo A filtra presencia con un logit y un umbral calibrado en validation. Modelo B clasifica sabor **solo si A acepta**. Cada uno tiene sus métricas propias (PR-AUC para A, macro-F1 para B) y su contrato.

**Minuto 4 — despliegue.** Keras es la referencia de entrenamiento. ONNX es la copia portable **verificada por un reporte de equivalencia**. Ionic captura la cámara, prepara la imagen, ejecuta ONNX Runtime Web y muestra el estado. El cómputo va en el cliente por escalabilidad y privacidad.

**Minuto 5 — límites y mejora.** El rendimiento depende del dominio del dataset, del recorte de la ROI, de la luz, la cámara y el umbral. No detecta latas automáticamente, no cuenta unidades y no generaliza a sabores no entrenados. La siguiente mejora se decide mirando errores por clase y el comportamiento del pipeline, **no solo la accuracy**.

---

## 29. Plan de estudio hasta el jueves 20

### Lunes 17 — métricas y diagnóstico · 90 min
1. Leer §3, §4, §5 y §9.
2. Rehacer los tres ejercicios de §23 sin mirar.
3. Explicar en voz alta overfitting, underfitting y leakage.
4. Responder los casos 1 a 4 de §22 en menos de dos minutos cada uno.

> **Resultado esperado:** interpretar una curva o una matriz sin empezar por "subir épocas".

### Martes 18 — arquitectura y despliegue · 90 min
1. Leer §8, §11, §12, §15, §16, §17 y §19.
2. **Dibujar de memoria** el pipeline cámara → ROI → A → umbral → B.
3. Explicar cliente, servidor e híbrido con el argumento de los 160 GB.
4. Explicar ONNX y cinco fallos de contrato.
5. Abrir el proyecto y localizar dónde se prepara una imagen y dónde se decide llamar al Modelo B.

> **Resultado esperado:** defender por qué la solución está modularizada.

### Miércoles 19 — simulacro · 120 min
1. Contestar las 30 preguntas de §24 sin apuntes.
2. Contestar las 20 de §25.
3. Resolver dos casos orales con el protocolo de §21, cronometrados.
4. Revisar **solo los errores**.
5. Explicar el proyecto completo en cinco minutos (§28).
6. Preparar una hoja manuscrita con las fórmulas y las cuatro capas del diagnóstico.

> **Resultado esperado:** detectar rápidamente qué evidencia falta antes de afirmar una causa.

### Jueves 20 — repaso corto · 30-40 min
1. Flashcards 1 a 30.
2. Fórmulas de precision, recall y F1.
3. Tres diferencias clave: train/validation/test · Keras/ONNX · cliente/servidor.
4. La hoja de emergencia (§27).
5. **No abrir un tema nuevo a última hora.**

---

## 30. Anexo: correcciones a la transcripción automática

La transcripción es automática y contiene errores de reconocimiento. Los relevantes:

| Aparece como | Es realmente |
|---|---|
| `Mb3` | **MobileNetV3** |
| `jacodiendo` / `jacodidad` resultados | **hardcodeando / hardcodeado** |
| `cura` | **curva** |
| `una rock contra una materia de confusión` | **curva ROC contra matriz de confusión** |
| `recall infinito` | Broma o error: el recall siempre está entre 0 y 1 |
| `viejo pascual / pascuerdo` | Ruido de transcripción, sin contenido técnico |

### Tres imprecisiones conceptuales de la clase que conviene tener claras

1. **"Validation sobre train es un problema gigante"** → es una **señal a investigar**, no un diagnóstico. Con dropout y augmentation activos en train es un patrón normal.
2. **"Congelar capas ocupa la misma memoria"** → correcto en el sentido de que congelar **no reduce** memoria ni cómputo de inferencia, pero por eso mismo **congelar no es una técnica de reducción**: para eso están arquitectura menor, poda y cuantización.
3. **"ONNX pone una capa de protección"** → ONNX es **portabilidad, no seguridad**. El grafo y los pesos son inspeccionables. La protección real de propiedad intelectual es dejar la parte sensible en el servidor (arquitectura híbrida).

### Prioridad C — entiende la idea, no memorices la anécdota

Tiempos concretos de proyectos industriales, marcas de cámaras, experiencias laborales del profesor, ejemplos de IA universal o computación cuántica, y opiniones sobre lenguajes o frameworks.

---

*Fin de la guía.*
