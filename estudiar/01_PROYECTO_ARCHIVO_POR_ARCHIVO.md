# Monster Auditor: proyecto de principio a fin

## El problema real

Una foto puede no contener una lata Monster. Si se usa un clasificador de siete
sabores directamente, su salida siempre será uno de los siete aunque la foto
sea Coca-Cola, una persona o una mesa. Por eso el proyecto usa una cascada:

```text
foto o ROI RGB 224x224
         |
         v
Modelo A (binary): P(Monster)
         | >= 0.5
         v
Modelo B (flavor): probabilidades de 7 sabores
         |
         v
sabor de mayor probabilidad
```

No es detección de objetos. La app procesa el frame completo o la ROI que le
entregues; no encuentra una lata ni cuenta varias latas en una góndola.

## Qué carpeta es qué

| Ruta | Rol | ¿Se puede borrar? |
|---|---|---|
| `dataset_original/` | dataset crudo; en EC2 es enlace a la caché de KaggleHub | No; borrarlo rompe la ruta aunque no borra la caché |
| `negativos_dificiles/` | extras tuyos para "no Monster" | No, son datos fuente tuyos |
| `data/` | copia preparada, RGB JPEG y separada | Sí; se regenera con `--clean` |
| `artifacts/` | modelos, métricas, estudio Optuna y ONNX | Sí, pero perderías resultados entrenados |
| `ionic-monster-auditor/` | app móvil/web que consume ONNX | No |
| `estudiar/` | material para entender y defender el trabajo | No |

`dataset_original/` contiene dos árboles originales: `binary_data` para el
modelo A y `data` para las clases de sabor. La preparación toma solo los siete
sabores definidos en `config.py`.

## Lectura de los scripts, en orden

### `config.py`: las decisiones fijas

Centraliza rutas, semilla, tamaño `224×224`, batch `32`, nombres y orden de las
clases. El orden importa: para Modelo B el índice 0 es `mango_loco`, el 1 es
`original`, etc. Ionic usa ese mismo orden desde `metadata.json`.

La semilla 34 hace que el split aleatorio sea repetible: con el mismo dataset y
código, cada imagen vuelve al mismo split. No garantiza igualdad absoluta entre
GPU distintas, pero sí elimina una fuente importante de variación.

### `download_dataset.py`: obtener el origen sin duplicarlo

Llama `kagglehub.dataset_download(...)` sin argumentos opcionales para ser
compatible con la versión instalada en EC2. KaggleHub descarga una vez en
`~/.cache/kagglehub/...`; el script crea `dataset_original/` como enlace a esa
carpeta. No realiza limpieza, no etiqueta datos ni duplica el dataset.

### `prepare_dataset.py`: pasar de datos crudos a datos usables

Este es el puente entre Kaggle y TensorFlow.

1. Lee imágenes de cada carpeta fuente.
2. Para `train`, baraja de forma reproducible y separa 80% train / 20%
   validation.
3. Copia el `val` publicado por Kaggle como test.
4. Abre cada imagen con Pillow, corrige orientación EXIF y redimensiona a
   224×224. Si trae transparencia, la compone sobre blanco; después guarda JPEG
   RGB de tres canales.
5. Si un archivo es ilegible, lo cuenta como omitido. No toca el archivo fuente.

El `--clean` solo borra `data/`. Es necesario porque el dataset preparado es un
resultado derivado: al añadir negativos, cambiar sabores o corregir una imagen,
la forma simple de evitar mezcla de versiones es reconstruirlo entero.

### `model.py`: la CNN

`build_cnn` recibe imágenes de forma `(224, 224, 3)` en RGB. Sus capas son:

1. **Rescaling 1/255:** transforma píxeles 0–255 a 0–1 dentro del modelo.
2. **Conv2D + ReLU:** aprende filtros visuales. Al inicio detectan bordes o
   colores; más adelante combinaciones como logos, texto o silueta de lata.
3. **MaxPooling:** reduce resolución y costo, preservando respuestas fuertes.
4. **GlobalAveragePooling:** resume cada mapa de características en un número,
   con muchos menos parámetros que `Flatten`.
5. **Dropout:** durante train apaga aleatoriamente una fracción de activaciones;
   reduce sobreajuste. En inferencia queda apagado.
6. **Dense final:** sigmoid con una salida para A, o softmax con siete salidas
   para B.

Es una CNN pequeña, elegida para que sea entendible y exportable, no para ganar
un benchmark. Un siguiente paso de calidad sería transfer learning, pero no es
necesario para una entrega funcional.

### `train.py`: aprender pesos sin mirar test

`load_data` carga únicamente `data/<task>/train` o `validation`. Como la
preparación ya estandarizó JPEG RGB, no hace `ignore_errors`: cada época procesa
un número conocido de batches.

`compile_model` usa Adam. A usa `binary_crossentropy` porque hay una etiqueta
0/1 y B usa `sparse_categorical_crossentropy` porque cada imagen tiene un
entero de 0 a 6. En ambos casos el modelo ya entrega probabilidades, por eso no
se usa `from_logits=True`.

`EarlyStopping` observa `val_loss`: si deja de mejorar durante `patience`
épocas, detiene el entrenamiento y restaura los mejores pesos. `ModelCheckpoint`
guarda esos mejores pesos como `model.keras`. Al final se calculan métricas en
validation y se guardan en `metadata.json`.

La opción `--use-best` lee los tres hiperparámetros de
`artifacts/<task>/best_params.json` producido por Optuna; no reusa pesos de los
trials. El modelo final siempre inicia una nueva capacitación.

Antes de entrenar, `runtime.py` lee `--device`. Con `auto` (predeterminado),
TensorFlow usa GPU si la detecta y CPU si no. `gpu` exige una GPU y falla si no
existe; `cpu` la oculta deliberadamente. La EC2 actual es `t3.medium`, por lo
que su salida correcta es `DISPOSITIVO: CPU (auto)`.

### `tune.py`: elegir hiperparámetros

Un **hiperparámetro** se decide antes de entrenar: filtros, dropout y learning
rate. Un **peso** es aprendido por backpropagation. Optuna crea varios trials;
cada trial entrena pesos nuevos con una combinación distinta y devuelve F1 en
validation. El pruner puede cortar trials que van claramente mal. Su base SQLite
permite continuar luego de un corte.

Para A se reporta PR-AUC por época al pruner, pero la puntuación final del trial
es F1 de validation con umbral 0.5. Para B, el pruner ve accuracy por época y
la puntuación final es macro-F1. Test no aparece en este script.

### `evaluate.py`: la caja fuerte de test

Exige el flag explícito `--test`. Carga `data/<task>/test`, evalúa los modelos
finales y crea `artifacts/evaluation.json`. Ese número se usa en el informe; no
se devuelve a Optuna ni se usa para cambiar épocas, datos o arquitectura.

### `export_onnx.py`: Keras hacia la aplicación

Carga ambos `.keras`, los exporta a `artifacts/onnx/*.onnx` y valida su
estructura con `onnx.checker`. También genera `metadata.json`: tamaño, orden de
clases, RGB, rango 0–255, normalización dentro del modelo y umbral binario.

### `ionic-monster-auditor`: inferencia de usuario

`npm run sync:models` copia ONNX y metadata a los assets de Ionic. ONNX Runtime
Web recibe el tensor NHWC `float32 [1,224,224,3]` en RGB 0–255. No se divide
por 255 allí porque la capa `Rescaling` ya viajó dentro de ONNX. Primero corre
A y B solo si A supera 0.5.

## Secuencia defendible en una frase

"Descargué datos fuente, preparé JPEG RGB y separé train/validation/test;
entrené una CNN binaria y otra multiclase; elegí hiperparámetros mirando solo
validation, informé test una vez al final y exporté las mismas transformaciones
junto con los pesos a ONNX para Ionic."
