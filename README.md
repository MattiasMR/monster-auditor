# Monster Auditor

Clasificación encadenada sobre una ROI: primero se decide si hay una lata
Monster, y solo entonces se clasifica el sabor.

```
imagen / video / cámara
        |
        v
   ROI (recorte elegido por una regla o una persona)
        |
        v
   BGR -> RGB  +  resize 224x224      (float32, rango 0..255, layout NHWC)
        |
        v
   MODELO A: 1 logit -> sigmoid -> P(monster)
        |
   P < umbral  ---------------------> "no_monster"   (B no se ejecuta)
        |
   P >= umbral
        v
   MODELO B: 3 logits -> softmax -> mango_loco | original | ultra_white
```

**Esto es clasificación, no detección.** La ROI la elige una regla o una
persona; ningún modelo propone coordenadas.

---

## Estructura

Son 15 archivos `.py`, agrupados por función. **Ninguno sobra**: los diez
primeros son el pipeline, y los cinco restantes son las pruebas, el análisis y
el experimento documentado.

### El pipeline (10 archivos, en orden de ejecución)

| Archivo | Qué hace |
|---|---|
| `config.py` | El contrato: tamaño, semilla, clases y su orden. No tiene lógica |
| `download_dataset.py` | Extrae del ZIP oficial las 2.590 imágenes exactas y verifica cada SHA-256 |
| `prepare.py` | `data/raw` → `data/prepared`, agrupando por pHash para evitar fuga |
| `model.py` | La CNN. Una sola función construye los dos modelos |
| `metrics.py` | Precision, recall, F1, F2, macro-F1, ROC y PR — a mano, sin sklearn |
| `train.py` | Entrena un modelo. Solo carga train y validation |
| `pipeline.py` | La regla A → B: el producto |
| `predict.py` | Consumo con OpenCV: imagen, video o cámara |
| `evaluate.py` | Abre test una sola vez |
| `export_onnx.py` | Exporta a ONNX y verifica equivalencia numérica |

### Verificación y análisis (3)

| Archivo | Qué hace |
|---|---|
| `test_pipeline.py` | Demuestra con un mock que B **no** corre cuando A rechaza |
| `graficos.py` | ROC, PR, curva de umbral, matrices y curvas de entrenamiento |
| `comparar.py` | Evalúa dos modelos sobre el **mismo** conjunto |

### El experimento de los negativos difíciles (2)

| Archivo | Qué hace |
|---|---|
| `agregar_negativos.py` | Añade latas de otras marcas a train y validation (nunca a test) |
| `probar_carpeta.py` | Mide el modelo sobre fotos propias: el domain shift |

### Cómo dependen unos de otros

```
config.py     (nada)          <- la base: solo decisiones
metrics.py    (nada)          <- NumPy puro
     |
     +-- model.py             -> config
     +-- download_dataset.py  -> config
     +-- prepare.py           -> config
     +-- train.py             -> config, metrics, model
     +-- pipeline.py          -> config, metrics
           |
           +-- predict.py       -> pipeline
           +-- test_pipeline.py -> pipeline
           +-- evaluate.py      -> config, metrics, pipeline, train
     +-- export_onnx.py       -> config, metrics
     +-- graficos.py          -> config, metrics, train
```

Sin dependencias circulares. `config.py` y `metrics.py` no importan nada del
proyecto, así que se pueden leer primero y entender solos.

### Carpetas

```
data/
  manifest_fuente.jsonl   LA RECETA: qué 2.590 archivos bajar y su SHA (SÍ va a Git)
  raw/                    la descarga             (no va a Git)
  prepared/               el dataset entrenable   (no va a Git)
negativos_dificiles/      80 latas de otras marcas a 224x224 (SÍ va a Git, 1,2 MB)
artifacts/                modelos, ONNX, reportes y gráficos (no va a Git)
estudiar/                 la documentación
ionic-monster-auditor/    la app web que consume los ONNX
```

Poco más de 1.900 líneas de Python, comentarios incluidos.

---

## Reproducirlo desde cero

Funciona igual en Windows y en un servidor Linux (EC2). La única diferencia son
las rutas del intérprete:

```powershell
# Windows
$py = ".\.venv\Scripts\python.exe"
```

```bash
# Linux / EC2
py=".venv/bin/python"
```

### 0. Entorno

```bash
git clone <tu-repo> monster-auditor && cd monster-auditor
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

### 1. Conseguir el dataset

Kaggle **no permite descargar archivos sueltos sin autenticación** (el endpoint
público por archivo responde 404), así que hay un paso manual: bajar el ZIP
completo una sola vez, por navegador o con la CLI oficial.

```bash
# opción a: navegador
#   https://www.kaggle.com/datasets/chimekchimonides/monster-energy-drink-dataset
#   botón "Download"  ->  monster-energy-drink-dataset.zip  (~17,6 GiB)

# opción b: CLI oficial (necesita ~/.kaggle/kaggle.json)
pip install kaggle
kaggle datasets download -d chimekchimonides/monster-energy-drink-dataset
```

El resto lo hace el script: extrae **solo** las 2.590 imágenes del manifiesto y
verifica cada una por tamaño y SHA-256.

```bash
.venv/bin/python download_dataset.py --desde-zip monster-energy-drink-dataset.zip
```

Si ya tienes `data/raw`, comprueba que es exactamente el subconjunto correcto:

```bash
.venv/bin/python download_dataset.py --verificar
```

La selección **no se sortea**: está congelada en `data/manifest_fuente.jsonl`,
que sí está versionado. El ZIP no se guarda ni entra a Git.

### 2. Preparar

```bash
.venv/bin/python prepare.py
.venv/bin/python agregar_negativos.py negativos_dificiles
```

`prepare.py` agrupa por pHash y manda cada grupo completo a un solo split.
Termina imprimiendo `grupos que cruzan splits: 0`, que es la comprobación que
importa. `agregar_negativos.py` añade las 80 latas de otras marcas **solo a
train y validation**: test no se toca nunca.

### 3. Entrenar

```bash
.venv/bin/python train.py --task presence --epochs 25 --patience 5
.venv/bin/python train.py --task flavor   --epochs 35 --patience 6
```

Solo carga `train` y `validation`. La metadata que produce lleva
`"uso_test": false`.

### 4. Mirar los resultados

```bash
.venv/bin/python graficos.py
```

Deja en `artifacts/graficos/` las curvas de entrenamiento, la ROC, la PR, la
curva de umbral y las matrices de confusión. La explicación de cómo se leen
está en `estudiar/METRICAS_EXPLICADAS.md`.

### 5. Probar el producto

```bash
.venv/bin/python test_pipeline.py          # 4 pruebas, no necesita datos
.venv/bin/python pipeline.py               # carga y contrato
.venv/bin/python predict.py --image foto.jpg --output resultado.jpg
.venv/bin/python probar_carpeta.py fotos_telefono --esperado no_monster
```

### 6. Exportar a ONNX

```bash
.venv/bin/python export_onnx.py
```

Exporta, valida con `onnx.checker` y **compara los logits de Keras contra los
de ONNX Runtime**. Si no son equivalentes, aborta y no publica nada.

### 7. Congelar y abrir test — una sola vez

```bash
.venv/bin/python evaluate.py --confirm-test
```

Antes de esto, anota los hashes, el umbral y los hiperparámetros. Después de
esto **no se reentrena**: si miras test, cambias algo y vuelves a medir, ese
conjunto se convirtió en validation.

### 8. La app

```bash
cd ionic-monster-auditor
npm ci
npm run sync:models      # copia los .onnx y la metadata a src/assets/models
npm start
```

Para abrirla en un teléfono hace falta HTTPS, porque `getUserMedia` exige
contexto seguro:

```bash
npm start -- --ssl --host 0.0.0.0 --disable-host-check
```

### Particularidades de EC2

Una instancia es **headless**: no tiene pantalla ni cámara.

- Todo lo de arriba funciona **salvo** `predict.py --camera` y `cv2.imshow`.
  Para video usa `--no-gui --max-frames N`.
- `graficos.py` ya usa el backend `Agg`, así que no necesita pantalla.
- Lanza los entrenamientos dentro de `tmux` para que sobrevivan a la
  desconexión SSH.
- Al terminar, baja los artefactos y verifica que llegaron íntegros:

```bash
scp -r ec2-user@<host>:~/monster-auditor/artifacts ./artifacts
sha256sum artifacts/presence/model.keras     # compáralo con el de la instancia
```

**La cámara se prueba siempre en local.** EC2 es cómputo remoto, no un sensor.

---

## Las decisiones, y por qué

**El orden de las clases es un contrato.** `config.py` fija
`["no_monster", "monster"]` y `["mango_loco", "original", "ultra_white"]`. El
índice del logit depende de ese orden: si un archivo cree que `monster` es la
clase 0 y otro que es la 1, todas las métricas se leen al revés.

**La selección del dataset está congelada, no sorteada.** La primera versión del
proyecto la recalculaba con una semilla en cada ejecución; al cambiar el código
de selección, el 53 % del dataset cambió sin que nadie lo notara.
`data/manifest_fuente.jsonl` elimina esa clase de error: la receta es un archivo
versionado con el SHA-256 de cada imagen.

**La normalización vive dentro del modelo.** La capa `Rescaling(1/255)` es la
primera del grafo, así que quien consuma el modelo entrega píxeles `0..255` y no
divide por 255. Si dividiera, la división ocurriría dos veces
(`255/255/255 = 0.0039`). Como el `Rescaling` se exporta dentro del `.onnx`, la
regla vale igual en Python y en la web.

**Los modelos devuelven logits, no probabilidades.** La loss se configura con
`from_logits=True` y aplica ella misma sigmoid o softmax, de forma
numéricamente estable. Es un contrato de dos partes: si algún día se le agrega
softmax al modelo, hay que cambiar la loss a `from_logits=False`.

**Un logit y sigmoid para A; tres logits y softmax para B.** Softmax sobre un
solo valor siempre daría 1. Y al revés: como softmax reparte el 100 % entre los
tres sabores, **B nunca puede decir "esto no es un Monster"**. Por eso existe A.

**El umbral no es 0.5.** Se elige en validation maximizando **F2**, que pesa el
recall cuatro veces más que la precision: perder una lata real impide que B se
ejecute y ese error es irrecuperable, mientras que un falso positivo solo cuesta
una llamada de más. Nunca se ajusta mirando test.

**El split se decide por grupo, no por imagen.** Dos archivos distintos pueden
ser la misma foto recomprimida o la misma escena con segundos de diferencia. Se
agrupan por **pHash** y el grupo entero va a un solo split. Si un grupo mezcla
el `train` y el `val` remotos, se descarta.

**El `val` de Kaggle se reserva como test local**, y nunca se usa para elegir
arquitectura, hiperparámetros ni umbral.

**Se reportan dos probabilidades separadas**, `P(monster)` y
`P(sabor | monster)`, nunca una sola mezclada.

---

## Resultados

Todas las cifras provienen de `artifacts/`; ninguna es de ejemplo.

### Validation

| | Modelo A | Modelo B |
|---|---:|---:|
| Ejemplos | 388 | 99 |
| Accuracy | 0,9021 | 0,9596 |
| Baseline de clase mayoritaria | 0,6804 | 0,4545 |
| Precision / Recall | 0,7945 / 0,9355 | — |
| PR-AUC | 0,8333 | — |
| Macro-F1 | — | 0,9614 |
| Umbral elegido | 0,306490 | — |

### Test — abierto una sola vez, el 19-08-2026

| | Modelo A | Modelo B |
|---|---:|---:|
| Ejemplos | 298 | 30 |
| Accuracy | 0,9128 | 0,8667 |
| Baseline de clase mayoritaria | 0,6644 | 0,3333 |
| Precision / Recall | 0,8491 / 0,9000 | — |
| PR-AUC | 0,9374 | — |
| Macro-F1 | — | 0,8624 |
| Matriz | `[[182,16],[10,90]]` | `[[10,0,0],[0,9,1],[1,2,7]]` |

### El pipeline completo

```
aceptación de A            0,8000     24 de 30 Monsters reales pasaron el filtro
accuracy de sabor si pasa  0,9167
                           ------
accuracy punta a punta     0,7333  =  0,8000 x 0,9167
```

Dos modelos de 0,91 y 0,87 forman un producto de 0,73: los errores del Modelo A
son irrecuperables porque el Modelo B nunca ve esos casos.

> El PR-AUC de test (0,9374) es **mayor** que el de validation (0,8333) porque
> los negativos difíciles se añadieron solo a train y validation, nunca a test.
> Validation es hoy más exigente que test, así que **los dos números no son
> comparables entre sí**.

### Equivalencia Keras ↔ ONNX

Error absoluto máximo `4,77e-07` (presencia) y `5,96e-07` (sabor), con acuerdo
de decisión `1,00` sobre 12 imágenes de validation.

---

## Límites declarados

- Clasifica una ROI; **no detecta** latas ni propone coordenadas.
- **El Modelo A no distingue Monster de otras latas.** Medido: sobre 17 fotos
  reales sin ninguna Monster acepta 17 de 17, con probabilidad promedio 0,9455.
  Los negativos originales del dataset no contienen ni una sola lata, así que el
  modelo aprendió "producto en primer plano" en vez de "Monster". El experimento
  completo, con su curva dosis-respuesta, está en
  `estudiar/EXPERIMENTO_NEGATIVOS.md`.
- B solo conoce tres sabores; cualquier otra variedad será **forzada** a una de
  las tres, porque no hay clase "otro".
- Los modelos son CNN pequeñas (~23.600 parámetros) entrenadas desde cero, sin
  transfer learning.
- El test de sabor tiene 30 imágenes porque el dataset publicado solo trae 10
  por sabor en su split de validación, y se reservó completo. Con ese tamaño, un
  solo error mueve 3,3 puntos.
- La app es web funcional; no hay proyecto Android con Capacitor.
- El rendimiento depende del dominio del dataset, del recorte, de la luz y de la
  cámara. Una foto real de teléfono es un dominio distinto al del dataset.

---

## Documentación

En `estudiar/`:

| Archivo | Qué es |
|---|---|
| `TEORIA_DESDE_CERO.md` | Desde qué es un hash hasta ONNX, Ionic y Optuna |
| `METRICAS_EXPLICADAS.md` | Precision, recall, F1, F2, macro-F1, ROC-AUC, PR-AUC y las curvas |
| `GUIA_SIMPLE_EXPLICADA.md` | Este proyecto, archivo por archivo |
| `ESTADO_ACTUAL.md` | Estado real, límites y números para la defensa |
| `EXPERIMENTO_NEGATIVOS.md` | El experimento de los negativos difíciles |
| `GUIA_MAESTRA_EXAMEN_20260820.md` | La materia del ramo y las preguntas |

---

## Dónde está cada cosa

| Pregunta | Archivo | Dónde exactamente |
|---|---|---|
| ¿Dónde está definida la **arquitectura**? | `model.py` | `build_cnn()` — las 9 capas |
| ¿Dónde **vive el modelo entrenado**? | `artifacts/presence/model.keras` | y `artifacts/flavor/model.keras` |
| ¿Dónde se **entrena**? | `train.py` | `main()` → `modelo.fit(...)` |
| ¿Dónde se define el **orden de las clases**? | `config.py` | `PRESENCE_CLASSES`, `FLAVOR_CLASSES` |
| ¿Dónde se **normaliza** 0..255 → 0..1? | `model.py` | la capa `Rescaling(1/255)`, dentro del modelo |
| ¿Dónde se **elige el umbral**? | `metrics.py` | `choose_threshold()`, invocado desde `train.py` |
| ¿Dónde se **guarda el contrato**? | `train.py` | escribe `artifacts/<tarea>/metadata.json` |
| ¿Dónde se decide **A → B**? | `pipeline.py` | `Pipeline.predecir()` — las 4 líneas centrales |
| ¿Dónde se **carga** el modelo? | `pipeline.py` | `Pipeline.cargar()`, una sola vez |
| ¿Dónde se convierte **BGR → RGB**? | `predict.py` | `analizar()` — `cv2.cvtColor` |
| ¿Dónde se **agrupa por pHash**? | `prepare.py` | `asignar_splits()` |
| ¿Dónde se **abre test**? | `evaluate.py` | `main()`, solo con `--confirm-test` |
| ¿Dónde se **exporta a ONNX**? | `export_onnx.py` | `exportar()` |
| ¿Dónde se **verifica la equivalencia**? | `export_onnx.py` | `verificar()` — compara logits y decisión |
| ¿Dónde se calculan **precision, recall, F1, F2**? | `metrics.py` | `binary_scores()`, `fbeta()` |
| ¿Dónde se calculan **PR-AUC y ROC-AUC**? | `metrics.py` | `pr_auc()`, `roc_auc()` |
| ¿Dónde se **dibujan las curvas**? | `graficos.py` | una función por gráfico |
| ¿Dónde se **demuestra** que B no corre? | `test_pipeline.py` | `test_B_no_se_ejecuta_cuando_A_rechaza` |
| ¿Dónde está la **receta del dataset**? | `data/manifest_fuente.jsonl` | 2.590 rutas con su SHA-256 |
| ¿Dónde está el **contrato que lee la app**? | `artifacts/metadata.json` | lo escribe `export_onnx.py` |

### Orden para leer el código

Sigue el viaje de una imagen. Cada archivo se apoya solo en los anteriores.

| # | Archivo | Líneas | Qué entiendes al terminarlo |
|---|---|---:|---|
| 1 | `config.py` | 31 | Qué es un contrato y por qué el orden de las clases importa |
| 2 | `model.py` | 58 | Dónde vive el modelo: las 9 capas y de dónde salen los 23.649 parámetros |
| 3 | `metrics.py` | 300 | Todas las fórmulas, sin librerías de por medio |
| 4 | `prepare.py` | 194 | De dónde salen las carpetas que Keras carga, y cómo se evita la fuga |
| 5 | `train.py` | 187 | Dónde se entrena, dónde se elige el umbral y qué se guarda |
| 6 | `pipeline.py` | 113 | La regla A → B: el producto |
| 7 | `predict.py` | 124 | Cómo entra una imagen real: BGR, ROI, resize |
| 8 | `evaluate.py` | 127 | Cómo se abre test una sola vez y qué es la propagación de errores |
| 9 | `export_onnx.py` | 151 | Cómo se exporta y por qué no basta con que el archivo exista |
| 10 | `graficos.py` | 200 | De dónde sale cada curva |
| 11 | `test_pipeline.py` | 87 | Cómo se demuestra una afirmación en vez de prometerla |

Los cuatro restantes —`download_dataset.py`, `agregar_negativos.py`,
`comparar.py`, `probar_carpeta.py`— se leen solo si te preguntan por ellos.

**Método:** lee los dos primeros enteros (89 líneas entre los dos). Del tercero
en adelante, lee **solo los docstrings y los nombres de las funciones** en la
primera pasada. Con eso ya sabes dónde vive cada cosa, que es lo que se
pregunta. El detalle línea a línea está en `estudiar/GUIA_SIMPLE_EXPLICADA.md`.

---

## Antes de entregar

Lista de comprobación. Cada punto se verifica con un comando, no con la memoria.

```powershell
# 1. La regla A -> B sigue demostrada
.\.venv\Scripts\python.exe test_pipeline.py            # 4 pruebas OK

# 2. Los modelos cargan y el umbral es el que dice la metadata
.\.venv\Scripts\python.exe pipeline.py                 # umbral 0.306490

# 3. El .keras y el .onnx dan los mismos numeros
.\.venv\Scripts\python.exe export_onnx.py              # acuerdo 1.00

# 4. La app tiene EL MISMO modelo que el .keras
cd ionic-monster-auditor
npm run sync:models
Get-Content src\assets\models\metadata.json | Select-String threshold   # 0.306490
cd ..

# 5. Los graficos existen
.\.venv\Scripts\python.exe graficos.py --test          # 10 archivos en artifacts/graficos

# 6. Tu data/raw es exactamente el subconjunto declarado
.\.venv\Scripts\python.exe download_dataset.py --verificar

# 7. Todo esta en Git
git status --short                                     # sin sorpresas
git log --oneline -1
```

El punto 4 es el que más se olvida: si reentrenas y no reexportas, tu app queda
corriendo un modelo distinto del que dice tu informe.
