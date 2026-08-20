# Monster Auditor — versión simple

Clasifica **una imagen completa o una ROI elegida por ti**. No detecta cajas ni
cuenta latas. Primero pregunta si es Monster; si responde sí, clasifica uno de
siete sabores:

`mango_loco`, `original`, `ultra_white`, `ultra_peachy_keen`,
`aussie_lemonade`, `zero_sugar` y `ultra_gold`.

## La idea en 30 segundos

```text
foto -> Modelo A: Monster / no Monster -> Modelo B: 7 sabores (solo si A acepta)
```

Son dos modelos porque el de sabores siempre debe elegir un sabor: no sabe decir
"esto es Coca-Cola". Esa pregunta se la dejamos al Modelo A.

## Por qué ahora hay train, validation y test

Kaggle publicó solo `train` y `val`. Su `val` es una evaluación que el autor
del dataset reservó; en este proyecto la renombramos **test**. Del `train`
original sacamos de forma aleatoria y con semilla 34: 80 % para entrenar y 20 %
para validation.

| Split | Para qué sirve |
|---|---|
| train | aprende los pesos del modelo |
| validation | eliges épocas, filtros, dropout y Optuna |
| test | lo abres al final para informar un resultado honesto |

Si usas test para elegir parámetros, deja de ser un examen final y pasa a ser
otro validation. Por eso `tune.py` nunca lo carga.

## Un solo flujo

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
# En una EC2 nueva. En tu laptop, omite esto si ya existe dataset_original/.
.\.venv\Scripts\python.exe download_dataset.py
.\.venv\Scripts\python.exe prepare_dataset.py --clean

# Baseline simple: primero que funcione.
.\.venv\Scripts\python.exe train.py --task binary
.\.venv\Scripts\python.exe train.py --task flavor

# Opcional: busca mejores parámetros SOLO con validation.
.\.venv\Scripts\python.exe tune.py --task binary --trials 10 --epochs 12
.\.venv\Scripts\python.exe tune.py --task flavor --trials 15 --epochs 15

# Reentrena una vez con los mejores parámetros que guardó Optuna.
.\.venv\Scripts\python.exe train.py --task binary --use-best
.\.venv\Scripts\python.exe train.py --task flavor --use-best

# Solo cuando decidiste que esa es la versión final:
.\.venv\Scripts\python.exe evaluate.py --test
.\.venv\Scripts\python.exe export_onnx.py

cd ionic-monster-auditor
npm ci
npm run sync:models
npm start
```

`download_dataset.py` guarda el origen en la caché de KaggleHub y crea
`dataset_original/` como enlace, sin duplicar el dataset. `dataset_original/`
nunca se modifica. `prepare_dataset.py --clean` borra solo
`data/` y la recrea usando exactamente las siete carpetas elegidas. También
incorpora `negativos_dificiles/` al train/validation binario, si existe. Durante
esa preparación abre cada archivo, aplica la orientación EXIF, lo convierte a
**JPEG RGB de 224×224** y omite solo los archivos que realmente no se pueden
leer. Así el entrenamiento no pierde batches ni muestra "input ran out of data".
Un PNG con paleta y transparencia podía mostrar un `UserWarning` de Pillow en
versiones anteriores del script; no era un error ni detenía el proceso. La
versión actual compone esa transparencia sobre fondo blanco antes de guardar JPEG.

## GPU o CPU

Los comandos eligen **GPU automáticamente** si TensorFlow detecta una; si no,
usan CPU. Al comenzar muestran `DISPOSITIVO: GPU ...` o `DISPOSITIVO: CPU ...`.
Puedes controlar el comportamiento:

```powershell
# Predeterminado: GPU si existe, CPU si no.
.\.venv\Scripts\python.exe train.py --task binary --device auto

# EC2: exige GPU; falla claramente si la AMI/driver no la expone.
.\.venv\Scripts\python.exe train.py --task binary --device gpu

# Prueba intencional en laptop/CPU.
.\.venv\Scripts\python.exe train.py --task binary --device cpu
```

`tune.py`, `evaluate.py` y `export_onnx.py` aceptan el mismo flag. En la EC2
actual `t3.medium` no hay GPU, por lo que se usa `--device auto` y el mensaje
`DISPOSITIVO: CPU (auto)` es correcto. Usa `--device gpu` solo cuando
`tf.config.list_physical_devices('GPU')` muestre una GPU.

## EC2, sin enredarte

La guía real, actualizada para la instancia `t3.medium` del laboratorio y para
recuperar los ONNX, está en
[`estudiar/00_ENTRENAR_EN_EC2.md`](estudiar/00_ENTRENAR_EN_EC2.md).

La base SQLite de Optuna queda en `artifacts/optuna_binary.db` o
`artifacts/optuna_flavor.db`: si EC2 se desconecta, el mismo comando continúa
el estudio en vez de empezar de cero.
