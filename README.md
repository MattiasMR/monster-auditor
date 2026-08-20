# Monster Auditor

Proyecto de clasificación de imágenes ejecutado localmente en Windows. Usa dos
modelos en cascada:

```text
imagen o ROI RGB 224x224
        |
        v
Modelo A: Monster / no Monster
        | P(Monster) >= 0.5
        v
Modelo B: uno de 7 sabores
```

El Modelo A evita que el clasificador de sabores invente una clase para una
Coca-Cola, una persona o una mesa. El proyecto clasifica una imagen completa o
una región de interés; no detecta ni cuenta objetos automáticamente.

## Entorno soportado

La ruta documentada y probada es:

- Windows 10/11 de 64 bits y PowerShell.
- Python 3.12 de 64 bits.
- TensorFlow 2.21 ejecutándose en CPU.
- Node.js compatible con Angular 20: `20.19+`, `22.12+` o `24+`.
- Al menos 25 GB libres para la caché de Kaggle, los datos preparados y el
  entorno.

## 1. Crear el entorno de Python

```powershell
py -3.12 --version
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

Si `py` no existe pero `python --version` muestra Python 3.12, reemplaza
`py -3.12` por `python` al crear el entorno.

## 2. Obtener el dataset

El origen es el dataset público `chimekchimonides/monster-energy-drink-dataset`
de Kaggle. Si Kaggle pide autenticación, descarga `kaggle.json` desde la
configuración de tu cuenta y guárdalo sin editarlo:

```powershell
New-Item -ItemType Directory -Force "$env:USERPROFILE\.kaggle"
Copy-Item "C:\ruta\a\kaggle.json" "$env:USERPROFILE\.kaggle\kaggle.json"
```

Descarga y configura la fuente:

```powershell
python download_dataset.py
python -c "from config import SOURCE_DIR; print(SOURCE_DIR)"
```

KaggleHub guarda la descarga en su caché. `download_dataset.py` crea una
*junction* llamada `dataset_original` o un archivo local de referencia; no
duplica los aproximadamente 17 GB del dataset.

## 3. Preparar train, validation y test

Ejecuta una vez:

```powershell
python prepare_dataset.py --clean
```

La preparación corrige orientación, compone transparencias, convierte todo a
JPEG RGB `224x224` y crea:

```text
data/
  binary/{train,validation,test}/{no_monster,monster}
  flavor/{train,validation,test}/{7 sabores}
```

El `train` original de Kaggle se divide de forma reproducible en 80 % train y
20 % validation usando la semilla 34. El `val` original se conserva como test.
Las imágenes versionadas de `negativos_dificiles/` se agregan únicamente al
train/validation del Modelo A.

## 4. Entrenar los dos modelos

Primero puedes hacer una prueba técnica de una época. Confirma que el pipeline
funciona, pero sus modelos no representan la calidad final:

```powershell
python train.py --task binary --epochs 1 --device cpu
python train.py --task flavor --epochs 1 --device cpu
```

Luego entrena los baselines completos; estos comandos reemplazan los modelos
de una época:

```powershell
python train.py --task binary --epochs 20 --patience 4 --device cpu
python train.py --task flavor --epochs 25 --patience 5 --device cpu
```

`EarlyStopping` puede terminar antes si `val_loss` deja de mejorar. Cada modelo
guarda el mejor checkpoint y sus métricas de validation en:

```text
artifacts/binary/{model.keras,metadata.json,history.json}
artifacts/flavor/{model.keras,metadata.json,history.json}
```

## 5. Probar fotografías locales

Hazlo después de entrenar ambos modelos, porque `predict.py` siempre carga A y
B:

```powershell
python predict.py ".\fotos_prueba\20260818_121756.jpg"
```

Primero imprime `P(Monster)`. Si es menor que `0.5`, rechaza la imagen y no
ejecuta B. Si supera el umbral, imprime el sabor con mayor probabilidad.

Estas fotos ayudan a revisar el comportamiento real, pero no deben moverse a
train después de mirar su resultado si luego se pretende reportarlas como una
evaluación independiente.

## 6. Afinar hiperparámetros (opcional)

Optuna entrena varios modelos nuevos y puede tardar bastante en CPU. Hazlo solo
después de tener un baseline funcional y usa exclusivamente validation:

```powershell
python tune.py --task binary --trials 10 --epochs 12 --device cpu
python tune.py --task flavor --trials 15 --epochs 15 --device cpu

python train.py --task binary --use-best --epochs 20 --patience 4 --device cpu
python train.py --task flavor --use-best --epochs 25 --patience 5 --device cpu
```

Los estudios SQLite se guardan en `artifacts/` y pueden reanudarse ejecutando
el mismo comando. `--use-best` reutiliza los hiperparámetros ganadores, no los
pesos de los trials.

## 7. Evaluar test y exportar ONNX

Ejecuta test una sola vez, cuando ya no vayas a elegir épocas, arquitectura,
umbral ni hiperparámetros según el resultado:

```powershell
python evaluate.py --test --device cpu
python export_onnx.py --device cpu
```

Se generan:

```text
artifacts/evaluation.json
artifacts/metadata.json
artifacts/onnx/binary.onnx
artifacts/onnx/flavor.onnx
```

Los gráficos se pueden reconstruir después, sin reentrenar. El comando lee los
historiales existentes y ejecuta únicamente inferencia sobre test:

```powershell
python generate_report.py --device cpu
```

Genera `reports/RESUMEN_METRICAS.md`, `reports/metricas.json`, curvas de
aprendizaje, ROC/PR, matrices de confusión y métricas por sabor.

Usar repetidamente test para mejorar el modelo sería *data leakage* y dejaría
de ser una evaluación final honesta.

## 8. Ejecutar la aplicación Ionic

Instala una versión compatible de Node.js, abre otra terminal y comprueba:

```powershell
node --version
npm --version
```

Desde la raíz del proyecto:

```powershell
cd ionic-monster-auditor
npm ci
npm run sync:models
npm run lint
npm run test:ci
npm run build
npm start -- --ssl --host 0.0.0.0 --allowed-hosts=true
```
