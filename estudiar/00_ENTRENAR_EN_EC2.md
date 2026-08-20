# Entrenar Monster Auditor en la EC2 real del laboratorio

Esta guía describe el entorno que sí pudo lanzarse:

| Ajuste | Valor real |
|---|---|
| Instancia | `t3.medium` |
| Arquitectura | x86 de 64 bits |
| AMI | Deep Learning Base AMI with Single CUDA (Ubuntu 24.04) |
| GPU | No tiene |
| Ejecución TensorFlow | CPU mediante `--device auto` |

La AMI trae software CUDA, pero `t3.medium` no tiene hardware NVIDIA. Por eso
es correcto que `tf.config.list_physical_devices('GPU')` devuelva `[]` y que
aparezca `CUDA_ERROR_NO_DEVICE`. No es un fallo del proyecto ni hay que instalar
otro driver. El flag `--device gpu` fallaría a propósito; usa `--device auto`.

La política del laboratorio bloqueó instancias GPU. Si más adelante habilitan
una instancia G/P, el mismo código detectará GPU automáticamente.

## 1. Conectarte y actualizar el código

Desde PowerShell:

```powershell
ssh -i C:\ruta\entrenar.pem ubuntu@IP_PUBLICA
```

En EC2, cada vez que hagas un commit/push nuevo desde tu laptop:

```bash
cd ~/monster-auditor
git pull
source .venv/bin/activate
python -m pip install -r requirements.txt
```

La llave `.pem` es privada: no la subas a Git ni la copies dentro del
repositorio.

## 2. Confirmar el dispositivo

```bash
python -c "import tensorflow as tf; print(tf.__version__); print(tf.config.list_physical_devices('GPU'))"
```

En esta instancia se espera algo equivalente a:

```text
2.21.0
[]
```

El aviso sobre `cuInit` o `CUDA_ERROR_NO_DEVICE` solo dice que no encontró
hardware GPU. Puedes continuar.

## 3. Configurar Kaggle y descargar una sola vez

Si todavía no existe, sube `kaggle.json` desde tu laptop mediante SCP y déjalo
fuera del repositorio. En EC2:

```bash
mkdir -p ~/.kaggle
mv ~/kaggle.json ~/.kaggle/kaggle.json
chmod 600 ~/.kaggle/kaggle.json

cd ~/monster-auditor
source .venv/bin/activate
python download_dataset.py
ls -l dataset_original
```

`download_dataset.py` usa la llamada básica compatible de KaggleHub. Descarga el
dataset a `~/.cache/kagglehub/...` y crea `dataset_original/` como un enlace a
esa descarga. No duplica el dataset de 17 GB. Si el script informa que el enlace
ya existe y apunta a la misma caché, es normal.

## 4. Preparar los datos

```bash
python prepare_dataset.py --clean
```

`--clean` borra únicamente `data/` y la genera de nuevo. No borra la caché de
Kaggle ni `dataset_original/`. La preparación:

1. Conserva el binario Monster/no Monster y solo los siete sabores definidos.
2. Convierte el `train` de Kaggle en 80% train y 20% validation, con semilla 34.
3. Usa el `val` original como test cerrado.
4. Convierte cada entrada válida a JPEG RGB de 224×224.
5. Compone PNG con transparencia sobre fondo blanco antes de convertirlos a JPEG.
6. Informa cuántos archivos realmente ilegibles tuvo que omitir.

El aviso antiguo de Pillow:

```text
Palette images with Transparency expressed in bytes should be converted to RGBA images
```

no era un error: corresponde a un PNG indexado con transparencia. La versión
actual del script lo trata explícitamente. Si estabas ejecutando una versión
anterior, deja que termine o, si la detuviste, ejecuta `git pull` y vuelve a
correr `python prepare_dataset.py --clean`.

## 5. Entrenar en CPU sin perder la sesión SSH

En CPU el entrenamiento puede tardar bastante. Usa `tmux`:

```bash
sudo apt-get update && sudo apt-get install -y tmux
tmux new -s monster
cd ~/monster-auditor
source .venv/bin/activate
```

Primero ejecuta una prueba corta. No abre test:

```bash
python train.py --task binary --epochs 1 --device auto
python train.py --task flavor --epochs 1 --device auto
```

Cada comando debe mostrar `DISPOSITIVO: CPU (auto)`. Si ambos terminan y crean
`artifacts/binary/model.keras` y `artifacts/flavor/model.keras`, continúa con el
entrenamiento final:

```bash
python train.py --task binary --epochs 20 --patience 4 --device auto
python train.py --task flavor --epochs 25 --patience 5 --device auto
```

`EarlyStopping` puede terminar antes si `val_loss` no mejora. Para soltar SSH
sin detener el proceso: `Ctrl+B`, luego `D`. Para volver: `tmux attach -t monster`.

### Optuna: solo si queda tiempo

En CPU, cada trial vuelve a entrenar desde cero. Primero consigue los dos
modelos funcionales. Si queda tiempo, ejecuta pocos trials:

```bash
python tune.py --task binary --trials 5 --epochs 6 --device auto
python tune.py --task flavor --trials 5 --epochs 8 --device auto
```

Después reentrena una vez usando los parámetros ganadores:

```bash
python train.py --task binary --use-best --epochs 20 --patience 4 --device auto
python train.py --task flavor --use-best --epochs 25 --patience 5 --device auto
```

Optuna usa solo validation y guarda sus estudios SQLite para poder reanudar.
No ejecutes Optuna si aún no tienes tiempo suficiente para el reentrenamiento
final y la exportación.

## 6. Test, ONNX y recuperación en el laptop

Cuando ya decidiste el modelo final, abre test una sola vez y exporta:

```bash
python evaluate.py --test --device auto
python export_onnx.py --device auto
```

Esto debe producir:

```text
artifacts/binary/model.keras
artifacts/flavor/model.keras
artifacts/evaluation.json
artifacts/metadata.json
artifacts/onnx/binary.onnx
artifacts/onnx/flavor.onnx
```

En tu laptop, desde la raíz del repositorio:

```powershell
.\scripts\descargar_artifacts_ec2.ps1 -RemoteHost IP_PUBLICA -KeyPath C:\ruta\entrenar.pem
```

El script descarga a `from-ec2/artifacts/` y comprueba ambos ONNX. Revisa
`evaluation.json` antes de reemplazar los modelos locales:

```powershell
Copy-Item -Recurse -Force .\from-ec2\artifacts\* .\artifacts\
cd ionic-monster-auditor
npm run sync:models
npm run build
```

Ionic copia `binary.onnx`, `flavor.onnx` y `metadata.json` a sus assets. La
inferencia de cámara ocurre en tu teléfono/navegador, no en EC2.

## Checklist honesto

- [ ] La preparación terminó y mostró conteos por clase.
- [ ] Los dos smoke tests de una época terminaron.
- [ ] Entrené los dos modelos finales con train y validation, sin abrir test.
- [ ] `evaluation.json` fue producido solo al final.
- [ ] `export_onnx.py` creó los dos ONNX.
- [ ] `npm run sync:models` y `npm run build` funcionan en laptop.
- [ ] Al terminar, detengo la instancia para no consumir horas del laboratorio.
