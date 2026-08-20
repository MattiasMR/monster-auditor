# Entrenar Monster Auditor en AWS EC2

Esta guía asume una EC2 **Linux con GPU NVIDIA**. El objetivo es entrenar en la
GPU, descargar al laptop solo `artifacts/` y ejecutar Ionic localmente. La
cámara y la app no necesitan estar en EC2.

## Instancia exacta que recomiendo

Si tu laboratorio la ofrece, crea exactamente esto:

| Ajuste | Valor |
|---|---|
| Tipo | `g4dn.xlarge` |
| GPU | 1 x NVIDIA T4, 16 GB VRAM |
| RAM / CPU | 16 GiB RAM, 4 vCPU |
| AMI | **Deep Learning Base OSS Nvidia Driver GPU AMI (Ubuntu 24.04)** |
| Disco raiz EBS | `gp3`, **100 GB** |
| Seguridad | SSH TCP 22 desde **My IP**, no desde `0.0.0.0/0` |

Es suficiente para esta CNN y Optuna. No elijas `g4ad`: trae GPU AMD y el
entorno de TensorFlow/CUDA de esta guia es NVIDIA. Si no hay `g4dn.xlarge`, usa
`g5.xlarge` (NVIDIA A10G, 22 GB VRAM); los comandos son los mismos. No uses
instancias `t2/t3/t4g`: no tienen una GPU NVIDIA compatible para este flujo.

## Antes de encender la instancia

El repositorio local contiene cambios sin commit. Por eso un `git clone` en
EC2 **no incluirá esos cambios** hasta que subas el código actual a tu remoto.
Haz una de estas dos cosas antes de conectarte:

1. Revisa, haz commit y push del código (recomendado para reproducibilidad), y
   luego clona esa rama en EC2.
2. Sube una copia del código actual por SCP/SFTP, excluyendo `.venv/`,
   `dataset_original/`, `data/` y `artifacts/`. No subas el dataset de 17 GB
   desde tu laptop: se descarga directamente en AWS.

Una GPU acelera el entrenamiento; preparar JPEGs es CPU/disco. Los 100 GB EBS
dejan espacio para dataset original, `data/` preparada, entorno y resultados.

## 1. Conectarte y comprobar la GPU

Desde PowerShell, reemplaza usuario, IP y llave por los de tu laboratorio:

```powershell
ssh -i C:\ruta\laboratorio.pem ubuntu@IP_PUBLICA
```

En EC2:

```bash
nvidia-smi
python3 --version
```

`nvidia-smi` debe mostrar una GPU. Si no existe o falla, **detente**: no es un
problema del proyecto sino de la AMI, driver o tipo de instancia. No instales
CUDA manualmente si la AMI del laboratorio ya trae driver.

## 2. Llevar solo el código

### Opción recomendada: Git

```bash
git clone URL_DE_TU_REPOSITORIO monster-auditor
cd monster-auditor
```

Si el repositorio ya estaba clonado, actualiza exactamente la rama que subiste:

```bash
cd ~/monster-auditor
git pull
```

No hagas `git pull` esperando ver cambios que aún existen solo en tu laptop.

## 3. Crear el entorno Python

```bash
cd ~/monster-auditor
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install "tensorflow[and-cuda]==2.21.0"
python -m pip install -r requirements.txt
```

Verifica que TensorFlow vea una GPU, antes de descargar 17 GB:

```bash
python -c "import tensorflow as tf; print(tf.__version__); print(tf.config.list_physical_devices('GPU'))"
```

Debe aparecer una lista con al menos `PhysicalDevice(...GPU...)`. Si sale una
lista vacía, conserva el resultado de `nvidia-smi` y el comando anterior para
diagnosticar la instancia; entrenar en ese estado usa CPU.

## 4. Autenticar Kaggle y descargar el origen

En Kaggle crea tu token `kaggle.json` desde Settings > API > Create New Token.
No lo subas al repositorio ni lo pegues en documentación. Súbelo por un canal
seguro a tu directorio personal de EC2 y luego ejecuta:

```bash
mkdir -p ~/.kaggle
mv ~/kaggle.json ~/.kaggle/kaggle.json
chmod 600 ~/.kaggle/kaggle.json

cd ~/monster-auditor
source .venv/bin/activate
python download_dataset.py
```

KaggleHub descarga el dataset completo directamente en `dataset_original/`.
El script usa `output_dir`, por lo que no duplica la descarga en su caché por
defecto. Si se interrumpe, ejecuta de nuevo el mismo comando.

## 5. Preparar datos (una vez por versión del dataset)

```bash
python prepare_dataset.py --clean
```

Qué hace `--clean` exactamente:

1. Borra únicamente `data/` de la EC2.
2. Deja intacto `dataset_original/` y nunca borra Kaggle.
3. Conserva solo los siete sabores configurados y el binario Monster/no Monster.
4. Reparte el `train` de Kaggle en 80% train y 20% validation con semilla 34.
5. Usa el `val` original de Kaggle como `test` cerrado.
6. Convierte todos los archivos que logra leer a JPEG RGB de 224×224. WebP y
   PNG válidos pasan a JPEG; un archivo corrupto se omite y se informa el total.

Esto tarda más que una copia, pero ocurre una vez y evita el warning anterior
`input ran out of data`: TensorFlow recibe solo imágenes homogéneas y conoce el
número real de batches.

## 6. Entrenar en orden

Usa `tmux` para que el proceso sobreviva si se corta tu SSH:

```bash
sudo apt-get update && sudo apt-get install -y tmux
tmux new -s monster
cd ~/monster-auditor
source .venv/bin/activate
```

Primero un baseline. Sirve para comprobar que todo funciona y tener una
referencia; no abras test todavía:

```bash
python train.py --task binary --epochs 12 --patience 4 --device gpu
python train.py --task flavor --epochs 15 --patience 4 --device gpu
```

Luego Optuna. Cada trial entrena desde cero y mira solamente validation. Diez
trials son suficientes para el examen; aumenta después solo si queda tiempo:

```bash
python tune.py --task binary --trials 10 --epochs 12 --device gpu
python tune.py --task flavor --trials 10 --epochs 15 --device gpu
```

Si se corta la EC2 o `tmux`, vuelve a entrar y ejecuta el mismo comando: los
estudios SQLite `artifacts/optuna_binary.db` y `optuna_flavor.db` se reanudan.

Entrena una vez la versión final con los parámetros ganadores:

```bash
python train.py --task binary --use-best --epochs 20 --patience 4 --device gpu
python train.py --task flavor --use-best --epochs 25 --patience 5 --device gpu
```

Mira el progreso de GPU desde otra sesión SSH:

```bash
watch -n 2 nvidia-smi
```

Para salir de `tmux` sin detener el entrenamiento: `Ctrl+B`, luego `D`. Para
volver: `tmux attach -t monster`.

## 7. Medir una sola vez, exportar y traer resultados

Solo cuando elegiste la versión final:

```bash
python evaluate.py --test
python export_onnx.py
```

Guarda el JSON que imprime test. No repitas entrenamiento cambiando decisiones
según ese número: si lo haces, test deja de ser una evaluación honesta.

Desde el laptop descarga los resultados a una carpeta nueva. Este script se
niega a mezclar artefactos antiguos con los de EC2:

```powershell
cd C:\Users\Mattias Morales\Documents\udd\framework_ia\monster-auditor
.\scripts\descargar_artifacts_ec2.ps1 -RemoteHost IP_PUBLICA -KeyPath C:\ruta\laboratorio.pem
```

Revisa `from-ec2\artifacts\evaluation.json`, `metadata.json` y los dos ONNX.
Después reemplaza conscientemente los artefactos locales y sincroniza Ionic:

```powershell
Copy-Item -Recurse -Force .\from-ec2\artifacts\* .\artifacts\
cd ionic-monster-auditor
npm run sync:models
npm run build
```

El último paso copia `artifacts/onnx/binary.onnx`, `flavor.onnx` y
`metadata.json` dentro de Ionic. La aplicación queda offline: la inferencia se
ejecuta en el dispositivo, no en EC2.

## Checklist de entrega

- [ ] `nvidia-smi` muestra la GPU y TensorFlow muestra un dispositivo GPU.
- [ ] `prepare_dataset.py --clean` terminó sin modificar `dataset_original/`.
- [ ] Existen `artifacts/binary/model.keras` y `artifacts/flavor/model.keras`.
- [ ] Existe `artifacts/evaluation.json`, producido una vez al final.
- [ ] Existen los dos ONNX y `artifacts/metadata.json`.
- [ ] `npm run sync:models` y `npm run build` terminan correctamente en laptop.
- [ ] Puedes explicar por qué validation decide y test solo informa.
