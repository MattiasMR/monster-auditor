"""Seleccion de dispositivo, siempre antes de importar TensorFlow.

Uso en los comandos de entrenamiento:
    --device auto  # GPU si TensorFlow la ve; CPU si no (valor por defecto)
    --device gpu   # exige GPU y falla de forma clara si no existe
    --device cpu   # oculta GPU deliberadamente
"""

import argparse
import os
import sys

# 1. Lectura temprana de --device

def _mode_from_command_line() -> str:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--device", choices=("auto", "gpu", "cpu"), default="auto")
    args, _ = parser.parse_known_args(sys.argv[1:])
    return args.device


DEVICE_MODE = _mode_from_command_line()

# 2. Variables que deben fijarse antes de importar TensorFlow
# CUDA_VISIBLE_DEVICES debe establecerse antes de importar TensorFlow. En auto
# no se toca: TensorFlow elegira GPU para operaciones compatibles si la detecta.
if DEVICE_MODE == "cpu":
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

# 3. Validación y descripción del dispositivo efectivo

def configure_tensorflow(tf) -> str:
    """Configura crecimiento de memoria y muestra el dispositivo elegido."""
    gpus = tf.config.list_physical_devices("GPU")
    if DEVICE_MODE == "gpu" and not gpus:
        raise SystemExit(
            "Pediste --device gpu, pero TensorFlow no detecta GPU. "
            "En Windows nativo usa --device cpu; --device gpu requiere "
            "un sistema donde TensorFlow tenga soporte de GPU."
        )
    if gpus:
        try:
            for gpu in gpus:
                tf.config.experimental.set_memory_growth(gpu, True)
        except RuntimeError as error:
            raise SystemExit(f"No se pudo configurar la GPU antes de usarla: {error}") from error
        names = ", ".join(device.name for device in gpus)
        print(f"DISPOSITIVO: GPU ({DEVICE_MODE}) -> {names}")
        return "gpu"

    print(f"DISPOSITIVO: CPU ({DEVICE_MODE}); TensorFlow no detecto una GPU utilizable.")
    return "cpu"
