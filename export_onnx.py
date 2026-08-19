"""Exporta los dos .keras a .onnx y COMPRUEBA que dan los mismos numeros.

Los tres niveles de exito, y solo el tercero habilita desplegar:
    1. el archivo .onnx se creo            <- no significa nada
    2. onnx.checker lo valida              <- estructura y operadores, NO numeros
    3. Keras y ONNX coinciden numericamente <- este es el que importa

Uso:
    python export_onnx.py
"""

import hashlib
import json

import numpy as np
import onnx
import onnxruntime as ort
import tensorflow as tf
from PIL import Image, ImageOps

from config import ARTIFACTS_DIR, DATA_DIR, IMAGE_SIZE, TASKS
from metrics import sigmoid, softmax

OPSET = 18          # version del conjunto de operadores ONNX
ATOL = 1e-4         # tolerancia absoluta
N_MUESTRAS = 12


def sha256(ruta):
    """Huella exacta de los bytes del archivo. La app la usa para comprobar
    que el .onnx que copio es el mismo que el exportador verifico."""
    h = hashlib.sha256()
    with open(ruta, "rb") as f:
        for bloque in iter(lambda: f.read(1 << 20), b""):
            h.update(bloque)
    return h.hexdigest()


def exportar(task):
    """Convierte artifacts/<task>/model.keras a artifacts/onnx/<task>.onnx."""
    origen = ARTIFACTS_DIR / task / "model.keras"
    destino = ARTIFACTS_DIR / "onnx" / f"{task}.onnx"
    destino.parent.mkdir(parents=True, exist_ok=True)

    modelo = tf.keras.models.load_model(origen, compile=False)
    # Una pasada de ceros materializa el grafo antes de exportar.
    modelo(np.zeros((1, *IMAGE_SIZE, 3), dtype=np.float32), training=False)

    try:
        modelo.export(str(destino), format="onnx", opset_version=OPSET)
    except TypeError:
        # Segun la version de Keras el argumento puede no existir.
        modelo.export(str(destino), format="onnx")

    # Nivel 2: validacion estructural.
    onnx.checker.check_model(onnx.load(str(destino)))
    return modelo, destino


def cargar_muestras(task, n=N_MUESTRAS):
    """Toma imagenes de VALIDATION, rotando entre clases (no las n primeras
    de una sola carpeta). No se usa test: esto no es una evaluacion."""
    carpetas = [DATA_DIR / task / "validation" / c for c in TASKS[task]["classes"]]
    listas = [sorted(c.glob("*.jpg")) for c in carpetas]
    rutas = []
    i = 0
    while len(rutas) < n and any(len(l) > i for l in listas):
        for lista in listas:
            if i < len(lista) and len(rutas) < n:
                rutas.append(lista[i])
        i += 1

    lote = []
    for ruta in rutas:
        with Image.open(ruta) as imagen:
            imagen = ImageOps.exif_transpose(imagen).convert("RGB")
            imagen = imagen.resize((IMAGE_SIZE[1], IMAGE_SIZE[0]), Image.BILINEAR)
            lote.append(np.asarray(imagen, dtype=np.float32))   # rango 0..255
    return np.stack(lote), [r.name for r in rutas]


def verificar(task, modelo_keras, ruta_onnx):
    """Pasa el MISMO lote por Keras y por ONNX Runtime y compara."""
    lote, nombres = cargar_muestras(task)

    logits_keras = modelo_keras(lote, training=False).numpy()

    sesion = ort.InferenceSession(str(ruta_onnx), providers=["CPUExecutionProvider"])
    nombre_entrada = sesion.get_inputs()[0].name
    nombre_salida = sesion.get_outputs()[0].name
    logits_onnx = sesion.run([nombre_salida], {nombre_entrada: lote})[0]

    error_max = float(np.max(np.abs(logits_keras - logits_onnx)))
    error_medio = float(np.mean(np.abs(logits_keras - logits_onnx)))

    # No basta comparar numeros: hay que comparar la DECISION. Dos logits
    # casi iguales pueden caer a lados distintos del umbral.
    if TASKS[task]["units"] == 1:
        meta = json.loads((ARTIFACTS_DIR / task / "metadata.json").read_text(encoding="utf-8"))
        umbral = float(meta["output"]["threshold"])
        dec_k = sigmoid(logits_keras).reshape(-1) >= umbral
        dec_o = sigmoid(logits_onnx).reshape(-1) >= umbral
    else:
        dec_k = softmax(logits_keras).argmax(axis=1)
        dec_o = softmax(logits_onnx).argmax(axis=1)
    acuerdo = float(np.mean(dec_k == dec_o))

    return {
        "task": task,
        "muestras": len(nombres),
        "archivos": nombres,
        "input_name": nombre_entrada,
        "output_name": nombre_salida,
        "input_shape": [str(d) for d in sesion.get_inputs()[0].shape],
        "opset": OPSET,
        "tolerancia_atol": ATOL,
        "error_absoluto_maximo": error_max,
        "error_absoluto_medio": error_medio,
        "acuerdo_de_decision": acuerdo,
        "equivalente": bool(error_max <= ATOL and acuerdo == 1.0),
    }


def main():
    reporte = {}
    for task in TASKS:
        print(f"Exportando {task}...")
        modelo, ruta = exportar(task)
        reporte[task] = verificar(task, modelo, ruta)
        r = reporte[task]
        estado = "OK" if r["equivalente"] else "*** NO EQUIVALENTE ***"
        print(f"  error max {r['error_absoluto_maximo']:.3e} | "
              f"acuerdo {r['acuerdo_de_decision']:.2f} | {estado}")

    # El contrato combinado que consume la app Ionic. Los nombres estan en
    # camelCase porque los lee TypeScript (src/app/core/model-contract.ts).
    listo = all(r["equivalente"] for r in reporte.values())
    contrato = {
        "schemaVersion": 1,
        "ready": listo,
        "input": {"shape": [1, *IMAGE_SIZE, 3], "layout": "NHWC",
                  "dtype": "float32", "color": "RGB", "range": [0, 255],
                  "normalization": "Rescaling(1/255) dentro de cada modelo"},
    }
    for task in TASKS:
        meta = json.loads((ARTIFACTS_DIR / task / "metadata.json").read_text(encoding="utf-8"))
        descriptor = {
            "modelFile": f"{task}.onnx",
            "inputName": reporte[task]["input_name"],
            "outputName": reporte[task]["output_name"],
            "classes": meta["classes"],
            "outputKind": "logits",
            "sha256": sha256(ARTIFACTS_DIR / "onnx" / f"{task}.onnx"),
        }
        if task == "presence":
            descriptor["positiveClass"] = meta["output"]["positive_class"]
            descriptor["threshold"] = meta["output"]["threshold"]
        contrato[task] = descriptor

    (ARTIFACTS_DIR / "onnx" / "verificacion.json").write_text(
        json.dumps(reporte, indent=2, ensure_ascii=False), encoding="utf-8")
    # La app busca este archivo en artifacts/metadata.json, no dentro de onnx/.
    (ARTIFACTS_DIR / "metadata.json").write_text(
        json.dumps(contrato, indent=2, ensure_ascii=False), encoding="utf-8")

    if not listo:
        raise SystemExit("\nNO sincronices estos ONNX con la app: no son equivalentes.")
    print("\nListo. artifacts/onnx/ tiene los .onnx y artifacts/metadata.json el contrato.")


if __name__ == "__main__":
    main()
