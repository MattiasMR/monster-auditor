"""Exporta los dos modelos entrenados a ONNX para Ionic."""

import json

from runtime import DEVICE_MODE, configure_tensorflow

import onnx
import tensorflow as tf

from config import ARTIFACTS_DIR, INPUT_SHAPE, TASKS

# 1. Conversión y validación atómica de un modelo

def export(task: str) -> dict:
    source = ARTIFACTS_DIR / task / "model.keras"
    target = ARTIFACTS_DIR / "onnx" / f"{task}.onnx"
    temporary = target.with_name(f"{task}.tmp.onnx")
    if not source.is_file():
        raise SystemExit(f"No existe {source}. Entrena el modelo {task} antes de exportar.")
    target.parent.mkdir(parents=True, exist_ok=True)
    model = tf.keras.models.load_model(source)

    # Keras 3 no conserva el indicador interno `_called` al recargar algunos
    # modelos funcionales. El exportador ONNX lo exige aunque la forma de
    # entrada ya esté guardada. Una inferencia vacía registra la llamada sin
    # alterar los pesos.
    model(tf.zeros((1, *INPUT_SHAPE), dtype=tf.float32), training=False)

    # Exportar primero a un temporal evita dejar un ONNX final incompleto si la
    # conversión o la validación fallan.
    if temporary.exists():
        temporary.unlink()
    try:
        model.export(str(temporary), format="onnx", opset_version=18)
        onnx.checker.check_model(onnx.load(str(temporary)))
        temporary.replace(target)
    finally:
        if temporary.exists():
            temporary.unlink()
    return {"modelFile": target.name, "classes": TASKS[task]["classes"],
            "outputKind": "probabilities"}

# 2. Exportación de la cascada y contrato para Ionic

def main() -> None:
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--device", choices=("auto", "gpu", "cpu"), default=DEVICE_MODE)
    parser.parse_args()
    configure_tensorflow(tf)
    binary = export("binary")
    flavor = export("flavor")
    metadata = {
        "schemaVersion": 1, "ready": True,
        "input": {"shape": [1, 224, 224, 3], "layout": "NHWC",
                  "dtype": "float32", "color": "RGB", "range": [0, 255],
                  "normalization": "Rescaling(1/255) dentro del modelo"},
        "presence": {**binary, "modelFile": "binary.onnx",
                     "positiveClass": "monster", "threshold": 0.5},
        "flavor": flavor,
    }
    (ARTIFACTS_DIR / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print("ONNX listos. Ahora: cd ionic-monster-auditor; npm run sync:models")


if __name__ == "__main__":
    main()
