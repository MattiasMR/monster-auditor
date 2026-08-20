"""Exporta los dos modelos entrenados a ONNX para Ionic."""

import json

from runtime import DEVICE_MODE, configure_tensorflow

import onnx
import tensorflow as tf

from config import ARTIFACTS_DIR, TASKS


def export(task: str) -> dict:
    source = ARTIFACTS_DIR / task / "model.keras"
    target = ARTIFACTS_DIR / "onnx" / f"{task}.onnx"
    target.parent.mkdir(parents=True, exist_ok=True)
    model = tf.keras.models.load_model(source)
    model.export(str(target), format="onnx", opset_version=18)
    onnx.checker.check_model(onnx.load(str(target)))
    return {"modelFile": target.name, "classes": TASKS[task]["classes"],
            "outputKind": "probabilities"}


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
