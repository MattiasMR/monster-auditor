"""Abre el split TEST una sola vez y produce el reporte final.

Test no participo en el entrenamiento, ni en la eleccion del umbral, ni en
ninguna decision. Por eso es una estimacion honesta de generalizacion.

Uso:
    python evaluate.py --confirm-test

Despues de correrlo, NO se reentrena. Si miras test, cambias algo y vuelves a
medir test, ese conjunto se convirtio en validation.
"""

import argparse
import hashlib
import json

import numpy as np
import tensorflow as tf

from config import ARTIFACTS_DIR, DATA_DIR, TASKS
from metrics import (baseline_mayoritaria, binary_scores, multiclass_scores,
                     pr_auc, sigmoid, softmax)
from pipeline import Pipeline, preparar
from train import cargar, recolectar


def sha256(ruta):
    """Huella exacta de un archivo. Identifica QUE se evaluo."""
    h = hashlib.sha256()
    with open(ruta, "rb") as f:
        for bloque in iter(lambda: f.read(1 << 20), b""):
            h.update(bloque)
    return h.hexdigest()


def evaluar_a():
    meta = json.loads((ARTIFACTS_DIR / "presence" / "metadata.json").read_text(encoding="utf-8"))
    umbral = float(meta["output"]["threshold"])          # se APLICA, no se recalcula
    modelo = tf.keras.models.load_model(ARTIFACTS_DIR / "presence" / "model.keras", compile=False)
    y, logits = recolectar(modelo, cargar("presence", "test", barajar=False))
    p = sigmoid(logits).reshape(-1)
    r = binary_scores(y, (p >= umbral).astype(int))
    r["threshold"] = umbral
    r["pr_auc"] = pr_auc(y, p)
    r["baseline_clase_mayoritaria"] = baseline_mayoritaria(y)
    r["ejemplos"] = int(len(y))
    return r


def evaluar_b():
    clases = TASKS["flavor"]["classes"]
    modelo = tf.keras.models.load_model(ARTIFACTS_DIR / "flavor" / "model.keras", compile=False)
    y, logits = recolectar(modelo, cargar("flavor", "test", barajar=False))
    r = multiclass_scores(y, softmax(logits).argmax(axis=1), clases)
    r["baseline_clase_mayoritaria"] = baseline_mayoritaria(y)
    r["ejemplos"] = int(len(y))
    return r


def evaluar_pipeline():
    """Mide el sistema COMPLETO, que es lo que le importa al negocio.

    El desempeno del producto no es el de B: es la composicion. Si A tiene
    recall 0.90 y B accuracy 0.92, el sabor correcto sobre latas reales sale
    ~0.83. Aqui se mide directamente.
    """
    import cv2
    pipeline = Pipeline.cargar()
    clases = TASKS["flavor"]["classes"]
    total = aceptadas = correctas = 0
    por_clase = {c: {"total": 0, "aceptadas": 0, "correctas": 0} for c in clases}

    for clase in clases:
        for ruta in sorted((DATA_DIR / "flavor" / "test" / clase).glob("*.jpg")):
            imagen_rgb = cv2.cvtColor(cv2.imread(str(ruta)), cv2.COLOR_BGR2RGB)
            r = pipeline.predecir(imagen_rgb)
            total += 1
            por_clase[clase]["total"] += 1
            if r["es_monster"]:
                aceptadas += 1
                por_clase[clase]["aceptadas"] += 1
                if r["sabor"] == clase:
                    correctas += 1
                    por_clase[clase]["correctas"] += 1

    return {
        "ejemplos": total,
        "aceptacion_de_A": aceptadas / total if total else 0.0,
        "accuracy_punta_a_punta": correctas / total if total else 0.0,
        "accuracy_sabor_entre_aceptadas": correctas / aceptadas if aceptadas else 0.0,
        "llamadas_al_modelo_B": pipeline.llamadas_a_b,
        "por_clase": por_clase,
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--confirm-test", action="store_true",
                   help="confirma que quieres abrir el split protegido")
    args = p.parse_args()

    salida = ARTIFACTS_DIR / "evaluation.json"
    if not args.confirm_test:
        raise SystemExit("Test es un recurso de un solo uso. Agrega --confirm-test.")
    if salida.exists():
        raise SystemExit(f"Ya existe {salida}. Test ya fue abierto; no lo repitas.")

    reporte = {
        "test_abierto": True,
        "identidad": {
            "manifest_procesado": sha256(DATA_DIR / "manifest.csv"),
            "modelo_presence": sha256(ARTIFACTS_DIR / "presence" / "model.keras"),
            "modelo_flavor": sha256(ARTIFACTS_DIR / "flavor" / "model.keras"),
        },
        "presence": evaluar_a(),
        "flavor": evaluar_b(),
        "pipeline": evaluar_pipeline(),
        "alcance": ("Clasificacion de una ROI. No detecta latas automaticamente "
                    "y el Modelo B solo conoce tres sabores."),
    }
    salida.write_text(json.dumps(reporte, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(reporte, indent=2, ensure_ascii=False))
    print(f"\nGuardado en {salida}. NO reentrenes despues de ver esto.")


if __name__ == "__main__":
    main()
