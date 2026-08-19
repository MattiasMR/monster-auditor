r"""Compara dos modelos de presencia SOBRE EL MISMO conjunto de validation.

Por que existe este script: cuando agregas datos y reentrenas, cambian DOS
cosas a la vez -- el modelo y el conjunto con el que lo mides. Comparar las
metricas de cada entrenamiento seria comparar peras con manzanas.

Aqui los dos modelos se evaluan con las MISMAS imagenes, que es la unica forma
de saber cual es mejor.

Uso:
    .\.venv\Scripts\python.exe comparar.py artifacts\presence_antes artifacts\presence
"""

import argparse
import json
from pathlib import Path

import numpy as np
import tensorflow as tf

from metrics import binary_scores, choose_threshold, pr_auc, sigmoid
from train import cargar, recolectar


def evaluar(carpeta, etiquetas, logits):
    """Metricas de un modelo, con su propio umbral y con uno comun."""
    meta = json.loads((carpeta / "metadata.json").read_text(encoding="utf-8"))
    umbral_guardado = float(meta["output"]["threshold"])
    p = sigmoid(logits).reshape(-1)

    con_guardado = binary_scores(etiquetas, (p >= umbral_guardado).astype(int))
    umbral_nuevo, _ = choose_threshold(etiquetas, p, beta=2.0)
    recalibrado = binary_scores(etiquetas, (p >= umbral_nuevo).astype(int))

    return {
        "umbral_guardado": umbral_guardado,
        "umbral_recalibrado": umbral_nuevo,
        "pr_auc": pr_auc(etiquetas, p),          # NO depende del umbral
        "con_umbral_guardado": con_guardado,
        "recalibrado_en_este_set": recalibrado,
    }


def fila(nombre, a, b, formato="{:.4f}"):
    print(f"  {nombre:26s} {formato.format(a):>12s} {formato.format(b):>12s}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("modelo_a", help="carpeta del primer modelo")
    p.add_argument("modelo_b", help="carpeta del segundo modelo")
    args = p.parse_args()

    carpeta_a, carpeta_b = Path(args.modelo_a), Path(args.modelo_b)

    # UNA sola carga de datos: los dos modelos ven exactamente lo mismo.
    dataset = cargar("presence", "validation", barajar=False)

    resultados = []
    for carpeta in (carpeta_a, carpeta_b):
        modelo = tf.keras.models.load_model(carpeta / "model.keras", compile=False)
        etiquetas, logits = recolectar(modelo, dataset)
        resultados.append(evaluar(carpeta, etiquetas, logits))
    a, b = resultados

    print(f"\nMismo conjunto de validation para ambos: {int(len(etiquetas))} imagenes")
    print(f"\n{'':28s} {carpeta_a.name:>12s} {carpeta_b.name:>12s}")
    print("  " + "-" * 52)

    print("\n  --- independiente del umbral ---")
    fila("PR-AUC", a["pr_auc"], b["pr_auc"])

    print("\n  --- cada uno con SU umbral guardado ---")
    fila("umbral", a["umbral_guardado"], b["umbral_guardado"], "{:.6f}")
    for k in ("accuracy", "precision", "recall", "f1", "f2"):
        fila(k, a["con_umbral_guardado"][k], b["con_umbral_guardado"][k])
    fila("falsos positivos", a["con_umbral_guardado"]["fp"],
         b["con_umbral_guardado"]["fp"], "{:d}")
    fila("falsos negativos", a["con_umbral_guardado"]["fn"],
         b["con_umbral_guardado"]["fn"], "{:d}")

    print("\n  --- recalibrando el umbral en ESTE set (comparacion justa) ---")
    fila("umbral", a["umbral_recalibrado"], b["umbral_recalibrado"], "{:.6f}")
    for k in ("precision", "recall", "f1", "f2"):
        fila(k, a["recalibrado_en_este_set"][k], b["recalibrado_en_este_set"][k])

    print(f"""
COMO LEERLO
  PR-AUC es la comparacion mas limpia: no depende del umbral, resume la
  capacidad de ORDENAR los casos. Si sube, el modelo distingue mejor.

  Si PR-AUC baja pero el comportamiento con fotos reales mejora, significa
  que el modelo empeoro en el dominio del dataset y mejoro fuera de el.
  Eso es una decision de producto, no un numero que se resuelva solo.
""")


if __name__ == "__main__":
    main()
