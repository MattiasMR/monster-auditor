r"""Genera todos los graficos del proyecto en artifacts/graficos/.

Produce:
  curvas_entrenamiento_<tarea>.png   loss de train vs validation por epoca
  roc_<tarea>_<split>.png            curva ROC con su AUC
  pr_<tarea>_<split>.png             curva precision-recall con su AUC
  umbral_<split>.png                 precision/recall/F1/F2 contra el umbral
  matriz_<tarea>_<split>.png         matriz de confusion

Uso:
    python graficos.py                 solo validation (siempre permitido)
    python graficos.py --test          agrega los de test

SOBRE --test: test ya fue abierto una vez y sus cifras estan en
artifacts/evaluation.json. Dibujarlas es RE-REPRESENTAR ese mismo resultado, no
una medicion nueva. Lo que no se puede hacer es mirar estos graficos y cambiar
algo del modelo: eso convertiria test en validation.
"""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")            # sin ventana: funciona igual en un servidor
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf

from config import ARTIFACTS_DIR, TASKS
from metrics import (barrido_de_umbral, curva_pr, curva_roc, multiclass_scores,
                     pr_auc, roc_auc, sigmoid, softmax)
from train import cargar, recolectar

SALIDA = ARTIFACTS_DIR / "graficos"


def guardar(fig, nombre):
    SALIDA.mkdir(parents=True, exist_ok=True)
    fig.savefig(SALIDA / nombre, dpi=130, bbox_inches="tight")
    plt.close(fig)
    print(f"  {nombre}")


# -------------------------------------------------------------------------
def curvas_entrenamiento(tarea):
    """La loss por epoca. Es lo primero que se mira para diagnosticar."""
    ruta = ARTIFACTS_DIR / tarea / "history.json"
    if not ruta.exists():
        return
    h = json.loads(ruta.read_text(encoding="utf-8"))
    train, val = h["loss"], h["val_loss"]
    epocas = np.arange(1, len(train) + 1)
    mejor = int(np.argmin(val)) + 1

    fig, ax = plt.subplots(figsize=(7, 4.2))
    ax.plot(epocas, train, "o-", label="train loss", linewidth=1.8, markersize=4)
    ax.plot(epocas, val, "s-", label="validation loss", linewidth=1.8, markersize=4)
    ax.axvline(mejor, color="green", linestyle="--", alpha=0.8,
               label=f"mejor epoca ({mejor}) = el modelo guardado")
    ax.set_xlabel("epoca")
    ax.set_ylabel("loss")
    ax.set_title(f"Curvas de entrenamiento - {tarea}\n"
                 f"{len(train)} epocas completadas, mejor validation en la {mejor}")
    ax.legend()
    ax.grid(alpha=0.3)
    guardar(fig, f"curvas_entrenamiento_{tarea}.png")


def grafico_roc(y, p, split, auc):
    fig, ax = plt.subplots(figsize=(5.4, 5.4))
    fpr, tpr, _ = curva_roc(y, p)
    ax.plot(fpr, tpr, linewidth=2, label=f"ROC  (AUC = {auc:.4f})")
    ax.plot([0, 1], [0, 1], "k--", alpha=0.5, label="azar (AUC = 0.5)")
    ax.set_xlabel("FPR = FP / (FP + TN)\nde los negativos reales, cuantos marque mal")
    ax.set_ylabel("TPR = TP / (TP + FN)\nde los positivos reales, cuantos encontre")
    ax.set_title(f"Curva ROC - presencia - {split}")
    ax.legend(loc="lower right")
    ax.grid(alpha=0.3)
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.02, 1.02)
    guardar(fig, f"roc_presence_{split}.png")


def grafico_pr(y, p, split, auc):
    fig, ax = plt.subplots(figsize=(5.4, 5.4))
    recall, precision, _ = curva_pr(y, p)
    proporcion = float(np.mean(np.asarray(y) == 1))
    ax.plot(recall, precision, linewidth=2, label=f"PR  (AUC = {auc:.4f})")
    ax.axhline(proporcion, color="k", linestyle="--", alpha=0.5,
               label=f"azar (= proporcion de positivos, {proporcion:.3f})")
    ax.set_xlabel("recall  (cobertura de los Monster reales)")
    ax.set_ylabel("precision  (confiabilidad de decir 'Monster')")
    ax.set_title(f"Curva Precision-Recall - presencia - {split}")
    ax.legend(loc="lower left")
    ax.grid(alpha=0.3)
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.02, 1.02)
    guardar(fig, f"pr_presence_{split}.png")


def grafico_umbral(y, p, split, umbral_elegido):
    """El grafico que explica POR QUE el umbral es el que es."""
    barrido = barrido_de_umbral(y, p)
    fig, ax = plt.subplots(figsize=(7.4, 4.6))
    for columna, nombre in [(1, "precision"), (2, "recall"), (3, "F1"), (4, "F2")]:
        ax.plot(barrido[:, 0], barrido[:, columna], label=nombre, linewidth=1.8)
    ax.axvline(umbral_elegido, color="red", linestyle="--",
               label=f"umbral elegido = {umbral_elegido:.4f}")
    ax.set_xlabel("umbral sobre P(monster)")
    ax.set_ylabel("valor de la metrica")
    ax.set_title(f"Efecto del umbral - presencia - {split}\n"
                 "el umbral se eligio maximizando F2 (recall pesa 4x)")
    ax.legend()
    ax.grid(alpha=0.3)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    guardar(fig, f"umbral_{split}.png")


def grafico_matriz(matriz, clases, titulo, nombre):
    matriz = np.asarray(matriz)
    fig, ax = plt.subplots(figsize=(1.5 + 1.3 * len(clases), 1.5 + 1.2 * len(clases)))
    ax.imshow(matriz, cmap="Blues")
    limite = matriz.max() / 2 if matriz.max() else 0
    for i in range(len(clases)):
        for j in range(len(clases)):
            ax.text(j, i, str(matriz[i, j]), ha="center", va="center",
                    color="white" if matriz[i, j] > limite else "black",
                    fontsize=13, fontweight="bold")
    ax.set_xticks(range(len(clases)))
    ax.set_yticks(range(len(clases)))
    ax.set_xticklabels(clases, rotation=20, ha="right")
    ax.set_yticklabels(clases)
    ax.set_xlabel("PREDICHO")
    ax.set_ylabel("REAL")
    ax.set_title(titulo)
    guardar(fig, nombre)


# -------------------------------------------------------------------------
def procesar_split(split):
    print(f"\n{split}:")

    # --- Modelo A ---------------------------------------------------------
    meta = json.loads((ARTIFACTS_DIR / "presence" / "metadata.json").read_text(encoding="utf-8"))
    umbral = float(meta["output"]["threshold"])
    modelo = tf.keras.models.load_model(ARTIFACTS_DIR / "presence" / "model.keras",
                                        compile=False)
    y, logits = recolectar(modelo, cargar("presence", split, barajar=False))
    p = sigmoid(logits).reshape(-1)

    area_roc, area_pr = roc_auc(y, p), pr_auc(y, p)
    grafico_roc(y, p, split, area_roc)
    grafico_pr(y, p, split, area_pr)
    grafico_umbral(y, p, split, umbral)
    from metrics import binary_scores
    s = binary_scores(y, (p >= umbral).astype(int))
    grafico_matriz(s["confusion_matrix"], TASKS["presence"]["classes"],
                   f"Presencia - {split}\nacc {s['accuracy']:.4f} | "
                   f"prec {s['precision']:.4f} | rec {s['recall']:.4f}",
                   f"matriz_presence_{split}.png")
    print(f"    ROC-AUC {area_roc:.4f} | PR-AUC {area_pr:.4f}")

    # --- Modelo B ---------------------------------------------------------
    clases = TASKS["flavor"]["classes"]
    modelo_b = tf.keras.models.load_model(ARTIFACTS_DIR / "flavor" / "model.keras",
                                          compile=False)
    yb, logits_b = recolectar(modelo_b, cargar("flavor", split, barajar=False))
    r = multiclass_scores(yb, softmax(logits_b).argmax(axis=1), clases)
    grafico_matriz(r["confusion_matrix"], clases,
                   f"Sabor - {split}\nacc {r['accuracy']:.4f} | "
                   f"macro-F1 {r['macro_f1']:.4f}",
                   f"matriz_flavor_{split}.png")
    print(f"    macro-F1 {r['macro_f1']:.4f}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--test", action="store_true",
                   help="agrega los graficos de test (re-representa evaluation.json)")
    args = p.parse_args()

    print("Curvas de entrenamiento:")
    for tarea in TASKS:
        curvas_entrenamiento(tarea)

    procesar_split("validation")
    if args.test:
        print("\n[test] Re-representando la evaluacion ya realizada.")
        print("       Mirar estos graficos NO autoriza a cambiar nada del modelo.")
        procesar_split("test")

    print(f"\nTodo en {SALIDA}")


if __name__ == "__main__":
    main()
