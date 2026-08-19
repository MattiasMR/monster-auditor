"""Entrena uno de los dos modelos. Nunca toca test.

Uso:
    python train.py --task presence --epochs 20
    python train.py --task flavor   --epochs 30

Produce en simple/artifacts/<task>/:
    model.keras     los pesos del mejor checkpoint
    history.json    las curvas por epoca
    metadata.json   el CONTRATO + las metricas de validation
"""

import argparse
import json
import random

import numpy as np
import tensorflow as tf

from config import ARTIFACTS_DIR, BATCH_SIZE, DATA_DIR, IMAGE_SIZE, SEED, TASKS
from metrics import (baseline_mayoritaria, binary_scores, choose_threshold,
                     multiclass_scores, pr_auc, sigmoid, softmax)
from model import build_cnn


def fijar_semilla():
    """Misma semilla en Python, NumPy y TensorFlow.

    Aun asi puede haber diferencias minimas por paralelismo y GPU. Por eso
    ademas se guardan versiones y configuracion en metadata.json.
    """
    random.seed(SEED)
    np.random.seed(SEED)
    tf.keras.utils.set_random_seed(SEED)


def cargar(task, split, barajar):
    """Carga una carpeta preparada como tf.data.Dataset.

    label_mode:
      'binary' -> etiqueta 0.0/1.0, forma (batch, 1)   -> Modelo A
      'int'    -> etiqueta 0/1/2,   forma (batch,)     -> Modelo B
    """
    info = TASKS[task]
    return tf.keras.utils.image_dataset_from_directory(
        DATA_DIR / task / split,
        labels="inferred",
        class_names=info["classes"],        # el ORDEN lo manda config.py
        label_mode="binary" if info["units"] == 1 else "int",
        color_mode="rgb",
        image_size=IMAGE_SIZE,
        batch_size=BATCH_SIZE,
        shuffle=barajar,
        seed=SEED,
    ).prefetch(tf.data.AUTOTUNE)


def pesos_de_clase(task):
    """peso_clase = total / (n_clases * ejemplos_de_esa_clase).

    Solo para presencia, que esta desbalanceada (hay el doble de negativos).
    Le sube el costo del error en la clase rara para que el optimizador le
    preste atencion. No duplica ni elimina fotos.
    """
    if task != "presence":
        return None
    cuentas = []
    for clase in TASKS[task]["classes"]:
        cuentas.append(len(list((DATA_DIR / task / "train" / clase).glob("*.jpg"))))
    total = sum(cuentas)
    return {i: total / (len(cuentas) * n) for i, n in enumerate(cuentas)}


def recolectar(modelo, dataset):
    """Devuelve (etiquetas, logits) de un dataset completo, sin barajar."""
    etiquetas, logits = [], []
    for lote_x, lote_y in dataset:
        logits.append(modelo(lote_x, training=False).numpy())
        etiquetas.append(lote_y.numpy())
    return np.concatenate(etiquetas).reshape(-1), np.concatenate(logits)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--task", choices=list(TASKS), required=True)
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--patience", type=int, default=5)
    p.add_argument("--learning-rate", type=float, default=1e-3)
    p.add_argument("--base-filters", type=int, default=16)
    p.add_argument("--dropout", type=float, default=0.2)
    args = p.parse_args()

    fijar_semilla()
    info = TASKS[args.task]
    destino = ARTIFACTS_DIR / args.task
    destino.mkdir(parents=True, exist_ok=True)

    # --- datos: SOLO train y validation. test no se abre aqui --------------
    train = cargar(args.task, "train", barajar=True)
    validation = cargar(args.task, "validation", barajar=False)

    # --- modelo y loss -----------------------------------------------------
    modelo = build_cnn(info["units"], args.base_filters, args.dropout, name=args.task)

    if info["units"] == 1:
        # 1 logit -> BinaryCrossentropy. from_logits=True significa que la loss
        # aplica sigmoid internamente, de forma estable. Por eso el modelo NO
        # lleva activacion final.
        loss = tf.keras.losses.BinaryCrossentropy(from_logits=True)
        monitor = "val_loss"
    else:
        # 3 logits + etiquetas enteras -> SparseCategoricalCrossentropy.
        # "Sparse" = las etiquetas son 0/1/2 y no vectores one-hot.
        loss = tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True)
        monitor = "val_loss"

    modelo.compile(optimizer=tf.keras.optimizers.Adam(args.learning_rate), loss=loss)
    modelo.summary()

    callbacks = [
        # Para cuando validation deja de mejorar y devuelve los mejores pesos.
        tf.keras.callbacks.EarlyStopping(
            monitor=monitor, patience=args.patience, mode="min",
            restore_best_weights=True),
        # Guarda en disco solo el mejor checkpoint, no el ultimo.
        tf.keras.callbacks.ModelCheckpoint(
            destino / "model.keras", monitor=monitor, mode="min",
            save_best_only=True),
    ]

    historial = modelo.fit(train, validation_data=validation,
                           epochs=args.epochs, callbacks=callbacks,
                           class_weight=pesos_de_clase(args.task))

    # --- metricas de VALIDATION, calculadas a mano -------------------------
    modelo = tf.keras.models.load_model(destino / "model.keras", compile=False)
    y, logits = recolectar(modelo, validation)

    if info["units"] == 1:
        probabilidades = sigmoid(logits).reshape(-1)
        umbral, f2 = choose_threshold(y, probabilidades, beta=2.0)
        resultados = binary_scores(y, (probabilidades >= umbral).astype(int))
        resultados["threshold"] = umbral
        resultados["pr_auc"] = pr_auc(y, probabilidades)
        resultados["baseline_clase_mayoritaria"] = baseline_mayoritaria(y)
        salida = {"kind": "logit", "activation": "sigmoid",
                  "positive_class": "monster", "threshold": umbral}
    else:
        predicciones = softmax(logits).argmax(axis=1)
        resultados = multiclass_scores(y, predicciones, info["classes"])
        resultados["baseline_clase_mayoritaria"] = baseline_mayoritaria(y)
        salida = {"kind": "logits", "activation": "softmax", "threshold": None}
        umbral = None

    resultados["ejemplos"] = int(len(y))

    # --- metadata: el contrato que el consumidor necesita ------------------
    metadata = {
        "task": args.task,
        "classes": info["classes"],
        "input": {"shape": [None, *IMAGE_SIZE, 3], "layout": "NHWC",
                  "dtype": "float32", "color": "RGB", "range": [0, 255],
                  "normalizacion": "Rescaling(1/255) dentro del modelo"},
        "output": salida,
        "training": {"seed": SEED, "epochs_pedidas": args.epochs,
                     "epochs_completadas": len(historial.history["loss"]),
                     "batch_size": BATCH_SIZE, "learning_rate": args.learning_rate,
                     "base_filters": args.base_filters, "dropout": args.dropout,
                     "class_weight": pesos_de_clase(args.task),
                     "uso_test": False},
        "validation_metrics": resultados,
        "versions": {"tensorflow": tf.__version__, "numpy": np.__version__},
    }
    (destino / "metadata.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")
    (destino / "history.json").write_text(
        json.dumps(historial.history, indent=2), encoding="utf-8")

    print("\n--- VALIDATION ---")
    print(json.dumps(resultados, indent=2, ensure_ascii=False))
    if umbral is not None:
        print(f"\nUmbral elegido en validation maximizando F2: {umbral:.6f}")
    print(f"\nGuardado en {destino}")


if __name__ == "__main__":
    main()
