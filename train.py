"""Entrena un modelo usando train y validation. Nunca abre test."""

import argparse
import json
from pathlib import Path

from runtime import DEVICE_MODE, configure_tensorflow

import numpy as np
import tensorflow as tf
from sklearn.metrics import average_precision_score, accuracy_score, f1_score, precision_score, recall_score

from config import ARTIFACTS_DIR, BATCH_SIZE, DATA_DIR, IMAGE_SIZE, SEED, TASKS
from model import build_cnn

# 1. Carga de train, validation o test

def load_data(task: str, split: str, shuffle: bool) -> tf.data.Dataset:
    info = TASKS[task]
    dataset = tf.keras.utils.image_dataset_from_directory(
        DATA_DIR / task / split, class_names=info["classes"], color_mode="rgb",
        label_mode="binary" if info["units"] == 1 else "int", image_size=IMAGE_SIZE,
        batch_size=BATCH_SIZE, shuffle=shuffle, seed=SEED,
    )
    # prepare_dataset.py ya dejo todas las imagenes como JPEG RGB valido. No se
    # omiten lotes aqui: Keras conoce el largo real de cada epoca.
    return dataset.prefetch(tf.data.AUTOTUNE)

# 2. Conversión de salidas y cálculo de métricas

def predictions(model: tf.keras.Model, dataset: tf.data.Dataset, binary: bool):
    labels, probabilities = [], []
    for images, batch_labels in dataset:
        labels.extend(batch_labels.numpy().reshape(-1).astype(int))
        probabilities.append(model(images, training=False).numpy())
    probability_array = np.concatenate(probabilities)
    predicted = (probability_array.reshape(-1) >= 0.5).astype(int) if binary else probability_array.argmax(axis=1)
    return np.asarray(labels), predicted, probability_array


def scores(labels, predicted, probabilities, task: str) -> dict:
    if task == "binary":
        return {
            "accuracy": float(accuracy_score(labels, predicted)),
            "precision": float(precision_score(labels, predicted, zero_division=0)),
            "recall": float(recall_score(labels, predicted, zero_division=0)),
            "f1": float(f1_score(labels, predicted, zero_division=0)),
            "pr_auc": float(average_precision_score(labels, probabilities.reshape(-1))),
        }
    return {
        "accuracy": float(accuracy_score(labels, predicted)),
        "macro_f1": float(f1_score(labels, predicted, average="macro", zero_division=0)),
    }

# 3. Construcción y compilación de la CNN

def compile_model(task: str, filters: int, dropout: float, learning_rate: float) -> tf.keras.Model:
    model = build_cnn(TASKS[task]["units"], filters, dropout, task)
    if task == "binary":
        model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate),
                      loss="binary_crossentropy",
                      metrics=["accuracy", tf.keras.metrics.AUC(curve="PR", name="pr_auc")])
    else:
        model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate),
                      loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    return model

# 4. Entrenamiento final y persistencia de artefactos

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", required=True, choices=TASKS)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--patience", type=int, default=4)
    parser.add_argument("--filters", type=int, default=16)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--use-best", action="store_true",
                        help="usa artifacts/<task>/best_params.json creado por tune.py")
    parser.add_argument("--device", choices=("auto", "gpu", "cpu"), default=DEVICE_MODE,
                        help="auto=GPU si existe, gpu=exige GPU, cpu=la fuerza")
    args = parser.parse_args()

    # runtime.py ya leyo --device antes de importar TensorFlow.
    configure_tensorflow(tf)

    if args.use_best:
        best_file = ARTIFACTS_DIR / args.task / "best_params.json"
        if not best_file.exists():
            raise SystemExit(f"No existe {best_file}. Ejecuta tune.py primero.")
        best = json.loads(best_file.read_text(encoding="utf-8"))["best_params"]
        args.filters = int(best["filters"])
        args.dropout = float(best["dropout"])
        args.learning_rate = float(best["learning_rate"])
        print(f"Usando mejores parametros: {best}")

    tf.keras.utils.set_random_seed(SEED)
    destination = ARTIFACTS_DIR / args.task
    destination.mkdir(parents=True, exist_ok=True)
    train = load_data(args.task, "train", True)
    validation = load_data(args.task, "validation", False)
    model = compile_model(args.task, args.filters, args.dropout, args.learning_rate)
    callbacks = [
        tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=args.patience,
                                         restore_best_weights=True),
        tf.keras.callbacks.ModelCheckpoint(destination / "model.keras", monitor="val_loss",
                                           save_best_only=True),
    ]
    history = model.fit(train, validation_data=validation, epochs=args.epochs, callbacks=callbacks)
    model = tf.keras.models.load_model(destination / "model.keras")
    labels, predicted, probabilities = predictions(model, validation, args.task == "binary")
    result = scores(labels, predicted, probabilities, args.task)
    metadata = {
        "task": args.task, "classes": TASKS[args.task]["classes"], "image_size": 224,
        "threshold": 0.5 if args.task == "binary" else None,
        "validation": result,
        "training": {"seed": SEED, "epochs": len(history.history["loss"]),
                     "filters": args.filters, "dropout": args.dropout,
                     "learning_rate": args.learning_rate, "device_request": args.device},
    }
    (destination / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    (destination / "history.json").write_text(json.dumps(history.history, indent=2), encoding="utf-8")
    print("\nVALIDATION")
    print(json.dumps(result, indent=2))
    print(f"Modelo guardado en {destination}")


if __name__ == "__main__":
    main()
