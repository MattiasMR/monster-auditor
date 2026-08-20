"""Evalúa test al final. No uses este archivo para elegir hiperparámetros."""

import argparse
import json

from runtime import DEVICE_MODE, configure_tensorflow

import tensorflow as tf
from sklearn.metrics import average_precision_score, accuracy_score, classification_report, f1_score, precision_score, recall_score

from config import ARTIFACTS_DIR, TASKS
from train import load_data, predictions

# 1. Evaluación de una tarea sobre el split test

def evaluate(task: str) -> dict:
    model = tf.keras.models.load_model(ARTIFACTS_DIR / task / "model.keras")
    labels, predicted, probabilities = predictions(model, load_data(task, "test", False), task == "binary")
    if task == "binary":
        return {"accuracy": float(accuracy_score(labels, predicted)),
                "precision": float(precision_score(labels, predicted, zero_division=0)),
                "recall": float(recall_score(labels, predicted, zero_division=0)),
                "f1": float(f1_score(labels, predicted, zero_division=0)),
                "pr_auc": float(average_precision_score(labels, probabilities.reshape(-1))),
                "report": classification_report(labels, predicted, target_names=TASKS[task]["classes"], zero_division=0)}
    return {"accuracy": float(accuracy_score(labels, predicted)),
            "macro_f1": float(f1_score(labels, predicted, average="macro", zero_division=0)),
            "report": classification_report(labels, predicted, target_names=TASKS[task]["classes"], zero_division=0)}

# 2. Apertura explícita de test y guardado de resultados

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--test", action="store_true", help="confirma la evaluación final")
    parser.add_argument("--device", choices=("auto", "gpu", "cpu"), default=DEVICE_MODE)
    args = parser.parse_args()
    if not args.test:
        raise SystemExit("No uses test para decidir. Cuando todo esté final, ejecuta: python evaluate.py --test")
    configure_tensorflow(tf)
    result = {task: evaluate(task) for task in TASKS}
    (ARTIFACTS_DIR / "evaluation.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
