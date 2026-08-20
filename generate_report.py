"""Genera métricas y gráficos desde modelos ya entrenados; nunca entrena.

Uso:
    python generate_report.py --device cpu

Lee history.json para las curvas de aprendizaje y ejecuta una sola pasada de
inferencia sobre test para ROC/PR, matrices de confusión y métricas por clase.
"""

import argparse
import json
from pathlib import Path

from runtime import DEVICE_MODE, configure_tensorflow

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
    top_k_accuracy_score,
)
from sklearn.preprocessing import label_binarize

from config import ARTIFACTS_DIR, FLAVORS, TASKS
from train import load_data, predictions

# 1. Configuración visual y carpeta de salida
REPORTS_DIR = Path(__file__).resolve().parent / "reports"
GREEN = "#66b447"
DARK = "#172126"
ORANGE = "#f28c28"
BLUE = "#3478bf"

# 2. Curvas de entrenamiento y matrices de confusión

def save_figure(figure: plt.Figure, name: str) -> None:
    REPORTS_DIR.mkdir(exist_ok=True)
    figure.savefig(REPORTS_DIR / name, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(figure)


def history(task: str) -> dict[str, list[float]]:
    path = ARTIFACTS_DIR / task / "history.json"
    if not path.is_file():
        raise SystemExit(f"Falta {path}; no se pueden reconstruir las curvas de entrenamiento.")
    return json.loads(path.read_text(encoding="utf-8"))


def plot_history(task: str) -> None:
    values = history(task)
    metrics = [("loss", "Pérdida"), ("accuracy", "Accuracy")]
    if task == "binary" and "pr_auc" in values:
        metrics.append(("pr_auc", "PR-AUC"))

    figure, axes = plt.subplots(1, len(metrics), figsize=(5.4 * len(metrics), 4.3))
    axes_array = np.atleast_1d(axes)
    epochs = np.arange(1, len(values["loss"]) + 1)
    for axis, (key, title) in zip(axes_array, metrics, strict=True):
        axis.plot(epochs, values[key], color=GREEN, linewidth=2.2, label="Train")
        axis.plot(epochs, values[f"val_{key}"], color=ORANGE, linewidth=2.2,
                  label="Validation")
        axis.set(title=title, xlabel="Época")
        axis.grid(alpha=0.2)
        axis.legend(frameon=False)
    figure.suptitle(f"Curvas de aprendizaje — Modelo {'A' if task == 'binary' else 'B'}",
                    fontsize=15, fontweight="bold")
    figure.tight_layout()
    save_figure(figure, f"01_entrenamiento_{task}.png")


def plot_confusion(matrix: np.ndarray, labels: list[str], title: str, name: str) -> None:
    row_totals = matrix.sum(axis=1, keepdims=True)
    normalized = np.divide(matrix, row_totals, where=row_totals != 0)
    size = max(6.0, len(labels) * 1.05)
    figure, axis = plt.subplots(figsize=(size, size * 0.88))
    image = axis.imshow(normalized, cmap="Greens", vmin=0, vmax=1)
    for row in range(matrix.shape[0]):
        for column in range(matrix.shape[1]):
            percent = normalized[row, column] * 100
            color = "white" if normalized[row, column] > 0.55 else DARK
            axis.text(column, row, f"{matrix[row, column]}\n{percent:.0f}%",
                      ha="center", va="center", color=color, fontsize=9)
    axis.set(
        title=title,
        xlabel="Clase predicha",
        ylabel="Clase real",
        xticks=np.arange(len(labels)),
        yticks=np.arange(len(labels)),
        xticklabels=labels,
        yticklabels=labels,
    )
    axis.tick_params(axis="x", rotation=35)
    figure.colorbar(image, ax=axis, fraction=0.046, pad=0.04, label="Proporción por clase real")
    figure.tight_layout()
    save_figure(figure, name)

# 3. Métricas, ROC y Precision-Recall del modelo binario

def binary_report(labels: np.ndarray, probabilities: np.ndarray) -> dict:
    scores = probabilities.reshape(-1)
    predicted = (scores >= 0.5).astype(int)
    matrix = confusion_matrix(labels, predicted, labels=[0, 1])
    tn, fp, fn, tp = (int(value) for value in matrix.ravel())
    fpr, tpr, _ = roc_curve(labels, scores)
    precision_curve, recall_curve, _ = precision_recall_curve(labels, scores)
    roc_auc = float(roc_auc_score(labels, scores))
    pr_auc = float(average_precision_score(labels, scores))

    figure, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    axes[0].plot(fpr, tpr, color=GREEN, linewidth=2.4, label=f"ROC-AUC = {roc_auc:.3f}")
    axes[0].plot([0, 1], [0, 1], color="#888888", linestyle="--", label="Azar")
    axes[0].set(xlabel="Tasa de falsos positivos", ylabel="Tasa de verdaderos positivos",
                title="Curva ROC — Modelo A", xlim=(0, 1), ylim=(0, 1.02))
    axes[0].legend(frameon=False, loc="lower right")
    axes[0].grid(alpha=0.2)

    prevalence = float(labels.mean())
    axes[1].plot(recall_curve, precision_curve, color=ORANGE, linewidth=2.4,
                 label=f"PR-AUC = {pr_auc:.3f}")
    axes[1].axhline(prevalence, color="#888888", linestyle="--",
                    label=f"Base positiva = {prevalence:.3f}")
    axes[1].set(xlabel="Recall", ylabel="Precision", title="Curva Precision–Recall — Modelo A",
                xlim=(0, 1), ylim=(0, 1.02))
    axes[1].legend(frameon=False, loc="lower left")
    axes[1].grid(alpha=0.2)
    figure.tight_layout()
    save_figure(figure, "02_binary_roc_pr.png")

    plot_confusion(matrix, ["No Monster", "Monster"],
                   "Matriz de confusión — Modelo A (test)", "03_binary_confusion.png")
    return {
        "support": int(labels.size),
        "accuracy": float(accuracy_score(labels, predicted)),
        "balanced_accuracy": float(balanced_accuracy_score(labels, predicted)),
        "precision": float(precision_score(labels, predicted, zero_division=0)),
        "recall_sensitivity": float(recall_score(labels, predicted, zero_division=0)),
        "specificity": float(tn / (tn + fp)),
        "f1": float(f1_score(labels, predicted, zero_division=0)),
        "roc_auc": roc_auc,
        "pr_auc_average_precision": pr_auc,
        "positive_prevalence": prevalence,
        "confusion": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
    }

# 4. Métricas multiclase y ROC one-vs-rest

def flavor_report(labels: np.ndarray, probabilities: np.ndarray) -> tuple[dict, dict]:
    predicted = probabilities.argmax(axis=1)
    class_keys = TASKS["flavor"]["classes"]
    display_names = [FLAVORS[key].replace("Monster Energy ", "") for key in class_keys]
    matrix = confusion_matrix(labels, predicted, labels=np.arange(len(class_keys)))
    plot_confusion(matrix, display_names, "Matriz de confusión — Modelo B (test)",
                   "04_flavor_confusion.png")

    report = classification_report(labels, predicted, labels=np.arange(len(class_keys)),
                                   target_names=class_keys, output_dict=True, zero_division=0)
    x = np.arange(len(class_keys))
    width = 0.25
    figure, axis = plt.subplots(figsize=(12, 5.2))
    axis.bar(x - width, [report[key]["precision"] for key in class_keys], width,
             label="Precision", color=BLUE)
    axis.bar(x, [report[key]["recall"] for key in class_keys], width,
             label="Recall", color=ORANGE)
    axis.bar(x + width, [report[key]["f1-score"] for key in class_keys], width,
             label="F1", color=GREEN)
    axis.set(title="Métricas por sabor — Modelo B (test)", ylabel="Puntuación",
             xticks=x, xticklabels=display_names, ylim=(0, 1.08))
    axis.tick_params(axis="x", rotation=30)
    axis.legend(frameon=False, ncol=3)
    axis.grid(axis="y", alpha=0.2)
    figure.tight_layout()
    save_figure(figure, "05_flavor_metricas_por_clase.png")

    binary_labels = label_binarize(labels, classes=np.arange(len(class_keys)))
    per_class_auc: dict[str, float] = {}
    figure, axis = plt.subplots(figsize=(8, 6))
    colors = plt.colormaps["tab10"](np.linspace(0, 1, len(class_keys)))
    for index, (key, color) in enumerate(zip(class_keys, colors, strict=True)):
        class_fpr, class_tpr, _ = roc_curve(binary_labels[:, index], probabilities[:, index])
        area = float(roc_auc_score(binary_labels[:, index], probabilities[:, index]))
        per_class_auc[key] = area
        axis.plot(class_fpr, class_tpr, linewidth=1.8, color=color,
                  label=f"{display_names[index]} ({area:.2f})")
    macro_roc_auc = float(roc_auc_score(labels, probabilities, multi_class="ovr", average="macro"))
    axis.plot([0, 1], [0, 1], color="#888888", linestyle="--", label="Azar")
    axis.set(title=f"ROC one-vs-rest — Modelo B (macro AUC = {macro_roc_auc:.3f})",
             xlabel="Tasa de falsos positivos", ylabel="Tasa de verdaderos positivos",
             xlim=(0, 1), ylim=(0, 1.02))
    axis.legend(frameon=False, fontsize=8, loc="lower right")
    axis.grid(alpha=0.2)
    figure.tight_layout()
    save_figure(figure, "06_flavor_roc_ovr.png")

    per_class = {
        key: {
            "precision": float(report[key]["precision"]),
            "recall": float(report[key]["recall"]),
            "f1": float(report[key]["f1-score"]),
            "support": int(report[key]["support"]),
            "roc_auc_ovr": per_class_auc[key],
        }
        for key in class_keys
    }
    summary = {
        "support": int(labels.size),
        "accuracy": float(accuracy_score(labels, predicted)),
        "balanced_accuracy": float(balanced_accuracy_score(labels, predicted)),
        "macro_precision": float(report["macro avg"]["precision"]),
        "macro_recall": float(report["macro avg"]["recall"]),
        "macro_f1": float(report["macro avg"]["f1-score"]),
        "weighted_f1": float(report["weighted avg"]["f1-score"]),
        "top_2_accuracy": float(top_k_accuracy_score(
            labels, probabilities, k=2, labels=np.arange(len(class_keys)))),
        "macro_roc_auc_ovr": macro_roc_auc,
        "macro_average_precision_ovr": float(
            average_precision_score(binary_labels, probabilities, average="macro")),
        "confusion_matrix": matrix.tolist(),
    }
    return summary, per_class

# 5. Informe Markdown reproducible

def markdown(metrics: dict) -> str:
    binary = metrics["binary"]
    flavor = metrics["flavor"]
    rows = []
    for key, values in metrics["flavor_per_class"].items():
        rows.append(
            f"| `{key}` | {values['precision']:.3f} | {values['recall']:.3f} | "
            f"{values['f1']:.3f} | {values['roc_auc_ovr']:.3f} | {values['support']} |"
        )
    return f"""# Informe de métricas — Monster Auditor

Generado desde los modelos ya entrenados. No hubo reentrenamiento ni ajuste de
pesos: se leyeron los historiales guardados y se ejecutó inferencia sobre test.

## Modelo A — Monster / no Monster

| Métrica | Test |
|---|---:|
| Accuracy | {binary['accuracy']:.3f} |
| Balanced accuracy | {binary['balanced_accuracy']:.3f} |
| Precision | {binary['precision']:.3f} |
| Recall / sensibilidad | {binary['recall_sensitivity']:.3f} |
| Especificidad | {binary['specificity']:.3f} |
| F1 | {binary['f1']:.3f} |
| ROC-AUC | {binary['roc_auc']:.3f} |
| PR-AUC / average precision | {binary['pr_auc_average_precision']:.3f} |

Confusión: TN={binary['confusion']['tn']}, FP={binary['confusion']['fp']},
FN={binary['confusion']['fn']}, TP={binary['confusion']['tp']}.

![ROC y Precision–Recall](02_binary_roc_pr.png)

![Matriz binaria](03_binary_confusion.png)

## Modelo B — siete sabores

| Métrica | Test |
|---|---:|
| Accuracy | {flavor['accuracy']:.3f} |
| Balanced accuracy | {flavor['balanced_accuracy']:.3f} |
| Macro precision | {flavor['macro_precision']:.3f} |
| Macro recall | {flavor['macro_recall']:.3f} |
| Macro-F1 | {flavor['macro_f1']:.3f} |
| Weighted-F1 | {flavor['weighted_f1']:.3f} |
| Top-2 accuracy | {flavor['top_2_accuracy']:.3f} |
| Macro ROC-AUC OvR | {flavor['macro_roc_auc_ovr']:.3f} |
| Macro average precision OvR | {flavor['macro_average_precision_ovr']:.3f} |

| Sabor | Precision | Recall | F1 | ROC-AUC OvR | Soporte |
|---|---:|---:|---:|---:|---:|
{chr(10).join(rows)}

![Matriz de sabores](04_flavor_confusion.png)

![Métricas por sabor](05_flavor_metricas_por_clase.png)

![ROC por sabor](06_flavor_roc_ovr.png)

## Curvas de aprendizaje

Estas curvas provienen de `history.json`; train y validation se registraron
durante el entrenamiento original.

![Entrenamiento Modelo A](01_entrenamiento_binary.png)

![Entrenamiento Modelo B](01_entrenamiento_flavor.png)

## Lectura honesta

El Modelo A tiene buen desempeño y la PR-AUC es especialmente informativa por
el desbalance de test. El Modelo B es más débil y test solo contiene 75 casos;
las curvas por sabor deben presentarse junto al soporte y la matriz de
confusión, no como evidencia aislada. Estos resultados ya son finales: no se
usarán para escoger nuevos hiperparámetros.
"""


# 6. Ejecución sobre los modelos guardados, sin reentrenar
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", choices=("auto", "gpu", "cpu"), default=DEVICE_MODE)
    parser.parse_args()
    configure_tensorflow(tf)

    for task in TASKS:
        if not (ARTIFACTS_DIR / task / "model.keras").is_file():
            raise SystemExit(f"Falta artifacts/{task}/model.keras.")
        plot_history(task)

    binary_model = tf.keras.models.load_model(ARTIFACTS_DIR / "binary" / "model.keras")
    binary_labels, _, binary_probabilities = predictions(
        binary_model, load_data("binary", "test", False), True)
    flavor_model = tf.keras.models.load_model(ARTIFACTS_DIR / "flavor" / "model.keras")
    flavor_labels, _, flavor_probabilities = predictions(
        flavor_model, load_data("flavor", "test", False), False)

    flavor_summary, flavor_per_class = flavor_report(flavor_labels, flavor_probabilities)
    metrics = {
        "source": "modelos guardados + inferencia sobre test; sin reentrenamiento",
        "binary": binary_report(binary_labels, binary_probabilities),
        "flavor": flavor_summary,
        "flavor_per_class": flavor_per_class,
    }
    REPORTS_DIR.mkdir(exist_ok=True)
    (REPORTS_DIR / "metricas.json").write_text(
        json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")
    (REPORTS_DIR / "RESUMEN_METRICAS.md").write_text(markdown(metrics), encoding="utf-8")
    print(f"Informe listo en {REPORTS_DIR}")


if __name__ == "__main__":
    main()
