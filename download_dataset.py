"""Descarga el dataset de Kaggle directamente en dataset_original/."""

import kagglehub

from config import DATASET_ORIGINAL_DIR

path = kagglehub.dataset_download(
    "chimekchimonides/monster-energy-drink-dataset",
    output_dir=str(DATASET_ORIGINAL_DIR),
)
print(f"Dataset descargado en: {path}")
print("Ahora ejecuta: python prepare_dataset.py --clean")
