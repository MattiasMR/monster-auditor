"""Descarga el dataset de Kaggle una vez y lo enlaza como dataset_original/."""

import kagglehub
from pathlib import Path

from config import DATASET_ORIGINAL_DIR

path = kagglehub.dataset_download("chimekchimonides/monster-energy-drink-dataset")
downloaded = Path(path).resolve()

if DATASET_ORIGINAL_DIR.exists() or DATASET_ORIGINAL_DIR.is_symlink():
    if DATASET_ORIGINAL_DIR.resolve() != downloaded:
        raise SystemExit(
            f"{DATASET_ORIGINAL_DIR} ya existe y no apunta a la descarga de Kaggle. "
            "No se borro nada. Revisa esa carpeta antes de continuar."
        )
else:
    # En Linux/EC2 es un enlace: no duplica los ~17 GB que KaggleHub guarda
    # en ~/.cache. prepare_dataset.py sabe seguir este directorio.
    DATASET_ORIGINAL_DIR.symlink_to(downloaded, target_is_directory=True)

print(f"Dataset de Kaggle en cache: {downloaded}")
print(f"Enlace creado/verificado: {DATASET_ORIGINAL_DIR} -> {downloaded}")
print("Ahora ejecuta: python prepare_dataset.py --clean")
