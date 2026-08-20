"""Las pocas decisiones fijas del proyecto."""

import os
from pathlib import Path

# 1. Rutas del proyecto y fuente del dataset
ROOT = Path(__file__).resolve().parent


def _dataset_original_dir() -> Path:
    """Devuelve la fuente local, incluso sin permisos para crear enlaces."""
    linked_dir = ROOT / "dataset_original"
    pointer_file = ROOT / ".dataset_original_path"

    if not linked_dir.exists() and pointer_file.is_file():
        saved_path = pointer_file.read_text(encoding="utf-8").strip()
        if saved_path:
            cached_dir = Path(os.path.expanduser(saved_path))
            if cached_dir.is_dir():
                return cached_dir

    return linked_dir


DATASET_ORIGINAL_DIR = _dataset_original_dir()
# KaggleHub puede quedar enlazado directamente a la carpeta del dataset o a una
# carpeta que contiene "MonsterAI - dataset". Aceptamos ambas formas para EC2.
SOURCE_DIR = DATASET_ORIGINAL_DIR / "MonsterAI - dataset"
if not SOURCE_DIR.exists():
    SOURCE_DIR = DATASET_ORIGINAL_DIR
DATA_DIR = ROOT / "data"
ARTIFACTS_DIR = ROOT / "artifacts"

# 2. Contrato común de datos y reproducibilidad
IMAGE_SIZE = (224, 224)
INPUT_SHAPE = (224, 224, 3)
SEED = 34
BATCH_SIZE = 32

# 3. Clases y definición de las dos tareas
FLAVORS = {
    "mango_loco": "Juiced Mango Loco",
    "original": "Monster Energy",
    "ultra_white": "Ultra White",
    "ultra_peachy_keen": "Ultra Peachy Keen",
    "aussie_lemonade": "Aussie Lemonade",
    "zero_sugar": "Monster Energy Zero Sugar",
    "ultra_gold": "Ultra Gold",
}

TASKS = {
    "binary": {"classes": ["no_monster", "monster"], "units": 1},
    "flavor": {"classes": list(FLAVORS), "units": len(FLAVORS)},
}
