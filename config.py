"""Las pocas decisiones fijas del proyecto."""

from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATASET_ORIGINAL_DIR = ROOT / "dataset_original"
# KaggleHub puede quedar enlazado directamente a la carpeta del dataset o a una
# carpeta que contiene "MonsterAI - dataset". Aceptamos ambas formas para EC2.
SOURCE_DIR = DATASET_ORIGINAL_DIR / "MonsterAI - dataset"
if not SOURCE_DIR.exists():
    SOURCE_DIR = DATASET_ORIGINAL_DIR
DATA_DIR = ROOT / "data"
ARTIFACTS_DIR = ROOT / "artifacts"

IMAGE_SIZE = (224, 224)
INPUT_SHAPE = (224, 224, 3)
SEED = 34
BATCH_SIZE = 32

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
