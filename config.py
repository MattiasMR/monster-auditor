"""Contrato central del proyecto. Todo lo que otros scripts deben respetar.

Si algo aqui cambia, cambia en todo el proyecto. Esa es la unica razon
por la que este archivo existe.
"""

from pathlib import Path

# --- rutas ---------------------------------------------------------------
ROOT = Path(__file__).resolve().parent
RAW_DIR = ROOT / "data" / "raw"           # descarga original, no se modifica
DATA_DIR = ROOT / "data" / "prepared"     # dataset entrenable (lo crea prepare.py)
ARTIFACTS_DIR = ROOT / "artifacts"        # modelos, metadata y reportes

# --- contrato de la imagen ----------------------------------------------
IMAGE_SIZE = (224, 224)                      # (alto, ancho)
INPUT_SHAPE = (224, 224, 3)                  # alto, ancho, canales RGB
SEED = 42
BATCH_SIZE = 32

# --- clases (el ORDEN es parte del contrato: define el indice del logit) --
PRESENCE_CLASSES = ["no_monster", "monster"]                 # 1 logit, positivo = monster
FLAVOR_CLASSES = ["mango_loco", "original", "ultra_white"]   # 3 logits, indices 0,1,2

TASKS = {
    "presence": {"classes": PRESENCE_CLASSES, "units": 1},
    "flavor": {"classes": FLAVOR_CLASSES, "units": 3},
}

# Fraccion del split remoto de entrenamiento que se aparta como validation.
VALIDATION_FRACTION = 0.20
