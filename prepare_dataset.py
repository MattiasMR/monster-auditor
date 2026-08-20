"""Crea los tres splits sin tocar dataset_original.

Uso:
    python prepare_dataset.py --clean

El dataset publicado trae train y val. Aqui usamos su val como TEST final y
separamos 20 % de su train como VALIDATION. Cada imagen se convierte a JPEG RGB
de 224x224: asi WebP, PNG con perfiles raros y canales inesperados no llegan al
entrenamiento. dataset_original queda intacto y data/ se puede recrear.
"""

import argparse
import os
import random
import shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from PIL import Image, ImageOps, UnidentifiedImageError

from config import DATA_DIR, FLAVORS, SEED, SOURCE_DIR

# 1. Formatos y paralelismo
EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
VALIDATION_FRACTION = 0.20
# Decodificar y escribir imágenes mezcla CPU e I/O. Más hilos que este límite
# suelen saturar el disco de una laptop sin mejorar el tiempo total.
WORKERS = min(8, max(2, os.cpu_count() or 2))

# 2. Lectura y normalización de cada imagen

def images(folder: Path) -> list[Path]:
    return sorted(path for path in folder.iterdir() if path.suffix.lower() in EXTENSIONS)


def convert_image(path: Path, destination: Path) -> bool:
    """Convierte una imagen; devuelve False si está dañada o es ilegible."""
    try:
        with Image.open(path) as image:
            # Exif corrige fotos tomadas de lado. Algunos PNG usan paleta con
            # transparencia en bytes: se compone sobre blanco porque JPEG/RGB
            # no tiene canal alpha.
            image = ImageOps.exif_transpose(image)
            if image.mode == "P" and isinstance(image.info.get("transparency"), bytes):
                try:
                    image.apply_transparency()
                except (IndexError, ValueError):
                    pass
                image = image.convert("RGBA")
            if image.mode in {"RGBA", "LA"}:
                background = Image.new("RGB", image.size, "white")
                background.paste(image, mask=image.getchannel("A"))
                image = background
            else:
                image = image.convert("RGB")
            image = image.resize((224, 224), Image.Resampling.BILINEAR)
            image.save(destination, "JPEG", quality=90)
        return True
    except (UnidentifiedImageError, OSError, ValueError):
        return False


def copy_images(paths: list[Path], destination: Path) -> int:
    destination.mkdir(parents=True, exist_ok=True)
    jobs = ((path, destination / f"{index:05d}.jpg") for index, path in enumerate(paths))
    saved = 0
    skipped = 0
    total = len(paths)

    with ThreadPoolExecutor(max_workers=WORKERS) as executor:
        for completed, converted in enumerate(executor.map(lambda job: convert_image(*job), jobs), 1):
            if converted:
                saved += 1
            else:
                skipped += 1
            if completed % 100 == 0 or completed == total:
                print(f"  {destination.name}: {completed}/{total} imágenes", end="\r", flush=True)

    if total:
        print(" " * 80, end="\r")
    if skipped:
        print(f"  {destination}: se omitieron {skipped} archivos ilegibles")
    return saved

# 3. Split reproducible y organización por clase

def split_train(paths: list[Path], key: str) -> tuple[list[Path], list[Path]]:
    shuffled = paths.copy()
    random.Random(f"{SEED}:{key}").shuffle(shuffled)
    cut = max(1, int(len(shuffled) * (1 - VALIDATION_FRACTION)))
    return shuffled[:cut], shuffled[cut:]


def prepare_class(paths: list[Path], task: str, label: str, key: str) -> None:
    train, validation = split_train(paths, key)
    counts = {
        "train": copy_images(train, DATA_DIR / task / "train" / label),
        "validation": copy_images(validation, DATA_DIR / task / "validation" / label),
    }
    print(f"{task:7} {label:20} train={counts['train']:4} val={counts['validation']:4}")


def prepare_binary() -> None:
    print("\nMODELO A: Monster / no_monster")
    binary = SOURCE_DIR / "binary_data"
    extra = Path("negativos_dificiles")
    for source_name, label in (("Monster", "monster"), ("Not_Monster", "no_monster")):
        source_train = images(binary / "train" / source_name)
        if label == "no_monster" and extra.exists():
            source_train += images(extra)
        prepare_class(source_train, "binary", label, f"binary:{label}")
        test_count = copy_images(images(binary / "val" / source_name),
                                 DATA_DIR / "binary" / "test" / label)
        print(f"{'':7} {'':20} test ={test_count:4}")


def prepare_flavor() -> None:
    print("\nMODELO B: siete sabores")
    flavors = SOURCE_DIR / "data"
    for label, source_name in FLAVORS.items():
        prepare_class(images(flavors / "train" / source_name), "flavor", label,
                      f"flavor:{label}")
        test_count = copy_images(images(flavors / "val" / source_name),
                                 DATA_DIR / "flavor" / "test" / label)
        print(f"{'':7} {'':20} test ={test_count:4}")

# 4. Interfaz de línea de comandos

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--clean", action="store_true",
                        help="borra solo data/ y la regenera como JPEG RGB valido")
    args = parser.parse_args()

    if not SOURCE_DIR.exists():
        raise SystemExit(f"No existe la fuente: {SOURCE_DIR}")
    if DATA_DIR.exists() and not args.clean:
        raise SystemExit("data/ ya existe. Usa --clean para regenerarla.")
    if DATA_DIR.exists():
        shutil.rmtree(DATA_DIR)

    print(f"Convirtiendo imágenes con hasta {WORKERS} hilos...")
    prepare_binary()
    prepare_flavor()
    print("\nListo. dataset_original no fue modificado.")
    print("Ahora ejecuta: python train.py --task binary")


if __name__ == "__main__":
    main()
