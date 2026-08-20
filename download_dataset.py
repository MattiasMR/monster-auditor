"""Descarga el dataset una vez y lo deja disponible sin duplicarlo."""

import os
import subprocess
from pathlib import Path

import kagglehub

# 1. Configuración de la descarga y acceso local
PROJECT_DIR = Path(__file__).resolve().parent
LINK_DIR = PROJECT_DIR / "dataset_original"
POINTER_FILE = PROJECT_DIR / ".dataset_original_path"
DATASET_ID = "chimekchimonides/monster-energy-drink-dataset"

# 2. Utilidades para enlaces simbólicos y junctions

def points_to(path: Path, target: Path) -> bool:
    """Comprueba un enlace existente sin fallar con enlaces rotos."""
    try:
        return path.resolve(strict=False) == target.resolve(strict=False)
    except OSError:
        return False


def create_directory_link(target: Path) -> str | None:
    """Crea un enlace sin copiar el dataset; devuelve el tipo de enlace."""
    try:
        LINK_DIR.symlink_to(target, target_is_directory=True)
        return "enlace simbólico"
    except OSError as symlink_error:
        if os.name != "nt":
            print(f"No se pudo crear el enlace simbólico: {symlink_error}")
            return None

    # Una junction funciona en Windows sin modo desarrollador ni administrador.
    result = subprocess.run(
        ["cmd.exe", "/d", "/c", "mklink", "/J", str(LINK_DIR), str(target)],
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode == 0 and LINK_DIR.is_dir():
        return "junction de Windows"

    detail = (result.stderr or result.stdout).strip()
    print(f"No se pudo crear ni enlace ni junction: {detail}")
    return None

# 3. Descarga y configuración final de la ruta

path = kagglehub.dataset_download(DATASET_ID)
downloaded = Path(path).resolve()

if LINK_DIR.exists() or LINK_DIR.is_symlink():
    if not points_to(LINK_DIR, downloaded):
        raise SystemExit(
            f"{LINK_DIR} ya existe y no apunta a la descarga de Kaggle. "
            "No se borro nada. Revisa esa carpeta antes de continuar."
        )
    access_mode = "enlace existente"
else:
    # No duplica los ~17 GB que KaggleHub guarda en su caché.
    access_mode = create_directory_link(downloaded)

if access_mode:
    # Un archivo antiguo ya no puede interferir con el enlace creado.
    if POINTER_FILE.exists():
        POINTER_FILE.unlink()
    dataset_path = LINK_DIR
    message = f"Acceso configurado con {access_mode}: {LINK_DIR} -> {downloaded}"
else:
    # Último recurso sin privilegios. config.py entiende este archivo, por lo
    # que prepare_dataset.py usará la caché directamente y no habrá otra descarga.
    POINTER_FILE.write_text(str(downloaded), encoding="utf-8")
    dataset_path = downloaded
    message = f"Acceso configurado directamente a la caché: {downloaded}"

print(f"Dataset de Kaggle en cache: {downloaded}")
print(message)
print(f"Dataset disponible para el proyecto en: {dataset_path}")
print("Ahora ejecuta: python prepare_dataset.py --clean")
