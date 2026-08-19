r"""Agrega NEGATIVOS DIFICILES al dataset preparado.

Un "negativo dificil" es un ejemplo de la clase negativa que se parece mucho a
los positivos. Aqui: latas y botellas de OTRAS marcas.

El problema que resuelve: los 1.395 no_monster originales son escenas
cualesquiera (interiores, objetos, animales). No hay ni una sola lata. Por eso
el modelo nunca pudo aprender "esto es una Monster": le bastaba con aprender
"esto es un producto en primer plano".

Este script NO toca el split de test. Solo agrega a train y validation, asi que
el conjunto protegido sigue siendo el mismo.

Uso:
    .\.venv\Scripts\python.exe agregar_negativos.py negativos_extra
    .\.venv\Scripts\python.exe agregar_negativos.py negativos_extra --quitar
"""

import argparse
import random
import shutil
from pathlib import Path

import imagehash
from PIL import Image, ImageOps

from config import DATA_DIR, IMAGE_SIZE, SEED, VALIDATION_FRACTION

EXTENSIONES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
PREFIJO = "extra_"          # para poder identificarlos y quitarlos despues
DESTINOS = {
    "train": DATA_DIR / "presence" / "train" / "no_monster",
    "validation": DATA_DIR / "presence" / "validation" / "no_monster",
}


def quitar():
    """Borra los negativos agregados, para volver al estado anterior."""
    total = 0
    for carpeta in DESTINOS.values():
        for ruta in carpeta.glob(f"{PREFIJO}*"):
            ruta.unlink()
            total += 1
    print(f"Quitados {total} archivos con prefijo '{PREFIJO}'.")


def agregar(origen):
    rutas = sorted(r for r in Path(origen).iterdir()
                   if r.suffix.lower() in EXTENSIONES)
    if not rutas:
        raise SystemExit(f"No hay imagenes en {origen}")

    cuentas = {"train": 0, "validation": 0}
    for ruta in rutas:
        with Image.open(ruta) as imagen:
            imagen = ImageOps.exif_transpose(imagen).convert("RGB")
            huella = str(imagehash.phash(imagen))

            # Mismo criterio determinista que prepare.py: la misma imagen
            # siempre cae del mismo lado, sin importar el orden.
            rng = random.Random(f"{SEED}:{huella}")
            split = "validation" if rng.random() < VALIDATION_FRACTION else "train"

            destino = DESTINOS[split]
            destino.mkdir(parents=True, exist_ok=True)
            salida = destino / f"{PREFIJO}{huella}.jpg"
            if salida.exists():
                continue        # ya estaba: es un duplicado visual

            imagen.resize((IMAGE_SIZE[1], IMAGE_SIZE[0]), Image.BILINEAR) \
                  .save(salida, "JPEG", quality=90)
            cuentas[split] += 1

    print(f"\nAgregados como no_monster:")
    print(f"  train      : {cuentas['train']}")
    print(f"  validation : {cuentas['validation']}")
    print(f"  test       : 0   (el split protegido no se toca)")

    print("\nTotales de la clase no_monster ahora:")
    for split, carpeta in DESTINOS.items():
        n = len(list(carpeta.glob("*.jpg")))
        extra = len(list(carpeta.glob(f"{PREFIJO}*")))
        print(f"  {split:11s} {n:5d}  (de los cuales {extra} son negativos dificiles)")

    print("""
SIGUIENTE PASO
  1. Guarda una copia del modelo actual para poder comparar:
       Copy-Item artifacts\\presence artifacts\\presence_antes -Recurse
  2. Reentrena SOLO presencia:
       .\\.venv\\Scripts\\python.exe train.py --task presence --epochs 25 --patience 5
  3. Vuelve a medir con tus fotos:
       .\\.venv\\Scripts\\python.exe probar_carpeta.py fotos_telefono --esperado no_monster
  4. Compara el antes y el despues. Eso es un experimento, no una corazonada.
""")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("carpeta", nargs="?", help="carpeta con las imagenes a agregar")
    p.add_argument("--quitar", action="store_true",
                   help="borra los negativos agregados y deja todo como estaba")
    args = p.parse_args()

    if args.quitar:
        quitar()
    elif args.carpeta:
        agregar(args.carpeta)
    else:
        p.error("indica una carpeta, o usa --quitar")


if __name__ == "__main__":
    main()
