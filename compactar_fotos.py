r"""Deja las fotos de prueba a 224x224 para poder borrar los originales.

Las 17 fotos del telefono pesan 77 MB en original y son la evidencia del
experimento fuera de dominio. A 224x224 pesan unos 250 KB y dan exactamente el
mismo resultado, porque el pipeline las redimensiona a ese tamano igual.

    .\.venv\Scripts\python.exe compactar_fotos.py fotos_telefono fotos_prueba
"""

import sys
from pathlib import Path

from PIL import Image, ImageOps

EXTENSIONES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

origen = Path(sys.argv[1] if len(sys.argv) > 1 else "fotos_telefono")
destino = Path(sys.argv[2] if len(sys.argv) > 2 else "fotos_prueba")
destino.mkdir(exist_ok=True)

n = 0
for ruta in sorted(origen.iterdir()):
    if ruta.suffix.lower() not in EXTENSIONES:
        continue
    with Image.open(ruta) as imagen:
        imagen = ImageOps.exif_transpose(imagen).convert("RGB")
        imagen.resize((224, 224), Image.BILINEAR).save(
            destino / f"{ruta.stem[:40]}.jpg", "JPEG", quality=90)
    n += 1

total = sum(f.stat().st_size for f in destino.iterdir())
print(f"{n} imagenes en {destino}/  ({total/1024:.0f} KB)")
print(f"\nComprueba que dan el mismo resultado y recien entonces borra el original:")
print(f"  .\\.venv\\Scripts\\python.exe probar_carpeta.py {destino} --esperado no_monster")
