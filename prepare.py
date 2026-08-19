"""raw -> dataset entrenable, en un solo paso legible.

Lee la descarga que ya existe en data/raw y produce data/prepared/ con la
estructura de carpetas que Keras entiende.

Las tres decisiones que importan:

  1. AGRUPAR imagenes visualmente iguales usando pHash. Dos archivos distintos
     pueden ser la misma foto recomprimida; si una cae en train y otra en test,
     el test deja de ser independiente. Eso es LEAKAGE.
  2. El split 'val' de Kaggle se reserva completo como TEST local. No se usa
     para ninguna decision.
  3. Un grupo entero va siempre al mismo split. Nunca se parte.

Uso:
    python prepare.py
    python prepare.py --force        (rehace simple/data desde cero)
"""

import argparse
import csv
import json
import random
import shutil
from collections import defaultdict
from pathlib import Path

import imagehash
from PIL import Image, ImageOps

from config import DATA_DIR, IMAGE_SIZE, RAW_DIR, SEED, TASKS, VALIDATION_FRACTION


def leer_manifiesto():
    """Cada linea de manifest.jsonl describe un archivo descargado."""
    registros = []
    with open(RAW_DIR / "manifest.jsonl", encoding="utf-8") as f:
        for linea in f:
            r = json.loads(linea)
            if r.get("status") == "error":
                continue
            r["ruta"] = RAW_DIR / r["local_path"]
            if r["ruta"].exists():
                registros.append(r)
    return registros


def abrir_rgb(ruta):
    """Abre la imagen, respeta la orientacion EXIF y la deja en RGB.

    Sin exif_transpose, una foto tomada con el telefono de lado se entrena
    rotada. Sin convert('RGB'), un PNG con canal alfa llega con 4 canales.
    """
    imagen = Image.open(ruta)
    imagen = ImageOps.exif_transpose(imagen)
    return imagen.convert("RGB")


def calcular_phash(registros):
    """pHash = huella PERCEPTUAL: describe como se VE la imagen, no sus bytes.

    Dos archivos con SHA-256 distinto (recomprimidos, o la misma escena
    fotografiada con segundos de diferencia) pueden tener el mismo pHash.
    Por eso el pHash agrupa mejor que el SHA para detectar fuga.
    """
    for r in registros:
        with abrir_rgb(r["ruta"]) as imagen:
            r["phash"] = str(imagehash.phash(imagen))
            r["ancho"], r["alto"] = imagen.size
    return registros


def asignar_splits(registros):
    """Agrupa por pHash y manda cada GRUPO completo a un solo split.

    Reglas:
      - grupo con alguna imagen del 'val' remoto  -> test
      - grupo solo del 'train' remoto             -> train o validation
      - grupo que mezcla ambos                    -> SE DESCARTA

    Se descarta porque no hay forma honesta de resolverlo: si va a train,
    contamina test; si va a test, entrenaste con esa imagen. Perder unas
    pocas imagenes de miles es preferible a un test sucio.
    """
    grupos = defaultdict(list)
    for r in registros:
        grupos[r["phash"]].append(r)

    resultado, descartados = [], []
    for phash, miembros in grupos.items():
        origenes = {m["source_split"] for m in miembros}

        if origenes == {"train", "val"}:
            descartados.extend(miembros)
            continue

        if "val" in origenes:
            split = "test"
        else:
            # Decision determinista: la misma huella siempre cae en el mismo
            # lado, sin importar el orden en que se recorran los archivos.
            rng = random.Random(f"{SEED}:{phash}")
            split = "validation" if rng.random() < VALIDATION_FRACTION else "train"

        for m in miembros:
            m["split"] = split
            m["group_id"] = phash
            resultado.append(m)

    return resultado, descartados


def guardar(registros, destino):
    """Convierte cada imagen a RGB 224x224 y la escribe en su carpeta."""
    for r in registros:
        carpeta = destino / r["task"] / r["split"] / r["label"]
        carpeta.mkdir(parents=True, exist_ok=True)
        nombre = f"{r['phash']}_{r['sha256'][:8]}.jpg"
        r["ruta_final"] = f"{r['task']}/{r['split']}/{r['label']}/{nombre}"
        salida = carpeta / nombre
        if salida.exists():
            continue
        with abrir_rgb(r["ruta"]) as imagen:
            imagen = imagen.resize((IMAGE_SIZE[1], IMAGE_SIZE[0]), Image.BILINEAR)
            imagen.save(salida, "JPEG", quality=90)


def escribir_manifiesto(registros, destino):
    """Deja por escrito de que archivo remoto salio cada JPEG entrenable."""
    columnas = ["task", "label", "split", "source_split", "remote_path",
                "sha256", "phash", "group_id", "ruta_final"]
    with open(destino / "manifest.csv", "w", encoding="utf-8", newline="") as f:
        escritor = csv.DictWriter(f, fieldnames=columnas)
        escritor.writeheader()
        for r in registros:
            escritor.writerow({c: r.get(c, "") for c in columnas})


def contar(registros):
    cuentas = defaultdict(int)
    for r in registros:
        cuentas[(r["task"], r["split"], r["label"])] += 1
    return cuentas


def main():
    parser = argparse.ArgumentParser(description="Prepara el dataset desde data/raw.")
    parser.add_argument("--force", action="store_true", help="borra simple/data y rehace")
    args = parser.parse_args()

    if DATA_DIR.exists():
        if not args.force:
            raise SystemExit(f"Ya existe {DATA_DIR}. Usa --force para rehacerlo.")
        shutil.rmtree(DATA_DIR)
    DATA_DIR.mkdir(parents=True)

    print("1/5 leyendo manifiesto...")
    registros = leer_manifiesto()
    print(f"    {len(registros)} archivos")

    print("2/5 calculando pHash de cada imagen (esto tarda un par de minutos)...")
    registros = calcular_phash(registros)

    print("3/5 agrupando y asignando splits...")
    registros, descartados = asignar_splits(registros)
    if descartados:
        print(f"    DESCARTADOS {len(descartados)} archivos: su grupo cruzaba train y test")
        for d in descartados[:5]:
            print(f"      - {d['remote_path']}")

    print("4/5 convirtiendo a RGB 224x224...")
    guardar(registros, DATA_DIR)

    print("5/5 escribiendo manifest.csv...")
    escribir_manifiesto(registros, DATA_DIR)

    cuentas = contar(registros)
    print("\nRESULTADO")
    for task, info in TASKS.items():
        print(f"  {task}")
        for split in ("train", "validation", "test"):
            fila = {c: cuentas[(task, split, c)] for c in info["classes"]}
            print(f"    {split:11s} total={sum(fila.values()):5d}  {fila}")

    # Verificacion final: ningun grupo puede aparecer en dos splits.
    por_grupo = defaultdict(set)
    for r in registros:
        por_grupo[r["group_id"]].add(r["split"])
    cruzados = [g for g, s in por_grupo.items() if len(s) > 1]
    print(f"\n  grupos que cruzan splits: {len(cruzados)}  (debe ser 0)")


if __name__ == "__main__":
    main()
