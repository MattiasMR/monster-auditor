r"""Obtiene y verifica el subconjunto exacto del dataset.

QUE LO HACE REPRODUCIBLE
La seleccion de las 2.590 imagenes NO se recalcula con una semilla: esta
congelada en data/manifest_fuente.jsonl, que si esta versionado en Git. Ese
archivo dice exactamente que rutas del dataset se usan y cual es el SHA-256 de
cada una.

(La primera version del proyecto sorteaba las imagenes con una semilla en cada
ejecucion. Al cambiar el codigo de seleccion, el 53 % del dataset cambio sin
que nadie lo notara. Congelar el manifiesto elimina esa clase de error.)

--------------------------------------------------------------------------
PASO MANUAL: conseguir el ZIP
--------------------------------------------------------------------------
Kaggle NO permite descargar archivos sueltos de un dataset sin autenticacion
(el endpoint publico por archivo responde 404). Hay que bajar el ZIP completo,
una sola vez, por cualquiera de estas dos vias:

  a) Navegador:
     https://www.kaggle.com/datasets/chimekchimonides/monster-energy-drink-dataset
     boton "Download" -> monster-energy-drink-dataset.zip  (~17,6 GiB)

  b) CLI oficial (necesita ~/.kaggle/kaggle.json con tu token):
     pip install kaggle
     kaggle datasets download -d chimekchimonides/monster-energy-drink-dataset

Este script hace el resto: extrae SOLO las 2.590 imagenes del manifiesto y
verifica cada una por tamano y SHA-256. El ZIP no se guarda ni se versiona.

--------------------------------------------------------------------------
Uso
--------------------------------------------------------------------------
    python download_dataset.py --verificar
        Comprueba que el data/raw que ya tienes coincide con el manifiesto.
        No descarga nada. Sirve para confirmar que tu copia es la correcta.

    python download_dataset.py --desde-zip ruta/al/dataset.zip
        Extrae las 2.590 imagenes del ZIP y las verifica una por una.
"""

import argparse
import hashlib
import json
import zipfile
from pathlib import Path

from config import RAW_DIR, ROOT

MANIFIESTO_FUENTE = ROOT / "data" / "manifest_fuente.jsonl"
MANIFIESTO_SALIDA = RAW_DIR / "manifest.jsonl"
DATASET = "chimekchimonides/monster-energy-drink-dataset"
VERSION = 1


def leer_manifiesto():
    if not MANIFIESTO_FUENTE.exists():
        raise SystemExit(f"Falta {MANIFIESTO_FUENTE}. Deberia venir en el repositorio.")
    return [json.loads(l) for l in
            MANIFIESTO_FUENTE.read_text(encoding="utf-8").splitlines() if l.strip()]


def sha256_de(datos_o_ruta):
    if isinstance(datos_o_ruta, bytes):
        return hashlib.sha256(datos_o_ruta).hexdigest()
    h = hashlib.sha256()
    with open(datos_o_ruta, "rb") as f:
        for bloque in iter(lambda: f.read(1 << 20), b""):
            h.update(bloque)
    return h.hexdigest()


def ruta_segura(local_path):
    """Impide que una ruta del manifiesto escriba fuera de data/raw/."""
    destino = (RAW_DIR / local_path).resolve()
    if not str(destino).startswith(str(RAW_DIR.resolve())):
        raise ValueError(f"Ruta insegura en el manifiesto: {local_path!r}")
    return destino


def revisar_uno(registro):
    """Devuelve 'ok', 'falta' o el motivo del fallo."""
    destino = ruta_segura(registro["local_path"])
    if not destino.exists():
        return "falta"
    if destino.stat().st_size != registro["size"]:
        return "tamano distinto"
    if sha256_de(destino) != registro["sha256"]:
        return "SHA-256 distinto"
    return "ok"


def verificar(registros):
    """Comprueba data/raw contra el manifiesto, sin tocar nada."""
    cuenta = {"ok": 0, "falta": 0, "corrupto": 0}
    problemas = []
    for i, registro in enumerate(registros, 1):
        estado = revisar_uno(registro)
        if estado == "ok":
            cuenta["ok"] += 1
        elif estado == "falta":
            cuenta["falta"] += 1
            problemas.append((registro["remote_path"], estado))
        else:
            cuenta["corrupto"] += 1
            problemas.append((registro["remote_path"], estado))
        if i % 500 == 0:
            print(f"  {i}/{len(registros)}...")

    print(f"\n  intactos  : {cuenta['ok']}")
    print(f"  faltantes : {cuenta['falta']}")
    print(f"  corruptos : {cuenta['corrupto']}")
    for ruta, motivo in problemas[:10]:
        print(f"    {motivo}: {ruta}")
    if len(problemas) > 10:
        print(f"    ... y {len(problemas) - 10} mas")
    return cuenta


def extraer_del_zip(registros, ruta_zip):
    """Saca del ZIP oficial solo las rutas del manifiesto, verificando cada una."""
    if not Path(ruta_zip).exists():
        raise SystemExit(f"No encuentro el ZIP: {ruta_zip}")

    por_ruta = {r["remote_path"]: r for r in registros}
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    cuenta = {"extraido": 0, "ya estaba": 0, "error": 0}

    with zipfile.ZipFile(ruta_zip) as zf:
        dentro = set(zf.namelist())
        ausentes = [r for r in por_ruta if r not in dentro]
        if ausentes:
            print(f"AVISO: {len(ausentes)} rutas del manifiesto no estan en el ZIP.")
            for r in ausentes[:5]:
                print(f"    {r}")
            raise SystemExit("El ZIP no corresponde a la version 1 del dataset.")

        for i, (remote_path, registro) in enumerate(por_ruta.items(), 1):
            destino = ruta_segura(registro["local_path"])
            if destino.exists() and revisar_uno(registro) == "ok":
                cuenta["ya estaba"] += 1
                continue

            datos = zf.read(remote_path)
            # Verificacion ANTES de escribir el archivo final.
            if len(datos) != registro["size"] or sha256_de(datos) != registro["sha256"]:
                cuenta["error"] += 1
                print(f"  FALLO {registro['basename']}: no coincide con el manifiesto")
                continue

            destino.parent.mkdir(parents=True, exist_ok=True)
            destino.write_bytes(datos)
            cuenta["extraido"] += 1

            if i % 250 == 0:
                print(f"  {i}/{len(por_ruta)}  nuevos={cuenta['extraido']} "
                      f"ya estaban={cuenta['ya estaba']} errores={cuenta['error']}")

    print(f"\n  extraidos : {cuenta['extraido']}")
    print(f"  ya estaban: {cuenta['ya estaba']}")
    print(f"  errores   : {cuenta['error']}")
    return cuenta


def escribir_manifiesto_salida(registros):
    """El manifiesto que lee prepare.py."""
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    with open(MANIFIESTO_SALIDA, "w", encoding="utf-8") as salida:
        for r in sorted(registros, key=lambda r: r["remote_path"]):
            salida.write(json.dumps(dict(r, status="downloaded"),
                                    ensure_ascii=False, sort_keys=True) + "\n")
    print(f"Escrito {MANIFIESTO_SALIDA}")


def main():
    p = argparse.ArgumentParser(description="Obtiene y verifica el subconjunto del dataset.")
    grupo = p.add_mutually_exclusive_group(required=True)
    grupo.add_argument("--verificar", action="store_true",
                       help="comprueba el data/raw existente contra el manifiesto")
    grupo.add_argument("--desde-zip", metavar="RUTA",
                       help="extrae las 2.590 imagenes del ZIP oficial de Kaggle")
    args = p.parse_args()

    registros = leer_manifiesto()
    total = sum(r["size"] for r in registros)
    print(f"Manifiesto: {len(registros)} archivos, {total / 2**30:.2f} GiB")
    print(f"Dataset   : {DATASET} v{VERSION}\n")

    if args.verificar:
        print("Verificando data/raw contra el manifiesto...")
        cuenta = verificar(registros)
        if cuenta["falta"] or cuenta["corrupto"]:
            raise SystemExit("\nTu copia NO coincide con el manifiesto. "
                             "Usa --desde-zip para reconstruirla.")
        print("\nTu copia coincide con el manifiesto, archivo por archivo.")
        escribir_manifiesto_salida(registros)
        return

    print(f"Extrayendo del ZIP: {args.desde_zip}")
    cuenta = extraer_del_zip(registros, args.desde_zip)
    if cuenta["error"]:
        raise SystemExit(f"\nQuedaron {cuenta['error']} archivos con error.")
    escribir_manifiesto_salida(registros)
    print("\nDataset completo y verificado por SHA-256. Sigue con prepare.py.")


if __name__ == "__main__":
    main()
