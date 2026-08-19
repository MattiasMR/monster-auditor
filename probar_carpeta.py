r"""Pasa TODAS las imagenes de una carpeta por el pipeline y resume el resultado.

Sirve para medir el modelo con fotos que NO vienen del dataset: las que saques
tu con el telefono. Eso mide el domain shift, que es lo que el dataset no puede
decirte.

Uso:
    .\.venv\Scripts\python.exe probar_carpeta.py fotos_telefono
    .\.venv\Scripts\python.exe probar_carpeta.py fotos_telefono --esperado no_monster
"""

import argparse
from pathlib import Path

import cv2

from pipeline import Pipeline

EXTENSIONES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("carpeta")
    p.add_argument("--esperado", choices=["monster", "no_monster"],
                   help="que deberia responder A para TODAS las fotos")
    args = p.parse_args()

    rutas = sorted(r for r in Path(args.carpeta).iterdir()
                   if r.suffix.lower() in EXTENSIONES)
    if not rutas:
        raise SystemExit(f"No hay imagenes en {args.carpeta}")

    pipeline = Pipeline.cargar()
    print(f"\numbral de A: {pipeline.umbral:.6f}\n")
    print(f"{'archivo':38s} {'P(monster)':>11s}  {'decision':11s} {'sabor':12s}")
    print("-" * 78)

    aceptadas = 0
    probabilidades = []
    for ruta in rutas:
        frame = cv2.imread(str(ruta))
        if frame is None:
            print(f"{ruta.name[:38]:38s}  (no se pudo leer)")
            continue
        r = pipeline.predecir(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        probabilidades.append(r["p_monster"])
        if r["es_monster"]:
            aceptadas += 1
        print(f"{ruta.name[:38]:38s} {r['p_monster']:11.4f}  "
              f"{'monster' if r['es_monster'] else 'no_monster':11s} "
              f"{r['sabor'] or '-':12s}")

    n = len(probabilidades)
    print("-" * 78)
    print(f"imagenes            : {n}")
    print(f"aceptadas por A     : {aceptadas}  ({aceptadas/n:.1%})")
    print(f"P(monster) minima   : {min(probabilidades):.4f}")
    print(f"P(monster) maxima   : {max(probabilidades):.4f}")
    print(f"P(monster) promedio : {sum(probabilidades)/n:.4f}")
    print(f"llamadas al Modelo B: {pipeline.llamadas_a_b}")

    if args.esperado:
        correctas = aceptadas if args.esperado == "monster" else n - aceptadas
        print(f"\nesperado '{args.esperado}' en las {n}: acerto {correctas}/{n} "
              f"({correctas/n:.1%})")

    # Con que umbral se rechazarian todas: util para cuantificar el problema.
    if probabilidades:
        print(f"\nPara rechazar TODAS estas imagenes haria falta un umbral > "
              f"{max(probabilidades):.4f}")


if __name__ == "__main__":
    main()
