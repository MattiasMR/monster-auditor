"""Prueba una imagen con los dos modelos entrenados."""

import argparse

import cv2
import tensorflow as tf

from config import ARTIFACTS_DIR, FLAVORS

# 1. Preprocesamiento idéntico al contrato de entrenamiento

def image(path: str):
    bgr = cv2.imread(path)
    if bgr is None:
        raise SystemExit(f"No se pudo leer {path}")
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    rgb = cv2.resize(rgb, (224, 224)).astype("float32")
    return rgb[None, ...]

# 2. Inferencia en cascada sobre una fotografía

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("image")
    args = parser.parse_args()
    batch = image(args.image)
    binary = tf.keras.models.load_model(ARTIFACTS_DIR / "binary" / "model.keras")
    probability = float(binary.predict(batch, verbose=0)[0][0])
    print(f"P(Monster): {probability:.3f}")
    if probability < 0.5:
        print("Resultado: no_monster. Modelo B no se ejecuta.")
        return
    flavor = tf.keras.models.load_model(ARTIFACTS_DIR / "flavor" / "model.keras")
    probabilities = flavor.predict(batch, verbose=0)[0]
    classes = list(FLAVORS)
    winner = int(probabilities.argmax())
    print(f"Resultado: {classes[winner]} ({probabilities[winner]:.3f})")


if __name__ == "__main__":
    main()
