"""El producto: Modelo A decide si corre el Modelo B.

Esta es la regla central del proyecto y cabe en cuatro lineas:

    p = sigmoid(modelo_A(imagen))
    if p < umbral:   ->  "no_monster"   y el Modelo B NO se ejecuta
    else:            ->  softmax(modelo_B(imagen)) -> sabor

Se reportan DOS probabilidades separadas, nunca una mezclada:
    P(monster)              lo que dice A
    P(sabor | monster)      lo que dice B, condicionado a que A acepto
"""

import json

import cv2
import numpy as np
import tensorflow as tf

from config import ARTIFACTS_DIR, IMAGE_SIZE
from metrics import sigmoid, softmax


def preparar(imagen_rgb):
    """[alto, ancho, 3] RGB  ->  [1, 224, 224, 3] float32 en rango 0..255.

    NO divide por 255: la capa Rescaling vive dentro del modelo. Dividir aqui
    seria normalizar dos veces.
    """
    imagen = np.asarray(imagen_rgb)
    if imagen.ndim != 3 or imagen.shape[2] != 3:
        raise ValueError("La ROI debe ser [alto, ancho, 3] en RGB.")
    if imagen.size == 0:
        raise ValueError("La ROI esta vacia.")
    redimensionada = cv2.resize(imagen, (IMAGE_SIZE[1], IMAGE_SIZE[0]),
                                interpolation=cv2.INTER_LINEAR)
    return redimensionada.astype(np.float32)[None, ...]


class Pipeline:
    """Carga los dos modelos UNA sola vez y aplica la regla A -> B."""

    def __init__(self, modelo_a, modelo_b, umbral, clases_sabor):
        self.modelo_a = modelo_a
        self.modelo_b = modelo_b
        self.umbral = umbral
        self.clases_sabor = clases_sabor
        self.llamadas_a_b = 0        # contador: sirve para demostrar la regla

    @classmethod
    def cargar(cls, artifacts=ARTIFACTS_DIR):
        """Lee los .keras y el umbral desde la metadata, no hardcodeado."""
        meta_a = json.loads((artifacts / "presence" / "metadata.json").read_text(encoding="utf-8"))
        meta_b = json.loads((artifacts / "flavor" / "metadata.json").read_text(encoding="utf-8"))

        # Validar el contrato antes de usar nada: si A y B no comparten
        # tamano, color o rango, el sistema entrega basura sin avisar.
        if meta_a["input"] != meta_b["input"]:
            raise ValueError("Los dos modelos declaran contratos de entrada distintos.")
        if meta_a["classes"] != ["no_monster", "monster"]:
            raise ValueError("El orden de clases de presencia no es el esperado.")

        return cls(
            tf.keras.models.load_model(artifacts / "presence" / "model.keras", compile=False),
            tf.keras.models.load_model(artifacts / "flavor" / "model.keras", compile=False),
            float(meta_a["output"]["threshold"]),
            meta_b["classes"],
        )

    def predecir(self, imagen_rgb):
        lote = preparar(imagen_rgb)

        # --- Modelo A ------------------------------------------------------
        logit = self.modelo_a(lote, training=False).numpy().reshape(-1)
        if logit.size != 1:
            raise ValueError("El Modelo A debe devolver exactamente un logit.")
        p_monster = float(sigmoid(logit)[0])

        if p_monster < self.umbral:
            # AQUI se ahorra el Modelo B. El contador no se incrementa.
            return {"es_monster": False, "p_monster": p_monster,
                    "umbral": self.umbral, "sabor": None,
                    "p_sabor": None, "probabilidades_sabor": None,
                    "modelo_b_ejecutado": False}

        # --- Modelo B (solo si A acepto) -----------------------------------
        self.llamadas_a_b += 1
        logits = self.modelo_b(lote, training=False).numpy()
        if logits.shape != (1, len(self.clases_sabor)):
            raise ValueError("El Modelo B debe devolver [1, n_sabores].")
        probabilidades = softmax(logits)[0]
        elegido = int(probabilidades.argmax())

        return {
            "es_monster": True,
            "p_monster": p_monster,
            "umbral": self.umbral,
            "sabor": self.clases_sabor[elegido],
            "p_sabor": float(probabilidades[elegido]),
            "probabilidades_sabor": {c: float(probabilidades[i])
                                     for i, c in enumerate(self.clases_sabor)},
            "modelo_b_ejecutado": True,
            "limitacion": ("El Modelo B solo conoce " + ", ".join(self.clases_sabor)
                           + "; otra variedad sera forzada a una de esas."),
        }


if __name__ == "__main__":
    # Prueba de humo: carga los artefactos y muestra el contrato. No abre camara.
    pipeline = Pipeline.cargar()
    print(f"Umbral de A : {pipeline.umbral}")
    print(f"Clases de B : {pipeline.clases_sabor}")
    print("Modelos cargados correctamente.")
