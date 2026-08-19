"""Demuestra la regla A -> B con modelos falsos, sin entrenar nada.

Ejecutar:
    python test_pipeline.py
    (o)  python -m pytest test_pipeline.py -v

Por que importa: mirar el resultado "no_monster" NO prueba que el Modelo B se
haya saltado. La unica prueba real es CONTAR las llamadas y exigir que sean
cero. Eso es lo que hace un doble (mock).
"""

import numpy as np

from pipeline import Pipeline, preparar


class ModeloFalso:
    """Devuelve siempre los mismos logits y cuenta cuantas veces lo llamaron."""

    def __init__(self, logits):
        self.logits = np.array(logits, dtype=np.float32)
        self.llamadas = 0

    def __call__(self, lote, training=False):
        self.llamadas += 1
        return self          # se devuelve a si mismo para exponer .numpy()

    def numpy(self):
        return self.logits


IMAGEN = np.zeros((300, 200, 3), dtype=np.uint8)


def test_preprocesamiento_conserva_el_contrato():
    lote = preparar(IMAGEN)
    assert lote.shape == (1, 224, 224, 3), "debe ser NHWC con batch 1"
    assert lote.dtype == np.float32
    assert lote.max() <= 255.0, "el rango sigue siendo 0..255, no 0..1"


def test_B_no_se_ejecuta_cuando_A_rechaza():
    a = ModeloFalso([[-5.0]])            # sigmoid(-5) = 0.0067, muy por debajo
    b = ModeloFalso([[1.0, 2.0, 3.0]])
    pipeline = Pipeline(a, b, umbral=0.5, clases_sabor=["mango_loco", "original", "ultra_white"])

    resultado = pipeline.predecir(IMAGEN)

    assert resultado["es_monster"] is False
    assert resultado["sabor"] is None
    assert b.llamadas == 0, "el Modelo B NO debe ejecutarse si A rechaza"
    assert pipeline.llamadas_a_b == 0


def test_B_se_ejecuta_una_vez_cuando_A_acepta():
    a = ModeloFalso([[5.0]])             # sigmoid(5) = 0.993
    b = ModeloFalso([[1.0, 5.0, 1.0]])   # el indice 1 gana -> "original"
    pipeline = Pipeline(a, b, umbral=0.5, clases_sabor=["mango_loco", "original", "ultra_white"])

    resultado = pipeline.predecir(IMAGEN)

    assert resultado["es_monster"] is True
    assert resultado["sabor"] == "original"
    assert b.llamadas == 1, "el Modelo B debe ejecutarse exactamente una vez"
    assert abs(sum(resultado["probabilidades_sabor"].values()) - 1.0) < 1e-6, \
        "softmax debe sumar 1"


def test_el_umbral_manda_no_el_0_punto_5():
    """Con p = 0.6: umbral 0.5 acepta, umbral 0.7 rechaza. Mismo modelo."""
    logit = float(np.log(0.6 / 0.4))     # logit tal que sigmoid(logit) = 0.6
    clases = ["mango_loco", "original", "ultra_white"]

    bajo = Pipeline(ModeloFalso([[logit]]), ModeloFalso([[1., 2., 3.]]), 0.5, clases)
    alto = Pipeline(ModeloFalso([[logit]]), ModeloFalso([[1., 2., 3.]]), 0.7, clases)

    assert bajo.predecir(IMAGEN)["es_monster"] is True
    assert alto.predecir(IMAGEN)["es_monster"] is False
    assert bajo.llamadas_a_b == 1 and alto.llamadas_a_b == 0


if __name__ == "__main__":
    for nombre, funcion in sorted(globals().items()):
        if nombre.startswith("test_"):
            funcion()
            print(f"OK  {nombre}")
    print("\nTodas las pruebas pasaron.")
