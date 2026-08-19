"""La CNN. Una sola funcion sirve para los dos modelos.

Lo unico que cambia entre el Modelo A y el Modelo B son las unidades de la
ultima capa: 1 logit (presencia) o 3 logits (sabor).
"""

import tensorflow as tf

from config import INPUT_SHAPE


def build_cnn(units, base_filters=16, dropout=0.2, name="cnn"):
    """Construye la CNN y devuelve LOGITS (sin sigmoid ni softmax).

    Recorrido de formas para una imagen 224x224x3:

        Input                      [N, 224, 224,  3]
        Rescaling(1/255)           [N, 224, 224,  3]   0..255 -> 0..1
        Conv2D 16 3x3 same + ReLU  [N, 224, 224, 16]
        MaxPooling2D 2             [N, 112, 112, 16]
        Conv2D 32 3x3 same + ReLU  [N, 112, 112, 32]
        MaxPooling2D 2             [N,  56,  56, 32]
        Conv2D 64 3x3 same + ReLU  [N,  56,  56, 64]
        GlobalAveragePooling2D     [N,  64]
        Dropout 0.2                [N,  64]
        Dense(units)               [N,  units]        <- logits

    Parametros de cada Conv2D = (k * k * canales_entrada + 1) * filtros
        Conv 1: (3*3*3  + 1) * 16 =    448
        Conv 2: (3*3*16 + 1) * 32 =  4.640
        Conv 3: (3*3*32 + 1) * 64 = 18.496
    """
    entrada = tf.keras.Input(shape=INPUT_SHAPE, name=f"{name}_image")

    # La normalizacion vive DENTRO del modelo. Consecuencia: quien consuma el
    # modelo entrega pixeles 0..255 y no debe dividir por 255. Si lo hiciera,
    # la division ocurriria dos veces (255/255/255 = 0.0039) y romperia todo.
    x = tf.keras.layers.Rescaling(1.0 / 255.0)(entrada)

    x = tf.keras.layers.Conv2D(base_filters, 3, padding="same", activation="relu")(x)
    x = tf.keras.layers.MaxPooling2D()(x)
    x = tf.keras.layers.Conv2D(base_filters * 2, 3, padding="same", activation="relu")(x)
    x = tf.keras.layers.MaxPooling2D()(x)
    x = tf.keras.layers.Conv2D(base_filters * 4, 3, padding="same", activation="relu")(x)

    # GlobalAveragePooling promedia cada mapa completo: (56,56,64) -> (64,).
    # Reemplaza un Flatten + Dense enorme: muchisimos menos parametros y el
    # modelo no memoriza DONDE estaba la lata dentro del recorte.
    x = tf.keras.layers.GlobalAveragePooling2D()(x)

    # Dropout apaga activaciones al azar SOLO durante entrenamiento.
    x = tf.keras.layers.Dropout(dropout)(x)

    # Sin activacion: la loss se configura con from_logits=True y aplica ella
    # misma la transformacion, de forma numericamente estable.
    logits = tf.keras.layers.Dense(units, name="logits")(x)

    return tf.keras.Model(entrada, logits, name=name)
