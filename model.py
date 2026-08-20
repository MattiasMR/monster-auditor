"""Una CNN pequeña. A usa sigmoid; B usa softmax."""

import tensorflow as tf

from config import INPUT_SHAPE

# Arquitectura compartida: cambia solo la cantidad de salidas

def build_cnn(units, filters=16, dropout=0.2, name="model"):
    """Devuelve un clasificador listo para entrenar con imágenes RGB 224x224."""
    entrada = tf.keras.Input(shape=INPUT_SHAPE, name=f"{name}_image")

    x = tf.keras.layers.Rescaling(1.0 / 255.0)(entrada)
    x = tf.keras.layers.Conv2D(filters, 3, padding="same", activation="relu")(x)
    x = tf.keras.layers.MaxPooling2D()(x)
    x = tf.keras.layers.Conv2D(filters * 2, 3, padding="same", activation="relu")(x)
    x = tf.keras.layers.MaxPooling2D()(x)
    x = tf.keras.layers.Conv2D(filters * 4, 3, padding="same", activation="relu")(x)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dropout(dropout)(x)
    activation = "sigmoid" if units == 1 else "softmax"
    output = tf.keras.layers.Dense(units, activation=activation, name="output")(x)
    return tf.keras.Model(entrada, output, name=name)
