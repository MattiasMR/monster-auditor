# Guía simple para explicar Monster Auditor

## 1. Qué hace

Recibe una foto o una ROI. El modelo A responde **Monster o no Monster**. Solo
si A acepta, el modelo B responde uno de siete sabores. Es clasificación; no
es detección de objetos ni encuentra latas por sí solo.

## 2. Los tres conjuntos

- **train:** el modelo ve estas imágenes y ajusta sus pesos.
- **validation:** aquí comparo decisiones: cantidad de épocas, dropout,
  filtros y resultados de Optuna.
- **test:** se reserva para el final. No debe decidir nada; estima cómo sería
  el modelo con fotos que nunca influyeron en sus decisiones.

El dataset de Kaggle trae `train` y `val`. Reutilizamos su `val` como nuestro
test y sacamos validation desde su `train`. Es la forma simple de tener tres
roles sin inventar imágenes.

## 3. Métricas que debes poder explicar

Para el modelo A:

- **precision:** de las veces que dije Monster, cuántas eran Monster.
- **recall:** de todos los Monster reales, cuántos encontré.
- **F1:** equilibrio entre precision y recall.
- **PR-AUC:** qué tan bien ordena Monster por sobre no Monster a través de
  todos los umbrales. Es útil si las clases no están balanceadas.

Para el modelo B:

- **accuracy:** proporción total de sabores correctos.
- **macro-F1:** calcula F1 de cada sabor y los promedia por igual; evita que
  una clase con más fotos esconda que otro sabor falla.

## 4. Qué hace Optuna

Optuna no aprende los pesos. Prueba configuraciones: filtros, dropout y
learning rate. Cada intento es un **trial**. Elige usando validation; nunca
test. El **pruner** corta trials claramente malos antes de gastar todas las
épocas. SQLite guarda el estudio para reanudarlo en EC2.

## 5. ONNX e Ionic

Python entrena el `.keras`. `export_onnx.py` lo convierte a `.onnx`, que
ONNX Runtime Web puede ejecutar en Ionic. La app toma la cámara, convierte
RGBA a RGB, deja los valores 0..255 y corre A; B corre solo si A aceptó.

## 6. Frase para defenderlo

> "Separé el problema en dos preguntas. El modelo A evita que el clasificador
> de sabores tenga que inventar un sabor para una imagen que no sea Monster.
> Elegí parámetros en validation con Optuna y dejé test para la medición final.
> El modelo corre en Ionic mediante ONNX, por lo que la inferencia ocurre en el
> dispositivo y no requiere un servidor."

## 7. Límite honesto

La app clasifica el frame completo o una ROI. Para una góndola con muchas
latas haría falta agregar detección de objetos. Además, la calidad depende de
que las fotos reales se parezcan a las del dataset: por eso conviene probar
con fotos de teléfono antes de afirmar que funciona en producción.

## 8. Nota de ejecución real en EC2

La instancia disponible fue `t3.medium`, sin GPU NVIDIA. Por eso TensorFlow
muestra `[]` al listar GPUs y puede emitir `CUDA_ERROR_NO_DEVICE`; ambos son
esperables y el proyecto continúa con CPU usando `--device auto`. Una AMI de
Deep Learning incluye software CUDA, pero no agrega hardware GPU a una instancia
CPU. Para entrenar con GPU se necesitaría una instancia permitida de familia G/P.
