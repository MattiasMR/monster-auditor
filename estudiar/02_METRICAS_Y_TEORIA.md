# Teoría y métricas que debes dominar

## 1. Aprendizaje supervisado y el ciclo completo

Cada imagen `x` tiene una etiqueta `y`. El modelo es una función con parámetros
`f(x; θ)`. Durante training hace predicciones, calcula una pérdida (*loss*) y
ajusta `θ` con gradiente descendente para disminuir esa pérdida.

Una **época** es una pasada por todas las imágenes de train. Un **batch** es un
grupo de 32 imágenes que produce una actualización de pesos. El learning rate
controla cuánto cambian los pesos por actualización: muy alto puede volver el
entrenamiento inestable; muy bajo aprende lento.

La pérdida es lo que optimiza el algoritmo; una métrica es lo que usamos para
interpretar la calidad. No son sinónimos. Por ejemplo, en el binario se optimiza
binary cross-entropy, pero para entregar también interesa precision, recall y
F1.

## 2. Clasificación binaria: Modelo A

El modelo produce una probabilidad `p = P(Monster | imagen)`. Con umbral 0.5:

- si `p >= 0.5`, predice Monster (clase positiva);
- si `p < 0.5`, predice no Monster (clase negativa).

| Real / predicción | Monster | no Monster |
|---|---:|---:|
| Monster | TP: verdadero positivo | FN: falso negativo |
| no Monster | FP: falso positivo | TN: verdadero negativo |

Las fórmulas:

```text
accuracy  = (TP + TN) / (TP + TN + FP + FN)
precision = TP / (TP + FP)
recall    = TP / (TP + FN)
F1        = 2 * precision * recall / (precision + recall)
```

Si el denominador es cero, la implementación devuelve 0 para evitar una
división inválida.

### Cómo decirlas naturalmente

- **Accuracy:** de todas las fotos, cuántas clasifiqué bien.
- **Precision:** cuando dije "es Monster", cuántas veces acerté.
- **Recall:** de todos los Monster reales, cuántos logré encontrar.
- **F1:** una media armónica; solo es alto cuando precision y recall son altos.

Ejemplo: precision 0.94 y recall 0.53 no son resultados contradictorios. El
modelo es muy cuidadoso al declarar Monster (pocos falsos positivos), pero deja
escapar cerca de la mitad de los Monster reales (muchos falsos negativos).
F1 resume ese intercambio, pero para una aplicación debes declarar cuál error
cuesta más.

### El umbral no es una ley natural

0.5 es una decisión inicial, no algo aprendido. Si subir el umbral a 0.8,
normalmente aumentan precision y falsos negativos, bajando recall. Si bajarlo a
0.2, se capturan más Monster (sube recall) pero aparecen más falsos positivos
(baja precision). Para la entrega se mantiene 0.5 porque es simple y el mismo
valor se guarda en metadata para Ionic. Cambiarlo debería decidirse en
validation, nunca después de mirar test.

### ¿Por qué PR-AUC?

La curva Precision–Recall cambia el umbral muchas veces y compara precision
contra recall. Su área, PR-AUC, resume qué tan bien el modelo ordena ejemplos
positivos por encima de negativos en todos los umbrales. Es especialmente útil
cuando hay desbalance: accuracy puede ser alta aun prediciendo siempre la clase
mayoritaria. PR-AUC no escoge el umbral de Ionic; mide ranking global.

ROC-AUC también mide ranking, pero usa tasa de falsos positivos y puede verse
optimista cuando hay muchos negativos. Por eso este proyecto reporta PR-AUC en
Modelo A.

## 3. Clasificación multiclase: Modelo B

La última capa softmax produce siete probabilidades positivas cuya suma es 1:

```text
[0.02, 0.73, 0.01, 0.05, 0.04, 0.10, 0.05]
```

La clase con mayor probabilidad (`argmax`) es la predicción. No se aplican siete
sigmoids porque una misma foto debe tener exactamente un sabor de estas siete.

En multiclase, precision, recall y F1 se pueden calcular por cada sabor usando
"este sabor vs todos los demás". **Macro-F1** calcula F1 por clase y promedia
las siete sin ponderar por cuántas fotos tiene cada una. Así un sabor con pocas
imágenes importa igual y no queda escondido por clases grandes. Accuracy sigue
siendo útil, pero puede ocultar ese problema.

Una matriz de confusión de 7×7 muestra qué sabores se confunden. Filas suelen
ser la clase real y columnas la predicción; la diagonal es correcta. Ejemplo:
muchos `ultra_white -> ultra_gold` fuera de diagonal indica una confusión visual
concreta, no necesariamente que todo el modelo esté mal.

## 4. Train, validation y test

| Conjunto | Se usa para | No se usa para |
|---|---|---|
| train | ajustar los pesos del modelo | informar rendimiento final |
| validation | elegir arquitectura, épocas, umbral y Optuna | retocar pesos directamente |
| test | estimar desempeño final una vez | elegir decisiones |

El dataset fuente trae `train` y `val`. Para tener los tres roles, el proyecto
divide su `train` original en train (80%) y validation (20%) y renombra su `val`
original a test. Es válido como protocolo práctico si explicas la decisión y
mantienes test cerrado.

**Data leakage** ocurre si información de validation/test influencia decisiones
de entrenamiento. Usar repetidamente test para escoger hiperparámetros es
leakage: termina sobreajustando las decisiones al test y el resultado deja de
ser estimación de fotos nuevas.

## 5. Generalización, sobreajuste y regularización

El objetivo no es memorizar train sino rendir con imágenes nuevas del mismo
dominio. Hay sobreajuste cuando la pérdida de train sigue bajando mientras la
de validation empeora; el modelo aprende detalles accidentales de train.

Medidas presentes:

- **Dropout:** evita depender demasiado de activaciones particulares.
- **Early stopping:** detiene usando `val_loss` y recupera los mejores pesos.
- **Datos separados:** comprueban que no solo memoriza train.
- **Negativos difíciles:** enseñan al binario ejemplos parecidos o engañosos.

Agregar muchas fotos casi idénticas no garantiza generalización. Es mejor
variedad real: fondos, luz, distancia, ángulo, reflejos y teléfonos distintos.
Si hay fotos casi duplicadas a ambos lados del split, la métrica se infla.

## 6. CNN, activaciones y pérdidas

Una convolución desplaza un filtro pequeño por la imagen. El filtro aprende
pesos y activa ante patrones. ReLU deja pasar valores positivos y facilita
aprender no linealidades. Max pooling reduce tamaño espacial. GAP resume cada
mapa sin una capa enorme de parámetros.

**Sigmoid** lleva una salida a [0,1], apta para una clase positiva. **Softmax**
convierte siete valores en una distribución que suma 1. `binary_crossentropy`
penaliza probabilidades binarias alejadas de la etiqueta 0/1; `sparse_categorical_crossentropy`
penaliza asignar baja probabilidad a la clase entera correcta 0…6.

El código pone `Rescaling(1/255)` dentro del modelo. Por eso Python y Ionic
entregan píxeles RGB 0–255; se evita duplicar o olvidar la normalización durante
el despliegue.

## 7. Optuna correctamente explicado

Optuna no reemplaza a backpropagation. Para cada **trial** propone
hiperparámetros, entrena un modelo nuevo, observa validation y guarda el
resultado. Busca maximizar F1 validation en este proyecto. El pruner corta un
trial que, tras algunas épocas, no parece competitivo. SQLite guarda el estudio
para reanudarlo.

Optuna puede sobreajustar validation si pruebas demasiadas configuraciones. Por
eso se limita el presupuesto y se conserva test para el final. El flujo es:

```text
train pesos + validation mide -> Optuna elige parámetros
          -> reentrenar una sola vez con esos parámetros
          -> test informa el resultado final
```

## 8. Despliegue: Keras, ONNX e Ionic

Keras `.keras` es conveniente para entrenar; ONNX es un formato interoperable
de grafo y pesos para inferencia. `export_onnx.py` valida el ONNX y lo acompaña
con metadata. ONNX Runtime Web lo ejecuta en Ionic sin servidor.

La equivalencia de despliegue depende de mantener el contrato: tamaño 224×224,
NHWC, `float32`, RGB, rango 0–255, normalización dentro del modelo, orden de
las siete clases y umbral 0.5. Si Ionic usara BGR, normalizara dos veces o
cambiara el orden, el ONNX sería correcto pero la predicción sería mala.

## 9. Cómo interpretar tu prueba de una época

Tu prueba anterior terminó, por lo que comprobó que el modelo puede entrenar y
guardar artefactos. No demuestra calidad final: una época es un *smoke test*.
El warning `input ran out of data` ocurrió porque `ignore_errors()` descartaba
batches al encontrar archivos incompatibles. La preparación nueva elimina ese
atajo: convierte las entradas antes de entrenar. Un aviso de Pillow sobre
`Palette images` y transparencia no significa que la imagen sea corrupta: era
un PNG indexado con alpha. El script actual aplica la transparencia y compone
sobre blanco antes de guardar JPEG RGB. Los avisos PNG `iCCP` son perfiles de
color defectuosos, no un error de aprendizaje; también desaparecen al convertir
a JPEG.
