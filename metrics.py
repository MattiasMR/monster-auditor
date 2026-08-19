"""Metricas calculadas a mano con NumPy.

No se usa scikit-learn a proposito: si vas a defender estas metricas en un
examen, tienes que poder escribir las formulas. Cada funcion tiene la formula
en su docstring.
"""

import numpy as np


# =========================================================================
# 1. Convertir logits en probabilidades
# =========================================================================

def sigmoid(logits):
    """P = 1 / (1 + e^-z).  Convierte UN logit en una probabilidad.

    Se usa la forma estable: para z negativos, e^-z desborda, asi que se
    reescribe como e^z / (1 + e^z).
    """
    z = np.asarray(logits, dtype=np.float64)
    salida = np.empty_like(z)
    positivos = z >= 0
    salida[positivos] = 1.0 / (1.0 + np.exp(-z[positivos]))
    exp_z = np.exp(z[~positivos])
    salida[~positivos] = exp_z / (1.0 + exp_z)
    return salida


def softmax(logits):
    """P_i = e^z_i / suma(e^z_j).  Convierte VARIOS logits en una distribucion.

    Se resta el maximo antes de exponenciar (no cambia el resultado y evita
    que e^z desborde).
    """
    z = np.asarray(logits, dtype=np.float64)
    z = z - z.max(axis=-1, keepdims=True)
    exp_z = np.exp(z)
    return exp_z / exp_z.sum(axis=-1, keepdims=True)


# =========================================================================
# 2. Matriz de confusion
# =========================================================================

def confusion_matrix(y_true, y_pred, n_clases):
    """matriz[real][predicho] = cuantas veces paso.

    La diagonal son los aciertos. Todo lo de afuera dice CON QUE se confunde
    cada clase, que es la lectura que realmente sirve.
    """
    y_true = np.asarray(y_true).reshape(-1).astype(int)
    y_pred = np.asarray(y_pred).reshape(-1).astype(int)
    matriz = np.zeros((n_clases, n_clases), dtype=int)
    for real, predicho in zip(y_true, y_pred):
        matriz[real][predicho] += 1
    return matriz


# =========================================================================
# 3. Metricas binarias (Modelo A)
# =========================================================================

def binary_scores(y_true, y_pred):
    """Devuelve TP, FP, FN, TN y las metricas derivadas.

        precision = TP / (TP + FP)   de lo que dije "si", cuanto acerte
        recall    = TP / (TP + FN)   de los "si" reales, cuantos encontre
        F1        = 2*P*R / (P + R)
        Fbeta     = (1+b^2)*P*R / (b^2*P + R)
    """
    y_true = np.asarray(y_true).reshape(-1).astype(int)
    y_pred = np.asarray(y_pred).reshape(-1).astype(int)

    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))
    tn = int(np.sum((y_true == 0) & (y_pred == 0)))

    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    accuracy = (tp + tn) / len(y_true) if len(y_true) else 0.0

    return {
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": fbeta(precision, recall, 1.0),
        "f2": fbeta(precision, recall, 2.0),
        "confusion_matrix": confusion_matrix(y_true, y_pred, 2).tolist(),
    }


def fbeta(precision, recall, beta):
    """Fbeta = (1 + b^2) * P * R / (b^2 * P + R).

    beta = 1  -> precision y recall pesan igual.
    beta = 2  -> recall pesa 4 veces mas que precision. Se usa cuando perder
                 un positivo cuesta mas que dar una falsa alarma.
    """
    if precision == 0.0 and recall == 0.0:
        return 0.0
    b2 = beta * beta
    return (1 + b2) * precision * recall / (b2 * precision + recall)


# =========================================================================
# 4. PR-AUC (average precision), a mano
# =========================================================================

def pr_auc(y_true, scores):
    """Area bajo la curva precision-recall.

    Idea: ordenar los ejemplos de mayor a menor probabilidad y bajar el umbral
    de a uno. En cada paso se recalculan precision y recall, y se suma el area
    del rectangulo (recall_nuevo - recall_anterior) * precision_nueva.

    Se usa en vez de accuracy cuando hay muchos negativos: mira solo la clase
    positiva, asi que un modelo que ignora los positivos no puede disimularlo.
    """
    y_true = np.asarray(y_true).reshape(-1).astype(int)
    scores = np.asarray(scores, dtype=np.float64).reshape(-1)

    positivos_totales = int(y_true.sum())
    if positivos_totales == 0:
        return 0.0

    orden = np.argsort(-scores)          # de mayor a menor probabilidad
    y_ordenado = y_true[orden]

    tp = 0
    fp = 0
    recall_anterior = 0.0
    area = 0.0
    for etiqueta in y_ordenado:
        if etiqueta == 1:
            tp += 1
        else:
            fp += 1
        precision = tp / (tp + fp)
        recall = tp / positivos_totales
        area += (recall - recall_anterior) * precision
        recall_anterior = recall
    return area


# =========================================================================
# 5. Metricas multiclase (Modelo B)
# =========================================================================

def macro_f1(y_true, y_pred, n_clases):
    """Promedio del F1 de cada clase, dandoles el MISMO peso.

    Por eso importa: si una clase tiene pocos ejemplos y el modelo la ignora
    por completo, la accuracy global casi no se mueve pero el macro-F1 se
    desploma.
    """
    f1_por_clase = []
    for clase in range(n_clases):
        # se convierte el problema multiclase en "esta clase contra el resto"
        real = (np.asarray(y_true).reshape(-1) == clase).astype(int)
        predicho = (np.asarray(y_pred).reshape(-1) == clase).astype(int)
        s = binary_scores(real, predicho)
        f1_por_clase.append(s["f1"])
    return float(np.mean(f1_por_clase)), f1_por_clase


def multiclass_scores(y_true, y_pred, clases):
    """Accuracy, macro-F1, matriz y precision/recall/F1 por clase."""
    y_true = np.asarray(y_true).reshape(-1).astype(int)
    y_pred = np.asarray(y_pred).reshape(-1).astype(int)
    n = len(clases)

    macro, _ = macro_f1(y_true, y_pred, n)
    por_clase = {}
    for i, nombre in enumerate(clases):
        s = binary_scores((y_true == i).astype(int), (y_pred == i).astype(int))
        por_clase[nombre] = {
            "precision": s["precision"],
            "recall": s["recall"],
            "f1": s["f1"],
            "ejemplos": int((y_true == i).sum()),
        }
    return {
        "accuracy": float((y_true == y_pred).mean()) if len(y_true) else 0.0,
        "macro_f1": macro,
        "confusion_matrix": confusion_matrix(y_true, y_pred, n).tolist(),
        "por_clase": por_clase,
    }


# =========================================================================
# 6. Eleccion del umbral del Modelo A
# =========================================================================

def choose_threshold(y_true, probabilidades, beta=2.0):
    """Prueba cada probabilidad observada como umbral y se queda con la mejor F2.

    SOLO se llama con datos de VALIDATION. Elegir el umbral mirando test seria
    ajustar una decision al examen final.
    """
    y_true = np.asarray(y_true).reshape(-1).astype(int)
    p = np.asarray(probabilidades, dtype=np.float64).reshape(-1)

    candidatos = np.unique(np.concatenate(([0.0, 0.5, 1.0], p)))
    mejor_umbral, mejor_score = 0.5, -1.0
    for umbral in candidatos:
        s = binary_scores(y_true, (p >= umbral).astype(int))
        score = fbeta(s["precision"], s["recall"], beta)
        # ante empate se prefiere el umbral mas cercano a 0.5
        if score > mejor_score or (
            np.isclose(score, mejor_score)
            and abs(umbral - 0.5) < abs(mejor_umbral - 0.5)
        ):
            mejor_umbral, mejor_score = float(umbral), float(score)
    return mejor_umbral, mejor_score


def baseline_mayoritaria(y_true):
    """Accuracy de predecir SIEMPRE la clase mas frecuente.

    Es el piso que hay que superar. Si tu modelo no le gana, no aprendio nada.
    """
    y_true = np.asarray(y_true).reshape(-1)
    if len(y_true) == 0:
        return 0.0
    _, cuentas = np.unique(y_true, return_counts=True)
    return float(cuentas.max() / len(y_true))


# =========================================================================
# 7. Curvas (para graficar). Tambien a mano.
# =========================================================================

def curva_pr(y_true, scores):
    """Devuelve (recall, precision, umbrales) recorriendo todos los cortes.

    Es el mismo recorrido que hace pr_auc: ordenar de mayor a menor
    probabilidad e ir bajando el umbral de a un ejemplo. La diferencia es que
    aqui se guardan los puntos en vez de acumular el area.
    """
    y_true = np.asarray(y_true).reshape(-1).astype(int)
    scores = np.asarray(scores, dtype=np.float64).reshape(-1)
    positivos = int(y_true.sum())
    if positivos == 0:
        return np.array([0.0]), np.array([1.0]), np.array([1.0])

    orden = np.argsort(-scores)
    y_ord, s_ord = y_true[orden], scores[orden]

    tp = np.cumsum(y_ord == 1)
    fp = np.cumsum(y_ord == 0)
    precision = tp / (tp + fp)
    recall = tp / positivos
    return recall, precision, s_ord


def curva_roc(y_true, scores):
    """Devuelve (fpr, tpr, umbrales).

        TPR = TP / (TP + FN)   = recall: de los positivos, cuantos encuentro
        FPR = FP / (FP + TN)   = de los negativos, cuantos marco mal

    A diferencia de la curva PR, esta SI usa TN (dentro del FPR). Por eso con
    muchisimos negativos faciles se ve mejor de lo que el modelo es.
    """
    y_true = np.asarray(y_true).reshape(-1).astype(int)
    scores = np.asarray(scores, dtype=np.float64).reshape(-1)
    positivos = int(y_true.sum())
    negativos = int((y_true == 0).sum())
    if positivos == 0 or negativos == 0:
        return np.array([0.0, 1.0]), np.array([0.0, 1.0]), np.array([1.0, 0.0])

    orden = np.argsort(-scores)
    y_ord, s_ord = y_true[orden], scores[orden]

    tpr = np.cumsum(y_ord == 1) / positivos
    fpr = np.cumsum(y_ord == 0) / negativos
    # Se antepone el origen (umbral 1.0: no se acepta nada).
    return (np.concatenate(([0.0], fpr)),
            np.concatenate(([0.0], tpr)),
            np.concatenate(([1.0], s_ord)))


def roc_auc(y_true, scores):
    """Area bajo la curva ROC, por regla del trapecio.

    Interpretacion exacta: es la probabilidad de que, tomando un positivo y un
    negativo al azar, el modelo le de MAS puntaje al positivo.
        0.5 = como lanzar una moneda      1.0 = orden perfecto
    """
    fpr, tpr, _ = curva_roc(y_true, scores)
    return float(np.trapezoid(tpr, fpr)) if hasattr(np, "trapezoid") \
        else float(np.trapz(tpr, fpr))


def barrido_de_umbral(y_true, scores, n=200):
    """Para cada umbral posible, calcula precision, recall, F1 y F2.

    Es la tabla que hay detras de la eleccion del umbral: muestra el precio de
    cada decision en vez de un solo numero.
    """
    y_true = np.asarray(y_true).reshape(-1).astype(int)
    scores = np.asarray(scores, dtype=np.float64).reshape(-1)
    umbrales = np.unique(np.concatenate(([0.0, 1.0], np.linspace(0, 1, n), scores)))
    filas = []
    for u in umbrales:
        s = binary_scores(y_true, (scores >= u).astype(int))
        filas.append((u, s["precision"], s["recall"],
                      fbeta(s["precision"], s["recall"], 1.0),
                      fbeta(s["precision"], s["recall"], 2.0)))
    return np.array(filas)   # columnas: umbral, precision, recall, f1, f2
