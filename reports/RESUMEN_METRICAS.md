# Informe de métricas — Monster Auditor

Generado desde los modelos ya entrenados. No hubo reentrenamiento ni ajuste de
pesos: se leyeron los historiales guardados y se ejecutó inferencia sobre test.

## Modelo A — Monster / no Monster

| Métrica | Test |
|---|---:|
| Accuracy | 0.989 |
| Balanced accuracy | 0.972 |
| Precision | 0.899 |
| Recall / sensibilidad | 0.952 |
| Especificidad | 0.992 |
| F1 | 0.925 |
| ROC-AUC | 0.997 |
| PR-AUC / average precision | 0.948 |

Confusión: TN=3907, FP=31,
FN=14, TP=276.

![ROC y Precision–Recall](02_binary_roc_pr.png)

![Matriz binaria](03_binary_confusion.png)

## Modelo B — siete sabores

| Métrica | Test |
|---|---:|
| Accuracy | 0.720 |
| Balanced accuracy | 0.700 |
| Macro precision | 0.777 |
| Macro recall | 0.700 |
| Macro-F1 | 0.697 |
| Weighted-F1 | 0.701 |
| Top-2 accuracy | 0.933 |
| Macro ROC-AUC OvR | 0.968 |
| Macro average precision OvR | 0.868 |

| Sabor | Precision | Recall | F1 | ROC-AUC OvR | Soporte |
|---|---:|---:|---:|---:|---:|
| `mango_loco` | 1.000 | 0.300 | 0.462 | 0.988 | 10 |
| `original` | 0.667 | 0.600 | 0.632 | 0.960 | 10 |
| `ultra_white` | 0.615 | 0.800 | 0.696 | 0.922 | 10 |
| `ultra_peachy_keen` | 1.000 | 1.000 | 1.000 | 1.000 | 10 |
| `aussie_lemonade` | 0.600 | 1.000 | 0.750 | 0.978 | 15 |
| `zero_sugar` | 0.667 | 0.400 | 0.500 | 0.934 | 10 |
| `ultra_gold` | 0.889 | 0.800 | 0.842 | 0.997 | 10 |

![Matriz de sabores](04_flavor_confusion.png)

![Métricas por sabor](05_flavor_metricas_por_clase.png)

![ROC por sabor](06_flavor_roc_ovr.png)

## Curvas de aprendizaje

Estas curvas provienen de `history.json`; train y validation se registraron
durante el entrenamiento original.

![Entrenamiento Modelo A](01_entrenamiento_binary.png)

![Entrenamiento Modelo B](01_entrenamiento_flavor.png)

## Lectura honesta

El Modelo A tiene buen desempeño y la PR-AUC es especialmente informativa por
el desbalance de test. El Modelo B es más débil y test solo contiene 75 casos;
las curvas por sabor deben presentarse junto al soporte y la matriz de
confusión, no como evidencia aislada. Estos resultados ya son finales: no se
usarán para escoger nuevos hiperparámetros.
