# Métricas y curvas, explicadas desde cero

Todo con **un solo ejemplo numérico** que puedes seguir con lápiz, y al final
con **tus propios números** y tus gráficos.

Para generar los gráficos:

```powershell
.\.venv\Scripts\python.exe graficos.py           # solo validation
.\.venv\Scripts\python.exe graficos.py --test    # agrega los de test
```

Quedan en `artifacts/graficos/`.

**Contenido**

1. Los cuatro números de los que sale todo
2. Métricas de UN umbral: accuracy, precision, recall, specificity
3. F1, F2 y macro-F1
4. Por qué hacen falta curvas
5. La curva ROC y el ROC-AUC
6. La curva Precision-Recall y el PR-AUC
7. ROC contra PR: cuál usar
8. La curva de umbral
9. Las curvas de entrenamiento
10. Cómo leer TUS gráficos

---

## El ejemplo que usaremos siempre

10 imágenes. La etiqueta real y la probabilidad que dio el modelo:

```
imagen    A     B     C     D     E     F     G     H     I     J
real      0     0     0     0     1     1     1     1     1     1
P(monster) .10   .20   .35   .60   .40   .55   .70   .80   .90   .95
```

Cuatro negativos, seis positivos.

---

# 1. Los cuatro números de los que sale todo

Una métrica no se calcula sobre probabilidades: se calcula sobre **decisiones**.
Y para decidir hace falta un **umbral**. Con umbral 0,5:

```
predicción = P(monster) >= 0.5
              0     0     0     1     0     1     1     1     1     1
real          0     0     0     0     1     1     1     1     1     1
              TN    TN    TN    FP    FN    TP    TP    TP    TP    TP
```

| | Qué es | Cuántos | En tu producto |
|---|---|---:|---|
| **TP** | era positiva y dije positiva | 5 | encontré una Monster real |
| **TN** | era negativa y dije negativa | 3 | descarté bien un no-Monster |
| **FP** | era negativa y dije positiva | 1 | **falsa alarma**: el Modelo B le inventa un sabor |
| **FN** | era positiva y dije negativa | 1 | **se me escapó**: B nunca la ve |

La **matriz de confusión** es solo esos cuatro números ordenados:

```
                    pred no_monster   pred monster
real no_monster          TN=3             FP=1
real monster             FN=1             TP=5
```

Filas = lo real. Columnas = lo predicho. **La diagonal son los aciertos.**

> Antes de interpretar cualquier matriz, confirma el orden de filas y columnas.
> Una matriz permutada se lee perfectamente y dice mentiras.

---

# 2. Métricas de UN umbral

```
accuracy    = (TP + TN) / total      = (5 + 3) / 10 = 0,800
precision   = TP / (TP + FP)         = 5 / 6        = 0,833
recall      = TP / (TP + FN)         = 5 / 6        = 0,833
specificity = TN / (TN + FP)         = 3 / 4        = 0,750
FPR         = FP / (FP + TN)         = 1 / 4        = 0,250  = 1 - specificity
```

**Cómo distinguir precision de recall sin confundirse.** Mira el denominador:

- **precision** divide por lo que **dije**. *"De las veces que grité ¡Monster!, ¿cuántas veces tenía razón?"*
- **recall** divide por lo que **había**. *"De todas las Monster que existían, ¿cuántas encontré?"*

Son independientes: puedes tener precision 1,0 diciendo "Monster" una sola vez y acertando, con recall 0,01.

### El baseline de clase mayoritaria

Es la accuracy de **responder siempre la clase más frecuente**. Aquí: 6 de 10 son positivos → **0,600**.

**Si tu modelo no le gana a ese número, no aprendió nada.** El caso clásico: 95 negativos y 5 positivos; responder siempre "no" da **95 % de accuracy y recall 0**. Por eso la accuracy sola no sirve, y por eso tu reporte siempre incluye el baseline.

En tus números: presencia da accuracy 0,9128 contra un baseline de 0,6644. Le ganas por 25 puntos, y eso es lo que hace significativa la cifra.

---

# 3. F1, F2 y macro-F1

Precision y recall se mueven en direcciones opuestas. Hace falta un número que los combine.

### F1

```
F1 = 2 · P · R / (P + R)        = 2 · 0,833 · 0,833 / 1,667 = 0,833
```

Es la **media armónica**, no la aritmética. La diferencia importa:

```
con P = 1,0 y R = 0,0:
   media aritmética = 0,50    <- disimula el desastre
   media armónica   = 0,00    <- lo denuncia
```

La media armónica **castiga los desequilibrios**: si una de las dos es mala, F1 es malo.

### F-beta y F2

```
F_beta = (1 + b²) · P · R / (b² · P + R)
```

- **b = 1** → F1: precision y recall pesan igual.
- **b = 2** → F2: el recall pesa **cuatro veces** más (b² = 4).

**Por qué tu proyecto usa F2 para elegir el umbral:** un falso negativo del Modelo A impide que el Modelo B se ejecute, y ese error es **irrecuperable**. Un falso positivo solo cuesta una llamada de más. Los dos errores no valen lo mismo, así que la métrica que los combina no puede tratarlos igual.

### Macro-F1 (para el Modelo B, que tiene 3 clases)

Se convierte el problema de 3 clases en **3 problemas binarios** (*una clase contra el resto*), se calcula el F1 de cada uno y se **promedian con el mismo peso**.

Con tu matriz de test `[[10,0,0],[0,9,1],[1,2,7]]`:

```
mango_loco   vs resto:  P = 10/11 = 0,909   R = 10/10 = 1,000   F1 = 0,952
original     vs resto:  P =  9/11 = 0,818   R =  9/10 = 0,900   F1 = 0,857
ultra_white  vs resto:  P =  7/8  = 0,875   R =  7/10 = 0,700   F1 = 0,778

macro-F1 = (0,952 + 0,857 + 0,778) / 3 = 0,862
```

**Por qué macro y no ponderado:** el *weighted*-F1 promedia según cuántos ejemplos tiene cada clase, así que una clase rara casi no influye. El macro le da el mismo peso a las tres, y por eso delata a la clase que va mal. Si Mango Loco tuviera recall 0, el macro-F1 se desplomaría aunque la accuracy global apenas se moviera.

---

# 4. Por qué hacen falta curvas

Todas las métricas anteriores dependen del **umbral**. Miden **una decisión**, no el modelo.

Si cambias el umbral, cambian todas. Entonces, ¿cómo comparas dos modelos sin que la comparación dependa de dónde pusiste el corte?

**Recorriendo todos los umbrales posibles a la vez.** Eso es una curva:

- Ordenas los ejemplos de mayor a menor probabilidad.
- Vas bajando el umbral de a un ejemplo.
- En cada paso recalculas las métricas y guardas el punto.

El **área bajo esa curva** resume el modelo **con independencia del umbral**. Por eso el AUC es la comparación más limpia entre dos modelos.

---

# 5. La curva ROC y el ROC-AUC

Enfrenta **TPR** contra **FPR**:

```
TPR = TP / (TP + FN)     = recall.      De los positivos, cuántos encontré.
FPR = FP / (FP + TN)     = 1 - specificity.  De los negativos, cuántos marqué mal.
```

### Construcción paso a paso, con el ejemplo

Ordenamos de mayor a menor probabilidad y bajamos el umbral de a uno:

| P | real | TP | FP | TPR | FPR |
|---:|:---:|---:|---:|---:|---:|
| — | — | 0 | 0 | 0,000 | 0,000 |
| 0,95 | 1 | 1 | 0 | 0,167 | 0,000 |
| 0,90 | 1 | 2 | 0 | 0,333 | 0,000 |
| 0,80 | 1 | 3 | 0 | 0,500 | 0,000 |
| 0,70 | 1 | 4 | 0 | 0,667 | 0,000 |
| 0,60 | **0** | 4 | 1 | 0,667 | **0,250** |
| 0,55 | 1 | 5 | 1 | 0,833 | 0,250 |
| 0,40 | 1 | 6 | 1 | **1,000** | 0,250 |
| 0,35 | 0 | 6 | 2 | 1,000 | 0,500 |
| 0,20 | 0 | 6 | 3 | 1,000 | 0,750 |
| 0,10 | 0 | 6 | 4 | 1,000 | 1,000 |

**Cada positivo mueve el punto hacia ARRIBA. Cada negativo lo mueve hacia la DERECHA.**

Un modelo perfecto sube primero hasta arriba del todo y recién después se mueve a la derecha: pasa por la esquina superior izquierda.

### El área (regla del trapecio)

```
(0 , 0.667) -> (0.25, 0.667):   ancho 0,25 × altura 0,667 = 0,1667
(0.25, 1.0) -> (0.50, 1.0)  :   0,25 × 1,0               = 0,2500
(0.50, 1.0) -> (0.75, 1.0)  :   0,25 × 1,0               = 0,2500
(0.75, 1.0) -> (1.00, 1.0)  :   0,25 × 1,0               = 0,2500
                                                    ROC-AUC = 0,9167
```

### La interpretación que hay que saber decir

> **El ROC-AUC es la probabilidad de que, tomando un positivo y un negativo al
> azar, el modelo le dé más puntaje al positivo.**

Compruébalo: hay 6 positivos × 4 negativos = **24 parejas**. Cuenta en cuántas el positivo tiene mayor probabilidad:

```
el negativo 0,10 pierde contra los 6 positivos   -> 6
el negativo 0,20 pierde contra los 6             -> 6
el negativo 0,35 pierde contra los 6             -> 6
el negativo 0,60 gana a 0,40 y 0,55, pierde con 4 -> 4
                                          total  = 22 de 24 = 0,9167
```

**Exactamente el mismo número.** Por eso 0,5 es "como lanzar una moneda" (la diagonal del gráfico) y 1,0 es orden perfecto.

---

# 6. La curva Precision-Recall y el PR-AUC

Mismo recorrido, pero enfrentando **precision** contra **recall**:

| P | real | TP | FP | precision | recall | ΔR | área |
|---:|:---:|---:|---:|---:|---:|---:|---:|
| 0,95 | 1 | 1 | 0 | 1,000 | 0,167 | 0,167 | 0,1667 |
| 0,90 | 1 | 2 | 0 | 1,000 | 0,333 | 0,167 | 0,1667 |
| 0,80 | 1 | 3 | 0 | 1,000 | 0,500 | 0,167 | 0,1667 |
| 0,70 | 1 | 4 | 0 | 1,000 | 0,667 | 0,167 | 0,1667 |
| 0,60 | **0** | 4 | 1 | 0,800 | 0,667 | 0,000 | 0,0000 |
| 0,55 | 1 | 5 | 1 | 0,833 | 0,833 | 0,167 | 0,1389 |
| 0,40 | 1 | 6 | 1 | 0,857 | 1,000 | 0,167 | 0,1429 |
| 0,35 | 0 | 6 | 2 | 0,750 | 1,000 | 0,000 | 0,0000 |
| 0,20 | 0 | 6 | 3 | 0,667 | 1,000 | 0,000 | 0,0000 |
| 0,10 | 0 | 6 | 4 | 0,600 | 1,000 | 0,000 | 0,0000 |

**PR-AUC = 0,9484**

Dos detalles que se preguntan:

1. **Cuando aparece un negativo, el recall no sube**, así que ese paso **no aporta área** — solo baja la precision de los pasos siguientes.
2. Los negativos del final, una vez alcanzado recall 1,0, **no aportan nada**. La curva PR simplemente los ignora.

### La línea base de la curva PR no es 0,5

En ROC, el azar es la diagonal (AUC 0,5). En PR, el azar es una **línea horizontal a la altura de la proporción de positivos**. Aquí 6/10 = **0,600**. En tu test de presencia, 100/298 = **0,336**.

Por eso un PR-AUC de 0,7 puede ser excelente o mediocre según cuántos positivos haya. **Siempre hay que mirarlo contra su línea base**, y por eso el gráfico la dibuja.

---

# 7. ROC contra PR: cuál usar

La diferencia está en **una sola cosa**: qué números entran en las fórmulas.

```
ROC:  TPR = TP/(TP+FN)      FPR = FP/(FP+TN)     <- usa TN
PR :  recall = TP/(TP+FN)   precision = TP/(TP+FP)  <- NO usa TN en ninguna
```

**Consecuencia práctica.** Imagina 10.000 negativos fáciles y 100 positivos. Si el modelo marca mal 100 negativos:

```
FPR = 100 / 10.000 = 0,01     -> la curva ROC casi no se mueve: se ve preciosa
precision = 100 / 200 = 0,50  -> la curva PR se desploma: la mitad son falsas alarmas
```

**Con clases desbalanceadas, el ROC-AUC se infla** porque acertar los negativos obvios sale gratis. **El PR-AUC no**, porque nunca mira los TN.

**Regla:** cuando te importa la clase positiva y hay muchos más negativos —tu Modelo A—, la métrica principal es el **PR-AUC**. El ROC-AUC lo reportas como complemento.

### Y lo que ninguno de los dos garantiza

> **Un AUC alto no significa que tu umbral actual sea bueno.** El AUC mide la
> capacidad de **ordenar** los casos. Elegir dónde cortar es una decisión
> aparte, y para eso está la curva de umbral.

Puedes tener ROC-AUC 0,99 y una matriz de confusión pésima si pusiste el corte en el lugar equivocado.

---

# 8. La curva de umbral

Es el gráfico que **explica por qué tu umbral es el que es**: precision, recall, F1 y F2 dibujados contra todos los umbrales posibles, con una línea vertical en el elegido.

Cómo se lee, de izquierda a derecha:

```
umbral bajo   ->  aceptas casi todo
                  recall alto, precision baja, MUCHAS llamadas al Modelo B
umbral alto   ->  aceptas casi nada
                  precision alta, recall bajo, Monsters reales perdidas
```

El umbral elegido es donde **F2 alcanza su máximo**, y la línea roja lo marca. Si ves que la línea roja no coincide con el pico de F2, algo está mal en tu pipeline.

**El precio, en tus números de test:** con umbral 0,306 el Modelo A dejó pasar solo 24 de 30 Monsters reales (aceptación 0,80). Esas 6 perdidas son la razón de que tu accuracy punta a punta sea 0,7333 y no más. Bajar el umbral las recuperaría a costa de más falsas alarmas. **Ese es el intercambio, y el gráfico lo muestra entero.**

---

# 9. Las curvas de entrenamiento

Dos líneas: la loss de train y la de validation, por época. No se busca "el número más bajo": se buscan **relaciones**.

| Lo que ves | Diagnóstico | Qué revisar primero |
|---|---|---|
| Las dos bajan juntas | Aprendizaje sano | Seguir; quizá faltan épocas |
| Train baja, **validation sube** | **Sobreajuste** | Duplicados y fuga primero; luego augmentation, regularización |
| Las dos **planas y altas** | **Subajuste** | Learning rate, etiquetas, preprocesamiento, capacidad |
| Las dos cerca del **azar** | **Pipeline roto** | Orden de clases, normalización, loss |
| Muy **ruidosas** | Validation pequeña o LR alto | Repetir con split fijo |
| Validation **mejor** que train | Suele ser **normal** | El dropout dificulta train, no validation |
| Se corta antes del máximo | **Early stopping** hizo su trabajo | Nada: guardó la mejor época |

La línea verde vertical de tu gráfico marca **la época que quedó guardada**, que no es la última: `restore_best_weights=True` devuelve los pesos de la mejor validation.

---

# 10. Cómo leer TUS gráficos

Después de correr `graficos.py --test` tendrás diez archivos. Estos son los cuatro que importan.

### `curvas_entrenamiento_presence.png`

Tu entrenamiento paró solo en la época 15 con la mejor en la 10. Las dos loss bajan juntas y se quedan alrededor de 0,42: **no hay sobreajuste, hay una tarea difícil**. Eso es coherente con haber agregado negativos difíciles: el problema se volvió genuinamente más duro.

### `pr_presence_test.png` — el más importante

PR-AUC **0,9374** contra una línea base de **0,336** (100 positivos de 298). Casi tres veces el azar.

> ⚠️ Ese 0,9374 es **mayor** que el 0,8333 de validation, y hay que saber por
> qué: los negativos difíciles se agregaron solo a train y validation, **nunca a
> test**, porque estaba protegido. Tu validation es hoy más exigente que tu
> test. Los dos números **no son comparables entre sí**.

### `roc_presence_test.png`

La curva sube rápido y se aleja de la diagonal. Sirve como complemento, pero recuerda que **con 198 negativos contra 100 positivos está algo inflada** respecto del PR.

### `umbral_test.png`

Aquí ves el costo de tu decisión: la línea roja en 0,306 está en la zona donde el recall ya empezó a caer. Es el gráfico que explica, sin que tengas que argumentar nada, por qué perdiste 6 Monsters reales.

### Las matrices

`matriz_presence_test.png` → `[[182, 16], [10, 90]]`
`matriz_flavor_test.png` → `[[10,0,0], [0,9,1], [1,2,7]]`

En la de sabor mira las columnas: en validation los 4 errores iban todos hacia `ultra_white` y parecía un sesgo; en test solo 1 de 4 va en esa dirección. **Con 30 imágenes un error mueve 3,3 puntos: la hipótesis no se confirmó.**

---

## Resumen de una página

| Métrica | Fórmula | Depende del umbral | Cuándo la usas |
|---|---|:---:|---|
| accuracy | (TP+TN)/total | sí | Solo junto al baseline |
| precision | TP/(TP+FP) | sí | Cuando la falsa alarma cuesta |
| recall | TP/(TP+FN) | sí | Cuando perder un positivo cuesta |
| specificity | TN/(TN+FP) | sí | Complemento de precision |
| F1 | 2PR/(P+R) | sí | Equilibrio |
| F2 | 5PR/(4P+R) | sí | Cuando el recall importa 4× más |
| macro-F1 | promedio de F1 por clase | sí | Multiclase con clases que importan igual |
| **ROC-AUC** | área TPR-FPR | **no** | Complemento; se infla con desbalance |
| **PR-AUC** | área precision-recall | **no** | **Métrica principal con desbalance** |
