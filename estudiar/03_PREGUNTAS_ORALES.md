# Preguntas que podrían hacerte (con respuesta corta)

1. **¿Qué problema resuelves?**
   Clasificación de imágenes: primero Monster/no Monster y luego uno de siete
   sabores, si el primer modelo acepta.

2. **¿Por qué dos modelos?**
   Softmax de sabores siempre elige una clase. El binario permite rechazar
   imágenes que no son Monster antes de pedir un sabor.

3. **¿Es detector de objetos?**
   No. Clasifica un frame completo o ROI. Detectar varias latas requeriría
   cajas delimitadoras y otro tipo de dataset/modelo.

4. **¿Qué son train, validation y test?**
   Train ajusta pesos; validation decide hiperparámetros; test se reserva para
   estimar el resultado final.

5. **¿Por qué necesitabas test si Kaggle solo traía train y val?**
   Repartí train en 80% train y 20% validation; mantuve val original como test.
   Así no uso el conjunto final para tomar decisiones.

6. **¿Qué hace la semilla?**
   Hace reproducible el barajado y split. Misma fuente y código producen el
   mismo reparto, aunque no promete bit a bit el mismo resultado en toda GPU.

7. **¿Qué hace `--clean`?**
   Borra solo `data/`, no `dataset_original/`. Reconstruye los splits y convierte
   imágenes a JPEG RGB válido.

8. **¿Por qué convertir WebP/PNG a JPEG RGB?**
   TensorFlow necesita entradas homogéneas. La conversión evita animaciones,
   perfiles o canales extra; el modelo recibe siempre tres canales RGB.

9. **¿Por qué 224×224?**
   Reduce costo y da una forma fija a la CNN/ONNX. Es un compromiso entre detalle
   visual, memoria y velocidad.

10. **¿Qué hace una convolución?**
    Aplica filtros aprendibles sobre vecindarios de píxeles para detectar
    patrones locales, desde bordes hasta rasgos más complejos.

11. **¿Qué hacen ReLU y max pooling?**
    ReLU introduce no linealidad; max pooling reduce resolución y costo,
    conservando respuestas fuertes.

12. **¿Qué hace dropout?**
    Durante train apaga aleatoriamente activaciones; ayuda a que no dependa de
    detalles particulares y reduce sobreajuste.

13. **¿Qué es early stopping?**
    Vigila `val_loss`, corta si ya no mejora y restaura los mejores pesos de
    validation, no necesariamente los de la última época.

14. **¿Qué optimizador usaste?**
    Adam. Actualiza los pesos usando gradientes y una adaptación por parámetro.

15. **¿Qué diferencia hay entre un parámetro y un hiperparámetro?**
    Pesos de convoluciones/densas se aprenden; filtros, dropout y learning rate
    se eligen antes y Optuna los busca.

16. **¿Por qué sigmoid en A y softmax en B?**
    A tiene una pregunta sí/no: una probabilidad. B tiene una sola clase entre
    siete mutuamente excluyentes: probabilidades que suman 1.

17. **¿Qué es el umbral 0.5?**
    La regla que convierte P(Monster) en Monster/no Monster. Se podría ajustar
    con validation según costo de errores; aquí se fija y se despliega igual.

18. **¿Qué significa precision?**
    De los casos que predije Monster, la fracción realmente Monster.

19. **¿Qué significa recall?**
    De los Monster reales, la fracción que detecté.

20. **¿Puedes tener precision alta y recall bajo?**
    Sí: el modelo declara Monster solo cuando está muy seguro. Comete pocos FP,
    pero deja pasar muchos Monster como FN.

21. **¿Qué es F1?**
    Media armónica de precision y recall. Es baja si una de ambas es baja.

22. **¿Por qué no basta accuracy?**
    Con clases desbalanceadas se puede acertar la mayoría siempre y parecer
    bueno. Por eso A reporta F1/PR-AUC y B macro-F1.

23. **¿Qué mide PR-AUC?**
    El área de precision-recall al variar todos los umbrales; evalúa el ranking
    de positivos y es útil con desbalance.

24. **¿Qué es macro-F1?**
    F1 por cada sabor y promedio sin ponderar. Un sabor minoritario pesa igual.

25. **¿Qué es una matriz de confusión?**
    Tabla real vs predicho. La diagonal son aciertos; fuera de diagonal muestra
    cuáles sabores o clases se confunden.

26. **¿Qué es overfitting?**
    Rendimiento muy bueno en train que no se mantiene en validation. El modelo
    memorizó en lugar de generalizar.

27. **¿Cómo lo reduces aquí?**
    Dropout, early stopping, separación de datos y más variedad/negativos
    difíciles. La solución futura más fuerte es ampliar datos reales.

28. **¿Qué es data leakage?**
    Que información de validation/test influya en entrenamiento o decisiones.
    Mirar test para escoger parámetros es leakage.

29. **¿Qué hace Optuna?**
    Ejecuta trials con configuraciones distintas, mide validation, guarda el
    estudio y puede cortar trials malos. No mira test ni reutiliza sus pesos.

30. **¿Por qué reentrenas después de Optuna?**
    El trial ganador fue una evaluación de una configuración; entreno una vez el
    modelo final con esa configuración y guardo sus pesos como entrega.

31. **¿Qué hace ONNX?**
    Guarda el grafo y pesos en formato interoperable para que Ionic use ONNX
    Runtime Web sin requerir Python ni un servidor.

32. **¿Qué contrato debe coincidir entre Python e Ionic?**
    224×224, RGB, NHWC, float32, píxeles 0–255, normalización dentro del modelo,
    orden de clases y umbral.

33. **¿Qué aporta EC2?**
    Ejecuta entrenamiento remoto. Si tiene GPU, TensorFlow la usa con
    `--device auto`; en mi laboratorio la instancia `t3.medium` no tiene GPU y
    por eso entreno con CPU. El ONNX final se ejecuta localmente en la app; EC2
    no es parte de la inferencia del usuario.

34. **¿Cuál es el límite principal del proyecto?**
    Depende de fotos similares al dataset y no detecta objetos. Debo probar
    cámara real y recolectar variedad antes de prometer uso productivo.

35. **¿Cómo defenderías una métrica baja?**
    No inventaría calidad: mostraría matriz de confusión, distribución por
    clase, ejemplos de fallos y una acción concreta validada solo en validation.

## Mini discurso de 45 segundos

"Mi solución es una cascada de dos CNNs. La primera decide si una imagen es
Monster; así la segunda no inventa un sabor para una foto ajena. Descargo el
dataset fuente, preparo JPEG RGB de 224 por 224 y separo train, validation y
test de forma reproducible. Entreno pesos en train, uso validation para early
stopping y Optuna, y abro test una vez al final. Para el binario miro precision,
recall, F1 y PR-AUC; para sabores miro accuracy y macro-F1. Finalmente exporto
los modelos con la misma normalización a ONNX, que Ionic corre localmente. Sé
que el límite es que clasifica una foto/ROI, no detecta varias latas."
