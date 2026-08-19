# Monster Auditor Ionic

Aplicación web Ionic/Angular standalone que consume dos modelos ONNX locales:
presencia Monster y, solo cuando corresponde, clasificación de sabor.

## Ejecutar

Desde esta carpeta:

    npm ci
    npm start

El prestart copia OpenCV.js y los archivos `.wasm`/`.mjs` de ONNX Runtime desde
dependencias fijadas en el lockfile. No se usa CDN durante la ejecución.

## Sincronizar modelos

El script espera estos artefactos del proyecto Python:

    ../artifacts/metadata.json
    ../artifacts/onnx/presence.onnx
    ../artifacts/onnx/flavor.onnx

Luego ejecuta:

    npm run sync:models

Si todavía no existen, se escribe metadata placeholder. La interfaz, las
pruebas y el build siguen funcionando, pero la inferencia queda deshabilitada
con un mensaje explícito.

## Verificar

    npm run lint
    npm run test:ci
    npm run build

El contrato esperado es RGB float32 NHWC [1, 224, 224, 3], rango 0..255. La
normalización Rescaling(1/255) vive dentro de los modelos. Las clases, nombres
de archivos y umbral se leen desde metadata.json.

## Alcance

La imagen o el frame completo se usa como ROI y se redimensiona. Esto es
clasificación, no detección de objetos: la app no localiza automáticamente
todas las latas ni dibuja cajas. OpenCV.js libera cada Mat en finally, ONNX
Runtime mantiene una sola sesión por modelo y el loop de cámara descarta frames
mientras hay una inferencia en curso.
