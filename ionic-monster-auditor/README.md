# Monster Auditor Ionic

Aplicación web Ionic/Angular standalone que consume dos modelos ONNX locales:
presencia Monster y, solo cuando corresponde, clasificación de sabor. El
entrenamiento y la exportación de esos archivos se realizan en la raíz del
proyecto; sigue primero el [README principal](../README.md).

## Ejecutar

Desde esta carpeta, usa Node.js `22.12+` o `24+` y npm. Angular 20 también
acepta Node 20, pero la CLI de Capacitor 8 requiere Node 22 o superior:

```bash
npm ci
npm run sync:models
npm start
```

El prestart copia OpenCV.js y los archivos `.wasm`/`.mjs` de ONNX Runtime desde
dependencias fijadas en el lockfile. No se usa CDN durante la ejecución.

## Probar desde un teléfono en la red local

`npm start` escucha en `localhost` de forma predeterminada. Para permitir
conexiones desde otro dispositivo y habilitar la cámara, detén el servidor con
`Ctrl+C` y reinícialo por HTTPS desde esta carpeta:

```powershell
npm start -- --ssl --host 0.0.0.0 --allowed-hosts=true
```

Obtén la IPv4 del computador con `ipconfig` y abre desde el teléfono una URL
como `https://192.168.100.39:4200`. La dirección puede cambiar al conectarse a
otra red. Ambos dispositivos deben estar en la misma red y Windows debe
permitir Node.js en redes privadas. No abras `localhost` en el teléfono:
apuntaría al propio teléfono, no al computador.

El certificado generado para desarrollo no es de una autoridad pública. La
primera vez, el navegador puede mostrar una advertencia: entra a las opciones
avanzadas, continúa al sitio y luego concede permiso de cámara. Este comando es
el equivalente actual del antiguo
`npm start -- --ssl --host 0.0.0.0 --disable-host-check`; Angular 20 reemplazó
esa última opción por `--allowed-hosts=true`.

Algunos puntos de acceso creados por un celular aíslan al teléfono de sus
clientes. Si la URL no responde aun con el servidor y firewall correctos,
conecta ambos dispositivos al mismo router Wi-Fi o crea el punto de acceso
desde Windows y conecta el teléfono a él.

### Cámara y contexto seguro

Los navegadores solo exponen `getUserMedia` en HTTPS o `localhost`. El comando
anterior usa HTTPS para la prueba local. Si el teléfono no acepta el
certificado de desarrollo, las alternativas son:

- publicar el build mediante un host HTTPS;
- usar un certificado HTTPS confiable para el teléfono;
- en Android conectado por USB y con ADB configurado, ejecutar
  `adb reverse tcp:4200 tcp:4200` y abrir `http://localhost:4200` en el teléfono.

No uses este servidor de desarrollo como hosting público permanente.

## Sincronizar modelos

El script espera estos artefactos generados por `python export_onnx.py`:

```text
../artifacts/metadata.json
../artifacts/onnx/binary.onnx
../artifacts/onnx/flavor.onnx
```

Luego ejecuta:

```bash
npm run sync:models
```

Si todavía no existen, se escribe metadata placeholder. La interfaz, las
pruebas y el build siguen funcionando, pero la inferencia queda deshabilitada
con un mensaje explícito.

## Verificar

```bash
npm run lint
npm run test:ci
npm run build
```

## Generar e instalar el APK Android

La plataforma Capacitor Android está configurada con el identificador
`cl.mattias.monsterauditor`. Instala Android Studio, completa el asistente para
instalar el Android SDK y asegúrate de tener un JDK 21. En este computador se
usa `%USERPROFILE%\.gradle\jdks\monster-auditor-jdk21`. Abre una terminal nueva
en esta carpeta y ejecuta:

```powershell
npm ci
npm run android:apk
```

El comando usa ese JDK 21 y el SDK de `%LOCALAPPDATA%\Android\Sdk`. No apunta al
Java incluido con Android Studio porque la versión instalada actualmente es
Java 25 y Gradle 8.14 no puede ejecutarse con ella.

El APK queda en:

```text
monster_auditor.apk
```

Cópialo al teléfono, permite temporalmente la instalación desde esa fuente e
instálalo. La aplicación incluye los modelos ONNX y los runtimes locales, por
lo que después de instalarla no necesita el computador ni conexión a Internet.
Android solicitará acceso a la cámara al usarla por primera vez.

Cada vez que cambies el frontend o reemplaces los modelos, vuelve a ejecutar
`npm run android:apk`. Para trabajar desde Android Studio usa:

```powershell
npm run android:sync
npm run android:open
```

El APK `debug` sirve para probar o instalar manualmente. Para publicar en
Google Play se debe generar y firmar una versión `release`/AAB.

El contrato esperado es RGB float32 NHWC [1, 224, 224, 3], rango 0..255. La
normalización Rescaling(1/255) vive dentro de los modelos. Las clases, nombres
de archivos y umbral se leen desde metadata.json.

## Alcance

La imagen o el frame completo se usa como ROI y se redimensiona. Esto es
clasificación, no detección de objetos: la app no localiza automáticamente
todas las latas ni dibuja cajas. OpenCV.js libera cada Mat en finally, ONNX
Runtime mantiene una sola sesión por modelo y el loop de cámara descarta frames
mientras hay una inferencia en curso.
