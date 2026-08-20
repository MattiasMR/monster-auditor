import { copyFile, mkdir, stat } from 'node:fs/promises';
import { dirname, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

// 1. Mapa desde dependencias npm hacia assets servidos por la app
const projectRoot = resolve(dirname(fileURLToPath(import.meta.url)), '..');

const runtimeAssets = [
  [
    'node_modules/@techstark/opencv-js/dist/opencv.js',
    'src/assets/vendor/opencv/opencv.js',
  ],
  [
    'node_modules/onnxruntime-web/dist/ort-wasm-simd-threaded.wasm',
    'src/assets/vendor/ort/ort-wasm-simd-threaded.wasm',
  ],
  [
    'node_modules/onnxruntime-web/dist/ort-wasm-simd-threaded.mjs',
    'src/assets/vendor/ort/ort-wasm-simd-threaded.mjs',
  ],
];

// 2. Validación y copia de cada runtime local
async function assertFile(path) {
  const information = await stat(path);
  if (!information.isFile() || information.size === 0) {
    throw new Error('Asset de runtime invalido: ' + path);
  }
}

export async function syncRuntimeAssets() {
  for (const [sourceRelative, destinationRelative] of runtimeAssets) {
    const source = resolve(projectRoot, sourceRelative);
    const destination = resolve(projectRoot, destinationRelative);
    await assertFile(source);
    await mkdir(dirname(destination), { recursive: true });
    await copyFile(source, destination);
    console.log('Runtime local sincronizado: ' + destinationRelative);
  }
}

// 3. Entrada directa desde npm run sync:runtime
if (process.argv[1] === fileURLToPath(import.meta.url)) {
  await syncRuntimeAssets();
}
