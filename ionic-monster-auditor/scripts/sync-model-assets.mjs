// Copia los dos ONNX generados por Python a los assets de Ionic.
import { copyFile, mkdir, readFile, stat, writeFile } from 'node:fs/promises';
import { dirname, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

// 1. Origen Python y destino Angular/Ionic
const appRoot = resolve(dirname(fileURLToPath(import.meta.url)), '..');
const artifacts = resolve(appRoot, '..', 'artifacts');
const destination = resolve(appRoot, 'src', 'assets', 'models');

async function exists(file) {
  try { return (await stat(file)).isFile(); } catch { return false; }
}

const placeholder = { schemaVersion: 1, ready: false,
  message: 'Faltan modelos. Ejecuta export_onnx.py y luego npm run sync:models.',
  input: { shape: [1, 224, 224, 3], layout: 'NHWC', dtype: 'float32', color: 'RGB', range: [0, 255] },
  presence: { modelFile: 'binary.onnx', classes: ['no_monster', 'monster'], positiveClass: 'monster', threshold: 0.5, outputKind: 'probabilities' },
  flavor: { modelFile: 'flavor.onnx', classes: [], outputKind: 'probabilities' },
};

// 2. Copia validada o placeholder explícito cuando faltan modelos
export async function syncModelAssets() {
  await mkdir(destination, { recursive: true });
  const metadataPath = resolve(artifacts, 'metadata.json');
  if (!(await exists(metadataPath))) {
    await writeFile(resolve(destination, 'metadata.json'), JSON.stringify(placeholder, null, 2));
    console.log('Modelos aún no exportados. Se dejó un placeholder.');
    return;
  }
  const metadata = JSON.parse(await readFile(metadataPath, 'utf8'));
  const files = [metadata.presence?.modelFile, metadata.flavor?.modelFile];
  if (metadata.ready !== true || files.some((file) => typeof file !== 'string') ||
      !(await exists(resolve(artifacts, 'onnx', files[0]))) ||
      !(await exists(resolve(artifacts, 'onnx', files[1])))) {
    throw new Error('metadata.json o los ONNX no están listos. Ejecuta export_onnx.py.');
  }
  await Promise.all(files.map((file) => copyFile(resolve(artifacts, 'onnx', file), resolve(destination, file))));
  await copyFile(metadataPath, resolve(destination, 'metadata.json'));
  console.log('Modelos sincronizados con Ionic.');
}

// 3. Entrada directa desde npm run sync:models
if (process.argv[1] === fileURLToPath(import.meta.url)) await syncModelAssets();
