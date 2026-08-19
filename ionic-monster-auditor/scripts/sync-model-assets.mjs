import { createHash } from 'node:crypto';
import {
  copyFile,
  mkdir,
  readFile,
  readdir,
  stat,
  unlink,
  writeFile,
} from 'node:fs/promises';
import { basename, dirname, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

const projectRoot = resolve(dirname(fileURLToPath(import.meta.url)), '..');
// Los artefactos los produce export_onnx.py en la raiz del proyecto.
const artifactsRoot = resolve(projectRoot, '..', 'artifacts');
const destinationRoot = resolve(projectRoot, 'src', 'assets', 'models');
const sourceMetadata = resolve(artifactsRoot, 'metadata.json');
const destinationMetadata = resolve(destinationRoot, 'metadata.json');

const placeholder = {
  schemaVersion: 1,
  ready: false,
  message:
    'Faltan los modelos ONNX reales. Ejecuta el entrenamiento, la exportacion y luego npm run sync:models.',
  input: {
    shape: [1, 224, 224, 3],
    layout: 'NHWC',
    dtype: 'float32',
    color: 'RGB',
    range: [0, 255],
    normalization: 'Rescaling(1/255) inside model',
  },
  presence: {
    modelFile: 'presence.onnx',
    classes: ['no_monster', 'monster'],
    positiveClass: 'monster',
    threshold: 0.5,
    outputKind: 'logits',
  },
  flavor: {
    modelFile: 'flavor.onnx',
    classes: ['mango_loco', 'original', 'ultra_white'],
    outputKind: 'logits',
  },
};

async function isFile(path) {
  try {
    return (await stat(path)).isFile();
  } catch {
    return false;
  }
}

async function sha256(path) {
  return createHash('sha256').update(await readFile(path)).digest('hex');
}

function expectedSha(metadata, task) {
  const value = metadata?.[task]?.sha256;
  if (typeof value !== 'string' || !/^[0-9a-f]{64}$/i.test(value)) {
    throw new Error('Metadata sin SHA-256 valido para ' + task + '.');
  }
  return value.toLowerCase();
}

async function removeOnnxAssets(keep = new Set()) {
  await mkdir(destinationRoot, { recursive: true });
  for (const entry of await readdir(destinationRoot, { withFileTypes: true })) {
    if (
      entry.isFile() &&
      entry.name.endsWith('.onnx') &&
      !keep.has(entry.name)
    ) {
      await unlink(resolve(destinationRoot, entry.name));
    }
  }
}

async function writePlaceholder(message) {
  await removeOnnxAssets();
  await writeFile(
    destinationMetadata,
    JSON.stringify({ ...placeholder, message }, null, 2) + '\n',
    'utf8',
  );
  console.log('Modelos no disponibles: se conserva metadata placeholder.');
}

export async function syncModelAssets() {
  if (!(await isFile(sourceMetadata))) {
    await writePlaceholder(placeholder.message);
    return;
  }

  let metadata;
  try {
    metadata = JSON.parse(await readFile(sourceMetadata, 'utf8'));
  } catch (error) {
    await writePlaceholder('artifacts/metadata.json no contiene JSON valido.');
    throw error;
  }

  if (metadata?.ready !== true) {
    await writePlaceholder(
      'artifacts/metadata.json existe, pero todavia no declara ready: true.',
    );
    return;
  }

  const presenceFile = basename(metadata?.presence?.modelFile ?? 'presence.onnx');
  const flavorFile = basename(metadata?.flavor?.modelFile ?? 'flavor.onnx');
  const sourcePresence = resolve(artifactsRoot, 'onnx', presenceFile);
  const sourceFlavor = resolve(artifactsRoot, 'onnx', flavorFile);

  if (!(await isFile(sourcePresence)) || !(await isFile(sourceFlavor))) {
    await writePlaceholder(
      'Existe artifacts/metadata.json, pero faltan uno o ambos modelos en artifacts/onnx/.',
    );
    return;
  }


  let expectedPresenceSha;
  let expectedFlavorSha;
  try {
    expectedPresenceSha = expectedSha(metadata, 'presence');
    expectedFlavorSha = expectedSha(metadata, 'flavor');
  } catch (error) {
    await writePlaceholder(
      error instanceof Error ? error.message : 'Metadata ONNX invalida.',
    );
    throw error;
  }
  const [actualPresenceSha, actualFlavorSha] = await Promise.all([
    sha256(sourcePresence),
    sha256(sourceFlavor),
  ]);
  if (
    actualPresenceSha !== expectedPresenceSha ||
    actualFlavorSha !== expectedFlavorSha
  ) {
    await writePlaceholder(
      'Los SHA-256 de los modelos no coinciden con artifacts/metadata.json.',
    );
    throw new Error('Integridad ONNX invalida; no se sincronizaron modelos.');
  }

  const expectedFiles = new Set([presenceFile, flavorFile]);
  await removeOnnxAssets(expectedFiles);
  await copyFile(sourcePresence, resolve(destinationRoot, presenceFile));
  await copyFile(sourceFlavor, resolve(destinationRoot, flavorFile));
  await copyFile(sourceMetadata, destinationMetadata);
  console.log('Modelos y metadata sincronizados desde ../artifacts.');
}

if (process.argv[1] === fileURLToPath(import.meta.url)) {
  await syncModelAssets();
}
