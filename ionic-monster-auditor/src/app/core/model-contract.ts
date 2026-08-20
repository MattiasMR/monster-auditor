// 1. Tipos compartidos entre metadata, ONNX Runtime y el pipeline
export type OutputKind = 'logits' | 'probabilities';

export interface InputContract {
  shape: [number, number, number, number];
  layout: 'NHWC';
  dtype: 'float32';
  color: 'RGB';
  range: [number, number];
  normalization: string;
}

export interface ModelDescriptor {
  modelFile: string;
  inputName?: string;
  outputName?: string;
  classes: string[];
  outputKind: OutputKind;
}

export interface PresenceDescriptor extends ModelDescriptor {
  positiveClass: string;
  threshold: number;
}

export interface ModelMetadata {
  schemaVersion: number;
  ready: boolean;
  message?: string;
  input: InputContract;
  presence: PresenceDescriptor;
  flavor: ModelDescriptor;
}

export interface ModelPrediction {
  probabilities: Record<string, number>;
  latencyMs: number;
}

export class ModelAssetsUnavailableError extends Error {
  constructor(message: string) {
    super(message);
    this.name = 'ModelAssetsUnavailableError';
  }
}

// 2. Validadores internos de metadata.json
function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null;
}

function requireStringArray(value: unknown, field: string): string[] {
  if (
    !Array.isArray(value) ||
    value.length === 0 ||
    value.some((item) => typeof item !== 'string' || item.length === 0)
  ) {
    throw new Error('Metadata invalida: ' + field + ' debe contener clases.');
  }
  return value;
}

function validateModelFile(value: unknown, field: string): string {
  if (
    typeof value !== 'string' ||
    !value.endsWith('.onnx') ||
    value.includes('..') ||
    value.includes('/') ||
    value.includes('\\')
  ) {
    throw new Error('Metadata invalida: ' + field + ' debe ser un archivo .onnx local.');
  }
  return value;
}

function validateDescriptor(
  value: unknown,
  field: string,
): ModelDescriptor {
  if (!isRecord(value)) {
    throw new Error('Metadata invalida: falta ' + field + '.');
  }
  const outputKind = value['outputKind'];
  if (outputKind !== 'logits' && outputKind !== 'probabilities') {
    throw new Error('Metadata invalida: ' + field + '.outputKind.');
  }
  return {
    modelFile: validateModelFile(value['modelFile'], field + '.modelFile'),
    inputName:
      typeof value['inputName'] === 'string' ? value['inputName'] : undefined,
    outputName:
      typeof value['outputName'] === 'string' ? value['outputName'] : undefined,
    classes: requireStringArray(value['classes'], field + '.classes'),
    outputKind,
  };
}

// 3. Validación completa del contrato exportado por Python
export function parseMetadata(value: unknown): ModelMetadata {
  if (!isRecord(value)) {
    throw new Error('metadata.json no contiene un objeto.');
  }
  if (value['ready'] !== true) {
    const message =
      typeof value['message'] === 'string'
        ? value['message']
        : 'Los modelos ONNX todavia no estan sincronizados.';
    throw new ModelAssetsUnavailableError(message);
  }

  const input = value['input'];
  if (!isRecord(input)) {
    throw new Error('Metadata invalida: falta input.');
  }
  const shape = input['shape'];
  if (
    !Array.isArray(shape) ||
    shape.length !== 4 ||
    shape.some((dimension) => typeof dimension !== 'number') ||
    shape[0] !== 1 ||
    shape[1] !== 224 ||
    shape[2] !== 224 ||
    shape[3] !== 3
  ) {
    throw new Error('La app requiere input NHWC [1, 224, 224, 3].');
  }
  const range = input['range'];
  if (
    !Array.isArray(range) ||
    range.length !== 2 ||
    range[0] !== 0 ||
    range[1] !== 255
  ) {
    throw new Error('La app requiere rango de entrada 0..255.');
  }
  if (
    input['layout'] !== 'NHWC' ||
    input['dtype'] !== 'float32' ||
    input['color'] !== 'RGB'
  ) {
    throw new Error('La app requiere NHWC, float32 y RGB.');
  }

  const presenceBase = validateDescriptor(value['presence'], 'presence');
  const presenceRaw = value['presence'] as Record<string, unknown>;
  const positiveClass = presenceRaw['positiveClass'];
  const threshold = presenceRaw['threshold'];
  if (
    typeof positiveClass !== 'string' ||
    !presenceBase.classes.includes(positiveClass)
  ) {
    throw new Error('Metadata invalida: presence.positiveClass.');
  }
  if (
    typeof threshold !== 'number' ||
    !Number.isFinite(threshold) ||
    threshold < 0 ||
    threshold > 1
  ) {
    throw new Error('Metadata invalida: presence.threshold debe estar entre 0 y 1.');
  }

  const flavor = validateDescriptor(value['flavor'], 'flavor');
  return {
    schemaVersion:
      typeof value['schemaVersion'] === 'number' ? value['schemaVersion'] : 1,
    ready: true,
    message: typeof value['message'] === 'string' ? value['message'] : undefined,
    input: {
      shape: shape as [number, number, number, number],
      layout: 'NHWC',
      dtype: 'float32',
      color: 'RGB',
      range: [0, 255],
      normalization:
        typeof input['normalization'] === 'string'
          ? input['normalization']
          : 'Rescaling(1/255) inside model',
    },
    presence: {
      ...presenceBase,
      positiveClass,
      threshold,
    },
    flavor,
  };
}

// 4. Conversión de logits o salidas finales a probabilidades
export function sigmoid(value: number): number {
  if (value >= 0) {
    return 1 / (1 + Math.exp(-value));
  }
  const exponential = Math.exp(value);
  return exponential / (1 + exponential);
}

export function softmax(values: readonly number[]): number[] {
  if (values.length === 0) {
    throw new Error('El modelo devolvio una salida vacia.');
  }
  const maximum = Math.max(...values);
  const exponentials = values.map((value) => Math.exp(value - maximum));
  const total = exponentials.reduce((sum, value) => sum + value, 0);
  return exponentials.map((value) => value / total);
}

export function outputProbabilities(
  values: readonly number[],
  classes: readonly string[],
  outputKind: OutputKind,
): Record<string, number> {
  if (values.length !== classes.length) {
    throw new Error(
      'La salida ONNX no coincide con la cantidad de clases en metadata.',
    );
  }
  const probabilities =
    outputKind === 'logits' ? softmax(values) : Array.from(values);
  return classes.reduce<Record<string, number>>((result, className, index) => {
    result[className] = probabilities[index];
    return result;
  }, {});
}
