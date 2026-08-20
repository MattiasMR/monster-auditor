import { Injectable } from '@angular/core';
import * as ort from 'onnxruntime-web';

import {
  ModelDescriptor,
  ModelMetadata,
  ModelPrediction,
  outputProbabilities,
  parseMetadata,
  sigmoid,
} from '../core/model-contract';

interface LoadedSessions {
  presence: ort.InferenceSession;
  flavor: ort.InferenceSession;
}

@Injectable({ providedIn: 'root' })
export class InferenceService {
  // 1. Estado reutilizable: metadata, sesiones y carga única
  private metadataValue?: ModelMetadata;
  private sessions?: LoadedSessions;
  private initialization?: Promise<ModelMetadata>;

  get metadata(): ModelMetadata {
    if (!this.metadataValue) {
      throw new Error('InferenceService todavia no fue inicializado.');
    }
    return this.metadataValue;
  }

  // 2. API pública para inicializar y predecir
  initialize(): Promise<ModelMetadata> {
    if (!this.initialization) {
      this.initialization = this.initializeOnce().catch((error: unknown) => {
        this.initialization = undefined;
        throw error;
      });
    }
    return this.initialization;
  }

  async predictPresence(input: Float32Array): Promise<ModelPrediction> {
    await this.initialize();
    const metadata = this.metadata;
    const values = await this.run(
      this.requireSessions().presence,
      metadata.presence,
      input,
    );

    let probabilities: Record<string, number>;
    if (values.output.length === 1) {
      const monsterProbability =
        metadata.presence.outputKind === 'logits'
          ? sigmoid(values.output[0])
          : values.output[0];
      const negativeClass = metadata.presence.classes.find(
        (name) => name !== metadata.presence.positiveClass,
      );
      if (!negativeClass) {
        throw new Error('Metadata de presencia no contiene la clase negativa.');
      }
      probabilities = {
        [negativeClass]: 1 - monsterProbability,
        [metadata.presence.positiveClass]: monsterProbability,
      };
    } else {
      probabilities = outputProbabilities(
        values.output,
        metadata.presence.classes,
        metadata.presence.outputKind,
      );
    }
    return { probabilities, latencyMs: values.latencyMs };
  }

  async predictFlavor(input: Float32Array): Promise<ModelPrediction> {
    await this.initialize();
    const metadata = this.metadata;
    const values = await this.run(
      this.requireSessions().flavor,
      metadata.flavor,
      input,
    );
    return {
      probabilities: outputProbabilities(
        values.output,
        metadata.flavor.classes,
        metadata.flavor.outputKind,
      ),
      latencyMs: values.latencyMs,
    };
  }

  // 3. Carga local de metadata, WASM y ambos modelos ONNX
  private async initializeOnce(): Promise<ModelMetadata> {
    const metadataResponse = await fetch(
      new URL('assets/models/metadata.json', document.baseURI),
      { cache: 'no-store' },
    );
    if (!metadataResponse.ok) {
      throw new Error(
        'No se pudo leer assets/models/metadata.json (' +
          metadataResponse.status +
          ').',
      );
    }
    const metadata = parseMetadata(await metadataResponse.json());

    ort.env.wasm.numThreads = 1;
    ort.env.wasm.wasmPaths = {
      wasm: new URL(
        'assets/vendor/ort/ort-wasm-simd-threaded.wasm',
        document.baseURI,
      ).href,
      mjs: new URL(
        'assets/vendor/ort/ort-wasm-simd-threaded.mjs',
        document.baseURI,
      ).href,
    };
    const options: ort.InferenceSession.SessionOptions = {
      executionProviders: ['wasm'],
      graphOptimizationLevel: 'all',
    };
    const [presence, flavor] = await Promise.all([
      ort.InferenceSession.create(
        this.modelUrl(metadata.presence.modelFile),
        options,
      ),
      ort.InferenceSession.create(
        this.modelUrl(metadata.flavor.modelFile),
        options,
      ),
    ]);
    this.validateSession(presence, metadata.presence, 'presencia');
    this.validateSession(flavor, metadata.flavor, 'sabores');
    this.metadataValue = metadata;
    this.sessions = { presence, flavor };
    return metadata;
  }

  // 4. Construcción del tensor y ejecución de una sesión
  private async run(
    session: ort.InferenceSession,
    descriptor: ModelDescriptor,
    input: Float32Array,
  ): Promise<{ output: number[]; latencyMs: number }> {
    const expectedLength = this.metadata.input.shape.reduce(
      (total, dimension) => total * dimension,
      1,
    );
    if (input.length !== expectedLength) {
      throw new Error(
        'Tensor invalido: se recibieron ' +
          input.length +
          ' valores y se esperaban ' +
          expectedLength +
          '.',
      );
    }
    const inputName = descriptor.inputName ?? session.inputNames[0];
    const outputName = descriptor.outputName ?? session.outputNames[0];
    const tensor = new ort.Tensor('float32', input, this.metadata.input.shape);
    const started = performance.now();
    const results = await session.run({ [inputName]: tensor });
    const latencyMs = performance.now() - started;
    const outputTensor = results[outputName];
    if (!outputTensor) {
      throw new Error('ONNX Runtime no devolvio la salida ' + outputName + '.');
    }
    const output = Array.from(
      outputTensor.data as unknown as ArrayLike<number>,
      Number,
    );
    return { output, latencyMs };
  }

  private modelUrl(modelFile: string): string {
    return new URL('assets/models/' + modelFile, document.baseURI).href;
  }

  private requireSessions(): LoadedSessions {
    if (!this.sessions) {
      throw new Error('Las sesiones ONNX todavia no estan disponibles.');
    }
    return this.sessions;
  }

  // 5. Comprobaciones finales de nombres y cantidad de entradas/salidas
  private validateSession(
    session: ort.InferenceSession,
    descriptor: ModelDescriptor,
    label: string,
  ): void {
    if (session.inputNames.length !== 1 || session.outputNames.length < 1) {
      throw new Error(
        'El modelo de ' + label + ' no tiene el contrato de una entrada y una salida.',
      );
    }
    if (
      descriptor.inputName &&
      !session.inputNames.includes(descriptor.inputName)
    ) {
      throw new Error(
        'El input ' + descriptor.inputName + ' no existe en el modelo de ' + label + '.',
      );
    }
    if (
      descriptor.outputName &&
      !session.outputNames.includes(descriptor.outputName)
    ) {
      throw new Error(
        'El output ' + descriptor.outputName + ' no existe en el modelo de ' + label + '.',
      );
    }
  }
}
