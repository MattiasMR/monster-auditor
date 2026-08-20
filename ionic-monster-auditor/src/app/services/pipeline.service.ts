import { inject, Injectable } from '@angular/core';

import { InferenceService } from './inference.service';
import { OpenCvService } from './open-cv.service';

// 1. Resultado terminal que consume la interfaz
export interface PipelineResult {
  state: 'no_monster' | 'monster';
  terminalClass: string;
  monsterProbability: number;
  flavorProbability: number | null;
  flavorExecuted: boolean;
  presenceLatencyMs: number;
  flavorLatencyMs: number | null;
  totalLatencyMs: number;
}

export class InferenceBusyError extends Error {
  constructor() {
    super('Ya hay una inferencia en curso; este frame se descarto.');
    this.name = 'InferenceBusyError';
  }
}

@Injectable({ providedIn: 'root' })
export class PipelineService {
  // 2. Dependencias y control de backpressure
  private readonly openCv = inject(OpenCvService);
  private readonly inference = inject(InferenceService);
  private running = false;

  get busy(): boolean {
    return this.running;
  }

  // 3. Cascada: preprocesar -> presencia -> sabor solo si supera el umbral
  async analyze(canvas: HTMLCanvasElement): Promise<PipelineResult> {
    if (this.running) {
      throw new InferenceBusyError();
    }
    this.running = true;
    const started = performance.now();
    try {
      const input = await this.openCv.prepareInput(canvas, 224);
      const presence = await this.inference.predictPresence(input);
      const metadata = this.inference.metadata;
      const monsterProbability =
        presence.probabilities[metadata.presence.positiveClass];
      if (!Number.isFinite(monsterProbability)) {
        throw new Error('El modelo A no devolvio P(monster).');
      }

      if (monsterProbability < metadata.presence.threshold) {
        return {
          state: 'no_monster',
          terminalClass: 'no_monster',
          monsterProbability,
          flavorProbability: null,
          flavorExecuted: false,
          presenceLatencyMs: presence.latencyMs,
          flavorLatencyMs: null,
          totalLatencyMs: performance.now() - started,
        };
      }

      const flavor = await this.inference.predictFlavor(input);
      const [terminalClass, flavorProbability] = Object.entries(
        flavor.probabilities,
      ).reduce((best, current) => (current[1] > best[1] ? current : best));
      return {
        state: 'monster',
        terminalClass,
        monsterProbability,
        flavorProbability,
        flavorExecuted: true,
        presenceLatencyMs: presence.latencyMs,
        flavorLatencyMs: flavor.latencyMs,
        totalLatencyMs: performance.now() - started,
      };
    } finally {
      this.running = false;
    }
  }
}
