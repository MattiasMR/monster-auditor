import { TestBed } from '@angular/core/testing';

import { ModelMetadata } from '../core/model-contract';
import { InferenceService } from './inference.service';
import { OpenCvService } from './open-cv.service';
import { InferenceBusyError, PipelineService } from './pipeline.service';

// Doble de prueba deliberadamente pequeño. No representa metadata.json ni
// limita la app a tres sabores: solo basta para probar el enrutamiento y el
// argmax del PipelineService sin cargar OpenCV ni los ONNX reales.
const testMetadata: ModelMetadata = {
  schemaVersion: 1,
  ready: true,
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
    threshold: 0.6,
    outputKind: 'logits',
  },
  flavor: {
    modelFile: 'flavor.onnx',
    classes: ['mango_loco', 'original', 'ultra_white'],
    outputKind: 'logits',
  },
};

describe('PipelineService', () => {
  let service: PipelineService;
  let openCv: jasmine.SpyObj<OpenCvService>;
  let inference: jasmine.SpyObj<InferenceService>;
  let canvas: HTMLCanvasElement;

  beforeEach(() => {
    openCv = jasmine.createSpyObj<OpenCvService>('OpenCvService', [
      'prepareInput',
    ]);
    inference = jasmine.createSpyObj<InferenceService>(
      'InferenceService',
      ['predictPresence', 'predictFlavor'],
      { metadata: testMetadata },
    );
    TestBed.configureTestingModule({
      providers: [
        PipelineService,
        { provide: OpenCvService, useValue: openCv },
        { provide: InferenceService, useValue: inference },
      ],
    });
    service = TestBed.inject(PipelineService);
    canvas = document.createElement('canvas');
    openCv.prepareInput.and.resolveTo(new Float32Array(224 * 224 * 3));
  });

  it('no ejecuta el modelo B cuando A queda bajo el umbral', async () => {
    inference.predictPresence.and.resolveTo({
      probabilities: { no_monster: 0.8, monster: 0.2 },
      latencyMs: 4,
    });

    const result = await service.analyze(canvas);

    expect(result.terminalClass).toBe('no_monster');
    expect(result.flavorExecuted).toBeFalse();
    expect(inference.predictFlavor).not.toHaveBeenCalled();
  });

  it('ejecuta B una vez cuando A acepta Monster', async () => {
    inference.predictPresence.and.resolveTo({
      probabilities: { no_monster: 0.1, monster: 0.9 },
      latencyMs: 4,
    });
    inference.predictFlavor.and.resolveTo({
      probabilities: {
        mango_loco: 0.1,
        original: 0.7,
        ultra_white: 0.2,
      },
      latencyMs: 8,
    });

    const result = await service.analyze(canvas);

    expect(result.terminalClass).toBe('original');
    expect(result.flavorExecuted).toBeTrue();
    expect(inference.predictFlavor).toHaveBeenCalledTimes(1);
  });

  it('descarta un frame nuevo mientras existe una inferencia', async () => {
    let finishPresence: ((value: {
      probabilities: Record<string, number>;
      latencyMs: number;
    }) => void) | undefined;
    inference.predictPresence.and.returnValue(
      new Promise((resolve) => {
        finishPresence = resolve;
      }),
    );

    const first = service.analyze(canvas);
    await expectAsync(service.analyze(canvas)).toBeRejectedWithError(
      InferenceBusyError,
    );
    finishPresence?.({
      probabilities: { no_monster: 0.8, monster: 0.2 },
      latencyMs: 4,
    });
    await first;
  });
});
