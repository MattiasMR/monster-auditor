import { InferenceService } from './inference.service';

describe('assets reales de inferencia', () => {
  it('ejecuta ambos ONNX en WASM cuando ready=true', async () => {
    const metadataUrl = new URL(
      'assets/models/metadata.json',
      document.baseURI,
    );
    const response = await fetch(metadataUrl);
    expect(response.ok).toBeTrue();
    const metadata = (await response.json()) as {
      ready?: boolean;
      input?: { shape?: number[] };
      flavor?: { classes?: string[] };
    };

    // En un clon limpio el placeholder es un estado valido y explicito. Tras
    // exportar/sincronizar, esta misma prueba toma la rama de inferencia real.
    if (metadata.ready !== true) {
      expect(metadata.ready).toBeFalse();
      return;
    }

    expect(metadata.input?.shape).toEqual([1, 224, 224, 3]);
    const input = new Float32Array(1 * 224 * 224 * 3);
    const service = new InferenceService();
    await service.initialize();
    const [presence, flavor] = await Promise.all([
      service.predictPresence(input),
      service.predictFlavor(input),
    ]);

    expect(Object.values(presence.probabilities).every(Number.isFinite)).toBeTrue();
    expect(Object.keys(presence.probabilities).length).toBe(2);
    expect(Object.values(flavor.probabilities).every(Number.isFinite)).toBeTrue();
    expect(Object.keys(flavor.probabilities)).toEqual(
      metadata.flavor?.classes ?? [],
    );
  });
});
