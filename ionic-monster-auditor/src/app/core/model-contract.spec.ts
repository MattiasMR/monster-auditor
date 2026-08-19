import {
  ModelAssetsUnavailableError,
  outputProbabilities,
  parseMetadata,
  sigmoid,
} from './model-contract';

describe('model-contract', () => {
  it('convierte un logit binario en probabilidad estable', () => {
    expect(sigmoid(0)).toBeCloseTo(0.5, 8);
    expect(sigmoid(20)).toBeGreaterThan(0.999);
    expect(sigmoid(-20)).toBeLessThan(0.001);
  });

  it('convierte logits multiclase conservando el orden de metadata', () => {
    const probabilities = outputProbabilities(
      [0, 2, 1],
      ['mango_loco', 'original', 'ultra_white'],
      'logits',
    );

    expect(probabilities['original']).toBeGreaterThan(
      probabilities['ultra_white'],
    );
    expect(
      Object.values(probabilities).reduce((sum, value) => sum + value, 0),
    ).toBeCloseTo(1, 8);
  });

  it('rechaza el placeholder antes de intentar descargar modelos', () => {
    expect(() =>
      parseMetadata({
        ready: false,
        message: 'Modelos pendientes',
      }),
    ).toThrowError(ModelAssetsUnavailableError, 'Modelos pendientes');
  });
});
