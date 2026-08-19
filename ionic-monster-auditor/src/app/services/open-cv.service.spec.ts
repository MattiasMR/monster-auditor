import { OpenCvApi, OpenCvService } from './open-cv.service';

describe('OpenCvService', () => {
  it('libera todos los cv.Mat aunque termine correctamente', async () => {
    const deleted: string[] = [];
    let serial = 0;
    class FakeMat {
      readonly name = 'mat-' + (serial += 1);
      readonly data = new Uint8Array(224 * 224 * 3);

      delete(): void {
        deleted.push(this.name);
      }
    }
    class FakeSize {
      constructor(
        readonly width: number,
        readonly height: number,
      ) {}
    }
    const fakeCv: OpenCvApi = {
      Mat: FakeMat,
      Size: FakeSize,
      COLOR_RGBA2RGB: 1,
      INTER_AREA: 2,
      imread: () => new FakeMat(),
      cvtColor: () => undefined,
      resize: () => undefined,
    };
    const service = new OpenCvService();
    (
      service as unknown as { cvPromise: Promise<OpenCvApi> }
    ).cvPromise = Promise.resolve(fakeCv);
    const canvas = document.createElement('canvas');
    canvas.width = 10;
    canvas.height = 10;

    const input = await service.prepareInput(canvas);

    expect(input.length).toBe(224 * 224 * 3);
    expect(deleted.length).toBe(3);
  });
});
