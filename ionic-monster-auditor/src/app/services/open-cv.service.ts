import { Injectable } from '@angular/core';

// 1. Superficie mínima de OpenCV.js que usa esta aplicación
interface OpenCvMat {
  readonly data: Uint8Array;
  delete(): void;
}

interface OpenCvSize {
  readonly width: number;
  readonly height: number;
}

export interface OpenCvApi {
  readonly Mat: new () => OpenCvMat;
  readonly Size: new (width: number, height: number) => OpenCvSize;
  readonly COLOR_RGBA2RGB: number;
  readonly INTER_AREA: number;
  imread(source: HTMLCanvasElement): OpenCvMat;
  cvtColor(
    source: OpenCvMat,
    destination: OpenCvMat,
    conversion: number,
  ): void;
  resize(
    source: OpenCvMat,
    destination: OpenCvMat,
    size: OpenCvSize,
    fx: number,
    fy: number,
    interpolation: number,
  ): void;
}

declare global {
  interface Window {
    cv?: unknown;
  }
}

const OPENCV_SCRIPT_ID = 'opencv-js-local';
const OPENCV_SCRIPT_PATH = 'assets/vendor/opencv/opencv.js';

@Injectable({ providedIn: 'root' })
export class OpenCvService {
  // 2. Carga única del runtime local
  private cvPromise?: Promise<OpenCvApi>;

  load(): Promise<OpenCvApi> {
    if (!this.cvPromise) {
      this.cvPromise = this.loadOnce().catch((error: unknown) => {
        this.cvPromise = undefined;
        throw error;
      });
    }
    return this.cvPromise;
  }

  // 3. Preprocesamiento: canvas RGBA -> RGB 224x224 -> float32 NHWC
  async prepareInput(
    canvas: HTMLCanvasElement,
    imageSize = 224,
  ): Promise<Float32Array> {
    if (canvas.width < 1 || canvas.height < 1) {
      throw new Error('El canvas no contiene una imagen para analizar.');
    }

    const cv = await this.load();
    let rgba: OpenCvMat | undefined;
    let rgb: OpenCvMat | undefined;
    let resized: OpenCvMat | undefined;
    try {
      rgba = cv.imread(canvas);
      rgb = new cv.Mat();
      resized = new cv.Mat();
      cv.cvtColor(rgba, rgb, cv.COLOR_RGBA2RGB);
      cv.resize(
        rgb,
        resized,
        new cv.Size(imageSize, imageSize),
        0,
        0,
        cv.INTER_AREA,
      );

      const expectedValues = imageSize * imageSize * 3;
      if (resized.data.length !== expectedValues) {
        throw new Error(
          'OpenCV genero ' +
            resized.data.length +
            ' valores; se esperaban ' +
            expectedValues +
            '.',
        );
      }
      const input = new Float32Array(expectedValues);
      for (let index = 0; index < expectedValues; index += 1) {
        input[index] = resized.data[index];
      }
      return input;
    } finally {
      resized?.delete();
      rgb?.delete();
      rgba?.delete();
    }
  }

  // 4. Inserción del script y resolución de la API WebAssembly
  private async loadOnce(): Promise<OpenCvApi> {
    if (!window.cv) {
      await this.appendLocalScript();
    }
    return this.resolveApi(window.cv);
  }

  private appendLocalScript(): Promise<void> {
    return new Promise((resolve, reject) => {
      const existing = document.getElementById(
        OPENCV_SCRIPT_ID,
      ) as HTMLScriptElement | null;
      if (existing?.dataset['loaded'] === 'true') {
        resolve();
        return;
      }

      const script = existing ?? document.createElement('script');
      script.id = OPENCV_SCRIPT_ID;
      script.async = true;
      script.src = new URL(OPENCV_SCRIPT_PATH, document.baseURI).href;
      script.addEventListener(
        'load',
        () => {
          script.dataset['loaded'] = 'true';
          resolve();
        },
        { once: true },
      );
      script.addEventListener(
        'error',
        () =>
          reject(
            new Error(
              'No se pudo cargar OpenCV.js desde el asset local. Ejecuta npm run sync:runtime.',
            ),
          ),
        { once: true },
      );
      if (!existing) {
        document.head.appendChild(script);
      }
    });
  }

  private async resolveApi(candidate: unknown): Promise<OpenCvApi> {
    const pending =
      typeof candidate === 'function'
        ? (candidate as () => unknown)()
        : candidate;
    const cv = await Promise.resolve(pending);
    if (
      typeof cv !== 'object' ||
      cv === null ||
      !('Mat' in cv) ||
      !('imread' in cv)
    ) {
      throw new Error('OpenCV.js cargo, pero su API no quedo disponible.');
    }
    return cv as OpenCvApi;
  }
}
