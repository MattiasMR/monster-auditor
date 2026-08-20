import {
  AfterViewInit,
  ChangeDetectorRef,
  Component,
  ElementRef,
  inject,
  OnDestroy,
  ViewChild,
} from '@angular/core';
import {
  IonBadge,
  IonButton,
  IonCard,
  IonCardContent,
  IonCardHeader,
  IonCardTitle,
  IonContent,
  IonHeader,
  IonSpinner,
  IonTitle,
  IonToolbar,
} from '@ionic/angular/standalone';

import { ModelAssetsUnavailableError } from '../core/model-contract';
import { InferenceService } from '../services/inference.service';
import { OpenCvService } from '../services/open-cv.service';
import {
  InferenceBusyError,
  PipelineResult,
  PipelineService,
} from '../services/pipeline.service';

type EngineState = 'loading' | 'ready' | 'models-missing' | 'error';

@Component({
  selector: 'app-home',
  templateUrl: 'home.page.html',
  styleUrls: ['home.page.scss'],
  imports: [
    IonBadge,
    IonButton,
    IonCard,
    IonCardContent,
    IonCardHeader,
    IonCardTitle,
    IonContent,
    IonHeader,
    IonSpinner,
    IonTitle,
    IonToolbar,
  ],
})
export class HomePage implements AfterViewInit, OnDestroy {
  // 1. Servicios y referencias a video/canvas
  private readonly openCv = inject(OpenCvService);
  private readonly inference = inject(InferenceService);
  readonly pipeline = inject(PipelineService);
  private readonly changeDetector = inject(ChangeDetectorRef);

  @ViewChild('video', { static: true })
  private videoRef!: ElementRef<HTMLVideoElement>;

  @ViewChild('canvas', { static: true })
  private canvasRef!: ElementRef<HTMLCanvasElement>;

  // 2. Estado que se presenta en el template
  engineState: EngineState = 'loading';
  statusMessage = 'Cargando OpenCV.js y metadata local...';
  errorMessage = '';
  sourceDescription = 'Sin imagen seleccionada';
  cameraActive = false;
  hasFrame = false;
  analyzing = false;
  result: PipelineResult | null = null;

  private stream?: MediaStream;
  private animationFrame?: number;
  private nextAnalysisAt = 0;

  // 3. Ciclo de vida de la página
  ngAfterViewInit(): void {
    void this.initializeRuntimes();
  }

  ngOnDestroy(): void {
    this.stopCamera();
  }

  // 4. Entrada desde una fotografía local
  async onFileSelected(event: Event): Promise<void> {
    const input = event.target as HTMLInputElement;
    const file = input.files?.[0];
    input.value = '';
    if (!file) {
      return;
    }
    if (!file.type.startsWith('image/')) {
      this.errorMessage = 'Selecciona un archivo de imagen valido.';
      return;
    }

    this.stopCamera();
    this.errorMessage = '';
    this.result = null;
    const objectUrl = URL.createObjectURL(file);
    try {
      const image = new Image();
      image.src = objectUrl;
      await image.decode();
      this.drawSource(image, image.naturalWidth, image.naturalHeight);
      this.hasFrame = true;
      this.sourceDescription = 'Imagen: ' + file.name;
      this.statusMessage = 'Imagen lista. Se analiza el frame completo.';
      if (this.engineState === 'ready') {
        await this.analyzeCurrentFrame();
      }
    } catch (error) {
      this.showError(error, 'No se pudo leer la imagen.');
    } finally {
      URL.revokeObjectURL(objectUrl);
    }
  }

  // 5. Inicio, loop y cierre de cámara
  async startCamera(): Promise<void> {
    this.errorMessage = '';
    if (!navigator.mediaDevices?.getUserMedia) {
      this.errorMessage =
        'Este navegador no ofrece getUserMedia. Usa HTTPS o localhost.';
      return;
    }

    this.stopCamera();
    try {
      this.stream = await navigator.mediaDevices.getUserMedia({
        audio: false,
        video: {
          facingMode: { ideal: 'environment' },
          width: { ideal: 1280 },
          height: { ideal: 720 },
        },
      });
      const video = this.videoRef.nativeElement;
      video.srcObject = this.stream;
      await video.play();
      this.cameraActive = true;
      this.sourceDescription = 'Camara: frame completo';
      this.statusMessage =
        this.engineState === 'ready'
          ? 'Camara activa. Analisis con backpressure, maximo 2 veces por segundo.'
          : 'Camara activa. Puedes verla, pero faltan modelos para inferir.';
      this.startCameraLoop();
    } catch (error) {
      this.showError(error, this.cameraErrorMessage(error));
      this.stopCamera();
    }
  }

  stopCamera(): void {
    this.cameraActive = false;
    if (this.animationFrame !== undefined) {
      cancelAnimationFrame(this.animationFrame);
      this.animationFrame = undefined;
    }
    this.stream?.getTracks().forEach((track) => track.stop());
    this.stream = undefined;
    if (this.videoRef) {
      this.videoRef.nativeElement.srcObject = null;
    }
  }

  // 6. Ejecución del pipeline y presentación del resultado
  async analyzeCurrentFrame(): Promise<void> {
    if (
      !this.hasFrame ||
      this.engineState !== 'ready' ||
      this.analyzing ||
      this.pipeline.busy
    ) {
      return;
    }
    this.analyzing = true;
    this.errorMessage = '';
    try {
      this.result = await this.pipeline.analyze(this.canvasRef.nativeElement);
      this.statusMessage = this.result.flavorExecuted
        ? 'Modelo A acepto Monster y se ejecuto el Modelo B.'
        : 'Modelo A rechazo Monster; el Modelo B no se ejecuto.';
    } catch (error) {
      if (!(error instanceof InferenceBusyError)) {
        this.showError(error, 'La inferencia fallo.');
      }
    } finally {
      this.analyzing = false;
      this.changeDetector.detectChanges();
    }
  }

  classLabel(className: string): string {
    const labels: Record<string, string> = {
      no_monster: 'No Monster',
      monster: 'Monster',
      mango_loco: 'Mango Loco',
      original: 'Original',
      ultra_white: 'Ultra White',
      ultra_peachy_keen: 'Ultra Peachy Keen',
      aussie_lemonade: 'Aussie Lemonade',
      zero_sugar: 'Monster Energy Zero Sugar',
      ultra_gold: 'Ultra Gold',
    };
    return labels[className] ?? className;
  }

  percent(value: number | null): string {
    return value === null ? 'No aplica' : (value * 100).toFixed(1) + ' %';
  }

  milliseconds(value: number | null): string {
    return value === null ? 'No ejecutado' : value.toFixed(1) + ' ms';
  }

  // 7. Inicialización de OpenCV y ONNX Runtime
  private async initializeRuntimes(): Promise<void> {
    try {
      await this.openCv.load();
      await this.inference.initialize();
      this.engineState = 'ready';
      this.statusMessage = 'OpenCV.js y los dos modelos ONNX estan listos.';
    } catch (error) {
      if (error instanceof ModelAssetsUnavailableError) {
        this.engineState = 'models-missing';
        this.statusMessage = error.message;
      } else {
        this.engineState = 'error';
        this.showError(error, 'No se pudo inicializar el runtime local.');
      }
    } finally {
      this.changeDetector.detectChanges();
    }
  }

  private startCameraLoop(): void {
    const tick = (timestamp: number) => {
      if (!this.cameraActive) {
        return;
      }
      const video = this.videoRef.nativeElement;
      if (video.readyState >= HTMLMediaElement.HAVE_CURRENT_DATA) {
        this.drawSource(video, video.videoWidth, video.videoHeight);
        this.hasFrame = true;
        if (
          this.engineState === 'ready' &&
          timestamp >= this.nextAnalysisAt &&
          !this.analyzing &&
          !this.pipeline.busy
        ) {
          this.nextAnalysisAt = timestamp + 500;
          void this.analyzeCurrentFrame();
        }
      }
      this.animationFrame = requestAnimationFrame(tick);
    };
    this.animationFrame = requestAnimationFrame(tick);
  }

  // 8. Dibujo normalizado de cualquier fuente visual en el canvas
  private drawSource(
    source: CanvasImageSource,
    sourceWidth: number,
    sourceHeight: number,
  ): void {
    if (sourceWidth < 1 || sourceHeight < 1) {
      throw new Error('La fuente no contiene dimensiones validas.');
    }
    const maximumWidth = 960;
    const scale = Math.min(1, maximumWidth / sourceWidth);
    const canvas = this.canvasRef.nativeElement;
    canvas.width = Math.max(1, Math.round(sourceWidth * scale));
    canvas.height = Math.max(1, Math.round(sourceHeight * scale));
    const context = canvas.getContext('2d', { alpha: false });
    if (!context) {
      throw new Error('El navegador no pudo crear el contexto 2D del canvas.');
    }
    context.drawImage(source, 0, 0, canvas.width, canvas.height);
  }

  // 9. Mensajes legibles para fallos del navegador o dispositivo
  private cameraErrorMessage(error: unknown): string {
    if (error instanceof DOMException && error.name === 'NotAllowedError') {
      return 'Permiso de camara denegado. Habilitalo en el navegador.';
    }
    if (error instanceof DOMException && error.name === 'NotFoundError') {
      return 'No se encontro una camara disponible.';
    }
    return 'No se pudo iniciar la camara.';
  }

  private showError(error: unknown, fallback: string): void {
    const detail = error instanceof Error ? error.message : '';
    this.errorMessage = detail ? fallback + ' ' + detail : fallback;
  }
}
