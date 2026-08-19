"""Consume el pipeline desde una imagen, un video o la camara, con OpenCV.

Uso:
    python predict.py --image foto.jpg
    python predict.py --image foto.jpg --roi 100,50,300,400
    python predict.py --camera 0
    python predict.py --video clip.mp4 --no-gui --max-frames 50

EL DETALLE QUE MAS SE EQUIVOCA: OpenCV lee en BGR y los modelos esperan RGB.
Olvidar cvtColor no lanza ningun error; solo predice mal.
"""

import argparse
import json
import time

import cv2

from pipeline import Pipeline


def recortar(frame, roi):
    """roi = (x, y, ancho, alto). Sin roi, la ROI es el frame completo."""
    if roi is None:
        return frame
    x, y, ancho, alto = roi
    alto_frame, ancho_frame = frame.shape[:2]
    if x < 0 or y < 0 or ancho <= 0 or alto <= 0:
        raise ValueError("La ROI debe tener coordenadas y tamano positivos.")
    if x + ancho > ancho_frame or y + alto > alto_frame:
        raise ValueError(f"La ROI se sale del frame ({ancho_frame}x{alto_frame}).")
    return frame[y:y + alto, x:x + ancho]


def analizar(pipeline, frame_bgr, roi):
    """Recorta, convierte BGR->RGB, predice y mide la latencia."""
    recorte_bgr = recortar(frame_bgr, roi)
    recorte_rgb = cv2.cvtColor(recorte_bgr, cv2.COLOR_BGR2RGB)   # <-- imprescindible
    inicio = time.perf_counter()
    resultado = pipeline.predecir(recorte_rgb)
    resultado["latencia_ms"] = round((time.perf_counter() - inicio) * 1000, 1)
    resultado["roi"] = roi
    return resultado


def dibujar(frame, resultado, roi):
    """Anota una COPIA del frame. La anotacion nunca entra al modelo."""
    copia = frame.copy()
    if roi is not None:
        x, y, ancho, alto = roi
        cv2.rectangle(copia, (x, y), (x + ancho, y + alto), (0, 255, 0), 2)
    if resultado["es_monster"]:
        texto = f"{resultado['sabor']} p={resultado['p_sabor']:.2f} (monster {resultado['p_monster']:.2f})"
        color = (0, 200, 0)
    else:
        texto = f"no_monster (p={resultado['p_monster']:.2f} < {resultado['umbral']:.2f})"
        color = (0, 0, 255)
    cv2.putText(copia, texto, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
    return copia


def main():
    p = argparse.ArgumentParser()
    fuente = p.add_mutually_exclusive_group(required=True)
    fuente.add_argument("--image")
    fuente.add_argument("--video")
    fuente.add_argument("--camera", type=int)
    p.add_argument("--roi", help="x,y,ancho,alto")
    p.add_argument("--output", help="guarda la imagen anotada")
    p.add_argument("--no-gui", action="store_true", help="para servidores sin pantalla")
    p.add_argument("--max-frames", type=int, default=0)
    args = p.parse_args()

    roi = tuple(int(v) for v in args.roi.split(",")) if args.roi else None
    if roi is not None and len(roi) != 4:
        raise SystemExit("--roi necesita cuatro numeros: x,y,ancho,alto")

    pipeline = Pipeline.cargar()

    # ---------- una imagen ----------
    if args.image:
        frame = cv2.imread(args.image)
        if frame is None:
            raise SystemExit(f"No se pudo leer {args.image}")
        resultado = analizar(pipeline, frame, roi)
        print(json.dumps(resultado, indent=2, ensure_ascii=False))
        if args.output:
            cv2.imwrite(args.output, dibujar(frame, resultado, roi))
            print(f"Anotada guardada en {args.output}")
        return

    # ---------- video o camara ----------
    captura = cv2.VideoCapture(args.video if args.video else args.camera)
    if not captura.isOpened():
        raise SystemExit("No se pudo abrir la fuente de video.")
    if args.camera is not None and args.no_gui and args.max_frames <= 0:
        raise SystemExit("Con --camera --no-gui hay que poner --max-frames.")

    n = 0
    try:
        while True:
            ok, frame = captura.read()
            if not ok:
                break
            resultado = analizar(pipeline, frame, roi)
            print(json.dumps(resultado, ensure_ascii=False))
            n += 1
            if not args.no_gui:
                cv2.imshow("monster", dibujar(frame, resultado, roi))
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
            if args.max_frames and n >= args.max_frames:
                break
    finally:
        # Liberar SIEMPRE: si no, la camara queda tomada por el proceso.
        captura.release()
        cv2.destroyAllWindows()

    print(f"\nFrames procesados: {n}")
    print(f"Llamadas al Modelo B: {pipeline.llamadas_a_b}  (de {n} frames)")


if __name__ == "__main__":
    main()
