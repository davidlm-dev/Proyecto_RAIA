"""Prueba y demostración del pipeline completo de reconocimiento de matrículas AR.

Permite probar:
  - Escenas sintéticas realistas (por defecto, sin necesidad de dataset externo).
  - Una foto concreta:  python demo_plate_ar_pipeline.py --image ruta/foto.jpg
  - Cámara en directo:  python demo_plate_ar_pipeline.py --webcam
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw, ImageFont

PROJECT_DIR = Path(__file__).resolve().parent.parent
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from backend.plate_zone_detector import (
    LicensePlateRecognizer,
    PlateDetection,
    draw_ar_overlay,
)

OUTPUT_DIR = PROJECT_DIR / "outputs"


def _load_plate_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = [
        "C:/Windows/Fonts/arialbd.ttf",
        "C:/Windows/Fonts/calibrib.ttf",
        "C:/Windows/Fonts/segoeuib.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    ]
    for path in candidates:
        if Path(path).is_file():
            return ImageFont.truetype(path, size=size)
    return ImageFont.load_default()


def generate_synthetic_scene(
    plate_text: str = "4827KLM",
    angle_x: float = 0.08,
    angle_y: float = -0.05,
    seed: int = 7,
) -> np.ndarray:
    """Genera una escena sintética de coche con matrícula española europea en perspectiva."""
    rng = np.random.default_rng(seed)
    scene_w, scene_h = 960, 540

    # Fondo tipo calle + carrocería trasera de vehículo
    scene = np.full((scene_h, scene_w, 3), (75, 80, 88), dtype=np.uint8)
    # Asfalto y horizonte
    scene[:160, :] = (160, 145, 130)
    # Silueta de coche (parachoques oscuro metalizado)
    cv2.rectangle(scene, (170, 120), (790, 440), (48, 52, 62), -1)
    cv2.rectangle(scene, (200, 290), (760, 425), (35, 38, 46), -1)
    # Pilotos traseros rojos para simular distracciones de color
    cv2.rectangle(scene, (190, 165), (295, 225), (30, 30, 185), -1)
    cv2.rectangle(scene, (665, 165), (770, 225), (30, 30, 185), -1)
    # Ruido suave de sensor de cámara
    noise = rng.normal(0, 4.0, scene.shape)
    scene = np.clip(scene.astype(np.float32) + noise, 0, 255).astype(np.uint8)

    # Creamos la matrícula española frontal (520x110 -> 416x88 px)
    pw, ph = 416, 88
    plate_pil = Image.new("RGB", (pw, ph), (242, 244, 246))
    draw = ImageDraw.Draw(plate_pil)
    # Marco exterior oscuro fino
    draw.rectangle((0, 0, pw - 1, ph - 1), outline=(35, 35, 35), width=3)
    # Banda azul europea izquierda
    blue_w = 38
    draw.rectangle((2, 2, blue_w, ph - 3), fill=(18, 66, 168))
    small_font = _load_plate_font(22)
    draw.text((12, ph - 32), "E", fill=(245, 245, 245), font=small_font)

    # Caracteres en negro con separación realista entre números y letras
    font = _load_plate_font(62)
    x_cursor = blue_w + 18
    for idx, ch in enumerate(plate_text):
        draw.text((x_cursor, 10), ch, fill=(22, 22, 24), font=font)
        x_cursor += 46 if idx != 3 else 64

    plate_bgr = cv2.cvtColor(np.asarray(plate_pil), cv2.COLOR_RGB2BGR)

    # Proyectamos la matrícula con perspectiva leve en el centro del parachoques
    src = np.array([[0, 0], [pw - 1, 0], [pw - 1, ph - 1], [0, ph - 1]], dtype=np.float32)
    cx, cy = 480.0, 340.0
    half_w, half_h = 155.0, 34.0
    dst = np.array(
        [
            [cx - half_w, cy - half_h + angle_y * 80],
            [cx + half_w, cy - half_h - angle_y * 80],
            [cx + half_w * (1.0 - angle_x), cy + half_h - angle_y * 40],
            [cx - half_w * (1.0 + angle_x), cy + half_h + angle_y * 40],
        ],
        dtype=np.float32,
    )
    matrix = cv2.getPerspectiveTransform(src, dst)
    warped = cv2.warpPerspective(plate_bgr, matrix, (scene_w, scene_h))
    mask = cv2.warpPerspective(np.full((ph, pw), 255, dtype=np.uint8), matrix, (scene_w, scene_h))

    # Mezcla en la escena con ligera variación de iluminación
    mask_3 = (mask > 0)[:, :, None]
    composite = np.where(mask_3, warped, scene)
    composite = cv2.GaussianBlur(composite, (3, 3), 0.4)
    return composite


def save_pipeline_figure(
    image_bgr: np.ndarray,
    detections: list[PlateDetection],
    output_path: Path,
    title: str = "Pipeline AR: Detección de zona -> Rectificación -> Segmentación -> HOG+SVM",
) -> None:
    """Guarda una figura paso a paso de la detección y lectura."""
    overlay_bgr = draw_ar_overlay(image_bgr, detections)
    overlay_rgb = cv2.cvtColor(overlay_bgr, cv2.COLOR_BGR2RGB)

    if not detections:
        fig, ax = plt.subplots(figsize=(10, 6))
        ax.imshow(overlay_rgb)
        ax.set_title("No se detectó ninguna matrícula válida")
        ax.axis("off")
        fig.tight_layout()
        fig.savefig(output_path, dpi=150)
        plt.close(fig)
        return

    det = detections[0]
    rect_vis = det.rectified_plate.copy()
    for ch in det.characters:
        x1, y1, x2, y2 = ch.box
        cv2.rectangle(rect_vis, (x1, y1), (x2, y2), (0, 230, 118), 2)

    fig = plt.figure(figsize=(14, 8))
    grid = fig.add_gridspec(3, 2, height_ratios=(1.3, 0.75, 0.65))

    ax_scene = fig.add_subplot(grid[0, 0])
    ax_scene.imshow(overlay_rgb)
    ax_scene.set_title(f"1. Escena + Overlay AR ({det.detector_source})")
    ax_scene.axis("off")

    ax_rect = fig.add_subplot(grid[0, 1])
    ax_rect.imshow(cv2.cvtColor(rect_vis, cv2.COLOR_BGR2RGB))
    ax_rect.set_title("2. Zona rectificada + cajas de caracteres")
    ax_rect.axis("off")

    ax_bin = fig.add_subplot(grid[1, 0])
    ax_bin.imshow(det.binary_mask, cmap="gray")
    ax_bin.set_title("3. Máscara adaptativa (sin banda azul)")
    ax_bin.axis("off")

    ax_info = fig.add_subplot(grid[1, 1])
    ax_info.axis("off")
    ax_info.text(0.02, 0.72, f"Lectura final: {det.text}", fontsize=16, weight="bold", color="darkgreen")
    ax_info.text(0.02, 0.45, f"Lectura cruda SVM: {det.raw_text}", fontsize=11)
    ax_info.text(
        0.02,
        0.20,
        f"Caracteres segmentados: {len(det.characters)} | Confianza media: {det.confidence:.1%}",
        fontsize=11,
    )

    if det.characters:
        char_grid = grid[2, :].subgridspec(1, len(det.characters))
        for idx, ch in enumerate(det.characters):
            ax_c = fig.add_subplot(char_grid[0, idx])
            ax_c.imshow(ch.crop, cmap="gray")
            ax_c.set_title(f"{ch.label} ({ch.confidence:.0%})", fontsize=10)
            ax_c.axis("off")

    fig.suptitle(title, fontsize=14)
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def run_webcam_demo(recognizer: LicensePlateRecognizer) -> None:
    """Ejecuta el detector y lector en tiempo real usando la cámara web."""
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise RuntimeError("No se pudo abrir la cámara web (índice 0).")

    print("Cámara iniciada. Pulsa 'q' para salir.")
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            detections = recognizer.detect_and_read(frame)
            vis = draw_ar_overlay(frame, detections)
            cv2.imshow("Proyecto RAIA - Reconocimiento de Matriculas AR", vis)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()


def main() -> None:
    parser = argparse.ArgumentParser(description="Demo de detección de zonas y OCR de matrículas.")
    parser.add_argument("--image", type=Path, default=None, help="Ruta a una foto para analizar.")
    parser.add_argument("--webcam", action="store_true", help="Ejecutar en tiempo real con webcam.")
    parser.add_argument("--classic", action="store_true", help="Usar detector clásico en vez de YOLOv8n ONNX.")
    args = parser.parse_args()

    recognizer = LicensePlateRecognizer(use_yolo=not args.classic)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    if args.webcam:
        run_webcam_demo(recognizer)
        return

    if args.image is not None:
        image_bgr = cv2.imread(str(args.image))
        if image_bgr is None:
            raise FileNotFoundError(f"No se pudo leer la imagen: {args.image}")
        detections = recognizer.detect_and_read(image_bgr)
        out_path = OUTPUT_DIR / "ar_pipeline_custom.png"
        save_pipeline_figure(image_bgr, detections, out_path)
        print(f"Detecciones encontradas: {len(detections)}")
        for det in detections:
            print(f"  -> {det.text} (raw={det.raw_text}, conf={det.confidence:.1%}, src={det.detector_source})")
        print(f"Visualización guardada en: {out_path}")
        return

    # Modo por defecto: batería de escenas sintéticas con matrículas españolas
    test_plates = ["4827KLM", "1290BCD", "7534GHR"]
    print("Probando pipeline completo (detección de zona + segmentación + HOG/SVM):")
    for idx, expected in enumerate(test_plates):
        scene = generate_synthetic_scene(
            plate_text=expected,
            angle_x=0.06 * (idx - 1),
            angle_y=-0.04 + 0.03 * idx,
            seed=10 + idx,
        )
        detections = recognizer.detect_and_read(scene)
        predicted = detections[0].text if detections else "<NINGUNA>"
        raw_pred = detections[0].raw_text if detections else "-"
        conf = detections[0].confidence if detections else 0.0
        src = detections[0].detector_source if detections else "-"
        status = "OK" if predicted == expected else "REVISAR"
        print(
            f"  [{status}] Esperada: {expected} | Detectada: {predicted} "
            f"(raw={raw_pred}, conf={conf:.1%}, src={src})"
        )
        if idx == 0:
            out_path = OUTPUT_DIR / "ar_pipeline_demo.png"
            save_pipeline_figure(scene, detections, out_path)
            print(f"  Gráfica paso a paso guardada en: {out_path}")


if __name__ == "__main__":
    main()
