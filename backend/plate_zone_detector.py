"""Detección de zonas de matrícula, segmentación de caracteres y OCR end-to-end.

Adapta el modelo HOG + SVM lineal del proyecto para funcionar sobre imágenes
completas (cámara / AR) sin depender de las cajas anotadas del dataset:
  1. Localización de zonas candidatas de matrícula (banda azul europea +
     gradientes verticales/morfología).
  2. Rectificación de perspectiva a un plano frontal normalizado.
  3. Segmentación de caracteres mediante umbralización adaptativa, componentes
     conectados y alineación geométrica.
  4. Clasificación de cada carácter con el modelo HOG + SVM entrenado.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import sys
from pathlib import Path
from typing import Iterable

import cv2
import joblib
import numpy as np
from PIL import Image

PROJECT_DIR = Path(__file__).resolve().parent.parent
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from entrenamiento.license_plate_ocr import MODEL_PATH, hog_features

RECTIFIED_WIDTH = 260
RECTIFIED_HEIGHT = 64
YOLO_MODEL_PATH = PROJECT_DIR / "artifacts" / "license_plate_yolo.onnx"
YOLO_INPUT_SIZE = 640

# Confusiones típicas dígito <-> letra en matrículas españolas (formato NNNNLLL)
_LETTER_TO_DIGIT = {"O": "0", "D": "0", "I": "1", "L": "1", "Z": "2", "A": "4", "S": "5", "G": "6", "B": "8"}
_DIGIT_TO_LETTER = {"0": "D", "1": "L", "2": "Z", "4": "H", "5": "S", "6": "G", "8": "B"}
_VALID_SPANISH_CONSONANTS = set("BCDFGHJKLMNPRSTVWXYZ")


@dataclass
class CharacterDetection:
    """Carácter segmentado y clasificado dentro de una matrícula rectificada."""

    box: tuple[int, int, int, int]  # (x1, y1, x2, y2) en coordenadas rectificadas
    label: str
    confidence: float
    crop: np.ndarray  # Imagen en escala de grises del recorte


@dataclass
class PlateDetection:
    """Resultado completo de detección y lectura de una matrícula."""

    bbox: tuple[int, int, int, int]  # (x1, y1, x2, y2) en la imagen original
    quad: np.ndarray  # Array (4, 2) float32 ordenado: TL, TR, BR, BL
    rectified_plate: np.ndarray  # Imagen BGR rectificada (RECTIFIED_HEIGHT x RECTIFIED_WIDTH)
    binary_mask: np.ndarray  # Máscara binaria usada para segmentación
    characters: list[CharacterDetection] = field(default_factory=list)
    raw_text: str = ""
    text: str = ""
    confidence: float = 0.0
    detector_source: str = "morphology"


def order_quad_points(points: np.ndarray) -> np.ndarray:
    """Ordena 4 puntos como [top-left, top-right, bottom-right, bottom-left].

    Agrupa primero los 2 puntos izquierdos y los 2 derechos por coordenada X,
    para no intercambiar esquinas en matrículas muy inclinadas (±40°).
    """
    pts = np.asarray(points, dtype=np.float32).reshape(4, 2)
    by_x = pts[np.argsort(pts[:, 0])]
    left = by_x[:2]
    right = by_x[2:]
    tl, bl = left[np.argsort(left[:, 1])]
    tr, br = right[np.argsort(right[:, 1])]
    return np.array([tl, tr, br, bl], dtype=np.float32)


def warp_plate_quad(
    image_bgr: np.ndarray,
    quad: np.ndarray,
    width: int = RECTIFIED_WIDTH,
    height: int = RECTIFIED_HEIGHT,
) -> np.ndarray:
    """Rectifica la perspectiva de un cuadrilátero de matrícula a tamaño fijo."""
    src = order_quad_points(quad)
    dst = np.array(
        [[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]],
        dtype=np.float32,
    )
    matrix = cv2.getPerspectiveTransform(src, dst)
    return cv2.warpPerspective(
        image_bgr,
        matrix,
        (width, height),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )


def _quad_to_bbox(quad: np.ndarray, img_w: int, img_h: int) -> tuple[int, int, int, int]:
    x1 = int(np.clip(np.floor(quad[:, 0].min()), 0, img_w - 1))
    y1 = int(np.clip(np.floor(quad[:, 1].min()), 0, img_h - 1))
    x2 = int(np.clip(np.ceil(quad[:, 0].max()), 1, img_w))
    y2 = int(np.clip(np.ceil(quad[:, 1].max()), 1, img_h))
    return (x1, y1, x2, y2)


def _bbox_overlap(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> tuple[float, float]:
    """Devuelve (IoU, ratio de contención respecto a la caja menor)."""
    ix1 = max(a[0], b[0])
    iy1 = max(a[1], b[1])
    ix2 = min(a[2], b[2])
    iy2 = min(a[3], b[3])
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    if inter == 0:
        return 0.0, 0.0
    area_a = max(1, (a[2] - a[0]) * (a[3] - a[1]))
    area_b = max(1, (b[2] - b[0]) * (b[3] - b[1]))
    iou = inter / float(area_a + area_b - inter)
    containment = inter / float(min(area_a, area_b))
    return iou, containment


def detect_blue_strip_candidates(image_bgr: np.ndarray) -> list[tuple[np.ndarray, str]]:
    """Localiza matrículas europeas partiendo de la banda azul izquierda."""
    img_h, img_w = image_bgr.shape[:2]
    hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)
    blue_mask = cv2.inRange(hsv, np.array([95, 70, 45]), np.array([135, 255, 255]))

    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    blue_mask = cv2.morphologyEx(blue_mask, cv2.MORPH_CLOSE, kernel, iterations=2)
    blue_mask = cv2.morphologyEx(blue_mask, cv2.MORPH_OPEN, kernel, iterations=1)

    contours, _ = cv2.findContours(blue_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    candidates: list[tuple[np.ndarray, str]] = []
    min_strip_h = max(12, int(img_h * 0.025))

    for contour in contours:
        area = cv2.contourArea(contour)
        if area < 60:
            continue
        bx, by, bw, bh = cv2.boundingRect(contour)
        if bh < min_strip_h or bw < 4:
            continue
        strip_ratio = bh / float(bw)
        if not (1.1 <= strip_ratio <= 5.5):
            continue

        # Una matrícula española estándar mide 520 x 110 mm (banda azul ~45 mm).
        # Proyectamos una región de búsqueda a la derecha de la banda azul.
        est_plate_w = int(max(bh * 4.5, bw * 10.5))
        roi_x1 = max(0, bx - int(bw * 0.25))
        roi_y1 = max(0, by - int(bh * 0.25))
        roi_x2 = min(img_w, bx + int(est_plate_w * 1.15))
        roi_y2 = min(img_h, by + int(bh * 1.25))
        if roi_x2 - roi_x1 < bh * 2.0:
            continue

        roi_bgr = image_bgr[roi_y1:roi_y2, roi_x1:roi_x2]
        roi_hsv = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2HSV)
        # Buscamos la zona blanca/clara de la placa + banda azul combinadas
        bright_mask = cv2.inRange(roi_hsv, np.array([0, 0, 120]), np.array([179, 90, 255]))
        roi_blue = cv2.inRange(roi_hsv, np.array([95, 70, 45]), np.array([135, 255, 255]))
        plate_mask = cv2.bitwise_or(bright_mask, roi_blue)
        close_k = cv2.getStructuringElement(cv2.MORPH_RECT, (9, 5))
        plate_mask = cv2.morphologyEx(plate_mask, cv2.MORPH_CLOSE, close_k, iterations=2)

        sub_contours, _ = cv2.findContours(
            plate_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        refined = False
        for sub in sorted(sub_contours, key=cv2.contourArea, reverse=True)[:3]:
            if cv2.contourArea(sub) < bh * bh * 1.5:
                continue
            rect = cv2.minAreaRect(sub)
            (_, _), (rw, rh), _ = rect
            if rw < 1 or rh < 1:
                continue
            long_side, short_side = max(rw, rh), min(rw, rh)
            aspect = long_side / short_side
            if 2.2 <= aspect <= 6.5:
                box = cv2.boxPoints(rect)
                box[:, 0] += roi_x1
                box[:, 1] += roi_y1
                candidates.append((order_quad_points(box), "blue_strip"))
                refined = True
                break

        if not refined:
            # Respaldo directo basado en la geometría de la banda azul
            px1 = float(bx)
            py1 = float(by)
            px2 = float(min(img_w - 1, bx + est_plate_w))
            py2 = float(min(img_h - 1, by + bh))
            quad = np.array([[px1, py1], [px2, py1], [px2, py2], [px1, py2]], dtype=np.float32)
            candidates.append((quad, "blue_strip_fallback"))

    return candidates


def detect_bright_plate_candidates(image_bgr: np.ndarray) -> list[tuple[np.ndarray, str]]:
    """Localiza placas blancas/claras neutras o blanco-azuladas nocturnas con rectificación inclinada."""
    img_h, img_w = image_bgr.shape[:2]
    b = image_bgr[:, :, 0]
    g = image_bgr[:, :, 1]
    r = image_bgr[:, :, 2]
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)

    max_c = np.maximum(np.maximum(r, g), b)
    min_c = np.minimum(np.minimum(r, g), b)
    chroma = max_c - min_c

    is_neutral_bright = (gray >= 100) & (chroma <= 88)
    is_cool_white_night = (gray >= 125) & (b >= g) & (g >= r) & (r >= 75)
    bright_mask = np.where(is_neutral_bright | is_cool_white_night, 255, 0).astype(np.uint8)

    contours, _ = cv2.findContours(bright_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    min_area = max(120, int(img_w * img_h * 0.00025))
    max_area = int(img_w * img_h * 0.22)

    plate_like: list[tuple[float, np.ndarray]] = []
    for contour in contours:
        area = cv2.contourArea(contour)
        if not (min_area <= area <= max_area):
            continue

        pts = contour.reshape(-1, 2).astype(np.float32)
        min_x, max_x = float(pts[:, 0].min()), float(pts[:, 0].max())
        min_y, max_y = float(pts[:, 1].min()), float(pts[:, 1].max())
        bw, bh = max_x - min_x + 1.0, max_y - min_y + 1.0
        if bw < 30 or bh < 10:
            continue

        # Paralelogramo con bordes verticales y pendiente central (evita cizalladura en perspectiva)
        mean_x, mean_y = float(pts[:, 0].mean()), float(pts[:, 1].mean())
        dx = pts[:, 0] - mean_x
        denom = float(np.dot(dx, dx))
        slope = float(np.clip(np.dot(dx, pts[:, 1] - mean_y) / denom, -0.85, 0.85)) if denom > 1.0 else 0.0

        y_left = mean_y + slope * (min_x - mean_x)
        y_right = mean_y + slope * (max_x - mean_x)
        true_len = float(np.hypot(bw, y_right - y_left))
        # cv2.contourArea ya incluye el interior de los caracteres oscuros (RETR_EXTERNAL)
        est_h = float(np.clip((area / bw) * 1.05, 10.0, bh * 1.15))
        true_aspect = true_len / max(1.0, est_h)
        if not (1.85 <= true_aspect <= 6.8):
            continue

        pad_x = max(3.0, bw * 0.08)
        half_h = est_h * 0.65
        lx = float(np.clip(min_x - pad_x, 0, img_w - 1))
        rx = float(np.clip(max_x + pad_x, 0, img_w - 1))
        ly = mean_y + slope * (lx - mean_x)
        ry = mean_y + slope * (rx - mean_x)

        quad = np.array(
            [
                [lx, np.clip(ly - half_h, 0, img_h - 1)],
                [rx, np.clip(ry - half_h, 0, img_h - 1)],
                [rx, np.clip(ry + half_h, 0, img_h - 1)],
                [lx, np.clip(ly + half_h, 0, img_h - 1)],
            ],
            dtype=np.float32,
        )
        plate_like.append((area, quad))

    plate_like.sort(key=lambda item: item[0], reverse=True)
    return [(quad, "bright_plate") for _, quad in plate_like[:25]]


def detect_morphology_candidates(image_bgr: np.ndarray) -> list[tuple[np.ndarray, str]]:
    """Localiza zonas de matrícula por bordes verticales + morfología adaptativa.

    Usa CLAHE + umbralización local adaptativa para detectar matrículas tanto
    cercanas como lejanas o en sombra profunda (donde el azul europeo se apaga).
    """
    img_h, img_w = image_bgr.shape[:2]
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(gray)

    candidates: list[tuple[np.ndarray, str]] = []
    min_area = max(280, int(img_w * img_h * 0.00020))
    max_area = int(img_w * img_h * 0.35)

    # Dos escalas morfológicas: pequeña (matrículas lejanas) y media (cercanas)
    scales = [
        (13, 5, max(11, int(img_w * 0.014))),
        (17, 5, max(17, int(img_w * 0.024))),
    ]

    for k_w, k_h, close_w in scales:
        rect_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (k_w, k_h))
        blackhat = cv2.morphologyEx(enhanced, cv2.MORPH_BLACKHAT, rect_kernel)

        grad_x = cv2.Sobel(blackhat, ddepth=cv2.CV_32F, dx=1, dy=0, ksize=3)
        grad_x = np.absolute(grad_x)
        max_val = float(grad_x.max())
        if max_val <= 0:
            continue
        grad_x = (255.0 * (grad_x / max_val)).astype(np.uint8)
        grad_x = cv2.GaussianBlur(grad_x, (3, 3), 0)

        close_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (close_w, 3))
        closed = cv2.morphologyEx(grad_x, cv2.MORPH_CLOSE, close_kernel)

        # Umbral adaptativo local para que matrículas en sombra no queden anuladas por zonas muy iluminadas
        thresh = cv2.adaptiveThreshold(
            closed, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY, 41, -18
        )
        thresh = cv2.morphologyEx(
            thresh, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
        )

        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for contour in sorted(contours, key=cv2.contourArea, reverse=True)[:40]:
            area = cv2.contourArea(contour)
            if not (min_area <= area <= max_area):
                continue

            rect = cv2.minAreaRect(contour)
            (cx, cy), (rw, rh), angle = rect
            if rw < 1 or rh < 1:
                continue

            long_side, short_side = max(rw, rh), min(rw, rh)
            aspect = long_side / short_side
            if not (2.0 <= aspect <= 7.0):
                continue

            if area / max(1.0, rw * rh) < 0.42:
                continue

            # Expandimos siempre respetando eje largo (ancho matrícula) vs eje corto (alto)
            if rw >= rh:
                expanded_rect = ((cx, cy), (rw * 1.18, rh * 1.55), angle)
            else:
                expanded_rect = ((cx, cy), (rw * 1.55, rh * 1.18), angle)

            box = cv2.boxPoints(expanded_rect)
            box[:, 0] = np.clip(box[:, 0], 0, img_w - 1)
            box[:, 1] = np.clip(box[:, 1], 0, img_h - 1)
            candidates.append((order_quad_points(box), "morphology"))

    return candidates


def _strip_left_blue_band(plate_bgr: np.ndarray) -> tuple[np.ndarray, int]:
    """Detecta y recorta la banda azul europea izquierda (sin confundirla con blanco azulado nocturno)."""
    h, w = plate_bgr.shape[:2]
    b = plate_bgr[:, :, 0].astype(np.float32)
    g = plate_bgr[:, :, 1].astype(np.float32)
    r = plate_bgr[:, :, 2].astype(np.float32)
    luma = 0.299 * r + 0.587 * g + 0.114 * b

    blue_mask = (b > 75) & (b > r * 1.65) & (b > g * 1.20) & (r < 85) & (luma < 140)
    inspect_w = max(8, int(w * 0.25))
    col_blue_ratio = blue_mask[:, :inspect_w].mean(axis=0)
    blue_cols = np.flatnonzero(col_blue_ratio > 0.28)
    if len(blue_cols) >= 3 and blue_cols[0] < int(w * 0.14):
        cut_x = min(int(blue_cols[-1]) + 3, int(w * 0.26))
        return plate_bgr[:, cut_x:], cut_x
    return plate_bgr, 0


def _split_wide_component(
    binary_crop: np.ndarray,
    x: int,
    y: int,
    w: int,
    h: int,
    median_w: float,
) -> list[tuple[int, int, int, int]]:
    """Divide un bloque ancho (caracteres tocándose) por el valle de proyección."""
    if median_w <= 0 or w <= median_w * 1.32:
        return [(x, y, x + w, y + h)]

    projection = (binary_crop > 0).sum(axis=0)
    margin = max(2, int(w * 0.25))
    if w <= 2 * margin + 1:
        return [(x, y, x + w, y + h)]

    valley_rel = int(np.argmin(projection[margin : w - margin])) + margin
    left_box = (x, y, x + valley_rel, y + h)
    right_box = (x + valley_rel, y, x + w, y + h)
    return [left_box, right_box]


def _remove_nested_boxes(boxes: list[tuple[int, int, int, int]]) -> list[tuple[int, int, int, int]]:
    """Elimina cajas contenidas casi completamente dentro de otra caja."""
    kept: list[tuple[int, int, int, int]] = []
    for i, a in enumerate(boxes):
        area_a = max(1, (a[2] - a[0]) * (a[3] - a[1]))
        nested = False
        for j, b in enumerate(boxes):
            if i == j:
                continue
            ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
            ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
            inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
            area_b = max(1, (b[2] - b[0]) * (b[3] - b[1]))
            if inter / area_a > 0.75 and area_b > area_a:
                nested = True
                break
        if not nested:
            kept.append(a)
    return kept


def segment_plate_characters(
    rectified_bgr: np.ndarray,
) -> tuple[list[tuple[int, int, int, int]], np.ndarray]:
    """Segmenta las cajas (x1, y1, x2, y2) de los caracteres en una matrícula rectificada."""
    cropped_bgr, offset_x = _strip_left_blue_band(rectified_bgr)
    h, w = cropped_bgr.shape[:2]

    gray = cv2.cvtColor(cropped_bgr, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 4))
    enhanced = clahe.apply(gray)

    # Umbralización adaptativa local sin desenfoque extra para no unir caracteres próximos
    block_size = max(11, (h // 3) | 1)
    binary = cv2.adaptiveThreshold(
        enhanced,
        255,
        cv2.ADAPTIVE_THRESH_MEAN_C,
        cv2.THRESH_BINARY_INV,
        block_size,
        12,
    )

    # Limpiamos marco exterior muy fino (arriba/abajo y bordes laterales)
    border_y = max(2, int(h * 0.04))
    binary[:border_y, :] = 0
    binary[h - border_y :, :] = 0
    binary[:, :2] = 0
    binary[:, w - 2 :] = 0

    num_labels, _, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    raw_boxes: list[tuple[int, int, int, int]] = []

    for label_id in range(1, num_labels):
        cx = int(stats[label_id, cv2.CC_STAT_LEFT])
        cy = int(stats[label_id, cv2.CC_STAT_TOP])
        cw = int(stats[label_id, cv2.CC_STAT_WIDTH])
        ch = int(stats[label_id, cv2.CC_STAT_HEIGHT])
        area = int(stats[label_id, cv2.CC_STAT_AREA])

        if not (0.24 * h <= ch <= 0.92 * h):
            continue
        if not (0.02 * w <= cw <= 0.28 * w):
            continue
        aspect = cw / float(ch)
        if not (0.12 <= aspect <= 1.65):
            continue
        fill = area / float(max(1, cw * ch))
        if not (0.14 <= fill <= 0.92):
            continue
        raw_boxes.append((cx, cy, cx + cw, cy + ch))

    if not raw_boxes:
        full_mask = np.zeros(rectified_bgr.shape[:2], dtype=np.uint8)
        full_mask[:, offset_x:] = binary
        return [], full_mask

    raw_boxes = _remove_nested_boxes(raw_boxes)

    # Filtrado por consistencia de altura y línea base (tolera inclinación leve)
    heights = np.array([b[3] - b[1] for b in raw_boxes], dtype=np.float32)
    median_h = float(np.median(heights))
    height_ok = [
        box
        for box, ch in zip(raw_boxes, heights)
        if 0.58 * median_h <= ch <= 1.48 * median_h
    ]
    if not height_ok:
        height_ok = raw_boxes

    centers_x = np.array([(b[0] + b[2]) * 0.5 for b in height_ok], dtype=np.float32)
    centers_y = np.array([(b[1] + b[3]) * 0.5 for b in height_ok], dtype=np.float32)
    if len(height_ok) >= 2 and float(np.var(centers_x)) > 1e-3:
        slope, intercept = np.polyfit(centers_x, centers_y, 1)
        slope = float(np.clip(slope, -0.55, 0.55))
        intercept = float(np.mean(centers_y) - slope * np.mean(centers_x))
    else:
        slope, intercept = 0.0, float(np.median(centers_y))

    aligned_boxes = [
        box
        for box, cx, cy in zip(height_ok, centers_x, centers_y)
        if abs(cy - (slope * cx + intercept)) <= 0.22 * h
    ]

    if not aligned_boxes:
        aligned_boxes = height_ok

    # División de caracteres unidos si algún componente es demasiado ancho
    widths = [b[2] - b[0] for b in aligned_boxes]
    median_w = float(np.median(widths)) if widths else 0.0
    final_boxes: list[tuple[int, int, int, int]] = []
    for x1, y1, x2, y2 in aligned_boxes:
        cw, ch = x2 - x1, y2 - y1
        if cw > median_w * 1.35 and (cw / float(ch)) > 0.72:
            splits = _split_wide_component(binary[y1:y2, x1:x2], x1, y1, cw, ch, median_w)
            final_boxes.extend(splits)
        else:
            final_boxes.append((x1, y1, x2, y2))

    final_boxes.sort(key=lambda b: b[0])
    # Convertimos a coordenadas de la matrícula rectificada completa
    shifted_boxes = [(x1 + offset_x, y1, x2 + offset_x, y2) for x1, y1, x2, y2 in final_boxes]

    full_mask = np.zeros(rectified_bgr.shape[:2], dtype=np.uint8)
    full_mask[:, offset_x:] = binary
    return shifted_boxes, full_mask


def _estimate_character_slope_quad(
    quad: np.ndarray,
    boxes: list[tuple[int, int, int, int]],
    rect_w: int = RECTIFIED_WIDTH,
    rect_h: int = RECTIFIED_HEIGHT,
) -> np.ndarray | None:
    """Estima un quad desinclinado sobre la imagen original a partir de la recta de los caracteres.

    Solo se activa si hay >= 5 caracteres bien alineados (error residual bajo) y una
    inclinación apreciable (|slope| en [0.04, 0.35]), evitando falsas pendientes por ruido.
    """
    if len(boxes) < 5:
        return None

    cxs = np.array([(b[0] + b[2]) * 0.5 for b in boxes], dtype=np.float32)
    cys = np.array([(b[1] + b[3]) * 0.5 for b in boxes], dtype=np.float32)
    if float(np.var(cxs)) < 100.0:
        return None

    slope, intercept = np.polyfit(cxs, cys, 1)
    slope = float(slope)
    if not (0.04 <= abs(slope) <= 0.35):
        return None

    residuals = np.abs(cys - (slope * cxs + intercept))
    if float(np.mean(residuals)) > rect_h * 0.08:
        return None

    # Mapeamos las 4 esquinas corregidas (en espacio rectificado 260x64) de vuelta a la imagen original
    src_quad = order_quad_points(quad)
    dst_rect = np.array(
        [[0, 0], [rect_w - 1, 0], [rect_w - 1, rect_h - 1], [0, rect_h - 1]],
        dtype=np.float32,
    )
    inv_matrix = cv2.getPerspectiveTransform(dst_rect, src_quad)

    median_h = float(np.median([b[3] - b[1] for b in boxes]))
    half_h = max(median_h * 0.85, rect_h * 0.42)
    y_left = intercept
    y_right = slope * (rect_w - 1) + intercept

    refined_rect_pts = np.array(
        [
            [[0.0, y_left - half_h]],
            [[float(rect_w - 1), y_right - half_h]],
            [[float(rect_w - 1), y_right + half_h]],
            [[0.0, y_left + half_h]],
        ],
        dtype=np.float32,
    )
    mapped = cv2.perspectiveTransform(refined_rect_pts, inv_matrix).reshape(4, 2)
    return order_quad_points(mapped)


def format_spanish_plate(raw_text: str) -> str:
    """Normaliza una lectura de 7 caracteres al patrón español moderno NNNNLLL."""
    if len(raw_text) != 7:
        return raw_text

    chars = list(raw_text.upper())
    for i in range(4):
        if not chars[i].isdigit() and chars[i] in _LETTER_TO_DIGIT:
            chars[i] = _LETTER_TO_DIGIT[chars[i]]
    for i in range(4, 7):
        if chars[i] in _DIGIT_TO_LETTER:
            chars[i] = _DIGIT_TO_LETTER[chars[i]]
    return "".join(chars)


def is_valid_spanish_plate(text: str) -> bool:
    """Valida estrictamente el formato español moderno: 4 dígitos + 3 consonantes."""
    if len(text) != 7:
        return False
    return (
        all("0" <= c <= "9" for c in text[:4])
        and all(c in _VALID_SPANISH_CONSONANTS for c in text[4:])
    )


def _refine_yolo_box_to_quad(
    image_bgr: np.ndarray,
    box_xywh: tuple[int, int, int, int],
) -> np.ndarray:
    """Refina la caja axis-aligned de YOLO a un paralelogramo si la matrícula está inclinada."""
    img_h, img_w = image_bgr.shape[:2]
    x, y, bw, bh = box_xywh
    pad_x = max(4, int(bw * 0.08))
    pad_y = max(4, int(bh * 0.10))
    rx1 = max(0, x - pad_x)
    ry1 = max(0, y - pad_y)
    rx2 = min(img_w, x + bw + pad_x)
    ry2 = min(img_h, y + bh + pad_y)
    roi = image_bgr[ry1:ry2, rx1:rx2]

    fallback = np.array(
        [[x, y], [x + bw, y], [x + bw, y + bh], [x, y + bh]],
        dtype=np.float32,
    )
    if roi.size == 0 or (bw / float(max(1, bh))) > 2.2:
        # Matrícula casi horizontal: la caja de YOLO ya encaja muy bien
        return fallback

    # Para matrículas inclinadas o cortas (ej. 35°), ajustamos el paralelogramo blanco/claro dentro de la caja YOLO
    b_ch, g_ch, r_ch = roi[:, :, 0], roi[:, :, 1], roi[:, :, 2]
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    chroma = np.maximum(np.maximum(r_ch, g_ch), b_ch) - np.minimum(np.minimum(r_ch, g_ch), b_ch)
    mask = np.where(
        ((gray >= 95) & (chroma <= 90)) | ((gray >= 120) & (b_ch >= g_ch) & (g_ch >= r_ch) & (r_ch >= 70)),
        255,
        0,
    ).astype(np.uint8)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return fallback

    best_cnt = max(contours, key=cv2.contourArea)
    area = cv2.contourArea(best_cnt)
    if area < bw * bh * 0.15:
        return fallback

    pts = best_cnt.reshape(-1, 2).astype(np.float32)
    min_x, max_x = float(pts[:, 0].min()), float(pts[:, 0].max())
    cbw = max(1.0, max_x - min_x + 1.0)
    mean_x, mean_y = float(pts[:, 0].mean()), float(pts[:, 1].mean())
    # Evitamos saltar al parachoques blanco en el borde superior/inferior de la caja YOLO
    if abs(mean_y - roi.shape[0] * 0.5) > roi.shape[0] * 0.25:
        return fallback
    dx = pts[:, 0] - mean_x
    denom = float(np.dot(dx, dx))
    slope = float(np.clip(np.dot(dx, pts[:, 1] - mean_y) / denom, -0.85, 0.85)) if denom > 1.0 else 0.0
    if abs(slope) < 0.08:
        return fallback

    est_h = float(np.clip((area / cbw) * 1.08, 10.0, bh * 0.95))
    half_h = est_h * 0.62
    lx = max(0.0, min_x - max(2.0, cbw * 0.06))
    rx = min(float(roi.shape[1] - 1), max_x + max(2.0, cbw * 0.06))
    ly = mean_y + slope * (lx - mean_x)
    ry = mean_y + slope * (rx - mean_x)

    quad = np.array(
        [
            [rx1 + lx, np.clip(ry1 + ly - half_h, 0, img_h - 1)],
            [rx1 + rx, np.clip(ry1 + ry - half_h, 0, img_h - 1)],
            [rx1 + rx, np.clip(ry1 + ry + half_h, 0, img_h - 1)],
            [rx1 + lx, np.clip(ry1 + ly + half_h, 0, img_h - 1)],
        ],
        dtype=np.float32,
    )
    return quad


class YoloPlateDetector:
    """Detector de zonas de matrícula basado en YOLOv8n ONNX usando OpenCV DNN."""

    def __init__(
        self,
        onnx_path: Path = YOLO_MODEL_PATH,
        conf_threshold: float = 0.25,
        nms_threshold: float = 0.45,
    ) -> None:
        if not onnx_path.is_file():
            raise FileNotFoundError(f"No se encontró el modelo YOLO ONNX en {onnx_path}")
        self.net = cv2.dnn.readNetFromONNX(str(onnx_path))
        self.conf_threshold = conf_threshold
        self.nms_threshold = nms_threshold

    def detect_candidates(self, image_bgr: np.ndarray) -> list[tuple[np.ndarray, str]]:
        """Devuelve una lista de cuadriláteros (4, 2) de matrículas detectadas por YOLO."""
        h, w = image_bgr.shape[:2]
        scale = min(YOLO_INPUT_SIZE / w, YOLO_INPUT_SIZE / h)
        nw, nh = int(round(w * scale)), int(round(h * scale))
        pad_x, pad_y = (YOLO_INPUT_SIZE - nw) // 2, (YOLO_INPUT_SIZE - nh) // 2

        canvas = np.full((YOLO_INPUT_SIZE, YOLO_INPUT_SIZE, 3), 114, dtype=np.uint8)
        canvas[pad_y : pad_y + nh, pad_x : pad_x + nw] = cv2.resize(
            image_bgr, (nw, nh), interpolation=cv2.INTER_LINEAR
        )

        blob = cv2.dnn.blobFromImage(
            canvas, 1.0 / 255.0, (YOLO_INPUT_SIZE, YOLO_INPUT_SIZE), swapRB=True, crop=False
        )
        self.net.setInput(blob)
        out = self.net.forward()

        preds = out[0].T if out.shape[1] < out.shape[2] else out[0]
        confs = preds[:, 4] if preds.shape[1] == 5 else preds[:, 4:].max(axis=1)
        valid_indices = np.flatnonzero(confs >= self.conf_threshold)
        if len(valid_indices) == 0:
            return []

        boxes: list[list[int]] = []
        scores: list[float] = []
        for idx in valid_indices:
            cx, cy, bw, bh = preds[idx, :4]
            x1 = max(0, int(round((cx - bw * 0.5 - pad_x) / scale)))
            y1 = max(0, int(round((cy - bh * 0.5 - pad_y) / scale)))
            box_w = min(w - x1, max(1, int(round(bw / scale))))
            box_h = min(h - y1, max(1, int(round(bh / scale))))
            boxes.append([x1, y1, box_w, box_h])
            scores.append(float(confs[idx]))

        keep = cv2.dnn.NMSBoxes(boxes, scores, self.conf_threshold, self.nms_threshold)
        if len(keep) == 0:
            return []

        candidates: list[tuple[np.ndarray, str]] = []
        for i in keep.flatten():
            bx, by, bw, bh = boxes[int(i)]
            # Pequeño margen exterior para no cortar caracteres en los bordes de la caja YOLO
            mx = max(2, int(bw * 0.04))
            my = max(2, int(bh * 0.06))
            rx = max(0, bx - mx)
            ry = max(0, by - my)
            rw = min(w - rx, bw + 2 * mx)
            rh = min(h - ry, bh + 2 * my)
            quad = _refine_yolo_box_to_quad(image_bgr, (rx, ry, rw, rh))
            candidates.append((quad, "yolo"))
        return candidates


class LicensePlateRecognizer:
    """Pipeline híbrido: detección de zona (YOLOv8n ONNX o clásica) -> segmentación -> HOG+SVM."""

    def __init__(
        self,
        model_path: Path = MODEL_PATH,
        yolo_path: Path = YOLO_MODEL_PATH,
        use_yolo: bool = True,
    ) -> None:
        if not model_path.is_file():
            raise FileNotFoundError(
                f"No se encontró el modelo SVM en {model_path}. "
                "Ejecuta primero license_plate_ocr.py."
            )
        bundle = joblib.load(model_path)
        self.model = bundle["model"]
        self.classes = [str(c) for c in self.model.classes_]
        self.yolo_detector: YoloPlateDetector | None = None
        if use_yolo and yolo_path.is_file():
            self.yolo_detector = YoloPlateDetector(yolo_path)

    def classify_character_crop(self, crop_bgr_or_gray: np.ndarray) -> tuple[str, float]:
        """Clasifica un recorte de carácter y devuelve (etiqueta, confianza 0..1)."""
        if crop_bgr_or_gray.ndim == 3:
            rgb = cv2.cvtColor(crop_bgr_or_gray, cv2.COLOR_BGR2RGB)
            pil_img = Image.fromarray(rgb)
        else:
            pil_img = Image.fromarray(crop_bgr_or_gray)

        features = hog_features(pil_img).reshape(1, -1)
        scores = self.model.decision_function(features).ravel()
        best_idx = int(np.argmax(scores))
        sorted_scores = np.sort(scores)
        margin = float(sorted_scores[-1] - sorted_scores[-2]) if len(sorted_scores) >= 2 else 0.0
        # Transformamos el margen SVM en una confianza intuitiva [0, 1]
        confidence = float(1.0 / (1.0 + np.exp(-margin * 1.5)))
        return self.classes[best_idx], confidence

    def read_rectified_plate(
        self,
        rectified_bgr: np.ndarray,
        apply_spanish_format: bool = True,
    ) -> tuple[list[CharacterDetection], str, str, float, np.ndarray]:
        """Segmenta y lee todos los caracteres de una matrícula ya rectificada."""
        boxes, binary_mask = segment_plate_characters(rectified_bgr)
        h, w = rectified_bgr.shape[:2]
        char_detections: list[CharacterDetection] = []

        for x1, y1, x2, y2 in boxes:
            pad_x = 1
            pad_y = max(1, int((y2 - y1) * 0.04))
            px1 = max(0, x1 - pad_x)
            py1 = max(0, y1 - pad_y)
            px2 = min(w, x2 + pad_x)
            py2 = min(h, y2 + pad_y)
            crop = rectified_bgr[py1:py2, px1:px2]
            if crop.size == 0:
                continue
            label, conf = self.classify_character_crop(crop)
            gray_crop = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
            char_detections.append(
                CharacterDetection(
                    box=(x1, y1, x2, y2),
                    label=label,
                    confidence=conf,
                    crop=gray_crop,
                )
            )

        raw_text = "".join(c.label for c in char_detections)
        final_text = format_spanish_plate(raw_text) if apply_spanish_format else raw_text
        avg_conf = (
            float(np.mean([c.confidence for c in char_detections]))
            if char_detections
            else 0.0
        )
        return char_detections, raw_text, final_text, avg_conf, binary_mask

    def _extract_best_plate_from_quad(
        self,
        image_bgr: np.ndarray,
        quad: np.ndarray,
        min_chars: int,
        max_chars: int,
        apply_spanish_format: bool,
        strict_spanish_only: bool,
        min_confidence: float,
    ) -> tuple[np.ndarray, np.ndarray, list[CharacterDetection], str, str, float, np.ndarray] | None:
        rectified = warp_plate_quad(image_bgr, quad)
        chars, raw_text, final_text, avg_conf, binary_mask = self.read_rectified_plate(
            rectified, apply_spanish_format=(apply_spanish_format or strict_spanish_only)
        )

        def _validate(
            c_list: list[CharacterDetection], r_txt: str, f_txt: str, conf: float
        ) -> tuple[list[CharacterDetection], str, str, float] | None:
            if strict_spanish_only:
                if not (7 <= len(c_list) <= 10):
                    return None
                best_w = None
                for start in range(len(c_list) - 6):
                    sub = c_list[start : start + 7]
                    sub_raw = "".join(c.label for c in sub)
                    sub_fmt = format_spanish_plate(sub_raw)
                    if not is_valid_spanish_plate(sub_fmt):
                        continue
                    sub_conf = float(np.mean([c.confidence for c in sub]))
                    if best_w is None or sub_conf > best_w[3]:
                        best_w = (sub, sub_raw, sub_fmt, sub_conf)
                if best_w is None or best_w[3] < min_confidence:
                    return None
                return best_w
            if not (min_chars <= len(c_list) <= max_chars) or conf < min_confidence:
                return None
            return (c_list, r_txt, f_txt, conf)

        orig_valid = _validate(chars, raw_text, final_text, avg_conf)
        best_result = (
            (quad, rectified, orig_valid[0], orig_valid[1], orig_valid[2], orig_valid[3], binary_mask)
            if orig_valid is not None
            else None
        )

        # Desinclinación universal sobre la imagen original si los caracteres presentan pendiente
        deskewed_quad = _estimate_character_slope_quad(quad, [c.box for c in chars])
        if deskewed_quad is not None:
            deskewed_rect = warp_plate_quad(image_bgr, deskewed_quad)
            d_chars, d_raw, d_fmt, d_conf, d_mask = self.read_rectified_plate(
                deskewed_rect, apply_spanish_format=(apply_spanish_format or strict_spanish_only)
            )
            d_valid = _validate(d_chars, d_raw, d_fmt, d_conf)
            if d_valid is not None and (best_result is None or d_valid[3] > best_result[5]):
                best_result = (
                    deskewed_quad,
                    deskewed_rect,
                    d_valid[0],
                    d_valid[1],
                    d_valid[2],
                    d_valid[3],
                    d_mask,
                )

        return best_result

    def detect_and_read(
        self,
        image_bgr: np.ndarray,
        min_chars: int = 4,
        max_chars: int = 9,
        apply_spanish_format: bool = True,
        strict_spanish_only: bool = True,
        min_confidence: float = 0.72,
    ) -> list[PlateDetection]:
        """Detecta todas las zonas de matrícula en una imagen y lee su texto."""
        img_h, img_w = image_bgr.shape[:2]
        raw_candidates: list[tuple[np.ndarray, str]] = []
        if self.yolo_detector is not None:
            raw_candidates.extend(self.yolo_detector.detect_candidates(image_bgr))
        else:
            raw_candidates.extend(detect_blue_strip_candidates(image_bgr))
            raw_candidates.extend(detect_bright_plate_candidates(image_bgr))
            raw_candidates.extend(detect_morphology_candidates(image_bgr))

        scored_detections: list[tuple[float, PlateDetection]] = []
        for quad, source in raw_candidates:
            extracted = self._extract_best_plate_from_quad(
                image_bgr,
                quad,
                min_chars,
                max_chars,
                apply_spanish_format,
                strict_spanish_only,
                min_confidence,
            )
            if extracted is None:
                continue
            final_quad, rectified, chars, raw_text, final_text, avg_conf, binary_mask = extracted

            # Puntuación compuesta: favorece 7 caracteres (matrícula española) + alta confianza
            length_bonus = 1.0 if len(chars) == 7 else 0.85 if 5 <= len(chars) <= 8 else 0.65
            source_bonus = 1.05 if source == "blue_strip" else 1.0
            score = avg_conf * length_bonus * source_bonus

            detection = PlateDetection(
                bbox=_quad_to_bbox(final_quad, img_w, img_h),
                quad=final_quad,
                rectified_plate=rectified,
                binary_mask=binary_mask,
                characters=chars,
                raw_text=raw_text,
                text=final_text,
                confidence=avg_conf,
                detector_source=source,
            )
            scored_detections.append((score, detection))

        # Supresión de no-máximos (NMS) por IoU y contención (evita sub-cajas)
        scored_detections.sort(key=lambda item: item[0], reverse=True)
        accepted: list[PlateDetection] = []
        for _, candidate in scored_detections:
            overlaps = False
            for prev in accepted:
                iou, containment = _bbox_overlap(candidate.bbox, prev.bbox)
                if iou >= 0.30 or containment >= 0.60:
                    overlaps = True
                    break
            if not overlaps:
                accepted.append(candidate)
        return accepted


def draw_ar_overlay(
    image_bgr: np.ndarray,
    detections: Iterable[PlateDetection],
) -> np.ndarray:
    """Dibuja un overlay estilo AR (contorno 3D/polígono + etiqueta flotante) sobre la imagen."""
    canvas = image_bgr.copy()
    for det in detections:
        pts = det.quad.astype(np.int32).reshape((-1, 1, 2))
        cv2.polylines(canvas, [pts], isClosed=True, color=(0, 230, 118), thickness=3)

        x1, y1, x2, _ = det.bbox
        label = f"{det.text} ({det.confidence:.0%})"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.85, 2)
        tag_y1 = max(0, y1 - th - 16)
        tag_y2 = max(th + 12, y1 - 4)
        cv2.rectangle(canvas, (x1, tag_y1), (x1 + tw + 16, tag_y2), (18, 28, 38), -1)
        cv2.rectangle(canvas, (x1, tag_y1), (x1 + tw + 16, tag_y2), (0, 230, 118), 2)
        cv2.putText(
            canvas,
            label,
            (x1 + 8, tag_y2 - 8),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.85,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
    return canvas
