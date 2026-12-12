"""Recorte del vehículo con YOLOv8n COCO ONNX e identificación opcional de marca y color con Ollama."""

from __future__ import annotations

import base64
import json
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

PROJECT_DIR = Path(__file__).resolve().parent.parent
COCO_YOLO_PATH = PROJECT_DIR / "artifacts" / "yolov8n_coco.onnx"
_VEHICLE_CLASS_IDS = (2, 3, 5, 7)  # car, motorcycle, bus, truck


@dataclass
class VehicleBrandColor:
    """Resultado de identificación de marca y color del vehículo."""

    brand: str
    color: str
    crop_bgr: np.ndarray
    ok: bool = True
    error: str = ""


class VehicleIdentifier:
    """Localiza el vehículo propietario de una matrícula con YOLOv8n COCO y consulta Ollama."""

    def __init__(self, coco_onnx_path: Path = COCO_YOLO_PATH) -> None:
        self.net = (
            cv2.dnn.readNetFromONNX(str(coco_onnx_path))
            if coco_onnx_path.is_file()
            else None
        )

    def crop_vehicle_for_plate(
        self,
        image_bgr: np.ndarray,
        plate_bbox: tuple[int, int, int, int],
        max_side: int = 512,
    ) -> np.ndarray:
        """Recorta el vehículo que contiene `plate_bbox` (o usa recorte geométrico de respaldo)."""
        h, w = image_bgr.shape[:2]
        x1, y1, x2, y2 = plate_bbox
        plate_cx = (x1 + x2) * 0.5
        plate_cy = (y1 + y2) * 0.5

        best_box: tuple[int, int, int, int] | None = None
        if self.net is not None:
            scale = min(640 / w, 640 / h)
            nw, nh = int(round(w * scale)), int(round(h * scale))
            pad_x, pad_y = (640 - nw) // 2, (640 - nh) // 2
            canvas = np.full((640, 640, 3), 114, dtype=np.uint8)
            canvas[pad_y : pad_y + nh, pad_x : pad_x + nw] = cv2.resize(image_bgr, (nw, nh))
            blob = cv2.dnn.blobFromImage(canvas, 1.0 / 255.0, (640, 640), swapRB=True, crop=False)
            self.net.setInput(blob)
            out = self.net.forward()
            preds = out[0].T if out.shape[1] < out.shape[2] else out[0]

            best_area = 10**12
            for row in preds:
                cls_scores = [float(row[4 + cid]) for cid in _VEHICLE_CLASS_IDS]
                if max(cls_scores) < 0.28:
                    continue
                cx, cy, bw, bh = row[:4]
                vx1 = max(0, int(round((cx - bw * 0.5 - pad_x) / scale)))
                vy1 = max(0, int(round((cy - bh * 0.5 - pad_y) / scale)))
                vx2 = min(w, int(round((cx + bw * 0.5 - pad_x) / scale)))
                vy2 = min(h, int(round((cy + bh * 0.5 - pad_y) / scale)))
                if vx1 <= plate_cx <= vx2 and vy1 <= plate_cy <= vy2:
                    area = (vx2 - vx1) * (vy2 - vy1)
                    if area < best_area:
                        best_area = area
                        pad = int(min(vx2 - vx1, vy2 - vy1) * 0.04)
                        best_box = (
                            max(0, vx1 - pad),
                            max(0, vy1 - pad),
                            min(w, vx2 + pad),
                            min(h, vy2 + pad),
                        )

        if best_box is None:
            pw, ph = max(1, x2 - x1), max(1, y2 - y1)
            best_box = (
                max(0, int(x1 - pw * 2.2)),
                max(0, int(y1 - ph * 4.2)),
                min(w, int(x2 + pw * 2.2)),
                min(h, int(y2 + ph * 2.0)),
            )

        crop = image_bgr[best_box[1] : best_box[3], best_box[0] : best_box[2]]
        if crop.size == 0:
            crop = image_bgr
        ch, cw = crop.shape[:2]
        if max(ch, cw) > max_side:
            s = max_side / float(max(ch, cw))
            crop = cv2.resize(crop, (max(16, int(cw * s)), max(16, int(ch * s))), interpolation=cv2.INTER_AREA)
        return crop

    def identify_with_ollama(
        self,
        crop_bgr: np.ndarray,
        endpoint: str = "http://127.0.0.1:11434/api/generate",
        model: str = "qwen2.5vl:7b",
        timeout_seconds: int = 30,
    ) -> VehicleBrandColor:
        """Envía el recorte del coche a Ollama local y devuelve marca y color."""
        ok, buf = cv2.imencode(".jpg", crop_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
        if not ok:
            return VehicleBrandColor("—", "—", crop_bgr, ok=False, error="Error codificando JPEG")

        b64 = base64.b64encode(buf.tobytes()).decode("ascii")
        payload = json.dumps(
            {
                "model": model,
                "prompt": (
                    "Identifica SOLO la marca y el color principal del coche de esta imagen. "
                    "Responde en español con 1 o 2 palabras por campo (ej. marca: CUPRA, color: Negro)."
                ),
                "images": [b64],
                "format": {
                    "type": "object",
                    "properties": {
                        "marca": {"type": "string"},
                        "color": {"type": "string"},
                    },
                    "required": ["marca", "color"],
                },
                "stream": False,
            }
        ).encode("utf-8")

        req = urllib.request.Request(
            endpoint,
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout_seconds) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            parsed = json.loads(data.get("response", "{}"))
            return VehicleBrandColor(
                brand=str(parsed.get("marca", "—")).strip(),
                color=str(parsed.get("color", "—")).strip(),
                crop_bgr=crop_bgr,
                ok=True,
            )
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, OSError) as exc:
            return VehicleBrandColor("—", "—", crop_bgr, ok=False, error=str(exc))
