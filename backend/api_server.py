"""API REST ligera (FastAPI) para conectar Unity AR con la base de datos SQLite.

Expone:
- ``GET /api/health``: comprobación rápida de estado.
- ``GET /api/vehiculos/{matricula}``: devuelve estado de ITV, Seguro y Búsqueda
  y captura en JSON plano listo para ``JsonUtility`` en Unity.
- ``POST /api/detecciones``: registra la lectura en SQLite (visible al instante
  en el Monitor e Historial de Streamlit) y devuelve el estado del vehículo.

Ejecutar desde la raíz del proyecto:
    python -m uvicorn backend.api_server:app --host 127.0.0.1 --port 8000
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

PROJECT_DIR = Path(__file__).resolve().parent.parent
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from backend.database import VehicleDatabase, evaluate_vehicle_status, normalize_plate

app = FastAPI(title="RAIA Vehicle Database API", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

_db = VehicleDatabase()


class DetectionRequest(BaseModel):
    matricula: str
    confianza: float = 0.0
    detector: str = "yolo"
    origen: str = "Unity AR"
    marca_detectada: str = ""
    color_detectado: str = ""


def _build_unity_payload(
    plate: str,
    detected_brand: str | None = None,
    detected_color: str | None = None,
) -> dict[str, Any]:
    norm = normalize_plate(plate)
    vehicle = _db.get_vehicle(norm)
    status = evaluate_vehicle_status(
        vehicle,
        detected_brand=detected_brand or None,
        detected_color=detected_color or None,
    )

    if vehicle is None:
        return {
            "found": False,
            "matricula": norm,
            "marca": "",
            "modelo": "",
            "color": "",
            "itv_caducidad": "",
            "itv_estado": "No registrada",
            "itv_nivel": "DESCONOCIDO",
            "seguro_caducidad": "",
            "seguro_estado": "No registrado",
            "seguro_nivel": "DESCONOCIDO",
            "busqueda_captura": False,
            "motivo_alerta": "",
            "nivel_alerta": "DESCONOCIDO",
        }

    # Estado legible de ITV
    if status.itv_days_left is None:
        itv_estado, itv_nivel = "Sin datos", "DESCONOCIDO"
    elif status.itv_days_left < 0:
        itv_estado, itv_nivel = "Caducada", "CRITICA"
    elif status.itv_days_left <= 30:
        itv_estado, itv_nivel = f"Caduca ({status.itv_days_left}d)", "AVISO"
    else:
        itv_estado, itv_nivel = "En vigor", "OK"

    # Estado legible de Seguro
    if status.seguro_days_left is None:
        seg_estado, seg_nivel = "Sin datos", "DESCONOCIDO"
    elif status.seguro_days_left < 0:
        seg_estado, seg_nivel = "Caducado", "CRITICA"
    elif status.seguro_days_left <= 30:
        seg_estado, seg_nivel = f"Caduca ({status.seguro_days_left}d)", "AVISO"
    else:
        seg_estado, seg_nivel = "En vigor", "OK"

    return {
        "found": True,
        "matricula": norm,
        "marca": str(vehicle.get("marca") or ""),
        "modelo": str(vehicle.get("modelo") or ""),
        "color": str(vehicle.get("color") or ""),
        "itv_caducidad": str(vehicle.get("itv_caducidad") or ""),
        "itv_estado": itv_estado,
        "itv_nivel": itv_nivel,
        "seguro_caducidad": str(vehicle.get("seguro_caducidad") or ""),
        "seguro_estado": seg_estado,
        "seguro_nivel": seg_nivel,
        "busqueda_captura": bool(vehicle.get("busqueda_captura")),
        "motivo_alerta": str(vehicle.get("motivo_alerta") or ""),
        "nivel_alerta": status.level,
    }


@app.get("/api/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/api/vehiculos/{matricula}")
def get_vehicle_status(matricula: str) -> dict[str, Any]:
    return _build_unity_payload(matricula)


@app.post("/api/detecciones")
def register_detection(req: DetectionRequest) -> dict[str, Any]:
    norm = normalize_plate(req.matricula)
    if norm:
        _db.log_detection(
            plate=norm,
            confidence=req.confianza,
            detector=req.detector,
            origen=req.origen,
            marca_detectada=req.marca_detectada,
            color_detectado=req.color_detectado,
        )
    return _build_unity_payload(
        norm,
        detected_brand=req.marca_detectada or None,
        detected_color=req.color_detectado or None,
    )
