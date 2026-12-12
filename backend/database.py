"""Base de datos SQLite y motor de alertas para vehículos y detecciones AR.

Gestiona dos tablas en ``backend/data/raia_vehiculos.db``:
- ``vehiculos``: padrón de matrículas, ITV, seguro, búsqueda y captura,
  marca/color registrados, titular y etiqueta ambiental.
- ``detecciones``: historial de lecturas (Streamlit o Unity) con las alertas
  evaluadas en cada paso.
"""

from __future__ import annotations

import re
import sqlite3
import unicodedata
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any

BACKEND_DIR = Path(__file__).resolve().parent
DB_PATH = BACKEND_DIR / "data" / "raia_vehiculos.db"

ETIQUETAS_AMBIENTALES = ["0", "ECO", "C", "B", "Sin etiqueta"]


def normalize_plate(plate: str) -> str:
    """Normaliza una matrícula a mayúsculas alfanuméricas sin espacios."""
    return re.sub(r"[^A-Z0-9]", "", (plate or "").upper().strip())


def format_plate(plate: str) -> str:
    """Formatea una matrícula española de 7 caracteres como 'NNNN LLL'."""
    norm = normalize_plate(plate)
    return f"{norm[:4]} {norm[4:]}" if len(norm) == 7 else norm


def _strip_accents(text: str) -> str:
    nfkd = unicodedata.normalize("NFKD", text or "")
    return "".join(c for c in nfkd if not unicodedata.combining(c)).lower().strip()


@dataclass
class AlertItem:
    level: str  # "CRITICA" | "AVISO"
    code: str
    message: str


@dataclass
class VehicleStatus:
    found: bool
    level: str  # "OK" | "AVISO" | "CRITICA" | "DESCONOCIDO"
    badge: str
    alerts: list[AlertItem]
    itv_days_left: int | None = None
    seguro_days_left: int | None = None


def evaluate_vehicle_status(
    vehicle: dict[str, Any] | None,
    detected_brand: str | None = None,
    detected_color: str | None = None,
    today: date | None = None,
) -> VehicleStatus:
    """Evalúa el estado legal y de seguridad de un vehículo."""
    if vehicle is None:
        return VehicleStatus(
            found=False,
            level="DESCONOCIDO",
            badge="⚪ NO REGISTRADO",
            alerts=[AlertItem("AVISO", "NO_REGISTRADO", "Matrícula no registrada en la base de datos")],
        )

    ref_day = today or date.today()
    alerts: list[AlertItem] = []

    if bool(vehicle.get("busqueda_captura")):
        motivo = (vehicle.get("motivo_alerta") or "").strip()
        msg = f"Vehículo en BÚSQUEDA Y CAPTURA ({motivo})" if motivo else "Vehículo en BÚSQUEDA Y CAPTURA"
        alerts.append(AlertItem("CRITICA", "BUSQUEDA_CAPTURA", msg))

    itv_days: int | None = None
    if vehicle.get("itv_caducidad"):
        try:
            itv_date = date.fromisoformat(str(vehicle["itv_caducidad"])[:10])
            itv_days = (itv_date - ref_day).days
            if itv_days < 0:
                alerts.append(AlertItem("AVISO", "ITV_CADUCADA", f"ITV caducada hace {abs(itv_days)} días ({itv_date.isoformat()})"))
            elif itv_days <= 30:
                alerts.append(AlertItem("AVISO", "ITV_PROXIMA", f"ITV caduca en {itv_days} días ({itv_date.isoformat()})"))
        except ValueError:
            pass

    seg_days: int | None = None
    if vehicle.get("seguro_caducidad"):
        try:
            seg_date = date.fromisoformat(str(vehicle["seguro_caducidad"])[:10])
            seg_days = (seg_date - ref_day).days
            if seg_days < 0:
                alerts.append(AlertItem("CRITICA", "SEGURO_CADUCADO", f"Seguro caducado hace {abs(seg_days)} días ({seg_date.isoformat()})"))
            elif seg_days <= 30:
                alerts.append(AlertItem("AVISO", "SEGURO_PROXIMO", f"Seguro caduca en {seg_days} días ({seg_date.isoformat()})"))
        except ValueError:
            pass

    # Comprobación cruzada con Ollama (posible matrícula doblada)
    reg_brand = _strip_accents(str(vehicle.get("marca") or ""))
    det_brand = _strip_accents(detected_brand or "")
    if reg_brand and det_brand and det_brand not in ("desconocido", "no identificado", "unknown"):
        if reg_brand not in det_brand and det_brand not in reg_brand:
            alerts.append(
                AlertItem(
                    "CRITICA",
                    "MARCA_NO_COINCIDE",
                    f"Posible matrícula doblada: marca registrada '{vehicle.get('marca')}', detectada '{detected_brand}'",
                )
            )

    reg_color = _strip_accents(str(vehicle.get("color") or ""))
    det_color = _strip_accents(detected_color or "")
    if reg_color and det_color and det_color not in ("desconocido", "no identificado", "unknown"):
        if reg_color not in det_color and det_color not in reg_color:
            alerts.append(
                AlertItem(
                    "AVISO",
                    "COLOR_NO_COINCIDE",
                    f"Color no coincide: registrado '{vehicle.get('color')}', detectado '{detected_color}'",
                )
            )

    if any(a.level == "CRITICA" for a in alerts):
        return VehicleStatus(True, "CRITICA", "🔴 ALERTA CRÍTICA", alerts, itv_days, seg_days)
    if alerts:
        return VehicleStatus(True, "AVISO", "🟡 AVISO", alerts, itv_days, seg_days)
    return VehicleStatus(True, "OK", "🟢 EN REGLA", [], itv_days, seg_days)


class VehicleDatabase:
    """Acceso CRUD a la base de datos SQLite de vehículos y detecciones."""

    def __init__(self, db_path: Path = DB_PATH) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()
        self._seed_if_empty()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS vehiculos (
                    matricula TEXT PRIMARY KEY,
                    marca TEXT NOT NULL DEFAULT '',
                    modelo TEXT NOT NULL DEFAULT '',
                    color TEXT NOT NULL DEFAULT '',
                    titular TEXT NOT NULL DEFAULT '',
                    etiqueta_ambiental TEXT NOT NULL DEFAULT 'C',
                    itv_caducidad TEXT NOT NULL,
                    seguro_caducidad TEXT NOT NULL,
                    busqueda_captura INTEGER NOT NULL DEFAULT 0,
                    motivo_alerta TEXT NOT NULL DEFAULT '',
                    notas TEXT NOT NULL DEFAULT '',
                    actualizado_en TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS detecciones (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    matricula TEXT NOT NULL,
                    fecha_hora TEXT NOT NULL,
                    confianza REAL NOT NULL DEFAULT 0.0,
                    detector TEXT NOT NULL DEFAULT 'yolo',
                    origen TEXT NOT NULL DEFAULT 'Streamlit',
                    marca_detectada TEXT NOT NULL DEFAULT '',
                    color_detectado TEXT NOT NULL DEFAULT '',
                    nivel_alerta TEXT NOT NULL DEFAULT 'OK',
                    alertas_resumen TEXT NOT NULL DEFAULT ''
                )
                """
            )

    def _seed_if_empty(self) -> None:
        with self._connect() as conn:
            count = conn.execute("SELECT COUNT(*) FROM vehiculos").fetchone()[0]
            if count > 0:
                return

        hoy = date.today()
        now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        ejemplos = [
            {
                "matricula": "3459HXN",
                "marca": "Renault",
                "modelo": "Clio",
                "color": "Blanco",
                "titular": "Carlos Mendoza Ruiz",
                "etiqueta_ambiental": "C",
                "itv_caducidad": (hoy + timedelta(days=240)).isoformat(),
                "seguro_caducidad": (hoy + timedelta(days=185)).isoformat(),
                "busqueda_captura": False,
                "motivo_alerta": "",
                "notas": "Vehículo de prueba 1.jpeg — documentación al día.",
            },
            {
                "matricula": "3836LMR",
                "marca": "Cupra",
                "modelo": "Formentor",
                "color": "Gris",
                "titular": "Laura Serrano Gil",
                "etiqueta_ambiental": "ECO",
                "itv_caducidad": (hoy - timedelta(days=18)).isoformat(),
                "seguro_caducidad": (hoy + timedelta(days=120)).isoformat(),
                "busqueda_captura": False,
                "motivo_alerta": "",
                "notas": "ITV vencida recientemente.",
            },
            {
                "matricula": "3572NDG",
                "marca": "Peugeot",
                "modelo": "2008",
                "color": "Gris",
                "titular": "Javier Ortega Martín",
                "etiqueta_ambiental": "ECO",
                "itv_caducidad": (hoy + timedelta(days=15)).isoformat(),
                "seguro_caducidad": (hoy + timedelta(days=90)).isoformat(),
                "busqueda_captura": False,
                "motivo_alerta": "",
                "notas": "ITV próxima a caducar.",
            },
            {
                "matricula": "3435MNF",
                "marca": "Ferrari",
                "modelo": "296 GTB",
                "color": "Rojo",
                "titular": "Marcos Vidal Torres",
                "etiqueta_ambiental": "0",
                "itv_caducidad": (hoy + timedelta(days=410)).isoformat(),
                "seguro_caducidad": (hoy + timedelta(days=200)).isoformat(),
                "busqueda_captura": True,
                "motivo_alerta": "Denuncia por sustracción de vehículo",
                "notas": "Vehículo de prueba 5.jpeg — activar protocolo de aviso.",
            },
            {
                "matricula": "3879MKX",
                "marca": "Kia",
                "modelo": "EV9",
                "color": "Azul",
                "titular": "Elena Navarro Prieto",
                "etiqueta_ambiental": "0",
                "itv_caducidad": (hoy + timedelta(days=600)).isoformat(),
                "seguro_caducidad": (hoy - timedelta(days=5)).isoformat(),
                "busqueda_captura": False,
                "motivo_alerta": "",
                "notas": "Seguro recién vencido pendiente de renovación.",
            },
            {
                "matricula": "7273LYJ",
                "marca": "Opel",
                "modelo": "Mokka",
                "color": "Gris",
                "titular": "David Romero Castro",
                "etiqueta_ambiental": "C",
                "itv_caducidad": (hoy + timedelta(days=310)).isoformat(),
                "seguro_caducidad": (hoy + timedelta(days=145)).isoformat(),
                "busqueda_captura": False,
                "motivo_alerta": "",
                "notas": "Acceso autorizado residente.",
            },
        ]
        for v in ejemplos:
            self.upsert_vehicle(v)

        # Semilla inicial ligera de detecciones para que el dashboard tenga actividad
        with self._connect() as conn:
            det_count = conn.execute("SELECT COUNT(*) FROM detecciones").fetchone()[0]
            if det_count == 0:
                conn.executemany(
                    """
                    INSERT INTO detecciones
                    (matricula, fecha_hora, confianza, detector, origen, marca_detectada, color_detectado, nivel_alerta, alertas_resumen)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    [
                        ("3459HXN", now_str, 0.974, "yolo", "Demo inicial", "Renault", "Blanco", "OK", "Sin alertas"),
                        ("3435MNF", now_str, 0.963, "yolo", "Demo inicial", "Ferrari", "Rojo", "CRITICA", "Vehículo en BÚSQUEDA Y CAPTURA (Denuncia por sustracción de vehículo)"),
                        ("3879MKX", now_str, 0.997, "yolo", "Demo inicial", "Kia", "Azul", "CRITICA", "Seguro caducado hace 5 días"),
                    ],
                )

    # ── CRUD Vehículos ──────────────────────────────────────────────

    def list_vehicles(self) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM vehiculos ORDER BY busqueda_captura DESC, matricula ASC"
            ).fetchall()
            return [dict(r) for r in rows]

    def get_vehicle(self, plate: str) -> dict[str, Any] | None:
        norm = normalize_plate(plate)
        if not norm:
            return None
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM vehiculos WHERE matricula = ?", (norm,)
            ).fetchone()
            return dict(row) if row is not None else None

    def upsert_vehicle(self, data: dict[str, Any]) -> str:
        norm = normalize_plate(str(data["matricula"]))
        if not norm:
            raise ValueError("La matrícula no puede estar vacía.")
        now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO vehiculos (
                    matricula, marca, modelo, color, titular, etiqueta_ambiental,
                    itv_caducidad, seguro_caducidad, busqueda_captura, motivo_alerta,
                    notas, actualizado_en
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(matricula) DO UPDATE SET
                    marca = excluded.marca,
                    modelo = excluded.modelo,
                    color = excluded.color,
                    titular = excluded.titular,
                    etiqueta_ambiental = excluded.etiqueta_ambiental,
                    itv_caducidad = excluded.itv_caducidad,
                    seguro_caducidad = excluded.seguro_caducidad,
                    busqueda_captura = excluded.busqueda_captura,
                    motivo_alerta = excluded.motivo_alerta,
                    notas = excluded.notas,
                    actualizado_en = excluded.actualizado_en
                """,
                (
                    norm,
                    str(data.get("marca") or "").strip(),
                    str(data.get("modelo") or "").strip(),
                    str(data.get("color") or "").strip(),
                    str(data.get("titular") or "").strip(),
                    str(data.get("etiqueta_ambiental") or "C").strip(),
                    str(data["itv_caducidad"])[:10],
                    str(data["seguro_caducidad"])[:10],
                    1 if data.get("busqueda_captura") else 0,
                    str(data.get("motivo_alerta") or "").strip(),
                    str(data.get("notas") or "").strip(),
                    now_str,
                ),
            )
        return norm

    def delete_vehicle(self, plate: str) -> bool:
        norm = normalize_plate(plate)
        with self._connect() as conn:
            cur = conn.execute("DELETE FROM vehiculos WHERE matricula = ?", (norm,))
            return cur.rowcount > 0

    # ── Historial de Detecciones ────────────────────────────────────

    def log_detection(
        self,
        plate: str,
        confidence: float,
        detector: str = "yolo",
        origen: str = "Streamlit",
        marca_detectada: str = "",
        color_detectado: str = "",
    ) -> VehicleStatus:
        norm = normalize_plate(plate)
        vehicle = self.get_vehicle(norm)
        status = evaluate_vehicle_status(
            vehicle,
            detected_brand=marca_detectada or None,
            detected_color=color_detectado or None,
        )
        resumen = " | ".join(a.message for a in status.alerts) if status.alerts else "Sin alertas"
        now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO detecciones (
                    matricula, fecha_hora, confianza, detector, origen,
                    marca_detectada, color_detectado, nivel_alerta, alertas_resumen
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    norm,
                    now_str,
                    float(confidence),
                    detector,
                    origen,
                    marca_detectada or "",
                    color_detectado or "",
                    status.level,
                    resumen,
                ),
            )
        return status

    def list_detections(self, limit: int = 200) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM detecciones ORDER BY id DESC LIMIT ?", (int(limit),)
            ).fetchall()
            return [dict(r) for r in rows]

    def clear_detections(self) -> None:
        with self._connect() as conn:
            conn.execute("DELETE FROM detecciones")
