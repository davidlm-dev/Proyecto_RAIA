"""Pestaña de Testing del frontend Streamlit.

Conserva la demo técnica paso a paso (YOLOv8n ONNX + rectificación +
segmentación + HOG/SVM + Ollama opcional) y la conecta con la base de datos
SQLite para mostrar en vivo las alertas de ITV, seguro y búsqueda y captura.
"""

from __future__ import annotations

import base64
from datetime import datetime
from pathlib import Path
from time import perf_counter
from typing import Any

import cv2
import numpy as np
import streamlit as st
from PIL import Image

from backend.database import (
    VehicleDatabase,
    VehicleStatus,
    evaluate_vehicle_status,
    format_plate,
)
from backend.plate_zone_detector import (
    LicensePlateRecognizer,
    PlateDetection,
    draw_ar_overlay,
)
from backend.vehicle_identifier import VehicleBrandColor, VehicleIdentifier

EU_STARS_SVG = (
    '<svg viewBox="0 0 24 24" width="22" height="22" xmlns="http://www.w3.org/2000/svg">'
    + "".join(
        f'<circle cx="{12 + 7.8 * np.cos(k * np.pi / 6):.2f}" '
        f'cy="{12 + 7.8 * np.sin(k * np.pi / 6):.2f}" r="1.25" fill="#ffd426"/>'
        for k in range(12)
    )
    + "</svg>"
)


def _list_sample_images(project_dir: Path) -> list[Path]:
    exts = {".jpg", ".jpeg", ".png"}
    return sorted(
        p for p in project_dir.iterdir()
        if p.is_file() and p.suffix.lower() in exts
    )


def render_eu_plate_html(plate_text: str | None) -> str:
    if not plate_text:
        return (
            f'<div class="eu-plate">'
            f'<div class="eu-strip"><span class="eu-stars">{EU_STARS_SVG}</span><span>E</span></div>'
            f'<div class="eu-number" style="color: rgba(17,19,23,0.28);">---- ---</div>'
            f"</div>"
        )
    return (
        f'<div class="eu-plate">'
        f'<div class="eu-strip"><span class="eu-stars">{EU_STARS_SVG}</span><span>E</span></div>'
        f'<div class="eu-number">{format_plate(plate_text)}</div>'
        f"</div>"
    )


def _render_glass_card(
    det: PlateDetection | None,
    elapsed_ms: float,
    vehicle_ai: VehicleBrandColor | None,
    db_vehicle: dict[str, Any] | None,
    status: VehicleStatus | None,
) -> None:
    if det is None:
        st.markdown(
            f"""
            <div class="glass-card" style="height:530px;box-sizing:border-box;display:flex;flex-direction:column;justify-content:center;">
                {render_eu_plate_html(None)}
                <div class="metric-label" style="text-align:center;">Estado</div>
                <div class="metric-value" style="text-align:center;color: rgba(255,255,255,0.65);">Sin matrícula válida detectada</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        return

    pct = det.confidence * 100.0
    quality = "ÓPTIMA" if pct >= 90 else ("ALTA" if pct >= 80 else "MEDIA")
    vehicle_line = "No solicitado"
    if vehicle_ai is not None:
        vehicle_line = f"{vehicle_ai.brand} · {vehicle_ai.color}" if vehicle_ai.ok else "Ollama no disponible"

    # Bloque de estado BBDD
    status_html = ""
    if status is not None:
        pill_cls = {
            "OK": "pill-ok",
            "AVISO": "pill-warn",
            "CRITICA": "pill-crit",
            "DESCONOCIDO": "pill-unk",
        }.get(status.level, "pill-unk")

        alerts_html = ""
        if status.alerts:
            items = "".join(
                f"<li style='margin-bottom:4px;'>{a.message}</li>" for a in status.alerts
            )
            alerts_html = f"<ul style='margin:8px 0 0 18px;padding:0;font-size:13px;color:rgba(255,255,255,0.88);'>{items}</ul>"
        else:
            alerts_html = "<div style='margin-top:6px;font-size:13px;color:rgba(255,255,255,0.72);'>Documentación y situación administrativa en regla.</div>"

        db_meta = ""
        if db_vehicle is not None:
            db_meta = (
                f"<div style='margin-top:10px;font-size:12px;color:rgba(255,255,255,0.68);'>"
                f"<b>BBDD:</b> {db_vehicle.get('marca', '')} {db_vehicle.get('modelo', '')} ({db_vehicle.get('color', '')}) · "
                f"Etiqueta <b>{db_vehicle.get('etiqueta_ambiental', '-')}</b><br/>"
                f"<b>ITV:</b> {db_vehicle.get('itv_caducidad', '-')} · "
                f"<b>Seguro:</b> {db_vehicle.get('seguro_caducidad', '-')}"
                f"</div>"
            )

        status_html = (
            f'<hr class="glass-divider"/>'
            f'<div class="metric-row" style="margin-bottom:4px;">'
            f'<span class="metric-label" style="margin:0;">ESTADO BBDD</span>'
            f'<span class="status-pill {pill_cls}">{status.badge}</span>'
            f"</div>"
            f"{alerts_html}"
            f"{db_meta}"
        )

    st.markdown(
        f"""
        <div class="glass-card" style="height:530px;box-sizing:border-box;display:flex;flex-direction:column;justify-content:space-between;">
            <div>
                {render_eu_plate_html(det.text)}
                <div class="metric-row">
                    <span class="metric-label" style="margin:0;">CONFIANZA</span>
                    <span class="conf-badge">{pct:.1f}% · {quality}</span>
                </div>
                <div class="conf-track" style="margin-bottom:10px;">
                    <div class="conf-fill" style="width:{min(100.0, max(0.0, pct)):.1f}%;"></div>
                </div>
                <hr class="glass-divider" style="margin:10px 0;"/>
                <div class="metric-label">Detector · Tiempo</div>
                <div class="metric-value" style="font-size:15px;">{det.detector_source.upper()} · {elapsed_ms:.1f} ms</div>
                <hr class="glass-divider" style="margin:10px 0;"/>
                <div class="metric-label">Vehículo (Ollama Vision)</div>
                <div class="metric-value" style="font-size:15px;">{vehicle_line}</div>
            </div>
            <div>{status_html}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_testing_tab(
    project_dir: Path,
    db: VehicleDatabase,
    yolo_rec: LicensePlateRecognizer,
    classic_rec: LicensePlateRecognizer,
    vehicle_id: VehicleIdentifier,
    ollama_model: str,
    ollama_endpoint: str,
) -> None:
    """Renderiza la pestaña completa de Testing e inspección del pipeline."""
    st.caption("Demo técnica del pipeline: YOLOv8n ONNX + rectificación geométrica + HOG/SVM lineal + comprobación BBDD")

    if "testing_history" not in st.session_state:
        st.session_state["testing_history"] = []
    if "last_logged_key" not in st.session_state:
        st.session_state["last_logged_key"] = None

    # Controles compactos en la parte superior de la pestaña
    c1, c2, c3, c4 = st.columns([1.4, 1.0, 1.0, 1.2])
    with c1:
        source_mode = st.radio(
            "Origen de imagen",
            ["Fotos del proyecto", "Subir imagen", "Cámara web"],
            horizontal=True,
        )
    with c2:
        use_yolo = st.toggle("Usar YOLOv8n ONNX", value=True)
        strict_spanish = st.toggle("Solo formato español", value=True)
    with c3:
        min_conf = st.slider("Confianza mínima", 0.50, 0.95, 0.70, 0.02)
    with c4:
        use_ollama = st.toggle("Identificar marca/color (Ollama)", value=False)
        auto_log = st.toggle("Registrar lectura en BBDD", value=True)

    image_bgr: np.ndarray | None = None
    image_label = ""

    if source_mode == "Fotos del proyecto":
        samples = _list_sample_images(project_dir)
        if not samples:
            st.warning("No se encontraron imágenes de muestra en la raíz del proyecto.")
            return
        selected = st.selectbox("Elige una imagen de prueba", samples, format_func=lambda p: p.name)
        image_bgr = cv2.imread(str(selected))
        image_label = selected.name
    elif source_mode == "Subir imagen":
        uploaded = st.file_uploader("Sube una fotografía de un coche", type=["jpg", "jpeg", "png"])
        if uploaded is not None:
            pil_img = Image.open(uploaded).convert("RGB")
            image_bgr = cv2.cvtColor(np.asarray(pil_img), cv2.COLOR_RGB2BGR)
            image_label = uploaded.name
    else:
        cam_photo = st.camera_input("Captura una foto con tu cámara")
        if cam_photo is not None:
            pil_img = Image.open(cam_photo).convert("RGB")
            image_bgr = cv2.cvtColor(np.asarray(pil_img), cv2.COLOR_RGB2BGR)
            image_label = "Cámara web"

    if image_bgr is None:
        st.info("Selecciona o sube una imagen para ejecutar el reconocimiento.")
        return

    recognizer = yolo_rec if use_yolo else classic_rec
    t0 = perf_counter()
    detections = recognizer.detect_and_read(
        image_bgr,
        strict_spanish_only=strict_spanish,
        min_confidence=min_conf,
    )
    elapsed_ms = (perf_counter() - t0) * 1000.0

    primary = detections[0] if detections else None
    vehicle_ai: VehicleBrandColor | None = None
    if primary is not None and use_ollama:
        with st.spinner("Recortando coche con YOLOv8n COCO y consultando Ollama..."):
            crop_bgr = vehicle_id.crop_vehicle_for_plate(image_bgr, primary.bbox, max_side=512)
            vehicle_ai = vehicle_id.identify_with_ollama(
                crop_bgr, endpoint=ollama_endpoint, model=ollama_model
            )

    db_vehicle: dict[str, Any] | None = None
    status: VehicleStatus | None = None
    if primary is not None:
        db_vehicle = db.get_vehicle(primary.text)
        det_brand = vehicle_ai.brand if (vehicle_ai and vehicle_ai.ok) else ""
        det_color = vehicle_ai.color if (vehicle_ai and vehicle_ai.ok) else ""
        status = evaluate_vehicle_status(
            db_vehicle,
            detected_brand=det_brand or None,
            detected_color=det_color or None,
        )

        # Registrar en SQLite evitando duplicados consecutivos al refrescar UI
        log_key = (image_label, primary.text, use_ollama, det_brand, det_color)
        if auto_log and st.session_state["last_logged_key"] != log_key:
            db.log_detection(
                plate=primary.text,
                confidence=primary.confidence,
                detector=primary.detector_source,
                origen=f"Testing ({image_label})",
                marca_detectada=det_brand,
                color_detectado=det_color,
            )
            st.session_state["last_logged_key"] = log_key

        entry = {
            "Hora": datetime.now().strftime("%H:%M:%S"),
            "Imagen": image_label,
            "Matrícula": format_plate(primary.text),
            "Confianza": f"{primary.confidence:.1%}",
            "Estado": status.badge,
            "Tiempo": f"{elapsed_ms:.1f} ms",
        }
        if (
            not st.session_state["testing_history"]
            or st.session_state["testing_history"][0]["Imagen"] != image_label
            or st.session_state["testing_history"][0]["Matrícula"] != entry["Matrícula"]
        ):
            st.session_state["testing_history"].insert(0, entry)
            st.session_state["testing_history"] = st.session_state["testing_history"][:15]

    col_left, col_right = st.columns([1.0, 1.0], gap="large")

    with col_left:
        _render_glass_card(primary, elapsed_ms, vehicle_ai, db_vehicle, status)
        if len(detections) > 1:
            st.caption(
                f"También detectadas en la escena: {', '.join(format_plate(d.text) for d in detections[1:])}"
            )

    with col_right:
        overlay_bgr = draw_ar_overlay(image_bgr, detections)
        ok_enc, jpg_buf = cv2.imencode(".jpg", overlay_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
        if ok_enc:
            b64_img = base64.b64encode(jpg_buf.tobytes()).decode("ascii")
            st.markdown(
                f"""
                <div class="glass-card" style="height:530px;box-sizing:border-box;display:flex;flex-direction:column;align-items:center;justify-content:center;">
                    <img src="data:image/jpeg;base64,{b64_img}"
                         style="max-height:455px;max-width:100%;width:auto;height:auto;border-radius:12px;object-fit:contain;display:block;"/>
                    <div style="margin-top:10px;font-size:12px;color:rgba(255,255,255,0.58);">
                        Resultado AR — {image_label}
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    if st.session_state["testing_history"]:
        st.subheader("Historial de sesión")
        st.dataframe(st.session_state["testing_history"], width="stretch", hide_index=True)

    if primary is not None:
        with st.expander("Inspección paso a paso del pipeline (rectificación + segmentación + HOG/SVM)", expanded=True):
            p1, p2 = st.columns(2)
            rect_vis = primary.rectified_plate.copy()
            for ch in primary.characters:
                x1, y1, x2, y2 = ch.box
                cv2.rectangle(rect_vis, (x1, y1), (x2, y2), (0, 230, 118), 2)
            with p1:
                st.image(
                    cv2.cvtColor(rect_vis, cv2.COLOR_BGR2RGB),
                    caption="1. Zona rectificada (260×64 px) + cajas de caracteres",
                    width="stretch",
                )
            with p2:
                st.image(
                    primary.binary_mask,
                    caption="2. Máscara adaptativa (sin banda azul)",
                    width="stretch",
                )

            st.markdown("**3. Clasificación individual de caracteres (HOG + SVM lineal):**")
            max_h = max(ch.crop.shape[0] for ch in primary.characters)
            max_w = max(ch.crop.shape[1] for ch in primary.characters)
            target_h = 128
            scale = target_h / max(max_h, 1)
            canvas_w = max(int(round(max_w * scale)), 96)
            canvas_h = target_h

            char_cols = st.columns(len(primary.characters))
            for col, ch in zip(char_cols, primary.characters):
                ch_h, ch_w = ch.crop.shape[:2]
                new_w = max(1, min(canvas_w, int(round(ch_w * scale))))
                new_h = max(1, min(canvas_h, int(round(ch_h * scale))))
                resized = cv2.resize(ch.crop, (new_w, new_h), interpolation=cv2.INTER_CUBIC)
                bg_val = int(np.median(resized))
                canvas = np.full((canvas_h, canvas_w), bg_val, dtype=np.uint8)
                y_off = (canvas_h - new_h) // 2
                x_off = (canvas_w - new_w) // 2
                canvas[y_off : y_off + new_h, x_off : x_off + new_w] = resized
                with col:
                    st.image(canvas, width="stretch")
                    st.markdown(
                        f"<div style='text-align:center;font-weight:700;'>{ch.label} ({ch.confidence:.0%})</div>",
                        unsafe_allow_html=True,
                    )

            if vehicle_ai is not None:
                st.markdown("**4. Recorte del vehículo enviado a Ollama (YOLOv8n COCO):**")
                st.image(
                    cv2.cvtColor(vehicle_ai.crop_bgr, cv2.COLOR_BGR2RGB),
                    caption=f"Marca: {vehicle_ai.brand} | Color: {vehicle_ai.color}",
                    width=360,
                )
