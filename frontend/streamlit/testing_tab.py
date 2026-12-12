"""Pestaña de Testing del frontend Streamlit (Apple Liquid Glass 2026).

Conserva la demo técnica paso a paso (YOLOv8n ONNX + rectificación +
segmentación + HOG/SVM + Ollama opcional) y la conecta con la base de datos
SQLite para mostrar en vivo las alertas de ITV, seguro y búsqueda y captura.
"""

from __future__ import annotations

import base64
import html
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


def _esc(val: Any) -> str:
    return html.escape(str(val if val is not None else ""))


def _list_sample_images(project_dir: Path) -> list[Path]:
    exts = {".jpg", ".jpeg", ".png"}
    return sorted(
        p for p in project_dir.iterdir() if p.is_file() and p.suffix.lower() in exts
    )


def render_eu_plate_html(plate_text: str | None) -> str:
    if not plate_text:
        return (
            f'<div class="eu-plate">'
            f'<div class="eu-strip"><span class="eu-stars">{EU_STARS_SVG}</span><span>E</span></div>'
            f'<div class="eu-number" style="color:rgba(17,19,23,0.26);">---- ---</div>'
            f"</div>"
        )
    return (
        f'<div class="eu-plate">'
        f'<div class="eu-strip"><span class="eu-stars">{EU_STARS_SVG}</span><span>E</span></div>'
        f'<div class="eu-number">{_esc(format_plate(plate_text))}</div>'
        f"</div>"
    )


def render_mini_plate_html(plate_text: str) -> str:
    return (
        f'<span class="mini-plate">'
        f'<span class="mini-plate-e">E</span>'
        f'<span class="mini-plate-num">{_esc(format_plate(plate_text))}</span>'
        f"</span>"
    )


def _render_glass_card(
    det: PlateDetection | None,
    elapsed_ms: float,
    vehicle_ai: VehicleBrandColor | None,
    db_vehicle: dict[str, Any] | None,
    status: VehicleStatus | None,
) -> None:
    if det is None:
        card_empty = (
            '<div class="lg-card lg-twin-card" style="justify-content:center;align-items:center;text-align:center;">'
            f"{render_eu_plate_html(None)}"
            '<div class="metric-label" style="margin-top:8px;">Estado del escáner</div>'
            '<div class="metric-value" style="color:rgba(245,247,250,0.65);font-weight:500;">'
            "Sin matrícula válida detectada en la escena"
            "</div>"
            "</div>"
        )
        st.markdown(card_empty, unsafe_allow_html=True)
        return

    pct = det.confidence * 100.0
    quality = "Óptima" if pct >= 90 else ("Alta" if pct >= 80 else "Media")
    vehicle_line = "No solicitado"
    if vehicle_ai is not None:
        vehicle_line = (
            f"{_esc(vehicle_ai.brand)} · {_esc(vehicle_ai.color)}"
            if vehicle_ai.ok
            else "Ollama sin conexión"
        )

    status_html = ""
    if status is not None:
        pill_cls = {
            "OK": "pill-ok",
            "AVISO": "pill-warn",
            "CRITICA": "pill-crit",
            "DESCONOCIDO": "pill-unk",
        }.get(status.level, "pill-unk")
        dot_cls = {
            "OK": "dot-green",
            "AVISO": "dot-orange",
            "CRITICA": "dot-red",
            "DESCONOCIDO": "dot-gray",
        }.get(status.level, "dot-gray")
        clean_badge = {
            "OK": "En regla",
            "AVISO": "Aviso",
            "CRITICA": "Alerta crítica",
            "DESCONOCIDO": "No registrado",
        }.get(status.level, status.level)

        if status.alerts:
            items = "".join(
                f"<li>{_esc(a.message)}</li>" for a in status.alerts
            )
            alerts_html = f'<ul class="lg-alert-list">{items}</ul>'
        else:
            alerts_html = (
                '<div class="lg-status-note">'
                "Documentación, ITV y póliza de seguro verificadas sin incidencias."
                "</div>"
            )

        db_meta = ""
        if db_vehicle is not None:
            marca_mod = _esc(f"{db_vehicle.get('marca', '')} {db_vehicle.get('modelo', '')}".strip())
            color_txt = _esc(db_vehicle.get("color", "—"))
            etq_txt = _esc(db_vehicle.get("etiqueta_ambiental", "-"))
            itv_txt = _esc(db_vehicle.get("itv_caducidad", "-"))
            seg_txt = _esc(db_vehicle.get("seguro_caducidad", "-"))
            db_meta = (
                '<div class="lg-db-meta">'
                f"<span><b>Ficha:</b> {marca_mod} ({color_txt}) · DGT <b>{etq_txt}</b></span>"
                f"<span><b>ITV:</b> {itv_txt} · <b>Seguro:</b> {seg_txt}</span>"
                "</div>"
            )

        status_html = (
            '<div class="lg-subpanel">'
            '<div class="metric-row" style="margin-bottom:6px;">'
            '<span class="metric-label" style="margin:0;">Verificación BBDD</span>'
            f'<span class="status-pill {pill_cls}"><i class="dot {dot_cls}"></i>{clean_badge}</span>'
            "</div>"
            f"{alerts_html}"
            f"{db_meta}"
            "</div>"
        )

    card_html = (
        '<div class="lg-card lg-twin-card">'
        "<div>"
        f"{render_eu_plate_html(det.text)}"
        '<div class="metric-row">'
        '<span class="metric-label" style="margin:0;">Confianza OCR</span>'
        f'<span class="conf-badge">{pct:.1f}% · {quality}</span>'
        "</div>"
        '<div class="conf-track">'
        f'<div class="conf-fill" style="width:{min(100.0, max(0.0, pct)):.1f}%;"></div>'
        "</div>"
        '<div class="lg-mini-grid">'
        '<div class="lg-mini-cell">'
        '<div class="metric-label">Motor · Latencia</div>'
        f'<div class="metric-value">{_esc(det.detector_source.upper())} · {elapsed_ms:.1f} ms</div>'
        "</div>"
        '<div class="lg-mini-cell">'
        '<div class="metric-label">Visión Vehículo (IA)</div>'
        f'<div class="metric-value">{vehicle_line}</div>'
        "</div>"
        "</div>"
        "</div>"
        f"{status_html}"
        "</div>"
    )
    st.markdown(card_html, unsafe_allow_html=True)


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
    st.markdown(
        '<div class="section-heading">Laboratorio de Visión e Inspección del Pipeline</div>',
        unsafe_allow_html=True,
    )

    if "testing_history" not in st.session_state:
        st.session_state["testing_history"] = []
    if "last_logged_key" not in st.session_state:
        st.session_state["last_logged_key"] = None

    with st.container(border=True):
        st.markdown('<span class="lg-panel-marker"></span>', unsafe_allow_html=True)
        c1, c2, c3, c4 = st.columns([1.75, 0.95, 0.95, 1.05], gap="medium")
        with c1:
            source_mode = st.radio(
                "Origen de imagen",
                ["Fotos del proyecto", "Subir imagen", "Cámara web"],
                horizontal=True,
            )
        with c2:
            use_yolo = st.toggle("Detector YOLOv8n ONNX", value=True)
            strict_spanish = st.toggle("Formato español estricto", value=True)
        with c3:
            min_conf = st.slider("Umbral de confianza", 0.50, 0.95, 0.70, 0.02)
        with c4:
            use_ollama = st.toggle("Marca y color (Ollama)", value=False)
            auto_log = st.toggle("Guardar paso en SQLite", value=True)

    image_bgr: np.ndarray | None = None
    image_label = ""

    if source_mode == "Fotos del proyecto":
        samples = _list_sample_images(project_dir)
        if not samples:
            st.warning("No se encontraron imágenes de muestra en la raíz del proyecto.")
            return
        selected = st.selectbox("Fotografía de prueba", samples, format_func=lambda p: p.name)
        image_bgr = cv2.imread(str(selected))
        image_label = selected.name
    elif source_mode == "Subir imagen":
        uploaded = st.file_uploader("Sube una fotografía de un vehículo", type=["jpg", "jpeg", "png"])
        if uploaded is not None:
            pil_img = Image.open(uploaded).convert("RGB")
            image_bgr = cv2.cvtColor(np.asarray(pil_img), cv2.COLOR_RGB2BGR)
            image_label = uploaded.name
    else:
        cam_photo = st.camera_input("Captura desde cámara web")
        if cam_photo is not None:
            pil_img = Image.open(cam_photo).convert("RGB")
            image_bgr = cv2.cvtColor(np.asarray(pil_img), cv2.COLOR_RGB2BGR)
            image_label = "Cámara web"

    if image_bgr is None:
        st.info("Selecciona o sube una imagen para analizar la escena.")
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
        with st.spinner("Recortando vehículo con YOLOv8n COCO y consultando Ollama..."):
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
            "hora": datetime.now().strftime("%H:%M:%S"),
            "imagen": image_label,
            "matricula": primary.text,
            "confianza": round(primary.confidence * 100.0, 1),
            "nivel": status.level,
            "tiempo": f"{elapsed_ms:.1f} ms",
        }
        if (
            not st.session_state["testing_history"]
            or st.session_state["testing_history"][0]["imagen"] != image_label
            or st.session_state["testing_history"][0]["matricula"] != entry["matricula"]
        ):
            st.session_state["testing_history"].insert(0, entry)
            st.session_state["testing_history"] = st.session_state["testing_history"][:12]

    col_left, col_right = st.columns([1.0, 1.0], gap="large")

    with col_left:
        _render_glass_card(primary, elapsed_ms, vehicle_ai, db_vehicle, status)
        if len(detections) > 1:
            others = ", ".join(format_plate(d.text) for d in detections[1:])
            st.caption(f"Otras matrículas detectadas en el plano: {others}")

    with col_right:
        overlay_bgr = draw_ar_overlay(image_bgr, detections)
        img_h, img_w = overlay_bgr.shape[:2]
        ok_enc, jpg_buf = cv2.imencode(".jpg", overlay_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 91])
        if ok_enc:
            b64_img = base64.b64encode(jpg_buf.tobytes()).decode("ascii")
            right_html = (
                '<div class="lg-card lg-twin-card" style="align-items:center;justify-content:center;">'
                '<div class="lg-photo-stage">'
                f'<img src="data:image/jpeg;base64,{b64_img}" alt="Resultado AR"/>'
                "</div>"
                '<div class="lg-photo-caption">'
                f"<span>Resultado AR · <b>{_esc(image_label)}</b></span>"
                f"<span>{img_w} × {img_h} px</span>"
                "</div>"
                "</div>"
            )
            st.markdown(right_html, unsafe_allow_html=True)

    if st.session_state["testing_history"]:
        st.markdown('<div class="section-heading" style="margin-top:8px;">Lecturas de esta sesión</div>', unsafe_allow_html=True)
        rows_html = []
        for item in st.session_state["testing_history"]:
            lvl = item["nivel"]
            p_cls = {"OK": "pill-ok", "AVISO": "pill-warn", "CRITICA": "pill-crit"}.get(lvl, "pill-unk")
            d_cls = {"OK": "dot-green", "AVISO": "dot-orange", "CRITICA": "dot-red"}.get(lvl, "dot-gray")
            lbl = {"OK": "En regla", "AVISO": "Aviso", "CRITICA": "Crítica"}.get(lvl, "No registrado")
            conf_v = float(item["confianza"])
            rows_html.append(
                "<tr>"
                f'<td class="mono-cell">{_esc(item["hora"])}</td>'
                f"<td>{_esc(item['imagen'])}</td>"
                f'<td>{render_mini_plate_html(item["matricula"])}</td>'
                f'<td><span class="status-pill {p_cls}"><i class="dot {d_cls}"></i>{lbl}</span></td>'
                '<td><div class="tbl-bar-wrap">'
                f'<div class="tbl-bar-track"><div class="tbl-bar-fill" style="width:{min(100.0, conf_v):.1f}%;"></div></div>'
                f'<span class="tbl-bar-num">{conf_v:.1f}%</span>'
                "</div></td>"
                f'<td class="mono-cell">{_esc(item["tiempo"])}</td>'
                "</tr>"
            )
        session_tbl = (
            '<div class="lg-table-shell">'
            '<table class="lg-table">'
            "<thead><tr>"
            "<th>Hora</th><th>Imagen</th><th>Matrícula</th><th>Estado BBDD</th><th>Confianza</th><th>Latencia</th>"
            "</tr></thead>"
            f'<tbody>{"".join(rows_html)}</tbody>'
            "</table></div>"
        )
        st.markdown(session_tbl, unsafe_allow_html=True)

    if primary is not None:
        with st.expander("Inspección paso a paso del pipeline (rectificación + segmentación + HOG/SVM)", expanded=True):
            p1, p2 = st.columns(2, gap="medium")
            rect_vis = primary.rectified_plate.copy()
            for ch in primary.characters:
                x1, y1, x2, y2 = ch.box
                cv2.rectangle(rect_vis, (x1, y1), (x2, y2), (48, 219, 138), 2)
            with p1:
                st.image(
                    cv2.cvtColor(rect_vis, cv2.COLOR_BGR2RGB),
                    caption="1. Placa rectificada (260 × 64 px) y segmentación de caracteres",
                    width="stretch",
                )
            with p2:
                st.image(
                    primary.binary_mask,
                    caption="2. Máscara adaptativa limpia (sin banda azul europea)",
                    width="stretch",
                )

            st.markdown(
                '<div class="metric-label" style="margin:12px 0 8px 0;">3. Clasificación individual de caracteres (HOG + LinearSVC · Escala uniforme)</div>',
                unsafe_allow_html=True,
            )
            max_h = max(ch.crop.shape[0] for ch in primary.characters)
            max_w = max(ch.crop.shape[1] for ch in primary.characters)
            target_h = 128
            scale = target_h / max(max_h, 1)
            canvas_w = max(int(round(max_w * scale)), 96)
            canvas_h = target_h

            char_cols = st.columns(len(primary.characters), gap="small")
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
                        f'<div class="lg-char-pill"><b>{_esc(ch.label)}</b><span>{ch.confidence:.0%}</span></div>',
                        unsafe_allow_html=True,
                    )

            if vehicle_ai is not None:
                st.markdown(
                    '<div class="metric-label" style="margin:14px 0 8px 0;">4. Recorte del vehículo enviado a Ollama (YOLOv8n COCO)</div>',
                    unsafe_allow_html=True,
                )
                st.image(
                    cv2.cvtColor(vehicle_ai.crop_bgr, cv2.COLOR_BGR2RGB),
                    caption=f"Marca: {vehicle_ai.brand} · Color: {vehicle_ai.color}",
                    width=360,
                )
