"""Frontend web en Streamlit para el sistema de reconocimiento de matrículas AR.

Conecta directamente con el backend (YOLOv8n ONNX + rectificación + HOG/SVM +
recorte de vehículo COCO + Ollama opcional) y muestra una tarjeta de cristal
ahumado inspirada en el HUD de Unity.

Ejecutar desde la raíz del proyecto:
    streamlit run frontend/streamlit/app.py
"""

from __future__ import annotations

import sys
from datetime import datetime
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import streamlit as st
from PIL import Image

PROJECT_DIR = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from backend.plate_zone_detector import (
    LicensePlateRecognizer,
    PlateDetection,
    draw_ar_overlay,
)
from backend.vehicle_identifier import VehicleBrandColor, VehicleIdentifier

st.set_page_config(
    page_title="Reconocimiento de Matrículas AR — RAIA",
    page_icon="🚘",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
.stApp {
    background: radial-gradient(circle at 15% 20%, #17202b 0%, #0b0f14 55%, #07090d 100%);
    color: #f4f6f9;
}
.glass-card {
    background: rgba(32, 34, 40, 0.62);
    backdrop-filter: blur(18px);
    -webkit-backdrop-filter: blur(18px);
    border: 1px solid rgba(255, 255, 255, 0.16);
    border-radius: 22px;
    padding: 20px 22px;
    margin-bottom: 16px;
}
.eu-plate {
    display: flex;
    align-items: stretch;
    border-radius: 10px;
    overflow: hidden;
    border: 2px solid #c9ced6;
    background: #f4f6f8;
    width: 100%;
    max-width: 285px;
    height: 64px;
    margin: 0 auto 16px auto;
}
.eu-strip {
    background: #08389e;
    color: #ffffff;
    width: 34px;
    flex-shrink: 0;
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: space-between;
    padding: 5px 0 5px 0;
    font-weight: 800;
    font-size: 14px;
    line-height: 1;
}
.eu-stars {
    display: flex;
    align-items: center;
    justify-content: center;
    width: 24px;
    height: 24px;
}
.eu-number {
    flex: 1;
    display: flex;
    align-items: center;
    justify-content: center;
    color: #111317;
    font-size: 30px;
    font-weight: 900;
    letter-spacing: 2px;
    font-family: "Inter", "Segoe UI", system-ui, sans-serif;
}
.metric-label {
    font-size: 11px;
    letter-spacing: 1.6px;
    text-transform: uppercase;
    color: rgba(255, 255, 255, 0.56);
    margin-bottom: 4px;
}
.metric-row {
    display: flex;
    justify-content: space-between;
    align-items: center;
    margin-bottom: 6px;
}
.conf-badge {
    font-size: 12px;
    font-weight: 700;
    color: #19e69b;
}
.conf-track {
    width: 100%;
    height: 8px;
    border-radius: 999px;
    background: rgba(255, 255, 255, 0.14);
    overflow: visible;
    margin-bottom: 14px;
}
.conf-fill {
    height: 8px;
    border-radius: 999px;
    background: linear-gradient(90deg, #0dc7ad 0%, #3ef9b0 100%);
    box-shadow: 0 0 12px rgba(25, 230, 155, 0.55);
}
.glass-divider {
    border: none;
    border-top: 1px solid rgba(255, 255, 255, 0.12);
    margin: 12px 0;
}
.metric-value {
    font-size: 17px;
    font-weight: 700;
    color: #ffffff;
}
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


@st.cache_resource(show_spinner="Cargando modelos (YOLOv8n + HOG/SVM)...")
def load_recognizers() -> tuple[LicensePlateRecognizer, LicensePlateRecognizer, VehicleIdentifier]:
    yolo_rec = LicensePlateRecognizer(use_yolo=True)
    classic_rec = LicensePlateRecognizer(use_yolo=False)
    veh_id = VehicleIdentifier()
    return yolo_rec, classic_rec, veh_id


EU_STARS_SVG = (
    '<svg viewBox="0 0 24 24" width="22" height="22" xmlns="http://www.w3.org/2000/svg">'
    + "".join(
        f'<circle cx="{12 + 7.8 * np.cos(k * np.pi / 6):.2f}" '
        f'cy="{12 + 7.8 * np.sin(k * np.pi / 6):.2f}" r="1.25" fill="#ffd426"/>'
        for k in range(12)
    )
    + "</svg>"
)


def format_plate_space(text: str) -> str:
    return f"{text[:4]} {text[4:]}" if len(text) == 7 else text


def render_glass_card(
    det: PlateDetection | None,
    elapsed_ms: float,
    vehicle: VehicleBrandColor | None,
) -> None:
    if det is None:
        st.markdown(
            f"""
            <div class="glass-card">
                <div class="eu-plate">
                    <div class="eu-strip"><span class="eu-stars">{EU_STARS_SVG}</span><span>E</span></div>
                    <div class="eu-number" style="color: rgba(17,19,23,0.28);">---- ---</div>
                </div>
                <div class="metric-label">Estado</div>
                <div class="metric-value" style="color: rgba(255,255,255,0.65);">Sin matrícula válida detectada</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        return

    pct = det.confidence * 100.0
    quality = "ÓPTIMA" if pct >= 90 else ("ALTA" if pct >= 80 else "MEDIA")
    formatted = format_plate_space(det.text)
    vehicle_line = "No solicitado"
    if vehicle is not None:
        vehicle_line = f"{vehicle.brand} · {vehicle.color}" if vehicle.ok else "Ollama no disponible"

    st.markdown(
        f"""
        <div class="glass-card">
            <div class="eu-plate">
                <div class="eu-strip"><span class="eu-stars">{EU_STARS_SVG}</span><span>E</span></div>
                <div class="eu-number">{formatted}</div>
            </div>
            <div class="metric-row">
                <span class="metric-label" style="margin:0;">CONFIANZA</span>
                <span class="conf-badge">{pct:.1f}% · {quality}</span>
            </div>
            <div class="conf-track">
                <div class="conf-fill" style="width:{min(100.0, max(0.0, pct)):.1f}%;"></div>
            </div>
            <hr class="glass-divider" />
            <div class="metric-label">DETECTOR / TIEMPO</div>
            <div class="metric-value">{det.detector_source.upper()} · {elapsed_ms:.1f} ms</div>
            <hr class="glass-divider" />
            <div class="metric-label">VEHÍCULO (YOLO COCO + OLLAMA)</div>
            <div class="metric-value">{vehicle_line}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def list_sample_images() -> list[Path]:
    exts = {".jpg", ".jpeg", ".png"}
    return sorted(
        p for p in PROJECT_DIR.iterdir() if p.is_file() and p.suffix.lower() in exts
    )


def main() -> None:
    st.title("Reconocimiento de Matrículas AR")
    st.caption("Pipeline híbrido: YOLOv8n ONNX + rectificación geométrica + vuestro HOG + SVM lineal")

    yolo_rec, classic_rec, vehicle_id = load_recognizers()

    if "history" not in st.session_state:
        st.session_state["history"] = []

    with st.sidebar:
        st.header("Configuración")
        source_mode = st.radio(
            "Origen de imagen",
            ["Fotos del proyecto", "Subir imagen", "Cámara web"],
        )
        use_yolo = st.toggle("Usar YOLOv8n ONNX (recomendado)", value=True)
        strict_spanish = st.toggle("Solo formato español (NNNN LLL)", value=True)
        min_conf = st.slider("Confianza mínima", 0.50, 0.95, 0.70, 0.02)

        st.divider()
        use_ollama = st.toggle("Identificar marca y color (Ollama)", value=False)
        ollama_model = st.text_input("Modelo Ollama", value="qwen2.5vl:7b", disabled=not use_ollama)
        ollama_url = st.text_input(
            "Endpoint Ollama",
            value="http://127.0.0.1:11434/api/generate",
            disabled=not use_ollama,
        )

    image_bgr: np.ndarray | None = None
    image_label = ""

    if source_mode == "Fotos del proyecto":
        samples = list_sample_images()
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
    vehicle_info: VehicleBrandColor | None = None
    if primary is not None and use_ollama:
        with st.spinner("Recortando coche con YOLOv8n COCO y consultando Ollama..."):
            crop_bgr = vehicle_id.crop_vehicle_for_plate(image_bgr, primary.bbox, max_side=512)
            vehicle_info = vehicle_id.identify_with_ollama(
                crop_bgr, endpoint=ollama_url, model=ollama_model
            )

    if primary is not None:
        entry = {
            "Hora": datetime.now().strftime("%H:%M:%S"),
            "Imagen": image_label,
            "Matrícula": format_plate_space(primary.text),
            "Confianza": f"{primary.confidence:.1%}",
            "Detector": primary.detector_source,
            "Tiempo": f"{elapsed_ms:.1f} ms",
        }
        if not st.session_state["history"] or st.session_state["history"][0]["Imagen"] != image_label or st.session_state["history"][0]["Matrícula"] != entry["Matrícula"]:
            st.session_state["history"].insert(0, entry)
            st.session_state["history"] = st.session_state["history"][:15]

    col_left, col_right = st.columns([1.05, 1.95], gap="large")

    with col_left:
        render_glass_card(primary, elapsed_ms, vehicle_info)
        if len(detections) > 1:
            st.caption(f"También detectadas en la escena: {', '.join(format_plate_space(d.text) for d in detections[1:])}")
        if st.session_state["history"]:
            st.subheader("Historial de sesión")
            st.dataframe(st.session_state["history"], width="stretch", hide_index=True)

    with col_right:
        overlay_bgr = draw_ar_overlay(image_bgr, detections)
        overlay_rgb = cv2.cvtColor(overlay_bgr, cv2.COLOR_BGR2RGB)
        st.image(overlay_rgb, caption=f"Resultado AR — {image_label}", width="stretch")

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

            if vehicle_info is not None:
                st.markdown("**4. Recorte del vehículo enviado a Ollama (YOLOv8n COCO):**")
                st.image(
                    cv2.cvtColor(vehicle_info.crop_bgr, cv2.COLOR_BGR2RGB),
                    caption=f"Marca: {vehicle_info.brand} | Color: {vehicle_info.color}",
                    width=360,
                )


if __name__ == "__main__":
    main()
