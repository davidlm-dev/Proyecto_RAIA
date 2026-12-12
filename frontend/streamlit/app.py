"""Panel de Control de Vehículos y Matrículas AR — Streamlit.

Incluye cuatro pestañas integradas sobre SQLite (``backend/data/raia_vehiculos.db``):
1. Monitor: KPIs, alertas activas y últimas lecturas con semáforo.
2. Base de Datos: consulta, filtrado y CRUD completo de vehículos.
3. Historial y Alertas: registro de detecciones con exportación CSV.
4. Testing: demo técnica interactiva paso a paso (YOLOv8n + HOG/SVM + Ollama).

Ejecutar desde la raíz del proyecto:
    streamlit run frontend/streamlit/app.py
"""

from __future__ import annotations

import csv
import io
import os
import sys
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import streamlit as st

FRONTEND_DIR = Path(__file__).resolve().parent
PROJECT_DIR = FRONTEND_DIR.parent.parent
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))
if str(FRONTEND_DIR) not in sys.path:
    sys.path.insert(0, str(FRONTEND_DIR))


def _load_env_file(env_path: Path) -> None:
    if not env_path.exists():
        return
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key:
            os.environ.setdefault(key, value)


_load_env_file(FRONTEND_DIR / ".env")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "qwen2.5vl:7b")
OLLAMA_ENDPOINT = os.getenv("OLLAMA_ENDPOINT", "http://127.0.0.1:11434/api/generate")

from backend.database import (
    ETIQUETAS_AMBIENTALES,
    VehicleDatabase,
    evaluate_vehicle_status,
    format_plate,
    normalize_plate,
)
from backend.plate_zone_detector import LicensePlateRecognizer
from backend.vehicle_identifier import VehicleIdentifier
from testing_tab import render_eu_plate_html, render_testing_tab

st.set_page_config(
    page_title="RAIA — Control de Vehículos y Matrículas",
    page_icon="🚘",
    layout="wide",
    initial_sidebar_state="collapsed",
)

CUSTOM_CSS = """
<style>
.stApp {
    background: radial-gradient(circle at 15% 15%, #17202b 0%, #0b0f14 55%, #07090d 100%);
    color: #f4f6f9;
}
.glass-card {
    background: rgba(32, 34, 40, 0.62);
    backdrop-filter: blur(18px);
    -webkit-backdrop-filter: blur(18px);
    border: 1px solid rgba(255, 255, 255, 0.14);
    border-radius: 20px;
    padding: 18px 20px;
    margin-bottom: 14px;
}
.kpi-card {
    background: rgba(32, 34, 40, 0.58);
    border: 1px solid rgba(255, 255, 255, 0.12);
    border-radius: 18px;
    padding: 16px 18px;
}
.kpi-title {
    font-size: 11px;
    letter-spacing: 1.4px;
    text-transform: uppercase;
    color: rgba(255, 255, 255, 0.56);
    margin-bottom: 6px;
}
.kpi-number {
    font-size: 32px;
    font-weight: 800;
    line-height: 1.1;
    color: #ffffff;
}
.kpi-sub {
    font-size: 12px;
    color: rgba(255, 255, 255, 0.55);
    margin-top: 4px;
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
.status-pill {
    display: inline-block;
    padding: 3px 10px;
    border-radius: 999px;
    font-size: 11px;
    font-weight: 700;
    letter-spacing: 0.6px;
}
.pill-ok {
    background: rgba(25, 230, 155, 0.16);
    color: #2df4a8;
    border: 1px solid rgba(25, 230, 155, 0.40);
}
.pill-warn {
    background: rgba(255, 196, 0, 0.16);
    color: #ffd54f;
    border: 1px solid rgba(255, 196, 0, 0.42);
}
.pill-crit {
    background: rgba(255, 71, 87, 0.20);
    color: #ff6b7a;
    border: 1px solid rgba(255, 71, 87, 0.50);
}
.pill-unk {
    background: rgba(255, 255, 255, 0.10);
    color: rgba(255, 255, 255, 0.78);
    border: 1px solid rgba(255, 255, 255, 0.22);
}
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


@st.cache_resource(show_spinner="Cargando base de datos...")
def load_db() -> VehicleDatabase:
    return VehicleDatabase()


@st.cache_resource(show_spinner="Cargando modelos (YOLOv8n + HOG/SVM)...")
def load_recognizers() -> tuple[LicensePlateRecognizer, LicensePlateRecognizer, VehicleIdentifier]:
    yolo_rec = LicensePlateRecognizer(use_yolo=True)
    classic_rec = LicensePlateRecognizer(use_yolo=False)
    veh_id = VehicleIdentifier()
    return yolo_rec, classic_rec, veh_id


def _parse_iso_date(value: str, fallback: date) -> date:
    try:
        return date.fromisoformat(str(value)[:10])
    except (ValueError, TypeError):
        return fallback


def _render_kpi(title: str, value: str | int, subtitle: str, accent: str = "#ffffff") -> None:
    st.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-title">{title}</div>
            <div class="kpi-number" style="color:{accent};">{value}</div>
            <div class="kpi-sub">{subtitle}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_monitor_tab(db: VehicleDatabase) -> None:
    vehicles = db.list_vehicles()
    detections = db.list_detections(limit=100)

    evaluated = [(v, evaluate_vehicle_status(v)) for v in vehicles]
    wanted = [v for v, _ in evaluated if bool(v["busqueda_captura"])]
    itv_expired = [v for v, s in evaluated if s.itv_days_left is not None and s.itv_days_left < 0]
    seg_expired = [v for v, s in evaluated if s.seguro_days_left is not None and s.seguro_days_left < 0]
    ok_count = sum(1 for _, s in evaluated if s.level == "OK")
    crit_detections = sum(1 for d in detections if d["nivel_alerta"] == "CRITICA")

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        _render_kpi("Vehículos en BBDD", len(vehicles), f"{ok_count} totalmente en regla", "#3ef9b0")
    with k2:
        _render_kpi(
            "Búsqueda y Captura",
            len(wanted),
            "Requieren intervención inmediata" if wanted else "Sin requisitorias activas",
            "#ff6b7a" if wanted else "#3ef9b0",
        )
    with k3:
        _render_kpi(
            "ITV / Seguro caducados",
            len(itv_expired) + len(seg_expired),
            f"{len(itv_expired)} ITV · {len(seg_expired)} Seguro",
            "#ffd54f" if (itv_expired or seg_expired) else "#3ef9b0",
        )
    with k4:
        _render_kpi(
            "Lecturas registradas",
            len(detections),
            f"{crit_detections} con alerta crítica",
            "#7cc4ff",
        )

    st.markdown("")
    col_alerts, col_recent = st.columns([1.05, 1.45], gap="large")

    with col_alerts:
        st.subheader("🚨 Alertas activas en padrón")
        flagged = [(v, s) for v, s in evaluated if s.level in ("CRITICA", "AVISO")]
        if not flagged:
            st.success("Todos los vehículos registrados están en regla.")
        else:
            for v, s in flagged:
                pill_cls = "pill-crit" if s.level == "CRITICA" else "pill-warn"
                reasons = " · ".join(a.message for a in s.alerts)
                st.markdown(
                    f"""
                    <div class="glass-card" style="padding:14px 16px;">
                        <div class="metric-row" style="margin-bottom:8px;">
                            <span style="font-size:18px;font-weight:800;letter-spacing:1.2px;">{format_plate(v['matricula'])}</span>
                            <span class="status-pill {pill_cls}">{s.badge}</span>
                        </div>
                        <div style="font-size:13px;color:rgba(255,255,255,0.84);margin-bottom:6px;">
                            <b>{v['marca']} {v['modelo']}</b> ({v['color']}) — {v['titular']}
                        </div>
                        <div style="font-size:12px;color:rgba(255,255,255,0.68);">{reasons}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

    with col_recent:
        st.subheader("📡 Últimas lecturas registradas")
        if not detections:
            st.info("Todavía no hay lecturas registradas. Prueba una foto en la pestaña Testing.")
        else:
            level_badge = {
                "OK": "🟢 EN REGLA",
                "AVISO": "🟡 AVISO",
                "CRITICA": "🔴 CRÍTICA",
                "DESCONOCIDO": "⚪ NO REGISTRADO",
            }
            rows = [
                {
                    "Fecha / Hora": d["fecha_hora"],
                    "Matrícula": format_plate(d["matricula"]),
                    "Estado": level_badge.get(d["nivel_alerta"], d["nivel_alerta"]),
                    "Confianza": f"{d['confianza']:.1%}",
                    "Origen": d["origen"],
                    "Alertas": d["alertas_resumen"],
                }
                for d in detections[:15]
            ]
            st.dataframe(rows, width="stretch", hide_index=True)

            # Pequeño gráfico resumen de estado de la BBDD
            st.subheader("Distribución de estado del padrón")
            chart_data = {
                "Estado": ["En regla", "Aviso", "Alerta crítica"],
                "Vehículos": [
                    sum(1 for _, s in evaluated if s.level == "OK"),
                    sum(1 for _, s in evaluated if s.level == "AVISO"),
                    sum(1 for _, s in evaluated if s.level == "CRITICA"),
                ],
            }
            st.bar_chart(chart_data, x="Estado", y="Vehículos", height=220)


def _render_database_tab(db: VehicleDatabase) -> None:
    st.subheader("Base de datos de vehículos")

    f1, f2 = st.columns([1.6, 1.0])
    with f1:
        query = st.text_input(
            "Buscar por matrícula, titular, marca o color",
            placeholder="Ej: 3459, Ferrari, Laura...",
        )
    with f2:
        filter_mode = st.selectbox(
            "Filtrar por situación",
            [
                "Todos",
                "🔴 Búsqueda y captura",
                "🔴 Seguro caducado",
                "🟡 ITV caducada",
                "🟡 Con algún aviso o alerta",
                "🟢 En regla",
            ],
        )

    vehicles = db.list_vehicles()
    filtered_rows: list[dict[str, Any]] = []
    q = query.strip().lower()
    q_norm = normalize_plate(query)

    for v in vehicles:
        status = evaluate_vehicle_status(v)
        if q:
            haystack = f"{v['matricula']} {v['marca']} {v['modelo']} {v['color']} {v['titular']} {v['motivo_alerta']}".lower()
            if q not in haystack and (not q_norm or q_norm not in v["matricula"]):
                continue

        if filter_mode == "🔴 Búsqueda y captura" and not v["busqueda_captura"]:
            continue
        if filter_mode == "🔴 Seguro caducado" and not (status.seguro_days_left is not None and status.seguro_days_left < 0):
            continue
        if filter_mode == "🟡 ITV caducada" and not (status.itv_days_left is not None and status.itv_days_left < 0):
            continue
        if filter_mode == "🟡 Con algún aviso o alerta" and status.level == "OK":
            continue
        if filter_mode == "🟢 En regla" and status.level != "OK":
            continue

        filtered_rows.append(
            {
                "Matrícula": format_plate(v["matricula"]),
                "Estado": status.badge,
                "Búsqueda/Captura": "SÍ" if v["busqueda_captura"] else "No",
                "ITV": v["itv_caducidad"],
                "Seguro": v["seguro_caducidad"],
                "Marca": v["marca"],
                "Modelo": v["modelo"],
                "Color": v["color"],
                "Etiqueta": v["etiqueta_ambiental"],
                "Titular": v["titular"],
                "Motivo / Notas": v["motivo_alerta"] or v["notas"],
            }
        )

    st.dataframe(filtered_rows, width="stretch", hide_index=True)

    st.divider()
    crud_add, crud_edit, crud_del = st.tabs(["➕ Añadir vehículo", "✏️ Editar vehículo", "🗑️ Eliminar vehículo"])

    with crud_add:
        _, form_col, _ = st.columns([0.4, 2.2, 0.4])
        with form_col:
            with st.form("add_vehicle_form", clear_on_submit=True):
                c1, c2, c3, c4 = st.columns(4)
                plate_in = c1.text_input("Matrícula *", placeholder="1234 BCD")
                marca_in = c2.text_input("Marca", placeholder="Seat")
                modelo_in = c3.text_input("Modelo", placeholder="León")
                color_in = c4.text_input("Color", placeholder="Blanco")

                c5, c6, c7, c8 = st.columns(4)
                titular_in = c5.text_input("Titular", placeholder="Nombre y apellidos")
                etiqueta_in = c6.selectbox("Etiqueta ambiental", ETIQUETAS_AMBIENTALES, index=2)
                itv_in = c7.date_input("Caducidad ITV", value=date.today() + timedelta(days=365))
                seg_in = c8.date_input("Caducidad Seguro", value=date.today() + timedelta(days=365))

                c9, c10 = st.columns([1.0, 2.6], vertical_alignment="bottom")
                wanted_in = c9.toggle("🚨 En búsqueda y captura", value=False)
                motivo_in = c10.text_input("Motivo de alerta (si aplica)", placeholder="Ej: Robo denunciado, orden judicial...")
                notas_in = st.text_area("Observaciones / notas", height=76)

                _, btn_col = st.columns([3.0, 1.0])
                submitted = btn_col.form_submit_button("Guardar vehículo", type="primary", width="stretch")
                if submitted:
                    norm = normalize_plate(plate_in)
                    if len(norm) < 4:
                        st.error("Introduce una matrícula válida.")
                    else:
                        db.upsert_vehicle(
                            {
                                "matricula": norm,
                                "marca": marca_in,
                                "modelo": modelo_in,
                                "color": color_in,
                                "titular": titular_in,
                                "etiqueta_ambiental": etiqueta_in,
                                "itv_caducidad": itv_in.isoformat(),
                                "seguro_caducidad": seg_in.isoformat(),
                                "busqueda_captura": wanted_in,
                                "motivo_alerta": motivo_in,
                                "notas": notas_in,
                            }
                        )
                        st.success(f"Vehículo {format_plate(norm)} guardado correctamente.")
                        st.rerun()

    with crud_edit:
        if not vehicles:
            st.info("No hay vehículos registrados para editar.")
        else:
            _, form_col, _ = st.columns([0.4, 2.2, 0.4])
            with form_col:
                plate_options = [v["matricula"] for v in vehicles]
                selected_plate = st.selectbox(
                    "Selecciona matrícula a editar",
                    plate_options,
                    format_func=format_plate,
                )
                current = db.get_vehicle(selected_plate)
                if current is not None:
                    st.markdown(render_eu_plate_html(current["matricula"]), unsafe_allow_html=True)
                    with st.form(f"edit_vehicle_form_{selected_plate}"):
                        c1, c2, c3 = st.columns(3)
                        marca_ed = c1.text_input("Marca", value=current["marca"])
                        modelo_ed = c2.text_input("Modelo", value=current["modelo"])
                        color_ed = c3.text_input("Color", value=current["color"])

                        c4, c5, c6, c7 = st.columns(4)
                        titular_ed = c4.text_input("Titular", value=current["titular"])
                        etq_idx = (
                            ETIQUETAS_AMBIENTALES.index(current["etiqueta_ambiental"])
                            if current["etiqueta_ambiental"] in ETIQUETAS_AMBIENTALES
                            else 2
                        )
                        etiqueta_ed = c5.selectbox("Etiqueta ambiental", ETIQUETAS_AMBIENTALES, index=etq_idx)
                        itv_ed = c6.date_input("Caducidad ITV", value=_parse_iso_date(current["itv_caducidad"], date.today()))
                        seg_ed = c7.date_input("Caducidad Seguro", value=_parse_iso_date(current["seguro_caducidad"], date.today()))

                        c8, c9 = st.columns([1.0, 2.6], vertical_alignment="bottom")
                        wanted_ed = c8.toggle("🚨 En búsqueda y captura", value=bool(current["busqueda_captura"]))
                        motivo_ed = c9.text_input("Motivo de alerta", value=current["motivo_alerta"])
                        notas_ed = st.text_area("Observaciones / notas", value=current["notas"], height=76)

                        _, btn_col = st.columns([3.0, 1.0])
                        save_ed = btn_col.form_submit_button("Actualizar ficha", type="primary", width="stretch")
                        if save_ed:
                            db.upsert_vehicle(
                                {
                                    "matricula": current["matricula"],
                                    "marca": marca_ed,
                                    "modelo": modelo_ed,
                                    "color": color_ed,
                                    "titular": titular_ed,
                                    "etiqueta_ambiental": etiqueta_ed,
                                    "itv_caducidad": itv_ed.isoformat(),
                                    "seguro_caducidad": seg_ed.isoformat(),
                                    "busqueda_captura": wanted_ed,
                                    "motivo_alerta": motivo_ed,
                                    "notas": notas_ed,
                                }
                            )
                            st.success(f"Ficha de {format_plate(current['matricula'])} actualizada.")
                            st.rerun()

    with crud_del:
        if not vehicles:
            st.info("No hay vehículos para eliminar.")
        else:
            _, del_col, _ = st.columns([0.8, 1.4, 0.8])
            with del_col:
                del_plate = st.selectbox(
                    "Matrícula a eliminar",
                    [v["matricula"] for v in vehicles],
                    format_func=format_plate,
                    key="del_plate_select",
                )
                confirm = st.checkbox(f"Confirmo eliminar permanentemente {format_plate(del_plate)}")
                if st.button("Eliminar vehículo", type="secondary", disabled=not confirm, width="stretch"):
                    db.delete_vehicle(del_plate)
                    st.warning(f"Vehículo {format_plate(del_plate)} eliminado.")
                    st.rerun()


def _render_history_tab(db: VehicleDatabase) -> None:
    st.subheader("Historial de detecciones y alertas")
    detections = db.list_detections(limit=500)

    c1, c2, c3 = st.columns([1.4, 1.0, 1.0])
    with c1:
        plate_filter = st.text_input("Filtrar por matrícula", placeholder="Ej: 3435 MNF")
    with c2:
        level_filter = st.multiselect(
            "Nivel de alerta",
            ["CRITICA", "AVISO", "OK", "DESCONOCIDO"],
            default=["CRITICA", "AVISO", "OK", "DESCONOCIDO"],
        )
    with c3:
        st.markdown("<div style='height:26px;'></div>", unsafe_allow_html=True)
        if st.button("Limpiar historial", type="secondary"):
            db.clear_detections()
            st.rerun()

    p_norm = normalize_plate(plate_filter)
    filtered = [
        d for d in detections
        if d["nivel_alerta"] in level_filter
        and (not p_norm or p_norm in d["matricula"])
    ]

    if not filtered:
        st.info("No hay detecciones que coincidan con el filtro actual.")
        return

    level_badge = {
        "OK": "🟢 EN REGLA",
        "AVISO": "🟡 AVISO",
        "CRITICA": "🔴 CRÍTICA",
        "DESCONOCIDO": "⚪ NO REGISTRADO",
    }
    table_rows = [
        {
            "ID": d["id"],
            "Fecha / Hora": d["fecha_hora"],
            "Matrícula": format_plate(d["matricula"]),
            "Nivel": level_badge.get(d["nivel_alerta"], d["nivel_alerta"]),
            "Confianza": f"{d['confianza']:.1%}",
            "Detector": d["detector"],
            "Origen": d["origen"],
            "Marca IA": d["marca_detectada"] or "—",
            "Color IA": d["color_detectado"] or "—",
            "Alertas": d["alertas_resumen"],
        }
        for d in filtered
    ]
    st.dataframe(table_rows, width="stretch", hide_index=True)

    # Exportación a CSV
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=list(table_rows[0].keys()))
    writer.writeheader()
    writer.writerows(table_rows)
    st.download_button(
        label="⬇️ Exportar historial filtrado a CSV",
        data=buf.getvalue().encode("utf-8-sig"),
        file_name="raia_historial_detecciones.csv",
        mime="text/csv",
    )


def main() -> None:
    st.title("🚘 RAIA — Sistema de Control de Vehículos y Matrículas")

    db = load_db()
    yolo_rec, classic_rec, vehicle_id = load_recognizers()

    tab_monitor, tab_db, tab_history, tab_testing = st.tabs(
        ["📊 Monitor", "🗄️ Base de Datos", "🚨 Historial y Alertas", "🧪 Testing"]
    )

    with tab_monitor:
        _render_monitor_tab(db)

    with tab_db:
        _render_database_tab(db)

    with tab_history:
        _render_history_tab(db)

    with tab_testing:
        render_testing_tab(
            project_dir=PROJECT_DIR,
            db=db,
            yolo_rec=yolo_rec,
            classic_rec=classic_rec,
            vehicle_id=vehicle_id,
            ollama_model=OLLAMA_MODEL,
            ollama_endpoint=OLLAMA_ENDPOINT,
        )


if __name__ == "__main__":
    main()
