"""Panel de Control de Vehículos y Matrículas AR — Streamlit (Apple Liquid Glass 2026).

Cuatro vistas conectadas a SQLite (``backend/data/raia_vehiculos.db``):
1. Monitor: KPIs en cristal líquido, espectro del padrón, carrusel de alertas y actividad.
2. Base de Datos: búsqueda instantánea, tabla con distintivos DGT y CRUD completo.
3. Historial y Alertas: auditoría de lecturas con filtros y exportación CSV.
4. Testing: laboratorio paso a paso (YOLOv8n + HOG/SVM + Ollama).

Ejecutar desde la raíz del proyecto:
    streamlit run frontend/streamlit/app.py
"""

from __future__ import annotations

import csv
import html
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
from testing_tab import (
    render_eu_plate_html,
    render_mini_plate_html,
    render_testing_tab,
)

st.set_page_config(
    page_title="RAIA — Control Inteligente de Vehículos",
    page_icon="◈",
    layout="wide",
    initial_sidebar_state="collapsed",
)

CUSTOM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=JetBrains+Mono:wght@500;600;700&display=swap');

:root {
    --lg-surface: linear-gradient(145deg, rgba(255, 255, 255, 0.105) 0%, rgba(255, 255, 255, 0.04) 52%, rgba(255, 255, 255, 0.065) 100%);
    --lg-surface-hover: linear-gradient(145deg, rgba(255, 255, 255, 0.145) 0%, rgba(255, 255, 255, 0.06) 52%, rgba(255, 255, 255, 0.09) 100%);
    --lg-well: rgba(7, 11, 20, 0.58);
    --lg-border: rgba(255, 255, 255, 0.16);
    --lg-border-strong: rgba(255, 255, 255, 0.28);
    --lg-specular: inset 0 1px 0 0 rgba(255, 255, 255, 0.28), inset 1px 0 0 0 rgba(255, 255, 255, 0.08), inset 0 -1px 0 0 rgba(255, 255, 255, 0.04);
    --lg-shadow: 0 20px 44px -12px rgba(0, 0, 0, 0.58), 0 4px 14px rgba(0, 0, 0, 0.28);
    --lg-blur: blur(32px) saturate(190%);

    --txt-primary: #F5F7FA;
    --txt-secondary: rgba(226, 234, 248, 0.68);
    --txt-tertiary: rgba(200, 212, 232, 0.46);

    --c-blue: #2997FF;
    --c-green: #32D74B;
    --c-amber: #FF9F0A;
    --c-red: #FF453A;
    --c-cyan: #5AC8FA;
}

html, body, [class*="css"] {
    font-family: -apple-system, BlinkMacSystemFont, "SF Pro Display", "SF Pro Text", "Inter", system-ui, sans-serif;
    -webkit-font-smoothing: antialiased;
    -moz-osx-font-smoothing: grayscale;
}

/* === LIENZO ESPACIAL PROFUNDO (LUZ AMBIENTAL PARA REFRACCIÓN DEL CRISTAL) === */
.stApp {
    background-color: #060913;
    background-image:
        radial-gradient(960px 560px at 8% -4%, rgba(41, 151, 255, 0.24), transparent 62%),
        radial-gradient(880px 540px at 92% 4%, rgba(120, 86, 255, 0.20), transparent 60%),
        radial-gradient(780px 520px at 50% 52%, rgba(20, 184, 166, 0.10), transparent 65%),
        radial-gradient(900px 500px at 85% 96%, rgba(41, 151, 255, 0.12), transparent 65%),
        linear-gradient(180deg, #080C18 0%, #050811 55%, #070B16 100%);
    background-attachment: fixed;
    color: var(--txt-primary);
}

.block-container, [data-testid="stMainBlockContainer"] {
    max-width: 1400px !important;
    padding-top: 1.35rem !important;
    padding-bottom: 3.5rem !important;
}

/* Eliminar decoración sobrante de Streamlit ("Deploy", menú, footer) */
header[data-testid="stHeader"] {
    background: transparent !important;
    height: 0 !important;
    min-height: 0 !important;
    pointer-events: none;
}
[data-testid="stToolbar"],
[data-testid="stAppDeployButton"],
[data-testid="stMainMenu"],
footer {
    display: none !important;
}

/* === BARRA SUPERIOR LIQUID GLASS === */
.lg-topbar {
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 20px;
    padding: 18px 24px;
    margin-bottom: 18px;
    border-radius: 24px;
    background: linear-gradient(135deg, rgba(255, 255, 255, 0.12) 0%, rgba(255, 255, 255, 0.045) 55%, rgba(255, 255, 255, 0.075) 100%);
    backdrop-filter: var(--lg-blur);
    -webkit-backdrop-filter: var(--lg-blur);
    border: 1px solid rgba(255, 255, 255, 0.19);
    box-shadow: var(--lg-specular), var(--lg-shadow);
}
.lg-brand {
    display: flex;
    align-items: center;
    gap: 16px;
}
.lg-emblem {
    width: 46px;
    height: 46px;
    border-radius: 14px;
    display: flex;
    align-items: center;
    justify-content: center;
    background: linear-gradient(145deg, rgba(41, 151, 255, 0.34) 0%, rgba(90, 200, 250, 0.14) 100%);
    border: 1px solid rgba(255, 255, 255, 0.30);
    box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.45), 0 8px 20px rgba(41, 151, 255, 0.26);
    flex-shrink: 0;
}
.lg-eyebrow {
    font-size: 11px;
    font-weight: 600;
    letter-spacing: 0.09em;
    text-transform: uppercase;
    color: rgba(140, 198, 255, 0.88);
    margin-bottom: 2px;
}
.lg-title {
    margin: 0;
    font-size: 25px;
    font-weight: 700;
    letter-spacing: -0.028em;
    color: #FFFFFF;
    line-height: 1.15;
}
.lg-status-cluster {
    display: flex;
    align-items: center;
    gap: 9px;
    flex-wrap: wrap;
}
.lg-chip {
    display: inline-flex;
    align-items: center;
    gap: 7px;
    padding: 7px 14px;
    border-radius: 999px;
    background: rgba(255, 255, 255, 0.075);
    border: 1px solid rgba(255, 255, 255, 0.15);
    box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.20);
    color: var(--txt-secondary);
    font-size: 12.5px;
    font-weight: 500;
    font-variant-numeric: tabular-nums;
}
.lg-chip strong { color: #FFFFFF; font-weight: 700; }
.lg-chip-alert {
    background: linear-gradient(135deg, rgba(255, 69, 58, 0.22), rgba(255, 69, 58, 0.10));
    border-color: rgba(255, 105, 97, 0.42);
    color: #FFD1CE;
}
.lg-chip-alert strong { color: #FFFFFF; }

.dot { width: 7px; height: 7px; border-radius: 50%; display: inline-block; flex-shrink: 0; }
.dot-green { background: var(--c-green); box-shadow: 0 0 8px rgba(50, 215, 75, 0.75); }
.dot-red { background: var(--c-red); box-shadow: 0 0 8px rgba(255, 69, 58, 0.80); }
.dot-orange { background: var(--c-amber); box-shadow: 0 0 8px rgba(255, 159, 10, 0.75); }
.dot-gray { background: rgba(255, 255, 255, 0.45); }

/* === PESTAÑAS LIQUID GLASS CAPSULE (STREAMLIT 1.66 REACT ARIA) === */
div[data-testid="stTabs"] [role="tablist"] {
    display: inline-flex !important;
    width: fit-content !important;
    gap: 5px !important;
    padding: 5px !important;
    margin-bottom: 14px !important;
    border-radius: 999px !important;
    background: linear-gradient(135deg, rgba(255, 255, 255, 0.095), rgba(255, 255, 255, 0.04)) !important;
    backdrop-filter: blur(28px) saturate(190%) !important;
    -webkit-backdrop-filter: blur(28px) saturate(190%) !important;
    border: 1px solid rgba(255, 255, 255, 0.16) !important;
    box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.24), 0 10px 26px rgba(0, 0, 0, 0.34) !important;
}
div[data-testid="stTabs"] [role="tablist"]::before,
div[data-testid="stTabs"] [role="tablist"]::after,
div[data-testid="stTabs"] .react-aria-SelectionIndicator {
    display: none !important;
    opacity: 0 !important;
    height: 0 !important;
    border: none !important;
}
div[data-testid="stTab"][role="tab"] {
    border-radius: 999px !important;
    padding: 8px 22px !important;
    min-height: 36px !important;
    height: auto !important;
    margin: 0 !important;
    border: 1px solid transparent !important;
    background: transparent !important;
    color: var(--txt-secondary) !important;
    cursor: pointer !important;
    transition: all 0.20s cubic-bezier(0.22, 1, 0.36, 1) !important;
}
div[data-testid="stTab"][role="tab"] p {
    font-size: 13.5px !important;
    font-weight: 600 !important;
    letter-spacing: -0.01em !important;
    margin: 0 !important;
    color: inherit !important;
}
div[data-testid="stTab"][role="tab"]:hover {
    color: #FFFFFF !important;
    background: rgba(255, 255, 255, 0.065) !important;
}
div[data-testid="stTab"][role="tab"][aria-selected="true"] {
    color: #FFFFFF !important;
    background: linear-gradient(180deg, rgba(255, 255, 255, 0.24) 0%, rgba(255, 255, 255, 0.11) 100%) !important;
    border: 1px solid rgba(255, 255, 255, 0.30) !important;
    box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.44), 0 4px 14px rgba(0, 0, 0, 0.34) !important;
}

/* === SUPERFICIES LIQUID GLASS Y TARJETAS KPI === */
.lg-card {
    background: var(--lg-surface);
    backdrop-filter: var(--lg-blur);
    -webkit-backdrop-filter: var(--lg-blur);
    border: 1px solid var(--lg-border);
    box-shadow: var(--lg-specular), var(--lg-shadow);
    border-radius: 22px;
    padding: 22px 24px;
    margin-bottom: 14px;
}
.lg-twin-card {
    height: 545px;
    box-sizing: border-box;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
}

.kpi-glass {
    position: relative;
    background: var(--lg-surface);
    backdrop-filter: var(--lg-blur);
    -webkit-backdrop-filter: var(--lg-blur);
    border: 1px solid var(--lg-border);
    box-shadow: var(--lg-specular), var(--lg-shadow);
    border-radius: 20px;
    padding: 18px 20px;
    transition: transform 0.22s cubic-bezier(0.22, 1, 0.36, 1), border-color 0.22s ease, background 0.22s ease;
}
.kpi-glass:hover {
    transform: translateY(-3px);
    background: var(--lg-surface-hover);
    border-color: var(--lg-border-strong);
}
.kpi-glass-crit {
    background: linear-gradient(145deg, rgba(255, 69, 58, 0.16) 0%, rgba(255, 255, 255, 0.04) 60%, rgba(255, 69, 58, 0.08) 100%);
    border-color: rgba(255, 105, 97, 0.30);
}
.kpi-glass-warn {
    background: linear-gradient(145deg, rgba(255, 159, 10, 0.15) 0%, rgba(255, 255, 255, 0.04) 60%, rgba(255, 159, 10, 0.07) 100%);
    border-color: rgba(255, 185, 70, 0.28);
}
.kpi-head {
    display: flex;
    justify-content: space-between;
    align-items: center;
    margin-bottom: 10px;
}
.kpi-label {
    font-size: 12.5px;
    font-weight: 600;
    color: var(--txt-secondary);
    letter-spacing: -0.005em;
}
.kpi-icon-orb {
    width: 32px;
    height: 32px;
    border-radius: 10px;
    display: flex;
    align-items: center;
    justify-content: center;
    background: rgba(255, 255, 255, 0.08);
    border: 1px solid rgba(255, 255, 255, 0.16);
    box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.25);
}
.kpi-num {
    font-size: 36px;
    font-weight: 700;
    letter-spacing: -0.035em;
    line-height: 1.05;
    font-variant-numeric: tabular-nums;
    color: #FFFFFF;
}
.kpi-foot {
    font-size: 12.5px;
    color: var(--txt-tertiary);
    margin-top: 7px;
}

/* === BARRA DE ESPECTRO LIQUID GLASS (SALUD DEL PADRÓN) === */
.spectrum-card {
    background: var(--lg-surface);
    backdrop-filter: var(--lg-blur);
    -webkit-backdrop-filter: var(--lg-blur);
    border: 1px solid var(--lg-border);
    box-shadow: var(--lg-specular), var(--lg-shadow);
    border-radius: 20px;
    padding: 16px 22px;
    margin: 16px 0 22px 0;
}
.spectrum-head {
    display: flex;
    justify-content: space-between;
    align-items: baseline;
    margin-bottom: 11px;
}
.spectrum-title { font-size: 14px; font-weight: 600; color: #FFFFFF; }
.spectrum-meta { font-size: 12.5px; color: var(--txt-secondary); font-variant-numeric: tabular-nums; }
.spectrum-track {
    display: flex;
    height: 10px;
    border-radius: 999px;
    padding: 1px;
    background: rgba(5, 8, 16, 0.55);
    border: 1px solid rgba(255, 255, 255, 0.10);
    gap: 4px;
    overflow: hidden;
}
.seg-green {
    border-radius: 999px;
    background: linear-gradient(90deg, #28CD41, #4AE868);
    box-shadow: 0 0 12px rgba(50, 215, 75, 0.45), inset 0 1px 0 rgba(255, 255, 255, 0.45);
}
.seg-amber {
    border-radius: 999px;
    background: linear-gradient(90deg, #FF9500, #FFBF3F);
    box-shadow: 0 0 12px rgba(255, 159, 10, 0.45), inset 0 1px 0 rgba(255, 255, 255, 0.45);
}
.seg-red {
    border-radius: 999px;
    background: linear-gradient(90deg, #FF3B30, #FF6961);
    box-shadow: 0 0 12px rgba(255, 69, 58, 0.50), inset 0 1px 0 rgba(255, 255, 255, 0.45);
}
.spectrum-legend {
    display: flex;
    gap: 22px;
    margin-top: 11px;
    font-size: 12.5px;
    color: var(--txt-secondary);
}
.spectrum-legend span { display: inline-flex; align-items: center; gap: 7px; }

/* === CARRUSEL HORIZONTAL LIQUID GLASS (SIN FLECHAS DE SCROLL WINDOWS) === */
.section-heading {
    font-size: 17px;
    font-weight: 700;
    letter-spacing: -0.02em;
    color: #FFFFFF;
    margin: 4px 0 12px 0;
}
.alerts-carousel {
    display: flex;
    flex-direction: row;
    gap: 14px;
    overflow-x: auto;
    scroll-snap-type: x mandatory;
    padding: 4px 2px 12px 2px;
    margin-bottom: 16px;
}
.alerts-carousel::-webkit-scrollbar { height: 5px; }
.alerts-carousel::-webkit-scrollbar-button { display: none; width: 0; height: 0; }
.alerts-carousel::-webkit-scrollbar-track { background: rgba(255, 255, 255, 0.04); border-radius: 999px; }
.alerts-carousel::-webkit-scrollbar-thumb {
    background: rgba(255, 255, 255, 0.22);
    border-radius: 999px;
}
.alert-glass-card {
    flex: 1 0 calc(25% - 11px);
    min-width: 286px;
    max-width: 360px;
    scroll-snap-align: start;
    background: var(--lg-surface);
    backdrop-filter: var(--lg-blur);
    -webkit-backdrop-filter: var(--lg-blur);
    border: 1px solid var(--lg-border);
    box-shadow: var(--lg-specular), var(--lg-shadow);
    border-radius: 20px;
    padding: 16px 18px;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
    gap: 10px;
    transition: transform 0.20s cubic-bezier(0.22, 1, 0.36, 1), border-color 0.20s ease;
}
.alert-glass-card:hover {
    transform: translateY(-3px);
    border-color: var(--lg-border-strong);
}
.alert-glass-crit {
    background: linear-gradient(155deg, rgba(255, 69, 58, 0.14) 0%, rgba(255, 255, 255, 0.045) 55%, rgba(255, 255, 255, 0.06) 100%);
    border-color: rgba(255, 105, 97, 0.28);
}
.alert-glass-warn {
    background: linear-gradient(155deg, rgba(255, 159, 10, 0.13) 0%, rgba(255, 255, 255, 0.045) 55%, rgba(255, 255, 255, 0.06) 100%);
    border-color: rgba(255, 185, 70, 0.26);
}
.notif-top {
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 8px;
    margin-bottom: 8px;
}
.alert-veh-title { font-size: 14px; font-weight: 600; color: #FFFFFF; line-height: 1.3; }
.alert-veh-owner { font-size: 12.5px; color: var(--txt-secondary); margin-top: 2px; }
.alert-veh-reason {
    font-size: 12px;
    color: rgba(235, 242, 252, 0.76);
    line-height: 1.45;
    padding-top: 9px;
    border-top: 1px solid rgba(255, 255, 255, 0.10);
}

/* === MINI PLACA Y PLACA EUROPEA GRANDE === */
.mini-plate {
    display: inline-flex;
    align-items: center;
    overflow: hidden;
    border-radius: 6px;
    border: 1px solid rgba(255, 255, 255, 0.34);
    background: linear-gradient(180deg, #FFFFFF 0%, #ECEFF4 100%);
    height: 26px;
    box-shadow: 0 2px 8px rgba(0, 0, 0, 0.25);
    vertical-align: middle;
}
.mini-plate-e {
    background: #0A3A9C;
    color: #FFFFFF;
    font-weight: 800;
    font-size: 9.5px;
    padding: 0 6px;
    height: 100%;
    display: flex;
    align-items: center;
}
.mini-plate-num {
    color: #0E1117;
    font-family: "JetBrains Mono", monospace;
    font-weight: 700;
    font-size: 12.5px;
    letter-spacing: 0.7px;
    padding: 0 9px;
    white-space: nowrap;
}

.eu-plate {
    display: flex;
    align-items: stretch;
    border-radius: 12px;
    overflow: hidden;
    border: 1.5px solid rgba(255, 255, 255, 0.55);
    background: linear-gradient(180deg, #FFFFFF 0%, #EEF1F6 100%);
    width: 100%;
    max-width: 282px;
    height: 62px;
    margin: 0 auto 16px auto;
    box-shadow: 0 10px 26px rgba(0, 0, 0, 0.36);
}
.eu-strip {
    background: linear-gradient(180deg, #0D43B3 0%, #082F82 100%);
    color: #FFFFFF;
    width: 34px;
    flex-shrink: 0;
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: space-between;
    padding: 5px 0;
    font-weight: 800;
    font-size: 13px;
    line-height: 1;
}
.eu-stars { display: flex; align-items: center; justify-content: center; width: 22px; height: 22px; }
.eu-number {
    flex: 1;
    display: flex;
    align-items: center;
    justify-content: center;
    color: #0F1218;
    font-size: 29px;
    font-weight: 800;
    letter-spacing: 2px;
    font-variant-numeric: tabular-nums;
}

/* === TABLAS NATIVAS LIQUID GLASS === */
.lg-table-shell {
    background: var(--lg-surface);
    backdrop-filter: var(--lg-blur);
    -webkit-backdrop-filter: var(--lg-blur);
    border: 1px solid var(--lg-border);
    box-shadow: var(--lg-specular), var(--lg-shadow);
    border-radius: 22px;
    overflow: hidden;
    margin-bottom: 16px;
}
.lg-table-scroll {
    max-height: 480px;
    overflow-y: auto;
    overflow-x: auto;
}
.lg-table-scroll::-webkit-scrollbar { width: 6px; height: 6px; }
.lg-table-scroll::-webkit-scrollbar-button { display: none; }
.lg-table-scroll::-webkit-scrollbar-thumb { background: rgba(255, 255, 255, 0.20); border-radius: 999px; }

.lg-table {
    width: 100%;
    border-collapse: collapse;
    border: none !important;
    font-size: 13.5px;
    color: var(--txt-primary);
}
.lg-table th,
.lg-table td {
    border-left: none !important;
    border-right: none !important;
    border-top: none !important;
}
.lg-table thead th {
    position: sticky;
    top: 0;
    z-index: 2;
    text-align: left;
    padding: 13px 18px;
    font-size: 11px;
    font-weight: 700;
    letter-spacing: 0.07em;
    text-transform: uppercase;
    color: var(--txt-secondary);
    background: rgba(13, 19, 34, 0.82);
    backdrop-filter: blur(20px);
    border-bottom: 1px solid rgba(255, 255, 255, 0.12) !important;
    white-space: nowrap;
}
.lg-table tbody tr {
    border: none !important;
    border-bottom: 1px solid rgba(255, 255, 255, 0.065) !important;
    transition: background 0.15s ease;
}
.lg-table tbody tr:last-child { border-bottom: none !important; }
.lg-table tbody tr:last-child td { border-bottom: none !important; }
.lg-table tbody tr:hover {
    background: rgba(255, 255, 255, 0.055);
}
.lg-table td {
    padding: 12px 18px;
    vertical-align: middle;
    border-bottom: 1px solid rgba(255, 255, 255, 0.06) !important;
}
.mono-cell {
    font-family: "JetBrains Mono", monospace;
    font-size: 12.5px;
    color: var(--txt-secondary);
    font-variant-numeric: tabular-nums;
    white-space: nowrap;
}
.tbl-bar-wrap {
    display: flex;
    align-items: center;
    gap: 9px;
    min-width: 125px;
}
.tbl-bar-track {
    flex: 1;
    height: 6px;
    border-radius: 999px;
    background: rgba(255, 255, 255, 0.11);
    overflow: hidden;
}
.tbl-bar-fill {
    height: 100%;
    border-radius: 999px;
    background: linear-gradient(90deg, #2997FF, #5AC8FA);
    box-shadow: 0 0 8px rgba(41, 151, 255, 0.55);
}
.tbl-bar-num {
    font-family: "JetBrains Mono", monospace;
    font-size: 12px;
    font-weight: 600;
    color: #FFFFFF;
    min-width: 42px;
    text-align: right;
}

/* Distintivos ambientales DGT */
.dgt-tag {
    display: inline-flex;
    align-items: center;
    justify-content: center;
    padding: 3px 9px;
    border-radius: 999px;
    font-size: 11px;
    font-weight: 700;
    letter-spacing: 0.03em;
}
.dgt-0 { background: rgba(41, 151, 255, 0.22); color: #7CC4FF; border: 1px solid rgba(41, 151, 255, 0.45); }
.dgt-eco { background: linear-gradient(135deg, rgba(41,151,255,0.22), rgba(50,215,75,0.22)); color: #7CF2B8; border: 1px solid rgba(76, 217, 150, 0.45); }
.dgt-c { background: rgba(50, 215, 75, 0.18); color: #63E87B; border: 1px solid rgba(50, 215, 75, 0.40); }
.dgt-b { background: rgba(255, 214, 10, 0.18); color: #FFE055; border: 1px solid rgba(255, 214, 10, 0.40); }
.dgt-none { background: rgba(255, 255, 255, 0.08); color: var(--txt-secondary); border: 1px solid rgba(255, 255, 255, 0.16); }

.origin-chip {
    display: inline-block;
    padding: 3px 9px;
    border-radius: 8px;
    background: rgba(255, 255, 255, 0.07);
    border: 1px solid rgba(255, 255, 255, 0.12);
    font-size: 12px;
    color: var(--txt-secondary);
    white-space: nowrap;
}

/* === PILLS DE ESTADO Y COMPONENTES DE TESTING === */
.status-pill {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    padding: 4px 11px;
    border-radius: 999px;
    font-size: 11.5px;
    font-weight: 600;
    white-space: nowrap;
}
.pill-ok {
    background: rgba(50, 215, 75, 0.15);
    color: #5CE873;
    border: 1px solid rgba(50, 215, 75, 0.34);
}
.pill-warn {
    background: rgba(255, 159, 10, 0.16);
    color: #FFC457;
    border: 1px solid rgba(255, 159, 10, 0.36);
}
.pill-crit {
    background: rgba(255, 69, 58, 0.18);
    color: #FF827A;
    border: 1px solid rgba(255, 69, 58, 0.42);
}
.pill-unk {
    background: rgba(255, 255, 255, 0.08);
    color: var(--txt-secondary);
    border: 1px solid rgba(255, 255, 255, 0.16);
}

.metric-label {
    font-size: 11px;
    font-weight: 700;
    letter-spacing: 0.07em;
    text-transform: uppercase;
    color: var(--txt-secondary);
    margin-bottom: 4px;
}
.metric-row { display: flex; justify-content: space-between; align-items: center; margin-bottom: 7px; }
.metric-value { font-size: 15px; font-weight: 600; color: #FFFFFF; }
.conf-badge { font-size: 12.5px; font-weight: 700; color: #5CE873; font-variant-numeric: tabular-nums; }
.conf-track {
    width: 100%;
    height: 8px;
    border-radius: 999px;
    background: rgba(5, 8, 16, 0.55);
    border: 1px solid rgba(255, 255, 255, 0.10);
    overflow: hidden;
    margin-bottom: 14px;
}
.conf-fill {
    height: 100%;
    border-radius: 999px;
    background: linear-gradient(90deg, #2997FF 0%, #32D74B 100%);
    box-shadow: 0 0 12px rgba(50, 215, 75, 0.45);
}

.lg-mini-grid {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 10px;
    margin-top: 6px;
}
.lg-mini-cell {
    padding: 11px 13px;
    border-radius: 14px;
    background: rgba(7, 11, 20, 0.42);
    border: 1px solid rgba(255, 255, 255, 0.10);
}
.lg-subpanel {
    padding: 14px 16px;
    border-radius: 16px;
    background: rgba(7, 11, 20, 0.46);
    border: 1px solid rgba(255, 255, 255, 0.12);
}
.lg-alert-list {
    margin: 6px 0 0 18px;
    padding: 0;
    font-size: 13px;
    color: rgba(245, 247, 250, 0.90);
    line-height: 1.45;
}
.lg-alert-list li { margin-bottom: 3px; }
.lg-status-note { margin-top: 4px; font-size: 13px; color: var(--txt-secondary); }
.lg-db-meta {
    display: flex;
    flex-direction: column;
    gap: 2px;
    margin-top: 9px;
    padding-top: 8px;
    border-top: 1px solid rgba(255, 255, 255, 0.08);
    font-size: 12px;
    color: var(--txt-secondary);
}
.lg-photo-stage {
    flex: 1;
    width: 100%;
    min-height: 0;
    display: flex;
    align-items: center;
    justify-content: center;
    border-radius: 15px;
    background: rgba(5, 8, 15, 0.55);
    border: 1px solid rgba(255, 255, 255, 0.10);
    padding: 10px;
    overflow: hidden;
}
.lg-photo-stage img {
    max-height: 445px;
    max-width: 100%;
    width: auto;
    height: auto;
    border-radius: 10px;
    object-fit: contain;
    display: block;
}
.lg-photo-caption {
    width: 100%;
    display: flex;
    justify-content: space-between;
    align-items: center;
    margin-top: 10px;
    font-size: 12px;
    color: var(--txt-secondary);
}
.lg-char-pill {
    display: flex;
    justify-content: center;
    align-items: center;
    gap: 6px;
    margin: 6px 0 12px 0;
    padding: 6px 8px;
    border-radius: 10px;
    background: rgba(255, 255, 255, 0.07);
    border: 1px solid rgba(255, 255, 255, 0.14);
    font-size: 13px;
}
.lg-char-pill b { color: #FFFFFF; font-weight: 700; }
.lg-char-pill span { color: var(--txt-secondary); font-size: 12px; font-variant-numeric: tabular-nums; }

/* === CONTENEDORES, FORMULARIOS E INPUTS REACT ARIA (STREAMLIT 1.66) === */
div[data-testid="stForm"],
div[data-testid="stVerticalBlockBorderWrapper"],
div[data-testid="stVerticalBlock"]:has(> [data-testid="stElementContainer"] .lg-panel-marker),
div[data-testid="stExpander"] {
    background: var(--lg-surface) !important;
    backdrop-filter: var(--lg-blur) !important;
    -webkit-backdrop-filter: var(--lg-blur) !important;
    border: 1px solid var(--lg-border) !important;
    box-shadow: var(--lg-specular), var(--lg-shadow) !important;
    border-radius: 22px !important;
}
div[data-testid="stForm"] { padding: 24px 26px !important; }
div[data-testid="stExpanderDetails"] { padding: 12px 22px 22px 22px !important; }
div[data-testid="stElementContainer"]:has(.lg-panel-marker) {
    display: none !important;
    margin: 0 !important;
    height: 0 !important;
}

/* Todos los campos de entrada en Streamlit 1.66 (selectores exactos verificados en DOM) */
[data-testid="stTextInputRootElement"],
[data-testid="stSelectbox"] div[role="group"],
[data-testid="stDateInputField"],
[data-testid="stMultiSelect"] div[data-rac][role="group"],
[data-testid="stTextAreaRootElement"] {
    background: var(--lg-well) !important;
    border: 1px solid rgba(255, 255, 255, 0.22) !important;
    border-radius: 13px !important;
    box-shadow: inset 0 2px 5px rgba(0, 0, 0, 0.42), 0 1px 0 rgba(255, 255, 255, 0.08) !important;
    transition: border-color 0.18s ease, box-shadow 0.18s ease, background 0.18s ease !important;
}
/* Limpiar bordes internos duplicados en DateInput, TextArea y MultiSelect */
[data-testid="stDateInputField"] [role="group"],
[data-testid="stMultiSelect"] span[role="group"],
[data-testid="stTextAreaRootElement"] textarea {
    border: none !important;
    box-shadow: none !important;
    background: transparent !important;
}
[data-testid="stTextInputRootElement"] input,
[data-testid="stSelectbox"] div[role="group"] input,
[data-testid="stDateInputField"] input {
    background: transparent !important;
    border: none !important;
    color: #FFFFFF !important;
}
[data-testid="stTextInputRootElement"]:hover,
[data-testid="stSelectbox"] div[role="group"]:hover,
[data-testid="stDateInputField"]:hover,
[data-testid="stMultiSelect"] div[data-rac][role="group"]:hover,
[data-testid="stTextAreaRootElement"]:hover {
    border-color: rgba(255, 255, 255, 0.38) !important;
    background: rgba(12, 18, 32, 0.72) !important;
}
[data-testid="stTextInputRootElement"]:focus-within,
[data-testid="stSelectbox"] div[role="group"]:focus-within,
[data-testid="stDateInputField"]:focus-within,
[data-testid="stMultiSelect"] div[data-rac][role="group"]:focus-within,
[data-testid="stTextAreaRootElement"]:focus-within {
    border-color: rgba(82, 170, 255, 0.92) !important;
    box-shadow: 0 0 0 3.5px rgba(41, 151, 255, 0.28), inset 0 1px 3px rgba(0, 0, 0, 0.35) !important;
}

/* Tags translúcidos Liquid Glass dentro de MultiSelect */
[data-testid="stMultiSelect"] span[data-tag] {
    background: linear-gradient(135deg, rgba(41, 151, 255, 0.26), rgba(90, 200, 250, 0.14)) !important;
    border: 1px solid rgba(120, 195, 255, 0.42) !important;
    box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.25) !important;
    color: #EAF4FF !important;
    border-radius: 999px !important;
    padding: 2px 10px !important;
    font-size: 12px !important;
    font-weight: 600 !important;
}

/* Radio horizontal en una sola línea limpia */
[data-testid="stRadio"] [role="radiogroup"] {
    gap: 12px !important;
}

label, div[data-testid="stWidgetLabel"] p {
    font-size: 12.5px !important;
    font-weight: 600 !important;
    color: var(--txt-secondary) !important;
    letter-spacing: 0.01em !important;
}

/* Botones Liquid Glass Cobalt (Primarios) y Translúcidos (Secundarios) */
[data-testid="stBaseButton-primary"],
[data-testid="stBaseButton-primaryFormSubmit"],
[data-testid="stDownloadButton"] button {
    background: linear-gradient(180deg, #3DA2FF 0%, #147CE5 100%) !important;
    color: #FFFFFF !important;
    font-weight: 600 !important;
    font-size: 13.5px !important;
    border: 1px solid rgba(255, 255, 255, 0.34) !important;
    border-radius: 13px !important;
    box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.44), 0 8px 22px -4px rgba(20, 124, 229, 0.55) !important;
    padding: 0.52rem 1.25rem !important;
    transition: transform 0.16s ease, filter 0.16s ease !important;
}
[data-testid="stBaseButton-primary"]:hover,
[data-testid="stBaseButton-primaryFormSubmit"]:hover,
[data-testid="stDownloadButton"] button:hover {
    filter: brightness(1.09) !important;
    transform: translateY(-1px) !important;
}
[data-testid="stBaseButton-secondary"] {
    background: rgba(255, 255, 255, 0.08) !important;
    backdrop-filter: blur(18px) !important;
    color: #FFFFFF !important;
    border: 1px solid rgba(255, 255, 255, 0.18) !important;
    box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.22) !important;
    border-radius: 13px !important;
    font-weight: 600 !important;
}
[data-testid="stBaseButton-secondary"]:hover {
    background: rgba(255, 255, 255, 0.14) !important;
    border-color: rgba(255, 255, 255, 0.30) !important;
}

div[data-testid="stAlert"] {
    background: var(--lg-surface) !important;
    backdrop-filter: var(--lg-blur) !important;
    border: 1px solid var(--lg-border) !important;
    border-radius: 16px !important;
}
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

# Iconos vectoriales monocromo minimalistas estilo SF Symbols
SVG_CAR = '<svg width="17" height="17" viewBox="0 0 24 24" fill="none" stroke="#8CC8FF" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M14 16H9m10 0h3v-3.15a1 1 0 0 0-.84-.99L16 11l-2.7-3.6a1 1 0 0 0-.8-.4H5.24a2 2 0 0 0-1.8 1.1l-.8 1.63A6 6 0 0 0 2 12.42V16h2"/><circle cx="6.5" cy="16.5" r="2.5"/><circle cx="16.5" cy="16.5" r="2.5"/></svg>'
SVG_SHIELD_ALERT = '<svg width="17" height="17" viewBox="0 0 24 24" fill="none" stroke="#FF827A" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"/><line x1="12" y1="8" x2="12" y2="12"/><line x1="12" y1="16" x2="12.01" y2="16"/></svg>'
SVG_DOC_CLOCK = '<svg width="17" height="17" viewBox="0 0 24 24" fill="none" stroke="#FFC457" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="10"/><polyline points="12 6 12 12 16 14"/></svg>'
SVG_WAVE = '<svg width="17" height="17" viewBox="0 0 24 24" fill="none" stroke="#63E87B" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><polyline points="22 12 18 12 15 21 9 3 6 12 2 12"/></svg>'
SVG_LENS = '<svg width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="#FFFFFF" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M3 7V5a2 2 0 0 1 2-2h2"/><path d="M17 3h2a2 2 0 0 1 2 2v2"/><path d="M21 17v2a2 2 0 0 1-2 2h-2"/><path d="M7 21H5a2 2 0 0 1-2-2v-2"/><rect x="7" y="9" width="10" height="6" rx="1.5"/></svg>'


def _esc(val: Any) -> str:
    return html.escape(str(val if val is not None else ""))


@st.cache_resource(show_spinner="Inicializando base de datos...")
def load_db() -> VehicleDatabase:
    return VehicleDatabase()


@st.cache_resource(show_spinner="Cargando motores de visión...")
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


def _clean_status_label(level: str) -> str:
    return {
        "OK": "En regla",
        "AVISO": "Aviso",
        "CRITICA": "Crítica",
        "DESCONOCIDO": "No registrado",
    }.get(level, level)


def _status_pill_html(level: str, custom_text: str | None = None) -> str:
    p_cls = {"OK": "pill-ok", "AVISO": "pill-warn", "CRITICA": "pill-crit"}.get(level, "pill-unk")
    d_cls = {"OK": "dot-green", "AVISO": "dot-orange", "CRITICA": "dot-red"}.get(level, "dot-gray")
    txt = _esc(custom_text or _clean_status_label(level))
    return f'<span class="status-pill {p_cls}"><i class="dot {d_cls}"></i>{txt}</span>'


def _dgt_badge_html(tag: str) -> str:
    norm = (tag or "").strip().upper()
    cls = {
        "0": "dgt-0",
        "ECO": "dgt-eco",
        "C": "dgt-c",
        "B": "dgt-b",
    }.get(norm, "dgt-none")
    label = _esc(tag or "Sin etiqueta")
    return f'<span class="dgt-tag {cls}">{label}</span>'


def _render_kpi(
    title: str,
    value: str | int,
    subtitle: str,
    svg_icon: str,
    tone: str = "neutral",
    num_color: str = "#FFFFFF",
) -> None:
    extra_cls = "kpi-glass-crit" if tone == "crit" else ("kpi-glass-warn" if tone == "warn" else "")
    kpi_html = (
        f'<div class="kpi-glass {extra_cls}">'
        '<div class="kpi-head">'
        f'<span class="kpi-label">{_esc(title)}</span>'
        f'<span class="kpi-icon-orb">{svg_icon}</span>'
        "</div>"
        f'<div class="kpi-num" style="color:{num_color};">{_esc(value)}</div>'
        f'<div class="kpi-foot">{_esc(subtitle)}</div>'
        "</div>"
    )
    st.markdown(kpi_html, unsafe_allow_html=True)


def _render_topbar(db: VehicleDatabase) -> None:
    vehicles = db.list_vehicles()
    detections = db.list_detections(limit=500)
    wanted_n = sum(1 for v in vehicles if bool(v["busqueda_captura"]))

    wanted_chip = (
        f'<span class="lg-chip lg-chip-alert"><span class="dot dot-red"></span><strong>{wanted_n}</strong> en búsqueda y captura</span>'
        if wanted_n > 0
        else '<span class="lg-chip"><span class="dot dot-green"></span>Sin requisitorias</span>'
    )

    topbar_html = (
        '<div class="lg-topbar">'
        '<div class="lg-brand">'
        f'<div class="lg-emblem">{SVG_LENS}</div>'
        "<div>"
        '<div class="lg-eyebrow">RAIA Vision · Unidad de Control Vehicular</div>'
        '<h1 class="lg-title">Control de Matrículas</h1>'
        "</div>"
        "</div>"
        '<div class="lg-status-cluster">'
        '<span class="lg-chip"><span class="dot dot-green"></span>SQLite en línea</span>'
        f'<span class="lg-chip"><strong>{len(vehicles)}</strong> vehículos</span>'
        f'<span class="lg-chip"><strong>{len(detections)}</strong> lecturas</span>'
        f"{wanted_chip}"
        "</div>"
        "</div>"
    )
    st.markdown(topbar_html, unsafe_allow_html=True)


def _render_monitor_tab(db: VehicleDatabase) -> None:
    vehicles = db.list_vehicles()
    detections = db.list_detections(limit=100)

    evaluated = [(v, evaluate_vehicle_status(v)) for v in vehicles]
    wanted = [v for v, _ in evaluated if bool(v["busqueda_captura"])]
    itv_expired = [v for v, s in evaluated if s.itv_days_left is not None and s.itv_days_left < 0]
    seg_expired = [v for v, s in evaluated if s.seguro_days_left is not None and s.seguro_days_left < 0]
    ok_count = sum(1 for _, s in evaluated if s.level == "OK")
    warn_count = sum(1 for _, s in evaluated if s.level == "AVISO")
    crit_count = sum(1 for _, s in evaluated if s.level == "CRITICA")
    crit_detections = sum(1 for d in detections if d["nivel_alerta"] == "CRITICA")

    k1, k2, k3, k4 = st.columns(4, gap="medium")
    with k1:
        _render_kpi(
            "Vehículos en padrón",
            len(vehicles),
            f"{ok_count} con documentación en vigor",
            SVG_CAR,
        )
    with k2:
        _render_kpi(
            "Búsqueda y captura",
            len(wanted),
            "Intervención prioritaria activa" if wanted else "Sin órdenes vigentes",
            SVG_SHIELD_ALERT,
            tone="crit" if wanted else "neutral",
            num_color="#FF827A" if wanted else "#FFFFFF",
        )
    with k3:
        inc_total = len(itv_expired) + len(seg_expired)
        _render_kpi(
            "ITV y Seguro vencidos",
            inc_total,
            f"{len(itv_expired)} ITV · {len(seg_expired)} pólizas caducadas",
            SVG_DOC_CLOCK,
            tone="warn" if inc_total else "neutral",
            num_color="#FFC457" if inc_total else "#FFFFFF",
        )
    with k4:
        _render_kpi(
            "Lecturas registradas",
            len(detections),
            f"{crit_detections} eventos con alerta crítica",
            SVG_WAVE,
        )

    total_v = max(len(vehicles), 1)
    pct_ok = ok_count * 100.0 / total_v
    pct_warn = warn_count * 100.0 / total_v
    pct_crit = crit_count * 100.0 / total_v

    spectrum_html = (
        '<div class="spectrum-card">'
        '<div class="spectrum-head">'
        '<span class="spectrum-title">Salud administrativa de la flota</span>'
        f'<span class="spectrum-meta">{pct_ok:.0f}% en regla · {len(vehicles)} vehículos supervisados</span>'
        "</div>"
        '<div class="spectrum-track">'
        f'<div class="seg-green" style="width:{pct_ok:.1f}%;"></div>'
        f'<div class="seg-amber" style="width:{pct_warn:.1f}%;"></div>'
        f'<div class="seg-red" style="width:{pct_crit:.1f}%;"></div>'
        "</div>"
        '<div class="spectrum-legend">'
        f'<span><i class="dot dot-green"></i>En regla ({ok_count})</span>'
        f'<span><i class="dot dot-orange"></i>Aviso próximo o leve ({warn_count})</span>'
        f'<span><i class="dot dot-red"></i>Alerta crítica ({crit_count})</span>'
        "</div>"
        "</div>"
    )
    st.markdown(spectrum_html, unsafe_allow_html=True)

    # 1. Carrusel horizontal de alertas activas
    st.markdown('<div class="section-heading">Alertas activas en padrón</div>', unsafe_allow_html=True)
    flagged = [(v, s) for v, s in evaluated if s.level in ("CRITICA", "AVISO")]
    if not flagged:
        st.info("Todos los vehículos registrados mantienen su documentación en regla.")
    else:
        cards_html: list[str] = []
        for v, s in flagged:
            tone_cls = "alert-glass-crit" if s.level == "CRITICA" else "alert-glass-warn"
            reasons = _esc(" · ".join(a.message for a in s.alerts))
            veh_name = _esc(f"{v['marca']} {v['modelo']}".strip())
            veh_color = _esc(v["color"])
            titular = _esc(v["titular"])
            cards_html.append(
                f'<div class="alert-glass-card {tone_cls}">'
                "<div>"
                '<div class="notif-top">'
                f'{render_mini_plate_html(v["matricula"])}'
                f"{_status_pill_html(s.level)}"
                "</div>"
                f'<div class="alert-veh-title">{veh_name} · <span style="font-weight:500;color:rgba(240,245,255,0.78);">{veh_color}</span></div>'
                f'<div class="alert-veh-owner">{titular}</div>'
                "</div>"
                f'<div class="alert-veh-reason">{reasons}</div>'
                "</div>"
            )
        st.markdown(f'<div class="alerts-carousel">{"".join(cards_html)}</div>', unsafe_allow_html=True)

    # 2. Tabla Liquid Glass de lecturas recientes a ancho completo
    st.markdown('<div class="section-heading">Lecturas recientes en tiempo real</div>', unsafe_allow_html=True)
    if not detections:
        st.info("Todavía no hay lecturas registradas. Analiza una escena en Testing o desde Unity AR.")
    else:
        rows_html: list[str] = []
        for d in detections[:10]:
            conf_pct = round(float(d["confianza"]) * 100.0, 1)
            rows_html.append(
                "<tr>"
                f'<td class="mono-cell">{_esc(d["fecha_hora"])}</td>'
                f'<td>{render_mini_plate_html(d["matricula"])}</td>'
                f'<td>{_status_pill_html(d["nivel_alerta"])}</td>'
                '<td><div class="tbl-bar-wrap">'
                f'<div class="tbl-bar-track"><div class="tbl-bar-fill" style="width:{min(100.0, max(0.0, conf_pct)):.1f}%;"></div></div>'
                f'<span class="tbl-bar-num">{conf_pct:.1f}%</span>'
                "</div></td>"
                f'<td><span class="origin-chip">{_esc(d["origen"])}</span></td>'
                f'<td style="color:var(--txt-secondary);">{_esc(d["alertas_resumen"])}</td>'
                "</tr>"
            )
        recent_table_html = (
            '<div class="lg-table-shell">'
            '<table class="lg-table">'
            "<thead><tr>"
            "<th>Fecha y hora</th><th>Matrícula</th><th>Estado</th><th>Confianza OCR</th><th>Origen</th><th>Detalle de verificación</th>"
            "</tr></thead>"
            f'<tbody>{"".join(rows_html)}</tbody>'
            "</table></div>"
        )
        st.markdown(recent_table_html, unsafe_allow_html=True)


def _render_database_tab(db: VehicleDatabase) -> None:
    st.markdown('<div class="section-heading">Padrón de vehículos registrados</div>', unsafe_allow_html=True)

    with st.container(border=True):
        st.markdown('<span class="lg-panel-marker"></span>', unsafe_allow_html=True)
        f1, f2 = st.columns([1.85, 1.0], gap="medium")
        with f1:
            query = st.text_input(
                "Buscar vehículo",
                placeholder="Matrícula, titular, marca, modelo o color...",
            )
        with f2:
            filter_mode = st.selectbox(
                "Filtrar por situación",
                [
                    "Todos",
                    "En búsqueda y captura",
                    "Seguro caducado",
                    "ITV caducada",
                    "Con alertas",
                    "En regla",
                ],
            )

    vehicles = db.list_vehicles()
    filtered_items: list[tuple[dict[str, Any], Any]] = []
    q = query.strip().lower()
    q_norm = normalize_plate(query)

    for v in vehicles:
        status = evaluate_vehicle_status(v)
        if q:
            haystack = f"{v['matricula']} {v['marca']} {v['modelo']} {v['color']} {v['titular']} {v['motivo_alerta']}".lower()
            if q not in haystack and (not q_norm or q_norm not in v["matricula"]):
                continue

        if filter_mode == "En búsqueda y captura" and not v["busqueda_captura"]:
            continue
        if filter_mode == "Seguro caducado" and not (status.seguro_days_left is not None and status.seguro_days_left < 0):
            continue
        if filter_mode == "ITV caducada" and not (status.itv_days_left is not None and status.itv_days_left < 0):
            continue
        if filter_mode == "Con alertas" and status.level == "OK":
            continue
        if filter_mode == "En regla" and status.level != "OK":
            continue

        filtered_items.append((v, status))

    st.caption(f"Mostrando {len(filtered_items)} de {len(vehicles)} vehículos registrados")

    if not filtered_items:
        st.info("Ningún vehículo coincide con los criterios de búsqueda actuales.")
    else:
        rows_html: list[str] = []
        for v, st_eval in filtered_items:
            itv_color = (
                "#FF827A"
                if (st_eval.itv_days_left is not None and st_eval.itv_days_left < 0)
                else ("#FFC457" if (st_eval.itv_days_left is not None and st_eval.itv_days_left <= 30) else "var(--txt-secondary)")
            )
            seg_color = (
                "#FF827A"
                if (st_eval.seguro_days_left is not None and st_eval.seguro_days_left < 0)
                else ("#FFC457" if (st_eval.seguro_days_left is not None and st_eval.seguro_days_left <= 30) else "var(--txt-secondary)")
            )
            req_html = (
                '<span class="status-pill pill-crit"><i class="dot dot-red"></i>Activa</span>'
                if v["busqueda_captura"]
                else '<span style="color:var(--txt-tertiary);font-size:12.5px;">No</span>'
            )
            veh_desc = _esc(f"{v['marca']} {v['modelo']}".strip())
            rows_html.append(
                "<tr>"
                f'<td>{render_mini_plate_html(v["matricula"])}</td>'
                f"<td><b>{veh_desc}</b><br/><span style='font-size:12px;color:var(--txt-secondary);'>{_esc(v['color'])}</span></td>"
                f"<td>{_esc(v['titular'])}</td>"
                f'<td>{_dgt_badge_html(v["etiqueta_ambiental"])}</td>'
                f'<td class="mono-cell" style="color:{itv_color};">{_esc(v["itv_caducidad"])}</td>'
                f'<td class="mono-cell" style="color:{seg_color};">{_esc(v["seguro_caducidad"])}</td>'
                f"<td>{req_html}</td>"
                f"<td>{_status_pill_html(st_eval.level)}</td>"
                f"<td style='color:var(--txt-secondary);font-size:12.5px;max-width:260px;'>{_esc(v['motivo_alerta'] or v['notas'])}</td>"
                "</tr>"
            )

        fleet_tbl = (
            '<div class="lg-table-shell"><div class="lg-table-scroll">'
            '<table class="lg-table">'
            "<thead><tr>"
            "<th>Matrícula</th><th>Vehículo</th><th>Titular</th><th>DGT</th>"
            "<th>Caducidad ITV</th><th>Caducidad Seguro</th><th>Requisitoria</th><th>Estado</th><th>Observaciones</th>"
            "</tr></thead>"
            f'<tbody>{"".join(rows_html)}</tbody>'
            "</table></div></div>"
        )
        st.markdown(fleet_tbl, unsafe_allow_html=True)

    st.markdown('<div class="section-heading" style="margin-top:10px;">Gestión del padrón</div>', unsafe_allow_html=True)
    crud_add, crud_edit, crud_del = st.tabs(["Añadir vehículo", "Editar ficha", "Eliminar registro"])

    with crud_add:
        with st.form("add_vehicle_form", clear_on_submit=True):
            c1, c2, c3, c4 = st.columns(4, gap="medium")
            plate_in = c1.text_input("Matrícula *", placeholder="1234 BCD")
            marca_in = c2.text_input("Marca", placeholder="Seat")
            modelo_in = c3.text_input("Modelo", placeholder="León")
            color_in = c4.text_input("Color", placeholder="Blanco")

            c5, c6, c7, c8 = st.columns(4, gap="medium")
            titular_in = c5.text_input("Titular", placeholder="Nombre y apellidos")
            etiqueta_in = c6.selectbox("Etiqueta ambiental", ETIQUETAS_AMBIENTALES, index=2)
            itv_in = c7.date_input("Caducidad ITV", value=date.today() + timedelta(days=365))
            seg_in = c8.date_input("Caducidad Seguro", value=date.today() + timedelta(days=365))

            c9, c10 = st.columns([1.0, 2.6], gap="medium", vertical_alignment="bottom")
            wanted_in = c9.toggle("En búsqueda y captura", value=False)
            motivo_in = c10.text_input("Motivo de alerta", placeholder="Denuncia por sustracción, orden judicial...")
            notas_in = st.text_area("Observaciones administrativas", placeholder="Notas internas del vehículo...", height=76)

            _, btn_col = st.columns([3.2, 1.0])
            submitted = btn_col.form_submit_button("Guardar vehículo", type="primary", width="stretch")
            if submitted:
                norm = normalize_plate(plate_in)
                if len(norm) < 4:
                    st.error("Introduce una matrícula válida (mínimo 4 caracteres alfanuméricos).")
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
                    st.success(f"Vehículo {format_plate(norm)} registrado correctamente.")
                    st.rerun()

    with crud_edit:
        if not vehicles:
            st.info("No hay vehículos registrados para editar.")
        else:
            sel_col, plate_preview_col = st.columns([1.5, 1.0], gap="large", vertical_alignment="center")
            plate_options = [v["matricula"] for v in vehicles]
            with sel_col:
                selected_plate = st.selectbox(
                    "Seleccionar matrícula a modificar",
                    plate_options,
                    format_func=format_plate,
                )
            current = db.get_vehicle(selected_plate)
            if current is not None:
                with plate_preview_col:
                    st.markdown(render_eu_plate_html(current["matricula"]), unsafe_allow_html=True)
                with st.form(f"edit_vehicle_form_{selected_plate}"):
                    c1, c2, c3 = st.columns(3, gap="medium")
                    marca_ed = c1.text_input("Marca", value=current["marca"])
                    modelo_ed = c2.text_input("Modelo", value=current["modelo"])
                    color_ed = c3.text_input("Color", value=current["color"])

                    c4, c5, c6, c7 = st.columns(4, gap="medium")
                    titular_ed = c4.text_input("Titular", value=current["titular"])
                    etq_idx = (
                        ETIQUETAS_AMBIENTALES.index(current["etiqueta_ambiental"])
                        if current["etiqueta_ambiental"] in ETIQUETAS_AMBIENTALES
                        else 2
                    )
                    etiqueta_ed = c5.selectbox("Etiqueta ambiental", ETIQUETAS_AMBIENTALES, index=etq_idx)
                    itv_ed = c6.date_input("Caducidad ITV", value=_parse_iso_date(current["itv_caducidad"], date.today()))
                    seg_ed = c7.date_input("Caducidad Seguro", value=_parse_iso_date(current["seguro_caducidad"], date.today()))

                    c8, c9 = st.columns([1.0, 2.6], gap="medium", vertical_alignment="bottom")
                    wanted_ed = c8.toggle("En búsqueda y captura", value=bool(current["busqueda_captura"]))
                    motivo_ed = c9.text_input("Motivo de alerta", value=current["motivo_alerta"])
                    notas_ed = st.text_area("Observaciones administrativas", value=current["notas"], height=76)

                    _, btn_col = st.columns([3.2, 1.0])
                    save_ed = btn_col.form_submit_button("Guardar cambios", type="primary", width="stretch")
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
            with st.container(border=True):
                st.markdown('<span class="lg-panel-marker"></span>', unsafe_allow_html=True)
                del_c1, del_c2 = st.columns([1.6, 1.0], gap="medium", vertical_alignment="bottom")
                del_plate = del_c1.selectbox(
                    "Matrícula a dar de baja",
                    [v["matricula"] for v in vehicles],
                    format_func=format_plate,
                    key="del_plate_select",
                )
                confirm = st.checkbox(f"Confirmo eliminar permanentemente el vehículo {format_plate(del_plate)}")
                if del_c2.button("Eliminar vehículo", type="secondary", disabled=not confirm, width="stretch"):
                    db.delete_vehicle(del_plate)
                    st.warning(f"Vehículo {format_plate(del_plate)} eliminado del padrón.")
                    st.rerun()


def _render_history_tab(db: VehicleDatabase) -> None:
    st.markdown('<div class="section-heading">Auditoría e historial de detecciones</div>', unsafe_allow_html=True)
    detections = db.list_detections(limit=500)

    with st.container(border=True):
        st.markdown('<span class="lg-panel-marker"></span>', unsafe_allow_html=True)
        c1, c2, c3 = st.columns([1.35, 1.55, 0.75], gap="medium", vertical_alignment="bottom")
        with c1:
            plate_filter = st.text_input("Filtrar por matrícula", placeholder="Ej: 3435 MNF")
        with c2:
            level_filter = st.multiselect(
                "Niveles incluidos",
                ["CRITICA", "AVISO", "OK", "DESCONOCIDO"],
                default=["CRITICA", "AVISO", "OK", "DESCONOCIDO"],
            )
        with c3:
            if st.button("Limpiar historial", type="secondary", width="stretch"):
                db.clear_detections()
                st.rerun()

    p_norm = normalize_plate(plate_filter)
    filtered = [
        d for d in detections
        if d["nivel_alerta"] in level_filter
        and (not p_norm or p_norm in d["matricula"])
    ]

    if not filtered:
        st.info("No hay detecciones que coincidan con los filtros seleccionados.")
        return

    csv_rows = [
        {
            "ID": d["id"],
            "Fecha": d["fecha_hora"],
            "Matrícula": format_plate(d["matricula"]),
            "Nivel": _clean_status_label(d["nivel_alerta"]),
            "Confianza (%)": f"{float(d['confianza']) * 100.0:.1f}",
            "Detector": d["detector"],
            "Origen": d["origen"],
            "Marca IA": d["marca_detectada"] or "—",
            "Color IA": d["color_detectado"] or "—",
            "Alertas": d["alertas_resumen"],
        }
        for d in filtered
    ]

    top_meta_col, export_col = st.columns([3.0, 0.9], vertical_alignment="center")
    with top_meta_col:
        n_crit = sum(1 for d in filtered if d["nivel_alerta"] == "CRITICA")
        n_warn = sum(1 for d in filtered if d["nivel_alerta"] == "AVISO")
        st.caption(f"{len(filtered)} registros encontrados · {n_crit} críticas · {n_warn} avisos")
    with export_col:
        buf = io.StringIO()
        writer = csv.DictWriter(buf, fieldnames=list(csv_rows[0].keys()))
        writer.writeheader()
        writer.writerows(csv_rows)
        st.download_button(
            label="Exportar CSV",
            data=buf.getvalue().encode("utf-8-sig"),
            file_name="raia_historial_detecciones.csv",
            mime="text/csv",
            type="primary",
            width="stretch",
        )

    rows_html: list[str] = []
    for d in filtered:
        conf_pct = round(float(d["confianza"]) * 100.0, 1)
        ai_desc = "—"
        if d["marca_detectada"] or d["color_detectado"]:
            ai_desc = _esc(f"{d['marca_detectada'] or '—'} · {d['color_detectado'] or '—'}")
        rows_html.append(
            "<tr>"
            f'<td class="mono-cell">#{_esc(d["id"])}</td>'
            f'<td class="mono-cell">{_esc(d["fecha_hora"])}</td>'
            f'<td>{render_mini_plate_html(d["matricula"])}</td>'
            f'<td>{_status_pill_html(d["nivel_alerta"])}</td>'
            '<td><div class="tbl-bar-wrap">'
            f'<div class="tbl-bar-track"><div class="tbl-bar-fill" style="width:{min(100.0, max(0.0, conf_pct)):.1f}%;"></div></div>'
            f'<span class="tbl-bar-num">{conf_pct:.1f}%</span>'
            "</div></td>"
            f'<td><span class="origin-chip">{_esc(d["origen"])}</span></td>'
            f"<td style='color:var(--txt-secondary);'>{ai_desc}</td>"
            f"<td style='color:var(--txt-secondary);'>{_esc(d['alertas_resumen'])}</td>"
            "</tr>"
        )

    hist_tbl = (
        '<div class="lg-table-shell"><div class="lg-table-scroll">'
        '<table class="lg-table">'
        "<thead><tr>"
        "<th>ID</th><th>Fecha y hora</th><th>Matrícula</th><th>Nivel</th>"
        "<th>Confianza</th><th>Origen</th><th>Marca / Color IA</th><th>Detalle</th>"
        "</tr></thead>"
        f'<tbody>{"".join(rows_html)}</tbody>'
        "</table></div></div>"
    )
    st.markdown(hist_tbl, unsafe_allow_html=True)


def main() -> None:
    db = load_db()
    _render_topbar(db)

    yolo_rec, classic_rec, vehicle_id = load_recognizers()

    tab_monitor, tab_db, tab_history, tab_testing = st.tabs(
        ["Monitor", "Base de Datos", "Historial y Alertas", "Testing"]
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
