"""Exporta el modelo HOG + SVM lineal a JSON para inferencia nativa en Unity (C#).

El modelo LinearSVC solo necesita multiplicar la matriz de pesos W (34 x 1260)
por el vector HOG y sumar el sesgo b (34,), lo que permite ejecutar el OCR en
tiempo real en móviles AR Foundation sin dependencias externas ni servidor.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import numpy as np

PROJECT_DIR = Path(__file__).resolve().parent.parent
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from entrenamiento.license_plate_ocr import (
    CELL_SIZE,
    CHAR_HEIGHT,
    CHAR_WIDTH,
    MODEL_PATH,
    ORIENTATION_BINS,
)

UNITY_WEIGHTS_PATH = (
    PROJECT_DIR / "frontend" / "unity" / "Assets" / "StreamingAssets" / "plate_svm_weights.json"
)


def export_svm_to_unity(
    model_path: Path = MODEL_PATH,
    output_path: Path = UNITY_WEIGHTS_PATH,
) -> Path:
    """Convierte plate_character_svm.joblib a JSON plano compatible con JsonUtility."""
    if not model_path.is_file():
        raise FileNotFoundError(
            f"No existe el modelo entrenado en {model_path}. "
            "Ejecuta primero license_plate_ocr.py."
        )

    bundle = joblib.load(model_path)
    model = bundle["model"]
    coef = np.asarray(model.coef_, dtype=np.float32)
    intercept = np.asarray(model.intercept_, dtype=np.float32)
    classes = [str(label) for label in model.classes_]

    num_classes, num_features = coef.shape

    # Verificación rápida de equivalencia numérica con sklearn
    rng = np.random.default_rng(42)
    sample = rng.random((16, num_features), dtype=np.float32)
    sklearn_scores = model.decision_function(sample)
    manual_scores = sample @ coef.T + intercept
    max_diff = float(np.max(np.abs(sklearn_scores - manual_scores)))
    if max_diff > 1e-4:
        raise RuntimeError(
            f"Diferencia numérica inesperada al validar exportación SVM: {max_diff:.6f}"
        )

    payload = {
        "charWidth": CHAR_WIDTH,
        "charHeight": CHAR_HEIGHT,
        "cellSize": CELL_SIZE,
        "orientationBins": ORIENTATION_BINS,
        "numClasses": num_classes,
        "numFeatures": num_features,
        "classes": classes,
        # Guardamos en 1D row-major porque Unity JsonUtility no soporta arrays 2D
        "weights": [round(float(v), 6) for v in coef.ravel()],
        "intercept": [round(float(v), 6) for v in intercept.ravel()],
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as file:
        json.dump(payload, file, separators=(",", ":"))

    size_kb = output_path.stat().st_size / 1024.0
    print(f"Modelo exportado correctamente a: {output_path}")
    print(
        f"Clases: {num_classes} | Features HOG: {num_features} | "
        f"Tamaño JSON: {size_kb:.1f} KB | Error máximo: {max_diff:.2e}"
    )
    return output_path


if __name__ == "__main__":
    export_svm_to_unity()
