# Reconocimiento de Matrículas AR (HOG + SVM + YOLOv8n + Unity + Streamlit)

Este proyecto adapta el modelo original de reconocimiento de caracteres de
matrículas (**HOG + SVM lineal** entrenado sobre UC3M-LP) a un **sistema
completo de reconocimiento de matrículas y vehículos** separado en tres capas:
**entrenamiento**, **backend** y **frontend** (Unity AR + aplicación web en
Streamlit).

---

## Estructura del proyecto

```text
Proyecto_RAIA/
├── entrenamiento/                         # Entrenamiento HOG + SVM y exportación
│   ├── license_plate_ocr.py               # Entrenamiento y evaluación sobre UC3M-LP
│   ├── plate_ocr_visualization.py         # Gráficas de dataset y matriz de confusión
│   └── export_svm_for_unity.py            # Exporta plate_character_svm.joblib a JSON para Unity
│
├── backend/                               # Pipeline de detección, OCR, BBDD e identificación
│   ├── database.py                        # Base de datos SQLite (vehículos + historial + alertas)
│   ├── api_server.py                      # API REST (FastAPI) para conectar Unity con SQLite
│   ├── plate_zone_detector.py             # YOLOv8n ONNX + fallback clásico + rectificación + HOG/SVM
│   ├── vehicle_identifier.py              # YOLOv8n COCO ONNX (recorte del coche) + Ollama opcional
│   ├── demo_plate_ar_pipeline.py          # Demo CLI paso a paso (imágenes y webcam)
│   └── data/raia_vehiculos.db             # SQLite autogenerada con vehículos y detecciones
│
├── frontend/                              # Interfaces de usuario
│   ├── streamlit/
│   │   ├── app.py                         # Panel web (Monitor, Base de Datos CRUD, Historial y Testing)
│   │   ├── testing_tab.py                 # Pestaña de Testing e inspección paso a paso del pipeline
│   │   └── .env                           # Configuración de OLLAMA_MODEL y OLLAMA_ENDPOINT
│   └── unity/
│       └── Assets/
│           ├── Models/                    # Modelos ONNX para Unity Inference Engine (Sentis)
│           ├── StreamingAssets/           # plate_svm_weights.json (pesos HOG + SVM)
│           └── Scripts/LicensePlateAR/    # Scripts C# para Unity AR / Webcam / HUD
│
├── artifacts/                             # Modelos compartidos (SVM joblib + YOLOv8n ONNX)
│   ├── plate_character_svm.joblib
│   ├── license_plate_yolo.onnx
│   └── yolov8n_coco.onnx
│
└── outputs/                               # Visualizaciones y reportes generados
```

---

## Arquitectura del pipeline

1. **Detección de zona de matrícula (híbrida)**:
   - **YOLOv8n ONNX** (`artifacts/license_plate_yolo.onnx`) como detector principal
     con refinamiento local de inclinación.
   - **Fallback clásico** (banda azul europea `E`, placa brillante y morfología
     de gradientes verticales) si YOLO no está activo o no encuentra candidato.
2. **Rectificación de perspectiva y enderezado**:
   - Transforma el cuadrilátero detectado a una vista frontal normalizada
     (`260×64 px`) y corrige la inclinación residual mediante la pendiente de
     los caracteres.
3. **Segmentación de caracteres**:
   - Elimina automáticamente la banda azul izquierda europea (`E`).
   - Aplica umbralización adaptativa (CLAHE + Gaussian en Python; imagen
     integral $O(1)$ en Unity C#) y ventana deslizante de 7 caracteres.
4. **Reconocimiento de letras y números (HOG + SVM lineal)**:
   - Normaliza cada carácter a `24×32 px`, calcula HOG (`4×4`, `9` bins, bloques
     `2×2` L2-Hys) y clasifica con los pesos del `LinearSVC` (`34` clases × `1260`
     características).
   - Aplica formato estricto español (`NNNN LLL`) y, en tiempo real (Unity),
     estabilización temporal con consenso carácter a carácter y bloqueo de
     objetivo multi-matrícula.
5. **Identificación opcional de marca y color**:
   - **YOLOv8n COCO ONNX** (`artifacts/yolov8n_coco.onnx`) recorta exactamente
     el vehículo que contiene la matrícula y lo envía a **Ollama** local
     (`qwen2.5vl:7b`) con esquema JSON `{marca, color}` (caché de 5 min en Unity).

---

## Cómo ejecutar cada parte

### 1. Frontend Web (Streamlit)
Desde la raíz del proyecto (`Proyecto_RAIA`):
```powershell
& "C:\Users\janno\AppData\Local\Programs\Python\Python312\python.exe" -m streamlit run frontend/streamlit/app.py
```

### 2. Backend CLI (pruebas paso a paso)
```powershell
# Batería de prueba sintética (genera outputs/ar_pipeline_demo.png)
& "C:\Users\janno\AppData\Local\Programs\Python\Python312\python.exe" backend/demo_plate_ar_pipeline.py

# Probar con una fotografía real
& "C:\Users\janno\AppData\Local\Programs\Python\Python312\python.exe" backend/demo_plate_ar_pipeline.py --image 3.jpeg

# Probar en directo con la cámara web
& "C:\Users\janno\AppData\Local\Programs\Python\Python312\python.exe" backend/demo_plate_ar_pipeline.py --webcam
```

### 3. Entrenamiento y exportación para Unity
```powershell
# Reentrenar el clasificador HOG + LinearSVC sobre UC3M-LP
& "C:\Users\janno\AppData\Local\Programs\Python\Python312\python.exe" entrenamiento/license_plate_ocr.py

# Exportar los pesos SVM a frontend/unity/Assets/StreamingAssets/plate_svm_weights.json
& "C:\Users\janno\AppData\Local\Programs\Python\Python312\python.exe" entrenamiento/export_svm_for_unity.py
```

### 4. Frontend Unity (AR / Webcam)
1. En un proyecto Unity 6 con **AR Foundation** y **Unity AI Inference
   (`com.unity.ai.inference`)**, copia el contenido de `frontend/unity/Assets/`
   (scripts en `Scripts/LicensePlateAR/`, modelos ONNX en `Models/` y
   `plate_svm_weights.json` en `StreamingAssets/`).
2. En la escena, enlaza `ARPlateRecognizerController` con la cámara (AR o
   `WebCamTexture` / OBS Virtual Camera), los modelos ONNX y el HUD
   `ARPlateOverlayUI`.
3. Opcionalmente, activa la consulta a Ollama local (`qwen2.5vl:7b`) para
   enriquecer la tarjeta con marca y color del vehículo.

---

## Referencia del entrenamiento base (UC3M-LP)

El clasificador base (`artifacts/plate_character_svm.joblib`) alcanzó un **95,57%**
de acierto por carácter y **85,74%** en matrículas completas (`421/491`) sobre los
recortes anotados de UC3M-LP.
