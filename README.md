# Reconocimiento de Matrículas AR (HOG + SVM + Unity AR Foundation)

Este proyecto adapta el modelo original de reconocimiento de caracteres de
matrículas (**HOG + SVM lineal** entrenado sobre UC3M-LP) a un **sistema
completo de reconocimiento de matrículas en Realidad Aumentada (AR) para
Unity**.

En lugar de depender de cajas anotadas del dataset, el proyecto incorpora el
pipeline completo de **localización de zonas de matrícula y segmentación de
caracteres** tanto en Python (para prototipado y validación) como en C# nativo
para **Unity AR Foundation (Android ARCore / iOS ARKit)**.

---

## Arquitectura del pipeline

1. **Detección de zona de matrícula**:
   - **Banda azul europea (`E`)**: detecta la franja azul izquierda en HSV y
     proyecta/refina el rectángulo claro de la placa española (`520×110 mm`).
   - **Gradientes verticales + morfología**: resalta trazos oscuros sobre fondo
     claro (Blackhat + Sobel-X + cierre horizontal) y filtra contornos por
     relación de aspecto (`2.0–6.5`) y solidez.
2. **Rectificación de perspectiva**:
   - Transforma el cuadrilátero detectado a una vista frontal normalizada
     (`260×64 px`) para que la segmentación funcione incluso con ángulo AR.
3. **Segmentación de zonas de caracteres**:
   - Elimina automáticamente la banda azul izquierda.
   - Aplica umbralización adaptativa (CLAHE + Gaussian en Python; imagen
     integral $O(1)$ en Unity C#).
   - Extrae componentes conectados y filtra por altura relativa, relación de
     aspecto, alineación a la línea base común y división de caracteres unidos.
4. **Reconocimiento de letras y números (HOG + SVM lineal)**:
   - Normaliza cada carácter a `24×32 px`, calcula HOG (`4×4`, `9` bins, bloques
     `2×2` L2-Hys) y clasifica con los pesos del `LinearSVC` (`34` clases × `1260`
     características).
   - Incluye corrección suave de formato español (`NNNNLLL`) y estabilización
     temporal por votación entre frames AR.

---

## Estructura del proyecto

- `license_plate_ocr.py`: entrenamiento y evaluación del modelo HOG + SVM sobre UC3M-LP.
- `plate_ocr_visualization.py`: gráficas de dataset, matriz de confusión y evaluación.
- `plate_zone_detector.py`: detector clásico de zonas de matrícula, rectificador,
  segmentador de caracteres y lector end-to-end en Python.
- `demo_plate_ar_pipeline.py`: pruebas paso a paso con escenas sintéticas, fotos
  propias (`--image`) o webcam (`--webcam`).
- `export_svm_for_unity.py`: exporta `artifacts/plate_character_svm.joblib` a JSON
  plano (`~395 KB`) para inferencia nativa en C#.
- `unity/Assets/StreamingAssets/plate_svm_weights.json`: pesos SVM listos para Unity.
- `unity/Assets/Scripts/LicensePlateAR/`:
  - `PlateDataTypes.cs`: estructuras de datos y serialización del modelo.
  - `HogSvmClassifier.cs`: port exacto en C# de HOG + `LinearSVC`.
  - `PlateZoneDetector.cs`: detector de zonas (banda azul + bordes verticales) y
    segmentación de caracteres en C# puro (sin plugins de pago).
  - `PlateTemporalStabilizer.cs`: votación multiframe y suavizado de posición AR.
  - `ARPlateRecognizerController.cs`: integración con `ARCameraManager`,
    `ARRaycastManager` y `XRCpuImage`.
  - `ARPlateOverlayUI.cs`: cartel 3D World-Space con efecto billboard hacia la cámara.

---

## Uso en Python

### 1. Probar detección de zonas + segmentación + lectura
```bash
# Batería de prueba sintética (genera outputs/ar_pipeline_demo.png)
python demo_plate_ar_pipeline.py

# Probar con una fotografía real
python demo_plate_ar_pipeline.py --image ruta/a/tu_foto.jpg

# Probar en directo con la cámara web
python demo_plate_ar_pipeline.py --webcam
```

### 2. Exportar pesos SVM para Unity
Si reentrenas el modelo con `license_plate_ocr.py`, vuelve a exportar los pesos:
```bash
python export_svm_for_unity.py
```

---

## Integración en Unity (AR Foundation)

1. Crea un proyecto Unity (2022.3 LTS o Unity 6) con los paquetes **AR Foundation**,
   **Google ARCore XR Plugin** (Android) y/o **Apple ARKit XR Plugin** (iOS).
2. Copia la carpeta `unity/Assets/Scripts/LicensePlateAR/` y
   `unity/Assets/StreamingAssets/plate_svm_weights.json` dentro de `Assets/` en tu
   proyecto de Unity.
3. En tu escena AR (`XR Origin` + `AR Session`):
   - Añade `ARRaycastManager` al objeto `XR Origin`.
   - Añade `ARPlateRecognizerController` a un GameObject de la escena y enlaza
     `ARCameraManager`, `ARRaycastManager` y la `Main Camera`.
   - Crea un **World Space Canvas** con `ARPlateOverlayUI` (texto de matrícula,
     texto de confianza y barra opcional) y asígnalo en `plateOverlay`.
4. Para probar en el Editor sin móvil, puedes invocar `AnalyzeTexture(Texture2D)`
   desde un script de prueba o con `WebCamTexture`.

---

## Referencia del entrenamiento base (UC3M-LP)

El clasificador base (`artifacts/plate_character_svm.joblib`) alcanzó un **95,57%**
de acierto por carácter y **85,74%** en matrículas completas (`421/491`) sobre los
recortes anotados de UC3M-LP.
