# Lectura de matrículas con HOG + SVM

Este proyecto implementa un sistema clásico de visión artificial para localizar
una matrícula en una fotografía y reconocer sus caracteres. Usa dos clasificadores
**HOG + SVM lineal**: uno para elegir una región candidata a matrícula y otro para
clasificar cada carácter.

**OCR** significa *Optical Character Recognition* (reconocimiento óptico de
caracteres): convertir el texto de una imagen en texto digital. En este proyecto
la lectura depende de que primero se localice la matrícula y se separen sus
caracteres.

El programa está pensado para entrenar y evaluar con el dataset **UC3M-LP** y
generar resultados visuales y métricas. Al ejecutarlo se procesa el dataset
completo, por lo que puede tardar varios minutos. No es una interfaz interactiva
ni una API web.

## Resumen del flujo

```text
Dataset UC3M-LP
      │
      ├── Anotaciones JSON ──> recortes etiquetados de caracteres y matrículas
      │                           │
      │                           ├── Entrenamiento HOG + SVM de caracteres
      │                           └── Entrenamiento HOG + SVM de matrículas
      │
      └── Fotos completas de test
                  │
                  ├── Evaluación aislada con cajas anotadas
                  └── Flujo automático:
                      foto → componentes candidatos → región de matrícula
                           → cajas de caracteres → texto
```

La evaluación aislada responde «¿reconoce bien un carácter o una matrícula si
ya le doy los recortes correctos?». La evaluación de flujo completo responde
«¿puede encontrar la matrícula en la foto y leerla sin usar sus coordenadas?».
Son pruebas distintas y sus porcentajes no deben compararse como si midieran lo
mismo.

## Tecnologías

- **Python**: lenguaje del programa.
- **Pillow (PIL)**: carga, conversión, recorte y redimensionado de imágenes.
- **NumPy**: arrays y cálculos numéricos.
- **SciPy**: filtrado local y etiquetado de componentes conectados en la detección.
- **scikit-learn**: clasificadores `LinearSVC`, métricas y matriz de confusión.
- **Matplotlib**: generación de gráficos e imágenes de diagnóstico.
- **joblib**: guardado del modelo entrenado.

No se utiliza una red neuronal ni se requiere GPU. HOG y SVM son métodos clásicos
que se ejecutan en CPU.

## Estructura esperada

El código localiza las rutas a partir de la ubicación de `license_plate_ocr.py`.
Se espera esta estructura:

```text
Clase 2/
├── datasets/
│   └── UC3M-LP/
│       ├── train/
│       │   ├── nombre.jpg
│       │   └── nombre.json
│       └── test/
│           ├── nombre.jpg
│           └── nombre.json
└── Proyecto_RAIA/
    ├── license_plate_ocr.py
    ├── plate_ocr_visualization.py
    ├── README.md
    ├── artifacts/       # se crea al entrenar
    └── outputs/         # se crea al evaluar
```

Cada foto debe tener un JSON con el mismo nombre base. El código consulta en el
JSON las matrículas (`lps`), los polígonos (`poly_coord`) y las anotaciones de
caracteres (`characters`, `bbox_coord`, `char_id`). En esta copia del dataset,
la ruta de la foto se obtiene usando el nombre del JSON con extensión `.jpg`;
no se usa el campo `imagePath`.

Si una imagen no existe, el programa muestra un aviso y la salta. Si no encuentra
caracteres etiquetados en el split, detiene el proceso con un error.

## Preparación y ejecución

El entorno de Python debe tener instalados `numpy`, `Pillow`, `scipy`,
`scikit-learn`, `matplotlib` y `joblib`. En el entorno virtual del proyecto,
el comando puede ejecutarse desde `Proyecto_RAIA` así:

```bash
../../entorno/bin/python license_plate_ocr.py
```

Si el entorno ya está activado, también se puede usar:

```bash
python license_plate_ocr.py
```

El script no necesita argumentos. En una ejecución completa:

1. Crea `outputs/` si no existe.
2. Lee las anotaciones e imágenes de `train` y `test`.
3. Calcula las características HOG para los recortes.
4. Entrena el reconocedor de caracteres y el detector de matrículas.
5. Evalúa el reconocedor con recortes anotados.
6. Evalúa detección y lectura automática en las fotos completas de test.
7. Guarda el modelo, las gráficas y el informe de texto.

Durante la evaluación del flujo completo informa del progreso cada 25 fotos.
El tiempo depende del equipo y de los datos; no se debe asumir que una ejecución
completa sea inmediata.
Como comprobación acotada de la nueva inferencia, 40 fotos procesadas con el
artefacto ya existente tardaron aproximadamente 15 segundos en este equipo
(unos 0,38 s por foto). Esta medición no incluye entrenamiento ni sustituye una
ejecución completa de evaluación.

## Cómo representa las imágenes: HOG

**HOG** significa *Histogram of Oriented Gradients* (histograma de gradientes
orientados). En vez de comparar directamente todos los píxeles, describe los
bordes y las direcciones de las líneas de la imagen. Esa representación ayuda a
distinguir formas como las de letras y números.

El código calcula HOG de esta manera:

1. Convierte el recorte a escala de grises y lo redimensiona a un tamaño fijo.
2. Calcula el gradiente horizontal y vertical de los píxeles.
3. Convierte esos gradientes en magnitud y orientación.
4. Agrupa las orientaciones en histogramas por celdas de **4 × 4 píxeles**, con
   **9 intervalos de orientación** entre 0° y 180°.
5. Normaliza bloques de celdas vecinos y concatena los valores en un vector.

Se usan tamaños diferentes según la tarea:

- **Carácter:** 24 × 32 píxeles.
- **Región candidata a matrícula:** 64 × 16 píxeles, después de convertir a gris
  y ajustar el contraste.

## Los dos clasificadores

### 1. Reconocedor de caracteres

Para cada carácter anotado, el programa calcula una caja rectangular a partir de
`bbox_coord`, recorta la imagen, y ordena los caracteres de izquierda a derecha
usando el centro horizontal de cada caja. Convierte cada recorte en un vector HOG
y conserva su etiqueta (`char_id`).

Con esos vectores entrena un `LinearSVC` de scikit-learn:

- `C=1.0`.
- `class_weight="balanced"` para compensar diferencias en la frecuencia de las
  clases.
- Hasta 5000 iteraciones.
- Semilla aleatoria fija (`random_state=21`).

En inferencia, los recortes de caracteres propuestos por el detector pasan por
el mismo HOG. El SVM asigna a cada recorte una clase y el programa concatena las
clases en orden horizontal para formar el texto.

### 2. Detector de matrículas

El detector también es un `LinearSVC`, pero su tarea es binaria: clasificar una
ventana como matrícula (`1`) o fondo (`0`).

Durante el entrenamiento:

- Las cajas positivas se derivan de `poly_coord`, con un pequeño margen alrededor
  del polígono.
- Por cada caja positiva se intentan generar hasta dos ventanas negativas de la
  misma foto. Sus dimensiones y proporción se basan en la matrícula positiva;
  se descartan ventanas que se solapen demasiado con alguna matrícula anotada.
- Cada recorte se convierte a HOG de 64 × 16 píxeles.
- El SVM usa `C=0.1`, pesos balanceados, `dual=False`, tolerancia `1e-3` y un
  límite de 3000 iteraciones.

Los ejemplos negativos son recortes aleatorios del fondo, no una colección
exhaustiva de todos los objetos que pueden parecer texto. Por eso el detector
puede confundir una matrícula con otras regiones visualmente parecidas.

## Detección automática paso a paso

Al procesar una foto completa, `detect_plate` propone regiones y el detector SVM
elige una. El procedimiento es:

1. Convierte la imagen a escala de grises y reduce su tamaño si el lado mayor
   supera 1000 píxeles. La reducción limita el coste de procesar imágenes grandes.
2. Ajusta el contraste.
3. Calcula una media local con un filtro uniforme y marca como posibles trazos
   oscuros los píxeles suficientemente más oscuros que su entorno.
4. Agrupa los píxeles oscuros en componentes conectados y descarta muchos
   componentes demasiado pequeños o grandes para servir como puntos de referencia.
5. Propone ventanas rectangulares de diferentes tamaños y proporciones alrededor
   de esos componentes. En esta vía no hace falta que ya haya cinco caracteres
   alineados: el componente solo ayuda a situar posibles regiones de matrícula.
6. Para no perder todas las propuestas si la imagen es difícil, también genera
   algunas regiones a partir de grupos de componentes alineados. Esas cajas se
   utilizan únicamente como propuestas de **región**; no se reutilizan como
   recortes definitivos de caracteres. Se puntúan hasta 120 de estas propuestas
   y hasta 120 propuestas basadas en componentes individuales.
7. Usa la densidad de trazos oscuros para reducir el conjunto de propuestas y
   calcula HOG para las candidatas restantes. El SVM de matrículas puntúa esas
   regiones y elige una. Si la mejor puntuación no supera el umbral 0, no informa
   una detección.
8. Recorta la región elegida y empieza entonces la segmentación de caracteres:
   vuelve a ajustar contraste, aplica umbral local y cierra pequeños cortes
   horizontales con una operación morfológica de SciPy.
9. Busca componentes dentro del recorte, y selecciona cinco que encajen con las
   posiciones horizontales habituales del formato UC3M-LP, la altura y la
   alineación. La puntuación del SVM de caracteres también ayuda a preferir
   componentes con aspecto de letra o número.
   Si no encuentra cinco componentes utilizables, intenta una alternativa basada
   en valles de la proyección vertical.
10. Clasifica los cinco recortes seleccionados con HOG + SVM y concatena las
    etiquetas de izquierda a derecha.

Así, la localización entrega una caja de matrícula y la segmentación trabaja
después dentro de esa caja. La búsqueda de caracteres puede fallar aunque la caja
sea correcta, y viceversa.

La puntuación de `LinearSVC` **no es una probabilidad**. Un valor de 0.8 no
significa que haya un 80 % de probabilidad de que la región sea una matrícula;
es una puntuación interna útil para ordenar candidatas y compararlas con el
umbral.

### Restricción de longitud

La localización ya no exige que la propuesta contenga cinco componentes. Sin
embargo, la segmentación y lectura actuales esperan cinco caracteres, que es el
formato dominante del conjunto de test. El método de proyección también divide
la región en cinco partes. Por tanto, las matrículas de otra longitud pueden
localizarse, pero no se leerán correctamente con este flujo.

### Qué significa «sin usar las coordenadas del JSON»

En el flujo automático, la función de predicción recibe la imagen y los modelos;
no recibe el JSON. El JSON sí se utiliza durante entrenamiento para crear ejemplos
etiquetados y durante la evaluación para comparar las predicciones con la verdad.
Por tanto, el detector no conoce las posiciones correctas en el momento de
predecir, pero sí ha aprendido de las anotaciones del split de entrenamiento.

## Cómo se evalúa

El programa presenta tres bloques de métricas.

### A. Reconocedor aislado

Se clasifican los recortes de caracteres del test generados desde las cajas
anotadas en el JSON. Se mide:

- **Acierto por carácter:** proporción de caracteres individuales clasificados
  correctamente.
- **Matrícula exacta con cajas anotadas:** proporción de matrículas en las que
  todos los caracteres son correctos.

Esta evaluación da al reconocedor los recortes y el orden correctos. **No mide**
si el sistema puede encontrar la matrícula en una foto nueva ni si la segmentación
automática de caracteres es correcta. Por eso suele ser considerablemente mejor
que el flujo completo.

### B. Detector aislado

Se ejecuta la detección sobre cada foto completa de test. La caja predicha se
compara con las cajas de las anotaciones mediante **IoU** (*Intersection over
Union*, intersección sobre unión):

```text
IoU = área de intersección entre las cajas
      ─────────────────────────────────────
      área de unión entre las cajas
```

Una localización se considera correcta si su IoU con alguna anotación es al menos
**0,50**. Se informan:

- **Precisión:** de las predicciones emitidas, qué proporción quedó localizada
  correctamente.
- **Recall (exhaustividad):** de las fotos anotadas, qué proporción tuvo una
  localización correcta.
- **F1:** media armónica de precisión y recall.
- **IoU medio:** solapamiento medio de las localizaciones que superan el umbral.

### C. Flujo completo

Se procesa cada foto de test sin pasarle al detector las coordenadas del JSON.
Una lectura cuenta como exacta solo si:

1. La caja predicha alcanza IoU ≥ 0,50 con una anotación.
2. El texto predicho coincide exactamente con el texto anotado.

El porcentaje se calcula sobre las **fotos anotadas**, no sobre los caracteres
ni sobre las matrículas individuales. En la implementación se selecciona una sola
predicción —la candidata de mayor puntuación— por foto. Si una foto tiene varias
matrículas, la predicción se compara con la anotación que tenga el IoU más alto.
Esto significa que la evaluación no mide la detección de todas las matrículas de
una misma foto.

Como referencia, el informe que estaba guardado al redactar este README mostraba
**89/395 (22,53 %) de lecturas exactas de foto a texto**. Es el resultado de una
ejecución anterior y no debe tomarse como garantía para cambios posteriores del
código o del modelo. El resultado que genera una nueva ejecución se encuentra en
`outputs/lecturas_matriculas.txt`.

## Archivos generados

### Modelo

`artifacts/plate_character_svm.joblib` contiene un diccionario con:

- `model`: SVM de caracteres.
- `detector`: SVM de matrículas.
- `image_size`: tamaño de entrada del reconocedor de caracteres.
- `feature`: nombre de la representación (`HOG`).
- `detector_feature_size`: tamaño de entrada del detector.

El script entrena los modelos cada vez que se ejecuta y reemplaza el artefacto.
Aunque el archivo contiene ambos clasificadores, el programa **no ofrece un
comando de consola para pasarle una imagen arbitraria y predecirla**. La predicción
está implementada en las funciones Python `detect_plate` y `predict_image`; para
integrarla en un backend habría que cargar el artefacto y llamar a esas funciones
desde la aplicación.

### Gráficas e informe

Todos los resultados visuales se guardan en `outputs/`:

- `frecuencia_caracteres.png`: compara la frecuencia de cada carácter entre
  `train` y `test`.
- `ejemplos_caracteres.png`: muestra hasta 24 recortes de caracteres de
  entrenamiento y sus etiquetas.
- `matriz_confusion.png`: matriz normalizada del reconocedor aislado; cada fila
  representa una clase real y muestra a qué clases se predijo.
- `ejemplos_lecturas.png`: ejemplos de caracteres de test, empezando por
  clasificaciones incorrectas y después correctas.
- `paso_a_paso.png`: ilustra el reconocedor aislado. La caja de matrícula y los
  recortes de caracteres proceden de las anotaciones del dataset; **no** es una
  demostración de la detección automática.
- `deteccion_automatica.png`: muestra el resultado del flujo desde una foto
  completa. La caja azul es la detección, las cajas amarillas son los caracteres
  propuestos y el contorno rojo (si aparece) es la anotación de referencia. El
  recorte también muestra la lectura, el texto anotado cuando está disponible y
  la puntuación SVM. Si se localizó la región pero no se pudieron segmentar los
  caracteres, el recorte lo indica explícitamente.
- `lecturas_matriculas.txt`: informe de métricas y resultados detallados. Incluye
  las lecturas aisladas por matrícula, el flujo completo por foto, el IoU, los
  fallos y el tiempo total de esa ejecución.

Las figuras se guardan y, si el entorno tiene un backend gráfico interactivo,
también pueden mostrarse en pantalla. El programa sobrescribe los archivos de
salida con los resultados de la ejecución actual.

## Cómo interpretar las limitaciones

- Un acierto alto del reconocedor aislado no implica el mismo acierto en el flujo
  completo: la evaluación aislada ya conoce las cajas correctas.
- El flujo completo puede fallar porque no genera una candidata adecuada, elige
  un falso positivo, calcula mal las cajas de los componentes o clasifica mal un
  carácter.
- El umbral IoU mide solapamiento de cajas, no si la lectura del texto es correcta.
- Solo se propone una matrícula de cinco caracteres por imagen.
- Imágenes pequeñas, borrosas, inclinadas, con reflejos, bajo contraste o con
  caracteres unidos/separados pueden degradar la detección.
- El detector aprende de las condiciones del dataset UC3M-LP; su rendimiento en
  cámaras, países, tipos de matrícula o condiciones distintas no está garantizado.
- El resultado del test sirve como medida en ese conjunto; no demuestra por sí
  solo el rendimiento en datos nuevos de producción.

Una accuracy end-to-end concreta —por ejemplo, 70 %— no se obtiene únicamente
mejorando la clasificación de letras: también es necesario que el detector
localice correctamente las matrículas y que la segmentación automática produzca
los caracteres adecuados.

## Archivos del proyecto

- `license_plate_ocr.py`: carga de datos, HOG, entrenamiento, detección,
  reconocimiento, evaluación y guardado.
- `plate_ocr_visualization.py`: generación de gráficas e imágenes de diagnóstico.
- `README.md`: explicación del programa y de sus resultados.
- `artifacts/`: modelo serializado, generado al ejecutar el programa.
- `outputs/`: informes y gráficos generados al ejecutar el programa.

`artifacts/` y `outputs/` están excluidos de Git mediante `.gitignore`; se pueden
regenerar ejecutando el script.
