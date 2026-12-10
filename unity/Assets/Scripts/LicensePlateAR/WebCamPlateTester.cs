using System;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Threading.Tasks;
using TMPro;
using Unity.InferenceEngine;
using UnityEngine;
using UnityEngine.UI;

namespace ProyectoRAIA.LicensePlateAR
{
    /// <summary>
    /// Interfaz AR minimalista de cristal translúcido al margen izquierdo con:
    /// - Matrícula española realista (banda azul EU con 12 estrellas + 'E')
    /// - CONFIANZA (% · ÓPTIMA/ALTA/MEDIA) + barra cápsula verde menta
    /// - IMÁGENES COTEJADAS ("X de Y") + anillo radial 360°
    /// - HISTORIAL de lecturas previas con hora real
    /// </summary>
    public class WebCamPlateTester : MonoBehaviour
    {
        [Header("Cámara")]
        [Tooltip("Palabra clave para priorizar la cámara virtual (ej. OBS Virtual Camera, DroidCam).")]
        [SerializeField] private string preferredCameraKeyword = "OBS Virtual Camera";
        [SerializeField] private int processingWidth = 640;
        [SerializeField] private float activeAnalysisInterval = 0.08f;
        [SerializeField] private float idleOrLockedInterval = 0.22f;

        [Header("Reconocimiento (YOLOv8n + HOG/SVM español NNNN LLL)")]
        [Tooltip("Arrastra Assets/Models/license_plate_yolo.onnx para localizar matrículas con YOLO (si se deja vacío usa el detector clásico).")]
        [SerializeField] private ModelAsset yoloModelAsset;
        [SerializeField] private BackendType yoloBackend = BackendType.GPUCompute;
        [SerializeField] private string weightsFileName = "plate_svm_weights.json";
        [SerializeField] private int minVotesToConfirm = 2;
        [SerializeField] private bool strictSpanishOnly = true;
        [SerializeField] private float minConfidence = 0.62f;

        [Header("Vehículo (YOLO COCO + Ollama Marca/Color)")]
        [Tooltip("Arrastra Assets/Models/yolov8n_coco.onnx para recortar el coche exacto antes de enviarlo a Ollama.")]
        [SerializeField] private ModelAsset vehicleYoloModelAsset;
        [SerializeField] private bool enableOllamaVehicleInfo = true;
        [SerializeField] private string ollamaEndpoint = "http://127.0.0.1:11434/api/generate";
        [SerializeField] private string ollamaModel = "qwen2.5vl:7b";
        [SerializeField] private int minVotesBeforeOllama = 3;
        [Tooltip("Segundos que se recuerda marca/color antes de volver a verificar (ideal para control de barrera anti-clonación).")]
        [SerializeField] private float vehicleCacheTtlSeconds = 300f;

        [Header("Interfaz")]
        [SerializeField] private TMP_FontAsset uiFont;

        [Header("Suavizado visual")]
        [SerializeField] private float boxSmoothSpeed = 14f;
        [SerializeField] private float holdSecondsAfterLoss = 1.35f;

        private struct PlateHistoryEntry
        {
            public int PreviousCount;
            public string LastTimeFormatted;
        }

        private WebCamTexture _webCam;
        private WebCamDevice[] _devices;
        private int _currentDeviceIndex;

        private HogSvmClassifier _classifier;
        private PlateZoneDetector _detector;
        private YoloPlateDetectorUnity _yoloDetector;
        private YoloVehicleDetectorUnity _vehicleDetector;
        private OllamaVehicleIdentifier _ollamaIdentifier;
        private PlateTemporalStabilizer _stabilizer;

        private Color32[] _pixelBuffer;
        private Color32[] _workerFullPixels;
        private byte[] _rgbWorkBuffer;
        private int _procW;
        private int _procH;
        private float _lastDispatchTime;
        private bool _isReady;

        // Estado compartido con el hilo trabajador
        private volatile bool _isAnalyzing;
        private readonly object _resultLock = new object();
        private bool _hasNewWorkerResult;
        private PlateRecognitionResult _pendingWorkerResult;
        private bool _hasYoloPresence;
        private Rect _lastYoloViewportRect;
        private float _lastYoloSeenTime;

        // Historial de matrículas vistas en la sesión
        private readonly Dictionary<string, PlateHistoryEntry> _plateHistory =
            new Dictionary<string, PlateHistoryEntry>();
        private string _activeTrackPlate = string.Empty;

        // Referencias UI
        private RawImage _previewImage;
        private RectTransform _plateReticle;
        private CanvasGroup _reticleGroup;
        private RectTransform _cardRect;
        private CanvasGroup _idleGroup;
        private CanvasGroup _expandedGroup;
        private TextMeshProUGUI _idleStatusText;
        private Image _idlePulseDot;
        private TextMeshProUGUI _plateValueText;
        private TextMeshProUGUI _confidenceStatusText;
        private Image _confidenceFillBar;
        private Image _confidenceGlowBar;
        private TextMeshProUGUI _imagesCheckedText;
        private Image _radialRingFill;
        private Image _radialRingGlow;
        private Image _ringStartCap;
        private Image _ringEndCap;
        private Image _vehicleColorDot;
        private Image _vehicleColorDotRing;
        private TextMeshProUGUI _vehicleInfoText;
        private TextMeshProUGUI _historyText;

        // Estado visual suavizado
        private bool _hasActiveOverlay;
        private bool _isCardExpanded;
        private string _idleBaseMessage = "Esperando matrícula";
        private Rect _targetRect;
        private Rect _currentRect;
        private float _targetConfFill;
        private float _displayedConfFill;
        private float _targetRingFill;
        private float _displayedRingFill;
        private float _lastValidDetectionTime;

        private static readonly Vector2 CompactCardSize = new Vector2(236f, 54f);
        private static readonly Vector2 ExpandedCardSize = new Vector2(280f, 366f);

        private static readonly Color MintAccent = new Color(0.10f, 0.90f, 0.61f, 1f);
        private static readonly Color AmberAccent = new Color(0.98f, 0.76f, 0.22f, 1f);
        private static readonly Color LabelMuted = new Color(1f, 1f, 1f, 0.56f);

        private void Start()
        {
#if !UNITY_EDITOR && (UNITY_ANDROID || UNITY_IOS)
            enabled = false;
            return;
#else
            BuildCardUi();

            string weightsPath = Path.Combine(Application.streamingAssetsPath, weightsFileName);
            if (!File.Exists(weightsPath))
            {
                UpdateHudIdle("ERROR");
                Debug.LogError($"[WebCamPlateTester] No se encontró {weightsPath}");
                return;
            }

            _classifier = new HogSvmClassifier(File.ReadAllText(weightsPath));
            _detector = new PlateZoneDetector(_classifier);
            if (yoloModelAsset != null)
            {
                _yoloDetector = new YoloPlateDetectorUnity(yoloModelAsset, yoloBackend);
                Debug.Log("[WebCamPlateTester] YOLOv8n ONNX activo para localización de matrículas + HOG/SVM para OCR.");
            }
            if (vehicleYoloModelAsset != null)
            {
                _vehicleDetector = new YoloVehicleDetectorUnity(vehicleYoloModelAsset, yoloBackend);
                Debug.Log("[WebCamPlateTester] YOLOv8n COCO activo para recorte de vehículos.");
            }
            _ollamaIdentifier = new OllamaVehicleIdentifier(vehicleCacheTtlSeconds);
            _stabilizer = new PlateTemporalStabilizer(1.50f, minVotesToConfirm, 1.15f);

            _devices = WebCamTexture.devices;
            if (_devices == null || _devices.Length == 0)
            {
                UpdateHudIdle("SIN CÁM");
                return;
            }

            _currentDeviceIndex = PickPreferredCameraIndex(_devices);
            StartCamera(_currentDeviceIndex);
            _isReady = true;
#endif
        }

        private int PickPreferredCameraIndex(WebCamDevice[] devices)
        {
            string[] keywords = { preferredCameraKeyword, "OBS Virtual Camera", "DroidCam", "OBS", "Virtual" };
            foreach (string kw in keywords)
            {
                if (string.IsNullOrEmpty(kw)) continue;
                for (int i = 0; i < devices.Length; i++)
                {
                    if (devices[i].name.IndexOf(kw, StringComparison.OrdinalIgnoreCase) >= 0)
                        return i;
                }
            }
            return 0;
        }

        private void StartCamera(int index)
        {
            if (_webCam != null)
            {
                _webCam.Stop();
                Destroy(_webCam);
            }

            string camName = _devices[index].name;
            _webCam = new WebCamTexture(camName);
            _webCam.Play();

            if (_previewImage != null)
            {
                _previewImage.texture = _webCam;
                _previewImage.color = Color.white;
            }

            _pixelBuffer = null;
            _stabilizer?.Reset();
            _hasActiveOverlay = false;
            UpdateHudIdle("---- ---");
            Debug.Log($"[WebCamPlateTester] Usando cámara [{index}]: {camName}");
        }

        private void Update()
        {
            if (!_isReady || _webCam == null || !_webCam.isPlaying)
                return;

            ConsumeWorkerResult();
            UpdateVisualAnimations();

            if (_webCam.width < 64 || _webCam.height < 64)
                return;

            if (_previewImage != null)
            {
                float scaleY = _webCam.videoVerticallyMirrored ? -1f : 1f;
                _previewImage.rectTransform.localScale = new Vector3(1f, scaleY, 1f);
            }

            // 1. Si hay inferencia YOLO asíncrona en GPU, recogemos resultado sin bloquear el Main Thread
            if (_yoloDetector != null && _yoloDetector.TryCollectAsyncBoxes(out var yoloBoxes))
            {
                HandleYoloBoxesReady(yoloBoxes);
            }

            // 2. Frecuencia adaptativa: rápida (0.08s) al confirmar/mover, relajada (0.22s) en reposo o ya consolidada
            bool isLockedAndSteady = _isCardExpanded && _stabilizer != null && _stabilizer.CurrentWinnerVotes >= 8;
            bool isLongIdle = !_isCardExpanded && (Time.time - _lastValidDetectionTime) > 1.5f;
            float targetInterval = (isLockedAndSteady || isLongIdle) ? idleOrLockedInterval : activeAnalysisInterval;

            bool yoloBusy = _yoloDetector != null && _yoloDetector.IsAsyncBusy;
            if (!_isAnalyzing && !yoloBusy && Time.time - _lastDispatchTime >= targetInterval)
            {
                _lastDispatchTime = Time.time;
                DispatchFrameAnalysis();
            }
        }

        private void HandleYoloBoxesReady(System.Collections.Generic.List<(IntRect box, float confidence)> yoloBoxes)
        {
            if (yoloBoxes == null || yoloBoxes.Count == 0)
            {
                _hasYoloPresence = false;
                lock (_resultLock)
                {
                    _pendingWorkerResult = null;
                    _hasNewWorkerResult = true;
                }
                return;
            }

            int srcW = _webCam.width;
            int srcH = _webCam.height;
            bool mirrored = _webCam.videoVerticallyMirrored;

            if (_pixelBuffer == null || _pixelBuffer.Length != srcW * srcH)
            {
                _pixelBuffer = new Color32[srcW * srcH];
                _workerFullPixels = new Color32[srcW * srcH];
            }

            // Solo leemos píxeles de CPU cuando YOLO confirma que realmente hay matrícula (ahorra CPU en vacío)
            _webCam.GetPixels32(_pixelBuffer);
            Array.Copy(_pixelBuffer, _workerFullPixels, _pixelBuffer.Length);

            // Selección estable de objetivo cuando hay varias matrículas en pantalla:
            // si ya estamos siguiendo una, nos quedamos con la caja más cercana a ella;
            // si no, elegimos la más cercana al centro de la cámara (la que el usuario apunta).
            bool hasLockedTarget = _isCardExpanded && !string.IsNullOrEmpty(_activeTrackPlate);
            Vector2 trackedCenter = _targetRect.center;
            string trackedPlateKey = _activeTrackPlate;

            Rect selectedYoloRect = SelectTargetYoloRect(yoloBoxes, srcW, srcH, hasLockedTarget, trackedCenter);
            _lastYoloViewportRect = selectedYoloRect;
            _hasYoloPresence = true;
            _lastYoloSeenTime = Time.time;

            int fullW = srcW;
            int fullH = srcH;
            bool strict = strictSpanishOnly;
            float minConf = minConfidence;
            _isAnalyzing = true;

            Task.Run(() =>
            {
                try
                {
                    var detections = _detector.ReadFromYoloBoxes(
                        yoloBoxes, _workerFullPixels, fullW, fullH, mirrored,
                        true, strict, minConf
                    );
                    PlateRecognitionResult best = SelectTargetDetection(
                        detections, hasLockedTarget, trackedCenter, trackedPlateKey
                    );
                    lock (_resultLock)
                    {
                        _pendingWorkerResult = best;
                        _hasNewWorkerResult = true;
                    }
                }
                finally
                {
                    _isAnalyzing = false;
                }
            });
        }

        private static Rect SelectTargetYoloRect(
            System.Collections.Generic.List<(IntRect box, float confidence)> yoloBoxes,
            int srcW,
            int srcH,
            bool hasLockedTarget,
            Vector2 trackedCenter)
        {
            Vector2 anchor = hasLockedTarget ? trackedCenter : new Vector2(0.5f, 0.5f);
            Rect bestRect = default;
            float bestDist = float.MaxValue;

            for (int i = 0; i < yoloBoxes.Count; i++)
            {
                IntRect b = yoloBoxes[i].box;
                Rect vr = new Rect(
                    b.X / (float)srcW,
                    1f - (b.Bottom / (float)srcH),
                    b.Width / (float)srcW,
                    b.Height / (float)srcH
                );
                float d = Vector2.Distance(vr.center, anchor);
                if (d < bestDist)
                {
                    bestDist = d;
                    bestRect = vr;
                }
            }
            return bestRect;
        }

        private static PlateRecognitionResult SelectTargetDetection(
            System.Collections.Generic.List<PlateRecognitionResult> detections,
            bool hasLockedTarget,
            Vector2 trackedCenter,
            string trackedPlateKey)
        {
            if (detections == null || detections.Count == 0)
                return null;

            // 1. Si ya seguimos una matrícula, SOLO aceptamos lecturas en su misma zona
            // (así un segundo coche en el plano jamás roba el foco ni resetea el acumulador).
            if (hasLockedTarget)
            {
                PlateRecognitionResult closest = null;
                float bestDist = float.MaxValue;
                for (int i = 0; i < detections.Count; i++)
                {
                    var det = detections[i];
                    float d = Vector2.Distance(det.ViewportRect.center, trackedCenter);
                    if (!string.IsNullOrEmpty(trackedPlateKey) && det.Text == trackedPlateKey && d < 0.30f)
                        return det;
                    if (d < bestDist)
                    {
                        bestDist = d;
                        closest = det;
                    }
                }
                return (closest != null && bestDist < 0.25f) ? closest : null;
            }

            if (detections.Count == 1)
                return detections[0];

            // 2. Sin objetivo fijado aún: elegimos la matrícula más cercana al centro de la cámara (donde apunta el usuario)
            Vector2 screenCenter = new Vector2(0.5f, 0.5f);
            PlateRecognitionResult bestCenter = detections[0];
            float bestScore = float.NegativeInfinity;
            for (int i = 0; i < detections.Count; i++)
            {
                var det = detections[i];
                float distToCenter = Vector2.Distance(det.ViewportRect.center, screenCenter);
                float score = det.Confidence - distToCenter * 0.85f;
                if (score > bestScore)
                {
                    bestScore = score;
                    bestCenter = det;
                }
            }
            return bestCenter;
        }

        private void DispatchFrameAnalysis()
        {
            int srcW = _webCam.width;
            int srcH = _webCam.height;
            bool mirrored = _webCam.videoVerticallyMirrored;

            // Ruta rápida: YOLOv8n 100% asíncrono en GPU (0 ms de espera en Main Thread)
            if (_yoloDetector != null)
            {
                _yoloDetector.ScheduleAsync(_webCam, srcW, srcH, mirrored);
                return;
            }

            if (_pixelBuffer == null || _pixelBuffer.Length != srcW * srcH)
            {
                _pixelBuffer = new Color32[srcW * srcH];
                _workerFullPixels = new Color32[srcW * srcH];
                _procW = Mathf.Min(processingWidth, srcW);
                _procH = Mathf.Max(1, Mathf.RoundToInt(srcH * (_procW / (float)srcW)));
                _rgbWorkBuffer = new byte[_procW * _procH * 3];
            }

            _webCam.GetPixels32(_pixelBuffer);
            Array.Copy(_pixelBuffer, _workerFullPixels, _pixelBuffer.Length);

            int fullW = srcW;
            int fullH = srcH;
            bool strict = strictSpanishOnly;
            float minConf = minConfidence;

            // Ruta clásica de respaldo si no se asigna modelo YOLO
            float stepX = srcW / (float)_procW;
            float stepY = srcH / (float)_procH;

            for (int y = 0; y < _procH; y++)
            {
                int srcY = Mathf.Clamp(Mathf.FloorToInt(y * stepY), 0, srcH - 1);
                int unityRow = mirrored ? srcY : (srcH - 1 - srcY);
                int srcRowBase = unityRow * srcW;
                int dstRowBase = y * _procW * 3;

                for (int x = 0; x < _procW; x++)
                {
                    int srcX = Mathf.Clamp(Mathf.FloorToInt(x * stepX), 0, srcW - 1);
                    Color32 c = _pixelBuffer[srcRowBase + srcX];
                    int dstIdx = dstRowBase + x * 3;
                    _rgbWorkBuffer[dstIdx] = c.r;
                    _rgbWorkBuffer[dstIdx + 1] = c.g;
                    _rgbWorkBuffer[dstIdx + 2] = c.b;
                }
            }

            int w = _procW;
            int h = _procH;
            _isAnalyzing = true;

            Task.Run(() =>
            {
                try
                {
                    var detections = _detector.DetectAndReadMultiRes(
                        _rgbWorkBuffer, w, h,
                        _workerFullPixels, fullW, fullH, mirrored,
                        true, strict, minConf
                    );
                    PlateRecognitionResult best = detections.Count > 0 ? detections[0] : null;
                    lock (_resultLock)
                    {
                        _pendingWorkerResult = best;
                        _hasNewWorkerResult = true;
                    }
                }
                finally
                {
                    _isAnalyzing = false;
                }
            });
        }

        private void ConsumeWorkerResult()
        {
            PlateRecognitionResult latest;
            lock (_resultLock)
            {
                if (!_hasNewWorkerResult)
                    return;
                latest = _pendingWorkerResult;
                _hasNewWorkerResult = false;
            }

            bool hasStable = _stabilizer.Update(
                latest,
                Time.time,
                out string stableText,
                out float stableConf,
                out Rect stableViewportRect
            );

            // Si YOLO sigue viendo la matrícula en la misma zona aunque un frame borroso
            // no haya dado lectura OCR completa, mantenemos la tarjeta fija y seguimos moviendo la retícula.
            bool yoloStillTrackingSamePlate =
                _yoloDetector != null &&
                _hasYoloPresence &&
                !string.IsNullOrEmpty(_activeTrackPlate) &&
                (Time.time - _lastYoloSeenTime) <= 0.65f &&
                Vector2.Distance(_targetRect.center, _lastYoloViewportRect.center) < 0.28f;

            if (yoloStillTrackingSamePlate && latest == null)
            {
                _stabilizer.KeepAlive(Time.time);
                _lastValidDetectionTime = Time.time;
                _targetRect = _lastYoloViewportRect;
                _hasActiveOverlay = true;
                if (!hasStable)
                    return;
            }

            if (hasStable)
            {
                string formatted = HogSvmClassifier.FormatWithSpace(stableText);
                _targetRect = latest != null ? stableViewportRect : (yoloStillTrackingSamePlate ? _lastYoloViewportRect : stableViewportRect);
                if (!_hasActiveOverlay)
                    _currentRect = _targetRect;
                if (latest != null)
                    _lastValidDetectionTime = Time.time;

                if (Time.time - _lastValidDetectionTime <= holdSecondsAfterLoss)
                {
                    if (_activeTrackPlate != stableText)
                    {
                        // Si solo cambió 1-2 letras por mejora del consenso sobre el MISMO coche,
                        // actualizamos el texto sin reiniciar el barrido ni ensuciar el historial.
                        bool isSamePlateRefinement =
                            !string.IsNullOrEmpty(_activeTrackPlate) &&
                            CountCharDiffs(_activeTrackPlate, stableText) <= 2;

                        if (!isSamePlateRefinement)
                        {
                            CommitActivePlateToHistory();
                            _displayedConfFill = 0f;
                            _displayedRingFill = 0f;
                        }
                        _activeTrackPlate = stableText;
                    }

                    // La retícula sigue activa mientras haya lectura reciente o YOLO siga fijado en la placa
                    _hasActiveOverlay = yoloStillTrackingSamePlate || (Time.time - _lastValidDetectionTime) <= 0.50f;

                    UpdateHudDetected(
                        formatted,
                        stableText,
                        stableConf,
                        _stabilizer.CurrentWinnerVotes,
                        _stabilizer.TotalReadingsInTrack
                    );
                }
                else
                {
                    CommitActivePlateToHistory();
                    _hasActiveOverlay = false;
                    UpdateHudIdle("---- ---");
                }
            }
            else if (!yoloStillTrackingSamePlate && Time.time - _lastValidDetectionTime > holdSecondsAfterLoss)
            {
                CommitActivePlateToHistory();
                _hasActiveOverlay = false;
                UpdateHudIdle("---- ---");
            }
        }

        private static int CountCharDiffs(string a, string b)
        {
            if (string.IsNullOrEmpty(a) || string.IsNullOrEmpty(b) || a.Length != b.Length)
                return 7;
            int diffs = 0;
            for (int i = 0; i < a.Length; i++)
                if (a[i] != b[i]) diffs++;
            return diffs;
        }

        private void CommitActivePlateToHistory()
        {
            if (string.IsNullOrEmpty(_activeTrackPlate))
                return;

            string nowStr = DateTime.Now.ToString("HH:mm");
            if (_plateHistory.TryGetValue(_activeTrackPlate, out var entry))
            {
                entry.PreviousCount++;
                entry.LastTimeFormatted = nowStr;
                _plateHistory[_activeTrackPlate] = entry;
            }
            else
            {
                _plateHistory[_activeTrackPlate] = new PlateHistoryEntry
                {
                    PreviousCount = 1,
                    LastTimeFormatted = nowStr
                };
            }
            _activeTrackPlate = string.Empty;
        }

        private void UpdateVisualAnimations()
        {
            // Crecimiento suave y elegante para la barra de confianza y el anillo radial
            float k = 1f - Mathf.Exp(-3.2f * Time.deltaTime);

            // Animación fluida estilo Dynamic Island (colapsada <-> expandida)
            if (_cardRect != null)
            {
                Vector2 targetSize = _isCardExpanded ? ExpandedCardSize : CompactCardSize;
                _cardRect.sizeDelta = Vector2.Lerp(_cardRect.sizeDelta, targetSize, 1f - Mathf.Exp(-5.5f * Time.deltaTime));
            }
            if (_idleGroup != null)
            {
                float targetIdleAlpha = _isCardExpanded ? 0f : 1f;
                _idleGroup.alpha = Mathf.MoveTowards(_idleGroup.alpha, targetIdleAlpha, Time.deltaTime * 4.5f);
            }
            if (_expandedGroup != null)
            {
                float targetExpAlpha = _isCardExpanded ? 1f : 0f;
                _expandedGroup.alpha = Mathf.MoveTowards(_expandedGroup.alpha, targetExpAlpha, Time.deltaTime * 3.5f);
            }

            // Puntos suspensivos dinámicos + pulso sutil cuando está esperando matrícula
            if (!_isCardExpanded)
            {
                if (_idleStatusText != null)
                {
                    int dotCount = ((int)(Time.time / 0.42f)) % 4;
                    string dots = dotCount == 0 ? "" : (dotCount == 1 ? "." : (dotCount == 2 ? ".." : "..."));
                    _idleStatusText.text = _idleBaseMessage + dots;
                }
                if (_idlePulseDot != null)
                {
                    float pulse = 0.42f + 0.48f * (0.5f + 0.5f * Mathf.Sin(Time.time * 3.4f));
                    _idlePulseDot.color = new Color(MintAccent.r, MintAccent.g, MintAccent.b, pulse);
                }
            }

            if (_confidenceFillBar != null)
            {
                _displayedConfFill = Mathf.Lerp(_displayedConfFill, _targetConfFill, k);
                bool showFill = _displayedConfFill > 0.02f;
                if (_confidenceFillBar.enabled != showFill)
                    _confidenceFillBar.enabled = showFill;
                if (_confidenceGlowBar != null && _confidenceGlowBar.enabled != showFill)
                    _confidenceGlowBar.enabled = showFill;

                if (showFill)
                {
                    float clamped = Mathf.Clamp01(_displayedConfFill);
                    var rt = _confidenceFillBar.rectTransform;
                    rt.anchorMin = Vector2.zero;
                    rt.anchorMax = new Vector2(clamped, 1f);
                    rt.offsetMin = Vector2.zero;
                    rt.offsetMax = Vector2.zero;

                    if (_confidenceGlowBar != null)
                    {
                        var grt = _confidenceGlowBar.rectTransform;
                        grt.anchorMin = Vector2.zero;
                        grt.anchorMax = new Vector2(clamped, 1f);
                        grt.offsetMin = new Vector2(-6f, -7f);
                        grt.offsetMax = new Vector2(6f, 7f);
                    }
                }
            }
            if (_radialRingFill != null)
            {
                float ringK = 1f - Mathf.Exp(-2.2f * Time.deltaTime);
                _displayedRingFill = Mathf.Lerp(_displayedRingFill, _targetRingFill, ringK);
                _radialRingFill.fillAmount = _displayedRingFill;
                if (_radialRingGlow != null)
                    _radialRingGlow.fillAmount = _displayedRingFill;

                bool showCaps = _displayedRingFill > 0.01f && _displayedRingFill < 0.995f;
                if (_ringStartCap != null)
                    _ringStartCap.enabled = showCaps;
                if (_ringEndCap != null)
                {
                    _ringEndCap.enabled = showCaps;
                    if (showCaps)
                    {
                        const float orbitR = 15.75f; // (56 / 128) * 36
                        float rad = _displayedRingFill * Mathf.PI * 2f;
                        _ringEndCap.rectTransform.anchoredPosition = new Vector2(
                            Mathf.Sin(rad) * orbitR,
                            Mathf.Cos(rad) * orbitR
                        );
                    }
                }
            }

            if (_plateReticle == null || _reticleGroup == null)
                return;

            float targetAlpha = _hasActiveOverlay ? 1f : 0f;
            _reticleGroup.alpha = Mathf.MoveTowards(_reticleGroup.alpha, targetAlpha, Time.deltaTime * 8f);

            if (_reticleGroup.alpha <= 0.01f)
            {
                if (_plateReticle.gameObject.activeSelf)
                    _plateReticle.gameObject.SetActive(false);
                return;
            }

            if (!_plateReticle.gameObject.activeSelf)
                _plateReticle.gameObject.SetActive(true);

            float t = 1f - Mathf.Exp(-boxSmoothSpeed * Time.deltaTime);
            _currentRect = new Rect(
                Mathf.Lerp(_currentRect.x, _targetRect.x, t),
                Mathf.Lerp(_currentRect.y, _targetRect.y, t),
                Mathf.Lerp(_currentRect.width, _targetRect.width, t),
                Mathf.Lerp(_currentRect.height, _targetRect.height, t)
            );

            _plateReticle.anchorMin = new Vector2(_currentRect.xMin, _currentRect.yMin);
            _plateReticle.anchorMax = new Vector2(_currentRect.xMax, _currentRect.yMax);
            _plateReticle.offsetMin = new Vector2(-6f, -6f);
            _plateReticle.offsetMax = new Vector2(6f, 6f);
        }

        private void UpdateHudDetected(string formattedPlate, string rawKey, float confidence, int winnerVotes, int totalReadings)
        {
            _isCardExpanded = true;

            if (_plateValueText != null)
            {
                _plateValueText.text = formattedPlate;
                _plateValueText.color = new Color(0.08f, 0.09f, 0.11f, 1f);
            }

            float pct = confidence * 100f;
            string quality = pct >= 90f ? "ÓPTIMA" : (pct >= 80f ? "ALTA" : "MEDIA");
            Color accent = pct >= 80f ? MintAccent : AmberAccent;

            if (_confidenceStatusText != null)
            {
                _confidenceStatusText.text = string.Format(CultureInfo.InvariantCulture, "{0:0.0}% · {1}", pct, quality);
                _confidenceStatusText.color = accent;
            }
            if (_confidenceFillBar != null)
                _confidenceFillBar.color = pct >= 80f ? Color.white : AmberAccent;
            if (_confidenceGlowBar != null)
                _confidenceGlowBar.color = pct >= 80f ? new Color(0.10f, 0.94f, 0.65f, 0.42f) : new Color(0.98f, 0.76f, 0.22f, 0.35f);
            _targetConfFill = Mathf.Clamp01(confidence);

            if (_imagesCheckedText != null)
                _imagesCheckedText.text = $"{winnerVotes} de {totalReadings}";
            _targetRingFill = totalReadings > 0 ? Mathf.Clamp01(winnerVotes / (float)totalReadings) : 0f;

            UpdateVehicleInfoRow(rawKey, winnerVotes);

            if (_historyText != null)
            {
                if (_plateHistory.TryGetValue(rawKey, out var hist))
                {
                    string plural = hist.PreviousCount == 1 ? "lectura previa" : "lecturas previas";
                    _historyText.text = $"{hist.PreviousCount} {plural} · {hist.LastTimeFormatted}";
                }
                else
                {
                    _historyText.text = $"Primera lectura · {DateTime.Now:HH:mm}";
                }
            }
        }

        private void UpdateVehicleInfoRow(string plateKey, int winnerVotes)
        {
            if (_vehicleInfoText == null || _ollamaIdentifier == null)
                return;

            if (!enableOllamaVehicleInfo)
            {
                SetVehicleUi("Desactivado", new Color(1f, 1f, 1f, 0.25f), false);
                return;
            }

            if (_ollamaIdentifier.TryGetCached(plateKey, out var cached))
            {
                SetVehicleUi($"{cached.Brand} · {cached.ColorName}", cached.SwatchColor, true);
                return;
            }

            if (_ollamaIdentifier.IsQueryInFlight(plateKey))
            {
                SetVehicleUi("Identificando...", new Color(1f, 1f, 1f, 0.35f), false);
                return;
            }

            if (winnerVotes < minVotesBeforeOllama)
            {
                SetVehicleUi("Confirmando...", new Color(1f, 1f, 1f, 0.28f), false);
                return;
            }

            if (_webCam == null || !_webCam.isPlaying || _pixelBuffer == null)
                return;

            // Recortamos el coche exacto (1 sola vez por matrícula) y consultamos a Ollama en segundo plano
            int srcW = _webCam.width;
            int srcH = _webCam.height;
            bool mirrored = _webCam.videoVerticallyMirrored;
            byte[] vehicleJpeg = _vehicleDetector != null
                ? _vehicleDetector.CropVehicleJpegForPlate(_webCam, _pixelBuffer, srcW, srcH, mirrored, _targetRect, 512)
                : YoloVehicleDetectorUnity.CropGeometricFallbackJpeg(_pixelBuffer, srcW, srcH, mirrored, _targetRect, 512);

            SetVehicleUi("Identificando...", new Color(1f, 1f, 1f, 0.35f), false);
            _ollamaIdentifier.RequestIdentification(
                this,
                plateKey,
                vehicleJpeg,
                ollamaEndpoint,
                ollamaModel,
                (returnedPlate, info) =>
                {
                    if (_activeTrackPlate != returnedPlate)
                        return;
                    if (info.IsValid)
                        SetVehicleUi($"{info.Brand} · {info.ColorName}", info.SwatchColor, true);
                    else
                        SetVehicleUi("Ollama sin conexión", new Color(1f, 1f, 1f, 0.25f), false);
                }
            );
        }

        private void SetVehicleUi(string text, Color dotColor, bool showColorSwatch)
        {
            if (_vehicleInfoText != null)
            {
                _vehicleInfoText.text = text;
                _vehicleInfoText.color = showColorSwatch ? Color.white : new Color(1f, 1f, 1f, 0.60f);
            }
            if (_vehicleColorDot != null)
            {
                _vehicleColorDot.color = dotColor;
                _vehicleColorDot.enabled = showColorSwatch;
            }
            if (_vehicleColorDotRing != null)
            {
                _vehicleColorDotRing.enabled = showColorSwatch;
            }
        }

        private void UpdateHudIdle(string placeholder)
        {
            _isCardExpanded = false;
            _idleBaseMessage = (placeholder == "ERROR" || placeholder == "SIN CÁM")
                ? placeholder
                : "Esperando matrícula";

            _targetConfFill = 0f;
            _targetRingFill = 0f;
        }

        private void BuildCardUi()
        {
            TMP_FontAsset font = uiFont != null ? uiFont : TMP_Settings.defaultFontAsset;

            Sprite cardSprite = CreateSmokedGlassCardSprite(256, 40f, 2f);
            Sprite plateSprite = CreateSpanishPlateSprite(512, 116);
            Sprite pillSprite = CreateSolidRoundedSprite(64, 30f);
            Sprite gradientPillSprite = CreateGradientPillSprite(256, 32);
            Sprite glowSprite = CreateSoftGlowSprite(128, 48);
            Sprite ringSprite = CreateRingSprite(128, 12f);
            Sprite ringGlowSprite = CreateRingGlowSprite(160, 12f, 13f);
            Sprite capCircleSprite = CreateCircleSprite(32);

            var canvasGo = new GameObject("WebCamARPreviewCanvas");
            var canvas = canvasGo.AddComponent<Canvas>();
            canvas.renderMode = RenderMode.ScreenSpaceOverlay;
            canvas.sortingOrder = 100;
            var scaler = canvasGo.AddComponent<CanvasScaler>();
            scaler.uiScaleMode = CanvasScaler.ScaleMode.ScaleWithScreenSize;
            scaler.referenceResolution = new Vector2(1280f, 720f);
            scaler.matchWidthOrHeight = 0.5f;

            // 1. Vídeo a pantalla completa
            var rawGo = new GameObject("CameraFeed");
            rawGo.transform.SetParent(canvasGo.transform, false);
            _previewImage = rawGo.AddComponent<RawImage>();
            _previewImage.color = Color.black;
            StretchFull(_previewImage.rectTransform);

            // 2. Retícula minimalista de esquinas sobre la matrícula
            var reticleGo = new GameObject("PlateFocusReticle");
            reticleGo.transform.SetParent(canvasGo.transform, false);
            _plateReticle = reticleGo.AddComponent<RectTransform>();
            _reticleGroup = reticleGo.AddComponent<CanvasGroup>();
            _reticleGroup.alpha = 0f;
            BuildCornerBrackets(reticleGo.transform, 14f, 2f, new Color(1f, 1f, 1f, 0.88f));
            reticleGo.SetActive(false);

            // 3. Tarjeta de cristal ahumado al margen izquierdo (colapsa a cápsula en espera, se expande al detectar)
            var cardGo = new GameObject("PlateGlassCard");
            cardGo.transform.SetParent(canvasGo.transform, false);
            var cardImg = cardGo.AddComponent<Image>();
            cardImg.sprite = cardSprite;
            cardImg.type = Image.Type.Sliced;
            cardImg.pixelsPerUnitMultiplier = 2f;
            cardImg.color = Color.white;
            cardGo.AddComponent<RectMask2D>();

            _cardRect = cardImg.rectTransform;
            _cardRect.anchorMin = new Vector2(0f, 0.5f);
            _cardRect.anchorMax = new Vector2(0f, 0.5f);
            _cardRect.pivot = new Vector2(0f, 0.5f);
            _cardRect.sizeDelta = CompactCardSize;
            _cardRect.anchoredPosition = new Vector2(24f, 0f);

            // --- CONTENIDO COMPACTO (ESPERANDO MATRÍCULA...) ---
            var idleGo = new GameObject("IdleContent");
            idleGo.transform.SetParent(cardGo.transform, false);
            _idleGroup = idleGo.AddComponent<CanvasGroup>();
            _idleGroup.alpha = 1f;
            StretchFull(idleGo.AddComponent<RectTransform>());

            var dotGo = new GameObject("IdlePulseDot");
            dotGo.transform.SetParent(idleGo.transform, false);
            _idlePulseDot = dotGo.AddComponent<Image>();
            _idlePulseDot.sprite = capCircleSprite;
            _idlePulseDot.color = MintAccent;
            var dotRt = _idlePulseDot.rectTransform;
            dotRt.anchorMin = new Vector2(0f, 0.5f);
            dotRt.anchorMax = new Vector2(0f, 0.5f);
            dotRt.pivot = new Vector2(0f, 0.5f);
            dotRt.sizeDelta = new Vector2(9f, 9f);
            dotRt.anchoredPosition = new Vector2(20f, 0f);

            var idleTxtGo = new GameObject("IdleStatusText");
            idleTxtGo.transform.SetParent(idleGo.transform, false);
            _idleStatusText = idleTxtGo.AddComponent<TextMeshProUGUI>();
            if (font != null) _idleStatusText.font = font;
            _idleStatusText.text = "Esperando matrícula...";
            _idleStatusText.fontSize = 15.5f;
            _idleStatusText.fontStyle = FontStyles.Bold;
            _idleStatusText.color = Color.white;
            _idleStatusText.alignment = TextAlignmentOptions.MidlineLeft;
            _idleStatusText.characterSpacing = 1.0f;
            _idleStatusText.extraPadding = true;
            _idleStatusText.textWrappingMode = TextWrappingModes.NoWrap;
            var idleTxtRt = _idleStatusText.rectTransform;
            idleTxtRt.anchorMin = new Vector2(0f, 0.5f);
            idleTxtRt.anchorMax = new Vector2(1f, 0.5f);
            idleTxtRt.pivot = new Vector2(0f, 0.5f);
            idleTxtRt.offsetMin = new Vector2(38f, -14f);
            idleTxtRt.offsetMax = new Vector2(-16f, 14f);

            // --- CONTENIDO EXPANDIDO (FICHA COMPLETA) ---
            var expandedGo = new GameObject("ExpandedContent");
            expandedGo.transform.SetParent(cardGo.transform, false);
            _expandedGroup = expandedGo.AddComponent<CanvasGroup>();
            _expandedGroup.alpha = 0f;
            var expRt = expandedGo.AddComponent<RectTransform>();
            expRt.anchorMin = new Vector2(0f, 1f);
            expRt.anchorMax = new Vector2(0f, 1f);
            expRt.pivot = new Vector2(0f, 1f);
            expRt.sizeDelta = ExpandedCardSize;
            expRt.anchoredPosition = Vector2.zero;

            // --- MATRÍCULA ESPAÑOLA REALISTA ---
            var plateGo = new GameObject("SpanishPlateGraphic");
            plateGo.transform.SetParent(expandedGo.transform, false);
            var plateImg = plateGo.AddComponent<Image>();
            plateImg.sprite = plateSprite;
            plateImg.color = Color.white;
            var plateRt = plateImg.rectTransform;
            plateRt.anchorMin = new Vector2(0.5f, 1f);
            plateRt.anchorMax = new Vector2(0.5f, 1f);
            plateRt.pivot = new Vector2(0.5f, 1f);
            plateRt.sizeDelta = new Vector2(240f, 54f);
            plateRt.anchoredPosition = new Vector2(0f, -20f);

            // Letra 'E' en la banda azul izquierda
            CreateTmpLabel(
                plateGo.transform, font, "E", 13.5f, Color.white,
                new Vector2(2f, -31f), new Vector2(24f, 18f),
                FontStyles.Bold, TextAlignmentOptions.Center, 0f
            );

            // Texto de la matrícula sobre la zona blanca (negrita gruesa SDF tipo matrícula real)
            _plateValueText = CreateTmpLabel(
                plateGo.transform, font, "---- ---", 35f, new Color(0.06f, 0.07f, 0.09f, 0.35f),
                new Vector2(28f, -2f), new Vector2(208f, 50f),
                FontStyles.Bold, TextAlignmentOptions.Center, 1.5f
            );
            // Engrosamiento vectorial SDF real (FaceDilate) para que no se vea fino
            var plateMat = new Material(_plateValueText.fontSharedMaterial);
            plateMat.SetFloat(ShaderUtilities.ID_FaceDilate, 0.24f);
            _plateValueText.fontMaterial = plateMat;

            // Separador 1
            CreateDivider(expandedGo.transform, -90f);

            // --- SECCIÓN CONFIANZA ---
            CreateTmpLabel(
                expandedGo.transform, font, "CONFIANZA", 10.5f, LabelMuted,
                new Vector2(20f, -104f), new Vector2(96f, 16f),
                FontStyles.Normal, TextAlignmentOptions.MidlineLeft, 2.5f
            );
            _confidenceStatusText = CreateTmpLabel(
                expandedGo.transform, font, "—", 11.5f, MintAccent,
                new Vector2(116f, -104f), new Vector2(144f, 16f),
                FontStyles.Bold, TextAlignmentOptions.MidlineRight, 1f
            );

            var barTrackGo = new GameObject("ConfidenceTrack");
            barTrackGo.transform.SetParent(expandedGo.transform, false);
            var barTrackImg = barTrackGo.AddComponent<Image>();
            barTrackImg.sprite = pillSprite;
            barTrackImg.type = Image.Type.Sliced;
            barTrackImg.pixelsPerUnitMultiplier = 8f;
            barTrackImg.color = new Color(1f, 1f, 1f, 0.14f);
            var barTrackRt = barTrackImg.rectTransform;
            barTrackRt.anchorMin = new Vector2(0f, 1f);
            barTrackRt.anchorMax = new Vector2(0f, 1f);
            barTrackRt.pivot = new Vector2(0f, 1f);
            barTrackRt.anchoredPosition = new Vector2(20f, -128f);
            barTrackRt.sizeDelta = new Vector2(240f, 8f);

            // Halo luminoso suave bajo la barra de progreso
            var barGlowGo = new GameObject("ConfidenceGlow");
            barGlowGo.transform.SetParent(barTrackGo.transform, false);
            _confidenceGlowBar = barGlowGo.AddComponent<Image>();
            _confidenceGlowBar.sprite = glowSprite;
            _confidenceGlowBar.type = Image.Type.Sliced;
            _confidenceGlowBar.pixelsPerUnitMultiplier = 2f;
            _confidenceGlowBar.color = new Color(0.10f, 0.94f, 0.65f, 0.42f);
            _confidenceGlowBar.enabled = false;
            StretchFull(_confidenceGlowBar.rectTransform);

            var barFillGo = new GameObject("ConfidenceFill");
            barFillGo.transform.SetParent(barTrackGo.transform, false);
            _confidenceFillBar = barFillGo.AddComponent<Image>();
            _confidenceFillBar.sprite = gradientPillSprite;
            _confidenceFillBar.type = Image.Type.Sliced;
            _confidenceFillBar.pixelsPerUnitMultiplier = 4f;
            _confidenceFillBar.color = Color.white;
            _confidenceFillBar.enabled = false;
            StretchFull(_confidenceFillBar.rectTransform);

            // Separador 2
            CreateDivider(expandedGo.transform, -154f);

            // --- SECCIÓN IMÁGENES COTEJADAS + ANILLO RADIAL ---
            CreateTmpLabel(
                expandedGo.transform, font, "IMÁGENES COTEJADAS", 10.5f, LabelMuted,
                new Vector2(20f, -168f), new Vector2(180f, 16f),
                FontStyles.Normal, TextAlignmentOptions.MidlineLeft, 2f
            );
            _imagesCheckedText = CreateTmpLabel(
                expandedGo.transform, font, "0 de 0", 18f, Color.white,
                new Vector2(20f, -187f), new Vector2(170f, 24f),
                FontStyles.Bold, TextAlignmentOptions.MidlineLeft, 0f
            );

            var ringTrackGo = new GameObject("RadialRingTrack");
            ringTrackGo.transform.SetParent(expandedGo.transform, false);
            var ringTrackImg = ringTrackGo.AddComponent<Image>();
            ringTrackImg.sprite = ringSprite;
            ringTrackImg.color = new Color(1f, 1f, 1f, 0.15f);
            var ringRt = ringTrackImg.rectTransform;
            ringRt.anchorMin = new Vector2(1f, 1f);
            ringRt.anchorMax = new Vector2(1f, 1f);
            ringRt.pivot = new Vector2(1f, 1f);
            ringRt.anchoredPosition = new Vector2(-22f, -172f);
            ringRt.sizeDelta = new Vector2(36f, 36f);

            // Halo luminoso suave sincronizado con el anillo radial 360°
            var ringGlowGo = new GameObject("RadialRingGlow");
            ringGlowGo.transform.SetParent(ringTrackGo.transform, false);
            _radialRingGlow = ringGlowGo.AddComponent<Image>();
            _radialRingGlow.sprite = ringGlowSprite;
            _radialRingGlow.color = new Color(0.10f, 0.94f, 0.65f, 0.22f);
            _radialRingGlow.type = Image.Type.Filled;
            _radialRingGlow.fillMethod = Image.FillMethod.Radial360;
            _radialRingGlow.fillOrigin = (int)Image.Origin360.Top;
            _radialRingGlow.fillClockwise = true;
            _radialRingGlow.fillAmount = 0f;
            var ringGlowRt = _radialRingGlow.rectTransform;
            ringGlowRt.anchorMin = Vector2.zero;
            ringGlowRt.anchorMax = Vector2.one;
            ringGlowRt.offsetMin = new Vector2(-4f, -4f);
            ringGlowRt.offsetMax = new Vector2(4f, 4f);

            var ringFillGo = new GameObject("RadialRingFill");
            ringFillGo.transform.SetParent(ringTrackGo.transform, false);
            _radialRingFill = ringFillGo.AddComponent<Image>();
            _radialRingFill.sprite = ringSprite;
            _radialRingFill.color = MintAccent;
            _radialRingFill.type = Image.Type.Filled;
            _radialRingFill.fillMethod = Image.FillMethod.Radial360;
            _radialRingFill.fillOrigin = (int)Image.Origin360.Top;
            _radialRingFill.fillClockwise = true;
            _radialRingFill.fillAmount = 0f;
            StretchFull(_radialRingFill.rectTransform);

            // Puntas redondeadas estilo Apple Watch en inicio y fin del arco verde
            const float capDiameter = 3.45f; // (12 / 128) * 36
            _ringStartCap = CreateRingCap(ringTrackGo.transform, "RingStartCap", capCircleSprite, capDiameter, new Vector2(0f, 15.75f));
            _ringEndCap = CreateRingCap(ringTrackGo.transform, "RingEndCap", capCircleSprite, capDiameter, new Vector2(0f, 15.75f));

            // Separador 3
            CreateDivider(expandedGo.transform, -226f);

            // --- SECCIÓN VEHÍCULO (YOLO COCO + OLLAMA MARCA Y COLOR) ---
            CreateTmpLabel(
                expandedGo.transform, font, "VEHÍCULO", 10.5f, LabelMuted,
                new Vector2(20f, -240f), new Vector2(180f, 16f),
                FontStyles.Normal, TextAlignmentOptions.MidlineLeft, 2.5f
            );

            var swatchRingGo = new GameObject("VehicleColorRing");
            swatchRingGo.transform.SetParent(expandedGo.transform, false);
            _vehicleColorDotRing = swatchRingGo.AddComponent<Image>();
            _vehicleColorDotRing.sprite = capCircleSprite;
            _vehicleColorDotRing.color = new Color(1f, 1f, 1f, 0.65f);
            _vehicleColorDotRing.enabled = false;
            var ringSwatchRt = _vehicleColorDotRing.rectTransform;
            ringSwatchRt.anchorMin = new Vector2(0f, 1f);
            ringSwatchRt.anchorMax = new Vector2(0f, 1f);
            ringSwatchRt.pivot = new Vector2(0f, 1f);
            ringSwatchRt.anchoredPosition = new Vector2(20f, -263f);
            ringSwatchRt.sizeDelta = new Vector2(14f, 14f);

            var swatchDotGo = new GameObject("VehicleColorDot");
            swatchDotGo.transform.SetParent(swatchRingGo.transform, false);
            _vehicleColorDot = swatchDotGo.AddComponent<Image>();
            _vehicleColorDot.sprite = capCircleSprite;
            _vehicleColorDot.color = Color.white;
            _vehicleColorDot.enabled = false;
            var dotSwatchRt = _vehicleColorDot.rectTransform;
            dotSwatchRt.anchorMin = Vector2.zero;
            dotSwatchRt.anchorMax = Vector2.one;
            dotSwatchRt.offsetMin = new Vector2(2f, 2f);
            dotSwatchRt.offsetMax = new Vector2(-2f, -2f);

            _vehicleInfoText = CreateTmpLabel(
                expandedGo.transform, font, "Identificando...", 15.5f, new Color(1f, 1f, 1f, 0.60f),
                new Vector2(42f, -258f), new Vector2(218f, 24f),
                FontStyles.Bold, TextAlignmentOptions.MidlineLeft, 1.0f
            );

            // --- SECCIÓN HISTORIAL ---
            CreateTmpLabel(
                expandedGo.transform, font, "HISTORIAL", 10.5f, LabelMuted,
                new Vector2(20f, -296f), new Vector2(180f, 16f),
                FontStyles.Normal, TextAlignmentOptions.MidlineLeft, 2.5f
            );
            _historyText = CreateTmpLabel(
                expandedGo.transform, font, "Esperando matrícula...", 14.5f, new Color(1f, 1f, 1f, 0.88f),
                new Vector2(20f, -316f), new Vector2(240f, 22f),
                FontStyles.Normal, TextAlignmentOptions.MidlineLeft, 2.2f
            );
        }

        private static void CreateDivider(Transform parent, float yPos)
        {
            var go = new GameObject("Divider");
            go.transform.SetParent(parent, false);
            var img = go.AddComponent<Image>();
            img.color = new Color(1f, 1f, 1f, 0.13f);
            var rt = img.rectTransform;
            rt.anchorMin = new Vector2(0f, 1f);
            rt.anchorMax = new Vector2(0f, 1f);
            rt.pivot = new Vector2(0f, 1f);
            rt.anchoredPosition = new Vector2(20f, yPos);
            rt.sizeDelta = new Vector2(240f, 1f);
        }

        private static void BuildCornerBrackets(Transform parent, float len, float thick, Color color)
        {
            CreateBracketPiece(parent, "TL_H", new Vector2(0f, 1f), new Vector2(0f, 1f), new Vector2(len, thick), color);
            CreateBracketPiece(parent, "TL_V", new Vector2(0f, 1f), new Vector2(0f, 1f), new Vector2(thick, len), color);
            CreateBracketPiece(parent, "TR_H", new Vector2(1f, 1f), new Vector2(1f, 1f), new Vector2(len, thick), color);
            CreateBracketPiece(parent, "TR_V", new Vector2(1f, 1f), new Vector2(1f, 1f), new Vector2(thick, len), color);
            CreateBracketPiece(parent, "BL_H", new Vector2(0f, 0f), new Vector2(0f, 0f), new Vector2(len, thick), color);
            CreateBracketPiece(parent, "BL_V", new Vector2(0f, 0f), new Vector2(0f, 0f), new Vector2(thick, len), color);
            CreateBracketPiece(parent, "BR_H", new Vector2(1f, 0f), new Vector2(1f, 0f), new Vector2(len, thick), color);
            CreateBracketPiece(parent, "BR_V", new Vector2(1f, 0f), new Vector2(1f, 0f), new Vector2(thick, len), color);
        }

        private static void CreateBracketPiece(Transform parent, string name, Vector2 anchor, Vector2 pivot, Vector2 size, Color color)
        {
            var go = new GameObject(name);
            go.transform.SetParent(parent, false);
            var img = go.AddComponent<Image>();
            img.color = color;
            var rt = img.rectTransform;
            rt.anchorMin = anchor;
            rt.anchorMax = anchor;
            rt.pivot = pivot;
            rt.anchoredPosition = Vector2.zero;
            rt.sizeDelta = size;
        }

        private static void StretchFull(RectTransform rt)
        {
            rt.anchorMin = Vector2.zero;
            rt.anchorMax = Vector2.one;
            rt.offsetMin = Vector2.zero;
            rt.offsetMax = Vector2.zero;
        }

        private static TextMeshProUGUI CreateTmpLabel(
            Transform parent,
            TMP_FontAsset font,
            string text,
            float fontSize,
            Color color,
            Vector2 anchoredPos,
            Vector2 size,
            FontStyles style,
            TextAlignmentOptions alignment,
            float charSpacing)
        {
            var go = new GameObject("TMP_" + text);
            go.transform.SetParent(parent, false);
            var tmp = go.AddComponent<TextMeshProUGUI>();
            if (font != null) tmp.font = font;
            tmp.text = text;
            tmp.fontSize = fontSize;
            tmp.fontStyle = style;
            tmp.color = color;
            tmp.alignment = alignment;
            tmp.characterSpacing = charSpacing;
            tmp.textWrappingMode = TextWrappingModes.NoWrap;

            var rt = tmp.rectTransform;
            rt.anchorMin = new Vector2(0f, 1f);
            rt.anchorMax = new Vector2(0f, 1f);
            rt.pivot = new Vector2(0f, 1f);
            rt.anchoredPosition = anchoredPos;
            rt.sizeDelta = size;
            return tmp;
        }

        /// <summary>
        /// Tarjeta cristal oscuro ahumado (sin sombra exterior, borde 1px nítido).
        /// </summary>
        private static Sprite CreateSmokedGlassCardSprite(int size, float cornerRadius, float rimThickness)
        {
            var tex = new Texture2D(size, size, TextureFormat.RGBA32, false);
            tex.wrapMode = TextureWrapMode.Clamp;
            tex.filterMode = FilterMode.Bilinear;

            float half = size * 0.5f;
            float innerHalf = half - cornerRadius - 2f;
            Color[] pixels = new Color[size * size];

            for (int y = 0; y < size; y++)
            {
                float ny = y / (float)(size - 1);
                for (int x = 0; x < size; x++)
                {
                    float dx = Mathf.Abs(x + 0.5f - half) - innerHalf;
                    float dy = Mathf.Abs(y + 0.5f - half) - innerHalf;
                    float dist = Mathf.Sqrt(Mathf.Max(dx, 0f) * Mathf.Max(dx, 0f) + Mathf.Max(dy, 0f) * Mathf.Max(dy, 0f))
                               + Mathf.Min(Mathf.Max(dx, dy), 0f) - cornerRadius;

                    float shapeAlpha = Mathf.Clamp01(0.5f - dist);
                    if (shapeAlpha <= 0.001f)
                    {
                        pixels[y * size + x] = Color.clear;
                        continue;
                    }

                    // Interior cristal ahumado oscuro translúcido (como tu captura de referencia)
                    float baseR = 0.14f + ny * 0.04f;
                    float baseG = 0.14f + ny * 0.04f;
                    float baseB = 0.15f + ny * 0.04f;
                    float baseA = 0.56f;

                    float rim = Mathf.Clamp01(1f - Mathf.Abs(dist + rimThickness * 0.5f) / (rimThickness * 0.65f));
                    float r = Mathf.Lerp(baseR, 1f, rim * 0.42f);
                    float g = Mathf.Lerp(baseG, 1f, rim * 0.42f);
                    float b = Mathf.Lerp(baseB, 1f, rim * 0.42f);
                    float a = Mathf.Clamp01(Mathf.Lerp(baseA, 0.36f + baseA * 0.6f, rim)) * shapeAlpha;

                    pixels[y * size + x] = new Color(r, g, b, a);
                }
            }

            tex.SetPixels(pixels);
            tex.Apply();

            int border = Mathf.CeilToInt(cornerRadius + 6f);
            return Sprite.Create(tex, new Rect(0, 0, size, size), new Vector2(0.5f, 0.5f), 100f, 0,
                SpriteMeshType.FullRect, new Vector4(border, border, border, border));
        }

        /// <summary>
        /// Genera el gráfico nítido de matrícula española: borde redondeado plateado,
        /// banda azul europea (#003399) con las 12 estrellas amarillas en círculo y fondo blanco.
        /// </summary>
        private static Sprite CreateSpanishPlateSprite(int width, int height)
        {
            var tex = new Texture2D(width, height, TextureFormat.RGBA32, false);
            tex.wrapMode = TextureWrapMode.Clamp;
            tex.filterMode = FilterMode.Bilinear;

            float radius = 16f;
            float halfW = width * 0.5f;
            float halfH = height * 0.5f;
            float innerW = halfW - radius - 1f;
            float innerH = halfH - radius - 1f;
            int blueWidth = Mathf.RoundToInt(width * 0.115f);

            // Centro del círculo de 12 estrellas europeas (parte superior de la banda azul)
            Vector2 starsCenter = new Vector2(blueWidth * 0.52f, height * 0.68f);
            float starsOrbitR = blueWidth * 0.28f;
            Vector2[] starPos = new Vector2[12];
            for (int k = 0; k < 12; k++)
            {
                float ang = k * (Mathf.PI * 2f / 12f);
                starPos[k] = starsCenter + new Vector2(Mathf.Cos(ang) * starsOrbitR, Mathf.Sin(ang) * starsOrbitR);
            }

            Color euBlue = new Color(0.03f, 0.22f, 0.62f, 1f);
            Color starGold = new Color(1f, 0.84f, 0.15f, 1f);
            Color plateWhite = new Color(0.95f, 0.96f, 0.97f, 1f);
            Color rimSilver = new Color(0.76f, 0.78f, 0.82f, 1f);

            Color[] pixels = new Color[width * height];

            for (int y = 0; y < height; y++)
            {
                for (int x = 0; x < width; x++)
                {
                    float dx = Mathf.Abs(x + 0.5f - halfW) - innerW;
                    float dy = Mathf.Abs(y + 0.5f - halfH) - innerH;
                    float dist = Mathf.Sqrt(Mathf.Max(dx, 0f) * Mathf.Max(dx, 0f) + Mathf.Max(dy, 0f) * Mathf.Max(dy, 0f))
                               + Mathf.Min(Mathf.Max(dx, dy), 0f) - radius;

                    float alpha = Mathf.Clamp01(0.5f - dist);
                    if (alpha <= 0.001f)
                    {
                        pixels[y * width + x] = Color.clear;
                        continue;
                    }

                    Color col = (x < blueWidth) ? euBlue : plateWhite;

                    // 12 estrellas doradas en círculo
                    if (x < blueWidth && y > height * 0.42f)
                    {
                        for (int k = 0; k < 12; k++)
                        {
                            float dStar = Vector2.Distance(new Vector2(x + 0.5f, y + 0.5f), starPos[k]);
                            if (dStar < 2.2f)
                            {
                                float blend = Mathf.Clamp01(2.2f - dStar);
                                col = Color.Lerp(col, starGold, blend);
                                break;
                            }
                        }
                    }

                    // Marco fino exterior plateado
                    float rim = Mathf.Clamp01(1f - Mathf.Abs(dist + 1.5f) / 1.5f);
                    col = Color.Lerp(col, rimSilver, rim * 0.75f);
                    col.a = alpha;
                    pixels[y * width + x] = col;
                }
            }

            tex.SetPixels(pixels);
            tex.Apply();
            return Sprite.Create(tex, new Rect(0, 0, width, height), new Vector2(0.5f, 0.5f), 100f);
        }

        private static Image CreateRingCap(Transform parent, string name, Sprite circleSprite, float diameter, Vector2 pos)
        {
            var go = new GameObject(name);
            go.transform.SetParent(parent, false);
            var img = go.AddComponent<Image>();
            img.sprite = circleSprite;
            img.color = MintAccent;
            img.enabled = false;
            var rt = img.rectTransform;
            rt.anchorMin = new Vector2(0.5f, 0.5f);
            rt.anchorMax = new Vector2(0.5f, 0.5f);
            rt.pivot = new Vector2(0.5f, 0.5f);
            rt.sizeDelta = new Vector2(diameter, diameter);
            rt.anchoredPosition = pos;
            return img;
        }

        private static Sprite CreateCircleSprite(int size)
        {
            var tex = new Texture2D(size, size, TextureFormat.RGBA32, false);
            float half = size * 0.5f;
            float r = half - 1.5f;
            Color[] pixels = new Color[size * size];
            for (int y = 0; y < size; y++)
            {
                for (int x = 0; x < size; x++)
                {
                    float d = Mathf.Sqrt((x + 0.5f - half) * (x + 0.5f - half) + (y + 0.5f - half) * (y + 0.5f - half));
                    pixels[y * size + x] = new Color(1f, 1f, 1f, Mathf.Clamp01(r - d + 0.5f));
                }
            }
            tex.SetPixels(pixels);
            tex.Apply();
            return Sprite.Create(tex, new Rect(0, 0, size, size), new Vector2(0.5f, 0.5f), 100f);
        }

        private static Sprite CreateRingGlowSprite(int size, float coreThickness, float glowSpread)
        {
            var tex = new Texture2D(size, size, TextureFormat.RGBA32, false);
            tex.wrapMode = TextureWrapMode.Clamp;
            tex.filterMode = FilterMode.Bilinear;

            float half = size * 0.5f;
            float midR = half - glowSpread - coreThickness * 0.5f;
            Color[] pixels = new Color[size * size];

            for (int y = 0; y < size; y++)
            {
                for (int x = 0; x < size; x++)
                {
                    float d = Mathf.Sqrt((x + 0.5f - half) * (x + 0.5f - half) + (y + 0.5f - half) * (y + 0.5f - half));
                    float distFromRing = Mathf.Max(0f, Mathf.Abs(d - midR) - coreThickness * 0.35f);
                    float a = Mathf.Pow(Mathf.Clamp01(1f - distFromRing / glowSpread), 3.0f);
                    pixels[y * size + x] = new Color(1f, 1f, 1f, a);
                }
            }

            tex.SetPixels(pixels);
            tex.Apply();
            return Sprite.Create(tex, new Rect(0, 0, size, size), new Vector2(0.5f, 0.5f), 100f);
        }

        private static Sprite CreateRingSprite(int size, float thickness)
        {
            var tex = new Texture2D(size, size, TextureFormat.RGBA32, false);
            tex.wrapMode = TextureWrapMode.Clamp;
            tex.filterMode = FilterMode.Bilinear;

            float half = size * 0.5f;
            float outerR = half - 2f;
            float innerR = outerR - thickness;
            Color[] pixels = new Color[size * size];

            for (int y = 0; y < size; y++)
            {
                for (int x = 0; x < size; x++)
                {
                    float d = Mathf.Sqrt((x + 0.5f - half) * (x + 0.5f - half) + (y + 0.5f - half) * (y + 0.5f - half));
                    float aOut = Mathf.Clamp01(outerR - d + 0.5f);
                    float aIn = Mathf.Clamp01(d - innerR + 0.5f);
                    pixels[y * size + x] = new Color(1f, 1f, 1f, aOut * aIn);
                }
            }

            tex.SetPixels(pixels);
            tex.Apply();
            return Sprite.Create(tex, new Rect(0, 0, size, size), new Vector2(0.5f, 0.5f), 100f);
        }

        private static Sprite CreateGradientPillSprite(int width, int height)
        {
            var tex = new Texture2D(width, height, TextureFormat.RGBA32, false);
            tex.wrapMode = TextureWrapMode.Clamp;
            tex.filterMode = FilterMode.Bilinear;

            float radius = height * 0.5f - 0.5f;
            float halfW = width * 0.5f;
            float halfH = height * 0.5f;
            float innerW = halfW - radius - 0.5f;
            float innerH = halfH - radius - 0.5f;

            Color leftCol = new Color(0.05f, 0.78f, 0.68f, 1f);
            Color rightCol = new Color(0.26f, 0.98f, 0.68f, 1f);
            Color[] pixels = new Color[width * height];

            for (int y = 0; y < height; y++)
            {
                float ny = y / (float)(height - 1);
                float topHighlight = Mathf.Pow(ny, 2.2f) * 0.18f;
                for (int x = 0; x < width; x++)
                {
                    float nx = x / (float)(width - 1);
                    float dx = Mathf.Abs(x + 0.5f - halfW) - innerW;
                    float dy = Mathf.Abs(y + 0.5f - halfH) - innerH;
                    float dist = Mathf.Sqrt(Mathf.Max(dx, 0f) * Mathf.Max(dx, 0f) + Mathf.Max(dy, 0f) * Mathf.Max(dy, 0f))
                               + Mathf.Min(Mathf.Max(dx, dy), 0f) - radius;
                    float a = Mathf.Clamp01(0.5f - dist);
                    Color c = Color.Lerp(leftCol, rightCol, nx);
                    c.r = Mathf.Clamp01(c.r + topHighlight);
                    c.g = Mathf.Clamp01(c.g + topHighlight);
                    c.b = Mathf.Clamp01(c.b + topHighlight);
                    c.a = a;
                    pixels[y * width + x] = c;
                }
            }

            tex.SetPixels(pixels);
            tex.Apply();
            int b = Mathf.CeilToInt(radius + 1f);
            return Sprite.Create(tex, new Rect(0, 0, width, height), new Vector2(0.5f, 0.5f), 100f, 0,
                SpriteMeshType.FullRect, new Vector4(b, 0, b, 0));
        }

        private static Sprite CreateSoftGlowSprite(int width, int height)
        {
            var tex = new Texture2D(width, height, TextureFormat.RGBA32, false);
            tex.wrapMode = TextureWrapMode.Clamp;
            tex.filterMode = FilterMode.Bilinear;

            float halfW = width * 0.5f;
            float halfH = height * 0.5f;
            float coreW = halfW - height * 0.5f;
            Color[] pixels = new Color[width * height];

            for (int y = 0; y < height; y++)
            {
                for (int x = 0; x < width; x++)
                {
                    float dx = Mathf.Max(0f, Mathf.Abs(x + 0.5f - halfW) - coreW);
                    float dy = Mathf.Abs(y + 0.5f - halfH);
                    float d = Mathf.Sqrt(dx * dx + dy * dy) / halfH;
                    float a = Mathf.Pow(Mathf.Clamp01(1f - d), 2.2f);
                    pixels[y * width + x] = new Color(1f, 1f, 1f, a);
                }
            }

            tex.SetPixels(pixels);
            tex.Apply();
            int bx = height / 2;
            return Sprite.Create(tex, new Rect(0, 0, width, height), new Vector2(0.5f, 0.5f), 100f, 0,
                SpriteMeshType.FullRect, new Vector4(bx, 0, bx, 0));
        }

        private static Sprite CreateSolidRoundedSprite(int size, float radius)
        {
            var tex = new Texture2D(size, size, TextureFormat.RGBA32, false);
            tex.wrapMode = TextureWrapMode.Clamp;
            tex.filterMode = FilterMode.Bilinear;
            float half = size * 0.5f;
            float innerHalf = half - radius - 1f;
            Color[] pixels = new Color[size * size];
            for (int y = 0; y < size; y++)
            {
                for (int x = 0; x < size; x++)
                {
                    float dx = Mathf.Abs(x + 0.5f - half) - innerHalf;
                    float dy = Mathf.Abs(y + 0.5f - half) - innerHalf;
                    float dist = Mathf.Sqrt(Mathf.Max(dx, 0f) * Mathf.Max(dx, 0f) + Mathf.Max(dy, 0f) * Mathf.Max(dy, 0f))
                               + Mathf.Min(Mathf.Max(dx, dy), 0f) - radius;
                    pixels[y * size + x] = new Color(1f, 1f, 1f, Mathf.Clamp01(0.5f - dist));
                }
            }
            tex.SetPixels(pixels);
            tex.Apply();
            int b = Mathf.CeilToInt(radius + 2f);
            return Sprite.Create(tex, new Rect(0, 0, size, size), new Vector2(0.5f, 0.5f), 100f, 0,
                SpriteMeshType.FullRect, new Vector4(b, b, b, b));
        }

        private void OnDestroy()
        {
            _yoloDetector?.Dispose();
            _vehicleDetector?.Dispose();
            if (_webCam != null)
            {
                _webCam.Stop();
                Destroy(_webCam);
            }
        }
    }
}
