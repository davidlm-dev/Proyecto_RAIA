using System;
using System.Collections;
using System.Collections.Generic;
using System.IO;
using Unity.Collections;
using UnityEngine;
using UnityEngine.Networking;
using UnityEngine.XR.ARFoundation;
using UnityEngine.XR.ARSubsystems;

namespace ProyectoRAIA.LicensePlateAR
{
    /// <summary>
    /// Controlador principal para Unity AR Foundation (Android ARCore / iOS ARKit).
    /// Captura frames de la cámara AR mediante XRCpuImage, detecta la zona de la
    /// matrícula, segmenta los caracteres, ejecuta el modelo HOG+SVM exportado y
    /// posiciona un cartel AR 3D sobre la matrícula en el mundo real.
    /// </summary>
    public class ARPlateRecognizerController : MonoBehaviour
    {
        [Header("AR Foundation")]
        [SerializeField] private ARCameraManager arCameraManager;
        [SerializeField] private ARRaycastManager arRaycastManager;
        [SerializeField] private Camera arCamera;

        [Header("Overlay AR")]
        [SerializeField] private ARPlateOverlayUI plateOverlay;
        [SerializeField] private float fallbackDistanceMeters = 1.6f;

        [Header("Rendimiento y Estabilización")]
        [SerializeField] private string weightsFileName = "plate_svm_weights.json";
        [SerializeField] private int processingWidth = 480;
        [SerializeField] private float analysisIntervalSeconds = 0.20f;
        [SerializeField] private int minVotesToConfirm = 2;
        [SerializeField] private bool strictSpanishOnly = true;
        [SerializeField] private float minConfidence = 0.58f;

        private HogSvmClassifier _classifier;
        private PlateZoneDetector _detector;
        private PlateTemporalStabilizer _stabilizer;
        private readonly List<ARRaycastHit> _raycastHits = new List<ARRaycastHit>();

        private bool _isModelReady;
        private bool _isConvertingFrame;
        private float _lastAnalysisTime;

        private IEnumerator Start()
        {
            if (arCamera == null)
                arCamera = Camera.main;

            _stabilizer = new PlateTemporalStabilizer(1.5f, minVotesToConfirm);
            if (plateOverlay != null)
                plateOverlay.Hide();

            yield return LoadSvmWeightsCoroutine();
        }

        private void OnEnable()
        {
            if (arCameraManager != null)
                arCameraManager.frameReceived += OnCameraFrameReceived;
        }

        private void OnDisable()
        {
            if (arCameraManager != null)
                arCameraManager.frameReceived -= OnCameraFrameReceived;
        }

        private IEnumerator LoadSvmWeightsCoroutine()
        {
            string fullPath = Path.Combine(Application.streamingAssetsPath, weightsFileName);
            string jsonContent = null;

            // En Android StreamingAssets está comprimido en el APK -> usar UnityWebRequest
            if (fullPath.Contains("://") || fullPath.Contains(":///"))
            {
                using (UnityWebRequest request = UnityWebRequest.Get(fullPath))
                {
                    yield return request.SendWebRequest();
                    if (request.result != UnityWebRequest.Result.Success)
                    {
                        Debug.LogError($"[LicensePlateAR] Error cargando pesos SVM: {request.error}");
                        yield break;
                    }
                    jsonContent = request.downloadHandler.text;
                }
            }
            else if (File.Exists(fullPath))
            {
                jsonContent = File.ReadAllText(fullPath);
            }
            else
            {
                Debug.LogError($"[LicensePlateAR] No se encontró {fullPath}. Ejecuta export_svm_for_unity.py.");
                yield break;
            }

            _classifier = new HogSvmClassifier(jsonContent);
            _detector = new PlateZoneDetector(_classifier);
            _isModelReady = true;
            Debug.Log("[LicensePlateAR] Modelo HOG+SVM cargado correctamente.");
        }

        private void OnCameraFrameReceived(ARCameraFrameEventArgs args)
        {
            if (!_isModelReady || _isConvertingFrame)
                return;

            if (Time.time - _lastAnalysisTime < analysisIntervalSeconds)
                return;

            if (!arCameraManager.TryAcquireLatestCpuImage(out XRCpuImage cpuImage))
                return;

            _lastAnalysisTime = Time.time;
            _isConvertingFrame = true;

            int targetW = Mathf.Min(processingWidth, cpuImage.width);
            int targetH = Mathf.Max(1, Mathf.RoundToInt(cpuImage.height * (targetW / (float)cpuImage.width)));

            var conversionParams = new XRCpuImage.ConversionParams
            {
                inputRect = new RectInt(0, 0, cpuImage.width, cpuImage.height),
                outputDimensions = new Vector2Int(targetW, targetH),
                outputFormat = TextureFormat.RGB24,
                transformation = XRCpuImage.Transformation.MirrorY
            };

            cpuImage.ConvertAsync(conversionParams, (status, parameters, data) =>
            {
                cpuImage.Dispose();
                try
                {
                    if (status == XRCpuImage.AsyncConversionStatus.Ready)
                    {
                        ProcessRgbBuffer(data.ToArray(), parameters.outputDimensions.x, parameters.outputDimensions.y);
                    }
                }
                finally
                {
                    _isConvertingFrame = false;
                }
            });
        }

        /// <summary>
        /// Permite probar el detector en el Unity Editor con una Texture2D o WebCamTexture.
        /// </summary>
        public List<PlateRecognitionResult> AnalyzeTexture(Texture2D texture)
        {
            if (!_isModelReady || texture == null)
                return new List<PlateRecognitionResult>();

            Color32[] pixels = texture.GetPixels32();
            int w = texture.width;
            int h = texture.height;
            byte[] rgbTopDown = new byte[w * h * 3];

            // Texture2D en Unity es bottom-up; convertimos a top-down para el detector
            for (int y = 0; y < h; y++)
            {
                int srcRow = (h - 1 - y) * w;
                int dstRow = y * w * 3;
                for (int x = 0; x < w; x++)
                {
                    Color32 c = pixels[srcRow + x];
                    int idx = dstRow + x * 3;
                    rgbTopDown[idx] = c.r;
                    rgbTopDown[idx + 1] = c.g;
                    rgbTopDown[idx + 2] = c.b;
                }
            }

            return _detector.DetectAndReadRgb24(rgbTopDown, w, h, true, strictSpanishOnly, minConfidence);
        }

        private void ProcessRgbBuffer(byte[] rgb24, int width, int height)
        {
            var results = _detector.DetectAndReadRgb24(rgb24, width, height, true, strictSpanishOnly, minConfidence);
            PlateRecognitionResult best = results.Count > 0 ? results[0] : null;

            bool hasStable = _stabilizer.Update(
                best,
                Time.time,
                out string stableText,
                out float stableConf,
                out Rect stableViewportRect
            );

            if (!hasStable)
            {
                if (plateOverlay != null)
                    plateOverlay.Hide();
                return;
            }

            Vector3 worldPos = ComputeArWorldPosition(stableViewportRect);
            if (plateOverlay != null)
            {
                plateOverlay.ShowPlate(
                    HogSvmClassifier.FormatWithSpace(stableText),
                    stableConf,
                    worldPos,
                    _stabilizer.CurrentWinnerVotes,
                    _stabilizer.TotalReadingsInTrack
                );
            }
        }

        private Vector3 ComputeArWorldPosition(Rect viewportRect)
        {
            Vector2 screenCenter = new Vector2(
                viewportRect.center.x * Screen.width,
                viewportRect.center.y * Screen.height
            );

            // 1. Intentamos anclar sobre una superficie / nube de puntos AR real
            if (arRaycastManager != null &&
                arRaycastManager.Raycast(screenCenter, _raycastHits, TrackableType.FeaturePoint | TrackableType.Planes))
            {
                return _raycastHits[0].pose.position;
            }

            // 2. Respaldo: proyectamos a una distancia fija a lo largo del rayo de la cámara
            if (arCamera != null)
            {
                Ray ray = arCamera.ViewportPointToRay(viewportRect.center);
                return ray.GetPoint(fallbackDistanceMeters);
            }

            return Vector3.forward * fallbackDistanceMeters;
        }
    }
}
