using System;
using System.Collections.Generic;
using Unity.InferenceEngine;
using UnityEngine;

namespace ProyectoRAIA.LicensePlateAR
{
    /// <summary>
    /// Detector de zonas de matrícula basado en YOLOv8n ONNX (license_plate_yolo.onnx)
    /// usando Unity Inference Engine (com.unity.ai.inference / Sentis).
    /// Solo localiza las cajas de las matrículas; la lectura de letras y números
    /// sigue siendo 100% vuestro HOG + SVM lineal.
    /// </summary>
    public class YoloPlateDetectorUnity : IDisposable
    {
        private const int InputSize = 640;

        private readonly Worker _worker;
        private readonly Tensor<float> _inputTensor;
        private readonly RenderTexture _letterboxRt;
        private readonly float _confThreshold;
        private readonly float _nmsThreshold;
        private bool _disposed;

        // Estado para readback GPU asíncrono sin bloquear el Main Thread
        private Tensor<float> _pendingGpuOutput;
        private bool _hasPendingAsync;
        private int _pendingSrcW;
        private int _pendingSrcH;
        private float _pendingScale;
        private int _pendingPadX;
        private int _pendingPadY;

        public bool IsAsyncBusy => _hasPendingAsync;

        public YoloPlateDetectorUnity(
            ModelAsset modelAsset,
            BackendType backend = BackendType.GPUCompute,
            float confThreshold = 0.28f,
            float nmsThreshold = 0.45f)
        {
            if (modelAsset == null)
                throw new ArgumentNullException(nameof(modelAsset));

            _confThreshold = confThreshold;
            _nmsThreshold = nmsThreshold;

            Model runtimeModel = ModelLoader.Load(modelAsset);
            try
            {
                _worker = new Worker(runtimeModel, backend);
            }
            catch (Exception)
            {
                _worker = new Worker(runtimeModel, BackendType.CPU);
            }

            _inputTensor = new Tensor<float>(new TensorShape(1, 3, InputSize, InputSize));
            _letterboxRt = new RenderTexture(InputSize, InputSize, 0, RenderTextureFormat.ARGB32)
            {
                filterMode = FilterMode.Bilinear
            };
            _letterboxRt.Create();
        }

        /// <summary>
        /// Lanza YOLOv8n en GPU y solicita ReadbackRequest asíncrono (retorna en < 1 ms sin frenar el Main Thread).
        /// </summary>
        public bool ScheduleAsync(Texture sourceTexture, int srcW, int srcH, bool verticallyMirrored = false)
        {
            if (_disposed || _hasPendingAsync || sourceTexture == null || srcW <= 0 || srcH <= 0)
                return false;

            PrepareLetterboxAndSchedule(sourceTexture, srcW, srcH, verticallyMirrored,
                out _pendingScale, out _pendingPadX, out _pendingPadY);

            _pendingGpuOutput = _worker.PeekOutput() as Tensor<float>;
            if (_pendingGpuOutput == null)
                return false;

            _pendingSrcW = srcW;
            _pendingSrcH = srcH;
            _pendingGpuOutput.ReadbackRequest();
            _hasPendingAsync = true;
            return true;
        }

        /// <summary>
        /// Comprueba sin bloquear si la GPU ya terminó el readback; si está listo devuelve las cajas.
        /// </summary>
        public bool TryCollectAsyncBoxes(out List<(IntRect box, float confidence)> results)
        {
            results = null;
            if (!_hasPendingAsync)
                return false;

            if (_pendingGpuOutput == null)
            {
                _hasPendingAsync = false;
                return false;
            }

            if (!_pendingGpuOutput.IsReadbackRequestDone())
                return false;

            _hasPendingAsync = false;
            float[] data = _pendingGpuOutput.DownloadToArray();
            results = ParseYoloOutput(
                data,
                _pendingGpuOutput.shape[1],
                _pendingGpuOutput.shape[2],
                _pendingSrcW,
                _pendingSrcH,
                _pendingScale,
                _pendingPadX,
                _pendingPadY
            );
            return true;
        }

        /// <summary>
        /// Ejecuta YOLOv8n de forma síncrona sobre una textura (útil para pruebas con Texture2D).
        /// </summary>
        public List<(IntRect box, float confidence)> DetectBoxes(Texture sourceTexture, int srcW, int srcH, bool verticallyMirrored = false)
        {
            if (_disposed || sourceTexture == null || srcW <= 0 || srcH <= 0)
                return new List<(IntRect box, float confidence)>();

            PrepareLetterboxAndSchedule(sourceTexture, srcW, srcH, verticallyMirrored,
                out float scale, out int padX, out int padY);

            var gpuOutput = _worker.PeekOutput() as Tensor<float>;
            if (gpuOutput == null)
                return new List<(IntRect box, float confidence)>();

            using var cpuOutput = gpuOutput.ReadbackAndClone();
            float[] data = cpuOutput.DownloadToArray();
            return ParseYoloOutput(data, cpuOutput.shape[1], cpuOutput.shape[2], srcW, srcH, scale, padX, padY);
        }

        private void PrepareLetterboxAndSchedule(
            Texture sourceTexture,
            int srcW,
            int srcH,
            bool verticallyMirrored,
            out float scale,
            out int padX,
            out int padY)
        {
            scale = Mathf.Min(InputSize / (float)srcW, InputSize / (float)srcH);
            int nw = Mathf.RoundToInt(srcW * scale);
            int nh = Mathf.RoundToInt(srcH * scale);
            padX = (InputSize - nw) / 2;
            padY = (InputSize - nh) / 2;

            RenderTexture prevActive = RenderTexture.active;
            RenderTexture.active = _letterboxRt;
            GL.Clear(true, true, new Color(114f / 255f, 114f / 255f, 114f / 255f, 1f));
            GL.PushMatrix();
            GL.LoadPixelMatrix(0, InputSize, InputSize, 0);
            Rect dstRect = verticallyMirrored
                ? new Rect(padX, padY + nh, nw, -nh)
                : new Rect(padX, padY, nw, nh);
            Graphics.DrawTexture(dstRect, sourceTexture);
            GL.PopMatrix();
            RenderTexture.active = prevActive;

            TextureConverter.ToTensor(_letterboxRt, _inputTensor);
            _worker.Schedule(_inputTensor);
        }

        private List<(IntRect box, float confidence)> ParseYoloOutput(
            float[] data,
            int numChannels,
            int numBoxes,
            int srcW,
            int srcH,
            float scale,
            int padX,
            int padY)
        {
            var results = new List<(IntRect box, float confidence)>();
            if (numChannels < 5 || numBoxes <= 0 || data == null || data.Length < 5 * numBoxes)
                return results;

            var rawCandidates = new List<(IntRect box, float conf)>();
            int offCx = 0;
            int offCy = numBoxes;
            int offW = 2 * numBoxes;
            int offH = 3 * numBoxes;
            int offConf = 4 * numBoxes;

            for (int i = 0; i < numBoxes; i++)
            {
                float conf = data[offConf + i];
                if (conf < _confThreshold)
                    continue;

                float cx = data[offCx + i];
                float cy = data[offCy + i];
                float bw = data[offW + i];
                float bh = data[offH + i];

                int x1 = Mathf.Clamp(Mathf.RoundToInt((cx - bw * 0.5f - padX) / scale), 0, srcW - 1);
                int y1 = Mathf.Clamp(Mathf.RoundToInt((cy - bh * 0.5f - padY) / scale), 0, srcH - 1);
                int boxW = Mathf.Clamp(Mathf.RoundToInt(bw / scale), 1, srcW - x1);
                int boxH = Mathf.Clamp(Mathf.RoundToInt(bh / scale), 1, srcH - y1);

                int mx = Mathf.Max(2, Mathf.RoundToInt(boxW * 0.04f));
                int my = Mathf.Max(2, Mathf.RoundToInt(boxH * 0.06f));
                int rx = Mathf.Max(0, x1 - mx);
                int ry = Mathf.Max(0, y1 - my);
                int rw = Mathf.Min(srcW - rx, boxW + 2 * mx);
                int rh = Mathf.Min(srcH - ry, boxH + 2 * my);

                rawCandidates.Add((new IntRect(rx, ry, rw, rh), conf));
            }

            rawCandidates.Sort((a, b) => b.conf.CompareTo(a.conf));
            foreach (var cand in rawCandidates)
            {
                bool overlaps = false;
                foreach (var kept in results)
                {
                    if (ComputeIoU(cand.box, kept.box) >= _nmsThreshold)
                    {
                        overlaps = true;
                        break;
                    }
                }
                if (!overlaps)
                    results.Add(cand);
            }

            return results;
        }

        private static float ComputeIoU(IntRect a, IntRect b)
        {
            int x1 = Mathf.Max(a.X, b.X);
            int y1 = Mathf.Max(a.Y, b.Y);
            int x2 = Mathf.Min(a.Right, b.Right);
            int y2 = Mathf.Min(a.Bottom, b.Bottom);
            int inter = Mathf.Max(0, x2 - x1) * Mathf.Max(0, y2 - y1);
            if (inter <= 0) return 0f;
            int union = a.Area + b.Area - inter;
            return union > 0 ? inter / (float)union : 0f;
        }

        public void Dispose()
        {
            if (_disposed) return;
            _disposed = true;
            _worker?.Dispose();
            _inputTensor?.Dispose();
            if (_letterboxRt != null)
            {
                _letterboxRt.Release();
                UnityEngine.Object.Destroy(_letterboxRt);
            }
        }
    }
}
