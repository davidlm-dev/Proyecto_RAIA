using System;
using System.Collections.Generic;
using Unity.InferenceEngine;
using UnityEngine;

namespace ProyectoRAIA.LicensePlateAR
{
    /// <summary>
    /// Detector de vehículos basado en YOLOv8n COCO ONNX (clases: car, motorcycle, bus, truck).
    /// Se ejecuta únicamente 1 vez cuando una matrícula queda consolidada para recortar
    /// con precisión solo el coche propietario de esa matrícula y enviarlo a Ollama.
    /// </summary>
    public class YoloVehicleDetectorUnity : IDisposable
    {
        private const int InputSize = 640;
        private static readonly int[] VehicleClassIds = { 2, 3, 5, 7 }; // car, motorcycle, bus, truck

        private readonly Worker _worker;
        private readonly Tensor<float> _inputTensor;
        private readonly RenderTexture _letterboxRt;
        private readonly float _confThreshold;
        private bool _disposed;

        public YoloVehicleDetectorUnity(
            ModelAsset cocoModelAsset,
            BackendType backend = BackendType.GPUCompute,
            float confThreshold = 0.28f)
        {
            if (cocoModelAsset == null)
                throw new ArgumentNullException(nameof(cocoModelAsset));

            _confThreshold = confThreshold;
            Model runtimeModel = ModelLoader.Load(cocoModelAsset);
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
        /// Encuentra el vehículo que contiene la matrícula indicada y devuelve su recorte
        /// en formato JPEG (máximo 512 px de lado) listo para enviar a Ollama.
        /// </summary>
        public byte[] CropVehicleJpegForPlate(
            Texture sourceTexture,
            Color32[] fullPixels,
            int srcW,
            int srcH,
            bool verticallyMirrored,
            Rect plateViewportRect,
            int maxCropSide = 512)
        {
            IntRect cropRect = FindEnclosingVehicleBox(
                sourceTexture, srcW, srcH, verticallyMirrored, plateViewportRect
            );
            return EncodeRegionToJpeg(fullPixels, srcW, srcH, verticallyMirrored, cropRect, maxCropSide);
        }

        public static byte[] CropGeometricFallbackJpeg(
            Color32[] fullPixels,
            int srcW,
            int srcH,
            bool verticallyMirrored,
            Rect plateViewportRect,
            int maxCropSide = 512)
        {
            IntRect fallback = ComputeGeometricVehicleBox(plateViewportRect, srcW, srcH);
            return EncodeRegionToJpeg(fullPixels, srcW, srcH, verticallyMirrored, fallback, maxCropSide);
        }

        /// <summary>
        /// Devuelve la caja del vehículo que contiene la matrícula en coordenadas
        /// normalizadas de viewport (0..1, origen abajo-izquierda) para overlays AR.
        /// </summary>
        public Rect DetectVehicleViewportRectForPlate(
            Texture sourceTexture,
            int srcW,
            int srcH,
            bool verticallyMirrored,
            Rect plateViewportRect)
        {
            IntRect box = FindEnclosingVehicleBox(
                sourceTexture, srcW, srcH, verticallyMirrored, plateViewportRect
            );
            return IntRectToViewportRect(box, srcW, srcH);
        }

        public static Rect ComputeGeometricVehicleViewportRect(Rect plateViewportRect, int srcW, int srcH)
        {
            IntRect box = ComputeGeometricVehicleBox(plateViewportRect, srcW, srcH);
            return IntRectToViewportRect(box, srcW, srcH);
        }

        private static Rect IntRectToViewportRect(IntRect box, int srcW, int srcH)
        {
            float wDen = Mathf.Max(1, srcW);
            float hDen = Mathf.Max(1, srcH);
            float x = Mathf.Clamp01(box.X / wDen);
            float y = Mathf.Clamp01(1f - (box.Bottom / hDen));
            float w = Mathf.Clamp(box.Width / wDen, 0.02f, 1f - x);
            float h = Mathf.Clamp(box.Height / hDen, 0.02f, 1f - y);
            return new Rect(x, y, w, h);
        }

        private IntRect FindEnclosingVehicleBox(
            Texture sourceTexture,
            int srcW,
            int srcH,
            bool verticallyMirrored,
            Rect plateViewportRect)
        {
            IntRect fallback = ComputeGeometricVehicleBox(plateViewportRect, srcW, srcH);
            if (_disposed || sourceTexture == null || srcW <= 0 || srcH <= 0)
                return fallback;

            // 1. Letterbox en GPU a 640x640
            float scale = Mathf.Min(InputSize / (float)srcW, InputSize / (float)srcH);
            int nw = Mathf.RoundToInt(srcW * scale);
            int nh = Mathf.RoundToInt(srcH * scale);
            int padX = (InputSize - nw) / 2;
            int padY = (InputSize - nh) / 2;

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

            var gpuOutput = _worker.PeekOutput() as Tensor<float>;
            if (gpuOutput == null)
                return fallback;

            using var cpuOutput = gpuOutput.ReadbackAndClone();
            float[] data = cpuOutput.DownloadToArray();

            int numChannels = cpuOutput.shape[1]; // 84 (4 + 80 clases COCO)
            int numBoxes = cpuOutput.shape[2];    // 8400
            if (numChannels < 12 || numBoxes <= 0 || data.Length < numChannels * numBoxes)
                return fallback;

            // Centro de la matrícula en coordenadas top-down del frame original
            float plateCx = plateViewportRect.center.x * srcW;
            float plateCy = (1f - plateViewportRect.center.y) * srcH;

            bool foundContaining = false;
            IntRect bestBox = fallback;
            int bestArea = int.MaxValue;

            for (int i = 0; i < numBoxes; i++)
            {
                // Comprobamos solo las 4 clases de vehículo (car=2, motorcycle=3, bus=5, truck=7)
                float bestClassConf = 0f;
                for (int c = 0; c < VehicleClassIds.Length; c++)
                {
                    int clsId = VehicleClassIds[c];
                    float conf = data[(4 + clsId) * numBoxes + i];
                    if (conf > bestClassConf) bestClassConf = conf;
                }
                if (bestClassConf < _confThreshold)
                    continue;

                float cx = data[0 * numBoxes + i];
                float cy = data[1 * numBoxes + i];
                float bw = data[2 * numBoxes + i];
                float bh = data[3 * numBoxes + i];

                int x1 = Mathf.Clamp(Mathf.RoundToInt((cx - bw * 0.5f - padX) / scale), 0, srcW - 1);
                int y1 = Mathf.Clamp(Mathf.RoundToInt((cy - bh * 0.5f - padY) / scale), 0, srcH - 1);
                int boxW = Mathf.Clamp(Mathf.RoundToInt(bw / scale), 1, srcW - x1);
                int boxH = Mathf.Clamp(Mathf.RoundToInt(bh / scale), 1, srcH - y1);

                // Verificamos si esta caja de vehículo contiene el centro de nuestra matrícula
                if (plateCx >= x1 && plateCx <= x1 + boxW && plateCy >= y1 && plateCy <= y1 + boxH)
                {
                    int area = boxW * boxH;
                    // Preferimos el vehículo más ajustado que contenga la matrícula
                    if (area < bestArea)
                    {
                        bestArea = area;
                        int pad = Mathf.RoundToInt(Mathf.Min(boxW, boxH) * 0.04f);
                        int ex = Mathf.Max(0, x1 - pad);
                        int ey = Mathf.Max(0, y1 - pad);
                        int ew = Mathf.Min(srcW - ex, boxW + 2 * pad);
                        int eh = Mathf.Min(srcH - ey, boxH + 2 * pad);
                        bestBox = new IntRect(ex, ey, ew, eh);
                        foundContaining = true;
                    }
                }
            }

            return foundContaining ? bestBox : fallback;
        }

        private static IntRect ComputeGeometricVehicleBox(Rect plateViewportRect, int srcW, int srcH)
        {
            float px = plateViewportRect.x * srcW;
            float pw = plateViewportRect.width * srcW;
            float ph = plateViewportRect.height * srcH;
            float pyTop = (1f - plateViewportRect.yMax) * srcH;

            int x1 = Mathf.Clamp(Mathf.RoundToInt(px - pw * 2.2f), 0, srcW - 1);
            int y1 = Mathf.Clamp(Mathf.RoundToInt(pyTop - ph * 4.2f), 0, srcH - 1);
            int x2 = Mathf.Clamp(Mathf.RoundToInt(px + pw * 3.2f), x1 + 1, srcW);
            int y2 = Mathf.Clamp(Mathf.RoundToInt(pyTop + ph * 2.4f), y1 + 1, srcH);
            return new IntRect(x1, y1, x2 - x1, y2 - y1);
        }

        private static byte[] EncodeRegionToJpeg(
            Color32[] pixels,
            int srcW,
            int srcH,
            bool mirrored,
            IntRect rect,
            int maxSide)
        {
            float scale = Mathf.Min(1f, maxSide / (float)Mathf.Max(rect.Width, rect.Height));
            int dstW = Mathf.Max(16, Mathf.RoundToInt(rect.Width * scale));
            int dstH = Mathf.Max(16, Mathf.RoundToInt(rect.Height * scale));

            Color32[] dstPixels = new Color32[dstW * dstH];
            float stepX = rect.Width / (float)dstW;
            float stepY = rect.Height / (float)dstH;

            // Texture2D.SetPixels32 espera orden bottom-up
            for (int dy = 0; dy < dstH; dy++)
            {
                int topDownY = rect.Y + Mathf.Clamp(Mathf.FloorToInt((dstH - 1 - dy) * stepY), 0, rect.Height - 1);
                int srcRow = (mirrored ? topDownY : (srcH - 1 - topDownY)) * srcW;
                int dstRow = dy * dstW;
                for (int dx = 0; dx < dstW; dx++)
                {
                    int srcX = rect.X + Mathf.Clamp(Mathf.FloorToInt(dx * stepX), 0, rect.Width - 1);
                    dstPixels[dstRow + dx] = pixels[srcRow + srcX];
                }
            }

            var cropTex = new Texture2D(dstW, dstH, TextureFormat.RGB24, false);
            cropTex.SetPixels32(dstPixels);
            cropTex.Apply(false);
            byte[] jpg = cropTex.EncodeToJPG(82);
            UnityEngine.Object.Destroy(cropTex);
            return jpg;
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
