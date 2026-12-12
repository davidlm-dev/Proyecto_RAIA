using System;
using System.Collections.Generic;
using UnityEngine;

namespace ProyectoRAIA.LicensePlateAR
{
    /// <summary>
    /// Port exacto en C# del extractor HOG (24x32, celdas 4x4, 9 bins, bloques 2x2 L2-Hys)
    /// y clasificador LinearSVC entrenado en Python.
    /// </summary>
    public class HogSvmClassifier
    {
        private readonly SvmModelData _model;
        private readonly float[] _resizedBuffer;
        private readonly float[] _histograms;
        private readonly float[] _hogVector;
        private readonly int _cellRows;
        private readonly int _cellCols;

        private static readonly Dictionary<char, char> LetterToDigit = new Dictionary<char, char>
        {
            { 'O', '0' }, { 'D', '0' }, { 'I', '1' }, { 'L', '1' },
            { 'Z', '2' }, { 'A', '4' }, { 'S', '5' }, { 'G', '6' }, { 'B', '8' }
        };

        private static readonly Dictionary<char, char> DigitToLetter = new Dictionary<char, char>
        {
            { '0', 'D' }, { '1', 'L' }, { '2', 'Z' }, { '4', 'H' },
            { '5', 'S' }, { '6', 'G' }, { '8', 'B' }
        };

        private const string ValidSpanishConsonants = "BCDFGHJKLMNPRSTVWXYZ";

        public HogSvmClassifier(string jsonWeights)
        {
            _model = JsonUtility.FromJson<SvmModelData>(jsonWeights);
            if (_model == null || _model.classes == null || _model.weights == null)
            {
                throw new ArgumentException("El JSON de pesos SVM no tiene el formato esperado.");
            }

            _cellRows = _model.charHeight / _model.cellSize;
            _cellCols = _model.charWidth / _model.cellSize;
            _resizedBuffer = new float[_model.charWidth * _model.charHeight];
            _histograms = new float[_cellRows * _cellCols * _model.orientationBins];
            _hogVector = new float[_model.numFeatures];
        }

        /// <summary>
        /// Clasifica un recorte de carácter en escala de grises (top-down, 0..255).
        /// </summary>
        public (string label, float confidence) ClassifyCrop(
            byte[] grayImage,
            int imageWidth,
            int imageHeight,
            IntRect cropRect)
        {
            ResizeBilinearNormalized(grayImage, imageWidth, imageHeight, cropRect);
            ComputeHogFeatures();
            return PredictLinearSvm();
        }

        private void ResizeBilinearNormalized(byte[] gray, int imgW, int imgH, IntRect rect)
        {
            int dstW = _model.charWidth;
            int dstH = _model.charHeight;
            float scaleX = rect.Width / (float)dstW;
            float scaleY = rect.Height / (float)dstH;

            for (int y = 0; y < dstH; y++)
            {
                float srcY = rect.Y + (y + 0.5f) * scaleY - 0.5f;
                int y0 = Mathf.Clamp(Mathf.FloorToInt(srcY), 0, imgH - 1);
                int y1 = Mathf.Clamp(y0 + 1, 0, imgH - 1);
                float fy = Mathf.Clamp01(srcY - y0);

                int rowOffset = y * dstW;
                int srcRow0 = y0 * imgW;
                int srcRow1 = y1 * imgW;

                for (int x = 0; x < dstW; x++)
                {
                    float srcX = rect.X + (x + 0.5f) * scaleX - 0.5f;
                    int x0 = Mathf.Clamp(Mathf.FloorToInt(srcX), 0, imgW - 1);
                    int x1 = Mathf.Clamp(x0 + 1, 0, imgW - 1);
                    float fx = Mathf.Clamp01(srcX - x0);

                    float v00 = gray[srcRow0 + x0];
                    float v10 = gray[srcRow0 + x1];
                    float v01 = gray[srcRow1 + x0];
                    float v11 = gray[srcRow1 + x1];

                    float top = v00 + (v10 - v00) * fx;
                    float bottom = v01 + (v11 - v01) * fx;
                    _resizedBuffer[rowOffset + x] = (top + (bottom - top) * fy) / 255f;
                }
            }
        }

        private void ComputeHogFeatures()
        {
            Array.Clear(_histograms, 0, _histograms.Length);

            int w = _model.charWidth;
            int h = _model.charHeight;
            int cellSize = _model.cellSize;
            int bins = _model.orientationBins;
            const float radToDeg = 180f / Mathf.PI;

            // Gradientes equivalentes a numpy.gradient
            for (int y = 0; y < h; y++)
            {
                int row = y * w;
                int cellY = y / cellSize;

                for (int x = 0; x < w; x++)
                {
                    float gx;
                    if (x == 0) gx = _resizedBuffer[row + 1] - _resizedBuffer[row];
                    else if (x == w - 1) gx = _resizedBuffer[row + x] - _resizedBuffer[row + x - 1];
                    else gx = 0.5f * (_resizedBuffer[row + x + 1] - _resizedBuffer[row + x - 1]);

                    float gy;
                    if (y == 0) gy = _resizedBuffer[row + w + x] - _resizedBuffer[row + x];
                    else if (y == h - 1) gy = _resizedBuffer[row + x] - _resizedBuffer[row - w + x];
                    else gy = 0.5f * (_resizedBuffer[row + w + x] - _resizedBuffer[row - w + x]);

                    float mag = Mathf.Sqrt(gx * gx + gy * gy);
                    float angle = Mathf.Atan2(gy, gx) * radToDeg;
                    angle %= 180f;
                    if (angle < 0f) angle += 180f;

                    int bin = (int)Mathf.Floor(angle * bins / 180f);
                    if (bin >= bins) bin = bins - 1;

                    int cellX = x / cellSize;
                    int histIdx = ((cellY * _cellCols + cellX) * bins) + bin;
                    _histograms[histIdx] += mag;
                }
            }

            // Bloques 2x2 con normalización L2-Hys
            int outIdx = 0;
            int blockLen = 4 * bins;
            float[] block = new float[blockLen];

            for (int r = 0; r < _cellRows - 1; r++)
            {
                for (int c = 0; c < _cellCols - 1; c++)
                {
                    int bIdx = 0;
                    float sumSq = 0f;
                    for (int dr = 0; dr < 2; dr++)
                    {
                        for (int dc = 0; dc < 2; dc++)
                        {
                            int srcBase = ((r + dr) * _cellCols + (c + dc)) * bins;
                            for (int b = 0; b < bins; b++)
                            {
                                float val = _histograms[srcBase + b];
                                block[bIdx++] = val;
                                sumSq += val * val;
                            }
                        }
                    }

                    float invNorm1 = 1f / Mathf.Sqrt(sumSq + 1e-6f);
                    float sumSq2 = 0f;
                    for (int i = 0; i < blockLen; i++)
                    {
                        float v = Mathf.Min(block[i] * invNorm1, 0.2f);
                        block[i] = v;
                        sumSq2 += v * v;
                    }

                    float invNorm2 = 1f / Mathf.Sqrt(sumSq2 + 1e-6f);
                    for (int i = 0; i < blockLen; i++)
                    {
                        _hogVector[outIdx++] = block[i] * invNorm2;
                    }
                }
            }
        }

        private (string label, float confidence) PredictLinearSvm()
        {
            int numClasses = _model.numClasses;
            int numFeatures = _model.numFeatures;
            float[] weights = _model.weights;
            float[] intercept = _model.intercept;

            int bestClass = 0;
            float bestScore = float.NegativeInfinity;
            float secondBest = float.NegativeInfinity;

            for (int c = 0; c < numClasses; c++)
            {
                float score = intercept[c];
                int rowStart = c * numFeatures;
                for (int f = 0; f < numFeatures; f++)
                {
                    score += weights[rowStart + f] * _hogVector[f];
                }

                if (score > bestScore)
                {
                    secondBest = bestScore;
                    bestScore = score;
                    bestClass = c;
                }
                else if (score > secondBest)
                {
                    secondBest = score;
                }
            }

            float margin = bestScore - secondBest;
            float confidence = 1f / (1f + Mathf.Exp(-margin * 1.5f));
            return (_model.classes[bestClass], confidence);
        }

        /// <summary>
        /// Intenta normalizar una lectura al formato español moderno NNNNLLL (4 dígitos + 3 consonantes).
        /// </summary>
        public static string FormatSpanishPlate(string rawText)
        {
            if (string.IsNullOrEmpty(rawText) || rawText.Length != 7)
                return rawText;

            char[] chars = rawText.ToUpperInvariant().ToCharArray();
            for (int i = 0; i < 4; i++)
            {
                if (!char.IsDigit(chars[i]) && LetterToDigit.TryGetValue(chars[i], out char d))
                    chars[i] = d;
            }
            for (int i = 4; i < 7; i++)
            {
                if (DigitToLetter.TryGetValue(chars[i], out char l))
                    chars[i] = l;
            }
            return new string(chars);
        }

        /// <summary>
        /// Valida estrictamente el formato de matrícula española moderna:
        /// exactamente 4 dígitos seguidos de 3 consonantes permitidas (sin vocales, Ñ ni Q).
        /// </summary>
        public static bool IsValidSpanishPlate(string text)
        {
            if (string.IsNullOrEmpty(text) || text.Length != 7)
                return false;

            for (int i = 0; i < 4; i++)
            {
                if (text[i] < '0' || text[i] > '9')
                    return false;
            }
            for (int i = 4; i < 7; i++)
            {
                if (ValidSpanishConsonants.IndexOf(text[i]) < 0)
                    return false;
            }
            return true;
        }

        public static string FormatWithSpace(string plate)
        {
            if (!string.IsNullOrEmpty(plate) && plate.Length == 7)
                return plate.Substring(0, 4) + " " + plate.Substring(4, 3);
            return plate;
        }
    }
}
