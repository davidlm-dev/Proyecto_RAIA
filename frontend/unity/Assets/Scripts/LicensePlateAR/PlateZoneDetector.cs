using System;
using System.Collections.Generic;
using UnityEngine;

namespace ProyectoRAIA.LicensePlateAR
{
    /// <summary>
    /// Detector de zonas de matrícula y segmentador de caracteres en C# puro
    /// (sin plugins de pago). Combina detección de banda azul europea y densidad
    /// de bordes verticales, seguido de umbralización adaptativa por imagen
    /// integral y componentes conectados.
    /// </summary>
    public readonly struct PlateQuad
    {
        public readonly Vector2 TL;
        public readonly Vector2 TR;
        public readonly Vector2 BR;
        public readonly Vector2 BL;
        public readonly IntRect Bounds;

        public PlateQuad(IntRect rect)
        {
            TL = new Vector2(rect.X, rect.Y);
            TR = new Vector2(rect.Right, rect.Y);
            BR = new Vector2(rect.Right, rect.Bottom);
            BL = new Vector2(rect.X, rect.Bottom);
            Bounds = rect;
        }

        public PlateQuad(Vector2 tl, Vector2 tr, Vector2 br, Vector2 bl, int imgW, int imgH)
        {
            TL = tl;
            TR = tr;
            BR = br;
            BL = bl;
            int minX = Mathf.Clamp(Mathf.FloorToInt(Mathf.Min(Mathf.Min(tl.x, tr.x), Mathf.Min(br.x, bl.x))), 0, imgW - 1);
            int minY = Mathf.Clamp(Mathf.FloorToInt(Mathf.Min(Mathf.Min(tl.y, tr.y), Mathf.Min(br.y, bl.y))), 0, imgH - 1);
            int maxX = Mathf.Clamp(Mathf.CeilToInt(Mathf.Max(Mathf.Max(tl.x, tr.x), Mathf.Max(br.x, bl.x))), minX + 1, imgW);
            int maxY = Mathf.Clamp(Mathf.CeilToInt(Mathf.Max(Mathf.Max(tl.y, tr.y), Mathf.Max(br.y, bl.y))), minY + 1, imgH);
            Bounds = new IntRect(minX, minY, maxX - minX, maxY - minY);
        }
    }

    public class PlateZoneDetector
    {
        private const int CanonicalPlateW = 260;
        private const int CanonicalPlateH = 64;

        private readonly HogSvmClassifier _classifier;
        private readonly Queue<int> _bfsQueue = new Queue<int>(2048);

        // Buffers reutilizables para evitar asignaciones en cada frame (0 GC stutter)
        private byte[] _grayBuffer;
        private bool[] _blueMask;
        private bool[] _brightMask;
        private bool[] _edgeMask;
        private bool[] _visitedBuffer;
        private int[] _rowGradBuffer;
        private readonly byte[] _roiRgb = new byte[CanonicalPlateW * CanonicalPlateH * 3];
        private readonly byte[] _roiGray = new byte[CanonicalPlateW * CanonicalPlateH];

        public PlateZoneDetector(HogSvmClassifier classifier)
        {
            _classifier = classifier;
        }

        private void EnsureFrameBuffers(int width, int height)
        {
            int count = width * height;
            if (_grayBuffer == null || _grayBuffer.Length != count)
            {
                _grayBuffer = new byte[count];
                _blueMask = new bool[count];
                _brightMask = new bool[count];
                _edgeMask = new bool[count];
                _visitedBuffer = new bool[count];
            }
            if (_rowGradBuffer == null || _rowGradBuffer.Length != width)
            {
                _rowGradBuffer = new int[width];
            }
        }

        /// <summary>
        /// Analiza un frame RGB24 (top-down, 3 bytes por píxel) y devuelve las
        /// matrículas detectadas ordenadas por confianza.
        /// </summary>
        public List<PlateRecognitionResult> DetectAndReadRgb24(
            byte[] rgb24,
            int width,
            int height,
            bool applySpanishFormat = true,
            bool strictSpanishOnly = true,
            float minConfidence = 0.55f)
        {
            EnsureFrameBuffers(width, height);
            ConvertRgb24ToGray(rgb24, width, height, _grayBuffer);

            var scored = new List<(float score, PlateRecognitionResult result)>();

            // 1. Pasada rápida: banda azul europea (la más fiable y rápida para España)
            var blueCandidates = new List<(PlateQuad quad, string source)>();
            DetectBlueStripCandidates(rgb24, width, height, blueCandidates);
            EvaluateCandidates(
                blueCandidates, rgb24, _grayBuffer, width, height,
                applySpanishFormat, strictSpanishOnly, minConfidence, scored
            );

            // Si ya encontramos una matrícula española válida con buena confianza,
            // saltamos la pasada morfológica completa para ganar ~65% de velocidad.
            bool foundStrongHit = false;
            for (int i = 0; i < scored.Count; i++)
            {
                if (scored[i].result.Confidence >= 0.70f)
                {
                    foundStrongHit = true;
                    break;
                }
            }

            if (!foundStrongHit)
            {
                // 2. Pasada de placas blancas/claras neutras (inmune a parrillas negras y hojas/fondos con color)
                var brightCandidates = new List<(PlateQuad quad, string source)>();
                DetectBrightPlateCandidates(rgb24, _grayBuffer, width, height, brightCandidates);
                EvaluateCandidates(
                    brightCandidates, rgb24, _grayBuffer, width, height,
                    applySpanishFormat, strictSpanishOnly, minConfidence, scored
                );

                for (int i = 0; i < scored.Count; i++)
                {
                    if (scored[i].result.Confidence >= 0.70f)
                    {
                        foundStrongHit = true;
                        break;
                    }
                }
            }

            if (!foundStrongHit)
            {
                // 3. Pasada morfológica por densidad de bordes verticales (matrículas en sombra)
                var gradCandidates = new List<(PlateQuad quad, string source)>();
                DetectGradientDensityCandidates(_grayBuffer, width, height, gradCandidates);
                EvaluateCandidates(
                    gradCandidates, rgb24, _grayBuffer, width, height,
                    applySpanishFormat, strictSpanishOnly, minConfidence, scored
                );
            }

            // NMS por IoU y contención
            scored.Sort((a, b) => b.score.CompareTo(a.score));
            var accepted = new List<PlateRecognitionResult>();
            foreach (var item in scored)
            {
                bool overlaps = false;
                foreach (var prev in accepted)
                {
                    ComputeOverlap(item.result.ViewportRect, prev.ViewportRect, out float iou, out float containment);
                    if (iou >= 0.30f || containment >= 0.60f)
                    {
                        overlaps = true;
                        break;
                    }
                }
                if (!overlaps)
                    accepted.Add(item.result);
            }

            return accepted;
        }

        private static bool TryExtractBestSpanishWindow(
            List<CharRecognition> allChars,
            bool applySpanishFormat,
            bool strictSpanishOnly,
            float minConfidence,
            out List<CharRecognition> bestChars,
            out string bestRaw,
            out string bestFinal,
            out float bestConf)
        {
            bestChars = allChars;
            bestRaw = string.Empty;
            bestFinal = string.Empty;
            bestConf = 0f;

            if (!strictSpanishOnly)
            {
                char[] rawArr = new char[allChars.Count];
                float sum = 0f;
                for (int i = 0; i < allChars.Count; i++)
                {
                    rawArr[i] = allChars[i].Label.Length > 0 ? allChars[i].Label[0] : '?';
                    sum += allChars[i].Confidence;
                }
                bestRaw = new string(rawArr);
                bestFinal = applySpanishFormat ? HogSvmClassifier.FormatSpanishPlate(bestRaw) : bestRaw;
                bestConf = sum / allChars.Count;
                return bestConf >= minConfidence;
            }

            if (allChars.Count < 7 || allChars.Count > 10)
                return false;

            bool found = false;
            for (int start = 0; start <= allChars.Count - 7; start++)
            {
                char[] subRawArr = new char[7];
                float subSum = 0f;
                for (int k = 0; k < 7; k++)
                {
                    var ch = allChars[start + k];
                    subRawArr[k] = ch.Label.Length > 0 ? ch.Label[0] : '?';
                    subSum += ch.Confidence;
                }

                string subRaw = new string(subRawArr);
                string subFmt = HogSvmClassifier.FormatSpanishPlate(subRaw);
                if (!HogSvmClassifier.IsValidSpanishPlate(subFmt))
                    continue;

                float subConf = subSum / 7f;
                if (subConf < minConfidence)
                    continue;

                if (!found || subConf > bestConf)
                {
                    found = true;
                    bestConf = subConf;
                    bestRaw = subRaw;
                    bestFinal = subFmt;
                    bestChars = allChars.GetRange(start, 7);
                }
            }

            return found;
        }

        private void EvaluateCandidates(
            List<(PlateQuad quad, string source)> candidates,
            byte[] rgb24,
            byte[] gray,
            int width,
            int height,
            bool applySpanishFormat,
            bool strictSpanishOnly,
            float minConfidence,
            List<(float score, PlateRecognitionResult result)> scored)
        {
            foreach (var (quad, source) in candidates)
            {
                IntRect rect = quad.Bounds;
                var charBoxes = SegmentCharactersInRegion(rgb24, gray, width, height, rect);
                if (strictSpanishOnly)
                {
                    if (charBoxes.Count < 7 || charBoxes.Count > 10)
                        continue;
                }
                else if (charBoxes.Count < 4 || charBoxes.Count > 9)
                {
                    continue;
                }

                var recognizedChars = new List<CharRecognition>(charBoxes.Count);
                for (int i = 0; i < charBoxes.Count; i++)
                {
                    IntRect box = charBoxes[i];
                    IntRect padded = ExpandRect(box, 1, Mathf.Max(1, Mathf.RoundToInt(box.Height * 0.04f)), width, height);
                    var (label, conf) = _classifier.ClassifyCrop(gray, width, height, padded);
                    recognizedChars.Add(new CharRecognition(box, label, conf));
                }

                if (!TryExtractBestSpanishWindow(
                    recognizedChars, applySpanishFormat, strictSpanishOnly, minConfidence,
                    out var finalChars, out string rawText, out string finalText, out float avgConf))
                {
                    continue;
                }

                float lengthBonus = finalChars.Count == 7 ? 1.0f : 0.85f;
                float sourceBonus = source == "blue_strip" ? 1.05f : 1.0f;
                float score = avgConf * lengthBonus * sourceBonus;

                Rect viewportRect = new Rect(
                    rect.X / (float)width,
                    1f - (rect.Bottom / (float)height),
                    rect.Width / (float)width,
                    rect.Height / (float)height
                );

                scored.Add((score, new PlateRecognitionResult
                {
                    ViewportRect = viewportRect,
                    Text = finalText,
                    RawText = rawText,
                    Confidence = avgConf,
                    DetectorSource = source,
                    Characters = finalChars
                }));
            }
        }

        /// <summary>
        /// Lee matrículas directamente desde las cajas detectadas por YOLOv8n (coordenadas full-res),
        /// refinando inclinaciones fuertes (±40°) y aplicando segmentación + HOG + SVM lineal.
        /// </summary>
        public List<PlateRecognitionResult> ReadFromYoloBoxes(
            List<(IntRect box, float confidence)> yoloBoxes,
            Color32[] fullResPixels,
            int fullW,
            int fullH,
            bool fullResMirrored,
            bool applySpanishFormat = true,
            bool strictSpanishOnly = true,
            float minConfidence = 0.68f)
        {
            var candidates = new List<(PlateQuad quad, string source)>(yoloBoxes.Count);
            for (int i = 0; i < yoloBoxes.Count; i++)
            {
                PlateQuad quad = RefineYoloBoxToQuad(
                    yoloBoxes[i].box, fullResPixels, fullW, fullH, fullResMirrored
                );
                candidates.Add((quad, "yolo"));
            }

            var scored = new List<(float score, PlateRecognitionResult result)>();
            EvaluateCandidatesMultiRes(
                candidates, fullW, fullH, fullResPixels, fullW, fullH, fullResMirrored,
                applySpanishFormat, strictSpanishOnly, minConfidence, scored
            );

            // Si alguna caja YOLO no dio lectura válida al primer intento (ej. reflejo/borde oscuro),
            // probamos un recorte ligeramente más ceñido (cuesta < 1 ms y multiplica las lecturas cotejadas).
            if (scored.Count == 0 && yoloBoxes.Count > 0)
            {
                var tighter = new List<(PlateQuad quad, string source)>(yoloBoxes.Count);
                for (int i = 0; i < yoloBoxes.Count; i++)
                {
                    IntRect b = yoloBoxes[i].box;
                    int ix = Mathf.RoundToInt(b.Width * 0.03f);
                    int iy = Mathf.RoundToInt(b.Height * 0.08f);
                    if (b.Width - 2 * ix > 16 && b.Height - 2 * iy > 8)
                    {
                        IntRect shrunk = new IntRect(b.X + ix, b.Y + iy, b.Width - 2 * ix, b.Height - 2 * iy);
                        tighter.Add((new PlateQuad(shrunk), "yolo"));
                    }
                }
                if (tighter.Count > 0)
                {
                    EvaluateCandidatesMultiRes(
                        tighter, fullW, fullH, fullResPixels, fullW, fullH, fullResMirrored,
                        applySpanishFormat, strictSpanishOnly, minConfidence, scored
                    );
                }
            }

            return ApplyNms(scored);
        }

        /// <summary>
        /// Si la caja de YOLO es casi cuadrada (matrícula inclinada como a 35°), ajusta el
        /// paralelogramo blanco/claro dentro de la caja para enderezar la perspectiva antes del OCR.
        /// </summary>
        private PlateQuad RefineYoloBoxToQuad(
            IntRect box,
            Color32[] pixels,
            int fullW,
            int fullH,
            bool mirrored)
        {
            PlateQuad fallback = new PlateQuad(box);
            if (box.Width / (float)Mathf.Max(1, box.Height) > 2.2f)
                return fallback;

            int padX = Mathf.Max(4, Mathf.RoundToInt(box.Width * 0.08f));
            int padY = Mathf.Max(4, Mathf.RoundToInt(box.Height * 0.10f));
            int rx1 = Mathf.Max(0, box.X - padX);
            int ry1 = Mathf.Max(0, box.Y - padY);
            int rx2 = Mathf.Min(fullW, box.Right + padX);
            int ry2 = Mathf.Min(fullH, box.Bottom + padY);
            int rw = rx2 - rx1;
            int rh = ry2 - ry1;
            if (rw < 20 || rh < 10)
                return fallback;

            bool[] mask = new bool[rw * rh];
            for (int y = 0; y < rh; y++)
            {
                int srcY = ry1 + y;
                int uRow = (mirrored ? srcY : (fullH - 1 - srcY)) * fullW;
                int mRow = y * rw;
                for (int x = 0; x < rw; x++)
                {
                    Color32 c = pixels[uRow + rx1 + x];
                    int g = (c.r * 77 + c.g * 150 + c.b * 29) >> 8;
                    int maxC = c.r > c.g ? (c.r > c.b ? c.r : c.b) : (c.g > c.b ? c.g : c.b);
                    int minC = c.r < c.g ? (c.r < c.b ? c.r : c.b) : (c.g < c.b ? c.g : c.b);
                    bool neutral = g >= 95 && (maxC - minC) <= 90;
                    bool coolNight = g >= 120 && c.b >= c.g && c.g >= c.r && c.r >= 70;
                    if (neutral || coolNight)
                        mask[mRow + x] = true;
                }
            }

            // Buscamos el mayor componente brillante centrado dentro de la caja YOLO
            bool[] vis = new bool[rw * rh];
            int bestArea = 0;
            int bestMinX = 0, bestMaxX = 0;
            float bestMeanX = 0f, bestMeanY = 0f, bestSlope = 0f;

            for (int y = 0; y < rh; y++)
            {
                int row = y * rw;
                for (int x = 0; x < rw; x++)
                {
                    int idx = row + x;
                    if (!mask[idx] || vis[idx]) continue;

                    _bfsQueue.Clear();
                    _bfsQueue.Enqueue(idx);
                    vis[idx] = true;

                    int minX = x, maxX = x, area = 0;
                    double sumX = 0, sumY = 0, sumXX = 0, sumXY = 0;

                    while (_bfsQueue.Count > 0)
                    {
                        int cur = _bfsQueue.Dequeue();
                        int cy = cur / rw;
                        int cx = cur - cy * rw;
                        area++;
                        sumX += cx; sumY += cy;
                        sumXX += (double)cx * cx;
                        sumXY += (double)cx * cy;
                        if (cx < minX) minX = cx;
                        if (cx > maxX) maxX = cx;

                        for (int dy = -1; dy <= 1; dy++)
                        {
                            int ny = cy + dy;
                            if (ny < 0 || ny >= rh) continue;
                            int nRow = ny * rw;
                            for (int dx = -1; dx <= 1; dx++)
                            {
                                if (dx == 0 && dy == 0) continue;
                                int nx = cx + dx;
                                if (nx < 0 || nx >= rw) continue;
                                int ni = nRow + nx;
                                if (mask[ni] && !vis[ni])
                                {
                                    vis[ni] = true;
                                    _bfsQueue.Enqueue(ni);
                                }
                            }
                        }
                    }

                    if (area > bestArea)
                    {
                        float mx = (float)(sumX / area);
                        float my = (float)(sumY / area);
                        // Evitamos saltar al parachoques blanco en el borde superior/inferior
                        if (Mathf.Abs(my - rh * 0.5f) > rh * 0.25f)
                            continue;
                        double denom = sumXX - (sumX * sumX) / area;
                        float slope = denom > 1.0 ? Mathf.Clamp((float)((sumXY - (sumX * sumY) / area) / denom), -0.85f, 0.85f) : 0f;
                        bestArea = area;
                        bestMinX = minX;
                        bestMaxX = maxX;
                        bestMeanX = mx;
                        bestMeanY = my;
                        bestSlope = slope;
                    }
                }
            }

            if (bestArea < box.Area * 0.15f || Mathf.Abs(bestSlope) < 0.08f)
                return fallback;

            float cbw = Mathf.Max(1f, bestMaxX - bestMinX + 1f);
            float estH = Mathf.Clamp((bestArea / cbw) * 1.35f, 10f, box.Height * 0.95f);
            float halfH = estH * 0.62f;
            float lx = Mathf.Max(0f, bestMinX - Mathf.Max(2f, cbw * 0.06f));
            float rx = Mathf.Min(rw - 1f, bestMaxX + Mathf.Max(2f, cbw * 0.06f));
            float ly = bestMeanY + bestSlope * (lx - bestMeanX);
            float ry = bestMeanY + bestSlope * (rx - bestMeanX);

            Vector2 tl = new Vector2(rx1 + lx, Mathf.Clamp(ry1 + ly - halfH, 0f, fullH - 1f));
            Vector2 tr = new Vector2(rx1 + rx, Mathf.Clamp(ry1 + ry - halfH, 0f, fullH - 1f));
            Vector2 br = new Vector2(rx1 + rx, Mathf.Clamp(ry1 + ry + halfH, 0f, fullH - 1f));
            Vector2 bl = new Vector2(rx1 + lx, Mathf.Clamp(ry1 + ly + halfH, 0f, fullH - 1f));
            return new PlateQuad(tl, tr, br, bl, fullW, fullH);
        }

        /// <summary>
        /// Detección multirresolución: busca zonas candidatas rápido en baja resolución
        /// y recorta/normaliza cada matrícula desde la imagen a resolución completa (260x64)
        /// para leer matrículas lejanas con mucha mayor nitidez.
        /// </summary>
        public List<PlateRecognitionResult> DetectAndReadMultiRes(
            byte[] lowResRgb24,
            int lowW,
            int lowH,
            Color32[] fullResPixels,
            int fullW,
            int fullH,
            bool fullResMirrored,
            bool applySpanishFormat = true,
            bool strictSpanishOnly = true,
            float minConfidence = 0.55f)
        {
            EnsureFrameBuffers(lowW, lowH);
            ConvertRgb24ToGray(lowResRgb24, lowW, lowH, _grayBuffer);

            var scored = new List<(float score, PlateRecognitionResult result)>();

            // 1. Pasada rápida: banda azul europea
            var blueCandidates = new List<(PlateQuad quad, string source)>();
            DetectBlueStripCandidates(lowResRgb24, lowW, lowH, blueCandidates);
            EvaluateCandidatesMultiRes(
                blueCandidates, lowW, lowH, fullResPixels, fullW, fullH, fullResMirrored,
                applySpanishFormat, strictSpanishOnly, minConfidence, scored
            );

            bool foundStrongHit = false;
            for (int i = 0; i < scored.Count; i++)
            {
                if (scored[i].result.Confidence >= 0.70f)
                {
                    foundStrongHit = true;
                    break;
                }
            }

            if (!foundStrongHit)
            {
                // 2. Pasada de placas blancas/claras con rectificación de inclinación (hasta ~40°)
                var brightCandidates = new List<(PlateQuad quad, string source)>();
                DetectBrightPlateCandidates(lowResRgb24, _grayBuffer, lowW, lowH, brightCandidates);
                EvaluateCandidatesMultiRes(
                    brightCandidates, lowW, lowH, fullResPixels, fullW, fullH, fullResMirrored,
                    applySpanishFormat, strictSpanishOnly, minConfidence, scored
                );

                for (int i = 0; i < scored.Count; i++)
                {
                    if (scored[i].result.Confidence >= 0.70f)
                    {
                        foundStrongHit = true;
                        break;
                    }
                }
            }

            if (!foundStrongHit)
            {
                // 3. Pasada morfológica por bordes verticales (matrículas en sombra profunda)
                var gradCandidates = new List<(PlateQuad quad, string source)>();
                DetectGradientDensityCandidates(_grayBuffer, lowW, lowH, gradCandidates);
                EvaluateCandidatesMultiRes(
                    gradCandidates, lowW, lowH, fullResPixels, fullW, fullH, fullResMirrored,
                    applySpanishFormat, strictSpanishOnly, minConfidence, scored
                );
            }

            return ApplyNms(scored);
        }

        /// <summary>
        /// Estima un quad desinclinado sobre la imagen original a partir de la recta de los caracteres
        /// (sin doble interpolación). Solo se activa si hay >= 5 caracteres alineados con bajo error
        /// y pendiente apreciable (|slope| en [0.04, 0.35]).
        /// </summary>
        private static bool TryComputeDeskewedQuad(
            Vector2 tl, Vector2 tr, Vector2 br, Vector2 bl,
            List<IntRect> charBoxes,
            int fullW, int fullH,
            out Vector2 newTl, out Vector2 newTr, out Vector2 newBr, out Vector2 newBl)
        {
            newTl = tl; newTr = tr; newBr = br; newBl = bl;
            if (charBoxes == null || charBoxes.Count < 5)
                return false;

            float meanX = 0f, meanY = 0f;
            for (int i = 0; i < charBoxes.Count; i++)
            {
                meanX += charBoxes[i].CenterX;
                meanY += charBoxes[i].CenterY;
            }
            meanX /= charBoxes.Count;
            meanY /= charBoxes.Count;

            float num = 0f, den = 0f;
            for (int i = 0; i < charBoxes.Count; i++)
            {
                float dx = charBoxes[i].CenterX - meanX;
                num += dx * (charBoxes[i].CenterY - meanY);
                den += dx * dx;
            }
            if (den < 100f)
                return false;

            float slope = num / den;
            if (Mathf.Abs(slope) < 0.04f || Mathf.Abs(slope) > 0.35f)
                return false;

            float intercept = meanY - slope * meanX;
            float resSum = 0f;
            for (int i = 0; i < charBoxes.Count; i++)
                resSum += Mathf.Abs(charBoxes[i].CenterY - (slope * charBoxes[i].CenterX + intercept));
            if ((resSum / charBoxes.Count) > CanonicalPlateH * 0.08f)
                return false;

            float medianH = Median(charBoxes, b => b.Height);
            float halfH = Mathf.Max(medianH * 0.85f, CanonicalPlateH * 0.42f);
            float vLeftTop = (intercept - halfH) / CanonicalPlateH;
            float vLeftBot = (intercept + halfH) / CanonicalPlateH;
            float yRight = slope * (CanonicalPlateW - 1f) + intercept;
            float vRightTop = (yRight - halfH) / CanonicalPlateH;
            float vRightBot = (yRight + halfH) / CanonicalPlateH;

            newTl = ClampToImage(Vector2.LerpUnclamped(tl, bl, vLeftTop), fullW, fullH);
            newBl = ClampToImage(Vector2.LerpUnclamped(tl, bl, vLeftBot), fullW, fullH);
            newTr = ClampToImage(Vector2.LerpUnclamped(tr, br, vRightTop), fullW, fullH);
            newBr = ClampToImage(Vector2.LerpUnclamped(tr, br, vRightBot), fullW, fullH);
            return true;
        }

        private static Vector2 ClampToImage(Vector2 p, int w, int h)
        {
            return new Vector2(Mathf.Clamp(p.x, 0f, w - 1f), Mathf.Clamp(p.y, 0f, h - 1f));
        }

        private bool ClassifyCanonicalPlate(
            List<IntRect> charBoxes,
            bool applySpanishFormat,
            bool strictSpanishOnly,
            float minConfidence,
            out List<CharRecognition> finalChars,
            out string rawText,
            out string finalText,
            out float avgConf)
        {
            finalChars = null;
            rawText = string.Empty;
            finalText = string.Empty;
            avgConf = 0f;

            if (strictSpanishOnly)
            {
                if (charBoxes.Count < 7 || charBoxes.Count > 10)
                    return false;
            }
            else if (charBoxes.Count < 4 || charBoxes.Count > 9)
            {
                return false;
            }

            var recognizedChars = new List<CharRecognition>(charBoxes.Count);
            for (int i = 0; i < charBoxes.Count; i++)
            {
                IntRect box = charBoxes[i];
                IntRect padded = ExpandRect(box, 1, Mathf.Max(1, Mathf.RoundToInt(box.Height * 0.04f)), CanonicalPlateW, CanonicalPlateH);
                var (label, conf) = _classifier.ClassifyCrop(_roiGray, CanonicalPlateW, CanonicalPlateH, padded);
                recognizedChars.Add(new CharRecognition(box, label, conf));
            }

            return TryExtractBestSpanishWindow(
                recognizedChars, applySpanishFormat, strictSpanishOnly, minConfidence,
                out finalChars, out rawText, out finalText, out avgConf);
        }

        private void EvaluateCandidatesMultiRes(
            List<(PlateQuad quad, string source)> candidates,
            int lowW,
            int lowH,
            Color32[] fullResPixels,
            int fullW,
            int fullH,
            bool fullResMirrored,
            bool applySpanishFormat,
            bool strictSpanishOnly,
            float minConfidence,
            List<(float score, PlateRecognitionResult result)> scored)
        {
            float scaleX = fullW / (float)lowW;
            float scaleY = fullH / (float)lowH;
            IntRect canonicalRect = new IntRect(0, 0, CanonicalPlateW, CanonicalPlateH);

            foreach (var (quad, source) in candidates)
            {
                Vector2 tl = new Vector2(quad.TL.x * scaleX, quad.TL.y * scaleY);
                Vector2 tr = new Vector2(quad.TR.x * scaleX, quad.TR.y * scaleY);
                Vector2 br = new Vector2(quad.BR.x * scaleX, quad.BR.y * scaleY);
                Vector2 bl = new Vector2(quad.BL.x * scaleX, quad.BL.y * scaleY);

                // 1. Primer remuestreo desde la imagen original en alta resolución
                ExtractCanonicalPlateFromQuad(fullResPixels, fullW, fullH, fullResMirrored, tl, tr, br, bl);
                var charBoxes = SegmentCharactersInRegion(_roiRgb, _roiGray, CanonicalPlateW, CanonicalPlateH, canonicalRect);

                bool hasBest = ClassifyCanonicalPlate(
                    charBoxes, applySpanishFormat, strictSpanishOnly, minConfidence,
                    out var finalChars, out string rawText, out string finalText, out float avgConf);

                // 2. Desinclinación universal sobre la imagen original (solo si hay pendiente fiable y mejora el resultado)
                if (TryComputeDeskewedQuad(tl, tr, br, bl, charBoxes, fullW, fullH,
                    out Vector2 dTl, out Vector2 dTr, out Vector2 dBr, out Vector2 dBl))
                {
                    ExtractCanonicalPlateFromQuad(fullResPixels, fullW, fullH, fullResMirrored, dTl, dTr, dBr, dBl);
                    var dBoxes = SegmentCharactersInRegion(_roiRgb, _roiGray, CanonicalPlateW, CanonicalPlateH, canonicalRect);
                    if (ClassifyCanonicalPlate(
                        dBoxes, applySpanishFormat, strictSpanishOnly, minConfidence,
                        out var dChars, out string dRaw, out string dFinal, out float dConf))
                    {
                        if (!hasBest || dConf > avgConf)
                        {
                            hasBest = true;
                            finalChars = dChars;
                            rawText = dRaw;
                            finalText = dFinal;
                            avgConf = dConf;
                        }
                    }
                }

                if (!hasBest)
                    continue;

                float lengthBonus = finalChars.Count == 7 ? 1.0f : 0.85f;
                float sourceBonus = source == "blue_strip" ? 1.05f : 1.0f;
                float score = avgConf * lengthBonus * sourceBonus;

                IntRect lowRect = quad.Bounds;
                Rect viewportRect = new Rect(
                    lowRect.X / (float)lowW,
                    1f - (lowRect.Bottom / (float)lowH),
                    lowRect.Width / (float)lowW,
                    lowRect.Height / (float)lowH
                );

                scored.Add((score, new PlateRecognitionResult
                {
                    ViewportRect = viewportRect,
                    Text = finalText,
                    RawText = rawText,
                    Confidence = avgConf,
                    DetectorSource = source,
                    Characters = finalChars
                }));
            }
        }

        private void ExtractCanonicalPlateFromQuad(
            Color32[] pixels,
            int fullW,
            int fullH,
            bool mirrored,
            Vector2 tl,
            Vector2 tr,
            Vector2 br,
            Vector2 bl)
        {
            float invW = 1f / CanonicalPlateW;
            float invH = 1f / CanonicalPlateH;

            for (int y = 0; y < CanonicalPlateH; y++)
            {
                float v = (y + 0.5f) * invH;
                Vector2 leftPt = Vector2.Lerp(tl, bl, v);
                Vector2 rightPt = Vector2.Lerp(tr, br, v);
                int dstRowGray = y * CanonicalPlateW;
                int dstRowRgb = dstRowGray * 3;

                for (int x = 0; x < CanonicalPlateW; x++)
                {
                    float u = (x + 0.5f) * invW;
                    float srcXf = leftPt.x + (rightPt.x - leftPt.x) * u;
                    float srcYf = leftPt.y + (rightPt.y - leftPt.y) * u;

                    int x0 = Mathf.Clamp(Mathf.FloorToInt(srcXf), 0, fullW - 1);
                    int x1 = Mathf.Clamp(x0 + 1, 0, fullW - 1);
                    int y0 = Mathf.Clamp(Mathf.FloorToInt(srcYf), 0, fullH - 1);
                    int y1 = Mathf.Clamp(y0 + 1, 0, fullH - 1);
                    float fx = Mathf.Clamp01(srcXf - x0);
                    float fy = Mathf.Clamp01(srcYf - y0);

                    int uRow0 = (mirrored ? y0 : (fullH - 1 - y0)) * fullW;
                    int uRow1 = (mirrored ? y1 : (fullH - 1 - y1)) * fullW;

                    Color32 c00 = pixels[uRow0 + x0];
                    Color32 c10 = pixels[uRow0 + x1];
                    Color32 c01 = pixels[uRow1 + x0];
                    Color32 c11 = pixels[uRow1 + x1];

                    float w00 = (1f - fx) * (1f - fy);
                    float w10 = fx * (1f - fy);
                    float w01 = (1f - fx) * fy;
                    float w11 = fx * fy;

                    byte r = (byte)(c00.r * w00 + c10.r * w10 + c01.r * w01 + c11.r * w11);
                    byte g = (byte)(c00.g * w00 + c10.g * w10 + c01.g * w01 + c11.g * w11);
                    byte b = (byte)(c00.b * w00 + c10.b * w10 + c01.b * w01 + c11.b * w11);

                    int rgbIdx = dstRowRgb + x * 3;
                    _roiRgb[rgbIdx] = r;
                    _roiRgb[rgbIdx + 1] = g;
                    _roiRgb[rgbIdx + 2] = b;
                    _roiGray[dstRowGray + x] = (byte)((r * 77 + g * 150 + b * 29) >> 8);
                }
            }
        }

        private static List<PlateRecognitionResult> ApplyNms(List<(float score, PlateRecognitionResult result)> scored)
        {
            scored.Sort((a, b) => b.score.CompareTo(a.score));
            var accepted = new List<PlateRecognitionResult>();
            foreach (var item in scored)
            {
                bool overlaps = false;
                foreach (var prev in accepted)
                {
                    ComputeOverlap(item.result.ViewportRect, prev.ViewportRect, out float iou, out float containment);
                    if (iou >= 0.30f || containment >= 0.60f)
                    {
                        overlaps = true;
                        break;
                    }
                }
                if (!overlaps)
                    accepted.Add(item.result);
            }
            return accepted;
        }

        private static void ConvertRgb24ToGray(byte[] rgb24, int w, int h, byte[] gray)
        {
            int count = w * h;
            for (int i = 0, p = 0; i < count; i++, p += 3)
            {
                gray[i] = (byte)((rgb24[p] * 77 + rgb24[p + 1] * 150 + rgb24[p + 2] * 29) >> 8);
            }
        }

        /// <summary>
        /// Detector A: busca la banda azul europea ('E') y proyecta la matrícula a su derecha.
        /// </summary>
        private void DetectBlueStripCandidates(
            byte[] rgb24,
            int w,
            int h,
            List<(PlateQuad quad, string source)> outCandidates)
        {
            Array.Clear(_blueMask, 0, w * h);
            for (int i = 0, p = 0; i < w * h; i++, p += 3)
            {
                byte r = rgb24[p];
                byte g = rgb24[p + 1];
                byte b = rgb24[p + 2];
                // Azul europeo tolerante a distancia, luz cálida y compresión de vídeo
                if (b > 55 && b > r * 1.18f && b > g * 1.05f && (b - r) > 14)
                {
                    _blueMask[i] = true;
                }
            }

            var components = FindConnectedComponents(_blueMask, w, h, 10);
            int minStripH = Mathf.Max(6, Mathf.RoundToInt(h * 0.016f));

            foreach (var (box, _) in components)
            {
                if (box.Height < minStripH || box.Width < 2)
                    continue;
                float ratio = box.Height / (float)box.Width;
                if (ratio < 1.0f || ratio > 6.0f)
                    continue;

                int estW = Mathf.Max(Mathf.RoundToInt(box.Height * 4.8f), Mathf.RoundToInt(box.Width * 10.8f));
                int x1 = Mathf.Clamp(box.X - 1, 0, w - 1);
                int y1 = Mathf.Clamp(box.Y - Mathf.RoundToInt(box.Height * 0.12f), 0, h - 1);
                int x2 = Mathf.Clamp(box.X + estW, x1 + 1, w);
                int y2 = Mathf.Clamp(box.Bottom + Mathf.RoundToInt(box.Height * 0.12f), y1 + 1, h);

                if (x2 - x1 >= box.Height * 2.2f)
                {
                    outCandidates.Add((new PlateQuad(new IntRect(x1, y1, x2 - x1, y2 - y1)), "blue_strip"));
                }
            }
        }

        /// <summary>
        /// Detector C: localiza rectángulos/paralelogramos blancos o blanco-azulados nocturnos
        /// y calcula su pendiente exacta para rectificar inclinaciones de hasta ±40° en C# puro.
        /// </summary>
        private void DetectBrightPlateCandidates(
            byte[] rgb24,
            byte[] gray,
            int w,
            int h,
            List<(PlateQuad quad, string source)> outCandidates)
        {
            Array.Clear(_brightMask, 0, w * h);
            int count = w * h;
            for (int i = 0, p = 0; i < count; i++, p += 3)
            {
                byte r = rgb24[p];
                byte g = rgb24[p + 1];
                byte b = rgb24[p + 2];
                byte maxC = r > g ? (r > b ? r : b) : (g > b ? g : b);
                byte minC = r < g ? (r < b ? r : b) : (g < b ? g : b);
                int chroma = maxC - minC;
                bool isNeutralBright = gray[i] >= 100 && chroma <= 88;
                bool isCoolWhiteNight = gray[i] >= 125 && b >= g && g >= r && r >= 75;
                if (isNeutralBright || isCoolWhiteNight)
                {
                    _brightMask[i] = true;
                }
            }

            int minArea = Mathf.Max(80, (w * h) / 3500);
            int maxArea = Mathf.RoundToInt(w * h * 0.20f);
            bool[] visited = (_visitedBuffer != null && _visitedBuffer.Length >= count)
                ? _visitedBuffer
                : new bool[count];
            Array.Clear(visited, 0, count);

            var plateLike = new List<(PlateQuad quad, int area)>();

            for (int y = 0; y < h; y++)
            {
                int row = y * w;
                for (int x = 0; x < w; x++)
                {
                    int startIdx = row + x;
                    if (!_brightMask[startIdx] || visited[startIdx])
                        continue;

                    _bfsQueue.Clear();
                    _bfsQueue.Enqueue(startIdx);
                    visited[startIdx] = true;

                    int minX = x, maxX = x, minY = y, maxY = y;
                    int area = 0;
                    double sumX = 0, sumY = 0, sumXX = 0, sumXY = 0;

                    while (_bfsQueue.Count > 0)
                    {
                        int cur = _bfsQueue.Dequeue();
                        int cy = cur / w;
                        int cx = cur - cy * w;
                        area++;
                        sumX += cx;
                        sumY += cy;
                        sumXX += (double)cx * cx;
                        sumXY += (double)cx * cy;

                        if (cx < minX) minX = cx;
                        if (cx > maxX) maxX = cx;
                        if (cy < minY) minY = cy;
                        if (cy > maxY) maxY = cy;

                        for (int dy = -1; dy <= 1; dy++)
                        {
                            int ny = cy + dy;
                            if (ny < 0 || ny >= h) continue;
                            int nRow = ny * w;
                            for (int dx = -1; dx <= 1; dx++)
                            {
                                if (dx == 0 && dy == 0) continue;
                                int nx = cx + dx;
                                if (nx < 0 || nx >= w) continue;
                                int nIdx = nRow + nx;
                                if (_brightMask[nIdx] && !visited[nIdx])
                                {
                                    visited[nIdx] = true;
                                    _bfsQueue.Enqueue(nIdx);
                                }
                            }
                        }
                    }

                    if (area < minArea || area > maxArea)
                        continue;

                    int bw = maxX - minX + 1;
                    int bh = maxY - minY + 1;
                    if (bw < 24 || bh < 8)
                        continue;

                    // Ajustamos recta central y = meanY + slope * (x - meanX) para medir el paralelogramo inclinado
                    float meanX = (float)(sumX / area);
                    float meanY = (float)(sumY / area);
                    double denom = sumXX - (sumX * sumX) / area;
                    float slope = denom > 1.0 ? Mathf.Clamp((float)((sumXY - (sumX * sumY) / area) / denom), -0.85f, 0.85f) : 0f;

                    float yLeft = meanY + slope * (minX - meanX);
                    float yRight = meanY + slope * (maxX - meanX);
                    float trueLength = Mathf.Sqrt(bw * bw + (yRight - yLeft) * (yRight - yLeft));
                    // Espesor vertical estimado del paralelogramo (una matrícula llena ~75-85% con los caracteres oscuros)
                    float estHeight = Mathf.Clamp((area / (float)bw) * 1.38f, 8f, bh * 1.15f);
                    float trueAspect = trueLength / Mathf.Max(1f, estHeight);

                    if (trueAspect < 1.85f || trueAspect > 6.8f)
                        continue;

                    float padX = Mathf.Max(2f, bw * 0.08f);
                    float halfH = estHeight * 0.65f;
                    float lx = Mathf.Clamp(minX - padX, 0f, w - 1f);
                    float rx = Mathf.Clamp(maxX + padX, 0f, w - 1f);
                    float ly = meanY + slope * (lx - meanX);
                    float ry = meanY + slope * (rx - meanX);

                    Vector2 tl = new Vector2(lx, Mathf.Clamp(ly - halfH, 0f, h - 1f));
                    Vector2 tr = new Vector2(rx, Mathf.Clamp(ry - halfH, 0f, h - 1f));
                    Vector2 br = new Vector2(rx, Mathf.Clamp(ry + halfH, 0f, h - 1f));
                    Vector2 bl = new Vector2(lx, Mathf.Clamp(ly + halfH, 0f, h - 1f));

                    plateLike.Add((new PlateQuad(tl, tr, br, bl, w, h), area));
                }
            }

            plateLike.Sort((a, b) => b.area.CompareTo(a.area));
            int limit = Mathf.Min(25, plateLike.Count);
            for (int i = 0; i < limit; i++)
            {
                outCandidates.Add((plateLike[i].quad, "bright_plate"));
            }
        }

        /// <summary>
        /// Detector B: densidad de bordes verticales (Sobel-X) agrupados horizontalmente.
        /// </summary>
        private void DetectGradientDensityCandidates(
            byte[] gray,
            int w,
            int h,
            List<(PlateQuad quad, string source)> outCandidates)
        {
            Array.Clear(_edgeMask, 0, w * h);
            int[] rowGrad = _rowGradBuffer;
            int windowHalf = Mathf.Clamp(w / 96, 4, 6);
            int minEdgesInWindow = 4;

            for (int y = 1; y < h - 1; y++)
            {
                int row = y * w;
                rowGrad[0] = 0;
                rowGrad[w - 1] = 0;
                for (int x = 1; x < w - 1; x++)
                {
                    int left = gray[row + x - 1];
                    int right = gray[row + x + 1];
                    int gx = Math.Abs(right - left);
                    // Umbral relativo a la luminosidad local (detecta matrículas en sombra sin fundirlas con ruido)
                    int localThresh = Mathf.Max(12, (left + right) >> 3);
                    rowGrad[x] = gx > localThresh ? 1 : 0;
                }

                // Cierre horizontal exigiendo alta densidad de trazos verticales (caracteres)
                int running = 0;
                for (int x = 0; x < w; x++)
                {
                    int addIdx = x + windowHalf;
                    int remIdx = x - windowHalf - 1;
                    if (addIdx < w) running += rowGrad[addIdx];
                    if (remIdx >= 0) running -= rowGrad[remIdx];
                    if (running >= minEdgesInWindow)
                        _edgeMask[row + x] = true;
                }
            }

            var components = FindConnectedComponents(_edgeMask, w, h, Mathf.Max(70, (w * h) / 4000));
            int maxArea = Mathf.RoundToInt(w * h * 0.25f);

            // Filtramos PRIMERO por geometría de matrícula antes de limitar el número de candidatos
            var plateLike = new List<(IntRect box, int area)>();
            for (int i = 0; i < components.Count; i++)
            {
                var (box, area) = components[i];
                if (area > maxArea || box.Height < 7 || box.Width < 24)
                    continue;
                float aspect = box.Width / (float)box.Height;
                if (aspect < 2.0f || aspect > 7.5f)
                    continue;
                float fill = area / (float)Mathf.Max(1, box.Area);
                if (fill < 0.32f)
                    continue;
                plateLike.Add((box, area));
            }

            plateLike.Sort((a, b) => b.area.CompareTo(a.area));
            int limit = Mathf.Min(30, plateLike.Count);

            for (int i = 0; i < limit; i++)
            {
                var box = plateLike[i].box;
                IntRect expanded = ExpandRect(
                    box,
                    Mathf.RoundToInt(box.Width * 0.05f),
                    Mathf.RoundToInt(box.Height * 0.14f),
                    w,
                    h);
                outCandidates.Add((new PlateQuad(expanded), "morphology"));
            }
        }

        /// <summary>
        /// Segmenta caracteres dentro de una zona de matrícula candidata usando
        /// imagen integral (umbral adaptativo O(1)) y componentes conectados.
        /// </summary>
        private List<IntRect> SegmentCharactersInRegion(
            byte[] rgb24,
            byte[] gray,
            int imgW,
            int imgH,
            IntRect region)
        {
            // 1. Detectamos y recortamos la banda azul izquierda si está presente
            int stripOffset = DetectLeftBlueStripOffset(rgb24, imgW, region);
            int rx = region.X + stripOffset;
            int ry = region.Y;
            int rw = region.Width - stripOffset;
            int rh = region.Height;
            if (rw < 20 || rh < 10)
                return new List<IntRect>();

            // 2. Imagen integral del recorte en gris para umbralización adaptativa rápida
            int iw = rw + 1;
            int[] integral = new int[(rw + 1) * (rh + 1)];
            for (int y = 0; y < rh; y++)
            {
                int rowSum = 0;
                int srcRow = (ry + y) * imgW + rx;
                int curIntRow = (y + 1) * iw;
                int prevIntRow = y * iw;
                for (int x = 0; x < rw; x++)
                {
                    rowSum += gray[srcRow + x];
                    integral[curIntRow + x + 1] = integral[prevIntRow + x + 1] + rowSum;
                }
            }

            // 3. Umbralización adaptativa invertida (trazos oscuros -> true)
            bool[] binary = new bool[rw * rh];
            int halfWin = Mathf.Max(5, rh / 5);
            int borderY = Mathf.Max(1, Mathf.RoundToInt(rh * 0.05f));

            for (int y = borderY; y < rh - borderY; y++)
            {
                int y0 = Mathf.Max(0, y - halfWin);
                int y1 = Mathf.Min(rh, y + halfWin + 1);
                int binRow = y * rw;
                int srcRow = (ry + y) * imgW + rx;

                for (int x = 0; x < rw; x++)
                {
                    int x0 = Mathf.Max(0, x - halfWin);
                    int x1 = Mathf.Min(rw, x + halfWin + 1);
                    int sum = integral[y1 * iw + x1] - integral[y0 * iw + x1]
                            - integral[y1 * iw + x0] + integral[y0 * iw + x0];
                    int count = (x1 - x0) * (y1 - y0);
                    float localMean = sum / (float)count;
                    float offset = Mathf.Max(7f, localMean * 0.11f);
                    if (gray[srcRow + x] < localMean - offset)
                        binary[binRow + x] = true;
                }
            }

            // 4. Componentes conectados + filtrado geométrico
            var comps = FindConnectedComponents(binary, rw, rh, 8);
            var rawBoxes = new List<IntRect>();

            foreach (var (box, area) in comps)
            {
                if (box.Height < rh * 0.24f || box.Height > rh * 0.92f)
                    continue;
                if (box.Width < rw * 0.02f || box.Width > rw * 0.24f)
                    continue;
                float aspect = box.Width / (float)box.Height;
                if (aspect < 0.12f || aspect > 1.25f)
                    continue;
                float fill = area / (float)Mathf.Max(1, box.Area);
                if (fill < 0.14f || fill > 0.92f)
                    continue;

                rawBoxes.Add(box);
            }

            if (rawBoxes.Count == 0)
                return rawBoxes;

            // 5. Filtrado por consistencia de altura y línea base (soporta inclinación hasta ~25°)
            float medianH = Median(rawBoxes, b => b.Height);
            var heightOk = new List<IntRect>();
            foreach (var box in rawBoxes)
            {
                if (box.Height >= medianH * 0.58f && box.Height <= medianH * 1.48f)
                    heightOk.Add(box);
            }
            if (heightOk.Count == 0)
                heightOk = rawBoxes;

            // Ajustamos una recta y = slope * x + intercept sobre los centros para tolerar inclinación
            float meanX = 0f, meanY = 0f;
            for (int i = 0; i < heightOk.Count; i++)
            {
                meanX += heightOk[i].CenterX;
                meanY += heightOk[i].CenterY;
            }
            meanX /= heightOk.Count;
            meanY /= heightOk.Count;

            float num = 0f, den = 0f;
            for (int i = 0; i < heightOk.Count; i++)
            {
                float dx = heightOk[i].CenterX - meanX;
                num += dx * (heightOk[i].CenterY - meanY);
                den += dx * dx;
            }
            float slope = den > 1e-3f ? Mathf.Clamp(num / den, -0.55f, 0.55f) : 0f;
            float intercept = meanY - slope * meanX;

            var aligned = new List<IntRect>();
            foreach (var box in heightOk)
            {
                float expectedY = slope * box.CenterX + intercept;
                if (Mathf.Abs(box.CenterY - expectedY) <= rh * 0.22f)
                {
                    aligned.Add(box);
                }
            }

            if (aligned.Count == 0)
                aligned = heightOk;

            // 6. Ordenamos de izquierda a derecha y convertimos a coordenadas globales
            aligned.Sort((a, b) => a.X.CompareTo(b.X));
            var globalBoxes = new List<IntRect>(aligned.Count);
            foreach (var b in aligned)
            {
                globalBoxes.Add(new IntRect(rx + b.X, ry + b.Y, b.Width, b.Height));
            }
            return globalBoxes;
        }

        private static int DetectLeftBlueStripOffset(byte[] rgb24, int imgW, IntRect region)
        {
            int inspectW = Mathf.Min(region.Width, Mathf.Max(6, Mathf.RoundToInt(region.Width * 0.22f)));
            int lastBlueCol = -1;
            int blueColCount = 0;

            for (int x = 0; x < inspectW; x++)
            {
                int bluePixels = 0;
                for (int y = 0; y < region.Height; y++)
                {
                    int p = ((region.Y + y) * imgW + (region.X + x)) * 3;
                    byte r = rgb24[p];
                    byte g = rgb24[p + 1];
                    byte b = rgb24[p + 2];
                    int luma = (r * 77 + g * 150 + b * 29) >> 8;
                    // Banda azul europea (azul oscuro/medio saturado, nunca el fondo blanco-azulado nocturno)
                    if (b > 75 && b > r * 1.65f && b > g * 1.20f && r < 85 && luma < 140)
                        bluePixels++;
                }

                if (bluePixels > region.Height * 0.30f)
                {
                    lastBlueCol = x;
                    blueColCount++;
                }
            }

            if (blueColCount >= 3 && lastBlueCol >= 0)
                return Mathf.Min(lastBlueCol + 2, Mathf.RoundToInt(region.Width * 0.24f));
            return 0;
        }

        private List<(IntRect box, int area)> FindConnectedComponents(bool[] mask, int w, int h, int minArea)
        {
            int count = w * h;
            bool[] visited = (_visitedBuffer != null && _visitedBuffer.Length >= count)
                ? _visitedBuffer
                : new bool[count];
            Array.Clear(visited, 0, count);
            var result = new List<(IntRect, int)>();

            for (int y = 0; y < h; y++)
            {
                int row = y * w;
                for (int x = 0; x < w; x++)
                {
                    int startIdx = row + x;
                    if (!mask[startIdx] || visited[startIdx])
                        continue;

                    _bfsQueue.Clear();
                    _bfsQueue.Enqueue(startIdx);
                    visited[startIdx] = true;

                    int minX = x, maxX = x, minY = y, maxY = y;
                    int area = 0;

                    while (_bfsQueue.Count > 0)
                    {
                        int cur = _bfsQueue.Dequeue();
                        int cy = cur / w;
                        int cx = cur - cy * w;
                        area++;

                        if (cx < minX) minX = cx;
                        if (cx > maxX) maxX = cx;
                        if (cy < minY) minY = cy;
                        if (cy > maxY) maxY = cy;

                        for (int dy = -1; dy <= 1; dy++)
                        {
                            int ny = cy + dy;
                            if (ny < 0 || ny >= h) continue;
                            int nRow = ny * w;
                            for (int dx = -1; dx <= 1; dx++)
                            {
                                if (dx == 0 && dy == 0) continue;
                                int nx = cx + dx;
                                if (nx < 0 || nx >= w) continue;
                                int nIdx = nRow + nx;
                                if (mask[nIdx] && !visited[nIdx])
                                {
                                    visited[nIdx] = true;
                                    _bfsQueue.Enqueue(nIdx);
                                }
                            }
                        }
                    }

                    if (area >= minArea)
                    {
                        result.Add((new IntRect(minX, minY, maxX - minX + 1, maxY - minY + 1), area));
                    }
                }
            }

            return result;
        }

        private static IntRect ExpandRect(IntRect r, int padX, int padY, int maxW, int maxH)
        {
            int x1 = Mathf.Max(0, r.X - padX);
            int y1 = Mathf.Max(0, r.Y - padY);
            int x2 = Mathf.Min(maxW, r.Right + padX);
            int y2 = Mathf.Min(maxH, r.Bottom + padY);
            return new IntRect(x1, y1, Mathf.Max(1, x2 - x1), Mathf.Max(1, y2 - y1));
        }

        private static float Median(List<IntRect> items, Func<IntRect, float> selector)
        {
            float[] values = new float[items.Count];
            for (int i = 0; i < items.Count; i++)
                values[i] = selector(items[i]);
            Array.Sort(values);
            int mid = values.Length / 2;
            return values.Length % 2 == 1 ? values[mid] : 0.5f * (values[mid - 1] + values[mid]);
        }

        private static void ComputeOverlap(Rect a, Rect b, out float iou, out float containment)
        {
            float x1 = Mathf.Max(a.xMin, b.xMin);
            float y1 = Mathf.Max(a.yMin, b.yMin);
            float x2 = Mathf.Min(a.xMax, b.xMax);
            float y2 = Mathf.Min(a.yMax, b.yMax);
            float inter = Mathf.Max(0f, x2 - x1) * Mathf.Max(0f, y2 - y1);
            if (inter <= 0f)
            {
                iou = 0f;
                containment = 0f;
                return;
            }
            float areaA = Mathf.Max(1e-6f, a.width * a.height);
            float areaB = Mathf.Max(1e-6f, b.width * b.height);
            iou = inter / (areaA + areaB - inter);
            containment = inter / Mathf.Min(areaA, areaB);
        }
    }
}
