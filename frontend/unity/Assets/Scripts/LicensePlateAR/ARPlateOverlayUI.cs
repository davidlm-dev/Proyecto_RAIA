using System;
using System.Collections.Generic;
using System.Globalization;
using TMPro;
using UnityEngine;
using UnityEngine.UI;

namespace ProyectoRAIA.LicensePlateAR
{
    /// <summary>
    /// Controla el cartel AR World-Space con el mismo diseño premium que el HUD:
    /// cristal ahumado translúcido, matrícula española realista (12 estrellas EU + 'E'),
    /// barra degradada con brillo, anillo radial con puntas redondeadas e historial.
    /// </summary>
    public class ARPlateOverlayUI : MonoBehaviour
    {
        [Header("Tipografía")]
        [SerializeField] private TMP_FontAsset uiFont;

        [Header("Comportamiento AR")]
        [SerializeField] private Vector3 worldOffset = new Vector3(0f, 0.14f, 0f);
        [SerializeField] private float positionSmoothSpeed = 10f;

        private struct HistoryEntry
        {
            public int PreviousCount;
            public string LastTime;
        }

        private static readonly Color MintAccent = new Color(0.10f, 0.90f, 0.61f, 1f);
        private static readonly Color AmberAccent = new Color(0.98f, 0.76f, 0.22f, 1f);
        private static readonly Color LabelMuted = new Color(1f, 1f, 1f, 0.56f);

        private Transform _cameraTransform;
        private Vector3 _targetPosition;
        private bool _hasTarget;
        private bool _uiBuilt;

        private TextMeshProUGUI _plateValueText;
        private TextMeshProUGUI _confidenceStatusText;
        private Image _confidenceFillBar;
        private Image _confidenceGlowBar;
        private TextMeshProUGUI _imagesCheckedText;
        private Image _radialRingFill;
        private Image _radialRingGlow;
        private Image _ringStartCap;
        private Image _ringEndCap;
        private TextMeshProUGUI _historyText;

        private float _targetConfFill;
        private float _displayedConfFill;
        private float _targetRingFill;
        private float _displayedRingFill;

        private readonly Dictionary<string, HistoryEntry> _history = new Dictionary<string, HistoryEntry>();
        private string _activePlateKey = string.Empty;

        private void Awake()
        {
            if (Camera.main != null)
                _cameraTransform = Camera.main.transform;
            EnsureCardBuilt();
        }

        public void ShowPlate(
            string plateText,
            float confidence,
            Vector3 worldAnchorPosition,
            int winnerVotes = 1,
            int totalReadings = 1)
        {
            EnsureCardBuilt();

            if (!gameObject.activeSelf)
                gameObject.SetActive(true);

            string cleanKey = plateText.Replace(" ", string.Empty);
            if (_activePlateKey != cleanKey)
            {
                CommitActiveToHistory();
                _activePlateKey = cleanKey;
                _displayedConfFill = 0f;
                _displayedRingFill = 0f;
            }

            if (_plateValueText != null)
            {
                _plateValueText.text = plateText;
                _plateValueText.color = new Color(0.06f, 0.07f, 0.09f, 1f);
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
                _imagesCheckedText.text = $"{winnerVotes} de {Mathf.Max(1, totalReadings)}";
            _targetRingFill = totalReadings > 0 ? Mathf.Clamp01(winnerVotes / (float)totalReadings) : 1f;

            if (_historyText != null)
            {
                if (_history.TryGetValue(cleanKey, out var entry))
                {
                    string plural = entry.PreviousCount == 1 ? "lectura previa" : "lecturas previas";
                    _historyText.text = $"{entry.PreviousCount} {plural} · {entry.LastTime}";
                }
                else
                {
                    _historyText.text = $"Primera lectura · {DateTime.Now:HH:mm}";
                }
            }

            _targetPosition = worldAnchorPosition + worldOffset;
            if (!_hasTarget)
            {
                transform.position = _targetPosition;
                _hasTarget = true;
            }
        }

        public void Hide()
        {
            CommitActiveToHistory();
            _hasTarget = false;
            if (gameObject.activeSelf)
                gameObject.SetActive(false);
        }

        private void CommitActiveToHistory()
        {
            if (string.IsNullOrEmpty(_activePlateKey))
                return;

            string nowStr = DateTime.Now.ToString("HH:mm");
            if (_history.TryGetValue(_activePlateKey, out var entry))
            {
                entry.PreviousCount++;
                entry.LastTime = nowStr;
                _history[_activePlateKey] = entry;
            }
            else
            {
                _history[_activePlateKey] = new HistoryEntry { PreviousCount = 1, LastTime = nowStr };
            }
            _activePlateKey = string.Empty;
        }

        private void LateUpdate()
        {
            float k = 1f - Mathf.Exp(-3.2f * Time.deltaTime);

            if (_confidenceFillBar != null)
            {
                _displayedConfFill = Mathf.Lerp(_displayedConfFill, _targetConfFill, k);
                bool showFill = _displayedConfFill > 0.02f;
                if (_confidenceFillBar.enabled != showFill) _confidenceFillBar.enabled = showFill;
                if (_confidenceGlowBar != null && _confidenceGlowBar.enabled != showFill) _confidenceGlowBar.enabled = showFill;
                if (showFill)
                {
                    float c = Mathf.Clamp01(_displayedConfFill);
                    var rt = _confidenceFillBar.rectTransform;
                    rt.anchorMin = Vector2.zero;
                    rt.anchorMax = new Vector2(c, 1f);
                    rt.offsetMin = Vector2.zero;
                    rt.offsetMax = Vector2.zero;
                    if (_confidenceGlowBar != null)
                    {
                        var grt = _confidenceGlowBar.rectTransform;
                        grt.anchorMin = Vector2.zero;
                        grt.anchorMax = new Vector2(c, 1f);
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
                if (_radialRingGlow != null) _radialRingGlow.fillAmount = _displayedRingFill;

                bool showCaps = _displayedRingFill > 0.01f && _displayedRingFill < 0.995f;
                if (_ringStartCap != null) _ringStartCap.enabled = showCaps;
                if (_ringEndCap != null)
                {
                    _ringEndCap.enabled = showCaps;
                    if (showCaps)
                    {
                        const float orbitR = 15.75f;
                        float rad = _displayedRingFill * Mathf.PI * 2f;
                        _ringEndCap.rectTransform.anchoredPosition = new Vector2(
                            Mathf.Sin(rad) * orbitR,
                            Mathf.Cos(rad) * orbitR
                        );
                    }
                }
            }

            if (!_hasTarget)
                return;

            transform.position = Vector3.Lerp(transform.position, _targetPosition, Time.deltaTime * positionSmoothSpeed);

            if (_cameraTransform == null && Camera.main != null)
                _cameraTransform = Camera.main.transform;

            if (_cameraTransform != null)
            {
                Vector3 direction = transform.position - _cameraTransform.position;
                if (direction.sqrMagnitude > 1e-4f)
                    transform.rotation = Quaternion.LookRotation(direction);
            }
        }

        private void EnsureCardBuilt()
        {
            if (_uiBuilt)
                return;
            _uiBuilt = true;

            // Limpiamos hijos heredados del diseño antiguo si existieran
            for (int i = transform.childCount - 1; i >= 0; i--)
                Destroy(transform.GetChild(i).gameObject);

            var rootRt = GetComponent<RectTransform>();
            if (rootRt != null)
                rootRt.sizeDelta = new Vector2(280f, 304f);

            TMP_FontAsset font = uiFont != null ? uiFont : TMP_Settings.defaultFontAsset;

            Sprite cardSprite = CreateSmokedGlassCardSprite(256, 40f, 2f);
            Sprite plateSprite = CreateSpanishPlateSprite(512, 116);
            Sprite pillSprite = CreateSolidRoundedSprite(64, 30f);
            Sprite gradientPillSprite = CreateGradientPillSprite(256, 32);
            Sprite glowSprite = CreateSoftGlowSprite(128, 48);
            Sprite ringSprite = CreateRingSprite(128, 12f);
            Sprite ringGlowSprite = CreateRingGlowSprite(160, 12f, 13f);
            Sprite capCircleSprite = CreateCircleSprite(32);

            var cardGo = new GameObject("GlassCardBody");
            cardGo.transform.SetParent(transform, false);
            var cardImg = cardGo.AddComponent<Image>();
            cardImg.sprite = cardSprite;
            cardImg.type = Image.Type.Sliced;
            cardImg.pixelsPerUnitMultiplier = 2f;
            StretchFull(cardImg.rectTransform);

            // Matrícula española realista
            var plateGo = new GameObject("SpanishPlateGraphic");
            plateGo.transform.SetParent(cardGo.transform, false);
            var plateImg = plateGo.AddComponent<Image>();
            plateImg.sprite = plateSprite;
            var plateRt = plateImg.rectTransform;
            plateRt.anchorMin = new Vector2(0.5f, 1f);
            plateRt.anchorMax = new Vector2(0.5f, 1f);
            plateRt.pivot = new Vector2(0.5f, 1f);
            plateRt.sizeDelta = new Vector2(240f, 54f);
            plateRt.anchoredPosition = new Vector2(0f, -20f);

            CreateTmpLabel(plateGo.transform, font, "E", 13.5f, Color.white,
                new Vector2(2f, -31f), new Vector2(24f, 18f), FontStyles.Bold, TextAlignmentOptions.Center, 0f);

            _plateValueText = CreateTmpLabel(plateGo.transform, font, "---- ---", 35f, new Color(0.06f, 0.07f, 0.09f, 0.35f),
                new Vector2(28f, -2f), new Vector2(208f, 50f), FontStyles.Bold, TextAlignmentOptions.Center, 1.5f);
            var plateMat = new Material(_plateValueText.fontSharedMaterial);
            plateMat.SetFloat(ShaderUtilities.ID_FaceDilate, 0.24f);
            _plateValueText.fontMaterial = plateMat;

            CreateDivider(cardGo.transform, -90f);

            // Confianza + barra degradada con brillo
            CreateTmpLabel(cardGo.transform, font, "CONFIANZA", 10.5f, LabelMuted,
                new Vector2(20f, -104f), new Vector2(96f, 16f), FontStyles.Normal, TextAlignmentOptions.MidlineLeft, 2.5f);
            _confidenceStatusText = CreateTmpLabel(cardGo.transform, font, "—", 11.5f, MintAccent,
                new Vector2(116f, -104f), new Vector2(144f, 16f), FontStyles.Bold, TextAlignmentOptions.MidlineRight, 1f);

            var barTrackGo = new GameObject("ConfidenceTrack");
            barTrackGo.transform.SetParent(cardGo.transform, false);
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

            CreateDivider(cardGo.transform, -154f);

            // Imágenes cotejadas + anillo radial 360° con puntas redondeadas y brillo sutil
            CreateTmpLabel(cardGo.transform, font, "IMÁGENES COTEJADAS", 10.5f, LabelMuted,
                new Vector2(20f, -168f), new Vector2(180f, 16f), FontStyles.Normal, TextAlignmentOptions.MidlineLeft, 2f);
            _imagesCheckedText = CreateTmpLabel(cardGo.transform, font, "0 de 0", 18f, Color.white,
                new Vector2(20f, -187f), new Vector2(170f, 24f), FontStyles.Bold, TextAlignmentOptions.MidlineLeft, 0f);

            var ringTrackGo = new GameObject("RadialRingTrack");
            ringTrackGo.transform.SetParent(cardGo.transform, false);
            var ringTrackImg = ringTrackGo.AddComponent<Image>();
            ringTrackImg.sprite = ringSprite;
            ringTrackImg.color = new Color(1f, 1f, 1f, 0.15f);
            var ringRt = ringTrackImg.rectTransform;
            ringRt.anchorMin = new Vector2(1f, 1f);
            ringRt.anchorMax = new Vector2(1f, 1f);
            ringRt.pivot = new Vector2(1f, 1f);
            ringRt.anchoredPosition = new Vector2(-22f, -172f);
            ringRt.sizeDelta = new Vector2(36f, 36f);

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

            const float capDiameter = 3.45f;
            _ringStartCap = CreateRingCap(ringTrackGo.transform, "RingStartCap", capCircleSprite, capDiameter, new Vector2(0f, 15.75f));
            _ringEndCap = CreateRingCap(ringTrackGo.transform, "RingEndCap", capCircleSprite, capDiameter, new Vector2(0f, 15.75f));

            // Historial
            CreateTmpLabel(cardGo.transform, font, "HISTORIAL", 10.5f, LabelMuted,
                new Vector2(20f, -234f), new Vector2(180f, 16f), FontStyles.Normal, TextAlignmentOptions.MidlineLeft, 2.5f);
            _historyText = CreateTmpLabel(cardGo.transform, font, "Esperando matrícula...", 14.5f, new Color(1f, 1f, 1f, 0.88f),
                new Vector2(20f, -254f), new Vector2(240f, 22f), FontStyles.Normal, TextAlignmentOptions.MidlineLeft, 2.2f);
        }

        private static void StretchFull(RectTransform rt)
        {
            rt.anchorMin = Vector2.zero;
            rt.anchorMax = Vector2.one;
            rt.offsetMin = Vector2.zero;
            rt.offsetMax = Vector2.zero;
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

        private static TextMeshProUGUI CreateTmpLabel(
            Transform parent, TMP_FontAsset font, string text, float fontSize, Color color,
            Vector2 anchoredPos, Vector2 size, FontStyles style, TextAlignmentOptions alignment, float charSpacing)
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
                    if (shapeAlpha <= 0.001f) { pixels[y * size + x] = Color.clear; continue; }
                    float baseR = 0.14f + ny * 0.04f;
                    float baseG = 0.14f + ny * 0.04f;
                    float baseB = 0.15f + ny * 0.04f;
                    float baseA = 0.56f;
                    float rim = Mathf.Clamp01(1f - Mathf.Abs(dist + rimThickness * 0.5f) / (rimThickness * 0.65f));
                    pixels[y * size + x] = new Color(
                        Mathf.Lerp(baseR, 1f, rim * 0.42f),
                        Mathf.Lerp(baseG, 1f, rim * 0.42f),
                        Mathf.Lerp(baseB, 1f, rim * 0.42f),
                        Mathf.Clamp01(Mathf.Lerp(baseA, 0.36f + baseA * 0.6f, rim)) * shapeAlpha);
                }
            }
            tex.SetPixels(pixels);
            tex.Apply();
            int border = Mathf.CeilToInt(cornerRadius + 6f);
            return Sprite.Create(tex, new Rect(0, 0, size, size), new Vector2(0.5f, 0.5f), 100f, 0,
                SpriteMeshType.FullRect, new Vector4(border, border, border, border));
        }

        private static Sprite CreateSpanishPlateSprite(int width, int height)
        {
            var tex = new Texture2D(width, height, TextureFormat.RGBA32, false);
            tex.wrapMode = TextureWrapMode.Clamp;
            tex.filterMode = FilterMode.Bilinear;
            float radius = 16f, halfW = width * 0.5f, halfH = height * 0.5f;
            float innerW = halfW - radius - 1f, innerH = halfH - radius - 1f;
            int blueWidth = Mathf.RoundToInt(width * 0.115f);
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
                    if (alpha <= 0.001f) { pixels[y * width + x] = Color.clear; continue; }
                    Color col = (x < blueWidth) ? euBlue : plateWhite;
                    if (x < blueWidth && y > height * 0.42f)
                    {
                        for (int k = 0; k < 12; k++)
                        {
                            float dStar = Vector2.Distance(new Vector2(x + 0.5f, y + 0.5f), starPos[k]);
                            if (dStar < 2.2f) { col = Color.Lerp(col, starGold, Mathf.Clamp01(2.2f - dStar)); break; }
                        }
                    }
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

        private static Sprite CreateGradientPillSprite(int width, int height)
        {
            var tex = new Texture2D(width, height, TextureFormat.RGBA32, false);
            tex.wrapMode = TextureWrapMode.Clamp;
            tex.filterMode = FilterMode.Bilinear;
            float radius = height * 0.5f - 0.5f, halfW = width * 0.5f, halfH = height * 0.5f;
            float innerW = halfW - radius - 0.5f, innerH = halfH - radius - 0.5f;
            Color leftCol = new Color(0.05f, 0.78f, 0.68f, 1f);
            Color rightCol = new Color(0.26f, 0.98f, 0.68f, 1f);
            Color[] pixels = new Color[width * height];
            for (int y = 0; y < height; y++)
            {
                float ny = y / (float)(height - 1);
                float topH = Mathf.Pow(ny, 2.2f) * 0.18f;
                for (int x = 0; x < width; x++)
                {
                    float nx = x / (float)(width - 1);
                    float dx = Mathf.Abs(x + 0.5f - halfW) - innerW;
                    float dy = Mathf.Abs(y + 0.5f - halfH) - innerH;
                    float dist = Mathf.Sqrt(Mathf.Max(dx, 0f) * Mathf.Max(dx, 0f) + Mathf.Max(dy, 0f) * Mathf.Max(dy, 0f))
                               + Mathf.Min(Mathf.Max(dx, dy), 0f) - radius;
                    Color c = Color.Lerp(leftCol, rightCol, nx);
                    c.r = Mathf.Clamp01(c.r + topH); c.g = Mathf.Clamp01(c.g + topH); c.b = Mathf.Clamp01(c.b + topH);
                    c.a = Mathf.Clamp01(0.5f - dist);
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
            float halfW = width * 0.5f, halfH = height * 0.5f, coreW = halfW - height * 0.5f;
            Color[] pixels = new Color[width * height];
            for (int y = 0; y < height; y++)
            {
                for (int x = 0; x < width; x++)
                {
                    float dx = Mathf.Max(0f, Mathf.Abs(x + 0.5f - halfW) - coreW);
                    float dy = Mathf.Abs(y + 0.5f - halfH);
                    float d = Mathf.Sqrt(dx * dx + dy * dy) / halfH;
                    pixels[y * width + x] = new Color(1f, 1f, 1f, Mathf.Pow(Mathf.Clamp01(1f - d), 2.2f));
                }
            }
            tex.SetPixels(pixels);
            tex.Apply();
            int bx = height / 2;
            return Sprite.Create(tex, new Rect(0, 0, width, height), new Vector2(0.5f, 0.5f), 100f, 0,
                SpriteMeshType.FullRect, new Vector4(bx, 0, bx, 0));
        }

        private static Sprite CreateRingSprite(int size, float thickness)
        {
            var tex = new Texture2D(size, size, TextureFormat.RGBA32, false);
            tex.wrapMode = TextureWrapMode.Clamp;
            tex.filterMode = FilterMode.Bilinear;
            float half = size * 0.5f, outerR = half - 2f, innerR = outerR - thickness;
            Color[] pixels = new Color[size * size];
            for (int y = 0; y < size; y++)
            {
                for (int x = 0; x < size; x++)
                {
                    float d = Mathf.Sqrt((x + 0.5f - half) * (x + 0.5f - half) + (y + 0.5f - half) * (y + 0.5f - half));
                    pixels[y * size + x] = new Color(1f, 1f, 1f, Mathf.Clamp01(outerR - d + 0.5f) * Mathf.Clamp01(d - innerR + 0.5f));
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
            float half = size * 0.5f, midR = half - glowSpread - coreThickness * 0.5f;
            Color[] pixels = new Color[size * size];
            for (int y = 0; y < size; y++)
            {
                for (int x = 0; x < size; x++)
                {
                    float d = Mathf.Sqrt((x + 0.5f - half) * (x + 0.5f - half) + (y + 0.5f - half) * (y + 0.5f - half));
                    float distFromRing = Mathf.Max(0f, Mathf.Abs(d - midR) - coreThickness * 0.35f);
                    pixels[y * size + x] = new Color(1f, 1f, 1f, Mathf.Pow(Mathf.Clamp01(1f - distFromRing / glowSpread), 3.0f));
                }
            }
            tex.SetPixels(pixels);
            tex.Apply();
            return Sprite.Create(tex, new Rect(0, 0, size, size), new Vector2(0.5f, 0.5f), 100f);
        }

        private static Sprite CreateCircleSprite(int size)
        {
            var tex = new Texture2D(size, size, TextureFormat.RGBA32, false);
            float half = size * 0.5f, r = half - 1.5f;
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

        private static Sprite CreateSolidRoundedSprite(int size, float radius)
        {
            var tex = new Texture2D(size, size, TextureFormat.RGBA32, false);
            tex.wrapMode = TextureWrapMode.Clamp;
            tex.filterMode = FilterMode.Bilinear;
            float half = size * 0.5f, innerHalf = half - radius - 1f;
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
    }
}
