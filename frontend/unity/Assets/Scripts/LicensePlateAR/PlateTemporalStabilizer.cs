using System.Collections.Generic;
using UnityEngine;

namespace ProyectoRAIA.LicensePlateAR
{
    /// <summary>
    /// Acumulador de evidencia por matrícula (Track-Level Consensus).
    /// Mientras se sigue la misma matrícula, acumula todas las lecturas válidas
    /// ponderadas por frecuencia y confianza² (confianza alta pesa mucho más).
    /// Aplica histéresis para que una lectura borrosa puntual nunca sobrescriba
    /// al ganador consolidado, y reinicia automáticamente al perder la matrícula
    /// o cambiar de vehículo.
    /// </summary>
    public class PlateTemporalStabilizer
    {
        private class PlateAccumulator
        {
            public int Count;
            public float WeightedScore;
            public float ConfidenceSum;
            public float MaxConfidence;
        }

        private readonly Dictionary<string, PlateAccumulator> _accumulators =
            new Dictionary<string, PlateAccumulator>();

        // Consenso carácter a carácter para matrículas españolas de 7 caracteres
        private readonly Dictionary<char, float>[] _charPositionScores = new Dictionary<char, float>[7];
        private readonly Dictionary<char, float>[] _charPositionConfSum = new Dictionary<char, float>[7];
        private readonly Dictionary<char, int>[] _charPositionCounts = new Dictionary<char, int>[7];

        private readonly float _trackResetSeconds;
        private readonly int _minVotesToLock;
        private readonly float _switchHysteresis;

        private string _currentWinner = string.Empty;
        private Rect _smoothedRect;
        private bool _hasTrack;
        private float _lastDetectionTime;
        private int _totalReadingsInTrack;
        private int _consecutiveDifferentPlateCount;

        public int CurrentWinnerVotes
        {
            get
            {
                if (string.IsNullOrEmpty(_currentWinner))
                    return 0;
                if (_accumulators.TryGetValue(_currentWinner, out var acc))
                    return acc.Count;
                return _totalReadingsInTrack;
            }
        }

        public int TotalReadingsInTrack => _totalReadingsInTrack;

        public PlateTemporalStabilizer(
            float trackResetSeconds = 2.0f,
            int minVotesToLock = 1,
            float switchHysteresis = 1.15f)
        {
            _trackResetSeconds = trackResetSeconds;
            _minVotesToLock = Mathf.Max(1, minVotesToLock);
            _switchHysteresis = Mathf.Max(1.0f, switchHysteresis);
            for (int i = 0; i < 7; i++)
            {
                _charPositionScores[i] = new Dictionary<char, float>();
                _charPositionConfSum[i] = new Dictionary<char, float>();
                _charPositionCounts[i] = new Dictionary<char, int>();
            }
        }

        public bool Update(
            PlateRecognitionResult latest,
            float currentTime,
            out string stableText,
            out float stableConfidence,
            out Rect stableRect)
        {
            // 1. Si llevamos demasiado tiempo sin ver matrícula, cerramos el seguimiento actual
            if (_hasTrack && latest == null && (currentTime - _lastDetectionTime) > _trackResetSeconds)
            {
                Reset();
            }

            // 2. Si llega una nueva lectura válida, comprobamos si pertenece a otro vehículo
            if (latest != null && !string.IsNullOrEmpty(latest.Text))
            {
                if (_hasTrack && IsLikelyDifferentVehicle(latest))
                {
                    Reset();
                }

                // Si recibimos 2 lecturas seguidas en la misma zona con >= 4 caracteres distintos,
                // es un cambio rápido de foto/coche en el mismo sitio -> reinicio inmediato.
                if (_hasTrack && !string.IsNullOrEmpty(_currentWinner))
                {
                    int diffs = HammingDistance(_currentWinner, latest.Text);
                    if (diffs >= 4)
                    {
                        _consecutiveDifferentPlateCount++;
                        if (_consecutiveDifferentPlateCount >= 2)
                        {
                            Reset();
                        }
                    }
                    else
                    {
                        _consecutiveDifferentPlateCount = 0;
                    }
                }

                _lastDetectionTime = currentTime;
                _totalReadingsInTrack++;

                if (!_accumulators.TryGetValue(latest.Text, out var acc))
                {
                    acc = new PlateAccumulator();
                    _accumulators[latest.Text] = acc;
                }

                // Ponderación: confianza² premia lecturas nítidas y la suma premia repetición
                float weight = latest.Confidence * latest.Confidence;
                acc.Count++;
                acc.WeightedScore += weight;
                acc.ConfidenceSum += latest.Confidence;
                if (latest.Confidence > acc.MaxConfidence)
                    acc.MaxConfidence = latest.Confidence;

                // Acumulación carácter a carácter (reconstruye la matrícula real aunque algún frame falle 1 letra)
                if (latest.Text.Length == 7)
                {
                    bool hasPerCharConf = latest.Characters != null && latest.Characters.Count == 7;
                    for (int pos = 0; pos < 7; pos++)
                    {
                        char ch = latest.Text[pos];
                        float cConf = hasPerCharConf ? latest.Characters[pos].Confidence : latest.Confidence;
                        float cWeight = cConf * cConf;

                        var scores = _charPositionScores[pos];
                        var confSums = _charPositionConfSum[pos];
                        var counts = _charPositionCounts[pos];
                        scores[ch] = (scores.TryGetValue(ch, out float prevS) ? prevS : 0f) + cWeight;
                        confSums[ch] = (confSums.TryGetValue(ch, out float prevC) ? prevC : 0f) + cConf;
                        counts[ch] = (counts.TryGetValue(ch, out int prevN) ? prevN : 0) + 1;
                    }
                }

                if (!_hasTrack)
                {
                    _smoothedRect = latest.ViewportRect;
                    _hasTrack = true;
                }
                else
                {
                    const float lerpFactor = 0.45f;
                    _smoothedRect = new Rect(
                        Mathf.Lerp(_smoothedRect.x, latest.ViewportRect.x, lerpFactor),
                        Mathf.Lerp(_smoothedRect.y, latest.ViewportRect.y, lerpFactor),
                        Mathf.Lerp(_smoothedRect.width, latest.ViewportRect.width, lerpFactor),
                        Mathf.Lerp(_smoothedRect.height, latest.ViewportRect.height, lerpFactor)
                    );
                }

                UpdateWinner();
            }

            if (!_hasTrack || string.IsNullOrEmpty(_currentWinner))
            {
                stableText = string.Empty;
                stableConfidence = 0f;
                stableRect = default;
                return false;
            }

            // Intentamos construir consenso carácter a carácter cuando ya hay >= minVotes lecturas
            if (_totalReadingsInTrack >= _minVotesToLock && TryBuildCharConsensus(out string consensusPlate, out float consensusConf))
            {
                stableText = consensusPlate;
                if (_accumulators.TryGetValue(consensusPlate, out var exactAcc))
                {
                    float avgConf = exactAcc.ConfidenceSum / exactAcc.Count;
                    stableConfidence = Mathf.Clamp01(0.65f * avgConf + 0.35f * exactAcc.MaxConfidence);
                }
                else
                {
                    stableConfidence = consensusConf;
                }
                stableRect = _smoothedRect;
                return true;
            }

            var winnerAcc = _accumulators[_currentWinner];
            if (winnerAcc.Count < _minVotesToLock)
            {
                stableText = string.Empty;
                stableConfidence = 0f;
                stableRect = default;
                return false;
            }

            stableText = _currentWinner;
            float fallbackAvg = winnerAcc.ConfidenceSum / winnerAcc.Count;
            stableConfidence = Mathf.Clamp01(0.65f * fallbackAvg + 0.35f * winnerAcc.MaxConfidence);
            stableRect = _smoothedRect;
            return true;
        }

        private bool TryBuildCharConsensus(out string plate, out float confidence)
        {
            char[] built = new char[7];
            float confSum = 0f;

            for (int pos = 0; pos < 7; pos++)
            {
                var scores = _charPositionScores[pos];
                if (scores.Count == 0)
                {
                    plate = string.Empty;
                    confidence = 0f;
                    return false;
                }

                char bestCh = '\0';
                float bestScore = -1f;
                foreach (var kvp in scores)
                {
                    if (kvp.Value > bestScore)
                    {
                        bestScore = kvp.Value;
                        bestCh = kvp.Key;
                    }
                }
                built[pos] = bestCh;
                int count = _charPositionCounts[pos][bestCh];
                confSum += _charPositionConfSum[pos][bestCh] / Mathf.Max(1, count);
            }

            plate = new string(built);
            confidence = Mathf.Clamp01(confSum / 7f);
            return HogSvmClassifier.IsValidSpanishPlate(plate);
        }

        private void UpdateWinner()
        {
            string bestCandidate = _currentWinner;
            float bestScore = -1f;

            foreach (var kvp in _accumulators)
            {
                if (kvp.Value.WeightedScore > bestScore)
                {
                    bestScore = kvp.Value.WeightedScore;
                    bestCandidate = kvp.Key;
                }
            }

            if (string.IsNullOrEmpty(_currentWinner))
            {
                _currentWinner = bestCandidate;
                return;
            }

            if (bestCandidate == _currentWinner)
                return;

            // Histéresis: solo cambiamos la matrícula mostrada si el nuevo candidato
            // supera claramente en puntuación acumulada al ganador actual.
            float currentScore = _accumulators[_currentWinner].WeightedScore;
            if (bestScore >= currentScore * _switchHysteresis)
            {
                _currentWinner = bestCandidate;
            }
        }

        private bool IsLikelyDifferentVehicle(PlateRecognitionResult latest)
        {
            if (string.IsNullOrEmpty(_currentWinner))
                return false;

            float centerDist = Vector2.Distance(_smoothedRect.center, latest.ViewportRect.center);
            int charDiffs = HammingDistance(_currentWinner, latest.Text);

            // Si saltó a otra zona de la pantalla y además los caracteres son muy distintos,
            // se trata de otro coche -> reiniciamos el acumulador.
            return centerDist > 0.35f && charDiffs >= 4;
        }

        private static int HammingDistance(string a, string b)
        {
            if (a.Length != b.Length)
                return Mathf.Max(a.Length, b.Length);

            int diffs = 0;
            for (int i = 0; i < a.Length; i++)
            {
                if (a[i] != b[i]) diffs++;
            }
            return diffs;
        }

        /// <summary>
        /// Mantiene vivo el seguimiento actual cuando YOLO confirma que la matrícula
        /// sigue visible aunque el frame puntual estuviera borroso para el OCR.
        /// </summary>
        public void KeepAlive(float currentTime)
        {
            if (_hasTrack)
                _lastDetectionTime = currentTime;
        }

        public void Reset()
        {
            _accumulators.Clear();
            for (int i = 0; i < 7; i++)
            {
                _charPositionScores[i].Clear();
                _charPositionConfSum[i].Clear();
                _charPositionCounts[i].Clear();
            }
            _currentWinner = string.Empty;
            _hasTrack = false;
            _totalReadingsInTrack = 0;
            _consecutiveDifferentPlateCount = 0;
        }
    }
}
