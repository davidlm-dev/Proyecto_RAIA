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

        private readonly float _trackResetSeconds;
        private readonly int _minVotesToLock;
        private readonly float _switchHysteresis;

        private string _currentWinner = string.Empty;
        private Rect _smoothedRect;
        private bool _hasTrack;
        private float _lastDetectionTime;
        private int _totalReadingsInTrack;
        private int _consecutiveDifferentPlateCount;

        public int CurrentWinnerVotes =>
            !string.IsNullOrEmpty(_currentWinner) && _accumulators.TryGetValue(_currentWinner, out var acc)
                ? acc.Count
                : 0;

        public int TotalReadingsInTrack => _totalReadingsInTrack;

        public PlateTemporalStabilizer(
            float trackResetSeconds = 2.0f,
            int minVotesToLock = 1,
            float switchHysteresis = 1.15f)
        {
            _trackResetSeconds = trackResetSeconds;
            _minVotesToLock = Mathf.Max(1, minVotesToLock);
            _switchHysteresis = Mathf.Max(1.0f, switchHysteresis);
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

                // Si recibimos 2 lecturas seguidas muy distintas al ganador actual (>= 3 caracteres distintos),
                // es otra matrícula en el mismo sitio (ej. cambio rápido de foto/coche) -> reinicio inmediato.
                if (_hasTrack && !string.IsNullOrEmpty(_currentWinner))
                {
                    int diffs = HammingDistance(_currentWinner, latest.Text);
                    if (diffs >= 3)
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

            var winnerAcc = _accumulators[_currentWinner];
            if (winnerAcc.Count < _minVotesToLock)
            {
                stableText = string.Empty;
                stableConfidence = 0f;
                stableRect = default;
                return false;
            }

            stableText = _currentWinner;
            // Confianza combinada: media ponderada hacia el mejor acierto observado
            float avgConf = winnerAcc.ConfidenceSum / winnerAcc.Count;
            stableConfidence = Mathf.Clamp01(0.65f * avgConf + 0.35f * winnerAcc.MaxConfidence);
            stableRect = _smoothedRect;
            return true;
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

        public void Reset()
        {
            _accumulators.Clear();
            _currentWinner = string.Empty;
            _hasTrack = false;
            _totalReadingsInTrack = 0;
            _consecutiveDifferentPlateCount = 0;
        }
    }
}
