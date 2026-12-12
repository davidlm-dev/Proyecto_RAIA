using System;
using System.Collections;
using System.Collections.Generic;
using System.Text;
using UnityEngine;
using UnityEngine.Networking;

namespace ProyectoRAIA.LicensePlateAR
{
    public struct VehicleInfo
    {
        public string Brand;
        public string ColorName;
        public Color SwatchColor;
        public bool IsValid;
    }

    /// <summary>
    /// Cliente asíncrono ligero para consultar a Ollama local (qwen2.5vl:7b)
    /// únicamente la MARCA y el COLOR del coche recortado por YOLO, con caché por matrícula.
    /// </summary>
    public class OllamaVehicleIdentifier
    {
        [Serializable]
        private class OllamaApiResponse
        {
            public string response;
        }

        [Serializable]
        private class BrandColorPayload
        {
            public string marca;
            public string color;
        }

        private struct CachedVehicleEntry
        {
            public VehicleInfo Info;
            public float StoredAtTime;
        }

        private readonly Dictionary<string, CachedVehicleEntry> _cache = new Dictionary<string, CachedVehicleEntry>();
        private readonly HashSet<string> _inFlight = new HashSet<string>();
        private readonly float _cacheTtlSeconds;

        public OllamaVehicleIdentifier(float cacheTtlSeconds = 300f)
        {
            _cacheTtlSeconds = Mathf.Max(0f, cacheTtlSeconds);
        }

        public bool TryGetCached(string plateKey, out VehicleInfo info)
        {
            if (_cache.TryGetValue(plateKey, out var entry))
            {
                if (_cacheTtlSeconds <= 0f || (Time.time - entry.StoredAtTime) <= _cacheTtlSeconds)
                {
                    info = entry.Info;
                    return true;
                }
                _cache.Remove(plateKey);
            }
            info = default;
            return false;
        }

        public bool IsQueryInFlight(string plateKey)
        {
            return _inFlight.Contains(plateKey);
        }

        public void RequestIdentification(
            MonoBehaviour host,
            string plateKey,
            byte[] vehicleJpeg,
            string ollamaEndpoint,
            string modelName,
            Action<string, VehicleInfo> onCompleted)
        {
            if (host == null || string.IsNullOrEmpty(plateKey) || vehicleJpeg == null || vehicleJpeg.Length == 0)
                return;

            if (TryGetCached(plateKey, out var cached))
            {
                onCompleted?.Invoke(plateKey, cached);
                return;
            }

            if (_inFlight.Contains(plateKey))
                return;

            _inFlight.Add(plateKey);
            host.StartCoroutine(SendOllamaCoroutine(plateKey, vehicleJpeg, ollamaEndpoint, modelName, onCompleted));
        }

        private IEnumerator SendOllamaCoroutine(
            string plateKey,
            byte[] jpegBytes,
            string endpoint,
            string modelName,
            Action<string, VehicleInfo> onCompleted)
        {
            string b64 = Convert.ToBase64String(jpegBytes);
            string jsonBody =
                "{" +
                "\"model\":\"" + EscapeJson(modelName) + "\"," +
                "\"prompt\":\"Identifica SOLO la marca y el color principal del coche de esta imagen. Responde en español con 1 o 2 palabras por campo (ej. marca: CUPRA, color: Negro).\"," +
                "\"images\":[\"" + b64 + "\"]," +
                "\"format\":{\"type\":\"object\",\"properties\":{\"marca\":{\"type\":\"string\"},\"color\":{\"type\":\"string\"}},\"required\":[\"marca\",\"color\"]}," +
                "\"stream\":false" +
                "}";

            using var req = new UnityWebRequest(endpoint, "POST");
            byte[] bodyRaw = Encoding.UTF8.GetBytes(jsonBody);
            req.uploadHandler = new UploadHandlerRaw(bodyRaw);
            req.downloadHandler = new DownloadHandlerBuffer();
            req.SetRequestHeader("Content-Type", "application/json");
            req.timeout = 25;

            yield return req.SendWebRequest();
            _inFlight.Remove(plateKey);

            if (req.result != UnityWebRequest.Result.Success)
            {
                Debug.LogWarning($"[OllamaVehicleIdentifier] No se pudo consultar Ollama ({req.error})");
                onCompleted?.Invoke(plateKey, new VehicleInfo { IsValid = false });
                yield break;
            }

            try
            {
                var wrapper = JsonUtility.FromJson<OllamaApiResponse>(req.downloadHandler.text);
                if (wrapper != null && !string.IsNullOrEmpty(wrapper.response))
                {
                    var parsed = JsonUtility.FromJson<BrandColorPayload>(wrapper.response);
                    if (parsed != null && !string.IsNullOrEmpty(parsed.marca))
                    {
                        string brand = parsed.marca.Trim();
                        string colorName = string.IsNullOrEmpty(parsed.color) ? "—" : parsed.color.Trim();
                        var info = new VehicleInfo
                        {
                            Brand = brand,
                            ColorName = colorName,
                            SwatchColor = MapSpanishColorName(colorName),
                            IsValid = true
                        };
                        _cache[plateKey] = new CachedVehicleEntry
                        {
                            Info = info,
                            StoredAtTime = Time.time
                        };
                        onCompleted?.Invoke(plateKey, info);
                        yield break;
                    }
                }
            }
            catch (Exception ex)
            {
                Debug.LogWarning($"[OllamaVehicleIdentifier] Error parseando respuesta Ollama: {ex.Message}");
            }

            onCompleted?.Invoke(plateKey, new VehicleInfo { IsValid = false });
        }

        private static string EscapeJson(string s)
        {
            return string.IsNullOrEmpty(s) ? string.Empty : s.Replace("\\", "\\\\").Replace("\"", "\\\"");
        }

        private static Color MapSpanishColorName(string colorName)
        {
            if (string.IsNullOrEmpty(colorName))
                return new Color(0.75f, 0.78f, 0.82f, 1f);

            string lower = colorName.ToLowerInvariant();
            if (lower.Contains("negro") || lower.Contains("black")) return new Color(0.14f, 0.15f, 0.17f, 1f);
            if (lower.Contains("blanco") || lower.Contains("white")) return new Color(0.95f, 0.96f, 0.98f, 1f);
            if (lower.Contains("plata") || lower.Contains("silver")) return new Color(0.78f, 0.80f, 0.84f, 1f);
            if (lower.Contains("gris") || lower.Contains("grey") || lower.Contains("gray")) return new Color(0.52f, 0.55f, 0.59f, 1f);
            if (lower.Contains("azul") || lower.Contains("blue") || lower.Contains("turquesa")) return new Color(0.18f, 0.54f, 0.96f, 1f);
            if (lower.Contains("rojo") || lower.Contains("red") || lower.Contains("granate")) return new Color(0.90f, 0.22f, 0.24f, 1f);
            if (lower.Contains("verde") || lower.Contains("green")) return new Color(0.18f, 0.64f, 0.42f, 1f);
            if (lower.Contains("amarillo") || lower.Contains("yellow")) return new Color(0.98f, 0.82f, 0.18f, 1f);
            if (lower.Contains("naranja") || lower.Contains("orange")) return new Color(0.96f, 0.52f, 0.16f, 1f);
            if (lower.Contains("marr") || lower.Contains("brown") || lower.Contains("beige")) return new Color(0.58f, 0.42f, 0.28f, 1f);
            return new Color(0.75f, 0.78f, 0.82f, 1f);
        }
    }
}
