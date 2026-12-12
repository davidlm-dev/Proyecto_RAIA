using System;
using System.Collections;
using System.Collections.Generic;
using System.Text;
using UnityEngine;
using UnityEngine.Networking;

namespace ProyectoRAIA.LicensePlateAR
{
    public struct VehicleDbRecord
    {
        public bool IsReachable;
        public bool Found;
        public string Matricula;
        public string Marca;
        public string Modelo;
        public string ItvEstado;
        public string ItvNivel;
        public string SeguroEstado;
        public string SeguroNivel;
        public bool BusquedaCaptura;
        public string MotivoAlerta;
        public string NivelAlerta;
    }

    /// <summary>
    /// Cliente HTTP asíncrono ligero para consultar la base de datos SQLite
    /// del proyecto (backend/api_server.py) sin bloquear el hilo principal de Unity.
    /// Incluye caché con TTL para no saturar el servidor en cada frame.
    /// </summary>
    public sealed class VehicleDatabaseClient
    {
        [Serializable]
        private class DetectionPayload
        {
            public string matricula;
            public float confianza;
            public string detector;
            public string origen;
            public string marca_detectada;
            public string color_detectado;
        }

        [Serializable]
        private class VehicleApiResponse
        {
            public bool found;
            public string matricula;
            public string marca;
            public string modelo;
            public string color;
            public string itv_caducidad;
            public string itv_estado;
            public string itv_nivel;
            public string seguro_caducidad;
            public string seguro_estado;
            public string seguro_nivel;
            public bool busqueda_captura;
            public string motivo_alerta;
            public string nivel_alerta;
        }

        private struct CachedEntry
        {
            public VehicleDbRecord Record;
            public float ExpiresAtRealtime;
        }

        private readonly Dictionary<string, CachedEntry> _cache = new Dictionary<string, CachedEntry>();
        private readonly HashSet<string> _inFlight = new HashSet<string>();
        private readonly float _cacheTtlSeconds;

        public VehicleDatabaseClient(float cacheTtlSeconds = 60f)
        {
            _cacheTtlSeconds = Mathf.Max(5f, cacheTtlSeconds);
        }

        public bool TryGetCached(string plateKey, out VehicleDbRecord record)
        {
            if (_cache.TryGetValue(plateKey, out var entry))
            {
                if (Time.realtimeSinceStartup < entry.ExpiresAtRealtime)
                {
                    record = entry.Record;
                    return true;
                }
                _cache.Remove(plateKey);
            }
            record = default;
            return false;
        }

        public bool IsQueryInFlight(string plateKey) => _inFlight.Contains(plateKey);

        public void RequestVehicleStatus(
            MonoBehaviour host,
            string plateKey,
            float confidence,
            string detectorSource,
            string apiBaseUrl,
            Action<string, VehicleDbRecord> onCompleted)
        {
            if (host == null || string.IsNullOrEmpty(plateKey) || _inFlight.Contains(plateKey))
                return;

            _inFlight.Add(plateKey);
            host.StartCoroutine(QueryCoroutine(plateKey, confidence, detectorSource, apiBaseUrl, onCompleted));
        }

        private IEnumerator QueryCoroutine(
            string plateKey,
            float confidence,
            string detectorSource,
            string apiBaseUrl,
            Action<string, VehicleDbRecord> onCompleted)
        {
            string baseUrl = (apiBaseUrl ?? "http://127.0.0.1:8000").TrimEnd('/');
            string url = baseUrl + "/api/detecciones";

            var payload = new DetectionPayload
            {
                matricula = plateKey,
                confianza = confidence,
                detector = string.IsNullOrEmpty(detectorSource) ? "yolo" : detectorSource,
                origen = "Unity AR",
                marca_detectada = "",
                color_detectado = ""
            };

            string json = JsonUtility.ToJson(payload);
            byte[] bodyRaw = Encoding.UTF8.GetBytes(json);

            VehicleDbRecord result = new VehicleDbRecord
            {
                IsReachable = false,
                Found = false,
                Matricula = plateKey,
                ItvEstado = "Sin conexión",
                ItvNivel = "DESCONOCIDO",
                SeguroEstado = "Sin conexión",
                SeguroNivel = "DESCONOCIDO",
                BusquedaCaptura = false,
                MotivoAlerta = "",
                NivelAlerta = "DESCONOCIDO"
            };

            using (var req = new UnityWebRequest(url, UnityWebRequest.kHttpVerbPOST))
            {
                req.uploadHandler = new UploadHandlerRaw(bodyRaw);
                req.downloadHandler = new DownloadHandlerBuffer();
                req.SetRequestHeader("Content-Type", "application/json");
                req.timeout = 4;

                yield return req.SendWebRequest();

                if (req.result == UnityWebRequest.Result.Success && !string.IsNullOrEmpty(req.downloadHandler.text))
                {
                    try
                    {
                        var resp = JsonUtility.FromJson<VehicleApiResponse>(req.downloadHandler.text);
                        if (resp != null)
                        {
                            result = new VehicleDbRecord
                            {
                                IsReachable = true,
                                Found = resp.found,
                                Matricula = resp.matricula ?? plateKey,
                                Marca = resp.marca ?? "",
                                Modelo = resp.modelo ?? "",
                                ItvEstado = string.IsNullOrEmpty(resp.itv_estado) ? "Sin datos" : resp.itv_estado,
                                ItvNivel = string.IsNullOrEmpty(resp.itv_nivel) ? "DESCONOCIDO" : resp.itv_nivel,
                                SeguroEstado = string.IsNullOrEmpty(resp.seguro_estado) ? "Sin datos" : resp.seguro_estado,
                                SeguroNivel = string.IsNullOrEmpty(resp.seguro_nivel) ? "DESCONOCIDO" : resp.seguro_nivel,
                                BusquedaCaptura = resp.busqueda_captura,
                                MotivoAlerta = resp.motivo_alerta ?? "",
                                NivelAlerta = string.IsNullOrEmpty(resp.nivel_alerta) ? "DESCONOCIDO" : resp.nivel_alerta
                            };
                        }
                    }
                    catch (Exception ex)
                    {
                        Debug.LogWarning($"[VehicleDatabaseClient] Error parseando respuesta JSON: {ex.Message}");
                    }
                }
            }

            _inFlight.Remove(plateKey);

            // Si hubo respuesta válida cacheamos el TTL completo; si falló conexión reintentamos tras 8s
            float ttl = result.IsReachable ? _cacheTtlSeconds : 8f;
            _cache[plateKey] = new CachedEntry
            {
                Record = result,
                ExpiresAtRealtime = Time.realtimeSinceStartup + ttl
            };

            onCompleted?.Invoke(plateKey, result);
        }
    }
}
