using UnityEngine;
using UnityEngine.UI;

namespace ProyectoRAIA.LicensePlateAR
{
    /// <summary>
    /// Controla la etiqueta flotante AR (World-Space Canvas) que se coloca
    /// sobre la matrícula reconocida y siempre mira hacia la cámara AR.
    /// </summary>
    public class ARPlateOverlayUI : MonoBehaviour
    {
        [Header("Referencias UI (World Space Canvas)")]
        [SerializeField] private Text plateTextLabel;
        [SerializeField] private Text confidenceLabel;
        [SerializeField] private Image confidenceFillBar;

        [Header("Comportamiento AR")]
        [SerializeField] private Vector3 worldOffset = new Vector3(0f, 0.14f, 0f);
        [SerializeField] private float positionSmoothSpeed = 10f;

        private Transform _cameraTransform;
        private Vector3 _targetPosition;
        private bool _hasTarget;

        private void Awake()
        {
            if (Camera.main != null)
                _cameraTransform = Camera.main.transform;
        }

        public void ShowPlate(string plateText, float confidence, Vector3 worldAnchorPosition)
        {
            if (!gameObject.activeSelf)
                gameObject.SetActive(true);

            if (plateTextLabel != null)
                plateTextLabel.text = plateText;

            if (confidenceLabel != null)
                confidenceLabel.text = $"Confianza: {Mathf.RoundToInt(confidence * 100f)}%";

            if (confidenceFillBar != null)
                confidenceFillBar.fillAmount = Mathf.Clamp01(confidence);

            _targetPosition = worldAnchorPosition + worldOffset;
            if (!_hasTarget)
            {
                transform.position = _targetPosition;
                _hasTarget = true;
            }
        }

        public void Hide()
        {
            _hasTarget = false;
            if (gameObject.activeSelf)
                gameObject.SetActive(false);
        }

        private void LateUpdate()
        {
            if (!_hasTarget)
                return;

            transform.position = Vector3.Lerp(
                transform.position,
                _targetPosition,
                Time.deltaTime * positionSmoothSpeed
            );

            if (_cameraTransform == null && Camera.main != null)
                _cameraTransform = Camera.main.transform;

            if (_cameraTransform != null)
            {
                // Billboard orientado hacia el usuario
                Vector3 direction = transform.position - _cameraTransform.position;
                if (direction.sqrMagnitude > 1e-4f)
                    transform.rotation = Quaternion.LookRotation(direction);
            }
        }
    }
}
