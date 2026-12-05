// Scripted Mechazilla arm mechanism. The RL agent controls the rocket only in
// the first version; these arms open/close from a proximity rule and report
// their state to the observation and validation systems.

using UnityEngine;

namespace Chopstick.Catching
{
    public class CatchingArm : MonoBehaviour
    {
        private CatchConfig config;
        private Transform pivot;
        private Transform tip;
        private bool positiveSide;
        private float targetAngle;
        private float currentAngle;

        public bool IsEngaged
        {
            get
            {
                return config != null && Mathf.Abs(currentAngle - config.closedAngleDegrees)
                    <= config.armEngagedToleranceDegrees;
            }
        }

        public Transform Tip { get { return tip; } }

        public void Configure(
            CatchConfig catchConfig, Transform pivotTransform, Transform tipTransform, bool isPositiveSide)
        {
            config = catchConfig;
            pivot = pivotTransform;
            tip = tipTransform;
            positiveSide = isPositiveSide;
            ResetArm();
        }

        public void SetClosed(bool closed)
        {
            if (config == null)
            {
                return;
            }
            targetAngle = closed ? config.closedAngleDegrees : OpenAngle();
        }

        public float NormalizedAngle()
        {
            if (config == null)
            {
                return 0f;
            }
            float span = Mathf.Max(0.001f, Mathf.Abs(OpenAngle() - config.closedAngleDegrees));
            return Mathf.Clamp((currentAngle - config.closedAngleDegrees) / span, -1f, 1f);
        }

        public void ResetArm()
        {
            if (config == null)
            {
                return;
            }
            targetAngle = OpenAngle();
            currentAngle = targetAngle;
            ApplyRotation();
        }

        private float OpenAngle()
        {
            return positiveSide ? config.openAngleDegrees : -config.openAngleDegrees;
        }

        private void Update()
        {
            if (config == null || pivot == null)
            {
                return;
            }
            currentAngle = Mathf.MoveTowards(
                currentAngle, targetAngle, config.armSpeedDegreesPerSecond * Time.deltaTime);
            ApplyRotation();
        }

        private void ApplyRotation()
        {
            pivot.localRotation = Quaternion.Euler(0f, currentAngle, 0f);
        }
    }
}
