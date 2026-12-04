// The single control contract shared by manual control and every RL algorithm.

using UnityEngine;

namespace Chopstick.Control
{
    [System.Serializable]
    public struct RocketControl
    {
        public float throttle; // [0, 1]
        public float gimbalX;  // [-1, 1]
        public float gimbalZ;  // [-1, 1]
        public float rcsPitch; // [-1, 1]
        public float rcsYaw;   // [-1, 1]
        public float rcsRoll;  // [-1, 1]

        public RocketControl(float throttle, float gimbalX, float gimbalZ,
            float rcsPitch, float rcsYaw, float rcsRoll)
        {
            this.throttle = Mathf.Clamp01(throttle);
            this.gimbalX = Mathf.Clamp(gimbalX, -1f, 1f);
            this.gimbalZ = Mathf.Clamp(gimbalZ, -1f, 1f);
            this.rcsPitch = Mathf.Clamp(rcsPitch, -1f, 1f);
            this.rcsYaw = Mathf.Clamp(rcsYaw, -1f, 1f);
            this.rcsRoll = Mathf.Clamp(rcsRoll, -1f, 1f);
        }

        public static RocketControl Zero
        {
            get { return new RocketControl(); }
        }
    }
}
