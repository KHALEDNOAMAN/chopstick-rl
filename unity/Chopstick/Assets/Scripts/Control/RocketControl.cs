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
        public float rcsPitch; // [-1, 1] about +X
        public float rcsYaw;   // [-1, 1] about +Z
        public float rcsRoll;  // [-1, 1] about +Y (long axis)
        public float finPitch; // [-1, 1] fins on +/-X
        public float finYaw;   // [-1, 1] fins on +/-Z

        public RocketControl(float throttle, float gimbalX, float gimbalZ,
            float rcsPitch, float rcsYaw, float rcsRoll,
            float finPitch = 0f, float finYaw = 0f)
        {
            this.throttle = Mathf.Clamp01(throttle);
            this.gimbalX = Mathf.Clamp(gimbalX, -1f, 1f);
            this.gimbalZ = Mathf.Clamp(gimbalZ, -1f, 1f);
            this.rcsPitch = Mathf.Clamp(rcsPitch, -1f, 1f);
            this.rcsYaw = Mathf.Clamp(rcsYaw, -1f, 1f);
            this.rcsRoll = Mathf.Clamp(rcsRoll, -1f, 1f);
            this.finPitch = Mathf.Clamp(finPitch, -1f, 1f);
            this.finYaw = Mathf.Clamp(finYaw, -1f, 1f);
        }

        public static RocketControl Zero
        {
            get { return new RocketControl(); }
        }
    }
}
