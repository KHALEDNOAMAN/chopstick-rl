// Diagnostics reported to the Python environment through the bridge.

namespace Chopstick.Catching
{
    [System.Serializable]
    public struct CatchResult
    {
        public bool success;
        public string reason;
        public float positionError;
        public float relativeVelocity;
        public float orientationErrorDegrees;
        public float angularVelocityDegrees;
        public float fuelRemaining;
        public float dwellSeconds;
    }
}
