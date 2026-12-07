// Episode length, reward weights and observation scales. Shared by Training and
// Visualization scenes; Python configs mirror these values.

using UnityEngine;

namespace Chopstick.Environment
{
    [CreateAssetMenu(fileName = "EpisodeConfig", menuName = "Chopstick/Episode Config")]
    public class EpisodeConfig : ScriptableObject
    {
        public int maxEpisodeSteps = 2000;

        [Header("Step reward weights")]
        public float progressWeight = 10f;
        public float horizontalWeight = 2f;
        public float orientationWeight = 2f;
        public float velocityWeight = 1f;
        public float angularWeight = 0.5f;
        public float fuelWeight = 0.0001f;
        public float timePenalty = 0.01f;

        [Header("Terminal rewards")]
        public float catchReward = 1000f;
        public float crashPenalty = 200f;
        public float unsafePenalty = 150f;
        public float missPenalty = 100f;
        public float timeoutPenalty = 50f;

        [Header("Observation scales")]
        public float positionScale = 100f;
        public float velocityScale = 100f;
        public float angularScale = 5f;
        public float dynamicPressureScale = 10000f;
    }
}
