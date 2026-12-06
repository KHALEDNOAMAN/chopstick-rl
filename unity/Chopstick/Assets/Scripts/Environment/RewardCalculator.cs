// The single shared reward function. Component values are reported in `info`
// so Python can verify that they sum to the returned scalar reward.

using UnityEngine;
using Chopstick.Catching;
using Chopstick.Physics;

namespace Chopstick.Environment
{
    public class RewardCalculator : MonoBehaviour
    {
        private EpisodeConfig config;
        private RocketPhysics rocket;
        private Rigidbody body;
        private Vector3 targetCenter;
        private float previousDistance;
        private float previousFuel;

        public float StepReward { get; private set; }
        public float EpisodeReward { get; private set; }
        public float TerminalReward { get; private set; }
        public float ProgressReward { get; private set; }
        public float HorizontalReward { get; private set; }
        public float OrientationReward { get; private set; }
        public float VelocityReward { get; private set; }
        public float AngularReward { get; private set; }
        public float FuelReward { get; private set; }
        public float TimeReward { get; private set; }
        public float LastDistance { get; private set; }

        public void Configure(
            EpisodeConfig episodeConfig,
            RocketPhysics rocketPhysics,
            Vector3 catchTarget)
        {
            config = episodeConfig;
            rocket = rocketPhysics;
            body = rocketPhysics.GetComponent<Rigidbody>();
            targetCenter = catchTarget;
            Reset();
        }

        public void Reset()
        {
            StepReward = 0f;
            EpisodeReward = 0f;
            TerminalReward = 0f;
            ProgressReward = 0f;
            HorizontalReward = 0f;
            OrientationReward = 0f;
            VelocityReward = 0f;
            AngularReward = 0f;
            FuelReward = 0f;
            TimeReward = 0f;
            if (config == null || body == null)
            {
                return;
            }
            previousDistance = Vector3.Distance(PinPosition(), targetCenter);
            LastDistance = previousDistance;
            previousFuel = rocket != null ? rocket.FuelRemaining : 0f;
        }

        public float ComputeStep()
        {
            if (config == null || body == null)
            {
                return 0f;
            }

            float distance = Vector3.Distance(PinPosition(), targetCenter);
            float velocity = body.linearVelocity.magnitude;
            float angular = body.angularVelocity.magnitude;
            float tilt = Vector3.Angle(rocket.transform.up, Vector3.up);
            float fuel = rocket != null ? rocket.FuelRemaining : 0f;
            float fuelDelta = Mathf.Max(0f, previousFuel - fuel);

            ProgressReward = config.progressWeight * (previousDistance - distance)
                / config.positionScale;
            Vector2 offset = new Vector2(
                rocket.transform.position.x - targetCenter.x,
                rocket.transform.position.z - targetCenter.z);
            HorizontalReward = -config.horizontalWeight * offset.magnitude / config.positionScale;
            OrientationReward = -config.orientationWeight * (1f - Mathf.Cos(tilt * Mathf.Deg2Rad));
            VelocityReward = -config.velocityWeight * velocity / config.velocityScale;
            AngularReward = -config.angularWeight * angular / config.angularScale;
            FuelReward = -config.fuelWeight * fuelDelta;
            TimeReward = -config.timePenalty;

            previousDistance = distance;
            LastDistance = distance;
            previousFuel = fuel;
            StepReward = ProgressReward + HorizontalReward + OrientationReward
                + VelocityReward + AngularReward + FuelReward + TimeReward;
            EpisodeReward += StepReward;
            return StepReward;
        }

        public void ApplyTerminal(string reason)
        {
            if (config == null)
            {
                return;
            }
            TerminalReward = reason == "catch_validated" ? config.catchReward
                : reason == "crash" ? -config.crashPenalty
                : reason == "unsafe_tower_contact" ? -config.unsafePenalty
                : reason == "timeout" ? -config.timeoutPenalty
                : -config.missPenalty;
            EpisodeReward += TerminalReward;
        }

        private static Vector3 PinPosition()
        {
            GameObject pin = GameObject.Find("Rocket_CatchPin_PosY");
            return pin != null ? pin.transform.position : Vector3.zero;
        }
    }
}
