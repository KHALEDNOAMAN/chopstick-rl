// Rigid-body dynamics for the booster: gravity, quadratic drag, thrust with
// rate-limited throttle/gimbal, RCS torque, fuel consumption and wind.
// Physics runs only in FixedUpdate and is driven by Time.fixedDeltaTime.

using UnityEngine;
using Chopstick.Control;
using Chopstick.Environment;

namespace Chopstick.Physics
{
    [DefaultExecutionOrder(-100)]
    [RequireComponent(typeof(Rigidbody))]
    public class RocketPhysics : MonoBehaviour
    {
        private RocketPhysicsConfig config;
        private Rigidbody body;
        private WindEnvironment wind;
        private RocketControl command;

        private float fuel;
        private float actualThrottle;
        private float gimbalXDegrees;
        private float gimbalZDegrees;
        private float ignitionClock;
        private float shutdownClock;
        private bool engineRunning;

        public float FuelRemaining { get { return fuel; } }
        public float FuelFraction
        {
            get { return config != null && config.propellantMass > 0f ? fuel / config.propellantMass : 0f; }
        }
        public float ActualThrottle { get { return actualThrottle; } }
        public float GimbalXDegrees { get { return gimbalXDegrees; } }
        public float GimbalZDegrees { get { return gimbalZDegrees; } }
        public bool EngineRunning { get { return engineRunning; } }
        public Vector3 LastThrustForce { get; private set; }
        public Vector3 CurrentWind { get; private set; }
        public float AirDensity { get; private set; }
        public float Altitude { get { return Mathf.Max(0f, transform.position.y); } }

        public void Configure(RocketPhysicsConfig physicsConfig, WindEnvironment windField)
        {
            config = physicsConfig;
            wind = windField;
            fuel = config.propellantMass;
            body.useGravity = false; // gravity is applied explicitly from config
            body.linearDamping = 0f;
            body.angularDamping = config.angularDamping;
            body.mass = config.InitialTotalMass;
            body.inertiaTensor = config.inertiaTensor;
            body.inertiaTensorRotation = Quaternion.identity;
        }

        public void SetControl(RocketControl control)
        {
            command = control;
        }

        public void ResetTo(Vector3 position, Quaternion rotation)
        {
            if (config == null)
            {
                return;
            }

            fuel = config.propellantMass;
            actualThrottle = 0f;
            gimbalXDegrees = 0f;
            gimbalZDegrees = 0f;
            ignitionClock = 0f;
            shutdownClock = 0f;
            engineRunning = false;
            command = RocketControl.Zero;
            LastThrustForce = Vector3.zero;
            CurrentWind = Vector3.zero;
            body.mass = config.InitialTotalMass;
            body.inertiaTensor = config.inertiaTensor;
            body.position = position;
            body.rotation = rotation;
            body.linearVelocity = Vector3.zero;
            body.angularVelocity = Vector3.zero;
            transform.SetPositionAndRotation(position, rotation);
        }

        private void Awake()
        {
            body = GetComponent<Rigidbody>();
        }

        private void FixedUpdate()
        {
            if (config == null || body == null)
            {
                return;
            }

            float dt = Time.fixedDeltaTime;
            UpdateEngineState(dt);
            UpdateGimbal(dt);

            float thrust = engineRunning && fuel > 0f ? actualThrottle * config.maxThrust : 0f;
            float massFlow = thrust / (config.specificImpulse * config.standardGravity);
            fuel = Mathf.Max(0f, fuel - massFlow * dt);
            body.mass = config.dryMass + fuel;
            body.inertiaTensor = config.inertiaTensor;

            Vector3 gravityForce = config.gravity * body.mass;
            CurrentWind = wind != null ? wind.Sample(Time.time) : Vector3.zero;
            Vector3 relativeVelocity = body.linearVelocity - CurrentWind;
            AirDensity = config.seaLevelDensity * Mathf.Exp(-Altitude / config.densityScaleHeight);
            Vector3 dragForce = -0.5f * AirDensity * config.dragCoefficientArea *
                relativeVelocity.magnitude * relativeVelocity;

            float gx = gimbalXDegrees * Mathf.Deg2Rad;
            float gz = gimbalZDegrees * Mathf.Deg2Rad;
            Vector3 localThrust = new Vector3(
                Mathf.Sin(gx),
                Mathf.Cos(gx) * Mathf.Cos(gz),
                Mathf.Sin(gz));
            Vector3 thrustWorld = transform.rotation * localThrust * thrust;
            LastThrustForce = thrustWorld;

            Vector3 enginePosition = transform.TransformPoint(
                new Vector3(0f, -config.engineOffsetBelowOrigin, 0f));
            body.AddForce(gravityForce + dragForce, ForceMode.Force);
            if (thrust > 0f)
            {
                body.AddForceAtPosition(thrustWorld, enginePosition, ForceMode.Force);
            }

            Vector3 rcsLocal = new Vector3(
                command.rcsPitch * config.maxRcsTorque.x,
                command.rcsYaw * config.maxRcsTorque.y,
                command.rcsRoll * config.maxRcsTorque.z);
            body.AddTorque(transform.rotation * rcsLocal, ForceMode.Force);
        }

        private void UpdateEngineState(float dt)
        {
            bool wantsThrust = command.throttle > 0.001f;
            if (wantsThrust)
            {
                shutdownClock = 0f;
                if (!engineRunning)
                {
                    ignitionClock += dt;
                    if (ignitionClock >= config.ignitionDelay)
                    {
                        engineRunning = true;
                    }
                }
            }
            else
            {
                ignitionClock = 0f;
                if (engineRunning)
                {
                    shutdownClock += dt;
                    if (shutdownClock >= config.shutdownDelay)
                    {
                        engineRunning = false;
                    }
                }
            }

            float target = engineRunning ? Mathf.Clamp01(command.throttle) : 0f;
            actualThrottle = Mathf.MoveTowards(
                actualThrottle, target, config.throttleSlewRate * dt);
        }

        private void UpdateGimbal(float dt)
        {
            float step = config.gimbalSlewDegreesPerSecond * dt;
            float limit = config.maxGimbalDegrees;
            float targetX = Mathf.Clamp(command.gimbalX, -1f, 1f) * limit;
            float targetZ = Mathf.Clamp(command.gimbalZ, -1f, 1f) * limit;
            gimbalXDegrees = Mathf.MoveTowards(gimbalXDegrees, targetX, step);
            gimbalZDegrees = Mathf.MoveTowards(gimbalZDegrees, targetZ, step);
        }
    }
}
