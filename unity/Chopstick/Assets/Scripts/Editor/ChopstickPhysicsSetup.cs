// Editor helpers for the Phase 3 physics configuration.
// Not compiled in the current session (no Unity Editor installed).

using System.IO;
using UnityEditor;
using UnityEditor.SceneManagement;
using UnityEngine;
using Chopstick.Environment;
using Chopstick.Physics;

namespace Chopstick.Editor
{
    public static class ChopstickPhysicsSetup
    {
        public const string ConfigPath = "Assets/Configs/RocketPhysicsConfig.asset";

        [MenuItem("Chopstick/3. Create Physics Config")]
        public static void CreateConfig()
        {
            if (AssetDatabase.LoadAssetAtPath<RocketPhysicsConfig>(ConfigPath) != null)
            {
                Debug.Log("[Chopstick] physics config already exists: " + ConfigPath);
                return;
            }

            if (!Directory.Exists("Assets/Configs"))
            {
                Directory.CreateDirectory("Assets/Configs");
            }

            RocketPhysicsConfig config = ScriptableObject.CreateInstance<RocketPhysicsConfig>();
            AssetDatabase.CreateAsset(config, ConfigPath);
            AssetDatabase.SaveAssets();
            Debug.Log("[Chopstick] created physics config: " + ConfigPath);
        }

        [MenuItem("Chopstick/4. Add Simulation To Open Scene")]
        public static void AddSimulationToScene()
        {
            GameObject simulationObject = GameObject.Find("Chopstick Simulation");
            if (simulationObject == null)
            {
                simulationObject = new GameObject("Chopstick Simulation");
            }

            ChopstickSimulation simulation = simulationObject.GetComponent<ChopstickSimulation>();
            if (simulation == null)
            {
                simulation = simulationObject.AddComponent<ChopstickSimulation>();
            }

            RocketPhysicsConfig config = AssetDatabase.LoadAssetAtPath<RocketPhysicsConfig>(ConfigPath);
            if (config == null)
            {
                CreateConfig();
                config = AssetDatabase.LoadAssetAtPath<RocketPhysicsConfig>(ConfigPath);
            }
            simulation.config = config;

            EditorUtility.SetDirty(simulation);
            EditorSceneManager.MarkSceneDirty(simulationObject.scene);
            EditorSceneManager.SaveOpenScenes();
            Debug.Log("[Chopstick] simulation added to the open scene");
        }
    }
}
