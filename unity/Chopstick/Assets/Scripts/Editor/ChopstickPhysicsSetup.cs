// Editor helpers for the Phase 3 physics configuration.
// Not compiled in the current session (no Unity Editor installed).

using System.IO;
using UnityEditor;
using UnityEditor.SceneManagement;
using UnityEngine;
using Chopstick.Catching;
using Chopstick.Communication;
using Chopstick.Environment;
using Chopstick.Physics;

namespace Chopstick.Editor
{
    public static class ChopstickPhysicsSetup
    {
        public const string ConfigPath = "Assets/Configs/RocketPhysicsConfig.asset";
        public const string CatchConfigPath = "Assets/Configs/CatchConfig.asset";
        public const string EpisodeConfigPath = "Assets/Configs/EpisodeConfig.asset";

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

        [MenuItem("Chopstick/4. Create Catch Config")]
        public static void CreateCatchConfig()
        {
            if (AssetDatabase.LoadAssetAtPath<CatchConfig>(CatchConfigPath) != null)
            {
                Debug.Log("[Chopstick] catch config already exists: " + CatchConfigPath);
                return;
            }

            if (!Directory.Exists("Assets/Configs"))
            {
                Directory.CreateDirectory("Assets/Configs");
            }

            CatchConfig config = ScriptableObject.CreateInstance<CatchConfig>();
            AssetDatabase.CreateAsset(config, CatchConfigPath);
            AssetDatabase.SaveAssets();
            Debug.Log("[Chopstick] created catch config: " + CatchConfigPath);
        }

        [MenuItem("Chopstick/5. Create Episode Config")]
        public static void CreateEpisodeConfig()
        {
            if (AssetDatabase.LoadAssetAtPath<EpisodeConfig>(EpisodeConfigPath) != null)
            {
                Debug.Log("[Chopstick] episode config already exists: " + EpisodeConfigPath);
                return;
            }

            if (!Directory.Exists("Assets/Configs"))
            {
                Directory.CreateDirectory("Assets/Configs");
            }

            EpisodeConfig config = ScriptableObject.CreateInstance<EpisodeConfig>();
            AssetDatabase.CreateAsset(config, EpisodeConfigPath);
            AssetDatabase.SaveAssets();
            Debug.Log("[Chopstick] created episode config: " + EpisodeConfigPath);
        }

        [MenuItem("Chopstick/6. Add Simulation To Open Scene")]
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

            CatchConfig catchConfig = AssetDatabase.LoadAssetAtPath<CatchConfig>(CatchConfigPath);
            if (catchConfig == null)
            {
                CreateCatchConfig();
                catchConfig = AssetDatabase.LoadAssetAtPath<CatchConfig>(CatchConfigPath);
            }
            simulation.catchConfig = catchConfig;

            EpisodeConfig episodeConfig = AssetDatabase.LoadAssetAtPath<EpisodeConfig>(EpisodeConfigPath);
            if (episodeConfig == null)
            {
                CreateEpisodeConfig();
                episodeConfig = AssetDatabase.LoadAssetAtPath<EpisodeConfig>(EpisodeConfigPath);
            }

            ChopstickBridge bridge = simulationObject.GetComponent<ChopstickBridge>();
            if (bridge == null)
            {
                bridge = simulationObject.AddComponent<ChopstickBridge>();
            }
            bridge.episodeConfig = episodeConfig;
            EditorUtility.SetDirty(bridge);

            EditorUtility.SetDirty(simulation);
            EditorSceneManager.MarkSceneDirty(simulationObject.scene);
            EditorSceneManager.SaveOpenScenes();
            Debug.Log("[Chopstick] simulation added to the open scene");
        }
    }
}
