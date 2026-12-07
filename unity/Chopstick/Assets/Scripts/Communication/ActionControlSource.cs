// Bridges incoming network actions into the shared eight-channel control interface.

using UnityEngine;
using Chopstick.Control;

namespace Chopstick.Communication
{
    public class ActionControlSource : IControlSource
    {
        private RocketControl control;

        public void SetAction(float[] action)
        {
            if (action == null || action.Length < 8)
            {
                control = RocketControl.Zero;
                return;
            }
            control = new RocketControl(
                action[0], action[1], action[2], action[3], action[4], action[5],
                action[6], action[7]);
        }

        public RocketControl GetControl()
        {
            return control;
        }

        public void Reset()
        {
            control = RocketControl.Zero;
        }
    }
}
