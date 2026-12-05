// Forwards rocket collisions to CatchValidator so unsafe tower contact is
// recorded separately from a validated catch.

using UnityEngine;

namespace Chopstick.Catching
{
    [RequireComponent(typeof(Collider))]
    public class CatchCollisionProbe : MonoBehaviour
    {
        private CatchValidator validator;

        public void Configure(CatchValidator catchValidator)
        {
            validator = catchValidator;
        }

        private void OnCollisionEnter(Collision collision)
        {
            if (validator != null)
            {
                validator.ReportContact(collision);
            }
        }
    }
}
