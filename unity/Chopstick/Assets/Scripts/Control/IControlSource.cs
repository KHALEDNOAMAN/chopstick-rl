// Implemented by manual control (Phase 3) and later by the RL bridge (Phase 5).

namespace Chopstick.Control
{
    public interface IControlSource
    {
        RocketControl GetControl();
    }
}
