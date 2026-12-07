"""Environment factory for the public CHOPSTICK API."""

from __future__ import annotations

from typing import Any

import gymnasium as gym
from chopstick_rl.environment.chopstick_env import ChopstickEnv
from chopstick_rl.environment.registration import ENV_ID, register_environments


def make(env_id: str = ENV_ID, **kwargs: Any) -> gym.Env:
    """Create a CHOPSTICK environment with its full custom interface.

    The returned object is a :class:`ChopstickEnv` (not a Gymnasium wrapper), so
    ``get_observation()`` and the other documented methods are directly
    available.  The same id is registered with Gymnasium for callers that want
    the standard wrapper stack; use ``env.unwrapped`` there to reach custom
    methods.

    Parameters
    ----------
    env_id:
        Registered environment id.  The first version is
        ``"SuperHeavyCatch-v0"``.
    **kwargs:
        Forwarded to the environment constructor.  Useful keys are ``config``
        (the YAML-shaped configuration mapping), ``use_unity`` (set ``False``
        for the in-process reference mock), ``bridge`` and ``render_mode``
        (``None`` or ``"human"``).

    Examples
    --------
    >>> import chopstick
    >>> env = chopstick.make("SuperHeavyCatch-v0", use_unity=False)
    >>> observation, info = env.reset(seed=42)
    >>> observation.shape
    (36,)
    >>> env.close()
    """
    register_environments()
    if env_id != ENV_ID:
        # Future ids can still use the Gymnasium stack.  The current public id
        # is returned directly so custom methods are not hidden by wrappers.
        return gym.make(env_id, **kwargs)
    env = ChopstickEnv(**kwargs)
    env.spec = gym.spec(env_id)
    return env
