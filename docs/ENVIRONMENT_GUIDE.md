# Chopstick RL - Environment Guide

## Overview
Open reinforcement learning environment for SpaceX Starship Super Heavy booster catching, following the Gymnasium API.

## Control Loop
```
State (pos, vel, angle, fuel) --> Policy Agent --> Action (thrust, gimbal, grid fins)
             ^                                              |
             +------------- Physics & Reward ---------------+
```

## Quick Start
```python
import gymnasium as gym
# Initialize booster catch environment
# env = gym.make("Chopstick-v0")
# obs, info = env.reset()
```

## Reward Shaping Factors
| Factor | Goal |
|--------|------|
| Tower alignment | Minimize horizontal drift |
| Vertical descent | Soft touchdown velocity |
| Attitude stability | Keep booster upright |
| Fuel efficiency | Minimize propellant burn |