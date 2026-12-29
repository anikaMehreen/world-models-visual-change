"""Games: the normal CarRacing-v3 and the three changed games of Tang, Nguyen & Ha (2020).

    CarRacingColor-v3   road and grass colours shifted at every reset
    CarRacingBar-v3     black vertical bars on the left and right of the screen
    CarRacingBlob-v3    a red blob that moves with the car

The changed games are used for testing only; no part of the agent is ever trained on them.
"""
import os

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")

import gymnasium as gym
from gymnasium.envs.registration import register, registry

for _game, _change in [("CarRacingColor-v3", "color"), ("CarRacingBar-v3", "bar"), ("CarRacingBlob-v3", "blob")]:
    if _game not in registry:
        register(
            id=_game,
            entry_point="wmvc.envs.car_racing_variants:CarRacingVariant",
            max_episode_steps=1000,
            reward_threshold=900.0,
            kwargs={"modification": _change},
        )


def make_env(game: str = "CarRacing-v3") -> gym.Env:
    """A CarRacing game by name (continuous actions, 96 x 96 x 3 observations)."""
    return gym.make(game)
