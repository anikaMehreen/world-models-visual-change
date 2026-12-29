"""Drivers that record training games for V and M (never used at test time).

RandomDriver is the paper's way of collecting data. TrackFollower is a noisy driver that reads the track from
the simulator; it gives more on-road frames and is used for the 200 games of the repair.
"""
import math

import numpy as np


class RandomDriver:
    """Per game, either uniform random actions or a slow random walk of steering and gas."""

    def __init__(self, rng: np.random.Generator):
        self.rng = rng
        self.uniform = rng.random() < 0.4
        self.gas_bias = rng.uniform(0.1, 0.7)
        self.action = np.array([0.0, self.gas_bias, 0.0], dtype=np.float32)

    def act(self, env=None) -> np.ndarray:
        rng = self.rng
        if self.uniform:
            brake = rng.uniform(0.0, 1.0) if rng.random() < 0.1 else 0.0
            return np.array([rng.uniform(-1, 1), rng.uniform(0, 1), brake], dtype=np.float32)
        steer = np.clip(0.95 * self.action[0] + rng.normal(0, 0.15), -1, 1)
        gas = np.clip(0.9 * self.action[1] + 0.1 * self.gas_bias + rng.normal(0, 0.1), 0, 1)
        brake = rng.uniform(0.0, 0.8) if rng.random() < 0.05 else 0.0
        self.action = np.array([steer, gas, brake], dtype=np.float32)
        return self.action


class TrackFollower:
    """Pure-pursuit steering towards a point a few tiles ahead, with random speed, gain and noise per game,
    and short random disturbances so that the recorded games also contain recoveries."""

    def __init__(self, rng: np.random.Generator):
        self.rng = rng
        self.lookahead = int(rng.integers(3, 9))
        self.target_speed = float(rng.uniform(20, 65))
        self.gain = float(rng.uniform(0.6, 1.6))
        self.noise_scale = float(rng.uniform(0.0, 0.35))
        self.noise = 0.0
        self.disturbance_left = 0
        self.disturbance = np.zeros(3, dtype=np.float32)

    def act(self, env) -> np.ndarray:
        rng = self.rng
        if self.disturbance_left > 0:
            self.disturbance_left -= 1
            return self.disturbance
        if rng.random() < 0.004:
            self.disturbance_left = int(rng.integers(5, 25))
            self.disturbance = np.array([rng.uniform(-1, 1), rng.uniform(0, 1), 0.0], dtype=np.float32)
            return self.disturbance
        game = env.unwrapped
        hull = game.car.hull
        track = np.array([[p[2], p[3]] for p in game.track])
        position = np.array([hull.position[0], hull.position[1]])
        forward = np.array(hull.GetWorldVector((0.0, 1.0)))
        nearest = int(np.argmin(((track - position) ** 2).sum(1)))
        to_target = track[(nearest + self.lookahead) % len(track)] - position
        heading_error = math.atan2(forward[0] * to_target[1] - forward[1] * to_target[0], forward @ to_target)
        self.noise = 0.9 * self.noise + rng.normal(0, 0.3 * self.noise_scale)
        steer = float(np.clip(-self.gain * heading_error + self.noise, -1, 1))
        speed = math.hypot(*hull.linearVelocity)
        gas = float(np.clip(0.05 * (self.target_speed - speed) + rng.normal(0, 0.05), 0, 1))
        brake = float(np.clip(0.03 * (speed - self.target_speed - 8), 0, 0.8))
        return np.array([steer, gas, brake], dtype=np.float32)
