"""Tang et al.'s changed CarRacing games, ported to Gymnasium's CarRacing-v3.

Original: google/brain-tokyo-workshop, AttentionAgent/car_racing_variants (car_racing.py and
car_dynamics.py), author Yujin Tang, Apache License 2.0 (https://www.apache.org/licenses/LICENSE-2.0).
The original files are full copies of the old gym CarRacing-v0, which no longer runs. Here Gymnasium's
CarRacing-v3 is subclassed and only the three modifications are carried over:

1. 'color'  two numbers noise1, noise2 ~ U(-0.2, 0.2) are added to the road colour (0.4, 0.4, 0.4) and to the
            grass colour (0.4, 0.8, 0.4). v0 used a 0-1 colour scale, v3 uses 0-255, so the noise is scaled by
            255. The noise is drawn from a generator seeded with the reset seed, so every agent meets the same
            colours on the same test track.
2. 'bar'    two black bars, 3/40 of the window width each, from the top of the dashboard to the top of
            the screen.
3. 'blob'   a red (0.8, 0, 0) 8 x 8 square, offset (+20, +10) from the first vertex of the car hull's 4th
            fixture, in the car's own frame, so it moves with the car.
"""
import numpy as np
import pygame
from gymnasium.envs.box2d import car_racing as cr
from gymnasium.envs.box2d.car_dynamics import Car

ROAD_COLOR = [102, 102, 102]    # v0: (0.4, 0.4, 0.4)
GRASS_COLOR = [102, 204, 102]   # v0: (0.4, 0.8, 0.4); called bg_color in v3


class BlobCar(Car):
    """The car, plus Tang et al.'s red blob."""

    def draw(self, surface, zoom, translation, angle, draw_particles=True):
        super().draw(surface, zoom, translation, angle, draw_particles)
        fixture = self.hull.fixtures[3]
        trans = fixture.body.transform
        x0 = fixture.shape.vertices[0][0] + 20
        y0 = fixture.shape.vertices[0][1] + 10
        size = 8
        corners = [trans * (x0, y0 + size), trans * (x0 + size, y0 + size), trans * (x0 + size, y0), trans * (x0, y0)]
        path = [pygame.math.Vector2(c[0], c[1]).rotate_rad(angle) for c in corners]
        path = [(c[0] * zoom + translation[0], c[1] * zoom + translation[1]) for c in path]
        pygame.draw.polygon(surface, color=(204, 0, 0), points=path)


class CarRacingVariant(cr.CarRacing):
    """CarRacing-v3 with one change: 'color', 'bar' or 'blob'."""

    def __init__(self, modification: str = "", **kwargs):
        super().__init__(**kwargs)
        assert modification in ("color", "bar", "blob"), modification
        self._modification_type = modification

    def reset(self, *, seed=None, options=None):
        self.road_color = np.array(ROAD_COLOR, dtype=np.float64)
        self.bg_color = np.array(GRASS_COLOR, dtype=np.float64)
        if self._modification_type == "color":
            rng = np.random if seed is None else np.random.RandomState(seed)
            noise_road, noise_grass = rng.uniform(-0.2, 0.2), rng.uniform(-0.2, 0.2)
            self.road_color = np.clip(self.road_color + 255 * noise_road, 0, 255)
            self.bg_color = np.clip(self.bg_color + 255 * noise_grass, 0, 255)

        if self._modification_type != "blob":
            return super().reset(seed=seed, options=options)
        original_car = cr.Car          # CarRacing.reset() builds the car as `Car(...)`
        cr.Car = BlobCar
        try:
            return super().reset(seed=seed, options=options)
        finally:
            cr.Car = original_car

    def _render_indicators(self, W, H):
        super()._render_indicators(W, H)
        if self._modification_type == "bar":
            s, h = W / 40.0, H / 40.0
            right = [(W, H - 5 * h), (W, 0), (W - 3 * s, 0), (W - 3 * s, H - 5 * h)]
            left = [(3 * s, H - 5 * h), (3 * s, 0), (0, 0), (0, H - 5 * h)]
            for bar in (right, left):
                pygame.draw.polygon(self.surf, color=(0, 0, 0), points=bar)
