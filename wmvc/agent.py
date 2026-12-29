"""A trained World Models agent (V + M + C) that plays one game.

An agent folder holds:
    vae/vae.pt                    V
    rnn/rnn.pt                    M ({'rnn_type', 'state_dict'})
    <controller>/controller.json  C ({'params', 'inputs'})
Any V with the same architecture can be swapped in (the repair writes a new vae.pt only).
"""
import json

import numpy as np
import torch

from .config import MAX_STEPS
from .envs import make_env
from .frames import preprocess, to_tensor
from .models import LinearController, load_rnn, load_vae


def load_controller(path: str) -> LinearController:
    with open(path) as handle:
        saved = json.load(handle)
    return LinearController(saved["params"], saved.get("inputs", "zh"))


class WorldModelsAgent:
    def __init__(self, vae, rnn, controller: LinearController):
        self.vae, self.rnn, self.controller = vae, rnn, controller

    @classmethod
    def from_files(cls, vae_path: str, rnn_path: str, controller_path: str):
        return cls(load_vae(vae_path), load_rnn(rnn_path), load_controller(controller_path))

    @torch.inference_mode()
    def play(self, game: str, seed: int, patience: int = 0, record=None) -> dict:
        """One game. z is sampled from V's posterior with a generator seeded by the track seed, as in the paper.

        patience > 0 ends the game after that many steps without a new road tile (used only during CMA-ES).
        record: optional function called with (obs, frame, z, step, total) at every step (for videos).
        """
        env = make_env(game)
        noise = np.random.default_rng(seed)
        obs, _ = env.reset(seed=seed)
        state = self.rnn.initial_state()
        total, tiles, last_new_tile, step = 0.0, 0, 0, 0
        for step in range(MAX_STEPS):
            frame = preprocess(obs)
            mu, logvar = self.vae.encode(to_tensor(frame)[None])
            z = mu + torch.exp(0.5 * logvar) * torch.from_numpy(noise.standard_normal(mu.shape)).float()
            action = self.controller(z[0].numpy(), state[0][0, 0].numpy())
            if record is not None:
                record(obs, frame, z[0], step, total)
            _, state = self.rnn(z.view(1, 1, -1), torch.from_numpy(action).view(1, 1, -1), state)
            obs, reward, terminated, truncated, _ = env.step(action)
            total += float(reward)
            visited = int(env.unwrapped.tile_visited_count)
            if visited > tiles:
                tiles, last_new_tile = visited, step
            elif patience > 0 and step - last_new_tile > patience:
                break
            if terminated or truncated:
                break
        env.close()
        return {"game": game, "seed": seed, "return": total, "steps": step + 1}
