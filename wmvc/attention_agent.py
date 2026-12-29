"""Tang, Nguyen & Ha (2020): their pretrained self-attention agent, tested on the same tracks as World Models.

Weights: google/brain-tokyo-workshop, AttentionAgent/pretrained/CarRacing/model.npz (Apache License 2.0). This re-implements the forward pass of their VisionTaskSolution with the
settings of their CarRacing config: 7 x 7 patches with stride 4 on the 96 x 96 frame (529 patches), query/key size
4, the 10 most important patches, their centre positions (divided by 96) into an LSTM with 16 units, tanh output
(3,667 parameters in total). Steering in [-1, 1], gas and brake in [0, 1].

    python -m wmvc.attention_agent --weights weights/attention_carracing.npz --out-dir results/attention
"""
import argparse
import os
import time
from multiprocessing import get_context

import numpy as np
import torch
from torch import nn

from .config import ALL_GAMES, MAX_STEPS, TEST_SEED
from .data import write_json


class AttentionAgent:
    def __init__(self, params: np.ndarray):
        self.fc_q, self.fc_k = nn.Linear(147, 4), nn.Linear(147, 4)
        self.lstm, self.fc = nn.LSTM(20, 16, 1), nn.Linear(16, 3)
        offset = 0
        for layer in [self.fc_q, self.fc_k, self.lstm, self.fc]:      # same order and key sorting as the original
            state = layer.state_dict()
            new = {}
            for key in sorted(state):
                n = state[key].numel()
                new[key] = torch.from_numpy(params[offset:offset + n].reshape(state[key].shape)).float()
                offset += n
            layer.load_state_dict(new)
        assert offset == params.size, (offset, params.size)
        n = (96 - 7) // 4 + 1
        self.centers = torch.tensor([[3 + i * 4, 3 + j * 4] for i in range(n) for j in range(n)]).float()
        self.hidden = (torch.zeros(1, 1, 16), torch.zeros(1, 1, 16))

    @torch.no_grad()
    def act(self, obs: np.ndarray) -> np.ndarray:
        ob = torch.from_numpy(obs).float() / 255.0
        patches = ob.unfold(0, 7, 4).permute(0, 3, 1, 2).unfold(2, 7, 4).permute(0, 2, 1, 4, 3).reshape(1, -1, 147)
        attention = torch.bmm(self.fc_q(patches), self.fc_k(patches).transpose(1, 2)) / np.sqrt(147.0)
        importance = torch.softmax(attention.squeeze(), dim=-1).sum(0)
        top = torch.argsort(importance, descending=True)[:10]
        out, self.hidden = self.lstm((self.centers[top].flatten() / 96.0).view(1, 1, -1), self.hidden)
        a = torch.tanh(self.fc(out.flatten())).numpy()
        return (a * np.array([1.0, 0.5, 0.5]) + np.array([0.0, 0.5, 0.5])).astype(np.float32)


def play(task):
    from .envs import make_env
    weights, game, seed = task
    torch.set_num_threads(1)
    agent = AttentionAgent(np.load(weights)["params"])
    env = make_env(game)
    obs, _ = env.reset(seed=seed)
    total = 0.0
    for _ in range(MAX_STEPS):
        obs, reward, terminated, truncated, _ = env.step(agent.act(obs))
        total += float(reward)
        if terminated or truncated:
            break
    env.close()
    return game, total


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--weights", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--games", default=",".join(ALL_GAMES))
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    args = parser.parse_args()
    games = args.games.split(",")
    started = time.time()
    with get_context("spawn").Pool(args.workers) as pool:
        results = pool.map(play, [(args.weights, g, TEST_SEED + i) for g in games for i in range(args.episodes)], chunksize=1)
    summary = {"agent": "Tang et al.'s attention agent", "games": {}}
    for game in games:
        returns = np.array([r for g, r in results if g == game])
        summary["games"][game] = {"mean": float(returns.mean()), "std": float(returns.std()), "episodes": len(returns),
                                  "returns": [round(float(v), 2) for v in returns]}
        print(f"{game}: {returns.mean():.0f} +- {returns.std():.0f} over {len(returns)} tracks", flush=True)
    write_json(os.path.join(args.out_dir, "scores.json"), summary)
    print(f"{time.time() - started:.0f}s")


if __name__ == "__main__":
    main()
