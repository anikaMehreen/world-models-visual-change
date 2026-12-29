"""Recorded games on disk.

    <data_dir>/episode_00000.npz   obs (T, 64, 64, 3) uint8, action (T, 3) float32, reward (T,) float32
    <data_dir>/manifest.json       how the games were recorded

obs[t] is the frame the driver saw, action[t] what it did, reward[t] what it got for it.
"""
import glob
import json
import os

import numpy as np


def episode_files(data_dir: str):
    files = sorted(glob.glob(os.path.join(data_dir, "episode_*.npz")))
    assert files, f"no recorded games in {data_dir}; run wmvc.collect first"
    return files


def split_files(data_dir: str, holdout: int):
    """The first `holdout` games are kept aside for validation."""
    files = episode_files(data_dir)
    assert len(files) > holdout, f"need more than {holdout} games in {data_dir}"
    return files[holdout:], files[:holdout]


def load_frames(files, every: int = 1) -> np.ndarray:
    """All frames of the given games in one preallocated uint8 array."""
    lengths = []
    for f in files:
        with np.load(f) as d:
            lengths.append(len(d["reward"]))
    out = np.empty((sum((n + every - 1) // every for n in lengths), 64, 64, 3), dtype=np.uint8)
    at = 0
    for f in files:
        with np.load(f) as d:
            obs = d["obs"][::every]
        out[at:at + len(obs)] = obs
        at += len(obs)
    return out


def load_episodes(files):
    """Frames, actions, rewards and the game index of every step, concatenated over games."""
    obs, act, rew, ep = [], [], [], []
    for i, f in enumerate(files):
        with np.load(f) as d:
            obs.append(d["obs"]); act.append(d["action"]); rew.append(d["reward"])
            ep.append(np.full(len(d["reward"]), i, dtype=np.int32))
    return np.concatenate(obs), np.concatenate(act), np.concatenate(rew), np.concatenate(ep)


def write_json(path: str, data) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w") as handle:
        json.dump(data, handle, indent=1)
