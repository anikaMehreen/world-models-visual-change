"""Record training games in the normal game (CarRacing-v3) for V and M, or for the repair.

    python -m wmvc.collect --out-dir data/rollouts --episodes 1000                       # V and M (random driving)
    python -m wmvc.collect --out-dir data/repair --episodes 200 --follower-fraction 0.6  # the repair
"""
import argparse
import os
import time
from multiprocessing import get_context

import numpy as np

from .config import COLLECT_SEED, MAX_STEPS
from .data import write_json


def record(task):
    index, seed, out_dir, follower_fraction = task
    from .drivers import RandomDriver, TrackFollower
    from .envs import make_env
    from .frames import preprocess

    rng = np.random.default_rng(seed)
    env = make_env("CarRacing-v3")
    obs, _ = env.reset(seed=seed)
    follower = rng.random() < follower_fraction
    driver = TrackFollower(rng) if follower else RandomDriver(rng)
    frames, actions, rewards = [], [], []
    for _ in range(MAX_STEPS):
        action = driver.act(env)
        frames.append(preprocess(obs))
        obs, reward, terminated, truncated, _ = env.step(action)
        actions.append(action)
        rewards.append(reward)
        if terminated or truncated:
            break
    env.close()
    np.savez_compressed(os.path.join(out_dir, f"episode_{index:05d}.npz"), obs=np.stack(frames),
                        action=np.stack(actions).astype(np.float32), reward=np.array(rewards, dtype=np.float32))
    return {"episode": index, "seed": seed, "steps": len(rewards), "driver": "follower" if follower else "random",
            "return": float(np.sum(rewards))}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--episodes", type=int, default=1000)
    parser.add_argument("--follower-fraction", type=float, default=0.0,
                        help="share of games driven by TrackFollower (0 = random driving only, as in the paper)")
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    parser.add_argument("--seed", type=int, default=COLLECT_SEED)
    args = parser.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    tasks = [(i, args.seed + i, args.out_dir, args.follower_fraction) for i in range(args.episodes)]
    started = time.time()
    with get_context("spawn").Pool(args.workers) as pool:
        episodes = []
        for k, result in enumerate(pool.imap_unordered(record, tasks), 1):
            episodes.append(result)
            if k % 50 == 0 or k == len(tasks):
                print(f"{k}/{len(tasks)} games | {time.time() - started:.0f}s", flush=True)
    episodes.sort(key=lambda e: e["episode"])
    write_json(os.path.join(args.out_dir, "manifest.json"), {
        "episodes": len(episodes), "frames": int(sum(e["steps"] for e in episodes)),
        "follower_fraction": args.follower_fraction, "seed": args.seed, "episodes_detail": episodes})


if __name__ == "__main__":
    main()
